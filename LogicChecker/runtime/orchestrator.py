from __future__ import annotations

from dataclasses import replace
import json
import logging
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

from ..agents.audit_agent import AuditAgent
from ..agents.describe_agent import DescribeAgent
from ..agents.report_agent import ReportAgent
from ..agents.retrieve_agent import RetrieveAgent
from ..agents.slither_agent import SlitherAgent
from ..agents.source_agent import SourceAgent
from ..config import AppConfig
from .models import (
    AddressAuditResult,
    AddressInspectionResult,
    FunctionAuditResult,
    FunctionDescription,
    FunctionInspection,
    OnchainContract,
    TargetFunction,
    TemplateMatch,
)
from .metrics import record_analyzed_code
from ..parse_source_code import call_chain_hash
from .prompt_loader import PromptLoader
from .retrieval_json import load_retrieval_results


LOGGER = logging.getLogger("logicscan.runtime")


class Orchestrator:
    def __init__(self, config: AppConfig):
        self.config = config
        self.prompts = PromptLoader(config.prompts)
        self.source_agent = SourceAgent(config)
        self.slither_agent = SlitherAgent(config)
        self.describe_agent = DescribeAgent(config)
        self.audit_agent = AuditAgent(config, self.prompts)
        self.report_agent = ReportAgent(config)

    @cached_property
    def retrieve_agent(self) -> RetrieveAgent:
        # Opens the reference DB, so source extraction must not depend on it.
        return RetrieveAgent(self.config)

    def close(self) -> None:
        if "retrieve_agent" in self.__dict__:
            self.retrieve_agent.close()

    def _resolve_category(
        self,
        *,
        chain: str,
        address: str,
        category: str | None,
        chain_id: int | None,
    ) -> str | None:
        return category or None

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def _unmatched_template_audit_result(
        self,
        *,
        contract: OnchainContract,
        function: TargetFunction,
        description: FunctionDescription,
    ) -> FunctionAuditResult:
        message = "未匹配到与之对应的模板"
        report = "\n".join(
            [
                "# Function Audit Report",
                "",
                f"- chain: {contract.chain}",
                f"- contract_address: {contract.address}",
                f"- function_name: {function.name}",
                f"- function_signature: {function.signature}",
                f"- category: {contract.category or ''}",
                f"- description: {description.description}",
                "- verdict: unmatched_template",
                "",
                "## Target Function",
                "",
                "```solidity",
                function.context_source,
                "```",
                "",
                "## Template Matches",
                "",
                message,
                "",
                "## Final Analysis",
                "",
                message,
                "",
            ]
        )
        trace = "\n".join(
            [
                "# Function Audit Trace",
                "",
                f"- chain: {contract.chain}",
                f"- contract_address: {contract.address}",
                f"- function_name: {function.name}",
                f"- function_signature: {function.signature}",
                "- verdict: unmatched_template",
                "",
                "## Description",
                "",
                description.description,
                "",
                "## Retrieval",
                "",
                "final_matches=0",
                message,
                "",
                "## Audit",
                "",
                "AuditAgent skipped because no matching template was retrieved.",
                "",
            ]
        )
        return FunctionAuditResult(
            function_name=function.name,
            description=description.description,
            matches=[],
            verdict="unmatched_template",
            report_markdown=report,
            trace_markdown=trace,
        )

    def _default_extract_output_path(self, chain: str, address: str) -> Path:
        return self.config.reports.debug_dir / "extract_source" / chain / f"{address}.json"

    def _default_description_output_path(self, input_path: Path) -> Path:
        return self.config.reports.debug_dir / "describe_functions" / f"{input_path.stem}__descriptions.json"

    def _default_retrieval_output_path(self, input_path: Path) -> Path:
        return self.config.reports.debug_dir / "retrieve_functions" / f"{input_path.stem}__retrieval_results.json"

    def _infer_description_path_from_retrieval(self, input_path: Path) -> Path:
        source_path = input_path.resolve()
        stem = source_path.stem
        suffix = "__retrieval_results"
        if stem.endswith(suffix):
            description_stem = stem[: -len(suffix)]
        else:
            description_stem = stem

        if source_path.parent.name == "retrieve_functions":
            candidate = (
                source_path.parent.parent
                / "describe_functions"
                / f"{description_stem}.json"
            )
            if candidate.is_file():
                return candidate

        candidate = source_path.with_name(f"{description_stem}.json")
        if candidate.is_file():
            return candidate

        raise FileNotFoundError(
            f"无法自动推断 descriptions JSON，请显式传 --descriptions。input={source_path}"
        )

    def _build_var_source_map(
        self,
        *,
        contract: OnchainContract,
        analysis: dict[str, Any],
        slither_obj: Any,
    ) -> dict[str, str]:
        from ..analyze_contract import build_structured_result, enrich_analysis_with_variable_writes

        analysis, _, signature_map, function_lookup = enrich_analysis_with_variable_writes(
            analysis,
            slither_obj,
        )
        structured = build_structured_result(
            contract_address=contract.address,
            analysis=analysis,
            signature_map=signature_map,
            function_lookup=function_lookup,
        )
        var_source_map: dict[str, str] = {}
        for item in structured.get("function_list", []):
            raw_name = str(item.get("function_name", ""))
            if not raw_name:
                continue
            snippets: list[str] = []
            seen: set[str] = set()
            for var_item in item.get("var_source_code", []):
                source_code = str(var_item.get("source_code", "")).strip()
                if source_code and source_code not in seen:
                    snippets.append(source_code)
                    seen.add(source_code)
            var_source_map[raw_name] = "\n\n".join(snippets)
        return var_source_map

    def _build_extract_payload(
        self,
        contract: OnchainContract,
        functions: list[TargetFunction],
    ) -> dict:
        return {
            "generated_at": self._timestamp(),
            "chain": contract.chain,
            "chain_id": contract.chain_id,
            "address": contract.address,
            "local_source_path": contract.local_source_path,
            "category": contract.category,
            "compiler_version": contract.compiler_version,
            "abi_function_count": len(contract.abi),
            "public_write_function_count": len(contract.public_functions),
            "successful_function_count": len(functions),
            "functions": [
                {
                    "function_name": function.name,
                    "signature": function.signature,
                    "input_types": function.input_types,
                    "return_types": function.return_types,
                    "context_source": function.context_source,
                    "target_source": function.target_source,
                    "source_hash": call_chain_hash(function.raw_context),
                    "context_var_source": "",
                }
                for function in functions
            ],
        }

    def _attach_var_source_to_payload(
        self,
        *,
        payload: dict[str, Any],
        contract: OnchainContract,
        analysis: dict[str, Any],
        slither_obj: Any,
    ) -> dict[str, Any]:
        if slither_obj is None:
            LOGGER.warning(
                "跳过变量写入源码补充: address=%s reason=slither_obj is None",
                contract.address,
            )
            var_source_map = {}
        else:
            try:
                var_source_map = self._build_var_source_map(
                    contract=contract,
                    analysis=analysis,
                    slither_obj=slither_obj,
                )
            except Exception as exc:
                LOGGER.warning(
                    "变量写入源码补充失败，继续保留函数源码: address=%s error=%s",
                    contract.address,
                    exc,
                )
                var_source_map = {}
        functions = payload.get("functions", [])
        for function in functions:
            signature = str(function.get("signature", ""))
            function["context_var_source"] = var_source_map.get(signature, "")
        return {
            **payload,
            "functions": functions,
        }

    def _write_json(self, path: Path, payload: Any) -> Path:
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def export_function_sources(
        self,
        *,
        chain: str,
        address: str,
        category: str | None = None,
        chain_id: int | None = None,
        target_function: str | None = None,
        output_path: Path | None = None,
    ) -> Path:
        resolved_category = self._resolve_category(
            chain=chain,
            address=address,
            category=category,
            chain_id=chain_id,
        )
        LOGGER.info(
            "Orchestrator.export_function_sources 开始: chain=%s address=%s category=%s target_function=%s",
            chain,
            address,
            resolved_category or "none",
            target_function or "all",
        )
        contract = self.source_agent.run(
            chain=chain,
            address=address,
            category=resolved_category,
            chain_id=chain_id,
        )
        functions, analysis, slither_obj = self.slither_agent.run_with_analysis(
            contract,
            target_function=target_function,
        )
        output = output_path or self._default_extract_output_path(contract.chain, contract.address)
        payload = self._build_extract_payload(contract, functions)
        payload = self._attach_var_source_to_payload(
            payload=payload,
            contract=contract,
            analysis=analysis,
            slither_obj=slither_obj,
        )
        written = self._write_json(output, payload)
        LOGGER.info(
            "Orchestrator.export_function_sources 完成: address=%s functions=%s output=%s",
            contract.address,
            len(functions),
            written,
        )
        return written

    def export_local_function_sources(
        self,
        *,
        source_path: Path,
        contract_id: str | None = None,
        category: str | None = None,
        compiler_version: str | None = None,
        target_function: str | None = None,
        output_path: Path | None = None,
    ) -> Path:
        contract = self.source_agent.run_local(
            source_path=source_path,
            contract_id=contract_id,
            category=category,
            compiler_version=compiler_version,
        )
        LOGGER.info(
            "Orchestrator.export_local_function_sources 开始: contract=%s source=%s category=%s target_function=%s",
            contract.address,
            contract.local_source_path,
            category or "none",
            target_function or "all",
        )
        functions, analysis, slither_obj = self.slither_agent.run_with_analysis(
            contract,
            target_function=target_function,
        )
        output = output_path or self._default_extract_output_path(contract.chain, contract.address)
        payload = self._build_extract_payload(contract, functions)
        payload = self._attach_var_source_to_payload(
            payload=payload,
            contract=contract,
            analysis=analysis,
            slither_obj=slither_obj,
        )
        written = self._write_json(output, payload)
        LOGGER.info(
            "Orchestrator.export_local_function_sources 完成: contract=%s functions=%s output=%s",
            contract.address,
            len(functions),
            written,
        )
        return written

    def _load_extracted_functions(self, input_path: Path) -> tuple[OnchainContract, list[TargetFunction]]:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        contract = OnchainContract(
            chain=str(payload.get("chain", "")),
            chain_id=payload.get("chain_id"),
            address=str(payload.get("address", "")),
            category=payload.get("category"),
            compiler_version=payload.get("compiler_version"),
            abi=[],
            source_code="",
            public_functions=[],
            local_source_path=payload.get("local_source_path"),
        )
        functions = [
            TargetFunction(
                name=str(item.get("function_name", "")),
                signature=str(item.get("signature", item.get("function_name", ""))),
                input_types=[str(entry) for entry in item.get("input_types", [])],
                return_types=[str(entry) for entry in item.get("return_types", [])],
                context_source=str(item.get("context_source", "")),
                target_source=str(item.get("target_source", item.get("context_source", ""))),
                raw_context={"loaded_from": str(input_path)},
            )
            for item in payload.get("functions", [])
            if item.get("function_name") and item.get("context_source")
        ]
        return contract, functions

    def export_function_descriptions(
        self,
        *,
        input_path: Path,
        output_path: Path | None = None,
    ) -> Path:
        source_path = input_path.resolve()
        LOGGER.info("Orchestrator.export_function_descriptions 开始: input=%s", source_path)
        contract, functions = self._load_extracted_functions(source_path)
        descriptions: list[FunctionDescription] = []
        for index, function in enumerate(functions, start=1):
            LOGGER.info(
                "Orchestrator.export_function_descriptions 处理中: %s/%s function=%s",
                index,
                len(functions),
                function.name,
            )
            descriptions.append(self.describe_agent.run(contract, function))
        payload = {
            "generated_at": self._timestamp(),
            "source_json": str(source_path),
            "chain": contract.chain,
            "chain_id": contract.chain_id,
            "address": contract.address,
            "local_source_path": contract.local_source_path,
            "category": contract.category,
            "compiler_version": contract.compiler_version,
            "describe_model": self.config.describe_model,
            "function_count": len(descriptions),
            "functions": [
                {
                    "function_name": function.name,
                    "signature": function.signature,
                    "input_types": function.input_types,
                    "return_types": function.return_types,
                    "context_source": function.context_source,
                    "description": description.description,
                }
                for function, description in zip(functions, descriptions, strict=False)
            ],
        }
        output = output_path or self._default_description_output_path(source_path)
        written = self._write_json(output, payload)
        LOGGER.info(
            "Orchestrator.export_function_descriptions 完成: input=%s functions=%s output=%s",
            source_path,
            len(descriptions),
            written,
        )
        return written

    def _load_described_functions(
        self,
        input_path: Path,
    ) -> tuple[OnchainContract, list[tuple[TargetFunction, FunctionDescription]]]:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        contract = OnchainContract(
            chain=str(payload.get("chain", "")),
            chain_id=payload.get("chain_id"),
            address=str(payload.get("address", "")),
            category=payload.get("category"),
            compiler_version=payload.get("compiler_version"),
            abi=[],
            source_code="",
            public_functions=[],
            local_source_path=payload.get("local_source_path"),
        )
        items: list[tuple[TargetFunction, FunctionDescription]] = []
        for item in payload.get("functions", []):
            if not item.get("function_name") or not item.get("description"):
                continue
            function = TargetFunction(
                name=str(item.get("function_name", "")),
                signature=str(item.get("signature", item.get("function_name", ""))),
                input_types=[str(entry) for entry in item.get("input_types", [])],
                return_types=[str(entry) for entry in item.get("return_types", [])],
                context_source=str(item.get("context_source", "")),
                target_source=str(item.get("target_source", item.get("context_source", ""))),
                raw_context={"loaded_from": str(input_path)},
            )
            description = FunctionDescription(
                function_name=function.name,
                description=str(item.get("description", "")),
            )
            items.append((function, description))
        return contract, items

    def _load_retrieval_results(
        self,
        input_path: Path,
    ) -> list[tuple[str, list[TemplateMatch]]]:
        return load_retrieval_results(input_path)

    def export_retrieval_results(
        self,
        *,
        input_path: Path,
        output_path: Path | None = None,
        category: str | None = None,
        top_k: int | None = None,
    ) -> Path:
        source_path = input_path.resolve()
        LOGGER.info("Orchestrator.export_retrieval_results 开始: input=%s", source_path)
        contract, items = self._load_described_functions(source_path)
        resolved_category = category if category is not None else contract.category
        resolved_top_k = top_k or self.config.retrieval.top_k
        results: list[dict[str, Any]] = []
        for index, (function, description) in enumerate(items, start=1):
            LOGGER.info(
                "Orchestrator.export_retrieval_results 处理中: %s/%s function=%s category=%s top_k=%s",
                index,
                len(items),
                function.name,
                resolved_category or "none",
                resolved_top_k,
            )
            retrieval = self.retrieve_agent.run(
                function,
                description,
                category=resolved_category,
                compiler_version=contract.compiler_version,
                target_address=contract.address,
                top_k=resolved_top_k,
            )
            results.append(
                {
                    "function_name": function.name,
                    "prefilter_mode": retrieval.prefilter_mode,
                    "prefilter_bucket": retrieval.prefilter_bucket,
                    "matches": [
                        {
                            "id": match.id,
                            "contract_address": match.contract_address,
                            "function_name": match.function_name,
                            "category": match.category,
                            "score": match.score,
                            "retrieval_score": (
                                match.retrieval_score if match.retrieval_score is not None else match.score
                            ),
                            "coarse_rank": match.coarse_rank,
                            "function_source_code": match.source_code,
                            "description": match.description or "",
                            "logic_description": match.logic_description,
                            "dsl": match.dsl or "",
                        }
                        for match in retrieval.matches
                    ],
                }
            )
        output = output_path or self._default_retrieval_output_path(source_path)
        payload = {
            "generated_at": self._timestamp(),
            "source_json": str(source_path),
            "chain": contract.chain,
            "chain_id": contract.chain_id,
            "address": contract.address,
            "local_source_path": contract.local_source_path,
            "category": resolved_category,
            "compiler_version": contract.compiler_version,
            "retrieval_strategy": "embedding_only",
            "final_top_k": resolved_top_k,
            "min_similarity": self.config.retrieval.min_similarity,
            "functions": results,
        }
        written = self._write_json(output, payload)
        LOGGER.info(
            "Orchestrator.export_retrieval_results 完成: input=%s functions=%s output=%s",
            source_path,
            len(results),
            written,
        )
        return written

    def audit_functions(
        self,
        *,
        input_path: Path,
        descriptions_path: Path | None = None,
    ) -> AddressAuditResult:
        retrieval_path = input_path.resolve()
        resolved_descriptions_path = (
            descriptions_path.resolve()
            if descriptions_path is not None
            else self._infer_description_path_from_retrieval(retrieval_path)
        )
        LOGGER.info(
            "Orchestrator.audit_functions 开始: retrieval=%s descriptions=%s",
            retrieval_path,
            resolved_descriptions_path,
        )
        contract, described_items = self._load_described_functions(resolved_descriptions_path)
        retrieval_items = self._load_retrieval_results(retrieval_path)

        if len(described_items) != len(retrieval_items):
            raise RuntimeError(
                "retrieval JSON 与 descriptions JSON 的函数数量不一致: "
                f"{len(retrieval_items)} != {len(described_items)}"
            )

        reports = []
        for index, ((function, description), (retrieval_function_name, matches)) in enumerate(
            zip(described_items, retrieval_items, strict=True),
            start=1,
        ):
            if function.name != retrieval_function_name:
                raise RuntimeError(
                    "retrieval JSON 与 descriptions JSON 的函数顺序/名称不一致: "
                    f"{function.name} != {retrieval_function_name}"
                )
            LOGGER.info(
                "Orchestrator.audit_functions 处理中: %s/%s function=%s matches=%s",
                index,
                len(described_items),
                function.name,
                len(matches),
            )
            record_analyzed_code(function.context_source)
            if not matches:
                LOGGER.info(
                    "Orchestrator.audit_functions 跳过审计: function=%s reason=未匹配到与之对应的模板",
                    function.name,
                )
                audited = self._unmatched_template_audit_result(
                    contract=contract,
                    function=function,
                    description=description,
                )
            else:
                audited = self.audit_agent.run(
                    contract,
                    function,
                    description,
                    matches,
                )
            report_path, trace_path = self.report_agent.run(contract, audited)
            reports.append(replace(audited, report_path=report_path, trace_path=trace_path))

        LOGGER.info(
            "Orchestrator.audit_functions 完成: address=%s reports=%s",
            contract.address,
            len(reports),
        )
        return AddressAuditResult(contract=contract, reports=reports)

    def inspect_address(
        self,
        *,
        chain: str,
        address: str,
        category: str | None = None,
        chain_id: int | None = None,
        target_function: str | None = None,
    ) -> AddressInspectionResult:
        resolved_category = self._resolve_category(
            chain=chain,
            address=address,
            category=category,
            chain_id=chain_id,
        )
        LOGGER.info(
            "Orchestrator.inspect_address 开始: chain=%s address=%s category=%s target_function=%s",
            chain,
            address,
            resolved_category or "none",
            target_function or "all",
        )

        contract = self.source_agent.run(
            chain=chain,
            address=address,
            category=resolved_category,
            chain_id=chain_id,
        )
        functions = self.slither_agent.run(contract, target_function=target_function)
        inspections: list[FunctionInspection] = []
        for index, function in enumerate(functions, start=1):
            LOGGER.info(
                "Orchestrator.inspect_address 处理中: %s/%s function=%s",
                index,
                len(functions),
                function.name,
            )
            LOGGER.debug(
                "待检测函数完整调用链源码: address=%s function=%s signature=%s context_source=\n%s",
                contract.address,
                function.name,
                function.signature,
                function.context_source,
            )
            LOGGER.debug(
                "待检测函数目标函数源码: address=%s function=%s signature=%s target_source=\n%s",
                contract.address,
                function.name,
                function.signature,
                function.target_source,
            )
            description = self.describe_agent.run(contract, function)
            retrieval = self.retrieve_agent.run(
                function, description, category=contract.category,
                compiler_version=contract.compiler_version, target_address=contract.address,
            )
            inspections.append(
                FunctionInspection(
                    function=function,
                    description=description,
                    matches=retrieval.matches,
                )
            )
        LOGGER.info(
            "Orchestrator.inspect_address 完成: address=%s inspections=%s",
            contract.address,
            len(inspections),
        )
        return AddressInspectionResult(contract=contract, inspections=inspections)

    def inspect_local_source(
        self,
        *,
        source_path: Path,
        contract_id: str | None = None,
        category: str | None = None,
        compiler_version: str | None = None,
        target_function: str | None = None,
    ) -> AddressInspectionResult:
        contract = self.source_agent.run_local(
            source_path=source_path,
            contract_id=contract_id,
            category=category,
            compiler_version=compiler_version,
        )
        LOGGER.info(
            "Orchestrator.inspect_local_source 开始: contract=%s source=%s category=%s target_function=%s",
            contract.address,
            contract.local_source_path,
            category or "none",
            target_function or "all",
        )
        functions = self.slither_agent.run(contract, target_function=target_function)
        inspections: list[FunctionInspection] = []
        for index, function in enumerate(functions, start=1):
            LOGGER.info(
                "Orchestrator.inspect_local_source 处理中: %s/%s function=%s",
                index,
                len(functions),
                function.name,
            )
            description = self.describe_agent.run(contract, function)
            retrieval = self.retrieve_agent.run(
                function, description, category=contract.category,
                compiler_version=contract.compiler_version, target_address=contract.address,
            )
            inspections.append(
                FunctionInspection(
                    function=function,
                    description=description,
                    matches=retrieval.matches,
                )
            )
        LOGGER.info(
            "Orchestrator.inspect_local_source 完成: contract=%s inspections=%s",
            contract.address,
            len(inspections),
        )
        return AddressInspectionResult(contract=contract, inspections=inspections)

    def audit_address(
        self,
        *,
        chain: str,
        address: str,
        category: str | None = None,
        chain_id: int | None = None,
        target_function: str | None = None,
    ) -> AddressAuditResult:
        resolved_category = self._resolve_category(
            chain=chain,
            address=address,
            category=category,
            chain_id=chain_id,
        )
        LOGGER.info(
            "Orchestrator.audit_address 开始: chain=%s address=%s category=%s target_function=%s",
            chain,
            address,
            resolved_category or "none",
            target_function or "all",
        )
        inspection = self.inspect_address(
            chain=chain,
            address=address,
            category=resolved_category,
            chain_id=chain_id,
            target_function=target_function,
        )
        reports = []
        for index, item in enumerate(inspection.inspections, start=1):
            LOGGER.info(
                "Orchestrator.audit_address 处理中: %s/%s function=%s",
                index,
                len(inspection.inspections),
                item.function.name,
            )
            record_analyzed_code(item.function.context_source)
            if not item.matches:
                LOGGER.info(
                    "Orchestrator.audit_address 跳过审计: function=%s reason=未匹配到与之对应的模板",
                    item.function.name,
                )
                audited = self._unmatched_template_audit_result(
                    contract=inspection.contract,
                    function=item.function,
                    description=item.description,
                )
            else:
                audited = self.audit_agent.run(
                    inspection.contract,
                    item.function,
                    item.description,
                    item.matches,
                )
            report_path, trace_path = self.report_agent.run(inspection.contract, audited)
            reports.append(replace(audited, report_path=report_path, trace_path=trace_path))
        LOGGER.info(
            "Orchestrator.audit_address 完成: address=%s reports=%s",
            inspection.contract.address,
            len(reports),
        )
        return AddressAuditResult(contract=inspection.contract, reports=reports)

    def audit_local_source(
        self,
        *,
        source_path: Path,
        contract_id: str | None = None,
        category: str | None = None,
        compiler_version: str | None = None,
        target_function: str | None = None,
    ) -> AddressAuditResult:
        inspection = self.inspect_local_source(
            source_path=source_path,
            contract_id=contract_id,
            category=category,
            compiler_version=compiler_version,
            target_function=target_function,
        )
        reports = []
        for index, item in enumerate(inspection.inspections, start=1):
            LOGGER.info(
                "Orchestrator.audit_local_source 处理中: %s/%s function=%s",
                index,
                len(inspection.inspections),
                item.function.name,
            )
            record_analyzed_code(item.function.context_source)
            if not item.matches:
                audited = self._unmatched_template_audit_result(
                    contract=inspection.contract,
                    function=item.function,
                    description=item.description,
                )
            else:
                audited = self.audit_agent.run(
                    inspection.contract,
                    item.function,
                    item.description,
                    item.matches,
                )
            report_path, trace_path = self.report_agent.run(inspection.contract, audited)
            reports.append(replace(audited, report_path=report_path, trace_path=trace_path))
        LOGGER.info(
            "Orchestrator.audit_local_source 完成: contract=%s reports=%s",
            inspection.contract.address,
            len(reports),
        )
        return AddressAuditResult(contract=inspection.contract, reports=reports)

