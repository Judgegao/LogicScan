from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..extract_cfg import get_function_call_chain, get_public_write_functions
from ..parse_source_code import extract_function_source_code
from ..runtime.models import OnchainContract, TargetFunction


LOGGER = logging.getLogger("logicscan.slither")


def _signature_from_abi(function_abi: dict) -> str:
    inputs = ",".join(item.get("type", "") for item in function_abi.get("inputs", []))
    return f"{function_abi.get('name', '')}({inputs})"


def _slither_contract_ref(chain: str, address: str) -> str:
    normalized = chain.strip().lower()
    chain_aliases = {
        "ethereum": "mainnet",
        "eth": "mainnet",
        "ethereum_mainnet": "mainnet",
        "arbitrum": "arbi",
        "arbitrum_one": "arbi",
        "optimism": "optim",
        "avalanche": "avax",
    }
    slither_chain = chain_aliases.get(normalized, normalized)
    return f"{slither_chain}:{address}"


def _strip_etherscan_source_wrapper(source_code: str) -> str:
    value = (source_code or "").strip()
    if value.startswith("{{") and value.endswith("}}"):
        return value[1:-1]
    return value


def _write_source_cache(contract: OnchainContract, cache_root: Path) -> str | None:
    source_code = _strip_etherscan_source_wrapper(contract.source_code)
    if not source_code:
        return None

    out_dir = cache_root / f"{contract.chain}_{contract.address.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if source_code.lstrip().startswith("{"):
        try:
            payload = json.loads(source_code)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("sources"), dict):
            # The files are only read back for source text; compilation uses the standard-json input below.
            sources: dict[str, Any] = {}
            for name, item in payload["sources"].items():
                content = item.get("content") if isinstance(item, dict) else None
                if not isinstance(content, str):
                    continue
                # Verified sources may name files by absolute path (/contracts/..., /Users/me/...); keep them
                # under out_dir and rename them to match, like crytic-compile does for Etherscan sources.
                relative = Path(str(name).lstrip("/\\"))
                if ".." in relative.parts:
                    continue
                path = out_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                sources[relative.as_posix()] = item
            payload["sources"] = sources
            # Compile it as verified (remappings, settings, all files), not from one guessed entry file.
            # Etherscan's outputSelection may leave out the AST Slither needs; crytic-compile's default has it.
            payload.setdefault("settings", {}).pop("outputSelection", None)
            standard_json = out_dir / "standard_input.json"
            standard_json.write_text(json.dumps(payload), encoding="utf-8")
            return str(standard_json)

    primary = out_dir / f"{contract.address}.sol"
    primary.write_text(source_code, encoding="utf-8")
    return str(primary)


def _split_params(params: str) -> list[str]:
    values: list[str] = []
    current: list[str] = []
    depth = 0
    for char in params:
        if char == "," and depth == 0:
            values.append("".join(current).strip())
            current = []
            continue
        if char in "([":
            depth += 1
        elif char in ")]" and depth > 0:
            depth -= 1
        current.append(char)
    tail = "".join(current).strip()
    if tail:
        values.append(tail)
    return values


def _param_type_from_signature_part(param: str) -> str:
    cleaned = " ".join(param.strip().split())
    cleaned = re.sub(r"\b(calldata|memory|storage)\b", "", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""

    parts = cleaned.split()
    if len(parts) == 1:
        return _normalize_type_alias(parts[0])
    if len(parts) >= 2 and parts[0] == "address" and parts[1] == "payable":
        return "address"
    return _normalize_type_alias(parts[0])


def _normalize_type_alias(value: str) -> str:
    match = re.match(r"^(u?int)(\d*)(.*)$", value)
    if match and not match.group(2):
        return f"{match.group(1)}256{match.group(3)}"
    return value


def _types_compatible(abi_type: str, target_type: str) -> bool:
    abi_type = _normalize_type_alias(abi_type)
    target_type = _normalize_type_alias(target_type)
    if abi_type == target_type:
        return True
    if target_type[:1].isupper():
        # user-defined types: structs are tuples, contracts and interfaces are addresses, enums are uint8
        array_suffix = re.search(r"(\[\d*\])*$", target_type).group(0)
        if abi_type in (f"tuple{array_suffix}", f"address{array_suffix}", f"uint8{array_suffix}"):
            return True
    return abi_type.endswith(target_type) or target_type.endswith(abi_type)


def _canonical_signature(signature: str) -> tuple[str, tuple[str, ...]] | None:
    value = " ".join((signature or "").strip().split())
    value = re.sub(r"^function\s+", "", value)
    value = re.sub(r"\s+(public|external|internal|private)\b.*$", "", value)
    value = re.sub(r"\s+returns?\s*\(.*$", "", value)
    match = re.match(r"^([A-Za-z_$][A-Za-z0-9_$]*)\s*\((.*)\)$", value)
    if not match:
        name = value.strip()
        if name and "(" not in name:
            return name, tuple()
        return None
    name, params = match.groups()
    return name, tuple(
        item
        for item in (_param_type_from_signature_part(param) for param in _split_params(params))
        if item
    )


def _function_matches_target(function_abi: dict, target_function: str) -> bool:
    contract_prefix = ""
    raw_target = target_function.strip()
    if "." in raw_target.split("(", 1)[0]:
        contract_prefix, raw_target = raw_target.split(".", 1)
        contract_prefix = contract_prefix.strip()

    if contract_prefix and function_abi.get("contractName") != contract_prefix:
        return False

    target = _canonical_signature(raw_target)
    if target is None:
        return False

    target_name, target_types = target
    if function_abi.get("name") != target_name:
        return False

    inputs = function_abi.get("inputs", []) or []
    abi_types = tuple(str(item.get("type", "")) for item in inputs)
    if not target_types:
        return True
    if len(abi_types) != len(target_types):
        return False
    return all(
        _types_compatible(abi_type, target_type)
        for abi_type, target_type in zip(abi_types, target_types, strict=True)
    )


class SlitherAgent:
    role = "SlitherAgent"

    def __init__(self, config: AppConfig):
        self.config = config

    def _build_targets(
        self,
        contract: OnchainContract,
        function_call_chain: dict[str, Any],
    ) -> list[TargetFunction]:
        abi_by_signature: dict[str, dict] = {}
        abi_by_contract_signature: dict[tuple[str, str], dict] = {}
        abi_by_name: dict[str, list[dict]] = {}
        for function in contract.public_functions:
            signature = _signature_from_abi(function)
            if signature:
                abi_by_signature[signature] = function
                contract_name = str(function.get("contractName") or "")
                if contract_name:
                    abi_by_contract_signature[(contract_name, signature)] = function
            abi_by_name.setdefault(function.get("name", ""), []).append(function)

        targets: list[TargetFunction] = []
        for item in function_call_chain.get("successful_functions", []):
            function_name = item.get("function_name") or ""
            if not function_name:
                continue
            target_signature = item.get("target_function") or ""
            target_contract = str(item.get("target_contract") or "")
            abi_item = (
                abi_by_contract_signature.get((target_contract, target_signature))
                if target_contract and target_signature
                else None
            )
            if abi_item is None:
                abi_item = abi_by_signature.get(target_signature)
            if abi_item is None:
                abi_candidates = abi_by_name.get(function_name, [])
                abi_item = abi_candidates[0] if abi_candidates else {"name": function_name, "inputs": []}
            targets.append(
                TargetFunction(
                    name=function_name,
                    signature=target_signature or _signature_from_abi(abi_item),
                    input_types=[entry.get("type", "") for entry in abi_item.get("inputs", [])],
                    return_types=[entry.get("type", "") for entry in abi_item.get("outputs", [])],
                    context_source=extract_function_source_code(item),
                    target_source=item.get("target_source") or extract_function_source_code(item),
                    raw_context=item,
                )
            )
        return targets

    def run_with_analysis(
        self,
        contract: OnchainContract,
        target_function: str | None = None,
    ) -> tuple[list[TargetFunction], dict[str, Any], Any]:
        public_functions = contract.public_functions
        if not public_functions and contract.local_source_path:
            LOGGER.info(
                "SlitherAgent 枚举本地 public/external 写函数: address=%s source=%s",
                contract.address,
                contract.local_source_path,
            )
            public_functions = get_public_write_functions(
                contract.local_source_path,
                self.config.etherscan_api_key,
                solc_version=contract.compiler_version,
            )
        if target_function:
            matched_functions = [
                function
                for function in public_functions
                if _function_matches_target(function, target_function)
            ]
            if not matched_functions:
                available = ", ".join(_signature_from_abi(function) for function in public_functions[:20])
                raise RuntimeError(
                    "目标漏洞函数未在 ABI public/write 函数中找到: "
                    f"target={target_function}; available_first_20={available}"
                )
            public_functions = matched_functions

        function_info_list = [
            {
                "function_name": function.get("name", ""),
                "function_inputs": function.get("inputs", []),
                "contract_name": function.get("contractName", ""),
            }
            for function in public_functions
            if function.get("name")
        ]
        LOGGER.info(
            "SlitherAgent 开始: address=%s candidate_public_functions=%s target_function=%s",
            contract.address,
            len(function_info_list),
            target_function or "all",
        )
        if not function_info_list:
            return [], {"successful_functions": []}, None

        contract_ref = contract.local_source_path or _slither_contract_ref(contract.chain, contract.address)
        slither_obj = None
        # A solc standard-json input already carries every source and remapping: extract from it, not file by file
        if (
            contract.local_source_path
            and not contract.local_source_path.endswith(".json")
            and any(function.get("sourcePath") for function in public_functions)
        ):
            successful_functions: list[dict[str, Any]] = []
            not_found_functions: list[dict[str, Any]] = []
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for function in public_functions:
                grouped[str(function.get("sourcePath") or contract.local_source_path)].append(function)
            for source_path, source_functions in grouped.items():
                source_function_info_list = [
                    {
                        "function_name": function.get("name", ""),
                        "function_inputs": function.get("inputs", []),
                        "contract_name": function.get("contractName", ""),
                    }
                    for function in source_functions
                    if function.get("name")
                ]
                partial_call_chain, partial_slither_obj = get_function_call_chain(
                    source_path,
                    self.config.etherscan_api_key,
                    source_function_info_list,
                    solc_version=contract.compiler_version,
                )
                if (
                    isinstance(partial_call_chain, dict)
                    and "successful_functions" in partial_call_chain
                ):
                    successful_functions.extend(partial_call_chain.get("successful_functions", []))
                    not_found_functions.extend(partial_call_chain.get("not_found_functions", []))
                    slither_obj = slither_obj or partial_slither_obj
                else:
                    not_found_functions.extend(
                        {
                            "function_name": item.get("function_name", ""),
                            "function_inputs": item.get("function_inputs", []),
                            "error": partial_call_chain.get("error", "Slither 调用链提取失败")
                            if isinstance(partial_call_chain, dict)
                            else str(partial_call_chain),
                        }
                        for item in source_function_info_list
                    )
            function_call_chain = {
                "contract_address": contract_ref,
                "successful_functions": successful_functions,
                "not_found_functions": not_found_functions,
                "total_functions_requested": len(function_info_list),
                "successful_count": len(successful_functions),
                "not_found_count": len(not_found_functions),
            }
        else:
            function_call_chain, slither_obj = get_function_call_chain(
                contract_ref,
                self.config.etherscan_api_key,
                function_info_list,
                solc_version=contract.compiler_version if contract.local_source_path else None,
            )
        if (
            isinstance(function_call_chain, dict)
            and "successful_functions" not in function_call_chain
            and contract.source_code
        ):
            local_ref = _write_source_cache(
                contract,
                self.config.repo_root / "crytic-export" / "logicscan-sources",
            )
            if local_ref:
                LOGGER.info(
                    "SlitherAgent 在线解析失败，尝试本地源码解析: address=%s source=%s error=%s",
                    contract.address,
                    local_ref,
                    function_call_chain.get("error"),
                )
                function_call_chain, slither_obj = get_function_call_chain(
                    local_ref,
                    self.config.etherscan_api_key,
                    function_info_list,
                    solc_version=contract.compiler_version,
                )
        if not isinstance(function_call_chain, dict) or "successful_functions" not in function_call_chain:
            raise RuntimeError(f"Slither 调用链提取失败: {function_call_chain}")
        effective_contract = (
            replace(contract, public_functions=public_functions)
            if public_functions is not contract.public_functions
            else contract
        )
        targets = self._build_targets(effective_contract, function_call_chain)
        LOGGER.info(
            "SlitherAgent 完成: address=%s successful_functions=%s failed_functions=%s",
            contract.address,
            len(targets),
            len(function_info_list) - len(targets),
        )
        return targets, function_call_chain, slither_obj

    def run(
        self,
        contract: OnchainContract,
        target_function: str | None = None,
    ) -> list[TargetFunction]:
        targets, _, _ = self.run_with_analysis(
            contract,
            target_function=target_function,
        )
        return targets
