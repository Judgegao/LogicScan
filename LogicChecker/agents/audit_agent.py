from __future__ import annotations

import logging
import re

from ..config import AppConfig
from ..runtime.metrics import record_api_usage
from ..runtime.models import FunctionAuditResult, FunctionDescription, OnchainContract, TargetFunction, TemplateMatch
from ..runtime.prompt_loader import PromptLoader


LOGGER = logging.getLogger("logicscan.audit")


class AuditAgent:
    role = "AuditAgent"

    def __init__(self, config: AppConfig, prompts: PromptLoader):
        self.config = config
        self.prompts = prompts

    def _is_deepseek_api(self) -> bool:
        return "api.deepseek.com" in self.config.openai_base_url.lower()

    def _format_matches(self, matches: list[TemplateMatch], with_dsl: bool = True) -> str:
        if not matches:
            return "(No similar business-template code was retrieved.)"

        parts: list[str] = []
        for index, match in enumerate(matches, start=1):
            parts.append(
                "\n".join(
                    [
                        f"## Template T{index}",
                        f"- function_name: {match.function_name}",
                        f"- solidity_version: {match.compiler_version or 'unknown'}",
                        *([f"- dsl_rules: {match.dsl or ''}"] if with_dsl else []),
                        "",
                        "```solidity",
                        match.source_code,
                        "```",
                    ]
                ).strip()
            )
        return "\n\n".join(parts)

    @staticmethod
    def _parse_marked_verdict(text: str, marker: str) -> str:
        """The last `<marker>: VULNERABLE | NOT_VULNERABLE | UNCERTAIN` line, lowercased; "unknown" if there is none."""
        for line in reversed(text.splitlines()):
            match = re.match(
                rf"\W*{marker}\W*\s*(NOT_VULNERABLE|VULNERABLE|UNCERTAIN)\b", line.strip(), re.IGNORECASE
            )
            if match:
                return match.group(1).lower()
        return "unknown"

    def _parse_confirm_verdict(self, confirm_result: str) -> str:
        for raw_line in confirm_result.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            normalized = re.sub(r"\s+", "", line)
            normalized = re.sub(r"^\d+[.、)]", "", normalized)
            normalized_lower = normalized.lower()
            if normalized.startswith("复核结论:") or normalized.startswith("复核结论："):
                value = normalized.split(":", 1)[1] if ":" in normalized else normalized.split("：", 1)[1]
                if value == "正确":
                    return "confirmed"
                if value in {"误报", "不确定"}:
                    return "needs_revision"
            if normalized_lower.startswith("reviewconclusion:"):
                value = normalized_lower.split(":", 1)[1]
                if value == "correct":
                    return "confirmed"
                if value in {"false_positive", "falsepositive", "uncertain"}:
                    return "needs_revision"
            if normalized.startswith("结论:") or normalized.startswith("结论："):
                value = normalized.split(":", 1)[1] if ":" in normalized else normalized.split("：", 1)[1]
                if value == "正确":
                    return "confirmed"
                if value in {"误报", "不确定"}:
                    return "needs_revision"
            if normalized_lower.startswith("conclusion:"):
                value = normalized_lower.split(":", 1)[1]
                if value == "correct":
                    return "confirmed"
                if value in {"false_positive", "falsepositive", "uncertain"}:
                    return "needs_revision"

        stripped = confirm_result.strip()
        if stripped.startswith("是") or stripped.lower().startswith("correct"):
            return "confirmed"
        return "needs_revision"

    def run(
        self,
        contract: OnchainContract,
        function: TargetFunction,
        description: FunctionDescription,
        matches: list[TemplateMatch],
    ) -> FunctionAuditResult:
        if not self.config.openai_api_key:
            raise RuntimeError("缺少 OPENAI_API_KEY，无法执行审计")

        try:
            from openai import OpenAI  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise RuntimeError("缺少 openai 依赖，无法执行审计") from exc

        LOGGER.info(
            "AuditAgent 开始: address=%s function=%s audit_model=%s confirm_model=%s matches=%s",
            contract.address,
            function.name,
            self.config.audit_model,
            self.config.audit_confirm_model,
            len(matches),
        )
        client = OpenAI(
            base_url=self.config.openai_base_url,
            api_key=self.config.openai_api_key,
        )
        system_prompt = self.prompts.read("system_prompt.txt")
        # v2 and later: one audit call (prompt.txt), then a review call that confirms or rejects its findings.
        # v1: rules from the templates first (prompt1.txt), then the audit (prompt2.txt), then the review.
        single_round = (self.prompts.config.base_dir / "prompt.txt").is_file()
        confirm_system_prompt = self.prompts.read("confirm_system_prompt.txt")
        confirm_prompt_template = self.prompts.read("confirm_prompt.txt")
        correct_code = self._format_matches(matches, with_dsl=not single_round)

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        conversation: list[str] = []

        def completion_text(*, model: str, component: str, messages_payload: list[dict[str, str]]) -> str:
            extra_body: dict[str, object] = {}
            if self._is_deepseek_api() and self.config.audit_thinking_enabled:
                extra_body["thinking"] = {"type": "enabled"}

            kwargs: dict[str, object] = {
                "model": model,
                "messages": messages_payload,
                "stream": self.config.audit_stream,
            }
            if self.config.audit_reasoning_effort:
                kwargs["reasoning_effort"] = self.config.audit_reasoning_effort
            if extra_body:
                kwargs["extra_body"] = extra_body
            if self.config.audit_stream:
                kwargs["stream_options"] = {"include_usage": True}

            completion = client.chat.completions.create(**kwargs)
            if not self.config.audit_stream:
                record_api_usage(
                    component=component,
                    model=model,
                    usage=getattr(completion, "usage", None),
                )
                return completion.choices[0].message.content or ""

            content_parts: list[str] = []
            fallback_parts: list[str] = []
            stream_usage = None
            for chunk in completion:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    stream_usage = usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue
                content = getattr(delta, "content", None)
                if content:
                    content_parts.append(content)
                    continue
                fallback_content = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if fallback_content:
                    fallback_parts.append(fallback_content)
            record_api_usage(component=component, model=model, usage=stream_usage)
            return "".join(content_parts) or "".join(fallback_parts)

        def send_message(content: str) -> str:
            conversation.append(f"## 用户\n\n{content}")
            messages.append({"role": "user", "content": content})
            LOGGER.debug(
                "AuditAgent LLM 请求完整提示词: address=%s function=%s model=%s system_prompt=\n%s\nuser_prompt=\n%s",
                contract.address,
                function.name,
                self.config.audit_model,
                system_prompt,
                content,
            )
            reply = completion_text(
                model=self.config.audit_model,
                component="audit",
                messages_payload=messages,
            )
            LOGGER.debug(
                "AuditAgent LLM 完整输出: address=%s function=%s model=%s output=\n%s",
                contract.address,
                function.name,
                self.config.audit_model,
                reply,
            )
            messages.append({"role": "assistant", "content": reply})
            conversation.append(f"## 助手\n\n{reply}")
            return reply

        def run_confirm(audit_report: str, *, label: str) -> tuple[str, str]:
            confirm_prompt = confirm_prompt_template.format(
                category=contract.category or "unknown",
                compiler_version=contract.compiler_version or "unknown",
                target_function_source_code=function.context_source,
                rule_summary=reply1,
                templates=correct_code,
                audit_report=audit_report,
            )
            LOGGER.debug(
                "AuditAgent 复核模型完整提示词: address=%s function=%s model=%s label=%s system_prompt=\n%s\nuser_prompt=\n%s",
                contract.address,
                function.name,
                self.config.audit_confirm_model,
                label,
                confirm_system_prompt,
                confirm_prompt,
            )
            confirm_result = completion_text(
                model=self.config.audit_confirm_model,
                component="audit_confirm",
                messages_payload=[
                    {"role": "system", "content": confirm_system_prompt},
                    {"role": "user", "content": confirm_prompt},
                ],
            )
            LOGGER.debug(
                "AuditAgent 复核模型完整输出: address=%s function=%s model=%s label=%s output=\n%s",
                contract.address,
                function.name,
                self.config.audit_confirm_model,
                label,
                confirm_result,
            )
            conversation.append(f"## {label}\n\n{confirm_result}")
            return confirm_result, self._parse_confirm_verdict(confirm_result)

        if single_round:
            reply1 = send_message(
                self.prompts.read("prompt.txt").format(
                    target_description=description.description,
                    compiler_version=contract.compiler_version or "unknown",
                    target_function_source_code=function.context_source,
                    templates=correct_code,
                )
            )
            final_reply = reply1
            verdict = self._parse_marked_verdict(reply1, "VERDICT")
            LOGGER.info("AuditAgent 审计结论: function=%s verdict=%s", function.name, verdict)
            if verdict != "not_vulnerable":  # the review only confirms or rejects findings
                confirm_result, _ = run_confirm(reply1, label="确认模型（复核）")
                verdict = self._parse_marked_verdict(confirm_result, "FINAL")
                # the model sometimes omits FINAL; per the confirm rules any confirmed finding means VULNERABLE
                if verdict == "unknown" and re.search(r"^\W*F\d+\W*\s*confirmed\b", confirm_result, re.I | re.M):
                    verdict = "vulnerable"
        else:
            reply1 = send_message(self.prompts.read("prompt1.txt").format(correct_code=correct_code))
            reply2 = send_message(
                self.prompts.read("prompt2.txt").format(
                    category=contract.category or "unknown",
                    compiler_version=contract.compiler_version or "unknown",
                    target_function_source_code=function.context_source,
                )
            )
            confirm_result, verdict = run_confirm(reply2, label="确认模型（初次复核）")
            final_reply = reply2
        LOGGER.info(
            "AuditAgent 完成: function=%s verdict=%s",
            function.name,
            verdict,
        )

        report_markdown = "\n\n".join(
            [
                "# Function Audit Report",
                "\n".join(
                    [
                        f"- chain: {contract.chain}",
                        f"- contract_address: {contract.address}",
                        f"- function_name: {function.name}",
                        f"- function_signature: {function.signature}",
                        f"- category: {contract.category or ''}",
                        f"- description: {description.description}",
                        f"- verdict: {verdict}",
                    ]
                ),
                "## Target Function",
                f"```solidity\n{function.context_source}\n```",
                "## Template Matches",
                correct_code,
                "## Final Analysis",
                final_reply,
            ]
        ).strip()

        trace_markdown = "\n\n".join(
            [
                report_markdown,
                "## Conversation",
                "\n\n".join(conversation),
            ]
        ).strip()

        return FunctionAuditResult(
            function_name=function.name,
            description=description.description,
            matches=matches,
            verdict=verdict,
            report_markdown=report_markdown,
            trace_markdown=trace_markdown,
        )
