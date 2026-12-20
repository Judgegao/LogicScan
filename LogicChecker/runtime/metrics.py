from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ApiTokenUsage:
    component: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None


class RunMetrics:
    def __init__(self) -> None:
        self.api_token_usages: list[ApiTokenUsage] = []
        self.analyzed_functions = 0
        self.analyzed_code_lines = 0
        self.analyzed_nonempty_code_lines = 0

    def record_api_usage(self, *, component: str, model: str, usage: Any) -> None:
        if usage is None:
            return

        if hasattr(usage, "model_dump"):
            payload = usage.model_dump()
        elif isinstance(usage, dict):
            payload = usage
        else:
            payload = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }

        completion_details = payload.get("completion_tokens_details") or {}
        prompt_details = payload.get("prompt_tokens_details") or {}
        self.api_token_usages.append(
            ApiTokenUsage(
                component=component,
                model=model,
                prompt_tokens=int(payload.get("prompt_tokens") or 0),
                completion_tokens=int(payload.get("completion_tokens") or 0),
                total_tokens=int(payload.get("total_tokens") or 0),
                reasoning_tokens=_optional_int(completion_details.get("reasoning_tokens")),
                cached_tokens=_optional_int(prompt_details.get("cached_tokens")),
            )
        )

    def record_analyzed_code(self, source: str) -> None:
        lines = source.splitlines()
        self.analyzed_functions += 1
        self.analyzed_code_lines += len(lines)
        self.analyzed_nonempty_code_lines += sum(1 for line in lines if line.strip())

    def summary(self) -> dict[str, Any]:
        prompt_tokens = sum(item.prompt_tokens for item in self.api_token_usages)
        completion_tokens = sum(item.completion_tokens for item in self.api_token_usages)
        total_tokens = sum(item.total_tokens for item in self.api_token_usages)
        reasoning_tokens = sum(item.reasoning_tokens or 0 for item in self.api_token_usages)
        cached_tokens = sum(item.cached_tokens or 0 for item in self.api_token_usages)
        by_component: dict[str, dict[str, int]] = {}
        for item in self.api_token_usages:
            bucket = by_component.setdefault(
                item.component,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += item.prompt_tokens
            bucket["completion_tokens"] += item.completion_tokens
            bucket["total_tokens"] += item.total_tokens

        return {
            "api_calls": len(self.api_token_usages),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cached_tokens": cached_tokens,
            "by_component": by_component,
            "analyzed_functions": self.analyzed_functions,
            "analyzed_code_lines": self.analyzed_code_lines,
            "analyzed_nonempty_code_lines": self.analyzed_nonempty_code_lines,
            "events": [asdict(item) for item in self.api_token_usages],
        }


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


RUN_METRICS = RunMetrics()


def record_api_usage(*, component: str, model: str, usage: Any) -> None:
    RUN_METRICS.record_api_usage(component=component, model=model, usage=usage)


def record_analyzed_code(source: str) -> None:
    RUN_METRICS.record_analyzed_code(source)


def metrics_summary() -> dict[str, Any]:
    return RUN_METRICS.summary()
