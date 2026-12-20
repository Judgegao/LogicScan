from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OnchainContract:
    chain: str
    chain_id: int | None
    address: str
    category: str | None
    compiler_version: str | None
    abi: list[dict[str, Any]]
    source_code: str
    public_functions: list[dict[str, Any]]
    local_source_path: str | None = None


@dataclass(frozen=True)
class TargetFunction:
    name: str
    signature: str
    input_types: list[str]
    return_types: list[str]
    context_source: str
    target_source: str
    raw_context: dict[str, Any]


@dataclass(frozen=True)
class FunctionDescription:
    function_name: str
    description: str


@dataclass(frozen=True)
class TemplateMatch:
    id: int
    category: str
    contract_address: str
    function_name: str
    logic_description: str
    dsl: str | None
    source_file: str | None
    source_code: str
    score: float
    description: str | None = None
    compiler_version: str | None = None
    function_index: int | None = None
    retrieval_score: float | None = None
    coarse_rank: int | None = None


@dataclass(frozen=True)
class RetrievalResult:
    matches: list[TemplateMatch]
    final_top_k: int
    prefilter_mode: str
    prefilter_bucket: str
    min_similarity: float | None = None


@dataclass(frozen=True)
class FunctionInspection:
    function: TargetFunction
    description: FunctionDescription
    matches: list[TemplateMatch]


@dataclass(frozen=True)
class FunctionAuditResult:
    function_name: str
    description: str
    matches: list[TemplateMatch]
    verdict: str
    report_markdown: str
    trace_markdown: str
    report_path: Path | None = None
    trace_path: Path | None = None


@dataclass(frozen=True)
class AddressInspectionResult:
    contract: OnchainContract
    inspections: list[FunctionInspection]


@dataclass(frozen=True)
class AddressAuditResult:
    contract: OnchainContract
    reports: list[FunctionAuditResult]
