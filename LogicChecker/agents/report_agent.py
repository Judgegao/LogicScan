from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

from ..config import AppConfig
from ..runtime.models import FunctionAuditResult, OnchainContract


LOGGER = logging.getLogger("logicscan.report")


def _sanitize_filename(value: str) -> str:
    sanitized = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    return sanitized or "function"


class ReportAgent:
    role = "ReportAgent"

    def __init__(self, config: AppConfig):
        self.config = config

    def run(self, contract: OnchainContract, result: FunctionAuditResult) -> tuple[Path, Path]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = self.config.reports.base_dir / contract.chain / contract.address
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / f"{_sanitize_filename(result.function_name)}__{timestamp}"
        report_path = Path(f"{stem}__report.md")
        trace_path = Path(f"{stem}__trace.md")
        report_path.write_text(result.report_markdown, encoding="utf-8")
        trace_path.write_text(result.trace_markdown, encoding="utf-8")
        LOGGER.info(
            "ReportAgent 完成: function=%s report=%s trace=%s",
            result.function_name,
            report_path,
            trace_path,
        )
        return report_path, trace_path
