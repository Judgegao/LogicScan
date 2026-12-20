from __future__ import annotations

import json
from pathlib import Path

from .models import TemplateMatch


def load_retrieval_results(input_path: Path) -> list[tuple[str, list[TemplateMatch]]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    raw_functions = payload.get("functions", []) if isinstance(payload, dict) else payload
    results: list[tuple[str, list[TemplateMatch]]] = []
    for item in raw_functions:
        function_name = str(item.get("function_name", ""))
        if not function_name:
            continue
        matches: list[TemplateMatch] = []
        for raw_match in item.get("matches", []):
            retrieval_score = raw_match.get("retrieval_score", raw_match.get("score", 0.0))
            matches.append(
                TemplateMatch(
                    id=int(raw_match["id"]),
                    category=str(raw_match.get("category", "")),
                    contract_address=str(raw_match.get("contract_address", "")),
                    function_name=str(raw_match.get("function_name", "")),
                    logic_description=str(raw_match.get("logic_description", "")),
                    dsl=str(raw_match.get("dsl", "")) or None,
                    source_file=None,
                    source_code=str(raw_match.get("function_source_code", "")),
                    description=str(raw_match.get("description", "")) or None,
                    score=float(raw_match.get("score", retrieval_score)),
                    retrieval_score=float(retrieval_score),
                    coarse_rank=(
                        int(raw_match["coarse_rank"]) if raw_match.get("coarse_rank") is not None else None
                    ),
                )
            )
        results.append((function_name, matches))
    return results
