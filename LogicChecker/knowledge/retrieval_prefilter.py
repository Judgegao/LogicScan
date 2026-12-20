from __future__ import annotations

from dataclasses import dataclass
import re

from ..runtime.models import TargetFunction, TemplateMatch


PREFILTER_MODE = "function_signature_types"


@dataclass(frozen=True)
class ParameterPrefilterResult:
    matches: list[TemplateMatch]
    bucket: str
    target_exact: list[str]
    target_loose: list[str]
    target_return_exact: list[str]
    target_return_loose: list[str]


def _collapse_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def extract_signature_snippet(source_code: str) -> str:
    start = source_code.find("function")
    if start < 0:
        first_line = source_code.strip().splitlines()[0] if source_code.strip() else ""
        return _collapse_whitespace(first_line)

    boundary_candidates = [idx for idx in (source_code.find("{", start), source_code.find(";", start)) if idx >= 0]
    end = min(boundary_candidates) if boundary_candidates else len(source_code)
    return _collapse_whitespace(source_code[start:end])


def _extract_first_parameter_list(source_code: str) -> str | None:
    start = source_code.find("function")
    if start < 0:
        return None
    open_paren = source_code.find("(", start)
    if open_paren < 0:
        return None

    depth = 0
    for index in range(open_paren, len(source_code)):
        char = source_code[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return source_code[open_paren + 1:index]
    return None


def _find_matching_close(value: str, open_index: int) -> int:
    depth = 0
    for index in range(open_index, len(value)):
        char = value[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _find_function_header_end(source_code: str, search_start: int) -> int:
    boundary_candidates = [
        idx
        for idx in (source_code.find("{", search_start), source_code.find(";", search_start))
        if idx >= 0
    ]
    return min(boundary_candidates) if boundary_candidates else len(source_code)


def _extract_first_returns_list(source_code: str) -> str | None:
    start = source_code.find("function")
    if start < 0:
        return None
    open_paren = source_code.find("(", start)
    if open_paren < 0:
        return None
    close_paren = _find_matching_close(source_code, open_paren)
    if close_paren < 0:
        return None

    header_end = _find_function_header_end(source_code, close_paren + 1)
    header_tail = source_code[close_paren + 1:header_end]
    match = re.search(r"\breturns\s*\(", header_tail)
    if not match:
        return None

    returns_open = close_paren + 1 + match.end() - 1
    returns_close = _find_matching_close(source_code, returns_open)
    if returns_close < 0 or returns_close > header_end:
        return None
    return source_code[returns_open + 1:returns_close]


def _split_top_level_params(param_list: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth_paren = 0
    depth_bracket = 0

    for char in param_list:
        if char == "," and depth_paren == 0 and depth_bracket == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            continue
        if char == "(":
            depth_paren += 1
        elif char == ")":
            depth_paren -= 1
        elif char == "[":
            depth_bracket += 1
        elif char == "]":
            depth_bracket -= 1
        current.append(char)

    part = "".join(current).strip()
    if part:
        parts.append(part)
    return parts


def _looks_like_identifier(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))


def _extract_param_type(param: str) -> str:
    candidate = _collapse_whitespace(param)
    if not candidate:
        return ""

    if candidate.startswith("("):
        depth = 0
        close_index = -1
        for index, char in enumerate(candidate):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_index = index
                    break
        if close_index >= 0:
            suffix = candidate[close_index + 1:].strip()
            array_suffix = "".join(re.findall(r"\[[^\]]*\]", suffix))
            return f"tuple{array_suffix}"
        return "tuple"

    tokens = candidate.split(" ")
    if len(tokens) == 1:
        return tokens[0]

    last_token = tokens[-1]
    if _looks_like_identifier(last_token) and last_token not in {"memory", "calldata", "storage", "payable"}:
        tokens = tokens[:-1]
    return _collapse_whitespace(" ".join(tokens))


def extract_param_types_from_source(source_code: str) -> list[str]:
    param_list = _extract_first_parameter_list(source_code)
    if param_list is None:
        return []
    if not param_list.strip():
        return []
    return [_extract_param_type(part) for part in _split_top_level_params(param_list)]


def extract_return_types_from_source(source_code: str) -> list[str]:
    return_list = _extract_first_returns_list(source_code)
    if return_list is None:
        return []
    if not return_list.strip():
        return []
    return [_extract_param_type(part) for part in _split_top_level_params(return_list)]


def normalize_param_type_loose(param_type: str) -> str:
    value = _collapse_whitespace(param_type)
    if not value:
        return ""

    value = re.sub(r"\b(memory|calldata|storage)\b", "", value)
    value = _collapse_whitespace(value)
    value = re.sub(r"\baddress\s+payable\b", "address", value)

    array_suffix = "".join(re.findall(r"\[[^\]]*\]", value))
    base = re.sub(r"\[[^\]]*\]", "", value).strip()

    if re.fullmatch(r"uint\d*", base):
        base = "uint"
    elif re.fullmatch(r"int\d*", base):
        base = "int"

    return f"{base}{array_suffix}"


def _normalize_raw_param_type(param_type: str) -> str:
    value = _collapse_whitespace(param_type)
    value = re.sub(r"\s*\[\s*", "[", value)
    value = re.sub(r"\s*\]\s*", "]", value)
    return value


def apply_parameter_prefilter(
    function: TargetFunction,
    candidates: list[TemplateMatch],
) -> ParameterPrefilterResult:
    target_exact = [_normalize_raw_param_type(param_type) for param_type in function.input_types]
    target_loose = [normalize_param_type_loose(param_type) for param_type in target_exact]
    target_return_types = function.return_types or extract_return_types_from_source(
        function.target_source or function.context_source
    )
    target_return_exact = [_normalize_raw_param_type(param_type) for param_type in target_return_types]
    target_return_loose = [normalize_param_type_loose(param_type) for param_type in target_return_exact]

    strict_matches: list[TemplateMatch] = []
    loose_matches: list[TemplateMatch] = []

    for candidate in candidates:
        candidate_exact = [_normalize_raw_param_type(param_type) for param_type in extract_param_types_from_source(candidate.source_code)]
        candidate_return_exact = [
            _normalize_raw_param_type(param_type)
            for param_type in extract_return_types_from_source(candidate.source_code)
        ]
        if len(candidate_exact) != len(target_exact):
            continue
        if len(candidate_return_exact) != len(target_return_exact):
            continue
        if candidate_exact == target_exact and candidate_return_exact == target_return_exact:
            strict_matches.append(candidate)
            continue
        candidate_loose = [normalize_param_type_loose(param_type) for param_type in candidate_exact]
        candidate_return_loose = [
            normalize_param_type_loose(param_type) for param_type in candidate_return_exact
        ]
        if candidate_loose == target_loose and candidate_return_loose == target_return_loose:
            loose_matches.append(candidate)

    if strict_matches:
        return ParameterPrefilterResult(
            matches=strict_matches,
            bucket="strict",
            target_exact=target_exact,
            target_loose=target_loose,
            target_return_exact=target_return_exact,
            target_return_loose=target_return_loose,
        )
    if loose_matches:
        return ParameterPrefilterResult(
            matches=loose_matches,
            bucket="loose",
            target_exact=target_exact,
            target_loose=target_loose,
            target_return_exact=target_return_exact,
            target_return_loose=target_return_loose,
        )
    return ParameterPrefilterResult(
        matches=[],
        bucket="none",
        target_exact=target_exact,
        target_loose=target_loose,
        target_return_exact=target_return_exact,
        target_return_loose=target_return_loose,
    )
