#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
On-chain contract function analysis tool
=======================================

Combines the capabilities from `extract_cfg.py` and `slither_var.py` to:

1. Fetch the contract with Slither from a contract address and function metadata,
   then build the full call chain for the target function.
2. Collect all state-variable writes in functions and modifiers involved in the call chain.
3. Return each written variable and the source code of the function that writes it for further security analysis.

Usage example:

```bash
python -m LogicChecker.analyze_contract \
    --platform bsc \
    --contract 0x810f4C6AE97BCC66DA5Ae6383CC31BD3670f6d13 \
    --function claimStuckETH \
    --api-key YOUR_ETHERSCAN_KEY
```

Arguments:
- `--platform`    Chain platform prefix, such as eth, bsc, or polygon. Defaults to eth.
- `--contract`    Target contract address. Required.
- `--function`    Target function name. Required.
- `--inputs`      Optional comma-separated function parameter type list, such as `uint256,address`.
- `--api-key`     Etherscan API key. Falls back to the `ETHERSCAN_API_KEY` environment variable.
- `--json`        Write the output to the given JSON file path. Defaults to stdout.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from slither.slithir.operations import InternalCall

from .config import load_config
from .extract_cfg import (
    _collect_external_calls,
    _function_source_with_fallback,
    _safe_source,
    get_function_call_chain,
)

def _normalize_identifier(value: Any) -> Optional[str]:
    """Normalize Slither signatures or names into string keys, including list and tuple values."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        for item in value:
            normalized = _normalize_identifier(item)
            if normalized:
                return normalized
        return None
    return str(value)


def build_signature_map(slither_obj) -> Dict[str, List[Tuple[Any, bool]]]:
    """Build a mapping from function signatures to contract declarations and implementations."""
    signature_map: Dict[str, List[Tuple[Any, bool]]] = {}
    for contract in getattr(slither_obj, "contracts", []):
        for fn in getattr(contract, "functions_declared", []) or []:
            sig = getattr(fn, "full_name", "")
            if not sig:
                continue
            signature_map.setdefault(sig, []).append((contract, getattr(fn, "is_implemented", False)))
        for fn in getattr(contract, "functions", []) or []:
            sig = getattr(fn, "full_name", "")
            if not sig:
                continue
            signature_map.setdefault(sig, []).append((contract, getattr(fn, "is_implemented", False)))
        for mod in getattr(contract, "modifiers", []) or []:
            sig = getattr(mod, "full_name", "") or f"{contract.name}.{getattr(mod, 'name', '<modifier>')}"
            signature_map.setdefault(sig, []).append((contract, True))
    return signature_map


def build_function_lookup(slither_obj) -> Dict[str, Dict[Any, Any]]:
    """Build lookup indexes for function and modifier objects."""
    by_signature: Dict[str, Any] = {}
    by_contract_signature: Dict[Tuple[str, str], Any] = {}
    by_fullname: Dict[str, Any] = {}
    for contract in getattr(slither_obj, "contracts", []):
        contract_name = _normalize_identifier(getattr(contract, "name", None)) or ""
        for fn in getattr(contract, "functions", []) or []:
            sig = _normalize_identifier(getattr(fn, "full_name", None)) or ""
            signature = _normalize_identifier(getattr(fn, "signature", None))
            if getattr(fn, "is_implemented", False):
                if signature:
                    by_signature.setdefault(signature, fn)
                    if contract_name:
                        by_contract_signature.setdefault((contract_name, signature), fn)
                if sig and sig not in by_signature:
                    by_signature[sig] = fn
                if sig:
                    by_fullname.setdefault(sig, fn)
                if contract_name and sig:
                    by_contract_signature.setdefault((contract_name, sig), fn)
        for mod in getattr(contract, "modifiers", []) or []:
            sig = _normalize_identifier(getattr(mod, "full_name", None))
            if not sig:
                sig = f"{contract_name}.{_normalize_identifier(getattr(mod, 'name', '<modifier>'))}"
            signature = _normalize_identifier(getattr(mod, "signature", None))
            if sig:
                by_fullname.setdefault(sig, mod)
            if signature:
                by_signature.setdefault(signature, mod)
                if contract_name:
                    by_contract_signature.setdefault((contract_name, signature), mod)
            if contract_name and sig:
                by_contract_signature.setdefault((contract_name, sig), mod)
    return {
        "by_signature": by_signature,
        "by_contract_signature": by_contract_signature,
        "by_fullname": by_fullname,
    }


def build_modifier_lookup(slither_obj) -> Dict[str, Any]:
    """Build a mapping from modifier identifiers to modifier objects."""
    lookup: Dict[str, Any] = {}
    for contract in getattr(slither_obj, "contracts", []):
        for mod in getattr(contract, "modifiers", []) or []:
            key = getattr(mod, "full_name", "") or f"{contract.name}.{getattr(mod, 'name', '<modifier>')}"
            lookup[key] = mod
    return lookup


def collect_reachable_functions(function_obj) -> Tuple[Set[Any], Set[Any]]:
    """Recursively collect all internal functions and modifiers reachable from the target function."""
    reachable_functions: Set[Any] = set()
    reachable_modifiers: Set[Any] = set()

    def dfs_function(fn):
        if fn in reachable_functions:
            return
        reachable_functions.add(fn)

        for mod in getattr(fn, "modifiers", []) or []:
            dfs_modifier(mod)

        for ir in getattr(fn, "internal_calls", []) or []:
            if isinstance(ir, InternalCall):
                callee = getattr(ir, "function", None)
                if callee is not None:
                    dfs_function(callee)

    def dfs_modifier(mod):
        if mod in reachable_modifiers:
            return
        reachable_modifiers.add(mod)

        for ir in getattr(mod, "internal_calls", []) or []:
            if isinstance(ir, InternalCall):
                callee = getattr(ir, "function", None)
                if callee is not None:
                    dfs_function(callee)

    dfs_function(function_obj)
    return reachable_functions, reachable_modifiers


def gather_variable_writers(
    slither_obj,
    target_functions: Iterable[Any],
    target_modifiers: Iterable[Any],
) -> List[Dict[str, Any]]:
    """Collect variable writes involved in the call chain and the source code of their writers."""
    target_variables: Set[Tuple[str, str]] = set()
    variable_definitions: Dict[Tuple[str, str], Optional[str]] = {}

    def _register_variable(var_obj, fallback_contract=""):
        contract_name = getattr(getattr(var_obj, "contract", None), "name", fallback_contract)
        var_name = getattr(var_obj, "name", None)
        if not contract_name or not var_name:
            return
        key = (contract_name, var_name)
        if key not in target_variables:
            target_variables.add(key)
            variable_definitions[key] = _safe_source(var_obj)

    for fn in target_functions:
        for var in getattr(fn, "state_variables_written", []) or []:
            _register_variable(var, getattr(getattr(fn, "contract", None), "name", ""))

    for mod in target_modifiers:
        for var in getattr(mod, "state_variables_written", []) or []:
            _register_variable(var, getattr(getattr(mod, "contract", None), "name", ""))

    if not target_variables:
        return []

    signature_map = build_signature_map(slither_obj)

    variable_writers: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def register_writer(var_key: Tuple[str, str], writer_obj: Any):
        entry = variable_writers.setdefault(
            var_key,
            {
                "contract": var_key[0],
                "variable": var_key[1],
                "declaration_source": variable_definitions.get(var_key),
                "writers": [],
            },
        )
        cls_name = writer_obj.__class__.__name__.lower()
        if "function" in cls_name:
            callable_type = "function"
        elif "modifier" in cls_name:
            callable_type = "modifier"
        else:
            callable_type = cls_name
        signature = getattr(writer_obj, "full_name", "") or f"{entry['contract']}.{getattr(writer_obj, 'name', '<callable>')}"
        existing = {w["signature"] for w in entry["writers"]}
        if signature in existing:
            return
        if callable_type == "modifier":
            source_code = _safe_source(writer_obj)
        else:
            source_code = _function_source_with_fallback(writer_obj, signature_map)
        entry["writers"].append(
            {
                "signature": signature,
                "type": callable_type,
                "contract": getattr(getattr(writer_obj, "contract", None), "name", entry["contract"]),
                "source_code": source_code,
            }
        )

    for contract in getattr(slither_obj, "contracts", []):
        callables = list(getattr(contract, "functions", []) or []) + list(getattr(contract, "modifiers", []) or [])
        for callable_obj in callables:
            for var in getattr(callable_obj, "state_variables_written", []) or []:
                contract_name = getattr(getattr(var, "contract", None), "name", getattr(contract, "name", ""))
                key = (contract_name, getattr(var, "name", ""))
                if key in target_variables:
                    register_writer(key, callable_obj)

    return sorted(variable_writers.values(), key=lambda item: (item["contract"], item["variable"]))


def analyze_function(
    platform: str,
    contract_address: str,
    function_name: str,
    function_inputs: Optional[List[str]],
    api_key: str,
    function_info_override: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Optional[Any], Dict[str, List[Tuple[Any, bool]]], Dict[str, Dict[Any, Any]]]:
    """Run the main analysis flow and return call-chain plus variable-write results."""
    normalized_platform = (platform or "").lower()
    if normalized_platform in ("", "eth"):
        target = contract_address
    else:
        target = f"{normalized_platform}:{contract_address}"
    inputs = [{"type": arg.strip()} for arg in (function_inputs or []) if arg.strip()]
    if function_info_override is not None:
        function_info_list = function_info_override
    elif function_name:
        function_info_list = [{"function_name": function_name, "function_inputs": inputs}]
    else:
        function_info_list = []

    result, slither_obj = get_function_call_chain(target, api_key, function_info_list)
    if slither_obj is None:
        return result, None, {}, {"by_signature": {}, "by_contract_signature": {}, "by_fullname": {}}

    return enrich_analysis_with_variable_writes(result, slither_obj)


def enrich_analysis_with_variable_writes(
    result: Dict[str, Any],
    slither_obj: Any,
) -> Tuple[Dict[str, Any], Optional[Any], Dict[str, List[Tuple[Any, bool]]], Dict[str, Dict[Any, Any]]]:
    """Enrich an existing call-chain result with reachable callables and state-variable writes."""
    if slither_obj is None:
        return result, None, {}, {"by_signature": {}, "by_contract_signature": {}, "by_fullname": {}}

    function_lookup = build_function_lookup(slither_obj)
    signature_map = build_signature_map(slither_obj)

    for func_result in result.get("successful_functions", []):
        signature = _normalize_identifier(func_result.get("target_function", ""))
        contract_name = _normalize_identifier(func_result.get("target_contract", ""))
        fn_obj = (
            function_lookup["by_contract_signature"].get((contract_name, signature))
            or function_lookup["by_signature"].get(signature)
            or function_lookup["by_fullname"].get(signature)
        )
        if fn_obj is None:
            func_result["state_variable_writes"] = []
            continue

        reachable_functions, reachable_modifiers = collect_reachable_functions(fn_obj)
        func_result["reachable_functions"] = sorted(
            {getattr(f, "full_name", "") for f in reachable_functions if getattr(f, "full_name", "")}
        )
        func_result["reachable_modifiers"] = sorted(
            {
                getattr(m, "full_name", "") or f"{getattr(getattr(m, 'contract', None), 'name', '')}.{getattr(m, 'name', '<modifier>')}"
                for m in reachable_modifiers
            }
        )

        func_result["state_variable_writes"] = gather_variable_writers(
            slither_obj,
            reachable_functions,
            reachable_modifiers,
        )

    return result, slither_obj, signature_map, function_lookup


def build_structured_result(
    contract_address: str,
    analysis: Any,
    signature_map: Dict[str, List[Tuple[Any, bool]]],
    function_lookup: Dict[str, Dict[Any, Any]],
) -> Dict[str, Any]:
    """Build structured output from the analysis result."""
    structured_result: Dict[str, Any] = {
        "contract_address": contract_address,
        "function_list": [],
    }
    errors: List[str] = []

    if isinstance(analysis, dict):
        if analysis.get("error"):
            errors.append(str(analysis.get("error")))

        def resolve_function(signature: Optional[str], contract_name: Optional[str]) -> Optional[Any]:
            signature = _normalize_identifier(signature)
            contract_name = _normalize_identifier(contract_name)
            if not signature:
                return None
            if contract_name:
                key = (contract_name, signature)
                if key in function_lookup["by_contract_signature"]:
                    return function_lookup["by_contract_signature"][key]
                composed = f"{contract_name}.{signature}"
                if composed in function_lookup["by_fullname"]:
                    return function_lookup["by_fullname"][composed]
            if signature in function_lookup["by_signature"]:
                return function_lookup["by_signature"][signature]
            if signature in function_lookup["by_fullname"]:
                return function_lookup["by_fullname"][signature]
            return None

        def get_function_source(func_meta: Dict[str, Any]) -> str:
            raw_source = func_meta.get("target_source")
            if isinstance(raw_source, str) and raw_source.strip():
                return raw_source.strip()
            fn_obj = resolve_function(func_meta.get("target_function"), func_meta.get("target_contract"))
            if fn_obj is None:
                return ""
            fallback = _function_source_with_fallback(fn_obj, signature_map)
            if isinstance(fallback, str):
                return fallback.strip()
            return ""

        def build_var_snippet(entry: Dict[str, Any]) -> str:
            snippets: List[str] = []
            seen_sources: Set[str] = set()
            for writer in entry.get("writers") or []:
                writer_source = writer.get("source_code")
                if not isinstance(writer_source, str):
                    continue
                normalized = writer_source.strip()
                if normalized and normalized not in seen_sources:
                    snippets.append(normalized)
                    seen_sources.add(normalized)

            return "\n\n".join(snippets)

        for func in analysis.get("successful_functions", []) or []:
            function_name = _normalize_identifier(func.get("target_function")) or "<unknown_function>"
            function_entry: Dict[str, Any] = {
                "function_name": function_name,
                "source_code": get_function_source(func),
                "var_source_code": [],
            }

            variable_entries = func.get("state_variable_writes") or []
            for entry in variable_entries:
                var_name = entry.get("variable") or "<unknown_variable>"
                var_snippet = build_var_snippet(entry)
                function_entry["var_source_code"].append(
                    {
                        "var_name": var_name,
                        "source_code": var_snippet,
                    }
                )

            structured_result["function_list"].append(function_entry)

        for missing in analysis.get("not_found_functions", []) or []:
            msg = missing.get("error")
            if msg:
                errors.append(f"{missing.get('function_name', '<fn>')}: {msg}")

    if errors:
        structured_result["errors"] = errors

    return structured_result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析指定合约函数的调用链与变量写操作。")
    parser.add_argument("--platform", default="eth", help="链平台前缀（默认：eth，如 bsc/polygon 等）")
    parser.add_argument("--contract", required=True, help="合约地址")
    parser.add_argument("--function", default="", help="目标函数名称（默认：分析所有函数）")
    parser.add_argument(
        "--inputs",
        default="",
        help="逗号分隔的函数参数类型列表，例如 uint256,address。默认无参。",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="Etherscan API key（默认读取 .env 或环境变量中的 ETHERSCAN_API_KEY）",
    )
    parser.add_argument("--json", dest="json_path", default=None, help="可选：将结果写入指定 JSON 文件")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    api_key = args.api_key.strip() or load_config().etherscan_api_key
    if not api_key:
        raise SystemExit("缺少 Etherscan API key：请在 .env 中设置 ETHERSCAN_API_KEY，或通过 --api-key 传入")

    inputs = [item.strip() for item in args.inputs.split(",") if item.strip()]

    analysis, slither_obj, signature_map, function_lookup = analyze_function(
        platform=args.platform,
        contract_address=args.contract,
        function_name=args.function,
        function_inputs=inputs,
        api_key=api_key,
    )

    structured_result = build_structured_result(
        contract_address=args.contract,
        analysis=analysis,
        signature_map=signature_map,
        function_lookup=function_lookup,
    )

    output = json.dumps(structured_result, ensure_ascii=False, indent=2)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"分析结果已写入: {args.json_path}")
        return

    print(output)


if __name__ == "__main__":
    main()
