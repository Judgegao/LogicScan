#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Slither-based call-context extractor
--------------------------------------------
Given a Solidity file and a target function (by name, signature, or Contract.fn),
return the function's full source plus a recursively built call tree that includes:
  - Internal calls (with nested subcalls and source code)
  - External calls to other addresses (declaration only; their bodies belong to those addresses)
  - Expanded modifiers (source + their own internal/external calls)
  - Library calls and this.f() calls (recursed: they run in the analyzed address's context)
  - Definitions the chain uses (state variables, constants incl. file-level ones, structs/enums)

Usage:
  python slither_callgraph_with_modifiers_and_external.py \
      --sol 0xbee9cf658702527b0acb2719c1faa29edc006a92 \
      --fn MyContract.doThing(uint256) \
      --json out.json

Notes:
- Requires ETHERSCAN_API_KEY environment variable to be set.
- Analyzes contracts directly from Ethereum blockchain using Etherscan API.
- We attempt to resolve external calls when Slither links them to a Function; if not
  resolvable, we record a textual summary.
- To avoid cycles, we memoize processed functions and mark visited nodes.
"""

from __future__ import annotations
import os
import sys
import json
import argparse
import logging
import re
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple
from pathlib import Path

from slither.slither import Slither
from slither.core.declarations import Enum, Structure
from slither.core.declarations.solidity_variables import SolidityVariable
from slither.core.solidity_types import ArrayType, MappingType, UserDefinedType
from slither.core.variables.top_level_variable import TopLevelVariable
from slither.slithir.operations import (
    InternalCall,
    HighLevelCall,
    LowLevelCall,
    LibraryCall,
)

# ---------------------------------------------------------------------------
# get_sourcemapping_text: use project helper if available, else local fallback
# ---------------------------------------------------------------------------
try:
    from lib.get_source_map import get_sourcemapping_text  # type: ignore
except Exception:
    import json as _json
    import traceback as _tb
    def get_sourcemapping_text(sourcemapping):
        """
        Fallback: Extract text from a Slither source-mapping-like object.
        Compatible with Slither's .source_mapping or objects exposing that field.
        """
        try:
            mapping = getattr(sourcemapping, 'source_mapping', sourcemapping)
            with open(mapping.filename.absolute, "rb") as f:
                f.seek(mapping.start)
                return f.read(mapping.length).decode("utf-8", errors="replace")
        except Exception:
            try:
                file_scope = getattr(sourcemapping, 'file_scope', None)
                if file_scope is None:
                    raise RuntimeError('no file_scope')
                with open(file_scope.filename.absolute, "rb") as f:
                    m = getattr(sourcemapping, 'source_mapping', sourcemapping)
                    f.seek(m.start)
                    return f.read(m.length).decode("utf-8", errors="replace")
            except Exception:
                print(_tb.format_exc())
                try:
                    m = getattr(sourcemapping, 'source_mapping', sourcemapping)
                    return "ERROR with source mapping object." + _json.dumps(m.to_json())
                except Exception:
                    return "ERROR with source mapping object."

logger = logging.getLogger("slither-callctx")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

# -----------------------
# Helper: robust Slither
# -----------------------

def _parse_version(value: str) -> Tuple[int, int, int] | None:
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)\s*$", value)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def _installed_solc_versions() -> List[str]:
    try:
        from solc_select.solc_select import installed_versions

        versions = [str(version) for version in installed_versions()]
    except Exception:
        return []
    return sorted(
        (version for version in versions if _parse_version(version) is not None),
        key=lambda version: _parse_version(version) or (0, 0, 0),
    )


def _expand_caret_constraint(version: Tuple[int, int, int]) -> tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    major, minor, patch = version
    if major > 0:
        return version, (major + 1, 0, 0)
    if minor > 0:
        return version, (major, minor + 1, 0)
    return version, (major, minor, patch + 1)


def _version_satisfies_constraint(version: Tuple[int, int, int], constraint: str) -> bool:
    constraint = constraint.strip()
    if not constraint:
        return True
    if constraint.startswith("^"):
        base = _parse_version(constraint[1:].strip())
        if base is None:
            return True
        lower, upper = _expand_caret_constraint(base)
        return version >= lower and version < upper

    match = re.match(r"^(>=|<=|>|<|=)?\s*(\d+\.\d+\.\d+)$", constraint)
    if not match:
        return True
    operator = match.group(1) or "="
    target = _parse_version(match.group(2))
    if target is None:
        return True
    if operator == ">=":
        return version >= target
    if operator == "<=":
        return version <= target
    if operator == ">":
        return version > target
    if operator == "<":
        return version < target
    return version == target


def _version_satisfies_expression(version: Tuple[int, int, int], expression: str) -> bool:
    alternatives = [part.strip() for part in expression.split("||") if part.strip()]
    if not alternatives:
        return True
    for alternative in alternatives:
        constraints = re.findall(r"\^?\s*(?:>=|<=|>|<|=)?\s*\d+\.\d+\.\d+", alternative)
        if constraints and all(_version_satisfies_constraint(version, constraint) for constraint in constraints):
            return True
    return False


def _infer_solc_version_for_file(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    pragmas = re.findall(r"pragma\s+solidity\s+([^;]+);", text)
    if not pragmas:
        return None
    installed = _installed_solc_versions()
    for version in reversed(installed):
        parsed = _parse_version(version)
        if parsed is not None and all(_version_satisfies_expression(parsed, pragma) for pragma in pragmas):
            return version
    return None


def _local_project_root(path: Path) -> Path:
    current = path.parent if path.is_file() else path
    for candidate in (current, *current.parents):
        if (candidate / "package.json").exists() or (candidate / "node_modules").exists():
            return candidate
        if candidate.parent == candidate:
            break
    return current


def _solc_import_roots(project_root: Path) -> list[Path]:
    roots: list[Path] = []
    current = project_root
    for candidate in (current, *current.parents):
        if candidate not in roots:
            roots.append(candidate)
        node_modules = candidate / "node_modules"
        if node_modules.exists() and node_modules not in roots:
            roots.append(node_modules)
        if candidate.parent == candidate:
            break
    return roots


def _solc_remappings(roots: list[Path]) -> list[str]:
    remaps: list[str] = []
    seen: set[str] = set()
    for root in roots:
        node_modules = root if root.name == "node_modules" else root / "node_modules"
        if not node_modules.exists():
            continue
        for package in node_modules.iterdir():
            if not package.is_dir() or package.name.startswith("."):
                continue
            if package.name.startswith("@"):
                for scoped_package in package.iterdir():
                    if not scoped_package.is_dir():
                        continue
                    key = f"{package.name}/{scoped_package.name}/"
                    value = f"{key}={scoped_package}/"
                    if key not in seen:
                        seen.add(key)
                        remaps.append(value)
                continue
            key = f"{package.name}/"
            value = f"{key}={package}/"
            if key not in seen:
                seen.add(key)
                remaps.append(value)
    return remaps


def _init_slither(contract_address: str, etherscan_api_key: str, solc_version: str | None = None) -> Slither:
    """Initialize Slither with contract address and Etherscan API key for online analysis."""
    try:
        from .get_abi import throttle_urllib_etherscan
    except ImportError:  # run as a standalone script
        from get_abi import throttle_urllib_etherscan
    throttle_urllib_etherscan()  # crytic-compile's own Etherscan download shares the rate limit
    kwargs: Dict[str, Any] = {}
    target_path = Path(contract_address)
    if target_path.suffix == ".json" and target_path.is_file():
        # solc standard-json input (Etherscan's multi-file source); its files sit next to it for source text.
        from crytic_compile import CryticCompile
        from crytic_compile.platform import solc_standard_json
        from crytic_compile.platform.solc_standard_json import SolcStandardJson
        # crytic-compile rewrites settings.optimizer to {enabled, runs} and drops e.g. details.yul=false, which makes
        # some inputs fail with "stack too deep" (web3bugs 2022-04-jpegd): keep the input's own optimizer settings
        solc_standard_json.add_optimization = lambda *args: None
        env = {**os.environ, "SOLC_VERSION": solc_version} if solc_version else None
        return Slither(CryticCompile(SolcStandardJson(str(target_path)), solc_working_dir=str(target_path.parent), solc_env=env))
    resolved_solc_version = solc_version
    if resolved_solc_version is None and target_path.is_file():
        resolved_solc_version = _infer_solc_version_for_file(target_path)
    if resolved_solc_version:
        kwargs["solc_solcs_select"] = resolved_solc_version
    if target_path.is_file():
        project_root = _local_project_root(target_path)
        import_roots = _solc_import_roots(project_root)
        allow_paths = [str(path) for path in import_roots]
        if str(target_path.parent) not in allow_paths:
            allow_paths.append(str(target_path.parent))
        remaps = _solc_remappings(import_roots)
        if remaps:
            kwargs["solc_remaps"] = remaps
        kwargs["solc_working_dir"] = str(project_root)
        kwargs["solc_args"] = f"--allow-paths {','.join(allow_paths)}"
    if not target_path.exists():
        kwargs["etherscan_api_key"] = etherscan_api_key
    return Slither(contract_address, **kwargs)

# ----------------------------
# Source grabbing convenience
# ----------------------------

def _safe_source(obj) -> Optional[str]:
    try:
        return get_sourcemapping_text(obj)
    except Exception as e:
        logger.debug("source mapping error: %s", e)
        return None


def _looks_like_definition_only(source: Optional[str]) -> bool:
    if not source:
        return True

    stripped = source.strip()
    if not stripped:
        return True

    # If there is no body brace and it ends with a semicolon, it's likely just a declaration.
    if "{" not in stripped and stripped.endswith(";"):
        return True

    return False


def _contract_kind(contract: Any) -> str:
    return str(getattr(contract, "contract_kind", "") or "").lower()


def _is_concrete_contract(contract: Any) -> bool:
    return _contract_kind(contract) not in {"interface", "library"}


def _contract_depth(contract: Any) -> int:
    return len(getattr(contract, "inheritance", []) or [])


def _target_contracts(slither: Slither) -> List[Any]:
    """Return contracts in the order that best approximates runtime dispatch."""
    derived = list(getattr(slither, "contracts_derived", []) or [])
    concrete_derived = [contract for contract in derived if _is_concrete_contract(contract)]
    if concrete_derived:
        return sorted(concrete_derived, key=_contract_depth, reverse=True)

    concrete = [contract for contract in slither.contracts if _is_concrete_contract(contract)]
    return sorted(concrete, key=_contract_depth, reverse=True)


def _slither_type_name(value: Any) -> str:
    if hasattr(value, "type"):
        value = value.type
    name = getattr(value, "name", None)
    return str(name if name is not None else value)


def _canonical_type(value: str) -> str:
    normalized = str(value or "").replace(" ", "")
    if normalized == "uint":
        return "uint256"
    if normalized == "int":
        return "int256"
    return normalized


def _is_custom_solidity_type(value: str) -> bool:
    if not value:
        return False
    if value.startswith(("contract", "interface", "struct")):
        return True
    return bool(re.match(r"^[A-Z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\[\])*$", value))


def _abi_type_name(solidity_type: Any) -> Optional[str]:
    """ABI type of a Slither type (struct -> tuple, enum -> uint8, contract -> address), or None if unknown."""
    from slither.core.declarations import Contract, Enum, Structure
    from slither.core.solidity_types import ArrayType, ElementaryType, UserDefinedType
    from slither.core.solidity_types.type_alias import TypeAlias

    if isinstance(solidity_type, ElementaryType):
        return _canonical_type(solidity_type.name)
    if isinstance(solidity_type, TypeAlias):
        return _abi_type_name(solidity_type.type)
    if isinstance(solidity_type, ArrayType):
        inner = _abi_type_name(solidity_type.type)
        size = solidity_type.length_value.value if solidity_type.is_fixed_array and solidity_type.length_value else ""
        return f"{inner}[{size}]" if inner else None
    if isinstance(solidity_type, UserDefinedType):
        declaration = solidity_type.type
        if isinstance(declaration, Structure):
            return "tuple"
        if isinstance(declaration, Enum):
            return "uint8"
        if isinstance(declaration, Contract):
            return "address"
    return None


def _type_matches(actual: Any, expected: str) -> bool:
    expected_type = _canonical_type(expected)
    # Local enumeration records source-level names (IERC20, Perpetuals.Order[]) rather than ABI types
    if expected_type and expected_type == _canonical_type(_slither_type_name(actual)):
        return True
    abi_type = _abi_type_name(getattr(actual, "type", actual))
    if abi_type is not None:
        return not expected_type or abi_type == expected_type
    # Fallback for types Slither does not expose as typed objects: compare by name.
    actual_type = _canonical_type(_slither_type_name(actual))
    if expected_type == "address" and _is_custom_solidity_type(actual_type):
        return True
    if expected_type.startswith("tuple") and _is_custom_solidity_type(actual_type):
        return True
    return not expected_type or actual_type == expected_type


def _source_path_for_function(function: Any) -> str:
    try:
        filename = function.source_mapping.filename.absolute
        return str(filename)
    except Exception:
        return ""


def _iter_solidity_files(root: Path) -> List[Path]:
    ignored_dirs = {
        ".git",
        "artifacts",
        "build",
        "cache",
        "coverage",
        "dist",
        "lib",
        "node_modules",
        "out",
        "test",
        "tests",
        "typechain",
        "typechain-types",
    }
    files: List[Path] = []
    for path in root.rglob("*.sol"):
        if any(part in ignored_dirs for part in path.relative_to(root).parts[:-1]):
            continue
        files.append(path)
    return sorted(files)


def _implementation_score(fn: Any, preferred_contract: Optional[Any] = None) -> Tuple[int, int, int]:
    """Higher score means the function is a better runtime implementation candidate."""
    fn_contract = getattr(fn, "contract", None)
    declarer = getattr(fn, "contract_declarer", None)

    preferred_declared = 0
    preferred_available = 0
    if preferred_contract is not None:
        if declarer is preferred_contract:
            preferred_declared = 2
        elif fn_contract is preferred_contract:
            preferred_declared = 1
        if fn_contract is preferred_contract:
            preferred_available = 1

    return (
        preferred_declared,
        preferred_available,
        _contract_depth(fn_contract),
    )


def _implemented_functions_for_signature(contract: Any, signature: str) -> List[Any]:
    matches: List[Any] = []
    for fn in getattr(contract, "functions", []) or []:
        if not getattr(fn, "is_implemented", False):
            continue
        if getattr(fn, "full_name", "") == signature:
            matches.append(fn)
    return matches


def _find_implemented_function(
    signature: str,
    signature_map: Dict[str, List[Tuple[Any, bool]]],
    preferred_contract: Optional[Any] = None,
):
    """Return the best implemented function object for a signature.

    When analyzing inherited entrypoints from a deployed contract, the same
    signature can exist in both a base contract and a derived override. Prefer
    the implementation visible from the deployed/most-derived contract.
    """
    if preferred_contract is not None:
        local_matches = _implemented_functions_for_signature(preferred_contract, signature)
        if local_matches:
            return max(local_matches, key=lambda fn: _implementation_score(fn, preferred_contract))

    candidates = signature_map.get(signature, [])
    implemented: List[Any] = []
    for contract, is_impl in candidates:
        if not is_impl:
            continue

        try:
            for fn in contract.functions_declared:
                if fn.full_name == signature and fn.is_implemented:
                    implemented.append(fn)
            for fn in contract.functions:
                if fn.full_name == signature and fn.is_implemented:
                    implemented.append(fn)
        except AttributeError:
            continue

    if not implemented:
        return None

    return max(implemented, key=lambda fn: _implementation_score(fn, preferred_contract))


def _function_source_with_fallback(
    fn,
    signature_map: Dict[str, List[Tuple[Any, bool]]],
    preferred_contract: Optional[Any] = None,
):
    """Fetch function source code; fall back to implemented versions if only declaration is available."""
    source = _safe_source(fn)
    if not _looks_like_definition_only(source):
        return source

    signature = getattr(fn, 'full_name', getattr(fn, 'signature', None))
    if not signature:
        return source

    implemented_fn = _find_implemented_function(
        signature,
        signature_map,
        preferred_contract=preferred_contract or getattr(fn, "contract", None),
    )
    if implemented_fn is None or implemented_fn is fn:
        return source

    fallback_source = _safe_source(implemented_fn)
    if fallback_source:
        return fallback_source

    return source

# --------------------------------------
# External call collection (best-effort)
# --------------------------------------

def _internal_call_irs(fn: Any) -> List[Any]:
    """InternalCall IRs in source order.

    Slither's fn.internal_calls is list(set(...)) of IR objects, so its order changes between runs
    and the concatenated call chain (and its source_hash) would too. Walk the nodes instead.
    """
    return [
        ir
        for node in getattr(fn, 'nodes', []) or []
        for ir in getattr(node, 'irs', []) or []
        if isinstance(ir, InternalCall)
    ]


def _declarer_name(fn: Any) -> str:
    """Name of the contract that declares fn (not the derived contract it was inherited into)."""
    declarer = getattr(fn, "contract_declarer", None) or getattr(fn, "contract", None)
    return getattr(declarer, "name", "") or "TopLevel"


def _is_self_call(ir: Any) -> bool:
    """this.f(...): an external call that lands on the analyzed address itself."""
    destination = getattr(ir, "destination", None)
    return (
        isinstance(ir, HighLevelCall)
        and not isinstance(ir, LibraryCall)
        and isinstance(destination, SolidityVariable)
        and destination.name == "this"
    )


def _declaration_only(callee: Any) -> Optional[str]:
    """Signature of a callee at another address: its declaration, never another contract's body.

    Verified sources bundle every contract the compiler needed (types, `new Pool()`), but the
    receiver's address runs its own deployed code, which the chain of this address must not guess.
    """
    source = _safe_source(callee)
    if not source or _looks_like_definition_only(source):
        return source
    return source.split("{", 1)[0].rstrip() + ";"


def _definition_key(obj: Any) -> Tuple[str, int]:
    mapping = getattr(obj, "source_mapping", None)
    try:
        return str(mapping.filename.absolute), int(mapping.start)
    except Exception:
        return "", 0


def _collect_definitions(functions: List[Any]) -> List[str]:
    """Declarations the chain relies on, in source order.

    State variables the functions read or write (constants included, immutables left out),
    file-level constants they read, and the struct/enum types they and the functions' variables
    use. Events and custom errors are left out: the emit/revert line already says what they are.
    All of them belong to the analyzed address (its contract, bases and libraries).
    """
    found: Dict[Any, None] = {}

    def add_type(solidity_type: Any) -> None:
        if isinstance(solidity_type, MappingType):
            add_type(solidity_type.type_from)
            add_type(solidity_type.type_to)
        elif isinstance(solidity_type, ArrayType):
            add_type(solidity_type.type)
        elif isinstance(solidity_type, UserDefinedType) and isinstance(solidity_type.type, (Structure, Enum)):
            if solidity_type.type in found:
                return
            found[solidity_type.type] = None
            if isinstance(solidity_type.type, Structure):
                for elem in solidity_type.type.elems_ordered:
                    add_type(elem.type)

    for fn in functions:
        for var in list(getattr(fn, "state_variables_read", []) or []) + list(getattr(fn, "state_variables_written", []) or []):
            if getattr(var, "is_immutable", False):
                continue
            found[var] = None
            add_type(var.type)
        # ponytail: a constant whose initializer uses another constant does not pull that one in.
        for var in getattr(fn, "variables_read", []) or []:
            if isinstance(var, TopLevelVariable):
                found[var] = None
        for var in (getattr(fn, "parameters", []) or []) + (getattr(fn, "returns", []) or []) + (getattr(fn, "local_variables", []) or []):
            add_type(var.type)

    definitions: List[str] = []
    for obj in sorted(found, key=_definition_key):
        source = (_safe_source(obj) or "").strip()
        if source:
            definitions.append(source if source.endswith((";", "}")) else source + ";")
    return definitions


def _collect_external_calls(
    fn,
    signature_map: Dict[str, List[Tuple[Any, bool]]],
    include_library: bool = True,
):
    """Collect external calls from a Function's IRs.
    Returns a list of call_info dicts with call_type='external'.
    Calls to other addresses carry only the callee's declaration (see _declaration_only); library
    code runs in this address's context and keeps its body. this.f() calls are left to the caller,
    which recurses into them like internal calls.
    include_library=False leaves library calls to the caller, which recurses into them.
    """
    externals: List[Dict[str, Any]] = []
    try:
        for node in getattr(fn, 'nodes', []) or []:
            for ir in getattr(node, 'irs', []) or []:
                if not include_library and isinstance(ir, LibraryCall):
                    continue
                if _is_self_call(ir):
                    continue
                if isinstance(ir, (HighLevelCall, LowLevelCall, LibraryCall)):
                    callee = getattr(ir, 'function', None)
                    if callee is not None:
                        sig = getattr(callee, 'full_name', getattr(callee, 'signature', str(callee)))
                        externals.append({
                            "call_type": "external",
                            "function": sig,
                            "contract": _declarer_name(callee) if hasattr(callee, 'contract') else 'External',
                            "source_code": _safe_source(callee) if isinstance(ir, LibraryCall) else _declaration_only(callee),
                        })
                    else:
                        # Unresolved external call; record a textual summary
                        summary = getattr(ir, 'function_name', None) or str(ir)
                        externals.append({
                            "call_type": "external",
                            "function": summary,
                            "contract": "External",
                            "source_code": None,
                        })
    except Exception as e:
        logger.debug("external call collection failed: %s", e)
    return externals

# ----------------------------
# Modifier expansion utilities
# ----------------------------

def _expand_modifiers(fn, signature_map: Dict[str, List[Tuple[Any, bool]]]):
    """Return a list of modifiers with their source and their own calls (internal+external)."""
    mods_out: List[Dict[str, Any]] = []
    for mod in getattr(fn, 'modifiers', []) or []:
        try:
            mod_name = getattr(mod, 'name', '<modifier>')
            mod_contract = _declarer_name(mod)
            mod_src = _safe_source(mod)

            # Collect calls inside modifier if available
            mod_calls: List[Dict[str, Any]] = []
            try:
                for ir in _internal_call_irs(mod):
                    if isinstance(ir, InternalCall):
                        callee = ir.function
                        sig = getattr(callee, 'full_name', getattr(callee, 'signature', str(callee)))
                        mod_calls.append({
                            "call_type": "internal",
                            "function": sig,
                            "contract": _declarer_name(callee),
                            "source_code": _function_source_with_fallback(
                                callee,
                                signature_map,
                                preferred_contract=getattr(fn, "contract", None),
                            ),
                        })
                # External calls inside modifier
                mod_calls.extend(_collect_external_calls(mod, signature_map))
            except Exception:
                pass

            mods_out.append({
                "name": mod_name,
                "contract": mod_contract,
                "source_code": mod_src,
                "calls": mod_calls,
            })
        except Exception as e:
            logger.debug("modifier expansion error on %s: %s", getattr(fn, 'name', '<fn>'), e)
    return mods_out

# ---------------------------
# Main call-tree construction
# ---------------------------

def get_function_call_chain(
    contract_address: str,
    etherscan_api_key: str,
    function_info_list: List[Dict[str, Any]],
    solc_version: str | None = None,
):
    """
    Build a structured result with multiple target functions' source, modifiers, and call trees.
    Each function_info should have format: {"function_name": "xx", "function_inputs": [...]}
    """
    # 1) Initialize Slither
    try:
        slither = _init_slither(contract_address, etherscan_api_key, solc_version=solc_version)
    except Exception as e:
        return {
            'error': f"编译错误: {str(e)}",
            'available_functions': {}
        }, None

    # 2) signature → [(contract_obj, is_implemented), ...]
    signature_map: Dict[str, List[Tuple[Any, bool]]] = {}
    for contract in slither.contracts:
        for f in contract.functions_declared:
            sig = f.full_name
            signature_map.setdefault(sig, []).append((contract, f.is_implemented))

    # 3) Helper function to find function by name and inputs
    def find_function_by_info(
        function_name: str,
        function_inputs: List[Dict[str, str]],
        contract_name: str = "",
    ):
        """Find the matching function by name and input parameters."""
        expected_contract = contract_name.strip()
        candidates = []
        for contract in _target_contracts(slither):
            if expected_contract and contract.name != expected_contract:
                continue
            for f in contract.functions:
                if not f.is_implemented:
                    continue

                contract_kind = getattr(getattr(f, "contract", None), "contract_kind", "")
                if isinstance(contract_kind, str) and contract_kind.lower() == "interface":
                    continue

                # First check whether the function name matches.
                if f.name != function_name:
                    continue

                # Check whether the input parameter count matches.
                if len(f.parameters) != len(function_inputs):
                    continue

                # Check whether each parameter type matches.
                params_match = True
                for i, param in enumerate(f.parameters):
                    expected_type = function_inputs[i].get('type', '')
                    if not _type_matches(param, expected_type):
                        params_match = False
                        break

                if params_match:
                    candidates.append(f)

        if not candidates and expected_contract:
            # Contract name not found among the compiled contracts: fall back to all contracts.
            return find_function_by_info(function_name, function_inputs)
        if not candidates:
            return None

        # Prefer the implementation visible from the most-derived deployed contract.
        candidates.sort(key=lambda fn: _implementation_score(fn, getattr(fn, "contract", None)), reverse=True)

        # Prefer candidates whose source includes an implementation body
        for candidate in candidates:
            src = _function_source_with_fallback(
                candidate,
                signature_map,
                preferred_contract=getattr(candidate, "contract", None),
            )
            if not _looks_like_definition_only(src):
                return candidate

        return candidates[0]

    # 4) Process each function in the list
    results = []
    not_found_functions = []
    
    for function_info in function_info_list:
        function_name = function_info.get("function_name", "")
        function_inputs = function_info.get("function_inputs", [])
        contract_name = str(
            function_info.get("contract_name")
            or function_info.get("contract")
            or ""
        )
        
        # Find the target function
        target = find_function_by_info(function_name, function_inputs, contract_name)
        
        if not target:
            not_found_functions.append({
                "function_name": function_name,
                "function_inputs": function_inputs,
                "error": "函数未找到"
            })
            continue
        
        # 5) Gather base info + modifiers for this function
        function_result: Dict[str, Any] = {
            "function_name": function_name,
            "function_inputs": function_inputs,
            "target_function": target.full_name,
            "target_contract": target.contract.name,
            "target_declaring_contract": _declarer_name(target),
            "target_source": _function_source_with_fallback(
                target,
                signature_map,
                preferred_contract=getattr(target, "contract", None),
            ),
            "modifiers": _expand_modifiers(target, signature_map),
        }

        # 6) Recursive internal calls; attach external calls at each node
        memo: Dict[Any, List[Dict[str, Any]]] = {}

        def build_call_tree(fn, seen: Optional[Set[Any]] = None):
            if seen is None:
                seen = set()
            if fn in memo:
                return memo[fn]

            calls: List[Dict[str, Any]] = []

            # Internal calls
            for ir in _internal_call_irs(fn):
                callee = ir.function
                sig = getattr(callee, 'full_name', getattr(callee, 'signature', str(callee)))

                call_info: Dict[str, Any] = {
                    "call_type": "internal",
                    "function": sig,
                    "contract": _declarer_name(callee),
                    "source_code": _function_source_with_fallback(
                        callee,
                        signature_map,
                        preferred_contract=getattr(fn, "contract", None),
                    ),
                }

                if callee not in seen:
                    seen.add(callee)
                    nested = build_call_tree(callee, seen)
                    if nested:
                        call_info["calls"] = nested

                calls.append(call_info)

            # Library calls and this.f() run in this address's context: recurse like internal calls
            for node in getattr(fn, 'nodes', []) or []:
                for ir in getattr(node, 'irs', []) or []:
                    is_library = isinstance(ir, LibraryCall)
                    callee = getattr(ir, 'function', None) if is_library or _is_self_call(ir) else None
                    if callee is None or getattr(callee, 'contract', None) is None:
                        continue
                    call_info = {
                        "call_type": "library" if is_library else "internal",
                        "function": getattr(callee, 'full_name', str(callee)),
                        "contract": _declarer_name(callee),
                        "source_code": _function_source_with_fallback(
                            callee,
                            signature_map,
                            preferred_contract=callee.contract,
                        ),
                    }
                    if callee not in seen:
                        seen.add(callee)
                        nested = build_call_tree(callee, seen)
                        if nested:
                            call_info["calls"] = nested
                    calls.append(call_info)

            # External calls (not recursed by default)
            calls.extend(_collect_external_calls(fn, signature_map, include_library=False))

            # De-duplicate by (call_type, contract, function, source hash)
            dedup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
            for c in calls:
                key = (c.get("call_type", "internal"), c.get("contract", ""), c.get("function", ""))
                if key not in dedup:
                    dedup[key] = c
            calls = list(dedup.values())

            memo[fn] = calls
            return calls

        reached: Set[Any] = set()
        function_result["call_chain"] = build_call_tree(target, reached)
        function_result["definitions"] = _collect_definitions([target, *reached])
        results.append(function_result)

    # 7) Return combined results
    final_result = {
        "contract_address": contract_address,
        "successful_functions": results,
        "not_found_functions": not_found_functions,
        "total_functions_requested": len(function_info_list),
        "successful_count": len(results),
        "not_found_count": len(not_found_functions)
    }
    
    return final_result, slither


def get_public_write_functions(
    contract_address: str,
    etherscan_api_key: str = "",
    solc_version: str | None = None,
) -> List[Dict[str, Any]]:
    """Enumerate implemented public/external state-changing functions from an on-chain ref or local Slither target.

    Skips view/pure functions, constructors and fallback/receive.
    """
    try:
        slither = _init_slither(contract_address, etherscan_api_key, solc_version=solc_version)
    except Exception as e:
        target_path = Path(contract_address)
        if not target_path.is_dir():
            raise RuntimeError(f"Slither 函数枚举失败: {e}") from e

        logger.warning(
            "Slither 项目级函数枚举失败，尝试逐个 Solidity 文件枚举: target=%s error=%s",
            target_path,
            e,
        )
        merged: List[Dict[str, Any]] = []
        errors: List[str] = []
        for source_file in _iter_solidity_files(target_path):
            try:
                merged.extend(
                    get_public_write_functions(
                        str(source_file),
                        etherscan_api_key,
                        solc_version=solc_version,
                    )
                )
            except Exception as nested:
                errors.append(f"{source_file}: {nested}")
        if merged:
            deduped: List[Dict[str, Any]] = []
            seen_functions: Set[Tuple[str, str, Tuple[str, ...], str]] = set()
            for function in merged:
                key = (
                    str(function.get("contractName", "")),
                    str(function.get("name", "")),
                    tuple(str(item.get("type", "")) for item in function.get("inputs", [])),
                    str(function.get("sourcePath", "")),
                )
                if key in seen_functions:
                    continue
                seen_functions.add(key)
                deduped.append(function)
            return deduped
        raise RuntimeError(
            "Slither 函数枚举失败，项目级和逐文件模式都不可用: "
            f"target={target_path}; project_error={e}; file_errors={errors[:5]}"
        ) from e

    results: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for contract in _target_contracts(slither):
        for function in getattr(contract, "functions", []) or []:
            if not getattr(function, "is_implemented", False):
                continue
            if getattr(function, "visibility", "") not in {"public", "external"}:
                continue
            # Match the ABI path (extract_functions_from_abi): state-changing named functions only.
            if any(
                getattr(function, flag, False)
                for flag in ("view", "pure", "is_constructor", "is_fallback", "is_receive")
            ):
                continue

            name = getattr(function, "name", "")
            if not name:
                continue
            signature = getattr(function, "full_name", name)
            dedup_key = (contract.name, signature)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            results.append(
                {
                    "type": "function",
                    "name": name,
                    "contractName": contract.name,
                    "sourcePath": _source_path_for_function(function),
                    "inputs": [
                        {
                            "name": getattr(parameter, "name", ""),
                            "type": _slither_type_name(parameter),
                        }
                        for parameter in getattr(function, "parameters", []) or []
                    ],
                    "outputs": [
                        {
                            "name": getattr(parameter, "name", ""),
                            "type": _slither_type_name(parameter),
                        }
                        for parameter in getattr(function, "return_values", []) or []
                    ],
                }
            )
    return results

# ---------------
# CLI Entrypoint
# ---------------

def main():
    ap = argparse.ArgumentParser(description="Build call graph with modifiers and external calls using Slither.")
    ap.add_argument("--sol", required=True, help="Ethereum contract address")
    ap.add_argument("--functions", required=True, help="JSON string of function info list: [{'function_name': 'xx', 'function_inputs': [...]}]")
    ap.add_argument("--json", default=None, help="Write JSON output to file")
    args = ap.parse_args()

    # Require an Etherscan API key.
    etherscan_api_key = os.environ.get('ETHERSCAN_API_KEY', '')
    if not etherscan_api_key:
        print("错误: 请设置 ETHERSCAN_API_KEY 环境变量")
        sys.exit(1)
    
    # Parse the function info list.
    try:
        function_info_list = json.loads(args.functions)
        if not isinstance(function_info_list, list):
            print("错误: --functions 参数必须是 JSON 数组格式")
            sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"错误: 无法解析 --functions 参数: {e}")
        sys.exit(1)
    
    result, _sl = get_function_call_chain(args.sol, etherscan_api_key, function_info_list)

    out = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"Saved to {args.json}")
    else:
        print(out)

if __name__ == "__main__":
    main()
