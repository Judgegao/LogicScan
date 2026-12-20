from __future__ import annotations

import json
import logging
from pathlib import Path
import re

from ..config import AppConfig
from ..get_abi import get_contract_source_code
from ..runtime.models import OnchainContract


LOGGER = logging.getLogger("logicscan.source")


def extract_version_from_string(version_string: str) -> str | None:
    match = re.search(r"(\d+\.\d+\.\d+)", version_string or "")
    return match.group(1) if match else None


def extract_functions_from_abi(abi: str | list[dict]) -> list[dict]:
    if isinstance(abi, str):
        abi = json.loads(abi)
    functions: list[dict] = []
    for item in abi:
        if item.get("type") != "function":
            continue
        state_mutability = item.get("stateMutability")
        if state_mutability in {"nonpayable", "payable"}:
            functions.append(item)
            continue
        if state_mutability is None and item.get("constant") is False:
            functions.append(item)
    return functions


class SourceAgent:
    role = "SourceAgent"

    def __init__(self, config: AppConfig):
        self.config = config

    def run(
        self,
        *,
        chain: str,
        address: str,
        category: str | None = None,
        chain_id: int | None = None,
    ) -> OnchainContract:
        if not self.config.etherscan_api_key:
            raise RuntimeError("缺少 ETHERSCAN_API_KEY，无法从链上抓取源码")

        resolved_chain_id = self.config.resolve_chain_id(chain, chain_id)
        if resolved_chain_id is None:
            raise RuntimeError(f"无法解析 chain_id: {chain}")

        response = get_contract_source_code(
            self.config.etherscan_api_key,
            address,
            resolved_chain_id,
        )
        if response.get("status") != "1" or not response.get("result"):
            raise RuntimeError(f"获取合约源码失败: {response.get('message', 'unknown error')}")

        payload = response["result"][0]
        abi_raw = payload.get("ABI") or "[]"
        if isinstance(abi_raw, str) and not abi_raw.strip().startswith("["):
            raise RuntimeError(f"合约 ABI 不可用: {abi_raw}")
        abi = json.loads(abi_raw) if isinstance(abi_raw, str) else abi_raw
        # Tag entries with the deployed contract so same-signature functions of other contracts in the
        # same sources are not picked by the extractor.
        contract_name = str(payload.get("ContractName") or "")
        public_functions = [
            {**function, "contractName": contract_name} if contract_name else function
            for function in extract_functions_from_abi(abi)
        ]
        contract = OnchainContract(
            chain=chain,
            chain_id=resolved_chain_id,
            address=address,
            category=category,
            compiler_version=extract_version_from_string(str(payload.get("CompilerVersion", ""))),
            abi=abi,
            source_code=str(payload.get("SourceCode", "")),
            public_functions=public_functions,
        )
        LOGGER.info(
            "SourceAgent 完成: address=%s chain=%s chain_id=%s compiler=%s abi_functions=%s public_write_functions=%s",
            contract.address,
            contract.chain,
            contract.chain_id,
            contract.compiler_version or "unknown",
            len(contract.abi),
            len(public_functions),
        )
        return contract

    def run_local(
        self,
        *,
        source_path: Path,
        contract_id: str | None = None,
        category: str | None = None,
        compiler_version: str | None = None,
    ) -> OnchainContract:
        resolved_path = source_path.expanduser().resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"本地源码路径不存在: {resolved_path}")

        resolved_contract_id = (contract_id or resolved_path.stem).strip() or resolved_path.name
        contract = OnchainContract(
            chain="local",
            chain_id=None,
            address=resolved_contract_id,
            category=category,
            compiler_version=compiler_version,
            abi=[],
            source_code="",
            public_functions=[],
            local_source_path=str(resolved_path),
        )
        LOGGER.info(
            "SourceAgent 本地源码完成: contract=%s source_path=%s category=%s compiler=%s",
            contract.address,
            resolved_path,
            category or "none",
            compiler_version or "auto",
        )
        return contract
