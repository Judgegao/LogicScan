from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievalConfig:
    contract_dataset_db_path: Path
    index_dir: Path
    index_path: Path
    manifest_path: Path
    model_name: str
    embedding_base_url: str  # OpenRouter: queries are embedded with the same API and model as the reference index
    embedding_api_key: str
    top_k: int
    min_similarity: float | None = 0.80

    def __post_init__(self) -> None:
        if self.min_similarity is not None and not -1 <= self.min_similarity <= 1:
            raise ValueError("LOGICSCAN_RETRIEVAL_MIN_SIMILARITY 必须在 [-1, 1] 内")


@dataclass(frozen=True)
class PromptConfig:
    version: str | None
    base_dir: Path


@dataclass(frozen=True)
class ReportConfig:
    base_dir: Path
    debug_dir: Path
    debug_enabled: bool


@dataclass(frozen=True)
class AppConfig:
    repo_root: Path
    data_dir: Path
    log_dir: Path
    retrieval: RetrievalConfig
    prompts: PromptConfig
    reports: ReportConfig
    etherscan_api_key: str
    openai_api_key: str
    openai_base_url: str
    audit_model: str
    audit_confirm_model: str
    audit_reasoning_effort: str | None
    audit_thinking_enabled: bool
    audit_stream: bool
    describe_base_url: str
    describe_model: str
    describe_api_key: str
    max_workers: int
    log_level: str

    def resolve_chain_id(self, chain: str, chain_id: int | None = None) -> int | None:
        if chain_id is not None:
            return chain_id

        normalized = chain.strip().lower()
        known = {
            "mainnet": 1,
            "ethereum": 1,
            "eth": 1,
            "bsc": 56,
            "binance_smart_chain": 56,
            "polygon": 137,
            "matic": 137,
            "arbitrum": 42161,
            "optimism": 10,
            "base": 8453,
            "gnosis": 100,
            "xdai": 100,
            "avalanche": 43114,
            "avax": 43114,
        }
        return known.get(normalized)


REPO_ROOT = Path(__file__).resolve().parent.parent

# Defaults when .env leaves a setting out; .env.example lists the same values
DEFAULT_AUDIT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_AUDIT_MODEL = "gpt-5"
DEFAULT_DESCRIBE_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_DESCRIBE_MODEL = "openai/gpt-oss-20b"
DEFAULT_EMBEDDING_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "intfloat/e5-large-v2"


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def load_env(repo_root: Path | None = None) -> None:
    """Read <repo>/.env into os.environ; variables already set in the environment win."""
    _load_env_file((repo_root or REPO_ROOT) / ".env")


def describe_endpoint() -> Endpoint:
    """Description model, shared by the query side (DescribeAgent) and the reference corpus (LogicMiner)."""
    base_url = _env_str("LOGICSCAN_DESCRIBE_BASE_URL", DEFAULT_DESCRIBE_BASE_URL).rstrip("/")
    api_key = _env_str("LOGICSCAN_DESCRIBE_API_KEY") or (
        _env_str("OPENROUTER_API_KEY") if "openrouter.ai" in base_url else ""
    )
    return Endpoint(base_url, _env_str("LOGICSCAN_DESCRIBE_MODEL", DEFAULT_DESCRIBE_MODEL), api_key)


def embedding_endpoint() -> Endpoint:
    """Embedding model for the FAISS index (LogicMiner) and for queries (retrieval)."""
    return Endpoint(
        _env_str("OPENROUTER_BASE_URL", DEFAULT_EMBEDDING_BASE_URL).rstrip("/"),
        _env_str("LOGICSCAN_RETRIEVAL_MODEL", DEFAULT_EMBEDDING_MODEL),
        _env_str("OPENROUTER_API_KEY"),
    )


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def load_config(repo_root: Path | None = None) -> AppConfig:
    root = (repo_root or REPO_ROOT).resolve()
    load_env(root)

    data_dir = Path(os.getenv("LOGICSCAN_DATA_DIR", root / "data")).resolve()
    report_dir = Path(os.getenv("LOGICSCAN_REPORT_DIR", root / "reports")).resolve()
    debug_dir = Path(os.getenv("LOGICSCAN_DEBUG_DIR", root / "debug_runs")).resolve()
    prompt_version = os.getenv("LOGICSCAN_PROMPT_VERSION", "v2").strip() or None
    prompt_base = root / "prompt_set" / prompt_version if prompt_version else root / "prompt_set"
    # Built by LogicMiner/embed_descriptions.py from the call-chain DB below
    retrieval_index_dir = Path(
        os.getenv("LOGICSCAN_RETRIEVAL_INDEX_DIR", data_dir / "sourcify_e5_large_v2_faiss")
    ).resolve()
    describe = describe_endpoint()
    embedding = embedding_endpoint()

    return AppConfig(
        repo_root=root,
        data_dir=data_dir,
        log_dir=Path(os.getenv("LOGICSCAN_LOG_DIR", root / "log")).resolve(),
        retrieval=RetrievalConfig(
            contract_dataset_db_path=Path(
                os.getenv("LOGICSCAN_CONTRACT_DATASET_DB", data_dir / "sourcify_call_chains.db")
            ).resolve(),
            index_dir=retrieval_index_dir,
            index_path=Path(
                os.getenv("LOGICSCAN_RETRIEVAL_INDEX_PATH", retrieval_index_dir / "description_index.faiss")
            ).resolve(),
            manifest_path=Path(
                os.getenv("LOGICSCAN_RETRIEVAL_MANIFEST_PATH", retrieval_index_dir / "manifest.json")
            ).resolve(),
            model_name=embedding.model,
            embedding_base_url=embedding.base_url,
            embedding_api_key=embedding.api_key,
            top_k=_env_int("LOGICSCAN_TOP_K", 5),
            min_similarity=(
                float(value)
                if (value := os.getenv("LOGICSCAN_RETRIEVAL_MIN_SIMILARITY", "0.80").strip())
                else None
            ),
        ),
        prompts=PromptConfig(
            version=prompt_version,
            base_dir=prompt_base.resolve(),
        ),
        reports=ReportConfig(
            base_dir=report_dir,
            debug_dir=debug_dir,
            debug_enabled=_env_bool("LOGICSCAN_DEBUG", False),
        ),
        etherscan_api_key=os.getenv("ETHERSCAN_API_KEY", "").strip(),
        openai_api_key=_env_str("OPENAI_API_KEY"),
        openai_base_url=_env_str("OPENAI_BASE_URL", DEFAULT_AUDIT_BASE_URL),
        audit_model=_env_str("OPENAI_MODEL", DEFAULT_AUDIT_MODEL),
        audit_confirm_model=_env_str("OPENAI_CONFIRM_MODEL") or _env_str("OPENAI_MODEL", DEFAULT_AUDIT_MODEL),
        audit_reasoning_effort=_env_str("OPENAI_REASONING_EFFORT", "high"),
        # Only sent to api.deepseek.com (its thinking switch); other providers ignore it
        audit_thinking_enabled=_env_bool("OPENAI_THINKING_ENABLED", True),
        audit_stream=_env_bool("LOGICSCAN_AUDIT_STREAM", False),
        describe_base_url=describe.base_url,
        describe_model=describe.model,
        describe_api_key=describe.api_key,
        max_workers=max(1, _env_int("LOGICSCAN_MAX_WORKERS", 1)),
        log_level=os.getenv("LOGICSCAN_LOG_LEVEL", "INFO").upper(),
    )
