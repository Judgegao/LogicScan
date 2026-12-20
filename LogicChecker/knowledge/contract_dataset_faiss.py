from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any

import numpy as np
import requests

from ..config import AppConfig
from ..runtime.models import TemplateMatch
from .contract_dataset_db import ContractDatasetDatabase

LOGGER = logging.getLogger("logicscan.contract_dataset_faiss")


def solidity_version_line(version: str | None) -> str:
    match = re.search(r"(?<!\d)(\d+)\.(\d+)(?:\.\d+)?", version or "")
    if not match:
        raise ValueError(f"Solidity compiler version is required for reference retrieval: {version!r}")
    return f"{match.group(1)}.{match.group(2)}"


@dataclass
class ContractDatasetFaissIndex:
    """FAISS index from LogicMiner/embed_descriptions.py: one vector per distinct call chain (source_hash)."""

    config: AppConfig
    dataset_db: ContractDatasetDatabase

    def __post_init__(self) -> None:
        self._index = None
        self._source_hashes: list[str] = []
        self._manifest: dict[str, Any] = {}

    def _ensure_loaded(self) -> None:
        if self._index is not None:
            return
        import faiss  # type: ignore

        retrieval = self.config.retrieval
        if not retrieval.index_path.is_file():
            raise FileNotFoundError(f"FAISS 索引不存在: {retrieval.index_path}")
        self._manifest = json.loads(retrieval.manifest_path.read_text(encoding="utf-8"))
        indexed_model = self._manifest.get("model_name")
        if indexed_model != retrieval.model_name:
            raise RuntimeError(
                f"FAISS index model mismatch: index={indexed_model!r}, "
                f"query={retrieval.model_name!r}; rebuild the index"
            )
        self._source_hashes = (retrieval.index_dir / "source_hashes.txt").read_text().split()
        index = faiss.read_index(str(retrieval.index_path))
        if index.ntotal != len(self._source_hashes):
            raise RuntimeError("FAISS index and source_hashes.txt differ in length; rebuild the index")
        LOGGER.info("加载检索索引: %s vectors=%s", retrieval.index_path, index.ntotal)
        self._index = index

    def _embed_query(self, description: str) -> np.ndarray:
        """Same API, model and prefix as the reference index."""
        retrieval = self.config.retrieval
        if not retrieval.embedding_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (query embeddings use the OpenRouter API)")
        response = requests.post(
            f"{retrieval.embedding_base_url}/embeddings",
            headers={"Authorization": f"Bearer {retrieval.embedding_api_key}"},
            json={"model": retrieval.model_name, "input": [f"{self._manifest['query_prefix']}{description.strip()}"]},
            timeout=60,
        )
        response.raise_for_status()
        vector = np.asarray([response.json()["data"][0]["embedding"]], dtype="float32")
        if vector.shape[1] != self._index.d:
            raise RuntimeError(f"FAISS index dimension {self._index.d} differs from query dimension {vector.shape[1]}")
        return vector / np.linalg.norm(vector)

    def search(
        self,
        description: str,
        top_k: int,
        category: str,
        compiler_version: str,
        exclude_address: str | None = None,
        exclude_addresses: set[str] | None = None,
    ) -> list[TemplateMatch]:
        """Return at most top-k call chains (one per source_hash), excluding scores below the threshold.

        A call chain qualifies if one of its functions is in a contract of the same Solidity version line (and category,
        if given) and not excluded; that function (lowest id) represents it."""
        min_similarity = self.config.retrieval.min_similarity
        if top_k < 1:
            raise ValueError("top_k must be positive")
        version_line = solidity_version_line(compiler_version)
        self._ensure_loaded()
        assert self._index is not None
        query_vector = self._embed_query(description)

        total = int(self._index.ntotal)
        if total <= 0:
            return []
        excluded = {address.lower() for address in (exclude_addresses or set())}
        if exclude_address:
            excluded.add(exclude_address.lower())

        def qualifies(row) -> bool:
            if row["address"].lower() in excluded:
                return False
            try:
                return solidity_version_line(row["compiler_version"]) == version_line
            except ValueError:
                return False

        limit = min(total, max(top_k, top_k * 5))
        while True:
            scores, ids = self._index.search(query_vector, limit)
            hits = [(float(score), self._source_hashes[idx]) for score, idx in zip(scores[0], ids[0]) if idx >= 0]
            rows_by_hash = self.dataset_db.get_many([source_hash for _, source_hash in hits], category)

            matches: list[TemplateMatch] = []
            for score, source_hash in hits:
                if min_similarity is not None and score < min_similarity:
                    return matches
                row = next(filter(qualifies, rows_by_hash.get(source_hash, [])), None)
                if row is None:
                    continue
                matches.append(
                    TemplateMatch(
                        id=int(row["id"]),
                        category=str(row["category"]),
                        contract_address=str(row["address"]),
                        function_name=str(row["function_name"]),
                        logic_description=str(row["description"]),
                        dsl=row["dsl"],
                        source_file=None,
                        source_code=self.dataset_db.call_chain(int(row["id"])),
                        description=str(row["description"]),
                        compiler_version=str(row["compiler_version"]),
                        score=score,
                    )
                )
                if len(matches) >= top_k:
                    return matches

            if limit >= total:
                return matches
            limit = min(total, limit * 2)
