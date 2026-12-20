from __future__ import annotations

from dataclasses import replace
import logging

from ..config import AppConfig
from ..knowledge.contract_dataset_db import ContractDatasetDatabase
from ..knowledge.contract_dataset_faiss import ContractDatasetFaissIndex
from ..knowledge.retrieval_prefilter import (
    PREFILTER_MODE,
    extract_param_types_from_source,
    extract_return_types_from_source,
)
from ..runtime.models import FunctionDescription, RetrievalResult, TargetFunction, TemplateMatch


LOGGER = logging.getLogger("logicscan.retrieve")


class RetrieveAgent:
    role = "RetrieveAgent"

    def __init__(self, config: AppConfig):
        self.config = config
        self.dataset_db = ContractDatasetDatabase(config.retrieval.contract_dataset_db_path)
        self.index = ContractDatasetFaissIndex(config, self.dataset_db)

    def close(self) -> None:
        self.dataset_db.close()

    def run(
        self,
        function: TargetFunction,
        description: FunctionDescription,
        category: str | None = None,
        compiler_version: str | None = None,
        target_address: str | None = None,
        exclude_addresses: set[str] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        if self.dataset_db.count() == 0:
            raise RuntimeError(f"{self.config.retrieval.contract_dataset_db_path} 没有描述，无法执行第三步检索")
        resolved_top_k = top_k or self.config.retrieval.top_k
        min_similarity = self.config.retrieval.min_similarity
        if min_similarity is not None:
            LOGGER.info("粗召回相似度阈值: score >= %s", min_similarity)
        LOGGER.info(
            "RetrieveAgent 开始: function=%s category_filter=%s top_k=%s",
            function.name,
            category or "none",
            resolved_top_k,
        )
        coarse_matches = self.index.search(
            description=description.description,
            top_k=resolved_top_k,
            category=category or "",
            compiler_version=compiler_version or "",
            exclude_address=target_address,
            exclude_addresses=exclude_addresses,
        )
        coarse_matches = [
            replace(
                match,
                retrieval_score=match.score,
                coarse_rank=index,
            )
            for index, match in enumerate(coarse_matches, start=1)
        ]
        LOGGER.info(
            "RetrieveAgent 粗召回完成: function=%s candidates=%s",
            function.name,
            len(coarse_matches),
        )
        LOGGER.debug(
            "RetrieveAgent 相似度检索 Top11 完整内容: function=%s query_description=%s top11=%s",
            function.name,
            description.description,
            [
                {
                    "rank": match.coarse_rank,
                    "id": match.id,
                    "contract_address": match.contract_address,
                    "function_name": match.function_name,
                    "category": match.category,
                    "compiler_version": match.compiler_version,
                    "function_index": match.function_index,
                    "retrieval_score": match.retrieval_score if match.retrieval_score is not None else match.score,
                    "description": match.description or "",
                    "logic_description": match.logic_description,
                    "dsl": match.dsl or "",
                    "source_code": match.source_code,
                }
                for match in coarse_matches[:11]
            ],
        )
        LOGGER.debug(
            "RetrieveAgent 粗召回明细: function=%s candidates=%s",
            function.name,
            [
                {
                    "coarse_rank": match.coarse_rank,
                    "id": match.id,
                    "function": match.function_name,
                    "category": match.category,
                    "retrieval_score": round(
                        match.retrieval_score if match.retrieval_score is not None else match.score,
                        6,
                    ),
                }
                for match in coarse_matches
            ],
        )
        filtered_matches = coarse_matches
        LOGGER.info(
            "RetrieveAgent 函数签名预筛已跳过: function=%s kept=%s removed=%s",
            function.name,
            len(filtered_matches),
            0,
        )
        LOGGER.debug(
            "RetrieveAgent 函数签名预筛跳过明细: function=%s kept_candidates=%s",
            function.name,
            [
                {
                    "coarse_rank": match.coarse_rank,
                    "id": match.id,
                    "function": match.function_name,
                    "candidate_param_types": extract_param_types_from_source(match.source_code),
                    "candidate_return_types": extract_return_types_from_source(match.source_code),
                    "retrieval_score": round(
                        match.retrieval_score if match.retrieval_score is not None else match.score,
                        6,
                    ),
                }
                for match in filtered_matches
            ],
        )

        final_matches = sorted(
            filtered_matches,
            key=lambda item: item.retrieval_score if item.retrieval_score is not None else item.score,
            reverse=True,
        )[:resolved_top_k]

        LOGGER.info("RetrieveAgent 完成: function=%s matches=%s", function.name, len(final_matches))
        for rank, match in enumerate(final_matches, start=1):
            LOGGER.info(
                "RetrieveAgent 保留候选: target=%s rank=%s candidate_id=%s candidate_function=%s "
                "category=%s retrieval_score=%.6f",
                function.name,
                rank,
                match.id,
                match.function_name,
                match.category,
                match.retrieval_score if match.retrieval_score is not None else match.score,
            )
        return RetrievalResult(
            matches=final_matches,
            final_top_k=resolved_top_k,
            prefilter_mode=PREFILTER_MODE,
            prefilter_bucket="disabled",
            min_similarity=min_similarity,
        )
