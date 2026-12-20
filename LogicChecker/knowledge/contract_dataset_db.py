from __future__ import annotations

from collections import defaultdict
import sqlite3
from pathlib import Path
from typing import Sequence


class ContractDatasetDatabase:
    """Reference call chains: data/sourcify_call_chains.db (functions, contracts, descriptions keyed by source_hash)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        if not self.db_path.is_file():
            raise FileNotFoundError(f"调用链库不存在: {self.db_path}")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self.conn.close()

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS count FROM descriptions").fetchone()
        return int(row["count"]) if row else 0

    def get_many(self, source_hashes: Sequence[str], category: str = "") -> dict[str, list[sqlite3.Row]]:
        """Function rows of these call chains (only in contracts of this category, if given), by source_hash, lowest
        id first."""
        rows: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for start in range(0, len(source_hashes), 900):
            chunk = list(source_hashes[start : start + 900])
            placeholders = ",".join("?" for _ in chunk)
            for row in self.conn.execute(
                f"""
                SELECT f.id, f.source_hash, f.address, f.function_name, c.category, c.compiler_version,
                       d.description, d.dsl
                FROM functions f
                JOIN contracts c USING (address)
                JOIN descriptions d USING (source_hash)
                WHERE f.source_hash IN ({placeholders}) AND (? = '' OR lower(c.category) = lower(?))
                ORDER BY f.id
                """,
                [*chunk, category, category],
            ):
                rows[row["source_hash"]].append(row)
        return rows

    def call_chain(self, function_id: int) -> str:
        row = self.conn.execute("SELECT call_chain FROM functions WHERE id = ?", (function_id,)).fetchone()
        return str(row["call_chain"])
