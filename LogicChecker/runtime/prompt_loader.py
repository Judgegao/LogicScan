from __future__ import annotations

from dataclasses import dataclass, field

from ..config import PromptConfig


@dataclass
class PromptLoader:
    config: PromptConfig
    _cache: dict[str, str] = field(default_factory=dict)

    def read(self, filename: str) -> str:
        if filename not in self._cache:
            path = self.config.base_dir / filename
            self._cache[filename] = path.read_text(encoding="utf-8").strip()
        return self._cache[filename]
