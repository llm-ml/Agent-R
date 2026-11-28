from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ArtifactManager:
    project_root: Path
    dataset_name: str

    def __post_init__(self) -> None:
        self.outputs_root = self.project_root / "outputs"
        self.indexes_dir = self.outputs_root / "indexes" / self.dataset_name
        self.split_cache_dir = self.outputs_root / "split_cache" / self.dataset_name
        for path in [
            self.indexes_dir,
            self.split_cache_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
