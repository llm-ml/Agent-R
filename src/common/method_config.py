"""Shared method configuration for independently launched pipeline stages."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class MethodConfig:
    slate_size: int = 50
    planner_down: float = 0.5
    planner_up: float = 2.0
    coherence_k: int = 10
    agreement_threshold: int = 3
    profile_top_categories: int = 8
    profile_top_brands: int = 5
    memory_model_tag: str = "qwen2p5_7b_instruct"

    def __post_init__(self):
        for name in ("slate_size", "coherence_k", "agreement_threshold",
                     "profile_top_categories", "profile_top_brands"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.slate_size < 2:
            raise ValueError("slate_size must be at least 2")
        if self.agreement_threshold > 4:
            raise ValueError("agreement_threshold cannot exceed the auxiliary route count")
        if not (math.isfinite(self.planner_down) and math.isfinite(self.planner_up)
                and 0 < self.planner_down <= 1 <= self.planner_up):
            raise ValueError("Planner multipliers must satisfy 0 < down <= 1 <= up")


def load_method_config():
    default = Path(__file__).resolve().parents[2] / "configs" / "method.yaml"
    path = Path(os.environ.get("AGENTR_METHOD_CONFIG", default))
    with path.open(encoding="utf-8") as handle:
        return MethodConfig(**(yaml.safe_load(handle) or {}))


METHOD = load_method_config()
