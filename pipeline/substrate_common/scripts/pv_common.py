#!/usr/bin/env python3
"""Frozen candidate substrate access (CPU): the planner-conditioned top-K slates built by
candidate_adaptation/scripts/stage1_build_planner.py."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAND = HERE.parent.parent / "candidate_adaptation" / "scripts"
if str(CAND) not in sys.path:
    sys.path.insert(0, str(CAND))

from pr_common import (  # noqa: E402
    ROOT as ROOT, FINAL_K, all_metrics as all_metrics,
)

CAND_DIR = HERE.parent.parent / "candidate_adaptation"


def load_frozen(ds):
    """frozen_<ds>.pkl -> {frozen: {split: {uid: slate}}, titles, user_meta, meta}."""
    p = CAND_DIR / "artifacts" / f"frozen_{ds}.pkl"
    if not p.exists():
        raise FileNotFoundError(f"frozen substrate not found: {p}\n"
                                f"Build it with candidate_adaptation/scripts/stage1_build_planner.py --dataset {ds}")
    blob = pickle.load(open(p, "rb"))
    saved_k = blob.get("meta", {}).get("slate_size", 50)
    if saved_k != FINAL_K:
        raise ValueError("Cached slate_size differs from method configuration; rebuild candidate data")
    return blob
