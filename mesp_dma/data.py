from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REQUIRED_PAIR_COLUMNS = ["drug_idx0", "microbe_idx0", "label"]


def load_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "dataset",
        "n_drugs",
        "n_microbes",
        "drug_static_similarities",
        "microbe_static_similarities",
        "embedding_dir",
        "text_keys",
        "folds",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Configuration lacks keys: {sorted(missing)}")
    return config


def read_names(path: str | Path) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
