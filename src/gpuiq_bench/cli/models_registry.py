"""Loads the model/serving-combination registry from configs/models/*.yaml.

This is real, working code (not a stub) — it reads whatever .yaml files
exist under configs/models/, so adding a new model config is enough to make
it show up in `gpuiq-bench list-models`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _configs_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "models"


@dataclass
class ModelEntry:
    id: str
    display_name: str
    purpose: str
    serving_engine: str
    is_reference_checkpoint: bool
    status: str
    raw: dict[str, Any]


def list_models() -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    for path in sorted(_configs_dir().glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        entries.append(
            ModelEntry(
                id=raw["id"],
                display_name=raw["display_name"],
                purpose=raw.get("purpose", ""),
                serving_engine=raw.get("serving_engine", ""),
                is_reference_checkpoint=bool(raw.get("is_reference_checkpoint", False)),
                status=raw.get("status", "scaffolded"),
                raw=raw,
            )
        )
    return entries
