"""Experiment manifest loading, construction, and validation.

Every benchmark run produces a manifest.json conforming to
results/schemas/experiment-manifest.schema.json. This module is the single
place that schema is loaded and validated from — do not hand-roll
jsonschema.validate() calls elsewhere in the codebase.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

SCHEMA_VERSION = "0.1.0"


def _schema_path() -> Path:
    # results/schemas/ lives at the repo root, not inside the installed
    # package — this resolves it relative to this file regardless of
    # whether the package is installed editable or built.
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "results" / "schemas" / "experiment-manifest.schema.json"


def load_schema() -> dict[str, Any]:
    with open(_schema_path(), encoding="utf-8") as f:
        return json.load(f)


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Return a list of human-readable validation errors. Empty list means valid.

    Deliberately returns errors rather than raising, so callers (CLI, tests)
    can decide how to present failures instead of catching exceptions.
    """
    schema = load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(manifest), key=lambda e: e.path)
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors]


@dataclass
class GitInfo:
    commit: str
    dirty: bool

    @classmethod
    def from_repo(cls, repo_root: Path | None = None) -> GitInfo:
        cwd = repo_root or Path(__file__).resolve().parents[3]
        try:
            commit = (
                subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                .stdout.strip()
            )
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            dirty = bool(status.strip())
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Not a git checkout (e.g. a released tarball) — record that
            # honestly rather than fabricating a commit hash.
            commit = "unknown"
            dirty = True
        return cls(commit=commit, dirty=dirty)


@dataclass
class ServingEngineInfo:
    name: str
    version: str
    commit: str | None = None
    source: str = "pypi-release"

    def __post_init__(self) -> None:
        if self.commit is None and self.source not in {
            "pypi-release",
            "conda-release",
        }:
            raise ValueError(
                "commit is None but source is not a release channel — "
                "either record the real commit or set source correctly. "
                "Never leave this ambiguous (spec: no fabricated/implied "
                "reproducibility metadata)."
            )


@dataclass
class ExperimentManifest:
    """Builder for a schema-conformant manifest. Use .to_dict() + validate_manifest()
    before writing manifest.json, never write unvalidated manifests."""

    experiment_id: str
    timestamp_utc: str
    track: str
    profile: str
    git: GitInfo
    hardware: dict[str, Any]
    software: dict[str, Any]
    model: dict[str, Any]
    dataset: dict[str, Any]
    execution: dict[str, Any]
    results_summary: dict[str, Any] = field(default_factory=dict)
    known_limitations: list[str] = field(default_factory=list)
    validation_status: str = "unvalidated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "timestamp_utc": self.timestamp_utc,
            "track": self.track,
            "profile": self.profile,
            "git": {"commit": self.git.commit, "dirty": self.git.dirty},
            "hardware": self.hardware,
            "software": self.software,
            "model": self.model,
            "dataset": self.dataset,
            "execution": self.execution,
            "results_summary": self.results_summary,
            "known_limitations": self.known_limitations
            or ["none recorded — see docs/methodology before trusting this"],
            "validation_status": self.validation_status,
        }
