from __future__ import annotations

import pytest

from gpuiq_bench.core.manifest import (
    ExperimentManifest,
    GitInfo,
    ServingEngineInfo,
    validate_manifest,
)


def _valid_minimal_manifest() -> dict:
    return ExperimentManifest(
        experiment_id="test-0001",
        timestamp_utc="2026-12-08T00:00:00Z",
        track="C",
        profile="smoke",
        git=GitInfo(commit="deadbeef", dirty=False),
        hardware={
            "gpu_uuids_or_sanitized_ids": ["GPU-fake-uuid"],
            "driver_version": "595.91.07",
            "cuda_version": "13.2",
        },
        software={
            "pytorch_version": "2.14.0",
            "serving_engine": {
                "name": "vllm",
                "version": "0.34.0",
                "commit": None,
                "source": "pypi-release",
            },
        },
        model={
            "identifier": "openvla-vanilla-vllm",
            "revision_or_commit": "main",
            "checkpoint_sha256": "0" * 64,
            "is_reference_checkpoint": False,
        },
        dataset={
            "identifier": "bridge_orig",
            "revision": "0.0.1",
            "license": "CC-BY-4.0",
        },
        execution={
            "concurrency_or_rate": 1,
            "warmup_requests": 2,
            "random_seed": 0,
            "raw_request_count": 10,
            "successful_request_count": 10,
            "failed_or_timeout_count": 0,
        },
        known_limitations=["smoke test, not publication-grade"],
        validation_status="unvalidated",
    ).to_dict()


def test_valid_manifest_passes_schema():
    errors = validate_manifest(_valid_minimal_manifest())
    assert errors == []


def test_missing_required_field_fails_schema():
    manifest = _valid_minimal_manifest()
    del manifest["track"]
    errors = validate_manifest(manifest)
    assert errors
    assert any("track" in e for e in errors)


def test_known_limitations_defaults_to_nonempty():
    manifest = ExperimentManifest(
        experiment_id="test-0002",
        timestamp_utc="2026-12-08T00:00:00Z",
        track="A",
        profile="smoke",
        git=GitInfo(commit="deadbeef", dirty=False),
        hardware={
            "gpu_uuids_or_sanitized_ids": [],
            "driver_version": "x",
            "cuda_version": "x",
        },
        software={
            "pytorch_version": "x",
            "serving_engine": {
                "name": "vllm",
                "version": "x",
                "commit": None,
                "source": "pypi-release",
            },
        },
        model={
            "identifier": "x",
            "revision_or_commit": "x",
            "checkpoint_sha256": "0" * 64,
            "is_reference_checkpoint": False,
        },
        dataset={"identifier": "x", "revision": "x", "license": "x"},
        execution={
            "concurrency_or_rate": 1,
            "warmup_requests": 0,
            "random_seed": 0,
            "raw_request_count": 1,
            "successful_request_count": 1,
            "failed_or_timeout_count": 0,
        },
    ).to_dict()
    assert manifest["known_limitations"] != []


def test_serving_engine_info_rejects_ambiguous_null_commit():
    # commit=None with a non-release source is exactly the ambiguous state
    # CLAUDE.md warns against — must raise, not silently accept.
    with pytest.raises(ValueError):
        ServingEngineInfo(name="vllm", version="0.0.0", commit=None, source="source-build")


def test_serving_engine_info_allows_null_commit_for_release():
    info = ServingEngineInfo(name="vllm", version="0.34.0", commit=None, source="pypi-release")
    assert info.commit is None
