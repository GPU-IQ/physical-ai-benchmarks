"""Common model-adapter interface (spec §6).

Every supported model/serving combination implements ModelAdapter. This is
the seam that lets Tracks B/C/D/E/F/etc. be written once against the
interface rather than once per model. Future models (GR00T, Pi-series,
other VLAs/WAMs) plug in here without touching benchmark/track code — but
are explicitly out of scope for v0.1 (spec §20), so no such adapters exist
yet.
"""

from gpuiq_bench.models.base import ActionOutput, ModelAdapter, ModelMetadata

__all__ = ["ActionOutput", "ModelAdapter", "ModelMetadata"]
