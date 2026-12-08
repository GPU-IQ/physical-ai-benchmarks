"""Static registry of benchmark tracks (spec §7). Not a stub — this really
is just reference metadata, no benchmark logic lives here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackInfo:
    id: str
    name: str
    priority: str
    implemented: bool


TRACKS: list[TrackInfo] = [
    TrackInfo("A", "Reference model numerical correctness", "P0", False),
    TrackInfo("B", "Action-chunk normalization", "P0", False),
    TrackInfo("C", "Unified latency and throughput measurement", "P0", False),
    TrackInfo("D", "Cache-controlled and representative workloads", "P0", False),
    TrackInfo("E", "Action-head batching and optimization", "P1", False),
    TrackInfo("F", "GPU profiling and bottleneck isolation", "P1", False),
    TrackInfo("G", "vLLM scheduler optimization", "P1", False),
    TrackInfo("H", "Multi-LoRA serving", "P1", False),
    TrackInfo("I", "LIBERO physical task evaluation", "P1", False),
    TrackInfo("J", "Robot fleet simulator", "P1", False),
    TrackInfo("K", "Distributed edge network benchmarking", "P2", False),
    TrackInfo("L", "MIG and GPU partitioning", "P2", False),
    TrackInfo("M", "Cost and energy efficiency", "P2", False),
    TrackInfo("N", "Sustained-load reliability", "P2", False),
    TrackInfo("O", "Tenant fairness and noisy-neighbor testing", "P2", False),
    TrackInfo("P", "Dual-GPU scaling", "P2", False),
]
