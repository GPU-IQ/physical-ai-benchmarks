"""Abstract model-adapter interface, per spec §6.

This defines the contract every model/serving combination must satisfy:
initialization, checkpoint loading, preprocessing, inference submission,
action extraction/denormalization, adapter selection, shape reporting,
metadata, and timing instrumentation. Concrete adapters live under
gpuiq_bench/models/<model_family>/ and gpuiq_bench/serving/<engine>/.

No concrete implementation is provided yet — this is the interface
scaffold Step 3 establishes; Tracks A-D wire real adapters against it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelMetadata:
    identifier: str
    revision_or_commit: str
    is_reference_checkpoint: bool
    license: str
    action_dim: int
    num_action_timesteps_per_request: int
    """Per spec Track B: never assume this equals action_dim. Must be
    verified directly from output tensors/model config, not inferred from
    action-marker-token counts."""


@dataclass(frozen=True)
class ActionOutput:
    """Raw and denormalized action output for one request.

    action_timesteps has shape (num_action_timesteps_per_request, action_dim)
    even for models (like vanilla OpenVLA) that only produce one timestep —
    callers should not special-case shape (1, action_dim) vs (N, action_dim).
    """

    action_timesteps: Any  # numpy.ndarray, typed loosely to avoid a hard numpy import here
    raw_logits_or_hidden_states: Any | None
    is_denormalized: bool
    gripper_state: Any | None = None
    nan_or_invalid: bool = False


class ModelAdapter(ABC):
    """Common interface every model/serving combination must implement."""

    @abstractmethod
    def initialize(self, config: dict[str, Any]) -> None:
        """One-time setup: load weights, build the serving engine, etc."""

    @abstractmethod
    def load_checkpoint(self, checkpoint_identifier: str, revision: str | None = None) -> None:
        """Load a specific checkpoint/revision. Must record the resolved
        revision and (if available) a content hash for manifest reproducibility."""

    @abstractmethod
    def select_adapter(self, adapter_id: str | None) -> None:
        """Select/attach a LoRA adapter, or None for the base model."""

    @abstractmethod
    def preprocess_observation(self, image: Any, proprio_state: Any | None = None) -> Any:
        """Image (and optionally proprioceptive state) preprocessing."""

    @abstractmethod
    def preprocess_instruction(self, instruction: str) -> Any:
        """Language instruction preprocessing/tokenization."""

    @abstractmethod
    def submit_inference(self, preprocessed_observation: Any, preprocessed_instruction: Any) -> Any:
        """Submit one request. Returns an engine-specific handle/future —
        callers use extract_actions() to get a typed ActionOutput."""

    @abstractmethod
    def extract_actions(self, inference_result: Any) -> ActionOutput:
        """Extract and denormalize actions from a raw inference result."""

    @abstractmethod
    def report_action_shape(self) -> tuple[int, int]:
        """Returns (num_action_timesteps_per_request, action_dim), verified
        from real output tensors/config — never hardcoded from assumption."""

    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Static metadata about the currently loaded model/checkpoint/adapter."""


@dataclass(frozen=True)
class RequestKey:
    run: str
    robot: str
    episode: str
    request: str
    chunk: str
