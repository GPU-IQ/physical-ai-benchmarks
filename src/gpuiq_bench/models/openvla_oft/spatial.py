"""Offline Spatial L1 policy. Requires reviewed OpenVLA-OFT source in the HF env."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..base import ActionOutput, ModelAdapter, ModelMetadata

LOCK = json.loads(Path(__file__).with_name("lock.json").read_bytes())
KEY = "libero_spatial_no_noops"


def verify_snapshot(root):
    for name, expected in LOCK["files"].items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("snapshot mismatch: " + name)
    stats = json.loads((root / "dataset_statistics.json").read_bytes())
    if KEY not in stats:
        raise ValueError("wrong statistics")
    return stats


def finite(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape}")
    return a


def control(actions):
    a = finite(actions, (8, 7)).astype(float)
    a[:, 6] = -np.sign(2 * a[:, 6] - 1)
    return a


class SpatialHF(ModelAdapter):
    shape = None

    def initialize(self, config):
        self.root = Path(config["snapshot"])
        self.load_checkpoint(config["model"], config["revision"])

    def load_checkpoint(self, checkpoint_identifier, revision=None):
        if (checkpoint_identifier, revision) != (LOCK["model"], LOCK["revision"]):
            raise ValueError("wrong checkpoint")
        stats = verify_snapshot(self.root)
        import torch
        from experiments.robot import openvla_utils as oft
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

        if not torch.cuda.is_available() or (NUM_ACTIONS_CHUNK, ACTION_DIM, PROPRIO_DIM) != (
            8,
            7,
            8,
        ):
            raise RuntimeError("requires CUDA and LIBERO constants")
        from transformers.models.llama import modeling_llama

        from .attention import check_layers, verify_attention

        verify_attention(modeling_llama.__file__)
        self.oft = oft
        self.model, loading = oft.OpenVLAForActionPrediction.from_pretrained(
            str(self.root),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(loading.values()):
            raise ValueError(str(loading))
        check_layers(self.model, modeling_llama.LlamaSdpaAttention)
        self.model.norm_stats = stats
        self.model.vision_backbone.set_num_images_in_input(2)
        self.model.eval().cuda()
        oft.AutoConfig.register("openvla", oft.OpenVLAConfig, exist_ok=True)
        oft.AutoImageProcessor.register(
            oft.OpenVLAConfig, oft.PrismaticImageProcessor, exist_ok=True
        )
        self.processor = oft.PrismaticProcessor.from_pretrained(
            str(self.root), local_files_only=True
        )
        d = self.model.llm_dim
        self.head = oft.L1RegressionActionHead(input_dim=d, hidden_dim=d, action_dim=7)
        self.projector = oft.ProprioProjector(llm_dim=d, proprio_dim=8)
        for module, name in [(self.head, "action_head"), (self.projector, "proprio_projector")]:
            state = torch.load(
                self.root / (name + "--150000_checkpoint.pt"), map_location="cpu", weights_only=True
            )
            module.load_state_dict(
                {k.removeprefix("module."): v for k, v in state.items()}, strict=True
            )
            module.eval().to(device="cuda", dtype=torch.bfloat16)

    def select_adapter(self, adapter_id):
        if adapter_id is not None:
            raise ValueError("merged checkpoint only")

    def preprocess_observation(self, image, proprio_state=None):
        state = finite(proprio_state, (8,))
        if tuple(image) != ("agentview", "wrist"):
            raise ValueError("view order")
        views = []
        for a in image.values():
            if finite(a, (256, 256, 3)).dtype != np.uint8:
                raise ValueError("RGB8 required")
            views.append(self.oft.resize_image_for_policy(a[::-1, ::-1].copy(), 224))
        images = self.oft.prepare_images_for_vla(views, SimpleNamespace(center_crop=True))
        stats = self.model.norm_stats[KEY]["proprio"]
        norm = self.oft.normalize_proprio(state, stats)
        return images, finite(norm, (8,)), state.copy()

    def preprocess_instruction(self, instruction):
        if not instruction.strip():
            raise ValueError("missing instruction")
        return f"In: What action should the robot take to {instruction.lower()}?\nOut:"

    def submit_inference(self, preprocessed_observation, preprocessed_instruction):
        import torch

        views, state, raw = preprocessed_observation
        with torch.inference_mode():
            inputs, wrist = [
                self.processor(preprocessed_instruction, v).to("cuda", dtype=torch.bfloat16)
                for v in views
            ]
            inputs["pixel_values"] = torch.cat(
                [inputs["pixel_values"], wrist["pixel_values"]], dim=1
            )
            trace = {k: v.float().cpu().numpy().copy() for k, v in inputs.items()}
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            actions, hidden = self.model.predict_action(
                **inputs,
                unnorm_key=KEY,
                do_sample=False,
                proprio=state,
                proprio_projector=self.projector,
                action_head=self.head,
                use_film=False,
            )
            end.record()
            end.synchronize()
            normalized = self.head.predict_action(hidden)
            if normalized.shape != (1, 8, 7):
                raise ValueError("unexpected L1 shape")
            return dict(
                trace,
                normalized=normalized[0].float().cpu().numpy(),
                physical=actions,
                hidden=hidden.float().cpu().numpy(),
                state=state,
                raw_state=raw,
                cuda_ms=start.elapsed_time(end),
            )

    def replay(self, data):
        row = json.loads(data)
        views = {name: np.asarray(row[name], dtype=np.uint8) for name in row["order"]}
        obs = self.preprocess_observation(views, row["state"])
        result = self.submit_inference(obs, self.preprocess_instruction(row["task"]))
        output = self.extract_actions(result)
        return dict(
            result,
            key=[row[k] for k in ("robot", "episode", "request")],
            digest=hashlib.sha256(data).hexdigest(),
            revision=LOCK["revision"],
            stats=LOCK["files"]["dataset_statistics.json"],
            gripper=output.gripper_state,
        )

    def extract_actions(self, inference_result):
        finite(inference_result["normalized"], (8, 7))
        a = finite(inference_result["physical"], (8, 7))
        self.shape = a.shape
        return ActionOutput(a, inference_result["hidden"], True, control(a)[:, 6])

    def report_action_shape(self):
        if self.shape is None:
            raise RuntimeError("no observed chunk")
        return self.shape

    def metadata(self):
        h, d = self.report_action_shape()
        return ModelMetadata(LOCK["model"], LOCK["revision"], True, "MIT", d, h)


def custom_backend():
    raise RuntimeError("custom OFT backend blocked pending provenance and interface review")
