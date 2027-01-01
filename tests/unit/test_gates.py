import numpy as np
import pytest

from gpuiq_bench.models.openvla_oft.gates import freeze, paired, parity
from gpuiq_bench.models.openvla_oft.spatial import LOCK, SpatialHF, control, custom_backend


def test_boundary():
    model = SpatialHF()
    with pytest.raises(RuntimeError):
        custom_backend()
    with pytest.raises(ValueError):
        model.load_checkpoint("bridge")
    with pytest.raises(ValueError):
        model.preprocess_observation({}, None)
    with pytest.raises(ValueError):
        model.preprocess_observation({"wrist": 0, "agentview": 1}, np.zeros(8))
    with pytest.raises(ValueError):
        freeze([])
    for chunk in [np.zeros((5, 7)), np.zeros((9, 7)), np.full((8, 7), np.nan)]:
        with pytest.raises(ValueError):
            control(chunk)


def test_parity():
    a = np.zeros((8, 7))
    r = dict(
        key=["robot1", "e", "q"],
        digest="fixture",
        state=np.zeros(8),
        physical=a,
        normalized=a,
        gripper=np.ones(8),
        input_ids=[1],
        attention_mask=[1],
        pixel_values=[1, 2],
        revision=LOCK["revision"],
        stats=LOCK["files"]["dataset_statistics.json"],
    )
    assert parity(r, r)["within_debug_target"]
    assert not parity(r, r | dict(normalized=a + 0.1))["within_debug_target"]
    for k, v in dict(
        key=["robot2", "e", "q"],
        gripper=-np.ones(8),
        stats="bridge",
        state=None,
        pixel_values=[2, 1],
        attention_mask=[0],
        input_ids=[2],
        revision="main",
    ).items():
        with pytest.raises(ValueError):
            parity(r, r | {k: v})


def test_pairs():
    rows = [
        dict(
            task=t,
            seed=s,
            init=0,
            delay_ms=0,
            arm=a,
            outcome="success" if a == "hf" or t == 1 else "abort",
        )
        for t in range(2)
        for s in range(2)
        for a in ["hf", "custom"]
    ]
    result = paired(rows)
    assert result["total"]["hf_only"] == 2 and result["exploratory_lower95"] <= -0.5
    assert result["status"] == "inconclusive"
    for invalid in [rows[:-1], rows + rows, rows + [rows[0] | dict(delay_ms=1)]]:
        with pytest.raises(ValueError):
            paired(invalid)


def test_episode_contract(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gpuiq_bench.models.openvla_oft.reference import episode

    monkeypatch.setitem(
        sys.modules,
        "experiments.robot.libero.libero_utils",
        SimpleNamespace(quat2axisangle=lambda q: q[:3]),
    )

    class Env:
        steps = 0

        def reset(self):
            pass

        def set_init_state(self, initial):
            return {}

        def step(self, action):
            self.steps += 1
            return (
                dict(
                    robot0_eef_pos=np.zeros(3),
                    robot0_eef_quat=np.zeros(4),
                    robot0_gripper_qpos=np.zeros(2),
                    agentview_image=1,
                    robot0_eye_in_hand_image=2,
                ),
                0,
                self.steps == 19,
                {},
            )

    class Fixture(SpatialHF):
        def preprocess_observation(self, views, state):
            assert list(views.values()) == [1, 2] and state.shape == (8,)

        def submit_inference(self, *args):
            return dict(
                normalized=np.zeros((8, 7)), physical=np.zeros((8, 7)), hidden=None, cuda_ms=None
            )

    events = []

    def emit(name, **data):
        if name == "actions":
            events.append(data["executed"])

    assert episode(Env(), 0, Fixture(), "test", True, emit) == "probe"
    assert episode(Env(), 0, Fixture(), "test", False, emit) == "success"
    assert events == [0, 8, 1]


def test_frozen_input(tmp_path, monkeypatch):
    from gpuiq_bench.models.openvla_oft import gates

    monkeypatch.setattr(gates, "freeze", lambda records: [b"{}", b"{}"])
    directory = tmp_path / "frozen"
    lock = gates.freeze_corpus([], directory)
    import json

    assert [
        json.loads(line) for line in (directory / "observations.jsonl").read_bytes().splitlines()
    ] == [{}, {}]
    (directory / "observations.jsonl").write_text("corrupt")
    with pytest.raises(ValueError):
        gates.compare_corpus(directory, lock["sha256"], None, None)


def test_attention_identity(tmp_path):
    from types import SimpleNamespace

    from gpuiq_bench.models.openvla_oft.attention import check_layers, verify_attention

    path = tmp_path / "modeling_llama.py"
    path.write_text("version = '4.40.1'")
    with pytest.raises(RuntimeError, match="Unverified"):
        verify_attention(path)
    layer = SimpleNamespace(self_attn=object())
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    check_layers(model, object)
    with pytest.raises(RuntimeError, match="bidirectional"):
        check_layers(model, str)


def test_trace_report(tmp_path):
    from gpuiq_bench.models.openvla_oft.trace_report import compare

    ref, custom = tmp_path / "ref", tmp_path / "custom"
    ref.mkdir()
    custom.mkdir()
    a = np.zeros((8, 7))
    shared = dict(
        robot="sim",
        episode="e",
        request=1,
        obs="digest",
        state=np.zeros(8),
        gripper=np.ones(8),
        normalized=a,
        physical=a,
        input_ids=np.array([[1, 4]]),
    )
    px = np.zeros((2, 6, 224, 224), dtype=np.uint8)
    h = np.zeros((56, 4096))
    np.savez(ref / "0.npz", **shared, hidden=h[None], pixel_values=px.reshape(1, 12, 224, 224))
    ids = [1] + [32000] * 512 + [31745, 4, 29871] + [31744] * 56 + [2]
    values = dict(shared, hidden=h, pixels=px, actual_ids=ids, positions=np.arange(len(ids)))
    np.savez(custom / "0.npz", **values)
    result = compare(ref, custom, 1)
    assert result["threshold_met"] and not any(result["mismatches"].values())
    np.savez(custom / "0.npz", **dict(values, normalized=a + 0.06))
    assert not compare(ref, custom, 1)["threshold_met"]
    np.savez(custom / "0.npz", **dict(values, robot="other"))
    with pytest.raises(ValueError):
        compare(ref, custom, 1)
