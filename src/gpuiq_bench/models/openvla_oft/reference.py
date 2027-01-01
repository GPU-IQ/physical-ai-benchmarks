"""Authorized offline HF only. A0 or one A1 stage per invocation."""

import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from time import monotonic_ns as now

import click
import numpy as np

from gpuiq_bench.core.bundle import digest
from gpuiq_bench.core.manifest import GitInfo, validate_manifest
from gpuiq_bench.core.storage import reserve

from .spatial import LOCK, SpatialHF, control


def episode(env, initial, policy, task, probe, emit):
    from experiments.robot.libero.libero_utils import quat2axisangle

    env.reset()
    obs = env.set_init_state(initial)
    for _ in range(10):
        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("terminated while settling")
    step = 0
    while step < 220:
        scheduled = now()
        state = np.concatenate(
            [
                obs["robot0_eef_pos"],
                quat2axisangle(obs["robot0_eef_quat"].copy()),
                obs["robot0_gripper_qpos"],
            ]
        )
        views = dict(agentview=obs["agentview_image"], wrist=obs["robot0_eye_in_hand_image"])
        inputs = policy.preprocess_observation(views, state)
        submitted = now()
        result = policy.submit_inference(inputs, policy.preprocess_instruction(task))
        received = now()
        output = policy.extract_actions(result)
        actions = control(output.action_timesteps)
        emit(
            "requests",
            request=step,
            chunk=step,
            scheduled=scheduled,
            submitted=submitted,
            queued=None,
            started=submitted,
            finished=received,
            received=received,
            deadline=None,
            cuda_ms=result["cuda_ms"],
            outcome="finite",
            views=list(views),
            state=state.tolist(),
        )
        used = 0
        if not probe:
            for action in actions:
                obs, _, done, _ = env.step(action.tolist())
                used += 1
                if done or step + used == 220:
                    break
        emit(
            "actions",
            request=step,
            chunk=step,
            generated=8,
            executed=used,
            valid_on_time=None,
            normalized=result["normalized"].tolist(),
            physical=result["physical"].tolist(),
            gripper=output.gripper_state.tolist(),
        )
        if probe:
            return "probe"
        if done:
            return "success"
        step += used
    return "failure"


@click.command()
@click.option("--root", type=click.Path(path_type=Path), required=True)
@click.option("--snapshot", type=click.Path(path_type=Path), required=True)
@click.option("--run-id", required=True)
@click.option("--stage", type=click.Choice(["A0", "1", "5", "50"]), required=True)
@click.option("--seed", type=int, default=7)
@click.option("--assets-revision", required=True)
def main(root, snapshot, run_id, stage, seed, assets_revision):
    from gpuiq_bench.telemetry.board import BoardMonitor

    path = reserve(root, run_id)
    monitor = None

    def save(name, data):
        with (path / name).open("x") as stream:
            json.dump(data, stream, allow_nan=False)

    try:
        import torch
        from experiments.robot.libero.libero_utils import get_libero_env
        from experiments.robot.robot_utils import set_seed_everywhere
        from libero.libero import benchmark
        from transformers.models.llama import modeling_llama

        from .attention import verify_attention

        attention = verify_attention(modeling_llama.__file__)
        set_seed_everywhere(seed)
        config = dict(
            seed=seed, stage=stage, unit="ns", clock="host-monotonic", settle=10, horizon=8
        )
        save("config.yaml", config)
        gpu = torch.cuda.get_device_properties(0)
        uuid = str(getattr(gpu, "uuid", "")).removeprefix("GPU-")
        monitor = BoardMonitor(path, "GPU-" + uuid)
        monitor.thread.start()
        manifest = dict(
            schema_version="0.2.0",
            experiment_id=run_id,
            synthetic=False,
            timestamp_utc=datetime.now(UTC).isoformat(),
            profile="development",
            validation_status="unvalidated",
            adapter="hf-oft",
            placement="cuda",
            execution=config,
            git=asdict(GitInfo.from_repo()),
            hardware=dict(cpu=platform.machine(), gpus=[gpu.name], cuda=torch.version.cuda),
            software=dict(
                **attention,
                python=platform.python_version(),
                packages={d.name: d.version for d in distributions()},
            ),
            model=dict(identifier=LOCK["model"], revision=LOCK["revision"], sha256=LOCK["files"]),
            dataset=dict(
                identifier="libero_spatial", revision=assets_revision, license="review required"
            ),
            known_limitations=["Unvalidated HF only. No deadlines or comparative claims."],
        )
        if validate_manifest(manifest):
            raise ValueError("manifest")
        save("manifest.json", manifest)
        (path / "LIMITATIONS.md").write_text(manifest["known_limitations"][0])
        policy = SpatialHF()
        policy.initialize(dict(LOCK, snapshot=snapshot))
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        probe = stage == "A0"
        if suite.n_tasks != 10:
            raise ValueError("Spatial suite")
        outcomes = []

        def emit(name, **row):
            with (path / (name + ".jsonl")).open("a") as stream:
                print(json.dumps(dict(context, **row), allow_nan=False), file=stream)

        for i in range(1 if probe else 10):
            env, task = get_libero_env(suite.get_task(i), "openvla", resolution=256)
            try:
                states = suite.get_task_init_states(i)
                for j in range(1 if probe else int(stage)):
                    context = dict(
                        run=run_id,
                        episode=f"{i}-{j}",
                        robot="sim",
                        task=task,
                        arm="hf",
                        init=j,
                        seed=seed,
                        delay_ms=0,
                    )
                    try:
                        outcome = episode(env, states[j], policy, task, probe, emit)
                    except BaseException:
                        emit("episodes", outcome="abort")
                        raise
                    emit("episodes", outcome=outcome)
                    emit(
                        "telemetry",
                        timestamp_ns=now(),
                        peak_bytes=torch.cuda.max_memory_allocated(),
                    )
                    outcomes.append(outcome)
            finally:
                env.close()
        save("gpu-summary.json", monitor.finish())
        save(
            "summary.json",
            dict(attempted=len(outcomes), success=outcomes.count("success") if not probe else None),
        )
        save("status.json", "complete")
    except BaseException as exc:
        if monitor and monitor.thread.is_alive():
            monitor.stop.set()
            monitor.thread.join()
        save("FAILED", type(exc).__name__)
        raise
    finally:
        save("checksums.json", {p.name: digest(p) for p in path.iterdir()})


if __name__ == "__main__":
    main()
