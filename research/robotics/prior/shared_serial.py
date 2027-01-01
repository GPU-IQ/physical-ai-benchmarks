"""Single-owner, in-process OpenVLA-OFT serial serving prototype.

Call submit from client threads and serve_one from the model owner thread.
One stateless predictor is reused. No GPU, sockets or timing mocks on import.
"""

from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from queue import PriorityQueue, Full
from threading import Lock, get_ident
from time import monotonic_ns


@dataclass(frozen=True)
class Reply:
    key: tuple
    status: str
    submitted: int
    started: int | None
    finished: int
    actions: object = None


def spatial_predictor(model):
    """Wrap one initialized SpatialHF. Preserve the native camera order."""

    def predict(obs):
        images = {name: obs[name] for name in ("agentview", "wrist")}
        return model.submit_inference(
            model.preprocess_observation(images, obs["state"]),
            model.preprocess_instruction(obs["task"]),
        )

    return predict


class Broker:
    def __init__(self, predict, capacity, clock=monotonic_ns, edf=False):
        if capacity < 1:
            raise ValueError("positive queue capacity required")
        self.predict, self.clock, self.edf = predict, clock, edf
        self.queue = PriorityQueue(capacity)
        self.lock, self.owner = Lock(), get_ident()
        self.last, self.serial = {}, 0

    def submit(self, robot, sequence, observation, deadline):
        """Monotonically increasing IDs per robot per run. Local absolute deadline in ns."""
        key = (robot, sequence)
        submitted, future = self.clock(), Future()
        if not robot or type(sequence) is not int or sequence < 0 or type(deadline) is not int:
            raise ValueError("invalid identity or deadline")
        obs = deepcopy(observation)
        with self.lock:
            if sequence <= self.last.get(robot, -1):
                raise ValueError("duplicate or stale sequence")
            self.last[robot] = sequence
            self.serial += 1
            try:
                self.queue.put_nowait(
                    (
                        deadline if self.edf else 0,
                        self.serial,
                        key,
                        submitted,
                        deadline,
                        obs,
                        future,
                    )
                )
            except Full:
                future.set_result(Reply(key, "rejected", submitted, None, self.clock()))
        return future

    def serve_one(self, timeout=None):
        import numpy as np

        if get_ident() != self.owner:
            raise RuntimeError("only the model owner can dispatch")
        _, _, key, submitted, deadline, obs, future = self.queue.get(timeout=timeout)
        try:
            if not future.set_running_or_notify_cancel():
                return
            started = self.clock()
            if started >= deadline:
                future.set_result(Reply(key, "expired", submitted, None, started))
                return
            try:
                result = self.predict(obs)
                actions = {
                    name: np.array(result[name], copy=True) for name in ("physical", "normalized")
                }
                if not all(
                    x.shape == (8, 7) and x.dtype.kind == "f" and np.isfinite(x).all()
                    for x in actions.values()
                ):
                    raise ValueError("invalid Spatial action chunk")
            except Exception as exc:
                future.set_exception(exc)
                return
            end = self.clock()
            late = end > deadline
            future.set_result(
                Reply(
                    key,
                    "late" if late else "ready",
                    submitted,
                    started,
                    end,
                    None if late else actions,
                )
            )
        finally:
            self.queue.task_done()
