from locked import *
import sys, time, subprocess, statistics
from multiprocessing.connection import Listener

clock = time.monotonic_ns
out = P(sys.argv[1]).resolve()


def save(name, record):
    with (out / name).open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f)


def pct(a):
    return sorted(a)[int(0.99 * (len(a) - 1))]


setup()
assert json.load(open("report.json"))["threshold_met"]
fixtures = []
for i, b, r in rows():
    with np.load(f"v02/{i}.npz") as g:
        assert g["obs"].item() == hashlib.sha256(b).hexdigest()
        for k in r["order"]:
            r[k] = np.asarray(r[k], dtype=np.uint8)
        r["state"] = np.asarray(r["state"])
        fixtures.append((r, g["physical"], g["normalized"]))
assert len(fixtures) == 132 and len({r["task"] for r, _, _ in fixtures}) == 10
listener = Listener(str(out / "local.sock"), family="AF_UNIX")
listener._listener._socket.settimeout(240)
w = subprocess.Popen(["bash", "../native05/worker.sh", str(out)])


def infer(idx):
    r, x, y = fixtures[idx]
    sent = clock()
    c.send(r)
    assert c.poll(30)
    p, n, a, b = c.recv()
    done = clock()
    assert p.shape == n.shape == (8, 7) and sent <= a <= b <= done
    err = max(float(np.max(abs(p - x))), float(np.max(abs(n - y))))
    if (
        not np.isfinite(err)
        or err > 0.0001
        or not np.array_equal(np.sign(p[:, 6]), np.sign(x[:, 6]))
    ):
        save("mismatch.jsonl", dict(index=idx, error=str(err)))
        raise RuntimeError("reference mismatch")
    return sent, a, b, done, err


with listener, listener.accept() as c:
    for idx in range(132):
        infer(idx)
    print("132 reference observations verified", flush=True)
    for clients in (1, 2, 4, 8, 16, 32):
        for phase in ("saturated", "staggered", "aligned"):
            origin = clock()
            end = origin + 60 * 10**9
            saturated = phase == "saturated"
            q = 0
            seq = [0] * clients
            nextdue = [origin] * clients
            active = []
            elapsed = []
            wait = []
            session = [[] for _ in seq]
            scheduled = 0
            good = 0
            while True:
                robot = q % clients
                tick = q // clients
                if phase == "aligned":
                    robot = (robot + tick) % clients
                due = (
                    origin
                    + tick * 500000000
                    + (robot * 500000000 // clients if phase == "staggered" else 0)
                )
                if saturated:
                    due = nextdue[robot]
                    if clock() >= end:
                        break
                elif due >= end:
                    break
                scheduled += 1
                q += 1
                identity = dict(phase=phase, clients=clients, robot=robot, seq=tick, due=due)
                if clock() < due:
                    time.sleep(max(0, (due - clock()) / 1e9))
                if clock() >= end or (not saturated and clock() >= due + 500000000):
                    save(
                        "events.jsonl",
                        dict(**identity, status="cutoff" if clock() >= end else "expired"),
                    )
                    continue
                idx = (robot * 17 + tick) % 132
                sent, a, b, done, err = infer(idx)
                nextdue[robot] = done
                latency = (done - due) / 1e6
                active.append((b - a) / 1e6)
                elapsed.append(latency)
                wait.append((sent - due) / 1e6)
                session[robot].append(latency)
                seq[robot] += 1
                good += int(latency <= 150)
                save(
                    "events.jsonl",
                    dict(
                        **identity,
                        status="received",
                        fixture=idx,
                        sent=sent,
                        start=a,
                        finish=b,
                        received=done,
                        error=err,
                    ),
                )
            if clock() < end:
                time.sleep(max(0, (end - clock()) / 1e9))
            span = (clock() - origin) / 1e9
            assert len(elapsed) > 0 and (saturated or scheduled == clients * 120)
            summary = dict(
                clients=clients,
                phase=phase,
                origin=origin,
                duration=span,
                planned=scheduled,
                received=len(elapsed),
                per_client=seq,
                rps=len(elapsed) / span,
                p99_ms=pct(elapsed),
                worker_p99_ms=pct(active),
                dispatch_p99_ms=pct(wait),
                within150=None if saturated else good / scheduled,
            )
            save("summary.jsonl", summary)
            print(json.dumps(summary), flush=True)
        assert all(v > 0 for v in seq), "starvation stops escalation"
    c.send(None)
assert w.wait(timeout=60) == 0
