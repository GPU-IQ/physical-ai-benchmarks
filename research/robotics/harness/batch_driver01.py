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
w = subprocess.Popen(["bash", "../native05/batch_worker01.sh", str(out)])


def infer(ids, size):
    c.send([fixtures[i][0] for i in ids])
    assert c.poll(60)
    results = c.recv()
    assert len(results) == len(ids)
    for idx, (p, n) in zip(ids, results):
        _, x, y = fixtures[idx]
        assert p.shape == n.shape == (8, 7) and np.isfinite(p).all() and np.isfinite(n).all()
        save(
            "requests.jsonl",
            dict(
                idx=idx,
                group=ids,
                size=size,
                normalized=n.tolist(),
                physical=p.tolist(),
                ref_norm=y.tolist(),
                ref_phys=x.tolist(),
            ),
        )
        yield [
            float(abs(n - y).max()),
            float(abs(p - x).max()),
            int((np.sign(2 * p[:, 6] - 1) != np.sign(2 * x[:, 6] - 1)).sum()),
        ]


with listener, listener.accept() as c:
    for size in (1, 2, 4, 8):
        order = [i * 31 % 132 for i in range(132)]
        arr = np.array([a for j in range(0, 132, size) for a in infer(order[j : j + size], size)])
        obj = dict(
            size=size,
            n=len(arr),
            max_norm=arr[:, 0].max(),
            max_physical=arr[:, 1].max(),
            flips=int(arr[:, 2].sum()),
            exact=int((arr[:, :2].max(axis=1) <= 0.0001).sum()),
        )
        save("summary.jsonl", obj)
        print(obj, flush=True)
    c.send(None)
assert w.wait(timeout=60) == 0
