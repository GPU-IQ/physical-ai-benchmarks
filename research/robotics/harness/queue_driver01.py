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
w = subprocess.Popen(["bash", "../native05/queue_worker01.sh", str(out)])
import random

rng = random.Random(123)
with listener, listener.accept() as c:

    def call(ids):
        sent = clock()
        c.send([fixtures[i][0] for i in ids])
        assert c.poll(60)
        result = c.recv()
        done = clock()
        assert len(result) == len(ids)
        metrics = []
        for (p, n), i in zip(result, ids):
            _, x, y = fixtures[i]
            assert p.shape == n.shape == (8, 7) and np.isfinite(p).all() and np.isfinite(n).all()
            metrics.append(
                [
                    abs(n[:, :6] - y[:, :6]).tolist(),
                    float(abs(p - x).max()),
                    int((np.sign(p[:, 6] - 0.5) != np.sign(x[:, 6] - 0.5)).sum()),
                ]
            )
        return sent, done, metrics

    for limit in (1, 4, 8):
        call(list(range(limit)))
    for block in range(3):
        order = [
            (k, phase, limit)
            for k in (10, 12)
            for phase in ("aligned", "staggered")
            for limit in (1, 4, 8)
        ]
        rng.shuffle(order)
        for k, phase, limit in order:
            start = clock()
            pending = []
            for tick in range(30):
                for j in range(k):
                    robot = (j + tick + block) % k if phase == "aligned" else j
                    due = (
                        start + tick * 500000000 + (0 if phase == "aligned" else j * 500000000 // k)
                    )
                    pending.append([robot, tick, due, (robot * 31 + tick + block * 30) % 132])
            batches = []
            drops = []
            lat = []
            while pending:
                if pending[0][2] > clock():
                    time.sleep(max(0, (pending[0][2] - clock()) / 1e9))
                now = clock()
                items = []
                while pending and pending[0][2] <= now and len(items) < limit:
                    a = pending.pop(0)
                    if now - a[2] >= 500000000:
                        drops.append(a)
                    else:
                        items.append(a)
                if not items:
                    continue
                sent, done, metrics = call([a[3] for a in items])
                batches.append([items, sent, done, metrics])
                lat.extend((done - a[2]) / 1e6 for a in items)
            obj = dict(
                block=block,
                clients=k,
                phase=phase,
                limit=limit,
                start=start,
                end=clock(),
                planned=30 * k,
                received=len(lat),
                good=sum(t <= 150 for t in lat),
                p99=pct(lat),
            )
            save("requests.jsonl", dict(**obj, batches=batches, drops=drops))
            save("summary.jsonl", obj)
            print(block, k, phase, limit, obj["good"], len(lat), flush=True)
    c.send(None)
assert w.wait(timeout=60) == 0
