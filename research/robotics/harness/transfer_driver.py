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
w = subprocess.Popen(["bash", "../native05/transfer_worker.sh", str(out)])


def infer(idx):
    r, x, y = fixtures[idx]
    sent = clock()
    c.send(r)
    assert c.poll(30)
    p, n, a, b, prep, encoded, cuda = c.recv()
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
    return [idx, sent, a, b, done, err, prep, encoded, cuda]


with listener, listener.accept() as c:
    for idx in range(132):
        infer(idx)
    print("132 reference observations verified", flush=True)
    import random, psutil

    driver = psutil.Process()

    def tids():
        return [t.id for p in [driver] + driver.children(recursive=True) for t in p.threads()]

    def pin(mask):
        for tid in tids():
            try:
                os.sched_setaffinity(tid, mask)
            except ProcessLookupError:
                pass

    def check(mask):
        for tid in tids():
            try:
                assert os.sched_getaffinity(tid) == mask
            except ProcessLookupError:
                pass

    def counters():
        wait = 0
        cpu = 0
        for t in tids():
            try:
                st = (P("/proc") / str(t) / "schedstat").read_text().split()
                cpu += int(st[0])
                wait += int(st[1])
            except (FileNotFoundError, ProcessLookupError):
                pass
        return cpu, wait

    rng = random.Random(20261231)
    assert os.sched_getaffinity(0) == set(range(40))
    for block in range(1):
        order = [1, 2, 4, 8, 12, 16, 20, 32, 40]
        ids = list(range(40))
        rng.shuffle(ids)
        rng.shuffle(order)
        for count in order:
            mask = set(ids[:count])
            pin(mask)
            for idx in range(10):
                infer(idx)
            check(mask)
            cpu0, wait0 = counters()
            start = clock()
            c.send(("trace", count))
            calls = [infer(idx % 132) for idx in range(4)]
            end = clock()
            cpu1, wait1 = counters()
            check(mask)
            span = end - start
            latency = [(x[4] - x[1]) / 1e6 for x in calls]
            obj = dict(
                block=block,
                count=count,
                mask=sorted(mask),
                start=start,
                end=end,
                rps=len(calls) * 1e9 / span,
                p99=pct(latency),
                median=statistics.median(latency),
                cpu=(cpu1 - cpu0) / span,
                wait_ms=(wait1 - wait0) / 1e6,
                prep_ms=statistics.mean((x[6] - x[2]) / 1e6 for x in calls),
                encode_ms=statistics.mean((x[7] - x[6]) / 1e6 for x in calls),
                cuda_span_ms=statistics.mean(x[8] for x in calls),
            )
            save("requests.jsonl", dict(block=block, count=count, calls=calls))
            save("summary.jsonl", obj)
            print(block, count, round(obj["rps"], 3), round(obj["p99"], 2), flush=True)
    c.send(None)
assert w.wait(timeout=60) == 0
