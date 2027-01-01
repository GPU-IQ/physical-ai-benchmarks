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
w = subprocess.Popen(["bash", "../native05/fleet_worker01.sh", str(out)])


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
    for block in range(3):
        order = [
            (n, k, phase)
            for n in (4, 16, 40)
            for k in (2, 4, 8, 10, 12)
            for phase in ("aligned", "staggered")
        ]
        ids = list(range(40))
        rng.shuffle(ids)
        rng.shuffle(order)
        for count, k, phase in order:
            mask = set(ids[:count])
            pin(mask)
            for idx in range(10):
                infer(idx)
            check(mask)
            cpu0, wait0 = counters()
            start = clock()
            calls = []
            for tick in range(30):
                for j in range(k):
                    robot = (j + tick + block) % k if phase == "aligned" else j
                    due = (
                        start + tick * 500000000 + (0 if phase == "aligned" else j * 500000000 // k)
                    )
                    remain = due - clock()
                    if remain > 0:
                        time.sleep(remain / 1e9)
                    idx = (robot * 31 + tick + block * 30) % 132
                    if clock() >= due + 500000000:
                        calls.append([robot, tick, due, None])
                        continue
                    calls.append([robot, tick, due, infer(idx)])
            end = clock()
            cpu1, wait1 = counters()
            check(mask)
            lat = [(a[4] - due) / 1e6 for _, _, due, a in calls if a]
            good = [
                sum(a is not None and a[4] - due <= 150000000 for r, _, due, a in calls if r == i)
                for i in range(k)
            ]
            obj = dict(
                block=block,
                count=count,
                clients=k,
                phase=phase,
                mask=sorted(mask),
                start=start,
                end=end,
                planned=len(calls),
                received=len(lat),
                good=good,
                p99=pct(lat),
                cpu=(cpu1 - cpu0) / (end - start),
                wait_ms=(wait1 - wait0) / 1e6,
            )
            save(
                "requests.jsonl",
                dict(block=block, count=count, clients=k, phase=phase, calls=calls),
            )
            save("summary.jsonl", obj)
            print(
                block,
                count,
                k,
                phase,
                sum(good),
                len(lat),
                len(calls),
                round(pct(lat), 2),
                flush=True,
            )
    c.send(None)
assert w.wait(timeout=60) == 0
