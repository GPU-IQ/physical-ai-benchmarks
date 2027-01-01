from pathlib import Path as P
import json, csv, zipfile, sys, hashlib, bisect, collections
from audit import schedule, NS, reconcile

root = P(sys.argv[1])
out = P(sys.argv[2])
out.mkdir()
files = {}
for f in sorted(root.glob("host-*.zip")):
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if "/native05/single/" in n and n.endswith(("load.jsonl", ".origin", "report.json")):
                files[n.split("/single/")[1]] = f, n


def read(name):
    f, n = files[name]
    with zipfile.ZipFile(f) as z:
        b = z.read(n)
        assert hashlib.sha256(b).hexdigest() == json.loads(z.read("SHA256.json"))[n]
        return b


windows = []
rows = []
for i in range(4, 12):
    k = f"{i:02}-0/"
    n = i // 2
    report = json.loads(read(k + "report.json"))
    streams = [[json.loads(l) for l in read(k + f"s{j}/load.jsonl").splitlines()] for j in range(n)]
    origin = int(read(k + "sustained.origin"))
    events = [r for stream in streams for r in stream if r["phase"] == "sustained"]
    assert len(events) == report["sustained"]["count"]
    for sec in [60, 120, 180, 240]:
        chosen = [r for r in events if r["submitted"] < origin + sec * 10**9]
        times = sorted((r["received"] - r["submitted"]) / 1e6 for r in chosen)
        elapsed = max(sec, max((r["received"] - origin) / 1e9 for r in chosen))
        windows.append(
            [
                k[:-1],
                ["HFT", "Adapted vLLM"][i % 2],
                n,
                len(events),
                round(report["sustained"]["seconds"], 4),
                sec,
                round(len(times) / elapsed, 4),
                round(times[int(0.99 * (len(times) - 1))], 3),
            ]
        )
    for p in ["aligned", "staggered", "random", "burst", "churn"]:
        start = int(read(k + p + ".origin"))
        vals = []
        total = 0
        for j, stream in enumerate(streams):
            data = [r for r in stream if r["phase"] == p]
            a = reconcile(data, p, j, n, start, 240 * NS)
            assert not a["unknown"]
            total += a["planned"]
            vals.extend(r["received"] - r["scheduled"] for r in data)
        vals.sort()
        assert len(vals) == report[p]["count"]
        for deadline in [50, 100, 150, 200, 250, 500]:
            for extra in [0, 5, 10, 20, 40, 80, 120]:
                good = bisect.bisect_right(vals, (deadline - extra) * 10**6)
                rows.append(
                    [
                        i,
                        ["HFT", "Adapted vLLM"][i % 2],
                        n,
                        p,
                        deadline,
                        extra,
                        total,
                        len(vals),
                        total - len(vals),
                        good,
                        round(good / total * 100, 3),
                    ]
                )
                if i >= 10 and deadline == 150 and extra in (0, 40):
                    print(rows[-1])
assert len(rows) == 1680
with (out / "deadline.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "case implementation sessions pattern deadline_ms hypothetical_extra_ms planned received cutoff_unsubmitted within_budget within_budget_pct".split()
    )
    w.writerows(rows)
print("planned", sum(r[6] for r in rows[::42]), "recorded", sum(r[7] for r in rows[::42]))

with (out / "windows.csv").open("x", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "run software sessions full_count full_seconds window_s calls_per_second p99_ms".split()
    )
    w.writerows(windows)
