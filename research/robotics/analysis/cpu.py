import csv
import json
import statistics as stats

assert (d / "verified").read_text().strip() == "complete"


def read(n):
    return list(map(json.loads, (d / (n + ".jsonl")).read_text().splitlines()))


records = read("summary")
tele = read("resources")
req = read("requests")
counts = [1, 2, 4, 8, 12, 16, 20, 32, 40]
assert len(records) == len(req) == 27
assert {(a["block"], a["count"]) for a in records} == {(b, n) for b in range(3) for n in counts}


def writecsv(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


lat = {n: [] for n in counts}
for a, b in zip(records, req):
    n = a["count"]
    assert (n, a["block"]) == (b["count"], b["block"]) and len(set(a["mask"])) == n
    calls = b["calls"]
    assert len(calls) == 264
    for j, (i, s, x, y, r, err, prep, enc, ev) in enumerate(calls):
        assert (
            j % 132 == i
            and 0 <= err <= 0.0001
            and a["start"] <= s <= x <= prep <= enc <= y <= r <= a["end"]
        )
        lat[n].append((r - s) / 1e6)
    t = [u for u in tele if a["start"] <= u["ns"] <= a["end"]]
    assert len(t) > 5
    a.update(
        samples=len(t),
        vm_pct=stats.mean(u["cpu"] for u in t),
        gpu_pct=stats.mean(u["gpu"]["0"][3] for u in t),
        watts=stats.mean(u["gpu"]["0"][5] for u in t),
        peak_c=max(u["gpu"]["0"][2] for u in t),
        steal_s=t[-1]["steal"] - t[0]["steal"],
        max_busy_mean=stats.mean(max(u["percpu"][i] for i in a["mask"]) for u in t),
        ipc_ms=stats.mean(((z[4] - z[1]) - (z[3] - z[2])) / 1e6 for z in calls),
    )
writecsv("blocks.csv", records)


def agg(n):
    g = [a for a in records if a["count"] == n]
    result = {"vCPU": n}
    for k in [
        "rps",
        "p99",
        "median",
        "cpu",
        "prep_ms",
        "encode_ms",
        "cuda_span_ms",
        "wait_ms",
        "gpu_pct",
        "watts",
        "vm_pct",
        "max_busy_mean",
        "ipc_ms",
    ]:
        result[k] = round(stats.median(r[k] for r in g), 3)
    result.update(
        min_rps=round(min(a["rps"] for a in g), 3),
        max_p99=round(max(a["p99"] for a in g), 3),
        pooled_p99=round(sorted(lat[n])[int(0.99 * (len(lat[n]) - 1))], 3),
    )
    return result


table = [agg(n) for n in counts]
writecsv("cpu-sweep.csv", table)
for r in table:
    print(
        *[
            r[k]
            for k in [
                "vCPU",
                "rps",
                "p99",
                "max_p99",
                "prep_ms",
                "wait_ms",
                "gpu_pct",
                "watts",
                "cpu",
            ]
        ]
    )
print("steal", sum(a["steal_s"] for a in records), "maxC", max(a["peak_c"] for a in records))
