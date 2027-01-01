import csv
import json
import statistics as s


def read(n):
    return [json.loads(l) for l in (d / (n + ".jsonl")).read_text().splitlines()]


t = read("resources")
events = read("events")
rows = []
assert len(set((e["phase"], e["clients"], e["robot"], e["seq"]) for e in events)) == len(events)
for r in read("summary"):
    a = [x for x in t if 0 <= (x["ns"] - r["origin"]) / 1e9 < r["duration"]]
    u, v = a[0], a[-1]
    cores = sum(
        v["processes"][p][0] - item[0] for p, item in u["processes"].items() if p in v["processes"]
    ) / ((v["ns"] - u["ns"]) / 1e9)
    ev = [e for e in events if (e["phase"], e["clients"]) == (r["phase"], r["clients"])]
    ok = [e for e in ev if e["status"] == "received"]
    assert (
        len(ev) == r["planned"]
        and len(ok) == r["received"]
        and max(e["error"] for e in ok) <= 0.0001
    )
    good = sum(e["received"] - e["due"] <= 150000000 for e in ok)
    if r["phase"] != "saturated":
        assert good / len(ev) == r["within150"]
    rows.append(
        dict(
            clients=r["clients"],
            phase=r["phase"],
            planned=len(ev),
            received=len(ok),
            unserved=len(ev) - len(ok),
            on_time_pct=round(100 * good / len(ev), 3) if r["phase"] != "saturated" else None,
            rps=round(r["rps"], 2),
            p99_ms=round(r["p99_ms"], 2),
            wait99_ms=round(r["dispatch_p99_ms"], 2),
            worker99_ms=round(r["worker_p99_ms"], 2),
            cpu_cores=round(cores, 2),
            vm_cpu_pct=round(s.mean(i["cpu"] for i in a), 2),
            gpu_pct=round(s.mean(i["gpu"]["0"][3] for i in a), 2),
            peak_mib=max(i["gpu"]["0"][0] for i in a),
            gpu_w=round(s.mean(i["gpu"]["0"][5] for i in a), 1),
        )
    )
assert len(rows) == 18 and sum(a["planned"] for a in rows) == len(events)
with (out / "Shared results.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(sum(a["received"] for a in rows), len(events))
