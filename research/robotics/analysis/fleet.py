import csv
import json
import statistics as st


def rows(name):
    return list(map(json.loads, (d / (name + ".jsonl")).read_text().splitlines()))


s, r, t = map(rows, ["summary", "requests", "resources"])
assert len(s) == len(r) == 90 and (d / "verified").read_text().strip() == "complete"
groups = {}
for a, b in zip(s, r):
    n, k, phase, block = [a[q] for q in ["count", "clients", "phase", "block"]]
    assert all(a[q] == b[q] for q in ["count", "clients", "phase", "block"])
    assert len(set(a["mask"])) == n and len(b["calls"]) == 30 * k
    good = [0] * k
    lat = []
    for i, (robot, tick, due, x) in enumerate(b["calls"]):
        assert tick == i // k and robot == (
            (i % k + tick + block) % k if phase == "aligned" else i % k
        )
        assert due == a["start"] + tick * 500000000 + (
            0 if phase == "aligned" else robot * 500000000 // k
        )
        if x is None:
            continue
        idx, sent, u, v, end, err, prep, enc, ev = x
        assert (
            idx == (robot * 31 + tick + block * 30) % 132
            and due <= sent <= u <= prep <= enc <= v <= end <= a["end"]
            and 0 <= err <= 0.0001
        )
        lat.append((end - due) / 1e6)
        good[robot] += lat[-1] <= 150
    assert (
        good == a["good"]
        and len(lat) == a["received"]
        and sorted(lat)[int(0.99 * (len(lat) - 1))] == a["p99"]
    )
    samples = [z["gpu"]["0"] for z in t if a["start"] <= z["ns"] <= a["end"]]
    assert len(samples) > 5
    groups.setdefault((n, k, phase), []).append(
        (
            block,
            sum(good),
            len(lat),
            a["p99"],
            st.mean(z[3] for z in samples),
            max(z[3] for z in samples),
            st.mean(z[5] for z in samples),
            min(good),
        )
    )
assert len(groups) == 30
with (out / "fleet.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "vCPU clients arrivals planned ontime late dropped ontime_pct median_p99_ms gpu_mean_pct gpu_sample_peak_pct mean_board_W worst_robot_block_pct".split()
    )
    for (n, k, phase), data in sorted(groups.items()):
        blocks, g, r, p, u, peak, power, worst = zip(*data)
        assert sorted(blocks) == [0, 1, 2]
        row = [
            n,
            k,
            phase,
            90 * k,
            sum(g),
            sum(r) - sum(g),
            90 * k - sum(r),
            round(sum(g) * 100 / (90 * k), 2),
            round(st.median(p), 2),
            round(st.mean(u), 1),
            max(peak),
            round(st.mean(power), 1),
            round(min(worst) * 100 / 30, 1),
        ]
        w.writerow(row)
        print(*row)
