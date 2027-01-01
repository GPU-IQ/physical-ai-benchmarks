import csv
import json

import numpy as np

rows = list(map(json.loads, (d / "requests.jsonl").read_text().splitlines()))
table = [["size_cap", "continuous_p99", "continuous_max", "physical_max", "gripper_flips"]]
for size in [1, 2, 4, 8]:
    r = [x for x in rows if x["size"] == size]
    assert sorted(x["idx"] for x in r) == list(range(132))
    a, b, c, e = [
        np.array([x[k] for x in r]) for k in ["normalized", "ref_norm", "physical", "ref_phys"]
    ]
    err = abs(a - b)[:, :, :6]
    table.append(
        [
            size,
            np.percentile(err, 99),
            err.max(),
            abs(c - e).max(),
            (np.sign(c[:, :, 6] - 0.5) != np.sign(e[:, :, 6] - 0.5)).sum(),
        ]
    )
with (out / "parity.csv").open("x", newline="") as f:
    csv.writer(f).writerows(table)
