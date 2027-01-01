"""Read-only diagnostic comparison of matched Spatial replay traces."""

import json
from pathlib import Path

import numpy as np


def metrics(d):
    a = np.abs(d)
    return dict(
        bias=d.mean(axis=(0, 1)).tolist(),
        mae=a.mean(axis=(0, 1)).tolist(),
        horizon=a.mean(axis=(0, 2)).tolist(),
        peak=float(a.max()),
        p99=float(np.quantile(a, 0.99)),
    )


def delta(x, y, shape):
    if x.shape != shape or y.shape != shape:
        raise ValueError("invalid trace shape")
    d = y.astype(float) - x.astype(float)
    if not np.isfinite(d).all():
        raise ValueError("nonfinite trace")
    return d


def compare(hf, custom, count):
    norm, physical, entries = [], [], []
    seen = set()
    for i in range(count):
        with np.load(hf / f"{i}.npz") as a, np.load(custom / f"{i}.npz") as b:
            key = tuple(str(a[k]) for k in ("robot", "episode", "request", "obs"))
            if key in seen or any(
                not np.array_equal(a[k], b[k]) for k in ("robot", "episode", "request", "obs")
            ):
                raise ValueError("duplicate or unpaired observation")
            seen.add(key)
            n = delta(a["normalized"], b["normalized"], (8, 7))
            p = delta(a["physical"], b["physical"], (8, 7))
            norm.append(n)
            physical.append(p)
            pixels = b["pixels"]
            if pixels.shape != (2, 6, 224, 224):
                raise ValueError("view shape")
            px = delta(
                a["pixel_values"],
                np.concatenate([pixels[0:1], pixels[1:2]], axis=1),
                (1, 12, 224, 224),
            )
            hidden = delta(a["hidden"][0], b["hidden"], (56, 4096))
            ids = b["actual_ids"]
            prefix = a["input_ids"][0].astype(int).tolist()
            if prefix[-1] != 29871:
                prefix.append(29871)
            expected = prefix[:1] + [32000] * 512 + [31745] + prefix[1:] + [31744] * 56 + [2]
            entries.append(
                dict(
                    index=i,
                    episode=key[1],
                    request=key[2],
                    token_match=bool(np.array_equal(a["input_ids"], b["input_ids"])),
                    layout_match=bool(np.array_equal(ids, expected)),
                    positions=bool(np.array_equal(b["positions"], np.arange(len(expected)))),
                    state_match=bool(np.array_equal(a["state"], b["state"])),
                    pixel_max=float(np.abs(px).max()),
                    hidden_max=float(np.abs(hidden).max()),
                    gripper_misses=int(np.count_nonzero(delta(a["gripper"], b["gripper"], (8,)))),
                    norm_peak=float(np.abs(n[:, :6]).max()),
                    physical_peak=float(np.abs(p).max()),
                )
            )
    cont = metrics(np.stack(norm)[:, :, :6])
    return dict(
        observations=count,
        continuous=cont,
        normalized=metrics(np.stack(norm)),
        physical=metrics(np.stack(physical)),
        gripper_disagreements=sum(x["gripper_misses"] for x in entries),
        mismatches={
            k: sum(not x[k] for x in entries)
            for k in ("token_match", "layout_match", "positions", "state_match")
        },
        pixel_mismatches=sum(x["pixel_max"] > 0 for x in entries),
        threshold_met=cont["peak"] <= 0.05 and cont["p99"] <= 0.01,
        entries=entries,
    )


if __name__ == "__main__":
    import sys

    report = compare(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    print(json.dumps(report, allow_nan=False))
