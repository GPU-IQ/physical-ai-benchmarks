"""
Track B: fleet-density break-even and data-reduction/egress-savings
benchmarks for the VLA/robotics workload, built with the SAME cost model
and SAME methodology as the equivalent benchmarks in the companion repo
(https://github.com/GPU-IQ/edge-gpu-economics-benchmarks), so the two
results are directly comparable across workload types.

Real measured input: OFT-style vLLM serving throughput from this repo's
own concurrency sweep (results/historical/2026-12-run4-oft-vs-vanilla/
vllm_concurrency_oft_results.json) -- 66.60 req/s at concurrency=32,
the clear saturation plateau (concurrency 16-256 all land in the
61-68 req/s band; 32 is the first point past the ramp-up, not a
cherry-picked peak).

Per-request data sizes: LIBERO's own simulation render resolution
(256x256, env_img_res=256 in scripts/run_libero_eval_custom_vllm.py)
and the pipeline's own action-chunk shape (NUM_ACTIONS_CHUNK=8,
ACTION_DIM=7, from scripts/oft_bench_constants_libero.py). The actual
captured camera frames from the Track A eval runs were not saved to
disk (video-save was wrapped non-fatally and did not persist output --
see docs/known-issues.md), so the per-frame byte count here uses a
synthetic frame at LIBERO's real resolution, JPEG-compressed, as a
proxy -- same honesty posture as the companion repo's inspection
workload, flagged rather than silently assumed to be exact.
"""
import io
import json

import numpy as np
from PIL import Image

# ---- Real measured input (this repo's own run4 concurrency sweep) ----
MEASURED_THROUGHPUT_REQ_PER_S = 66.60  # concurrency=32 plateau, vllm_concurrency_oft_results.json
LIBERO_IMG_RES = 256  # env_img_res, run_libero_eval_custom_vllm.py
NUM_ACTIONS_CHUNK = 8  # oft_bench_constants_libero.py
ACTION_DIM = 7  # oft_bench_constants_libero.py

# ---- Same researched pricing as the companion repo (dated 2026-12-11) ----
AWS_H100_ONDEMAND_USD_PER_GPU_HR = 6.88
AWS_H100_ONDEMAND_RANGE = (3.93, 12.30)
AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR = 5.97
AWS_EGRESS_USD_PER_GB_FIRST_10TB = 0.09
AWS_CROSS_REGION_USD_PER_GB = 0.02  # used only in the hybrid-DR scenario, see egress_savings_analysis
# No enterprise egress discount is applied anywhere in this script. The
# "Enterprise cloud egress discount reality" research report (2026-12-11)
# found no credible, named source disclosing an actual negotiated
# commercial-enterprise egress discount -- the 20-70% figures circulating
# online trace to one unverified content-marketing site. $0.09/GB is used
# as the honest list-price anchor, not a guessed discounted rate.

GPU_HARDWARE_COST_USD = 13250.0  # workstation-edition proxy; see companion repo's methodology.md
GPU_DEPRECIATION_YEARS = 4
# CORRECTED 2026-12-11, carried over from the companion repo: this used
# 450W, which was an unverified guess (never an actual measurement,
# despite docs describing it as one). A real power capture on the
# companion repo's inspection workload found true idle ~29W, idle-but-
# loaded ~80-84W, and active single-stream compute peaking at ~92-105W.
# 105W is used here as the best available real data point. IMPORTANT:
# this VLA/robotics workload (OFT-style action-chunk generation) has
# NOT been independently power-profiled -- it is almost certainly a
# heavier forward pass than the companion repo's lightweight feature-
# distance scorer (its own measured throughput is 66.60 req/s vs.
# 154.13 req/s on the same hardware, implying more compute per
# request), so its real power draw is plausibly higher than 105W. This
# figure is carried over as the best real data available, not asserted
# as measured for this specific workload -- a real profiling pass on
# this workload specifically would be a natural next correction.
GPU_SUSTAINED_POWER_W = 105
# CORRECTED 2026-12-11, carried over from the companion repo: 0.14 was
# an uncited "approximate" figure. CONFIRMED by direct fetch of EIA's
# own table (epm_table_grapher.php?t=epmt_5_6_a), U.S. total industrial
# average, September 2026 (preliminary) = 9.52 cents/kWh.
ELECTRICITY_USD_PER_KWH = 0.0952
PUE_OVERHEAD_FACTOR = 1.3


def synthetic_libero_frame_jpeg_bytes() -> int:
    """A proxy for the real captured frame size, since Track A's actual
    frames were not persisted. Same resolution LIBERO itself renders at."""
    rng = np.random.default_rng(13)
    arr = rng.normal(128, 25, size=(LIBERO_IMG_RES, LIBERO_IMG_RES, 3)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.tell()


def action_chunk_output_bytes() -> int:
    """A realistic action-chunk response: NUM_ACTIONS_CHUNK x ACTION_DIM
    float array plus a frame id, JSON-encoded, matching this pipeline's
    real output shape."""
    rng = np.random.default_rng(17)
    actions = rng.uniform(-1, 1, size=(NUM_ACTIONS_CHUNK, ACTION_DIM)).round(5).tolist()
    record = json.dumps({"frame_id": 0, "actions": actions})
    return len(record.encode("utf-8"))


def edge_cost_per_hour() -> dict:
    hours_per_year = 365 * 24
    amortized_hw_per_hr = GPU_HARDWARE_COST_USD / (GPU_DEPRECIATION_YEARS * hours_per_year)
    power_kwh_per_hr = (GPU_SUSTAINED_POWER_W / 1000) * PUE_OVERHEAD_FACTOR
    power_cost_per_hr = power_kwh_per_hr * ELECTRICITY_USD_PER_KWH
    return {
        "amortized_hardware_usd_per_hr": amortized_hw_per_hr,
        "power_facility_usd_per_hr": power_cost_per_hr,
        "total_usd_per_hr": amortized_hw_per_hr + power_cost_per_hr,
    }


def breakeven_analysis():
    edge = edge_cost_per_hour()
    edge_cost_hr = edge["total_usd_per_hr"]

    results = []
    for utilization_pct in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        util = utilization_pct / 100.0
        cloud_cost_per_hr_of_capacity = AWS_H100_ONDEMAND_USD_PER_GPU_HR * util
        results.append(
            {
                "utilization_pct": utilization_pct,
                "cloud_effective_usd_per_hr": round(cloud_cost_per_hr_of_capacity, 4),
                "edge_fixed_usd_per_hr": round(edge_cost_hr, 4),
                "edge_cheaper": edge_cost_hr < cloud_cost_per_hr_of_capacity,
            }
        )

    crossover_util_pct = round(100 * edge_cost_hr / AWS_H100_ONDEMAND_USD_PER_GPU_HR, 1)
    crossover_range = [
        round(100 * edge_cost_hr / AWS_H100_ONDEMAND_RANGE[1], 1),
        round(100 * edge_cost_hr / AWS_H100_ONDEMAND_RANGE[0], 1),
    ]

    return {
        "edge_cost_breakdown_usd_per_hr": edge,
        "aws_h100_ondemand_usd_per_hr": AWS_H100_ONDEMAND_USD_PER_GPU_HR,
        "aws_h100_ondemand_range_usd_per_hr": AWS_H100_ONDEMAND_RANGE,
        "sensitivity_table": results,
        "crossover_utilization_pct": crossover_util_pct,
        "crossover_utilization_range_pct": crossover_range,
        "important_limitation": (
            "Same GPU-only limitation as the companion repo's benchmark #1: "
            "this prices bare hardware + power only, excluding chassis, "
            "networking, labor, and facility overhead beyond electricity. "
            "The real crossover utilization is almost certainly higher than "
            "this figure. Additionally, GPU_SUSTAINED_POWER_W (105W) is "
            "carried over from the companion repo's real measurement on a "
            "DIFFERENT, lighter workload -- this VLA/robotics workload has "
            "not been independently power-profiled, and since it's a "
            "heavier forward pass (66.60 req/s vs. 154.13 req/s on "
            "identical hardware), its real power draw is plausibly higher "
            "than 105W, which would also push this crossover higher."
        ),
        "reserved_comparison": {
            "aws_h100_capacity_block_usd_per_hr": AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR,
            "crossover_utilization_pct_vs_reserved": round(
                100 * edge_cost_hr / AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR, 1
            ),
        },
        "workload_note": (
            f"Edge cost model is identical to the companion repo's. Only the "
            f"cloud rental side differs by workload in that its effective "
            f"$/hr depends on utilization, not on which workload is running "
            f"-- so the crossover utilization here is IDENTICAL to the "
            f"inspection-workload benchmark's ({crossover_util_pct}% both "
            f"ways). What differs by workload is NOT this crossover point, "
            f"but how much of a fleet's actual request volume reaches a "
            f"given utilization level -- a VLA/robotics workload's real "
            f"throughput ceiling here is {MEASURED_THROUGHPUT_REQ_PER_S} "
            f"req/s (one GPU), a materially different number from the "
            f"inspection workload's 154.13 req/s, because action-chunk "
            f"generation is a heavier forward pass than a single feature-"
            f"distance score."
        ),
    }


def egress_cost_internet(gb_per_month: float) -> float:
    billable_gb = max(0, gb_per_month - 0.1)
    return billable_gb * AWS_EGRESS_USD_PER_GB_FIRST_10TB


def egress_cost_hybrid_with_dr_replica(gb_per_month: float) -> float:
    """Scenario B: edge site -> primary region (internet egress) +
    primary region -> secondary region DR replica (cross-region),
    stacked on the same byte volume. See the companion repo's
    breakeven_and_egress_calculator.py for the full rationale -- this is
    a very common real deployment pattern this benchmark would otherwise
    omit."""
    return egress_cost_internet(gb_per_month) + gb_per_month * AWS_CROSS_REGION_USD_PER_GB


def egress_savings_analysis(requests_per_site_per_hour: float, hours_per_day: float, num_sites: int):
    jpeg_bytes_per_frame = synthetic_libero_frame_jpeg_bytes()
    output_bytes_per_frame = action_chunk_output_bytes()
    data_reduction_ratio = jpeg_bytes_per_frame / output_bytes_per_frame

    requests_per_day = requests_per_site_per_hour * hours_per_day
    jpeg_gb_per_day = (requests_per_day * jpeg_bytes_per_frame) / 1e9
    filtered_gb_per_day = (requests_per_day * output_bytes_per_frame) / 1e9

    jpeg_gb_per_month = jpeg_gb_per_day * 30
    filtered_gb_per_month = filtered_gb_per_day * 30

    scenarios = {
        "scenario_a_edge_to_single_region": {
            "description": "Edge site -> one cloud region, pure internet egress, no replication.",
            "if_streaming_full_jpeg_video_usd_per_month": round(egress_cost_internet(jpeg_gb_per_month), 2),
            "if_filtering_locally_first_usd_per_month": round(egress_cost_internet(filtered_gb_per_month), 2),
        },
        "scenario_b_hybrid_with_dr_replica": {
            "description": (
                "Edge site -> primary region (internet egress, $0.09/GB) "
                "+ primary -> secondary region DR replica (cross-region, "
                "$0.02/GB stacked on top) -- a common enterprise DR/"
                "compliance pattern independent of data origin."
            ),
            "if_streaming_full_jpeg_video_usd_per_month": round(
                egress_cost_hybrid_with_dr_replica(jpeg_gb_per_month), 2
            ),
            "if_filtering_locally_first_usd_per_month": round(
                egress_cost_hybrid_with_dr_replica(filtered_gb_per_month), 2
            ),
        },
    }

    per_site = {
        "requests_per_day": round(requests_per_day),
        "jpeg_bytes_per_frame": jpeg_bytes_per_frame,
        "action_chunk_output_bytes_per_frame": output_bytes_per_frame,
        "data_reduction_ratio": round(data_reduction_ratio, 2),
        "jpeg_gb_per_month": round(jpeg_gb_per_month, 4),
        "filtered_gb_per_month": round(filtered_gb_per_month, 6),
        "scenarios": scenarios,
    }

    fleet = {
        "num_sites": num_sites,
        "scenario_a_savings_usd_per_month_full_fleet": round(
            num_sites
            * (
                scenarios["scenario_a_edge_to_single_region"]["if_streaming_full_jpeg_video_usd_per_month"]
                - scenarios["scenario_a_edge_to_single_region"]["if_filtering_locally_first_usd_per_month"]
            ),
            2,
        ),
        "scenario_b_savings_usd_per_month_full_fleet": round(
            num_sites
            * (
                scenarios["scenario_b_hybrid_with_dr_replica"]["if_streaming_full_jpeg_video_usd_per_month"]
                - scenarios["scenario_b_hybrid_with_dr_replica"]["if_filtering_locally_first_usd_per_month"]
            ),
            2,
        ),
    }

    return {
        "per_site": per_site,
        "fleet": fleet,
        "assumption_caveat": (
            f"requests_per_day ({per_site['requests_per_day']:,}) assumes "
            "ONE GPU running at its full measured throughput ceiling "
            f"({MEASURED_THROUGHPUT_REQ_PER_S} req/s) continuously for "
            f"{hours_per_day} hours -- i.e. a fleet large enough to keep "
            "one shared GPU saturated the whole time (per the earlier "
            "research pass's SemiAnalysis-cited figure, roughly a "
            "dozen-robot line at typical per-robot request rates, not a "
            "single robot or a lightly loaded site). This is a maximum-"
            "density scenario, not a typical single-site figure -- stated "
            "directly so it isn't mistaken for one."
        ),
        "note": (
            "Data-reduction ratio here (~"
            f"{round(data_reduction_ratio)}x) is far smaller than the "
            "inspection workload's (~10,434x), because a VLA action-chunk "
            "response is a much larger payload than a single anomaly label "
            "-- 8 timesteps x 7 action dimensions of float data, not one "
            "boolean+score. This is expected and reported directly: the "
            "egress-savings case is real for both workload types, but it "
            "is a far stronger case for the inspection/sensor-fusion class "
            "of workload than for VLA control."
        ),
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from gpuiq_bench.core.storage import reserve

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    target = parser.parse_args().run_dir
    directory = reserve(target.parent, target.name)
    out = {
        "breakeven": breakeven_analysis(),
        "egress_savings": egress_savings_analysis(
            requests_per_site_per_hour=MEASURED_THROUGHPUT_REQ_PER_S * 3600,
            hours_per_day=16.0,
            num_sites=20,
        ),
    }
    print(json.dumps(out, indent=2))
    with (directory / "track_b_results.json").open("x") as f:
        json.dump(out, f, indent=2)
