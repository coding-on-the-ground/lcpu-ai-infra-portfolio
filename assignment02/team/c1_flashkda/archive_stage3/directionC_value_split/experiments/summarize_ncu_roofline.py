"""Reduce NCU details CSVs to a reviewable K1/K2 roofline table."""

import argparse
import csv
from pathlib import Path


SELECTIONS = {
    ("GPU Speed Of Light Throughput", "Duration"): "duration_us",
    ("GPU Speed Of Light Throughput", "Compute (SM) Throughput"): "sm_pct",
    ("GPU Speed Of Light Throughput", "DRAM Throughput"): "dram_pct",
    ("GPU Speed Of Light Throughput", "L1/TEX Cache Throughput"): "l1_pct",
    ("GPU Speed Of Light Throughput", "L2 Cache Throughput"): "l2_pct",
    ("Memory Workload Analysis", "Memory Throughput"): "memory_rate",
    ("Memory Workload Analysis", "L1/TEX Hit Rate"): "l1_hit_pct",
    ("Memory Workload Analysis", "L2 Hit Rate"): "l2_hit_pct",
    ("Scheduler Statistics", "No Eligible"): "no_eligible_pct",
    ("Scheduler Statistics", "Eligible Warps Per Scheduler"): "eligible_warps",
    ("Launch Statistics", "Achieved Occupancy"): "occupancy_pct",
    ("Launch Statistics", "Waves Per SM"): "waves_per_sm",
    ("Occupancy", "Shared Memory Per Block"): "smem_kbyte",
}


def parse(path, label, heads):
    records = {}
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            name = row["Kernel Name"]
            if "_flash_kda_fwd_prepare" in name:
                kernel = "K1_prepare"
            elif "_flash_kda_fwd_recurrence" in name:
                kernel = "K2_recurrence"
            else:
                continue
            out = records.setdefault(kernel, {
                "source": label, "heads": heads, "kernel": kernel,
                "grid": row["Grid Size"], "block": row["Block Size"],
            })
            key = SELECTIONS.get((row["Section Name"], row["Metric Name"]))
            if key:
                out[key] = row["Metric Value"]
                if key == "memory_rate":
                    out["memory_rate_unit"] = row["Metric Unit"]
    return records


def add_roofline(row):
    # Logical MMA work for T=8192,C=16,D=128.  Elementwise gate/norm work is
    # intentionally excluded and discussed separately in the report.
    t, c, d, h = 8192, 16, 128, int(row["heads"])
    chunks = t // c
    if row["kernel"] == "K1_prepare":
        per_chunk = 4 * c * c * d + 12 * c ** 3
    else:
        per_chunk = 6 * c * d * d + 4 * c * c * d
    flop = per_chunk * chunks * h
    duration_s = float(row["duration_us"]) * 1e-6
    rate = float(row["memory_rate"])
    if row["memory_rate_unit"] == "Tbyte/s":
        rate *= 1e12
    elif row["memory_rate_unit"] == "Gbyte/s":
        rate *= 1e9
    else:
        raise ValueError(row["memory_rate_unit"])
    traffic = rate * duration_s
    row["logical_mma_gflop"] = f"{flop / 1e9:.6f}"
    row["achieved_logical_tflops"] = f"{flop / duration_s / 1e12:.6f}"
    row["estimated_dram_gbyte"] = f"{traffic / 1e9:.6f}"
    row["logical_ai_flop_per_byte"] = f"{flop / traffic:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", nargs=2, metavar=("LABEL", "CSV"), required=True)
    ap.add_argument("--heads", type=int, required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = []
    for label, path in args.input:
        records = parse(path, label, args.heads)
        for kernel in ("K1_prepare", "K2_recurrence"):
            row = records[kernel]
            add_roofline(row)
            rows.append(row)
    fields = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
