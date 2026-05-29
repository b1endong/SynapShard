# analyze_tps_wall.py - compute wall-clock TPS from Average_TPS.csv
# TPS_wall = total_confirmed_txs / (last_block_commit - first_block_propose)

import os
import sys
import glob
import pandas as pd
import numpy as np
from datetime import datetime

BASE       = os.path.dirname(os.path.abspath(__file__))
PROJECT    = os.path.dirname(BASE)
EXP_ROOT   = os.path.join(PROJECT, "simulation", "block-emulator", "expTest")

# baseline CSV dir for comparison
BASELINE_TPS_DIR = os.path.join(BASE, "baseline_data", "throughput")


def find_latest_csv(root: str) -> str | None:
    # find most recent Average_TPS.csv in expTest
    pattern = os.path.join(root, "**", "Average_TPS.csv")
    files = glob.glob(pattern, recursive=True)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def load_tps_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # rename columns for convenience
    col_map = {
        "EpochID":                      "epoch_id",
        "Total tx # in this epoch":     "total_tx",
        "Normal tx # in this epoch":    "normal_tx",
        "Relay1 tx # in this epoch":    "relay1_tx",
        "Relay2 tx # in this epoch":    "relay2_tx",
        "Epoch start time":             "start_ms",
        "Epoch end time":               "end_ms",
        "Avg. TPS of this epoch":       "epoch_tps",
    }
    df = df.rename(columns=col_map)
    df = df.dropna(subset=["epoch_id"])
    df["total_tx"] = pd.to_numeric(df["total_tx"], errors="coerce")
    df["start_ms"] = pd.to_numeric(df["start_ms"], errors="coerce")
    df["end_ms"]   = pd.to_numeric(df["end_ms"],   errors="coerce")
    df["epoch_tps"]= pd.to_numeric(df["epoch_tps"],errors="coerce")
    return df.dropna(subset=["total_tx", "start_ms", "end_ms"])


def compute_wall_tps(df: pd.DataFrame) -> dict:
    # compute all metrics from the dataframe
    total_confirmed = df["total_tx"].sum()
    wall_start_ms   = df["start_ms"].min()
    wall_end_ms     = df["end_ms"].max()
    wall_time_s     = (wall_end_ms - wall_start_ms) / 1000.0

    # weighted average TPS (by tx count)
    weights          = df["total_tx"] / df["total_tx"].sum()
    weighted_avg_tps = (df["epoch_tps"] * weights).sum()

    # cross-shard ratio
    r1 = df["relay1_tx"].sum() if "relay1_tx" in df.columns else 0
    r2 = df["relay2_tx"].sum() if "relay2_tx" in df.columns else 0
    normal = df["normal_tx"].sum() if "normal_tx" in df.columns else total_confirmed
    csr = (r1 + r2) / (2 * total_confirmed) if total_confirmed > 0 else 0

    return {
        "total_confirmed":    total_confirmed,
        "wall_time_s":        wall_time_s,
        "wall_tps":           total_confirmed / wall_time_s if wall_time_s > 0 else 0,
        "epoch_tps_wavg":     weighted_avg_tps,
        "overhead_ratio":     1 - (total_confirmed / wall_time_s) / weighted_avg_tps if weighted_avg_tps > 0 else 0,
        "n_epochs":           len(df),
        "csr":                csr,
        "wall_start_ms":      wall_start_ms,
        "wall_end_ms":        wall_end_ms,
        "relay1_tx":          r1,
        "relay2_tx":          r2,
        "normal_tx":          normal,
    }


def print_analysis(label: str, m: dict) -> None:
    wall_start = datetime.fromtimestamp(m["wall_start_ms"] / 1000).strftime("%H:%M:%S")
    wall_end   = datetime.fromtimestamp(m["wall_end_ms"]   / 1000).strftime("%H:%M:%S")

    print(f"\n  Method: {label}")
    print(f"  Epochs:               {m['n_epochs']}")
    print(f"  Total confirmed txs:  {m['total_confirmed']:,.0f}")
    print(f"  Wall time:            {m['wall_time_s']:.1f}s  ({wall_start} -> {wall_end})")
    print(f"  Normal txs:           {m['normal_tx']:,}")
    print(f"  Relay1 txs:           {m['relay1_tx']:,}")
    print(f"  Relay2 txs:           {m['relay2_tx']:,}")
    print(f"  Cross-Shard Ratio:    {m['csr']:.4f}  ({m['csr']*100:.2f}%)")
    print(f"")
    print(f"  TPS (epoch avg):      {m['epoch_tps_wavg']:.2f}  (raw block-level)")
    print(f"  TPS (wall-clock):     {m['wall_tps']:.2f}  (INCLUDES all overhead)")
    overhead_pct = m['overhead_ratio'] * 100
    if overhead_pct > 0:
        print(f"  Overhead (ZKP+DRL+...): {overhead_pct:.2f}% TPS reduction")
    elif overhead_pct < 0:
        print(f"  Note: wall TPS > epoch TPS (pipeline effect)")


def compare_methods(current_label: str, current_df: pd.DataFrame) -> None:
    # compare current run with saved baseline CSVs
    print(f"\n  COMPARISON: Wall-Clock TPS across Methods")
    print(f"  {'Method':<20} {'TPS_epoch':>12} {'TPS_wall':>12} {'CSR':>8} {'Txs':>12}")

    rows = []

    # current run
    m = compute_wall_tps(current_df)
    rows.append((current_label, m["epoch_tps_wavg"], m["wall_tps"], m["csr"], m["total_confirmed"]))

    # baseline CSVs
    if os.path.isdir(BASELINE_TPS_DIR):
        for csv_path in sorted(glob.glob(os.path.join(BASELINE_TPS_DIR, "*.csv"))):
            name = os.path.splitext(os.path.basename(csv_path))[0]
            try:
                df_b = load_tps_csv(csv_path)
                mb   = compute_wall_tps(df_b)
                rows.append((name, mb["epoch_tps_wavg"], mb["wall_tps"], mb["csr"], mb["total_confirmed"]))
            except Exception as e:
                print(f"  [WARN] Cannot load {name}: {e}")

    # sort by wall TPS descending
    rows.sort(key=lambda r: r[2], reverse=True)
    for name, tps_e, tps_w, csr, txs in rows:
        marker = " < current" if name == current_label else ""
        print(f"  {name:<20} {tps_e:>12.2f} {tps_w:>12.2f} {csr:>7.4f} {txs:>12,.0f}{marker}")


def print_zkp_note(m: dict) -> None:
    # estimate ZKP overhead from wall vs epoch TPS difference
    diff = m["epoch_tps_wavg"] - m["wall_tps"]
    if diff > 0:
        print(f"  [ZKP Note]")
        print(f"  TPS_epoch - TPS_wall = {diff:.2f} txs/s")
        print(f"  -> Actual overhead from ZKP lock + DRL inference + broadcast")
        zkp_time_s = (diff / m["epoch_tps_wavg"]) * m["wall_time_s"]
        print(f"  -> Estimated total 'dead' time = {zkp_time_s:.1f}s / {m['wall_time_s']:.0f}s ({diff/m['epoch_tps_wavg']*100:.2f}%)")
    else:
        print(f"\n  [ZKP Note] TPS_wall approx TPS_epoch - ZKP overhead negligible in this run.")
        print(f"  To see more overhead, increase migrations per epoch")
        print(f"  or check log '[SynapShard] ZKP-Lock' to count total T_zkp.")


def main():
    compare_mode = "--compare" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    # determine CSV path
    if args:
        csv_path = args[0]
        if not os.path.isfile(csv_path):
            print(f"[ERROR] File not found: {csv_path}")
            sys.exit(1)
        label = os.path.basename(os.path.dirname(os.path.dirname(csv_path)))
    else:
        csv_path = find_latest_csv(EXP_ROOT)
        if csv_path is None:
            print(f"[ERROR] No Average_TPS.csv found in {EXP_ROOT}")
            print(f"  Run block-emulator first, or specify a file path.")
            sys.exit(1)
        label = "SynapShard (current)"
        print(f"  Auto-detected: {csv_path}")

    # load and analyze
    df = load_tps_csv(csv_path)
    m  = compute_wall_tps(df)

    print_analysis(label, m)
    print_zkp_note(m)

    if compare_mode:
        compare_methods(label, df)

    # save summary to file
    out_path = os.path.join(BASE, "tps_wall_result.csv")
    summary = pd.DataFrame([{
        "method":          label,
        "csv_source":      csv_path,
        "n_epochs":        m["n_epochs"],
        "total_confirmed": m["total_confirmed"],
        "wall_time_s":     round(m["wall_time_s"], 2),
        "tps_epoch_wavg":  round(m["epoch_tps_wavg"], 4),
        "tps_wall":        round(m["wall_tps"], 4),
        "overhead_pct":    round(m["overhead_ratio"] * 100, 4),
        "csr":             round(m["csr"], 6),
    }])

    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        summary = pd.concat([existing, summary], ignore_index=True)

    summary.to_csv(out_path, index=False)
    print(f"\n  -> Results saved to: {out_path}")


if __name__ == "__main__":
    main()
