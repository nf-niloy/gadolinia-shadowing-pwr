#!/usr/bin/env python3
"""
Lightweight Stage 2 Dataset Progress & ETA Tracker.

Reads dataset_manifest.json, inspects completed JSON checkpoints in the dataset
directory, validates that each checkpoint matches its manifest run_id, seed, and
active_histories, and prints per-block, per-subblock, and per-chunk progress
with empirical ETA.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple


DEFAULT_CLEAN_WALL_S = 265.0
DEFAULT_POIS_WALL_S = 130.0


def check_completed(entry: dict, dataset_dir: str) -> Tuple[bool, float]:
    """Return (is_valid_completed, measured_wall_time_s)."""
    path = os.path.join(dataset_dir, f"{entry['run_id']}.json")
    if not os.path.isfile(path):
        return False, 0.0
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ok = (
            data.get("run_id") == entry["run_id"]
            and int(data.get("active_histories", -1)) == int(entry["active_histories"])
            and int(data.get("n_pins", -1)) == int(entry["n_pins"])
        )
        if not ok:
            return False, 0.0
        # For non-reused runs, also verify exact seed match
        if entry.get("reuse_stage1_relpath") is None and int(data.get("seed", -1)) != int(entry["seed"]):
            return False, 0.0
        return True, float(data.get("wall_time_s", 0.0))
    except Exception:
        return False, 0.0


def fmt_eta(seconds: float) -> str:
    if seconds <= 0.5:
        return "0m"
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m"
    return f"{mins}m {int(seconds % 60):02d}s"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 dataset completion & ETA report.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/dataset_manifest.json",
        help="Path to dataset_manifest.json.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset",
        help="Directory holding completed <run_id>.json checkpoints.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print compact block + chunk summary only.",
    )
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    runs = manifest["runs"]
    status: Dict[str, bool] = {}
    clean_times: List[float] = []
    pois_times: List[float] = []

    for r in runs:
        done, wt = check_completed(r, args.dataset_dir)
        status[r["run_id"]] = done
        if done and wt > 1.0 and r.get("reuse_stage1_relpath") is None:
            if r["n_pins"] == 0:
                clean_times.append(wt)
            else:
                pois_times.append(wt)

    avg_clean_s = sum(clean_times) / len(clean_times) if clean_times else DEFAULT_CLEAN_WALL_S
    avg_pois_s = sum(pois_times) / len(pois_times) if pois_times else DEFAULT_POIS_WALL_S
    rate_src = "measured" if (clean_times or pois_times) else "est"

    def rem_seconds(subset: List[dict]) -> float:
        tot = 0.0
        for r in subset:
            if not status[r["run_id"]] and r.get("reuse_stage1_relpath") is None:
                tot += avg_clean_s if r["n_pins"] == 0 else avg_pois_s
        return tot

    new_runs = [r for r in runs if r.get("reuse_stage1_relpath") is None]
    done_all = sum(1 for r in runs if status[r["run_id"]])
    done_new = sum(1 for r in new_runs if status[r["run_id"]])
    eta_all = rem_seconds(new_runs)

    print("=" * 84)
    print(
        f"STAGE 2 DATASET STATUS | Completed: {done_new}/{len(new_runs)} new runs "
        f"({done_all}/{len(runs)} incl. A0_clean) | Remaining ETA ({rate_src}): {fmt_eta(eta_all)}"
    )
    print(f"  Avg wall/run ({rate_src}): clean(4M)={avg_clean_s:.0f}s | poisoned(2M)={avg_pois_s:.0f}s")
    print("=" * 84)

    if not args.compact:
        # Subblock breakdown
        sub_order: List[Tuple[str, str]] = []
        sub_groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        for r in runs:
            k = (r["block"], r["subblock"])
            if k not in sub_groups:
                sub_order.append(k)
            sub_groups[k].append(r)

        print(f"{'Block / Subblock':<24} {'Done/Tot':>10} {'Pct':>7} {'Rem ETA':>12}")
        print("-" * 84)
        for blk in ["A", "B"]:
            for b, sub in [k for k in sub_order if k[0] == blk]:
                grp = sub_groups[(b, sub)]
                d = sum(1 for r in grp if status[r["run_id"]])
                pct = 100.0 * d / len(grp) if grp else 100.0
                print(f"  {sub:<22} {d:4d}/{len(grp):<5d} {pct:6.1f}% {fmt_eta(rem_seconds(grp)):>12}")
            bgrp = [r for r in runs if r["block"] == blk]
            bd = sum(1 for r in bgrp if status[r["run_id"]])
            bpct = 100.0 * bd / len(bgrp) if bgrp else 100.0
            print(f"BLOCK {blk:<18} {bd:4d}/{len(bgrp):<5d} {bpct:6.1f}% {fmt_eta(rem_seconds(bgrp)):>12}")
            print("-" * 84)

    # Chunk breakdown
    print("Chunk Progress:")
    for ch in manifest.get("recommended_chunks", []):
        ch_runs = [
            r for r in new_runs
            if r["block"] == ch["block"] and ch["start"] <= int(r["block_index"]) < ch["end"]
        ]
        cd = sum(1 for r in ch_runs if status[r["run_id"]])
        pct = 100.0 * cd / len(ch_runs) if ch_runs else 100.0
        tag = "DONE" if cd == len(ch_runs) else ("PART" if cd > 0 else "TODO")
        print(
            f"  [{tag:4s}] Chunk {ch['chunk']} (--block {ch['block']} {ch['start']:3d}:{ch['end']:3d}): "
            f"{cd:2d}/{len(ch_runs):2d} ({pct:5.1f}%) | ETA {fmt_eta(rem_seconds(ch_runs)):>8} | {ch['desc']}"
        )
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
