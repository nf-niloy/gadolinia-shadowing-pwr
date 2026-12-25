#!/usr/bin/env python3
"""
Stage 3A: Dataset Audit & Consolidation for Gadolinia Shadowing in a 17x17 PWR.

Audits all 361 Stage 2 OpenMC run checkpoints (360 new runs + A0_clean_nominal)
against results/dataset_manifest.json, verifies zero NaNs/corrupt fields and
strict physics/geometry invariants, and compiles them into a single fast-loading
JSON file on Google Drive for Stage 3A and Stage 3B analyses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np


# Standard VERA 17x17 geometry constants (must match run_stage2.py)
PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50
HALF_GAP_CM = 0.5 * (ASSY_PITCH_CM - 17 * PIN_PITCH_CM)  # 0.04 cm

GUIDE_TUBE_POSITIONS = [
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
]
GT_SET = set(GUIDE_TUBE_POSITIONS)


def pin_rc_to_box_xy(row: int, col: int) -> Tuple[float, float]:
    x_cm = HALF_GAP_CM + (col + 0.5) * PIN_PITCH_CM
    y_cm = HALF_GAP_CM + (16 - row + 0.5) * PIN_PITCH_CM
    return x_cm, y_cm


def pin_gt_metadata(row: int, col: int) -> dict:
    n_ortho = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if abs(row - gr) + abs(col - gc) == 1)
    n_moore = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if max(abs(row - gr), abs(col - gc)) == 1)
    min_d = min(math.hypot(row - gr, col - gc) for gr, gc in GUIDE_TUBE_POSITIONS)
    return {
        "adj_ortho_gt": bool(n_ortho > 0),
        "adj_moore_gt": bool(n_moore > 0),
        "n_ortho_gt_neighbors": int(n_ortho),
        "n_moore_gt_neighbors": int(n_moore),
        "min_gt_dist_pitch": round(float(min_d), 4),
    }


def find_bad_numbers(obj: Any, path: str = "") -> List[str]:
    """Recursively locate any NaN or Inf floating-point values."""
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_bad_numbers(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            bad.extend(find_bad_numbers(v, f"{path}[{idx}]"))
    return bad


def compute_two_group_check(c2g: dict, k_mc: float) -> Tuple[float, float, float]:
    sr1 = float(c2g["Sigma_r1"])
    sr2 = float(c2g["Sigma_r2"])
    s12 = float(c2g["Sigma_12"])
    s21 = float(c2g["Sigma_21"])
    nsf1 = float(c2g["nu_Sigma_f1"])
    nsf2 = float(c2g["nu_Sigma_f2"])
    delta0 = sr1 * sr2 - s12 * s21
    k0_2g = (nsf1 * sr2 + nsf2 * s12) / delta0
    w_2g = (nsf2 * sr1 + nsf1 * s21) / delta0
    diff_pcm = (k0_2g - k_mc) * 1e5
    return k0_2g, w_2g, diff_pcm


def audit_and_compile(
    manifest_path: str,
    dataset_dir: str,
    output_path: str,
) -> dict:
    t0 = time.perf_counter()
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_runs = manifest["runs"]
    manifest_by_id = {r["run_id"]: r for r in manifest_runs}

    errors: List[str] = []
    warnings: List[str] = []

    raw_by_id: Dict[str, dict] = {}
    clean_runs_out: Dict[str, dict] = {}
    poisoned_runs_out: List[dict] = []

    k_vals: List[float] = []
    f_epi_vals: List[float] = []
    wall_times_new: List[float] = []
    speeds_new: List[float] = []
    clean_2g_diffs_pcm: Dict[str, float] = {}
    total_absorber_pins = 0

    for entry in manifest_runs:
        rid = entry["run_id"]
        fpath = os.path.join(dataset_dir, f"{rid}.json")
        if not os.path.isfile(fpath):
            errors.append(f"{rid}: missing file {fpath}")
            continue

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            errors.append(f"{rid}: JSON parse error: {exc}")
            continue

        raw_by_id[rid] = data

        # 1. NaN / Inf check across entire payload
        bad_nums = find_bad_numbers(data)
        if bad_nums:
            errors.append(f"{rid}: non-finite values: {bad_nums[:5]}")

        # 2. Manifest identity checks
        for key in ("run_id", "block", "subblock", "split", "clean_ref", "layout_family"):
            if data.get(key) != entry.get(key):
                errors.append(f"{rid}: mismatch on {key} ({data.get(key)} vs {entry.get(key)})")
        if data.get("cv_fold") != entry.get("cv_fold"):
            errors.append(f"{rid}: mismatch on cv_fold ({data.get('cv_fold')} vs {entry.get('cv_fold')})")
        if int(data.get("n_pins", -1)) != int(entry["n_pins"]):
            errors.append(f"{rid}: mismatch on n_pins ({data.get('n_pins')} vs {entry['n_pins']})")
        if int(data.get("active_histories", -1)) != int(entry["active_histories"]):
            errors.append(f"{rid}: mismatch on active_histories ({data.get('active_histories')} vs {entry['active_histories']})")
        if entry.get("reuse_stage1_relpath") is None:
            if int(data.get("seed", -1)) != int(entry["seed"]):
                errors.append(f"{rid}: mismatch on seed ({data.get('seed')} vs {entry['seed']})")
        if data.get("condition", {}).get("condition_id") != entry["condition"]["condition_id"]:
            errors.append(f"{rid}: condition_id mismatch")
        if data.get("pins") != entry["pins"]:
            errors.append(f"{rid}: pins list differs from manifest")

        # 3. k_inf sanity bounds
        k_val = float(data["k_inf"])
        k_std = float(data["k_inf_std"])
        k_vals.append(k_val)
        if not (0.70 <= k_val <= 1.65):
            errors.append(f"{rid}: k_inf={k_val:.5f} outside [0.70, 1.65]")
        if not (0.0 < k_std <= 0.005):
            errors.append(f"{rid}: k_inf_std={k_std:.6f} outside (0, 0.005]")

        if entry.get("reuse_stage1_relpath") is None:
            wall_times_new.append(float(data.get("wall_time_s", 0.0)))
            speeds_new.append(float(data.get("active_hist_per_sec", 0.0)))

        # 4. Clean vs Poisoned specific physics checks
        n_pins = int(entry["n_pins"])
        cond = data["condition"]
        if n_pins == 0:
            c2g = data.get("two_group_constants")
            if not isinstance(c2g, dict):
                errors.append(f"{rid}: missing two_group_constants on clean run")
                continue
            for req in ("D_1", "D_2", "Sigma_a1", "Sigma_a2", "Sigma_12", "Sigma_21",
                        "Sigma_r1", "Sigma_r2", "nu_Sigma_f1", "nu_Sigma_f2"):
                val = float(c2g.get(req, -1.0))
                if val <= 0.0:
                    errors.append(f"{rid}: two_group_constants[{req}]={val} <= 0")
            k0_2g, w_2g, diff_pcm = compute_two_group_check(c2g, k_val)
            clean_2g_diffs_pcm[rid] = diff_pcm
            if abs(diff_pcm) > 300.0:
                warnings.append(f"{rid}: |k0_2g - k_mc| = {abs(diff_pcm):.1f} pcm > 300 pcm")
            if "k_inf_2g" in c2g and abs(float(c2g["k_inf_2g"]) - k0_2g) > 1e-6:
                errors.append(f"{rid}: stored k_inf_2g disagrees with recomputed value")

            cp = data.get("clean_pin_powers", [])
            if int(data.get("n_fissile_pins", -1)) != 264 or len(cp) != 264:
                errors.append(f"{rid}: expected 264 clean_pin_powers, got {len(cp)}")
            else:
                p_arr = np.array([float(p["power_norm"]) for p in cp], dtype=float)
                if abs(float(np.mean(p_arr)) - 1.0) > 1e-4:
                    errors.append(f"{rid}: mean clean power_norm={np.mean(p_arr):.6f} != 1")
                if np.any(p_arr <= 0.0):
                    errors.append(f"{rid}: non-positive clean pin power")
                seen_rc = set()
                for p in cp:
                    rc = (int(p["row"]), int(p["col"]))
                    if rc in GT_SET or rc in seen_rc:
                        errors.append(f"{rid}: invalid/duplicate clean pin coordinate {rc}")
                    seen_rc.add(rc)

            # Store compact clean entry
            clean_power_grid = [
                [int(p["row"]), int(p["col"]), float(p["power_norm"]), float(p["fission"]), float(p["fission_std"])]
                for p in cp
            ]
            clean_runs_out[rid] = {
                "run_id": rid,
                "block": data["block"],
                "subblock": data["subblock"],
                "split": data["split"],
                "condition": cond,
                "seed": int(data["seed"]),
                "active_histories": int(data["active_histories"]),
                "wall_time_s": float(data.get("wall_time_s", 0.0)),
                "active_hist_per_sec": float(data.get("active_hist_per_sec", 0.0)),
                "k_inf": k_val,
                "k_inf_std": k_std,
                "n_fissile_pins": int(data["n_fissile_pins"]),
                "peak_pin_power": float(data["peak_pin_power"]),
                "peak_pin_rc": data["peak_pin_rc"],
                "geometry": data.get("geometry", {}),
                "two_group_constants": c2g,
                "k0_2g_recomputed": float(k0_2g),
                "w_2g_recomputed": float(w_2g),
                "k0_2g_diff_pcm": float(diff_pcm),
                # Columns: [row, col, power_norm, fission, fission_std]
                "clean_pin_powers": clean_power_grid,
            }
        else:
            abs_pins = data.get("absorber_pins", [])
            if len(abs_pins) != n_pins:
                errors.append(f"{rid}: len(absorber_pins)={len(abs_pins)} != n_pins={n_pins}")
            abs_is_fissile = bool(cond.get("absorber_is_fissile", True))
            exp_fiss = 264 if abs_is_fissile else (264 - n_pins)
            pp = data.get("pin_powers", [])
            if int(data.get("n_fissile_pins", -1)) != exp_fiss or len(pp) != exp_fiss:
                errors.append(f"{rid}: expected {exp_fiss} fissile pin_powers, got {len(pp)}")
            else:
                p_arr = np.array([float(p["power_norm"]) for p in pp], dtype=float)
                if abs(float(np.mean(p_arr)) - 1.0) > 1e-4:
                    errors.append(f"{rid}: mean pin power_norm={np.mean(p_arr):.6f} != 1")

            f_epi = float(data["epithermal_fraction_f"])
            f_epi_vals.append(f_epi)
            if not (0.0 <= f_epi <= 1.0):
                errors.append(f"{rid}: epithermal_fraction_f={f_epi} outside [0,1]")

            sum_a_calc = 0.0
            sum_epi_calc = 0.0
            abs_rc_seen = set()
            for ap in abs_pins:
                r, c = int(ap["row"]), int(ap["col"])
                if (r, c) in GT_SET or (r, c) in abs_rc_seen:
                    errors.append(f"{rid}: invalid/duplicate absorber pin {(r, c)}")
                abs_rc_seen.add((r, c))

                ex_x, ex_y = pin_rc_to_box_xy(r, c)
                if abs(float(ap["x_cm"]) - ex_x) > 1e-5 or abs(float(ap["y_cm"]) - ex_y) > 1e-5:
                    errors.append(f"{rid}: coordinate mismatch at {(r, c)}")

                a_th = float(ap["abs_thermal"])
                a_ep = float(ap["abs_epithermal"])
                a_tot = float(ap["abs_total"])
                a_sd = float(ap["abs_total_std"])
                f_pin = float(ap["f_epi_pin"])
                if a_tot <= 0.0 or a_th < 0.0 or a_ep < 0.0 or a_sd <= 0.0:
                    errors.append(f"{rid}: non-physical absorption at {(r, c)}: tot={a_tot}, std={a_sd}")
                if abs((a_th + a_ep) - a_tot) > 1e-9:
                    errors.append(f"{rid}: abs_th + abs_epi != abs_total at {(r, c)}")
                if not (0.0 <= f_pin <= 1.0):
                    errors.append(f"{rid}: f_epi_pin={f_pin} outside [0,1] at {(r, c)}")

                # Strict guide-tube adjacency verification
                gt_exp = pin_gt_metadata(r, c)
                for gk, gv in gt_exp.items():
                    got = ap.get(gk)
                    if isinstance(gv, float):
                        if got is None or abs(float(got) - gv) > 1e-3:
                            errors.append(f"{rid}: GT field {gk} mismatch at {(r, c)} ({got} vs {gv})")
                    else:
                        if got != gv:
                            errors.append(f"{rid}: GT field {gk} mismatch at {(r, c)} ({got} vs {gv})")

                sum_a_calc += a_tot
                sum_epi_calc += a_ep

            if abs(sum_a_calc - float(data["sum_absorber_absorption"])) > 1e-7:
                errors.append(f"{rid}: sum_absorber_absorption mismatch")
            if sum_a_calc > 0 and abs((sum_epi_calc / sum_a_calc) - f_epi) > 1e-5:
                errors.append(f"{rid}: f_epi mismatch ({sum_epi_calc / sum_a_calc:.6f} vs {f_epi:.6f})")

            total_absorber_pins += len(abs_pins)

            # Compact pin_powers: [row, col, power_norm, fission, fission_std]
            pin_powers_compact = [
                [int(p["row"]), int(p["col"]), float(p["power_norm"]), float(p["fission"]), float(p["fission_std"])]
                for p in pp
            ]

            poisoned_runs_out.append({
                "run_id": rid,
                "block": data["block"],
                "subblock": data["subblock"],
                "split": data["split"],
                "cv_fold": data["cv_fold"],
                "condition": cond,
                "clean_ref": data["clean_ref"],
                "layout_family": data["layout_family"],
                "n_pins": n_pins,
                "pins": data["pins"],
                "layout_summary": data["layout_summary"],
                "duplicate_of": data.get("duplicate_of"),
                "seed": int(data["seed"]),
                "active_histories": int(data["active_histories"]),
                "wall_time_s": float(data.get("wall_time_s", 0.0)),
                "active_hist_per_sec": float(data.get("active_hist_per_sec", 0.0)),
                "k_inf": k_val,
                "k_inf_std": k_std,
                "n_fissile_pins": int(data["n_fissile_pins"]),
                "peak_pin_power": float(data["peak_pin_power"]),
                "peak_pin_rc": data["peak_pin_rc"],
                "sum_absorber_absorption": float(data["sum_absorber_absorption"]),
                "epithermal_fraction_f": f_epi,
                "absorber_nuclides": data.get("absorber_nuclides", []),
                "absorber_pins": abs_pins,
                "pin_powers": pin_powers_compact,
            })

    # 5. Cross-run referential integrity checks
    for r in poisoned_runs_out:
        if r["clean_ref"] not in clean_runs_out:
            errors.append(f"{r['run_id']}: clean_ref={r['clean_ref']} missing from clean_runs")
        dup = r.get("duplicate_of")
        if dup is not None:
            if dup not in raw_by_id:
                errors.append(f"{r['run_id']}: duplicate_of={dup} missing")
            else:
                orig = raw_by_id[dup]
                if orig["pins"] != r["pins"]:
                    errors.append(f"{r['run_id']}: duplicate pins do not match {dup}")
                if orig["condition"]["condition_id"] != r["condition"]["condition_id"]:
                    errors.append(f"{r['run_id']}: duplicate condition does not match {dup}")
                if int(orig["seed"]) == int(r["seed"]):
                    errors.append(f"{r['run_id']}: duplicate has identical seed to {dup}")

    # Attach clean_power_norm onto every absorber pin for zero-lookup convenience
    clean_pmaps: Dict[str, Dict[Tuple[int, int], float]] = {}
    for cid, cr in clean_runs_out.items():
        clean_pmaps[cid] = {(row[0], row[1]): row[2] for row in cr["clean_pin_powers"]}
    for r in poisoned_runs_out:
        pmap = clean_pmaps.get(r["clean_ref"], {})
        for ap in r["absorber_pins"]:
            ap["clean_power_norm"] = float(pmap[(int(ap["row"]), int(ap["col"]))])

    audit_summary = {
        "schema_version": "stage3a_compiled_v1",
        "manifest_sha256": manifest.get("manifest_sha256"),
        "expected_entries": len(manifest_runs),
        "found_entries": len(raw_by_id),
        "n_clean_runs": len(clean_runs_out),
        "n_poisoned_runs": len(poisoned_runs_out),
        "total_absorber_pins": total_absorber_pins,
        "split_counts": dict(Counter(r["split"] for r in manifest_runs)),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "k_inf_min": float(min(k_vals)) if k_vals else None,
        "k_inf_max": float(max(k_vals)) if k_vals else None,
        "f_epi_min": float(min(f_epi_vals)) if f_epi_vals else None,
        "f_epi_max": float(max(f_epi_vals)) if f_epi_vals else None,
        "clean_2g_diffs_pcm": {k: round(v, 2) for k, v in sorted(clean_2g_diffs_pcm.items())},
        "new_runs_total_wall_hours": round(float(sum(wall_times_new) / 3600.0), 3),
        "new_runs_median_hist_per_sec": round(float(np.median(speeds_new)), 1) if speeds_new else None,
        "audit_passed": (len(errors) == 0 and len(raw_by_id) == len(manifest_runs)),
    }

    print("=" * 84)
    print("STAGE 3A DATASET AUDIT SUMMARY")
    print("=" * 84)
    print(f"  Manifest entries : {audit_summary['found_entries']}/{audit_summary['expected_entries']} "
          f"(clean={audit_summary['n_clean_runs']}, poisoned={audit_summary['n_poisoned_runs']})")
    print(f"  Total abs pins   : {total_absorber_pins:,}")
    print(f"  k_inf range      : [{audit_summary['k_inf_min']:.5f}, {audit_summary['k_inf_max']:.5f}]")
    print(f"  f_epi range      : [{audit_summary['f_epi_min']:.4f}, {audit_summary['f_epi_max']:.4f}]")
    print(f"  Total wall time  : {audit_summary['new_runs_total_wall_hours']:.2f} h "
          f"(median speed: {audit_summary['new_runs_median_hist_per_sec']:,.0f} hist/s)")
    print(f"  Clean 2G k diff  : {audit_summary['clean_2g_diffs_pcm']}")
    print(f"  Errors / Warnings: {len(errors)} errors, {len(warnings)} warnings")
    if warnings:
        for w in warnings[:10]:
            print(f"    [WARN] {w}")
    if errors:
        for e in errors[:20]:
            print(f"    [ERR ] {e}")
        print("=" * 84)
        raise RuntimeError(f"Dataset audit FAILED with {len(errors)} errors!")

    compiled = {
        "schema_version": "stage3a_compiled_v1",
        "pin_powers_columns": ["row", "col", "power_norm", "fission", "fission_std"],
        "audit_summary": audit_summary,
        "clean_runs": clean_runs_out,
        "runs": poisoned_runs_out,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(compiled, f, separators=(",", ":"))
    os.replace(tmp_path, output_path)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    t_write = time.perf_counter() - t0

    # Verify fast reload integrity
    t_load0 = time.perf_counter()
    with open(output_path, "r", encoding="utf-8") as f:
        reloaded = json.load(f)
    t_load = time.perf_counter() - t_load0
    assert len(reloaded["clean_runs"]) == 7
    assert len(reloaded["runs"]) == 354

    print(f"  Compiled output  : {output_path} ({size_mb:.2f} MB)")
    print(f"  Audit + compile  : {t_write:.2f} s | Reload test: {t_load:.2f} s | STATUS: PASS (361/361)")
    print("=" * 84)
    return audit_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and compile all 361 Stage 2 OpenMC JSON runs.")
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
        help="Directory holding the 361 <run_id>.json files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json",
        help="Output path for compiled dataset JSON.",
    )
    args = parser.parse_args()
    audit_and_compile(args.manifest, args.dataset_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
