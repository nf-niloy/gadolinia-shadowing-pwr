#!/usr/bin/env python3
"""
Deterministic Stage 2 Dataset Manifest Generator for Gadolinia Shadowing in a 17x17 PWR.

Generates a fully reproducible, seed-locked manifest of 361 dataset entries
(360 new OpenMC runs + 1 nominal clean reference reused from Stage 1) partitioned into:

  - Block A (Nominal HFP: 4.5 wt% U-235, 8 wt% Gd2O3, 0.71 g/cm^3 H2O, 0 ppm B, 900K/600K):
      * A0_clean        : 1 clean 4M reference (reuses Stage 1 pilot_runs/clean.json)
      * A1_single       : 12 single-pin (N=1) local-environment / GT-adjacency / edge probes
      * A2_pairs        : 24 pair (N=2) distance-sweep, GT-straddling, and GT-matched runs
      * A3_multi        : 164 multi-pin runs (N in {4, 6, 8, 12}: symmetric, clustered,
                          random, strictly GT-ortho-adjacent, strictly GT-non-adjacent)
                          -> A1 + A2 + A3 = 200 Train/CV pool runs (stratified 5-fold CV)
      * A4_extrap_test  : 36 extrapolation test runs (Test A: N in {16, 20, 24},
                          balanced symmetric / random / clustered, anchored to Stage 1 layouts)
      * A5_noise_dups   : 8 independent-seed duplicate runs across N in {1,2,4,8,12,16,20,24}
                          to measure the empirical Monte Carlo noise floor vs pin count

  - Block B (Physics & OOD Condition / Absorber Sweep — Test B & Test C):
      * 11 distinct physical regimes (6 new clean 4M runs + 110 poisoned 2M runs = 116 runs):
          B01_gd2pct    : 2 wt% Gd2O3 (nominal host lattice)
          B02_gd4pct    : 4 wt% Gd2O3 (nominal host lattice)
          B03_gd12pct   : 12 wt% Gd2O3 (nominal host lattice)
          B04_boron600  : 600 ppm soluble boron in H2O (+ own 4M clean)
          B05_boron1200 : 1200 ppm soluble boron in H2O (+ own 4M clean)
          B06_rho045    : 0.45 g/cm^3 voided H2O, 600 K (+ own 4M clean)
          B07_rho065    : 0.65 g/cm^3 hot-outlet H2O, 600 K (+ own 4M clean)
          B08_rho076    : 0.76 g/cm^3 cold-inlet H2O, 600 K (+ own 4M clean)
          B09_enr3pct   : 3.0 wt% U-235 (+ own 4M clean)
          B10_erbia6pct : Test C — UO2 + 6.0 wt% natural Er2O3 at 900 K (nominal host)
          B11_b4c2pct   : Test C — non-fissile Al2O3 + 2.0 wt% natural B4C at 600 K (nominal host)
        Each regime includes 10 poisoned layouts: 5 cross-condition anchored layouts
        (N=1, N=2 touching, N=12 Stage1-gd12, N=24 Stage1-sym, N=24 Stage1-clustered)
        plus 5 fresh condition-specific layouts (N=8 sym, N=8 clustered, N=12 rand,
        N=12 clustered, N=16 rand).

All non-duplicate layouts within a condition are deduplicated modulo the full D4
symmetry group (8 rotations/reflections) of the 17x17 square assembly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# =============================================================================
# VERA 17x17 Geometry Constants (must match run_stage1.py / run_stage2.py)
# =============================================================================
GRID_N = 17
PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50

GUIDE_TUBE_POSITIONS: List[Tuple[int, int]] = [
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
]
GT_SET: Set[Tuple[int, int]] = set(GUIDE_TUBE_POSITIONS)
FUEL_PINS: List[Tuple[int, int]] = [
    (r, c) for r in range(GRID_N) for c in range(GRID_N) if (r, c) not in GT_SET
]
FUEL_SET: Set[Tuple[int, int]] = set(FUEL_PINS)

# Exact Stage 1 anchor layouts (from scripts/run_stage1.py & blueprint p.5)
STAGE1_GD12: List[Tuple[int, int]] = [
    (1, 13),
    (3, 4), (3, 5),
    (4, 4), (4, 5),
    (7, 12),
    (8, 13),
    (9, 1),
    (11, 6), (11, 7),
    (14, 2),
    (15, 13),
]

STAGE1_GD24_SYM: List[Tuple[int, int]] = [
    (1, 1), (1, 15),
    (2, 4), (2, 12),
    (4, 2), (4, 4), (4, 7), (4, 9), (4, 12), (4, 14),
    (7, 4), (7, 12),
    (9, 4), (9, 12),
    (12, 2), (12, 4), (12, 7), (12, 9), (12, 12), (12, 14),
    (14, 4), (14, 12),
    (15, 1), (15, 15),
]

STAGE1_GD24_CLUSTERED: List[Tuple[int, int]] = [
    (0, 8),
    (1, 3), (1, 5), (1, 6), (1, 7),
    (2, 3), (2, 4),
    (3, 2), (3, 4), (3, 5), (3, 7),
    (4, 5), (4, 7),
    (5, 4), (5, 6),
    (6, 3), (6, 6),
    (12, 7), (12, 8), (12, 9), (12, 16),
    (13, 8), (13, 9),
    (16, 16),
]

# Precompute guide-tube adjacency pools over the 264 fuel pins
def _gt_ortho_neighbors(r: int, c: int) -> int:
    return sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if abs(r - gr) + abs(c - gc) == 1)

def _gt_moore_neighbors(r: int, c: int) -> int:
    return sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if max(abs(r - gr), abs(c - gc)) == 1)

ORTHO_GT_PINS: List[Tuple[int, int]] = [p for p in FUEL_PINS if _gt_ortho_neighbors(*p) > 0]
DIAG_ONLY_GT_PINS: List[Tuple[int, int]] = [
    p for p in FUEL_PINS if _gt_ortho_neighbors(*p) == 0 and _gt_moore_neighbors(*p) > 0
]
NON_GT_PINS: List[Tuple[int, int]] = [p for p in FUEL_PINS if _gt_moore_neighbors(*p) == 0]


# =============================================================================
# Symmetry (D4) Canonicalization & Orbit Helpers
# =============================================================================
def _d4_transforms(r: int, c: int) -> List[Tuple[int, int]]:
    m = GRID_N - 1
    return [
        (r, c),
        (r, m - c),
        (m - r, c),
        (m - r, m - c),
        (c, r),
        (c, m - r),
        (m - c, r),
        (m - c, m - r),
    ]

def canonical_d4(pins: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Return lexicographically minimal D4-equivalent sorted tuple of pins."""
    variants = []
    for k in range(8):
        img = tuple(sorted(_d4_transforms(r, c)[k] for r, c in pins))
        variants.append(img)
    return min(variants)

def d4_orbit(r: int, c: int) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted(set(_d4_transforms(r, c))))

def d2_orbit(r: int, c: int) -> Tuple[Tuple[int, int], ...]:
    """4-fold mirror symmetry across horizontal & vertical centerlines."""
    m = GRID_N - 1
    return tuple(sorted({(r, c), (r, m - c), (m - r, c), (m - r, m - c)}))

def build_orbits(orbit_fn) -> Dict[int, List[Tuple[Tuple[int, int], ...]]]:
    seen: Set[Tuple[int, int]] = set()
    by_size: Dict[int, List[Tuple[Tuple[int, int], ...]]] = defaultdict(list)
    for p in FUEL_PINS:
        if p in seen:
            continue
        orb = orbit_fn(*p)
        if all(q in FUEL_SET for q in orb):
            for q in orb:
                seen.add(q)
            by_size[len(orb)].append(orb)
    return by_size

D4_ORBITS = build_orbits(d4_orbit)   # sizes 4 (axes/diags) and 8 (generic)
D2_ORBITS = build_orbits(d2_orbit)   # sizes 2 (centerlines) and 4 (generic)


# =============================================================================
# Layout Validation & Structural Metadata
# =============================================================================
def validate_pins(pins: Sequence[Tuple[int, int]], expected_n: int) -> List[Tuple[int, int]]:
    pts = sorted((int(r), int(c)) for r, c in pins)
    if len(pts) != expected_n:
        raise ValueError(f"Expected {expected_n} pins, got {len(pts)}")
    if len(set(pts)) != expected_n:
        raise ValueError(f"Duplicate pin in layout: {pts}")
    for r, c in pts:
        if not (0 <= r < GRID_N and 0 <= c < GRID_N):
            raise ValueError(f"Out-of-bounds pin {(r, c)}")
        if (r, c) in GT_SET:
            raise ValueError(f"Pin {(r, c)} overlaps guide tube")
    return pts


def compute_layout_summary(pins: Sequence[Tuple[int, int]]) -> dict:
    n = len(pins)
    if n == 0:
        return {
            "n_ortho_gt": 0,
            "n_moore_gt": 0,
            "n_non_gt": 0,
            "frac_ortho_gt": 0.0,
            "frac_moore_gt": 0.0,
            "min_pair_dist_pitch": None,
            "mean_nn_dist_pitch": None,
            "n_touching_pairs": 0,
            "n_diag_pairs": 0,
        }
    n_ortho = sum(1 for r, c in pins if _gt_ortho_neighbors(r, c) > 0)
    n_moore = sum(1 for r, c in pins if _gt_moore_neighbors(r, c) > 0)
    n_non = n - n_moore

    if n == 1:
        min_d = None
        mean_nn = None
        n_touch = 0
        n_diag = 0
    else:
        dists = []
        nn_dists = []
        n_touch = 0
        n_diag = 0
        for i, (r1, c1) in enumerate(pins):
            di = []
            for j, (r2, c2) in enumerate(pins):
                if i == j:
                    continue
                d = math.hypot(r1 - r2, c1 - c2)
                di.append(d)
                if j > i:
                    dists.append(d)
                    if abs(d - 1.0) < 1e-9:
                        n_touch += 1
                    elif abs(d - math.sqrt(2.0)) < 1e-9:
                        n_diag += 1
            nn_dists.append(min(di))
        min_d = round(float(min(dists)), 4)
        mean_nn = round(float(np.mean(nn_dists)), 4)

    return {
        "n_ortho_gt": int(n_ortho),
        "n_moore_gt": int(n_moore),
        "n_non_gt": int(n_non),
        "frac_ortho_gt": round(n_ortho / n, 4),
        "frac_moore_gt": round(n_moore / n, 4),
        "min_pair_dist_pitch": min_d,
        "mean_nn_dist_pitch": mean_nn,
        "n_touching_pairs": int(n_touch),
        "n_diag_pairs": int(n_diag),
    }


# =============================================================================
# Diverse Layout Generators
# =============================================================================
def sample_symmetric(n: int, rng: np.random.Generator, prefer_d4: bool = True) -> List[Tuple[int, int]]:
    """Sample an exact D4 (8-fold) or D2 (4-fold) symmetric layout of size n."""
    if prefer_d4 and n % 4 == 0:
        orbs4 = list(D4_ORBITS[4])
        orbs8 = list(D4_ORBITS[8])
        # Choose number of 8-orbits k8 such that remaining n - 8*k8 is divisible by 4
        max_k8 = min(n // 8, len(orbs8))
        valid_k8 = [k for k in range(0, max_k8 + 1) if (n - 8 * k) // 4 <= len(orbs4)]
        # Favor layouts with at least one 8-orbit when n >= 8
        weights = np.array([1.0 + (2.0 if k > 0 else 0.0) for k in valid_k8], dtype=float)
        weights /= weights.sum()
        k8 = int(rng.choice(valid_k8, p=weights))
        k4 = (n - 8 * k8) // 4
        chosen = []
        if k8 > 0:
            for idx in rng.choice(len(orbs8), size=k8, replace=False):
                chosen.extend(orbs8[int(idx)])
        if k4 > 0:
            for idx in rng.choice(len(orbs4), size=k4, replace=False):
                chosen.extend(orbs4[int(idx)])
        return validate_pins(chosen, n)

    # D2 symmetry (supports any even n >= 2, including n=6, 10, 14, ...)
    if n % 2 != 0:
        raise ValueError(f"Cannot build D2 symmetric layout for odd n={n}")
    orbs2 = list(D2_ORBITS[2])
    orbs4 = list(D2_ORBITS[4])
    max_k4 = min(n // 4, len(orbs4))
    valid_k4 = [k for k in range(0, max_k4 + 1) if (n - 4 * k) // 2 <= len(orbs2)]
    weights = np.array([1.0 + k for k in valid_k4], dtype=float)
    weights /= weights.sum()
    k4 = int(rng.choice(valid_k4, p=weights))
    k2 = (n - 4 * k4) // 2
    chosen = []
    if k4 > 0:
        for idx in rng.choice(len(orbs4), size=k4, replace=False):
            chosen.extend(orbs4[int(idx)])
    if k2 > 0:
        for idx in rng.choice(len(orbs2), size=k2, replace=False):
            chosen.extend(orbs2[int(idx)])
    return validate_pins(chosen, n)


def _grow_cluster_from_seed(
    seed_pin: Tuple[int, int],
    target_k: int,
    available: Set[Tuple[int, int]],
    rng: np.random.Generator,
    mode: str,
) -> List[Tuple[int, int]]:
    """Grow a compact or ribbon cluster of size target_k starting from seed_pin."""
    cluster = [seed_pin]
    cset = {seed_pin}
    while len(cluster) < target_k:
        # Candidate frontier: prefer orthogonal neighbors (dist=1), then Moore (dist=sqrt(2)), else nearest available
        ortho_cand = []
        diag_cand = []
        for r, c in cluster:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                q = (r + dr, c + dc)
                if q in available and q not in cset:
                    ortho_cand.append(q)
            for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                q = (r + dr, c + dc)
                if q in available and q not in cset:
                    diag_cand.append(q)
        if mode == "tight":
            # Weight candidates by how many cluster pins they touch (creates dense 2x2 / 3x3 blocks)
            if ortho_cand:
                counts = Counter(ortho_cand)
                cands = list(counts.keys())
                probs = np.array([counts[q] ** 2 for q in cands], dtype=float)
                probs /= probs.sum()
                nxt = cands[int(rng.choice(len(cands), p=probs))]
            elif diag_cand:
                cands = sorted(set(diag_cand))
                nxt = cands[int(rng.integers(0, len(cands)))]
            else:
                rem = sorted(available - cset)
                sr, sc = seed_pin
                rem.sort(key=lambda q: math.hypot(q[0] - sr, q[1] - sc))
                nxt = rem[0]
        elif mode == "ribbon":
            # Prefer extending along one axis (row/col) to form chains/ribbons
            if ortho_cand:
                cands = sorted(set(ortho_cand))
                # Bias toward horizontal or vertical continuity
                probs = []
                for q in cands:
                    same_row = sum(1 for p in cluster if p[0] == q[0])
                    same_col = sum(1 for p in cluster if p[1] == q[1])
                    probs.append(1.0 + 3.0 * max(same_row, same_col))
                probs_arr = np.array(probs, dtype=float)
                probs_arr /= probs_arr.sum()
                nxt = cands[int(rng.choice(len(cands), p=probs_arr))]
            elif diag_cand:
                cands = sorted(set(diag_cand))
                nxt = cands[int(rng.integers(0, len(cands)))]
            else:
                rem = sorted(available - cset)
                nxt = rem[int(rng.integers(0, len(rem)))]
        else:
            # Organic blob (mix of ortho and diagonal frontier)
            pool = sorted(set(ortho_cand) | set(diag_cand))
            if pool:
                nxt = pool[int(rng.integers(0, len(pool)))]
            else:
                rem = sorted(available - cset)
                nxt = rem[int(rng.integers(0, len(rem)))]
        cluster.append(nxt)
        cset.add(nxt)
    return cluster


def sample_clustered(n: int, rng: np.random.Generator, style: str) -> List[Tuple[int, int]]:
    """
    Generate diverse clustered layouts:
      - 'single_tight'  : 1 compact contiguous blob (interior or random seed)
      - 'corner_tight'  : 1 compact blob anchored near assembly corner/edge (mirror amplification)
      - 'multi_clump'   : 2 or 3 separated tight clumps (plus optional 1-2 isolated stragglers)
      - 'ribbon'        : contiguous linear/L-shaped chain
    """
    avail = set(FUEL_PINS)
    if style == "single_tight":
        seed = FUEL_PINS[int(rng.integers(0, len(FUEL_PINS)))]
        pts = _grow_cluster_from_seed(seed, n, avail, rng, mode="tight")
        return validate_pins(pts, n)
    if style == "corner_tight":
        edge_pins = [p for p in FUEL_PINS if p[0] <= 2 or p[0] >= 14 or p[1] <= 2 or p[1] >= 14]
        seed = edge_pins[int(rng.integers(0, len(edge_pins)))]
        pts = _grow_cluster_from_seed(seed, n, avail, rng, mode="tight")
        return validate_pins(pts, n)
    if style == "ribbon":
        seed = FUEL_PINS[int(rng.integers(0, len(FUEL_PINS)))]
        pts = _grow_cluster_from_seed(seed, n, avail, rng, mode="ribbon")
        return validate_pins(pts, n)
    if style == "multi_clump":
        n_clumps = 2 if n <= 12 else int(rng.choice([2, 3]))
        # Split n across clumps (each clump >= 2 pins)
        sizes = [n // n_clumps] * n_clumps
        for i in range(n - sum(sizes)):
            sizes[i] += 1
        chosen: Set[Tuple[int, int]] = set()
        centers: List[Tuple[int, int]] = []
        for k in sizes:
            # Pick seed well separated from previous clump centers
            rem = sorted(avail - chosen)
            if centers:
                far = [p for p in rem if min(math.hypot(p[0] - c[0], p[1] - c[1]) for c in centers) >= 5.0]
                seed_pool = far if far else rem
            else:
                seed_pool = rem
            seed = seed_pool[int(rng.integers(0, len(seed_pool)))]
            centers.append(seed)
            clump = _grow_cluster_from_seed(seed, k, avail - chosen, rng, mode="tight")
            chosen.update(clump)
        return validate_pins(list(chosen), n)
    raise ValueError(f"Unknown cluster style: {style}")


def sample_random_pool(
    n: int,
    pool: Sequence[Tuple[int, int]],
    rng: np.random.Generator,
    mixed_pairs: bool = False,
) -> List[Tuple[int, int]]:
    """Sample n pins from pool; if mixed_pairs=True, include ~40% adjacent pairs + 60% random."""
    if not mixed_pairs or n < 6:
        idxs = rng.choice(len(pool), size=n, replace=False)
        return validate_pins([pool[int(i)] for i in idxs], n)

    pool_set = set(pool)
    chosen: Set[Tuple[int, int]] = set()
    n_pairs = max(1, n // 5)
    for _ in range(n_pairs):
        rem = sorted(pool_set - chosen)
        rng.shuffle(rem)
        placed = False
        for p in rem:
            nbrs = [
                (p[0] + dr, p[1] + dc)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                if (p[0] + dr, p[1] + dc) in (pool_set - chosen)
            ]
            if nbrs:
                q = nbrs[int(rng.integers(0, len(nbrs)))]
                chosen.add(p)
                chosen.add(q)
                placed = True
                break
        if not placed:
            break
    rem = sorted(pool_set - chosen)
    need = n - len(chosen)
    if need > 0:
        idxs = rng.choice(len(rem), size=need, replace=False)
        for i in idxs:
            chosen.add(rem[int(i)])
    return validate_pins(list(chosen), n)


# =============================================================================
# Curated A1 (Single-Pin Probes) & A2 (Pair-Distance & GT-Screening Probes)
# =============================================================================
def build_a1_single_probes() -> List[Tuple[str, List[Tuple[int, int]]]]:
    """
    12 single-pin (N=1) layouts sampling every distinct local neighborhood in
    the 17x17 VERA lattice (corner, edge, interior non-GT, diag-GT, 1-ortho-GT,
    2-ortho-GT, center-IT-adjacent). All 12 are strictly D4-inequivalent.
    """
    non_gt_by_depth = sorted(
        NON_GT_PINS,
        key=lambda p: (min(p[0], 16 - p[0], p[1], 16 - p[1]), -math.hypot(p[0] - 8, p[1] - 8)),
        reverse=True,
    )
    # Pick 5 D4-distinct non-GT pins spanning corner, edge, and deepest interior non-GT
    chosen: List[Tuple[str, List[Tuple[int, int]]]] = []
    used_d4: Set[Tuple[Tuple[int, int], ...]] = set()

    def _add(tag: str, p: Tuple[int, int]) -> None:
        c = canonical_d4([p])
        if c in used_d4:
            raise ValueError(f"Duplicate D4 single probe {tag}: {p}")
        used_d4.add(c)
        chosen.append((tag, validate_pins([p], 1)))

    # 3 boundary non-GT probes
    _add("single_corner_non_gt", (0, 0))
    _add("single_edge_near_corner", (0, 1))
    _add("single_edge_mid_non_gt", (0, 8))
    # 2 deepest interior non-GT probes
    interior_non_gt = [p for p in non_gt_by_depth if p[0] >= 1 and p[1] >= 1 and canonical_d4([p]) not in used_d4]
    added_int = 0
    for p in interior_non_gt:
        if canonical_d4([p]) not in used_d4:
            _add(f"single_interior_non_gt_{added_int+1}", p)
            added_int += 1
            if added_int == 2:
                break
    # 3 pure diagonal-GT probes (outer, inner, center-IT)
    _add("single_diag_gt_outer", (1, 4))   # diag to (2,5), ortho=0
    _add("single_diag_gt_inner", (6, 6))   # diag to (5,5), ortho=0
    _add("single_diag_it_center", (7, 7))  # diag to (8,8), ortho=0
    # 4 orthogonal-GT probes (edge-side, single-ortho, double-GT-vicinity, center-IT)
    _add("single_ortho_gt_outer", (1, 5))    # ortho to (2,5), near boundary
    _add("single_ortho_gt_mid", (4, 3))      # ortho to (3,3) + diag to (5,2)
    _add("single_ortho_gt_deep", (6, 5))     # deep interior ortho to (5,5)
    _add("single_ortho_it_center", (7, 8))   # deep interior ortho to IT (8,8)

    # Sanity-check exact GT categories
    for tag, pts in chosen:
        r, c = pts[0]
        if "non_gt" in tag:
            assert _gt_moore_neighbors(r, c) == 0, f"{tag} {(r,c)} is GT-adjacent!"
        elif "diag_" in tag:
            assert _gt_ortho_neighbors(r, c) == 0 and _gt_moore_neighbors(r, c) > 0, f"{tag} {(r,c)} not pure diag-GT!"
        elif "ortho_" in tag:
            assert _gt_ortho_neighbors(r, c) > 0, f"{tag} {(r,c)} not ortho-GT!"

    assert len(chosen) == 12
    return chosen


def build_a2_pair_probes() -> List[Tuple[str, List[Tuple[int, int]]]]:
    """
    24 pair (N=2) layouts:
      - 12 pair_dist_sweep: clean separation sweep from d=1.0 to d=14.14 pitches
      -  6 pair_gt_straddle: water guide/instrument tube sits directly between the two pins
      -  6 pair_gt_matched: matched short-range pairs (d=1, sqrt(2), 2) contrasting
         both-ortho-GT vs both-non-GT environments
    All 24 are strictly D4-inequivalent.
    """
    pairs: List[Tuple[str, List[Tuple[int, int]]]] = [
        # --- 12 distance sweep pairs (d = 1, sqrt(2), 2, sqrt(5), 2sqrt(2), 3, sqrt(10), 4, 5, 6, 8, 10*sqrt(2)) ---
        ("pair_dist_sweep", [(6, 6), (6, 7)]),      # d = 1.000 (touching, deep interior)
        ("pair_dist_sweep", [(6, 6), (7, 7)]),      # d = 1.414 (diagonal touching, deep interior)
        ("pair_dist_sweep", [(6, 6), (6, 8)]),      # d = 2.000 (1 fuel pin between)
        ("pair_dist_sweep", [(6, 6), (7, 8)]),      # d = 2.236 (knight move)
        ("pair_dist_sweep", [(6, 7), (8, 9)]),      # d = 2.828 (diagonal, fuel pin (7,8) at midpoint)
        ("pair_dist_sweep", [(6, 6), (6, 9)]),      # d = 3.000
        ("pair_dist_sweep", [(6, 6), (7, 9)]),      # d = 3.162
        ("pair_dist_sweep", [(6, 6), (6, 10)]),     # d = 4.000
        ("pair_dist_sweep", [(6, 4), (6, 9)]),      # d = 5.000
        ("pair_dist_sweep", [(6, 3), (6, 9)]),      # d = 6.000
        ("pair_dist_sweep", [(4, 4), (4, 12)]),     # d = 8.000
        ("pair_dist_sweep", [(3, 4), (13, 14)]),    # d = 14.142 (far across assembly)
    ]

    # --- 6 GT-straddling pairs (a guide/instrument tube lies directly at midpoint!) ---
    gt_straddle = [
        ("pair_gt_straddle", [(7, 8), (9, 8)]),     # d = 2.000 straddling center IT (8,8)
        ("pair_gt_straddle", [(4, 5), (6, 5)]),     # d = 2.000 straddling interior GT (5,5)
        ("pair_gt_straddle", [(2, 4), (2, 6)]),     # d = 2.000 straddling outer GT (2,5)
        ("pair_gt_straddle", [(7, 7), (9, 9)]),     # d = 2.828 diagonally straddling center IT (8,8)
        ("pair_gt_straddle", [(4, 4), (6, 6)]),     # d = 2.828 diagonally straddling GT (5,5)
        ("pair_gt_straddle", [(2, 2), (4, 4)]),     # d = 2.828 diagonally straddling corner GT (3,3)
    ]

    # --- 6 GT-matched short-range pairs (3 both-ortho-GT vs 3 both-non-GT at d=1, sqrt(2), 2) ---
    gt_matched = [
        ("pair_gt_matched", [(6, 5), (7, 5)]),      # d = 1.000, BOTH ortho-GT ((5,5) & (8,5))
        ("pair_gt_matched", [(4, 5), (5, 4)]),      # d = 1.414, BOTH ortho-GT (touching GT (5,5))
        ("pair_gt_matched", [(3, 4), (5, 4)]),      # d = 2.000, BOTH ortho-GT ((3,3) & (5,5), fuel at (4,4))
        ("pair_gt_matched", [(0, 2), (0, 3)]),      # d = 1.000, BOTH non-GT
        ("pair_gt_matched", [(0, 1), (1, 2)]),      # d = 1.414, BOTH non-GT
        ("pair_gt_matched", [(0, 6), (0, 8)]),      # d = 2.000, BOTH non-GT
    ]

    all_pairs = pairs + gt_straddle + gt_matched
    used_d4: Set[Tuple[Tuple[int, int], ...]] = set()
    cleaned: List[Tuple[str, List[Tuple[int, int]]]] = []
    for fam, pts in all_pairs:
        v = validate_pins(pts, 2)
        c = canonical_d4(v)
        if c in used_d4:
            raise ValueError(f"Duplicate D4 pair in A2: {fam} {v}")
        used_d4.add(c)
        cleaned.append((fam, v))

    # Verify GT-matched assertions
    for fam, pts in gt_matched[:3]:
        for p in pts:
            assert _gt_ortho_neighbors(*p) > 0, f"Expected ortho-GT pin in {pts}, got {p}"
    for fam, pts in gt_matched[3:]:
        for p in pts:
            assert _gt_moore_neighbors(*p) == 0, f"Expected non-GT pin in {pts}, got {p}"

    assert len(cleaned) == 24
    return cleaned


# =============================================================================
# Condition Definitions (Block A & Block B)
# =============================================================================
NOMINAL_CONDITION = {
    "condition_id": "nominal_hfp",
    "description": "Nominal HFP PWR: 4.5 wt% U-235, 8.0 wt% Gd2O3, 0.71 g/cm^3 H2O, 0 ppm B, 900K/600K",
    "enrichment_wt_pct": 4.5,
    "absorber_type": "Gd2O3",
    "absorber_wt_pct": 8.0,
    "absorber_is_fissile": True,
    "boron_ppm": 0.0,
    "water_density_g_cm3": 0.71,
    "t_fuel_K": 900.0,
    "t_mod_clad_K": 600.0,
    "t_absorber_K": 900.0,
}

BLOCK_B_REGIMES = [
    {
        "subblock": "B01_gd2pct",
        "condition_id": "gd2pct",
        "split": "test_cond_B",
        "needs_own_clean": False,
        "clean_ref": "A0_clean_nominal",
        "description": "Low Gd loading: 2.0 wt% Gd2O3 (nominal host lattice)",
        "overrides": {"absorber_wt_pct": 2.0},
    },
    {
        "subblock": "B02_gd4pct",
        "condition_id": "gd4pct",
        "split": "test_cond_B",
        "needs_own_clean": False,
        "clean_ref": "A0_clean_nominal",
        "description": "Moderate Gd loading: 4.0 wt% Gd2O3 (nominal host lattice)",
        "overrides": {"absorber_wt_pct": 4.0},
    },
    {
        "subblock": "B03_gd12pct",
        "condition_id": "gd12pct",
        "split": "test_cond_B",
        "needs_own_clean": False,
        "clean_ref": "A0_clean_nominal",
        "description": "High Gd loading: 12.0 wt% Gd2O3 (nominal host lattice)",
        "overrides": {"absorber_wt_pct": 12.0},
    },
    {
        "subblock": "B04_boron600",
        "condition_id": "boron600",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B04_boron600_clean",
        "description": "Soluble boron 600 ppm in H2O (0.71 g/cm^3, 600 K)",
        "overrides": {"boron_ppm": 600.0},
    },
    {
        "subblock": "B05_boron1200",
        "condition_id": "boron1200",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B05_boron1200_clean",
        "description": "Soluble boron 1200 ppm in H2O (0.71 g/cm^3, 600 K)",
        "overrides": {"boron_ppm": 1200.0},
    },
    {
        "subblock": "B06_rho045",
        "condition_id": "rho045",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B06_rho045_clean",
        "description": "Voided / hard-spectrum moderator: 0.45 g/cm^3 H2O (600 K)",
        "overrides": {"water_density_g_cm3": 0.45},
    },
    {
        "subblock": "B07_rho065",
        "condition_id": "rho065",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B07_rho065_clean",
        "description": "Hot-outlet PWR moderator: 0.65 g/cm^3 H2O (600 K)",
        "overrides": {"water_density_g_cm3": 0.65},
    },
    {
        "subblock": "B08_rho076",
        "condition_id": "rho076",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B08_rho076_clean",
        "description": "Cold-inlet PWR moderator: 0.76 g/cm^3 H2O (600 K)",
        "overrides": {"water_density_g_cm3": 0.76},
    },
    {
        "subblock": "B09_enr3pct",
        "condition_id": "enr3pct",
        "split": "test_cond_B",
        "needs_own_clean": True,
        "clean_ref": "B09_enr3pct_clean",
        "description": "Lower enrichment: 3.0 wt% U-235 (8 wt% Gd2O3)",
        "overrides": {"enrichment_wt_pct": 3.0},
    },
    {
        "subblock": "B10_erbia6pct",
        "condition_id": "erbia6pct",
        "split": "test_absorber_C",
        "needs_own_clean": False,
        "clean_ref": "A0_clean_nominal",
        "description": "Test C absorber: UO2 + 6.0 wt% natural Er2O3 at 900 K (grey resonance absorber)",
        "overrides": {
            "absorber_type": "Er2O3",
            "absorber_wt_pct": 6.0,
            "absorber_is_fissile": True,
            "t_absorber_K": 900.0,
        },
    },
    {
        "subblock": "B11_b4c2pct",
        "condition_id": "b4c2pct",
        "split": "test_absorber_C",
        "needs_own_clean": False,
        "clean_ref": "A0_clean_nominal",
        "description": "Test C absorber: non-fissile Al2O3 + 2.0 wt% natural B4C rod at 600 K (1/v absorber)",
        "overrides": {
            "absorber_type": "Al2O3_B4C",
            "absorber_wt_pct": 2.0,
            "absorber_is_fissile": False,
            "t_absorber_K": 600.0,
        },
    },
]


def make_condition(overrides: dict, condition_id: str, description: str) -> dict:
    c = dict(NOMINAL_CONDITION)
    c.update(overrides)
    c["condition_id"] = condition_id
    c["description"] = description
    return c


# =============================================================================
# Manifest Assembly
# =============================================================================
def generate_manifest(master_seed: int = 20260420) -> dict:
    rng = np.random.default_rng(master_seed)

    # Run history settings:
    #   Clean    : 20,000 particles x (40 inactive + 200 active) = 4,000,000 active histories
    #   Poisoned : 20,000 particles x (30 inactive + 100 active) = 2,000,000 active histories
    CLEAN_CFG = {"particles": 20000, "inactive": 40, "active": 200, "active_histories": 4_000_000}
    POIS_CFG = {"particles": 20000, "inactive": 30, "active": 100, "active_histories": 2_000_000}

    runs: List[dict] = []
    next_transport_seed = 10001

    def alloc_seed() -> int:
        nonlocal next_transport_seed
        s = next_transport_seed
        next_transport_seed += 17
        return s

    def add_unique_layout(
        used_d4: Set[Tuple[Tuple[int, int], ...]],
        generator_fn,
        max_tries: int = 2000,
    ) -> List[Tuple[int, int]]:
        for _ in range(max_tries):
            pts = generator_fn()
            canon = canonical_d4(pts)
            if canon not in used_d4:
                used_d4.add(canon)
                return pts
        raise RuntimeError("Failed to generate D4-unique layout within max_tries")

    # -------------------------------------------------------------------------
    # BLOCK A: Nominal HFP
    # -------------------------------------------------------------------------
    used_a_d4: Set[Tuple[Tuple[int, int], ...]] = set()
    block_a_idx = 0

    # A0: Nominal clean reference (reuses Stage 1 clean.json)
    runs.append({
        "run_id": "A0_clean_nominal",
        "block": "A",
        "block_index": None,
        "subblock": "A0_clean",
        "split": "clean",
        "cv_fold": None,
        "condition": dict(NOMINAL_CONDITION, absorber_type="none", absorber_wt_pct=0.0),
        "clean_ref": "A0_clean_nominal",
        "layout_family": "clean",
        "n_pins": 0,
        "pins": [],
        "layout_summary": compute_layout_summary([]),
        "seed": 42,
        "particles": 20000,
        "inactive": 50,
        "active": 200,
        "active_histories": 4_000_000,
        "reuse_stage1_relpath": "pilot_runs/clean.json",
        "duplicate_of": None,
    })

    def append_a_run(
        run_id: str,
        subblock: str,
        split: str,
        family: str,
        pins: List[Tuple[int, int]],
        duplicate_of: Optional[str] = None,
    ) -> dict:
        nonlocal block_a_idx
        rec = {
            "run_id": run_id,
            "block": "A",
            "block_index": block_a_idx,
            "subblock": subblock,
            "split": split,
            "cv_fold": None,
            "condition": dict(NOMINAL_CONDITION),
            "clean_ref": "A0_clean_nominal",
            "layout_family": family,
            "n_pins": len(pins),
            "pins": [[r, c] for r, c in pins],
            "layout_summary": compute_layout_summary(pins),
            "seed": alloc_seed(),
            **POIS_CFG,
            "reuse_stage1_relpath": None,
            "duplicate_of": duplicate_of,
        }
        runs.append(rec)
        block_a_idx += 1
        return rec

    # A1: 12 single-pin probes (N=1)
    a1_probes = build_a1_single_probes()
    for i, (tag, pts) in enumerate(a1_probes, start=1):
        used_a_d4.add(canonical_d4(pts))
        append_a_run(f"A1_n01_{i:02d}_{tag}", "A1_single", "train_cv", "single_probe", pts)

    # A2: 24 pair probes (N=2)
    a2_pairs = build_a2_pair_probes()
    for i, (fam, pts) in enumerate(a2_pairs, start=1):
        used_a_d4.add(canonical_d4(pts))
        append_a_run(f"A2_n02_{i:02d}_{fam}", "A2_pairs", "train_cv", fam, pts)

    # A3: 164 multi-pin Train/CV runs (N in {4, 6, 8, 12}) -> A1+A2+A3 = 200 Train/CV runs
    # Quotas per N: (symmetric, clustered, random, gt_adjacent, gt_non_adjacent)
    a3_quotas = {
        4:  (6,  8,  10, 4, 4),   # 32
        6:  (6,  10, 12, 4, 4),   # 36
        8:  (8,  12, 14, 5, 5),   # 44
        12: (10, 14, 18, 5, 5),   # 52
    }
    cluster_styles = ["single_tight", "multi_clump", "corner_tight", "ribbon"]

    # Pre-register Stage 1 anchors so random draws never collide with them
    used_a_d4.add(canonical_d4(STAGE1_GD12))
    used_a_d4.add(canonical_d4(STAGE1_GD24_SYM))
    used_a_d4.add(canonical_d4(STAGE1_GD24_CLUSTERED))

    for n_pins, (n_sym, n_clus, n_rand, n_gta, n_gtna) in a3_quotas.items():
        # Symmetric
        for i in range(1, n_sym + 1):
            prefer_d4 = (n_pins % 4 == 0) and (i <= max(1, n_sym - 2))
            pts = add_unique_layout(used_a_d4, lambda p4=prefer_d4, n=n_pins: sample_symmetric(n, rng, prefer_d4=p4))
            append_a_run(f"A3_n{n_pins:02d}_sym_{i:02d}", "A3_multi", "train_cv", "symmetric", pts)

        # Clustered (cycled across all 4 clustering styles)
        for i in range(1, n_clus + 1):
            st = cluster_styles[(i - 1) % len(cluster_styles)]
            pts = add_unique_layout(used_a_d4, lambda s=st, n=n_pins: sample_clustered(n, rng, style=s))
            append_a_run(f"A3_n{n_pins:02d}_clus_{i:02d}", "A3_multi", "train_cv", f"clustered_{st}", pts)

        # Random (for N=12, slot 1 is the exact Stage 1 gd12 diverse benchmark)
        for i in range(1, n_rand + 1):
            if n_pins == 12 and i == 1:
                pts = validate_pins(STAGE1_GD12, 12)
                append_a_run("A3_n12_rand_01_stage1_gd12", "A3_multi", "train_cv", "random_stage1_anchor", pts)
            else:
                mixed = (i % 3 == 0)
                pts = add_unique_layout(
                    used_a_d4,
                    lambda m=mixed, n=n_pins: sample_random_pool(n, FUEL_PINS, rng, mixed_pairs=m),
                )
                fam = "random_mixed" if mixed else "random"
                append_a_run(f"A3_n{n_pins:02d}_rand_{i:02d}", "A3_multi", "train_cv", fam, pts)

        # Strictly GT-ortho-adjacent (100% of pins ortho-adjacent to a guide tube)
        for i in range(1, n_gta + 1):
            pts = add_unique_layout(
                used_a_d4,
                lambda n=n_pins: sample_random_pool(n, ORTHO_GT_PINS, rng, mixed_pairs=(i % 2 == 0)),
            )
            append_a_run(f"A3_n{n_pins:02d}_gtadj_{i:02d}", "A3_multi", "train_cv", "gt_adjacent", pts)

        # Strictly GT-non-adjacent (0% of pins Moore-adjacent to any guide tube)
        for i in range(1, n_gtna + 1):
            pts = add_unique_layout(
                used_a_d4,
                lambda n=n_pins: sample_random_pool(n, NON_GT_PINS, rng, mixed_pairs=(i % 2 == 0)),
            )
            append_a_run(f"A3_n{n_pins:02d}_gtnon_{i:02d}", "A3_multi", "train_cv", "gt_non_adjacent", pts)

    # Assign stratified 5-fold CV indices over the 200 train_cv runs (stratified by (n_pins, broad_family))
    train_cv_runs = [r for r in runs if r["split"] == "train_cv"]
    assert len(train_cv_runs) == 200, f"Expected 200 train_cv runs, got {len(train_cv_runs)}"
    strata = defaultdict(list)
    for r in train_cv_runs:
        broad_fam = r["layout_family"].split("_")[0]
        strata[(r["n_pins"], broad_fam)].append(r)
    fold_cursor = 0
    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        for rec in bucket:
            rec["cv_fold"] = fold_cursor % 5
            fold_cursor += 1

    # A4: 36 Extrapolation Test A runs (N in {16, 20, 24}: 4 sym + 4 rand/mixed + 4 clustered each)
    for n_pins in [16, 20, 24]:
        # 4 symmetric
        for i in range(1, 5):
            if n_pins == 24 and i == 1:
                pts = validate_pins(STAGE1_GD24_SYM, 24)
                append_a_run("A4_n24_sym_01_stage1", "A4_extrap_test", "test_extrap_A", "symmetric_stage1_anchor", pts)
            else:
                pts = add_unique_layout(
                    used_a_d4,
                    lambda n=n_pins, p4=(i <= 3): sample_symmetric(n, rng, prefer_d4=p4),
                )
                append_a_run(f"A4_n{n_pins:02d}_sym_{i:02d}", "A4_extrap_test", "test_extrap_A", "symmetric", pts)

        # 4 random / mixed
        for i in range(1, 5):
            mixed = (i >= 3)
            pts = add_unique_layout(
                used_a_d4,
                lambda n=n_pins, m=mixed: sample_random_pool(n, FUEL_PINS, rng, mixed_pairs=m),
            )
            fam = "random_mixed" if mixed else "random"
            append_a_run(f"A4_n{n_pins:02d}_rand_{i:02d}", "A4_extrap_test", "test_extrap_A", fam, pts)

        # 4 clustered
        for i in range(1, 5):
            if n_pins == 24 and i == 1:
                pts = validate_pins(STAGE1_GD24_CLUSTERED, 24)
                append_a_run(
                    "A4_n24_clus_01_stage1",
                    "A4_extrap_test",
                    "test_extrap_A",
                    "clustered_stage1_anchor",
                    pts,
                )
            else:
                st = cluster_styles[(i - 1) % len(cluster_styles)]
                pts = add_unique_layout(used_a_d4, lambda n=n_pins, s=st: sample_clustered(n, rng, style=s))
                append_a_run(f"A4_n{n_pins:02d}_clus_{i:02d}", "A4_extrap_test", "test_extrap_A", f"clustered_{st}", pts)

    # A5: 8 Duplicate-seed noise floor runs across N in {1, 2, 4, 8, 12, 16, 20, 24}
    dup_targets_by_n = {
        1:  next(r for r in runs if r["run_id"] == "A1_n01_04_single_interior_non_gt_1"),
        2:  next(r for r in runs if r["run_id"] == "A2_n02_01_pair_dist_sweep"),
        4:  next(r for r in runs if r["run_id"] == "A3_n04_clus_01"),
        8:  next(r for r in runs if r["run_id"] == "A3_n08_rand_01"),
        12: next(r for r in runs if r["run_id"] == "A3_n12_rand_01_stage1_gd12"),
        16: next(r for r in runs if r["run_id"] == "A4_n16_clus_01"),
        20: next(r for r in runs if r["run_id"] == "A4_n20_rand_03"),
        24: next(r for r in runs if r["run_id"] == "A4_n24_sym_01_stage1"),
    }
    for n_pins, orig in dup_targets_by_n.items():
        pts = [(int(p[0]), int(p[1])) for p in orig["pins"]]
        append_a_run(
            run_id=f"A5_dup_n{n_pins:02d}_{orig['run_id']}",
            subblock="A5_noise_dups",
            split="noise_dup",
            family=f"dup_{orig['layout_family']}",
            pins=pts,
            duplicate_of=orig["run_id"],
        )

    assert block_a_idx == 244, f"Expected 244 new Block A runs, got {block_a_idx}"

    # -------------------------------------------------------------------------
    # BLOCK B: 11 Physics & OOD Condition / Absorber Regimes
    # -------------------------------------------------------------------------
    # 5 anchored cross-condition patterns shared across ALL 11 Block B regimes
    n1_anchor = [(int(p[0]), int(p[1])) for p in dup_targets_by_n[1]["pins"]]   # deep interior non-GT lone pin
    n2_anchor = [(6, 6), (6, 7)]                                                 # touching pair d=1
    anchored_patterns = [
        ("n01_anchor_lone",       "single_anchor",    n1_anchor),
        ("n02_anchor_touch",      "pair_anchor",      n2_anchor),
        ("n12_anchor_stage1",     "diverse_anchor",   validate_pins(STAGE1_GD12, 12)),
        ("n24_anchor_sym",        "symmetric_anchor", validate_pins(STAGE1_GD24_SYM, 24)),
        ("n24_anchor_clustered",  "clustered_anchor", validate_pins(STAGE1_GD24_CLUSTERED, 24)),
    ]

    block_b_idx = 0
    for reg_idx, reg in enumerate(BLOCK_B_REGIMES):
        sub = reg["subblock"]
        cid = reg["condition_id"]
        split = reg["split"]
        cond = make_condition(reg["overrides"], cid, reg["description"])

        # Own 4M clean run if host lattice differs from nominal
        if reg["needs_own_clean"]:
            clean_cond = dict(cond, absorber_type="none", absorber_wt_pct=0.0)
            runs.append({
                "run_id": reg["clean_ref"],
                "block": "B",
                "block_index": block_b_idx,
                "subblock": sub,
                "split": "clean_cond_B",
                "cv_fold": None,
                "condition": clean_cond,
                "clean_ref": reg["clean_ref"],
                "layout_family": "clean",
                "n_pins": 0,
                "pins": [],
                "layout_summary": compute_layout_summary([]),
                "seed": alloc_seed(),
                **CLEAN_CFG,
                "reuse_stage1_relpath": None,
                "duplicate_of": None,
            })
            block_b_idx += 1

        used_b_d4: Set[Tuple[Tuple[int, int], ...]] = set()
        # 5 anchored patterns
        for suffix, fam, pts in anchored_patterns:
            used_b_d4.add(canonical_d4(pts))
            runs.append({
                "run_id": f"{sub}_{suffix}",
                "block": "B",
                "block_index": block_b_idx,
                "subblock": sub,
                "split": split,
                "cv_fold": None,
                "condition": dict(cond),
                "clean_ref": reg["clean_ref"],
                "layout_family": fam,
                "n_pins": len(pts),
                "pins": [[r, c] for r, c in pts],
                "layout_summary": compute_layout_summary(pts),
                "seed": alloc_seed(),
                **POIS_CFG,
                "reuse_stage1_relpath": None,
                "duplicate_of": None,
            })
            block_b_idx += 1

        # 5 fresh condition-specific patterns: N=8 sym, N=8 clus, N=12 rand, N=12 clus, N=16 rand
        fresh_specs = [
            ("n08_sym",   "symmetric",        lambda: sample_symmetric(8, rng, prefer_d4=True)),
            ("n08_clus",  "clustered_tight",  lambda ri=reg_idx: sample_clustered(8, rng, style=cluster_styles[ri % 4])),
            ("n12_rand",  "random",           lambda: sample_random_pool(12, FUEL_PINS, rng, mixed_pairs=False)),
            ("n12_clus",  "clustered_multi",  lambda ri=reg_idx: sample_clustered(12, rng, style=cluster_styles[(ri + 1) % 4])),
            ("n16_rand",  "random_mixed",     lambda: sample_random_pool(16, FUEL_PINS, rng, mixed_pairs=True)),
        ]
        for suffix, fam, gen_fn in fresh_specs:
            pts = add_unique_layout(used_b_d4, gen_fn)
            runs.append({
                "run_id": f"{sub}_{suffix}",
                "block": "B",
                "block_index": block_b_idx,
                "subblock": sub,
                "split": split,
                "cv_fold": None,
                "condition": dict(cond),
                "clean_ref": reg["clean_ref"],
                "layout_family": fam,
                "n_pins": len(pts),
                "pins": [[r, c] for r, c in pts],
                "layout_summary": compute_layout_summary(pts),
                "seed": alloc_seed(),
                **POIS_CFG,
                "reuse_stage1_relpath": None,
                "duplicate_of": None,
            })
            block_b_idx += 1

    assert block_b_idx == 116, f"Expected 116 new Block B runs, got {block_b_idx}"

    # Assign sequential global index over NEW OpenMC runs (excluding A0_clean_nominal reused from Stage 1)
    new_runs = [r for r in runs if r["reuse_stage1_relpath"] is None]
    for gidx, r in enumerate(new_runs):
        r["global_new_index"] = gidx
    for r in runs:
        if r["reuse_stage1_relpath"] is not None:
            r["global_new_index"] = None

    # Integrity checks
    run_ids = [r["run_id"] for r in runs]
    assert len(run_ids) == len(set(run_ids)), "Duplicate run_id detected!"
    seeds = [r["seed"] for r in new_runs]
    assert len(seeds) == len(set(seeds)), "Duplicate OpenMC seed detected among new runs!"

    # Deterministic content hash (independent of generation timestamp)
    canon_bytes = json.dumps(runs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canon_bytes).hexdigest()

    # Summary statistics
    total_new_clean = sum(1 for r in new_runs if r["n_pins"] == 0)
    total_new_pois = sum(1 for r in new_runs if r["n_pins"] > 0)
    total_new_active_hist = sum(int(r["active_histories"]) for r in new_runs)

    # Chunk plan (~2h each, 6 chunks covering all 360 new runs cleanly along block/condition boundaries)
    chunks = [
        {"chunk": 1, "block": "A", "start": 0,   "end": 60,  "n_runs": 60,  "desc": "Block A: A1(12) + A2(24) + A3 N=4(24)"},
        {"chunk": 2, "block": "A", "start": 60,  "end": 120, "n_runs": 60,  "desc": "Block A: A3 N=4(8) + N=6(36) + N=8(16)"},
        {"chunk": 3, "block": "A", "start": 120, "end": 180, "n_runs": 60,  "desc": "Block A: A3 N=8(28) + N=12(32)"},
        {"chunk": 4, "block": "A", "start": 180, "end": 244, "n_runs": 64,  "desc": "Block A: A3 N=12(20) + A4 Extrap(36) + A5 Dups(8)"},
        {"chunk": 5, "block": "B", "start": 0,   "end": 52,  "n_runs": 52,  "desc": "Block B: B01-B03 (Gd 2/4/12%) + B04-B05 (Boron 600/1200 ppm)"},
        {"chunk": 6, "block": "B", "start": 52,  "end": 116, "n_runs": 64,  "desc": "Block B: B06-B08 (H2O rho) + B09 (3% U) + B10 (Er2O3) + B11 (B4C)"},
    ]
    assert sum(c["n_runs"] for c in chunks) == len(new_runs)

    return {
        "schema_version": "stage2_v1",
        "master_seed": master_seed,
        "manifest_sha256": manifest_sha256,
        "xs_library": "ENDF/B-VIII.0",
        "temperatures_K": {"fuel_fissile": 900.0, "moderator_clad_nonfissile": 600.0},
        "thermal_cutoff_eV": 0.625,
        "counts": {
            "total_entries": len(runs),
            "reused_stage1_entries": len(runs) - len(new_runs),
            "new_openmc_runs": len(new_runs),
            "new_clean_runs": total_new_clean,
            "new_poisoned_runs": total_new_pois,
            "new_active_histories": total_new_active_hist,
            "block_A_new_runs": block_a_idx,
            "block_B_new_runs": block_b_idx,
        },
        "recommended_chunks": chunks,
        "runs": runs,
    }


def print_breakdown(manifest: dict, active_rate_hps: float = 18000.0) -> None:
    runs = manifest["runs"]
    # Measured Colab Pro 8-core wall-clock estimates (including inactive batches + I/O):
    #   Clean 4M (40 inactive): ~265 s; Poisoned 2M (30 inactive): ~130 s
    CLEAN_WALL_S = 265.0
    POIS_WALL_S = 130.0

    print("=" * 102)
    print(f"STAGE 2 DATASET MANIFEST BREAKDOWN (seed={manifest['master_seed']}, sha256={manifest['manifest_sha256'][:12]})")
    print("=" * 102)
    print(f"{'Block / Subblock':<24} {'Split':<16} {'Runs':>5} {'New':>5} {'Active Hist':>13} {'Act@18k(h)':>11} {'WallEst(h)':>11}")
    print("-" * 102)

    order = []
    seen = set()
    for r in runs:
        k = (r["block"], r["subblock"])
        if k not in seen:
            seen.add(k)
            order.append(k)

    for blk in ["A", "B"]:
        blk_runs = [r for r in runs if r["block"] == blk]
        for b, sub in [k for k in order if k[0] == blk]:
            sub_runs = [r for r in blk_runs if r["subblock"] == sub]
            new_sub = [r for r in sub_runs if r["reuse_stage1_relpath"] is None]
            act_h = sum(r["active_histories"] for r in new_sub)
            act_hr = act_h / active_rate_hps / 3600.0
            wall_hr = sum(CLEAN_WALL_S if r["n_pins"] == 0 else POIS_WALL_S for r in new_sub) / 3600.0
            splits = sorted({r["split"] for r in sub_runs})
            sp_label = "+".join(s.replace("clean_cond_B", "clean") for s in splits)
            print(
                f"  {sub:<22} {sp_label:<16} {len(sub_runs):5d} {len(new_sub):5d} "
                f"{act_h:13,d} {act_hr:10.2f}h {wall_hr:10.2f}h"
            )
        new_blk = [r for r in blk_runs if r["reuse_stage1_relpath"] is None]
        act_h = sum(r["active_histories"] for r in new_blk)
        act_hr = act_h / active_rate_hps / 3600.0
        wall_hr = sum(CLEAN_WALL_S if r["n_pins"] == 0 else POIS_WALL_S for r in new_blk) / 3600.0
        print("-" * 102)
        print(
            f"SUBTOTAL BLOCK {blk:<9} {'':<16} {len(blk_runs):5d} {len(new_blk):5d} "
            f"{act_h:13,d} {act_hr:10.2f}h {wall_hr:10.2f}h"
        )
        print("-" * 102)

    all_new = [r for r in runs if r["reuse_stage1_relpath"] is None]
    tot_act = sum(r["active_histories"] for r in all_new)
    tot_act_hr = tot_act / active_rate_hps / 3600.0
    tot_wall_hr = sum(CLEAN_WALL_S if r["n_pins"] == 0 else POIS_WALL_S for r in all_new) / 3600.0
    print(
        f"GRAND TOTAL              {'':<16} {len(runs):5d} {len(all_new):5d} "
        f"{tot_act:13,d} {tot_act_hr:10.2f}h {tot_wall_hr:10.2f}h"
    )
    print("=" * 102)

    # Pin-count breakdown for Block A
    a_counts = Counter(r["n_pins"] for r in runs if r["block"] == "A")
    print("Block A pin-count distribution (all entries):", dict(sorted(a_counts.items())))
    cv_counts = Counter(r["cv_fold"] for r in runs if r["split"] == "train_cv")
    print("Block A Train/CV 5-fold sizes:", dict(sorted(cv_counts.items())))
    print("Recommended 6 manual Colab chunks:")
    for ch in manifest["recommended_chunks"]:
        ch_runs = [
            r for r in all_new
            if r["block"] == ch["block"] and ch["start"] <= r["block_index"] < ch["end"]
        ]
        ch_wall = sum(CLEAN_WALL_S if r["n_pins"] == 0 else POIS_WALL_S for r in ch_runs) / 3600.0
        print(
            f"  Chunk {ch['chunk']}: --block {ch['block']} --start {ch['start']:3d} --end {ch['end']:3d} "
            f"({ch['n_runs']:2d} runs, ~{ch_wall:.2f}h wall) | {ch['desc']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Stage 2 dataset manifest.")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join("results", "dataset_manifest.json"),
        help="Output manifest JSON path (default: results/dataset_manifest.json).",
    )
    parser.add_argument("--seed", type=int, default=20260420, help="Master RNG seed.")
    args = parser.parse_args()

    manifest = generate_manifest(master_seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, args.out)

    print_breakdown(manifest)
    print(f"Wrote manifest -> {args.out} ({os.path.getsize(args.out):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
