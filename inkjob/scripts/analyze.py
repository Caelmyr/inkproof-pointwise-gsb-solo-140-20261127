#!/usr/bin/env python3
"""Analyse the InkProof demo originals as the same-grid one-bit black-film batch
and search for an exact 3-slot union factorization of the signed reference set.

Conventions (matching backend.film.draw_film, positive polarity):
  * film PNG mode '1'; black pixel (0 / False) = ink = slot black area.
  * machine output black set = union of the black sets of open slots.
"""
import sys
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))
from backend.raster import load_rgba, plate_from_raster  # noqa: E402
from backend.film import Film, draw_film  # noqa: E402

OUT = ROOT / "inkjob"
REF_DIR = OUT / "ref"
REF_DIR.mkdir(parents=True, exist_ok=True)

FILM = Film(dpi=300, polarity="positive", cutoff=0.5, frame=0,
             frame_style="marks", orientation="right", ink_from="dark")

ORIGINALS = {
    "window": "window.png",
    "window-revision": "window-revision.png",
    "plate-blue": "plate-blue.png",
    "plate-coral": "plate-coral.png",
    "density": "density.png",
    "paper": "paper.png",
}


def black_mask_from_original(filename: str):
    rgba = load_rgba(str(ROOT / "demo" / filename))
    coverage = plate_from_raster(rgba, FILM.ink_from)
    result, marked = draw_film(coverage, FILM)
    assert result.mode == "1" and result.size == (740, 560), result.size
    black = ~np.asarray(result, dtype=bool)  # True == black ink
    assert marked is False
    return black, result, coverage


masks = {}
films = {}
for key, fname in ORIGINALS.items():
    black, img, cov = black_mask_from_original(fname)
    masks[key] = black
    films[key] = img
    png_path = REF_DIR / f"{key}.onebit.png"
    img.save(png_path, format="PNG", optimize=True)
    print(f"{key:16s} {fname:22s} black={int(black.sum()):7d} "
          f"({black.mean()*100:6.2f}%)  cov>=.5={int((cov >= 0.5).sum())}  -> {png_path.name}")

H, W = masks["window"].shape
N = H * W
print("canvas", W, H, "pixels", N)

print("\nPairwise XOR (pixels):")
keys = list(masks)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        x = int(np.logical_xor(masks[a], masks[b]).sum())
        print(f"  {a:16s} vs {b:16s} xor={x:7d}")


def joint_pattern_count(names):
    """Number of distinct pixel-wise membership vectors across the named masks."""
    stack = np.stack([masks[n].reshape(-1) for n in names], axis=1)  # N,K bool
    codes = np.zeros(N, dtype=np.int64)
    for k in range(len(names)):
        codes |= stack[:, k].astype(np.int64) << k
    uniq, counts = np.unique(codes, return_counts=True)
    return uniq, counts


def search_assignment(names, *, verbose=True):
    """Search per-key slot subsets S_k (3-bit masks, 1..7) such that every
    observed joint target pattern is realizable by some 3-bit slot code c with
    b_k == (c & S_k) != 0 for every key k."""
    K = len(names)
    uniq, counts = joint_pattern_count(names)
    if verbose:
        print(f"\n=== factor search for {names}: {len(uniq)} joint patterns "
              f"(max realizable by 3 slots = 8)")
    solutions = []
    for S in product(range(1, 8), repeat=K):
        code_of_pattern = {}
        ok = True
        for p in uniq:
            options = []
            for c in range(8):
                good = True
                for k in range(K):
                    tk = (int(p) >> k) & 1
                    hit = 1 if (c & S[k]) else 0
                    if tk != hit:
                        good = False
                        break
                if good:
                    options.append(c)
            if not options:
                ok = False
                break
            # prefer codes with fewer active slots, then smaller code
            code_of_pattern[int(p)] = min(options, key=lambda c: (bin(c).count("1"), c))
        if ok:
            solutions.append((S, code_of_pattern))
            if verbose and len(solutions) <= 3:
                print("  feasible S (slot subsets per key):",
                      {n: f"{S[k]:03b}" for k, n in enumerate(names)})
    if verbose:
        print(f"  total feasible assignments: {len(solutions)}")
    return solutions, uniq, counts


def build_slots(names, S, code_of_pattern):
    """Construct the three fixed slot black masks from a feasible assignment."""
    K = len(names)
    stack = np.stack([masks[n].reshape(-1) for n in names], axis=1)
    codes = np.zeros(N, dtype=np.int64)
    for k in range(K):
        codes |= stack[:, k].astype(np.int64) << k
    slot_masks = [np.zeros(N, dtype=bool) for _ in range(3)]
    for p, c in code_of_pattern.items():
        sel = codes == p
        for j in range(3):
            if (c >> j) & 1:
                slot_masks[j] |= sel
    return [m.reshape(H, W) for m in slot_masks]


def verify(names, S, slots):
    """Simulate explicit commands S and compare unions pointwise."""
    ok = True
    diffs = {}
    for k, n in enumerate(names):
        union = np.zeros((H, W), dtype=bool)
        for j in range(3):
            if (S[k] >> j) & 1:
                union |= slots[j]
        if not np.array_equal(union, masks[n]):
            ok = False
            extra = int((union & ~masks[n]).sum())
            missing = int((masks[n] & ~union).sum())
            diffs[n] = {"extra": extra, "missing": missing}
    return ok, diffs


# Candidate signed reference sets.
GLYPH = ["glyph-01-window", "glyph-02-revision"]  # placeholder names mapped below
# Real role mapping:
ROLE = {
    "glyph_01": "window",            # 字样复校 第一签：INK PROOF / 01 原稿
    "glyph_02": "window-revision",   # 字样复校 第二签：INK PROOF / 02 修订
    "edge_01": "plate-blue",         # 套版边线复核 第一签：左版/群青底片
    "edge_02": "plate-coral",        # 套版边线复核 第二签：右版/珊瑚底片
}
for new, old in ROLE.items():
    masks[new] = masks[old]

# Master candidates
masks["master_union4"] = masks["glyph_01"] | masks["glyph_02"] | masks["edge_01"] | masks["edge_02"]
masks["master_solid"] = np.ones((H, W), dtype=bool)

report = {"canvas": [W, H], "black_counts": {k: int(v.sum()) for k, v in masks.items()}}

# 1) each complete job pair + master variants (trivial direct-copy feasibility)
for master_name in ("master_union4", "master_solid"):
    for pair_name, pair in (("glyph", ["glyph_01", "glyph_02"]),
                            ("edge", ["edge_01", "edge_02"])):
        names = [master_name] + pair
        sols, _, _ = search_assignment(names)
        if sols:
            S, cop = sols[0]
            slots = build_slots(names, S, cop)
            ok, diffs = verify(names, S, slots)
            print(f"  -> build+verify ok={ok} diffs={diffs} "
                  f"slot blacks={[int(s.sum()) for s in slots]}")

# 2) all five required keys with union master
for master_name in ("master_union4", "master_solid"):
    names = [master_name, "glyph_01", "glyph_02", "edge_01", "edge_02"]
    sols, uniq, counts = search_assignment(names)
    if sols:
        S, cop = sols[0]
        slots = build_slots(names, S, cop)
        ok, diffs = verify(names, S, slots)
        print(f"  ALL5 ({master_name}) build+verify ok={ok} diffs={diffs} "
              f"slot blacks={[int(s.sum()) for s in slots]}")
        report[f"all5_{master_name}"] = {
            "feasible": True,
            "assignments": len(sols),
            "S": {n: [int((S[k] >> j) & 1) for j in range(3)] for k, n in enumerate(names)},
            "slot_black": [int(s.sum()) for s in slots],
        }
    else:
        report[f"all5_{master_name}"] = {"feasible": False, "joint_patterns": int(len(uniq))}

# 3) best subset search over the five required keys (max keys, then max complete pairs)
required = ["master_union4", "glyph_01", "glyph_02", "edge_01", "edge_02"]
best = []
for r in range(3, 6):
    for combo in product(required, repeat=r):
        if len(set(combo)) != r:
            continue
        names = list(combo)
        sols, _, _ = search_assignment(names, verbose=False)
        if sols:
            # score: complete downstream pairs first, then key count
            has_g = {"glyph_01", "glyph_02"} <= set(names)
            has_e = {"edge_01", "edge_02"} <= set(names)
            complete = int(has_g) + int(has_e)
            best.append((complete, r, names, len(sols)))
best.sort(key=lambda x: (-x[0], -x[1]))
print("\nBest feasible subsets (complete_pairs, n_keys, names, n_assignments):")
for row in best[:12]:
    print(" ", row)
report["best_subsets"] = [{"complete_pairs": c, "keys": n, "names": names, "assignments": a}
                          for c, n, names, a in best[:20]]

(OUT / "analysis-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nwrote", OUT / "analysis-report.json")
