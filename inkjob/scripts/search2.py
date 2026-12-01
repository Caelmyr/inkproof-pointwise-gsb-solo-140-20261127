#!/usr/bin/env python3
"""Exhaustive optimum search for the 3-slot union job.

Candidate signed references are the same-grid 740x560 one-bit films produced
from the InkProof demo originals via backend.film.draw_film (positive, 0.5).
We search every subset of candidate keys and every per-key slot subset S_k in
{1..7}; feasibility = every observed pixel membership pattern is realizable by
one of the 8 three-bit slot codes.
"""
import sys
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))
from backend.raster import load_rgba, plate_from_raster  # noqa: E402
from backend.film import Film, draw_film  # noqa: E402

FILM = Film(dpi=300, polarity="positive", cutoff=0.5, frame=0,
            frame_style="marks", orientation="right", ink_from="dark")
CANDS = {
    "master": ("window.png", None),          # replaced below by union master
    "glyph_01": ("window.png", "glyph"),
    "glyph_02": ("window-revision.png", "glyph"),
    "edge_01": ("plate-blue.png", "edge"),
    "edge_02": ("plate-coral.png", "edge"),
    "density": ("density.png", "extra"),
}

masks = {}
for name, (fname, _role) in CANDS.items():
    if name == "master":
        continue
    rgba = load_rgba(str(ROOT / "demo" / fname))
    cov = plate_from_raster(rgba, "dark")
    img, _ = draw_film(cov, FILM)
    masks[name] = ~np.asarray(img, dtype=bool)

masks["master"] = masks["glyph_01"] | masks["glyph_02"] | masks["edge_01"] | masks["edge_02"]
H, W = masks["master"].shape
N = H * W
ALL = ["master", "glyph_01", "glyph_02", "edge_01", "edge_02", "density"]


def pattern_codes(names):
    stack = np.stack([masks[n].reshape(-1) for n in names], axis=1)
    codes = np.zeros(N, dtype=np.int64)
    for k in range(len(names)):
        codes |= stack[:, k].astype(np.int64) << k
    return np.unique(codes)


def feasible(names, S):
    """S: tuple of slot-subset masks (1..7) per key. Return code map or None."""
    uniq = pattern_codes(names)
    code_map = {}
    K = len(names)
    for p in uniq:
        choice = None
        for c in range(8):
            good = True
            for k in range(K):
                tk = (int(p) >> k) & 1
                hit = 1 if (c & S[k]) else 0
                if tk != hit:
                    good = False
                    break
            if good:
                # prefer fewer slots, then lowest code
                if choice is None or (bin(c).count("1"), c) < (bin(choice).count("1"), choice):
                    choice = c
        if choice is None:
            return None
        code_map[int(p)] = choice
    return code_map


def find_solution(names):
    K = len(names)
    for S in product(range(1, 8), repeat=K):
        cm = feasible(names, S)
        if cm is not None:
            return S, cm
    return None


def score(names):
    s = set(names)
    complete_glyph = {"glyph_01", "glyph_02"} <= s
    complete_edge = {"edge_01", "edge_02"} <= s
    complete_jobs = int(complete_glyph) + int(complete_edge)
    has_master = "master" in s
    designated_proofs = len(s & {"glyph_01", "glyph_02", "edge_01", "edge_02"})
    extra = len(s & {"density"})
    # primary: master must be present for a sendable order; then complete jobs;
    # then designated proofs delivered; then extra samples.
    return (int(has_master), complete_jobs, designated_proofs, extra, len(names))


results = []
for r in range(1, len(ALL) + 1):
    for combo in combinations(ALL, r):
        sol = find_solution(combo)
        if sol is not None:
            S, cm = sol
            results.append({
                "names": list(combo), "score": score(combo),
                "S": [int(x) for x in S],
                "commands": [[1 if (S[k] >> j) & 1 else 0 for j in range(3)]
                             for k in range(r)],
            })

results.sort(key=lambda x: x["score"], reverse=True)
print("Top 25 feasible subsets by score (master, complete_jobs, designated_proofs, extra, n):")
for row in results[:25]:
    print(row["score"], row["names"], "S=", [f"{s:03b}" for s in row["S"]],
          "cmd=", row["commands"])

# Specifically: for each choice of preserved complete job, best 4/5-key extension
print("\nBest solution containing master + glyph pair:")
for row in results:
    s = set(row["names"])
    if {"master", "glyph_01", "glyph_02"} <= s:
        print(" ", row["score"], row["names"], row["commands"])
        break
print("Best solution containing master + edge pair:")
for row in results:
    s = set(row["names"])
    if {"master", "edge_01", "edge_02"} <= s:
        print(" ", row["score"], row["names"], row["commands"])
        break

Path("/workspace/inkjob/search-optimum.json").write_text(
    json.dumps(results[:40], ensure_ascii=False, indent=2), encoding="utf-8")
print("\ntotal feasible subsets:", len(results), "-> search-optimum.json")
