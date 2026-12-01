#!/usr/bin/env python3
"""Fast vectorized 3-slot union factorization search."""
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

masks = {}
for name, fname in [("glyph_01", "window.png"), ("glyph_02", "window-revision.png"),
                    ("edge_01", "plate-blue.png"), ("edge_02", "plate-coral.png"),
                    ("density", "density.png")]:
    rgba = load_rgba(str(ROOT / "demo" / fname))
    cov = plate_from_raster(rgba, "dark")
    img, _ = draw_film(cov, FILM)
    masks[name] = ~np.asarray(img, dtype=bool)
masks["master"] = masks["glyph_01"] | masks["glyph_02"] | masks["edge_01"] | masks["edge_02"]
H, W = masks["master"].shape
N = H * W
ALL = ["master", "glyph_01", "glyph_02", "edge_01", "edge_02", "density"]

# Precompute per-key flat bit planes.
flat = {n: masks[n].reshape(-1) for n in ALL}


def uniq_patterns(names):
    codes = np.zeros(N, dtype=np.int64)
    for k, n in enumerate(names):
        codes |= flat[n].astype(np.int64) << k
    return np.unique(codes)


CODE_BITS = np.arange(8, dtype=np.int64)[:, None]  # (8,1)


def find_solution(names, max_assignments=None):
    K = len(names)
    uniq = uniq_patterns(names)
    shifts = np.arange(K, dtype=np.int64)[None, :]
    for idx, S in enumerate(product(range(1, 8), repeat=K)):
        if max_assignments and idx >= max_assignments:
            return None
        Sarr = np.array(S, dtype=np.int64)[None, :]          # (1,K)
        hit = (CODE_BITS & Sarr) > 0                          # (8,K)
        out = (hit.astype(np.int64) << shifts).sum(axis=1)    # (8,) pattern ints
        if np.isin(uniq, out).all():
            # build code map: choose minimal code per pattern
            code_map = {}
            for p in uniq:
                matches = np.flatnonzero(out == int(p))
                c = int(min(matches, key=lambda c: (bin(c).count("1"), c)))
                code_map[int(p)] = c
            return S, code_map, len(uniq)
    return None


def score(names):
    s = set(names)
    cg = {"glyph_01", "glyph_02"} <= s
    ce = {"edge_01", "edge_02"} <= s
    return (int("master" in s), int(cg) + int(ce),
            len(s & {"glyph_01", "glyph_02", "edge_01", "edge_02"}),
            int("density" in s), len(names))


feasible_rows = []
for r in range(1, len(ALL) + 1):
    for combo in combinations(ALL, r):
        sol = find_solution(combo)
        if sol is not None:
            S, cm, npatt = sol
            feasible_rows.append({"names": list(combo), "score": score(combo),
                                  "S": list(S), "patterns": int(npatt)})

feasible_rows.sort(key=lambda x: x["score"], reverse=True)
print("Feasible subset count:", len(feasible_rows))
print("\nTop 30:")
for row in feasible_rows[:30]:
    print(row["score"], "patt=%2d" % row["patterns"], row["names"],
          "S=", [f"{s:03b}" for s in row["S"]])

print("\nDecision-relevant families:")
focus = [
    ["master", "glyph_01", "glyph_02", "edge_01"],
    ["master", "glyph_01", "glyph_02", "edge_02"],
    ["master", "edge_01", "edge_02", "glyph_01"],
    ["master", "edge_01", "edge_02", "glyph_02"],
    ["master", "glyph_01", "glyph_02", "density"],
    ["master", "edge_01", "edge_02", "density"],
    ["master", "glyph_01", "glyph_02", "edge_01", "density"],
    ["master", "glyph_01", "glyph_02", "edge_02", "density"],
    ["master", "edge_01", "edge_02", "glyph_01", "density"],
    ["master", "edge_01", "edge_02", "glyph_02", "density"],
    ["master", "glyph_01", "glyph_02", "edge_01", "edge_02"],
]
by_names = {tuple(r["names"]): r for r in feasible_rows}
for fam in focus:
    r = by_names.get(tuple(fam))
    print(("FEASIBLE " if r else "INFEASIBLE"), fam,
          ("S=" + str([f"{s:03b}" for s in r["S"]]) + f" patt={r['patterns']}") if r else "")

Path("/workspace/inkjob/search3-optimum.json").write_text(
    json.dumps(feasible_rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nwrote search3-optimum.json")
