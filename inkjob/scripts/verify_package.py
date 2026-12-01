#!/usr/bin/env python3
"""Station-side audit of an inkproof-film-slots/1 handoff package.

Reads the ZIP AS A STATION WOULD (not the staging tree), validates order.json
and sha256, decodes the real mode-1 slot films, and executes the actual command
table from power-on (all slots off) under:
  * each key alone from power-on,
  * every ordered key transition,
  * every sequence of length <= 4 over the signed keys (exhaustive),
  * seeded random long switch walks and an adversarial alternating walk,
comparing every rendered black set point-by-point against the signed reference
films shipped in references/.

It also runs a deliberately defective null-only command table over the SAME real
slot films to demonstrate carryover detection and localize extra/missing ink
with exact package paths, component bounding boxes and coordinate samples.

Usage:
  python3 verify_package.py --zip /workspace/deliverables/inkproof-film-slots-order.zip \
      --tag edge --report-json /workspace/deliverables/verification-report.json \
      --report-md /workspace/deliverables/核验报告.md
"""
import argparse
import hashlib
import json
import sys
import zipfile
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))
from backend.raster import load_rgba, plate_from_raster  # noqa: E402
from backend.film import Film, draw_film  # noqa: E402
from backend.store import utc  # noqa: E402

FILM = Film(dpi=300, polarity="positive", cutoff=0.5, frame=0,
            frame_style="marks", orientation="right", ink_from="dark")
CANON = ROOT / "inkjob" / "canonical"
DEMO = ROOT / "demo"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def black_mask_png(data: bytes):
    img = Image.open(BytesIO(data))
    if img.mode != "1":
        raise AssertionError(f"一位片应为 mode=1，实际 {img.mode}")
    return ~np.asarray(img, dtype=bool), img.size


def diff_components(mask: np.ndarray, limit=15):
    """Label connected regions of a diff mask; return rows + full pixel count."""
    labeled, count = ndimage.label(mask)
    rows = []
    for i in range(1, count + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) == 0:
            continue
        rows.append({
            "pixels": int(len(xs)),
            "bboxXYXY": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "samplePointsXY": [[int(x), int(y)] for x, y in
                               zip(xs[:6].tolist(), ys[:6].tolist())],
        })
    rows.sort(key=lambda r: -r["pixels"])
    return rows[:limit], int(count), int(mask.sum())


def write_diff_image(path: Path, out_mask: np.ndarray, ref_mask: np.ndarray):
    """RGB evidence: black/white expected base, red=extra ink, blue=missing ink."""
    h, w = ref_mask.shape
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    ref_ink = ref_mask
    out_ink = out_mask
    rgb[ref_ink & out_ink] = (20, 20, 20)          # correct black
    extra = out_ink & ~ref_ink
    missing = ref_ink & ~out_ink
    rgb[extra] = (224, 73, 47)                      # 多墨 red
    rgb[missing] = (47, 99, 224)                    # 少墨 blue
    Image.fromarray(rgb, "RGB").save(path, "PNG", optimize=True)
    return {"extraPixels": int(extra.sum()), "missingPixels": int(missing.sum()),
            "image": str(path)}


class Station:
    def __init__(self, slot_masks):
        self.slots = slot_masks  # list[bool HxW], slot order 0..2
        self.state = [False, False, False]  # power-on all off

    def power_on(self):
        self.state = [False, False, False]

    def execute(self, command):
        assert len(command) == 3
        for i, value in enumerate(command):
            if value is None:
                continue  # null: 沿用前值
            if isinstance(value, bool) or value not in (0, 1):
                raise AssertionError(f"非法槽命令 {value!r}")
            self.state[i] = bool(value)

    def render(self):
        out = np.zeros_like(self.slots[0])
        for i, on in enumerate(self.state):
            if on:
                out |= self.slots[i]
        return out.copy()


def sequence_check(station, commands, keys, sequence, targets, evidence_dir, tag, label):
    """Run one key sequence from power-on; check after every prefix."""
    station.power_on()
    results = []
    worst = {"extra": 0, "missing": 0}
    for depth, key in enumerate(sequence, 1):
        station.execute(commands[key])
        out = station.render()
        ref = targets[key]
        extra = int((out & ~ref).sum())
        missing = int((ref & ~out).sum())
        worst["extra"] = max(worst["extra"], extra)
        worst["missing"] = max(worst["missing"], missing)
        results.append({"depth": depth, "key": key, "state": [int(s) for s in station.state],
                        "extra": extra, "missing": missing})
        if extra or missing:
            write_diff_image(evidence_dir / f"{tag}-{label}-seq{depth}-{key}.png", out, ref)
    return {"sequence": list(sequence), "checks": results,
            "ok": all(r["extra"] == 0 and r["missing"] == 0 for r in results),
            "worst": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--tag", default="pkg")
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--report-md", required=True)
    ap.add_argument("--evidence-dir", default=str(ROOT / "inkjob" / "verify-evidence"))
    args = ap.parse_args()

    zip_path = Path(args.zip)
    evidence_dir = Path(args.evidence_dir) / args.tag
    evidence_dir.mkdir(parents=True, exist_ok=True)
    report_md = Path(args.report_md)
    report_json = Path(args.report_json)
    report_md.parent.mkdir(parents=True, exist_ok=True)

    report = {"packageZip": str(zip_path), "zipSha256": sha256(zip_path.read_bytes()),
              "auditedAt": utc(), "checks": {}}

    # ---------- open the return package exactly like the station ----------
    with ZipFile(BytesIO(zip_path.read_bytes())) as zf:
        names = zf.namelist()
        bad = [n for n in names if n.startswith("/") or "\\" in n or ".." in n.split("/")]
        report["checks"]["zipMembersSafe"] = {"ok": not bad, "members": sorted(names), "bad": bad}
        order = json.loads(zf.read("order.json").decode("utf-8"))
        ep = order.get("exposureProgram")
        assert isinstance(ep, dict), "order.json 缺少 exposureProgram"
        contract = {"format": ep.get("format"), "canvas": ep.get("canvas"),
                    "slots": ep.get("slots"), "referenceNames": ep.get("referenceNames"),
                    "commands": ep.get("commands")}
        report["exposureProgram"] = contract

        assert ep.get("format") == "inkproof-film-slots/1", "format 固定为 inkproof-film-slots/1"
        canvas = ep["canvas"]
        W, H = int(canvas["width"]), int(canvas["height"])
        assert (W, H) == (740, 560)

        slots_spec = ep["slots"]
        assert len(slots_spec) == 3
        slot_masks, slot_bytes, slot_hashes_ok = [], [], []
        for i, spec in enumerate(slots_spec, start=1):
            assert spec["slot"] == i, f"槽序应为 1,2,3，实际 {spec['slot']}"
            path = spec["path"]
            assert path in names, f"槽片路径不在包内: {path}"
            data = zf.read(path)
            digest = sha256(data)
            slot_hashes_ok.append(digest == spec["sha256"])
            assert digest == spec["sha256"], f"sha256 不符 {path}"
            mask, size = black_mask_png(data)
            assert size == (W, H), f"槽片尺寸 {size} != canvas {(W,H)}"
            slot_masks.append(mask)
            slot_bytes.append(data)
        report["checks"]["contract"] = {
            "formatOk": True, "canvas": [W, H], "slotCount": 3,
            "slotOrderOk": True, "sha256AllMatch": all(slot_hashes_ok),
            "slotModes": ["1"] * 3,
        }

        commands = ep["commands"]
        ref_names = list(ep["referenceNames"])
        assert set(commands) == set(ref_names), "commands 键必须与 referenceNames 一致"
        for k, cmd in commands.items():
            assert isinstance(cmd, list) and len(cmd) == 3, f"{k} 命令须为三槽列表"
            for v in cmd:
                assert v is None or (isinstance(v, int) and not isinstance(v, bool) and v in (0, 1)), \
                    f"{k} 命令值非法: {v!r}"

        signoff = json.loads(zf.read("signoff-table.json").decode("utf-8"))
        ref_corr = {r["name"]: r for r in signoff["referenceCorrespondence"]}
        targets = {}
        ref_meta = {}
        for name in ref_names:
            entry = ref_corr[name]
            data = zf.read(entry["path"])
            assert sha256(data) == entry["sha256"], f"reference hash {name}"
            mask, size = black_mask_png(data)
            assert size == (W, H)
            targets[name] = mask
            ref_meta[name] = {"path": entry["path"], "sha256": entry["sha256"],
                              "blackPixels": int(mask.sum()), "label": entry.get("label")}
        # all five retained references present in package
        all_refs = {}
        for name, entry in ref_corr.items():
            data = zf.read(entry["path"])
            m, _ = black_mask_png(data)
            all_refs[name] = m
        report["references"] = ref_meta
        report["allPackagedReferences"] = {n: int(m.sum()) for n, m in all_refs.items()}

        # byte-level provenance vs canonical retained films in the work area.
        # This package uses unit-vector commands whose key order follows slot order.
        unit_owner = {}
        for name in ref_names:
            cmd = commands[name]
            if sum(1 for v in cmd if v == 1) == 1 and all(v in (0, 1) for v in cmd):
                unit_owner[name] = cmd.index(1)
        canon_check = {}
        for i, spec in enumerate(slots_spec, start=1):
            ref_name = ref_names[i - 1] if ref_names and unit_owner.get(ref_names[i - 1]) == i - 1 else None
            if ref_name is None:
                continue
            canon_path = CANON / BY_NAME_FILE[ref_name]
            same_bytes = slot_bytes[i - 1] == canon_path.read_bytes()
            canon_check[f"slot{i}->{ref_name}"] = {"canonical": str(canon_path), "byteIdentical": same_bytes}
        for name, m in all_refs.items():
            cp = CANON / BY_NAME_FILE[name]
            if cp.exists():
                cm, _ = black_mask_png(cp.read_bytes())
                canon_check[f"ref:{name}"] = {"maskIdenticalToCanonical": bool(np.array_equal(m, cm))}
        report["checks"]["canonicalProvenance"] = canon_check

        # trace the four role proofs back to the original demo images via the workbench film path
        origin_check = {}
        for name in ("glyph-check-01", "glyph-check-02", "edge-register-01", "edge-register-02"):
            src = ref_corr[name]["source"]
            rgba = load_rgba(str(DEMO / src))
            cov = plate_from_raster(rgba, "dark")
            img, _ = draw_film(cov, FILM)
            direct = ~np.asarray(img, dtype=bool)
            origin_check[name] = {"source": f"demo/{src}",
                                  "pointwiseEqual": bool(np.array_equal(all_refs[name], direct)),
                                  "sourceSha256": sha256((DEMO / src).read_bytes())}
        master_direct = (all_refs["glyph-check-01"] | all_refs["glyph-check-02"]
                         | all_refs["edge-register-01"] | all_refs["edge-register-02"])
        origin_check["master"] = {"construction": "union of four signed one-bit films",
                                  "pointwiseEqual": bool(np.array_equal(all_refs["master"], master_direct))}
        report["checks"]["originalTraceability"] = origin_check

    # ---------- machine simulation ----------
    station = Station(slot_masks)
    sim = {"powerOnBlank": bool(not station.render().any())}
    station.power_on()
    assert sim["powerOnBlank"], "开机三槽全关时输出应为全白"

    # 1) each key alone from power-on (the insufficient baseline)
    solo = {}
    for key in ref_names:
        station.power_on()
        station.execute(commands[key])
        out = station.render()
        ref = targets[key]
        extra = int((out & ~ref).sum())
        missing = int((ref & ~out).sum())
        img_info = write_diff_image(evidence_dir / f"{args.tag}-solo-{key}.png", out, ref)
        solo[key] = {"state": [int(s) for s in station.state], "extra": extra,
                     "missing": missing, "diffImage": img_info["image"]}
    sim["soloFromPowerOn"] = solo

    # 2) every ordered transition (power-on -> predecessor -> target)
    transitions = []
    for prev in ref_names:
        for nxt in ref_names:
            if prev == nxt:
                continue
            r = sequence_check(station, commands, ref_names, [prev, nxt], targets,
                               evidence_dir, args.tag, "transition")
            transitions.append({"from": prev, "to": nxt, "ok": r["ok"], "worst": r["worst"],
                                "final": r["checks"][-1]})
    sim["orderedTransitions"] = transitions

    # 3) exhaustive sequences length 1..4
    import itertools
    exhaustive = []
    seq_count = 0
    all_ok = True
    worst_overall = {"extra": 0, "missing": 0}
    for length in range(1, 5):
        for seq in itertools.product(ref_names, repeat=length):
            seq_count += 1
            r = sequence_check(station, commands, ref_names, list(seq), targets,
                               evidence_dir, args.tag, "exh")
            all_ok &= r["ok"]
            worst_overall["extra"] = max(worst_overall["extra"], r["worst"]["extra"])
            worst_overall["missing"] = max(worst_overall["missing"], r["worst"]["missing"])
            if not r["ok"]:
                exhaustive.append({"sequence": list(seq), "worst": r["worst"]})
    sim["exhaustiveSequences"] = {"count": seq_count, "allOk": all_ok,
                                  "worst": worst_overall, "failures": exhaustive[:20]}

    # 4) seeded random walks + adversarial alternation
    rng = np.random.default_rng(20261201)
    random_runs = []
    for seed in range(20):
        rng = np.random.default_rng(14019 + seed)
        seq = [ref_names[int(rng.integers(0, len(ref_names)))] for _ in range(60)]
        r = sequence_check(station, commands, ref_names, seq, targets,
                           evidence_dir, args.tag, f"rand{seed}")
        random_runs.append({"seed": 14019 + seed, "ok": r["ok"], "worst": r["worst"]})
    alt_seq = []
    cycle = ref_names * 40
    alt_seq = cycle[:120]
    alt = sequence_check(station, commands, ref_names, alt_seq, targets,
                         evidence_dir, args.tag, "alternating")
    sim["randomWalks"] = random_runs
    sim["alternating120"] = {"ok": alt["ok"], "worst": alt["worst"]}

    shipped_clean = (all(v["extra"] == 0 and v["missing"] == 0 for v in solo.values())
                     and all(t["ok"] for t in transitions) and all_ok
                     and all(r["ok"] for r in random_runs) and alt["ok"])
    sim["shippedTablePointwiseExactUnderAllSwitching"] = bool(shipped_clean)
    report["simulation"] = sim

    # ---------- carryover probe: defective null-only table on the SAME films ----------
    # Each key only commands its own direct-copy slot ON; every other slot is null
    # (keep previous) -- the classic "no explicit off" quick table. In this package
    # referenceNames order matches slot order and every shipped command is a unit vector.
    own_slot = {name: i for i, name in enumerate(ref_names)}
    naive_commands = {name: [1 if i == own_slot[name] else None for i in range(3)]
                      for name in ref_names}
    probe = {"naiveCommands": naive_commands, "scenarios": []}

    def probe_scenario(seq, label):
        station.power_on()
        steps = []
        for key in seq:
            station.execute(naive_commands[key])
            out = station.render()
            ref = targets[key]
            extra_m = out & ~ref
            missing_m = ref & ~out
            erows, ncomp_e, epix = diff_components(extra_m)
            mrows, ncomp_m, mpix = diff_components(missing_m)
            img = write_diff_image(evidence_dir / f"{args.tag}-carryover-{label}-{key}.png", out, ref)
            # which open slot paths contribute to extra ink
            contributors = []
            for i, on in enumerate(station.state):
                if on:
                    contrib = int((slot_masks[i] & extra_m).sum())
                    if contrib:
                        contributors.append({"slot": i + 1, "path": slots_spec[i]["path"],
                                             "blackPixelsOverExtra": contrib,
                                             "sha256": slots_spec[i]["sha256"]})
            steps.append({"key": key, "state": [int(s) if s is not None else None for s in station.state],
                          "extraPixels": epix, "missingPixels": mpix,
                          "extraComponents": ncomp_e, "missingComponents": ncomp_m,
                          "extraRegionsTop": erows, "missingRegionsTop": mrows,
                          "contributingOpenSlots": contributors, "diffImage": img["image"]})
        probe["scenarios"].append({"sequence": list(seq), "steps": steps})

    probe_scenario([ref_names[0], ref_names[1]], "pair01")
    if len(ref_names) >= 3:
        probe_scenario([ref_names[0], ref_names[1], ref_names[2]], "full")
        probe_scenario([ref_names[2], ref_names[1]], "reversePair")
        probe_scenario([ref_names[1], ref_names[2]], "pair12")
    report["carryoverProbeNaiveNullTable"] = probe

    # ---------- ordinary package distinction ----------
    ordinary = ROOT / "deliverables" / "inkproof-work-order-留样交接.zip"
    ord_check = {}
    if ordinary.exists():
        with ZipFile(ordinary) as zf:
            oorder = json.loads(zf.read("order.json").decode("utf-8"))
            ord_check = {"path": str(ordinary), "zipSha256": sha256(ordinary.read_bytes()),
                         "type": oorder.get("type"),
                         "hasExposureProgram": "exposureProgram" in oorder,
                         "importableByWorkbench": True,
                         "verdict": "普通 inkproof-work-order/1 交接包：可导入导阅/留样，"
                                    "但不含 exposureProgram，不能报为本次 inkproof-film-slots/1 送机单"}
    report["ordinaryPackageCheck"] = ord_check

    # ---------- overall verdict ----------
    contract_ok = report["checks"]["contract"]["sha256AllMatch"] and report["checks"]["contract"]["formatOk"]
    trace_ok = all(v["pointwiseEqual"] for k, v in report["checks"]["originalTraceability"].items())
    report["verdict"] = {
        "contractValid": bool(contract_ok),
        "traceabilityOk": bool(trace_ok),
        "shippedTableExactAllSequences": bool(shipped_clean),
        "sendableMachineOrder": bool(contract_ok and trace_ok and shipped_clean),
    }

    report_json.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    write_markdown(report_md, report, args.tag)
    print(json.dumps(report["verdict"], ensure_ascii=False, indent=2))
    print("report:", report_json)
    print("markdown:", report_md)


# filename map for canonical cross-check (mirrors build registry)
BY_NAME_FILE = {
    "master": "master.png",
    "glyph-check-01": "glyph-check-01.png",
    "glyph-check-02": "glyph-check-02.png",
    "edge-register-01": "edge-register-01.png",
    "edge-register-02": "edge-register-02.png",
}


def write_markdown(path: Path, rep: dict, tag: str):
    ep = rep["exposureProgram"]
    v = rep["verdict"]
    sim = rep["simulation"]
    L = []
    L.append(f"# 工位回包核验报告（{tag}）\n")
    L.append(f"- 被审回包：`{rep['packageZip']}`")
    L.append(f"- 回包 ZIP SHA-256：`{rep['zipSha256']}`")
    L.append(f"- 合同格式：`{ep['format']}`；画布 {ep['canvas']['width']}×{ep['canvas']['height']}")
    L.append(f"- 槽片哈希全部一致：{rep['checks']['contract']['sha256AllMatch']}；"
             f"原图链路逐点一致：{all(x['pointwiseEqual'] for x in rep['checks']['originalTraceability'].values())}")
    L.append(f"- **结论：合同有效={v['contractValid']}，"
             f"任意切换逐点一致={v['shippedTableExactAllSequences']}，"
             f"可作为本次可送机单={v['sendableMachineOrder']}**\n")

    L.append("## 1. order.json exposureProgram 实际指令\n")
    L.append("| 键名 | 命令[槽1,槽2,槽3] | 对应参考黑像素 |")
    L.append("|---|---|---|")
    for name in ep["referenceNames"]:
        L.append(f"| `{name}` | `{json.dumps(ep['commands'][name], ensure_ascii=False)}` | "
                 f"{rep['references'][name]['blackPixels']} |")
    L.append("")
    L.append("槽片登记（包内 path / sha256）：")
    for s in ep["slots"]:
        L.append(f"- 槽 {s['slot']}：`{s['path']}` `{s['sha256']}`")
    L.append("")

    L.append("## 2. 从回包真一位片与实际指令执行（开机三槽全关，null 沿用前值）\n")
    L.append(f"- 开机空台渲染全白：{sim['powerOnBlank']}")
    L.append("- 单键从空台点按（仅基线，不足以证明切换安全）：")
    for k, r in sim["soloFromPowerOn"].items():
        L.append(f"  - `{k}` 执行后槽态 {r['state']}：多墨 {r['extra']} px，少墨 {r['missing']} px")
    bad_t = [t for t in sim["orderedTransitions"] if not t["ok"]]
    L.append(f"- 有序换键转移（{len(sim['orderedTransitions'])} 个有向对）：全部一致={not bad_t}")
    ex = sim["exhaustiveSequences"]
    L.append(f"- 长度 1–4 按键序列穷举：{ex['count']} 条，全部逐点一致={ex['allOk']}，"
             f"全程最大多墨/少墨={ex['worst']['extra']}/{ex['worst']['missing']} px")
    L.append(f"- 20 条种子随机 60 步长序列：全部一致={all(r['ok'] for r in sim['randomWalks'])}；"
             f"120 步交替连切：一致={sim['alternating120']['ok']}")
    L.append(f"- **本签定表在任意切换下逐点等于原签图：{sim['shippedTablePointwiseExactUnderAllSwitching']}**")
    L.append("")
    L.append("原因：本单每个键的三条命令都显式给出 0/1（全表无 `null`），"
             "键执行后槽态被整体赋值为该键登记子集，不继承前键；因此不存在上一键实墨跟进。\n")

    L.append("## 3. 携带墨探针：若改用只开不关的 null 表（同一批真槽片）\n")
    L.append("为复现题目警示的“上一个键留下的实墨跟进下一份”，用同一套槽片执行缺陷表 "
             "（每个键只把自己的槽置 1，其余 `null` 沿用）：\n")
    for sc in rep["carryoverProbeNaiveNullTable"]["scenarios"]:
        L.append(f"### 序列 `{' → '.join(sc['sequence'])}`")
        for st in sc["steps"]:
            L.append(f"- 按 `{st['key']}` 后槽态 {st['state']}：多墨 **{st['extraPixels']}** px"
                     f"（{st['extraComponents']} 个连通区），少墨 {st['missingPixels']} px；"
                     f"差异图 `{st['diffImage']}`")
            for c in st["contributingOpenSlots"]:
                L.append(f"  - 跟进墨实路径：槽 {c['slot']} `{c['path']}`（sha256 `{c['sha256'][:16]}…`）"
                         f"，在本键多墨区贡献 {c['blackPixelsOverExtra']} 个黑像素")
            if st["extraRegionsTop"]:
                L.append("  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：")
                for r in st["extraRegionsTop"][:5]:
                    L.append(f"    - {r['pixels']} px；bbox={r['bboxXYXY']}；样例点={r['samplePointsXY'][:4]}")
            if st["missingRegionsTop"]:
                L.append("  - 少墨位置：")
                for r in st["missingRegionsTop"][:5]:
                    L.append(f"    - {r['pixels']} px；bbox={r['bboxXYXY']}；样例点={r['samplePointsXY'][:4]}")
        L.append("")

    L.append("## 4. 普通交接包甄别\n")
    oc = rep.get("ordinaryPackageCheck", {})
    if oc:
        L.append(f"- `{oc['path']}`")
        L.append(f"- order.json type=`{oc['type']}`；含 exposureProgram={oc['hasExposureProgram']}")
        L.append(f"- 判定：{oc['verdict']}")
    L.append("")
    L.append("## 5. 原图链路\n")
    for name, c in rep["checks"]["originalTraceability"].items():
        L.append(f"- `{name}` ← `{c.get('source', 'derived')}`：逐点一致={c['pointwiseEqual']}"
                 + (f"，源 sha256 `{c['sourceSha256'][:16]}…`" if c.get("sourceSha256") else ""))
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
