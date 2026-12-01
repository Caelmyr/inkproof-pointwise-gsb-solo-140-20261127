#!/usr/bin/env python3
"""Build the InkProof three-slot black-film handoff job.

Uses the shipped InkProof backend unchanged for:
  * PressStore / SQLite retention (assets + pinned runs / 留样),
  * backend.film.export_films / draw_film (existing 1-bit film output),
  * backend.handover.handover_export / import_order (ordinary work-order package).

Produces:
  /workspace/deliverables/inkproof-film-slots-order.zip        (THE machine order, edge job)
  /workspace/deliverables/inkproof-work-order-留样交接.zip      (ordinary importable package)
  /workspace/deliverables/followup/inkproof-film-slots-order-glyph-check.zip (waiting job, separate order)
  /workspace/inkjob/canonical/*.png                            (canonical one-bit bytes)
  /workspace/inkjob/stage-*/                                   (extracted package trees)
"""
import sys
import json
import hashlib
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))

from backend.store import PressStore, utc  # noqa: E402
from backend.models import Job, Result, Output, NamedRaster  # noqa: E402
from backend.artifacts import write_package, tile_panels  # noqa: E402
from backend.film import Film, draw_film, export_films  # noqa: E402
from backend.raster import load_rgba, plate_from_raster, pil_bytes  # noqa: E402
from backend.handover import handover_export, import_order  # noqa: E402

INKJOB = ROOT / "inkjob"
CANON = INKJOB / "canonical"
DELIV = ROOT / "deliverables"
DATA = ROOT / "data"
DEMO = ROOT / "demo"

CANVAS_W, CANVAS_H = 740, 560
FILM_SETTINGS = {
    "dpi": 300, "polarity": "positive", "threshold": 0.5,
    "frame": 0, "frameStyle": "marks", "orientation": "right", "inkFrom": "dark",
}
FILM = Film(dpi=300, polarity="positive", cutoff=0.5, frame=0,
            frame_style="marks", orientation="right", ink_from="dark")

# Signed reference registry. Names are the signed shortcut-key names.
REGISTRY = [
    {"name": "master", "file": "master.png", "job": "master",
     "label": "全墨母片 master（本件黑墨总版＝四份已签核样黑处之并）",
     "source": "derived-union", "originals": ["window.png", "window-revision.png",
                                              "plate-blue.png", "plate-coral.png"]},
    {"name": "glyph-check-01", "file": "glyph-check-01.png", "job": "glyph",
     "label": "字样复校·第一签（山窗原稿，页脚 INK PROOF / 01）",
     "source": "window.png", "originals": ["window.png"]},
    {"name": "glyph-check-02", "file": "glyph-check-02.png", "job": "glyph",
     "label": "字样复校·第二签（山窗修订稿，页脚 INK PROOF / 02，日轮右移23px）",
     "source": "window-revision.png", "originals": ["window-revision.png"]},
    {"name": "edge-register-01", "file": "edge-register-01.png", "job": "edge",
     "label": "套版边线复核·第一签（群青左底片，四角套准十字＋波浪边线）",
     "source": "plate-blue.png", "originals": ["plate-blue.png"]},
    {"name": "edge-register-02", "file": "edge-register-02.png", "job": "edge",
     "label": "套版边线复核·第二签（珊瑚右底片，四角套准十字＋右侧边线与竖线）",
     "source": "plate-coral.png", "originals": ["plate-coral.png"]},
]
BY_NAME = {r["name"]: r for r in REGISTRY}

# Demo batch imported into the workbench job (title, demo file, role name).
BATCH_ASSETS = [
    ("原图｜山窗原稿 INK PROOF 01（字样一签源）", "window.png", "glyph-check-01"),
    ("原图｜山窗修订稿 INK PROOF 02（字样二签源）", "window-revision.png", "glyph-check-02"),
    ("原图｜群青左底片 plate-blue（套版边线一签源）", "plate-blue.png", "edge-register-01"),
    ("原图｜珊瑚右底片 plate-coral（套版边线二签源）", "plate-coral.png", "edge-register-02"),
    ("原图｜合成墨量阶梯 density（批次留样/量测）", "density.png", None),
    ("原图｜均光参考纸 paper（批次留样）", "paper.png", None),
]

# The one order actually sent to the old 3-slot machine this shift.
PRIMARY_CHOICE = {
    "key": "edge",
    "title": "本次送机单·套版边线复核完整后道",
    "slotNames": ["master", "edge-register-01", "edge-register-02"],
    "commands": {
        "master": [1, 0, 0],
        "edge-register-01": [0, 1, 0],
        "edge-register-02": [0, 0, 1],
    },
    "referenceNames": ["master", "edge-register-01", "edge-register-02"],
    "startNow": ["套版边线复核（两张已签核样可在同一套三槽片上快捷切换）"],
    "wait": "字样复校（glyph-check-01/02 未装机；须另开一单，装 master＋字样一对）",
}

# Prepared separate order for the waiting downstream job.
FOLLOWUP_CHOICE = {
    "key": "glyph",
    "title": "待另单·字样复校完整后道（本次不送机）",
    "slotNames": ["master", "glyph-check-01", "glyph-check-02"],
    "commands": {
        "master": [1, 0, 0],
        "glyph-check-01": [0, 1, 0],
        "glyph-check-02": [0, 0, 1],
    },
    "referenceNames": ["master", "glyph-check-01", "glyph-check-02"],
    "startNow": ["字样复校（另单装片后可开始）"],
    "wait": "本包为备用另单，不是本次 gsb_solo_140_19 送机单",
}

OPTIMIZATION = {
    "canvas": {"width": CANVAS_W, "height": CANVAS_H, "pixels": CANVAS_W * CANVAS_H},
    "rule": "槽黑处并集；每键命令显式赋值三槽（1开/0关），故换键状态与前键无关",
    "jointPatternsAllFiveKeys": 12,
    "maxPixelPatternsFromThreeSlots": 8,
    "exhaustiveSearch": "对每个键枚举 7 种非空槽子集 S_k（7^K），并校验每个观测到的像素"
                        "成员模式都能由 3 位槽码 c（8 种）经 b_k=(c&S_k)!=0 实现",
    "result": "含 master 的任一 4 键集合（master＋一个完整后道对＋任意第三/第四签样，"
              "含 density）均无可行装片；全部 5 键不可行；可行最优为 master＋恰好一个完整"
              "后道对（3 键、3 槽直装），两个后道选项得分相同",
    "tieBreakDecision": "选定套版边线复核：两张源片本就是同格套版底片（四角相同套准十字、"
                        "±4px 错位波浪边线），套版边线是后续字样/成色的机械前置闸；字样一对"
                        "已完整留样并备好另单包",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def mask_from_png_bytes(data: bytes) -> np.ndarray:
    img = Image.open(BytesIO(data))
    assert img.mode == "1", f"expected mode 1, got {img.mode}"
    assert img.size == (CANVAS_W, CANVAS_H), img.size
    return ~np.asarray(img, dtype=bool)  # True = black ink


def onebit_bytes(mask: np.ndarray) -> bytes:
    coverage = mask.astype(np.float32)
    img, marked = draw_film(coverage, FILM)
    assert img.mode == "1" and img.size == (CANVAS_W, CANVAS_H)
    assert marked is False
    return pil_bytes(img, "PNG", dpi=(300, 300), optimize=True)


def pipeline_mask(demo_name: str) -> np.ndarray:
    rgba = load_rgba(str(DEMO / demo_name))
    cov = plate_from_raster(rgba, "dark")
    img, _ = draw_film(cov, FILM)
    return ~np.asarray(img, dtype=bool)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def build_store_and_canonical():
    """Create the workbench job, import originals, run the real film-export tool,
    persist a signoff run, export the ordinary package, smoke-import it."""
    CANON.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(CANON)
    CANON.mkdir(parents=True, exist_ok=True)
    DELIV.mkdir(parents=True, exist_ok=True)

    store = PressStore(DATA)
    demo_project_id = store.seed_demo(DEMO / "demo.json")
    project = store.create_project(
        "黑墨三槽切换作业·gsb_solo_140_19",
        note="同格740x560一位正片；三槽黑墨并集；本次送机=套版边线复核一对＋全墨母片master；"
             "字样复校一对留样待另单。合同 inkproof-film-slots/1。",
    )
    pid = project["id"]

    asset_ids = {}
    for title, fname, role in BATCH_ASSETS:
        raw = (DEMO / fname).read_bytes()
        asset = store.import_asset(pid, title, raw)
        asset_ids[fname] = asset.id
        print(f"[store] asset {asset.id[:8]} {fname} -> {title}")

    # --- Real existing 黑白出片 tool on the four signed proof originals ---
    proof_order = ["window.png", "window-revision.png", "plate-blue.png", "plate-coral.png"]
    inputs = []
    for fname in proof_order:
        asset = store.get_asset(asset_ids[fname], project_id=pid)
        inputs.append(NamedRaster(asset.title, store.load_array(asset), asset))
    job = Job(project, "film-export", inputs, FILM_SETTINGS, DATA)
    film_result = export_films(job)
    film_run = store.add_run(project, "film-export", [asset_ids[f] for f in proof_order],
                             FILM_SETTINGS, film_result)
    store.note_run(film_run["id"], pinned=True,
                   note="黑白出片（film-export，正片/门槛0.5/无边框/300dpi）：四张已签核样的同格一位片，"
                        "按 window、window-revision、plate-blue、plate-coral 序输出 film-01..04。")
    print(f"[store] film-export run {film_run['id'][:8]} outputs={len(film_run['outputs'])}")

    def run_output_bytes(run, key):
        out = next(o for o in run["outputs"] if o["key"] == key)
        return store.read_blob(out["sha256"]).read_bytes()

    proof_bytes = {
        "glyph-check-01": run_output_bytes(film_run, "film-01"),
        "glyph-check-02": run_output_bytes(film_run, "film-02"),
        "edge-register-01": run_output_bytes(film_run, "film-03"),
        "edge-register-02": run_output_bytes(film_run, "film-04"),
    }

    # Cross-check workbench outputs against the direct pipeline from demo bytes.
    direct = {name: pipeline_mask(BY_NAME[name]["source"]) for name in proof_bytes}
    masks = {}
    for name, data in proof_bytes.items():
        m = mask_from_png_bytes(data)
        assert np.array_equal(m, direct[name]), f"workbench film mismatch for {name}"
        masks[name] = m
        (CANON / f"{name}.png").write_bytes(data)
        print(f"[film] canonical {name}: {len(data)} B, black={int(m.sum())} "
              f"matches pipeline from {BY_NAME[name]['source']}")

    # --- Master = exact union of the four signed proof films (no invented px) ---
    master_mask = (masks["glyph-check-01"] | masks["glyph-check-02"]
                   | masks["edge-register-01"] | masks["edge-register-02"])
    master_bytes = onebit_bytes(master_mask)
    masks["master"] = mask_from_png_bytes(master_bytes)
    (CANON / "master.png").write_bytes(master_bytes)
    print(f"[film] master union: black={int(master_mask.sum())} ({master_mask.mean()*100:.2f}%)")

    # --- Signoff / 装片 quick-table retention run (real store record) ---
    slot_bytes_edge = [master_bytes, proof_bytes["edge-register-01"], proof_bytes["edge-register-02"]]
    slot_hashes = [sha256_bytes(b) for b in slot_bytes_edge]
    table = {
        "contract": "inkproof-film-slots/1",
        "signedAt": utc(),
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "powerOnAllSlotsOff": True,
        "choice": PRIMARY_CHOICE["key"],
        "slots": [
            {"slot": 1, "reference": "master", "canonical": "master.png", "sha256": slot_hashes[0]},
            {"slot": 2, "reference": "edge-register-01", "canonical": "edge-register-01.png", "sha256": slot_hashes[1]},
            {"slot": 3, "reference": "edge-register-02", "canonical": "edge-register-02.png", "sha256": slot_hashes[2]},
        ],
        "commands": PRIMARY_CHOICE["commands"],
        "referenceNames": PRIMARY_CHOICE["referenceNames"],
        "optimization": OPTIMIZATION,
        "decision": {"sent": PRIMARY_CHOICE["title"],
                     "startNow": PRIMARY_CHOICE["startNow"], "waits": PRIMARY_CHOICE["wait"]},
    }
    table_bytes = json.dumps(table, ensure_ascii=False, indent=2).encode("utf-8")

    board_panels = []
    for name in ["master", "edge-register-01", "edge-register-02",
                 "glyph-check-01", "glyph-check-02"]:
        img = Image.open(CANON / BY_NAME[name]["file"])
        board_panels.append((BY_NAME[name]["label"][:24], img))
    board = tile_panels(board_panels, columns=3, caption_height=20)
    board_bytes = pil_bytes(board, "PNG", optimize=True)

    outputs = [
        Output("signoff-board", "签定快捷表总览（母片＋四签样一位片）", "image/png",
               board_bytes, "primary", board.width, board.height),
        Output("master-film", "全墨母片 master 一位 PNG（四签样黑处并）", "image/png",
               master_bytes, "plate", CANVAS_W, CANVAS_H),
        Output("slot-1-film", "槽1装片·母片", "image/png", slot_bytes_edge[0], "plate", CANVAS_W, CANVAS_H),
        Output("slot-2-film", "槽2装片·套版边线一签", "image/png", slot_bytes_edge[1], "plate", CANVAS_W, CANVAS_H),
        Output("slot-3-film", "槽3装片·套版边线二签", "image/png", slot_bytes_edge[2], "plate", CANVAS_W, CANVAS_H),
        Output("glyph-01-film", "字样一签留样（本次不装机）", "image/png",
               proof_bytes["glyph-check-01"], "plate", CANVAS_W, CANVAS_H),
        Output("glyph-02-film", "字样二签留样（本次不装机）", "image/png",
               proof_bytes["glyph-check-02"], "plate", CANVAS_W, CANVAS_H),
        Output("signoff-table", "本次签定快捷表 inkproof-film-slots/1", "application/json",
               table_bytes, "report"),
    ]
    signoff_result = Result(
        summary={"合同": "inkproof-film-slots/1", "本次送机": "套版边线复核",
                 "槽数": 3, "快捷键数": 3, "可直接开始后道": "套版边线复核",
                 "待另单后道": "字样复校"},
        outputs=outputs,
        table=[{"键名": k, "命令[槽1,槽2,槽3]": json.dumps(v, ensure_ascii=False)}
               for k, v in PRIMARY_CHOICE["commands"].items()],
        warnings=["三键命令均显式赋值三槽，未使用 null，任意换键无沿用墨。"],
    )
    signoff_run = store.add_run(project, "film-slots-signoff", list(asset_ids.values()),
                                {"contract": "inkproof-film-slots/1", "choice": "edge"}, signoff_result)
    store.note_run(signoff_run["id"], pinned=True,
                   note="本次签定：槽1=master全墨母片，槽2=edge-register-01，槽3=edge-register-02；"
                        "命令 master[1,0,0]、edge-register-01[0,1,0]、edge-register-02[0,0,1]。"
                        "套版边线复核可直接开始；字样复校两张留样待另单。")
    print(f"[store] signoff run {signoff_run['id'][:8]} outputs={len(signoff_run['outputs'])} (pinned)")

    # --- Ordinary InkProof work-order package (no machine table) ---
    ordinary = handover_export(store, pid, [film_run["id"], signoff_run["id"]], True)
    ordinary_zip = DELIV / "inkproof-work-order-留样交接.zip"
    ordinary_zip.write_bytes(ordinary)
    print(f"[handover] ordinary work-order package {ordinary_zip} ({len(ordinary)} B)")

    # --- Smoke test: the workbench itself can import/view the ordinary package ---
    check_store = PressStore(INKJOB / "import-check-data")
    imported, n_materials, n_previews = import_order(
        check_store, ordinary, "导入核验·黑墨作业留样包（可导阅）")
    smoke = {"importedProjectId": imported["id"], "title": imported["title"],
             "materials": n_materials, "primaryPreviews": n_previews,
             "note": "普通 inkproof-work-order/1 包可被印层台导入导阅；不含 exposureProgram，不能报为送机单"}
    write_json(INKJOB / "import-smoke.json", smoke)
    print(f"[handover] import smoke ok: {smoke}")

    # Persist a build manifest for the package builder.
    manifest = {
        "projectId": pid, "demoProjectId": demo_project_id,
        "filmRunId": film_run["id"], "signoffRunId": signoff_run["id"],
        "assetIds": asset_ids,
        "canonicalSha256": {n: sha256_bytes((CANON / BY_NAME[n]["file"]).read_bytes())
                            for n in BY_NAME},
        "maskBlackCounts": {n: int(masks[n].sum()) for n in masks},
    }
    write_json(INKJOB / "build-manifest.json", manifest)
    return manifest


def build_machine_package(choice: dict, out_zip: Path, stage: Path):
    """Assemble an inkproof-film-slots/1 handoff zip from canonical one-bit bytes."""
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "slots").mkdir(parents=True)
    (stage / "references").mkdir(parents=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    slot_entries = []
    files = []
    for index, name in enumerate(choice["slotNames"], start=1):
        data = (CANON / BY_NAME[name]["file"]).read_bytes()
        rel = f"slots/slot-{index}.png"
        (stage / rel).write_bytes(data)
        files.append((rel, data))
        slot_entries.append({"slot": index, "path": rel, "sha256": sha256_bytes(data)})

    ref_entries = []
    for reg in REGISTRY:
        data = (CANON / reg["file"]).read_bytes()
        rel = f"references/{reg['file']}"
        (stage / rel).write_bytes(data)
        files.append((rel, data))
        src_raw = (DEMO / reg["source"]).read_bytes() if reg["source"] != "derived-union" else None
        ref_entries.append({
            "name": reg["name"], "label": reg["label"], "job": reg["job"],
            "path": rel, "sha256": sha256_bytes(data),
            "blackPixels": int(mask_from_png_bytes(data).sum()),
            "source": reg["source"],
            "sourceSha256": sha256_bytes(src_raw) if src_raw else None,
            "sourceOriginals": reg["originals"],
            "inReferenceNames": reg["name"] in choice["referenceNames"],
        })

    exposure = {
        "format": "inkproof-film-slots/1",
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "slots": slot_entries,
        "referenceNames": list(choice["referenceNames"]),
        "commands": {k: list(v) for k, v in choice["commands"].items()},
    }
    order = {
        "packageType": "inkproof-film-slots-handoff/1",
        "workOrder": "黑墨三槽切换作业·gsb_solo_140_19",
        "generatedAt": utc(),
        "station": "印层台·黑墨三槽出片工位（旧机三槽同墨，并集出黑）",
        "powerOnState": [0, 0, 0],
        "commandSemantics": {"1": "设开", "0": "设关", "null": "沿用前值"},
        "exposureProgram": exposure,
        "signoffTable": "signoff-table.json",
        "sourcesManifest": "sources-manifest.json",
        "decision": {"title": choice["title"], "startNow": choice["startNow"], "waits": choice["wait"]},
    }
    order_bytes = (json.dumps(order, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    (stage / "order.json").write_bytes(order_bytes)
    files.insert(0, ("order.json", order_bytes))

    signoff = {
        "contract": "inkproof-film-slots/1",
        "choiceKey": choice["key"],
        "signedAt": utc(),
        "canvas": exposure["canvas"],
        "slotConvention": "槽片为包内 mode=1 一位 PNG；像素 0(黑) 即槽黑处；"
                          "出片黑集＝所有处于开态槽片黑集的并；开机三槽全关。",
        "slots": slot_entries,
        "referenceNames": exposure["referenceNames"],
        "commands": exposure["commands"],
        "referenceCorrespondence": ref_entries,
        "optimization": OPTIMIZATION,
        "decision": order["decision"],
        "switchingGuarantee": "本表每个键的三条命令全部显式给 0/1（无 null），"
                              "故任意按键顺序下该键执行后的槽态都等于其登记子集，与前一键无关；"
                              "核验脚本对空台单键、有序对、全排列、长度<=4 穷举序列及随机长序列逐点比对。",
    }
    signoff_bytes = (json.dumps(signoff, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    (stage / "signoff-table.json").write_bytes(signoff_bytes)
    files.append(("signoff-table.json", signoff_bytes))

    sources = {
        "pipeline": "backend.film.draw_film / export_films（印层台现有黑白出片）",
        "parameters": FILM_SETTINGS,
        "grid": {"width": CANVAS_W, "height": CANVAS_H, "allOriginalsSameGrid": True},
        "originals": [{"file": f"demo/{fname}", "sha256": sha256_bytes((DEMO / fname).read_bytes()),
                       "bytes": (DEMO / fname).stat().st_size}
                      for _title, fname, _role in BATCH_ASSETS],
        "masterConstruction": "master = 四份签样一位片黑集的逐点并集（纯并集，无新增/删除像素）",
    }
    sources_bytes = (json.dumps(sources, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    (stage / "sources-manifest.json").write_bytes(sources_bytes)
    files.append(("sources-manifest.json", sources_bytes))

    readme = f"""# InkProof 黑墨三槽交接包（{choice['title']}）

- 合同：order.json -> exposureProgram，format = inkproof-film-slots/1
- 画布：{CANVAS_W} x {CANVAS_H}（与 demo 原图同格）
- 槽位（按槽序）：
{chr(10).join(f"  - 槽 {e['slot']}：{e['path']}  sha256={e['sha256']}  对应签样 {choice['slotNames'][e['slot']-1]}" for e in slot_entries)}
- 已签快捷键 referenceNames：{', '.join(choice['referenceNames'])}
- 命令（[槽1,槽2,槽3]；1开/0关/null沿用）：
{chr(10).join(f"  - {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in choice['commands'].items())}
- 开机三槽全关；本表全部命令显式赋值，任意切换逐点等于原签图。
- 决定：{choice['title']}
  - 可直接开始：{'; '.join(choice['startNow'])}
  - 等待：{choice['wait']}
- references/ 内另含本次未装机的另一个后道一对签样与 master 原件，供接班选回原留样核对。
"""
    readme_bytes = readme.encode("utf-8")
    (stage / "PACKAGE-README.md").write_bytes(readme_bytes)
    files.append(("PACKAGE-README.md", readme_bytes))

    zip_bytes = write_package(files)
    out_zip.write_bytes(zip_bytes)
    print(f"[package] {out_zip} ({len(zip_bytes)} B, {len(files)} members) stage={stage}")
    return order


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "primary"
    if which == "primary":
        build_store_and_canonical()
        build_machine_package(PRIMARY_CHOICE,
                              DELIV / "inkproof-film-slots-order.zip",
                              INKJOB / "stage-edge")
        build_machine_package(FOLLOWUP_CHOICE,
                              DELIV / "followup" / "inkproof-film-slots-order-glyph-check.zip",
                              INKJOB / "stage-glyph")
    elif which == "glyph-only":
        build_machine_package(FOLLOWUP_CHOICE,
                              DELIV / "followup" / "inkproof-film-slots-order-glyph-check.zip",
                              INKJOB / "stage-glyph")
    else:
        raise SystemExit(f"unknown mode {which}")


if __name__ == "__main__":
    main()
