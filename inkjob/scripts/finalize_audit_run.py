#!/usr/bin/env python3
"""Persist the station audit as a pinned InkProof 留样 run, re-export the
ordinary work-order package to include all runs, and write the delivery manifest."""
import sys
import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))

from backend.store import PressStore, utc  # noqa: E402
from backend.models import Result, Output  # noqa: E402
from backend.artifacts import tile_panels, pil_bytes  # noqa: E402
from backend.handover import handover_export, import_order  # noqa: E402

DELIV = ROOT / "deliverables"
INKJOB = ROOT / "inkjob"
DATA = ROOT / "data"

manifest = json.loads((INKJOB / "build-manifest.json").read_text(encoding="utf-8"))
report = json.loads((DELIV / "verification-report.json").read_text(encoding="utf-8"))

store = PressStore(DATA)
pid = manifest["projectId"]
project = store.project(pid)

evidence = INKJOB / "verify-evidence" / "edge"
panel_specs = [
    ("solo-master", evidence / "edge-solo-master.png", "solo master match"),
    ("solo-edge01", evidence / "edge-solo-edge-register-01.png", "solo edge-01 match"),
    ("solo-edge02", evidence / "edge-solo-edge-register-02.png", "solo edge-02 match"),
    ("carry-rev", evidence / "edge-carryover-reversePair-edge-register-01.png",
     "naive null table: edge-02->edge-01 +71193px from slot3 (red)"),
    ("carry-pair12", evidence / "edge-carryover-pair12-edge-register-02.png",
     "naive null table: edge-01->edge-02 +73338px from slot2 (red)"),
    ("carry-m2e1", evidence / "edge-carryover-pair01-edge-register-01.png",
     "naive null table: master->edge-01 +131716px from slot1 (red)"),
]
panels = [(caption, Image.open(path)) for _key, path, caption in panel_specs]
board = tile_panels(panels, columns=2, caption_height=22)
board_bytes = pil_bytes(board, "PNG", optimize=True)

report_bytes = (DELIV / "verification-report.json").read_bytes()

outputs = [
    Output("audit-board", "工位核验总览（逐点一致＋携带墨探针）", "image/png",
           board_bytes, "primary", board.width, board.height),
    Output("audit-report-json", "回包核验报告 JSON（序列矩阵/坐标/哈希）",
           "application/json", report_bytes, "report"),
]
for key, path, _cap in panel_specs:
    data = path.read_bytes()
    with Image.open(path) as im:
        w, h = im.size
    outputs.append(Output(f"audit-{key}", f"核验证据图 {key}", "image/png", data, "detail", w, h))

verdict = report["verdict"]
audit_result = Result(
    summary={"合同有效": verdict["contractValid"],
             "任意切换逐点一致": verdict["shippedTableExactAllSequences"],
             "可送机单": verdict["sendableMachineOrder"],
             "穷举序列数": report["simulation"]["exhaustiveSequences"]["count"],
             "携带探针": "缺陷null表定位到 slot-1/2/3 跟进墨与精确包围盒"},
    outputs=outputs,
    table=[{"核验项": "contract+hash+simulation", "结果": json.dumps(verdict, ensure_ascii=False)}],
    warnings=["核验针对 /workspace/deliverables/inkproof-film-slots-order.zip 回包本体。"],
)
audit_run = store.add_run(project, "film-slots-audit", list(manifest["assetIds"].values()),
                          {"auditedZip": str(DELIV / "inkproof-film-slots-order.zip"),
                           "zipSha256": report["zipSha256"]}, audit_result)
store.note_run(audit_run["id"], pinned=True,
               note="工位回包核验：合同/哈希/原图链路全通过；120条长度<=4序列+20随机长序列+120步交替"
                    "全部逐点0差异；null只开不关探针复现携带墨并定位到具体槽路径与像素包围盒。")
print("[store] audit run", audit_run["id"], "outputs", len(audit_run["outputs"]), "pinned")

# Re-export the ordinary work-order package including all three runs.
run_ids = [manifest["filmRunId"], manifest["signoffRunId"], audit_run["id"]]
ordinary = handover_export(store, pid, run_ids, True)
ordinary_zip = DELIV / "inkproof-work-order-留样交接.zip"
ordinary_zip.write_bytes(ordinary)
print(f"[handover] re-exported ordinary package {ordinary_zip} ({len(ordinary)} B, runs=3)")

check_dir = INKJOB / "import-check-data-final"
if check_dir.exists():
    shutil.rmtree(check_dir)
check_store = PressStore(check_dir)
imp, n_mat, n_prev = import_order(check_store, ordinary, "导入核验·黑墨作业留样包（含核验run）")
print(f"[handover] final import smoke: materials={n_mat} previews={n_prev} project={imp['id'][:8]}")

# Copy evidence into the delivery folder.
ev_dst = DELIV / "核验证据"
if ev_dst.exists():
    shutil.rmtree(ev_dst)
shutil.copytree(INKJOB / "verify-evidence", ev_dst)
print("[deliver] evidence copied to", ev_dst)

# Delivery manifest with hashes.
def sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()

artifacts = []
for p in sorted(DELIV.rglob("*")):
    if p.is_file() and p.name != "交付清单.json":
        artifacts.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                          "sha256": sha(p)})
delivery = {
    "task": "gsb_solo_140_19 黑墨三槽可切换作业",
    "generatedAt": utc(),
    "primaryMachineOrder": "deliverables/inkproof-film-slots-order.zip",
    "contract": "inkproof-film-slots/1",
    "decision": {
        "sentJob": "套版边线复核（edge-register-01/02 + master）可直接开始",
        "waitingJob": "字样复校（glyph-check-01/02）须另单出片；备用包 deliverables/followup/inkproof-film-slots-order-glyph-check.zip",
    },
    "store": {"dataDir": "data", "projectId": pid,
              "filmRunId": manifest["filmRunId"], "signoffRunId": manifest["signoffRunId"],
              "auditRunId": audit_run["id"]},
    "verification": verdict,
    "artifacts": artifacts,
}
(DELIV / "交付清单.json").write_text(json.dumps(delivery, ensure_ascii=False, indent=2), encoding="utf-8")
print("[deliver] 交付清单.json written with", len(artifacts), "artifacts")
