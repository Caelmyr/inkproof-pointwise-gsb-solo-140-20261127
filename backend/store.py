from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import sqlite3
import tempfile
import uuid

from .models import Asset, DEFAULT_INKS, DEFAULT_PAPER, PressError, MAX_UPLOAD_BYTES, read_inks, read_paper, trimmed
from .raster import load_rgba, normalize_image, pil_bytes, thumbnail_png
from .zones import read_zones

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    note TEXT NOT NULL,
    inks TEXT NOT NULL,
    paper TEXT NOT NULL,
    zones TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    demo INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    title TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    format TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    image_hash TEXT NOT NULL,
    thumbnail_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source_size INTEGER NOT NULL,
    parent_run TEXT REFERENCES runs(id),
    metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    operation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    settings TEXT NOT NULL,
    input_ids TEXT NOT NULL,
    summary TEXT NOT NULL,
    rows TEXT NOT NULL,
    warnings TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS outputs (
    run_id TEXT NOT NULL REFERENCES runs(id),
    key TEXT NOT NULL,
    label TEXT NOT NULL,
    mime TEXT NOT NULL,
    suffix TEXT NOT NULL,
    blob TEXT NOT NULL,
    role TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    position INTEGER NOT NULL,
    UNIQUE(run_id, key)
);
CREATE TABLE IF NOT EXISTS mix_sheets (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    sheet TEXT NOT NULL,
    state TEXT NOT NULL,
    asset_id TEXT,
    measured REAL,
    difference REAL,
    confirmed_at TEXT
);
CREATE INDEX IF NOT EXISTS assets_project on assets(project_id, created_at DESC);
CREATE INDEX IF NOT EXISTS runs_project on runs(project_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS one_demo on projects(demo) WHERE demo = 1;
"""
IDENTITY = re.compile(r"[a-f0-9]{32}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def identity():
    return uuid.uuid4().hex


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class PressStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.blobs = self.directory / "objects"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "press.sqlite"
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self, *, write=False):
        conn = sqlite3.connect(self.database, timeout=8, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write:
                conn.commit()
        except BaseException:
            if write:
                conn.rollback()
            raise
        finally:
            conn.close()

    def blob_path(self, digest):
        if not SHA.fullmatch(digest):
            raise RuntimeError("无效对象指纹")
        return self.blobs / digest[:2] / digest[2:]

    def deposit_blob(self, data):
        digest = sha256(data).hexdigest()
        destination = self.blob_path(digest)
        if destination.is_file():
            return digest
        destination.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, prefix=".part-") as target:
            partial = Path(target.name)
            try:
                target.write(data)
                target.flush()
                os.fsync(target.fileno())
                os.replace(partial, destination)
            finally:
                partial.unlink(missing_ok=True)
        return digest

    def read_blob(self, digest):
        path = self.blob_path(digest)
        if not path.is_file():
            raise PressError("存档缺少图像对象。", 410)
        return path

    @staticmethod
    def _project(row):
        return {
            "id": row["id"],
            "title": row["title"],
            "note": row["note"],
            "inks": read_inks(json.loads(row["inks"])),
            "paper": read_paper(json.loads(row["paper"])),
            "zones": read_zones(json.loads(row["zones"])),
            "version": row["version"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
            "demo": bool(row["demo"]),
        }

    @staticmethod
    def public_project(project):
        return {
            **project,
            "inks": [ink.public() for ink in project["inks"]],
            "paper": project["paper"].public(),
            "zones": [zone.public() for zone in project["zones"]],
        }

    @staticmethod
    def _get_project(conn, project_id):
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            raise PressError("这里没有这个作业。", 404)
        return row

    def project(self, project_id):
        with self.connection() as conn:
            return self._project(self._get_project(conn, project_id))

    def list_projects(self):
        statement = """
        SELECT p.*, (SELECT count(*) FROM assets WHERE project_id = p.id) AS asset_count,
            (SELECT count(*) FROM runs WHERE project_id = p.id) AS run_count
        FROM projects p
        ORDER BY p.updated_at DESC, p.id
        LIMIT 100
        """
        with self.connection() as conn:
            return [
                {
                    **self.public_project(self._project(row)),
                    "assetCount": row["asset_count"],
                    "runCount": row["run_count"],
                }
                for row in conn.execute(statement)
            ]

    def _create_project(self, conn, title, *, note="", inks=DEFAULT_INKS, paper=DEFAULT_PAPER, zones=(), demo=False):
        project_id = identity()
        stamp = utc()
        conn.execute(
            "INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                project_id,
                title,
                note,
                encode([ink.public() for ink in inks]),
                encode(paper.public()),
                encode([zone.public() for zone in zones]),
                1,
                stamp,
                stamp,
                int(demo),
            ),
        )
        return project_id

    def create_project(self, title, note=""):
        with self.connection(write=True) as conn:
            project_id = self._create_project(
                conn, trimmed(title, "作业名称", 60), note=trimmed(note, "备注", 600, required=False)
            )
        return self.project(project_id)

    def configure(self, project_id, data):
        with self.connection(write=True) as conn:
            old = self._project(self._get_project(conn, project_id))
            if data.get("version") != old["version"] or isinstance(data.get("version"), bool):
                raise PressError("作业已在别处更新。重新打开作业后保存。", 409)
            title = trimmed(data.get("title", old["title"]), "作业名称", 60)
            note = trimmed(data.get("note", old["note"]), "备注", 600, required=False)
            inks = read_inks(data["inks"]) if "inks" in data else old["inks"]
            paper = read_paper(data["paper"]) if "paper" in data else old["paper"]
            zones = read_zones(data["zones"]) if "zones" in data else old["zones"]
            conn.execute(
                """UPDATE projects SET title=?, note=?, inks=?, paper=?, zones=?,
                    version=version+1, updated_at=? WHERE id=?""",
                (
                    title,
                    note,
                    encode([ink.public() for ink in inks]),
                    encode(paper.public()),
                    encode([zone.public() for zone in zones]),
                    utc(),
                    project_id,
                ),
            )
            return self._project(self._get_project(conn, project_id))

    def _prepare_asset(self, project_id, title, raw, parent_run=None):
        title = trimmed(title, "图片名称", 100)
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            raise PressError("静态图片大小限 24 MiB。", 413)
        image, file_format, metadata = normalize_image(raw)
        source = self.deposit_blob(raw)
        normalized = self.deposit_blob(pil_bytes(image))
        preview = self.deposit_blob(thumbnail_png(image))
        return Asset(
            identity(),
            project_id,
            title,
            image.width,
            image.height,
            file_format,
            source,
            normalized,
            preview,
            utc(),
            len(raw),
            metadata,
            parent_run,
        )

    @staticmethod
    def _insert_asset(conn, asset):
        conn.execute(
            """INSERT INTO assets (id, project_id, title, width, height, format, source_hash, image_hash,
                thumbnail_hash, created_at, source_size, parent_run, metadata) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                asset.id, asset.project_id, asset.title, asset.width, asset.height, asset.format,
                asset.source_hash, asset.image_hash, asset.thumbnail_hash, asset.created_at,
                asset.source_size, asset.parent_run, encode(asset.metadata),
            ),
        )
        conn.execute("UPDATE projects SET updated_at=? WHERE id=?", (utc(), asset.project_id))

    def import_asset(self, project_id, title, raw):
        self.project(project_id)
        asset = self._prepare_asset(project_id, title, raw)
        with self.connection(write=True) as conn:
            self._insert_asset(conn, asset)
        return asset

    @staticmethod
    def _asset(row, asset_id):
        if row is None:
            raise PressError(f"未找到这张图片（{asset_id[:8]}）。", 404)
        values = dict(row)
        return Asset.from_row({key: value for key, value in values.items() if key != "metadata"}, json.loads(values["metadata"]))

    def get_asset(self, asset_id, *, project_id=None):
        if not isinstance(asset_id, str) or not IDENTITY.fullmatch(asset_id):
            raise PressError("图号无效。", 404)
        with self.connection() as conn:
            if project_id is None:
                row = conn.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
            else:
                row = conn.execute("SELECT * FROM assets WHERE id=? AND project_id=?", (asset_id, project_id)).fetchone()
            return self._asset(row, asset_id)

    def assets(self, project_id):
        with self.connection() as conn:
            self._get_project(conn, project_id)
            rows = conn.execute("SELECT * FROM assets WHERE project_id=? ORDER BY created_at DESC, id", (project_id,))
            return [self._asset(row, row["id"]) for row in rows]

    def load_array(self, asset):
        return load_rgba(self.read_blob(asset.image_hash))

    def add_run(self, project, operation, inputs, settings, result):
        result.validate()
        stored_id = identity()
        serialized_summary = encode(result.summary)
        serialized_table = encode(result.table)
        serialized_warnings = encode(result.warnings)
        saved_outputs = [
            (
                stored_id, output.key, output.label, output.mime, output.suffix, self.deposit_blob(output.content),
                output.role, output.width, output.height, index,
            )
            for index, output in enumerate(result.outputs)
        ]
        with self.connection(write=True) as conn:
            conn.execute(
                """INSERT INTO runs
                (id,project_id,operation,created_at,snapshot,settings,input_ids,summary,rows,warnings)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    stored_id, project["id"], operation, utc(), encode(self.public_project(project)),
                    encode(settings), encode(inputs), serialized_summary, serialized_table, serialized_warnings,
                ),
            )
            conn.executemany(
                "INSERT INTO outputs VALUES (?,?,?,?,?,?,?,?,?,?)",
                saved_outputs,
            )
            if result.sheet is not None:
                conn.execute(
                    "INSERT INTO mix_sheets (run_id, sheet, state) VALUES (?,?,?)",
                    (stored_id, encode(result.sheet), "pending" if result.sheet.get("feasible") else "none"),
                )
            conn.execute("UPDATE projects SET updated_at=? WHERE id=?", (utc(), project["id"]))
        return self.get_run(stored_id)

    @staticmethod
    def _output(row):
        return {
            "key": row["key"],
            "label": row["label"],
            "mime": row["mime"],
            "role": row["role"],
            "width": row["width"],
            "height": row["height"],
            "sha256": row["blob"],
            "href": f"/api/runs/{row['run_id']}/outputs/{row['key']}",
            "file": f"{row['key']}.{row['suffix']}",
        }

    def _run(self, row, outputs, sheet=None):
        record = {
            "id": row["id"],
            "projectId": row["project_id"],
            "operation": row["operation"],
            "createdAt": row["created_at"],
            "snapshot": json.loads(row["snapshot"]),
            "settings": json.loads(row["settings"]),
            "inputIds": json.loads(row["input_ids"]),
            "summary": json.loads(row["summary"]),
            "table": json.loads(row["rows"]),
            "warnings": json.loads(row["warnings"]),
            "note": row["note"],
            "pinned": bool(row["pinned"]),
            "outputs": [self._output(output) for output in outputs],
        }
        if sheet is not None:
            record["mixSheet"] = {
                **json.loads(sheet["sheet"]),
                "state": sheet["state"],
                "assetId": sheet["asset_id"],
                "measured": sheet["measured"],
                "difference": sheet["difference"],
                "confirmedAt": sheet["confirmed_at"],
            }
        return record

    @staticmethod
    def _get_run(conn, run_id):
        row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise PressError("未找到这次试样。", 404)
        return row

    def get_run(self, run_id):
        with self.connection() as conn:
            row = self._get_run(conn, run_id)
            outputs = conn.execute("SELECT * FROM outputs WHERE run_id=? ORDER BY position", (run_id,))
            sheet = conn.execute("SELECT * FROM mix_sheets WHERE run_id=?", (run_id,)).fetchone()
            return self._run(row, outputs, sheet)

    def runs(self, project_id):
        query = """
        SELECT r.id, r.operation, r.created_at, r.note, r.pinned, o.key primary_key
        FROM runs r JOIN outputs o ON o.run_id = r.id AND o.role = 'primary'
        WHERE r.project_id = ?
        ORDER BY r.pinned DESC, r.created_at DESC, r.id
        LIMIT 80
        """
        with self.connection() as conn:
            self._get_project(conn, project_id)
            return [
                {
                    "id": row["id"],
                    "operation": row["operation"],
                    "createdAt": row["created_at"],
                    "note": row["note"],
                    "pinned": bool(row["pinned"]),
                    "preview": f"/api/runs/{row['id']}/outputs/{row['primary_key']}",
                }
                for row in conn.execute(query, (project_id,))
            ]

    def note_run(self, run_id, *, note=None, pinned=None):
        with self.connection(write=True) as conn:
            row = self._get_run(conn, run_id)
            note = row["note"] if note is None else trimmed(note, "试样备注", 400, required=False)
            if pinned is not None and not isinstance(pinned, bool):
                raise PressError("置顶须为开关。")
            pinned = row["pinned"] if pinned is None else int(pinned)
            conn.execute("UPDATE runs SET note=?, pinned=? WHERE id=?", (note, pinned, run_id))
        return self.get_run(run_id)

    def record_mix_verdict(self, run_id, asset_id, measured, difference, state, label):
        with self.connection(write=True) as conn:
            row = conn.execute("SELECT run_id FROM mix_sheets WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise PressError("这张留样没有混色设定单。", 404)
            conn.execute(
                "UPDATE mix_sheets SET state=?, asset_id=?, measured=?, difference=?, confirmed_at=? WHERE run_id=?",
                (state, asset_id, measured, difference, utc(), run_id),
            )
            run_row = self._get_run(conn, run_id)
            summary = json.loads(run_row["summary"])
            summary["状态"] = label
            conn.execute("UPDATE runs SET summary=? WHERE id=?", (encode(summary), run_id))
        return self.get_run(run_id)

    def get_output(self, run_id, key):
        with self.connection() as conn:
            self._get_run(conn, run_id)
            row = conn.execute("SELECT * FROM outputs WHERE run_id=? AND key=?", (run_id, key)).fetchone()
            if row is None:
                raise PressError("未找到这项输出。", 404)
            return dict(row)

    def adopt_output(self, run_id, key, title):
        output = self.get_output(run_id, key)
        if output["mime"] not in {"image/png", "image/jpeg"}:
            raise PressError("只能把图像输出收为下一项的原稿。")
        run = self.get_run(run_id)
        asset = self._prepare_asset(
            run["projectId"], title or output["label"], self.read_blob(output["blob"]).read_bytes(), run_id
        )
        asset.metadata["outputKey"] = key
        asset.metadata["operation"] = run["operation"]
        with self.connection(write=True) as conn:
            self._insert_asset(conn, asset)
        return asset

    def seed_demo(self, spec_path):
        with self.connection() as conn:
            row = conn.execute("SELECT id FROM projects WHERE demo=1").fetchone()
            if row:
                return row["id"]
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        with self.connection(write=True) as conn:
            row = conn.execute("SELECT id FROM projects WHERE demo=1").fetchone()
            if row:
                return row["id"]
            demo = self._create_project(
                conn,
                spec["title"],
                note=spec["note"],
                inks=read_inks(spec["inks"]),
                paper=read_paper(spec["paper"]),
                zones=read_zones(spec["zones"]),
                demo=True,
            )
            for item in spec["assets"]:
                self._insert_asset(conn, self._prepare_asset(demo, item["title"], (spec_path.parent / item["file"]).read_bytes()))
            return demo
