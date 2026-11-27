from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
import os

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from .catalog import CATEGORIES, TOOLS, TOOLS_LIST
from .handover import TOTAL_ARCHIVE_LIMIT, handover_export, import_order, write_summary
from .repeat import repeat_request
from .models import Job, MAX_UPLOAD_BYTES, NamedRaster, PressError, distinct_ids, flag, mapping, trimmed
from .store import PressStore

ROOT = Path(__file__).resolve().parent.parent
MAX_ACTIVE_PIXELS = 7_500_000
HTTP_FORMATS = {
    "PNG": ("image/png", "png"),
    "JPEG": ("image/jpeg", "jpg"),
    "TIFF": ("image/tiff", "tif"),
    "WEBP": ("image/webp", "webp"),
    "BMP": ("image/bmp", "bmp"),
}


def read_payload():
    if not request.is_json:
        raise PressError("请提交 JSON 设置。", 415)
    return mapping(request.get_json(), "操作设置")


def stable_file_name(name, extension):
    suffix = "." + extension
    clean = name.replace("/", "_").replace("\\", "_").strip(" .")
    if not clean:
        clean = "inkproof"
    if clean.lower().endswith(suffix):
        return clean
    if "." in clean and clean.rsplit(".", 1)[-1].lower() in {"jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "zip"}:
        clean = clean.rsplit(".", 1)[0]
    return clean + suffix


def note_upload(default):
    return request.form.get("title", "").strip() or default


def valid_object_id(value):
    import re
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise PressError("没有该记录。", 404)
    return value


def split_subject(path_data, output_path):
    chosen = request.args.get("download") == "1"
    return send_file(
        output_path, mimetype=path_data["mime"], as_attachment=chosen,
        download_name=stable_file_name(path_data["label"], path_data["suffix"]),
        conditional=True, etag=path_data["blob"], max_age=3600,
    )


def run_tool(store, operation, order, values, data_dir):
    tool = TOOLS.get(operation)
    if tool is None:
        raise PressError("未找到此工具。", 404)
    input_ids = distinct_ids(values.get("inputs", []), "输入图", tool.inputs_min, tool.inputs_max)
    tool.check_count(len(input_ids))
    version = values.get("version")
    if version is not None and (isinstance(version, bool) or version != order["version"]):
        raise PressError("当前工单设置已变化。重新打开后试样。", 409)
    raw_settings = values.get("settings", {})
    if operation == "retouch" and isinstance(raw_settings, dict):
        dual_modes = {"routes", "route", "bridge", "crossing", "dual-route", "dual",
                      "bridge-channel", "ink-white", "connect", "two-lines", "reroute", "lines"}
        if raw_settings.get("mode") in dual_modes:
            raw_settings = {**raw_settings, "mode": "dual"}
    settings = tool.parse(raw_settings)
    assets = [store.get_asset(asset_id, project_id=order["id"]) for asset_id in input_ids]
    total = sum(asset.width * asset.height for asset in assets)
    if total > MAX_ACTIVE_PIXELS:
        raise PressError("本次所选图片超过 750 万工作像素。减少同时操作的图数。", 413)
    inputs = [NamedRaster(asset.title, store.load_array(asset), asset) for asset in assets]
    job = Job(order, operation, inputs, settings, data_dir)
    task_result = tool.work(job)
    return store.add_run(order, tool.key, input_ids, settings, task_result)


def add_http_headers(result):
    result.headers["X-Content-Type-Options"] = "nosniff"
    result.headers["Referrer-Policy"] = "same-origin"
    if request.path.startswith("/api") and not result.mimetype.startswith(("image/", "application/zip")):
        result.headers["Cache-Control"] = "no-store"
    return result


def create_app(data_dir=None, *, seed=True):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = TOTAL_ARCHIVE_LIMIT + 256 * 1024
    app.config["MAX_FORM_PARTS"] = 12
    app.config["MAX_FORM_MEMORY_SIZE"] = 520_000
    app.config["JSON_SORT_KEYS"] = False
    app.json.sort_keys = False
    app.json.ensure_ascii = False
    selected = data_dir if data_dir is not None else os.environ.get("INKPROOF_DATA", str(ROOT / "data"))
    local_dir = Path(selected).resolve()
    store = PressStore(local_dir)
    if seed:
        store.seed_demo(ROOT / "demo" / "demo.json")
    app.extensions["press_store"] = store
    app.after_request(add_http_headers)
    work_slots = BoundedSemaphore(2)

    @app.errorhandler(PressError)
    def press_error(error):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(HTTPException)
    def http_error(error):
        text = {
            400: "请求或 JSON 格式不正确。",
            404: "这里没有指定的资源。",
            405: "操作方式不适用于这项资源。",
            413: "上传资料超过限额。",
        }.get(error.code, "此请求无法处理。")
        return jsonify(error=text), error.code

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "static", "index.html", max_age=0)

    @app.get("/static/<path:filename>")
    def static_asset(filename):
        return send_from_directory(ROOT / "static", filename, max_age=0)

    @app.get("/api/health")
    def health():
        with store.connection() as connection:
            connection.execute("SELECT 1").fetchone()
        return jsonify(status="ready", name="inkproof", operations=len(TOOLS))

    @app.get("/api/tools")
    def tools():
        return jsonify(categories=CATEGORIES, tools=[tool.public() for tool in TOOLS_LIST])

    @app.get("/api/projects")
    def list_projects():
        return jsonify(projects=store.list_projects())

    @app.post("/api/projects")
    def create_project():
        data = read_payload()
        project = store.create_project(data.get("title"), data.get("note", ""))
        return jsonify(project=store.public_project(project)), 201

    @app.get("/api/projects/<project_id>")
    def get_project(project_id):
        project_id = valid_object_id(project_id)
        project = store.public_project(store.project(project_id))
        project["assets"] = [asset.public() for asset in store.assets(project_id)]
        project["runs"] = store.runs(project_id)
        return jsonify(project=project)

    @app.patch("/api/projects/<project_id>")
    def configure_project(project_id):
        project = store.configure(valid_object_id(project_id), read_payload())
        return jsonify(project=store.public_project(project))

    @app.get("/api/projects/<project_id>/summary")
    def project_summary(project_id):
        return jsonify(write_summary(store, valid_object_id(project_id)))

    @app.post("/api/projects/<project_id>/assets")
    def upload_asset(project_id):
        project_id = valid_object_id(project_id)
        if request.content_length and request.content_length > MAX_UPLOAD_BYTES + 64 * 1024:
            raise PressError("导入图片不可超过 24 MiB。", 413)
        source = request.files.get("image")
        if source is None or not source.filename:
            raise PressError("请选择一张静态原稿。")
        name = Path(source.filename.replace("\\", "/")).stem[:100]
        raw = source.stream.read(MAX_UPLOAD_BYTES + 1)
        asset = store.import_asset(project_id, note_upload(name or "导入原稿"), raw)
        return jsonify(asset=asset.public()), 201

    @app.get("/api/assets/<asset_id>/<view>")
    def asset_image(asset_id, view):
        asset = store.get_asset(valid_object_id(asset_id))
        if view == "image":
            file_key, mime, extension = asset.image_hash, "image/png", "png"
        elif view == "thumb":
            file_key, mime, extension = asset.thumbnail_hash, "image/png", "png"
        elif view == "source":
            mime, extension = HTTP_FORMATS[asset.format]
            file_key = asset.source_hash
        else:
            raise PressError("未找到该图像表示。", 404)
        force_download = view == "source" or request.args.get("download") == "1"
        return send_file(
            store.read_blob(file_key), mimetype=mime, as_attachment=force_download,
            download_name=stable_file_name(asset.title, extension), conditional=True, etag=file_key, max_age=3600,
        )

    @app.post("/api/projects/<project_id>/run/<operation>")
    def start_run(project_id, operation):
        data = read_payload()
        order = store.project(valid_object_id(project_id))
        if not work_slots.acquire(blocking=False):
            raise PressError("另两项图像处理正在运行。请等其中一项完成再试。", 429)
        try:
            result = run_tool(store, operation, order, data, local_dir)
        finally:
            work_slots.release()
        return jsonify(run=result), 201

    @app.get("/api/runs/<run_id>")
    def get_run(run_id):
        return jsonify(run=store.get_run(valid_object_id(run_id)))

    @app.patch("/api/runs/<run_id>")
    def note_result(run_id):
        data = read_payload()
        run = store.note_run(valid_object_id(run_id), note=data.get("note"), pinned=data.get("pinned"))
        return jsonify(run=run)

    @app.post("/api/runs/<run_id>/repeat")
    def repeat_run(run_id):
        run_id = valid_object_id(run_id)
        body = read_payload()
        if not work_slots.acquire(blocking=False):
            raise PressError("另两项图像处理正在运行。请稍后再复作。", 429)
        try:
            def execute(operation, project, data):
                return run_tool(store, operation, project, data, local_dir)
            result = repeat_request(store, run_id, body, execute)
        finally:
            work_slots.release()
        return jsonify(result), 201

    @app.get("/api/runs/<run_id>/outputs/<key>")
    def run_output(run_id, key):
        output = store.get_output(valid_object_id(run_id), key)
        return split_subject(output, store.read_blob(output["blob"]))

    @app.post("/api/runs/<run_id>/outputs/<key>/adopt")
    def adopt_result(run_id, key):
        data = read_payload()
        title = trimmed(data.get("title", ""), "入库图名", 100, required=False)
        output = store.adopt_output(valid_object_id(run_id), key, title)
        return jsonify(asset=output.public()), 201

    @app.post("/api/projects/<project_id>/handover")
    def export_order(project_id):
        project_id = valid_object_id(project_id)
        data = read_payload()
        runs = data.get("runIds")
        if runs is not None and not isinstance(runs, list):
            raise PressError("试样目录应为数组。")
        source = flag(data.get("includeOriginals", True), "打包原稿")
        binary = handover_export(store, project_id, runs, source)
        order = store.project(project_id)
        return send_file(BytesIO(binary), mimetype="application/zip", as_attachment=True, download_name=stable_file_name(order["title"], "zip"))

    @app.post("/api/projects/from-package")
    def restore_order():
        source = request.files.get("package")
        if source is None or not source.filename:
            raise PressError("请选择交接 ZIP。")
        raw = source.stream.read(TOTAL_ARCHIVE_LIMIT + 1)
        order, assets, previews = import_order(store, raw, request.form.get("title", ""))
        return jsonify(project=store.public_project(order), materials=assets, previews=previews), 201

    return app
