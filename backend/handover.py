from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import posixpath
from zipfile import BadZipFile, ZipFile


from .artifacts import write_package
from .models import MAX_UPLOAD_BYTES, PressError, distinct_ids, trimmed
from .store import encode, utc

PACKAGE_FORMAT = "inkproof-work-order/1"
TOTAL_ARCHIVE_LIMIT = 160 * 1024**2
ARCHIVE_MEMBER_LIMIT = 350
ALLOWED_ASSET_EXTENSIONS = {"PNG": "png", "JPEG": "jpg", "TIFF": "tif", "WEBP": "webp", "BMP": "bmp"}


@dataclass
class PackagePart:
    path: str
    sha256: str
    byte_count: int

    @classmethod
    def from_bytes(cls, path, content):
        return cls(path, sha256(content).hexdigest(), len(content))

    def export(self):
        return {"path": self.path, "sha256": self.sha256, "bytes": self.byte_count}


def plan_order(store, project_id, run_ids):
    project = store.project(project_id)
    if run_ids is not None:
        run_ids = distinct_ids(run_ids, "试样目录", 0, 15)
        runs = [store.get_run(run_id) for run_id in run_ids]
    else:
        runs = [store.get_run(run["id"]) for run in store.runs(project_id)[:7]]
    if any(run["projectId"] != project_id for run in runs):
        raise PressError("交接包只包含当前作业的试样。")
    chosen = {asset_id for run in runs for asset_id in run["inputIds"]}
    assets = [asset for asset in store.assets(project_id) if not chosen or asset.id in chosen]
    return project, runs, assets


def handover_export(store, project_id, run_ids, raw_materials):
    project, runs, assets = plan_order(store, project_id, run_ids)
    if not assets:
        raise PressError("当前作业没有可交接的原稿。")
    if len(assets) > 120:
        raise PressError("一次交接限 120 份源图。请挑出所需的试样。", 413)
    assets_list, runs_list, files = [], [], []
    sum_size = 0

    def store_part(path, content):
        nonlocal sum_size
        sum_size += len(content)
        if sum_size > TOTAL_ARCHIVE_LIMIT:
            raise PressError("交接包超过 160 MiB。减少试样或只导出工作图。", 413)
        files.append((path, content))
        return PackagePart.from_bytes(path, content).export()

    for asset in assets:
        chosen = asset.source_hash if raw_materials else asset.image_hash
        ext = ALLOWED_ASSET_EXTENSIONS[asset.format] if raw_materials else "png"
        shipped = store_part(f"assets/{asset.id}.{ext}", store.read_blob(chosen).read_bytes())
        assets_list.append({
            "id": asset.id, "title": asset.title, "sourceArchived": raw_materials, "sourceMetadata": asset.metadata, **shipped,
        })
    for run in runs:
        run_artifacts = []
        for output in run["outputs"]:
            shipped = store_part(f"runs/{run['id']}/{output['file']}", store.read_blob(output["sha256"]).read_bytes())
            run_artifacts.append({
                **shipped, "key": output["key"], "label": output["label"], "mime": output["mime"], "role": output["role"],
                "width": output["width"], "height": output["height"],
            })
        record = {key: value for key, value in run.items() if key not in {"projectId", "outputs"}}
        record["parts"] = run_artifacts
        runs_list.append(record)
    key = {
        "type": PACKAGE_FORMAT, "generatedAt": utc(), "pressOrder": store.public_project(project),
        "materials": assets_list, "runs": runs_list,
    }
    files.insert(0, ("order.json", encode(key).encode("utf-8")))
    if len(files) > ARCHIVE_MEMBER_LIMIT:
        raise PressError("交接包成员超过 350 份。减少纳入的试样。", 413)
    return write_package(files)


def checked_zip_members(archive):
    entries = archive.infolist()
    if len(entries) > ARCHIVE_MEMBER_LIMIT:
        raise PressError("交接包成员数超限。", 413)
    size = 0
    names = set()
    for info in entries:
        name = info.filename
        normalized = posixpath.normpath(name)
        if normalized.startswith(("/", "../")) or normalized != name or "\\" in name or name in names:
            raise PressError("交接包含无效或重复文件路径。")
        size += info.file_size
        if size > TOTAL_ARCHIVE_LIMIT:
            raise PressError("交接包解开后超过 160 MiB。", 413)
        names.add(name)
    if "order.json" not in names:
        raise PressError("交接包缺少作业清单 order.json。")
    return names


def archive_payload(archive, item, names, base):
    if not isinstance(item, dict):
        raise PressError("交接包清单项目无效。")
    path = item.get("path")
    if not isinstance(path, str) or path not in names or not path.startswith(base + "/"):
        raise PressError("清单中的图版或试样文件不存在。")
    content = archive.read(path)
    length = item.get("bytes")
    if length != len(content) or item.get("sha256") != sha256(content).hexdigest():
        raise PressError("交接包内容与清单指纹不一致。")
    return content


def import_order(store, raw, title):
    from .models import read_inks, read_paper, mapping, sequence
    from .zones import read_zones
    if len(raw) > TOTAL_ARCHIVE_LIMIT:
        raise PressError("交接包限 160 MiB。", 413)
    try:
        with ZipFile(BytesIO(raw)) as archive:
            names = checked_zip_members(archive)
            if archive.getinfo("order.json").file_size > 2_000_000:
                raise PressError("交接包清单超过支持大小。")
            contents = mapping(json.loads(archive.read("order.json")), "交接包清单")
            if contents.get("type") != PACKAGE_FORMAT:
                raise PressError("这个文件不是当前版本的印层台交接包。")
            order = mapping(contents.get("pressOrder"), "压印作业")
            release_title = trimmed(title or order.get("title", "交换作业"), "新作业名", 60)
            note = trimmed(order.get("note", ""), "交接备注", 600, required=False)
            inks = read_inks(order.get("inks"))
            paper = read_paper(order.get("paper"))
            zones = read_zones(order.get("zones", []))
            material = sequence(contents.get("materials"), "交接原稿", 1, 120)
            parts = [(trimmed(item.get("title"), "导入图名", 100), archive_payload(archive, item, names, "assets")) for item in material]
            if any(len(data) > MAX_UPLOAD_BYTES for _, data in parts):
                raise PressError("交接包内有原图超过 24 MiB。", 413)
            previews = []
            for run in sequence(contents.get("runs", []), "交接试样", 0, 15):
                run = mapping(run, "交接试样")
                for item in sequence(run.get("parts"), "试样图", 1, 60):
                    content = archive_payload(archive, item, names, "runs")
                    if item.get("role") == "primary" and item.get("mime") in {"image/png", "image/jpeg"}:
                        name = trimmed(item.get("label"), "试样名称", 75)
                        previews.append((f"交接预览 · {name}", content))
    except PressError:
        raise
    except (AttributeError, BadZipFile, KeyError, EOFError, OSError, RuntimeError, TypeError, ValueError):
        raise PressError("交接包损坏或清单无法读取。") from None
    with store.connection(write=True) as conn:
        project_id = store._create_project(conn, release_title, note=note, inks=inks, paper=paper, zones=zones)
        for image_name, content in parts + previews:
            asset = store._prepare_asset(project_id, image_name, content)
            store._insert_asset(conn, asset)
    return store.project(project_id), len(parts), len(previews)


def write_summary(store, project_id):
    project, runs, assets = plan_order(store, project_id, None)
    tracking = []
    for run in runs:
        input_map = [asset.title for asset in assets if asset.id in run["inputIds"]]
        primary = next(item for item in run["outputs"] if item["role"] == "primary")
        tracking.append({
            "id": run["id"],
            "tool": run["operation"],
            "files": len(run["outputs"]),
            "at": run["createdAt"],
            "thumb": primary["href"],
            "materials": input_map,
            "parameters": run["settings"],
            "memo": run["note"],
            "summary": run["summary"],
        })
    return {"project": store.public_project(project), "runs": tracking, "materials": [asset.public() for asset in assets]}
