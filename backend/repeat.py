from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .models import PressError, choose, mapping, read_inks, read_paper
from .zones import read_zones


@dataclass(frozen=True)
class ManifestEntry:
    key: str
    role: str
    fingerprint: str
    format: str
    size: tuple

    @classmethod
    def from_output(cls, output):
        return cls(
            output["key"],
            output["role"],
            output["sha256"],
            output["mime"],
            (output["width"], output["height"]),
        )


def snapshot_configuration(store, run):
    snapshot = mapping(run.get("snapshot"), "留样参数")
    if snapshot.get("id") != run["projectId"] or not isinstance(snapshot.get("version"), int):
        raise PressError("留样没有可复用的工单设置。", 409)
    return {
        "id": run["projectId"],
        "title": snapshot["title"],
        "note": snapshot["note"],
        "inks": read_inks(snapshot["inks"]),
        "paper": read_paper(snapshot["paper"]),
        "zones": read_zones(snapshot.get("zones", [])),
        "version": snapshot["version"],
        "createdAt": snapshot["createdAt"],
        "updatedAt": snapshot["updatedAt"],
        "demo": bool(snapshot.get("demo")),
    }


def digest_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(256 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_object(store, hash_expected, caption):
    file = store.read_blob(hash_expected)
    if digest_file(file) != hash_expected:
        raise PressError(f"保存在工作单的「{caption}」内容与校验值不符。", 409)


def verify_inputs(store, run):
    order = run["projectId"]
    provenance = []
    for asset_id in run["inputIds"]:
        placement = store.get_asset(asset_id, project_id=order)
        verify_object(store, placement.image_hash, placement.title)
        provenance.append({
            "id": placement.id,
            "workingSha256": placement.image_hash,
            "originalSha256": placement.source_hash,
            "size": [placement.width, placement.height],
        })
    return provenance


def compare_outputs(previous, fresh):
    old = {entry["key"]: ManifestEntry.from_output(entry) for entry in previous}
    new = {entry["key"]: ManifestEntry.from_output(entry) for entry in fresh}
    differences = []
    for name in sorted(old.keys() | new.keys()):
        a, b = old.get(name), new.get(name)
        content_same = a is not None and b is not None and a.fingerprint == b.fingerprint
        if a is None:
            description = "新增文件"
        elif b is None:
            description = "此次省略"
        elif a.format != b.format or a.size != b.size:
            description = "文件格式或尺寸变化"
        elif a.fingerprint != b.fingerprint:
            description = "内容变化"
        else:
            description = "一致"
        differences.append({
            "key": name,
            "kind": (b or a).role,
            "status": description,
            "match": content_same,
            "original": a.fingerprint if a else None,
            "repeated": b.fingerprint if b else None,
        })
    return differences


def repeat_request(store, source_id, body, action):
    origin = store.get_run(source_id)
    basis = choose(body.get("basis", "snapshot"), {"snapshot", "current"}, "复作工单设置")
    keep = store.project(origin["projectId"])
    if basis == "snapshot":
        use = snapshot_configuration(store, origin)
    else:
        use = keep
    material = verify_inputs(store, origin)
    new = action(
        origin["operation"],
        use,
        {"version": use["version"], "inputs": origin["inputIds"], "settings": origin["settings"]},
    )
    checks = compare_outputs(origin["outputs"], new["outputs"])
    return {
        "repeatOf": source_id,
        "basis": basis,
        "snapshotVersion": origin["snapshot"]["version"],
        "usedVersion": use["version"],
        "usingOriginalConfiguration": basis == "snapshot" or keep["version"] == origin["snapshot"]["version"],
        "material": material,
        "comparison": checks,
        "run": new,
    }
