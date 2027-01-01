"""Ordered JSON deltas and recoverable publication for a single locked workspace."""

import json
from pathlib import Path
from copy import deepcopy
from .model import safe
from .store import replace


def delta(current, target):
    if not isinstance(current, dict) or not isinstance(target, dict):
        return {"replace": target}
    updates = {
        k: delta(current.get(k), v)
        for k, v in target.items()
        if k not in current
        or v != current[k]
        or (isinstance(v, dict) and json.dumps(v) != json.dumps(current[k]))
    }
    patch = {"updates": updates}
    if list(current) != list(target):
        patch["order"] = list(target)
    return patch


def revision(current, target):
    return {"delta_v1": delta(current, target)}


def apply_delta(current, patch):
    if "replace" in patch:
        return deepcopy(patch["replace"])
    result = dict(current)
    for k, v in patch["updates"].items():
        result[k] = apply_delta(current.get(k), v)
    return {k: result[k] for k in patch.get("order", result)}


def restore(current, item):
    if "delta_v1" not in item:
        return deepcopy(item)
    return apply_delta(current, item["delta_v1"])


def recover(root: Path):
    stage = root / ".publish"
    if not stage.exists():
        return
    # The transaction directory becomes visible only after all files are ready.
    manifest = stage / "manifest.json"
    if manifest.is_file():
        for entry in json.loads(manifest.read_text(encoding="utf8")):
            dest = safe(root, entry)
            if dest != root / "project.hcut" and dest.parent not in [
                root / "out",
                root / "proxies",
                root / "fonts",
            ]:
                raise ValueError("Invalid publication destination")
            src = safe(stage, entry)
            if src.is_file():
                replace(src, dest)
        manifest.unlink()
    for folder in ("out", "proxies", "fonts"):
        if (stage / folder).is_dir():
            (stage / folder).rmdir()
    if stage.exists():
        stage.rmdir()


def publish(root, tmp, files):
    if len(files) == 1:
        dest, path = next(iter(files.items()))
        replace(path, dest)
        return
    stage = tmp / "ready"
    stage.mkdir()
    entries = []
    for dest, path in files.items():
        entry = dest.relative_to(root).as_posix()
        target = stage / entry
        target.parent.mkdir(exist_ok=True)
        replace(path, target)
        entries.append(entry)
    (stage / "manifest.json").write_text(json.dumps(entries), encoding="utf8")
    replace(stage, root / ".publish")
    recover(root)
