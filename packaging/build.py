"""Prepare a release on this computer. Nothing is uploaded, and nothing old is overwritten.

    python packaging/build.py                source ZIP
    python packaging/build.py --windows      ZIP that also holds the frozen runtime
    python packaging/build.py --repository   clean folder, ready to become a repository
    python packaging/build.py --manifest     checksums of everything made for this version

Results go to releases/VERSION/. Files come from the list in packaging/inventory.py, and
every result is inspected before it gets its final name. A result that fails is not kept.
"""

import hashlib, importlib.metadata, json, os, re, shutil, sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "packaging")]
import inspect_release  # noqa: E402
import inventory  # noqa: E402
import licences  # noqa: E402
from dsl.schema import VERSION  # noqa: E402

NAME = "HyperCut-AI-Studio"
OUT = BASE / "releases" / VERSION
MODEL_NOTICES = "RIFE-LICENSE.txt YOLOX-LICENSE.txt U2NET-LICENSE.txt WHISPER-LICENSE.txt".split()


def refresh():
    """Files that are derived from the program itself."""
    from interfaces.api_server import app

    text = json.dumps(app.openapi(), indent=2)
    path = BASE / "interfaces/openapi.json"
    if path.read_text(encoding="utf8") != text:
        path.write_text(text, encoding="utf8", newline="\n")
    if (BASE / ".gitignore").read_text(encoding="utf8") != inventory.gitignore():
        raise SystemExit("Run python packaging/inventory.py --gitignore first")


def approve(target):
    """Stop unless the finished result passes the same inspection that anyone can run."""
    report = inspect_release.inspect(target)
    for row in report["findings"]:
        if row["level"] == "error":
            print(f"{row['check']}: {row.get('file', '')} {row['message']}")
    if not report["passed"]:
        raise SystemExit(f"{Path(target).name} did not pass the inspection and was not released")
    return report


def fresh(path):
    if path.exists():
        raise SystemExit(f"{path} exists. Raise VERSION in dsl/schema.py, or move the old one away")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def source_files():
    files, out = inventory.collect(BASE)
    for name, why in out:
        print(f"left out: {name} ({why})")
    return files


def notices():
    """Licence texts of everything the frozen runtime contains."""
    files = {}
    for name in MODEL_NOTICES:
        path = BASE / "build/models" / name
        if not path.is_file():
            raise SystemExit(f"Run python packaging/models.py first. {name} is missing")
        files["notices/" + name] = path
    data = json.loads(licences.SAVED.read_text(encoding="utf8"))
    bare = []
    for row in data["packages"]:
        if not row["bundled"] and row["name"] != "pyinstaller":
            continue
        dist = importlib.metadata.distribution(row["name"])
        label = f"{row['name'].replace('-', '_')}-{row['version']}"
        found = 0
        for f in dist.files or []:
            path = Path(dist.locate_file(f))
            text = f.name.lower()
            named = text.startswith(("license", "licence", "copying", "notice", "thirdparty", "authors"))
            if named and path.is_file() and path.suffix.lower() not in (".py", ".pyc", ".xml", ".js"):
                files[f"notices/{label}/{'/'.join(p for p in f.parts if p != '..')}"] = path
                found += 1
        if not found:
            bare.append(f"{row['name']} {row['version']}: {row['licence']}")
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.is_file():
        files["notices/Python.txt"] = python
    return files, bare


def lifted(text):
    """A page from docs/ that also stands at the top of the archive, with links that still lead on."""

    def follow(m):
        link = m[2]
        return m[1] + (link[3:] if link.startswith("../") else "docs/" + link)

    return re.sub(r"(\]\()(?!https?:|#|mailto:)([^)\s]+)", follow, text)


def archive(windows=False):
    refresh()
    files = source_files()
    extra = {}
    if windows:
        runtime = BASE / f"build/windows-{VERSION}/HyperCut"
        if not (runtime / "HyperCut.exe").is_file():
            raise SystemExit("Run packaging/windows.ps1 first")
        for path in runtime.rglob("*"):
            if path.is_file():
                files["runtime/" + path.relative_to(runtime).as_posix()] = path
        more, bare = notices()
        files.update(more)
        for name in ("AI_OPERATOR_PROMPT.md", "AI_QUICK_CONNECT.md"):
            extra[name] = lifted((BASE / "docs" / name).read_text(encoding="utf8"))
        extra["notices/README.txt"] = (
            "Licence texts of the software inside runtime/. See also THIRD_PARTY.md.\n"
            "These packages state a licence but ship no licence text:\n" + "\n".join(bare) + "\n"
        )
    out = fresh(OUT / f"{NAME}-{VERSION}-{'windows-x64' if windows else 'source'}.zip")
    part = out.with_suffix(".unchecked.zip")
    with ZipFile(part, "w", ZIP_DEFLATED, compresslevel=2 if windows else 9) as z:
        for name, path in sorted(files.items()):
            z.write(path, f"{NAME}/{name}")
            if name == "start.sh":
                z.filelist[-1].external_attr = 0o100755 << 16
                z.filelist[-1].create_system = 3
        for name, text in extra.items():
            z.writestr(f"{NAME}/{name}", text)
    try:
        report = approve(part)
    except SystemExit:
        part.unlink()
        raise
    os.replace(part, out)
    Path(str(out) + ".sha256").write_text(f"{digest(out)}  {out.name}\n", newline="\n")
    print(f"{out} {report['files']} files, {out.stat().st_size / 1e6:.1f} MB")
    return out


def repository():
    """A folder with only the listed files. Nothing links back to this project."""
    refresh()
    out = fresh(OUT / f"{NAME}-repository")
    part = out.with_name(out.name + ".unchecked")
    if part.exists():
        raise SystemExit(f"{part} is left from an earlier attempt. Look at it and remove it")
    for name, path in source_files().items():
        dest = part / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    approve(part)
    os.replace(part, out)
    print(f"{out} {sum(p.is_file() for p in out.rglob('*'))} files")
    return out


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    """What belongs to this version, with sizes and checksums."""
    rows = []
    for path in sorted(OUT.iterdir()):
        if path.suffix == ".sha256" or path.name in ("MANIFEST.json", "SHA256SUMS"):
            continue
        if path.is_dir():
            files = {p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file() and ".git" not in p.parts}
            rows.append(dict(name=path.name, kind="folder", files=len(files), sha256=files))
        else:
            rows.append(dict(name=path.name, kind="file", bytes=path.stat().st_size, sha256=digest(path)))
    data = dict(name=NAME, version=VERSION, published=False, licence="not chosen yet", items=rows)
    (OUT / "MANIFEST.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf8", newline="\n")
    lines = [f"{r['sha256']}  {r['name']}" for r in rows if r["kind"] == "file"]
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n", newline="\n")
    print(f"{OUT / 'MANIFEST.json'} {len(rows)} items")


def main(args):
    known = {"--windows": lambda: archive(True), "--repository": repository, "--manifest": manifest, "--source": archive}
    if set(args) - set(known):
        raise SystemExit(__doc__)
    for a in args or ["--source"]:
        known[a]()


if __name__ == "__main__":
    main(sys.argv[1:])
