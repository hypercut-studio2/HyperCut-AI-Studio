"""Look through a release before anyone else can. Nothing is uploaded and nothing is changed.

    python packaging/inspect_release.py                 the files this folder would share
    python packaging/inspect_release.py FOLDER          a clean repository folder
    python packaging/inspect_release.py ARCHIVE.zip     a finished archive
        --max-kb 1000   size limit for one source file
        --json          machine-readable report

The exit code is 0 only when nothing is wrong. A suspected credential is reported by file,
line and kind. Its value is never printed, stored or shortened.
"""

import ast, json, re, stat, sys
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory  # noqa: E402
import licences  # noqa: E402

SECRETS = {
    "private key": r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY",
    "AWS access key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})",
    "AI service key": r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{24,}",
    "Google key": r"\bAIza[0-9A-Za-z_-]{35}",
    "Slack token": r"\bxox[abeprs]-[0-9A-Za-z-]{10,}",
    "payment key": r"\b[rs]k_live_[0-9A-Za-z]{16,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "signed web token": r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}",
    "password inside an address": r"\b[a-z][a-z0-9+.-]*://[^\s/:@\"'<>{}$]+:[^\s/@\"'<>{}$]{3,}@",
}
NAMED = re.compile(
    r"""(?ix) (?:passw(?:or)?d|passwd|secret|token(?!i[sz])|api[_-]?key|access[_-]?key|private[_-]?key)
    [\w.-]* ["']? \s* (?:=|:|=>) \s* (["']) ([^"'\s]{12,}) \1"""
)
SETTING = re.compile(r"(?im)^\s*(?:export\s+)?\w*(?:TOKEN|KEY|SECRET|PASSW\w*)\w*[ \t]*=[ \t]*(\S{6,})")
# Values that explain or test something. A real secret does not describe itself.
PLAIN = re.compile(r"(?i)example|your|change|placeholder|test|verify|local|dummy|sample|secret|token|[<>{}$%*]|\.\.\.")
MAIL = re.compile(r"\b[\w.+-]+@([\w-]+\.)+[a-z]{2,}\b", re.I)
HOME = re.compile(r"(?i)\b[a-z]:[\\/]+users[\\/]+(?!public\b|default\b|you\b|name\b|user(?:name)?\b)[\w.-]+|/(?:home|Users)/(?!you\b|name\b|user(?:name)?\b|editor\b)[a-z][\w.-]+/")
COMMON = set("build backups exports studio runtime releases release publish node_modules __pycache__".split())

# The Windows archive also holds a frozen runtime, licence texts and two manuals on top.
MANUALS = {"AI_OPERATOR_PROMPT.md", "AI_QUICK_CONNECT.md"}
RUNTIME_MODELS = {
    r"models/tiny/.+": "WHISPER-LICENSE.txt",
    r"models/u2netp\.onnx": "U2NET-LICENSE.txt",
    r"models/rife49\.onnx": "RIFE-LICENSE.txt",
    r"models/yolox\.onnx": "YOLOX-LICENSE.txt",
    r"faster_whisper/assets/.+\.onnx": "faster_whisper",
}


class Release:
    """Names and contents of what would be shared, wherever it lives."""

    def __init__(self, kind, read, sizes, names):
        self.kind, self.read, self.sizes, self.names = kind, read, sizes, names
        self.rows, self.texts = [], {}

    def add(self, level, check, message, file=None, line=None):
        row = dict(level=level, check=check, message=message)
        if file:
            row["file"] = file
        if line:
            row["line"] = line
        self.rows.append(row)

    def text(self, name):
        if name not in self.texts:
            self.texts[name] = inventory.text_of(self.read(name))
        return self.texts[name]


def from_project(base, limit):
    files, out = inventory.collect(base, limit)
    r = Release("project", lambda n: files[n].read_bytes(), {n: p.stat().st_size for n, p in files.items()}, sorted(files))
    for name, why in out:
        r.add("note", "left out", why, name)
    return r


def from_folder(base, limit):
    """Everything in a prepared repository counts, not only what the list names."""
    base = Path(base).resolve()
    files = {}
    r = Release("repository", lambda n: files[n].read_bytes(), {}, [])

    def walk(folder):
        for path in sorted(folder.iterdir()):
            name = path.relative_to(base).as_posix()
            if name == ".git":
                continue
            why = inventory.linked(path)
            if why:
                r.add("error", "links", why, name)
            elif path.is_dir():
                walk(path)
            else:
                files[name] = path

    walk(base)
    r.names, r.sizes = sorted(files), {n: p.stat().st_size for n, p in files.items()}
    return r


def from_archive(path, limit):
    z = ZipFile(path)
    top, names, sizes = "HyperCut-AI-Studio/", {}, {}
    r = Release("archive", lambda n: z.read(names[n]), sizes, [])
    seen = set()
    for info in z.infolist():
        name = info.filename
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if name.startswith(("/", "\\")) or ".." in parts or ":" in name or "\\" in name:
            r.add("error", "archive members", "would be written outside the folder", name)
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            r.add("error", "links", "a link inside the archive", name)
            continue
        if name.lower() in seen:
            r.add("error", "archive members", "is stored twice", name)
        seen.add(name.lower())
        if not name.startswith(top):
            r.add("error", "archive members", f"is outside {top}", name)
            continue
        if not info.is_dir():
            names[name[len(top) :]], sizes[name[len(top) :]] = name, info.file_size
    if z.testzip():
        r.add("error", "archive members", "is damaged", z.testzip())
    r.names = sorted(names)
    if any(n.startswith("runtime/") for n in names):
        r.kind = "windows archive"
    return r


# ---------------------------------------------------------------- checks


def check_names(r, limit):
    """Unexpected, private, oversized and disguised files."""
    for name in r.names:
        if name.startswith("runtime/") and r.kind == "windows archive":
            check_runtime(r, name)
            continue
        if name.startswith("notices/") or (r.kind != "repository" and name in MANUALS):
            if inventory.text_of(r.read(name)) is None and not name.lower().endswith((".txt", ".md")):
                r.add("error", "unexpected files", "a licence notice that is not text", name)
            continue
        why = inventory.refusal(name)
        if why:
            r.add("error", "private files", why, name)
        elif not inventory.listed(name):
            r.add("error", "unexpected files", "not on the list in packaging/inventory.py", name)
        if r.sizes[name] > limit:
            r.add("error", "file size", f"{r.sizes[name] / 1e6:.2f} MB, above {limit / 1e6:g} MB", name)
        elif not why and r.text(name) is None:
            r.add("error", "disguised files", "not plain text, although its name says so", name)
        elif not why and name.endswith(".json"):
            try:
                data = json.loads(r.text(name))
            except ValueError:
                r.add("error", "unexpected files", "is not valid JSON", name)
                continue
            if isinstance(data, dict) and {"current", "undo"} <= set(data):
                r.add("error", "private files", "a saved project under another name", name)


def check_runtime(r, name):
    """The frozen program may hold programs and four known models, never private data."""
    inside = name.removeprefix("runtime/").removeprefix("_internal/")
    last = inside.rsplit("/", 1)[-1].lower()
    why = inventory.refusal(last)
    if why == "a model":
        notice = next((n for p, n in RUNTIME_MODELS.items() if re.fullmatch(p, inside)), None)
        if last.endswith((".npz", ".npy")) and inside.startswith(("scipy/", "numpy/")):
            return
        if not notice:
            r.add("error", "models", "an unknown model inside the runtime", name)
        elif not any(notice in n for n in r.names if n.startswith("notices/")):
            r.add("error", "models", f"its licence text {notice} is missing", name)
    elif why == "a font":
        r.add("error", "fonts", "a font inside the runtime needs its licence text", name)
    elif why == "a saved project or workspace file":
        r.add("error", "private files", why, name)
    elif why == "a credential or signing file" and inside != "certifi/cacert.pem":
        r.add("error", "private files", why, name)
    elif why == "video, sound or a picture" and not last.endswith((".ico", ".png", ".svg")):
        r.add("error", "unexpected files", why, name)


def check_required(r):
    need = [n for n in inventory.REQUIRED if n not in r.names]
    for name in need:
        r.add("error", "required files", "is missing", name)
    if r.kind == "windows archive" and "runtime/HyperCut.exe" not in r.names:
        r.add("error", "required files", "is missing", "runtime/HyperCut.exe")


def readable(r):
    for name in r.names:
        if name.startswith(("runtime/", "notices/")) or r.sizes[name] > 5_000_000:
            continue
        text = r.text(name)
        if text is not None:
            yield name, text


# The same text gives the same answer, so a second look at a release costs almost nothing.
@lru_cache(4096)
def secrets_in(text, patterns, settings=False):
    """(line, kind) of suspected credentials."""
    hits = {(m.start(), kind) for kind, pattern in patterns for m in re.finditer(pattern, text)}
    for m in NAMED.finditer(text):
        if not PLAIN.search(m[2]) and len(set(m[2])) > 5:
            hits.add((m.start(), "value assigned to a password, key or token"))
    if settings:
        hits |= {(m.start(), "value in a settings template") for m in SETTING.finditer(text)}
    return [(text.count("\n", 0, at) + 1, kind) for at, kind in sorted(hits)]


def check_secrets(r):
    """Suspected credentials. Only the place and the kind are told."""
    for name, text in readable(r):
        for line, kind in secrets_in(text, tuple(SECRETS.items()), ".env" in name):
            r.add("error", "credentials", f"possible {kind}. Remove it and replace it at the service", name, line)


@lru_cache(4096)
def personal_in(text, words, folders):
    """(line, what) of details that point to a person or a private folder."""
    seek = [(rf"(?i)\b{re.escape(w)}\b", "the name of this computer's user") for w in words]
    seek += [(rf"(?i)(?<![\w-]){re.escape(w)}(?![\w-])", "the name of a private folder") for w in folders]
    hits = {(m.start(), "a path in somebody's home folder") for m in HOME.finditer(text)}
    hits |= {(m.start(), what) for pattern, what in seek for m in re.finditer(pattern, text)}
    for m in MAIL.finditer(text) if "@" in text else ():
        name, host = m[0].lower().split("@")
        if "noreply" not in name and not re.fullmatch(r"(.+\.)?example\.(com|org|net)", host):
            hits.add((m.start(), "an e-mail address"))
    return sorted({(text.count("\n", 0, at) + 1, what) for at, what in hits})


def check_personal(r, base):
    """The owner's name, addresses and folders do not belong in a public file."""
    who = Path.home().name
    words = [who] if len(who) >= 4 and who.lower() not in ("user", "users", "root", "runner", "admin") else []
    others = []
    base = Path(base) if base and Path(base).is_dir() else None
    if base:
        known = {p.split("/")[0] for p in inventory.SOURCE}
        others = [
            d.name for d in base.iterdir()
            if d.is_dir() and d.name not in known and not d.name.startswith(".")
            and len(d.name) >= 6 and " " not in d.name and d.name.lower() not in COMMON
        ]  # fmt: skip
    for name, text in readable(r):
        for line, what in personal_in(text, tuple(words), tuple(sorted(others))):
            r.add("error", "personal data", what, name, line)


def check_licences(r):
    """Every pinned package needs a known licence in the inventory, for the same version."""
    if "requirements.txt" not in r.names or "packaging/licences.json" not in r.names:
        return
    try:
        rows = {licences.plain(d["name"]): d for d in json.loads(r.text("packaging/licences.json"))["packages"]}
    except (ValueError, KeyError, TypeError):
        return r.add("error", "licences", "cannot be read", "packaging/licences.json")
    for file in ("requirements.txt", "requirements-dev.txt"):
        if file not in r.names:
            continue
        for i, line in enumerate(r.text(file).splitlines(), 1):
            name, version = licences.pinned(line)
            if not name:
                continue
            row = rows.get(licences.plain(name))
            if version is None:
                r.add("error", "licences", f"{name} has no exact version", file, i)
            elif not row:
                r.add("error", "licences", f"{name} is not in packaging/licences.json", file, i)
            elif row["version"] != version:
                r.add("error", "licences", f"{name} is {version} here and {row['version']} in the licence list", file, i)
            elif not row.get("licence"):
                r.add("error", "licences", f"the licence of {name} is unknown", file, i)
    if r.kind == "windows archive":
        texts = [n for n in r.names if n.startswith("notices/")]
        for row in rows.values():
            if row.get("bundled") and row.get("texts") and not any(
                n.split("/")[1].lower().startswith(row["name"].lower().replace("-", "_") + "-") for n in texts
            ):  # fmt: skip
                r.add("error", "licences", f"the licence text of {row['name']} is missing under notices/")


@lru_cache(4096)
def imports_of(text):
    """(line, level, module, names) of every import in a Python file."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            out += [(node.lineno, 0, a.name, ()) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append((node.lineno, node.level, node.module or "", tuple(a.name for a in node.names)))
    return out


def check_install(r):
    """Paths named by the start scripts, Docker file, packager, page and manuals."""
    have = set(r.names)
    folders = {n.rsplit("/", i)[0] for n in have for i in range(1, n.count("/") + 1)}

    def need(target, where, line=None, why="names a file that is not in the release"):
        target = target.strip("/")
        if target not in have and target not in folders:
            r.add("error", "install paths", f"{why}: {target}", where, line)

    def lines(name):
        return enumerate((r.text(name) or "").splitlines(), 1) if name in have else ()

    for i, line in lines("Dockerfile"):
        words = line.split()
        if words[:1] == ["COPY"]:
            for w in words[1:-1]:
                if not w.startswith("--"):
                    need(w, "Dockerfile", i)
    docker = [x.strip() for _, x in lines(".dockerignore")]
    if docker[:1] == ["*"]:
        kept = {x[1:].strip("/") for x in docker if x.startswith("!")}
        for i, line in lines("Dockerfile"):
            for w in line.split()[1:-1] if line.startswith("COPY") else ():
                if w.split("/")[0] not in kept:
                    r.add("error", "install paths", f".dockerignore hides {w} from the build", "Dockerfile", i)
    for script in ("start.sh", "start.bat"):
        for i, line in lines(script):
            for w in re.findall(r"(?<![\w./\\-])[\w-]+\.(?:py|txt)\b", line):
                need(w, script, i)
    if r.kind == "windows archive" and "start.bat" in have:
        if r"runtime\HyperCut.exe" not in (r.text("start.bat") or ""):
            r.add("error", "install paths", "does not start the packaged runtime", "start.bat")
    if "start.sh" in have and "\r\n" in (r.text("start.sh") or ""):
        r.add("error", "install paths", "has Windows line ends, so Linux and macOS cannot run it", "start.sh")
    for i, line in lines("packaging/windows.ps1"):
        for w in re.findall(r"\$PWD\\([\w\\]+);", line):
            if not w.startswith("build"):
                need(w.replace("\\", "/"), "packaging/windows.ps1", i)
    for page in ("web/index.html",):
        for i, line in lines(page):
            for w in re.findall(r"(?:src|href)=[\"']?/?([\w./-]+\.\w+)", line):
                need("web/" + w, page, i)
    for i, line in lines("web/sw.js"):
        for w in re.findall(r"[\"']/([\w./-]+\.\w+)[\"']", line):
            need("web/" + w, "web/sw.js", i)
    foreign = ("runtime/", "notices/")  # Other people's files keep their own ways
    for name in have:
        if name.endswith(".md") and not name.startswith(foreign):
            base = name.rsplit("/", 1)[0] + "/" if "/" in name else ""
            for i, line in lines(name):
                for link in re.findall(r"\]\((?!https?:|#|mailto:)([^)#\s]+)", line):
                    parts = []
                    for part in (base + link).split("/"):
                        parts.pop() if part == ".." and parts else parts.append(part) if part not in (".", "") else None
                    need("/".join(parts), name, i, "links to something that is not in the release")
    ours = {n.split("/")[0] for n in have if n.endswith("/__init__.py") and not n.startswith(foreign)}
    for name in have:
        if not name.endswith(".py") or name.startswith(("tests/", *foreign)):
            continue
        try:
            rows = imports_of(r.text(name) or "")
        except SyntaxError as exc:
            r.add("error", "install paths", "is not valid Python", name, exc.lineno)
            continue
        package = name.split("/")[0]
        for line, level, module, names in rows:
            stem = ".".join(filter(None, [package, module])) if level else module
            found = [stem]
            if stem in ours:  # from engine import fx
                init = r.text(stem + "/__init__.py") or ""
                found += [f"{stem}.{n}" for n in names if n not in init]
            for module in found:
                if module.split(".")[0] in ours and "." in module:
                    path = module.replace(".", "/")
                    if path + ".py" not in have and path + "/__init__.py" not in have and path not in folders:
                        r.add("error", "install paths", f"imports {module}, which is not in the release", name, line)


CHECKS = "private files, unexpected files, disguised files, links, file size, archive members, required files, credentials, personal data, licences, models, fonts, install paths".split(", ")


def inspect(target=None, limit=inventory.LARGEST, base=inventory.BASE):
    """Report on a project folder (default), a clean repository folder or an archive."""
    path = Path(target) if target else None
    if path is None:
        r = from_project(base, limit)
    elif path.is_dir():
        r = from_folder(path, limit)
    elif path.is_file():
        try:
            r = from_archive(path, limit)
        except BadZipFile:
            return dict(passed=False, kind="archive", files=0, bytes=0, checks=CHECKS,
                        findings=[dict(level="error", check="archive members", message="is not a readable ZIP", file=path.name)])  # fmt: skip
    else:
        raise SystemExit(f"Nothing to inspect at {target}")
    check_names(r, limit)
    check_required(r)
    check_secrets(r)
    check_personal(r, base)
    check_licences(r)
    check_install(r)
    rows = [json.loads(x) for x in dict.fromkeys(json.dumps(row) for row in r.rows)]
    rows.sort(key=lambda x: (x["level"] != "error", CHECKS.index(x["check"]) if x["check"] in CHECKS else 99, x.get("file", ""), x.get("line", 0)))
    return dict(
        passed=not any(x["level"] == "error" for x in rows),
        kind=r.kind,
        files=len(r.names),
        bytes=sum(r.sizes[n] for n in r.names),
        checks=CHECKS,
        findings=rows,
        limits="Patterns find known kinds of secrets and names. Read a release yourself before you publish it.",
    )


def main(args):
    limit = inventory.LARGEST
    if "--max-kb" in args:
        i = args.index("--max-kb")
        limit = int(float(args[i + 1]) * 1000)
        del args[i : i + 2]
    targets = [a for a in args if not a.startswith("--")] or [None]
    good = True
    for target in targets:
        report = inspect(target, limit)
        good = good and report["passed"]
        if "--json" in args:
            print(json.dumps(report, indent=1))
            continue
        for row in report["findings"]:
            place = row.get("file", "") + (f":{row['line']}" if "line" in row else "")
            print(f"{row['level']:5} {row['check']:16} {place}  {row['message']}")
        state = "PASSED" if report["passed"] else "FAILED"
        print(f"{state}: {report['kind']}, {report['files']} files, {report['bytes'] / 1e6:.2f} MB")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
