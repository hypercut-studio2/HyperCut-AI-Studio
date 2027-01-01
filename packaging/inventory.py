"""The one list of what may leave this computer.

Everything is private unless a pattern in SOURCE names it. The archives, the clean
repository, .gitignore and the release inspection all read this file, so they cannot
disagree. A file that is on the list is still refused when its name, size, contents or
location look private.

    python packaging/inventory.py              what would be shared, and what is left out
    python packaging/inventory.py --gitignore  rewrite .gitignore from this list
"""

import os, re, sys
from fnmatch import translate
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

# A star matches inside one folder only. Subfolders need their own line.
SOURCE = """
README.md SECURITY.md CONTRIBUTING.md CHANGELOG.md ROADMAP.md THIRD_PARTY.md
.gitignore .gitattributes .dockerignore Dockerfile pytest.ini LICENSE
looks/*.cube
requirements.txt requirements-dev.txt start.bat start.sh
launcher.py hypercut.py hypercut_sdk.py
engine/*.py engine/templates/*.json
dsl/*.py
perception/*.py
interfaces/*.py interfaces/openapi.json
web/*.js web/*.css web/*.html web/*.svg web/manifest.webmanifest
mobile/AndroidManifest.xml mobile/Editor.java
benchmarks/*.py benchmarks/*.md benchmarks/search/*.py
tests/*.py tests/oracle/*.py
docs/*.md
examples/*.hcs examples/*.json examples/*.env.example
packaging/*.py packaging/*.ps1 packaging/*.bat packaging/licences.json
""".split()

# The program does not start, install or explain itself without these.
REQUIRED = """
README.md SECURITY.md CONTRIBUTING.md CHANGELOG.md ROADMAP.md THIRD_PARTY.md LICENSE
.gitignore .gitattributes .dockerignore Dockerfile requirements.txt requirements-dev.txt
start.bat start.sh launcher.py hypercut.py hypercut_sdk.py pytest.ini
engine/__init__.py engine/render.py engine/export.py engine/store.py engine/templates/title.json
dsl/__init__.py dsl/runner.py dsl/schema.py perception/__init__.py perception/quality.py
interfaces/__init__.py interfaces/api_server.py interfaces/mcp_server.py interfaces/openapi.json
web/index.html web/app.js web/studio.css web/sw.js web/manifest.webmanifest web/icon.svg
docs/WORKFLOW.md docs/DSL.md docs/AI_OPERATOR_PROMPT.md docs/AI_QUICK_CONNECT.md docs/INSTALL.md
examples/opening.hcs examples/mcp-config.json examples/settings.env.example
packaging/inventory.py packaging/inspect_release.py packaging/build.py packaging/licences.json
""".split()

LARGEST = 1_000_000  # Bytes in one file. The largest honest source file is about 50 kB

# Names that are never shared, wherever they are and whatever else matches. Case is ignored.
NEVER = {
    "a credential or signing file": """
        .env *.env .env.* .netrc _netrc .npmrc .pypirc .git-credentials .htpasswd .pgpass
        id_rsa* id_dsa* id_ecdsa* id_ed25519* known_hosts authorized_keys *.pem *.key *.p12
        *.pfx *.jks *.keystore *.kdbx *.ppk *.asc *.gpg *.cer *.crt *.der
        *credential* *secret*.json *secret*.y*ml *secret*.toml *secret*.txt *secret*.ini
        service-account* service_account* settings.local.json .claude.json auth.json
        cookies* *.sqlite *.sqlite3 *.db""",
    "a saved project or workspace file": "*.hcut *.hcut.* project-damaged*",
    "a model": """*.onnx *.bin *.pt *.pth *.ckpt *.safetensors *.gguf *.ggml *.tflite *.h5
        *.pb *.npy *.npz *.mlmodel""",
    "a font": "*.ttf *.otf *.ttc *.otc *.woff *.woff2 *.eot *.pfb",
    "video, sound or a picture": """*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.gif *.mp3 *.m4a
        *.wav *.aac *.flac *.ogg *.opus *.f32 *.raw *.png *.jpg *.jpeg *.webp *.bmp *.tif
        *.tiff *.heic *.psd *.ico *.cube *.srt *.vtt *.ass""",
    "an archive or program": """*.zip *.7z *.rar *.tar *.gz *.tgz *.bz2 *.xz *.apk *.aab
        *.idsig *.exe *.dll *.msi *.so *.dylib *.jar *.class *.dex *.whl *.iso""",
    "a cache, log or temporary file": """*.pyc *.pyo *.pyd *.log *.tmp *.part *.bak *.swp
        *.lock *.cache thumbs.db .ds_store desktop.ini ~*""",
}
PRIVATE_FOLDERS = set(
    """studio assets fonts luts proxies cache out jobs backups exports releases release build dist
    runtime publish collaboration notices node_modules .git .venv venv .claude .vscode .idea .pytest_cache .ruff_cache __pycache__""".split()
)


@lru_cache(1)
def rules():
    return [
        (why, re.compile("|".join(map(translate, globs.split())), re.I))
        for why, globs in NEVER.items()
    ]


@lru_cache(1)
def listed_patterns():
    """fnmatch lets a star cross folders. Here it must not."""
    return [re.compile(translate(p).replace(".*", "[^/]*")) for p in SOURCE]


def listed(name):
    return any(p.fullmatch(name) for p in listed_patterns())


def refusal(name):
    """Why a relative path is private judging by its name alone, or None."""
    *folders, last = name.split("/")
    for part in folders:
        if part.lower() in PRIVATE_FOLDERS:
            return f"inside the private folder {part}"
    if last.lower().endswith(".env.example"):
        return None  # The template that explains the settings. Its values are inspected
    if name.startswith("looks/") and name.count("/") == 1 and last.endswith(".cube"):
        return None  # Colour tables that HyperCut's own code wrote
    for why, pattern in rules():
        if pattern.fullmatch(last):
            return why
    return None


def linked(path, info=None):
    """Whether a path leads somewhere else, so that a private file could hide behind it."""
    info = info or path.lstat()
    if path.is_symlink() or path.is_junction():
        return "a link to another place"
    if path.is_file() and info.st_nlink > 1:
        return "shared with another folder through a hard link"
    return None


def text_of(data):
    """Decoded text, or None when the bytes are not plain text whatever the name says."""
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def look(path, limit=LARGEST):
    """Why the file itself must stay private, or None."""
    info = path.lstat()
    why = linked(path, info)
    if why:
        return why
    if info.st_size > limit:
        return f"{info.st_size / 1e6:.2f} MB, above the limit of {limit / 1e6:g} MB"
    if text_of(path.read_bytes()) is None:
        return "not plain text, although its name says so"
    return None


def walk(folder, base):
    """Every file below a folder. Links are reported and never followed."""
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        path = Path(entry.path)
        name = path.relative_to(base).as_posix()
        if entry.is_symlink() or entry.is_junction():
            yield name, path, "a link to another place"
        elif entry.is_dir(follow_symlinks=False):
            if entry.name.lower() in PRIVATE_FOLDERS:
                yield name + "/", path, f"inside the private folder {entry.name}"
            else:
                yield from walk(path, base)
        else:
            yield name, path, None


def collect(base=BASE, limit=LARGEST):
    """(files to share as {name: path}, files left out as [(name, reason)]).

    Only the folders that hold source are searched. Everything else in the project
    folder is private, so it is not even listed."""
    base = Path(base).resolve()
    files, out = {}, []
    roots = sorted({p.split("/")[0] for p in SOURCE if "/" in p})
    rows = [(n, base / n, None) for n in SOURCE if "/" not in n and (base / n).exists()]
    for folder in roots:
        path = base / folder
        if path.is_symlink() or path.is_junction():
            out.append((folder + "/", "a link to another place"))
        elif path.is_dir():
            rows += walk(path, base)
    for name, path, why in rows:
        why = why or refusal(name)
        if not why and not listed(name):
            why = "not on the list in packaging/inventory.py"
        why = why or look(path, limit)
        if why:
            if "__pycache__" not in name:
                out.append((name, why))
        else:
            files[name] = path
    return files, out


def gitignore():
    """Git ignores everything, then the listed files are let in one by one."""
    out = [
        "# Written by packaging/inventory.py --gitignore. Change the list there.",
        "# Everything is private unless a line below lets it in, so staging the whole",
        "# folder cannot pick up videos, songs, fonts, models, projects or keys.",
        "/*",
    ]
    out += [f"!/{p}" for p in SOURCE if "/" not in p]
    seen = set()
    for p in SOURCE:
        parts = p.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            folder = "/".join(parts[:i])
            if folder not in seen:
                seen.add(folder)
                out += [f"!/{folder}/", f"/{folder}/*"]
        if parts:
            out.append("!/" + p)
    out.append("# Never, not even in a folder that is listed above.")
    out += [g for globs in NEVER.values() for g in globs.split()]
    out += ["!/examples/*.env.example", "!/looks/*.cube", "__pycache__/"]
    return "\n".join(out) + "\n"


def main(args):
    if "--gitignore" in args:
        (BASE / ".gitignore").write_text(gitignore(), encoding="utf8", newline="\n")
        print("Wrote .gitignore")
        return 0
    files, out = collect()
    for name in sorted(files):
        print(name)
    print(f"\n{len(files)} files, {sum(p.stat().st_size for p in files.values()) / 1e6:.2f} MB")
    for name, why in out:
        print(f"left out: {name} ({why})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
