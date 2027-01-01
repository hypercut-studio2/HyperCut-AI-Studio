"""What would be shared, and what must never be. All private content here is invented."""

import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "packaging"))
import inspect_release, inventory, licences  # noqa: E402

# Joined here, so that this file does not look like it holds a secret.
FAKE = {
    "private key": "-----BEGIN " + "RSA PRIVATE KEY-----",
    "AWS access key": "AKIA" + "QWERTYUIOPASDFGH",
    "GitHub token": "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
    "AI service key": "sk-" + "ant-api03-Zx9Qw8Er7Ty6Ui5Op4As3Df2",
    "Google key": "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q",
    "Slack token": "xoxb-" + "123456789012-abcdefABCDEF",
    "payment key": "sk_live_" + "4eC39HqLyjWDarjtT1zdp7dc",
    "Hugging Face token": "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456",
    "password inside an address": "https://" + "maria:hunter22" + "@db.internal/x",
    "value assigned": "api_key" + ' = "' + "q8Zt3Lk0Pw7Vn5Xy2Rb6" + '"',
}


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    """The files that this project would share, as a repository of their own."""
    out = tmp_path_factory.mktemp("clean")
    for name, path in inventory.collect(BASE)[0].items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / name)
    return out


@pytest.fixture(scope="module")
def shared(clean, tmp_path_factory):
    """One working copy for all tests. Copying it for each of them took most of the time."""
    base = Path(shutil.copytree(clean, tmp_path_factory.mktemp("work") / "repo"))
    return base, {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}


@pytest.fixture
def repo(shared):
    base, original = shared
    yield base

    def restore(folder):
        for path in list(folder.iterdir()):
            name = path.relative_to(base).as_posix()
            if path.is_symlink() or path.is_junction():
                path.unlink() if path.is_symlink() else path.rmdir()
            elif path.is_dir():
                if any(n.startswith(name + "/") for n in original):
                    restore(path)
                else:
                    shutil.rmtree(path, onexc=lambda f, p, _: (os.chmod(p, 0o700), f(p)))
            elif name not in original:
                path.unlink()

    restore(base)
    for name, data in original.items():
        path = base / name
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)


def put(repo, name, data="x\n"):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data, encoding="utf8")
    return name


def errors(target, **k):
    report = inspect_release.inspect(target, **k)
    rows = [r for r in report["findings"] if r["level"] == "error"]
    assert report["passed"] == (not rows)
    return rows


def test_this_project_is_ready_to_share(clean):
    assert errors(None) == []
    assert errors(clean) == []


PRIVATE = """examples/.env examples/.env.local docs/.netrc examples/id_rsa examples/id_ed25519.pub
examples/service-account-prod.json docs/my-credentials.md dsl/secrets.json packaging/debug.jks
packaging/release.KEY engine/model.onnx engine/Model.SafeTensors engine/weights.bin web/brand.ttf
web/clip.mp4 web/song.MP3 docs/photo.png examples/film.hcut tests/run.log engine/tool.exe
web/old.zip studio/project.json docs/collaboration/notes.md engine/notes.txt docs/deep/more.md
loose.txt Films/holiday.py""".split()


def test_private_names_are_never_collected(repo):
    for name in PRIVATE:
        put(repo, name)
    files, out = inventory.collect(repo)
    assert not set(PRIVATE) & set(files)
    assert {"examples/.env", "engine/model.onnx", "examples/film.hcut", "engine/notes.txt"} <= {n for n, _ in out}
    found = {r.get("file") for r in errors(repo)}
    assert set(PRIVATE) <= found, set(PRIVATE) - found


def test_a_file_is_judged_by_its_contents_too(repo):
    put(repo, "docs/picture.md", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
    put(repo, "examples/film.json", json.dumps(dict(current={}, undo=[], snapshots={})))
    put(repo, "docs/huge.md", "word " * 250_000)
    assert "docs/picture.md" not in inventory.collect(repo)[0]
    assert "docs/huge.md" not in inventory.collect(repo)[0]
    rows = {r["file"]: r["check"] for r in errors(repo)}
    assert rows == {
        "docs/picture.md": "disguised files",
        "examples/film.json": "private files",
        "docs/huge.md": "file size",
    }
    assert "docs/huge.md" in inventory.collect(repo, limit=2_000_000)[0]


def test_links_to_other_places_are_refused(repo, tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "diary.md").write_text("mine", encoding="utf8")
    os.link(private / "diary.md", repo / "docs/diary.md")
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(private), str(repo / "engine/more"))
    else:
        (repo / "engine/more").symlink_to(private)
    files, out = inventory.collect(repo)
    assert not {"docs/diary.md", "engine/more/diary.md"} & set(files)
    assert {"docs/diary.md", "engine/more"} <= {n for n, _ in out}
    assert {r["file"] for r in errors(repo) if r["check"] == "links"} == {"docs/diary.md", "engine/more"}


@pytest.mark.parametrize("kind", FAKE)
def test_credentials_are_found_and_never_shown(repo, capsys, kind):
    put(repo, "examples/extra.json", json.dumps({"note": "first line"}) + "\n")
    put(repo, "docs/extra.md", f"Some words\n\n{FAKE[kind]}\n")
    rows = [r for r in errors(repo) if r["check"] == "credentials"]
    assert rows and {(r["file"], r["line"]) for r in rows} == {("docs/extra.md", 3)}
    assert kind in " ".join(r["message"] for r in rows)
    for args in ([str(repo)], [str(repo), "--json"]):
        assert inspect_release.main(args) == 1
        shown = "".join(capsys.readouterr())
        assert "docs/extra.md" in shown
        assert not any(FAKE[kind][i : i + 8] in shown for i in range(4, len(FAKE[kind]) - 8) if "PRIVATE" not in FAKE[kind])


def test_settings_template_holds_no_value(repo):
    text = (repo / "examples/settings.env.example").read_text(encoding="utf8")
    put(repo, "examples/settings.env.example", text + "\nHC_TOKEN=" + "9fK2mQ7x\n")
    assert [r["check"] for r in errors(repo)] == ["credentials"]


def test_personal_details_are_found(repo, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: Path("/somewhere/mariaq"))
    (tmp_path / "base/Wedding_Film").mkdir(parents=True)
    rows = ["written by mariaq", "C:\\Users\\" + "someone\\Videos", "write to maria" + "@posteo.de", "see Wedding_Film/", "mail@example.com"]
    put(repo, "docs/extra.md", "\n".join(rows))
    rows = errors(repo, base=tmp_path / "base")
    found = {r["line"] for r in rows if r["check"] == "personal data" and r["file"] == "docs/extra.md"}
    assert found == {1, 2, 3, 4}


def test_missing_parts_and_broken_paths(repo):
    (repo / "launcher.py").unlink()
    (repo / "engine/fx.py").unlink()
    (repo / "web/curves.js").unlink()
    put(repo, "docs/extra.md", "[gone](NOWHERE.md) and [fine](DSL.md)")
    rows = errors(repo)
    text = "\n".join(f"{r['check']}|{r.get('file')}|{r['message']}" for r in rows)
    for part in (
        "required files|launcher.py",
        "install paths|start.bat|names a file that is not in the release: launcher.py",
        "install paths|start.sh|",
        "install paths|Dockerfile|",
        "imports engine.fx",
        "web/curves.js",
        "docs/NOWHERE.md",
    ):
        assert part in text, (part, text)
    assert "docs/DSL.md" not in text


def test_start_script_keeps_unix_line_ends(repo):
    path = repo / "start.sh"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert "Windows line ends" in errors(repo)[0]["message"]


def test_licences_match_the_requirements(repo):
    path = repo / "requirements.txt"
    text = path.read_text(encoding="utf8")
    path.write_text(text.replace("numpy==", "numpy==9.") + "\nmystery==1.0\nloose>=2\n", encoding="utf8")
    said = " ".join(r["message"] for r in errors(repo) if r["check"] == "licences")
    assert "numpy is 9." in said and "mystery is not in" in said and "loose has no exact version" in said
    path.write_text(text, encoding="utf8")
    saved = repo / "packaging/licences.json"
    data = json.loads(saved.read_text(encoding="utf8"))
    next(d for d in data["packages"] if d["name"] == "numpy")["licence"] = ""
    saved.write_text(json.dumps(data), encoding="utf8")
    assert "licence of numpy is unknown" in errors(repo)[0]["message"]


def test_licence_list_describes_this_environment():
    rows = {licences.plain(d["name"]): d for d in json.loads(licences.SAVED.read_text(encoding="utf8"))["packages"]}
    for line in (BASE / "requirements.txt").read_text(encoding="utf8").splitlines():
        name, version = licences.pinned(line)
        if name:
            assert rows[licences.plain(name)]["version"] == version and rows[licences.plain(name)]["licence"]


def archive(path, repo, extra=(), top="HyperCut-AI-Studio/"):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(repo.rglob("*")):
            if f.is_file():
                z.write(f, top + f.relative_to(repo).as_posix())
        for name, data in extra:
            z.writestr(name, data)
    return path


def test_archives(clean, tmp_path):
    good = archive(tmp_path / "good.zip", clean)
    assert errors(good) == []
    link = zipfile.ZipInfo("HyperCut-AI-Studio/docs/link.md")
    link.create_system, link.external_attr = 3, 0o120777 << 16
    bad = archive(
        tmp_path / "bad.zip",
        clean,
        [
            ("HyperCut-AI-Studio/examples/.env", "A=1"),
            ("HyperCut-AI-Studio/../../outside.py", "x"),
            ("elsewhere.txt", "x"),
            ("HyperCut-AI-Studio/readme.MD", "again"),
            (link, "/etc/passwd"),
            ("HyperCut-AI-Studio/engine/surprise.py", "x = 1"),
            ("HyperCut-AI-Studio/docs/key.md", FAKE["GitHub token"]),
        ],
    )
    said = "\n".join(f"{r['check']}|{r.get('file')}|{r['message']}" for r in errors(bad))
    for part in ("private files|examples/.env", "outside the folder", "is outside HyperCut-AI-Studio/", "stored twice", "a link inside", "credentials|docs/key.md"):
        assert part in said, (part, said)
    assert "surprise" not in said  # A new module in a listed folder is normal
    whole = good.read_bytes()
    (tmp_path / "cut.zip").write_bytes(whole[: len(whole) // 2])
    assert errors(tmp_path / "cut.zip")[0]["message"] == "is not a readable ZIP"


def test_frozen_runtime_rules(clean, tmp_path):
    top = "HyperCut-AI-Studio/"
    fine = [
        (top + "runtime/HyperCut.exe", b"MZ\0"),
        (top + "runtime/_internal/python312.dll", b"MZ\0"),
        (top + "runtime/_internal/certifi/cacert.pem", "public certificates"),
        (top + "runtime/_internal/models/u2netp.onnx", b"\0"),
        (top + "notices/U2NET-LICENSE.txt", "Apache"),
        # Packages of other people import their own parts and link to their own pages
        (top + "runtime/_internal/cv2/__init__.py", "from .load_config import x"),
        (top + "notices/pywin32-312/NOTICE.md", "[licence](License.txt)"),
    ]
    import build

    for name in ("AI_OPERATOR_PROMPT.md", "AI_QUICK_CONNECT.md"):  # These stand at the top as well
        fine.append((top + name, build.lifted((clean / "docs" / name).read_text(encoding="utf8"))))
    assert build.lifted("[a](X.md) [b](../examples/y.json) [c](https://z.org) [d](#here)") == "[a](docs/X.md) [b](examples/y.json) [c](https://z.org) [d](#here)"
    data = json.loads((clean / "packaging/licences.json").read_text(encoding="utf8"))
    fine += [(f"{top}notices/{d['name'].replace('-', '_')}-{d['version']}/LICENSE", "text") for d in data["packages"] if d["bundled"]]
    assert errors(archive(tmp_path / "fine.zip", clean, fine)) == []
    worse = [r for r in fine if "U2NET" not in r[0]] + [
        (top + "runtime/_internal/models/other.onnx", b"\0"),
        (top + "runtime/_internal/studio.hcut", "{}"),
        (top + "runtime/_internal/debug.jks", b"\0"),
        (top + "runtime/_internal/face.ttf", b"\0"),
    ]
    said = {r.get("file", "").rsplit("/", 1)[-1] for r in errors(archive(tmp_path / "worse.zip", clean, worse))}
    assert {"u2netp.onnx", "other.onnx", "studio.hcut", "debug.jks", "face.ttf"} <= said


def test_staging_everything_takes_only_the_list(repo):
    """git add -A in a separate, temporary repository."""
    if not shutil.which("git"):
        pytest.skip("Git is not installed")
    assert (BASE / ".gitignore").read_text(encoding="utf8") == inventory.gitignore()
    wanted = {p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file()}
    extra = PRIVATE + """exports/example.mp4 models/example.onnx project.hcut out/private.wav
        fonts/Brand.ttf Someone_Song/build.py .env .claude/settings.local.json cache/speech.json""".split()
    for name in extra:
        put(repo, name)
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_CEILING_DIRECTORIES=str(repo.parent))

    def git(*a):
        r = subprocess.run(["git", "-c", "core.autocrlf=false", *a], cwd=repo, env=env, capture_output=True, text=True, encoding="utf8")
        assert r.returncode == 0, r.stderr
        return r.stdout

    git("init", "-q")
    git("add", "-A")
    assert set(git("ls-files").split("\n")) - {""} == wanted
    hidden = "exports/example.mp4 models/example.onnx project.hcut out/private.wav".split()
    assert git("check-ignore", "--no-index", *hidden).split() == hidden


def test_builds_refuse_to_overwrite_and_to_hide_problems(tmp_path, monkeypatch, capsys):
    import build

    monkeypatch.setattr(build, "OUT", tmp_path / "releases")
    path = build.archive()
    assert errors(path) == [] and path.with_name(path.name + ".sha256").is_file()
    with pytest.raises(SystemExit, match="exists"):
        build.archive()
    folder = build.repository()
    assert errors(folder) == []
    build.manifest()
    rows = json.loads((tmp_path / "releases/MANIFEST.json").read_text(encoding="utf8"))["items"]
    assert {r["name"] for r in rows} == {path.name, folder.name}
    assert next(r for r in rows if r["kind"] == "file")["sha256"] == build.digest(path)
    monkeypatch.setattr(build, "OUT", tmp_path / "second")
    monkeypatch.setitem(inspect_release.SECRETS, "invented", "HyperCut")
    with pytest.raises(SystemExit, match="did not pass"):
        build.archive()
    assert not list((tmp_path / "second").glob("*"))
