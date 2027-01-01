"""Published examples must run as written."""

import json, re, shutil
from pathlib import Path
import pytest
from dsl.runner import run
from dsl.schema import COMMANDS
from engine.model import folder
from interfaces.api_server import app

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path / "work"))
    return folder()


def read(name):
    return (BASE / name).read_text(encoding="utf8")


def test_scene_example(root):
    doc = json.loads(re.search(r"```json\n(.*?)```", read("docs/SCENES.md"), re.S)[1])
    assert doc == json.loads(read("examples/scene.json"))
    shutil.copy(BASE / "examples/scene.json", root / "assets")
    script = read("examples/scene.hcs").replace(
        "EXPORT scene.mp4", "EXPORT scene.mp4 320x180 12fps"
    )
    r = run(script)
    assert r["status"] == "ok", r
    assert r["results"][0]["counts"]["error"] == 0, r["results"][0]["issues"]
    assert "hit1" in r["affected_ids"]
    for line in """SCENE set impact layers.title.x 600
SCENE set impact layers.+ '{"id":"dot","type":"ellipse","rx":9}'
SCENE remove impact layers.dot""".splitlines():
        assert run(line)["status"] == "ok", line


def test_template_example(root):
    text = read("docs/TEMPLATES.md")
    doc = re.search(r"```json\n(.*?)```", text, re.S)[1]
    (root / "assets/promo.json").write_text(doc, encoding="utf8")
    for line in re.search(r"```text\n(.*?)```", text, re.S)[1].splitlines():
        r = run(line)
        assert r["status"] == "ok", (line, r)
    r = run("TEMPLATE load promo.json AS promo\nTEMPLATE add promo ON T1 AT 0 AS b")
    assert r["status"] == "ok", r


def test_sdk_example(root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = re.search(r"```python\n(.*?)```", read("docs/SDK.md"), re.S)[1]
    exec(code, {})
    assert (tmp_path / "MyProject/out/final.mp4").is_file()


def test_opening_example(root):
    assert run(read("examples/opening.hcs"))["status"] == "ok"


def test_references_are_current():
    dsl = read("docs/DSL.md")
    assert read("docs/AI_OPERATOR_PROMPT.md").endswith(dsl)
    for c in COMMANDS:
        assert c["command"].split()[0].lower() in dsl.lower(), c["command"]
    schema = json.loads(read("interfaces/openapi.json"))
    assert set(schema["paths"]) == set(app.openapi()["paths"])
    for f in [*BASE.glob("docs/*.md"), BASE / "README.md", BASE / "SECURITY.md"]:
        for link in re.findall(r"\]\((?!http|#)([^)#]+)", f.read_text(encoding="utf8")):
            assert (f.parent / link).exists(), (f.name, link)


def test_director_example():
    from dsl import director

    text = read("docs/DIRECTOR.md")
    plan = json.loads(re.search(r"```json\n(.*?)```", text, re.S)[1])
    assert director.valid(plan)
    fields = re.findall(r"^\| ([\w, ]+) \|", text[text.index("| Field of a scene") :], re.M)
    named = {w.strip() for row in fields for w in row.split(",")}
    assert set(director.SCENE) <= named, set(director.SCENE) - named


def test_memory_and_brief_tables(root):
    """Every key and goal that the program knows is described, and the examples run."""
    from dsl import memory
    from perception import brief, verify

    text = read("docs/DIRECTOR.md")
    for key in [*memory.LISTS, *memory.TABLES, *memory.WORDS, "approved", "rejected"]:
        assert re.search(rf"\b{key}\b", text), key
    goals = read("docs/BRIEF.md")
    assert all(re.search(rf"\b{k}\b", goals) for k in brief.GOALS), [k for k in brief.GOALS if k not in goals]
    assert run("PROJECT new x 320x180 30fps\nSHAPE add circle AS hook-shot\nTEXT add Hi AS hook-text1")["status"] == "ok"
    block = re.search(r"```text\n(MEMORY.*?)```", text, re.S)[1]
    for line in block.splitlines():
        if "Oswald" not in line:  # Depends on the fonts of the computer
            r = run(line)
            assert r["status"] == "ok", (line, r)
    assert len(verify.KNOWN) == sum(map(len, verify.STAGES.values()))


def test_perception_commands_are_described():
    from dsl.runner import MOMENTS

    text = read("docs/PERCEPTION.md") + read("docs/DSL.md")
    for what in [*MOMENTS, "visibility", "typography", "differences"]:
        assert f"INSPECT {what}" in text or f"\\|{what}" in text, what
