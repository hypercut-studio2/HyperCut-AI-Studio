"""The tools that an AI client sees for understanding, planning and checking."""

import asyncio, json
import pytest
from dsl.runner import run
from engine.model import folder
from footage import clicks, save, shot


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    r = folder()
    save(r / "assets/a.mp4", shot(60, 41, balls=[(60, 90, 3, 0, 24)]), clicks([0.5, 1.4], 2))
    assert run("PROJECT new t 320x180 30fps\nIMPORT a.mp4 AS take")["status"] == "ok"
    return r


def call(name, **args):
    """As a client calls it, with checked arguments."""
    from interfaces.mcp_server import mcp

    answer = asyncio.run(mcp.call_tool(name, args))
    if isinstance(answer, tuple):
        return answer[1]
    return [json.loads(c.text) if c.type == "text" else c for c in answer]


def test_every_tool_explains_itself():
    from interfaces.mcp_server import mcp

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert {"execute", "inspect.segment", "inspect.measure", "project.plan", "project.memory", "render.verify"} <= set(tools)
    for t in tools.values():
        assert len(t.description or "") > 40 and t.inputSchema["type"] == "object", t.name
    assert "motion" in json.dumps(tools["inspect.measure"].inputSchema)
    assert len(tools) <= 32  # Long lists cost a model attention


def test_understanding(root):
    r = call("inspect.segment", start="0", end="2", asset="take")
    assert r["status"] == "ok" and r["motion"]["summary"].startswith("things move") and r["subjects"]
    r = call("inspect.measure", what="motion", of=["take"], start="0.5", end="1.5")
    assert r["regions"] and r["start"] == 0.5
    assert run("CLIP add take ON V1 AT 0 AS c")["status"] == "ok"
    assert call("inspect.measure", what="visibility")["clips"]["c"]["state"] == "visible"
    with pytest.raises(Exception, match="flavour"):
        call("inspect.measure", what="flavour")
    r = call("inspect.measure", what="motion", of=["nothere"])
    assert r["status"] == "error" and r["code"] and r["hint"]


def test_plan_build_and_verify(root):
    assert run("""BRIEF set '{"duration":2,"uses":["take"]}'""")["status"] == "ok"
    draft = call("project.plan", action="draft")[0]
    draft.pop("status"), draft.pop("revision")
    assert draft["scenes"][0]["shot"]["asset"] == "take"
    draft["scenes"][0]["text"] = [{"say": "Look", "from": 0.2, "to": 1.8}]
    assert call("project.plan", plan=json.dumps(draft))[0]["counts"]["FAIL"] == 0
    assert call("project.plan", action="build")[0]["clips"] == ["scene1-shot", "scene1-text1"]
    facts, picture = call("project.plan", action="review")
    assert facts["ready"] and picture.type == "image" and len(picture.data) > 4000
    r = call("render.verify", level="structural")
    assert r["level"] == "structural" and r["counts"]["FAIL"] == 0
    assert run("EXPORT a.mp4\nMEMORY approve scene1-shot")["status"] == "ok"
    assert call("render.verify", file="a.mp4")["verdict"] == "PASS"
    r = call("project.memory")
    assert "approved" in r["memory"] and r["check"]["verdict"] == "PASS"
    r = call("project.plan", plan="{")[0]
    assert r["status"] == "error" and r["code"] == "invalid_plan"


def test_sdk(root):
    from hypercut_sdk import HyperCut, HyperCutError

    with HyperCut(workspace=root) as e:
        assert e.inspect("segment", "take", start=0, end=1)["shots"]
        e.brief(duration=2)
        assert e.plan(action="draft")["seconds"] == 2
        e.plan({"scenes": [{"id": "one", "from": 0, "to": 2, "shot": {"asset": "take", "in": 0, "out": 2}}]})
        assert e.plan(action="build")["clips"] == ["one-shot"]
        e.memory("style", "calm")
        assert e.memory("style") == {"style": "calm"}
        assert e.verify(level="structural")["counts"]["FAIL"] == 0
        with pytest.raises(HyperCutError, match="No transition"):
            e.memory("transitions", ["wobble"])
