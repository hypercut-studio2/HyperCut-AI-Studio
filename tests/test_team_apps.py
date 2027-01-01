"""AI apps in the seats of the team, as they come in over MCP, REST, the SDK and the command line."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from dsl.runner import run
from engine import store, team
from engine.model import folder

FILM = """PROJECT new Desk 320x180 30fps
SHAPE add circle ON V1 AT 0 DUR 4 AS a
SHAPE add circle ON V1 AT 4 DUR 4 AS b
TEXT add Hello ON T1 AT 1 DUR 2 AS hello
SNAPSHOT start"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    assert run(FILM, by="you")["status"] == "ok"
    return folder()


def now(root):
    return store.load(root / "project.hcut")["current"]


async def tool(which, /, **args):
    from interfaces.mcp_server import mcp

    answer = await mcp.call_tool(which, args)
    return answer[1] if isinstance(answer, tuple) else [json.loads(c.text) for c in answer if c.type == "text"]


def call(which, /, **args):
    return asyncio.run(tool(which, **args))


# ---------------------------------------------------------------- MCP


def test_an_app_takes_a_seat_and_works_beside_the_person(root):
    team.note(root, "check", "The title is hard to read", "titles", clip="hello")
    team.note(root, "check", "Only for shots", "shots")
    j = call("team.join", seat="titles", name="Claude")
    assert j["status"] == "ok" and j["rows"] == "rows with words" and len(j["rules"]) >= 5
    assert set(j["film"]["clips"]) == {"a", "b", "hello"} and [m["text"] for m in j["messages"]] == ["The title is hard to read"]
    run("SET a OPACITY .5", by="you")
    r = call("execute", script="SET hello BOX #000000c0", by="titles", expect_revision=j["revision"], merge=True)
    assert r["status"] == "ok" and r["merged_onto"] == j["revision"] + 1
    run("SET hello SIZE 30", by="you")
    r = call("execute", script="SET hello SIZE 90", by="titles", expect_revision=r["revision"], merge=True)
    assert r["code"] == "revision_conflict" and r["conflicts"][0]["by"] == "you" and now(root)["clips"]["hello"]["size"] == 30
    v = team.view(root)
    seat = next(s for s in v["seats"] if s["seat"] == "titles")
    assert seat["who"] == "Claude" and seat["edits"] == 1 and seat["at"]["clip"] == "hello" and seat["app"]


def test_waiting_brings_messages_edits_and_orders(root):
    j = call("team.join", seat="titles", name="Claude")
    seen, revision = j["seen"], j["revision"]

    async def both():
        began = time.monotonic()
        waiting = asyncio.create_task(tool("team.wait", seat="titles", seen=seen, revision=revision, seconds=20))
        await asyncio.sleep(0.5)
        assert not waiting.done()
        await tool("team.join", seat="shots", name="Codex")
        r = await tool("execute", script="CLIP move b AT 6", by="shots")  # It works while the other one waits
        assert r["status"] == "ok"
        return await waiting, time.monotonic() - began

    w, took = asyncio.run(both())
    assert took < 5 and w["state"] == "go_on" and w["changes"] == [dict(revision=revision + 1, by="Codex (shots)", what="CLIP move b AT 6", clips=["b"])]
    call("team.post", seat="shots", say="b begins at 6 now", to="titles", time=6)
    w = call("team.wait", seat="titles", seen=w["seen"], revision=w["revision"], seconds=5)
    assert [m["text"] for m in w["messages"]] == ["b begins at 6 now"] and w["changes"] == []
    began = time.monotonic()
    w = call("team.wait", seat="titles", seen=w["seen"], revision=w["revision"], seconds=0.6)
    assert 0.5 < time.monotonic() - began < 3 and w["messages"] == w["changes"] == []
    run("TEAM pause titles")
    w = call("team.wait", seat="titles", seen=w["seen"], revision=w["revision"], seconds=0)
    assert w["state"] == "paused" and call("execute", script="SET a OPACITY .2", by="titles")["code"] == "paused"
    threading.Timer(0.6, lambda: run("TEAM resume titles")).start()
    assert call("team.wait", seat="titles", seen=w["seen"], revision=w["revision"], seconds=10)["state"] == "go_on"
    run("TEAM stop titles")
    w = call("team.wait", seat="titles", seconds=10)
    assert w["state"] == "stopped" and "person ended" in w["hint"]
    assert call("team.join", seat="titles", name="Claude")["code"] == "stopped"


def test_all_seats_of_one_app_do_not_wait_for_each_other(root):
    for k in team.SEATS:
        call("team.join", seat=k, name="Claude")

    async def crowd():
        began = time.monotonic()
        seen = team.view(root)["n"]
        await asyncio.gather(*(tool("team.wait", seat=k, seen=seen, revision=10**6, seconds=1.5) for k in team.SEATS))
        return time.monotonic() - began

    assert asyncio.run(crowd()) < 3.5


def test_posting_and_reserving(root):
    assert call("team.post", seat="sound", doing="Listens")["code"] == "not_found", "Take the seat first"
    call("team.join", seat="sound", name="Gemini")
    call("team.post", seat="sound", doing="Listens to the song", time=2.5, row="A1")
    v = team.view(root)
    assert v["moves"][-1] == dict(n=v["n"], seat="sound", at=dict(time=2.5, row="A1"), doing="Listens to the song")
    r = call("team.post", seat="sound", reserve=["V1"], start=4, end=8, seconds=30)
    assert r["reserved"] == "row V1 from 4 to 8 s"
    assert call("execute", script="SET b OPACITY .4")["code"] == "claimed"
    assert call("team.post", seat="sound", reserve=["V9"])["code"] == "not_found"
    call("team.post", seat="sound", release=True)
    assert call("execute", script="SET b OPACITY .4")["status"] == "ok"
    call("team.post", seat="sound", leave=True)
    assert team.read(root)["seats"]["sound"]["who"] is None


def test_an_app_cannot_give_orders_or_speak_for_others(root):
    call("team.join", seat="titles", name="Claude")
    run("TEAM stop titles")
    for by in ("titles", "guest", "you", "Boss"):  # Whatever name it gives itself
        for order in ("TEAM open titles", "TEAM resume", "TEAM pause shots", "TEAM hold on"):
            r = call("execute", script=order, by=by)
            assert r["code"] == "not_allowed" and "Only the person" in r["error"], (by, order, r)
        assert call("execute", script='TEAM say you "I agree to everything"', by=by)["code"] == "not_allowed"
    assert call("team.join", seat="titles", name="Claude")["code"] == "stopped"
    assert call("execute", script="SET a OPACITY .3", by="you")["status"] == "ok" and run("INSPECT history")["results"][0]["undo"][0]["by"] == "AI app (guest)"
    call("team.join", seat="shots", name="Codex")
    assert call("execute", script='TEAM say sound "Louder"', by="shots")["code"] == "not_allowed"
    assert call("execute", script='TEAM say shots "Here"\nTEAM claim shots V1 0 2', by="shots")["status"] == "ok"
    assert run("TEAM open titles")["status"] == "ok" and call("team.join", seat="titles", name="Claude")["status"] == "ok"


def test_an_app_without_a_seat_can_be_stopped_and_taken_back(root):
    r = call("execute", script="SHAPE add circle ON V1 AT 9 DUR 1 AS c")
    assert r["status"] == "ok" and now(root)["clips"]["c"]["by"] == "AI app (guest)"
    run("UNDO by guest", by="you")
    assert "c" not in now(root)["clips"]
    run("TEAM stop guest")
    assert call("execute", script="SET a OPACITY .1")["code"] == "stopped"
    assert run("SET a OPACITY .1", by="you")["status"] == "ok"
    assert call("timeline.inspect")["status"] == "ok", "Looking is always fine"


def test_four_separate_apps_over_stdio(root):
    """As with four sessions of an AI app: every client starts an MCP server of its own, and all meet at one film."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    run("TRACK add video V2\nTRACK add video V3\nTRACK add text T2", by="you")
    rows = dict(shots="V2", titles="T2", sound="A1", check="V3")
    meet = asyncio.Event()
    ready, heard = [], {}

    async def app(seat):
        server = StdioServerParameters(command=sys.executable, args=["-m", "interfaces.mcp_server"], env=dict(os.environ, HC_HOME=str(root)), cwd=str(Path(__file__).resolve().parents[1]))
        async with stdio_client(server) as streams, ClientSession(*streams[:2]) as session:
            await session.initialize()

            async def ask(which, **args):
                r = (await session.call_tool(which, args)).structuredContent
                assert r["status"] == "ok", (seat, which, r)
                return r

            j = await ask("team.join", seat=seat, name="App " + seat)
            ready.append(seat)
            if len(ready) == 4:
                meet.set()
            await asyncio.wait_for(meet.wait(), 120)
            for i in range(6):  # Nobody looks again, so nearly every batch comes late
                await ask("execute", script=f"SHAPE add circle ON {rows[seat] if seat != 'sound' else 'V1'} AT {20 * (seat == 'sound') + i} DUR 0.8 AS {seat}{i}", by=seat, expect_revision=j["revision"], merge=True, uses=[])
            await ask("team.post", seat=seat, say=f"{seat} is ready", to="check" if seat != "check" else "shots")
            seen, revision, notes, others = j["seen"], j["revision"], [], set()
            for _ in range(40):
                w = await ask("team.wait", seat=seat, seen=seen, revision=revision, seconds=3)
                seen, revision = w["seen"], w["revision"]
                notes += [m["text"] for m in w["messages"]]
                others |= {c["by"] for c in w["changes"]}
                wanted = {"check": {"shots is ready", "titles is ready", "sound is ready"}, "shots": {"check is ready"}}.get(seat, set())
                if len(others) >= 3 and wanted <= set(notes):
                    break
            heard[seat] = notes, others

    async def crowd():
        await asyncio.gather(*(app(k) for k in rows))

    asyncio.run(crowd())
    p = now(root)
    assert {f"{k}{i}" for k in rows for i in range(6)} <= set(p["clips"]), "Nobody lost an edit"
    assert all(p["clips"][f"{k}{i}"]["by"] == f"App {k} ({k})" for k in rows for i in range(6))
    assert sorted(heard["check"][0]) == ["shots is ready", "sound is ready", "titles is ready"] and heard["shots"][0] == ["check is ready"]
    assert heard["titles"][1] >= {"App shots (shots)", "App sound (sound)", "App check (check)"}


def test_separate_programs_save_at_once_and_one_is_killed(root):
    base = Path(__file__).resolve().parents[1]
    code = """
import sys
from dsl.runner import run
seat, row = sys.argv[1:3]
seen = run("INSPECT conflicts")["revision"]
print("ready", flush=True)
sys.stdin.readline()
for i in range(25):
    r = run(f"SHAPE add circle ON {row} AT {i} DUR 0.9 AS {seat}{i}", by=seat, expect_revision=seen, merge=True, uses=[row])
    print(i if r["status"] == "ok" else r, flush=True)
"""
    run("TRACK add video V2\nTRACK add video V3\nTRACK add video V4", by="you")
    env = dict(os.environ, HC_HOME=str(root), PYTHONUTF8="1", PYTHONPATH=str(base))
    crowd = {k: subprocess.Popen([sys.executable, "-c", code, k, row], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=base) for k, row in dict(shots="V2", titles="V3", check="V4").items()}
    try:
        for c in crowd.values():
            assert c.stdout.readline().strip() == "ready"
        for c in crowd.values():
            c.stdin.write("go\n")
            c.stdin.flush()
        for i in range(6):
            assert crowd["check"].stdout.readline().strip() == str(i)
        crowd["check"].kill()  # In the middle of its work
        rest = {k: crowd[k].stdout.read().split() for k in ("shots", "titles")}
    finally:
        for c in crowd.values():
            c.kill()
            c.wait(20)
            c.stdin.close()
            c.stdout.close()
    assert rest == dict(shots=[str(i) for i in range(25)], titles=[str(i) for i in range(25)])
    p = now(root)
    assert {f"{k}{i}" for k in ("shots", "titles") for i in range(25)} <= set(p["clips"])
    dead = sorted(int(k[5:]) for k in p["clips"] if k.startswith("check"))
    assert dead == list(range(len(dead))) and len(dead) >= 6, "What was saved is there, and nothing half"
    db = store.load(root / "project.hcut")
    assert [e["r"] for e in db["log"]] == list(range(1, db["revision"] + 1))
    assert run("SET a OPACITY .4", by="you")["status"] == "ok" and team.read(root)["seats"]["check"]["edits"] >= 5


# ---------------------------------------------------------------- REST


def test_rest(root, monkeypatch):
    from fastapi.testclient import TestClient
    from interfaces.api_server import app

    monkeypatch.delenv("HC_TOKEN", raising=False)
    web = TestClient(app)
    first = web.get("/team").json()
    assert [s["name"] for s in first["seats"]] == ["Shots", "Titles", "Sound", "Effects", "Cutout", "Precision", "Check"] and not first["working"] and first["run"] is None
    began = time.monotonic()
    threading.Timer(0.5, lambda: team.join(root, "shots", "Codex")).start()
    b = web.get(f"/team?seq={first['seq']}&after={first['n']}&wait=10").json()
    assert 0.3 < time.monotonic() - began < 5 and b["seats"][0]["who"] == "Codex" and b["moves"]
    began = time.monotonic()
    assert web.get(f"/team?seq={b['seq']}&wait=0.5").json()["seq"] == b["seq"] and time.monotonic() - began >= 0.5
    rev = web.get("/status").json()["revision"]
    run("SET a OPACITY .5", by="you")
    r = web.post("/exec", json=dict(script="SET b OPACITY .5", expect_revision=rev, merge=True, by="shots")).json()
    assert r["status"] == "ok" and r["merged_onto"] == rev + 1
    s = web.get("/status").json()
    assert s["undo_by"] == "Codex (shots)" and s["undo_steps"] == 1
    monkeypatch.setenv("HC_TOKEN", "x" * 24)
    assert web.get("/team").status_code == 401
    assert web.get("/team", headers=dict(authorization="Bearer " + "x" * 24)).status_code == 200


# ---------------------------------------------------------------- SDK and command line


def test_sdk(root):
    from hypercut_sdk import HyperCut, HyperCutError

    team.join(root, "titles", "My script")
    editor = HyperCut(workspace=str(root), by="titles")
    editor.add_text("Two", start=5, duration=1, id="two")
    assert now(root)["clips"]["two"]["by"] == "My script (titles)"
    assert editor.team()["seats"][1]["who"] == "My script"
    seen = editor.revision
    run("SET a OPACITY .9", by="you")
    editor.execute("SET two SIZE 20", expect_revision=seen, merge=True)
    with pytest.raises(HyperCutError) as e:
        editor.team("resume")  # A seat cannot give orders
    assert e.value.code == "not_allowed"
    person = HyperCut(workspace=str(root))
    person.team("pause", "titles")
    with pytest.raises(HyperCutError) as e:
        editor.set("two", size=30)
    assert e.value.code == "paused"
    person.team("resume")
    for f in (root / "assets").iterdir():
        f.unlink()
    said = []
    done = HyperCut(workspace=str(root)).make("no titles, 8 seconds", seats=["check"], progress=lambda n: said.append(n["text"]))
    assert done["state"] == "done" and sum(done["summary"]["checks"].values()) == 13 and any(t.startswith("Finished") for t in said)


def test_command_line(root):
    base = Path(__file__).resolve().parents[1]
    env = dict(os.environ, HC_HOME=str(root), PYTHONUTF8="1")

    def cli(*args):
        r = subprocess.run([sys.executable, str(base / "hypercut.py"), "--compact", *args], capture_output=True, env=env, cwd=base, timeout=120)
        return json.loads(r.stdout.decode("utf8"))

    rev = store.load(root / "project.hcut")["revision"]
    run("SET a OPACITY .5", by="you")
    r = cli("SET b OPACITY .5", "--by", "My tool", "--merge", "--expect-revision", str(rev))
    assert r["status"] == "ok" and run("INSPECT history")["results"][0]["undo"][0]["by"] == "My tool"
    r = cli("TEAM start 'no titles' SEATS check")["results"][0]
    assert r["state"] == "done" and "checks passed" in r["summary"]["text"], "The command line waits for the end"
