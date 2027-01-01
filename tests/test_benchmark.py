"""The benchmark must accept correct films and refuse edits that only look right."""

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    """The footage is made once for all tests of this file."""
    return tmp_path_factory.mktemp("bench")


def test_tasks_are_complete():
    import run  # noqa: F401  Loads both lists
    from more_tasks import MADE
    from tasks import TASKS

    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids)) == 70
    assert len({t["kind"] for t in TASKS}) >= 14
    assert len({t["prompt"] for t in TASKS}) == 70
    newer = [t for t in TASKS if t["miss"]]
    assert len(newer) == 50
    for t in newer:  # A near miss that equals the solution would prove nothing
        assert t["miss"] != t["solution"] or t.get("miss_export", t["export"]) != t["export"], t["id"]
    old = "a.mp4 b.mp4 c.mp4 subject.mp4 dark.mp4 cam1.mp4 cam2.mp4 talk.wav hits.wav music.wav voice.wav quiet.wav".split()
    assert {f for t in TASKS for f in t["files"]} <= {*old, *MADE}


def test_scorer(stock, tmp_path, monkeypatch):
    import run as bench
    from tasks import TASKS

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    ids = ["trim", "two-cameras", "loudness", "title"]
    folder, effort = bench.reference(stock, ids)
    rows = bench.score(folder, ids)
    assert all(r["passed"] for r in rows), rows
    for t in TASKS:
        if t["id"] in ids:
            shutil.copyfile(stock / "media" / t["files"][0], folder / (t["id"] + ".mp4"))
    assert not any(r["passed"] for r in bench.score(folder, ids))
    assert not bench.score(tmp_path / "nothing", ["trim"])[0]["passed"]


def test_near_misses_fail(stock, tmp_path, monkeypatch):
    """One task of several kinds. `run.py validate` does it for all of them."""
    import run as bench

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    ids = ["stray-frame", "label-the-ball", "name-bar", "remove-hum", "more-contrast"]
    assert bench.validate(stock, ids) == []
    saved = json.loads((stock / "validation.json").read_text(encoding="utf8"))
    assert len(saved["near_misses"]) == 5 and all(any(not c["ok"] for c in r["checks"]) for r in saved["near_misses"])


def test_first_and_corrected_attempts_are_kept_apart(stock, tmp_path, monkeypatch, capsys):
    import run as bench

    monkeypatch.setenv("HC_HOME", str(tmp_path / "studio"))
    good, _ = bench.reference(stock, ["trim", "three-parts"])
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir(), second.mkdir()
    shutil.copyfile(good / "trim.mp4", first / "trim.mp4")
    shutil.copyfile(good / "trim.mp4", first / "three-parts.mp4")  # A wrong first attempt
    shutil.copyfile(good / "three-parts.mp4", second / "three-parts.mp4")
    (first / "notes.json").write_text('{"trim": {"tool_calls": 3, "seconds": 12, "human_help": false}}')
    bench.main("compare", first, [str(second)])
    text = capsys.readouterr().out
    assert "First attempt: 1 of 70" in text and "After correction: 2 of 70" in text and "tool_calls 3" in text
    saved = json.loads((first / "comparison.json").read_text(encoding="utf8"))
    assert saved["first"]["passed"] == 1 and saved["corrected"]["passed"] == 2


def test_unknown_tasks_are_refused(tmp_path):
    import run as bench

    with pytest.raises(SystemExit, match="nonsense"):
        bench.make(tmp_path, ["nonsense"])
