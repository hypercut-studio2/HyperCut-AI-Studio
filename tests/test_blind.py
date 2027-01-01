import csv

import pytest
from benchmarks import blind
from engine.model import ff


def test_three_local_standins(tmp_path, monkeypatch):
    home, movie = tmp_path / "trial", tmp_path / "example.mp4"
    ff("-f", "lavfi", "-i", "color=c=blue:s=160x90:d=0.3", "-metadata", "title=ChatGPT", movie)
    blind.prepare(home, movie, "Make a silent edit", 90)
    with pytest.raises(FileExistsError):
        blind.prepare(home, movie, "No overwrite", 60)
    clock = iter([0, 10, 20, 120, 150, 230])
    monkeypatch.setattr(blind, "time", type("Clock", (), {"time": lambda: next(clock)}))
    for editor in blind.EDITORS:
        blind.start(home, editor)
        blind.submit(home, editor, movie)
    blind.blind(home)
    review = home / "review"
    for file in review.glob("*.mp4"):
        assert b"ChatGPT" not in file.read_bytes()
        blind.video(file)
    with pytest.raises(ValueError):
        blind.reveal(home)
    with (review / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["film", *blind.CRITERIA])
        for label in blind.LABELS:
            writer.writerow([label] + [4] * len(blind.CRITERIA))
    result = blind.reveal(home)
    assert {r["editor"] for r in result.values() if r["late"]} == {"Claude"}
    assert all(r["score"] == 24 for r in result.values())
    (home / "Claude/brief.txt").write_text("changed")
    with pytest.raises(ValueError):
        blind.trial(home, "Claude")
