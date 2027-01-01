"""Offline, operator-timed editing trial. Hand only the review directory to the judge."""
import argparse
import csv
import hashlib
import json
import secrets
import shutil
import time
from pathlib import Path

import av

from engine.model import ff

EDITORS = ("ChatGPT", "Claude", "Antigravity")
LABELS = ("Film-1", "Film-2", "Film-3")
CRITERIA = ("story", "rhythm", "motion", "legibility", "sound_intent", "brief_fit")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def video(path):
    with av.open(str(path)) as media:
        if not media.streams.video or next(media.decode(video=0), None) is None:
            raise ValueError("A decodable video is required")


def prepare(home, footage, brief, seconds):
    if seconds < 1 or not brief.strip():
        raise ValueError("Provide a positive time budget and a brief")
    video(footage)
    home.mkdir()
    private = home / "private"
    private.mkdir()
    source = "source" + footage.suffix.lower()
    prompt = f"{brief.strip()}\nTime limit in seconds = {seconds}\nUse only the supplied footage. Omit credits and editor names."
    for editor in EDITORS:
        workspace = home / editor
        (workspace / "assets").mkdir(parents=True)
        shutil.copyfile(footage, workspace / "assets" / source)
        (workspace / "brief.txt").write_text(prompt, encoding="utf8")
    editors = list(EDITORS)
    secrets.SystemRandom().shuffle(editors)
    write(private / "trial.json", dict(source=source, sha256=digest(footage), prompt=prompt,
                                       seconds=seconds, key=dict(zip(LABELS, editors))))


def trial(home, editor):
    data = read(home / "private/trial.json")
    workspace = home / editor
    if (workspace / "brief.txt").read_text(encoding="utf8") != data["prompt"] or digest(
            workspace / "assets" / data["source"]) != data["sha256"]:
        raise ValueError("The benchmark inputs changed")
    return data


def start(home, editor):
    trial(home, editor)
    write(home / "private" / (editor + ".start"), dict(start=time.time()))
    print("HC_HOME =", home.resolve() / editor)


def submit(home, editor, movie):
    private = home / "private"
    started = read(private / (editor + ".start"))["start"]
    target = private / (editor + ".mp4")
    # Snapshot before validation so the scored entry cannot change during review.
    with movie.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    elapsed = time.time() - started
    try:
        data = trial(home, editor)
        video(target)
        if elapsed < 0:
            raise ValueError("The clock moved backwards")
        write(private / (editor + ".json"), dict(seconds=elapsed, late=elapsed > data["seconds"], sha256=digest(target)))
    except Exception:
        target.unlink()
        raise


def blind(home):
    private = home / "private"
    key = read(private / "trial.json")["key"]
    review = home / "review"
    for editor in EDITORS:
        if digest(private / (editor + ".mp4")) != read(private / (editor + ".json"))["sha256"]:
            raise ValueError("A submitted film changed")
    review.mkdir()
    for label, editor in key.items():
        # Strip container tags, chapters and extra tracks without changing the pictures.
        ff("-i", private / (editor + ".mp4"), "-map", "0:v:0", "-map", "0:a:0?",
           "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1", "-c", "copy",
           review / (label + ".mp4"))
    with (review / "scores.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["film", *CRITERIA])
        for label in LABELS:
            writer.writerow([label] + [""] * len(CRITERIA))


def reveal(home):
    private = home / "private"
    key = read(private / "trial.json")["key"]
    with (home / "review/scores.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(row["film"] for row in rows) != sorted(LABELS):
        raise ValueError("Rate each film once")
    results = {}
    for row in rows:
        if any(row.get(c) not in ("1", "2", "3", "4", "5") for c in CRITERIA):
            raise ValueError("Each criterion needs a human score from 1 to 5")
        editor = key[row["film"]]
        results[row["film"]] = dict(editor=editor, score=sum(int(row[c]) for c in CRITERIA),
                                    **read(private / (editor + ".json")))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "start", "submit", "blind", "reveal"):
        cmd = commands.add_parser(action)
        cmd.add_argument("home", type=Path)
        if action == "prepare":
            cmd.add_argument("footage", type=Path)
            cmd.add_argument("brief")
            cmd.add_argument("seconds", type=int)
        if action in ("start", "submit"):
            cmd.add_argument("editor", choices=EDITORS)
        if action == "submit":
            cmd.add_argument("movie", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    result = dict(prepare=prepare, start=start, submit=submit, blind=blind, reveal=reveal)[action](**args)
    if result:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
