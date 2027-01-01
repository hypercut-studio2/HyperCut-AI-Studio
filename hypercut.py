import argparse, sys, json, os
from pathlib import Path
from dsl.runner import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Atomic HyperCut DSL runner")
    parser.add_argument("script", nargs="?")
    parser.add_argument("-f", "--file", type=Path)
    parser.add_argument("--home", help="Workspace folder")
    parser.add_argument("--dry-run", action="store_true", help="Validate and show a diff")
    parser.add_argument("--expect-revision", type=int)
    parser.add_argument("--by", help="Name of the editor, or a seat of the team")
    parser.add_argument("--merge", action="store_true", help="With --expect-revision: fine unless others touched the same things")
    parser.add_argument("--compact", action="store_true", help="Single-line JSON")
    opts = parser.parse_args()
    if opts.home:
        os.environ["HC_HOME"] = opts.home
    text = (
        opts.file.read_text(encoding="utf-8-sig")
        if opts.file
        else opts.script or sys.stdin.buffer.read().decode("utf-8-sig")
    )
    if text.strip().startswith(("[", "{")):
        text = json.loads(text)
        if isinstance(text, dict):
            text = text["script"]
    from engine.jobs import JOBS
    JOBS.foreground = True
    result = run(text, dry_run=opts.dry_run, expect_revision=opts.expect_revision, by=opts.by, merge=opts.merge)
    print(json.dumps(result, indent=None if opts.compact else 2))
    sys.exit(int(result["status"] != "ok"))
