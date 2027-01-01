import socket, time, httpx
from test_interfaces import service
from dsl.runner import run
from engine.model import folder


def test_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    assert (
        run("PROJECT new t 320x180 30fps\nSHAPE add circle AS dot DUR 3")["status"]
        == "ok"
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def server():
        return service(
            "uvicorn", port, "interfaces.api_server:app", "--port", str(port)
        )

    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c:

        def submit(cmd):
            return c.post("/jobs", json={"command": cmd}).json()["id"]

        def wait(key, state):
            for _ in range(300):
                job = c.get("/jobs/" + key).json()
                if job.get("status") == state:
                    return job
                time.sleep(0.05)
            raise AssertionError(job)

        with server():
            first = submit("EXPORT finished.wav")
            wait(first, "done")
            second = submit("EXPORT partial.mp4 1080p")
            wait(second, "running")
        assert not (root / "out/partial.mp4").exists()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        c.base_url = f"http://127.0.0.1:{port}"
        with server():
            rows = {r["id"]: r for r in c.get("/jobs").json()["jobs"]}
            assert rows[first]["status"] == "done"
            assert rows[second]["status"] == "interrupted" and not rows[second]["url"]
            retry = c.post("/exec", json={"script": "JOB retry " + second}).json()[
                "results"
            ][0]
            wait(retry["id"], "done")
            assert (root / "out/partial.mp4").stat().st_size > 0
            assert run("JOB status " + retry["id"])["results"][0]["status"] == "done"


def test_cli_retry_survives_exit(tmp_path, monkeypatch):
    import json, subprocess, sys

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    assert (
        run("PROJECT new t 320x180 30fps\nSHAPE add circle AS dot DUR 3")["status"]
        == "ok"
    )
    (root / "jobs").mkdir()
    key = "abcdef123456"
    (root / "jobs" / (key + ".json")).write_text(
        json.dumps(
            dict(
                id=key,
                status="running",
                revision=1,
                _args=["EXPORT", "retry.wav"],
                _project=json.loads((root / "project.hcut").read_text())["current"],
            )
        )
    )
    r = subprocess.run(
        [sys.executable, "hypercut.py", "JOB retry " + key],
        capture_output=True,
        check=True,
    )
    job = json.loads(r.stdout)["results"][0]
    assert (root / "out/retry.wav").is_file()
    assert run("JOB status " + job["id"])["results"][0]["status"] == "done"


def test_old_records_and_scratch_go(tmp_path, monkeypatch):
    import os
    from engine import jobs

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setattr(jobs, "KEEP", 2)
    root = folder()
    run("PROJECT new t 320x180 30fps\nSHAPE add circle AS dot DUR 1")
    for name, age in (("tmpold", 13), ("tmpnew", 1), ("keep", 99)):
        (root / "cache" / name).mkdir()
        os.utime(root / "cache" / name, (time.time() - age * 3600,) * 2)
    worker = jobs.Jobs()
    keys = [worker.submit(f"EXPORT {i}.wav", root)["id"] for i in range(2)]
    assert [worker.wait(k, 20)["status"] for k in keys] == ["done"] * 2
    text = (root / "jobs" / (keys[0] + ".json")).read_text()
    assert "_project" not in text
    worker.wait(worker.submit("EXPORT 2.wav", root)["id"], 20)
    names = {p.stem for p in (root / "jobs").glob("*.json")}
    assert keys[0] not in names and keys[1] in names and len(names) == 2
    assert {p.name for p in (root / "cache").iterdir() if p.is_dir()} >= {
        "tmpnew",
        "keep",
    }
    assert not (root / "cache/tmpold").exists()
