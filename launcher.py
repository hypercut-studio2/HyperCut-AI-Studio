"""Unified HyperCut launcher for desktop, source installs and stdio agents."""

import os, sys, secrets, socket, json
from pathlib import Path

BASE = (
    Path(sys.executable).resolve().parent.parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)


def free_port(wanted):
    """The wanted port, or the next free one when another program holds it."""
    import time

    def free(port):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    for _ in range(12):  # Windows gives a port back a moment after its program has ended
        if free(wanted):
            return wanted
        time.sleep(0.1)
    port = next((p for p in range(wanted + 1, min(65535, wanted + 60)) if free(p)), wanted)
    if port != wanted:
        print(f"Port {wanted} is used by another program or another HyperCut, so this one uses {port}", flush=True)
    return port


def main():
    os.environ.setdefault("HC_HOME", str(BASE / "studio"))
    args = sys.argv[1:]
    mode = args.pop(0) if args else "serve"
    if mode == "config":
        cmd = (
            [sys.executable]
            + ([] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())])
            + ["mcp"]
        )
        print(
            json.dumps(
                {
                    "mcpServers": {
                        "hypercut": {
                            "command": cmd[0],
                            "args": cmd[1:],
                            "env": {"HC_HOME": str(Path(os.environ["HC_HOME"]).resolve())},
                        }
                    }
                },
                indent=2,
            )
        )
        return
    if mode == "mcp":
        from interfaces.mcp_server import mcp

        transport = args[0] if args else "stdio"
        if transport == "stdio":
            # The MCP SDK closes the binary buffers it wraps. Keep the bootloader's
            # streams alive for its final flush by passing duplicate descriptors.
            original_in, original_out = sys.stdin, sys.stdout
            with (
                os.fdopen(os.dup(original_in.fileno()), "r", encoding="utf8") as reader,
                os.fdopen(
                    os.dup(original_out.fileno()), "w", encoding="utf8"
                ) as writer,
            ):
                try:
                    sys.stdin, sys.stdout = reader, writer
                    mcp.run(transport=transport)
                finally:
                    sys.stdin, sys.stdout = original_in, original_out
        else:
            mcp.run(transport=transport)
        return
    if mode == "cli":
        from dsl.runner import run

        from engine.jobs import JOBS
        JOBS.foreground = True
        result = run(" ".join(args) or sys.stdin.buffer.read().decode("utf-8-sig"))
        print(json.dumps(result, indent=2))
        sys.exit(int(result["status"] != "ok"))
    if mode in ("read", "watch"):
        from dsl import reading, watching

        anywhere = (reading if mode == "read" else watching).anywhere
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
        anywhere(args)
        return
    if mode == "capabilities":
        from dsl.schema import describe

        print(json.dumps(describe(" ".join(args)), indent=2))
        return
    port = free_port(int(os.getenv("HC_PORT", "8765")))
    if mode == "mobile":
        os.environ["HC_HOST"] = "0.0.0.0"
        os.environ.setdefault("HC_TOKEN", secrets.token_urlsafe(24))
        print("Private LAN access token:", os.environ["HC_TOKEN"], flush=True)
        for addr in socket.gethostbyname_ex(socket.gethostname())[2]:
            print(f"Phone: http://{addr}:{port}", flush=True)
    elif mode != "serve":
        raise SystemExit("Use serve, mobile, read, watch, config, capabilities, mcp or cli")
    import uvicorn
    from interfaces.api_server import app

    host = os.getenv("HC_HOST", "127.0.0.1")
    if host not in ("localhost", "127.0.0.1") and len(os.getenv("HC_TOKEN", "")) < 20:
        raise SystemExit("Set HC_TOKEN to at least 20 characters")
    print(f"HyperCut AI Studio   http://127.0.0.1:{port}", flush=True)
    from perception.background import start

    stop = start()
    uvicorn.run(
        app, host=host, port=port, loop="asyncio", http="h11", ws="websockets-sansio"
    )
    stop.set()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
