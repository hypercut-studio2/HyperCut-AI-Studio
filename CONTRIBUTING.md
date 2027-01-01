# Contributing

HyperCut has no licence yet, so nobody outside the project can give or receive rights to code. Until the owner chooses one, please report problems and ideas instead of sending code.

## Set up

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Test

```powershell
$env:HC_BROWSER = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
.\.venv\Scripts\python.exe packaging\run_tests.py
```

This runs every test file in a few parallel groups, each with its own temporary folder. `python -m pytest -q -rs` runs the same tests one after another. Without HC_BROWSER the tests of the studio page are skipped. Say so when you report a result.

## Rules

1. Show the problem with a failing test first, then correct it. A test must not pass because one pixel changed or because a file exists.
2. Never weaken a test to make it pass. `tests/oracle/` is a frozen copy of the first compositor and is not edited.
3. Old projects must keep their look. If a new property changes pixels, add it to the tile keys in `engine/render.py` or `engine/type.py`.
4. A new command needs an entry in `dsl/schema.py`, a section in `docs/DSL.md`, and a test. `docs/AI_OPERATOR_PROMPT.md` ends with an exact copy of `docs/DSL.md`.
5. After a change in `web/`, raise the cache name in `web/sw.js`.
6. Measure before you call something faster, and before you call it better than another program.
7. No private media, projects, fonts, models or keys. `python packaging/inspect_release.py` must pass. [How a release is made](docs/RELEASING.md).

[Architecture](docs/ARCHITECTURE.md) explains how the parts fit together.
