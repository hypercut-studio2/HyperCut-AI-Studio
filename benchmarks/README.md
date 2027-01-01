# Editing benchmark

Seventy tasks that any editor, person or AI agent can attempt. The scorer reads only the finished video, so everyone is judged by the same rules.

```powershell
.\.venv\Scripts\python.exe benchmarks\run.py make work\bench
```

Give an agent one folder under tasks/ at a time. It contains the media and prompt.txt. Put the results in one folder as trim.mp4, assemble.mp4 and so on, then score them:

```powershell
.\.venv\Scripts\python.exe benchmarks\run.py score work\bench\results
```

Names of tasks after the folder limit any command to them.

## What is asked

| Kind | Tasks | Kind | Tasks |
|---|---|---|---|
| basic | 12 | repair | 3 |
| advanced | 10 | social | 3 |
| graphics | 7 | several cameras | 2 |
| type | 7 | sound and picture | 2 |
| sound repair | 6 | tracking | 2 |
| mixing | 5 | understanding | 2 |
| colour | 4 | instructions | 1 |
| delivery | 3 | references | 1 |

Not covered yet: long films, languages other than English, real camera footage and real speech, moving a project to another computer, phones, and taste. They are the next thirty tasks.

## Other measurements in this folder

`team.py` compares three ways to a first film from the same files: `PLAN`, the four helpers one file at a time, and the four helpers as they are. `memory.py`, `audio_memory.py` and `search/` belong to [MEASUREMENTS.md](../docs/MEASUREMENTS.md).

## Rules for a fair comparison

1. The same AI model, the same prompts and one attempt per task, in a new conversation each time.
2. The agent must not see tasks.py, more_tasks.py, run.py or earlier results.
3. Record the editor version, and in notes.json the number of tool calls, the time and any human help. See the top of run.py.
4. Keep first attempts. Put corrected files in a second folder and use `run.py compare FIRST CORRECTED`. It reports both numbers.
5. Publish every result, including failures.
6. Ask a person who does not know which editor was used to judge the look. The scorer cannot.

## Why the scorer can be trusted, and where not

`run.py validate FOLDER` makes three kinds of films and scores them:

- **References**: solutions by someone who knows the scorer. Every one must pass.
- **Near misses**: edits that look right at first sight and are wrong, such as the same titles half a second late, a bar that turns the other way, or a camera that is 1.4 s out of sync. Every one of the fifty newer tasks has one, and it must fail.
- **Untouched**: the first source file, handed in as it is. Every one must fail.

So a task cannot pass because a file exists or a single pixel changed. Most checks compare every picture with the frame that belongs there.

`reference` proves that the tasks can be done in HyperCut. It is **not** evidence that an AI agent succeeds, or that HyperCut is better than another editor.

The footage is synthetic and carries a barcode of frame numbers. This makes timing objective. It does not test taste, real camera footage or real speech.

## Cut-outs

`python -m benchmarks.cutouts` measures how exact [cut-outs](../docs/CUTOUTS.md) are, on shapes and made-up faces whose true outline is known. `quick` at the end makes a short run. The numbers are in [MEASUREMENTS.md](../docs/MEASUREMENTS.md#exact-cut-outs).
