# Privacy

HyperCut has no account, telemetry or advertising. Editing, rendering, transcription and detection run on your computer.

## What is stored

Everything is under the workspace folder (`HC_HOME`, default `studio/`).

| Location | Contents |
|---|---|
| project.hcut, backups/ | Timeline, text, undo history with the commands, their time and who made them, saved versions, goals, the plan and the memory of the project, up to 12 recovery copies |
| mattes/ | Exact cut-outs: for each picture of a film a small black and white outline of what was cut out. They can be measured again at any time, so the folder may be deleted |
| jobs/ | Exports that are waiting, running or were interrupted, each with a copy of the project |
| assets/, fonts/, luts/ | Files you imported |
| out/ | Exports and `review-*.mp4` previews |
| proxies/, cache/ | Smaller copies, analysis results, film strips, waveforms, small frame pictures, how a camera moved, and finished parts of an export. `cache/team.tmp` holds the last messages of the team and the names of apps in its seats |

The studio page keeps its own settings in the browser, such as the open panel and whether edges snap. It keeps no media and no text there.

Nothing moves from one project to another by itself. `MEMORY export` writes a file only when somebody asks for it.

Cached analysis can include transcripts and pictures from your media. To remove it, close HyperCut and delete `cache/` and the previews. Deleting text from the timeline does not remove it from undo history or backups. Share an export, or a fresh workspace, when that matters.

## When the network is used

- First source installation downloads Python packages.
- `packaging/models.py`, or choosing a Whisper size that is not present, downloads model files.
- The `/docs` page loads its viewer from a public CDN. The studio does not.
- The seven helpers of the team use no network at all.
- An AI client you connect receives whatever it requests: timeline state, transcripts, frames or clips. A cloud assistant sends that to its provider. Its privacy terms then apply.
- A workspace inside a synced folder such as OneDrive is uploaded by that service.
