# HyperCut AI Studio

A video editor that runs on your own computer and that an AI can operate. People use a page in the browser. AI agents and programs use commands, and every edit can be checked, compared and undone. Editing, rendering and checking are free and work offline.

This is version 0.9, an engineering release. [What changed](CHANGELOG.md), [what is planned](ROADMAP.md), [what is and is not covered](docs/COVERAGE.md).

## What makes it different

An AI does not only press the buttons here. It can state the goals, edit, look at its own result, measure it, correct it and prove what it did.

| Step | How |
|---|---|
| State the goals once | [Briefs](docs/BRIEF.md): length, size, loudness, words, shots, items that must be visible |
| Edit | One [command language](docs/DSL.md) behind the page, MCP, REST, WebSocket, command line and [Python](docs/SDK.md) |
| Try without risk | Dry runs with a list of changes, revisions, one undo step per batch, snapshots |
| Share the work | [The team](docs/TEAM.md): seven helpers edit at the same time, each with a cursor you can watch, pause and stop. They run offline by fixed rules. Your own AI apps can take the seats |
| Plan | [PLAN](docs/DIRECTOR.md) drafts scenes from the footage with a reason for each, builds them, reviews them and compares versions |
| Read a film | [READ](docs/READ.md) turns every 5 seconds into one image with 50 numbered pictures and lines with the exact frame of every cut, zoom, flash and hit, before the edit and after it. [WATCH](docs/WATCH.md) shows a whole film at once |
| Decide early | [Two versions](docs/PREVIEW.md) of the strongest moment, A and B, and your answer goes into the project. Then a small preview with sound within a fraction of the time of the export |
| See and measure | [One answer about any stretch](docs/PERCEPTION.md): shots, movement, subjects, picture, sound. It separates measurements from guesses |
| Be exact | [Every picture, 0.01 s and the beat](docs/PRECISION.md): cuts, titles and effects on the picture closest to the music, measured before and after |
| Cut out | [Exact cut-outs](docs/CUTOUTS.md): the white of the eyes, a person, a ball or any thing you click on, followed through every picture. Then fire, darkness, light and 265 other effects work only inside it, or only behind it |
| Correct | `CHECK` names each unmet goal with a measurement and a hint. `CHECK fix` and `PLAN fix` repair what is safe |
| Remember | [Project memory](docs/DIRECTOR.md#project-memory): fonts, colours, approvals, rejections. It stays in the project |
| Deliver | Background exports with progress, or in parts of 5 seconds while the edit goes on, for slow computers, and [a check of the finished file](docs/VERIFY.md) against the timeline |

## Editing

- Tracks, trims, slips, speed curves, multicam with sound alignment, groups, captions from speech, transcript editing
- Closing gaps and changing the order of shots, with titles that go along, and transitions that use footage you cut off
- Curves for every movement, 272 [effects](docs/EFFECTS.md), many of them on the beat, waves whose speed is a number, running back and forward, stutter and other plays with time, [templates](docs/TEMPLATES.md) that fit themselves to the canvas and to your brand
- [Scenes](docs/SCENES.md): motion graphics as data, with cameras, springs, particles, morphing and jointed figures
- Type in many scripts, fonts found by name or by look
- Formulas that write themselves, charts that draw themselves and count up, photos whose subject steps out
- Colours that are measured and corrected, white balance from a click, waveform and vectorscope, a steady picture from a shaky one, noise and haze taken out, masks, keying, offline cutouts, ducking, noise reduction, loudness
- Find a shot by describing it, offline, with one optional download

## The studio page

A timeline with real pictures and sound waves, a monitor on which things can be moved, and panels for the clip, colour, sound, team, versions and commands. Say what you want in a few words, press **Start the team**, and watch seven cursors make a first version. It works on a phone in the same network. [How to use it](docs/STUDIO.md).

## Start

On Windows, extract the archive and run `.\start.bat`, then open http://127.0.0.1:8765. [Installation](docs/INSTALL.md) covers source installs, Linux, macOS, Docker and phones.

To connect an AI, run `.\start.bat config` and merge the printed entry into your MCP client. [Connecting an AI](docs/AI_QUICK_CONNECT.md) covers Claude, ChatGPT and Codex, Gemini and others. [AI_OPERATOR_PROMPT.md](docs/AI_OPERATOR_PROMPT.md) is the complete manual to give to an agent.

A first edit from the command line:

```text
PROJECT new "Hello" 1280x720 30fps
TEMPLATE add title ON V1 AT 0 DUR 3 AS open WITH '{"headline":"Hello"}'
BRIEF set '{"duration":3,"text":[{"text":"Hello","seconds":1.5}],"visible":["open"]}'
CHECK
EXPORT hello.mp4
```

## Use it with your AI

Copy [the ready prompt](docs/PROMPT_FOR_YOUR_AI.md) into your AI app. It tells the AI how to edit your video with HyperCut.

The colour looks are also in [looks](looks/) as `.cube` tables, which other editors can load.

## Limits

- One user on one computer. Do not expose the ports to the internet. [Security](SECURITY.md), [privacy](docs/PRIVACY.md)
- Drawing uses the processor. Heavy colour work and dense scenes are slower than real time. [Measurements](docs/MEASUREMENTS.md)
- Colour is standard dynamic range inside. HDR footage is converted
- Detection of faces, objects, speech and scenes can be wrong. The replies say how each answer was found
- Tested on 64-bit Windows with Python 3.12. The scripts for Linux, macOS and Docker have not been run

No comparison with another editor has been measured, so none is claimed.

## For developers

| Topic | File |
|---|---|
| How the parts fit together | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Setting up, testing, rules | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Making a release | [docs/RELEASING.md](docs/RELEASING.md) |
| REST interface | [interfaces/openapi.json](interfaces/openapi.json), and `/docs` on a running server |
| Editing benchmark | [benchmarks/README.md](benchmarks/README.md) |
| Settings | [examples/settings.env.example](examples/settings.env.example) |

## Licence

HyperCut is free software under the [GNU General Public License, version 3](LICENSE). You may use, change and share it. Whoever passes on a changed version must share its code under the same licence. There is no warranty. [Third-party software](THIRD_PARTY.md) keeps its own licences, and HyperCut does not include any fonts, music or videos.
