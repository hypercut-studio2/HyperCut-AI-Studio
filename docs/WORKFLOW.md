# One editing workflow for every assistant

ChatGPT, Codex, Claude and Antigravity use the same commands. Start with a separate HC_HOME, the user's brief and the source footage. Run `INSPECT workflow` after creating or opening the project. It reports the mode, recommended steps, available techniques and estimated render worker count. It writes no files to out/.

**Only run A/B analysis or ask for a choice when the user explicitly requests a comparison.** This applies in every mode. Existing choices stay in memory. When the user supplies a range, `AB make 2 4 ABOUT camera` measures those two seconds. Without a range it searches the film. See [comparison commands](PREVIEW.md).

| Project setting | How to review |
|---|---|
| `MEMORY set workflow guided` (default) | Share a small film for feedback. Use `PREVIEW good` only for actual approval. |
| `MEMORY set workflow fast` | Use for direct delivery. Generate a preview only if requested. Export without prompting for preview approval. |

These settings guide the operator. Explicit preview and comparison commands still work. Switching modes never grants approval. The setting follows the project's undo history. An existing project needs no conversion.

## Edit in passes

1. Use READ on the source and study the reference. Identify the main action, quiet holds and actual transients. Record any missing inputs. Choose a visual motif for the brief.
2. Work on a representative passage first. Use `INSPECT techniques` to list examples. Use `INSPECT techniques ink` to get an editable script as text. Adapt its words, timing and track before executing. The example starts at zero and lasts two seconds. Each script uses native scene layers on a fresh track. Use one batch so UNDO removes the whole example.
3. Check a FRAME at contact and peak zoom. Check motion around cuts with READ timeline and compare with the source. Inspect QUALITY and correct defects. Respect the review setting above.
4. EXPORT once ready. Run VERIFY on the delivered file and inspect its verdict. READ the output and check timing, legibility and sound where applicable. Never infer creative approval from automated checks.

| Technique | How to adapt it |
|---|---|
| impact | Place anticipation just before a real accent. At contact freeze the scene clock briefly and catch up before the next beat. |
| depth | Let a foreground detail move faster than distant type. Use the camera drift to bridge a quieter passage. |
| ink | Redraw the two paths to trace a gesture. Offset the second trim so it finishes under the key word. |
| reversal | Replace the Bézier curve with a gesture. Rewind one short section before the follow-through. |
| echo | Pull two coloured copies into one sharp title. End the split before the reading hold. |

## Rendering

Fast mode shares lossless RGBA frames under HC_HOME/cache/review-v1 across timeline READ, draft previews, QUALITY and VERIFY where render settings match. A different geometry, time, project state, asset stamp or sampling method can require another render. Long edits cache a regular sample. The cache holds at most 256 slots of 1 MiB each. Large frames, GPU and some model effects bypass it. Existing preview parts and analysis chunks remain separate. Full-quality export never reads these review slots.

The automatic worker count considers CPU, available memory, picture and source dimensions, and compositing cost at the start of each render. Low memory can reduce it to one. This estimate cannot guarantee that a job fits. Unknown memory uses the existing CPU limit. HC_RENDER_THREADS still overrides automatic selection.

## Offline comparison of editors

Use a fresh directory and a local video. Give each operator only their own folder as HC_HOME and its brief. Run each trial separately under the same conditions. Start the timer immediately before handing over the brief. Submit the finished MP4. Repeat start and submit for Claude and Antigravity.

```text
python -m benchmarks.blind prepare trial footage.mp4 "Cut a 20 second silent vertical highlight" 900
python -m benchmarks.blind start trial ChatGPT
python -m benchmarks.blind submit trial ChatGPT trial/ChatGPT/out/final.mp4
python -m benchmarks.blind blind trial
python -m benchmarks.blind reveal trial
```

Between blind and reveal, give only the review directory and common brief to the judge. Score each film in scores.csv from 1 (fails), through 3 (adequate), to 5 (excellent) for story, rhythm, motion, legibility, intended sound or silence, and fit to brief. Keep times private until scoring ends. Reveal reports totals out of 30 and flags late entries. Exclude late entries from a time-limited ranking.

The harness randomizes labels and strips container metadata. Visible credits, distinctive styles or embedded identifiers can still identify an editor. The operator controls timing and access to the private key. This tool does not call providers or judge the films.
