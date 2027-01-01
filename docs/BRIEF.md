# Briefs and self-checking

A brief states what the finished video must be. `CHECK` measures it. An agent can then correct its own work instead of guessing.

```json
{
  "goal": "Launch teaser for phones",
  "duration": {"min": 14, "max": 15},
  "size": "1080x1920",
  "loudness": {"target": -14, "within": 1},
  "moves_by": 0.5,
  "longest_shot": 3,
  "on_beat": 0.8,
  "quality": "clean",
  "text": [{"text": "Out now", "from": 12, "seconds": 2}],
  "story": [
    {"id": "hook", "from": 0, "to": 3, "text": "One idea"},
    {"id": "proof", "from": 3, "to": 12}
  ]
}
```

## The loop

1. `BRIEF set 'JSON'`, or `BRIEF load brief.json` from the assets folder.
2. Edit.
3. `CHECK`. Every unmet goal has a measurement and a hint.
4. `CHECK fix` corrects canvas size, loudness and safe quality defects. It keeps a change only if more goals are met and none is lost.
5. Correct the rest by hand and repeat until `passed` is true.
6. `EXPORT final.mp4`, then `CHECK final.mp4` measures the finished file.

`SNAPSHOT` different versions and run `CHECK --versions` to compare them.

## Goals

| Goal | Value | How it is measured |
|---|---|---|
| goal | Text | Not checked |
| duration, cuts | Number or {min, max} | Length. Visible cuts, ignoring titles that pop up |
| size, fps | 1080x1920, 30 | Canvas or file |
| loudness | LUFS or {target, within} | Integrated loudness of the mix |
| longest_shot | Seconds | Longest stretch without a cut |
| on_beat | 0 to 1 | Share of cuts within 50 ms of a detected sound onset |
| moves_by | Seconds | First movement or cut |
| longest_silence | Seconds | Longest quiet stretch |
| quality | clean or no_errors | The QUALITY report |
| text | [{text, from, to, seconds}] | Time on screen, and contrast of at least 3:1 in the rendered picture |
| uses | [IDs] | Assets, scenes or clips that can be seen or heard in the rendered result |
| visible | [ID or {id, part, area, from, to}] | The least visible share of the item itself (part, usually 0.9), and of the canvas (area) |
| story | [{id, from, to, text, uses}] | Each part is filled, and shows its words and media in its own time |
| protect | {snapshot, clips} | Named clips are identical to the snapshot |
| max_megabytes | Number | Needs CHECK FILE |
| verified | structural, sampled or full | Nothing fails and nothing is unchecked at this level of [VERIFY](VERIFY.md) |
| language | en, hi, ar, ja and others | Titles are written in the script of this language. Spelling is not checked |
| palette | [#RRGGBB] | Titles, shapes and cards use these colours, black, white and grey |
| topic, audience, platform, style, mood | Text, or a list for mood | Notes for whoever edits. Not checked |

A goal that cannot be measured is listed under `unchecked`, and the check does not pass.

## What counts as visible

`uses`, `visible` and `story` draw the picture with and without the item and compare the two. An item must change at least 0.01% of the picture, about 14 by 14 pixels in 1080p. The reply lists each item under `seen`, with the moment and share, or under `unseen` with the reason: outside the canvas, behind a named layer, transparent, or the same colour as what lies under it. A few moments are tried first, then up to 48. An item that shows for less than that can be missed. A clip whose picture is covered but whose sound is audible counts for `uses` as heard only. `visible` always asks for the picture. When something cannot be drawn, the goal is unchecked, never passed.

`INSPECT visibility` gives the same measurement for every clip, without a brief.

Until version 0.4 `uses` only asked whether an item was on the timeline. A brief that passed then can fail now, because the item cannot be seen.

## Limits

Text, uses, visible, story and protect are read from the timeline, also when a file is checked. Words inside footage are not read. Text in a scene is checked for time, not contrast. Cut and beat detection can be wrong on unusual pictures or sounds. A pass means these goals are met. It does not mean the video is good.

## Setting goals in the studio

Open Goals next to Run. Enter seconds, width x height without spaces (for example 1080x1920), and each required phrase on its own line. Save goals and use Check. Unchanged phrases retain their time windows. Editing that list replaces its time windows. An existing duration range survives unless you type a new value. Use Undo to recover a previous brief.

Apply format and check uses the selected SOCIAL preset immediately. Save any phrase edits first. It changes the canvas, target duration, title margins and loudness goal without trimming or normalizing. The returned report can fail. Inspect for cropping, use Check for recommended corrections and verify the export separately. See [DSL](DSL.md) for all house targets.

The safe_area goal is a number from 0 to below 0.5. A value of 0.15 reserves 15% along each edge. The check samples top-level timeline titles at start, settled and last-frame times. Inspect moving text between those samples, nested sequences, scene graphics and text inside footage yourself.

The fill_frame goal is `true` or absent. It fails when footage leaves part of the plain background empty along a whole edge, measured in the middle of up to 24 stretches of the timeline. A background colour, gradient, picture or blur that you chose yourself counts as a design. CHECK fix adds a blurred background, because that cuts nothing away.

SOCIAL keeps a length or margin that is stricter than its own. If your length does not fit the platform, the platform's maximum replaces it, and the reply lists the change under `replaced`. Words with animated opacity count only while they are at least half visible.
