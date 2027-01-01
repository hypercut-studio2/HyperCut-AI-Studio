# Quick preview, and two versions to choose from

Run `INSPECT workflow` for the current project. Use `MEMORY set workflow fast` for speed or direct export. In fast mode make previews only on request. In guided mode share `PREVIEW film` for feedback and use `PREVIEW good` only after approval. In both modes run A/B analysis, make versions or ask for a choice only when the user explicitly requests a comparison. Check the export with READ.

## Example only when the user requests a comparison and a guided preview

```text
READ raw 0 5
AB make
AB choose B sound=A
AB rest
PREVIEW film
PREVIEW good
EXPORT final.mp4 HW
READ final.mp4 0 5
READ done
```

1. **Read** the footage and make a first edit. See [READ.md](READ.md).
2. Only for that request, **AB make** shows the strongest moment twice, A and then B. Give the film to the person and ask: A, B or a mix?
3. **AB choose** applies the answer and writes it into the project's memory. Edit the rest in this style. `AB rest` makes a beginning.
4. **PREVIEW film** makes a small film with sound. Give it to the person, change what they say, and make another one.
5. **PREVIEW good**, only when the person says that they like it. Then **EXPORT** in full quality and look at the file with READ.
6. **READ done**, only when the person says that the editing is completed.

An AI never answers for the person: not A or B, not *good*, not *done*.

## Quick preview

| Command | Purpose |
|---|---|
| `PREVIEW film [T T]` | The film, or a stretch of it, as `out/preview-1.mp4`, then `preview-2.mp4` and so on |
| `PREVIEW good` | The person likes this version. After another change it counts no more |

- **Size:** half the width and height, 540x960 for an upright Full HD film. Larger films become at most 960 pixels long.
- **Frames:** 30 a second for a film with 60 or 30. In general the film's own rate divided by a whole number, so 24 stays 24 and 50 becomes 25. Every frame of the preview is a frame of the film at the same moment. When a film has 60 frames a second, a cut can be shown up to one sixtieth of a second later.
- **Sound:** mixed from the same project in the same way as in the export.
- **Quicker the second time:** the film is drawn in pieces of about two seconds. Only pieces that were changed are drawn again.
- In guided mode **EXPORT warns** with `preview_not_approved` when there was a preview and nobody has said that this version is good. It does not stop you.

On one laptop a film full of slow effects took 29 seconds instead of 395, and a simple one 7 instead of 15. See [MEASUREMENTS.md](MEASUREMENTS.md#quick-preview).

What is drawn more simply is named in `simpler`:

| In the film | In the preview |
|---|---|
| Smooth slow motion (`FLOW`, `RIFE`) | The nearest real frame, so slow places look a little jerky |
| Motion blur (`PROJECT shutter`) | Left out |
| Exact cut-outs that stand in front, such as a person before a title | The edge is cleaned in a quicker way, which can hardly be seen in a small picture |
| Effects that find the subject by themselves | They look for it five times a second, so the edge can lag behind quick movement |
| Drawing that only works in full size, such as `gauge`, or `PROJECT gpu` | Drawn large and made small, so it is hardly faster |

Everything else is drawn as in the film, only smaller. Fine grain, thin lines and sharpening look softer in a small picture.

## Two versions

| Command | Purpose |
|---|---|
| `AB find [SECONDS]` | The strongest 2.5 seconds, where the hit is, and why |
| `AB make [T T] [ABOUT feel\|camera\|colour]` | Both versions in `out/versions-1.mp4`: A, half a second of black, B. Without times it takes the strongest moment |
| `AB make [T T] JSON` | Your own two versions |
| `AB show` | What was made last |
| `AB choose A`, `AB choose B` | Apply it and remember it |
| `AB choose B sound=A` | A mix: B, but with the sound of A. `AB choose mix sound=A camera=B` takes only these parts |
| `AB rest [CLIP...]` | The chosen commands on the other clips, each with its own hits. One `UNDO` takes it back |

Ready-made choices:

| ABOUT | A | B |
|---|---|---|
| `feel` | Quiet and slow before the hit | Fast jumps and shake on the beat |
| `camera` | One slow push in | A jump closer on the hit |
| `colour` | Warm and soft | Cold and hard |

A version consists of **parts**: time, cuts, camera, shake, colour, words, sound. The words of the person are matched to them: zoom is camera, music is sound, speed is time. Your own versions are written in ordinary commands:

```text
AB make 4 6.5 '{"about":"the hit","A":{"name":"Silent","does":{"sound":["SET {clip} VOLUME 0"]}},"B":{"name":"Hard","does":{"shake":["FX add {clip} shake-hit HITS {hits}"],"camera":["FX add {clip} punch HITS {hit}"]}}}'
```

`{clip}` stands for every clip in the moment, `{sound}` for every clip that is heard at the hit, `{hit}` and `{hits}` for seconds in the clip, `{until}` for the seconds up to the hit in the shot that leads to it, `{start}` and `{end}` for the times of the moment. Commands with `{clip}` can later be used on the rest.

Let A and B differ in **one** clear choice. Two versions that differ in everything teach nothing about taste.

`AB make` changes nothing in the project. `AB choose` splits the clips at the edges of the moment, applies the commands, and writes the choice under `choices` in [MEMORY](DIRECTOR.md#project-memory). When the film was changed in between, make the versions again.

## For AI apps

Everything works through `execute`. For long films start `PREVIEW film` and `AB make` with `render.export` and ask `render.status`. The answer names the `file`: give it to the person to watch. In Python: `hc.ab_make()`, `hc.ab_choose("B", sound="A")`, `hc.ab_rest()`, `hc.quick_preview()`, `hc.preview_good()`, `hc.read_done()`.

## Clean up

Preview films are only made to look at. `READ done` deletes them together with the pictures of READ and WATCH. They are on a list with their fingerprint, so a film that you exported or changed yourself stays, even under such a name. Preview films do not go by themselves before that.

## What it cannot do

- The strongest moment is found by measuring cuts, movement, light and hits. What moves a person can lie somewhere else: name the times yourself.
- `AB rest` follows rules. The same trick in every shot gets dull, so look at the result and vary it.
- A small picture hides small mistakes. Look at the finished export with READ.
