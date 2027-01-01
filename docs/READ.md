# READ: how an AI sees a film

An AI cannot watch a film. It sees single pictures. READ turns every 5 seconds of a film into **one image with 50 small pictures**, 0.1 seconds apart, each with its number, second and frame. Short lines of code say what happens between them. The AI reads this before it edits, plans by frame number, and reads the result again in the same layout.

HyperCut measures every frame, also those that are not shown. Everything runs on your own computer, free and offline.

## The four steps

```text
READ raw 0 5
CLIP add raw ON V1 AT 0f IN 72f OUT 200f AS one
READ timeline 0 5 AFTER raw 0 5
READ done
```

1. **Before the edit** read the footage. Open every image under `pictures` and read the lines.
2. **Edit** with the frame numbers. If the project and the footage have the same number of frames a second, `135f` is frame 135 of both. If not, the text says so. Then give seconds: frame / frames a second.
3. **After the edit** read the timeline AFTER the footage. Correct what stands under *Look again*, and read once more.
4. **When the person says that the editing is completed**, run `READ done`, alone. Never before.

## Commands

| Command | Purpose |
|---|---|
| `READ [FILM\|timeline] [T T]` | One image for every 5 seconds. FILM is an asset or a file in out/. One time alone means 5 seconds from there |
| `READ timeline 0 5 AFTER raw 0 5` | The edit beside the footage. Without times after `raw` the same times are meant |
| `READ timeline 0 5 AFTER` | The edit beside the last plain `READ` of the same place, before you changed it |
| `READ raw FRAME 135` | This one frame in full size, when the small picture is not enough |
| `READ done` | Delete the pictures of READ and WATCH and the [preview films](PREVIEW.md). See below |
| `--pages N` | At most so many images, 1 to 12. `next` in the answer tells how to go on |
| `--large` | Images of 2556 instead of 1540 pixels, for models that look at larger ones |
| `--speech` | Add the words with their frames. Needs the speech model |

AI apps use the tool `film.read(film, start, end, after, frame)`, which returns the text and the images at once. `whole=true` gives the overview of [WATCH](WATCH.md). In Python: `hc.read("raw", 0, 5)`, `hc.read("timeline", 0, 5, after=("raw", 0, 5))`, `hc.read_frame("raw", 135)`, `hc.read_done()`. For any file, without a project:

```text
python launcher.py read film.mp4 0 5
python launcher.py read new.mp4 0 5 after old.mp4 0 5
python launcher.py read film.mp4 frame 135
python launcher.py read done
```

An AI without tools can be given the image and the text by hand. Both lie in out/, or in the folder that the command names.

## How to read the lines

```text
22>23 f127-132: CUT f130 (2.167 s); HIT 1.0 low f130 (2.170 s); light +7%
```

After picture 22 up to picture 23, in the frames 127 to 132, a new shot begins with frame 130, together with a strong deep hit in the sound, and the picture becomes brighter.

| Word | Meaning |
|---|---|
| CUT, DISSOLVE, FADE IN, FADE OUT | A new shot. CUT names its first frame |
| ZOOM, WHIP, SPIN, SHAKE | A quick movement of the whole picture, with the first and the last frame |
| FLASH, DARK BLINK, BLACK, FREEZE | Light, darkness, a picture that stands still |
| STRAY PICTURE, EMPTY CORNER | Probably a mistake |
| HIT, hit | A strong and a weaker hit in the sound: strength up to 1, and whether it is low, mid or high |
| BAR, BEAT | The first beat of a bar and the other beats, when the sound has a clear pulse |
| moves, zoom, tilt | Gentle movement of the whole picture. Percent is a share of its width or height |
| action | Change that is not the camera, and where |
| still, calm | Nothing moves at all, or nothing worth a word |

Pictures with a blue outline and a **+** are extra ones: something is seen there that neither neighbour shows, such as a badge or a muzzle flash of a few frames.

After an edit, changed pictures have a green outline. The text lists what has moved with its clip (`HIT f94 is now f22`), what is new, what was cut away, what is missing, and which clip shows which frames of the footage.

## Clean up

`READ done` deletes only the pictures of READ and WATCH and the small films of PREVIEW and AB. Each is written into a list with its size and fingerprint when it is made. What is not on the list, or was changed since, stays. Footage, sounds, projects and exports are never on it. The short texts stay, and the images can be made again from the film. Pictures that nobody cleared away go after 14 days, the next time READ or WATCH runs. Preview films wait for `READ done`. `dry_run` shows what would go.

The list belongs to one workspace (`HC_HOME`). With several workspaces run it in each.

## Which film to compare

Compare like with like: a preview with the preview before it, an export with an export. A small drawing and a full export of the same film differ a little everywhere, so nearly every picture would get an outline.

`READ timeline` draws the timeline first, with everything in it. With smooth slow motion (`FLOW`) that took four minutes for six seconds. Then make a [preview](PREVIEW.md) and read that file, which took six seconds: `READ preview-2.mp4 0 6 AFTER preview-1.mp4 0 6`.

## What it cannot do

- Nobody has heard the sound. Hits, beats and loudness are measured.
- CUT means that the picture changes completely from one frame to the next. A game or a recording that jumps looks the same.
- Very fast movement of the camera is hard to tell from action. Then trust the pictures more than the percentages.
- The green outline means a visible change. Letters of about 30 pixels in a film of 1080 pixels, or a very gentle change of colour, can be too small for it.
- What a picture means is for the AI to judge. A small sign can be too small in the image: ask for the `FRAME`.
