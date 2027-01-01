# Exact cut-outs

HyperCut can cut something out of a film, picture by picture and finer than a pixel: the white of the eyes, a person, a ball, or any thing you point at. After that an effect can work only inside it, or only behind it. It runs on your computer, without an account and without internet.

```text
FX add shot1 flames IN whites
FX add shot1 darkness OUT person
CUTOUT front shot1 person
```

The first line sets fire to the white of the eyes. The second makes everything behind the person dark. The third puts the person in front of the titles.

## On the page

Choose a clip and open **Cut out exactly** in the panel Clip.

1. Press **Person**, **White of the eyes** or **Eyes**, or press **A thing…** and click on it in the picture. For a ball or a wheel press **Something round…**.
2. A bar shows how far it is. You can go on editing.
3. Press **Effect…** and choose what should happen inside or behind it. **Alone** takes the rest of the picture away. **Before titles** puts it in front of the words.
4. **Look at the edge** shows the outline enlarged. When a part is missing, press **Belongs to it…** and click on that part. When too much was taken, press **Does not…**.

You can also tell the [team](TEAM.md): `30 seconds, fast, fire in the eyes, title "NO LIMITS" behind the person`. The helper Cutout then looks for the shots in which eyes or people are seen best.

## Commands

| Command | What it does |
|---|---|
| `CUTOUT find CLIP WHAT [X,Y] [FRAME T] [AS NAME] [QUALITY Q]` | Follows something through the clip and gives it a name |
| `FX add CLIP EFFECT IN NAME` | The effect works only inside the cut-out |
| `FX add CLIP EFFECT OUT NAME` | The effect works only outside of it |
| `CUTOUT only CLIP NAME`, `CUTOUT only CLIP off` | Everything else becomes see-through, so that a row below shows |
| `CUTOUT front CLIP NAME` | Puts it once more above the titles |
| `CUTOUT fix NAME yes X,Y FRAME T`, `CUTOUT fix NAME no X,Y FRAME T` | This place belongs to it, or does not. The correction is carried on in both directions until it is not needed any more. All other pictures stay as they were |
| `CUTOUT set NAME GROW -2 SOFT 1` | Moves or softens the edge, in pixels of a film that is 1920 wide |
| `CUTOUT again NAME QUALITY ultra` | Measures once more |
| `CUTOUT show`, `CUTOUT drop NAME` | Lists them, or forgets one |
| `INSPECT cutout NAME [FRAME T]` | One picture with the outline enlarged, and the mask beside it |

WHAT is one of these:

| Word | Meaning |
|---|---|
| `whites` | The white of both eyes, without the iris and behind the lashes |
| `irises`, `pupils`, `eyes` | The coloured rings, the black dots, or everything between the lids |
| `person` | The largest person, or with `AT X,Y` the one at that place |
| `subject` | Whatever stands out most |
| `object X,Y` | What lies at that point |
| `box X,Y,W,H` | What fills that box |
| `circle X,Y` or `circle X,Y,R` | A ball, a wheel, a plate. It becomes an exact ellipse |

Numbers are shares of the width and the height. `0,0` is the upper left, `1,1` the lower right. With `FRAME T` they are a place in the finished picture at that time, just as `FRAME T` shows it. Without it they are a place in the first picture of the footage.

The words `whites`, `irises`, `pupils`, `eyes`, `person` and `subject` can be used at once after IN and OUT. They are measured the first time. A clip can be trimmed, moved, slowed down, reversed or held still afterwards, and the cut-out stays on the thing.

## Effects made for it

`flames`, `darkness`, `veins`, `lightning`, `shining`, `laser`, `lava`, `galaxy`, `ice`, `recolour`, `black-smoke`, `sparks`, `neon-line`, `outline-waves` and `dust-away`. Every other effect works as well, for example `FX add shot1 noir OUT person` or `FX add shot1 wavy OUT person SPEED 0.5`. See [EFFECTS.md](EFFECTS.md#inside-a-cut-out).

Flames in an eye turn with the head, go out while the eye is shut, and leave the iris free.

## How much work goes into it

| QUALITY | What happens | For |
|---|---|---|
| `fast` | A picture of 960 pixels, and a question to the model every third picture | Slow computers, long clips |
| `fine` | 1920 pixels, and a question for every picture. This is the usual one | Most films |
| `ultra` | Every pixel of the file up to 8K, and the stronger model if it is there | Strong computers, large screens |

A cut-out is measured once and kept in the folder `mattes/`. A long clip is best measured in the background: send the same words as a job, `JOB submit CUTOUT find shot1 whites`. The edit then finds everything ready.

### The highest precision, on a computer with a graphics card

People are found by a small model that is part of HyperCut. A stronger one can be added. It is free under the MIT licence and looks at 1024 instead of 320 pixels:

```powershell
.\.venv\Scripts\python.exe packaging\models.py --cutout   # 224 MB, once
```

With the Windows program, copy `build/models/cutout-hq.onnx` into `studio/models/`. `QUALITY ultra` then uses it by itself. The graphics card is used when the installed onnxruntime supports it. In a source installation that means `pip install onnxruntime-directml` for any card on Windows, or `onnxruntime-gpu` for NVIDIA, instead of `onnxruntime`. The program for Windows contains the version for the processor. `CUTOUT show` says under `device` and `model` what was really used. When a card gives up, for example for lack of memory, the processor goes on.

This level was written and tested with stand-ins. No computer with a graphics card was at hand, so its speed and its gain are not measured.

## How exact it is

Measured with `python -m benchmarks.cutouts` on made-up shapes and faces whose true outline is known, in compressed films:

| What | How far the edge is off, typically | Worst picture |
|---|---|---|
| Solid things and things that bend | 0.1 to 0.2 pixels | 0.3 pixels |
| Soft edges, out of focus or moving quickly, 6 to 17 pixels wide | 0.3 to 0.7 pixels | 1.0 pixel |
| Hair | 0.9 pixels | 1.8 pixels |
| White of the eyes, 60 pixels wide | 0.7 to 1.3 pixels | 2.7 pixels |

This stays the same from the first to the last picture, also in front of a wall of nearly the same colour. People depend on the model that finds them. See [MEASUREMENTS.md](MEASUREMENTS.md#exact-cut-outs) for all numbers and their conditions.

How it stays exact: every picture gets its own edge, measured in that picture. The film only says where to look. Each place is compared with the colours that lay right there a moment ago, for the thing and for what is behind it, because the two move differently. And the outline of the whole film is remembered, so that nothing can stick to the thing little by little. How soft the edge is, is measured at each place, because a hand that moves quickly has a softer edge than a table.

A pixel on the edge shows a little of both sides. Before an effect is mixed in, the two are separated, so that no thin line of the old wall stays around a person.

## Limits

- The edge can only be as exact as the film. Blur, darkness and strong compression hide it.
- Loose hair in the wind, glass, water and smoke have no clear edge. They get a soft one.
- A person is found by a small model. On a restless background it can lose a dark shoe or take in a chair leg. Look at a few pictures, and use `fix`.
- Eyes must look towards the camera and be at least about 12 pixels wide. For strong effects 40 pixels and more are better. Glasses with reflections, sunglasses and hair over the eyes can hide them.
- Finding eyes works on every skin tone that was drawn for the tests, but in single pictures it still misses dark skin in low contrast more often than light skin. In a film they are looked for again and again, and then followed back to where they begin.
- After a hard cut inside one clip, people and eyes are looked for again. A thing somebody pointed at is only followed inside its own shot.
- The faces in the tests are drawings. Real faces were not used, so try it on your own footage before you rely on it.
