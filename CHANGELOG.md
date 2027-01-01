# Changelog

## 0.9.0

- First public release, under GPL v3. Colour looks as `.cube` files in `looks/`, and a ready prompt for any AI in `docs/PROMPT_FOR_YOUR_AI.md`.

- **New effect `water-drop`.** One splash on calm water that only bends the picture, for a handshake, a touch or a landing.

- [Shared editing workflow](docs/WORKFLOW.md) for all assistants. A/B is by request only. Explicit ranges measure only those seconds. Fast mode skips preview prompts and reuses compatible review frames. Five editable technique examples, memory-aware render workers and an offline blind trial are available.

### New

- **The mini window.** `MINI on 240p EVERY 4m` and `MINI open` show a small window with a low preview of the whole film that follows the AI's work (drawn by a separate low-priority process after a step that changed the film), the current step, the cuts and measured advice (same transition three times in a row, no colour grade, one font and colour for all text, more than three flashes a second, shots too short to see). The person can write notes and drag a cut; the AI's next command carries them as `person_note`. New: `engine/mini.py`, `web/mini.html`, `web/mini.js`, `web/mini.css`, `tests/test_mini.py`.

- **58 famous effects, 40 new transitions and 16 new hue-aware colour looks.** Added `engine/fxfamous.py`, `engine/fxlooks_new.py` (with 33-point `.cube` tables in `looks/`), and `engine/transitions_new.py`. (272 effects, 46 colour looks and 75 transitions in total.)
- **New look `anime-pop`** and the transition `dive`: `FX add clip anime-pop` gives strong anime colours without burning skin; `TRANSITION between a b dive 0.5s` rushes into the eyes and opens out of white.
- **Smooth transitions and anime shakes.** `TRANSITION between a b zoom-blur 0.4s`, and also whip-left, whip-right, whip-up, whip-down, spin-blur, blur, flash-zoom, impact, rgb-split stretch and dive (rushes into the eyes of the last shot, burns out to white and opens on the next). Both shots move together with a soft start and end, the blur follows their speed, and they change places where both are most blurred, so no edge, gap or black corner is seen. Five effects, 196 in all: `hard-shake`, `soft-shake`, `zoom-shake`, `twitch`, and `impact` on every hit.
- **Best quality, only when somebody asks for it.** `EXPORT film.mp4 BEST` sends every different picture once through the anime upscaler Real-ESRGAN and lets RIFE draw the pictures in between, 60 a second. Cuts and long holds stay as they are. On the page it is under More in the export dialog. It needs both free programs on the computer and takes about 3 seconds for each different picture on a laptop.
- **Eleven effects for dark ink edits, 191 in all.** Burning in and out of one colour, whips with torn edges, a dive into the picture, a sword cut that splits it, a band of light over darkness, rising ink, a glint in an eye, spikes of ink and a torn jitter on a hit. See [docs/EFFECTS.md](docs/EFFECTS.md) and the recipe in [docs/INK_EDIT.md](docs/INK_EDIT.md).
- **READ: an AI reads a film like a page.** Every 5 seconds become one image with 50 numbered pictures, 0.1 seconds apart, with the sound below. Lines of code between them name every cut, dissolve, zoom, whip, shake, flash, black frame, freeze, hit and beat with its exact frame. Every frame is measured. What only the frames between show, such as a badge, is added as a picture. After an edit the same seconds are laid out in the same places: changed pictures have an outline, and the text tells what moved, what is new, what is missing, and where a gap or a black frame is. See [docs/READ.md](docs/READ.md).
- **Quick preview.** `PREVIEW film` makes the whole film in half the size with sound, at up to 30 frames a second. Cuts, lengths and sound are those of the export. Two real films took 29 seconds instead of 395, and 7 instead of 15. After a change only the changed pieces are drawn again. The answer names what is drawn more simply, such as smooth slow motion. `PREVIEW good` notes that you like it, and `EXPORT` warns when nobody has said so.
- **Two versions, A and B.** `AB make` finds the strongest two to three seconds and shows them twice, for example quiet and slow before the hit, then fast jumps and shake on the beat. `AB choose A`, `B`, or a mix such as `B sound=A` applies your answer and writes it into the project's memory. `AB rest` begins with the rest of the film in that style. See [docs/PREVIEW.md](docs/PREVIEW.md).
- `READ done` deletes the pictures of READ and WATCH and the preview films when the editing is completed. It goes by a list with fingerprints, so no footage, sound, project, export or picture of yours can be hit.
- **WATCH** shows a whole film, or two beside each other, as a report and a few pictures. See [docs/WATCH.md](docs/WATCH.md).
- For AI apps: `film.read`. `render.status` has `stop`, which replaces the tool `render.cancel`. In the SDK: `read`, `read_frame`, `read_done`, `watch`, `quick_preview`, `preview_good`, `ab_find`, `ab_make`, `ab_choose` and `ab_rest`. For any file: `python launcher.py read` and `watch`.

## 0.8.0, not published

### New

- **Exact cut-outs.** `CUTOUT find` cuts out the white of the eyes, irises, a person, a circle, or whatever somebody points at, finer than a pixel, and follows it through the clip: also behind something else, after a flash, and when a person walks in later. Every effect can work only inside it or only behind it, titles can stand behind a person, and a wrong place is corrected by pointing at it. In the drawn test films the edge stays within a third of a pixel from the first to the last picture, also when the thing bends or has nearly the colour of the wall behind it, and hair is followed hair by hair. Edges that are out of focus or move quickly stay soft, and no thin line of the old background stays around. On the page: **Cut out exactly**. See [docs/CUTOUTS.md](docs/CUTOUTS.md).
- **A seventh helper, Cutout.** Say `fire in the eyes`, `dark background`, `neon outline around the dancer` or `title behind the person`. It looks for the right shots and does it.
- **61 more effects, 180 in all.** For cut-outs: flames, darkness, red veins, lightning, laser, lava, galaxy, ice, smoke, neon line and more. Openings and endings such as waking eyes, curtains and an old television. Repairs for noise, haze, dark places, soft edges, skin and stripes in the sky. `wavy`, whose SPEED is waves in a second.
- AMOUNT, SPEED, SIZE and ANGLE of an effect can change on the way: `SPEED 0:0.5,2:3`.
- **Export in parts**, only when somebody asks for it. Finished parts of 5 or 10 seconds are exported while the rest is still being edited, and joined without a loss at the end. After a small change only the changed parts are drawn again.
- **Charts** that draw themselves and count up: `CHART add` with columns, bars, lines, areas, pies, rings, large numbers, progress and bars that overtake each other. Numbers can come from a CSV file. Text in scenes can count.
- **A new stabiliser.** It measures the camera with hundreds of points, keeps wanted movements, knows a tripod mode, never cuts off more than allowed, treats each shot on its own, and says how much trembling is left. Position and size of the clip stay free.
- `COLOR balance`: point at something white or grey. `INSPECT scopes`: waveform, parade, vectorscope, histogram and plain remarks.
- Nine more curves for movements, three more speed ramps.
- In the SDK: `cut_out`, `behind`, `steady`, `balance`, `add_chart` and `scopes`. For AI apps: `inspect.cutout` and `inspect.scopes`.

### Corrected

- Speed ramps stood still for a moment between their stretches. Now the speed changes smoothly.
- Trails over a graded picture could look different depending on which worker was faster.
- Films of less than half a second had no pictures in the timeline.
- `STABILIZE` overwrote the position, turn and size of a clip. It no longer touches them. Projects that were stabilised before look as they did.


## 0.7.0, not published

### New

- **Two more helpers, so there are six.** *Precision* puts every cut and title on the picture closest to the beat, closes holes, looks at every single picture around the cuts and takes clicks out of the sound. *Effects* corrects the colours that are wrong, lets the subject of a photo step out, and puts a few effects on the music. Name what you want, such as `rewind` or `cut out the people`, or say `no effects`. See [docs/TEAM.md](docs/TEAM.md).
- **The very small timeline.** Press **0.01 s**: every picture, a ruler in hundredths of a second, the sound, the beats, and edges that move by one picture or 0.01 s. AI apps get the same with `INSPECT detail`, `SHEET --detail` and the tool `inspect.detail`. See [docs/PRECISION.md](docs/PRECISION.md).
- **The exact beat.** `SYNC beats` measures the tempo over the whole piece, also with swing, with a tempo that breathes and after somebody has cut the song. `SYNC show` tells how many milliseconds each cut is from the beat, and `SYNC fix` puts them right. When the music is moved, the beat and everything on it go along.
- `CLIP nudge` moves one edge, the clip or what it shows by `10ms` or `1f`. `PROJECT rate` changes the pictures per second of a project that exists.
- **Plays with time**: rewind (back quickly, then forward again), reverse, boomerang, stutter, scratch, freeze, velocity, slow-hit, rush, ramps and stop-motion. They work on footage, titles and drawn scenes, and the clip keeps its length.
- 43 more effects, 119 in all: 15 that hit on the beat, trails such as echo and light-trail, and six that know the subject from the background.
- `POPOUT` lets the subject of a photo stand in front of its own background, as a sticker, with a shadow or with a glow.
- `COLOR auto` measures and corrects only what is wrong, `COLOR match` makes one shot look like another. Nights, seas, sunsets, forests, slides and app screens stay as they are, and all shots from one film get the same light.
- `FORMULA` sets mathematics with fractions, roots, sums and integrals, and lets it write itself.
- The new abilities are in the SDK as `sync`, `nudge`, `detail`, `play`, `popout`, `colour` and `add_formula`.

### Corrected

- **Recordings in Matroska and WebM** showed every third picture twice and left the next one out, because these files store times in thousandths of a second.
- **A cut at a rounded time**, such as 2.367, appeared one picture late, in one of three cases at 30 pictures a second.
- `VERIFY` called good films damaged when they held many thin lines. What differs in the small drawing is now drawn once more in full size.
- Thin lines, as in drawn circles and curves, no longer melt into a grey area in small pictures and previews.
- `trim` of a scene stroke takes one number. Before, it was refused only when a picture was drawn. Paths with more than 32,000 points are drawn.
- `strobe` could flash more than three times a second with a higher SPEED. Now it cannot, and neither can any other effect that changes the whole picture. BPM now means flashes on the beat.
- The helpers no longer put three pieces of one file after each other, and a film whose files are silent is not called perfect.
- When a helper cannot finish, the summary says that the film is not complete, and what is missing.
- A helper that adds brightness no longer covers a value of 0 that somebody has set.
- While a clip is held for longer than ten seconds, everybody still waits, and a pause during that time counts.
- In templates on the page, numbers with a decimal point can be sent. Scenes on the timeline have their full height.
- A port that is taken does not stop the program. It takes the next free one.
- The effect `burst` could end an export with an error.
- Films with a blurred background export four times as fast: nine seconds of real clips took 61 seconds, now 15. The team uses such a background whenever a clip has another shape than the film.
- A clip that fills the picture but has another size than the film had a faint darker line at its lower or right edge.
- Large projects are saved almost three times as fast. One of 45 MB took 3.7 seconds with every edit, now 1.4.
- An idle program read the whole project again every two seconds. With a film of 45 MB that cost a third of a processor core all day. Now it looks whether the file has changed.

## 0.6.0, not published

### New

- **The team.** Four helpers edit at the same time: Shots, Titles, Sound and Check. Each has a cursor with its name on the page, says what it does and why, and can be paused, stopped or taken back alone. They run offline by fixed rules and need no account and no key. Say what you want in a few words, such as `30 seconds, calm, title "Our summer"`. See [docs/TEAM.md](docs/TEAM.md).
- AI apps can take the same seats over MCP, with three tools: `team.join`, `team.post` and `team.wait`. HyperCut stays free of keys.
- Several editors can save at the same time without losing anything. `merge` applies a batch on top of newer edits, unless somebody touched the same things. Then the answer names who changed what.
- What you made or changed yourself is never moved, cut or removed by the helpers. On your own clips they only add what is missing, such as a fade, and suggest the rest with a button **Do it**.
- `UNDO by titles` takes back the work of one editor and keeps the rest. Undo on the page takes back a whole run at once.
- Speech leads: when somebody talks, whole sentences stay together, other pictures cover the joins, and the music gets quieter, measured on this voice and this music.
- Cuts follow the beat, and the music begins so that it opens up early in the film.
- `make()` and `team()` in the SDK, `--by` and `--merge` on the command line, `GET /team`.

### Corrected

- A JPEG picture can be shown at any moment of its clip. After the second second, looking at a single frame of it failed with a message about another program.
- A film whose length is not a whole number of pictures can be played on the page. That includes most music and many phone clips. Before, only "Check range, even resolution and frame rate" appeared.
- Reading the project at the very moment in which it is saved no longer fails on Windows.
- Captions from speech do not leave a single word alone in the last piece.
- A project whose shape somebody chose, such as upright, keeps it when the first film comes in. Only the usual wide shape follows the footage.

### Faster

- `VERIFY` measures clips side by side and reads every film once instead of again for each clip.
- Several MCP tools can run at the same time, so one long question does not hold up the others.

## 0.5.0, not published

### Corrected

- A fade, entrance or exit sits at the visible end of a clip. On a clip that had been trimmed or split it was never seen or heard before. Clips in older projects change only when somebody edits their ends.
- An effect on `all` stays over the whole edit. It used to end where the edit ended when it was added, and tracks added later lay above it.
- `EXPORT ... HW` never drops the requested quality in silence. If the video chip refuses it or stops, the software encoder takes over and the reply says so.
- `uses` and `story` in a brief ask whether something can be seen or heard, not only whether it is on the timeline.
- The statement about video chips now follows measurements, including the larger files.
- An edit no longer fails, or reports a failure after it was saved, when a virus scanner or a sync program holds a file for a moment.
- Noise reduction no longer makes the sound 25 ms late, and keeps its last moment. This also changes projects that use `AUDIO dsp ... denoise`.
- An export needs about 150 MB less memory at 1080p.
- Remembered speech works in deeply nested Windows folders.
- A hard cut between shots of similar colour is found, and one odd frame no longer counts as two cuts. Things that move no longer look like a zoom of the camera.

### New

- `PLAN`: from a brief to a checked edit. A draft with reasons, a check before building, ordinary clips, a review by scene, safe corrections, ranked versions. See [docs/DIRECTOR.md](docs/DIRECTOR.md).
- `MEMORY`: fonts, colours, people, restrictions, approvals and rejections of one project.
- `INSPECT segment` and single questions about movement, subjects, continuity, composition and synchronisation. Moving things are told apart from a moving camera, and dissolves and fades are found. See [docs/PERCEPTION.md](docs/PERCEPTION.md).
- `VERIFY` with levels and four honest results: PASS, WARNING, FAIL and UNCHECKED. A finished file is compared with the timeline in picture and sound. See [docs/VERIFY.md](docs/VERIFY.md).
- Scenes: skeletons of any shape with inverse kinematics and joint limits, strikes with a wind-up, hit-stop, attachments, mattes, masks, repeats, nested scenes, entrances and letters. `INSPECT scene` measures speeds and contacts, and `SCENE align` moves sparks and shakes to the exact contact. See [docs/SCENES.md](docs/SCENES.md).
- Sound: `AUDIO master` with a limiter that lets no peak through, ready-made voice treatments that measure the noise first, equaliser bands, single filters, and `KEYFRAME audio` for movement that follows the music.
- `INSPECT differences`, `typography` and `visibility`, and the goals `visible`, `verified`, `language` and `palette`.
- Cutting: `RIPPLE` and `INSERT` close gaps and make room, and titles go along with their shots. `TRANSITION between` joins two neighbouring shots with footage that was cut off, and crossfades their sound. `TRANSITION list` shows all of them on your own shots.
- A mixer: `TRACK volume`, `pan` and `solo`, and `INSPECT loudness` for the mix and every track. `AUDIO dsp ... mono` for a voice in one ear.
- `CAPTIONS auto CLIP`: captions in short pieces at the time where the words are heard, also after trimming and moving.
- `ADJUST all` for the colour of the whole film, `off` to take settings away, `UNDO 3`, `INSPECT history` and `versions`, and commands that remove markers, tracks and versions.
- A new studio page: real pictures and sound waves in the timeline, dragging and dropping, snapping, closing gaps, moving things on the picture itself, panels for the clip, colour, sound, plan, project and commands, transitions with previews, versions, history, a phone layout, and settings that are remembered. See [docs/STUDIO.md](docs/STUDIO.md).
- Quick pictures for the page. Going to the next frame takes about 30 ms instead of 300 to 700.
- 70 benchmark tasks instead of 20. Every new one also has an edit that only looks right, and the scorer must refuse it. See [benchmarks/README.md](benchmarks/README.md).
- One list of files that may be shared, an inspection for releases, a clean repository folder and a licence inventory. See [docs/RELEASING.md](docs/RELEASING.md).

### Tests

- The tests for effects, fonts, brands, neon light and fast drawing no longer pass when only one pixel changes, when a substitute font appears or when a picture has the wrong size.

## 0.4, development version

- Curve editor, and commands to shape and measure movement
- Briefs, `CHECK` and safe repairs
- Finding shots by describing them, fonts by name and look
- Templates and brands, 76 effects, neon words
- Transcript editing with approval of single words, camera alignment by sound
- Social formats, exports that survive a restart, bounded memory for long sound
- Two to nine times faster drawing

## 0.3.0

- Fast compositor and parallel export, correct HD colour tags
- Scenes, plugins, `HELP`, dry runs, revisions, recovery copies
- `QUALITY`, `VERIFY`, events, search, background jobs
- More MCP tools, Python SDK, OTIO and EDL export

## 0.2 and 0.1

- First versions: timeline, type, effects, sound, MCP, REST, browser page
