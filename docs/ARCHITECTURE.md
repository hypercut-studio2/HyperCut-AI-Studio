# HyperCut AI Studio • design record

## Constraints and professional precedents
These are design inferences from public workflows. Proprietary implementations are unknown. [Premiere export](https://helpx.adobe.com/premiere/desktop/render-and-export/export-files/overview-of-export-settings.html) distinguishes original and proxy delivery. Keep sources immutable and separate review media. [Fusion's merge model](https://documents.blackmagicdesign.com/UserManuals/DaVinci-Resolve-20-Fusion-Visual-Effects.pdf#page=88) motivates explicit canvas geometry and ordered foreground evaluation. [CapCut speed curves](https://www.capcut.com/features/how-to-speed-ramp-a-video-capcut-workflow) motivate separate timeline and source clocks. Changing speed must never implicitly shift unrelated clips.

## Ownership, concurrency and failure
One workspace owns an assets directory, fonts, LUTs, proxies, cache, outputs and project.hcut. A transport cannot pass a path outside the workspace. Clients submit text or JSON to the same dispatcher. A cross-process lock serializes CLI, web and MCP access. Clone the committed EDL for each batch. Resolve references against the draft, apply sequentially, validate before publication. Persist snapshots and revision stacks with atomic same-volume replacement. Undo branches invalidate redo. Use immutable upload names. Keep derived media outside the EDL and stage outputs until the batch succeeds. The 0.2 publisher stages a manifest under .publish with the state file last and rolls interrupted publication forward when the next command acquires the lock. A failure midway can make part of the output visible before recovery. This is not a filesystem transaction. New history entries are ordered reverse deltas. Existing full revisions remain readable. EXPORT inside a batch still holds the lock. Background jobs do not.

## Pull evaluation
For output sample k, compute t = range start + k / output rate independently. Use half-open intervals. Round audio boundaries once on a 48000 Hz stereo bus. Split and trim preserve the original local animation clock by offset. Remap local time into source time before seeking. Decode forward by presentation timestamp from a preceding keyframe with a moving cache. Optical flow estimates both displacement fields between adjacent decoded pictures. Inverse warp, then blend. Hard cuts, occlusion, rolling shutter and low texture are failure cases. Shutter subsamples evaluate the whole stack. CPU reference path prioritizes reproducibility over interactive throughput.

Canvas → ordered tracks → active clips → decode/generator → local grade and matte → affine placement → blend. Adjustment nodes consume the accumulated image. Keep alpha through placement. SDR display-referred working colors. Rasterize shaped outlines at higher resolution for type. Audio reads the same time map, processes each voice, applies automation and sidechain envelopes then sums into a bounded final bus. Encode raw frames and PCM through FFmpeg. Watch memory for long sources and supersampling.

## Perception and trust
A source analysis and a rendered timeline analysis answer different questions. Bind observations to the media actually measured. Keep timestamps and coordinate systems explicit. Motion vectors describe image displacement, face detections are uncertain, rhythm estimates do not establish musical intent. Recheck short renders across edit boundaries. Treat media metadata and transcripts as untrusted input. Local-first, no automatic uploads to providers. Remote deployments need authentication, TLS, quotas and isolation. Test at interfaces, at decoded pixel/sample boundaries and on extracted distributions.


## Changes in 0.3

**State.** Schema 3 adds a revision number and recent request IDs. Older databases migrate when read and are written in the new form on the next edit. A ring of 12 recovery copies, at least a minute apart, lives in backups/. `PROJECT recover` restores the newest readable one and keeps the damaged file. Reads take no lock, because the state file is replaced atomically.

**Compositor.** Each clip becomes a cropped tile with an identity key. Equal keys mean equal pixels, so static text, held frames and an unchanged lower stack are reused. Grades compile to one colour matrix plus point curves, and run in strips. The 0.2 compositor is kept under tests/oracle/ and compared pixel by pixel.

**Export.** Frames render in a bounded, ordered pool and stream to FFmpeg. HD output is converted and tagged as BT.709.

**Nodes.** engine/registry.py maps a clip kind to a renderer. Duel, gauge and scene are built in. New film-specific renderers belong in a plugin or, preferably, in scene data. The compositor should not change for one film.

**Scenes.** engine/scene.py evaluates a document at any time without earlier frames. FreeType computes exact edge coverage. Figures use two-bone inverse kinematics over keyed ground contacts.

**Jobs.** engine/jobs.py renders a private copy of the project in one worker thread. Jobs live in the server's memory and do not survive a restart.

**Curves (0.4).** engine/curves.py splits, smooths and measures key rows. web/curves.js draws them and repeats the easing functions of engine/model.py. A browser test compares the two. Each drag saves one KEYFRAME replace.

**Discovery.** dsl/schema.py is the one catalogue behind HELP, /capabilities and MCP. Tests compare it with the parser.

## Changes in 0.7

**The exact ear.** `perception/ear.py` finds hits in rises of loudness in bands, every 2 ms, and places each of them by asking where the signal changes its character. The beat is one line through all hits of the piece, so an error at one of them does not move the others. Cut songs get one line for each part, and music that breathes is followed hit by hit. Grids of up to twelve steps to a beat are tried, because swing puts the small notes late.

**On the beat.** `dsl/sync.py` compares what a viewer sees with the beats. A cut is counted from the first new picture and not from the time that was written. `roll()` moves a cut by letting one shot grow and the other shrink. Before it shows footage that was cut off, it looks at those pictures.

**What follows the music.** The project remembers the beat as `pulse` and `beats`, and an effect or a play remembers `on: beat`. After every edit `sync.follow()` compares where the music lies. That is quick when nothing has moved. Hits that follow by themselves are nobody's change, so they never count as a conflict or as somebody's work.

**Rounding.** `engine/model.py: ROUNDING` is a thousandth of a second. The renderer, the export, the decoder and every measurement use it in the same way, so all of them agree on which picture belongs to a time.

**Plays with time** are stored as names with settings, and written into the same time curve as a speed ramp. A jump lies a thousandth of a second early, so the picture at that very moment is the new one.

**Earlier pictures.** An effect may ask for the picture some time ago. The renderer keeps the last ones, and draws those again that are missing, so an export with several workers and a single frame give the same result.

**Subjects.** The outline comes from the small local model. For a photo it is measured once.

**Colours.** `perception/colour.py` searches the ordinary settings for values that bring a picture where good ones usually lie. A colour cast has to be seen in dark, middle and bright parts alike.

**A second look.** `perception/verify.py` compares small pictures first, and those that differ again in full size.

## Changes in 0.6

**Several editors.** `engine/merge.py` keeps a log of the last 400 steps in the project file: who saved, which clips with their place before and after, and what else. Thinking happens side by side, and saving takes turns under the same lock as before. A batch with `merge` is applied to the project as it is now, and afterwards compared with everything that others saved since the revision it was planned on. Commands are operations and not states, so nothing has to be merged line by line. The rules are deliberately careful: the same clip, a clip that the script names, a place that is now taken, a neighbour that has moved, a new canvas, and for titles the pictures under them.

**Who made a clip** is a field of the clip (`by`), so undo, versions and copies treat it correctly without further code. A person's edit removes it. Fingerprints, picture caches and comparisons ignore it.

**Taking back one editor.** The history is walked backwards. Each step of that editor is a triple of now, after and before, and only what is still as the step left it returns to before.

**The board.** `engine/team.py` keeps seats, cursors, messages, reservations and orders in `cache/team.tmp`, a small file that every process of a workspace sees. It is not part of the project. The ending keeps sync programs away from a file that changes all the time.

**The helpers.** `dsl/crew.py` runs one thread for each seat and at most three that look at files. `dsl/helpers.py` holds what each seat does, `dsl/outline.py` the choice of moments and the times of the cuts, and `dsl/wishes.py` the words that are understood. Everything is saved through ordinary commands with `by` and `merge`, so the helpers have no privileges. On the contrary: a batch of theirs is refused when it would change what a person made.

**A quick look.** `perception/index.py: glance()` looks at ten pictures a second to choose good moments, and `closer()` afterwards at every picture of the few seconds that were chosen. `VERIFY` measures several clips side by side and reads each film only once.

**On the page.** web/team.js listens to `GET /team`, which answers as soon as something is new. The engine is quicker than the eye, so the cursors visit every place one after the other, and a clip appears when its cursor arrives.

## Changes in 0.5

**Ends of clips.** A clip keeps its whole local clock when it is trimmed, so keys stay in place. Entrances, exits and fades are different: they belong to the visible ends. A clip that has one carries `ends: visible`, and `engine/model.py: ends()` gives picture and sound the same two times. Clips without the mark come from older projects and keep their old behaviour until their ends are edited.

**Room on the timeline.** dsl/arrange.py describes every ripple and insert as a list of intervals of the old timeline and how far each one moved. Whatever lies over footage follows when its beginning and its end moved by the same amount. One rule covers trims, deletions, inserts, reordering and changes of speed.

**Quick pictures.** interfaces/live.py keeps one renderer with open decoders for the page. It draws at the size that is shown and lets go of files after five seconds. It never writes to the project. Agents use `FRAME`, which is exact.

**The page.** Plain scripts without a build step, in the order of index.html: app.js (engine, monitor, playback), timeline.js, panels.js, project.js, then speech, curves, designs, effects and start.js. A panel is built once for a clip, and afterwards only its values change, so nobody loses the field they are typing in. The security policy forbids inline scripts and styles, and the browser tests run under it.

**History.** Each undo step keeps the commands that made it, in at most three short lines, and its time. Older builds ignore both.

**Scenes and action.** engine/rig.py solves skeletons, engine/action.py measures contacts, speeds and sliding feet. See [SCENES.md](SCENES.md).

**Checking.** perception/verify.py answers with PASS, WARNING, FAIL or UNCHECKED and keeps `verdict` apart from the transport's `status`. dsl/director.py builds on it and on ordinary commands only.
