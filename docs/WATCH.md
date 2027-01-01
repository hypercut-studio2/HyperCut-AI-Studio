# WATCH: a whole film at a glance

WATCH looks at a whole film at once and answers with a short report and a few pictures. Use it on a reference, on long footage, and on your own film before you call it finished. To edit by frame number use [READ](READ.md).

| Command | Purpose |
|---|---|
| `WATCH [FILM\|timeline] [T T]` | The whole film, or a stretch of it. FILM is an asset or a file in out/ |
| `WATCH mine.mp4 VS reference.mp4` | Two films beside each other, and what the first would have to change to come closer |
| `--pages N` | At most so many pages of shots, 1 to 12. 4 is usual |
| `--full` | Measure every frame of a film of over 3,600 frames. Otherwise every second or third one is measured, and the report says so |
| `--speech`, `--no-speech` | Listen for words, or do not. Without either, films of up to four minutes are listened to |

AI apps use `film.read(film, whole=true)`, with `beside` for a second film. In Python: `hc.watch("raw")`. For any file: `python launcher.py watch film.mp4`. For minutes of footage start it as a job: `render.export("WATCH raw")`.

## What comes back

- **score**: the whole film on one time line, with pictures, shots, movement, light, sound in three colours, hits, beats and words. Look at it first.
- **shots**: the first and the last picture of every shot, and what lies between.
- **moments**: the strongest moments, picture by picture.
- **The report**: length, cuts a minute, effects, light, loudness, tempo, how cuts lie on hits and beats, faults, questions and every shot.

*Faults* are measured: single black frames, empty corners, stray pictures, very short shots, too many flashes, sound that is too loud or cut off. *Questions* are things that an editor may want on purpose.

An empty corner is reported when black with a straight, hard edge appears for a moment. The round tube of a scope, a vignette or something dark in front of the camera is no fault. A dissolve is told from fast movement by how evenly each point of the picture changes.

The pictures are deleted together with those of READ and the preview films by `READ done`, when the person says that the editing is completed. Reports stay.

Numbers show rhythm, light and sound. They say nothing about taste.
