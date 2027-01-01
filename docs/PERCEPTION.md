# What the editor can tell about footage

Questions work on an asset, or on the timeline as it is rendered. Everything is computed on this computer and remembered, so a second question about the same footage is quick. Each answer separates what was **measured** from what was only **inferred**.

| Command | Answers |
|---|---|
| `INSPECT segment [ASSET\|timeline] T T` | Everything below for one stretch, in one short answer. Start here |
| `INSPECT motion [ASSET] [T T]` | How much moves and where to, and whether the camera or things move |
| `INSPECT subjects [ASSET] [T T] [--objects]` | Faces, objects and moving regions with their paths, size, speed, and how long they are there |
| `INSPECT continuity [ASSET] [T T]` | Cuts, dissolves and fades, jump cuts, steps in brightness, turns of direction, repeated shots, single odd frames |
| `INSPECT composition [ASSET] [T T]` | Main subject, thirds, balance, room above a face, empty bars |
| `INSPECT audio_sync [ASSET] [T T]` | Cuts against sounds, the offset between what is seen and heard, and drift |
| `INSPECT frames [ASSET] T T` | Every frame of up to 5 seconds, for a close look at a transition |
| `INSPECT detail T T` | The very small timeline: frames, sound every 10 ms, hits, beats, and how far each edit is from the beat. See [PRECISION.md](PRECISION.md) |
| `INSPECT visibility [CLIP...] [T T]` | How much of each clip reaches the viewer, and why something is unseen |
| `INSPECT typography [CLIP...]` | Real font and weight, size, contrast, reading time, collisions |
| `INSPECT differences VERSION [VERSION]` | When and where two versions look or sound different |
| `INSPECT video ASSET` | The raw measurements. Long |

To see a stretch as pictures with the exact frame of everything between them, use [READ](READ.md). For a whole film at once use [WATCH](WATCH.md).

Older questions stay: `INSPECT events`, `INSPECT search`, `INSPECT safezones`, `FIND`, `TRANSCRIPT`.

## Measured

- **Movement** comes from optical flow on pictures 256 pixels wide, at most 30 a second. One movement of the whole picture is fitted first. What is left over, and is confirmed by the pixels themselves, is a moving region. A region is not recognised. It is only something that moves on its own.
- **Dissolves and fades** follow a change of contrast that only two overlaid pictures have. Slow pans, zooms and changes of brightness do not.
- **Sharpness** is the share of edges that is fine, from 0 to 1. Compare it within the same footage. A soft note appears when a stretch is far below the rest.
- **Visibility** compares the picture with and without a clip.
- **Sound** is measured in steps of 10 ms. The beat for `SYNC` is measured in steps of 2 ms and then placed inside them.

On synthetic footage with known movement, regions were found within 3% of the picture on average and 8% at worst, dissolves within 0.12 s, and an offset between picture and sound within 25 ms. The tests are in tests/test_moments.py. Accuracy on camera footage has not been measured.

## Inferred

- **Faces** come from a frontal-face detector without a confidence. Profiles, small and covered faces are missed.
- **Objects** come from YOLOX with `--objects`, 80 kinds, with a confidence.
- **Words** come from Whisper with `--transcript`.
- **FIND** ranks pictures by their likeness to a description. The closest picture is returned even when the thing is absent.

Numbers of regions, faces and objects hold within one shot. The same person gets a new number after a cut.
