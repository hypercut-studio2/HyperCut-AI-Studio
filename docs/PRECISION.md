# Exact timing

HyperCut measures the finished film: what is drawn and what is mixed. With that you can see and move things in steps of 0.01 seconds, and put cuts, titles and effects on the beat of the music.

## What is possible, and what is not

A film is a row of still pictures, so a cut can only happen with a new picture. The sound has no such steps.

| Pictures a second | One picture lasts | A cut can be this far from a beat at best |
|---|---|---|
| 25 | 40 ms | 20 ms |
| 30 | 33.3 ms | 16.7 ms |
| 60 | 16.7 ms | 8.3 ms |
| 100 | 10 ms | 5 ms |

So steps of 0.01 s are exact for sound at any rate, and exact for pictures from 100 a second on. Below that `SYNC fix` takes the closest picture, and `CLIP nudge` says when a step falls between two of them (`between_frames`). Such an edge is seen with the next picture. `PROJECT rate 60fps` halves the distance. The export then takes about twice as long. Footage with 30 pictures a second shows each picture twice, but cuts, titles and effects get finer.

## The very small timeline

Press **0.01 s** above the timeline, or D. It shows half a second to four seconds around the playhead: every single picture, a ruler in hundredths, the sound, the hits and beats of the music, and each edge with its distance to the beat.

- Drag an edge, or choose it and use the buttons **1 picture**, **0.01 s** and **On the beat**. The arrow keys move it by one picture, with Shift by 0.01 s.
- **Everything on the beat** moves all cuts, titles and effects that are close to a beat. One step takes it back.
- Notes tell what is wrong: a picture of another shot at a cut, a hole, a repeated or black picture, a sound that stops in the middle of a wave, a cut beside the beat. Most have a button **Do it**.

## Commands

| Command | Purpose |
|---|---|
| `INSPECT detail T T [--thumbs]` | The same as numbers, for up to 5 seconds. MCP `inspect.detail` adds one picture of it all |
| `SHEET T T FILE.png --detail` | Every picture with a ruler of 0.01 s, the sound, beats, clips and notes on one sheet |
| `SYNC beats [CLIP]` | Find the exact beat of the music and remember it. `beat:12`, snapping and `HITS beat` use it |
| `SYNC show [CLIP...\|T T] [TO beat\|half\|bar\|hit]` | How many milliseconds each edge is from the beat. Minus is too early |
| `SYNC fix [CLIP...\|T T] [WITHIN T] [TO ...]` | Put them on the closest picture |
| `CLIP nudge ID start\|end\|both\|content BY T` | Move one edge, the whole clip or what it shows by `10ms`, `-10ms` or `1f` |
| `PROJECT rate 60fps` | More pictures a second in a project that exists. All times stay |

`SYNC fix` lets neighbours give and take, so the film keeps its length and no hole appears. Before a shot shows pictures that were cut off, it looks whether they belong to the same shot. If not, the shot starts a little earlier in its file instead. Titles keep ending with their shot. What stays is listed with the reason. Without `WITHIN` nothing moves by more than 120 ms, because something further away is usually meant to be there.

The music is measured once and remembered. When you move or trim it, the beat goes along, and so does every effect with `HITS beat` and every `TIME add ... velocity`.

For a song with an even tempo all beats come from one measurement of the whole piece, so nothing drifts away. When a song was cut, each part gets its own place in time. When musicians play freely, the beat follows them. `steady` in the answer tells which it is, and `exact_ms` how far the hits lie from the beats that were found, on average in the worst ten seconds.

## Times that people write

`2.367` means the picture at 71/30 s, although that is 2.3667. A thousandth of a second counts as rounding, for cuts, for the length of a film and for finding a picture in a file. Files in Matroska and WebM only store thousandths, and each of their pictures is shown once and in order.

## How exact it is

Measured with made-up music whose beats are known, and with the finished file:

| What | Result |
|---|---|
| Tempo of 166 songs with drum machines, some with swing, missing hits, soft drums or noise | None wrong. 23 were counted at half or double speed, mostly below 75 and above 160 beats a minute |
| Beats of these songs | 95 of 100 within 0.23 ms in a usual song, and within 1.6 ms in the worst one |
| Beats of 8 songs whose tempo goes up and down by 2 to 4 percent | 95 of 100 within 0.3 ms |
| Finished film of 20 s at 30 pictures a second, 18 cuts | Every cut on the planned picture. 8.7 ms from the true beat in the middle, 15.9 ms at the most, where 16.7 is possible |
| The same film at 60 | 4.2 ms in the middle, 10.3 at the most. One shot had no footage left, so 19 of 20 edges lie within 8.3 ms |
| Sound in the finished file | 0.22 ms in the middle, 2.3 ms at the most |

- Real music was measured with one song, where nobody knows the true beats. Its strong hits lie within 3.3 ms of the beats that were found, wherever there is a rhythm.
- The helpers were tried once with that song and five short real clips: games, slides and app screens. All 24 cuts and titles of the 30 seconds lie within 16 ms of the beats that were found, and two stray pictures of another shot were taken out.
- Slow, soft music without hits has no beat that could be found. Then `SYNC` says so.
- Half and double tempo are a matter of taste. `TO half` and `TO bar` change what counts.
- The beat is where the attack of a sound begins. Some editors cut a little before it on purpose. `CLIP nudge ID start BY -1f` does that.
- What a screen and loudspeakers add, often 20 to 100 ms, no editor can see.
