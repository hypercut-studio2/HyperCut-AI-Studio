# Dark ink edit: red, black and white

A recipe for short edits of drawn pictures (manga, anime, ink) that hit on every beat: one hero, one colour, many cuts. Measured frame by frame on an 18.5 s reference at 30 frames a second. Copy the method, never the pictures or characters of a reference.

## How such an edit is built

| Part | Share | What happens |
|---|---|---|
| Who is it | first 30 % | Shots of 1 to 1.7 s. The hero is hidden: a mask, a back, a picture on a screen |
| The world | next 20 % | Shots of 0.5 to 1.1 s. Street, posters, rumours. One shot is almost black |
| He comes | last 50 % | A cut on every beat (0.7 s at 86 beats a minute). Wide and close take turns. The eye comes last |
| Farewell | last 0.5 s | One calm gesture, cut off by the end of the song |

- **Every shot begins fast and ends slowly.** Zoom, position and turn go through `bezier(0.16,1,0.3,1)`: nearly everything happens in the first 6 frames, then a slow drift goes on. Nothing ever stands still.
- **Every cut has its own way**, and neighbours differ in direction. Turn the picture by 2 to 15 degrees while it arrives.
- **Two or three whole-picture events**, not more: one inverted frame, one burnt white, one single frame of an eye.
- **One colour.** Bake a table that sends every colour to black, white or one red. Then pictures from different sources belong together.
- Old film over everything, weak: thin upright scratches and white dust, `old-film AMOUNT 0.3`.

## Which effect for what

| Seen in the reference | Command |
|---|---|
| A scene burns to red and goes dark, the next one rises out of red | `FX add a burn-out SPEED 2`, `FX add b red-burn SPEED 2.8` |
| Long sideways blur over a cut, edges look torn while it settles | `FX add a whip-out SPEED 3.6`, `FX add b whip-in SPEED 2.4 AMOUNT 0.9`. ANGLE 90 for upright ones |
| Falls into a face or a mask | Bring it to the middle with SCALE, X and Y, then `COMPOUND g ON V1 a` and `FX add g dive-out SPEED 3`. An effect on the clip itself works before the camera and would miss it |
| Paper or person cut in two | `FX add a slash-out ANGLE 62 SPEED 1.9` |
| Only a passing light shows the figure | `FX add a sweep-light AMOUNT 1 SIZE 1.5` on a black picture with thin white lines |
| Blood or ink swallows the picture | `FX add a ink-flood AMOUNT 0.6` |
| The eye flares | `FX add a eye-flare AMOUNT "0:0.4,0.2:1"`. When it finds the wrong spot, cut the eye out and use `IN` |
| Into the eye and out again | See below |
| Swords meet | `ink-burst HITS 0,0.27` on a compound as above, with the crossing in the middle, exposure from 2.4 to 0.4 in 4 frames |
| Camera goes back, and the scene was on a screen | Put the clip on the screen with a perspective warp before importing, start SCALE where the screen fills the canvas |
| Lamps go out | Keyframes on `exposure` with `EASE hold` |
| Small kick on hits inside a shot | `FX add a punch HITS ... AMOUNT 0.16` |

A shorter way: SPEED 2 halves the length of an effect at the end of a clip. Keep whole-picture flashes at three a second or fewer.

## Into the eye

The user's favourite moment, so give the last quarter to it. About 27 frames in and 12 out:

1. Face, iris in the middle. Zoom 1.2 to 3.9 within 9 frames, one key a frame, growing by the same factor (`z0 * (z1 / z0) ** u`, u to the power of 1.7).
2. Cut to a macro picture of the same eye when both irises have the same size. Zoom 1.25 to 24 within 12 frames into the pupil, until all is black. Two black frames are enough.
3. Come out of another dark hole, such as the eye of a mask, zoom 11 to 1.2 within 12 frames, fast at first. The focus stays on the hole for the first half and then goes to the face.
4. On the strong hit: `ink-burst`, `rgb-hit`, `shake-hit` and two overexposed frames, all on a compound. `zoom-blur` with a course of AMOUNT follows the dive.

## Jitter and snap to the face

The user asks for this by name. Show the figure for 6 to 9 frames, then 4 frames of hard jitter in the middle of the shot (`jitter-hit` on the frame where it begins, and camera keys that jump to the opposite side every frame), then zoom 2 to 3 times into the face within 6 frames, fast at first. Two or three shots in a film, not everywhere.

## Position and paper

- **Change of place.** Let the figure stand on one side, then slide to the other side while the zoom goes on and the tilt turns from +5 to -7 degrees, within 7 frames (`bezier(0.6,0,0.2,1)`). Good for a figure that stands or leans.
- **Written paper.** Cover posters with small rows of your own words about the story, warped onto the sheet: dark on the paper, white on black ink. Nobody has time to read it, but an empty sheet looks unfinished. `slash-out` turns the letters white for a moment.
- Every eye in the film is a door: also dive into the eye of a mask that floats or is held.

## Speed

Users ask for more speed, not less. Whips settle within 7 frames (`whip-in SPEED 2.4`), burns take 0.2 to 0.25 s, the camera settles within 6 frames, and a zoom-in goes on until the next cut.

## Making the pictures

1. Draw the hero first, as a sheet with two full views and one face. Write one description and repeat it word for word.
2. Give the picture tool two references for each shot: a still for composition only, and the hero. Say "Do not copy its character or its drawing style". Look at every result: a blurred background can come over from the still. Then use one of your own shots as the reference instead.
3. Animate only shots with wind, fire, sparks or a gesture. For the rest a still with a moving camera looks the same at 0.7 s.
4. A clip of 24 pictures a second in a film of 30: use every picture once. It runs a quarter faster and never jerks.
5. Turning needs room. For a turn of t degrees the zoom must be at least cos t + (width / height) x sin t, or corners show. The focus turns with the picture, so turn its offset too.

## Check

Draw the frames 0, 1, 2, 4, 8 after every cut and the last three before it, small and side by side. Then `READ` the export beside the reference. Black for more than four frames at a cut is too long. Count flashes in linear light (WCAG: a tenth of full light, a quarter of the picture, and saturated red on its own), at most three a second. Whites that jump in a jitter count too: keep them half a stop lower there, and never darken the whole scene.
