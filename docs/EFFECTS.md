# Ready-made effects

272 effects by name, 75 transitions, and 12 plays with time. All are drawn by code in engine/fx.py, engine/fxmore.py, engine/fxinside.py, engine/fxextra.py, engine/fxink.py, engine/fxshake.py, engine/fxlooks_new.py, engine/fxfamous.py, engine/transitions_new.py and engine/timeplay.py. Nothing is taken from another product. Only the six effects under [Subject and background](#subject-and-background), `POPOUT` and cut-outs of people need a model.

```text
FX list light
FX list light --sheet
FX add all rain AMOUNT 0.7
FX add shot1 cinematic
FX add shot1 glitch FROM 2 TO 2.6
FX add shot1 punch HITS beat
FX add shot1 flames IN whites
FX add shot1 wavy OUT person SPEED 0.5
FX remove shot1 glitch
FX remove all all
TIME add shot1 rewind
POPOUT photo1 STYLE sticker
```

`all` puts the effect over the whole picture, on its own track named fx-all. That layer follows the length of the edit and stays above tracks that are added later. Add `FOLLOW off`, or trim the layer by hand, to keep a fixed length. In a project saved before version 0.5 the layer keeps its old length until the next `FX add all`.

| Setting | Meaning |
|---|---|
| AMOUNT | Strength from 0 to 1. The default is 0.5 |
| IN, OUT | Only inside, or only outside of an [exact cut-out](CUTOUTS.md): `IN whites`, `OUT person`, or its name |
| SPEED | 1 is normal, 2 is twice as fast. For `wavy` it is waves in a second |
| SIZE, ANGLE | For the effects marked below. SIZE 2 is twice as large, ANGLE is a direction in degrees |
| COLOR | For the effects marked COLOR below |
| FROM, TO | Seconds inside the clip. The strength fades over a quarter second at both ends |
| HITS | For effects on the beat: `beat`, `half`, `bar`, `hit`, or times such as `1.2,1.8,2.4` in seconds of the clip |
| BPM, BEAT | An even tempo without music, and the clip second of any beat |
| SEED | A different random arrangement |

Good habits: one look, at most one movement and one overlay at a time. Use strong effects for a moment with FROM and TO, not for a whole video. Look at a FRAME before and after.

## Shakes and smooth transitions for anime edits

The names that edits in CapCut, After Effects and Alight Motion made common, drawn here by our own code.

| Wish | Use |
|---|---|
| Hard shake on a fight | `FX add shot hard-shake AMOUNT 0.6` for the whole shot, or `jitter-hit`, `shake-hit` and `impact` only on the hits |
| Gentle camera float | `soft-shake`, or `handheld` |
| Throbbing zoom with shake | `zoom-shake` |
| A twitch now and then | `twitch` |
| Punch, shake and white light on every hit | `impact` (at most three flashes a second) |
| Smooth cut between two shots | `TRANSITION between a b zoom-blur 0.4s`, also whip-left, whip-right, whip-up, whip-down, spin-blur, blur, flash-zoom, impact, rgb-split, stretch |
| Into a character's eyes and out of the white onto the next shot | `TRANSITION between a b dive 0.5s`. Use it on a close-up of a face; the dive aims a little above the middle |

The smooth transitions move both shots together, slow, fast at the cut, slow again, with the blur of their own speed, and change places where both are blurred most. FX zoom-blur and spin-blur are effects on one clip, the transitions of the same name join two.

## Values that change on the way

AMOUNT, SPEED, SIZE and ANGLE take a course instead of one number. `0.5>3` runs evenly from the first value to the second over the whole clip. `0:0.5,2:3,4:0` names seconds of the clip and the values there.

```text
FX add shot1 wavy SPEED 0:0.3,2:3,3:0.3 AMOUNT 0>0.7 SIZE 1.4 ANGLE 20
```

These waves begin slowly, race in the third second and calm down again. A wave never jumps when its speed changes, because the way it has gone so far is added up.

## Hits

`FX add shot1 punch HITS beat` finds the exact beat of the music on the timeline, as `SYNC beats` does, and puts one hit on each beat. `half` adds the middle between two beats, `bar` takes every fourth beat, and `hit` takes single strong hits, for music without an even beat. After the first time the beat is remembered and used without HITS as well. When the music or the clip is moved, the hits go along.

On a timeline without music, give BPM and BEAT, or your own times. Without either there are two hits a second.

`flash`, `negative-hit`, `light-hit`, `burst` and `strobe` stay at three full flashes a second at most, however quick the music is, because quicker flashing can cause seizures.

## Plays with time

`TIME add CLIP NAME` bends the clock of a clip in a stretch of it. The clip keeps its length and its place, so nothing after it moves. Footage, nested clips, titles and drawn scenes can do it.

```text
TIME add shot2 rewind AT 1.2 FOR 0.8
TIME add shot3 velocity
TIME off shot2
```

| Name | What it does | Settings besides AT and FOR |
|---|---|---|
| rewind | Runs back quickly and shoots forward again | AMOUNT, BACK |
| reverse | Plays backwards | none |
| boomerang | Forward and back, again and again | TIMES |
| stutter | Repeats the same short moment, then jumps on | TIMES |
| scratch | Back and forth like a record under the hand | AMOUNT |
| freeze | Holds still for a moment, then goes on | none |
| velocity | Bursts ahead on every beat and slows down before the next | AMOUNT, BEAT, BPM, HITS |
| slow-hit | Slows down around one moment and speeds up again | AMOUNT |
| rush | Slow at both ends and fast in the middle | AMOUNT |
| ramp-up | Begins slowly and gets faster | AMOUNT |
| ramp-down | Begins fast and gets slower | AMOUNT |
| stop-motion | Few pictures a second, like puppets that are moved by hand | RATE |

AT is counted from the visible beginning of the clip. `rewind` runs back and shoots forward again. BACK says how far it runs back, measured in FOR, and never into footage that was cut off. `velocity` takes the beat of the film. The sound of a clip follows its pictures, so mute it when music plays (`SET shot2 MUTE on`). `KEYFRAME` on time replaces all plays of a clip.

## A photo whose subject steps out

`POPOUT photo1` cuts out the main subject and puts it in front of its own background on the row above. The background goes soft and moves a little less, which gives depth.

| Setting | Meaning |
|---|---|
| STYLE | `sticker` with a white edge, `shadow`, `glow` or `plain` |
| BACK | `blur`, `dim`, `grey` or `keep` |
| ZOOM | How far the subject comes closer until the end. 1.12 is usual |
| COLOR | Of the edge or the glow |

The two layers are linked and stay together. The warning `unclear_subject` means that the model is not sure what the subject is. Look at a FRAME then.

## Colour looks

| Name | What it does |
|---|---|
| autumn | Orange leaves and warm brown shadows |
| black-gold | Black and white where only gold keeps its colour |
| bleach | Silver and harsh, war-film style |
| cinematic | Teal shadows and warm skin, as in many films |
| cool | Fresh and blue |
| cross-process | Film developed in the wrong bath: green lights, blue shadows |
| cyberpunk | Magenta lights, cyan shadows |
| duotone | Two colours only, violet to peach |
| emerald | Green shadows and golden lights |
| anime-pop | Rich, saturated anime colours: pale tones gain most, teal shadows, warm lights |
| faded | Low contrast, matte |
| forest | Deep greens |
| golden-hour | Low evening sun |
| infrared | Trees turn pink as on infrared film |
| matte-blue | Calm, flat and slightly blue |
| moonlight | Day turned into blue night |
| negative | Inverted colours |
| night-vision | Green goggles |
| noir | Hard black and white |
| pastel | Light and gentle |
| pink-sky | Soft pink and violet evening |
| sepia | Brown antique print |
| silver | Soft black and white |
| teal-orange | Strong teal and orange |
| thermal | Heat camera colours |
| vintage | Old photo with soft blacks |
| vivid | Bright, saturated colours |
| warm | Sunny and friendly |
| winter | Cold, pale and clear |
| amber-film | Warm 35mm gold film with clean skin and amber highlights |
| leaf-film | Lush jade greens with soft highlights and calm skin |
| teal-blood | Deep teal shadows paired with punchy crimson reds |
| sunset-orange | Glowing tangerine sunset with soft violet shadows |
| moody-blue | Stormy slate-blue grade with subdued warm tones |
| bleach-bypass | Crisp retained-silver contrast with muted colours |
| vhs-warm | Faded warm tape look with soft lifted blacks |
| y2k-chrome | Cool silver-cyan metallic sheen with clean highlights |
| dark-academia | Rich espresso browns, muted greens and warm paper light |
| manga-ink | High-clarity black-and-white print with soft paper white |
| neon-night | Electric cyan and magenta nightlife with deep clean darks |
| golden-dust | Hazy sunlit amber haze with lifted warm shadows |
| ice-blue | Crisp frosty blue whites and clear glacial shadows |
| crimson-night | Midnight blue darks sliced by deep velvet crimson |
| cotton-candy | Dreamy pastel pink highlights and soft sky-blue shadows |
| retro-sun | 70s faded amber daylight with warm creamy highlights |

## On the beat

Each of these is strongest on the frame closest to a hit and calms down until the next one. See [Hits](#hits).

| Name | What it does |
|---|---|
| blur-hit | Out of focus on every hit, sharp again at once |
| bounce | Hops up on every hit |
| burst | Sparks fly out of the middle on every hit. COLOR |
| flash | A flash on every hit, at most three a second. COLOR |
| flip-sides | Left and right change places on every hit |
| glitch-hit | The picture tears on every hit |
| impact | On every hit: a jump closer, a hard shake that calms, zoom blur and a short white light, at most three a second |
| ink-burst | Spikes of ink and thin rays shoot out of the middle on every hit. COLOR, SIZE |
| jitter-hit | A short hard jitter on every hit: the picture jumps from side to side and its edges tear like a saw. SIZE is how long, SIZE, ANGLE |
| lean | Tilts to the other side on every hit |
| light-hit | Bright parts flare up on every hit |
| multiply | One, four, nine pictures, more on every hit |
| negative-hit | Inverted colours for a moment on every hit, at most three a second |
| punch | Jumps closer with a blur on every hit, then settles |
| rgb-hit | Colours split on every hit and join again |
| shake-hit | A short jolt on every hit |
| spin-hit | Turns a little on every hit and swings back |
| zoom-steps | One step closer on every hit, back after the fourth |
| flashbulb | Crisp camera flash with soft bloom and fast falloff. COLOR |
| heartbeat | Double-thump lub-dub zoom pulse on every hit |
| impact-frame | Black-and-white inverted anime strike frame on every hit. COLOR |
| invert-flash | Brief full colour-invert pop on hits, max 3 a second |
| whip-zoom-punch | Fast zoom punch with directional whip blur on every hit |

## Trails in time

These use earlier pictures of the same clip, or of the whole film with `FX add all`. The result is the same in a preview, in a single frame and in an export with several workers.

| Name | What it does |
|---|---|
| colour-delay | Red, green and blue come from different moments |
| echo | See-through copies follow every movement |
| light-trail | Bright things draw lines of light |
| slit-scan | The lower a line, the older it is, so movement melts |
| smear | Movement leaves a soft blur behind |
| datamosh | Smears stale video blocks along drift like a broken codec |
| double-exposure | Soft zoomed ghost overlay blended like double-exposed film |
| freeze-stutter | Holds a recent frame in rapid stutters then snaps live |
| ghost-trail | Translucent faded after-images trailing recent motion |
| rewind | Plays recent moments backward with faint tracking bands |

## Subject and background

These need the small local model `u2netp` ([MODELS.md](MODELS.md)). Without it the picture stays as it is and a warning says so. On footage every picture is measured, which took about 0.4 s each on the test laptop. On photos it happens once.

| Name | What it does |
|---|---|
| aura | A glowing outline around the subject. COLOR |
| clones | Smaller copies of the subject stand on both sides |
| colour-pop | The subject keeps its colour, the background turns grey |
| dark-background | The background goes dark behind the subject |
| portrait | The background goes out of focus |
| sticker | A white edge around the subject, like cut out of paper. COLOR |

## Inside a cut-out

These were made for something that is [cut out exactly](CUTOUTS.md): eyes, a person, a thing. `FX add shot1 flames IN whites` measures the white of the eyes the first time and then sets fire to it. `OUT person` works behind the person. Without IN and OUT they work on the main subject of the picture.

| Name | What it does |
|---|---|
| black-smoke | Dark smoke rises from it. COLOR, SIZE |
| darkness | Turns black, with a little smoke that creeps out. SIZE |
| dust-away | Crumbles into dust that the wind takes along. ANGLE is where the wind blows to. SIZE, ANGLE |
| flames | Burns: fire fills the area and rises from it. COLOR, SIZE |
| galaxy | A sky full of stars and coloured clouds. SIZE |
| ice | Frozen: pale blue with cracks and small sparkles. SIZE |
| laser | Beams shoot out of it. ANGLE is where to, 0 to the right, 90 up. COLOR, SIZE, ANGLE |
| lava | Glowing rock with a dark crust that breaks open. COLOR, SIZE |
| lightning | Electric flashes crackle in the area and jump out of it. COLOR, SIZE |
| neon-line | Its outline is a neon tube with light running along it. COLOR, SIZE |
| outline-waves | Its outline spreads in waves, again and again or on the beat. COLOR, SIZE |
| recolour | Another colour with the same light and shadow, for eyes, clothes or walls. COLOR |
| shining | Lights up from within and lets light fall around it. COLOR, SIZE |
| sparks | Glowing sparks fly off it. COLOR, SIZE |
| veins | Fine red veins grow into the white of the eye, as under great strain. AMOUNT is how far. COLOR, SIZE |

Most of them reach beyond the edge, as real flames and light do. `veins` branch like real ones and get stronger towards the corners of the eye. `lightning` flickers quickly, but its lines are thin.

## Openings and endings

These work at the beginning or at the end of a clip and leave the rest alone.

| Name | What it does |
|---|---|
| blinds-open | Blinds turn and let the picture in |
| burn-out | Burns down to one colour and goes dark at the end of the clip. COLOR |
| circle-close | A circle closes at the end, waits for a moment and shuts |
| circle-open | A circle opens from the middle, as in old cartoons |
| countdown | Three, two, one, as at the beginning of an old film |
| curtain-close | A red theatre curtain closes at the end of the clip |
| curtain-open | A red theatre curtain is drawn aside |
| dive-out | Falls into the middle of the picture in one colour at the end of the clip. COLOR |
| eyes-close | Closes like eyes that fall asleep at the end of the clip |
| eyes-open | Opens like eyes that wake up, with one blink |
| focus-in | Begins bright and out of focus and becomes sharp |
| mosaic-in | Large squares become smaller until the picture is there |
| red-burn | Comes out of the dark as a print in one colour, then its own colours bloom. COLOR |
| slash-out | A sword cut: one inverted ink picture, then both halves slide apart into black. COLOR, ANGLE |
| tv-off | Goes off like an old television at the end of the clip |
| tv-on | Comes on like an old television |
| whip-in | Flies in as a long blur with torn edges and settles. ANGLE |
| whip-out | Flies away as a long blur at the end of the clip. ANGLE |

## Repair

| Name | What it does |
|---|---|
| clean | Takes out noise. Still parts are averaged over time, moving parts stay sharp |
| clear-air | Takes away haze and fog and brings back distant colours |
| crisp | Sharper without bright lines along the edges, and without more noise |
| light-up | Brightens dark places and leaves lights as they are |
| no-bands | Smooths the steps in skies and other soft gradients |
| smooth-skin | Evens out skin and leaves eyes, hair and edges sharp |

`clean` looks at earlier pictures of the same clip. What stands still is averaged over time, and what moves is smoothed only inside its own picture, so nothing leaves a shadow behind. `crisp` never makes an edge much brighter than its surroundings, which is what makes sharpened films look cheap.

## Movement

| Name | What it does |
|---|---|
| bulge | Swells towards you, like a lens |
| double-vision | Two pictures drift apart and together, as if dizzy |
| earthquake | Hard shaking with blur |
| hard-shake | A hard, fast camera shake with the blur of every jump. The favourite of anime edits. SPEED: jumps |
| fisheye | Wide action-camera lens |
| float | Drifts gently as if on water |
| four-mirrors | One corner reflected into all four |
| handheld | Gentle movement of a camera in the hand |
| heat-haze | Hot air shimmers |
| jelly | Wobbles like jelly after every hit |
| kaleidoscope | Turning six-fold pattern |
| mirror | Left half reflected on the right |
| ripple | Rings spread from the middle |
| water-drop | One drop on calm water: a clear wave runs out once. Starts when its clip starts; put it on an `ADJUST` clip at the moment of the touch |
| shockwave | A ring of pressure runs through the picture on every hit |
| slow-zoom | Creeps closer for the whole clip |
| soft-shake | A calm hand-held float that never jumps. SPEED: how restless |
| spin-blur | Edges whirl around a calm middle |
| split-screen | Three copies side by side, each a little closer |
| swing | Tilts from side to side |
| swirl | Twists around the middle and back |
| tilt-shift | Only a band is sharp, so the world looks like a toy |
| tunnel | A picture in the picture in the picture, without end |
| twitch | Still, then now and then a twitch of two pictures: a jump, a split of colours and a pop. SPEED: how often |
| water | Seen through moving water |
| wave | The picture waves like a flag |
| wavy | Waves run through the picture. SPEED is waves a second, SIZE how long they are, ANGLE where they run to. SIZE, ANGLE |
| zoom-blur | Speed lines towards the middle |
| zoom-pulse | Jumps closer on every beat |
| zoom-shake | The picture throbs closer and back while it shakes, with zoom blur. SPEED: throbs |
| breathing-zoom | Slow calm inhale and exhale push around the center |
| camera-roll | Smooth rolling tilt of the frame with mirrored edges. ANGLE |
| dolly-zoom | Background swells around a steady center like a vertigo shot |
| glass-refraction | Faceted frosted glass shifting light across wavy panes |
| liquid-warp | Smooth oily liquid ripples bending shapes organically |
| mirror-wave | Vertical mirror split rippling smoothly like liquid glass |
| parallax-drift | Layered drift where outer borders glide faster than center |
| speed-ramp | Snappy zoom surge and drift between calm holds |
| spin-zoom-loop | Smooth cycling spin and zoom swell with soft edge blur |
| stutter-zoom | Stepped choppy zoom bursts that snap back in rhythm |
| sway | Gentle pendulum sway left and right with slight tilt. ANGLE |
| vertical-roll | Vertical film-gate roll that loops cleanly across frame |
| wobble | Elastic horizontal and vertical wobble like a loose rig |
| zoom-through | Accelerates forward into the frame with radial speed blur |

## Glitch and TV

| Name | What it does |
|---|---|
| block-glitch | Broken video blocks |
| glitch | Digital tearing in bursts |
| hologram | A blue projection with lines and flicker. COLOR |
| melt | Colours run down as if the picture were melting |
| old-tv | Curved tube with scan lines |
| pixel-sort | Bright pixels run down like wet paint |
| rgb-split | Colours drift apart |
| scan-lines | Fine dark lines of an old monitor |
| signal-loss | The picture rolls and tears as if the aerial had fallen off |
| static | TV snow |
| strobe | Flashes to black, at most three times a second. Can trigger photosensitive viewers |
| vhs-tape | Worn video cassette |
| color-bleed | Smears saturated colour rightward like analog VHS tape |
| crt-bulge | Curved CRT glass with RGB phosphor mask and dark corners |
| lens-fringe | Radial red-cyan chromatic fringing strongest at corners |
| noise-burst | Rhythmic static grain and subtle contrast bursts |
| pixel-melt | Bright regions drip downward in wavy vertical streaks |
| scanline-roll | Drifting bright CRT scan band with soft horizontal ripple |
| signal-tear | Jagged horizontal sync tears snapping rows sideways |

## Light

| Name | What it does |
|---|---|
| bloom | Bright areas glow softly |
| candle-light | Warm light that flickers softly |
| disco | Coloured lights sweep around |
| dreamy | Soft focus with a gentle glow |
| eye-flare | A glint with long rays on the small bright spot in this colour, or on a cut-out. COLOR, SIZE |
| fire-frame | Flames burn along the lower edge. COLOR |
| lens-flare | A sun glare drifts through. COLOR |
| light-leak | Warm light spills over the edge. COLOR |
| neon-edges | Outlines glow on a dark picture. COLOR |
| police-lights | Red and blue light turns in from both sides |
| prism | Edges repeat in the colours of glass |
| rainbow | Soft rainbow light lies over the picture |
| shine | A band of light glides across. COLOR |
| spotlight | A soft circle of light, dark around it |
| sun-rays | Beams from bright areas at the top. COLOR |
| sweep-light | Everything is dark, and only where a band of light passes can it be seen. SIZE, ANGLE |
| anamorphic-streak | Horizontal cinema flare stretching from bright spots. COLOR, SIZE |
| eye-glint | Sharp 4-point star glint flashing on bright detail spots. COLOR, SIZE |
| film-burn-edge | Warm amber-red light burn creeping along frame borders. COLOR |
| glow-outline | Glowing neon contour tracing bright and sharp scene edges. COLOR |
| halation | Red-orange film glow halo around bright specular edges. COLOR |
| lens-dirt | Soft smudges and warm dust catching bright highlights. COLOR |
| light-wipe | Soft glowing bar of light sweeps steadily across the shot. COLOR, SIZE, ANGLE |
| neon-flicker | Soft humming neon edge glow that flickers gently. COLOR |
| power-surge | Electric anime aura waves and sparks surging around frame. COLOR |
| rim-light | Glowing halo hugging strong foreground edges from one side. COLOR, ANGLE |
| shadow-pulse | Outer shadows breathe darker and open in a calm pulse |
| vignette-pulse | Corner vignette swells inward gently on a steady pulse |
| volumetric-beam | Angled shaft of soft dusty light sweeping from above. COLOR, SIZE, ANGLE |

## Weather and particles

| Name | What it does |
|---|---|
| bokeh | Large soft discs of light. COLOR |
| bubbles | Soap bubbles rise |
| butterflies | Butterflies flutter through the picture |
| code-rain | Green signs run down the screen. COLOR |
| confetti | Coloured paper falls |
| dust | Specks float in the light |
| embers | Glowing sparks rise from a fire. COLOR |
| fireflies | Small lights wander and blink. COLOR |
| fireworks | Rockets burst into falling stars |
| fog | Mist drifts across |
| hearts | Hearts float up |
| leaves | Autumn leaves blow past |
| lightning-storm | Lightning behind everything, at most twice a second |
| money | Banknotes fall from the sky |
| petals | Blossom drifts on the wind |
| rain | Heavy rain with streaks |
| rain-on-glass | Drops on a window, with the picture upside down in each of them |
| shooting-stars | Stars fall across the upper part of the picture |
| smoke | Dark smoke rises |
| snow | Snow falls gently |
| sparkle | Bright points twinkle on highlights |
| speed-lines | Drawn lines rush towards the middle. COLOR |
| stars | Flying through stars |
| ash-rain | Soft grey ash flakes drifting diagonally through dim air. COLOR |

## Film and art

| Name | What it does |
|---|---|
| blueprint | White lines on blue paper, like a technical drawing |
| camcorder | Recording display with a running clock |
| chalk | White chalk on a blackboard |
| comic | Printed comic with dots and ink lines |
| film-grain | Fine moving grain of real film |
| film-strip | A strip of film with holes runs through |
| four-greens | Four shades of green in big pixels, like an old pocket game |
| halftone-print | Newspaper dots |
| ink-flood | Ink rises from below over the length of the clip. AMOUNT is how high. COLOR, SIZE |
| letterbox | Wide cinema bars slide in |
| oil-paint | Thick painted strokes |
| old-film | Scratches, dirt and flicker of a silent film |
| pixel-art | Big square pixels |
| polaroid | White instant-photo frame |
| poster | Few flat colours |
| sketch | Pencil drawing |
| stained-glass | Pieces of coloured glass with lead between them |
| vignette | The corners grow dark |
| watercolour | Painted with water: soft areas, paper and darker rims |
| x-ray | Glows from inside like an X-ray picture. COLOR |
| cel-shade | Flat anime shading bands with crisp dark ink outlines |
| depth-blur | Radial bokeh focus blur sharp at center, soft outward. SIZE |
| drop-shadow-pop | Inset card lifted off a soft darkened blurred backdrop |
| film-scratches | Vertical projector scratches, gate hair and vintage dust |
| flicker-cut | Subtle projector gate flicker and tiny organic micro-jump |
| focus-lines | Dense radial manga action lines framing the center. COLOR, SIZE |
| ink-splatter | Dark organic ink drops and sprays framing the borders. COLOR, SIZE |
| line-draw | Clean charcoal ink linework sketch over pale warm paper |
| panel-split | Tilted manga panel gutters dividing the frame dynamically. COLOR, ANGLE |
| paper-tear | Ripped fibrous paper border revealing warm torn edges. COLOR, ANGLE |
| pop-out-3d | Red-cyan anaglyph depth split with gentle stereo drift |
| red-splatter | Crimson splatter accents radiating from corners and edges. COLOR, SIZE |
| screentone | Classic manga Ben-Day halftone dots scaled by brightness |

## New transitions (40)

All 40 work with `TRANSITION between a b NAME 0.3s` and keep the outgoing shot underneath so no black frames or exposed corners appear.

| Name | What it does |
|---|---|
| cube-spin | 3D-style horizontal cube turn joining both shots along a seam |
| page-turn | Outgoing shot curls back like a turning page to reveal the next |
| door-open | Double doors part down the middle revealing the next shot |
| shatter | Polygonal glass shards assemble across the cut with glint |
| glass-break | Spiderweb cracks burst from center into the next shot |
| ink-wipe | Organic ink-brush wave sweeps diagonally across the frame |
| smoke-wipe | Soft billowing mist wipes cleanly into the next shot |
| fire-wipe | Glowing orange flame edge sweeps across into the next shot |
| water-ripple | Concentric water ripples blend both shots together |
| lens-flare-wipe | Cinema flare streak sweeps sideways across the cut |
| light-streak | Diagonal bright light beam slices smoothly across the cut |
| film-roll | Vertical film-strip scroll with frame border between shots |
| vhs-rewind | Tracking bands, chroma smear and rewind pull across cut |
| tv-channel | Quick vertical channel-hop roll with static band into next shot |
| pixelate | Coarsens into big squares at the cut and sharpens into next |
| mosaic | Tile grid snaps in diagonally to reveal the next shot |
| radial-wipe | Soft circular wave expands from center to reveal next shot |
| clock-wipe | Clockwise sweep from 12 o'clock reveals the next shot |
| iris-in | Circular iris expands smoothly from center over previous shot |
| iris-out | Incoming shot closes inward as a shrinking circle cutout |
| split-slide | Opposite sliding halves bring the next shot cleanly together |
| barn-doors | Vertical center seam widens outward revealing the next shot |
| venetian | Horizontal blind slats rotate open to show the next shot |
| zoom-through-cut | Punches forward with zoom blur and lands on the next shot |
| dolly-push | Smooth lateral camera dolly with gentle blur across both shots |
| shutter | Crisp diagonal shutter sweep with subtle light edge |
| glitch-slice | Horizontal digital slices snap across to reveal the next shot |
| datamosh-cut | Drifting macroblocks bleed the next shot over the previous |
| rgb-tear | Red, green and blue tear sideways across the cut and lock |
| shake-cut | Hard impact shake with motion blur peaking right on the cut |
| speed-ramp-cut | Fast ramping zoom-whip surge across cut, settling smoothly |
| blur-slide | Smooth sideways slide paired with heavy mid-cut blur |
| spin-zoom | Spins and zooms through the cut with rotational blur |
| tilt-shift-wipe | Soft moving focus band glides across revealing the next shot |
| mirror-flip | Perspective card flip turning cleanly from one shot to next |
| vertical-roll-cut | Continuous vertical scroll pulling the next shot up |
| ink-bleed | Organic ink blooms spread and merge revealing the next shot |
| petal-sweep | Diagonal sweep trailing soft drifting blossom petals |
| lightning-cut | Jagged electric bolt slashes across revealing the next shot |
| shadow-sweep | Soft angled shadow band glides across hiding the cut |

All 16 new colour looks are also baked as 33-point `.cube` tables in the folder [looks](../looks/) for FFmpeg `lut3d`.

## Limits

- They were looked at on drawn pictures and one landscape photograph. Faces and real footage may need another AMOUNT.
- A higher SPEED cannot raise the three flashes a second, but other lights still flicker. Warn viewers.
- Trails keep earlier pictures in memory, 280 MB at most. After that they are drawn again, which is slower and looks the same.
- A subject is one shape. Hair and glass get a soft edge, and two people count as one subject.
- comic, sketch and oil-paint are quick filters, not AI style transfer.
