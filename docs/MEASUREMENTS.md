# Measurements

Everything here was measured on one laptop: Windows 11, Intel i3-1125G4 (4 cores, 8 threads, integrated graphics), 8 GB of memory, Python 3.12, FFmpeg 9. Other programs were running. Treat the numbers as sizes, not as promises for another computer. No other editor was measured.

## Drawing

Milliseconds for one 1080p frame. The first table compares version 0.2 with 0.3, the second 0.3 with 0.4. Old and new code ran in turns.

| Case | 0.2 | 0.3 |
|---|---|---|
| Moving title | 641 | 35 |
| Footage only | 574 | 5 |
| Footage with titles | 1595 | 38 |
| Colour correction with a LUT | 2844 | 160 |
| Motion graphics | 1615 | 82 |

| Case | 0.3 | 0.4 |
|---|---|---|
| Name bar over footage | 211 | 24 |
| Picture in picture | 421 | 52 |
| Neon words | 360 | 59 |
| Title over footage | 119 | 24 |
| Title card template | 229 | 63 |
| Colour correction with vignette | 122 | 66 |
| Soft glow with grain | 199 | 111 |

Heavy colour work, dense scenes and full-frame effects are still slower than real time.

An upright 1080 x 1920 film with a strongly blurred copy of itself behind it is common on social media. Three seconds of it took 95 seconds until 0.5, because the blur was calculated at full size. Now they take 11 seconds. The new blur differs from the old one by 0.2 of 255 on average and by 3 at most for the usual strengths up to 40, and by up to 10 in single places for a strength of 90.

## Moving the playhead

Milliseconds until the page has a new picture, for 13 seconds of footage with a title, music and a transition. Old and new way ran in turns.

| Canvas | `FRAME`, as the page did before 0.5 | Quick picture, any place | Quick picture, next frame |
|---|---|---|---|
| 1280 x 720 | 334 | 246 | 31 |
| 1920 x 1080 | 679 | 260 | 31 |

The quick picture is drawn at the size in which it is shown. In a test it differs from `FRAME` by less than 3 of 255 on average. Jumping to any place takes longest because the footage has to be decoded from the picture before it that is complete.

## Video chip or software

`python benchmarks/encoders.py` makes this table for your own computer. It encodes a drifting texture with camera-like noise, moving shapes and text at 1920 x 1080. Similarity is SSIM of brightness against the pictures before encoding, so 1 would be identical. The numbers are low because noise cannot be kept at these sizes.

| Codec and quality | Encoder | Processor, ms per frame | Clock, ms per frame | Size of 1.5 s, MB | Similarity |
|---|---|---|---|---|---|
| H.264, CRF 16 | libx264 veryfast | 224 | 55 | 6.4 | 0.941 |
| | Intel Quick Sync | 60 | 57 | 10.1 | 0.941 |
| H.264, CRF 23 | libx264 veryfast | 114 | 32 | 0.45 | 0.904 |
| | Intel Quick Sync | 76 | 62 | 4.3 | 0.922 |
| H.264, CRF 30 | libx264 veryfast | 94 | 29 | 0.16 | 0.862 |
| | Intel Quick Sync | 88 | 54 | 0.73 | 0.907 |
| H.265, CRF 16 | libx265 | 2009 | 443 | 6.4 | 0.943 |
| | Intel Quick Sync | 82 | 71 | 14.3 | 0.971 |
| H.265, CRF 23 | libx265 | 547 | 145 | 0.63 | 0.918 |
| | Intel Quick Sync | 84 | 65 | 1.5 | 0.924 |
| H.265, CRF 30 | libx265 | 375 | 100 | 0.17 | 0.895 |
| | Intel Quick Sync | 74 | 60 | 0.47 | 0.909 |

What follows from it, for this chip and these pictures only:

- The chip leaves the processor free for drawing. That matters in an export, where drawing usually takes longest. For H.264 alone it is not quicker by the clock.
- At the same CRF its files are 1.5 to 9 times as large. They keep a little more detail.
- H.265 gains most. Leave the chip out when the size of the file matters.

NVIDIA, AMD, Apple and VAAPI encoders were not measured.

## Finding a shot by description

`python benchmarks/search/compare.py FOLDER` builds one film from labelled drawings and pictures and asks for each of them. With 22 pictures, 7 of them from private films that are not in this repository, the right moment came first for 20 of 22 English questions and 29 of 34 questions in six other languages. The measured search of version 0.3 found 3 and 0. These are drawings and animation. Nothing is known about camera footage. When something is absent, the closest picture is still returned, and it can be marked as likely.

## A blurred background

Nine seconds of three real clips (1280 by 576 with 120 pictures a second, 1280 by 576 with 60, and upright with 60) in 720p with a title, exported in turns with 0.6 and 0.7 through the video chip:

| Background | 0.6 | 0.7 |
|---|---|---|
| Black | 12.8 and 13.7 s | 12.3 and 12.6 s |
| Blurred film | 61.3 and 61.3 s | 15.1 and 15.5 s |

Drawing one picture over a blurred background took 286 ms and takes 28 ms now. The pictures are the same, apart from the last row, which is no longer darker.

## Exact timing

The numbers are in [PRECISION.md](PRECISION.md#how-exact-it-is). They come from made-up songs whose beats are known to the sample, and from exported files that were decoded again.

One close look (`INSPECT detail` with pictures) at one second of a film with 60 pictures a second took 1.5 to 2 seconds.

## Colours

`COLOR auto` was tried on 26 photos and pictures that come with Windows. All are graded well, so nothing should be seen as a colour cast. The first way to measure would have changed 6 of them, a sunset among them. Now it changes none for that reason. On made-up streets and rooms with an added cast it found all 72 strong ones, and in seas, forests and sunsets it saw none, not even an added one. So it misses some casts rather than spoil a picture that is meant.

Five short real clips showed one more mistake: white app screens turned grey, because the other shots were darker. Slides and screens are now recognised by their even areas, 14 to 71 percent of the picture against at most 1 percent in the recordings of games, and left alone.

## Exact cut-outs

`python -m benchmarks.cutouts` draws shapes and faces whose true outline is known, turns them into compressed films, cuts them out and compares. The numbers say how far the measured edge is from the true one, in pixels of the footage. *Typical* is the middle of all pictures, *nine of ten* means that nine of ten pictures are better than that.

One picture of 960 x 540, twelve of each kind, starting from an outline that is wrong by some pixels:

| Kind | Typical | Nine of ten | Worst |
|---|---|---|---|
| Circle, ellipse, star, free form | 0.08 to 0.09 | 0.09 | 0.10 |
| Hair | 1.51 | 1.58 | 1.68 |

One picture of 640 x 360 in which the edge itself is soft, twelve of each kind:

| Edge | Typical | Nine of ten | Worst |
|---|---|---|---|
| Out of focus, 6 pixels wide | 0.31 | 0.34 | 0.34 |
| Out of focus, 12 pixels wide | 0.70 | 0.78 | 0.79 |
| Out of focus, 19 pixels wide | 1.35 | 1.61 | 1.65 |
| Moves by 9 pixels while the picture is taken | 0.38 | 0.42 | 0.44 |
| Moves by 17 pixels while the picture is taken | 0.74 | 0.98 | 1.01 |

Followed through a compressed film of 45 pictures in 640 x 360, four films of each kind. The wall behind moves as well, and in one of the four it has nearly the same colour as the thing:

| Kind | Typical | Nine of ten | Worst |
|---|---|---|---|
| Circle | 0.13 | 0.18 | 0.29 |
| Ellipse | 0.12 | 0.18 | 0.19 |
| Star | 0.14 | 0.20 | 0.23 |
| Free form | 0.13 | 0.18 | 0.20 |
| A form that bends all the time | 0.12 | 0.19 | 0.25 |
| A body that swings an arm | 0.23 | 0.29 | 0.32 |
| Hair | 0.86 | 1.38 | 1.80 |

The last pictures are as exact as the first ones. One picture takes about 0.3 seconds in 640 x 360, 0.7 in 960 x 540 (`QUALITY fast`) and 2 in 1920 x 1080 (`fine`) for a thing that fills half of the height. Hair takes twice as long.

Eyes, 60 pixels wide, that look around and blink, in compressed films of 45 pictures with six skin tones, two faces of each:

| Part | Typical, from the best to the worst skin tone | Worst picture |
|---|---|---|
| White of the eyes | 0.66 to 1.33 | 2.68 |
| Iris | 0.63 to 0.75 | 1.69 |
| Opening between the lids | 0.86 to 1.23 | 2.38 |

Eyes were found in all twelve films. In a single picture both eyes were found in 100 of 136 tries, which is why a film is searched in several places.

People were tried with drawn runners in front of four photographs, 1280 x 720, 24 pictures each. In three of them the cut-out and the truth had 96 to 98 percent in common, and the edge was typically 0.4 to 0.9 pixels away. In front of the fourth, a very restless one, it was 89 percent and 2.7 pixels, because the small model lost parts of the legs. This takes 1 to 1.5 seconds for each picture.

All of it is drawn. Films of real people were not used, and no computer with a graphics card was at hand, so `QUALITY ultra` with the stronger model is not measured.

## A steady picture

Three made-up films of two seconds, 480 x 270, in which the camera trembles while it pans, up to 7 pixels in each direction. The trembling that was left was measured in the finished pictures:

| `STABILIZE` | What is left of the trembling |
|---|---|
| `MODE smooth`, the pan stays | 0.9 to 1.0 percent |
| `MODE still`, like a tripod | 1.2 to 1.6 percent |

Real films also have motion blur, a rolling shutter and things that pass close to the camera. They come out less perfect.

## The team

`python benchmarks/team.py FOLDER 2` makes a first film of 20 seconds from five films of 8 to 14 seconds in 720p, a picture and a song, all made up. Each way starts cold in a folder of its own, and the ways take turns.

| Way | Seconds, two runs | Most memory of the process |
|---|---|---|
| `PLAN` draft, build and review, one after the other | 30.2 and 32.3 | 602 MB |
| The four helpers of 0.6, looking at one film at a time | 27.7 and 28.0 | 798 MB |
| The four helpers of 0.6 | 21.8 and 23.3 | 933 MB |

With the two new helpers of 0.7, a film of 20 seconds from three films, a photo and a song took 24 to 32 seconds.

The helpers do more in that time: they balance the sound, bring the colours of the shots closer together, listen for speech and look at every picture of the chosen moments. Most of their time goes into looking at the footage, about a quarter of a second for each second of film here. A second wish for the same files needs about half as long, because that is remembered. When little memory is free, fewer films are looked at side by side.

These numbers compare HyperCut with itself, on one laptop. A warm laptop with a full memory needed up to three times as long.

Looking at ten pictures a second instead of all of them takes half the time. On three made-up films the ratings of the moments agreed with the exact ones, with correlations of 0.83, 0.94 and 0.996.

`VERIFY timeline` of the same film took 3.6 seconds with version 0.5 and 1.7 seconds now (median of three, in turns, same results). Films with few key pictures gain more.

## Quick preview

Two real films of the owner, 28 December 2026, each measured once, one after the other, with nothing heavy beside it:

| Film | Full export | First `PREVIEW film` | After a small change |
|---|---|---|---|
| 6 seconds, 1080x1920, 60 frames a second: 15 clips of a game, smooth slow motion, sharpening, a cut-out person with a glowing line | 395 s | 29 s, about 14 times as fast | 17 s |
| 4.3 seconds, 1080x1080, 60 frames a second: two clips and one effect | 14.8 s | 7.0 s, about twice as fast | 4.1 s |

The more slow drawing a film has, the more a preview saves. In the first film the sound of preview and export was the same to the sample. All 180 pictures showed the same moment as the export, apart from the simpler slow motion.

## Memory

`python benchmarks/memory.py` measures the memory that all programs of one task commit together, FFmpeg included, as Windows counts it. About 270 MB of it are used by the libraries before any work begins.

| Work | Length | Peak of all programs |
|---|---|---|
| Two sounds with noise reduction, equaliser and ducking, mixed and encoded | 2 minutes | 644 MB |
| The same | 8 minutes | 644 MB |
| The same | 60 minutes | 645 MB |
| 1080p footage with a moving title, drawn and encoded | 6 seconds | about 1.4 GB |
| The same | 21 seconds | about 1.4 GB |

The need does not grow with the length. An hour of sound took ten minutes to mix and to analyse here, while other work was running. Sound needs disk space instead, about 1.4 GB for an hour of each decoded source. Speech recognition, cutouts and other models come on top and were not measured here.

## Sound

Noise reduction was tried on real speech with added noise. The distance between speech and pauses grew from 16 to about 50 dB in strong noise, with speech that stayed 91% alike in its spectrum, and from 36 to 70 dB in weak noise. The limiter held a ceiling of -1 dB, also between samples, in every test. Speed changes that keep the pitch place single sounds within about 2 ms, with a constant shift of up to 18 ms at half speed.
