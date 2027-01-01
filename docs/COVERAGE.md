# What HyperCut 0.8 covers, and what it does not

This Windows engineering release does not establish complete feature or quality parity with CapCut or Premiere Pro. The command contract is [DSL.md](DSL.md). The table distinguishes functionality from the limits of the implementation and tests.

| Area | Included | Remaining limits |
|---|---|---|
| A. Editorial | Ordered revision deltas, legacy snapshots, named restore, linked trim, slip, split, reverse and deletion, editable nested intervals, multicamera switching with master audio and alignment by sound, ripple trims, inserts and reordering that take titles along, named history and versions, a timeline with film strips, waveforms, snapping and dragging | No live monitor of several cameras. Nested edits must keep the original duration. Linked operations require compatible handles. Remapped, reversed, frozen and compound clips cannot grow. |
| B. Framing | Ratio crop with normalized center, canvas presets, affine transforms, filled backgrounds, face, salient foreground or class-based reframing | Detection jitter and target changes remain possible. Reframe selects the largest matching detection, without persistent identity selection. |
| C. Time | Rational frame rate export, drop-frame labels, PTS reverse, optical flow and RIFE, pitch-preserving variable speed via phase vocoder, shutter sampling | Verified specific CFR and VFR fixtures. No guarantee for damaged timestamps, all interlaced media or arbitrary non-monotonic remaps. Occlusions and extreme ramps can introduce artifacts. |
| D. Typography | HarfBuzz and FreeType, directional run ordering, fallback fonts, variable axes, glyph animations, cubic baseline, inner glow, textures, extrusion and perspective, offline Whisper words, ASS style and cue metadata reuse | Glyph coverage depends on installed fonts. Full Unicode bidi isolates, color emoji, arbitrary 3D meshes, full ASS override rendering and every commercial preset are not implemented. |
| E. Motion | Skeletons with inverse kinematics, joint limits, contacts and hit-stop, movement that follows sound, transitions between two shots, JOIN with explicit overlap, premultiplied dissolve, push, wipe, whip, luma, zoom, spin, flash-like dips, glitch, audio crossfade, edge animations | `TRANSITION between` prepares the overlap when there is spare footage and says when there is less. flash and swing are other names for white and pendulum. |
| F. Color | SDR grade, custom LUT domains, HSL channels, RGB and luma curves, lift/gamma/gain, adjustment layers, white balance from a point, waveform, parade, vectorscope and histogram, PQ/HLG tone mapping, optional 10-bit PQ delivery | The composite remains display-referred SDR. Original HDR highlight precision is lost. No scene-linear wide-gamut pipeline or mastering metadata workflow. |
| G. Mattes | Blend modes, stacked union, subtract, intersect and xor, cubic paths, individual mask keys, chroma key, bundled U²-Net with edge smoothing, [exact cut-outs](CUTOUTS.md) of eyes, people, circles and anything somebody points at, measured finer than a pixel, followed through the clip, corrected by pointing, and usable in every effect | Contours of drawn masks are sampled. People are found by a small model, which can lose dark or thin parts on a restless background. Loose hair stays soft. Measured on made-up shapes and faces only. The level for graphics cards has not been run on one |
| H. Effects | Disk aperture blur, spatial effects, point and region tracking, template recovery, stabilization with a measured result, a tripod mode and a limit for what is cut off, repairs for noise, haze, dark places and soft edges, semantic detection | Template matching can fail under occlusion. Lens blur is a convolution, without a depth or optical lens model. |
| I. Audio | Disk-backed decoding with eight-second bus blocks for ordinary edits, stereo automation, ducking, compression, loudness, formant shift, phase vocoder, center-channel vocal emphasis, beat and downbeat estimates, voice clustering, a mixer for tracks, a loudness master with limiter, voice treatments, captions from speech | Vocal processing does not separate voice and music into independent stems. Voice groups need a supplied speaker count and cannot resolve overlapping dialogue reliably. Spectral, ramp, nested and analysis paths can still allocate entire sources. |
| J. Graphics and delivery | Vector Lottie, waveforms, graphics, H.264, H.265, AV1, WebM, ProRes alpha, GIF and audio, export in parts while the edit goes on, moving charts, VAAPI probing, OpenCL normal blending and affine nodes | Embedded or external Lottie image assets are rejected. Other blend modes and most nodes remain CPU-based. Hardware encoders vary. Real-time throughput is not guaranteed. |
| Exact timing | Beats to a fraction of a millisecond on music with a rhythm, cuts and titles on the closest picture, a close view with every picture and a ruler of 0.01 s, plays with time, effects that follow the music | A picture cannot change between two frames. Free or very soft music has no beat to be found. Half and double tempo are a matter of taste |
| Perception | One answer about any stretch, visibility, typography, continuity and differences between versions, source and render indexes, MP4 clips, motion strips, face and object paths, velocity and occupancy maps, speech and audio analysis | Sampling and association are heuristic. Identities can switch. Optional object or transcript analysis may be expensive. Background analysis coalesces edits. |
| Team | Seven built-in helpers that work at the same time and correct each other, AI apps in the same seats, several editors without lost work, reservations, pause and stop, taking back the work of one editor, cursors on the page | The helpers follow rules and measurements. They do not understand a story. Tried on made-up footage only. Real AI apps in the seats, and four of them at once, have not been tried. Wishes are understood in English only |
| Interfaces | CLI, REST, WebSocket, MCP stdio, Streamable HTTP, SSE, responsive PWA, Android WebView companion APK with native file selection and downloads | Requires the computer for rendering. No self-contained mobile renderer or iOS binary. No public cloud deployment, OAuth gateway or guarantee of compatibility with every provider. |
| State | Recoverable staging for interrupted file publication, stronger property validation, improved handling of stream start offsets | No multi-file filesystem atomicity. Certain malformed properties, bad fonts, unavailable models or codec errors surface at render time. No production-scale or multi-user durability guarantee. |

## Status of earlier gaps

| Gap named in 0.2 | Now |
|---|---|
| Slow CPU compositor | Improved. See [measurements](MEASUREMENTS.md). Heavy grades and full-frame effects are still below real time |
| History grows over time | Fixed. 300 steps by default, recovery copies kept separately |
| Long renders block edits | Fixed for background jobs |
| Trim cannot extend a clip | Fixed for ordinary clips. Remapped, reversed, frozen and compound clips still cannot grow |
| Glyph coverage | Improved. Script-aware fallback, and missing characters are reported |
| Malformed values surface at render time | Improved. Ranges, scene documents and text values are checked at edit time |
| Persistent identity in reframing | Still missing |
| Automatic alignment of cameras | Fixed for a constant offset. Drifting clocks are not corrected |
| Live multicam monitor | Still missing |
| Scene-linear or wide-gamut colour, HDR precision | Still missing |
| Neural stem separation | Still missing |
| Whole-source audio allocation in spectral paths | Fixed. The need no longer grows with the length |
| 3D meshes, colour emoji, full ASS overrides | Still missing |
| GPU rendering beyond normal blending | Still missing |
| Mobile renderer, iOS | Still missing |

## Verification scope of 0.2

The 0.2 Windows run passed 35 tests with no skips. The suite covers actual FFmpeg exports and decoding, timing, variable-rate reverse, linked editing and rollback, recovery, deltas, GPU comparison, effects, Unicode shaping, ASS and Lottie, audio block boundaries, codecs and local inference. It exercises CLI, REST, WebSocket, MCP sessions and a Chromium browser at desktop and 390px widths, including drag trimming and inspector edits. UI tests use temporary projects. Browser viewport testing is separate from hardware testing.

The Android APK is development-signed with a local key excluded from the package. Android signing verification does not establish phone behavior. macOS, Linux, VAAPI, VideoToolbox, NVIDIA drivers, Docker, physical phones, external AI accounts and public HTTPS endpoints were not verified. No commercial application was used for side-by-side pixel, audio or performance acceptance. [Model notes](MODELS.md) describe the test assets and trust boundary.

Current results are in [MEASUREMENTS.md](MEASUREMENTS.md) and [CHANGELOG.md](../CHANGELOG.md).

On the page, numbers can be animated in the panels and in the curve editor. Mask, crop and path keys can be edited through commands only. Of scene layers the page changes place and time, nothing else.
