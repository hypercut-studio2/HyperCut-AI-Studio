# Verification

`VERIFY` returns a list of checks. Each has a status, the evidence and the method.

| Status | Meaning |
|---|---|
| PASS | Measured, and nothing is wrong |
| WARNING | Measured, and worth a look. It can be intended |
| FAIL | Measured, and wrong |
| UNCHECKED | It could not be measured, with the reason. This never counts as a pass |

`verdict` is the worst status of all checks, in this order: FAIL, UNCHECKED, WARNING, PASS.

| Command | Looks at |
|---|---|
| `VERIFY timeline structural` | Files, fonts, gaps, contradictions, titles inside the picture, reading time, project memory. Under a second for a small edit |
| `VERIFY timeline` or `VERIFY timeline sampled` | The above, and drawn moments: every clip is seen, contrast, overlapping titles, transitions that do something, empty bars, transparency, moving titles |
| `VERIFY timeline full` | The above, and every frame and the whole mix: black, frozen and single odd frames, flashing, covered faces, silence and clipping |
| `VERIFY final.mp4` | A finished file: decoding, size, frame rate, length, sound, colour tags, and up to 24 pictures and the whole sound compared with the timeline |
| `VERIFY final.mp4 full` | The same with every picture |

`not_covered` names the checks of higher levels. `problems` gives the clip, the time and, where one is known, a command that corrects it.

A file is compared with the timeline as it is now. If you edit after the export, the pictures differ, and the check says so.

In a brief, `"verified": "sampled"` makes `CHECK` fail while anything at that level fails or is unchecked. `QUALITY` stays as it was and lists the same kinds of defects by time.

Pictures are first compared in a small size, because that is quick. When some differ, they are drawn once more in full size, and only a difference that is still there is a FAIL. `drawn_again_in_full_size` tells how many. Before 0.7 thousands of thin lines looked different in the small drawing only, and good films with them were called damaged.

A pass covers the listed checks and nothing else. It does not say that a video is good.
