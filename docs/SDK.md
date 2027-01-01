# Python SDK

The SDK drives the same command dispatcher as every other interface. Run it from the project folder with the installed environment.

```python
from hypercut_sdk import HyperCut, HyperCutError

with HyperCut(workspace="MyProject") as editor:
    editor.create_project("Example", 640, 360, 24)
    with editor.batch():  # one undo step, all or nothing
        editor.add_shape("circle", start=0, duration=2, id="orb", color="#126657")
        editor.add_text("HELLO", start=0.5, duration=1.5, id="title", size=70)
        editor.animate("title", "scale", [(0, 1), (1.5, 1.2, "ease-out")])
    report = editor.quality()
    print(report["counts"])
    path = editor.export("final.mp4", progress=lambda job: None)
    assert editor.verify("final.mp4")["ok"]
```

| Need | Methods |
|---|---|
| Media | `import_asset(path, asset_id)`, `add_clip(asset, track, start, source_in, source_out, duration, **props)` |
| Graphics | `add_text`, `add_shape`, `add_scene(name, document)` |
| Editing | `set`, `animate`, `smooth(clip, prop)`, `curve(clip, prop)`, `find(words)`, `fonts(words)`, `templates()`, `effects(group=None)`, `effect(clip, name, amount=0.5)`, `brief(**goals)`, `check(file=None, fix=False)`, `transition`, `split`, `trim`, `move`, `remove(clip, ripple=False)`, `add_track` |
| Exact timing | `sync(*clips, fix=True, to="beat")` puts cuts and titles on the beat and returns the distances, `nudge(clip, "10ms", side="start")`, `detail(start, end)` looks at every frame |
| Ready-made | `play(clip, "rewind", at=1)`, `effect(clip, "punch", hits="beat")`, `popout(photo)`, `colour()`, `colour("b", like="a")`, `add_formula(r"\frac{a}{b}", write=1)` |
| Cut-outs and repair | `cut_out(clip, "whites")` returns a name for `effect(clip, "flames", in_=name)` or `effect(clip, "darkness", out=name)`, `behind(clip)` puts a person in front of the titles, `steady(clip, mode="smooth")`, `balance(clip, x, y)`, `scopes(at)`, `add_chart("column", {"Mon": 3, "Tue": 5})` |
| Safety | `batch(dry_run=False)`, `snapshot`, `restore`, `diff`, `undo`, `redo` |
| Reading | `state(compact, clips, track, kind, start, end, limit, offset)`, `capabilities(topic)`, `issues()` |
| Seeing a film | `read("raw", 0, 5)` gives an image for every 5 seconds and lines with exact frames, `read("timeline", 0, 5, after=("raw", 0, 5))` compares after the edit, `read_frame("raw", 135)`, `read_done()` when the editing is completed, `watch("raw")` a whole film at once. See [READ.md](READ.md) |
| Deciding early | `ab_make()`, `ab_choose("B", sound="A")`, `ab_rest()`, `quick_preview()` returns the path of a small film with sound, `preview_good()` when the person likes it. See [PREVIEW.md](PREVIEW.md) |
| Understanding | `inspect("segment", "raw", start=2, end=6)`, `inspect("motion", "raw")`, `events`, `search`, `find`, `safe_zones` |
| Directing | `plan(action="draft")`, `plan({...})`, `plan(action="build")`, `plan(action="review")`, `memory()`, `memory(key, value)` |
| Review | `frame`, `preview`, `quality`, `fix`, `verify(name="timeline", level=None)`, `inspect("differences", "rough", "now")` |
| Rendering | `export(name, *options, wait, progress)`, `job`, `cancel` |
| Team | `make(wish, seats, files, wait, progress)` lets the helpers work and returns their summary. `team()` shows who does what, `team("pause", "titles")` gives an order, unless `by` is a seat. See [TEAM.md](TEAM.md) |
| Anything else | `execute(script, dry_run, expect_revision, request_id, merge, uses)` |

`import_asset` copies the file into the workspace and leaves the original alone. `duration` on `add_clip` trims at normal speed. A rejected request raises `HyperCutError` with `code`, `hint` and `suggestions`, and changes nothing.

`HyperCut(url="http://127.0.0.1:8765", token=...)` offers the same methods against a running server. Outputs are then returned as URL paths. Use one local workspace per process.

`HyperCut(..., by="titles")` edits in the name of a seat, and any other name appears in the history. With `merge=True` a batch that was planned on `expect_revision` is fine on a newer one, unless somebody touched the same things.
