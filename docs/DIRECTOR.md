# From a brief to a finished edit

`PLAN` turns goals into an edit in steps that can be read, changed and undone. No model decides anything. The same input gives the same plan, and every choice says why it was made. The taste comes from the AI or the person who changes the plan.

```text
BRIEF set '{"topic":"Harbour walk","duration":8,"text":[{"text":"See you there","from":6}]}'
PLAN draft
PLAN check
PLAN build
PLAN review
PLAN fix
```

| Step | What it does |
|---|---|
| `PLAN draft` | Measures the footage and proposes scenes from the brief, the project memory and the music |
| `PLAN set 'JSON'`, `PLAN load FILE` | Stores your own plan or a changed draft, and checks it at once |
| `PLAN show` | The plan as it is now |
| `PLAN check` | Everything that cannot work, before the timeline is touched |
| `PLAN build` | Ordinary clips named after their scenes, and the commands that made them |
| `PLAN review [full]` | Goals and checks of the result with the scene of each problem, a picture sheet in out/review-plan.png, and preview commands for the joins |
| `PLAN fix` | Safe corrections. Kept only when the result measures better and no goal is lost |
| `PLAN versions` | Every snapshot and the current edit against the same goals, best first |
| `PLAN clear` | Forgets the plan. Its clips stay |

A good loop for an AI: draft, read the reasons, change what you would do differently, `PLAN set`, build, review, look at the sheet and the joins, fix, and correct the rest by hand. `SNAPSHOT` each attempt that you like and compare them with `PLAN versions`.

## A plan

```json
{
  "look": {"accent": "#ff8a3c", "paper": "#13202b", "font": "Oswald Bold"},
  "scenes": [
    {
      "id": "hook", "from": 0, "to": 3, "about": "The harbour before sunrise",
      "shot": {"asset": "walk", "in": 4.0, "out": 7.0, "fill": "cover"},
      "text": [{"say": "A quiet morning", "from": 0.2, "to": 2.8, "at": "50%,82%", "set": {"size": 48}}],
      "effects": [{"name": "warm", "amount": 0.4}]
    },
    {
      "id": "wall", "from": 3, "to": 6,
      "shot": {"asset": "wall", "in": 1.5, "out": 4.5},
      "enter": {"name": "dissolve", "time": 0.4},
      "camera": {"from": {"scale": 1.0}, "to": {"scale": 1.1}, "feel": "gentle"}
    },
    {"id": "end", "from": 6, "to": 8, "card": {"template": "end-card", "with": {"name": "See you there"}}}
  ],
  "music": {"asset": "song", "in": 0, "volume": 0.6, "fadeout": 1}
}
```

| Field of a scene | Meaning |
|---|---|
| id, from, to | Name, and seconds on the timeline. Scenes follow each other without gaps |
| about, why | Notes for people. `about` also guides a draft when the search model is installed |
| shot | asset, in and out in the source, fill (cover, fit or blur), mute, volume |
| card | A [template](TEMPLATES.md) with its fields, instead of a shot |
| text | say, from and to within the scene, at as a position, set for any property of a title |
| enter, exit | A transition by name with a time. `dissolve` blends with the scene before and uses spare footage for it |
| camera | from and to with scale, x and y, and feel, an easing name |
| effects | Names from [EFFECTS.md](EFFECTS.md) with an amount |
| sound | asset, at within the scene, volume |

Clips get the names `hook-shot`, `hook-text1`, `hook-sound1`, `end-card` and `plan-music`. A second build replaces exactly those. If you changed one of them by hand, the build stops and says so, and `PLAN build all` replaces it anyway. Clips of your own are never touched. One `UNDO` takes a build back.

## How a draft chooses

The length comes from the brief, and the scenes from its story. Without a story, scenes of up to three seconds or `longest_shot` are made, with cuts moved to sounds in the music when its rhythm is clear. For each scene every free stretch inside one shot is scored: sharpness 35%, light 25%, movement 20%, somebody or something to look at 20%. Soft, dark and blended moments count heavily against a stretch, and so do pictures that were shown already. Titles go to the calmest zone of their shot. Preferred fonts, colours, transitions and effects come from the memory. The scores stand under `why`.

These numbers find usable footage. They do not know what matters in the story. Read the draft as a proposal.

## Project memory

`MEMORY` keeps what should not be asked twice.

```text
MEMORY set style "calm, few cuts, no slang"
MEMORY add fonts "Oswald Bold"
MEMORY add colors accent #ff8a3c
MEMORY add characters Asha "woman with a red scarf"
MEMORY set captions '{"size":46,"box":"#000000a0"}'
MEMORY add restrictions "never show the street number"
MEMORY approve hook-shot hook-text1 AS opening
MEMORY reject effect glitch WHY "too noisy"
MEMORY check
```

| Key | Holds |
|---|---|
| fonts, transitions, effects | Lists, the most preferred first |
| colors, captions, characters, graphics | Names with values |
| style, language | Plain words |
| restrictions, notes | Plain words. They are shown again in reviews, because no program can check them |
| workflow | guided (default) or fast. Both reserve A/B for explicit user requests. |
| choices | What the person chose between two versions, with the commands behind it, the newest last. Written by `AB choose`, used by `AB rest`. See [PREVIEW.md](PREVIEW.md) |
| approved | Clips with a fingerprint of their content. A later change makes `MEMORY check` and `VERIFY` fail |
| rejected | font, transition, effect, template, color, asset or note, with a reason. Use of a rejected thing is reported, and a plan that uses it is not built |

The memory is part of the project file. It is undone and restored with the rest, and `PROJECT new` starts without it. Nothing is carried to another project on its own. To move it on purpose, `MEMORY export taste.json` writes a readable file to out/, and `MEMORY load taste.json` reads one from assets/. Approvals are left out, because they belong to clips of the other project. `MEMORY clear` removes everything. An AI that you connect can read the memory.
