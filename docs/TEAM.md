# The team

Seven helpers work on one film at the same time. On the page each one has a cursor with its name, so you see what everybody does while the film grows. Behind them are fixed rules and measurements that run on your computer. They need no account, no key and no internet, and they cost nothing.

Your own AI apps can take the same seats. HyperCut then gives them a place to meet, and you stay the one who decides.

## Start

1. Import films, pictures and music.
2. Press **Team** and say in a few words what you want, for example `30 seconds, calm, title "Our summer"`. You can also leave it empty.
3. Press **Start the team**.

When they are finished, press **Play**. If you want something else, change the words, for example to `make it shorter and calmer`, and start again. The new version replaces the old one. Your own changes stay.

## The seven seats

| Seat | What the helper of HyperCut does |
|---|---|
| Shots | Looks at all footage, avoids what is blurred, dark or framed in black, chooses good moments, and cuts them together, so that pieces of one file do not follow each other |
| Titles | Writes titles in a calm place, away from the main subject where that is possible, and measures whether they can be read. Writes captions when somebody speaks |
| Sound | Finds the beat, chooses where the music begins, cleans voices, turns the music down under speech, and sets one loudness for the whole film |
| Effects | Measures the colours of every shot and corrects only what is wrong. Lets the subject of a photo step out of its background. Puts a few effects on the music: a shot that runs back and forward again, speed that follows the beat, small jolts on hits. The more restless the film, the more of them, and none in a calm one |
| Cutout | Works when you ask for it: `fire in the eyes`, `dark background`, `neon outline around the dancer`, `title behind the person`. Looks for the shots in which that is seen best, [cuts it out exactly](CUTOUTS.md) picture by picture, and puts the effect inside or behind it. Says what it was not sure about |
| Precision | Listens to the music in steps of a millisecond, puts every cut and title on the picture closest to the beat, closes holes, looks at every single picture around the cuts, and takes clicks out of the sound. Reports the distance to the beat before and after |
| Check | Writes down the goals, looks at every single picture of the chosen moments, measures the film, and asks the others for corrections |

They depend on each other as people do. The cuts wait for the beat, a title waits for the shot under it, and the music is as long as the pictures. Effects and Cutout begin when the shots lie there, and Precision when nothing moves any more. When Check finds a flash in the middle of a shot, it tells Shots, and Shots moves that moment. Precision then looks once more.

Cuts that belong to speech are not moved to a beat.

When somebody speaks in your footage, the words lead: whole sentences stay together, long pauses go, and other pictures lie over the joins. Say `montage` if you do not want that.

## What you can say

| Kind | Words that are understood |
|---|---|
| Length | `30 seconds`, `1:15`, `half a minute`, `short`, `shorter`, `longer` |
| Shape | `reel`, `tiktok`, `shorts`, `square`, `landscape`, `upright`, `9:16` |
| Pace | `calm`, `slow`, `gentle`, `fast`, `energetic`, `party` and words like them |
| Words to show | Anything in quotes. The first one opens the film, the last one closes it |
| Look | `black and white`, `warm`, `cool colours`, `cinematic`, `vintage`, `old film`, `vivid` |
| Effects | `no effects`, `lots of effects`, or names such as `rewind`, `reverse and forward`, `cut out the people`, `velocity`, `echo`, `glitch`, `rain`, `vignette` |
| Cut-outs | An effect and a place: `flames`, `fire`, `darkness`, `red veins`, `lightning`, `laser`, `glowing`, `galaxy`, `ice`, `lava`, `smoke`, `sparks`, `neon outline`, `wavy`, together with `in the eyes`, `on the person` or `background`. Also `blue eyes` and `title behind the person` |
| Yes and no | `no captions`, `no music`, `no titles`, `cuts only`, `dissolves`, `keep the original sound`, `montage` |

The answer always says what was understood and which words were not used. With the optional [search model](MODELS.md) the remaining words count as well: for `30 seconds about the boats` shots are preferred that look like boats. That is a likeness of pictures and words, not a recognition. Goals that the project has already (**Goals**, or `BRIEF`) count as well, and so does its [memory](DIRECTOR.md#project-memory) of fonts, colours and things you turned down.

## You come first

- What you made or changed yourself is never moved, cut or removed by the helpers. On your own clips they only add what is missing, such as a fade or a lower volume, and one step takes that back. Everything else they only suggest, with a button **Do it**. So Precision tells you which of your cuts lie beside the beat, and Effects which of your shots is too dark.
- If your film is there already, they fill empty places, balance the sound and write captions. A version of the film as it was is saved first.
- While you hold a clip or a slider, everybody waits.
- **Pause** and **Stop** work for all of them and for each one alone. Nobody can save anything while paused.
- **Undo** takes back the work that the helpers did in one go as one step. The arrow beside a name takes back only what that one made. What you have changed since stays.
- Clips carry a thin line in the colour of whoever made them, as long as the panel Team is open. When you change a clip, it becomes yours and the line goes. Buttons that put the whole film right, such as **Everything on the beat**, take no clip away from the team.

## Your own AI apps

Link the app once, as [AI_QUICK_CONNECT.md](AI_QUICK_CONNECT.md) describes. Then tell it: *Join the HyperCut team as Titles.* It appears with its name in that seat. A helper of HyperCut does not work in a seat that an app holds.

- Seven apps, or seven sessions of one app, can hold the seven seats. One session can also hold several.
- HyperCut needs no key for this. The app works with the account that you have for it. Seven sessions use about seven times as much of it, and what an app looks at goes to its provider.
- An app that edits without a seat is seen as **AI app** and can be stopped in the same way.
- If you stop an app, it cannot come back until you press **Open the seat**. Over MCP no app can give such orders itself or speak in your name.

A good division: let the helpers of HyperCut make the first version, which takes seconds. Then let one app improve what needs understanding, such as the story, the words, or the choice between two good shots.

## How several can write at the same time

Everybody thinks side by side, and saving takes turns. A batch says on which revision it was planned. If others have saved something since, it is applied on top, unless they touched something that it changes, names or lies next to. Then it is refused, and the answer names who changed what. Nothing is overwritten silently.

| Field of `/exec`, `/ws`, MCP `execute` and the SDK | Meaning |
|---|---|
| `by` | A seat (`shots`, `titles`, `sound`, `effects`, `precision`, `check`), `guest` for an app without a seat, or any name for the history. Over MCP every other name counts as `guest` |
| `expect_revision` with `merge: true` | Planned on this revision, and fine on a newer one unless the same things were touched |
| `uses` | Rows, clips and assets that the plan depends on. `["film"]` means everything, `[]` that not even the pictures under a title matter |

Two more things keep several editors apart. A seat can reserve a row, a stretch of it or single clips for a moment. And every clip knows who made it (field `by` in `INSPECT timeline`), until a person changes it.

## Commands

| Command | Purpose |
|---|---|
| `TEAM start ["WISH"] [SEATS a,b] [FILES a,b]` | Start the helpers. The answer comes at once, with what was understood. On the command line it comes when they have finished |
| `TEAM show [N]` | Seats, cursors, messages after number N, reservations, and the state of the run |
| `TEAM files` | Files in assets/ and which of them seem to belong to this film |
| `TEAM pause\|resume\|stop\|open [SEAT...]` | Orders of the person |
| `TEAM join SEAT AS NAME`, `TEAM leave SEAT` | Take and give back a seat |
| `TEAM say SEAT\|you "TEXT" [TO SEAT] [AT T] [CLIP ID]` | A message |
| `TEAM at SEAT [TIME T] [ROW ID] [CLIP ID] [DOING "TEXT"]` | Where the cursor stands and what the seat does |
| `TEAM claim SEAT ROW\|CLIP... [T T] [FOR SECONDS]`, `TEAM release SEAT` | Reserve something for up to ten minutes |
| `UNDO by SEAT` | Take back what this seat made in its last run |

MCP has three tools for apps: `team.join` returns the job, the rules, the film and messages. `team.post` moves the cursor, writes messages and reserves. `team.wait` returns as soon as something concerns the seat, and tells `go_on`, `paused` or `stopped`. For the seat Precision there is `inspect.detail`, which shows up to five seconds picture by picture. REST has `GET /team`. In Python:

```python
from hypercut_sdk import HyperCut

editor = HyperCut(workspace="MyProject")
done = editor.make('20 seconds, title "Harbour"', progress=lambda note: print(note["text"]))
print(done["summary"]["text"])

mine = HyperCut(workspace="MyProject", by="titles")  # everything it does carries this seat
```

## Limits

- The helpers measure. They do not know what your film means, who a person is, or which joke is good. They find a usable first version, not the best story.
- From a long talk they take the beginning until the length is reached, not the best sentences.
- Speech is recognised by a small local model. Names are often misheard, and it needs the model file `tiny`. Files of more than 15 minutes are not listened to.
- Of a film of more than two minutes they look at evenly spread parts, two minutes in all.
- They understand the words above in English. The rest can only steer which shots are chosen, and only with the search model. A language model in a seat understands you.
- Precision is as exact as the pictures allow: half a picture, which is 17 ms at 30 pictures a second and 8 ms at 60. See [PRECISION.md](PRECISION.md).
- Effects measures colours. It does not know whether a blue evening is meant, so it only corrects a colour cast when dark, middle and bright parts agree on it. Cutting out a subject needs the model `u2netp`, and only photos are cut out without being asked.
- When a helper cannot finish, the others go on. The summary names what is missing and says that the film is not complete.
- They need ordinary pictures and sound. Retimed or reversed clips get no captions from them.
- Pause and stop bind the helpers and every app that comes in over MCP. A program that uses REST or the command line without `by` counts as you.
- They were tried on made-up footage and once on five short real clips (games, slides, app screens) with a real song, on one laptop. That showed two mistakes, which are corrected. How good people find their films has not been measured.
