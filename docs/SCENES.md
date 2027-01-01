# Scenes: motion graphics as data

A scene is a JSON document stored in the project. It covers what earlier films had to patch into the renderer: layers, parenting, a camera, springs, particles, trails, morphing paths and a jointed figure. Any frame renders on its own, so previews, seeking and parallel export agree. Undo, snapshots and transforms work as for any clip.

```text
SCENE load intro.json AS intro        # from assets/
SCENE define intro '{"layers":[...]}'
SCENE add intro ON V1 AT 0 DUR 4s AS intro1 OPACITY 90%
SCENE set intro layers.title.x 640    # layer id or index in the path
SCENE set intro layers.+ '{"id":"dot","type":"ellipse","rx":9}'
SCENE remove intro layers.dot
SCENE markers intro1 PREFIX hit       # events become project markers
INSPECT scene intro                   # speeds, contacts, foot slip, remarks
SCENE align intro                     # move hits, shakes and sparks to the exact contact
SCENE drop intro
TIME add intro1 rewind AT 1 FOR 1    # the drawing runs back and forward again
```

A scene is checked completely before it is stored. Errors name the layer and field and return code `invalid_scene`.

## Document

| Field | Meaning |
|---|---|
| size | Design pixels, default `[1920,1080]`. Scenes scale to any project size |
| duration | Seconds. The last picture holds afterwards unless `loop` is true |
| background | Colour, or `{"gradient":["#a","#b"],"angle":90}`. Omit for transparency |
| vars | Named values usable in expressions |
| camera | `x y z zoom rotation`, plus `impacts` for shake |
| layers | Painted in order |
| events | `{"t":1.2,"name":"hit"}` for markers and sound alignment |
| hits | `{"t":1.2,"hold":0.08,"catch":0.25}`. Hit-stop: the clock stands still for `hold` seconds and then catches up within `catch` seconds, so that later moments stay in time with the music. With `"catch":0` everything after the hit comes later |
| samples, shutter | Motion blur. Up to 16 samples, shutter in degrees. Cost is proportional |

## Animated values

Any number may instead be one of these.

| Form | Use |
|---|---|
| `{"keys":[[0,10],[1,90,"ease-out"]]}` | Eased keys. The easing belongs to the arriving key |
| `{"keys":[...],"interp":"smooth"}` | Continuous velocity and acceleration through every key. Can overshoot |
| `{"keys":[...],"interp":"glide"}` | Continuous velocity without overshoot |
| `{"spring":{"from":0,"to":1,"start":0.3}}` | Physical spring |
| `{"noise":{"base":0,"amount":8,"freq":2,"seed":3}}` | Smooth repeatable drift |
| `{"expr":"sin(t*tau)*20 + u*100"}` | Arithmetic only |

Add `"loop":true` to keys, or `"add":value` to combine two forms. Expressions see `t` (scene seconds), `u` (0..1 over the duration) and `vars`. Functions: sin cos tan atan2 sqrt exp log floor ceil abs min max pow clamp lerp step smoothstep noise pulse. There is no access to Python, files or attributes.

## Layers

Common fields: `id type parent x y z rotation scale sx sy skew opacity in out fill stroke width glow blur blend follow look_at children enter leave attach repeat mask matte`. Rotation is counterclockwise degrees. Children inherit position, rotation, scale and opacity. Larger `z` is further away and moves less with the camera. `blend` is normal, add or screen. `fill` and `stroke` accept a colour or `{"gradient":[a,b],"angle":90}` or `{"gradient":[a,b],"radial":true}`. `follow` is `{"d":SVG,"progress":value,"orient":true}`.

| Type | Own fields |
|---|---|
| group | children |
| rect | w h radius |
| ellipse | rx ry |
| polygon | points, or sides radius inner (inner below 1 makes a star) |
| path | d (SVG path data), or keys `[[t,d],[t,d]]` to morph. `trim` draws part of a stroke: `0.5` the first half, `[0.25,0.75]` the middle, or keys of either, such as `{"keys":[[0,0],[1,1]]}`. Tens of thousands of points are fine |
| text | text size font style unit stagger and other type properties from [DSL.md](DSL.md) |
| formula | `tex`, size, fill, stroke, width, trim, glow, font. `write: {"at":0.2,"time":1.2,"back":0.5}` lets it write itself and go again |
| image | asset w h. An imported asset ID or a file in assets/ |
| particles | rate or burst, life speed angle spread gravity drag wind size color shape(dot, streak) area seed start stop |
| trail | of (layer id), joint, length samples width |
| rig | bones, poses, motion, ik, lag. See below |
| scene | scene (its name), start, speed, loop. Another scene as one layer, with its own size, camera and clock. The middle of the inner scene lies on x and y |
| figure | height facing motion gait poses impacts colors balance |

### Coming and going

`"enter":{"how":"rise","at":0.2,"time":0.5,"feel":"overshoot"}` and the same for `leave`. Ways: fade, rise, drop, left, right, zoom, grow, shrink, spin, swing. Give `x`, `y`, `scale` or `rotation` for a way of your own. Without `at`, a layer enters at its `in` and has left at its `out`.

### Letters

`"count":{"from":0,"to":1250000,"at":0,"time":1.2,"decimals":0,"group":",","point":".","feel":"ease-out"}` lets a text count. `{}` in its text is the place of the number, as in `"text":"{} km"`. Instead of from and to, `"keys":[[0,3],[1.5,9],[3,4]]` gives seconds and values. `CHART add` builds whole graphs from this, see [DSL.md](DSL.md#new-in-08).

`"letters":{"unit":"char","each":0.04,"time":0.45,"order":"forward","feel":"snap","from":{"y":60,"rotation":20,"scale":1.4,"opacity":0}}` lets every letter, word or line of a text arrive on its own. Orders: forward, backward, middle, edges, random. Outlines and shadows move with their letter, and the finished text is exactly the ordinary one. Arabic and the scripts of India that join their letters move word by word.

### Cutting out

- `"mask":{"type":"ellipse","rx":120,"feather":10}` cuts a layer or a whole group by a shape in its own coordinates, so the cut moves with it. Types: rect, ellipse, polygon, path. All values can be animated. `"invert":true` keeps the outside.
- `"matte":{"layer":"word","mode":"alpha"}` shows a layer or group only where another layer is. `"mode":"luma"` uses its brightness. The layer that cuts is not shown itself.

### Repeating

`"repeat":{"count":12,"x":40,"rotation":5,"scale":0.95,"opacity":0.9,"delay":0.05}` draws copies, each moved, turned and scaled from the one before. `delay` lets each copy run later. `"circle":120` arranges them on a circle instead, `"upright":true` without turning them. A group cannot be repeated. Put it into a scene of its own and repeat that.

### Holding on

`"attach":{"to":"hero","joint":"hand_r","orient":true}` fixes a layer to a joint of a figure or a bone of a rig. A sword stays in the hand, and turns with it.

## Figure

`motion` is `[[time, pose], ...]`. A pose is a name or an object such as `{"pose":"punch","x":0.2,"lean":-18}`. Names: stand guard load punch crouch kick hurt reach. Lengths are fractions of `height`, measured from the ground. `x` moves the body and its feet. A foot that keeps its value stays planted. Knees and elbows are solved, and bone lengths never change. `gait` walks: `{"from":0,"to":1.4,"start":0,"end":2.6}`. `impacts` adds recoil: `[{"t":2,"power":1}]`. Colours: body shade accent skin rim.

A third entry says how a pose is reached: `[1.3,"punch",{"feel":"strike"}]`.

| Feel | Movement |
|---|---|
| glide | Even, through all poses. The default |
| strike | A short wind-up, a burst, a little too far, and back. For punches, kicks and throws |
| snap | Starts at once, very fast, and settles |
| heavy | Takes time to get going and arrives hard |
| float | Even and soft |
| cut | Holds, then changes at once |

Any easing name works as well. Planted feet do not wind up or slide.

The figure is a stylised side-view rig. It has no fingers, face, cloth or front view. For acting beyond these poses, supply your own in `poses`.

## Rig

A rig is a skeleton of your own: a crane, an animal, a hand, a plant.

```text
{"id":"crane","type":"rig","x":520,"y":600,"lag":0.05,
 "bones":[
   {"id":"mast","length":190,"angle":90,"width":[54,40],"fill":"#3a86ff"},
   {"id":"arm","parent":"mast","length":230,"angle":-60,"limits":[-150,30],"width":[40,26]},
   {"id":"fore","parent":"arm","length":210,"angle":-40,"limits":[-140,20],"width":[28,16]}],
 "poses":{"low":{"arm":-80,"fore":-90}},
 "motion":[[0,{}],[0.8,"low",{"feel":"heavy"}]],
 "ik":[{"bones":["arm","fore"],"target":{"layer":"ball"},"bend":-1,"weight":1}]}
```

- Angles are degrees, counterclockwise, relative to the parent bone. A bone without a parent counts from the right.
- `limits` are the lowest and highest angle of a joint. Nothing goes beyond them, poses and `ik` included.
- A pose names the bones that change. The others keep their angle. `x` and `y` move the whole skeleton.
- `ik` turns a chain of bones so that its end meets a point or a layer. `bend` 1 or -1 chooses the side of the elbow. `weight` can be animated from 0 to 1.
- `lag` lets the ends of a chain follow later, for tails, hair and ropes. `loose` on a bone changes its share.
- `add` on a bone adds sway: `{"noise":{"amount":4,"freq":0.6}}`.
- `width` 0 hides a bone. Fix pictures or shapes to it with `attach`.

Every frame is computed on its own, so 24, 30, 60 and 120 frames a second show the same movement. For true motion blur set `samples`.

## Measuring a movement

`INSPECT scene NAME` answers what is hard to see in stills: the peak speed of every hand and foot, the exact moment at which one figure or rig touches another, sliding feet, joints at their limits, and layers that jump from frame to frame. It compares punches and kicks with rough values for people and says how to correct a slow one. `cues` lists hits, shakes, bursts and events with their distance from the nearest contact, and `SCENE align NAME [WITHIN 0.2]` moves them there.

A good way to a convincing fight: poses first, `feel` strike on the blows, then `INSPECT scene`, correct what the notes say, `SCENE align`, `hits` at the contacts, `impacts` on the one who is hit and on the camera, and a trail on the hand.

## Complete example

```json
{
  "size": [1280, 720],
  "duration": 3,
  "background": {"gradient": ["#0b1022", "#27335c"]},
  "camera": {"zoom": {"keys": [[0, 1], [3, 1.08]], "interp": "smooth"}, "impacts": [{"t": 1.5}]},
  "layers": [
    {"id": "ground", "type": "rect", "x": 640, "y": 660, "w": 2400, "h": 160, "fill": "#111a33"},
    {"id": "hero", "type": "figure", "x": 420, "y": 580, "height": 300,
     "motion": [[0, "guard"], [1.2, "load"], [1.5, {"pose": "punch", "x": 0.2}], [2.1, {"pose": "guard", "x": 0.15}]]},
    {"id": "arc", "type": "trail", "of": "hero", "joint": "hand_r", "width": 18, "fill": "#8ff2ff", "glow": {"radius": 14}},
    {"id": "sparks", "type": "particles", "x": 610, "y": 390, "burst": [{"t": 1.5, "count": 60}],
     "life": [0.2, 0.6], "speed": [150, 600], "drag": 3, "size": [5, 1], "color": ["#fff6d0", "#ff7a2a"]},
    {"id": "title", "type": "text", "x": 640, "y": 140, "text": "Impact", "size": 90, "style": "rise", "unit": "char", "stagger": 0.05}
  ],
  "events": [{"t": 1.5, "name": "hit"}]
}
```

Limits: 600 layers, 400 copies of a layer, 6000 live particles per emitter, 20000 path points, groups 24 deep, scenes 4 deep, 120 bones, 5 MB files. Depth comes from `z` and the camera. It is a flat picture with parallax, not a 3D scene.
