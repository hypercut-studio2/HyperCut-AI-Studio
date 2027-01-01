# Templates: designs with fields

A template is a designed scene with named blanks. Fill in the words, colours, font and logo. A brand may also hold a `font`, by the name of any font on your computer, and a `logo`. Layout is worked out for the canvas each time, so one design serves wide, tall and square videos.

```text
TEMPLATE list
BRAND set acme '{"accent":"#ff5a3c","paper":"#fff4e6","name":"Acme"}'
TEMPLATE add title ON V1 AT 0 DUR 4s AS open WITH '{"headline":"Open all night"}' BRAND acme
TEMPLATE fill open '{"kicker":"NEW"}'
TEMPLATE fill open BRAND none
```

| Built in | For | Fields besides accent, paper and font |
|---|---|---|
| title | Full-screen opening | headline, kicker |
| lower-third | Name of a speaker, transparent above footage | name, role |
| quote | Something a person said | words, author |
| offer | Product and price | product, price, note, picture |
| points | Up to three points in turn | heading, one, two, three |
| end-card | Closing card | line, action, logo |

`picture` and `logo` take the ID of an imported picture. An empty field removes its part. In `fill`, null returns a field to the brand or default value. Values given to a clip win over its brand.

A filled template is an ordinary scene. It can be animated, checked, cut and undone like any clip. It is built again when the canvas, clip length, brand, safe_area goal or values change. Edits made to that scene with SCENE set are lost then, so change fields instead, or store your own template.

Words that are too long are shrunk step by step to about a third of the designed size. Beyond that the command fails and says which words to shorten.

## Your own template

`TEMPLATE load promo.json AS promo` reads assets/promo.json. `TEMPLATE define promo 'JSON'` takes it directly. Both test it on a wide and a tall canvas before storing it.

```json
{
  "about": "A round badge",
  "duration": 3,
  "fields": {
    "label": {"type": "text", "default": "New"},
    "accent": {"type": "color", "default": "#61edbd", "brand": "accent"}
  },
  "scene": {
    "layers": [
      {"id": "disc", "type": "ellipse", "x": {"=": "W-X-200"}, "y": {"=": "Y+200"}, "rx": {"=": "label_w/2+40"}, "fill": "{accent}"},
      {"id": "label", "type": "text", "text": "{label}", "size": 90, "fit": [320, 200], "x": {"=": "W-X-200"}, "y": {"=": "Y+200"}, "fill": "{on accent}"}
    ]
  }
}
```

The scene follows [SCENES.md](SCENES.md), with these additions.

| Form | Meaning |
|---|---|
| `"{label}"` | The value of a field |
| `"{on accent}"` | Black or white, whichever reads better on that colour |
| `"{accent over paper}"` | The colour, or black or white when it is too close to the other one |
| `{"=": "W/2"}` | Arithmetic, worked out when the template is filled |
| `"if": "logo"` | Leave this layer out when the field is empty |
| `"fit": [w, h]` | Required on text. The words shrink until they fit |
| `"lines": 3` | Allow this many lines. The default is one |

Names in arithmetic: `W` and `H` are the canvas in design pixels, where the short side is always 1080. `X` and `Y` are the side and top margins. `D` is the length in seconds. `tall` is 1 on tall canvases and 0 otherwise. `has_logo` is 1 when that field is filled. `label_w` and `label_h` are the measured size of the text layer `label`. Number fields can be used by name. There is no access to Python or files.

Field types: text, color, font, image, number. `brand` takes the value from the clip's brand: accent, paper, font, logo or name.

## Limits

- The built-in designs were looked at in three shapes with two brands and the default look. Their fit was also measured with long words on four canvases. Taste still needs a person.
- Text in a scene is not covered by the safe_area goal. Built-in designs read that goal and keep the margin themselves.
