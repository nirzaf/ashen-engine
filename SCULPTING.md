# Sculpt anything

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Pictures to figures](PICTURES.md) · [Characters](CHARACTERS.md)

Say what a thing is made of and Ashen builds it solid: a person with skin, hair and clothes, a dragon, a bear with fur, a robot, a cup. Then it stands, walks, waves or flies. A sculpture is a short JSON document of named parts and strokes. No other model, scan or download is used.

## One command, repeated

```bash
./run.sh agent sculpt NAME
```

Every run answers with the same fields. Open the sheet in `look`, do what `do` says, then send `change` with your own numbers. Stop when it looks right.

| Field | What it holds |
| --- | --- |
| `step` | Where you are, from 1 to 3 |
| `look` | A sheet to open: front, right, back, left and top on rulers in centimetres, and one lit view |
| `do` | The one thing to do now. Strokes that miss and pieces that hang in the air are named here. |
| `change` | A line that works, filled in with a stroke of yours |
| `closer` | The same sheet up close on one part |
| `can`, `move` | What it can do, and the line that shows it doing one of them |
| `next` | The line that films it |
| `ready` | True when nothing is loose or wasted |

Over MCP call `ashen_sculpt` with `{"sculpture":"NAME"}`. The sheet comes back as an image. `./run.sh agent call` takes `{"action":"sculpt","sculpture":"NAME"}`.

`--set` takes only what changes, as JSON or `@file.json`. Naming a stroke again replaces it. `null` removes a stroke or a part.

## Start with a person

```bash
./run.sh agent sculpt sam --start person
```

The answer is a dressed adult, right from every side. Say who it is.

```bash
./run.sh agent sculpt sam --set '{"measures": {"male": 1, "jaw": 1.05}, "hair": {"length": 6, "color": "#2b1d15"}, "skin": {"color": "#a8714f"}, "shirt": {"color": "#2f4d63"}}'
```

| Part | What to send |
| --- | --- |
| `measures` | `male` and `muscle` from 0 to 1. `jaw`, `cheeks`, `lips`, `nose`, `build`, `waist`, `hips`, `shoulders` and `bust` around 1. |
| `skin` | `color`, and any stroke you name to sculpt further |
| `eyes` | `color`, `iris`, `gaze` as `[right, up]` in degrees |
| `hair` | `color`, `length` in centimetres, `part`, `wave`, `sweep`, `volume` |
| `brows`, `lashes` | `color` |
| `beard` | Add it with `{"grow": "beard", "on": "skin", "color": "#1d1511", "length": 0.14}`. The length in centimetres takes it from stubble to a full beard. |
| `shirt`, `jeans`, `shoes` | `color`. `slack` above 1 gives a garment more folds. Remove a garment with `null` and a fitted suit takes its place. |

Use `--near face` for the face.

## Start with anything else

Send the big shapes first. This is a cup.

```bash
./run.sh agent sculpt cup --set '{"cup": {"look": "gloss", "color": "#c24a3a",
  "wall": {"add": "limb", "path": [[0,0,4,4], [0,0,9,4.4]]},
  "flat": {"cut": "plane", "at": [0,0,1], "away": [0,0,1]},
  "hollow": {"cut": "limb", "path": [[0,0,5,3.6], [0,0,16,4.1]]},
  "handle": {"add": "limb", "path": [[4,0,9,0.6], [7,0,8.5,0.6], [7,0,4.5,0.6], [4,0,3.5,0.6]], "soft": 0.4}}}'
```

Units are centimetres. x runs to the right in the front view, y away from you and z up, so the front of a thing is at negative y.

The dragon in [examples/sculptures](examples/sculptures/dragon/sculpture.json) shows scales, wings, claws and eyes in one document. `./run.sh agent sculpt dragon` opens it, and your changes are saved as your own copy.

### What a stroke does

| Verb | Effect |
| --- | --- |
| `add`, `cut`, `keep` | Put a shape on, take it away, or keep only what is inside it |
| `swell`, `crease` | Raise or press in the surface under a shape by so many centimetres |
| `rough` | Texture so many centimetres deep. `grain` is its size and `kind` is `smooth`, `fine`, `folds` or `plates` for scales and cobbles. |
| `paint` | Color what lies under a shape |
| `open`, `hold` | For cloth. Where a garment ends and where it is fixed. |

`add`, `cut` and `keep` name their shape, as in `{"add": "ball", ...}`. `swell`, `crease` and `rough` take a depth and `paint` a color, with the shape beside it in `shape`.

| Shape | Fields |
| --- | --- |
| `ball`, `block` | `at`, `size` from the middle to the edge as one number or three, `turn` in degrees. `round` softens a block. |
| `limb` | `path` of `[x, y, z, radius]` points. Arms, tails, horns, cables, handles. |
| `loft` | `rows` of `[z, half width, front y, back y]`. Torsos, bottles, hulls. |
| `plate` | `outline` and `thick`. Ears, blades, signs. |
| `web` | `paths` of two or more lines with a skin stretched between them, `thick`, `sag`. Wings, fins, sails, leaves. |
| `plane` | `at` and the direction `away`. Flat cuts. |
| `wrap` | `of` another part and `out`, how far from it. Armor, bark, a fitted layer. |

| Option | Effect |
| --- | --- |
| `soft` | How far the stroke blends into what is there. A larger number gives flesh, 0 gives a hard edge. |
| `mirror` | Repeats it on the other side |
| `on` | `front`, `back`, `left`, `right`, `top` or `bottom`. Points become `[across, up]` read off that view and land on the surface. |
| `width`, `strength` | How far it fades and how strongly it acts |
| `color`, `look` | Changes them for this stroke only |

A group sets several strokes in place together: `{"strokes": [...], "at": [...], "turn": [...], "scale": 1, "mirror": true}`.

### What a part can be

| Part | Fields |
| --- | --- |
| Sculpted | Strokes, `color` and `look`: `skin`, `lip`, `cloth`, `leather`, `matte`, `metal`, `gloss` |
| Eyes | `{"eye": [x, y, z], "size": 1.2, "iris": 0.6, "color": "#5a7078", "mirror": true}`. They bring their own lids. `lids` runs from 0 for none to 1 for shut. |
| Fur | `{"grow": "fur", "on": "hide", "length": 4}`. It takes the colors painted under it and stays clear of eyes, nose and claws. `lie` is the direction it falls. |
| Cloth | Strokes for the cut of a garment and `"worn": ["skin"]`. It is hung on those parts and folds by itself. |

## Make it move

```bash
./run.sh agent sculpt sam --move walk
```

The sheet then shows the bones in yellow and four moments of the move. `next` films it. `can` lists what this one does. The [moves](PICTURES.md#use-it-in-a-scene) are the same as for a figure from a picture, and they add up.

Nobody has to place bones. A person has them, down to fingers and eyelids. For anything else Ashen reads them from the strokes: limbs that reach the floor become legs, webs on both sides become wings, and a head, neck, tail and arms are found the same way. Skin bends, cloth and hair swing after, and hard parts such as metal turn whole. A thing without limbs, such as a cup, has none.

If a limb bends in the wrong place, send its points from where it grows to its tip, in centimetres. A fourth number is how thick it is.

```bash
./run.sh agent sculpt dragon --set '{"bones": {"tail": [[0,18,24,6.5], [0,32,16,4.5], [14,56,4,1.8], [24,60,4,0.6]]}}'
```

`{"points": [...], "on": "body", "as": "leg", "mirror": true}` says what it grows on, what it is and that there is one on each side. `as` is `body`, `neck`, `head`, `leg`, `arm`, `wing` or `tail`. `null` takes a bone away and `"bones": false` all of them. `pose` in the sculpture keeps joints turned for good, as in `{"pose": {"left_arm": [0, 0, 20]}}`.

## Use it in a scene

In JSON a sculpture is one object. Its size in metres comes from its centimetres.

```json
"dragon": {"shape": "sculpture", "sculpture": "dragon", "material": "floor", "position": [0, 0, 0], "rotation": [0, 0, 40],
           "do": [{"move": "walk", "from": 0, "to": 4}, {"move": "flap", "from": 2, "to": 6}]}
```

In Python use `s.sculpt("dragon", (0, 0, 0), do="walk", heading=40)`. `do`, `pose` and `life` work [as they do for figures](PICTURES.md#use-it-in-a-scene). A floor far larger than the subject should have `"casts_shadow": false`, which keeps the shadows under it sharp.

Draw people and fur with `--quality cinema --lighting gi --subframes 16` for the closest look at skin, eyes and hair.

## Limits

- Feet meet level ground at the height the sculpture stands on. For stairs, seats, props and speech use a [procedural character](CHARACTERS.md).
- The first build of a new shape takes a few seconds, fine scales and dressed people up to about 20. Its bones take a few more the first time it moves. After that both are kept and open at once.
- Sculptures are saved in `takes/sculptures/NAME`.
