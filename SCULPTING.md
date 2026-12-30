# Sculpt anything

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Pictures to figures](PICTURES.md) · [Your own models](MODELS.md) · [Characters](CHARACTERS.md)

Build a person, animal or prop from named parts and strokes in JSON. Sculpt in centimetres, then place it in a scene in metres. For a film, check both the shape and the motion.

## Sculpt on Linux

Use [Linux OpenGL](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) and the same commands as on Mac. Check `sculpting.status` in `./run.sh agent capabilities`. For `compiler_required` install `g++` or `clang++` with C++17. `build_on_use` means the first sculpt builds the helper. `cached` means it is ready. For `source_unavailable` check that you have the full checkout. Try `./run.sh agent sculpt study --start traveler`, then `./run.sh agent sculpt study --move walk`. Use `--quality high` on the scene for screen-space lighting.

## One command, repeated

```bash
./run.sh agent sculpt NAME
```

Choose a new name of up to 40 lowercase letters, digits, hyphens or underscores. Start with a letter or digit. Use `--start` only on the first call. Open `look` and follow `do`. Check `next` and try a move from `can`. Fix findings and accept the sheet before rendering. Use [the saved sculpture](#use-it-in-a-scene) in the user’s shot.

| Field | What it holds |
| --- | --- |
| `step` | Where you are, from 1 to 3 |
| `look` | A sheet to open: front, right, back, left and top on rulers in centimetres, and one lit view |
| `do` | The one thing to do now. Strokes that miss and pieces that hang in the air are named here. |
| `change` | A line that works, filled in with a stroke of yours |
| `closer` | The same sheet up close on one part |
| `can`, `move` | What it can do, and the line that shows it doing one of them |
| `next` | The next action, including a sample render once ready |
| `ready` | The current check passed. Review the sheet for fit and likeness. |

Over MCP call `ashen_sculpt` with `{"sculpture":"NAME"}`. The sheet comes back as an image. `./run.sh agent call` takes `{"action":"sculpt","sculpture":"NAME"}`.

`--set` takes only what changes, as JSON or `@file.json`. Naming a stroke again changes just the fields you send. `null` removes a stroke or a part.

## Start with a person

```bash
./run.sh agent sculpt actor --start person
```

These names copy editable starting shapes. A finished sculpture of your own works too.

| `--start` | Who you get |
| --- | --- |
| `person` | A woman with warm skin and dark brown hair in a ponytail, in a tank top and shorts |
| `amara` | A woman with deep brown skin and full, wavy black hair |
| `mei` | A woman with light skin and straight black hair |
| `sofia` | A woman with olive skin and long dark waves |
| `man` | A man with light skin, short brown hair and stubble |
| `marcus` | A man with dark skin, close-cut hair and a short beard |
| `rafael` | A man with tan skin, longer dark hair and a beard |

For a [walker](CHARACTERS.md#crowds), try `./run.sh agent sculpt study45 --start person --set '{"who":45}'`. It takes the walker’s build, skin, eyes and hair.

`--start traveler` copies a person in a jacket, vest, belt, trousers and laced boots, and `--start actor` copies one of your own. The copy is yours to change and the first one stays as it is.

```bash
./run.sh agent sculpt actor --set '{"measures": {"jaw": 1.0, "lips": 1.2, "age": 0.3}, "hair": {"color": "#6b4a30", "ponytail": null, "length": 40}, "skin": {"color": "#a8714f"}, "shirt": {"color": "#2f4d63"}}'
```

| Part | What to send |
| --- | --- |
| `measures` | `male` and `muscle` from 0 to 1. A trained stomach shows once `muscle` is up. `jaw`, `cheeks`, `lips`, `nose`, `build`, `waist`, `hips`, `shoulders` and `bust` around 1. `smile` from 0 to 1. Teeth show at `smile` 0.25 or more with `open` above 0.05. Set `open` to 0 for closed lips. `full` from 0 to 1 rounds the cheeks. `age`, `freckles`, `pores` and `oil` [change the skin](#skin). |
| `skin` | `color`, and any stroke you name to sculpt further |
| `eyes` | `color`, `iris`, `gaze` as `[right, up]` in degrees |
| `hair` | Plain words, as in `"two dutch braids, copper"` or `"bald"`, or `color`, `length` in centimetres, `tie`, `fringe`, `part`, `wave`, `sweep`, `volume`. `bun` as `[x, y, z, radius]`, or a list of them, puts it up, and `loose` above 1 lets more curls escape. `ponytail` as `[x, y, z]` ties it there and lets `length` hang down. `locks` are strands you draw yourself, each a path of `[x, y, z, radius]`. `guides` are some twenty to forty lines of `[x, y, z]` from root to tip that all hair follows, from its own hairline and in locks of its own, with `wave` for how far they bend. Set `count` for the number of strands and `width` in centimetres. Try `streaks` at 1 for bands of colour. Without a `width` fewer strands are wider. |
| `brows`, `lashes` | `color`, with `volume` for brows and `length` for lashes. For each brow set `count` for the number of hairs and `width` in centimetres. |
| `beard` | Add it with `{"grow": "beard", "on": "skin", "color": "#1d1511", "length": 0.14}`. The length in centimetres takes it from stubble to a full beard. |
| `shirt`, `jeans`, `shoes` | `color`. `from` picks the cut: `shirt` or `tank`, and `jeans` or `shorts`. `slack` above 1 gives a garment more folds. If either the top or the bottoms are missing, the body gets a fitted suit. Remove the top with `"shirt":null` in `--set`. |

Use `--near face` for the face, a part name or `--near '[0,-8,156,12]'` for `[x,y,z,width]` in centimetres.

### Skin

A person's skin needs no settings. Pores open on the nose and cheeks, lips and knuckles crease, the nose, ears and knuckles run redder, and palms are paler on dark skin. The marks stay in place when the figure moves, and a `smile` creases the corners of the eyes. Four words in `measures` change it.

| Word | What it does |
| --- | --- |
| `age` | 0 is a young adult, 0.5 about fifty and 1 about eighty. Adds folds to the face and neck, hollow cheeks and temples, a softer jaw, finer lines everywhere, thinner lips, veins and sun spots. Hair keeps its color, so make it gray yourself. |
| `freckles` | 0 for none to 1 for many, mostly where the sun reaches |
| `pores` | 1 is usual, 0 hides them and 1.6 opens them wide |
| `oil` | 1 is usual, 0 is dry and powdered, 1.6 shines on the nose, cheeks and forehead |

```bash
./run.sh agent sculpt actor --near face --set '{"measures": {"age": 0.8, "oil": 0.7}, "hair": {"color": "#8d8882"}}'
```

Colors painted from [a picture](#make-it-look-like-a-picture) replace the colors here. The pores and lines stay.

### Change a face by its places

`shift` sends a named place so many centimetres from where it is. Everything between the places follows smoothly, on both sides, with the eyes, brows, hair and glasses.

```bash
./run.sh agent sculpt actor --near face --set '{"shift": {"chin": [0, -0.3, 0.2], "left eye outer": [0.2, 0, 0.1]}}'
```

x runs to the figure's left, y away and z up, so a chin that comes forward has a negative y. The places are the forehead, the top, tip, base and sides of the nose, the corners, top and bottom of each eye, the inner end, peak and outer end of each brow, the corners of the mouth, the top and bottom of the lips, the chin and the top and bottom of each ear. Run `./run.sh agent sculpt actor --near words` to list their names under `words` → `shift places`. On anything else name your own with [`spots`](#anything-else). Send a place again to replace its shift, or `null` to take it back.

A few tenths of a centimetre change who somebody is. Look at the front and the side after each change.

### Make it look like a picture

Start a person, then name a picture. The answer lays the picture and your sculpture side by side and says what to do next, until the two agree.

```bash
./run.sh agent sculpt actor --set '{"match": {"face": {"picture": "face.jpg"}}}'
```

| Step | What to send in `match`, under the name you gave the picture |
| --- | --- |
| Zoom | `"box": [left, top, right, bottom]` in pixels, if the face is small in the picture |
| Mark | `"points": {"chin": [580, 898], "left eye outer": [747, 644]}`. At least five of the `places` in the answer, better ten, spread wide. Left is the figure's own left. Leave out what is hidden. |
| Outline | `"edges": [[[410, 755], [500, 850], [580, 898]]]`, lines drawn along the jaw, the nose or any outline you can see |
| Colors | `"paint": true` takes the colors of the picture without the light that fell on it |

Ashen works out how the head is turned in the picture and shapes the sculpture to fit the marks. `off_cm` gives the mean error and up to six worst marks, and the red lines on the sheet show it. Eyes, brows, hair, glasses, clothes and bones all follow. `ready` stays false until it fits.

- Match the expression first. For a smile send `{"measures": {"smile": 0.6}}`, which also adds the places `mouth top` and `mouth bottom`. `full` from 0 to 1 gives young, round cheeks.
- Model what lies over the face, such as hair and glasses, before you paint. Otherwise their picture ends up on the skin.
- One picture shapes both sides alike. What it does not show stays a good guess. Add a second picture from another side under a new name and both have to agree.
- Draw hair right on the picture: `{"hair": {"drawn": [{"in": "face", "lines": [[[419, 160], [395, 133], [345, 166]], [[416, 160], [400, 149], [351, 189]]], "lift": [0.4, 1.4, 0.6]}]}}`. Each line runs from root to tip and strands fill the space between them. One line alone is a wisp. `lift` is how far it stands off the head, in centimetres. `streaks` from 0 to 1 sets light and dark strands apart.
- `"whole": true` keeps a hard part such as glasses from bending.

#### The whole figure

Name a whole-person picture `body` or give it `"shows":"body"`. The steps are the same: mark, outline, paint. Give the face a close picture of its own as `face`.

```bash
./run.sh agent sculpt actor --set '{"match": {"body": {"picture": "standing.jpg"}}}'
```

| Step | What to send in `match`, under `body` |
| --- | --- |
| Mark | `"points": {"neck": [357, 326], "left elbow": [483, 548]}` for the joints: neck, shoulders, elbows, wrists, knuckles, hips, knees, ankles and toes. Mark at least eight, including three among neck, shoulders and hips. Add `chin`, `nose tip` and the outer corners of the eyes for the tilt of the head. |
| Outline | `"edges": {"left_leg": [[[478, 744], [466, 856], [446, 984]]], "body": [[[324, 560], [315, 587]]]}`, lines along the picture's outline, each under `neck`, `shoulders`, `body`, `left_leg`, `right_leg`, `left_arm` or `right_arm` |
| Colors | `"paint": true` lays the picture's colors on skin, hair, clothes and shoes |

Ashen reads the pose from the joints, sizes the head, trunk, arms and legs to match, then makes each limb as thin or full as the outline. The sheet shows the figure standing as it does in the picture, and its other side. The answer holds what it found:

- `off_cm` and `outline_off_cm` say how far joints and outlines still are from the picture.
- `pose` is how it stands there. Send it with `--set '{"pose": ...}'` to keep it, or use it in a scene.
- `proportions` and `flesh` take factors from 0.3 to 1.9, 1 as they were. Set your own with `{"proportions": {"legs": 1.05, "head": 0.95}}` for `legs`, `hips`, `trunk`, `shoulders`, `arms`, `neck` and `head`. They change how long and wide the frame is and leave limbs as thick as they were, so make a small or slight person with `flesh` as well: it says how full each limb is from its root to its tip, as in `{"flesh": {"arm": [0.8, 0.75, 0.72, 0.72, 0.75]}}`. `flesh` takes 5 numbers for `arm`, `leg`, `thigh`, `shin` and `calf`, 7 for `body`, `chest` and `back`, and 3 for `neck` and `shoulders`. Above 1 is fuller, and for `shoulders` it slopes them more.

##### The same stance from other sides

One picture cannot show how deep a body is. If you have the same person in the same stance from the side or the back, such as the views of a character sheet, add each as a picture of its own. `same` names the first one and `from` says which side of the figure it shows.

```bash
./run.sh agent sculpt actor --set '{"match": {"profile": {"picture": "right.jpg", "same": "body", "from": "right"}}}'
```

`from` is `front`, `right`, `back`, `left` or degrees round to the figure's right, such as 45. Four marked joints are enough in such a picture. Draw its outline the same way: seen from the side, the lines for `body` and the legs set the chest, back, shins and calves. All views shape one figure and each one paints the side it sees.

Dress the figure like the picture before you paint: a jacket the figure does not wear is painted onto its shirt. For someone in a jacket, trousers and boots, begin with `--start traveler`. Places no picture shows take the color of the other side, or what is usual at that height, so add a picture from behind if you have one. A plain backdrop keeps its color off the edges of the figure. If the figure wears `glasses`, their lines in the picture are kept off the skin and eyes behind them. The marks work best on a standing figure with both feet in view.

#### Anything else

It works for anything, not only people. Name at least five places on your own sculpture. Start with `{"spots": {"snout": [0, -20, 41], "left ear": [5, 0, 50]}}` and mark the same ones in the picture.

### Push it into shape

For a region without a named place, push what is already there. A push takes hold of an egg `at` a place with `size`, lets go over `soft` centimetres, and moves, grows or turns what it holds. Skin, eyes, hair, glasses, clothes and bones all follow, and nothing is built again.

```bash
./run.sh agent sculpt actor --near face --set '{"push": {"eyes": {"at": [3.1, -8, 156.8], "size": [2.2, 3, 1.5], "soft": 1.9, "grow": 1.2, "mirror": true},
  "chin": {"at": [0, -8, 145], "size": 2, "soft": 3, "move": [0, 0, 0.6]}}}'
```

`move` is in centimetres, `turn` in degrees and `grow` is one number or three. `null` takes a push away.

### Give it other shapes

`shapes` are forms a finished sculpture can take, such as a smile or a round mouth. A scene blends them over time before the bones bend them. Each has the words from above, measured from the finished sculpture.

```bash
./run.sh agent sculpt sam --start person --set '{"shapes": {"smile": {"shift": {"left mouth corner": [0.3, 0, 0.3]},
  "push": {"cheek": {"at": [4, -7, 152], "size": 1.5, "soft": 2, "move": [0, -0.2, 0.3], "mirror": true}},
  "tint": {"cheek": {"at": [4, -8, 152], "size": 1.5, "soft": 2, "color": "#c0584a", "strength": 0.3, "mirror": true}}}}}'
```

```json
"objects": {"sam": {"shape": "sculpture", "sculpture": "sam", "material": "plain", "shapes": {"smile": 0.5}}},
"tracks": {"objects.sam.shapes.smile": [[0, 0], [0.6, 1]]}
```

- Shapes add up, each by its amount from -2 to 2. Code takes them as `s.sculpt("sam", shapes={"smile": 0.5})`.
- `tint` colours an egg of skin. `strength` is how much of `color` it takes.
- `moves` brings many places at once, for a shape measured somewhere else: `{"smile": {"moves": "/path/smile.npz"}}`. The file holds `at` and `move`, a row `[x, y, z]` in centimetres for each place. It can hold `colour` with three factors for each, `reach` in centimetres, 1 unless given, and `side`: 1 for places that only move what is above the mouth, 2 for below it and 0 for both. The same names work as lists in place of the path.
- Brows, lashes, beards and clothes go along. Eyes, teeth, the tongue and the hair of the head stay. A shape moves the skin smoothly, so let [`face`](#let-it-speak) open the mouth and close the eyes.
- Files made with `agent export` hold the sculpture without its shapes.

## Start with anything else

Send the big shapes first. This is a cup.

```bash
./run.sh agent sculpt cup --set '{"cup": {"look": "gloss", "color": "#c24a3a",
  "wall": {"add": "limb", "path": [[0,0,4,4], [0,0,9,4.4]]},
  "flat": {"cut": "plane", "at": [0,0,1], "away": [0,0,1]},
  "hollow": {"cut": "limb", "path": [[0,0,5,3.6], [0,0,16,4.1]]},
  "handle": {"add": "limb", "path": [[4,0,9,0.6], [7,0,8.5,0.6], [7,0,4.5,0.6], [4,0,3.5,0.6]], "soft": 0.4}}}'
```

Use cm. In front view x points right, y away and z up. On a part `coarse` caps cell size and `finest` limits refinement.

See the [traveler](examples/sculptures/traveler/sculpture.json) for lapels and laces or the [dragon](examples/sculptures/dragon/sculpture.json) for scales and wings. `./run.sh agent sculpt dragon` saves edits in your copy. Old strokes named `made` become `made_` with extra underscores as needed. See `renamed`.

### What a stroke does

| Verb | Effect |
| --- | --- |
| `add`, `cut`, `keep` | Put a shape on, take it away, or keep only what is inside it |
| `swell`, `crease` | Raise or press in the surface under a shape by so many centimetres |
| `rough` | Texture so many centimetres deep. `grain` is its size and `kind` is `smooth`, `fine`, `folds` or `plates` for scales and cobbles. |
| `paint` | Color what lies under a shape |
| `hollow` | Leave only a wall of so many centimetres of what is there so far. `color` is for the inside. Cut an opening after it. |
| `open`, `hold` | For cloth. Where a garment ends and where it is fixed. |

`add`, `cut` and `keep` name their shape, as in `{"add": "ball", ...}`. `swell`, `crease` and `rough` take a depth and `paint` a color, with the shape beside it in `shape`.

| Shape | Fields |
| --- | --- |
| `ball`, `block` | `at`, `size` from the middle to the edge as one number or three, `turn` in degrees. `round` softens a block. |
| `limb` | `path` of `[x, y, z, radius]` points. An optional fifth value sets strength. `"round":false` gives straight segments. `"fade":false` keeps strength at the tips. |
| `loft` | `rows` of `[z, half width, front y, back y]` at two or more heights. Add centre X and squareness or set `square` for the whole loft. |
| `plate` | `outline`, `thick` and optional `bend` radius. |
| `turned` | `outline` of `[out from the middle, z]` places, spun round the upright line through `at`. `round` eases its corners and `smooth` makes one flowing curve. With `thick` the outline is an open line. Vases, wheels, columns, bolts. |
| `rail` | `outline` of `[across, up]` places drawn along a `path`, with clean corners. `closed` joins the ends, `curve` rounds the way, `up` says which way is up, and `round` and `thick` work as in `turned`. Frames, mouldings, gutters, trims. |
| `web` | `paths` of two or more lines with a skin stretched between them, `thick`, `sag`. Wings, fins, sails, leaves. |
| `plane` | `at` and the direction `away`. Flat cuts. |
| `wrap` | `of` another part and `out`, how far from it. Armor, bark, a fitted layer. |

| Option | Effect |
| --- | --- |
| `soft` | Blend distance in cm. Zero gives a hard edge. |
| `fine`, `per` | Raise `fine` for detail or `per` for more samples on curves and lofts |
| `edge` | For `add`, `cut` or `keep` give `soft` in cm and choose `melt`, `bevel`, `round`, a sunk `seam` or a raised `bead`. |
| `repeat` | `{"count": 8, "turn": 45}`. Each copy adds a `step`, a `turn` round `about` and a `scale`. Step for a row, turn for a ring, both for spiral stairs. `along` follows a path, `curve` rounds it. |
| `mirror` | Repeats it on the other side. With `keep` both sides stay. |
| `on` | `front`, `back`, `left`, `right`, `top` or `bottom`. For a ball, limb or plate, points become `[across, up]` read off that view and land on the surface. |
| `width`, `strength` | How far it fades and how strongly it acts |
| `color`, `look`, `made` | Changes them for this stroke only. With `cut` and `keep` that is the face it leaves. `made` goes with every stroke but `swell`, `crease` and `rough`. `paint` with a color alone tints a material and leaves it what it is. |

In the [cup](#start-with-anything-else), add `"color":"#f1ba54"` inside `handle` to colour that stroke alone. To change just that color send `--set '{"cup":{"handle":{"color":"#f1ba54"}}}'`.

Move several strokes together with `{"strokes": [...], "at": [...], "turn": [...], "scale": 1, "mirror": true}`. Use `repeat` for copies or `alone` to mesh the group separately.

Hard things need few strokes. This wheel is five, with eight windows, six bolts and every edge eased:

```bash
./run.sh agent sculpt wheel --set '{"wheel": {"look": "metal", "color": "#9aa3ad",
  "rim": {"add": "turned", "thick": 0.5, "outline": [[20, -4], [18.5, -3], [18.5, 3], [20, 4]]},
  "disc": {"add": "turned", "outline": [[0, -1], [18.5, -1], [18.5, 1], [0, 1]], "soft": 0.6, "edge": "round"},
  "windows": {"cut": "plate", "outline": [[9, -1.8], [15, -3], [15, 3], [9, 1.8]], "smooth": false, "thick": 12, "soft": 0.4, "edge": "bevel", "repeat": {"count": 8, "turn": 45}},
  "hub": {"add": "turned", "outline": [[0, -2], [6, -2], [6, 2.5], [5, 3.4], [0, 3.4]], "round": 0.2, "soft": 0.5, "edge": "bead"},
  "bolts": {"add": "turned", "outline": [[0, 3], [0.8, 3], [0.8, 4], [0, 4]], "at": [4, 0, 0], "round": 0.1, "repeat": {"count": 6, "turn": 60}}}}'
```

### What a part can be

| Part | Fields |
| --- | --- |
| Sculpted | Strokes, `color` and `look`: `skin`, `lip`, `eye`, `hair`, `cloth`, `leather`, `ink`, `matte`, `metal`, `gloss`. The last three take `roughness`, `metalness` and `grain`. Or `made` in place of `look`, on a part or a stroke, with [any material](STUDIO.md#what-things-are-made-of): `"made":"rust"` or `"made":{"like":"oak","wish":"old"}`. `color` then tints it. A ready part such as `"from":"body"` or `"from":"suit"` is then of that all over, like a statue. Eyes, mouths, hair and fur take only a color, and a stroke of a part with a living `look` (`skin` to `ink`) cannot have `made`: give it a part of its own. For glass, set an [object with `transmission`](OPTICS.md) in the scene beside it. |
| Eyes | `{"eye": [x, y, z], "size": 1.2, "iris": 0.6, "color": "#5a7078", "mirror": true}`. They bring their own lids. `lids` runs from 0 for none to 1 for shut. With `"blink": true` the lids [close](#let-it-speak). |
| Mouth | `{"mouth": [x, y, z], "size": 2.2, "on": "head"}` cuts a mouth that [speaks](#let-it-speak) into the skin of `head`, with teeth and a tongue. `size` is half its width. |
| Fur | `{"grow": "fur", "on": "hide", "length": 4}`. It takes the colors painted under it and stays clear of eyes, nose and claws. `lie` is the direction it falls. `spread` varies that direction and `curl` counts turns. For feathers give `vane` across the shaft in cm. Try `{"grow":"fur","on":"wing","length":6,"vane":1.2,"width":0.08}`. |
| Fixed to another part | `"on": "belt"` on a part with strokes. Each piece keeps its shape and rides on the spot it touches: pouches, buttons, badges. |
| Cloth | Strokes for the cut of a garment and `"worn": ["skin", "shirt", "jeans"]`. It hangs on those parts. `gap` in cm sets the clearance. Raise `stiff` for harder folds. Name every garment under it, or that one shows through. A loose coat also needs a `hold` over each shoulder, or it slides down. |

## Make it move

```bash
./run.sh agent sculpt actor --move walk
```

`--move` also takes a JSON list of moves. The sheet then shows the bones in yellow and four moments of the move. `next` films it. `can` lists what this one does. The [moves](PICTURES.md#use-it-in-a-scene) are the same as for a figure from a picture, and they add up.

Nobody has to place bones. A person has them, down to fingers and eyelids. For anything else Ashen reads them from the strokes: limbs that reach the floor become legs, webs on both sides become wings, and a head, neck, tail and arms are found the same way. Skin bends, cloth and hair swing after, and hard parts such as metal turn whole. `"whole": true` makes any part do so, such as a wheel or a helmet. A thing without limbs, such as a cup or a chair, has none.

If a limb bends in the wrong place, send its points from where it grows to its tip, in centimetres. A fourth number is how thick it is.

```bash
./run.sh agent sculpt dragon --set '{"bones": {"tail": [[0,18,24,6.5], [0,32,16,4.5], [14,56,4,1.8], [24,60,4,0.6]]}}'
```

`{"points": [...], "on": "body", "as": "leg", "mirror": true}` says what it grows on, what it is and that there is one on each side. A bone you give takes the place of the one found on the same line. `as` is `body`, `neck`, `head`, `leg`, `arm`, `wing`, `tail`, `shoulder`, `finger` or `eye`. `null` takes a bone away with all that grows on it, so a hand goes with its arm. `"bones": false` clears the rig. A mouth, brow or blinking eye can still add bones. `pose` in the sculpture keeps joints turned for good, as in `{"pose": {"left_arm": [0, 0, 20]}}`.

## Put its hands and feet somewhere

A `pose` says where things go and the body works out the rest. Knees and elbows bend, a shoulder rises with a high hand and the hips come down as far as the legs need. Places are centimetres as the figure stands: x to the right in the front view, y away, z up.

```json
"pose": {"left_arm": {"at": [27, -33, 127], "fingers": [0.4, -0.5, 0.6], "palm": [-0.5, 0, 0.8], "grip": 0.1},
         "right_leg": {"at": [-13, 2, 0], "toes": [-0.3, -1, 0]}, "body": {"move": [-3, 0, -2]}, "head": [4, 0, -12]}
```

| Joint | What it takes |
| --- | --- |
| An arm | `at` for the root of its fingers. `fingers`, `palm` and `elbow` are the ways they point. `grip` runs from −1 for bent back through 0 for open to 1 for a fist, or by finger: `{"index": 0, "rest": 0.9}` points. |
| A leg | `at` for the floor under its ankle. `toes`, `sole` and `knee` are the ways they point, `bend` lifts the toes, −90 to 90 degrees. |
| `body` | `move` in centimetres and `turn` in degrees. Move it down to kneel or sit. |
| Any joint | Three turns from −180 to 180 degrees, as in `"head": [4, 0, -12]` |

In the sculpture itself give just one pose. In a scene, a list goes through up to 40 poses. Each is reached `at` its second, stays for `hold` and can turn the figure by `heading` degrees. A figure that walks or runs meanwhile goes round that way, just as with the move `turn`. The head leads, the arms unroll after it and the feet step to their new places one at a time.

```json
"pose": [{"at": 0, "hold": 0.5, "pose": {}},
         {"at": 1.8, "hold": 1, "heading": 35, "pose": {"right_arm": {"at": [-22, -52, 138], "fingers": [0, -1, 0.1], "palm": [0.7, 0, -0.6], "grip": {"index": 0, "rest": 0.9}}}},
         {"at": 4, "pose": {}}]
```

## Let it speak

Give it a mouth. For a person that is `{"mouth": {"mouth": true, "on": "skin"}}`, which opens the lips it has. For anything else say where the middle of the lips is:

```json
{"mouth": {"mouth": [0, -7, 41], "size": 2.2, "on": "head", "lips": 0.6, "color": "#b0564c"},
 "eyes": {"eye": [2.7, -5.9, 47.5], "size": 1.7, "mirror": true, "on": "head", "blink": true},
 "brows": {"brow": [2.7, -7.4, 50.6], "size": 1.7, "on": "head", "line": {"add": "limb", "path": [[1.2, -7.7, 50.3, 0.35], [4.4, -6.5, 50.4, 0.2]], "mirror": true}}}
```

The mouth lies on the skin and takes its slope. `lips` swells them, `color` paints them, `curve` lifts the corners and `"teeth": 0` leaves only the tongue. Keep about one `size` of skin free below it for the chin. `blink` lets eyes with lids close, and a part with a `brow`, the middle of the left one, moves as a brow. A person with a mouth has both already.

Then tell its `face` what to do, with the names and measures a [`person`](PERFORMANCE.md#mark-the-sounds) has:

```json
{"shape": "sculpture", "sculpture": "hero", "material": "plain", "do": "idle",
 "face": {"speech": [{"at": 0.2, "sound": "rest"}, {"at": 0.35, "sound": "M"}, {"at": 0.5, "sound": "A"}, {"at": 0.9, "sound": "A"}, {"at": 1.1, "sound": "rest"}], "smile": 0.3}}
```

| Field | What it does |
| --- | --- |
| `speech` | Mouth poses at their seconds: `rest`, `M` for M, B and P, `F` for F and V, `A`, `E` also for I, `O`, `U`, `L` also for TH, `S` and `T`. Up to 1,024. Send a vowel twice to hold it, as in singing. |
| `mouth` | Opening, rounding, teeth and tongue from 0 to 1 instead of `speech` |
| `smile`, `smirk` | From -1 to 1 |
| `gaze`, `blink` | Gaze is a pair from −0.65 to 0.65, right and up. Blink runs from 0 for open to 1 for shut. Without them the eyes live by themselves. |
| `brow`, `brow_left`, `brow_right` | From -1, a frown, to 1 |

All but `speech` can have tracks, such as `objects.hero.face.blink`. In Python use `s.sculpt("hero", face={"speech": keys, "smile": .3})`. The shape is made once and bones move the skin from there. `agent export` takes it along.

## Use it in a scene

In JSON a sculpture is one object. Its size in metres comes from its centimetres. It stands with its lowest point at zero. Set `"floats":true` in the sculpture to keep its own heights.

```json
"dragon": {"shape": "sculpture", "sculpture": "dragon", "material": "floor", "position": [0, 0, 0], "rotation": [0, 0, 40],
           "do": [{"move": "walk", "from": 0, "to": 4}, {"move": "flap", "from": 2, "to": 6}]}
```

In Python use `s.sculpt("dragon", (0, 0, 0), do="walk", heading=40)`. It returns the parts by name, each with `joints`. `life` defaults to 1 with a head bone, 0 otherwise. `do`, `pose` and `life` work [as they do for figures](PICTURES.md#use-it-in-a-scene). `tag` can be a dictionary with one for each part, so a shader can treat skin, hair and cloth differently. A floor far larger than the subject should have `"casts_shadow": false`, which keeps the shadows under it sharp.

A sculpture uses fewer triangles at a distance. `--geometry original` turns off that simplification. Linux OpenGL can still reduce detail to fit its limit of 24 million rows.

On a ray tracing Mac try `--quality cinema --subframes 16` for skin, eyes and hair. On Linux try `--quality high --subframes 16`. For a Mac without rays use `--quality film`. Use side light to check skin detail.

### Hair and clothes that move

Hair, ponytails, loose curls and hanging cloth move by themselves. They hang straight down when the head tilts, trail when the sculpture runs, turns or is moved by a track, swing back when it stops and stay outside the body. Long hair swings slowly and short hair fast. There is nothing to turn on.

Wind comes from the light and reaches everything in the scene. Give it in metres per second as `[x, y]`. 2 is a breeze, 5 lifts long hair and 10 is a storm. A track makes a gust:

```json
"light": {"wind": [0, 0]},
"tracks": {"light.wind": [[1, [0, 0]], [1.8, [5, 1]], [3, [4, 0.5]], [3.8, [0, 0]]]}
```

For a separate layer of cloth try `s.sculpt("dragon", do="fly", wear="cape")`. See [a silk cape in the wind](examples/mantle.py).

In Python call `s.light(wind=(4, 1))` before `s.sculpt`. A bun stays put and only its loose curls move. Strands don't push each other apart, and cloth swings from where it is held without folding.

## Open it somewhere else

`./run.sh agent export dragon` saves a `.glb` with bones and [clips](MODELS.md#open-it-somewhere-else). Export a scene for moves missing from `clips`, such as `turn` or `skate`. Add `--format usdz` for iPhone.

## Limits

- Feet meet level ground at the height the sculpture stands on. For automatic steps on stairs, sitting on cue and handling props use a [procedural character](CHARACTERS.md).
- Ashen caches the shape and bones after building them.
- [Matching a picture](#make-it-look-like-a-picture) shapes a face, a whole person or any sculpture with named places. It reads a standing pose. For someone sitting, lying or in the air, set the `pose` yourself.
- Clothes made of strokes, like the traveler's, are cut for one body. They follow `shift`, `push`, `proportions` and `flesh`. After a change of `measures` look for places where they no longer fit.
- Sculptures are saved in `takes/sculptures/NAME`.
