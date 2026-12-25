# Bring a picture to life

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Characters](CHARACTERS.md)

Give Ashen a drawing or photo. Everything runs on the Mac. Nothing is uploaded and no other model is used.

| The picture shows | It becomes | Try |
| --- | --- | --- |
| A whole scene | [A place](#a-whole-picture-as-a-place) the camera flies through, with the people in it alive | `./run.sh agent bring citadel` |
| Many pictures, for one video | [A film](FILMS.md#make-a-video-from-a-folder-of-pictures) with every picture as a shot | `./run.sh agent film FOLDER` |
| One figure on a plain backdrop | A solid figure that walks, waves and dances, as described below | `./run.sh agent bring fox` |
| The same person from several sides | [A figure that matches every picture](#a-person-from-several-pictures) and moves | `./run.sh agent bring FOLDER` |

The engine chooses by looking at the backdrop. Add `--kind place` or `--kind person` to choose yourself.

For a person who holds up in a close-up from every side, use [several pictures](#a-person-from-several-pictures). With one picture, [shape a sculpture after it](SCULPTING.md#make-it-look-like-a-picture) instead. That takes the face and the [whole figure](SCULPTING.md#the-whole-figure). For a finished 3D model, [bring in its file](MODELS.md).

## One command, repeated

```bash
./run.sh agent bring PICTURE
```

Every run answers with the same fields. Look at the picture in `look`, do what `do` says, then run `next`. Stop when `ready` is true.

| Field | What it holds |
| --- | --- |
| `step` | Where you are, from 1 to 3 |
| `look` | A sheet to open. First the picture with numbered joints and a pixel ruler, at the end the figure from four sides and in motion |
| `do` | The one thing to do now |
| `next` | The exact line to run when you agree |
| `change` | The same line with a part filled in, ready for your own points |
| `ready` | True when the figure can go in a scene |

| Step | What the engine does | What you do |
| --- | --- | --- |
| 1. Check the joints | Finds the figure and places its joints | Compare the dots with the limbs. Send better points for any that sit wrong. |
| 2. Put these right | Lists what does not fit, with its own fix in `next` | Run `next`, or send your own points. The step is skipped when nothing is wrong. |
| 3. Alive | Builds, paints and moves the figure | Look at the sheet. `next` renders a short film. |

Try it on the picture that ships with Ashen.

```bash
./run.sh agent bring fox
```

Over MCP call `ashen_bring` with `{"picture":"fox"}`. The sheet comes back as an image, and `next` is the tool call to make. `./run.sh agent call` takes `{"action":"bring","picture":"fox"}` and answers with the next request.

## Correct a limb

You only point. The engine measures how wide each limb is, what lies in front and what the hidden sides look like. Points are `[x, y]` in pixels of the picture, read off the ruler. Start where the limb joins the body and end at its tip.

```bash
./run.sh agent bring fox --set '{"left_arm": [[420, 500], [480, 560], [486, 630], [478, 655]]}'
```

Send only the parts that change. `null` removes a part, and a new name adds one, such as `tail`, `hat` or `bag`.

| Need | Send |
| --- | --- |
| Something worn or held | `{"hat": [[360, 180], [360, 120]]}`. It moves with the part under its first point. Add `"on": "right_arm"` to choose. |
| A tail or cloak behind the body | `{"tail": {"behind": true, "points": [[300, 420], [380, 500]]}}` |
| A flat thing such as an ear, a sign or a coat | `{"sign": {"flat": 0.2, "points": [[420, 180], [420, 260]]}}` |
| A limb that comes out too thin or wide | A third number on its points, `[x, y, half_width]` |
| Backdrop that was taken for the figure | `{"background": [[545, 530]]}` |

Use `--kind person`, `animal` or `thing` when the first guess is wrong and `--height` for its size in metres. `right_arm` is the arm on the left side of the picture when the figure faces you.

## Use it in a scene

The last answer gives a line for each kind of shot in `use`. In JSON a figure is one object.

```json
"fox": {"shape": "figure", "figure": "fox", "material": "floor", "position": [-1, 0, 0], "rotation": [0, 0, 60],
        "do": [{"move": "walk", "from": 0, "to": 2.6},
               {"move": "turn", "from": 2.4, "to": 3.1, "by": -60},
               {"move": "wave", "from": 3.1, "to": 5}]}
```

In Python use `s.bring("fox", (-1, 0, 0), do="wave")`.

`can` lists the moves a figure has. They depend on its limbs.

| Move | What it does |
| --- | --- |
| `idle` | Stands and breathes |
| `look`, `nod` | Turns or nods the head |
| `wave`, `cheer`, `point` | Lifts one arm, all of them, or one straight ahead |
| `bow` | Bends forward and comes up again |
| `walk`, `run` | Steps forward and covers ground. Feet stay where they land. An animal seen from the side goes on all fours. |
| `hop`, `dance`, `sway` | Moves on the spot |
| `flap`, `fly` | Beats its wings, on the ground or up in the air |
| `turn` | Turns by `by` degrees, counterclockwise from above. Ground already walked stays where it was. |

Moves add up, so a figure can walk and wave. `from` and `to` are seconds. Without them a move lasts the whole shot.

- `pose` turns single joints in degrees, as in `{"head": [0, 0, 20], "left_arm.1": [0, -30, 0]}`. `joints` in the last answer says how many each limb has. It can also [put a hand or a foot somewhere](SCULPTING.md#put-its-hands-and-feet-somewhere) and go through a list of poses.
- `life` from 0 to 1 sets the breathing. 0 holds the figure still.
- Loose hair and a long coat on [a person from several pictures](#a-person-from-several-pictures) trail, swing and [feel the wind](SCULPTING.md#hair-and-clothes-that-move) by themselves.
- `lit: true` lights the figure with the scene. By default it keeps the light in the picture.
- `inspect SCENE --at 1` returns joint positions, which a camera can follow.

## Pictures that work well

- The whole figure in view, at least 600 pixels tall
- Arms and legs apart from the body
- A plain backdrop, or a PNG with a transparent one
- People from the front, animals from the side

The engine sees one side. The front and a turned view follow the picture closely. The back is filled with colors from the edge of each limb, so it has no detail of its own. An animal seen from the side gets the same markings on both sides. Anything held across the body moves with the arm you attach it to and can pull at the parts behind it.

## A person from several pictures

```bash
./run.sh agent bring FOLDER
```

Put pictures of one person or character from different sides in a folder and pass the folder. Ashen works out the shape, wears your pictures on it and gives it joints. From each side you photographed or drew, it looks like that picture. The figure is one solid thing in one coat of color, so nothing jumps or changes as a camera goes round it. A person gets a real face in the round, with its nose, cheeks and jaw fitted to all your pictures at once. A set of eight takes about a minute and a half on an M5 Max. Thirty with close pictures of the head take up to five minutes, and about six with views drawn over.

The sheet in `look` shows your pictures, the figure from the same sides under them, the head large under its close pictures, the arms raised as seen from all round, and the figure in motion.

Name each picture by its side, in degrees.

| Name | Side |
| --- | --- |
| `front-0.jpg` | Facing the camera |
| `right-45.jpg`, `right-90.jpg` | Turned towards the right edge of the picture |
| `left-45.jpg`, `left-90.jpg` | Turned towards the left edge |
| `back-right-135.jpg`, `back-left-135.jpg`, `back-180.jpg` | Seen from behind |
| `close-front-0.jpg`, `close-right-45.jpg` | The head and shoulders, for a sharp face |
| `no-arms-right-90.jpg` | A side view with the arms taken away, which shows the hip behind them |
| `above-front-0.jpg`, `top.jpg` | From about 45 degrees above, or from straight above. They show the hair on top and what lies between two buns. |

**Only one or two pictures?** Begin with those. The answer lists the sides that are missing under `pictures`, each with words for an image tool in `draw` and a file name in `save_as`. Give your image tool the words and your own pictures, save what it makes in the same folder and run `next`.

**Already good?** `ready` is true once the figure can move. `better` then lists what would improve it most, in the same form: a picture that does not match the ones beside it, a side nobody has seen, close pictures of the head, a head halfway between two others, or a side view without arms. Add some and run the same line again.

### Clean up hair and clothes

Where many pictures meet, no two agree on every strand and seam. Once the figure has close pictures of the head, `better` begins with views to draw over. Ashen draws the figure from cameras of its own and saves each view. An image tool draws it again with clean hair and clothes, and Ashen puts the result back on the figure from the same camera.

1. Open the picture in `over`. Give it to your image tool as the picture to edit, with the words in `draw` and the pictures they name.
2. Compare the result with `over`. The figure has to stand at the same place in the same size. If it moved, draw it again.
3. Save it in your folder under `save_as` and run `next`.

There are two rounds of three views. The second is drawn over the first, so front, sides and back show the same seams. Each view counts only at the heights it was asked for and never on the face. Leave one out with `null` if you like the figure better without it.

| Need | Do |
| --- | --- |
| At least | 4 sides. 8 is a good start and 40 the most, views drawn over not counted. |
| The best stance | Upright, both arms straight and held out at 45 degrees, palms to the front, feet apart, the same in every picture |
| The best backdrop | Plain and unlike the clothes, with no floor, ring or shadow |
| A side that was read wrong | `--set '{"back.jpg": 180}'` in degrees, minus for the left. `null` leaves a picture out. |
| The right size | `--height 1.75` in metres |
| A picture that does not match the others | Ashen names it in `better`. Have it drawn again with the words given there, or leave it out with `null`. |
| A folder that became a film | `--kind person` |

- An image tool turns people less than it is asked to. Ashen measures the real angle of each picture and shows it on the sheet. Pictures taken or rendered at exactly the named angles are used at those angles.
- The same pictures make the same figure every time on the same Mac. Add close pictures of the head from the front, halfway round and beside for a clear jaw and free ears. Ashen finds the edge of the face in each of them. It ends the cheeks before the ears and the chin before the neck, then draws the light along the jaw where the pictures have it.
- To change one thing, have the tool edit a picture you have instead of drawing a new one. That keeps the angle and the face.
- A badge or pocket on one sleeve belongs in every picture that shows this sleeve, and at the same height.

Use it like any other figure, with the moves in the table above. Everything stays on your Mac. The figure and its pictures are kept in `takes/figures`.

The sheet shows the head large under your close pictures and the arms raised from four sides. Those views show a fault first. A raised arm flows into the shoulder, and the cloth folds where they meet. On a bare shoulder the edge of the shirt stays sharp. A coat or skirt hangs as thin cloth of its own, open where the pictures show it open, with separate legs behind it. A ponytail that hangs free of the neck is a piece of its own and swings with the head. With six or more close pictures of the head, buns stand clear of it as round shapes with a gap between them. Loose curls against the backdrop become fine locks that move with the hair they grow from. Glasses become a pair of their own when close pictures show them, with real eyes behind the lenses. Each close picture has light of its own, so Ashen evens them out into the light most of them agree on. Under the chin, where no picture looks, the skin is plain. Close pictures of the head also keep the hair clean from above. A person with 8 evenly spaced sides comes out round between them. What nobody photographed goes on from what is next to it, such as the ribs under a raised arm. With few pictures, small marks can show on top of the shoulder straps and where long hair hid the back of a shirt. Views drawn over take most of them away. Pigtails and hair that rests on the back stay part of the body. Fingers move as one hand, and the face keeps the expression of the pictures. Arms that hang against the body in every picture come out thick when they lift, so hold them out. Light that changes from picture to picture leaves patches, most of all on smooth white things such as a robot.

## A whole picture as a place

```bash
./run.sh agent bring PICTURE
```

The same command, repeated in the same way. The engine works out where the camera stood, gives everything its distance, paints in what was hidden behind it and past the frame, and flies a camera through. From where the picture was taken it is the picture again.

| Step | What you do |
| --- | --- |
| 1. Check the view | Compare the lines with the picture. Blue is the horizon, at eye height. Green is where the floor ends. The outlines are the things it found. Send what is wrong or missing. |
| 2. Put these right | Lists what cannot be right, each with its own fix. Skipped when nothing is wrong. |
| 3. Alive | Look at the place as it was taken, from the left, from the right and close. `next` films it. |

All points are `[x, y]` in pixels of the picture, read off the ruler. Send only what changes.

| Need | Send |
| --- | --- |
| The horizon or the end of the floor | `{"horizon": 560, "floor": [[0, 640], [1920, 640]]}`. Follow the corners of a room with more points. `far` is the distance to the backdrop in metres. |
| Something it missed | `{"chair": [[610, 600], [750, 600], [780, 720], [750, 850], [600, 850]]}`. Five points or more round it, and the engine finds the edge. |
| A sign, a screen or a window | Its four corners. It stays flat and exactly as drawn. |
| A house, a wall or a car | `{"house": {"foot": [[50, 398], [195, 418], [500, 366]]}}`, a line along its base with a point at each corner |
| How far something is | `{"moon": {"away": 80}}` in metres, for what does not touch the floor |
| A piece that does not belong to it | `{"person_1": {"cut": [[[70, 430], [210, 520], [80, 680]]]}}` |
| Something that glows | `{"lamp": {"halo": 14}}`, the pixels its light reaches |
| Something held | `{"ball": {"on": "person_1"}}` |
| Water | `{"water": [[[0, 270], [800, 275], [800, 450], [0, 450]]]}`. It gets waves. |
| A closer look before pointing | `--near person_1`, or `--near '[378, 325, 130]'` for a spot and its width |

`does` says how a thing lives: `breathe`, `look`, `blink`, `float`, `sway`, `flutter` and `glow`. People breathe and look around by themselves. For `blink` send the two corners of each eye, as in `{"person_1": {"does": ["breathe", "look", "blink"], "eyes": [[[415, 346], [428, 349]], [[446, 341], [468, 334]]]}}`. For `flutter` outline what is loose with `loose`, such as hair or a coat.

`camera` chooses the move: `push`, `pull`, `drift`, `orbit`, `rise`, `into` or `still`, as in `{"camera": {"move": "orbit", "look": "person_1", "seconds": 8}}`. The view is as wide as the picture allows.

In a scene a place is one object, and a [film](FILMS.md) takes its scene as a shot. `only` takes things out of the picture and stands them somewhere else.

```json
"city": {"shape": "place", "place": "citadel", "material": "floor"},
"tower": {"shape": "place", "place": "citadel", "only": "cathedral", "material": "floor", "position": [0, 40, 0]}
```

In Python use `s.place("citadel")` or `s.place("citadel", (0, 40, 0), only="cathedral")`.

A person, a model or anything else you add to a place stands in it. It throws its shadow on the floor and the walls of the picture, the floor gets darker where a foot or a box touches it, and [lamps](STUDIO.md#lamps) light the picture too. Where nothing stands in the way, the picture stays as it was.

```json
"city": {"shape": "place", "place": "citadel", "material": "floor"},
"hero": {"shape": "person", "material": "floor", "position": [0, 9, 0]}
```

The floor of the picture is at height 0. Leave out `direction`, `power`, `ambient` and `softness` in `light` and they come from the picture. The engine reads the shadow beside something that stands on the floor. Without a clear one it takes the brightest lamp or window, and without that a soft light from above. If the new shadows fall another way than the ones in the picture, set `light.direction`, which points toward the light. A scene has a little haze unless it says otherwise, so send `"light": {"fog": 0}` to keep the distance as clear as in the picture.

What works well:

- Large pictures. One 2,000 pixels wide stays sharp when the camera goes close.
- Outlining what stands in front. Anything without an outline is part of the wall or floor behind it, and stretches as the camera passes.
- Moves that stay on the side the picture was taken from. Hidden parts are painted from what is around them, so a wide `orbit` shows more invention than a `push`.
- Things with clear edges. Open frames, bare branches and railings carry pieces of what is behind them.

## Where they are kept

Figures are saved in `takes/figures/NAME` and places in `takes/places/NAME`. Another picture with the same file name gets its own figure or place, such as `fox-2`. Bring in pictures you have the right to use.
