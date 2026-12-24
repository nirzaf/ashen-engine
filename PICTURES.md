# Bring a picture to life

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Characters](CHARACTERS.md)

Give Ashen a drawing or photo. Everything runs on the Mac. Nothing is uploaded and no other model is used.

| The picture shows | It becomes | Try |
| --- | --- | --- |
| A whole scene | [A place](#a-whole-picture-as-a-place) the camera flies through, with the people in it alive | `./run.sh agent bring citadel` |
| One figure on a plain backdrop | A solid figure that walks, waves and dances, as described below | `./run.sh agent bring fox` |

The engine chooses by looking at the backdrop. Add `--kind place` or `--kind person` to choose yourself.

For a person who holds up in a close-up from every side, [shape a sculpture after the picture](SCULPTING.md#make-it-look-like-a-picture) instead. That takes the face and the [whole figure](SCULPTING.md#the-whole-figure). For a finished 3D model, [bring in its file](MODELS.md).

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
| A tail or cloak behind the body | `{"tail": {"behind": true, "points": [...]}}` |
| A flat thing such as an ear, a sign or a coat | `{"sign": {"flat": 0.2, "points": [...]}}` |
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
| `flap` | Beats its wings |
| `turn` | Turns by `by` degrees, counterclockwise from above. Ground already walked stays where it was. |

Moves add up, so a figure can walk and wave. `from` and `to` are seconds. Without them a move lasts the whole shot.

- `pose` turns single joints in degrees, as in `{"head": [0, 0, 20], "left_arm.1": [0, -30, 0]}`. `joints` in the last answer says how many each limb has. It can also [put a hand or a foot somewhere](SCULPTING.md#put-its-hands-and-feet-somewhere) and go through a list of poses.
- `life` from 0 to 1 sets the breathing. 0 holds the figure still.
- `lit: true` lights the figure with the scene. By default it keeps the light in the picture.
- `inspect SCENE --at 1` returns joint positions, which a camera can follow.

## Pictures that work well

- The whole figure in view, at least 600 pixels tall
- Arms and legs apart from the body
- A plain backdrop, or a PNG with a transparent one
- People from the front, animals from the side

The engine sees one side. The front and a turned view follow the picture closely. The back is filled with colors from the edge of each limb, so it has no detail of its own. An animal seen from the side gets the same markings on both sides. Anything held across the body moves with the arm you attach it to and can pull at the parts behind it.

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

What works well:

- Large pictures. One 2,000 pixels wide stays sharp when the camera goes close.
- Outlining what stands in front. Anything without an outline is part of the wall or floor behind it, and stretches as the camera passes.
- Moves that stay on the side the picture was taken from. Hidden parts are painted from what is around them, so a wide `orbit` shows more invention than a `push`.
- Things with clear edges. Open frames, bare branches and railings carry pieces of what is behind them.

## Where they are kept

Figures are saved in `takes/figures/NAME` and places in `takes/places/NAME`. Another picture with the same file name gets its own figure, such as `fox-2`. Bring in pictures you have the right to use.
