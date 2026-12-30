# Bring a picture to life

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Characters](CHARACTERS.md)

Use the local path to a PNG, JPEG or WebP. Mac and Linux OpenGL can build a place, and a moving figure from one picture. A figure from several pictures needs a Mac. Linux uses no trained model. Nothing is uploaded.

| The picture shows | It becomes | Try |
| --- | --- | --- |
| A whole scene | [A place](#a-whole-picture-as-a-place) the camera flies through, with the people in it alive | `./run.sh agent bring PICTURE --kind place` |
| Many pictures, for one video | [A film](FILMS.md#make-a-video-from-a-folder-of-pictures) with up to 200 pictures | `./run.sh agent film FOLDER` |
| One figure on a plain backdrop | A solid figure that walks, waves and dances, as described below | `./run.sh agent bring PICTURE` |
| The same person from several sides | [One jointed figure](#a-person-from-several-pictures) and moves | `./run.sh agent bring FOLDER --kind person` |

For one picture, Ashen looks at the backdrop. Choose explicitly with `--kind place`, `person`, `animal` or `thing`. For a flat print or screen use [s.picture](STUDIO.md#letters-and-pictures).

For a person who holds up in a close-up from every side, use [several pictures](#a-person-from-several-pictures). With one picture, [shape a sculpture after it](SCULPTING.md#make-it-look-like-a-picture) instead. That takes the face and the [whole figure](SCULPTING.md#the-whole-figure). For a finished 3D model, [bring in its file](MODELS.md).

## One command, repeated

```bash
./run.sh agent bring PICTURE
```

Open `look`, follow `do` and check the corrections in `next`. Once `ready` is true, `next` films the example. For the user’s shot [place the figure](#use-it-in-a-scene) and [check the movie](STUDIO.md#verify-a-take).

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

You only point. The engine measures how wide each limb is, what lies in front and what the hidden sides look like. Points are `[x, y]` in pixels of the working copy, read off the ruler. Its long side is at most 1,400 pixels. Start where the limb joins the body and end at its tip.

```bash
./run.sh agent bring fox --set '{"left_arm": [[420, 500], [480, 560], [486, 630], [478, 655]]}'
```

Send only the parts that change. Keep `body`. `null` removes another part, and a new name adds one, such as `tail`, `hat` or `bag`.

| Need | Send |
| --- | --- |
| Something worn or held | `{"hat": [[360, 180], [360, 120]]}`. It moves with the part under its first point. Add `"on": "right_arm"` to choose. |
| A tail or cloak behind the body | `{"tail": {"behind": true, "points": [[300, 420], [380, 500]]}}` |
| A flat thing such as an ear, a sign or a coat | `{"sign": {"flat": 0.2, "points": [[420, 180], [420, 260]]}}` |
| A limb that comes out too thin or wide | A third number on its points, `[x, y, half_width]`. A fourth brings the point nearer in pixels. |
| A hidden leg | `{"far_front_leg":{"like":"front_leg","shift":[14,-6],"near":-30}}` copies an earlier `front_leg`, shifts it in pixels and sets it farther back. |
| A plain back | Give the part `"back":"#654321"`. |
| Backdrop that was taken for the figure | `{"background": [[545, 530]]}` |

Use `--kind person`, `animal` or `thing` when the first guess is wrong. Changing kind starts the joints over. `--height` sets the size in metres, by default 1.7, 0.7 or 0.5 respectively. `right_arm` is the arm on the left side of the picture when the figure faces you.

## Use it in a scene

The last answer gives a line for each kind of shot in `use`. In JSON a figure is one object.

```json
"fox": {"shape": "figure", "figure": "fox", "material": "floor", "position": [-1, 0, 0], "rotation": [0, 0, 60],
        "do": [{"move": "walk", "from": 0, "to": 2.6},
               {"move": "turn", "from": 2.4, "to": 3.1, "by": -60},
               {"move": "wave", "from": 3.1, "to": 5}]}
```

In Python use `s.bring("fox", (-1, 0, 0), do="wave")`.

`can` lists the moves a figure has. They depend on its limbs. Give `do` up to 12 moves with `from` and `to` in seconds. Overlapping moves add up.

| Move | What it does |
| --- | --- |
| `idle` | Stands and breathes |
| `look`, `nod` | Turns or nods the head |
| `blink`, `wink`, `glance` | Shuts both eyes or one from `from` to `to`, or turns the eyes `by` degrees, to its left above nought. For figures with [eyes that move](#eyes-that-move). |
| `wave`, `small_wave`, `cheer`, `point`, `beckon` | Waves high or by the shoulder, throws all arms up, points one straight ahead or calls somebody over |
| `clap`, `shrug`, `talk` | Claps, shrugs, or speaks with its hands |
| `sit`, `rise` | Sits down on a seat behind it, or gets up from one |
| `bow` | Bends forward and comes up again |
| `walk`, `run` | Steps forward and covers ground. Feet stay where they land. An animal seen from the side goes on all fours. |
| `hop` | Jumps on the spot |
| `dance` | Picks a dance for this figure. Name one with `groove`, `two_step`, `salsa`, `charleston`, `bounce` or `sway`. [`bpm` keeps it in time with music](#in-time-with-music). |
| `skate` | Glides on two legs, pushing off with one foot after the other, at `speed` from 0 to 12 metres a second. It leans into a `turn`. `speed` 0 stays on the spot, for a floor that moves by itself. `arms: "against"` swings each arm against the leg on its side, as in a walk. |
| `flap`, `fly` | Beats its wings, on the ground or up in the air |
| `turn` | Turns by `by` degrees, from −1080 to 1080. Positive turns go counterclockwise from above. Without `by`, it turns 360° by `to`, or 90° a second if both are absent. |

Moves add up, so a figure can walk and wave. In JSON `from` and `to` run from 0 to 60 seconds. Put `to` after `from`. Without either a move runs throughout the shot.

### In time with music

Each dance has a pace of its own, from 96 beats a minute for `sway` to 178 for `charleston`. For music give any dance, `nod`, `hop`, `cheer`, `clap` or `skate` a `bpm`, from 20 to 300 beats a minute, and `beat`, a second at which one of the beats falls. Without `beat` that is `from`, or 0 if you omit both.

```json
"do": [{"move": "dance", "bpm": 128, "beat": 0.42, "from": 0, "to": 8}, {"move": "sway", "bpm": 128, "beat": 0.42, "from": 7.6}]
```

In a dance with steps a foot lands on the beat and the body sinks into it just after. `bounce` and `sway` are lowest on the beat. Nods and claps fall on every beat, the landing of a hop and the top of a cheer on every other one. Two pushes on skates take four beats. Gestures fade in and out over up to 0.35 seconds, so let one begin a little before the other ends. A list of poses counts from the start of the shot: beat number n falls on `beat + n*60/bpm`.

- `pose` turns single joints in degrees, as in `{"head": [0, 0, 20], "left_arm.1": [0, -30, 0]}`. `joints` in the last answer says how many each limb has. It can also [put a hand or a foot somewhere](SCULPTING.md#put-its-hands-and-feet-somewhere) and go through up to 40 poses.
- `life` from 0 to 1 sets the breathing and idle motion. At 0 the figure still follows `do` and `pose`.
- Loose hair and a long coat on [a person from several pictures](#a-person-from-several-pictures) trail, swing and [feel the wind](SCULPTING.md#hair-and-clothes-that-move) by themselves.
- `"lit":true` puts the figure in the light of the scene: sun, sky, lamps, colour and shadow fall on it as on everything else there. By default it keeps the light of its pictures. What shines by itself, such as a gem or a hologram, goes on shining.
- `inspect SCENE --at 1` returns joint positions, which a camera can follow.

## Pictures that work well

- The whole figure in view, at least 600 pixels tall
- Arms and legs apart from the body
- A plain backdrop, or a PNG with a transparent one
- People from the front, animals from the side

The engine sees one side. The front and a turned view follow the picture closely. The back is filled with colors from the edge of each limb, so it has no detail of its own. An animal seen from the side gets the same markings on both sides. Anything held across the body moves with the arm you attach it to and can pull at the parts behind it.

## A person from several pictures

On Mac put views of one person in a folder without `film.json`. Name them by side. A folder without side names can start a film. Ask for a figure explicitly.

```bash
./run.sh agent bring FOLDER --kind person
```

Use 4 to 40 pictures, excluding redraws. Give each a different name before the extension. Start with eight. Keep feet apart, arms out at 45 degrees and palms forward on a plain backdrop. Match the pose and clothing in every view. Add close views of the head from the front, halfway round and beside.

| Change | Add to the command |
| --- | --- |
| Height in metres | `--height 1.75` |
| Correct a side in degrees | `--set '{"back.jpg":180}'`. Use negative angles for the left. |
| Leave out a view | `--set '{"back.jpg":null}'`. Give its angle to restore it. |

Check the angles on `look`. Compare the head, raised arms and moving figure with the originals.

Name each picture by its side, in degrees.

| Name | Side |
| --- | --- |
| `front-0.jpg` | Facing the camera |
| `right-45.jpg`, `right-90.jpg` | Turned towards the right edge of the picture |
| `left-45.jpg`, `left-90.jpg` | Turned towards the left edge |
| `back-right-135.jpg`, `back-left-135.jpg`, `back-180.jpg` | Seen from behind |
| `close-front-0.jpg`, `close-right-45.jpg` | The head and shoulders, for a sharp face |
| `no-arms-right-90.jpg` | A side view with the arms taken away, which shows the hip behind them |
| `look-joy.jpg`, `look-closed.jpg`, `look-say-A.jpg` | The same close front view with that look on the face. See [looks of its own](#looks-of-its-own). |
| `above-front-0.jpg`, `top.jpg` | From about 45 degrees above, or from straight above. They show the hair on top and what lies between two buns. |

**Only one to three pictures?** Give each a side first. The answer lists the sides that are missing under `pictures`, each with words for an image tool in `draw` and a file name in `save_as`. Give your image tool the words and your own pictures, save what it makes in the same folder and run `next`.

**Already good?** `ready` is true once the figure can move. `better` then lists what would improve it most, in the same form: a picture that does not match the ones beside it, a side nobody has seen, close pictures of the head, a head halfway between two others, or a side view without arms. Add some and run the same line again.

### Eyes that move

Where a picture from the front shows two open eyes, a figure from several pictures gets eyeballs behind its lids. They wear the paint of that picture. It then blinks and glances by itself while `life` is above 0. A sharp close view of the face from the front gives the best eyes.

```python
s.bring("NAME", do=[{"move": "glance", "from": 1, "to": 2, "by": 20}, {"move": "wink", "from": 3, "to": 3.5}])
```

For full control give `pose` the limbs `left_eye`, `right_eye`, `left_lid` and `right_lid`. A lid turns about its first axis. A figure made earlier gets its eyes the next time you run `bring` with its name.

### A face that speaks and feels

The same picture gives the figure a mouth that opens, with lips, teeth and a tongue behind them, and the muscles of a real face laid on its own. Send `face` the words a [person](PERFORMANCE.md#mark-the-sounds) takes.

```python
s.bring("NAME", face={"feel": [[0, "rest"], [1, "joy"], [3, {"like": "surprise", "jawOpen": 0.4}]]})
s.bring("NAME", face={"speech": [{"at": 0.2, "sound": "E"}, {"at": 0.4, "sound": "O"}], "smile": 0.3})
```

In a JSON scene it is `"face": {"feel": "tired but amused"}` on the figure. `smile`, `smirk`, `mouth`, `brow`, `brow_left`, `brow_right`, `gaze` and `blink` can have tracks, such as `objects.hero.face.smile`. `./run.sh agent describe feel` lists feelings and muscles. A smile the pictures already show counts as its rest. A figure made earlier gets its mouth the next time you run `bring` with its name.

### Looks of its own

The muscles give any face a fair joy. A picture gives it its own. Put close front views of the same head in the folder, each with one look, and run `bring` again. Only the face is made anew.

| Name | What it teaches |
| --- | --- |
| `look-closed.jpg` | Both eyes shut, lids and lashes. Every blink uses it. |
| `look-joy.jpg`, `look-surprise.jpg`, `look-anger.jpg`, `look-sad.jpg` | The feeling with that word |
| `look-say-A.jpg`, `look-say-E.jpg`, `look-say-O.jpg`, `look-say-M.jpg` | The mouth in that sound, caught in the middle of quiet talk. A posed, wide open mouth makes every word look shouted. All `speech` is mixed from them, and the teeth take their width, height and colour from the pictures that show them. The look that shows the most of each upper tooth, mostly `look-joy.jpg`, gives them their face, so let it show the whole row. |
| `look-ANYTHING.jpg` | A look under any word you like, such as `look-wink.jpg` |

Head, light, hair and glasses stay as they are in the front view. Only the look changes. Without such pictures `better` lists those that help most, with words for an image tool in `draw`. The answer shows `looks_seen`, each picture above the figure doing the same. Then use the words like any other.

```python
s.bring("NAME", face={"feel": [[0, "rest"], [1, "joy"], [3, "wink"]]})
```

A picture from the front shows no depth. How far a jaw drops back comes from the muscles, so check wide open mouths from the side.

### Glasses

Glasses in the pictures become a thing of their own. Their arms run straight from the hinge, press the hair down, go in behind the ears and lie on the head there. Loose locks hang over them.

Hair is as flat as it is painted until you ask for a shape of its own with `--set '{"hair": true}'`. Where the close views show fine strands, locks and single hairs then grow along them in the colors of the picture, so a fringe hangs free of the forehead. Sleek hair stays close to the head. Look at the result from all sides, and take it off again with `false`. Grown hair stays as it is when Ashen is updated. To have it grown by a newer Ashen, take it off and ask again.

### See where it differs from your pictures

Use the fitted camera for each picture to compare the outlines.

| Field | What it tells |
| --- | --- |
| `overlay` | One sheet with the picture, the figure and both outlines for the places that differ most |
| `found` | Those places by name, the worst first: how many centimetres off, too light, smeared, or a tear that is in no picture. `closer` is the line that shows it large. |
| `fit` | The whole figure in numbers: `line` is how far the outlines lie apart in centimetres, `light` how far the brightness is off, `sharp` how much of the detail is there, `torn` how much of it shows edges your pictures do not have, `face` how far eyes, nose, mouth and jaw are off in centimetres |
| `before`, `worse` | The figure as it was before your last change. `worse` appears when the change made it worse, with the way back. |

Look at any place yourself with `./run.sh agent bring FOLDER --near 'front-0 jaw'`. It shows the picture, the figure from the same place, half of each, and both outlines. Below them you see:

| Tile | What it answers |
| --- | --- |
| Its shape, no paint | Is it the shape or the picture on it? What is wrong here is shape. What is wrong only above is paint. |
| The figure before, its shape before | What your last change did, from the very same camera |
| Which picture painted it | Which of your pictures to draw again or leave out. `painted` holds the same as numbers. |

Use `./run.sh agent bring FOLDER --near everything` to compare parts, least alike first: the picture, the figure and its bare shape. Paint can hide a lumpy arm that shows once the figure moves, so check the shapes too. Follow `parts[].closer` for up to 12 details. After `--near`, `next` returns to the main sheet. Run `next` there to film the figure.

### Look right from every side

Pictures of one character never agree to the last centimetre. An arm is a little longer in one, a jaw a little wider in the next. One solid can only lie between them. Ashen keeps the shift that is left for each picture, and the figure leans into the shift of the side the camera sees. Half way between two pictures it takes half of each. It does so for every part of the body by itself, so a turned head follows the pictures of a turned head. Arms are left out, for they hang a little otherwise in every picture. Nothing has to be set.

What a figure wears was often taken from another side, and there it shows less of its folds and seams. Ashen measures how much of the detail is lost and raises it by that.

Before a neck no outline shows where a head ends. Ashen takes that from the line of the jaw in the close views, where light goes over into shade, so no second chin hangs below the first. Pictures that draw it plainly decide, and it takes close views from at least two sides. Behind, a neck goes from a collar up into the hair in one sweep.

A figure that glows in its pictures glows along its outline from every side, and along the edges inside it, such as a jaw before a dark neck. Ashen draws the figure from the camera of every picture, holds it against the picture and corrects the light and color of every spot until the two agree. A pale boot can shine more along its edge than the dark cloth above it.

Light falls differently on a figure from every side. A throat lies in the shadow of the jaw from beside and is lit from the front. Ashen reads that from your pictures and the figure takes on the light of the side it is seen from. Six level pictures or more are enough for it.

### Clean up hair and clothes

Where many pictures meet, no two agree on every strand and seam. Once the figure has close pictures of the head and the views agree, look in `better` for views to draw over. Ashen draws the figure from cameras of its own and saves each view. An image tool draws it again with clean hair and clothes, and Ashen puts the result back on the figure from the same camera.

1. Open the picture in `over`. Give it to your image tool as the picture to edit, with the words in `draw` and the pictures they name.
2. Compare the result with `over`. The figure has to stand at the same place in the same size. If it moved, draw it again.
3. Save it in your folder under `save_as` and run `next`.

First come two rounds of three views. The second is drawn over the first, so front, sides and back show the same seams. Each view counts only at the heights it was asked for and never on the face.

The last round shows the figure with its arms up, once from ahead and once from behind for each arm. No other picture shows a shoulder and an armpit like that, so without this round they are a soft blur. With it a jacket gets its seams and folds there, and a bare armpit is clean skin beside a whole edge of the shirt. The figure wears these four only as an arm goes up. Their contribution fades as the arm lowers.

Leave one out with `null` if you like the figure better without it.

A view is drawn over the figure your whole pictures made. Take one of those away and the views drawn with it do not count until it is back. `better` says so and tells you how to have them drawn again.

### Give what they carry a shape of its own

If a pouch looks flat or swells the hip, mark its face in two or more pictures. The returned command is called `carries`. Use `worn` inside `--set`. Measure on the saved copies in `takes/figures/NAME/around`. Ashen converts them to JPEG and limits the long side to 2048 pixels. Use their names from `sides`.

```bash
./run.sh agent bring FOLDER --set '{"worn": [{"name": "pouch", "deep": 3, "seen": {"right-90.jpg": [[420, 574], [472, 579], [464, 644], [417, 639]], "right-45.jpg": [[327, 575], [362, 578], [349, 640], [318, 636]]}}]}'
```

| Field | What it is |
| --- | --- |
| `seen` | The corners of its face in each picture, in pixels of the picture kept in `takes/figures/NAME/around`, clockwise from the top left as you look at it. Four corners make a box. More make any flat outline, with the same corners in the same order in every picture. |
| `deep` | How thick it is in centimetres, 2.5 if you leave it out |
| `round` | Rounding at the edges in centimetres, 0.5 by default |
| `faces` | The side it looks to in degrees from −180 to 180, 0 to the front, 90 to their right and -90 to their left. Give it when the pictures disagree and it stands off the body. |
| `on` | The name of a thing before it that it sits on, such as a flap on a pouch or a pouch on a holster |

Mark it in every picture that shows its face, from the front half and from beside at least. The same name again changes a row, and `{"name": "pouch", "seen": null}` takes it away. It moves with the part of the body it hangs on.

### Check the figure in motion

Check the shoulders with arms raised. Ashen straightens the arms before painting them. Arms tight against the body in every view can look thick when lifted.

- Check the coat or skirt from both sides as the figure turns. The cloth hangs from the belt and moves with the legs and wind. The pictures determine openings and transparency. [Exported clips](MODELS.md#open-it-somewhere-else) keep the cloth motion with solid fabric.
- Check the collar, ears and glasses in the close views. For a folded shirt collar inside a jacket use at least three close views from the front half. For separate buns use at least six close views. A free ponytail can swing. Pigtails and hair resting on the back stay on the body.
- Check seams at the chin, shoulder and back. Missing areas take nearby colour. Uneven lighting can leave patches. Fingers move together and the face keeps its expression.

## A whole picture as a place

```bash
./run.sh agent bring PICTURE --kind place
```

Use a file path or try `./run.sh agent bring citadel --kind place`. Open `look`, read `do` and repeat with `next`. To correct the reading use `--set` with a row below. For scale use `--set '{"eye":1.6}'` for a camera 1.6 metres above the floor.

On Linux OpenGL the first build needs `g++` or `clang++` with C++17. The Mac can detect people, faces and outlines. On Linux mark foreground objects and eyes by hand. Use the sheet's pixel ruler.

| Step | What you do |
| --- | --- |
| 1. Check the view | Compare the lines with the picture. Blue is the horizon, at eye height. Green is where the floor ends. The outlines are the things it found. Send what is wrong or missing. |
| 2. Put these right | Lists what cannot be right, each with its own fix. Skipped when nothing is wrong. |
| 3. Alive | Look at the place as it was taken, from the left, from the right and close. `next` films it. |

Read `[x, y]` off the ruler. A place keeps up to 3,000 pixels on the long side. Give a new thing an `outline` first. Send only what changes. `null` removes a thing.

| Need | Send |
| --- | --- |
| The horizon or the end of the floor | `{"horizon": 560, "floor": [[0, 640], [1920, 640]]}`. Follow the corners of a room with more points. Mark `ceiling` the same way. `far` limits depth in metres, 60 by default. For a flat background without a floor give `backdrop` in metres. |
| Something it missed | `{"chair": [[610, 600], [750, 600], [780, 720], [750, 850], [600, 850]]}`. Five points or more round it, and the engine finds the edge. |
| A sign, a screen or a window | Its four corners. It stays flat and exactly as drawn. Set `exact` to true for other flat outlines. |
| A house, a wall or a car | `{"house": {"foot": [[50, 398], [195, 418], [500, 366]]}}`, a line along its base with a point at each corner |
| How far something is | `{"moon": {"away": 8}}` in metres, for what does not touch the floor. It stays in front of the wall and short of `far`. |
| A piece to remove or restore | `{"person_1": {"cut": [[[70, 430], [210, 520], [80, 680]]]}}`. Use `add` to put a piece back. |
| Something that glows | `{"lamp": {"halo": 14}}`, the pixels its light reaches |
| Something held | `{"ball": {"on": "person_1", "ahead": 0.06}}` places it 6 cm nearer the camera. |
| Water | `{"water": [[[0, 270], [800, 275], [800, 450], [0, 450]]]}`. It gets waves. |
| A closer look before pointing | `--near person_1`, or `--near '[378, 325, 130]'` for a spot and its width |

`does` says how a thing lives: `breathe`, `look`, `blink`, `float`, `sway`, `flutter` and `glow`. Use `none` to stop it. For `look` on a person you marked, give `"head":[x,y,radius]` in pixels. For `blink` send the two corners of each eye, as in `{"person_1": {"does": ["breathe", "look", "blink"], "eyes": [[[415, 346], [428, 349]], [[446, 341], [468, 334]]]}}`. For `flutter` outline what is loose with `loose`, such as hair or a coat.

On Mac try `{"flow":{"strength":1,"speed":1,"long":1,"from":[400,270]}}` for light running along bright streaks. `from` is the source in pixels. Give `strength` and `speed` from 0 to 8 and `long` above 0 up to 8. `only` and `without` take lists of outlines. Use `{"flow":false}` to turn it off.

Set `camera` to `push`, `pull`, `drift`, `orbit`, `rise`, `into` or `still`. Try `{"camera": {"move": "orbit", "look": "person_1", "seconds": 8}}`. Set `strength` from 0 to 5 and `close` from 0 to 1. Pick `wide`, `portrait` or `square` for `aspect`.

In a scene a place is one object, and a [film](FILMS.md) takes its scene as a shot. `only` takes one name or a list of up to 24. The first stands at `position`. The others keep their places around it. Include `room` to keep the background and the original origin. `without` lists up to 24 to leave out. Give `blinks` up to 200 times in seconds or leave it out for natural blinks.

```json
"city": {"shape": "place", "place": "citadel", "material": "floor"},
"tower": {"shape": "place", "place": "citadel", "only": "cathedral", "material": "floor", "position": [0, 40, 0]}
```

In Python use `s.place("citadel")` or `s.place("citadel", (0, 40, 0), only="cathedral")`.

On Mac added objects can cast shadows on the floor and walls. [Lamps](STUDIO.md#lamps) light the picture too. Linux keeps the picture’s own light.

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
