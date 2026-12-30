# Direct a character

Start with `s.person(name="hero")` or put `"hero":{"shape":"person"}` in `objects`. In JSON put the controls inside `objects.hero.person`. A crowd takes `who` on the object itself.

| For this shot | Use |
| --- | --- |
| A character acting with named props | [Deeds](#deeds) or [timed grasps](#pick-up-a-prop) for a prop the agent animates |
| A walk with exact distances | [Route](#direct-a-route) and [foot contacts](MOVEMENT.md#what-to-inspect) |
| A talking close-up | [Frame the head](#frame-a-portrait), then time [mouth and voice](PERFORMANCE.md) |
| A particular person | [Body](#measured-bodies), [face](#faces-and-feelings) and [clothes](#dressing-a-walker) |
| A street full of people | [Crowd](#crowds) or [town walkers](STUDIO.md#walkers-and-traffic) |
| An animal | [Other joints](#other-joints) |

[Walking scene](examples/person.json) · [Walk to a bench](examples/arrival.json) · [Point and open a hand](examples/gesture.request.json) · [Close-up](examples/afterglow.py) · [Tracking shot](examples/crossing.py) · [Export settings](STUDIO.md#output)

## Deeds

Give `do` one phrase or a list in order. In JSON use `objects.hero.person.do`. Try `s.person(do="walk 2.5 m")` or `s.person(do=["walk 3 m","turn right","wave","sit"])`. A walk forward covers the person's height by default. Left and right turns are 90° from the person's point of view. Try `"run 6 m"`, `"turn left 45 degrees"` or `"wait 2 s"`.

People also `wave`, `small wave`, `cheer`, `point`, `beckon`, `clap`, `shrug`, `talk`, `look`, `nod`, `bow` and `hop`. For a dance say `groove`, `two step`, `salsa`, `charleston`, `bounce` or `sway`, or `dance` to let the person choose. Give it time with `"salsa for 8 s"`. Each dance has its own pace. For music write `{"like":"salsa","bpm":180,"beat":0.4,"seconds":8}`, with `beat` a second of the shot at which one of the beats falls.

Name props first, as in [Interval](examples/interval.py). After reviewing that script run `./run.sh shot examples/interval.py board`. The first line below needs its stool and cup. The second needs a cup within reach.

```python
s.person(do=["walk to the stool","sit","drink from the cup","stand up","wave"])
s.person(who=dict(age=60), wear="raincoat", do=[{"like":"drink","thing":"cup","hand":"right","by":3.5}])
s.person(verbs={"vow":{"reach_r":[.24,-.41,-.08],"fingers_r":[.9,0,.43],"lean":7}}, do=["slowly vow"])
```

Verb names supply editable settings. Run `./run.sh agent describe verb` for the rows or `describe verb drink` for one to paste. A misspelt verb in plain words uses the closest spelling and returns `read_as`. Try “in a hurry”, “tired” or “angry”. `by` is a finish time in the shot. `seconds` sets the base length. Size, effort, `tempo` and the deed’s `speed` change it unless you give `by`. For a sequence inside a deed give `beats` with increasing `at` in seconds from its start and [body goals](#measured-bodies). Use `touch=1` to reach the grip, `grasp=1` to curl, `carry=1` to lift, `sip=1` to bring the rim to the mouth, `tilt` or `swing` in degrees. End with the original position to set it back. Give `flight` in metres above the higher end of a jump and `land` in world XYZ. A throw takes `release` in seconds and `velocity` in local metres per second and stops at floor height.

The mesh gives a flat seat, rim and grip. Override with `sites` on the object or in `s.add`. Give local XYZ points for `seat`, `opening`, `hold`, `hold_l`, `hold_r`, `hinge` or a point of your own named by `site`. Give `radius` for the grip, `rim` for the opening, `kg` to suggest two hands and `rungs` for a ladder from low to high. For “dance in hold” give both people the same `meet` point in world metres. For a shared lift use “move” then “help” with a pair of named `handles` each.

Give `who` (or `physique`) a [body](#measured-bodies). Its measurements take the place of the separate build settings. Give `wear` a [pattern](#dressing-a-walker) or a list, inside first. The default is a work jacket, jeans and shoes. Give a deed or beat `feel="joy"`. A deed’s `feel` takes precedence. Give the deed [speech](#direct-a-performance) in seconds from its start. Try `s.person(gravity=1.62, do=["jump"])`. Age, weight, `tired`, `limp` and `impaired` change the timing or the effort of keeping balance. Give the last three as shares from 0 to 1 on the deed.

For a heavy pot give `sites=dict(kg=18)` on the prop and `do=["take the pot",dict(route=[dict(walk=.65)])]` on the person. Watch the pause as the hands take the weight and the shorter steps that follow.

A contact takes world XYZ or a point on a moving prop. Use `hand_l`, `hand_r`, `foot_l`, `foot_r`, `seat`, `gaze` or `to`. For example try `dict(at=.7, contacts=dict(hand_l="rail.edge"))` in the beats. Use `handle`, `rim` (the same point as `edge`), `seat` or your own point. This takes the wrist there. To close fingers round a bar give the deed `thing="bar", hand="both"` and its beats `touch=1, grasp=1`. Keep props within reach and leave the route clear. Inspect `framing.hero.deed`, `joints` and `grasps`. A held wrist can still miss the surface with a finger. `pads_mm` gives the nearest signed distance from each fingertip to the prop triangles, thumb first. Negative means inside. For a filmed hold, `grasp_summary` keeps the largest gap and deepest crossing in `gap_mm` and `depth_mm` when the pads were measured.

### Other joints

Try [a hound](examples/hound.py), a [six-legged walker](examples/paces.py) or [two animals that do not exist](examples/creatures.py). Start from `dog`, `cat`, `horse`, `heron`, `lizard`, `beetle` and `whale`. Run `./run.sh agent describe rig dog` for the whole row. Name a segment under `segments` to change just that part.

```python
s.person(rig="dog", do=["trot"])
s.person(rig={"like":"dog","color":"#643522","segments":{"tail":{"swing":[8,0,42]}}})
s.person(rig=dict(color="#426961", segments=dict(
    spine=[[0,-.3,.5,.04],[0,0,.5,.15],[0,.36,.5,.02]],
    sail=[[0,.12,.55,.07],[0,.14,.79,.003]])), do=["swim"])
```

In a JSON scene write `{"shape":"person","person":{"rig":"dog","do":["trot"]}}`.

Give each path `[x,y,z,radius]` in metres. A fifth value sets depth. Or give a row with `path`, `color`, `made` for the hide or `coat`. Set `belly` on the whole body. Overlapping muscles share a skin with `join=True`. Give eyes a path pointing out and `eye="#895326"`, with `lid=False` for an insect. `swell=[.2]` thickens the middle of each bone in turn. `coat=False` leaves skin bare. Legs that touch at rest grow into one skin, so keep them apart. Try `level=1` on the head, `swing=[12,0,33], lag=.23` on the tail and `flap=1` on folded wings.

#### Coat

A coat is `"fur"`, `"feathers"`, `"scales"` or a row, on the body or on one part. It lies back from the nose and down from where a leg or tail is rooted, short on the face and legs and longer underneath. Near the lens it grows strands or overlapping pieces and farther off the same coat is shaded on the skin. Sizes are in cm.

```python
s.person(rig={"like":"dog","coat":{"length":6,"curl":.6,"tip":"#e8d0a0"}})
s.person(rig={"like":"cat","color":"#2a2a2e","marks":[{"color":"#eeeae0","below":.09,"soft":.3}]})
```

`width` sets a strand, `vane` a feather or a scale, `tuft` how locks gather, `fringe` how much longer it is underneath, `lie` one direction and `count` how many grow. `marks` paint in turn. Each is a `color` and where it goes: `on` the parts named, `near` `[x,y,z,radius]` in metres, skin that `face`s a way, `below` a height in metres, `spots` or `stripes` so many cm. `share` says how much of that is covered and `soft` blurs the edge.

#### Head

The parts of a head cut into its skull. A part with `eye` gets a socket, a brow and lids. `nostril=1` bores a nose, `mouth=True` draws the line of the lips along a path, `cup=.6` makes a thin ear that opens toward `open` and `square=.5` flattens the sides of a muzzle. `form` raises or hollows the skin along a line or at a spot, on both sides: `{"path":[[0.14,-1.39,1.77],[0.12,-1.49,1.67]],"radius":0.03,"rise":0.01}`.

#### Under the skin

What makes a leg more than a tube is said once for every creature. Ask for it by name on the part that carries it, at a joint counted from 0 at the root: `under={"elbow":1,"knee":2,"cord":2,"fetlock":3,"muscle":1}` on a foreleg, `stifle` and `hock` behind, `chest` on the trunk. `{"at":2,"size":1.3,"turn":30}` makes one bigger or turns it round the bone. Run `describe under` for the names and copy a row into `form` to change it: `on` names the part, the path is `[along,out,front]` and sizes are widths of the bone there. `flat` makes a plate, `hair` lengthens the coat into a tuft and `both` draws the far side too.

`foot="hoof"` stands the leg in a horn cone with a fringed band above it. `foot={"like":"hoof","toes":2}` splits it for a deer or a cow and `wall={"slope":50,"heel":72}` sets its angles. `horn=True` on an antler, claw or beak grows it in layers, dull at the root and worn pale at the tip. [A deer and a camel](examples/herd.py) are written from nothing in these words.

#### Legs and pace

Give a leg a root, bend, optional high heel and pad. Set `foot="hoof"` or `foot=dict(toes=5,width=2)`. Run `describe pad` and `describe gait`. Give `travel` in metres along the heading and `by` for the finish time in seconds. Speed, gravity and leg length help choose the gait. The gait, leg length and `kg` set the stride. Override with `gait={"like":"trot","bounce":.08}` or set `phase` on one leg in cycles. A beat with `contacts={"tail":[0,.3,.5]}` takes the tip there in world metres. Flight and swimming need the body placed clear of the ground. Animal paths go straight and do not handle props.

## Measured bodies

Try `s.measured("wave")` or put `{"shape":"measured","goal":"wave"}` in objects. [A salute](examples/salute.json) goes from hands on hips to a wave. Run `./run.sh agent describe goal` for the rows or `describe goal.folded` to copy one. Change a field or write your own.

```python
s.measured({"like":"sit","seat":[0,.37,.45]}, physique={"like":"athlete","age":65})
s.measured([{"at":0},{"at":1,"hand_l":[.34,-.35,1.34],"gaze":[.4,-.8,1.4]}], pos=(1,0,0))
```

Use local metres before placing the person. Give `hand_l` the left wrist, `foot_r` the floor under the right ankle, `seat` the top of the chair and `to` the whole person's place on the ground. Write each pose in full at its second. For a path give `to` at each key, or use `route=[{"walk":1},{"stairs":4}]`. Draw the steps and chair separately. In Python `ground(x,y)` can give the height under each foot.

`reach_l` goes from the shoulder in arm lengths. `knee_l`, `elbow_l`, `fingers_l` and `edge_l` point the knee, the elbow, the hand and the index side of the hand. Give `hold_l` a ball as `{"center":[0.23,-0.49,1.23],"radius":0.044}`, add box half sizes with `half`, or pass a Python function taking rows of XYZ and returning signed distances, negative inside. Place the wrist beside the prop. The fingers stop as the pads meet it. `grip_l=[.8,0,1,1,1]` leaves the index straight. Check both sides for gaps and clipping.

For the mesh itself use `from studio.body import body`, then `b = body("athlete", head=True)` and `b.pose(t, do="dance").draw(s)`. See [four walkers](examples/body.py) and `describe body` for fields and bones. Try `legs=[[0,.24]]` in the physique for another leg with its foot 24 cm behind.

The smooth suit covers the trunk and limbs. `head=True` adds a fitting head. Leave it off to get the neck edge at `b.points[b.ring]`. Pass the next ring of points round the neck to `b.join(ring)`. The result gives points, triangles and normals in metres. The rest body and each pose also give `joints`, `weights` in joint order, `uv` and `distance(points)` to the nearest tangent plane for close cloth.

Use centimetres for `person.who.height` and `person.physique.height`. The separate `person.height` and a crowd walker’s `who.height` are in metres.

Set height, waist at the second spine joint, shoulder between joints, inseam and shoe from heel to toe in cm. Weight in kg fits the whole rest volume at one kg per litre before removing limbs. A bent pose changes standing height. Try `hump=8`, `shift={"hand_l":[0,0,-3]}` in cm or `missing=["calf_r"]`. Give `pose` turns like `turn={"upperarm_l":[0,-136,0]}` in degrees. A grip is five curls from thumb to little finger. It leaves the prop to you.

Give `pixels` the tallest projection in the shot, about 120 for a distant walker. For matching distant meshes use `walk = walkers(people)` from `studio.body`. `walk(phases)` poses the line in place on level ground and returns points and normals. It keeps fingers with the hand. `stride(people)` bakes a loop instead. A crowd fits its clothes to this same body.

The seed draws missing values. Height and body mass index follow rounded age and sex curves based on [CDC NHANES 2015–18](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf), with an approximate spread. Muscle and proportions are artistic draws. Sex goes from 0 to 1 across the female and male targets. Ancestry weights the African, Asian and Caucasian targets in that order. The body mesh, shape targets and rig are from MakeHuman (CC0), gathered in Anny by NAVER LABS Europe.

## Crowds

```python
s.crowd(400, path=[[-75,0],[75,0]], width=11)
```

```json
{"shape":"crowd","count":400,"area":[[-10,0],[10,20]],"do":"cheer","toward":[0,-20,1]}
```

For a street that fills by itself try `s.city(town={"like":"neon","walkers":{"who":"winter"}})`. To direct a separate crowd choose one of `path`, `area` and `places`. A path fills in lanes both ways, 3.6 m across in all unless you set `width`. The default `do` is `walk` on a path and `idle` elsewhere. Allow about a metre across per lane and a metre along per walker. End on the first point for a circuit. On an open path put the ends out of sight. An area spaces people between opposite XY corners. In JSON `count` defaults to 40 or the length of `places`. Use up to 10,000 people. A path takes 2 to 128 XY or XYZ points. For seats give `places`, one `[x,y,z,heading]` each. Z and heading default to 0. Heading 0 faces −Y. `toward` can name an object.

Try [a winter street](examples/folk.json) or write `s.crowd(20, area=[[-5,0],[5,8]], who="winter")`. A name fills in measurements, clothes and colours that the agent can change. Run `./run.sh agent describe who` for names, `describe winter`, `describe coat` or `describe who 4` for the rows and `describe crowd.who` for fields. A list deals its rows in turn. Give the same fields to everyone outside `mix`. Try `"who":{"like":"street","age":[60,85]}` or `"who":["street","raincoat"]`.

For [one face](examples/faces.json) try `s.crowd(places=[[0,0]], who=45)`. Keep the number and change a few things with `"who":{"like":45,"age":62,"face":{"jaw":"wide"}}`. Age draws the lines a face gets from what it does, and they deepen while it does it. Try `"feel":"surprise"` at 60. The chin follows the jaw unless you give both. Get the editable row with `./run.sh agent describe who 45`. Give the same row to `./run.sh agent sculpt study --start person --set '{"who":45}'` to work on the head by hand or match a picture.

### Faces and feelings

```python
s.crowd(places=[[0,0]], who=dict(like=45, wish=dict(jaw=1.5), feel="tired"))
```

Keep a seed as [the face grows](examples/growing.json). Try `"wish":"boy of 7"`, `"wish":{"like":"woman","age":54,"jaw":1}` or `"wish":{"male":0.4,"age":28,"weight":0.7}`. Run `./run.sh agent describe wish "tired eyes"` for an editable row. Age, male and weight in the wish apply to the whole person.

For a measurement in `wish`, zero is average for the size of the head, 1 is one spread above and −1 one below. Wishes pull together. Give `tolerance` less than 0.38 to pull harder, or 0 to insist. Try `"blend":[52,0.4]` to go partway to another draw, or raise `spread` from 1.24 for stranger faces. Age and colouring stay with the first person.

Run `./run.sh agent describe wish` for the measures. Make one up with `"wish":{"lower":[27,8,2,1.5]}`. From the top of the nose (27) subtract the chin (8) along Z (2) and ask for 1.5 spreads more than average. Use 0 for X and 1 for Y. Repeat a point for its position alone.

Try [a glance](examples/listening.py) or [a spoken answer](examples/answer.json). In `who` give `"feel":[[0,"rest"],[1,{"like":"joy","smile":0.6,"brows":-0.2}]]`. Times are seconds. Give `right` and `up` in degrees. Run `./run.sh agent describe feel tired` for a row or `describe feel` for the shapes. Leave off `_L` or `_R` to move both sides. Add [speech](PERFORMANCE.md#mark-the-sounds) for the jaw, lips and tongue.

Try [a reply](examples/reply.json). Run `./run.sh agent describe feel "tired but amused"` and paste the row into `who`. Each word contributes the muscles it names. Shared pulls average. Try `"feel":"about to cry"` or `"feel":{"like":"tired but amused","blink":0.2}`. Between keys the eyes lead, then brows, then mouth.

Heads are draws from [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) by the USC Institute for Creative Technologies ([MIT](mac/studio/head.LICENSE)). Age, sex and weight move the same surface using [MakeHuman](https://www.makehumancommunity.org/) shapes (CC0).

### Hair

Try `who=dict(hair="bob")`, [move the part](examples/parting.json) with `hair={"like":"bob","length":18,"part":-3,"curl":.2,"wet":.6}` or start with `hair=dict(length=18,curl=.6,volume=1.3)`. Plain words do too: `hair="messy low bun with curtain bangs, dark red"`, `"two dutch braids"` or `"wet slicked back undercut"`. Words it does not know are named with the nearest that work. The same words and fields go into `s.person(hair="wavy bob, copper")` and into the hair of a sculpture. A new cut takes the place of the old one with its braid or bun. A single field such as `length` changes only that, and `"tie":null` lets the hair down. Run `./run.sh agent describe hair` for cuts, `describe hair tie` for ways to hold it, `describe hair braid` for one row or `describe "wet curly bob"` for a starting point.

Lengths are cm. Give `part` across the brow, `sweep` to comb it back, `volume` for lift, `shaved` for shorter sides and `blunt` to level the ends. Raise `curl` from 0 for straight to 1.2 for coils. Raise `clump` toward 1 for ropes. Give `rows` for ridges, `loose` for strays and `wet` from 0 to 1. Use `tie="high ponytail"` or `tie=dict(like="braid",at="low")`, and `fringe="blunt"`, `"curtain"` or `"wispy"`. Or tie at a spot of your own with `ponytail=[0,10,161]` or `bun=[0,8,165,4]` with a radius. Give `beard` and `moustache` in cm. For a close shave use `"hair":{"like":"cropped","stubble":0.7}`. Up close the shadow breaks into short hairs.

### Dressing a walker

Try `s.person(wear=["robe","sash","turban","shoes"])`. A scarf, shawl, sash or turban wraps over earlier turns. Give a top `hood=27` in cm to let the hood hang down its back.

Run `./run.sh agent describe wear scarf` to copy the cut. Each `wound` row gives degrees from the front, height from the named joint in cm and width after folding. Add a fourth number for the cut width. Go past 360 for another turn.

Start anywhere, even `"who":{"age":12,"weight":"thin","face":{"point":4}}`. Most widths and lengths are near 1. Try `narrow` or `wide`, `low` or `high`. Eye tilt is a slope and ear point is in cm. Try `sex` or `male` from 0 to 1. For `weight` give kg above 2, or a build from −1 to 1. Omit height to let a child grow. In `skin` give `melanin`, `blood` and `spots` from 0 to 1, a lip colour in `makeup` or a `scar` at [x,z,half length] in cm from eye level. An explicit colour sets the base. In `hair` try `{"hairline":0.3,"recession":0.6,"density":0.8,"thickness":1.1,"grey":0.4,"stubble":0.6}`. Give `look` a point in the scene and try `hurry` at 0.5 for a quicker step.

Try `s.crowd(places=[[0,0]], who="person")` or give the name of a sculpture with a body. Run `./run.sh agent describe who person` to get the row. For [a closer look](examples/portrait.py) try `"who":{"like":"person","shift":{"chin":[0,-0.25,-0.4]},"wear":"tee"}`. The walker uses the sculpture's measures, face shifts, eyes, hair and matching clothes on a shared cut of the body. Keep `s.sculpt` for hand-cut strokes, picture matches and exact likeness.

```python
coat = dict(length=78, sleeve=54, flare=8, collar=4, buttons=6, made="wool")
outfit = ["jeans", coat, "boots", "scarf"]
one = dict(age=63, height=1.74, hair=dict(length=20, curl=.7), wear=outfit)
s.crowd(12, who=[one, "winter"], path=[[-6,0],[6,0]])
```

Height is in metres. Age is in years, `load` in kg, `posture` a forward bend in degrees. Try `body={"hips":1.1,"shoulders":1.2}`, `face={"jaw":1.1,"eyes":"#638485"}`, `skin={"color":"#288ab7","ears":4,"freckles":.7}`. Skin paint takes a list of `at`, `size` and `color` patches in cm from the centre between the ears at eye height. For horns or jewellery give a pattern on the head. Hair takes length and part in cm, wave or curl, volume, sweep, shaved, braid, beard and color. A ponytail starts at a point in cm from the feet. `missing=["left_arm"]` leaves the arm off. `prosthesis={"right_leg":"#697c88"}` replaces bare skin on that leg.

For [one shirt on two builds](examples/fitted.json), try `s.crowd(places=[[0,0]], who=dict(age=42, sex=1, height=1.78, weight=92, wear={"like":"shirt","size":106}))`. Omit `size` to fit the wearer. Give the circumference in cm to limit how much cloth goes round. A broad chest uses up the slack. Put measurements such as `{"waist":91,"muscle":0.8,"shoe":27}` in `body`. Use `ancestry` for three shares as in [Measured bodies](#measured-bodies).

Give `wear` inside first. The pattern uses cm on a 169 cm figure and grows with it. Length hangs from `top` (140 at the shoulders), `legs` runs down from the waist (85 to the ankle), `shoe` rises from the ground. Add ease, flare, neck depth, opening width, side in degrees, sleeve length, hem, seams, collar, folds, pockets, buttons and belt as needed. An open jacket goes over a tee unless you list something else or set `bare` to true. For stripes give the width of one band. Try `made={"like":"knit","weave":3,"rib":.6,"stiff":.2,"shine":.1,"thickness":.4}` or print bands with `made={"colors":["#143344","#cc8645"],"scale":2}`. Use a hex colour or pick up `color`, `trousers`, `accent` or `hair` from the wearer.

For [a shirt and coat in motion](examples/twill.py), give a cut `"made":"cotton"`, `"made":{"like":"denim","wear":0.6}` or `"made":{"weave":1.3,"stiff":0.28,"weight":1.1}`. Run `./run.sh agent describe fabric nylon` for a whole row. Weave is thread spacing in mm, thickness in cm. Stiff cloth bends in wider folds. Stretch takes up slack. Wear fades the dye at the hem, seams, knees and seat. Use `shine` for sheen and `rib` for raised threads.

Try `s.crowd(places=[[0,0]], who={"wear":"a long raincoat, too big, soaked"})`. Run `./run.sh agent describe wear "a long raincoat, too big, soaked"` for the cut. Change the fabric with `{"like":"raincoat","made":"linen","wet":0.6}`. Water adds weight, softens the cloth and darkens the dye. Use `hang` near 1 to fall straight from the widest part.

Wrap a sleeve with `"wear":{"panels":[{"around":["lowerarm_l","hand_l"],"gathers":[0.8]}]}`. Give joints from top to hem. Set `gathers` in fractions down the cut, `opening` in cm. Or hang a panel from a path of XYZ points in cm from the feet as in [the apron](examples/selvedge.json). Both ends stay put. Give `pins` as fractions along the path, `on` for a joint or `fall` for the starting direction per cm down. To cut a shape, replace length with `"outline":[[0,0,32],[80,-20,52]]`. Each row gives drop, left and right on the flat cloth. For a seam give one edge `"sew":{"bottom":"waist"}` and the next panel `"sew":{"top":"waist"}`. Pair left or right edges the same way.

The first panel carries the next. Put layers in order, inside first. Start clear of the body and check the turn for cloth crossing itself. Try `"made":{"like":"wool","weight":2,"stretch":0.1}` for less pull from wind and a little give. Weight is relative to linen. A strap with `"press":0.5` sinks half a cm into the layer below. See `describe wear pack`.

For a prop try `"wear":["shirt","cup"]`. Run `describe wear cup` for `hold`, three directions for upper arm, forearm and fingers, each [out, forward, up].

See [the pair](examples/tailor.json). Run `./run.sh agent describe wear trainers` for the row. Give a skirt `pleats` and a coat `buttonsColor`. For shoes try `trainers`, `boots`, `heels`, `sandals`, `bare` or `{"shoe":11,"sole":2,"laces":true}`. Give the sole a colour with `rubber`. Set `heel` in cm and `opening` for the cut back from the ankle towards the toe. For sandals set `shoe` to zero and give `straps` at Y positions along the foot.

For a piece of your own, try `carry=[{"on":"head","rows":[[4,10,-12,12],[10,9,-10,11],[14,.1,0,.1]]}]`. Each ring gives height, half width, front, back and optional centre X. Add `folds` to settle a soft ring of cloth. To wind a strip round the body give `wound` rows of angle, height and width, as in `describe wear scarf`, `turban`, `shawl` or `sash`. Add `mirror`, `offset` in cm or `turn` in degrees. See `describe wear veil` for a `gap` in degrees either side of the front at each row. Give a hat `trim` for hair height above the eyes and `brim` in cm. For glasses use `{"on":"head","lens":[2.6,1.8]}` with half width and half height in cm. Run `describe wear bag` for a `cord` through XYZ points. Give the cord or rim a `radius` in cm. With `grip` the prop starts at the wrist, X towards the thumb, −Y out of the palm and −Z along the fingers. Try 0 for a loose hand or 0.9 to close it. Instead of rows give a `shape` such as bottle or a `sculpture` name with optional scale. Attach at head, neck, chest, waist, ground or either shoulder, elbow, hand, knee or foot, as in `left_hand`. Or use a joint from `describe body`, such as `"on":"hand_l"`. Set `"grip":{"l":"cup","r":"open"}` on the person for named grips, or give five curls from thumb to little finger on either side. Ground follows the person without the bob of a step. Give a ground piece `swing` in XYZ degrees and a phase in degrees. See `describe who dog`, `describe who cart` and `describe who wheelchair`.

A person can have a `do` and a `pose` like a sculpture. Try `"pose":{"head":[0,0,30]}` or a list of `{"at":0,"pose":{...}}` keys ending at a positive second. The last key sets the loop length. Keep the first and last pose alike. `wind` on a person is an XY pair in the person's frame. Check hands against props and long hems against moving legs. In Python `s.light(wind=(3,0))` sets the breeze before the crowd enters. In JSON give `wind` in `who`.

For a pair try `s.crowd(2, path=[[-5,0],[5,0]], together=2, who="coat")`. Allow .76 m across for each companion. In `who`, `step` is metres per step at the pattern height, `rhythm` multiplies cadence and `mood` runs from −1 to 1. Walkers on a path keep lane speed. For a single performance give `places` and put timed moves in the row. The last `to` ends the performance.

```python
s.crowd(places=[[0,3]], who=dict(wear=["jeans","shirt",dict(like="coat",opening=10)],
        moves=[{"move":"walk","to":3},{"move":"turn","from":1.8,"to":2.8,"by":160}]))
```

Clothes are cut flat in cm and sewn at the seams. The cloth settles on the body. Folds follow the arm or leg. `ease` is the room in the cut and `length` or `legs` past the body gives a break over the shoe. For more grip on the layer beneath, try `"made":{"like":"wool","friction":0.6}` as in [Downpour](examples/downpour.json). Friction, stretch and lining run from 0 to 1. Friction starts at 0.3. What a cut, body, move and wind settle to is kept on disk, so it falls once. Farther away the same cloth draws with fewer triangles. Check a deep bend from the side. Cloth can still cross itself.

On a sculpture hang a back panel with `s.sculpt("dragon",do="fly",wear="cape")`. Try `wear={"span":28,"length":56}`. Span is the top width in cm. The last joint of the trunk carries the top. Give `on` to choose another bone. See [a flying cape](examples/mantle.py).

With `ASHEN_FIT=1` each fresh cloth solve prints Metal or CPU, point and step counts, and thread length errors in percent (1st, 50th, 99th and 99.9th percentiles) to stderr.

Choose `who` or `cast`. Omit both for street clothes or `winter` below 9 °C. Change `seed` for a new mix. Try the [walk past the shops](examples/pavement.json) or choose `cast=[0,6,17]` for a bag, phone and backpack. Mix numbers [0 to 23](mac/studio/cast/people.py), person settings and names of sculptures or models. Ashen keeps the reduced loops of imported characters on disk.

Mix `walk`, `run`, `idle`, `talk`, `cheer`, `clap`, `dance`, `wave` and `sit` in a list, or give just one. Walkers, runners and people standing still need separate lanes. In an area, people who talk turn to the nearest speaker. A sculpture needs the move, a model a clip named for it.

Count from 0. Use `"except":{"12":{"do":"wave","cast":{"color":"#ae3422"}},"15":false}` to change one and leave another out. In Python write `except_={12:{"do":"wave"},15:False}`. Point the camera at `crowd` or `crowd.12` if the object is called crowd. Try [400 walkers](examples/crowd.json) with `./run.sh agent board crowd`.

## Start with a shot

Run from the checkout root after [setup](ONBOARDING.md).

```sh
./run.sh agent describe person
./run.sh agent board person
./run.sh agent inspect person --at 0.15
./run.sh agent preview person --at 1 --size hd --patch '{"objects":{"hero":{"person":{"style":0.65,"hair":"#471820","smile":0.7}}}}'
```

Keep the preview's revision ID. Pass it in place of `person` for the next edit, board or film. `inspect` returns world coordinates under `framing.hero.joints` and the gait's left and right stance flags under `framing.hero.contacts`. The preview receipt also contains these values. Look at the soles in the image to confirm contact with the set.

Use `./run.sh agent describe person stride` to request a single range. Check `found` for [hidden faces, hands and feet off the floor](STUDIO.md#what-a-viewer-would-notice).

For [MCP](STUDIO.md#connecting-an-mcp-client), call `ashen_preview` with

```json
{"scene":"person","at":1,"size":"hd","patch":{"objects":{"hero":{"person":{"smile":0.7}}}}}
```

Use `ashen_read` to recover the editable scene, `ashen_schema` for the fields and `ashen_inspect` for pose data.

### Frame a portrait

```sh
./run.sh agent frame person --subject hero.head --at 1.15 --fill .82
```

Pass the returned ID to `./run.sh agent preview ID --at 1.15 --size hd`. Use `hero.chest` for a medium shot or `hero` for the entire body. The parts are `head`, `eyes`, `chest`, `pelvis`, `left_hand`, `right_hand`, `left_foot` and `right_foot`, the same for a person, a sculpture, a figure from a picture and a model with bones. If somebody has no such part, the answer lists what there is, such as `dragon.tail`. The same names work for `focus` and for a camera that goes [`around` or follows](STUDIO.md#ways-to-move) somebody. Substitute the actual object name for `hero`. MCP `ashen_frame` takes the same subject. Framing aims a static camera at the selected moment and replaces camera tracks in the new revision. For a moving shot, follow the joints or animate the camera separately.

## Direct a performance

In JSON, put controls under the object's `person` key. The material color sets the jacket. The object carries the seed and placement. Here is a complete object for a scene with a material named `jacket`.

```json
{"shape":"person","material":"jacket","seed":2,"position":[0,0,0],"rotation":[0,0,90],
 "person":{"motion":"walk","cut":"bun","look":-18,"smile":0.3}}
```

In Python, place the same controls directly on `s.person()`. The returned instance exposes the posed joints in world space. This short tracking shot follows the walk without having to calculate its speed.

```python
DURATION = 3

def build(s, t):
    hero = s.person(name="hero", seed=2, motion="walk", heading=90,
                    cut="bun", color="#206175", look=-18, smile=.3)
    x = hero.joints["pelvis"][0]
    s.camera((x+1, -3.8, 1.1), (x+.25, 0, .93), 36)
    s.add("box", "#bda592", (0,0,-.1), (16,16,.1))
```

The figure starts at ground height and faces −Y. A 90° heading turns it toward +X. Use `pos` and `heading` in Python, or `position` and Z rotation in JSON. Left and right belong to the character. Reuse the seed, proportions and colors to preserve identity between shots.

With `do` or `rig` use [deeds](#deeds). For a human put `route` inside a deed. The separate `route` and timed `grasp` below apply without `do` or `rig`.

| Control | Values and intent |
| --- | --- |
| `pose` | Local XYZ turns in degrees by bone. Try `pose={"head":[0,0,20]}`. See `describe body`. |
| `motion`, `tempo`, `phase` | `idle` (default), `walk` or `run`. Tempo is a multiplier from 0.1 to 3. Phase offsets the cycle by 0 to 1. |
| `route` | Up to 32 [ordered actions](#direct-a-route). The last pose holds until the shot ends. |
| `grasp` | Up to 16 [timed holds](#pick-up-a-prop). Animate the object and let the hands follow it. |
| `ground`, `load_kg`, `pushes` | [Follow terrain, carry a pack and recover from a push](MOVEMENT.md). Inspect `framing.hero.balance`. |
| `coat`, `locks` | Lengths from 0 to 1. With the default outfit, `coat=1` uses the top's colour and `coat="#5a4a3a"` gives the same coat in brown. Both hair and coat respond to turns and `light.wind`. Below 9 °C `coat` defaults to 0.92. |
| `speech`, `mouth`, `smirk` | [Timed speech poses, manual mouth control and asymmetric expression](PERFORMANCE.md). |
| `incline` | Uniform slope from −18° to 18° for continuous motion or idle. Positive means uphill along local −Y. |
| `in_place` | Default false. The figure advances automatically. Use true for a treadmill or to animate the root yourself. The steps go straight ahead, so the feet slide when you move the root along a curve. Use `route` for a walk with turns. |
| `height`, `build`, `shoulders`, `hips` | Nominal height 1.35–2.25 m, default 1.75. Build 0.72–1.48, shoulder and hip widths 0.75–1.32. Each multiplier defaults to 1. |
| `waist`, `muscle` | Waist 0.8–1.25, default 1. Muscle volume 0–1, default 0.35, shapes the chest, sleeves, thighs and calves. |
| `leg_length`, `stride` | Leg length 0.94–1.06 trades torso length for leg length. Stride 0.65–1.15 changes travel per cycle. Both default to 1. Keep proportions fixed across a shot. |
| `head` | Try `head=45` or `head={"like":45,"wish":{"jaw":1.5}}` for a [measured face](#faces-and-feelings) with the same speech controls. This replaces the `style` setting. |
| `jaw`, `style` | Jaw width −1 to 1. Style 0 to 1 opens the eyes. Both default to 0. |
| `skin`, `hair`, `eyes`, `trousers`, `shoes` | Six-digit hex colors with a leading #. `hair` also takes plain words, a length in cm or fields. The default cut is `swept`. Try `cut="bun"`, `"none"` or a name from `describe hair`. |
| `look`, `nod` | Head turn −85° to 85° and pitch −40° to 40°. Positive values turn toward the character's left and tilt up. |
| `gaze`, `blink` | Pair of horizontal and vertical iris offsets from −0.65 to 0.65. Positive moves toward local +X and up. Blink 0 opens, 1 closes. Omit either control to keep its automatic motion. |
| `smile`, `brow` | −1 to 1. Raise mouth corners or brows with positive values. Smile defaults to 0.16. `brow_left` and `brow_right` move one brow alone and add to `brow`. |
| `twist` | Turn the shoulders −60° to 60° over planted feet. The hips follow by a third and the arms swing with the shoulders. `left_wrist` and `right_wrist` offsets turn with the chest. Turning the whole object instead slides the feet. |
| `tailored` | Choose the `jacket` cut in place of the short work jacket. `coat` or an explicit `wear` takes precedence. |
| `left_wrist`, `right_wrist` | XYZ offsets from the respective shoulder in local metres at nominal height. Each axis accepts −1 to 1. The rig scales the reach to the measured arm. A 0.571 m offset asks for one arm length. Omit for the normal arm swing. |
| `left_grip`, `right_grip` | Keyframe each hand from 0 (open) to 1 (curled). Fingers bend at three joints and the thumb folds in. Defaults are 0.21 for idle or walk and 0.64 for run. |
| `left_fingers`, `right_fingers` | Five curls from 0 to 1 in thumb, index, middle, ring, little order. A list overrides that side's grip. Try `[0.7,0,0.82,0.89,0.95]` for a pointing hand. |
| `left_palm`, `right_palm` | Local rotation offsets in degrees around X, Y, Z, each −120 to 120. Z twists around the wrist. Both palm and finger controls accept tracks. |

### Direct a route

```sh
./run.sh agent describe person route
./run.sh agent validate arrival
./run.sh agent inspect arrival --at 4.8
./run.sh agent render arrival --size draft --fps 60 --footsteps
```

The [arrival scene](examples/arrival.json) uses this list inside `objects.hero.person`. In Python use the same list as `s.person(route=moves)`, spelling true as `True`.

```json
{"route":[{"walk":1.5},{"turn":90},{"sit":0.45},{"wait":0.6},{"stand":true}]}
```

Read `routes.hero` from validation before setting camera keys. Recheck after changing `who` or `physique`. The walker’s measured height affects the step count. The example takes 6.3 seconds and ends at `[0,-1.5,0]` relative to the initial placement, facing +X. Its initial position is `[0,1.5,0]`, so it stops at the world origin. The report gives the final stance center, heading change, step count, seated state and `cut_short` if the requested duration ends early. Inspect `framing.hero.gait` for the current action, zero-based segment, heading and fraction seated.

| Move | Direction and placement |
| --- | --- |
| `{"walk":1.5}` | Walk forward 0.05 to 30 m. The rig eases into motion and brings both feet to rest. Stride changes the number of steps. |
| `{"turn":90}` | Turn in place by a nonzero number of degrees, up to a full revolution. Positive turns left. Each foot lifts and replants. |
| `{"stairs":2,"tread":0.32,"rise":0.16}` | Climb two steps, or use −2 to descend. Use 1 to 40 steps either way. Tread and rise default to the values shown. At default proportions use 0.28–0.51 m for tread and 0.04–0.215 m for rise. Start on the correct landing. For a 1.75 m figure with these steps, put the first edge 0.229 m ahead of the stance center, then space edges by 0.32 m. |
| `{"sit":0.45}` | Seat height above the current floor, 0.33–0.60 m for a 1.75 m person. Center the seat a fifth of the person’s height behind the feet (0.35 m by default). |
| `{"wait":0.6}` | Hold for 0.01 to 60 seconds, seated or standing. |
| `{"stand":true}` | Rise from a seat before walking, turning or sitting again. |

The route controls stepping. Keep `phase` and `incline` at zero and `in_place` false. `motion="run"` runs the walks of a route. Tempo affects movement and leaves waits in seconds. Build matching floors, stairs and seats separately. For a continuous uphill walk at 12°, set `motion` to `walk`, `incline` to 12 and use a 0.1 m thick box with rotation `[-12,0,0]` and base position `[0,0,-0.102234]`. The top surface then crosses the origin.

### Inspect a hand

Run `./run.sh agent call < examples/gesture.request.json` for a six-frame board. Use the returned revision in place of `ID` below.

```sh
./run.sh agent frame ID --subject hero.left_hand --at 0.8
./run.sh agent inspect ID --at 0.8
```

Frame either `hero.left_hand` or `hero.right_hand`. Use the new framing revision to preview that crop. The world-space joints include `left_palm`, `left_thumb_tip`, `left_index_tip`, `left_middle_tip`, `left_ring_tip`, `left_little_tip` and their right-hand equivalents. The tips are estimates from the last two joints of each finger. In Python read `hero.joints["left_index_tip"]`.

### Pick up a prop

The [pickup scene](examples/pickup.json) lifts, turns, moves and sets down a mug. The [carrier request](examples/carrier.request.json) changes it to a wider vessel with two handles. Start with either example and edit the prop's position and rotation tracks.

```sh
./run.sh agent describe person grasp
./run.sh agent inspect pickup --at 1.45
./run.sh agent render pickup --size draft --fps 24
./run.sh agent call < examples/carrier.request.json
```

Set `objects.hero.person.grasp` to a list like this for a prop called `cup`.

```json
[{"prop":"cup","left":[0.11,0,0.08],"start":0.72,"end":2.28,"blend":0.65}]
```

- Use `left`, `right` or both from the character's perspective. Each point is the grip center in the prop's coordinates before scale, rotation and translation. The default mug handle is at `[0.11,0,0.08]`. Use `[0.215,0,0.08]` and `[-0.215,0,0.08]` for the carrier's left and right grips.
- `start` and `end` bound the full hold in seconds. Allow `blend` seconds before and after it for reaching and releasing, 0.05 to 10, default 0.55. Keep the prop still until the fingers close and return it to the surface before they open. Leave both blend intervals clear of other holds on that hand. Give something low or far a longer `blend`, about 0.9, because the whole body has to get there.
- The character can lean forward and lower the hips. A grasp adds no steps. Try placing the character 0.4 to 0.6 m from the prop. Check reach at about 0.75 m for the floor and 0.4 m for a shelf above the head.
- The wrist, palm and fingers follow the target during the hold. Outside the blend the body and the hand return to the directed pose. When seated, hands rest on the thighs even with wrist offsets. A grasp takes precedence.
- Inspect `framing.hero.grasps.left` or `.right` for `phase`, `target_m`, `curl`, `held` and `error_m`. Compare the target with `joints.left_grip_center` or `right_grip_center`. During a full hold a gap of 1 mm or more counts as a miss. Move the prop closer or the character nearer when it is out of reach.
- The render result and receipt report `grasp_summary` per character, hand and prop. Check `samples`, `missed`, `max_error_m` and `worst_at`. These count sampled poses during full holds, including shutter samples. A missing entry means no full hold was sampled. The measured gap is between grip centers. Check the actual fingers and clearances in a close-up.

In Python add the named prop before calling `s.person`. Read the result on the returned instance's `grasps` attribute.

```python
DURATION = 3

def build(s, t):
    from math import sin, pi
    u = min(1, max(0, (t - 0.8) / 1.4))
    s.add("mug", "#e8aa57", (0.13, -0.405, 0.94 + 0.16*sin(pi*u)**2), name="cup")
    s.add("box", "#bd9478", (0, -0.7, 0.88), (1.6, 0.9, 0.06))
    s.person(name="hero", grasp=[dict(prop="cup", left=[0.11,0,0.08], start=0.7, end=2.3)])
    s.camera((0.82,-1.35,1.39), (0.13,-0.38,1.1), 26)
```

The curl assumes an 18 mm thick cylinder along the prop’s local Z axis through the grip center. The wrist follows the prop’s current rotation. Other rigid props can supply their own points. A timed grasp ignores force, gravity and the actual handle surface. Unusual scales and orientations need visual review.

### Change a build and gesture

This example keeps the existing walk timing. The character opens the right hand as the arm rises. Grip controls can animate independently of wrist targets.

```sh
./run.sh agent board person --patch '{"objects":{"hero":{"person":{"muscle":0.7,"waist":0.93,"shoulders":1.07}}},"tracks":{"objects.hero.person.right_wrist":[[0,[-0.05,0,-0.55]],[0.8,[-0.12,-0.26,0.16]]],"objects.hero.person.right_grip":[[0,0.55],[0.8,0]]}}'
```

### Timing and placement

- At default settings, a walk travels 1.16 m in 1.04 s and a run travels 1.82 m in 0.72 s. Multiply distance by `height / 1.75 × leg_length × stride` and divide the period by `tempo`. Adding another translation track adds to the travel. For a tracking camera, follow the pelvis or adjust the camera keys when changing speed.
- Continuous walks and runs report `framing.hero.gait` or Python `hero.gait`. Read `cycle_seconds` and `travel_m` before extra object transforms. For a timed footstep, start at `first_left_s` or `first_right_s` and repeat every cycle within the film. An idle figure reports only its motion. For a JSON or Python shot, [add footsteps automatically](SOUND.md#follow-a-character).
- Use `left_heel`, `left_toe`, `left_sole` and their right-side equivalents to check level ground. The sole marker follows the lowest point on the posed foot. Check the shoe itself in the picture. During flat stance a planted shoe should stay put. Both feet can leave the ground in a run.
- `joints` includes `eyes` (one aim point), `head`, `chest`, `pelvis` and left and right `shoulder`, `elbow`, `wrist`, `hip`, `knee` and `ankle`, for example `left_wrist`. Use the eyes to frame a close-up. In Python `s.add("sphere", "#cc3333", scale=.05, **hero.at("head", (0, 0, .15)))` fixes a prop to a joint, so it moves and turns with it. The offset is in metres along the body part. A camera locked to eye height will inherit the bounce of each step.
- Keyframe `look`, `nod`, `gaze`, `blink`, `smile`, `brow`, either wrist or either grip. A smile lifts the cheeks and narrows the eyes. The eyelids follow vertical gaze. Try 0.3 s for a quick glance and closer to 0.8 s for a turn of the head past 45°, or start wide turns with `twist`. Put tracks at the scene root. The example walk already animates `look`, so change its track to redirect the face. Try the eyes leading the head by a few frames.

```json
{"tracks":{"objects.hero.person.gaze":[[0,[0,0]],[0.3,[0.35,0]],[1,[0,0]]],
           "objects.hero.person.look":[[0.3,0],[1,22]],
           "objects.hero.person.left_wrist":[[0,[0.07,0,-0.54]],[1,[0.18,-0.36,0.16]]]}}
```

## Two editable 4K60 shots

```sh
./run.sh shot examples/afterglow.py board
./run.sh shot examples/afterglow.py render --size 4k --fps 60 --codec h264
./run.sh shot examples/crossing.py board
./run.sh shot examples/crossing.py render --size 4k --fps 60 --codec h264
```

**Afterglow** coordinates gaze, blinking, a head turn and a smile against a procedural night sky. **The Crossing** tracks the same character over a reflective salt flat. Add [sound](SOUND.md) as needed. [Inspect the take](STUDIO.md#verify-a-take) before delivery.

### Current limits

The rig samples a named land or terrain tile and responds to directed pushes along the authored path. Extreme builds and poses can still produce intersections. Review contact, coat and hair from the side and mid-turn. Mouth poses and audio need separate timing. Skin and eye shading are approximate. To start from a drawing or photo of somebody, [bring in a picture](PICTURES.md).

The [JSON budget](STUDIO.md#scene-format) counts the set separately from the moving body. Use `./run.sh agent board person --dry-run` to count the triangles at six moments.
