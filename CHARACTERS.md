# Direct a character

Ashen generates a clothed adult figure, a joint pose and Metal surface detail on the Mac. It needs no character files, motion clips, texture downloads or additional packages. The result is **stylized**. Start with proportions and motion, then direct the eyes, head and hands.

[Walking scene](examples/person.json) · [Walk to a bench](examples/arrival.json) · [Point and open a hand](examples/gesture.request.json) · [Close-up](examples/afterglow.py) · [Tracking shot](examples/crossing.py) · [Export settings](STUDIO.md#output)

## Start with a shot

Run from the checkout root after [setup](ONBOARDING.md).

```sh
./run.sh agent describe person
./run.sh agent board person
./run.sh agent inspect person --at 0.15
./run.sh agent preview person --at 1 --size hd --patch '{"objects":{"hero":{"person":{"style":0.65,"hair":"#471820","smile":0.7}}}}'
```

Keep the preview's revision ID. Pass it in place of `person` for the next edit, board or film. `inspect` returns world coordinates under `framing.hero.joints` and the gait's left and right stance flags under `framing.hero.contacts`. The preview receipt also contains these values. Look at the soles in the image to confirm contact with the set.

Use `./run.sh agent describe person stride` to request a single range. On earlier builds without `describe`, use `./run.sh agent schema` or MCP `ashen_schema` and check which fields are installed.

For [MCP](STUDIO.md#connecting-an-mcp-client), call `ashen_preview` with

```json
{"scene":"person","at":1,"size":"hd","patch":{"objects":{"hero":{"person":{"smile":0.7}}}}}
```

Use `ashen_read` to recover the editable scene, `ashen_schema` for the fields and `ashen_inspect` for pose data. The same 18 tools handle characters and ordinary scenes.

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

| Control | Values and intent |
| --- | --- |
| `motion`, `tempo`, `phase` | `idle` (default), `walk` or `run`. Tempo is a multiplier from 0.1 to 3. Phase offsets the cycle by 0 to 1. |
| `route` | Up to 32 [ordered actions](#direct-a-route). The last pose holds until the shot ends. |
| `grasp` | Up to 16 [timed holds](#pick-up-a-prop). Animate the object and let the hands follow it. |
| `ground`, `load_kg`, `pushes` | [Follow terrain, carry a pack and recover from a push](MOVEMENT.md). Inspect `framing.hero.balance`. |
| `coat`, `locks` | Lengths from 0 to 1. Both respond to turns and `light.wind`. |
| `speech`, `mouth`, `smirk` | [Timed speech poses, manual mouth control and asymmetric expression](PERFORMANCE.md). |
| `incline` | Uniform slope from −18° to 18° for continuous motion or idle. Positive means uphill along local −Y. |
| `in_place` | Default false. The figure advances automatically. Use true for a treadmill or to animate the root yourself. The steps go straight ahead, so the feet slide when you move the root along a curve. Use `route` for a walk with turns. |
| `height`, `build`, `shoulders`, `hips` | Nominal height 1.35–2.25 m, default 1.75. Build 0.72–1.48, shoulder and hip widths 0.75–1.32. Each multiplier defaults to 1. |
| `waist`, `muscle` | Waist 0.8–1.25, default 1. Muscle volume 0–1, default 0.35, shapes the chest, sleeves, thighs and calves. |
| `leg_length`, `stride` | Leg length 0.94–1.06 trades torso length for leg length. Stride 0.65–1.15 changes travel per cycle. Both default to 1. Keep proportions fixed across a shot. |
| `jaw`, `style` | Jaw width −1 to 1. Style 0 to 1 increases the relative head and eye size and softens the nose. Both default to 0. |
| `skin`, `hair`, `eyes`, `trousers`, `shoes` | Six-digit hex colors with a leading #. Use `cut` for `swept`, `bun` or `none`. |
| `look`, `nod` | Head turn −85° to 85° and pitch −40° to 40°. Positive values turn toward the character's left and tilt up. |
| `gaze`, `blink` | Pair of horizontal and vertical iris offsets from −0.65 to 0.65. Positive moves toward local +X and up. Blink 0 opens, 1 closes. Omit either control to keep its automatic motion. |
| `smile`, `brow` | −1 to 1. Raise mouth corners or brows with positive values. `brow_left` and `brow_right` move one brow alone and add to `brow`. |
| `twist` | Turn the shoulders −60° to 60° over planted feet. The hips follow by a third and the arms swing with the shoulders. `left_wrist` and `right_wrist` offsets do not turn. Turning the whole object instead slides the feet. |
| `tailored` | Sloped shoulders, a low collar and a shaped neck. |
| `left_wrist`, `right_wrist` | XYZ offsets from the respective shoulder in local metres at nominal height. Each axis accepts −1 to 1. Reach clamps to 0.075–0.569 m before overall height scaling. Omit for the normal arm swing. |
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

Read `routes.hero` from validation before setting camera keys. The example takes 6.3 seconds and ends at `[0,-1.5,0]` relative to the initial placement, facing +X. Its initial position is `[0,1.5,0]`, so it stops at the world origin. The report gives the final stance center, heading change, step count, seated state and `cut_short` if the requested duration ends early. Inspect `framing.hero.gait` for the current action, zero-based segment, heading and fraction seated.

| Move | Direction and placement |
| --- | --- |
| `{"walk":1.5}` | Walk forward in metres. The rig eases into motion and brings both feet to rest. Stride changes the number of steps. |
| `{"turn":90}` | Turn in place by signed degrees, up to a full revolution. Positive turns left. Each foot lifts and replants. |
| `{"stairs":2,"tread":0.32,"rise":0.16}` | Climb two steps, or use −2 to descend. Tread and rise are positive metres and default to these values. Start on the correct landing. For a 1.75 m figure with these steps, put the first edge 0.229 m ahead of the stance center, then space edges by 0.32 m. |
| `{"sit":0.45}` | Seat height above the current floor in metres. At default height and leg length center the seat about 0.4 m behind the feet. Scale that distance by `height / 1.75 × leg_length`. |
| `{"wait":0.6}` | Hold for this many seconds, seated or standing. |
| `{"stand":true}` | Rise from a seat before walking, turning or sitting again. |

The route controls stepping. Omit `run`, `phase`, `in_place` and `incline` when using one. Tempo affects movement and leaves waits in seconds. Build matching floors, stairs and seats separately. For a continuous uphill walk at 12°, set `motion` to `walk`, `incline` to 12 and use a 0.1 m thick box with rotation `[-12,0,0]` and base position `[0,0,-0.102234]`. The top surface then crosses the origin.

### Inspect a hand

Run `./run.sh agent call < examples/gesture.request.json` for a six-frame board. Use the returned revision in place of `ID` below.

```sh
./run.sh agent frame ID --subject hero.left_hand --at 0.8
./run.sh agent inspect ID --at 0.8
```

Frame either `hero.left_hand` or `hero.right_hand`. Use the new framing revision to preview that crop. The world-space joints include `left_palm`, `left_thumb_tip`, `left_index_tip`, `left_middle_tip`, `left_ring_tip`, `left_little_tip` and their right-hand equivalents. These markers follow the mesh, including the character's turn. In Python read `hero.joints["left_index_tip"]`.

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
- `start` and `end` bound the full hold in seconds. Allow `blend` seconds before and after it for reaching and releasing, default 0.55. Keep the prop still until the fingers close and return it to the surface before they open. Leave both blend intervals clear of other holds on that hand. Give something low or far a longer `blend`, about 0.9, because the whole body has to get there.
- The character leans, turns, bends the knees and reaches as far as needed, so the prop can be on the floor, a coffee table or a shelf. A free hand rests on the thigh. Feet stay where they are, so stand the character 0.4 to 0.6 m from the prop. About 0.75 m is the furthest for the floor and 0.4 m for a shelf above the head.
- The wrist, palm and fingers follow the target during the hold. Outside the blend the body and the hand return to the directed pose. Seated characters rest their hands on the thighs unless directed otherwise.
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

The curl assumes an upright handle about 18 mm thick at default character height. A handle works for either hand and from any side, upright, tilted or lying down. The hand takes it the way that is easiest for the wrist when the hold starts, and keeps that way until it lets go. So start the hold with the prop as it is picked up. A prop that turns a long way in the hand bends the arm with it. The handle follows the object's rotation. Other rigid props can supply their own points. A grasp does not simulate force, gravity or finger collisions. Unusual scales and orientations need visual review.

### Change a build and gesture

This example keeps the existing walk timing. The character opens the right hand as the arm rises. Grip controls can animate independently of wrist targets.

```sh
./run.sh agent board person --patch '{"objects":{"hero":{"person":{"muscle":0.7,"waist":0.93,"shoulders":1.07}}},"tracks":{"objects.hero.person.right_wrist":[[0,[-0.05,0,-0.55]],[0.8,[-0.12,-0.26,0.16]]],"objects.hero.person.right_grip":[[0,0.55],[0.8,0]]}}'
```

### Timing and placement

- At default settings, a walk travels 1.16 m in 1.04 s and a run travels 1.82 m in 0.72 s. Multiply distance by `height / 1.75 × leg_length × stride` and divide the period by `tempo`. Adding another translation track adds to the travel. For a tracking camera, follow the pelvis or adjust the camera keys when changing speed.
- Continuous walks and runs report `framing.hero.gait` or Python `hero.gait`. Read `cycle_seconds` and `travel_m` before extra object transforms. For a timed footstep, start at `first_left_s` or `first_right_s` and repeat every cycle within the film. An idle figure reports only its motion. For a JSON render, [add footsteps automatically](SOUND.md#follow-a-character).
- Use `left_heel`, `left_toe`, `left_sole` and their right-side equivalents to check level ground. The sole marker follows the lowest point on the curved shoe, so it moves from heel to toe as the shoe rolls. During flat stance a planted shoe should stay put. Both feet can leave the ground in a run.
- `joints` includes `eyes` (one aim point), `head`, `chest`, `pelvis` and left and right `shoulder`, `elbow`, `wrist`, `hip`, `knee` and `ankle`, for example `left_wrist`. Use the eyes to frame a close-up. In Python `s.add("sphere", "#cc3333", scale=.05, **hero.at("head", (0, 0, .15)))` fixes a prop to a joint, so it moves and turns with it. The offset is in metres along the body part. A camera locked to eye height will inherit the bounce of each step.
- Keyframe `look`, `nod`, `gaze`, `blink`, `smile`, `brow`, either wrist or either grip. A smile lifts the cheeks and narrows the eyes. The eyelids follow vertical gaze. A quick glance takes about 0.3 s and a turn of the head past 45° closer to 0.8 s, so give wide turns time or start them with `twist`. Put tracks at the scene root. The example walk already animates `look`, so change its track to redirect the face. Try the eyes leading the head by a few frames.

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

**Afterglow** coordinates gaze, blinking, a head turn and a smile against a procedural night sky. **The Crossing** tracks the same character over a reflective salt flat. Both use native raster resolution and silent video. [Inspect the take](STUDIO.md#verify-a-take) before delivery.

### Current limits

The rig samples a named terrain tile and responds to directed pushes along the authored path. Extreme builds and poses can still produce intersections. Review contact, coat and hair from the side and mid-turn. Mouth poses and audio need separate timing. Skin and eye shading are approximate. Photoreal people remain a [development goal](QUALITY.md). To start from a drawing or photo of somebody, [bring in a picture](PICTURES.md).

The example walking scene uses about 110,000 triangles before automatic geometry refinement. The 750,000-triangle [JSON budget](STUDIO.md#scene-format) includes the set. Run `agent validate` on the whole scene. Python can build larger scenes at a cost in memory and render time.
