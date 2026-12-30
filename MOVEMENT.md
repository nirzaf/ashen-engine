# Walking over terrain with a load

Start from [Windwalk](examples/windwalk.json). The walker crosses the slope with a 13 kg pack, takes a push at 1.12 seconds, turns 100° and sets off again. The coat and hair follow the changing wind and trail the turn. Use the same scene object and options in the CLI, [JSON requests or MCP](STUDIO.md#one-json-request).

```sh
./run.sh agent describe person ground
./run.sh agent board examples/windwalk.json
./run.sh agent inspect examples/windwalk.json --at 1.25
./run.sh agent preview examples/windwalk.json --at 2.63 --size hd
./run.sh agent render examples/windwalk.json --size hd --fps 60 --footsteps
```

Open the board and check `found`. At 1.25 s in Windwalk, `framing.hero.balance.stance` lists the right foot. Compare the sole with the slope there. For a different build, inspect the same turn again.

## Change the movement

| Field | Meaning |
| --- | --- |
| `objects.hero.person.ground` | ID of a `terrain` tile or [land](STUDIO.md#land). Keep the path on solid ground. The surface under each foot sets its height. Position the figure in XY, keep both objects upright and rotate only around Z. |
| `objects.hero.person.load_kg` | 0–35. Positive values add a backpack and a compensating lean. The load also affects recovery. |
| `objects.hero.person.pushes` | Up to 16 entries such as `{"at":1.12,"impulse":[48,-12]}`. Time is in seconds. The horizontal impulse is in world X and Y, each −60 to 60 N·s. The upper body deflects, counterbalances and settles. |
| `objects.hero.person.coat` | With the default outfit, 0 keeps the short jacket. Values up to 1 lengthen the coat and add boots. A colour such as `"#5a4a3a"` gives a full coat in that colour. |
| `objects.hero.person.locks` | 0–1. On a cut with hair, a positive value ties it back and sets its length to `10 + 38 × locks` cm. Give `"tie":null` in `hair` or `head.hair` to wear it loose. |
| `light.wind` | World XY velocity in m/s. Positive X blows toward +X. Animate this with a light track. It moves the hair and clothes of [sculptures and figures](SCULPTING.md#hair-and-clothes-that-move) too. |

### Walk on a landscape

In Python add the land before the walker. For example, call `s.land("plain", name="field")` then `s.person(name="hero", ground="field", route=[dict(walk=2)])`. For JSON put `"ground":"field"` inside `objects.hero.person`. Run `./run.sh agent validate SCENE` and check `routes.hero.cut_short` to see whether the shot ends before the route does. Changing `who` or `physique` can change the walker’s height and step count. Use centimetres for `who.height` on a person and metres for `person.height`.

### Walk on a terrain tile

Use the [route controls](CHARACTERS.md#direct-a-route) for distances, tempo and turns. The ground must extend under both shoes throughout the shot. A terrain tile spans −1 to 1 on each horizontal axis before scaling. Try a small Z scale and move the walker off the flat center line to see changes in foot pitch. Leave out stairs, `incline` and `in_place` on terrain or land. The route endpoint in validation excludes the sampled terrain elevation. Inspect the actual soles for placement.

In [Python](STUDIO.md#python-shots), add the named terrain before the character. Read `hero.balance` and `hero.joints` from the returned instance.

```python
DURATION = 3.8

def build(s, t):
    s.light(wind=(3, 0.5))
    s.add("terrain", "#6e7062", scale=(4.6, 4, 0.36), seed=8, name="trail")
    hero = s.person((1.32, 1.3, 0), name="hero", ground="trail",
                    load_kg=13, coat=0.75, locks=0.71, color="#cd692b",
                    pushes=[dict(at=1.12, impulse=[48, -12])],
                    route=[dict(walk=1.4), dict(turn=100)])
    s.camera((4.1, -1.65, 1.42), (1.32, 0.52, 1), 40)
```

## What to inspect

- Compare `framing.hero.joints.left_sole` at 0.62 and 0.94 seconds in Windwalk. The same planted point should stay fixed. The contact marker can move across the shoe at toe-off. Inspect `contacts` to distinguish swinging from planted feet.
- Read `framing.hero.balance.center_m` for the estimated center of mass including the pack. `stance` lists supporting feet. `support_margin_m` measures horizontal distance inside a 5 cm band around the line between sole contacts, or around a single supporting point. It is null in flight. A negative value can be normal during motion. `response_m` is the size of the damped impulse response.
- Inspect `balance.lag_degrees` and, when present, `joints.hair_tip` and `joints.coat_hem` mid-turn and after settling. Review the image for remaining intersections.

The rig samples the rendered terrain mesh under each shoe and adjusts leg reach. It cannot find a safe route across cliffs or recover from an arbitrary fall. Pushes drive a bounded, damped response on the authored path. The center of mass uses approximate segment weights. [Cloth](CHARACTERS.md#dressing-a-walker) settles over the body. Wind and turns move the hem and the ends of the hair. Long cuts can pass through a thigh or pack. These controls do not solve general cloth, strand-to-strand or scene collisions. For a separate [Python sheet](STUDIO.md#swarms-and-cloth), use `apart` between folds, `skin` for a moving body and `rib` for an elastic hem.
