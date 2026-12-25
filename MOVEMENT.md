# Walking over terrain with a load

Start from [Windwalk](examples/windwalk.json). The walker crosses the slope with a 13 kg pack, takes a push at 1.12 seconds, turns 100° and sets off again. The coat and hair follow the changing wind and trail the turn. Use the same scene object and options in the CLI, [JSON requests or MCP](STUDIO.md#one-json-request).

```sh
./run.sh agent describe person ground
./run.sh agent board examples/windwalk.json
./run.sh agent inspect examples/windwalk.json --at 1.25
./run.sh agent preview examples/windwalk.json --at 2.63 --size hd
./run.sh agent render examples/windwalk.json --size hd --fps 60 --footsteps
```

A JSON scene goes in the request's `scene` field. When using MCP, pass the scene object or a saved revision. File paths work on the local CLI.

## Change the movement

| Field | Meaning |
| --- | --- |
| `objects.hero.person.ground` | ID of a `terrain` object. Use a stationary tile. Its sampled triangle heights set the standing surface. Position the figure in XY, keep both objects upright and rotate only around Z. |
| `objects.hero.person.load_kg` | 0–35. Positive values add a backpack that rests on the jacket of any build, knee flexion and a compensating lean. The load also affects recovery. |
| `objects.hero.person.pushes` | Up to 16 entries such as `{"at":1.12,"impulse":[48,-12]}`. Time is in seconds. The horizontal impulse is in world X and Y, each −60 to 60 N·s. The upper body deflects, counterbalances and settles. |
| `objects.hero.person.coat` | 0–1. Zero keeps the short jacket. Greater values lengthen the hem. |
| `objects.hero.person.locks` | 0–1. A positive value adds tapered bundles to a swept cut or bun. Increase to lengthen. |
| `light.wind` | World XY velocity in m/s. Positive X blows toward +X. Animate this with a light track. It moves the hair and clothes of [sculptures and figures](SCULPTING.md#hair-and-clothes-that-move) too. |

Use the existing [route controls](CHARACTERS.md#direct-a-route) for distances, tempo and turns. The ground must extend under both shoes throughout the shot. A terrain tile spans −1 to 1 on each horizontal axis before scaling. Try a small Z scale and move the walker off the flat center line to see changes in foot pitch. Avoid combining terrain with stairs, a fixed incline or treadmill movement. The route endpoint in validation excludes the sampled terrain elevation. Inspect the actual soles for placement.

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
- Inspect `lag_degrees`, `joints.hair_tip` and `joints.coat_hem` mid-turn and after settling. `clearance_corrections` counts local adjustments to the hair and coat around the body. Review the image for remaining intersections.

The rig samples the rendered terrain mesh under each shoe and adjusts leg reach. It cannot find a safe route across cliffs or recover from an arbitrary fall. Pushes drive a bounded, damped response on the authored path. The center of mass uses approximate segment weights. The jacket and coat ride over the thighs and the locks avoid simplified head, shoulder and pack volumes. These controls do not solve general cloth, strand-to-strand or scene collisions.
