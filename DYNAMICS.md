# Drops, shallow water and wind

All examples use built-in geometry in metres. Start at the engine root after [Mac setup](ONBOARDING.md). The CLI, JSON requests and MCP share the same scene fields. Use `./run.sh agent schema` to check the installed controls.

## Drop a prop

[Keyfall](examples/keyfall.json) follows a 180 g brass key released 25.5 cm above a wood desk. Its initial velocity carries it across the surface. The camera follows the first impact and settles over the key.

```sh
./run.sh agent inspect examples/keyfall.json --at 0.34
./run.sh agent inspect examples/keyfall.json --at 1
./run.sh agent render examples/keyfall.json --size draft --fps 60 --impacts
```

The parameter `impacts` is a boolean on JSON movie requests. The cue times follow the drop automatically. Combine with music or omit the flag for silent video. Check `framing.key.drop` for the current phase, position, velocity, time of rest and each contact's time and normal impulse. `plan.sound.cues` in the render receipt lists the synthesized click and thump at each audible contact. They sound [from where the contact is in the picture](SOUND.md#follow-a-character), and quieter in a wide shot.

Set `drop` on an object in the scene. This fragment assumes a material named `brass` and an object named `desk`.

```json
{"shape":"key","material":"brass","position":[-0.096,-0.02,0.28],
 "drop":{"support":"desk","at":0.08,"mass":0.18,"velocity":[0.45,0.06,0],
         "restitution":0.31,"friction":0.062}}
```

| Field | Meaning |
| --- | --- |
| `support` | Required ID of a stationary, unrotated box. Its top face supports the drop. |
| `at` | Release time in seconds. Default 0. The object waits at its initial transform before release. |
| `velocity` | Initial XYZ velocity in m/s. Default zero. |
| `mass` | Kilograms, default 0.12. Changes the momentum transferred and impact sound level. Gravity accelerates all masses equally. |
| `restitution` | Fraction of normal speed retained on rebound, 0–0.85. Default 0.26. A rebound slower than 0.055 m/s settles onto the surface. |
| `friction` | Coulomb friction coefficient, 0.01–2. Default 0.4. Slows tangential motion on each hit and through the final slide. |

A `key`, `box`, `cylinder`, `sphere`, `ring`, `bottle`, `mug` or `carrier` can drop. Choose initial rotation and scale before the fall. The engine calculates the support height from the lowest transformed vertex. Each arc is evaluated directly at the requested time, including motion-blur samples. The model keeps orientation fixed and assumes a flat, sharp-edged support. The footprint must fit from first contact until it rests or the shot ends. Widen the support if the engine reports an edge crossing. Tumbling, rolling, other obstacles and body-to-body collisions are outside this model.

## Walk into shallow water

[Shallows](examples/shallows.json) links the same walker to concentric waves and droplets. Scrub just after a foot lands.

```sh
./run.sh agent preview examples/shallows.json --at 0.6
./run.sh agent board examples/shallows.json
./run.sh agent render examples/shallows.json --size draft --fps 24
```

Use a `pool` with its center at the waterline. The default patch spans 3 × 3 m. Set `light.reflection_z` to its height and give it a reflective material. Position a `spray` emitter at the same center, with the same scale. Set `casts_shadow` to false on both. Use a separate bright material for the droplets.

- **Automatic landings.** Set `"splashes":"hero"` on both emitters, using the ID of a character with a [route](CHARACTERS.md#direct-a-route). The solver locates the center of each planting foot. It accepts up to 64 landings inside the footprint, with the sole between 20 cm below the surface and 1 mm above it. Keep the emitter stationary. Use fixed character placement with a Z heading and a flat crossing. The emitter follows the authored route before terrain correction.
- **Directed splashes.** Alternatively set `"splashes":[{"at":0.4,"xy":[0.1,-0.2],"strength":1}]`. Use up to 32 events. XY offsets are metres from the emitter. Strength ranges from 0.05 to 2. One packet of waves expands at 0.8 m/s per event. Droplets follow gravity and drift with the wind. Up to three successive bursts overlap.
- **Wet fabric.** In JSON scenes, a pool darkens leather and fabric near and below its surface inside its footprint. The effect follows the current pose. It holds for people and pools in groups and copies. Copies of one person share their shoes, which look wet when every copy stands in water. It does not preserve wetness after leaving the water. The waves and spray are visual responses without buoyancy or fluid forces.

## Share a breeze

Set `light.wind` to an XY vector in metres per second. Positive X carries airborne particles toward +X. The same wind moves [hair and clothes](SCULPTING.md#hair-and-clothes-that-move). Use an `objects` entry for each effect and set `position`, material, `seed` and `count` as needed. Choose 1–4,000 elements per emitter, default 256. Keep the emitters aligned to the world. A low count is usually enough for a first board.

| Shape | Behaviour |
| --- | --- |
| `reeds` | Tapered strips rooted over a one-metre square. XY scale changes coverage. Z scale changes height. Gusts bend the tips downwind. |
| `dust` | Small moving specks over a scaled source volume. Try warm, slightly emissive grains in backlight. |
| `smoke` | A widening plume of rising particles. Use Film to smooth the dithered edges and a muted grey material. Scale enlarges the whole plume. It is mostly air, so it casts no shadow and shows in water but not in metal or glass. |
| `spray` | A pool's droplets, with wind drift increasing through each flight. |

For Python, set wind before adding effects. Explicit contact times let a shot coordinate water with custom geometry.

```python
DURATION = 2

def build(s, t):
    s.light(wind=(1.1, -0.16))
    s.camera((1.2, -1.3, 0.54), (0, 0, 0.1), 32)
    events = [dict(at=0.3, xy=[0, 0])]
    s.scene.reflection_z = 0
    s.add("pool", "#176375", reflection=0.85, shadow=False, splashes=events)
    s.add("spray", "#def8ff", count=360, shadow=False, splashes=events)
    s.add("reeds", "#78883e", (-0.65, 0.55, 0), count=150)
```
