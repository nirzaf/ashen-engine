# Direct a scene from a sentence

> Track the actor lifting a yellow mug, then cut to the opposite side for the close-up.

From the [installed engine](ONBOARDING.md), find a starting point, inspect the moment of the cut and check the [two angles](examples/reverse.json).

```sh
./run.sh agent describe camera focus
./run.sh agent inspect reverse --at 1.2
./run.sh agent board reverse --quality film --fps 24
```

To make a draft and widen just the second angle, send one request. Use the same fields without `action` in MCP's `ashen_render`.

```sh
printf '%s\n' '{"action":"render","scene":"reverse","size":"draft","fps":24,"quality":"film","patch":{"views":{"detail":{"fov":32}}}}' | ./run.sh agent call
```

For a revision, use the returned `revision` as the scene. Keep the delivery flags. If a track controls the property you want, change [one key by its second](STUDIO.md#edit-without-losing-a-take) or replace the whole track. A failed request reports `path` and `message`. Ask for one field with `./run.sh agent describe material transmission`, for example, then correct the patch against the last good revision. See [editing](STUDIO.md#edit-without-losing-a-take).

## Camera flight

Give the camera a destination. It bends round things, banks into turns and keeps looking at `target`. For a moving subject, add its name, such as `"subject":"hero.head"`, inside `fly`.

```json
"camera":{"eye":[-11,-16,4.6],"target":[0,0,3.6],"fly":{"to":[6,-4,2.3]}}
```

In [Flight](examples/flight.json) the camera passes a moving pillar and reaches a mark at 1.5 seconds without stopping. Add `"via":[[1,-8,2.9]],"at":[1.5]` inside `fly`. In JSON give up to 32 places. Give one increasing scene time per place inside the cut, or leave out `at` for steady speed. Use `via` in place of an eye track. In a Python shot the same move is one line.

```python
s.fly((-11,-16,4.6), (6,-4,2.3), "moon", via=[(1,-8,2.9)], at=[1.5], fov=42)
```

### Fly through a city

In [Avenue](examples/avenue.json) the camera starts at car height and rises over the roofs. It looks for a way through before rounding the turns. A corner can hide the subject briefly. If a place is too close to a wall, copy the suggested coordinates into `eye`, `to` or the named entry in `via`.

```python
s.city(wet=True, height=57)
s.fly((0,-130,1.7), (22,-49,69), (0,34,18), via=[(0,-103,3)], fov=55)
```

Run `./run.sh agent inspect examples/avenue.json --at 1` for `flight` with speed, roll and `min_clearance_m`, the smallest sampled gap to an obstacle over the flight. Faster flights leave more room. Set `clearance` from 0.05 to 100 metres. `bank` runs from 0 for a level horizon to 2. It starts at 1.

The camera dodges arriving pieces, the finished building while it stands, then the fragments. Glass lets it see through. In [Orrery](examples/orrery.py) one flight sees the dial come together and the next sees it break. Give each Python flight its own cut. Use `focus="auto"` to keep the target sharp.

Read [found](STUDIO.md#find-a-sign-car-or-camera-stuck-in-a-building) for walls and hidden subjects. Check the board at the size and geometry you will draw. Inspect uses the base mesh and a finer cut can throw pieces farther. Boxes can close a narrow gap. A quick change, an entrance that depends on the view or a move in a shader can escape the checks.

## Keep one clock across shots

For cuts within one scene use one set of objects, tracks and character seeds. To join separate scenes use a [film list](FILMS.md#write-the-list). Add this fragment to a scene longer than two seconds. The initial view comes from the required `camera`.

```json
{
  "views":{"detail":{"eye":[-0.56,-1.13,1.39],"target":[0.12,-0.37,1.18],"fov":28,"focus":1.05}},
  "cuts":[{"at":1.2,"view":"detail"},{"at":2,"view":"camera"}],
  "ease":"smooth",
  "tracks":{"views.detail.focus":[[1.2,1.05],[2,0.72]]}
}
```

- Define up to 24 additional cameras with their own eye and target. List up to 128 cuts in increasing seconds, each before the end. Use `camera` to return to the main view. A cut selects the new view at its exact time. Shutter samples stay on the selected side of the cut.
- Key `camera.eye`, `camera.target`, `camera.fov` or `views.NAME.eye` and equivalents in absolute scene seconds. Motion and sound continue through cuts. Smooth easing slows to a stop at each key. Omit it for linear movement.
- `focus` is a distance in metres, a name such as `"hero"` or `"hero.left_hand"`, `"auto"` for speech keys or action in JSON (the camera target in Python), or `false` for no focus setting. If another view opens the lens for numeric focus, a view with `false` can still blur around the target. Numeric JSON focus normally opens the lens to 6 mm with eight samples. A named subject lets the scene choose the opening unless a distance is keyed in another view. Film normally takes 32 samples there, or [shares nearby frames](STUDIO.md#fast-motion). Plain Standard and one subframe stay sharp. Unkeyed cameras without focus use the target distance. Use `--aperture 0` for a pinhole or a positive aperture with `--focus` to override focus for all views. Allow at least two subframes for blur.
- `breathing` changes focal length with focus distance. It is ignored for a name or `"auto"`. A value of 0.02 adds 2% at 1 m and 1% at 2 m. The effect stops increasing below 0.5 m. Breathing follows the scene distance, even when a render flag overrides the blur.
- Inspect `view`, `focus_m` and `framing` on each side. A null focus means the target. `agent frame` fits a single static camera from the selected angle and removes all cuts and view tracks in the new revision. It keeps that view's named focus and breathing. A distance in metres gives way to the new target distance.

## Preserve detail on delivery

Use [Daybreak](examples/daybreak.json) for a one-second pan from rings and wire to a sky cut. HDR requires a Mac with HEVC encoding. Check `./run.sh agent capabilities` first. Use H.264 on Linux.

```sh
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --cue 0.5:chime:0.6
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec hdr --cue 0.5:chime:0.6
```

Compare adjacent frames at full size. Check the actual HDR file on a PQ display. A desktop thumbnail can misrepresent color. See [delivery formats](STUDIO.md#output) and [glass and light](OPTICS.md).

For a static JSON set check `plan.reuse_geometry`, `device.geometry_packs` and `device.geometry_reuses` where reported. Use `--no-reuse` on a JSON render or `"reuse":false` for a comparison. Finish with `./run.sh agent watch MOVIE` and inspect `look` and `found`.
