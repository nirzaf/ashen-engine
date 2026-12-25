# Direct a scene from a sentence

> Track the actor lifting a yellow mug, then cut to the opposite side for the close-up.

From the [installed engine](ONBOARDING.md), find a starting point, inspect the moment of the cut and check the [two angles](examples/reverse.json).

```sh
./run.sh agent describe
./run.sh agent describe camera focus
./run.sh agent inspect reverse --at 1.2
./run.sh agent board reverse --quality film --fps 24
```

To make a draft and widen just the second angle, send one request. Use the same fields without `action` in MCP's `ashen_render`.

```sh
printf '%s\n' '{"action":"render","scene":"reverse","size":"draft","fps":24,"quality":"film","patch":{"views":{"detail":{"fov":32}}}}' | ./run.sh agent call
```

For a revision, use the returned `revision` as the scene. Keep the delivery flags. If a track controls the property you want, change [one key by its second](STUDIO.md#edit-without-losing-a-take) or replace the whole track. A failed request reports `path` and `message`. Ask for one field with `./run.sh agent describe material transmission`, for example, then correct the patch against the last good revision. See [editing](STUDIO.md#edit-without-losing-a-take).

## Keep one clock across shots

Use a single set of objects, tracks and character seeds. Add this fragment to a scene longer than two seconds. The initial view comes from the required `camera`.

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
- `focus` is a distance in metres, a name such as `"hero"` or `"hero.left_hand"`, `"auto"` for whoever speaks or acts, or `false` to keep everything sharp. A scene with lens focus defaults to a 6 mm aperture and eight samples per frame, except with `--quality standard` or one subframe, which stay sharp. Unkeyed cameras without focus use the target distance. Use `--aperture 0` for a pinhole or a positive aperture with `--focus` to override focus for all views. Allow at least two subframes for blur.
- `breathing` changes focal length with camera focus. A value of 0.02 adds 2% at 1 m and 1% at 2 m. The effect stops increasing below 0.5 m. Breathing follows the scene distance, even when a render flag overrides the blur.
- Inspect `view`, `focus_m` and `framing` on each side. A null focus means the target. `agent frame` fits a single static camera from the selected angle and removes all cuts and view tracks in the new revision.

## Preserve detail on delivery

Use [Daybreak](examples/daybreak.json) for a one-second pan from rings and wire to a sky cut. Check capabilities before choosing HDR.

```sh
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --cue 0.5:chime:0.6
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec hdr --cue 0.5:chime:0.6
```

Compare adjacent frames at full size. Check the actual HDR file on a PQ display. A desktop thumbnail can misrepresent color. See [delivery formats](STUDIO.md#output) and [glass and light](OPTICS.md).

Meshes stay on the GPU for the whole film. Moving an object sends only its new position and material. If just the camera or sky moves, the shadow map and ray tracing structure are kept as well. A static JSON scene also skips preparing each pose. People, drops, moving emitters and object, material or sun direction tracks need a new pose each time. Inspect `plan.reuse_geometry`, `device.geometry_packs` and `device.geometry_reuses`. Use `--no-reuse` on a JSON render or `"reuse":false` for a comparison. Frame rate and shutter sampling stay the same.
