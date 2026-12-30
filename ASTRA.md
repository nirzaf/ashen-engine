# Astra 6.3 · The Tidal Engine

[Download 4K60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-4K60.mp4) · [Download 1080p60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-1080p60.mp4) · [Open the shot](examples/astra_tidal_engine.py) · [Studio reference](STUDIO.md)

A traveler walks toward an eclipse. A brass instrument catches the same light and opens a route through the ice belt. The eclipse returns behind the title. All five shots and the stereo score share a 17.5-second timeline. The final card pairs Astra 6.3 with “Made with Ashen Engine.”

## Render it on a Mac

Complete [setup](ONBOARDING.md) once. Review the [Python file](examples/astra_tidal_engine.py) before running it. The local CLI executes Python and compiles its Metal code. Use the local launcher for this script.

Run from the checkout root. Check that `ray_tracing` is true in the capability report. If the device lacks ray tracing, substitute `--lighting raster` on every draw. Reflections will differ.

```sh
./run.sh agent capabilities
./run.sh shot examples/astra_tidal_engine.py board --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
./run.sh shot examples/astra_tidal_engine.py preview --size hd --at 4.95 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
```

Open both returned files. The six board samples fall on either side of the instrument shot. Inspect it at 4.95 s. Check the dark opening and ending against the intended fades.

For the release settings, plan the job and then run the same command without `--dry-run`.

```sh
./run.sh shot examples/astra_tidal_engine.py render --size 4k --fps 60 --codec h264 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12 --dry-run
./run.sh shot examples/astra_tidal_engine.py render --size 4k --fps 60 --codec h264 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
```

In `plan` expect `internal` and `output` of `[3840,2160]`, `frames` of 1050 and `scene_samples` of 4200. Film combines four samples in linear light with a 144° shutter, 2 mm lens opening and focus on the camera target. The 60 fps figure describes playback. Rendering is offline.

Use the returned `file` for the scored MP4. Its take directory also holds a silent `film.mp4`, `shot.py` and `receipt.json`. To change only the soundtrack, follow [the scoring instructions](STUDIO.md#output). Run `./run.sh agent watch MOVIE` on the scored file. Open `look`, check `found` against the cuts and listen through the title.

## Edit the film

Copy the shot to a new file before changing it. Keep `build(s,t)`, the Metal branches and the [soundtrack](SOUND.md) aligned when changing a cut. All times are in seconds.

| Time | Preview at | Change here |
| --- | --- | --- |
| 0–3.5 | 1.2 | `shore` controls the pilot, camera and sequential runway lights. The `tidal` shader draws the eclipse, mountain ridges and rippled reflection. |
| 3.5–6.5 | 4.95 | `machine` sets the camera, metal rings and orbiting spheres. `index_ring` batches the dial markings. Tags 5 and 6 in `SURFACE` shade the metal and blue core. |
| 6.5–9.5 | 7.1 | `flakes` builds 2,600 pieces of ice with a fixed seed. The camera passes through that mesh in front of the `giant` shader. |
| 9.5–12.5 | 10.5 | `nursery` twists two colors of procedural noise into a spiral. Adjust `flight` to change the acceleration. |
| 12.5–17.5 | 15 | `tidal` brings back the eclipse. `POST` draws the wordmark, version and “Made with Ashen Engine” credit using `titleD`, `sixThree` and `creditGlyph`. These are custom curves, so changing the words requires new strokes. |

Metal traces secondary rays against scene triangles. The spiral and end card use just the sky and post shaders. A preview of either can report that there is no geometry to trace. For a separate example that also uses a diffuse bounce, see [Halo](examples/halo.json) with [Cinema](STUDIO.md#choosing-render-quality).

The shot selects `SOUNDTRACK = "astra"`. To hear the score alone, run `./run.sh agent sound 17.5 --soundtrack astra`. In the [arrangement](mac/studio/orchestra.py), `hush` lowers the sound before the reveal and `ride` sets the level over the film.

On [Linux OpenGL](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#quality), try `./run.sh shot examples/astra_tidal_engine.py preview --at 4.95 --quality high`. Linux translates the shader hooks and uses screen-space lighting. The [CUDA launcher](https://github.com/embwl0x/ashen-engine/blob/main/gpu/README.md) cannot run these hooks.
