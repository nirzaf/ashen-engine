# Astra 6.3 · The Tidal Engine

[Download 4K60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-4K60.mp4) · [Download 1080p60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-1080p60.mp4) · [Open the shot](examples/astra_tidal_engine.py) · [Studio reference](STUDIO.md)

A traveler walks toward an eclipse. A brass instrument catches the same light and opens a route through the ice belt. The eclipse returns behind the title. All five shots and the stereo score share a 17.5-second timeline. The final card pairs Astra 6.3 with “Made with Ashen Engine.”

## Render it on a Mac

Complete [setup](ONBOARDING.md) once. Review the [Python file](examples/astra_tidal_engine.py) before running it. The local CLI executes Python and compiles its Metal code. The MCP interface accepts data scenes only.

Run from the checkout root. Check for `ray_tracing` in the capability report.

```sh
./run.sh agent capabilities
./run.sh shot examples/astra_tidal_engine.py board --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
./run.sh shot examples/astra_tidal_engine.py preview --size hd --at 4.95 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
```

The board samples six evenly spaced times. The first and last frames fade to black. The instrument falls between board frames, so use the separate preview to see it. On a Mac without ray tracing, substitute `--lighting raster` on every draw. Reflections will differ.

For the release settings, plan the job and then run the same command without `--dry-run`.

```sh
./run.sh shot examples/astra_tidal_engine.py render --size 4k --fps 60 --codec h264 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12 --dry-run
./run.sh shot examples/astra_tidal_engine.py render --size 4k --fps 60 --codec h264 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
```

Expect `internal` and `output` of `[3840,2160]`, `frames` of 1050 and `scene_samples` of 4200. Film combines four samples in linear light with a 144° shutter, 2 mm lens opening and focus on the camera target. The 60 fps figure describes playback. Rendering is offline.

Use the returned `file` for the scored MP4. Its take directory also holds a silent `film.mp4`, `shot.py` and `receipt.json`. To change only the soundtrack, follow [the scoring instructions](STUDIO.md#output). The 1080p download is a downscale of the finished 4K movie.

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

The score builds from low strings into brass, choir-like tones and layered drums. The shot selects `SOUNDTRACK = "astra"`. To hear the score alone, run `./run.sh agent sound 17.5 --soundtrack astra`. The [engine arrangement](mac/studio/orchestra.py) uses `play` for harmony and timing, `drum` for hits and `passby` for moving effects. The `hush` envelope pulls the sound away just before the reveal. The `ride` curve sets the relative level of each scene. NumPy and SciPy synthesize the performance and stereo hall at 48 kHz. FFmpeg adds AAC audio while copying the original H.264 video stream.
