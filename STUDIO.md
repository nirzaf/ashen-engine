# Ashen shot and agent reference

[Install on Mac](ONBOARDING.md) · [Feature index](FEATURES.md) · [Quality](#choosing-render-quality) · [Characters](CHARACTERS.md) · [Python](#python-shots) · [JSON edits](#data-edits-and-agent-tools) · [MCP](#connecting-an-mcp-client) · [Output](#output)

Tell the agent “Film a wet city street at dusk for five seconds with street sounds.” The agent can use the [Mac](ONBOARDING.md) or [Linux](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) engine. Run commands at its root. Relative paths start there. [Windows](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) has separate Core and Bridge kits.

## From a sentence to a movie

1. Run `./run.sh agent describe object city`. Save the returned `json` as `takes/idea.json`. For the street above set `duration` to `5`. For a moving camera try the [Python street shot](#draw-a-house-or-a-town). Use metres, Z up, front toward −Y, degrees and seconds. Names like `harbour` fill in settings. Copy a row with `./run.sh agent describe town harbour` and change any field.
2. Run `./run.sh agent board takes/idea.json`. Open `file`, check [found](#what-a-viewer-would-notice) and fix unintended problems. Use `./run.sh agent preview takes/idea.json --at 0 --size hd` to check detail.
3. Run `./run.sh agent render takes/idea.json --soundtrack effects` for 1080p60 with [street sound](SOUND.md). Repeat quality and fps on each draw. For a long draw add `--dry-run` first and check `plan.scene_samples`. For trusted Python replace `agent ACTION takes/idea.json` with `shot takes/idea.py ACTION`.
4. [Verify the take](#verify-a-take) and deliver the movie and editable source. For changes [resume the take](#edit-without-losing-a-take).

| The user wants | Start with |
| --- | --- |
| A town or a landscape | [Streets and shops](#draw-a-house-or-a-town) · [Land and falls](#land) · [Weather](#fire-water-and-weather) · [Flight](DIRECTING.md#camera-flight) |
| A talking person | [Mouth and voice](PERFORMANCE.md) · [Actions](CHARACTERS.md#deeds) |
| A thing from a file | [Picture](PICTURES.md) · [Model](MODELS.md) · [Whole scene or live link](CONNECT.md) · [Sculpt from scratch](SCULPTING.md) |
| Several shots | [Film list](FILMS.md) |
| A change in the Mac app | [Notes](#what-they-pointed-at) · [Bench](#mac-bench) |

## One JSON request

Send one UTF-8 JSON object to `./run.sh agent call` and close stdin. Read one result on stdout and progress on stderr. For `agent call` and MCP, `score` needs a take ID. Use `--clip` and `link --live` only on the command line.

```sh
./run.sh agent describe
./run.sh agent describe preview
./run.sh agent describe render soundtrack
printf '%s\n' '{"action":"preview","scene":"start"}' | ./run.sh agent call
```

For [a scored camera move](examples/lake.request.json), run `./run.sh agent call < examples/lake.request.json`. This request includes a small patch to the built-in scene, a Film render and a chime at 1.6 seconds.

- Pick any of the [19 tools](#all-19-tools). Drop the `ashen_` prefix for `action` and put the arguments beside it. Use `dry_run: true` on a render to inspect cost before exporting.
- Request size is limited to 1 MiB. As with MCP, pass a scene object, built-in name or saved revision. For [pictures](PICTURES.md) and [models](MODELS.md) see [which paths `bring` takes](#first-tool-calls). Use the ordinary CLI for scene files, audio clips or Python.
- Exit 0 means success. Open `file` for media and `receipt` for full settings. Reuse `revision` for scene edits and `take` for rescoring a movie. An error returns exit 1 and JSON with `error`, `path` and `message` from the agent command. Launcher failures during installation can occur before JSON is available.

## Choosing render quality

Run `./run.sh agent capabilities`. Linux OpenGL defaults to `--quality film`. Use `--quality high` to add screen-space occlusion, reflections and one diffuse bounce. Use `standard` for a single pass. See [sculpting on Linux](SCULPTING.md#sculpt-on-linux).

On Mac, use Film for a first board. Pass `--quality standard` for a single pass. The table gives Mac defaults. Traced effects require `ray_tracing`.

| Quality | Lighting | Internal dimensions | Default film |
| --- | --- | --- | --- |
| `film` (default) | Raster with traced lamp shadows, metal, glass and mirrors, 180° shutter and film finishing | Native | H.264 SDR |
| `standard` | Single scene sample and optional planar reflections | Native | H.264 SDR |
| `quick` | Ray reflections and 2 diffuse samples, 2× MSAA | 50% per axis, MetalFX spatial | H.264 SDR |
| `cinema` | 4 subframes with ray reflections and 8 diffuse samples each | Native | HEVC Main 10 HDR |
| `master` | 8 subframes with ray reflections and 24 diffuse samples each | Native | HEVC Main 10 HDR |
| `photo` | [All light along real paths](#light-like-a-photograph), 128 for each pixel, 180° shutter | Native | H.264 SDR |

Cinema and Master apply Film finishing with a 0° shutter for sharp motion. Add `--shutter 180` for motion blur. Use `--quality quick` for a fast lighting board or `--scale quality` for MetalFX at 75% per axis. Raster draws metal, clear glass and wet floors with what is really around them, on a Mac with ray tracing. Older GPUs show the sky and the lamps in them instead. Stills and boards are always SDR. On Mac the bitrate target tops out at 150 Mbps for H.264 and HDR, 90 Mbps for SDR HEVC. On Linux it is 80 Mbps for H.264 and 48 Mbps for HEVC. Actual file size depends on the scene and encoder.

### Light like a photograph

`--quality photo` follows light the way a camera receives it. Every pixel sends out paths that bounce from surface to surface until they find a lamp, the sun, the sky or something that glows. Soft shadows, light in corners, colour from a red wall on a white cup, glass and metal in each other all follow from that. Use it for a close hero shot, a still life or a room. It needs a Mac with ray tracing.

```sh
./run.sh shot takes/idea.py preview --size hd --at 1.5 --quality photo
./run.sh shot takes/idea.py preview --size full --at 1.5 --quality photo --paths 1024
```

- Light the shot with things that would light it in life. A closed room needs a window, a lamp or a glowing panel. Nothing else brightens it.
- Use `--paths` only when the lighting is `paths`. Photo chooses it by default. You can also set `--lighting paths` with any Mac preset. An explicit lighting choice overrides the preset.
- Choose 2 to 16384 paths per pixel, 128 by default. Ashen keeps the exact count and spreads any remainder over the first subframes. With 96 paths over 64 subframes, the first 32 subframes get two paths each and the rest get one each.
- The default is 64 subframes or the path count if smaller. Choose 2 to 128 subframes with at least one path per subframe. Leave out `--samples` or set it to 1.
- What noise is left gets cleaned. Four times as many paths take four times as long and leave about a third less error. Try 32 for a look and 1024 or more for a still to keep. Rough glass and rooms lit only by small glowing things need the most.
- At 1080p an M5 Max took 3.5 seconds a frame for a still life by a window and 2.2 for a room with two lamps. The picture was off by 2.7 and 1.0 of 255 from one with thousands of paths. For film, try a short shot at `--size hd` first.
- `agent film` drafts use plain Film for both `quality=photo` and `lighting=paths`. Only `--final` traces paths. The viewer also uses Film during an edit and returns to paths when you stop moving the control.
- Hair, fur, smoke, ponds and the sea are not lit along paths yet and look as they do with `--lighting reflections`. They still shade and colour what is around them. Light that solid glass would gather into a bright spot on the table stays an even shadow.

### Automatic geometry

Core and Studio automatically smooth transitions between shadow samples and filter specular highlights, surface grain and water ripples at the scale of a pixel. Cloud sampling increases toward the horizon. These changes use the existing presets and apply to the built-in shaders. Custom shader details still need their own filtering.

Studio refines built-in spheres and rings, rounds the edges of boxes and cylinders and shades curved surfaces with smooth normals. All presets enable this by default. Metal traces the refined mesh before any `MOVE` hook. Where the reflected direction changes rapidly, Metal can take eight rays per shaded point per subframe. A rough mirror can take up to 16.

For JSON and MCP, the engine estimates the largest projected size from camera and object key ranges. It picks one subdivision level per object or copy for the shot so a dolly move keeps the same mesh. For Python `s.add("box", ...)` and other named primitives, the internal render height sets the level. `s.swarm` cuts a named primitive as fine as `s.add` does while that adds at most 250,000 triangles to the swarm. With more copies it takes a simpler rounding, and a crowd of many thousands keeps the plain shape so it stays quick to draw. This rounding skips custom meshes, people, city batches, terrain and particles. Core and Bridge have separate geometry paths.

Read `receipt.geometry` for the first pose. `base_triangles` is the count before refinement, `refined` counts processed objects and `budget_limited` counts objects left at base detail. The 750,000 triangle budget counts a row’s base mesh once and the extra triangles for every copy. `triangles` counts triangles drawn or posed in `inspect`. Validation gives `budget_triangles`. For intentional flat facets or exact square edges, pass `--geometry original` on each draw or set `"geometry":"original"` in the MCP arguments.

### Film and focus

Use Film for fine geometry, particle fields, procedural skies, fast camera moves and reflective highlights. It samples different positions in the pixel and across the shutter. Metal combines the samples in linear light, diffuses bright highlights at several scales and adds bounded local contrast. SDR output gets a soft highlight roll-off and fine dither. The `POST` hook runs once at the frame timestamp so screen titles stay sharp. Its `image` input contains linear light.

For a close-up, try [Escapement](examples/escapement.py). The camera moves its target along the sight line to bring different parts of the dial into focus.

```sh
./run.sh shot examples/escapement.py board --quality film --aperture 4 --fps 60
./run.sh shot examples/escapement.py preview --quality film --at 1.5 --size hd --aperture 4 --subframes 12
./run.sh shot examples/escapement.py render --quality film --size 4k --fps 60 --aperture 4 --subframes 12
```

For JSON and MCP, use the same controls. To plan a 4K60 shot, call `ashen_render` with

```json
{"scene":"halo","quality":"film","size":"4k","fps":60,"shutter":180,"dry_run":true}
```

Check `plan.frames` (180 output frames) and `plan.scene_samples` (720 shutter samples here). Four subframes at 60 fps and 180° cover a 1/120-second exposure. Samples stay inside the shot. Animation must be a function of time. In a Python shot, list the seconds of its cuts as `CUTS = [2, 4.5]` so that motion blur never mixes two views. `--shutter 0` keeps spatial sampling and freezes motion.

For sharp focus throughout, use `--aperture 0`. With several subframes, a camera with `focus` in the scene or shot opens the lens by itself. Start with 4 mm for tabletop scenes. Reduce the aperture or increase subframes if blurred points split into visible copies. Screen-space graphics drawn directly from `in.ndc` have no depth. On a ray tracing Mac, Film already traces lamps, metal and glass. For bounced light in scenes without daylight or lamps, use `--quality film --lighting gi --gi-samples 4`. In GI each extra subframe repeats the ray work. For a native GI shot with the Film finish and a faster shutter, try `--quality master --subframes 4 --shutter 90`.

### A 4K60 shot

This example takes [Halo](examples/halo.json) from composition to a shareable movie on a Mac with ray tracing and MetalFX. For a trusted Python shot, replace `agent ACTION halo` with `shot FILE.py ACTION`.

```sh
./run.sh agent board halo --fps 60 --quality quick
./run.sh agent preview halo --at 1.5 --size 4k --quality cinema
./run.sh agent render halo --quality cinema --size 4k --fps 60 --codec h264 --dry-run
```

Inspect the board for motion and the full-size PNG for detail. For this shot, expect both `plan.internal` and `plan.output` to be `[3840,2160]`, with 720 scene draws for 180 H.264 SDR frames. Repeat the last command without `--dry-run` to export. For more samples, switch to `--quality master` on the preview, plan and final render.

### Which arguments go where?

| Action | Action-specific flags | Result |
| --- | --- | --- |
| `inspect` | `--at`, `--size` | Projected bounds, how much of each object shows and [what a viewer would notice](#what-a-viewer-would-notice), without drawing |
| `frame` (JSON only) | `--at`, required `--subject`, `--fill` from 0.05 to 1 (default 0.75), `--dry-run` | Static camera revision |
| `preview` | `--at`, `--size`, `--fps` | One PNG, or [several and a sheet](#look-at-several-moments-at-once). FPS sets shutter timing. While you look for a place or a pose, `--size draft` is several times quicker. |
| `board` | `--size`, `--fps` | JPEG with six frames, draft by default |
| `render` | `--size`, `--fps`, `--codec`, `--no-reuse`, [sound](SOUND.md) | Movie |

Use seconds for `--at`. It defaults to 0. `preview` also takes a list of them. For JSON scenes, `--patch` applies edits before the action. For a render, `--no-reuse` (`"reuse":false`) rebuilds static geometry on each pose. Only `preview`, `board` and `render` take the quality options below. MCP uses the same rules with field names such as `at` and `fps`.

### Look at several moments at once

Give `preview` up to 12 times in seconds, separated by commas. Times that round to the same four decimal places share a still. The scene is made ready once, so this takes far less time than a preview for each.

```sh
./run.sh agent preview halo --at 0.5,1.5,2.75
./run.sh shot examples/meadow.py preview --at 0,2,4.5
```

`file` is one sheet with the second written on every picture. `stills` lists the full-size PNG of each second with its brightness. For MCP pass `at` as an array, as in `{"scene":"halo","at":[0.5,1.5,2.75]}`. The thumbnail is then the sheet.

### Check a shot without a picture

```sh
./run.sh shot examples/meadow.py preview --at 0,4.5 --dry-run
```

On Mac even a render plan needs a Metal device. To check without drawing, run `./run.sh agent validate start` for JSON. For Python, read the shot and its local imports first. Run `./run.sh agent validate takes/idea.py`. Read `checked`, any `found` and `estimate.assumes` before `./run.sh shot takes/idea.py board`.

A dry run of `preview` or `board` builds every moment it would draw, compiles the shader hooks and stops there. It answers with the error, or with `moments`. Each lists `objects`, `copies` and `triangles` at that second and names the five `heaviest`. Names come from `name=` in Python, so give one to whatever is large. A dry run of `render` gives the plan without a movie. It can still call Python `build` to find cuts, light or sound cues.

### When something fails

The answer is one JSON object with `error`, `path` and `message`. If the first frame cannot be built, `validate` gives the error directly. If the shot stops later, it gives the time and keeps the field's `path` when known.

An error in a Python shot can also have these fields.

| Field | Meaning |
| --- | --- |
| `file`, `line`, `code` | Where it went wrong, also when that is in a module the shot imports |
| `chain` | The way there from the shot, a line for each call. Left out when there is just one |
| `at` | The second that was being built |
| `use` | How to call the method of `s` on that line |
| `hook`, `hook_line` | For [custom Metal](#custom-metal), which string and which line of it. `file` and `line` say where that text is written, when it is found in one place |

### What a viewer would notice

`validate` lists the times it examined in `checked`, including track keys and action times. `inspect`, `preview` and `board` sample up to 48 moments. In `found` read `what`, `fix` and `at` (seconds).

```json
{"what": "hero's face is hidden behind pillar from 1.2 to 2.0 s.", "fix": "Move the camera or pillar.", "at": 1.6}
```

Check hidden faces and hands, cut-off heads, tiny or missing subjects, feet above or below the floor, cameras inside walls or below ground, and a hammer or other striker that reaches the place of its `blow` from inside or behind the surface. A movie render notes such a striker in its receipt, so `watch` names it too. A shot that fails partway through can also give a time to inspect. Keep deliberate effects.

#### Find a sign, car or camera stuck in a building

Run `./run.sh agent validate examples/lanterns.json`, then `./run.sh agent inspect examples/lanterns.json --at 1` with the reported second. For trusted Python use `./run.sh shot examples/arcade.py inspect --at 1`. Read `found[].what` and `fix`. Move the named sign along the wall (`across`), up a floor (`storey`) or farther out (`out`). For a car, change the position or the track that drives it. For a buried object use [land.at](#land). Check again from the film camera.

Ashen samples visible signs, letters and pictures against nearby solids and placed objects against towns. It skips small or offscreen details, passing traffic and backs of signs. This can miss overlaps. Open the board even when `found` is absent.

`inspect` also returns `seen` for the time in `--at`: the share of each object's part in the frame that is `visible`, what it is mostly `hidden_by`, and the same for a person's head and hands. A head or hand that is outside the frame is left out.

The check sees through materials with `transmission` above 0.3, sparks, smoke, dust, spray, pools and waves. Pictures with clear parts, places made from a picture and surfaces with a nonzero `tag` in a shot with a `MATERIAL` or `MOVE` hook are taken as see-through too. It does not judge light, color, words on the picture or blur. Brief faults can slip through. Read `looked` if it missed a cut or stopped early. Names from `s.add` make its sentences easier to read.

### Compare two versions

```sh
./run.sh agent watch NEW --beside EARLIER --at 1.2,2.5
./run.sh agent watch NEW --beside EARLIER --crop 320 110 320 320 --span 1 2.5
```

`look` shows the same moments of both side by side, up to 12, or six across the movie without `--at`. `--crop` takes left, top, width and height in pixels of the movie and adds a `detail` sheet and full-size PNG files in `crops`. `--span` takes a start and a length up to 12 seconds and makes a short copy with its sound. All of them work without `--beside` too. The difference in the answer says how much changed, not which one is better.

### What they pointed at

On the Mac, `./run.sh app` follows live work. Use `./run.sh show PATH` for a take, movie, scene or folder. Use `./run.sh show still.png "Street at dusk"` to leave a labelled picture for the app even when it is closed. Run `./run.sh agent listen` in the background while the user watches. It waits across this checkout and its worktrees. Use `--wait 0` to poll or `--wait 600` to wait up to ten minutes for a note.

Read every entry of `person_watching` on ordinary replies too. A note goes to one reader. Start listening again after each reply from `listen`. Read `says`, `file`, `spot` and, when present, `at`. Open `seen` if present for the marked picture. Respect `thing`, `hand` (edits) and `view` (where the user looked from). Check `on` for hits. A plain movie can have no scene to query.

Ask about a spot with a take ID, film name or file. Use fractions across and down from the top left. Try the fourth lamp in [Bays](examples/bays.json).

```sh
./run.sh agent preview examples/bays.json --size draft
./run.sh agent point TAKE .68 .45
./run.sh agent point TAKE .68 .45 --at .5 --to .5 .45
```

The first hit is `bay.3.light`. Follow its `change` to `$.objects.bay.objects.light.material` or to `only_this`, `$.objects.bay.except.3.objects.light.material`, to [change just that copy](#copies-and-groups). Python gives the file and line that put it there. Check `tracks`, `camera_tracks` and `cut` before editing. `world` and `distance` are metres, `box` the left, top, right and bottom of the part in the frame. Sky has no distance.

For a movie give seconds. Read `shot`, `shot_at` and `scene_at` for a film. On a board or watch sheet point into the whole picture. `cell` counts from one in reading order, movie `frame` from zero. A second spot answers under `there`. To cover a patch use `--area '[[0.6,0.3],[0.8,0.3],[0.8,0.6],[0.6,0.6]]'`. It samples inside the outline and puts the largest shares first. Give 3 to 128 points. Keep all spots in one frame of a sheet. A click in the Mac app sends one spot.

MCP uses `ashen_inspect` with `{"take":"TAKE","spot":[0.68,0.45],"at":0.5}` and optional `to` or `area`. Use the CLI for files and Python. Read up to three hits through glass or smoke. These are the surfaces at that instant, before blur, reflection, refraction or custom shaders. If the scene is missing or changed, read `why`. A town can give a street address and a crowd can name one walker. Ordinary replies allow 1.8 seconds for names, `listen` allows 60. On timeout repeat `point` with the original time and spot. Use `seen` to check whether the user changed the view.

### Mac bench

The user can press ⌘E to edit and ⌘S to keep a new still with its source. The agent can use the same bench through `./run.sh closer` on Mac. Send one JSON object per line on stdin and read one reply per line. To list a scene’s objects try

```sh
printf '%s\n' '{"take":"examples","scene":"examples/start.json","at":0,"do":"things"}' | ./run.sh closer
```

For a movie take use its folder name for `NAME`. Keep the process open for successive requests.

```jsonl
{"take":"takes/NAME","at":0,"do":"things"}
{"take":"takes/NAME","at":0,"do":"pick","spot":[0.5,0.5]}
{"take":"takes/NAME","at":0,"do":"fields","name":"camera"}
```

- `things` lists names and the camera `view`. To expand a group send its `name` and a zero-based `from` while `more` is true. `pick` gives the name at a spot. Ask `fields` for that name to get paths, values, units and choices.
- For a film use its folder as `take` and the movie path as `media`. Choose a time inside one scene, clear of fades, titles and blends.
- Send the returned `shot` with the full [hand](#change-a-shot-by-name) on each edit. For example add `"hand":{"camera":{"fov":40}}`. To preview, omit `do` and supply `"box":[0,0,1,1],"size":[960,540],"out":"takes/check.jpg"` with a fresh path. The box gives left, top, width and height as fractions.
- To save, send `"do":"keep"` with the same take, time, shot and hand. Set a unique `id` (1 to 80 letters, digits, underscores or dashes) and reuse it on retry. Avoid `turn`, the name of the lock file. The reply gives the new `take` and editable `file`. A temporary `view` stays out of the saved camera. Render the source for a movie.
- Check `no` or `why`. If `asks` lists Python files, review them and let the user approve them in the app. If `other` is true, get the right shot before applying edits.

### Overrides and planning

The presets and sample defaults below are for Mac. On Linux use `standard`, `film` or `high` and omit `--scale`. On Linux `reflections` and `gi` work in screen space and use one edge sample. `gi` adds a diffuse bounce with four samples by default. Raster defaults to four, or one at draft size or from 12 subframes up.

| CLI flag | MCP field | Values |
| --- | --- | --- |
| `--quality` | `quality` | `film`, `standard`, `quick`, `cinema`, `master`, `photo` |
| `--geometry` | `geometry` | `auto` (default) or `original` to preserve the base mesh |
| `--subframes` | `subframes` | 1–128 shutter samples per output frame. Film normally uses 4. A positive `--aperture` normally gives 8. For scene focus see [directing](DIRECTING.md#keep-one-clock-across-shots). For daylight or lamps see [fast motion](#fast-motion). |
| `--shutter` | `shutter` | 0–360 degrees, or a speed such as `1/1200` second. Positive values need at least two subframes. Film, Photo and Linux High use 180°. The other presets use 0°. |
| `--aperture` | `aperture` | 0–150 mm opening diameter. Without it a camera with `focus` chooses its own, and 0 keeps everything sharp. Positive values need at least two subframes. |
| `--focus` | `focus` | 0.001–10,000 metres along the camera axis. Requires an open aperture. Defaults to target distance. |
| `--bloom` | `bloom` | 0–1 highlight diffusion. Film uses 0.085. Cinema and Master use 0.075, Photo 0.06. |
| `--detail` | `detail` | 0–1 local contrast. Film uses 0.16. Cinema and Master use 0.12, Photo 0.08. |
| `--lighting` | `lighting` | `raster`, `reflections`, `gi`, `paths` |
| `--gi-samples` | `gi_samples` | 1 to 64 diffuse rays with `gi` only |
| `--paths` | `paths` | 2 to 16384 per pixel with `lighting=paths` (the default for `photo`). Default 128. [How they split across subframes](#light-like-a-photograph). |
| `--scale` | `scale` | `native`, `quality` (75%), `performance` (50%) |
| `--exposure` | `exposure` | −6 to +6 stops |
| `--samples` | `samples` | 1, 2 or 4 samples along edges. With `lighting=paths` always 1, even on Quick. Otherwise Quick uses 2. Other Mac presets start at 4, or 1 at draft size or above 8 subframes. Metal Film can adjust this. Check `plan.samples`. |
| `--timings` | `timings` | Mac `render` only. Says which second of the shot took longest and why. The receipt has every second under `timings`. The first one includes starting up. |
| `--lifelike` | `lifelike` | Linux OpenGL only. Add light through skin, shading inside hair and sky colour on sculpted people. Off by default. |
| `--dry-run` | `dry_run` | Set to true for a plan on preview, board or render, to [check a shot without a picture](#check-a-shot-without-a-picture), or to check an edit or a reframe without saving it |

Explicit flags override the preset. Adding any of the six Film controls to another preset enables Film finishing while retaining the chosen lighting, scale and codec. MSAA covers triangle edges within a draw. Subframes sample movement. Repeat quality settings on each draw. Scene revisions store the scene independently of render options. A dry run returns a plan without saving a take or revision. Treat every Python dry run as running the shot. The actual render checks the requested encoder.

The Metal renderer requires macOS 13 or later. MetalFX spatial scaling also requires a compatible GPU. Ray modes require Metal ray tracing in render passes. The hardware HEVC probe checks availability at 1080p. The final profile and size must also be supported. The engine reports an error when a requested mode is unavailable. Check `suggested_render` from the capability report for alternatives.

### Fast motion

Try `s.light(time=16.5)` or `"light":{"time":16.5}`. Film on a ray tracing Mac draws [one view per movie frame](examples/sidewalk.py). It lights each frame once and carries what it shows to the frames around it, up to nine in the same cut or five at draft size. Motion blur, an open lens and smooth edges come from those. Lamps also enable this. Leave both `--samples` and `--subframes` unset to share frames. Next to a cut it takes more frames from the side it is on. Quick shadows, reflections and falling water can still soften. `./run.sh agent watch MOVIE` names a single frame that is unlike its neighbours. For fast spokes or fine rain try `--subframes 32 --samples 1` to draw each exposure on its own.

A still takes 32 looks inside one shutter, or 8 at draft size. The receipt gives the count in `plan.subframes` and for a movie the frames kept on each side in `plan.neighbours`.

With a custom `MOVE` hook or a shader that drops samples using `clear`, the visible shape changes during the shutter. Each sample gets a full draw. This also applies without surface lighting or with ray modes. Metal can blend poses across those draws. A JSON key, jump, spin or change of geometry can cost a pose per sample. Above eight samples see `posed_per_sample` in the receipt. Very short movements in Python can slip between poses.

A crowd that changes from frame to frame stays fast when every copy has a number of its own. Give `ids` when rows can move or disappear. Otherwise the row number will do. For copies that start over somewhere else, give `born` the second each one began or its round number. Keep that value fixed until the next start. One number works if all start together. Pass the swarm itself to parts or trails with the same rows.

```python
near = np.flatnonzero(np.linalg.norm(places-eye, axis=1) < 300)
s.swarm("box", places[near], name="houses", ids=near, shadow=False, traced=False)
p = road(way % 300)
cars = s.swarm("box", p, name="cars", born=np.floor(way/300), shadow=False)
s.swarm("sphere", p+[0,0,1], scale=.08, name="lights", born=cars, emission=3)
```

When one thing breaks into many, give the pieces a different name. In [Sunburst](examples/sunburst.py), `name="sun"` gives way to `name="spray"` at half a second. Only the frame of the swap needs a pose per sample. The droplets keep their `ids` as they fall away.

For [custom Metal](#custom-metal), work out in Python what is the same for the whole picture, such as how hard a drum still rings. A loop over 300 beats in a hook took 90% of the time of one film.

### Several renders at once

A single draw can use all free cores. Ashen shares work within a shot and across jobs. On Mac, draws take turns on the GPU. You can ask for several films at once. Another one begins as soon as there is free memory for it beside the others. Until then it waits its turn and says so, in `machine.waited` of the receipt too. Previews and boards skip this queue. A Python shot must give the same result for each `t` even when frames arrive out of order. Avoid counters and other changing globals.

For a Mac shot that shares neighbouring views, `device.temporal_looks` counts the views actually drawn, `temporal_reuses` counts views served from memory, and `temporal_starts` counts exposures that had no views in memory. Cuts, a new renderer or a graphics restart can start a fresh window. The separate `acceleration_builds` counter includes updates to a changed ray tracing scene.

In a receipt, `machine.cores` gives average CPU cores used, `helpers` the peak helper count across all stages, and `frame_helpers` the peak assigned to the frame queue alongside the main process. When available, `chip` is the fraction of time the GPU had work.

Ashen can distribute camera surveys, scene construction and independent frames across the available cores. A cut can start on another renderer without sharing views across it. Within a continuous shot using neighbouring views, another renderer joins when the GPU has room for the repeated views and at least eight exposure windows fit in the run. At nine views per frame that means 72 frames or more. The run length adapts to available memory. At 97% measured GPU occupancy or above, even a new cut waits for an existing renderer. A renderer can still take a returned frame that blocks delivery. CPU helpers can keep working on scene construction. On Mac, the encoder receives frames in order after parallel conversion of large images. Ashen sets aside a tenth of the machine's memory when it estimates how much is free. When memory gets short Ashen drops cached data, then uses fewer helpers. A busy GPU can limit export speed even when CPU cores are free.

### What the renderer computes

On a ray tracing Mac the camera pass rasterizes triangles. Reflections trace secondary rays on metal and reflective surfaces. GI adds one diffuse bounce with a depth and color filter. Sun shadows use up to six shadow maps, fine near the camera and wide far away, as soft as `softness` makes the sun. Lamp shadows are traced. Thin reflected details can shimmer, and low sample counts can show noise.

Secondary rays see Core materials, emission and the environment gradient. They do not re-run custom shaders. A procedural sky alone has no triangles to trace. `shadow=False` in Python excludes an object from the sun shadow map. In JSON use `casts_shadow`.

## Python shots

Run `./run.sh agent describe object bottle` for its dimensions, defaults and a framed shot in `json` and `python`. Use `./run.sh agent describe s.camera,s.light,s.floor` for several calls at once. Save just the scene you want. The same flags work on both paths.

For an original shot, save this as `takes/light.py` after setup.

```python
DURATION = 4
ASPECT = "wide"

def build(s, t):
    s.camera((2-4*s.u, -8+2*s.u, 1.8), (0, 0, 1.4), 36)
    s.light(time=17.5, clouds=.35)
    s.water()
    s.add("sphere", "#267798", (0,0,1.4), .82, name="planet", tag=1)
    s.add("ring", "#ffc275", (0,0,1.4), 1.23, (67,15,40*t), metallic=.9)

SURFACE = """
if (tag == 1.) rgb += float3(.12,.6,1.) * pow(1.-saturate(dot(n,v)),3.);
"""
```

```sh
./run.sh shot takes/light.py board
./run.sh shot takes/light.py --at 2
./run.sh shot takes/light.py render --size 4k --fps 60
```

### Change a shot by name

Add a table called `HAND` to change what stands in a shot without touching the code that puts it there. This one goes with the shot above.

```python
HAND = {"planet": {"color": "#c0392b"}, "item2": {"emission": 3}, "light": {"time": 19}, "camera": {"fov": 50}}
```

Each row lies over the named arguments of that call before it runs, so it takes every field the call takes. A row inside a row is merged, as in `{"town": {"air": {"fog": 1}}}`. A name is what `name=` says, or `camera`, `light` and `world`. A thing without a name is `item` and the number of things that stood there before it, so the ring above is `item2`. The parts of a car or of single letters count too, and lamps count from `lamp0`. `"tube-1, tube-2"` changes two at once and `"tube-*"` every name that begins so. The row that names fewer things wins. Something you called `light` yourself is `objects.light`. `"crowd.12"` is one person and `"town.arcade+2"` one house, and `False` takes either away. What `HAND` sets stays still where the script moves it. An unknown name or field gives an error with the nearest one. `./run.sh agent describe HAND` tells the same.

The Mac app writes this table when the user changes a take there and keeps it. Use the new editable source in `takes/`. When Python needs files beside it, Keep puts the source with those files in the take folder. A tuple stays a tuple. If a key appears twice, Keep changes the last entry, the one Python reads. Comments and numbers left alone keep their spelling. If the table is put together by code, the app says so and leaves the shot alone. A JSON scene has the changes in its own fields instead.

Review Python before running it, including during a dry run. A trusted script can also come from stdin with `./run.sh shot - board`. Python has the same access as the launching user. The Mac app draws a Python take again for a closer look only when that very file already ran on this Mac, and so did every file it imports from its own folder or below. Otherwise it enlarges the picture. A shot can `import` a Python file that lies beside it. In a saved script, use `from pathlib import Path` and `Path(__file__).resolve().parent` to find adjacent assets. A take saves the script with the files it has read from its own folder, so it can be drawn and [changed](MAC.md#open-a-film-and-change-it) again when that folder is gone. What lies anywhere else stays there. Python revision hashes identify the source and cannot be passed as JSON scene IDs.

Compute motion from time so a single preview matches the same instant in a film. Build static meshes once at module scope. Seed procedural details consistently. For frame `i` starting at zero, use `t = i / fps`. Inspect the last exported sample at `(frames - 1) / fps` using the planned frame count.

| Call or field | Meaning |
| --- | --- |
| `DURATION`, `ASPECT` | Defaults are 4 seconds and wide. Give more than 0 and at most 3,600 seconds. Portrait and square are available as `"portrait"` and `"square"`. |
| `CUTS` | Camera jumps cut automatically. Give seconds such as `[2, 4.5]` for scene changes with a fixed camera or views shorter than a quarter second. |
| `build(s,t)` | Build a frame at second `t`. `s.u` runs from 0 to 1 over `s.duration` seconds. `s.scene` gives Core access and `s.view` the camera. |
| `s.camera(eye,target=(0,0,0),fov=45,near=None,far=250,*,focus=None,roll=0,on=None)`, `s.orbit(radius,azimuth,elevation=15,target=(0,0,0),fov=45)` | Metres, Z up, angles in degrees, vertical FOV. The camera faces the origin by default. Positive `roll` leans right. For `focus` give metres, `"auto"` for the target, a point, what `s.add` or `s.person` returned, or a name such as `"hero"` or `"hero.left_hand"`. `False` keeps everything sharp. In Python and JSON the near plane starts at 3% of the target distance up to 8 cm and comes closer for nearby objects. Set `near` in metres to hold it there. The default `far` extends for large scenes. Set `far` to a value other than 250 to cut it off there. |
| `s.fly(eye,to,subject,*,via=(),at=None,clearance=None,bank=1,fov=45,focus=None)` | [Fly around obstacles](DIRECTING.md#camera-flight) keeping a name or point in view. Give waypoints in `via` and their seconds in `at`. |
| `s.light(direction,power,color,ambient,fog,horizon,zenith,clouds,stars,wind,area_position,area_radius,air,softness,*,time,sun,real,haze,like,bodies,layers,ground,aurora,water,exposure,panels)` | [Daylight](#daylight) sets the sky and air. Direction points toward the sun. Give the sun and sky linear RGB values (0 to 8 in JSON) or hex colors in Python. Stars and cloud cover run from 0 to 1. Clouds also take a name or row. The disk in the sky takes the color of the light, so a pale blue light with a power under 1 is a moon. `air` is dust that shows [beams of light](#lamps). `softness` is the sun’s radius in degrees, .27 like the real one. `wind` moves [particles and reeds](DYNAMICS.md#share-a-breeze). `s.breeze(heading,scale)` gives local wind or `None` in calm air. Positive `area_radius` replaces the sun with a [round lamp](OPTICS.md) at `area_position`. |
| `s.add(shape,color="#ffffff",pos=(0,0,0),scale=1,rot=(0,0,0),*,name=None,roughness=.55,...)` | Supply a Core Mesh or a shape name. Give a hex color or use [`made`](#what-things-are-made-of). Scale is scalar or XYZ. Rotate about X then Y then Z. Returns the Core instance. |
| `s.crowd(400, path=[[-75,0],[75,0]], width=11)` | [Crowds](CHARACTERS.md#crowds) on a path, in an area or at places you give. |
| `s.measured("wave", physique="athlete")` | Set [hand, foot and gaze targets](CHARACTERS.md#measured-bodies) on a measured body. |
| `s.person(motion="walk", name="hero")` | Dress and direct one person. [Character controls and movement](CHARACTERS.md) |
| `s.bring(figure,pos=(0,0,0),do=(),*,pose=None,life=1,lit=False,heading=0,scale=1,...)` | Add a [figure from pictures](PICTURES.md) by name. Use the JSON moves and pose, `heading` in degrees and `coarse=True` for fewer triangles. |
| `s.model(model,pos=(0,0,0),clip=None,*,shapes=None,pose=None,heading=0,scale=1,...)` | Add a [model](MODELS.md) by its name, or by the path of its `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` file. Takes `clip`, `shapes`, `pose`, `heading` and `scale`. N positions make a crowd. Returns its parts by name, each with the places of its `joints`. |
| `s.place(place,pos=(0,0,0),only=None,*,without=(),life=1,blinks=None,...)` | Add a [picture turned into a place](PICTURES.md#a-whole-picture-as-a-place) by its name. `only` takes one thing or a list out of it, `without` leaves some out, `life` from 0 to 1 sets how much it moves and `blinks` lists seconds. The same place can stand in a shot more than once. |
| `s.sculpt(sculpture,pos=(0,0,0),do=(),*,wear=None,pose=None,life=None,face=None,shapes=None,heading=0,scale=1,...)` | Add a [sculpture](SCULPTING.md) by its name, or straight from a dictionary of parts. Takes `do`, `pose`, `life`, `heading` and `scale` like `s.bring`. Use `face` for speech and expression, `shapes` for named blends from 0 to 1. A second one of the same name becomes `cup-2` unless you give it a `name`. |
| `s.text("ASHEN",pos=(0,0,0),size=1,font="Helvetica Neue Bold",*,depth=.12,...)` | Stand [solid letters](#letters-and-pictures) in the scene in any font on the computer. |
| `s.picture("poster.png",pos=(0,0,0),width=1,glow=0,*,corner=0,...)` | Stand a [picture](#letters-and-pictures) in the scene as a print, a cut-out logo or a screen. A movie plays. |
| `s.title("ASHEN","bottom left",.05,opacity=1)` | Lay [words on the finished picture](FILMS.md#titles). |
| `s.mesh(vertices,faces,color,...)` | Indexed triangles with zero-based indices. Use [Core constructors](Ashen%20Core/API.md#constructors-and-limits) for custom smooth normals, revolved profiles, prisms and other reusable meshes. |
| `s.plant("oak",pos,age=s.u)` · `s.cover(thing,on="land")` | [Grow a tree or cover a hillside](#plants-and-cover). Give cover one placed thing, its name or its parts. |
| `s.swarm(shape,positions,rotation=None,scale=1,color="#ffffff",*,emission=0,...)` | Draw one mesh thousands of times from NumPy arrays. Positions are N×3. Rotation can be N×3×3 (`turns(axis, angle)` from `studio.swarm` makes them, with angles in radians). Scale is a number, a tuple `(x, y, z)` for all copies, or an array with a number or XYZ for each. Color and emission can vary per copy too, colors are then linear RGB. The other material options are those of `s.add`, one value for all copies. `data` hands [numbers of your own](#numbers-for-each-copy) to the hooks. Copies with `shadow=False` are skipped when they are outside the frame, unless a `MOVE` hook could bring them in. When copies come and go, give `ids`, a whole number of its own for each, so that [fast motion stays fast](#fast-motion). Python only. |
| `s.volume(kind=None,pos=(0,0,0),size=1,...)` | GPU fire, smoke, steam, dust, ground fog or waterfall. [Fire, water and weather](#fire-water-and-weather). |
| `s.water(kind=None,z=None,...)`, `s.float(obj,sink=True,velocity=None)` | GPU ocean, shore surf, lake or river waves that part around rocks, plus floating objects. [Fire, water and weather](#fire-water-and-weather). |
| `s.weather(kind=None,amount=None,...)` | GPU 3D rain, snow, lightning, puddles and wet glass, sharing `s.world()`. [Fire, water and weather](#fire-water-and-weather). |
| `s.lamp(pos,color="#ffd2a0",power=1,radius=.03,to=None,aim=None,spread=60,air=1,show=False,*,on=None,name=None)` | [Light the scene](#lamps) from a glowing ball, from a tube that ends at `to`, or from a spotlight pointed at `aim`. Positions and radius in metres. For more than 64 see [lamps](#lamps). A larger radius gives softer shadows. `show=True` adds the bulb itself. |
| `s.floor(color=None,z=0,size=120,*,name="floor",**look)` | A level square 120 metres across, top at zero. Change `z`, `size` or the finish. For a landing use `s.add("key", pos=(0,0,1), drop={"support":"floor"})`. [The last step](examples/last_step.py) uses both `--impacts` and `--footsteps`. |
| `s.box()`, `s.sphere()`, `s.ring()`, `s.cylinder()` | As in `s.add`, starting with color. |
| `s.city(seed=4, wet=True)` | [A city in metres](#city), with moving traffic. |
| `s.water(z=0,size=120,roughness=.55)` | A flat reflective floor. With daylight, a world or plant cover, plain `s.water()` can make waves. Use `s.water("lake")` to ask for them. Keep one reflection height per shot. |
| `SOUNDTRACK` | Optional preset name or [mix dictionary](SOUND.md). For example, `SOUNDTRACK = "astra"`. |
| `score(t)` | Optional NumPy function receiving a vector of absolute sample times at 48 kHz in blocks of up to one second. Return mono or N×2 stereo in −1 to 1. Without other audio settings the movie gets it as AAC and its picture stays untouched. |

Shapes include `sphere` and `ring` of radius 1, a unit `box` and `cylinder` that stand on their position, a two-metre `terrain` or `city` tile, where `terrain` is a valley that rises toward x = −1 and x = 1 and ends in steep sides, and ballistic `sparks`. In Python `s.add("cube", (1,0,0))` puts a box at that point. `ball` also works for `sphere`. In JSON use `box` and `sphere`.

Set `tube` on rings, `count` on cities or sparks, and `seed` on procedural shapes. What stands after `*` in the table goes by its name, as in `roll=15`. Material options include `metallic`, `roughness`, `grain`, `reflection`, `emission`, `transmission`, `thickness`, `brush` and `shadow`. Pass `traced=False` to keep an object out of reflections, bounced light and traced shadows. Traced geometry that stands still is prepared once, so leaving out small moving parts saves time on every frame. Give subjects a `name` for inspection and a numeric `tag` to distinguish surfaces in Metal.

### What things are made of

Write `{"made":"granite","top":"snow"}` in a material. Color tints it. Try [three wishes](examples/matter.py). Everyday words such as `marble`, `asphalt`, `oak`, `denim` or `brass` work as they are. A word nobody has a row for is drawn as the nearest one, and `stood_in` in the answer says which and how to change it. Something that fits inside one brick, stone or board has no joints.

```python
s.add("box", made="granite")
s.sphere(made={"like":"granite","wish":"darker and polished"})
s.box(made={"piece":"oxide","metal":.8,"patina":.6})
s.add(mesh, made={"piece":"photo.jpg","across":1.2})
```

Run `./run.sh agent describe made granite` for the whole row, `describe material made` for the fields. Give a square view of the surface and its width in metres. Ashen evens the light and guesses height from brightness. Blend in another name or piece with `{"like":"granite","mix":"basalt","share":0.3}`.

`lay` is `free` for soil, `along` to keep the grain, `laid` for pieces in rows or `heap` for loose pieces, no two of a shape. `unit` is the size of a piece in metres, `round` from 0 to 1 how far it bulges and `shift` how far each row moves on. So `{"like":"cobble","unit":[0.38,0.19],"moss":0.25}` is a dry stone wall, `{"like":"leather","lay":"heap","round":0.5}` a hide of pads and `logs` or `bamboo` rows of poles. Try `{"piece":"cast","lay":"laid","unit":[0.3,0.2],"joint":0.012}`. Pick the `grout` by name and its `mortar` color in hex. Set `angle` in degrees or `range` to 1 to see the same grain at several sizes. World wet, snow and years reach into hollows. Track `materials.wall.wear` from 0 to 1 to age a wall. Keep `made`, `top` and `color` fixed in JSON.

From close by a surface goes on into the small things it is made of, down to about a twentieth of a millimetre: pores along the grain of oak, air holes in concrete, fibres in cloth. Pieces and photos without a row of their own carry on what they are like, and a photo of something green goes on into leaves. Things longer than twice their width lie every way where the piece has no grain, unless `stray` says more. Say more with `cells`, the width and length of one in millimetres. `dense` from 0 to 1 is how much of the face they take, `deep` how many millimetres they sink in, or stand out when below zero, and `stray` the degrees from one layer to the next. Try `{"like":"concrete","cells":[2,2],"dense":0.1,"deep":1}`. The fine detail fades away with distance. Rough metals keep more of the light that falls on them, even from afar.

Set `crystal` in metres. For rain trails, bare patches and blue-green copper try `stain`, `peel` and `patina` from 0 to 1. Try `"wish":"sun bleached and salty"` or `"wish":"less rough, more moss"`. Use `rise=-1` to wet or burn from below, 1 from above. The change crosses local Z zero. For examples ask for copper, weave, peach, wax, clay, frost or oil with `describe made`.

Or give two to four hex `colors` as in [The amber fault](examples/fault.py). The first two mix, the third picks out veins and the last lights the cracks. Use `scale` to spread them apart. Relief moves vertices on refined ground, nearby single solids and the bark of a single tree. Copies, town walls and clothes keep their own mesh. On a sphere a photo folds back over the far half. Traced reflections and bounces see the underlying Core material.

### City

Put `{"shape":"city","material":"stone","seed":4,"wet":true}` in objects, or write `s.city(seed=4, wet=True)`. Use any material name from your scene. The buildings keep their colours. Try `./run.sh agent board metropolis` for [a drive at night](examples/metropolis.json).

Street centres run along x = 0 and y = 0, measured from the city’s position. Look from `[0,-46,2.1]` to `[0,0,6]` at 38 degrees. At the default width (`size` 720) the next street is 70.4 metres away. The skyline reaches about 190 metres (`height`).

Count blocks from the middle, east first, then north. Skip zero on both axes on the usual grid. A grid 76 to under 136 metres wide has just `0,0`. With `square` true and `size` at least 196, the middle block starts as open paving. Change just the addresses you name.

```python
town = s.city(seed=8, blocks={"-1,1":"park", "1,1":"empty"})
middle, width = town.block("1,1")
s.building(middle, height=58, seed=3, build=1.62)
s.car(town.lane("north",-16,outer=True), "#d61016", along=[town.lane("north",30,outer=True)])
```

A car is `car`, `taxi`, `hatch`, `sports`, `suv`, `estate`, `saloon`, `van` or `bus`, each a row of numbers in metres. Change any of them for a car of your own. Doors, glass, lamps and wheels follow the new shape, and close by it is cut more finely.

```python
s.car(kind={"like":"saloon", "length":5.3, "height":1.28, "bonnet":[.8,.9], "bright":1})
s.car((3,0,0), "#e8e4d8", kind={"like":"van", "length":5.8, "height":2.5, "panes":3, "posts":[-1.6,-.4,.6]})
```

See `agent describe car sports` for every field. In a town a stream takes them too, such as `flow=[{"like":"car","car":["saloon","estate"]}]`. In JSON it is `"shape":"car","kind":{…}`.

Choose `park`, `square` for paving, `empty` for bare ground, `houses`, `offices` or `towers`. Or give fields as in `{"kind":"offices","height":40,"style":"stone","color":"#ac9072","seed":7}`. Run `./run.sh agent inspect examples/aurora-drive.json` for street centres, pitch, lane and pavement offsets and the middle and free width of each named block. Stand on the pavement at `town.corner("1,1","sw")`. Use sw, se, nw or ne. Give `lane` a direction, metres along the street and optionally the street centre across it. With a central square it defaults to the first street east or north. `town.plan()` gives the same numbers as inspect.

In [Aurora Drive](examples/aurora-drive.json) a `building` rises on the empty block. It takes `build`, `break`, groups and copies. Give height, width and depth in metres or leave them to the style. Add a sign with [text](#letters-and-pictures). Drive a `car` with [along](#ways-to-move) on its position. Its lane stays clear for the shot. Both shapes take their own `color`.

Set `traffic` and `people` from 0 to 2. Leave them out for streets that fill with the hour and the shops. `bustle` runs from 0 to 4. Walkers pass on the right and make room at corners. A low or dim sun lights the rooms and shop signs. Rain fills a road from its low places. Put `wet` in the world from 0 to 1, such as `s.world(hour=20,wet=.4)`. At .15 the asphalt is dark, at .45 lights and signs draw streaks on it, and near 1 water stands in the ruts, the gutter and wherever the road has sunk. `snow` leaves tracks in it and snow on the bare branches. The city uses the default fog more sparingly and takes the mirror plane at street level if it is free.

Give the city its own object outside groups. In JSON one of `town`, `size`, `height`, `traffic`, `people`, `bustle`, `wet`, `snow`, `square` or `blocks` asks for this city. A plain `{"shape":"city","material":"stone"}`, also with `scale` and `count`, stays the two-metre tile of towers it always was. See `agent describe object city` or `agent describe s.city`.

In Python build the land first. `s.city(town="harbour")` uses the last land. For `ground` pass a land, its name or a function of x and y. In JSON name the land explicitly with `"town":{"like":"harbour","ground":"hills"}` so Ashen builds `hills` first. A town centred at sea looks for a level shore. Check `moved` in the reply and receipt for the shift.

#### Draw a house or a town

For a moving street shot adapt [Arcade](examples/arcade.py). Save this as `takes/street.py` and run `./run.sh shot takes/street.py board` after review.

```python
DURATION = 5

def build(s, t):
    s.camera((1.5,-39+2.6*t,1.68), (5.8,-28+2.6*t,3.65), 49)
    s.world(hour=19.2, wet=1, haze=.23)
    s.city(town="neon", seed=8)
```

For a harbour call `land = s.land("fjord")` before `s.city(town="harbour")`. For eye level add the camera height to `land.at(x,y)["height"]` on [land](#land). Check [walls and signs](#find-a-sign-car-or-camera-stuck-in-a-building) before filming.

Write `s.building(style="timber")` or `s.city(town="village")`. In JSON put the same `style` on a building or `town` on a city. Try [Lanterns](examples/lanterns.json). Run `./run.sh agent describe building timber`, `describe town village`, `describe town.streets` for one field, `describe part window`, `describe roof hip` or `describe block park`. Paste the returned `row` or change just one thing with `{"like":"timber","roof":"thatch"}`. The names are in `describe object building` and `describe object city`.

##### Shops and signs

Try [the night arcade](examples/arcade.py) with `s.world(hour=19,wet=1)` and `s.city(town="neon")`. Give the town, plot or building style `rooms=["shop",{"like":"flat","hours":[18,2]}]`. Start at the street. The last use repeats upstairs. Set `bays={"0":"stair"}` in a room to change the first bay on each wall. Try `describe room flat` or make a use with `{"bay":3,"light":"#ffd260","parts":["slot","vent"]}`. Give `rooms=[]` for the building's own parts alone.

Try `s.city(town={"like":"neon","rooms":[["tea","books"],"flat"]})`. Each address takes one of the choices on that floor. A shop is one tenant with one sign and one room, however many windows it takes. Its row says what it sells: `{"name":"MASKS","goods":[["mask","wall"],["mask","shelf"]]}`. Each of the `goods` is a ware, how it lies and how many to a window. It can lie in the `window`, on a `shelf`, `table`, `counter`, `wall` or `floor`, or be `hung`. Run `./run.sh agent describe room masks`, `describe ware mask` or `describe laid shelf` to copy one. Put your own mesh by its name in place of the ware, or draw it with `turned`, `cut`, `boxes` and `tubes` as in [Copper](examples/copper.json). A row may also take `wide` in windows, `people`, `hours`, `light`, `bright`, `walls`, `ink` for the neon and `tubes` to draw it. Without tubes the neon draws the first ware. A mesh of your own keeps its colour. A shop with only a name, such as `{"name":"KITES"}`, gets boxes, parcels, folded things and a till. Give `inside` to choose others. In a street your shops are mixed with homes, closed shops and other trades. Set `"only":true` in the town for nothing but yours. Closed shops let their shutters down, and `"hours":[]` closes one for good. Try [Mask Street](examples/masks.py).

At night windows, signs and lamps light the street automatically. If a sign stays blank, check stderr. When a font cannot draw the letters, Ashen keeps the lit board. Try a font that covers the text. Give `sign` for the wall and `blade` for a choice of hanging signs. Set `neon=1` in the town to hang one every time. A turn of 90 puts letters and tubes on both faces. In [Copper](examples/copper.json) each line of tubing has a `fault` chance of going dark.

Set `trade`, `density`, `technology`, `neon`, `climate` (heat) and `law` from 0 to 1. For more money upstairs try `wealth=.2,above=1`. A room part can take `chance={"technology":1,"age":.5}` to multiply technology by the square root of age. Try `need` for little money or `freedom` for little regulation. A part puts `plant` or `steam` at [across, out, up] like a board. Use `"ground":true` on a part that needs pavement under it. Give a room `stock=[["planter"],["bench"],[]]` to choose what each tenant puts outside. The `gallery` chance favours balconies in dense streets with few restrictions or many signs.

##### Draw a street and its houses

Set the camera before the town so it can choose detail for the view.

```python
s.camera((-32,1,3), (0,5,4), 52)
house = dict(storeys=[3.8,3], wall="plaster", roof="hip", parts=["window","door","shutter"])
lane = dict(style=house, width=4, trees="birch", streets={"mill":[[-36,0],[0,5],[36,-2]]})
s.floor(made="stone")
s.city(town=lane, blocks={"mill+1":{"name":"inn","style":"timber"}})
```

Give `footprint` as XY corners in metres around the building's position, first edge first, counterclockwise. A rectangle starts at the front, facing −Y. Or give `curve` as the number of sides of an oval. Add a `court` as a share of the outline or another outline. `storeys` takes heights in metres or a count. `setbacks={"2":.7}` pulls the third floor in to 70%. `lift` raises the house on posts. `height` fits the whole building including the roof. Draw a roof from eave to ridge with `roof=[[0,1],[.7,.8],[1,0]]`. Each pair gives shares of `rise` and radius. Add a third number for a different radius front to back. `eaves` is the overhang in metres.

Walk [Guild Lane](examples/guild.py) with `./run.sh shot examples/guild.py board`. Set `reveal` in metres to sink the glass and door into the wall. In a part, `cut=[.5,.25,.8]` takes half the bay from a quarter to four fifths of the floor height. Boards with zero or negative out sit inside the cut. A centred pane can give the cut by itself. Draw a moulding with `profile=[[.9,0],[.95,.12],[1,.12]]` in height shares and metres out.

Set `lay=[.24,.19]` for tile width and exposed height in metres, `[.56,0]` for standing seams or `[]` for a plain roof. Use `courses=[.52,.23]` to lay a wall. Give `chimney` as a chance from 0 to 1. Nearby straight roof slopes have lips. Smaller joints, moss and worn surfaces come from Metal. The town redraws detail in steps as the camera travels or zooms. Put the camera first in Python.

Set `wall`, `frame` and `tiles` to any [made](#what-things-are-made-of) including a palette. Tint them with `color`, `trim` and `cap`. Try `age`, `broken`, `grown` or all three together with `abandoned`, from 0 to 1. Brick, stone and glass use the same parts. Try `{"like":"brick","years":24,"parts":["shop","shade","window","cornice"]}`. Change their repeating bays with `{"like":"glass","front":{"floor":4,"bay":3,"opening":[0.8,0.6]}}`. Floor and bay are metres. Opening is the share across and up. Set `shops=false` to leave out the shop floor.

Try [Shopfront](examples/shopfront.json) or `s.building(style="timber", sign=[{"like":"blade","text":"茶"}], stack=["shed"])`. Put either list on a building, style, town or plot. Use `describe sign blade`, `describe part shop` or `describe stack bridge`. Each addition is a building on the roof unless you give `offset` in local XYZ metres from the foot. Try `stack=[{"like":"bridge","offset":[0,-9,4],"depth":12}]`. Give `turn` in degrees, `chance`, or `repeat` with an XYZ `step`.

Hang a sign on a `side` and `storey` or set `roof=true`. Measure `across` from the wall centre, `out`, `width`, `height` and `depth` in metres. Give `up` as a share of the floor height, `turn` in degrees. Repeat with `rhythm` in bays and `chance`. Set `text`, `font`, `color`, `back` and `glow` or give a `picture` file, even a movie with `start` in seconds and `speed`. Set `bulbs` to their spacing or draw `tubes` as lines of across and up pairs in metres from the centre. A part can carry its own signs. A building's list replaces them. Each copy carries its signs and their lights with it. A movie plays at the same time on all copies.

`bay` is the desired width in metres. The bays share the face evenly. Try `{"like":"balcony","side":0,"storey":1,"rhythm":2,"chance":0.7}`. Side, storey and `at` (bay) count from zero. Or use `"at":"middle"`. Give an earlier mesh by name with `{"object":"crest","size":1,"up":0.8,"out":0.15}`. It takes the shape centred and scaled to that longest side in metres. Give it a `color`. To draw a part, give `boards`. Each row is centre across from the bay middle, out from the wall, up from the sill of the floor, then width, depth and height. Across and up use shares of the bay and floor. Out and depth are metres. A seventh entry can be a colour, an eighth the lean in degrees. For round things add `turned`. Each row gives across, out, base height share, colour and a section of height and radius pairs in metres. Add a colour to a point to tint the band below it. Give a profile `sag` in metres to hang cloth.

##### Grow a town around roads, work and water

Try [the climb from a bath house](examples/spring_road.py) or [a harbour without land](examples/harbour.py). Ask `agent describe town` for names or `agent describe town mine` for a row. Write `town={"like":"mine","trades":["IRON","SALT"]}` to name shops in your own words, or give whole rows as above. A `hall` takes a building style by the strongest draw.

```python
s.city(town=dict(hall="barn",trades=["IRON","NETS"],reasons={"forge":[0,0],"quay":{"at":[[-40,-20],[40,-16]],"weight":2}},
                 gates={"pass":[0,100]},style="timber",population=220))
```

Give each reason a point or a line in XY metres. Trips share paths and wear wider streets. Use `ruler` from 0 for footpaths to 1 for a grid, `pitch` in metres or `spokes=7` for a star. Give the land an `incline` in X and Y, `relief` in metres, `fields` in hex or one `soil` colour. Or give `ground` a mesh name or a Python function of x and y returning height. Raise the cost of `slope`, `altitude` or `damp` near `water`. Keep clear of a circle with `avoid=[[20,0,8]]`.

Stand on [a hillside](examples/hillside.py) with `s.city(town={"like":"hill","bank":"meadow"})`. Lanes narrow where they pass at different heights. The upper walk holds the bank with stone. Roads out of town weigh distance against climbing, earthworks and water. On a land they are cut into the bank and stand on fill, cross on a bridge only where the ground drops more than five metres below them, and end at a barn or where they meet another road. They are gravel, and tarmac where `motor` is above `.6`. Set `grade=.08` for eight metres of climb per hundred along the road. The default is .14. Give `bank` a ground name or write `{"made":"earth","pieces":[{"plant":"fern","density":2}]}`. Density is per square metre. Named terrain keeps its material. Try `bank={"like":"shore","detail":1.4}` near water. Use `pieces=[]` for bare soil. For a whole layer with furrows use [farmland](#plants-and-cover).

Try `s.city(town="block")` for one block at `0,0`. On flat ground its roads stand at zero. To put a valley round it write `s.city(town=dict(like="block",ground=lambda x,y: .28*max(0,abs(x)-60)))`. Use `describe town block` for the row.

Track `objects.place.town.years` from 5 to 400 on a city named place with `"town":{"like":"hill"}`. Streets come first. `population` allows a home per four people. Give `homes` directly for a farm or block. More `wealth` builds higher and renews sooner. Set `periods={"80":"brick","206":"glass"}` for new work, `corner` and `back` for special styles, `roofs` and `caps` for shapes and colours. Give `yard` in metres and `parking=true` for spaces and bins. Replace a street by name in `streets`. Paint nearby plots with `through=[{"line":[[-38,0],[38,0]],"set":{"style":"adobe"}}]`. Edits in `blocks` take precedence.

Give a town one `style` or a list to mix. Set `spacing` in metres or `plots` per side. Give `streets` by name in XY or XYZ. Looking along the points, `mill+` is the left bank, `mill-` the right. Use `sides=[1]` for the left alone. Change one plot with `mill+0`. On the traffic grid use `1,1/0`. A click gives the address. On named streets, `inspect` gives the layout and house details under `cities.NAME.blocks`. Try `./run.sh agent describe town.grade` for a field and its units.

Without points, use `rows` parallel streets, `radial` spokes, `winding` metres of bend or `terrace` metres of rise per row. Generated streets start at `0`. Give `ground` the name of an earlier terrain or mesh with a single upper surface. The street cuts the ground and sets level footings. Give `extend` in metres past the last plot, `water` as the level of a water surface you added and `edge=["barn",""]` to mix barns and gaps into the ends. At the waterline `shore=["pier","",""]` leaves gaps between jetties. Give your own styles or `[]` to keep the street unchanged. Set `width`, `kerb` in metres, `paving` in hex, `lamps`, `trams` or `canal` to true and `trees` to a plant name or its settings. On named streets and rows, `years=40` weathers the frontage and paving. Try `years=0` for new or `years=-40` for forty years empty. Negative years turn off lights and let trees through the road. People thin out over twelve years unless you set `people` yourself. Use `s.cover` on the surrounding ground with the town in `away`.

No two neighbours are the same house. Each plot has its own width, owner, money and year, and from these follow storeys, wall, colour, windows, balconies, roof, wear and what was changed since. The town's style is the middle of it. Push it with one number, `s.city(town={"like":"neon","variation":1})` for no two alike or `0` for one builder. Say what became of one house with `blocks={"arcade-4":{"years":70,"wealth":.1}}`, or name its `style` and it is built exactly so. `town.house("arcade-4")` tells what stands there. Its `at` gives the outline, the depth, the height of the roof and the middle of each wall, so you can fix something to it. Walls are called `street`, `back`, `left` and `right` as somebody in the street sees the house, or by the compass, as in `sign=[{"like":"wall","side":"northwest","text":"HOTEL"}]`. Now and then a plot holds something else, chosen from `gaps`, by itself a parking deck, a shrine or steps. Give `gaps=[]` for none. `extent` says how far a town is built, as a radius in metres or as an outline, so `town={"like":"city","extent":45}` is a block and its street without a list of empty plots. `towers` is the share of plots that carry a tower, and `skyline` how much a town shows above the street, as lines of light, large signs and things on its roofs. The neon town has both by itself. Say them when you draw its streets yourself. Name `lights` or `rooftop` to choose them, for the town or for one house. A house in the way of the camera is built lower or left out for the whole film. Start from [Neighbours](examples/neighbours.py).

##### Walkers and traffic

Streets fill by themselves. Some people are on their way home, as many as the hour sends out. The rest come for the shops that are open, so a street of bars is crowded at ten in the evening and empty at five in the morning. A trade says so with `hours`, `people` for its guests and `linger` for those who stand before its door. See `agent describe room bar`. Cars, bicycles, scooters, a taxi and vans that unload come with them, each only where the street is wide enough. `motor` in the town says how many of them have an engine. `s.city(bustle=2)` makes all of it twice as full and `bustle=0` empties it. Set `people` or `traffic` to fix one of them whatever the hour. Start from [Nightlife](examples/nightlife.py).

Try `walkers={"who":"winter"}` in the town to choose who walks. To choose what drives as well, give the town `flow="cart"`, `flow={"like":"boat","street":"mill","speed":2}` or a list. Use negative speed to reverse, `across` in metres to the left and `gap` for spacing. Traffic sets density. Later streams wait for earlier ones at crossings. Tight queues can still overlap. A flow of your own replaces the usual traffic. Add `seats=[[0,-0.24,0.4,180]]` for a rider in local XYZ and degrees. Choose a `who` as for a crowd.

Try `agent describe flow bicycle` or `flow tram`. Forward is +Y. Park with `flow={"like":"bicycle","speed":0,"seats":[],"pedals":[],"across":-3.6}`. With a rider, `pedals=[0,.33,.16,4]` gives crank Y, height, radius and travel per turn in metres. The height of the seat is then the top of the saddle and `hold=[.16,1.04]` is Y and height of the handlebar. Boxes take colour (or pane or lamp), centre X and Y, width, depth, bottom and top. Add `shells` as a colour and rings of height, Y, width and length from the bottom up, for rounded bodies such as `flow scooter`. A shell coloured `paint` takes one of `paint=["#a33c33","#2f5d62"]` for each vehicle. Add `wheels` as X, Y and radius with the width of a fat tyre after them, `tubes` as lines of XYZ points and `hull` as an XY outline. For the grid use `agent describe building skyline`. Each tier picks from `styles` below a height in metres or a ratio of height to longest side (`slim`). The first match wins.

### Letters and pictures

```python
s.text("ASHEN", (0, 0, .5), 1, font="Futura Bold", depth=.2, bevel=.03, color="#d8b06a", metallic=1, roughness=.2)
s.picture("poster.png", (2, 0, 0), 1.2, corner=.03)
s.picture("screen.png", (-2, 0, 0), 1.6, depth=.03, glow=1)
```

Both stand upright and face -y, toward a camera placed there. Turn them with `heading` or `rot`.

- **Letters** are closed solid meshes. `pos` is on the baseline and `size` is the height of a capital in metres. `depth`, `bevel` and `spacing` are shares of that height. `\n` starts a line, and `line` sets how far down in font sizes. `align` is `left`, `center` or `right`. The rest is what `s.add` takes.
- **Fonts** go by the name you know, such as `Didot Bold`, `Menlo` or `SF Pro Heavy`. On Mac an unknown name is an error. Linux suggests close names or falls back to another font. When a font lacks a letter, such as Japanese in Futura, another font on the computer supplies that letter. If no font supplies an outline, use a picture.
- **One letter at a time**: `letters=True` returns a list with an object for each letter, already in place, with its own middle as its origin. Change `position` and `transform` to fly them in. [Titles](examples/titles.py) does this, then passes a light over the metal.
- **Pictures** take a PNG or JPEG path, an MP4, MOV or M4V movie, a Pillow image or a uint8 array of RGB or RGBA. A movie plays from its second `start` at `speed`, again and again. Movie frames are scaled down to at most 1,920 pixels on the longer side. `pos` is the middle of the lower edge. `width`, `height`, `corner` and `depth` are metres, and the height follows from the picture. The corner radius can be up to half the shorter side. Clear parts are see-through. A picture with clear parts is one flat sheet, seen from both sides.
- **`glow`** goes from 0, a print lit by the scene, to 1, a screen about as bright as the picture itself. Higher blooms. Add `--lighting gi` for its light to fall on the room.
- Text and pictures that stay the same are built and uploaded once. Drawing into the same array sends it again, so you can also paint a screen yourself.

JSON scenes have the shapes `text` and `picture` with the settings beside them. Use `position` in metres and `rotation` in degrees instead of Python’s `pos`, `heading` and `rot`. Use Python for `letters`, `start` and `speed`. The material colors text. Animate `objects.ID.glow` with a track. Run `./run.sh agent describe object text` or `picture` for details.

```json
"title": {"shape": "text", "text": "ASHEN", "font": "Futura Bold", "size": 0.8, "material": "gold"},
"screen": {"shape": "picture", "picture": "screen.png", "width": 1.6, "glow": 1, "material": "gold"}
```

A movie path plays there too, from its start and again and again.

Picture paths are read on the command line only. Relative paths start at the checkout root. MCP and `agent call` can draw and edit a revision saved by `./run.sh agent edit`, but cannot name a new file.

### Swarms and cloth

[Standard](examples/standard.py) places 4,000 stones as one swarm and hangs a simulated banner over them.

```sh
./run.sh shot examples/standard.py render --quality film --subframes 24 --size hd --fps 60
```

`studio.cloth` runs on CPU. Get points and quads from `sheet(width, height, columns, rows)` or `surface_nets(field, low, high, step)` at field value zero. `subdivide(quads, count)` gives one smoothing matrix and finer quads. Join points with `links, give = weave(points, quads)`. `Cloth(points, links, give=give, faces=triangles(quads)).record(seconds, wind=...)` returns a function of time. `Fabric(quads, len(points), rounds=2, thickness=.003).mesh(points, color, roughness=.85, metallic=0)` makes a smooth two-sided mesh. Give thickness in metres and color as hex or linear RGB. `freedom` per point runs from 0 pinned to 1 free. Keep tapered bodies `[ax, ay, az, radius, bx, by, bz, radius]` in row order. Wind, pins and bodies can vary with time.

Start without crossings. `Cloth(..., faces=..., apart=.004, rub=0)` asks for 4 mm between layers. `rub` sets thread friction up to .25. In `step`, `seat` takes `[nx,ny,nz,room]` per point for the outward normal and travel past the pin in metres. `skin=` takes the triangles of a closed body, counterclockwise from outside. Give `step(..., skin=points)` or `record(..., skin=...)` its points at each moment. `away` is the gap in metres (default .003), `slide` the friction. Check `cloth.left` for unresolved contacts. Skip costly layer checks where nothing folds. For elastic, mark hem points in `band` and pass both results of `give, snug = rib(links, give, band)` to `Cloth` by name. Run `./run.sh agent describe studio.cloth` for a short banner. Swarms and cloth are for Python shots. In JSON use [`copies`](#copies-and-groups). Swarms also draw on [Linux and CUDA](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#what-differs-from-the-mac). Cloth on Linux needs a [C++ compiler](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#cloth-and-strands).

### Custom Metal

The six optional strings use Metal 3.0 without lambdas. On Mac, `clear` in `MATERIAL` or `SURFACE`, or `discard_fragment` in a hook, changes how depth is drawn. [Linux OpenGL](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#shots-agent-scenes-and-core) translates a subset to GLSL. Give a hook its own GLSL version with a name such as `GLSL_MOVE`. See [First Light](examples/observatory.py) for a moving camera, custom geometry, shader hooks and music, or [Meadow](examples/meadow.py) for wind in `MOVE`.

| String | Available inputs and output |
| --- | --- |
| `COMMON` | Shared Metal Shading Language helpers. `coreGrain(float3)` and `studioHash(float3)` are available. |
| `SKY` | Write `sky` using the world-space `ray` and time `t`. |
| `MOVE` | Bend or shift a mesh on the GPU before it is drawn. Change `at` in world space, and `normal`, `albedo` or `emission` if needed. On Metal use `worldPoint(local)`, `worldDirection(delta)` for a scaled offset without translation and `worldNormal(n)` for a unit normal. Read `local` (the mesh’s own coordinates), `tag`, `data`, `t` and `view`. It runs for each vertex and each motion sample. Shadows and traced rays use the unmoved mesh. What throws a shadow is also lit and shaded as if it had not moved, so give something that travels far `shadow=False` or a new position in `build`. With this hook every copy of a swarm is drawn, also outside the frame, since it may move in. |
| `MATERIAL` | Change a surface before light falls on it: `base` (linear color), `n`, `roughness`, `metalness` and `emission`. Set `clear` from 0 to 1 to let that share of the light behind come through. Set `unlit = true` to show `base` as it is and trace nothing, which suits glows, screens and holograms. Read `p`, `v`, `in.local`, `tag`, `data` and `t`. The surface then glows with `emission` times `base` on top, also when it is `unlit`, so set `emission = 0.f` where `base` is all it should show. Traced secondary hits use the material passed to `s.add`. |
| `SURFACE` | Write `rgb` after lighting and reflections. With Photo (`lighting=paths`), `rgb` changes only the light a traced surface emits. Scattered light is added later. Use Film to change the finished colour. Use world position `p`, normal `n`, direction to camera `v`, `light`, `tag`, `data` and `t`. `in.local` is the position in the mesh's own coordinates, for detail that moves with an object. Set `clear` here too when it depends on the light. Set `mark` from 0 to 1 to hand `POST` a clean mask of the surface. It runs in the raster mirror pass. Traced secondary hits use Core materials. |
| `POST` | Write `color` in the final Metal pass with top-left `uv`, pixel `xy`, `t` and read-only `image`. `mark` holds the mask written in `SURFACE`, and `1.f-image.read(at).a` reads it at a neighbor. Clamp neighboring coordinates. Enhanced modes supply linear light in `image` and display-encoded values in `color`. HDR values may exceed one before PQ conversion. |

Give each kind of surface a whole-number `tag` from 0 to 63 and branch on it, as in `if (tag == 1.f)`. On the Mac `MOVE`, `MATERIAL` and `SURFACE` compile once for every tag in the picture, and each copy keeps only its own branches. A costly surface then slows only the objects that wear it. In a test shader with a heavy effect in eleven branches, a 1280 × 720 sample went from 108 to 13 ms on the M5 Max. Other tag values work and share one copy with every branch in it. The first frame of a new shader takes up to about a second longer while the copies compile.

#### Numbers for each copy

`emission` of a swarm is light: it brightens whatever a hook paints. To tell a hook something about a copy, such as when it wakes up or how far along it is, use `data`. Give a number for each copy, or up to four with an N×2, N×3 or N×4 array. The hooks read them as `data.x`, `data.y`, `data.z` and `data.w`, exactly as they are, and nothing else in the engine looks at them. Numbers that change over time blend across the shutter like positions. Things from `s.add` read zeros.

```python
import numpy as np
DURATION = 4

def build(s, t):
    s.camera((0, -9, 3), (0, 0, .8), 40)
    s.light()
    s.add("box", "#55585c", (0, 0, -.1), (12, 6, .2))
    x = np.linspace(-4, 4, 17)
    wakes = .15*np.arange(17)                              # the second each one jumps
    heat = np.clip(t-wakes, 0, 1)
    s.swarm("sphere", np.c_[x, 0*x, 0*x+.3], scale=.22, name="beads", tag=1, data=np.c_[wakes, heat], shadow=False)

MOVE = "if (tag == 1.f) at.z += 1.2f*abs(sin(3.f*max(t-data.x, 0.f)))*exp(-.6f*max(t-data.x, 0.f));"
MATERIAL = "if (tag == 1.f) base = mix(base, float3(1.f, .25f, .03f), data.y);"
```

#### Things made of light

Give glows, halos, beams, sparks, fire and holograms `light=True` in `s.add` or `s.swarm`. Light adds its color to whatever is behind it, in any order, and hides nothing. It stays perfectly smooth at every quality, also where it is very faint. Things in front still cover it. It throws no shadow, and metal, glass and `s.lamp` don't see it. Still water and polished floors with `reflection` do in every raster preset, such as film. In `MATERIAL` write its color to `base`. `clear` takes away that share.

```python
DURATION = 4

def build(s, t):
    s.camera((0, -7, 1.6), (0, 0, 1.2), 40)
    s.light((-.4, -.5, .8), power=.3, ambient=.05, horizon=(.01,.02,.04), zenith=(.002,.004,.01))
    s.add("box", "#445", (0, 0, -.1), (12, 12, .2))
    s.add("box", "#a64", (-1.1, -1, 0), (.5, .5, 1.6))
    s.add("sphere", "#4af", (0, 0, 1.2), 1.1, tag=1, light=True)

MATERIAL = "if (tag == 1.f) base *= 1.4f*pow(abs(dot(n, v)), 3.f);"
```

#### See-through things

`clear` lets part of what is behind a solid thing show through. It drops whole samples in a fixed pattern, so it needs many of them to look smooth. Use `--subframes 24` with `--quality film`, and `light=True` for anything that only glows. This shot stands a see-through figure in lamplight.

```python
DURATION = 4

def build(s, t):
    s.camera((3.4, -5.2, 1.7), (0, 0, .95), 30)
    s.light((-.5, -.4, .7), power=0, ambient=.05, horizon=(.03,.03,.04), zenith=(.02,.02,.03))
    s.add("box", "#6b6258", (0, 0, -.1), (9, 9, .2), roughness=.7)
    s.add("box", "#8a5a3a", (-1.2, 1.1, .5), (.8, .8, 1), (0, 0, 20))
    s.lamp((-1.6, -.5, 1.9), "#ffc58a", 5, .06, show=True)
    s.add("sphere", "#49a8ff", (.4, 0, .9), .8, tag=1, traced=False, shadow=False)

MATERIAL = """
if (tag == 1.f) {
    unlit = true;
    float rim = pow(1.f-abs(dot(n, v)), 2.f); // abs treats the far side like the near one
    base = float3(.05,.35,1.f)*(.35f+1.6f*rim);
    clear = .75f*(1.f-rim);
}
"""
SURFACE = "if (tag == 1.f) mark = 1.f;"
```

### World

Write `"world":"after rain"` in JSON or call `s.world("a rainy night in November")` before building. Try `./run.sh agent describe world` for names and `./run.sh agent describe world storm` to copy a row. Change it with `s.world({"like":"storm","years":-40})` or start with `s.world(hour=17,day=305,wind=(3,1))`.

Give latitude, longitude and tilt in degrees, hour at longitude zero, day of year, temperature in °C and wind in XY metres per second. Give `sky` the name or fields of a [light](#daylight). Rain from 0 to 1 turns to snow at freezing. Set `since` to hours since rain stopped or set `wet` yourself. Set `snow` at 0 °C or below. Explicit light, season and city settings win.

Night and rain thin the street. Set `people`, `traffic` or `lights` as multiples, or string up a `garland` of hex colours. Negative years count [years empty](examples/reclaimed.py). Keep one house in repair with `blocks={"1,1/0":{"years":0}}`.

Track `world.hour` like a camera field. In Python give `hour=[[0,12],[3,18]]` or `hour=lambda t: 12+2*t`. Add your own fields and read the result with `s.world()["hour"]`. Metal hooks see `view.climate` (wind X and Y, wet, snow), `view.calendar` (hour, day, temperature, rain) and `view.world` (years, people, latitude, lights).

### Fire, water and weather

In JSON put `volumes`, `water` and `weather` beside `objects`. Metal and OpenGL share these with Python and take wind from `s.world()`.

`"volumes":{"hearth":{"like":"campfire","position":[0,2,0]}}` adds a fire. Get settings with `./run.sh agent describe volume campfire`, `water shore` or `weather storm`.

#### Fire and smoke

`s.volume("campfire",(0,0,0))` lights nearby surfaces. Try `fire`, `inferno` (`burning`), `chimney`, `smoke`, `steam`, `dust`, `fog` or `falls`. Attach with `on`. Shape the plume with `radius`, `height`, `spread`, `flow`, `wisp`, `hug` and `seed`. Set `density`, `sigma`, `scatter`, `color`, `heat`, `soot`, `power` and `fire_color`. Try `slab` for fog or `lip` and `drop` for falls. Each fall counts toward the 16 volumes and can splash on up to three ledges.

#### Waves and wakes

`s.water("lake",z=0,ripples=[[0,0,1.5,1]])` starts a ripple at 1.5 s. Give up to eight ripples `[x,y,start,strength]` and wakes `[x,y,vx,vy]` together. Omit start and strength to repeat. Wakes need over 0.05 m/s. Move a boat and call `s.float(boat,velocity=(2,0))` to ride the waves. Its wake needs over 0.15 m/s.

Pair `s.water("shore")` with `s.ground("shore")` for foam. Try `calm`, `storm` or `river` (22 m wide along X). Set `width`, `slope`, `gravity`, XY `flow`, `chop`, `foam` and `clarity`. `waves` sets height for plain water or `sea` and scales other presets. For a flat mirror use `s.water(z=0,roughness=.55)` alone.

#### Rain, snow and puddles

At freezing or below, rain falls as snow in `s.world(hour=17,rain=.7,temperature=-2,wind=(3,1))`. Snow can cover roofs. Set `wet` for wet streets without rain. Try `s.weather("storm",amount=.5,lightning=False)`, `rain`, `downpour`, `snow` or `blizzard`. Rate is `fall` times `amount`. Set `size`, `streak`, `flutter`, `velocity`, `color`, `glow` and `seed`. For `puddles` set `drinks=0` on a flat roof or its material. See [Storm Cove](examples/storm_cove.py).

### Daylight

Write `"light":{"time":17.5}` or `s.light(time=17.5)`. The sun rises at 6 on +X, passes through −Y at noon and sets at 18 on −X. After dusk come the moon and stars. To place the sun yourself use `sun=(135,12)` for azimuth from +X toward +Y and height in degrees. Or add `real=True` to a direction. See about 70 km on level ground. Try `haze=0` for a clear 200 km, .5 for summer haze or 1 for 5 km. The sun stays on high peaks after the valley falls into shade. Try `clouds=.4` for passing shade or `clouds=1` for overcast. Explicit light settings win.

Fly through a [cloud sea](examples/cloud_sea.py) with `s.light(time=7, clouds=dict(base=240, height=340, cover=.7))`. Or try `"clouds":"cirrus"` and `"clouds":{"like":"storm","base":500}`. Copy a row with `./run.sh agent describe cloud cumulus`. Give the base altitude, thickness (`height`) and patch size (`scale`) in metres. `stretch` widens patches along X. `density` is optical depth through a full column, `detail` breaks up the edges and `wind` moves the bank in XY metres per second.

Film meters each daylight frame on its own, favouring the centre and giving the sky little weight. Try `s.light(time=21, exposure="keep it dark")` to stay a stop lower. Lock the stops with `"light":{"time":21,"exposure":0}` or animate `"light.exposure":[[0,0],[2,1]]` in `tracks`. A render setting such as `--exposure -1` wins. Film on a ray tracing Mac follows two diffuse reflections, even [through a window](examples/window.py). Try the [wet street at dusk](examples/after_rain.py).

Write `"light":"storm"` or `s.light("storm")`. Change it with `"light":{"like":"storm","time":9}`. Run `./run.sh agent describe sky` for the rows or `./run.sh agent describe moonlit` to copy one. Or write a sky from scratch.

```python
s.light(zenith=(.05,.39,.32), horizon=(.52,.86,.52),
        bodies=[dict(sun=(98,13), color=(1,.58,.24), power=2, radius=2.8),
                dict(sun=(87,9), color=(.55,.98,1), power=.9, radius=1.5)],
        layers=[dict(level=0, height=2, density=.03, color=(.15,.4,.32))],
        aurora=(.06,.3,.17))
```

`bodies` replaces the sun. Each casts a shadow in Film on a ray tracing Mac. Elsewhere the first casts shadows. Give the radius in degrees. Set `shade=1` for a planet, `glow` for how bright it looks and `ring=2` to put a ring round it twice its radius. See [Orbit](examples/orbit.py). Keep `time` to set the sky behind it.

With `bodies=[]` the sky goes dark. Light it with lamps or let the ground shine upward with `ground=(.1,.04,.01)`. Each layer thins above and below its level, falling to 37% density one height away. Density is per metre. Try `water=10` for moving light and blue water below Z 10. Zero turns it off.

In a Metal `MATERIAL` hook with daylight, use these in linear color. Directions and normals have length one.

| Call | What it gives |
| --- | --- |
| `coreDaylight(p,n,1.f,view)` | Light on an open white face. Pass `0.f` to block the first sun or `lit` for its shadow. |
| `CoreAir path = coreAerial(a,b,view)` | `path.light` is the light scattered between the points. Use `path.light + path.through*colorAtB` to see the far end from `a`. |
| `coreDaySky(d,view,true)` | Clear sky along `d`. Omit `true` to leave out the disk. |

### Lamps

A JSON scene lists its lamps by name beside `light`. `position` is required. Animate them with tracks such as `lamps.desk.power`.

```json
"lamps": {
  "desk": {"position": [-1.6, -0.5, 1.9], "color": "#ffc58a", "power": 5, "radius": 0.06, "show": true},
  "strip": {"position": [-1, 2, 2.2], "to": [1, 2, 2.2], "color": "#a8d8ff", "power": 3},
  "spot": {"position": [2, -2, 4], "aim": [0, 0, 0], "spread": 30, "power": 40}
}
```

A bulb shines all round, `to` makes it a tube and `aim` a spotlight that opens `spread` degrees wide. `show` adds the glowing bulb or tube. Use up to 64 for individual glints and beams. This is the limit on Linux OpenGL.

Try `radius=.05` for a small bulb or `.2` for a [soft shadow](examples/lamplight.py). Film on a ray tracing Mac samples the lamp across its face and shares light between nearby patches of the same surface. The camera route sets their size. Try [a flickering lamp](examples/embers.py).

In Film with daylight on a ray tracing Mac, give a solid `emission=4` to light what is near it. See [Lanterns](examples/lanterns.py). The renderer estimates its size from the mesh. For a long sign, light its letters separately. With more than 64 lamps, all of them share this diffuse pass. Small patches of colour can look grainy.

Set `light.air` to about 1 for a hazy room and the beams show. A lamp's own `air` sets how much that one shows. The sun draws shafts through windows the same way.

On Linux OpenGL, try `s.light(panels=[dict(toward=(-1,-2,1),size=(40,30),power=6)])`. Give up to 16 panels in `light.panels`. Their size is in degrees. They show only in reflections and light nothing. Set `power` to 0 for a black flag. Mac ignores them.

## Data edits and agent tools

Run `./run.sh agent describe` to list built-ins and schema sections. For example, `./run.sh agent describe light area_radius` returns one field, and a path such as `camera.focus` or `views.detail.focus` does the same. A question in plain words works too: `./run.sh agent describe "how do I make letters glow"`. `./run.sh agent guide --ask "how do I make letters glow"` and `ashen_guide` with `ask` give the same answers to the same words. MCP clients can use `ashen_guide` for the short list and `ashen_schema` for the scene and track targets.

For additional examples see [cuts, focus and geometry reuse](DIRECTING.md), [terrain, hair and coat](MOVEMENT.md), [speaking faces](PERFORMANCE.md), [impacts, splashes and wind](DYNAMICS.md), [transmission, brushed metal and lighting](OPTICS.md) and [room sound](SOUND.md#dialogue-and-room-sound).

The CLI also accepts a path ending in `.json` or `-` for JSON on stdin.

### Edit without losing a take

Start with the old take’s `scene.json` or revision. For Python copy `shot.py` with its adjacent files and review them. Keep the original. Read `receipt.json` for the original size, fps, look and sound. Repeat the settings on the new draw. Where a track drives the field, edit its keys.

This example changes the sphere to blue and adds a camera move. Save the revision returned by the first command. Use that ID as `SCENE` on the next call.

```sh
./run.sh agent preview start --at 2 --patch '{"materials":{"gold":{"color":"#008ACC"}},"tracks":{"camera.eye":[[0,[1,-8,3]],[4,[-2,-5,1]]]}}'
```

```sh
./run.sh agent board SCENE
./run.sh agent render SCENE --size full --fps 60 --codec h264
```

The 20-character ID names a local revision under `takes/scenes/`. Pass it as the scene with a new `--patch` or `--patch @changes.json` to create another revision. Patches merge objects, replace whole arrays and remove keys with JSON null. Start a track with a list. Change individual keys by their second. `{"tracks":{"camera.eye":{"2":[1,-7,3],"4":null}}}` sets the key at 2 seconds, adds it if there is none, and removes the one at 4. The rest stay. Cuts, `speech` and `pushes` take the same edits by second. Try `{"cuts":{"1.2":{"view":"camera"}}}` even on a scene without cuts. When the last key goes, the track or the list of cuts goes with it. Earlier revisions remain available. Use `edit` to save without drawing. To resume in another checkout, pass the take’s `scene.json` as the scene.

Use `./run.sh agent frame start --subject orb --fill .75` for a static camera fitted to the subject. A subject can be a part of somebody, such as [`hero.head`](CHARACTERS.md#frame-a-portrait). The new revision drops cuts, views and camera tracks. It keeps named focus. For animated framing, edit the camera track instead.

### Scene format

- Use the string `"1"` for `version`. Include `duration` in seconds, a camera with `eye` and `target`, named materials and named objects. Coordinates use metres with Z up. Angles are degrees. Give each material a six-digit hex `color` such as `"#ffeedd"`, [`made`](#what-things-are-made-of) or both. Give each object a shape and material, or group its parts under `objects`. `building`, `car`, `plant`, `land`, `person`, `measured` and `crowd` can omit the material. The scene still needs at least one material. Start object and material names with a lowercase letter. Use up to 48 lowercase letters, digits, underscores or dashes.
- Use `wide`, `portrait` or `square` for `aspect`. Use XYZ arrays for position, rotation and scale. Set a seed on procedural shapes to repeat a result.
- Give up to 24 named cameras in `views`. List up to 128 [cuts](DIRECTING.md#keep-one-clock-across-shots) in increasing order before the end, as in `"cuts":[{"at":2,"view":"detail"}]`. Use `camera` to return to the main view. In JSON `"focus":"auto"` favours whoever speaks, then whoever acts, then people near the middle of the frame.
- Tracks use dotted property names such as `objects.orb.position` and ordered pairs of seconds and values. Set `"ease":"smooth"` for easing. Linear interpolation is the default. Values hold outside the key range. A track overrides the static field.
- On a plant you can also track `age`, `glow` and `season`. Try `objects.sign.glow` for a picture, `objects.face.shapes.Smile` for a model or `objects.city.town.years` for a town given as a row.
- Ask `agent schema` for ranges and `agent validate SCENE` for timing and references. A JSON shot lasts 0.1 to 60 seconds. Allow 1 MiB per request, 64 materials, 128 objects and 128 tracks. A track takes 2 to 128 keys, or one [way](#ways-to-move).
- The 128 objects include group parts and copies with their own changes. A row of identical copies counts once. The 750,000 triangle check covers base meshes. It skips cities, land, plants, characters, sculptures, places and imported models. Use a [dry board](#check-a-shot-without-a-picture) to count triangles. Linux OpenGL allows 24,000,000 vertex rows in a flattened scene. That is 8,000,000 triangles before sharing points on sculptures. Reduce copies or simplify their meshes.
- Framing boxes are normalized left, top, right and bottom edges. Coordinates outside 0 to 1 indicate cropping. An object crossing the camera plane may lack a box. Read `found` for hidden faces and other [faults a viewer would notice](#what-a-viewer-would-notice), and inspect the preview for composition.

### Land

Try `s.land("alps")` or `"inlet":{"shape":"land","land":{"like":"fjord","snow":940}}` in `objects`. Names such as `alps`, `hills`, `desert`, `canyon`, `island`, `brook` and `falls` are starting points. Change any field with `s.land({"like":"desert","spacing":90,"rock":"#d8d2c4"})`. Run `./run.sh agent describe land` for a camera or `./run.sh agent describe alps` for the whole row. As the first object, Python land sets a view if you have yet to choose one.

```python
s.camera((0,-600,410),(0,2500,260),42)
land = s.land(dict(like="alps",scale=1400,relief=290,step=64), forms=[
    dict(at=[0,3600],height=1300,radius=2100),
    dict(path=[[-300,0],[240,800]],level=40,radius=180)])
s.plant("oak",(0,300,land.at(0,300)["height"]))
```

A row is a start. The `forms` you give join its own, so `alps` above keeps its valley, and `underfoot` joins its own the same way, as do `pieces` on a [ground row](#plants-and-cover). Give `[]` to clear what the row has, or `{"only":[...]}` to use yours alone. If the camera or a thing ends up under the land, `found` says so and how high the ground is there.

`scale` sets the width of the folds, `relief` their rise in metres and `angle` their direction in degrees. Add a height with `fn(x,y)` on arrays or `picture` (rows from north to south, 0 to 1 over a square of side `scale`, multiplied by `rise`). Python also takes a picture path. Give a peak an `at`, a ridge a `path` and a cut a negative height. Its `height` is added to the ground. Give `level` instead and the ground is brought to that height, for a shelf, a pass or the bed of a lake. With `level`, `water` is a height too and lies flat, so `level=-4, water=-.6, radius=150` is a lake. A `profile` like `[[0,.6],[.2,1],[1,0]]` gives distances in radii and how much of the form is there, 1 all of it and 0 none. A negative first distance keeps the two sides of a path distinct. Forms follow the given points. Add `bend=.18` to roughen the sides while keeping the middle in place. The default is zero.

Try `step` for ledges, `spacing` for dunes, `rain`, `ice`, `wind` and `frost` for wear. `sea`, `trees` and `snow` are levels in metres. Give a peak or a ridge in `forms` `spurs=9` for that many sharp ridges down its sides with valleys between. Try `s.land("island")` for all of it: spurs, jungle, beaches and a lagoon. `green` is the steepest slope in degrees that plants hold, `sand` the color of a beach where a shore is gentle, `clear` how many metres down you see into the sea. Try `rivers=1250` for pools and streams fed by that many survey cells. Give `forest` one plant and `underfoot` a list. Use `False` and `[]` to clear them. Ask `land.at(x,y)` for height, normal, slope in degrees, soil, dampness, flow (log of upstream cell count) and whether there is solid ground. The survey extends `reach` metres each way from `center=[0,0]`. Set `center=[x,y]` near the work. Raise `detail` for a finer survey. Both settings can change the ground. Moving the camera, changing the lens or drawing a larger picture only changes how finely the nearby faces show the grain of the rock.

A solid resting on the land or set into it clears the plants under its footprint with a margin for their width, if it stays in one place all through the shot. The engine uses the convex outline, so gaps and courtyards clear too. Add it before or after the land. Things in the air and things that move leave the plants alone.

#### Streams, lakes and waterfalls

Cut a [brook](examples/brook.py) with `s.land("brook")`. On any form set `height=-.6, water=-.15` to dig 60 cm and run water 15 cm below the old slope. For a [waterfall](examples/ledge.py) try `s.land("falls")` or `{"shape":"land","land":"falls"}`. Each drop on each copy counts toward the 16 volumes in a frame. The first path raises the lip. The second carries water across it. A drop of at least 40 cm throws a sheet that runs clear at the edge, tears into strands and turns white as it takes in air. Its width, speed and mist follow from the ledge. `land.at(x,y)["top"]` is the height of the water there, or the ground on dry land. Give a piece `shore=[-.12,.22]` for the band from 12 cm under water to 22 cm above it. Metal Film sees the bed through shallow water.

#### Arches and paths

Try [a rock gate](examples/rock-gate.py) with `s.land("arch")`. Set `base` in metres for the underside. Give a form `below=True` to lift or hollow it. Where the two sides meet, the rock ends. For a floating shelf try `s.land(dict(scale=40, relief=2, base=8, forms=[dict(radius=20, height=18)]))`. Walk the top with `s.person(ground="land")`.

Plant along the camera move, or choose the line yourself with `route=[[0,-5,2],[0,8,2]]` in XYZ metres. The survey still needs to reach the whole move. Wear a path with `trail=dict(points=[[0,-5],[1,4]],width=1)`. Try `underfoot=[dict(plant="grass",density=12,patch=2)]`. Density counts sites per square metre. Use `size` for a scale range, `slope` in degrees, `damp` from 0 to 1 or `shore` in metres above the local water.

### Plants and cover

Stand one tree with `s.plant("oak")` or `{"shape":"plant","kind":"oak"}`. Its root is at the origin. Watch [an oak grow in three seconds](examples/growth.json) with `./run.sh agent board growth`. To grow your own, animate `objects.tree.age` from 0 to 1 or write `s.plant("oak", age=s.u)`.

Turn the whole wood with `s.season("autumn")` or [`"season":"autumn"` on the scene](examples/leaf-fall.json). Try `spring`, `summer`, `winter`, `rain` or `{"like":"spring","wet":1}`. Read `s.season()` for `bud`, `turn`, `fall`, `snow` and `wet`, each from 0 to 1. On a plant row give `autumn` a hex colour or set `evergreen` to 1 to keep the leaves.

Start with `oak`, `birch`, `beech`, `avenue`, `fir`, `spruce`, `pine`, `bamboo`, `cactus`, `palm`, `willow`, `dead`, `bush`, `fern`, `grass`, `flowers`, `mushroom`, `vine` or `coral`. Try `./run.sh agent describe plant.bamboo` for the plant. The same call makes a `boulder`, `slab`, `cliff` or `crystal`. Give another `seed` for a different individual.

```python
s.plant("willow", height=6, spread=.35, droop=.38, leaf="heart", color="#fa4666", glow=2)
```

`height` is metres. For a tree, `trunk` and `spread` are radii in heights, `droop` and `leaf_size` lengths in heights. So a 10 m tree with `trunk=.05` is a metre across at the base. `branching` counts main limbs. Try `s.light(wind=(2,1))` to move the branches, leaves and their shadows.

Run `./run.sh agent describe fir,beech,meadow` and paste a `row`. Change one field with `s.plant({"like":"fir","height":5})`. A list of levels or layers replaces the whole list, and a list of `pieces` joins the row's own. In [JSON](examples/copse.json) put the plant row in `kind` and the ground row in `ground` on a solid.

```python
s.plant(dict(height=3, levels=[dict(twist=270,bend=.06,steps=24),
    dict(at=[.32,1],angle=65,length=[.46,.38,.12],light=.4),
    dict(count=13,length=.16,organ="leaf",sprays=9)]))
s.ground(dict(layers=[dict(made="moss",relief=.024,
    pieces=[dict(plant="fern",density=1.2,size=[.3,.7],patch=1.4)])]))
```

Each level grows `count` stems on each previous stem. Set `parent=0` to go back to the trunk or `-1` to start at the ground. Give `at` as a fraction or interval along the parent. `turn` goes around it and `angle` leaves it, both in degrees. Give `length` and `angle` as numbers or evenly spaced samples across the children. `taper` samples the radius along each stem. Shape the path with `light`, `gravity`, `bend`, `twist` and `wander`. Try `s.plant("avenue")` for a clear trunk and full crown. On a limb set `crown=True` to sample its length from the lowest branch up. On a spray use `blade=.28` for short needles. Try `flare=1` on a trunk to send roots into the soil, `loss=.1` for broken limbs or `hang=.3` on the shoots of a weeping tree. Raise `steps` for smoother turns or `sides` for a rounder stem.

Try `s.plant(dict(height=4,whorl=2,color="#b44c29"))`. A bud opens `whorl` leaves. Turn to the next bud by `divergence` degrees. Give a row or a level `whorl=1, divergence=180` for two ranks or `whorl=2, divergence=90` for opposite pairs that cross. For a spiral leave out the angle.

Put an `organ` on the tip. Try `leaf` with `sprays` buds along the shoot or `pairs` for fronds, `petal` with `ring` for flowers, `needle`, `thorn`, `ribbon`, `cap`, `fruit` or `{"object":"lamp","size":0.024}` to repeat a named object about its local origin. The original stays in the scene.

For `leaf` try `round`, `lobed`, `heart`, `blade`, `needle`, `none` or `{"outline":[[0,0],[0.32,1],[0.6,0.76],[1,0]],"through":0.68}`. Ashen samples five half widths along the midrib. Adjust `fold`, `curl`, `veins` and `thickness`. Give the plant a list of hex `colors` and move `season` from 0 to 1. A track on `objects.tree.season` does the same. Use [made](#what-things-are-made-of) for bark or stone. For a solid give `body` a `profile` of height and radius pairs, `cut` sides, `layers` and `wear`.

`s.floor(made="moss")` grows a low carpet with damp hollows, twigs and stones. A `made` on terrain or a solid named `floor` or `land` works too. To choose the pieces yourself run `./run.sh agent describe ground.moss,shell,twig,bone,coin`. Try `s.ground("scree")` or `s.plant({"height":.6,"spread":1.3,"body":{"fractures":9,"wear":.4}})`. In a scatter small fragments outnumber large ones. On land they lean on three points. Give the body `wear` from 0 for fresh breaks to 1 for river stones, `oval` for the second radius as a fraction of the first, `lay` in degrees and `ribs` around the rim. Set `footprint` in metres on the plant row to control how much colour the pieces leave in the distance.

`s.ground("pebble beach")` lays a floor. Add `on="land"` for the upward faces of an existing solid. Cut a trail with `s.ground({"like":"forest floor","path":{"points":[[0,-5],[1,4]],"width":1}})`. Layers go from below up. Give each a `made` and `relief` in metres. Set the pitch of ripples with `wave` or hexagons with `cells`. Raise `detail` above 1 to split the surface more finely and keep pieces farther away.

Each piece names an `object` or takes a `plant` name or row. `density` counts sites per square metre. Give `patch` and loose vertical scatter `lift` in metres. Try `path={"points":[[0,0],[3,2]],"width":1}` or the `slope`, `height`, `size`, `near` and `away` fields below. `damp` and `shade` take ranges within 0 to 1. Damp favours low patches and shade favours slopes facing away from the sun.

Lay `s.ground("farmland")` by itself or after [a hill town](examples/farmland.py). It uses the town’s own land and keeps clear of roads and lots. In JSON put `"ground":"farmland"` on the city. Try `s.ground({"like":"farmland","fields":90})` or start with `s.ground({"fields":60,"crops":["#997938","#647432"]})`. Give field width and `furrow` spacing in metres. The colours follow the seasons.

Run `./run.sh agent describe farmland` for the pieces. A layer with `fields` gets those pieces unless you give your own list or `pieces=[]`. Each field draws one number from 0 to 1. Use `plot=[0,.5]` to plant about half the fields, `rows=True` to follow the furrows or `rows=6` for an orchard. Use `edge=[0,1]` for the first metre inside a boundary. High, steep or damp land and ground far from the streets favour `wild=[.5,1]`.

On a [sloping bank](examples/shore.py) try `s.light(time=7.1)`, `s.water()` and `s.ground("shore",on="bank")`. Give a piece `"shore":[0.1,0.3]` to keep it 10 to 30 cm above water. Foam washes up the bank and the sand dries behind it. Raise the water and the wet strip, foam and reeds move uphill. Describe `shore` for the whole row. Change one field with `s.ground({"like":"shore","relief":.03},on="bank")`.

For a forest, name the ground `land`. It can be any single solid, including your own mesh.

```python
s.cover(s.plant("fir"), on="land", count=60000, slope=(0,35), height=(2,190), clumps=.6, size=(.7,1.4), seed=3)
```

```json
"forest": {"shape":"plant", "kind":"fir",
           "cover":{"on":"land", "count":60000, "slope":[0,35], "height":[2,190],
                    "clumps":0.6, "size":[0.7,1.4], "seed":3}}
```

`count` is how many sites to try. `slope` is degrees from level, `height` here is world Z, `size` a range of scales. Raise `clumps` toward 1 for more clearings. Copies stand upright. Set `lean` to 1 to follow the slope. Ashen varies turn, size and brightness, mixes eight forms of each plant and draws fewer leaves in the distance.

[Walk through birches](examples/birches.json) with `./run.sh agent render examples/birches.json`. Lay twigs, litter and saplings with `s.ground("forest floor")`. On a mountain trees favour hollows and grow smaller near the upper height limit. Use `{"like":"fir","shelter":false}` to keep their size. Try `s.cover("meadow")` on its own or add `on="land"`. On a ribbon level set `heads=.2` for one stalk in five to go to seed. A ground path presses the grass down and clears trees in later covers. A walk in `do` and a car following `along` leave tracks in grass through the shot.

Put `cover` on a rock, model, sculpture or whole [group](#copies-and-groups) too. Start with one, without `copies`. Place its feet at local Z zero. Copies in one cover leave room at the foot. Crowns can overlap. Separate covers can meet.

Keep close to a path with `near={"path":3}` or clear of a house with `away={"house":2}`. Distances are metres from the box seen from above. A name alone means 5 m for `near` and no extra margin for `away`. Ashen skips ground below the water plane and keeps clear of things called `road`, `roads` or `water`. Run `./run.sh agent describe s.plant,s.cover` for framed shots.

### Riding on something

Give `on` a name in Python or JSON. The parent can come later. At each sample the child uses its parent's current axes, scale and origin. Its own position, rotation and scale are local. A light on a lantern rides with the hand that carries it. Name a part (`plane.door`), a joint (`pilot.head`) or a point in `sites` (`book.spine`). The child's `pivot` is the point on its unscaled mesh that lands at its position. A box runs from −½ to ½ across and from 0 to 1 up.

Each line assumes the named parent is in the shot. For the wings use a swarm of 100 birds and `from math import sin`.

```python
s.lamp((0,0,-.12), name="lantern", on="walker.right_palm", radius=.065, show=True)
for x in (-.65,.65): s.lamp((x,-2,.6), on="car", aim=(x,-12,.1), spread=32, show=True)
s.add("box", on="book.spine", pivot=(-.5,0,0), scale=(1,1.4,.03), rot=(0,-105*s.u,0))
for side in (-1,1): s.add("box", on="birds", pivot=(-side*.5,0,0), scale=(.38,.12,.025), rot=(0,side*35*sin(18*t),0))
s.camera((0,-.2,.08), (0,-2,.08), on="helmet")
```

For a bump, give `s.car` a `rot=(pitch,roll,yaw)` in degrees. Heading adds to yaw. Both ends of a lamp, its aim and the camera's eye, target and up direction follow the parent. A round light has one radius, scaled by the geometric mean of the three stretches. Use `with s.group(name="helmet", on="pilot.head"):` to set `pos`, `rot`, `scale` and `pivot` for several parts. Names resolve at the end of `build`.

In JSON give the cover a track on `objects.cover.rotation` and write this in `objects`.

```json
"cover": {"shape":"box", "material":"cloth", "on":"book.spine", "pivot":[-0.5,0,0], "scale":[1,1.4,0.03]}
```

Use `birds.7` for a single copy. With Python `ids`, 7 is the ID, otherwise it is the zero-based row number. A camera needs a single parent. A mesh on `birds` becomes one swarm sharing the parents' IDs. For different wing beats give `s.swarm(..., on="birds")` one local pose per bird in current row order. A chain must end at a free object.

### Copies and groups

Write a thing once and say how it repeats. This works on plants and land too. The first copy, number 0, stands as written. Give up to three ways in a list. Multiply their counts and keep the total at or below 4,000.

| Write | Get |
| --- | --- |
| `"copies": {"count": 7, "step": [0, 3.4, 0]}` | A row |
| `"copies": [{"count": 9, "step": [1, 0, 0]}, {"count": 5, "step": [0, 2, 0]}]` | A grid, which is a row of rows |
| `"copies": {"count": 300, "around": [0, 0, 0]}` | A ring. Add `turn` for the degrees between two copies and `step` to climb, as in a spiral stair |
| `"copies": {"count": 40, "along": [[6, 0, 0], [6, 9, 0]], "curve": true}` | A fence along a path that begins where the first one stands |

A group holds named objects in `objects` instead of a shape and a material. Its position, rotation, scale and copies hold for all of them. To [build and break](DYNAMICS.md#build-and-break) the parts together, put `build` and `break` on the group. In Python use `with s.group(build=2, breaks=3):`. `except` changes one copy, or leaves it out with `false`.

```json
{
  "bay": {
    "objects": {
      "column": {"shape": "box", "material": "gold", "position": [-3, 0, 0], "scale": [0.4, 0.4, 3]},
      "light": {"shape": "sphere", "material": "gold", "position": [-2.6, 0, 2], "scale": [0.1, 0.1, 0.1]}
    },
    "copies": {"count": 7, "step": [0, 2, 0]},
    "except": {"3": {"objects": {"light": {"scale": [0.3, 0.3, 0.3]}}}, "5": false}
  }
}
```

Write an exception as if its copy were the first one. In a list of copies the number is `2.0`, with the last way last. Use the same names everywhere. `bay` is all of it, `bay.light` the light in every copy, `bay.3.light` one of them. A track named `objects.bay.3.position` moves one copy, and `agent frame SCENE --subject bay.3.light` frames it. Copies of a thing draw together, so hundreds cost little. Keep `place`, detailed cities, `drop`, `splashes`, `person.grasp` and `person.ground` outside groups and copies. Keep pools, spray, reeds, dust and smoke aligned with the world. Use `"face":false` on bends.

### Ways to move

A key can say how it gets there instead of where it ends. It begins at the key before it, or at second 0 from the field itself, so one key is enough.

| Key | What happens |
| --- | --- |
| `"camera.eye": [[8, {"around": [0, 0, 1]}]]` | One orbit in 8 seconds. Add `turn` for fewer degrees, below 0 for the other way round, and `step` to climb |
| `"camera.eye": [[8, {"around": "hero", "turn": 90}]]` | An orbit round something that moves |
| `"camera.eye": [[8, {"follow": "hero"}]]` | Goes along with `hero` at the distance it had. Start `camera.target` on `hero` and give it the same key to keep `hero` in the middle. `hero.head` or `hero.left_hand` follows that part |
| `"objects.car.position": [[6, {"along": [[4, 0, 0], [4, 9, 0]], "curve": true}]]` | Drives through the points at an even pace, its front to the way ahead. `"face": false` keeps its own direction |

Plain keys and ways mix in one track. `[[0, [0, -6, 2]], [4, {"around": [0, 0, 1], "turn": 180}], [6, [0, 6, 4]]]` orbits halfway, then moves to a point. A `step` alone moves by an XYZ offset. Ways also work for the `views` that cuts go to, for lamps and for groups. Inside a group or among copies, orbit a point. Move the whole group to follow a name. `./run.sh agent describe way` lists the fields.

## Connecting an MCP client

After [Mac](ONBOARDING.md) or [Linux](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) setup run `pwd -P` in the checkout. Append `/run.sh` and use that absolute path in the client’s local stdio configuration.

```json
{
  "mcpServers": {
    "ashen": {
      "command": "/absolute/path/to/ashen-engine/run.sh",
      "args": ["agent", "serve"]
    }
  }
}
```

The client starts the server. It handles one call at a time. Configure a timeout long enough for the film or use the CLI for long exports.

On Mac check [person_watching](#what-they-pointed-at) on each reply. A film can return early for a note while drawing continues.

### First tool calls

For setup alone, call `ashen_capabilities` with `{}` and `ashen_preview` with `{"scene":"start"}`. Show the thumbnail. A client with local file access can also open the PNG and verify the device in the receipt. For a requested Cinema film, the following example uses Halo.

| Call | Arguments | Check |
| --- | --- | --- |
| `ashen_capabilities` | `{}` | Read `device` and `suggested_render`. |
| `ashen_board` | `{"scene":"halo","quality":"cinema","fps":60}` | Inspect six moments in order. |
| `ashen_preview` | `{"scene":"halo","at":1.5,"quality":"cinema"}` | Look at the returned JPEG. Keep the revision. |
| `ashen_render` | `{"scene":"halo","quality":"cinema","dry_run":true}` | On a compatible Mac, expect 180 frames of 1080p60 HEVC HDR. |
| `ashen_render` | `{"scene":"halo","quality":"cinema"}` | Use `file` and `receipt` to inspect the finished movie. |

The example assumes Cinema support. Apply any required lighting and scale overrides to every draw and the codec only to the render. For an edit, pass `patch` as a JSON object and substitute the returned revision for `halo` on the next call. MCP accepts a scene object, built-in name or revision. `ashen_bring` reads a local picture by path. On Mac it also reads a [model file](MODELS.md) by path. On Linux import models with the CLI first and pass the saved name. [Pictures in a scene](#letters-and-pictures) are added on the CLI, then used by revision. Other file paths, Python scripts, custom Metal and soundtrack code stay on the CLI.

Check `isError` and parse JSON in `content[0].text`. Use `path` and `message` to repair a bad argument. Previews and boards also return a JPEG thumbnail. So do `bring`, `sculpt`, `film` and `watch` when they return `look`. Movies and receipts stay on the rendering computer. A client without file access can report the returned path and render metadata. It cannot verify the movie from the path alone.

### All 19 tools

The CLI column follows `./run.sh agent`. Replace `SCENE` with a built-in name, revision or local JSON path.

| MCP tool | CLI | Result |
| --- | --- | --- |
| `ashen_capabilities` | `capabilities` | GPU, modes and suggested settings |
| `ashen_guide` | `guide` | Compact example and editing hints. Add `ask` for one answer |
| `ashen_schema` | `schema` | Scene schema and animatable fields |
| `ashen_read` | `read SCENE` | Scene document |
| `ashen_validate` | `validate SCENE` | Checks, `budget_triangles` and duration |
| `ashen_edit` | `edit SCENE --patch @changes.json` | Saved revision and JSON path |
| `ashen_bring` | `bring FILE` | A [model](MODELS.md), a [whole scene](CONNECT.md) (`--kind scene`), a [place from a picture](PICTURES.md#a-whole-picture-as-a-place) or a [moving figure](PICTURES.md). On Linux omit `--kind` for a model file. Check `missing` before `next`. |
| `ashen_sculpt` | `sculpt NAME` | A person, creature or thing [sculpted from plain strokes](SCULPTING.md). Send `set` until it looks right and `move` to see it walk, wave or fly. |
| `ashen_export` | `export NAME` | A sculpture, a figure from pictures, a model or a scene as a [`.glb` or `.usdz` file](MODELS.md#open-it-somewhere-else) for Blender, a game engine, a web page or an iPhone, with its bones and moves. On the CLI also try `export SHOT.py` after review. For scene audio add `--sound TAKE`. Read `left_behind` for omissions. |
| `ashen_link` | `link SCENE` | One scene in Ashen and [another program at once](CONNECT.md#both-programs-at-once), such as Blender, Godot, Unity or Unreal. Send `set` to change it here, `wait` to hear what changed there. On the CLI `link NAME --live` keeps listening. |
| `ashen_inspect` | `inspect SCENE --at 1` | Projected bounds, how much of each object shows and [what a viewer would notice](#what-a-viewer-would-notice), without drawing |
| `ashen_inspect` | `point TAKE .5 .5 --at 1` | [What they pointed at](#what-they-pointed-at) and where to change it |
| `ashen_frame` | `frame SCENE --subject orb` | Static camera on an object. For a [character](CHARACTERS.md#frame-a-portrait), use `hero.head`, `hero.left_hand` or another [part](CHARACTERS.md#frame-a-portrait). |
| `ashen_preview` | `preview SCENE --at 1` | One PNG and framing summary, or [several and a sheet](#look-at-several-moments-at-once) |
| `ashen_board` | `board SCENE` | Six moments in reading order |
| `ashen_render` | `render SCENE` | Movie from scene data. Add `soundtrack` for [music and effects](SOUND.md). Outdoor wind and rain can sound by themselves. `soundtrack: "off"` silences them. |
| `ashen_film` | `film NAME` | A [whole film](FILMS.md). Review the draft even if `ready` is true. Send `final:true` for full size. |
| `ashen_watch` | `watch MOVIE` | One picture of a whole movie and a list of what a person would notice. Give a take ID, film name or, on the CLI, a file. Use `--near 1.5` for nine frames around 1.5 seconds, or [compare it with an earlier version](#compare-two-versions). |
| `ashen_sound` | `sound SECONDS` | Stereo WAV, with optional musical parts and timed cues |
| `ashen_score` | `score TAKE` | New soundtrack for a movie, using the returned `take`. The local CLI also accepts a path. |

## Output

| Option | Values |
| --- | --- |
| `--size` / `size` | `draft` 640 × 360, `hd` 1280 × 720, `full` 1920 × 1080, `4k` 3840 × 2160, or exact even pixels such as `1080x1350`, 64 to 8192 a side |
| `--fps` / `fps` | 24, 25, 30, 50, 60 (default) or 120 |
| `--codec` / `codec` | `h264` SDR MP4, `hevc` SDR MP4, `prores` SDR ProRes 422 MOV, plus `prores4444` SDR ProRes 4444 MOV and `hdr` HEVC Main 10 MP4 on Mac |

Portrait swaps dimensions. Square uses the shorter side. Exact pixels are taken as they are. Stills default to HD. Boards use six draft frames. Films default to 1080p60. Frame count rounds to the nearest whole frame, starting at time zero. See [sample counts](#overrides-and-planning) in the plan.

H.264 and HEVC need hardware encoding on Mac. ProRes uses the CPU when the chip has no ProRes encoder. On Mac, ProRes keeps the graded picture in RGB16 through titles and fades. Film dithers for 10 bits in 422 and 12 bits in 4444. Both use BT.709 and an opaque picture. H.264, SDR HEVC and PNG previews use RGB8. HDR keeps RGBA16Float scene light through scaling, applies a highlight roll-off toward 1,000 nits with a 203-nit reference white, converts to Rec.2020 PQ and writes video-range 10-bit 4:2:0. Playback depends on the display and player.

### Render at 120 fps

Use 120 fps for fast motion or footage you plan to slow down in an editor. Each frame samples the scene at its own time. The movie duration and audio timing stay the same. At 120 fps a 180° shutter covers 1/240 second. Match `--fps` on previews and boards so motion blur agrees with the export.

For an action camera look choose the speed of the shutter, such as `--fps 60 --shutter 1/1200 --subframes 9`. A train at 10 m/s then smears 8 mm during a frame instead of 83 mm at 180°.

```sh
./run.sh agent describe render fps
./run.sh agent render halo --size 4k --fps 120 --quality film --dry-run
./run.sh agent render halo --size 4k --fps 120 --quality film
```

For Python, add `--fps 120` to `./run.sh shot FILE.py render`. For a single JSON request, pipe `{"action":"render","scene":"halo","fps":120}` to `./run.sh agent call`. MCP `ashen_render` takes the same fields without `action`.

Check `plan.frames` and, for Film, `plan.scene_samples`. Check the plan again when changing fps. Frame rounding and shared samples can affect the count. A dry run plans the shot without opening an encoder. Confirm the chosen codec on a short export. Full-speed viewing needs a player and display capable of 120 Hz.

### Verify a take

1. Check the exit status or tool result. Open the returned `file`. For a movie run `./run.sh agent watch MOVIE` with that path, open `look` and review `found`. A CLI scene error returns a nonzero exit and a JSON error. Launcher and build failures may appear on stderr.
2. Read the `receipt`. Check `device.name`, `device.backend`, `plan`, `frames`, `fps`, `seconds` and `codec` for a movie. Compare `plan.internal` with `plan.output`. On Mac also check `device.internal_size` and `device.output_size`. For Metal ray modes, `device.ray_pass_frames` counts geometry passes, including each subframe, and `device.acceleration_builds` counts scene builds. `device.redrawn`, where there is one, counts frames that macOS stopped under load and Ashen drew again.
3. Check the file itself when possible. If FFprobe is available, replace the path below with the returned movie. Inspect the first, middle and last moments. Report whether the film has audio.

```sh
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,channels,color_transfer,color_primaries "takes/NAME/film.mp4"
```

Give the user the movie and editable source with its assets. Report duration, output and internal sizes, fps and audio. Give render time separately.

Find the editable `scene.json` or `shot.py` beside the render receipt. For a film with audio, deliver the returned `file` (`scored.mp4` or `scored.mov`). The original `film.mp4` or `film.mov` stays silent. To change the music without redrawing, use [agent score](SOUND.md#add-recordings-or-revise-a-movie) with the silent film. To reapply a Python shot’s soundtrack, keep the original render receipt alongside the movie and run `./run.sh shot FILE.py score --film takes/NAME/film.mp4`.

See [troubleshooting](MAC.md#troubleshooting) for setup and export problems.
