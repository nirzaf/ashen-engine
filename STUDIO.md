# Ashen shot and agent reference

[Install on Mac](ONBOARDING.md) · [Feature index](FEATURES.md) · [Quality](#choosing-render-quality) · [Characters](CHARACTERS.md) · [Python](#python-shots) · [JSON edits](#data-edits-and-agent-tools) · [MCP](#connecting-an-mcp-client) · [Output](#output)

Use the checkout root for all commands. Relative paths start there even when you launch the script from another directory. Choose JSON for editable scenes, Python for custom geometry or audio callbacks, and MCP for a local tool connection. For more than one shot, [make a film](FILMS.md). These interfaces use Core. [Bridge](MAC.md#bridge) has its own commands and renderer.

## One JSON request

An agent that can launch a local process can use Ashen directly. After setup, run the absolute path to `run.sh` with arguments `agent` and `call`. Write one UTF-8 JSON object to stdin and close it. Read one JSON result from stdout. Progress goes to stderr. No socket, plugin, API key or persistent process is needed. If `./run.sh help` lacks this command, use the ordinary CLI on that installation.

```sh
./run.sh agent describe
./run.sh agent describe preview
./run.sh agent describe render soundtrack
printf '%s\n' '{"action":"preview","scene":"start"}' | ./run.sh agent call
```

For [a scored camera move](examples/lake.request.json), run `./run.sh agent call < examples/lake.request.json`. This request includes a small patch to the built-in scene, a Film render and a chime at 1.6 seconds.

- Pick any of the [18 tools](#all-18-tools). Drop the `ashen_` prefix for `action` and put the arguments beside it. Use `dry_run: true` on a render to inspect cost before exporting.
- Request size is limited to 1 MiB. As with MCP, pass a scene object, built-in name or saved revision. For local paths, audio clips or Python, use the ordinary CLI.
- Exit 0 means success. Open `file` for media and `receipt` for full settings. Reuse `revision` for scene edits and `take` for rescoring a movie. An error returns exit 1 and JSON with `error`, `path` and `message` from the agent command. Launcher failures during installation can occur before JSON is available.

## Choosing render quality

Check `./run.sh agent capabilities` on the rendering Mac. Start with `--quality film --size 4k --fps 60 --codec h264` for a shareable 4K60 movie. Film is the default at every size, for boards and previews too, so they match the movie. Pass `--quality standard` for a faster single pass. Use `--codec hdr` for an HDR display or `--codec prores` for SDR editing.

| Quality | Lighting | Internal dimensions | Default film |
| --- | --- | --- | --- |
| `film` (default) | Raster with traced lamp shadows, metal, glass and mirrors, four full scene samples, 180° shutter and film finishing | Native | H.264 SDR |
| `standard` | Single scene sample and optional planar reflections | Native | H.264 SDR |
| `quick` | Ray reflections and 2 diffuse samples, 2× MSAA | 50% per axis, MetalFX spatial | H.264 SDR |
| `cinema` | 4 subframes with ray reflections and 8 diffuse samples each | Native | HEVC Main 10 HDR |
| `master` | 8 subframes with ray reflections and 24 diffuse samples each | Native | HEVC Main 10 HDR |

Cinema and Master apply Film finishing with a 0° shutter for sharp motion. Add `--shutter 180` for motion blur. Use `--quality quick` for a fast lighting board or `--scale quality` for MetalFX at 75% per axis. Raster draws metal, clear glass and wet floors with what is really around them, on a Mac with ray tracing. Older GPUs show the sky and the lamps in them instead. Stills and boards are always SDR. The shared H.264 and HEVC encoders target up to 150 Mbps for high-resolution movies. Actual file size depends on the scene and encoder.

### Automatic geometry

Core and Studio automatically smooth transitions between shadow samples and filter specular highlights, surface grain and water ripples at the scale of a pixel. Cloud sampling increases toward the horizon. These changes use the existing presets and apply to the built-in shaders. Custom shader details still need their own filtering.

Studio refines built-in spheres and rings, rounds the edges of boxes and cylinders and shades curved surfaces with smooth normals. All presets enable this by default. Metal traces the same geometry it draws. Reflections use up to eight rays per shaded point per subframe where the reflected direction changes rapidly.

For JSON and MCP, the engine estimates the largest projected size from camera and object key ranges. It picks one subdivision level per object for the shot so a dolly move keeps the same mesh. For Python `s.add("box", ...)` and other named primitives, the internal render height sets the level. `s.swarm` cuts a named primitive as fine as `s.add` does while that adds at most 250,000 triangles to the swarm. With more copies it takes a simpler rounding, and a crowd of many thousands keeps the plain shape so it stays quick to draw. Custom meshes, people, city batches, terrain and particles retain their authored geometry. Core and Bridge have separate geometry paths.

Read `receipt.geometry` for the first pose. `base_triangles` is the count before refinement, `refined` counts processed objects and `budget_limited` counts objects left at base detail. Refinement adds triangles only while the scene stays within 750,000, with a row of copies counted once. The top-level `triangles` gives the actual draw count in triangles. Validation and inspect use base meshes. For intentional flat facets or exact square edges, pass `--geometry original` on each draw or set `"geometry":"original"` in the MCP arguments.

### Film and focus

Use Film for fine geometry, particle fields, procedural skies, fast camera moves and reflective highlights. It samples different subpixel positions and times within each frame. Metal combines the samples in linear light, diffuses bright highlights at several scales and adds bounded local contrast. SDR output gets a soft highlight roll-off and fine dither. The `POST` hook runs once at the frame timestamp so screen titles stay sharp. Its `image` input contains linear light.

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

Check `plan.frames` (180 output frames) and `plan.scene_samples` (720 scene draws here). Four subframes at 60 fps and 180° cover a 1/120-second exposure. Samples stay inside the shot. Animation must be a function of time. In a Python shot, list the seconds of its cuts as `CUTS = [2, 4.5]` so that motion blur never mixes two views. `--shutter 0` keeps spatial sampling and freezes motion.

For sharp focus throughout, use `--aperture 0`. A camera with `focus` in the scene or shot opens the lens by itself. Start with 4 mm for tabletop scenes. Reduce the aperture or increase subframes if blurred points split into visible copies. Lens blur changes projected geometry and world-space rays. Screen-space graphics drawn directly from `in.ndc` have no depth. Film already traces lamps, metal and glass. For bounced light as well, use `--quality film --lighting gi --gi-samples 4`. Each extra subframe repeats the ray work. For a native GI shot with the Film finish and a faster shutter, try `--quality master --subframes 4 --shutter 90`.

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
| `inspect` | `--at` | Projected bounds, how much of each object shows and [what a viewer would notice](#what-a-viewer-would-notice), without drawing |
| `frame` (JSON only) | `--at`, required `--subject`, optional `--fill` | Static camera revision |
| `preview` | `--at`, `--size`, `--fps` | One PNG. FPS sets shutter timing. |
| `board` | `--fps` | JPEG with six draft frames |
| `render` | `--size`, `--fps`, `--codec` | Movie |

Use seconds for `--at`. For JSON scenes, `--patch` applies edits before the action. Only `preview`, `board` and `render` take the quality options below. MCP uses the same rules with field names such as `at` and `fps`.

### What a viewer would notice

Ashen looks through the whole shot for you. `validate`, `inspect`, `preview` and `board` answer with `found` when something stands out. Each entry has `what` it is, how to `fix` it and `at`, a second to look at:

```json
{"what": "hero's face is hidden behind pillar from 1.2 to 2.0 s.", "fix": "Move the camera or pillar.", "at": 1.6}
```

It speaks up when a person, a face, a busy hand or the thing the camera looks at is hidden, when the frame cuts through a head, when the subject is tiny or never in the picture, when the camera is inside an object or right behind one, when feet hang above the floor or sink into it, and when the shot cannot be drawn to its end, as when somebody walks off their ground. The shot is about whoever or whatever `focus` names or the camera looks at, and about people. No `found` means nothing stood out. Some faults are meant, such as a hero stepping out from behind a door. Leave those.

`inspect` also returns `seen` for the time in `--at`: the share of each object's part in the frame that is `visible`, what it is mostly `hidden_by`, and the same for a person's head and hands. A head or hand that is outside the frame is left out.

Glass, smoke, dust, spray and water hide nothing. Pictures with clear parts, places made from a picture and surfaces with a `tag` that a `MATERIAL` or `MOVE` hook changes are taken as see-through too. It does not judge light, color, words on the picture or blur. A pass shorter than half a second is left out. When a scene is heavy or has very many cuts it looks less often and says so in `looked`. Python shots work the same with `inspect`, `preview` and `board`. Names from `s.add` make its sentences easier to read.

### Overrides and planning

| CLI flag | MCP field | Values |
| --- | --- | --- |
| `--quality` | `quality` | `film`, `standard`, `quick`, `cinema`, `master` |
| `--geometry` | `geometry` | `auto` (default) or `original` to preserve the base mesh |
| `--subframes` | `subframes` | 1–128 whole scene draws per output frame. Film uses 4, 8 with an open aperture, or 32 when the scene opens the lens itself. Choose 64 when small bright things cross a 4K frame fast. |
| `--shutter` | `shutter` | 0–360 degrees. Positive angles need at least two subframes. Film uses 180°, other presets use 0°. |
| `--aperture` | `aperture` | 0–150 mm opening diameter. Without it a camera with `focus` chooses its own, and 0 keeps everything sharp. Positive values need at least two subframes. |
| `--focus` | `focus` | 0.001–10,000 metres along the camera axis. Requires an open aperture. Defaults to target distance. |
| `--bloom` | `bloom` | 0–1 highlight diffusion. Film uses 0.085. Cinema and Master use 0.075. |
| `--detail` | `detail` | 0–1 local contrast. Film uses 0.16. Cinema and Master use 0.12. |
| `--lighting` | `lighting` | `raster`, `reflections`, `gi` |
| `--gi-samples` | `gi_samples` | 1 to 64 diffuse rays with `gi` only |
| `--scale` | `scale` | `native`, `quality` (75%), `performance` (50%) |
| `--exposure` | `exposure` | −6 to +6 stops |
| `--samples` | `samples` | 1, 2 or 4 multisamples. 4 by default, and 1 above 8 subframes, which smooth the edges themselves |
| `--dry-run` | `dry_run` | Set to true for a plan on preview, board or render, or to check an edit or a reframe without saving it |

Explicit flags override the preset. Adding any of the six Film controls to another preset enables Film finishing while retaining the chosen lighting, scale and codec. MSAA covers triangle edges within a draw. Subframes also sample shaders and movement. Repeat quality settings on each draw. Scene revisions store the scene independently of render options. A dry run returns a plan without saving a take or revision. Python still executes top-level code. The actual render compiles shaders and checks the requested encoder.

The native renderer requires macOS 13 or later. MetalFX spatial scaling also requires a compatible GPU. Ray modes require Metal ray tracing in render passes. The hardware HEVC probe checks availability at 1080p. The final profile and size must also be supported. The engine reports an error when a requested mode is unavailable. Check `suggested_render` from the capability report for alternatives.

### Fast motion

For fast motion ask for more samples with `--subframes 24`. Above 8, in raster light and with the lens open or closed, the scene is posed only at the start and end of the shutter and the GPU blends the samples in between. 32 samples then take a similar time to prepare as three. Each frame is checked against a pose in between. Fast spins and jumps, and things that change geometry within one exposure, use a pose per sample. That looks the same and takes longer. The receipt then has `posed_per_sample` with the number of such frames and the name of what caused them. Film renders reflections in water at full size.

A crowd that changes from frame to frame stays fast when every copy has a number of its own. Pass the same number for the same copy each time, and a new number when it starts over somewhere else.

```python
near = np.flatnonzero(np.linalg.norm(places-eye, axis=1) < 300)
s.swarm("box", places[near], name="houses", ids=near, shadow=False, traced=False)
lap = np.floor(way/300).astype(int)                        # cars that drive round and round
s.swarm("box", road(way % 300), name="cars", ids=np.arange(len(way))+len(way)*lap, shadow=False)
```

Name single things that come and go too. A shot with [custom Metal](#custom-metal) can be slow for another reason. Its code runs at every pixel for every sample, so work out in Python what is the same for the whole picture, such as how hard a drum still rings. A loop over 300 beats in a hook took 90% of the time of one film.

### Several renders at once

On a Mac, start as many renders as you like, from one agent or from several. All Ashen processes of one user take turns on the graphics chip, so the screen and other apps stay usable and nothing needs to be limited by hand. Four or five at once finish soonest. More than that share the same speed, and each one needs its own memory.

### What the renderer computes

The camera pass rasterizes triangles. Reflections trace secondary rays on metal and reflective surfaces. GI adds one diffuse bounce with a depth and color filter. Sun shadows use up to six shadow maps, fine near the camera and wide far away, as soft as `softness` makes the sun. Lamp shadows are traced. Thin reflected details can shimmer, and low sample counts can show noise.

Secondary rays see Core materials, emission and the environment gradient. They do not re-run custom shaders. A procedural sky alone has no triangles to trace. `shadow=False` in Python excludes an object from the sun shadow map. In JSON use `casts_shadow`.

## Python shots

For an original shot, save this as `takes/light.py` after setup.

```python
DURATION = 4
ASPECT = "wide"

def build(s, t):
    s.camera((2-4*s.u, -8+2*s.u, 1.8), (0, 0, 1.4), 36)
    s.light((-.6, .7, .3), power=3, clouds=.48, stars=.4)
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

Review Python before running it, including during a dry run. A trusted script can also come from stdin with `./run.sh shot - board`. Python has the same access as the launching user. The Mac app draws a Python take again for a closer look only when that very file already ran on this Mac. Otherwise it enlarges the picture. A shot can `import` a Python file that lies beside it. In a saved script, use `from pathlib import Path` and `Path(__file__).resolve().parent` to find adjacent assets. Each take saves the top-level script. Retain its original folder and dependencies. Python revision hashes identify the source and cannot be passed as JSON scene IDs.

Compute motion from time so a single preview matches the same instant in a film. Build static meshes once at module scope. Seed procedural details consistently. For frame `i` starting at zero, use `t = i / fps`. Inspect the last exported sample at `(frames - 1) / fps` using the planned frame count.

| Call or field | Meaning |
| --- | --- |
| `DURATION`, `ASPECT` | Defaults are 4 seconds and wide. Portrait and square are available as `"portrait"` and `"square"`. |
| `CUTS` | The seconds at which the camera cuts to another view, as in `[2, 4.5]`. Each frame is then drawn from its own side of the cut. |
| `build(s,t)` | Build one frame at time t in seconds. `s.u` goes from 0 at the start of the shot to 1 at its end, and `s.duration` is its length in seconds. Use `s.scene` for Core access and `s.view` for the current camera. |
| `s.camera(eye,target,fov,near=.08,far=250,*,focus=None,roll=0)`, `s.orbit(radius,azimuth,elevation,target,fov)` | Metres, Z up, angles in degrees, vertical FOV. The default camera looks at the origin. `roll` leans it to the right, as an aircraft does in a right turn. `focus` keeps something sharp while the rest falls soft: metres, a point, what `s.add` or `s.person` returned, or a name such as `"hero"` or `"hero.left_hand"`. `False` keeps everything sharp. A scene larger than 250 metres is seen to its end without a setting. A `far` of your own cuts it off there. |
| `s.light(direction,power,color,ambient,fog,horizon,zenith,clouds,stars,wind,area_position,area_radius,air,softness)` | Direction points toward the sun. Linear sun color, sky RGB, clouds and stars from 0 to 1. The disk in the sky takes the color of the light, so a pale blue light with a power under 1 is a moon. `air` is dust that shows [beams of light](#lamps). `softness` is how wide the sun is in degrees, .27 like the real one. `wind` moves [particles and reeds](DYNAMICS.md#share-a-breeze), and an `area_radius` above 0 replaces the sun with a [round lamp](OPTICS.md) at `area_position`. Use keyword arguments to change individual settings. |
| `s.add(shape,color,pos,scale,rot,*,name=None,roughness=.55,...)` | Supply a Core Mesh or a shape name. Color is hex. Scale is scalar or XYZ. Rotate about X then Y then Z. Returns the Core instance. |
| `s.person(motion="walk", name="hero")` | Add a procedural adult character. [Character controls and movement](CHARACTERS.md) |
| `s.bring(figure,pos,do="wave",*,heading=0,scale=1)` | Add a figure [brought in from a picture](PICTURES.md) by its name. Takes the same `do`, `pose`, `life` and `lit` as a JSON scene, with `heading` in degrees. |
| `s.model(model,pos,clip="Walk",*,heading=0,scale=1)` | Add a [model](MODELS.md) by its name, or by the path of its `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` file. Takes `clip`, `shapes`, `pose`, `heading` and `scale`. N positions make a crowd. Returns its parts by name, each with the places of its `joints`. |
| `s.place(place,pos,only="person_1",*,without=(),life=1)` | Add a [picture turned into a place](PICTURES.md#a-whole-picture-as-a-place) by its name. `only` takes one thing or a list out of it, `without` leaves some out, `life` from 0 to 1 sets how much it moves and `blinks` lists seconds. The same place can stand in a shot more than once. |
| `s.sculpt(name,pos,do="walk",*,heading=0,scale=1)` | Add a [sculpture](SCULPTING.md) by its name, or straight from a dictionary of parts. Takes `do`, `pose`, `life`, `heading` and `scale` like `s.bring`. A second one of the same name becomes `cup-2` unless you give it a `name`. |
| `s.text("ASHEN",pos,size,font="Futura Bold",*,depth=.12,...)` | Stand [solid letters](#letters-and-pictures) in the scene in any font on the computer. |
| `s.picture("poster.png",pos,width,glow=0,*,corner=0,...)` | Stand a [picture](#letters-and-pictures) in the scene as a print, a cut-out logo or a screen. A movie plays. |
| `s.title("ASHEN","bottom left",.05,opacity=1)` | Lay [words on the finished picture](FILMS.md#titles). |
| `s.mesh(vertices,faces,color,...)` | Indexed triangles with zero-based indices. Use [Core constructors](Ashen%20Core/API.md#constructors-and-limits) for custom smooth normals, revolved profiles, prisms and other reusable meshes. |
| `s.swarm(shape,positions,rotation,scale,color,*,emission=0,...)` | Draw one mesh thousands of times from NumPy arrays. Positions are N×3. Rotation can be N×3×3 (`turns(axis, angle)` from `studio.swarm` makes them, with angles in radians). Scale is a number, a tuple `(x, y, z)` for all copies, or an array with a number or XYZ for each. Color and emission can vary per copy too, colors are then linear RGB. Takes the material options of `s.add`. Copies with `shadow=False` are skipped when they are outside the frame, unless a `MOVE` hook could bring them in. When copies come and go, give `ids`, a whole number of its own for each, so that [fast motion stays fast](#fast-motion). Python only. |
| `s.lamp(pos,color,power,radius,to=None,aim=None,spread=60,air=1,show=False)` | [Light the scene](#lamps) from a glowing ball, from a tube that ends at `to`, or from a spotlight pointed at `aim`. Up to 64 per frame, positions and radius in metres. A larger radius gives softer shadows. `show=True` adds the bulb itself. |
| `s.water(z=0,size=120)` | Add water with small waves. Give it a `roughness` for a still, wet or polished floor instead, from 0 for a mirror to about .5 for damp stone. Use one height per shot. |
| `SOUNDTRACK` | Optional preset name or [mix dictionary](SOUND.md). For example, `SOUNDTRACK = "astra"`. |
| `score(t)` | Optional NumPy function receiving a vector of absolute sample times at 48 kHz in blocks of up to one second. Return mono or N×2 stereo in −1 to 1. The movie gets it as AAC and its picture stays untouched. |

Shapes include `sphere` and `ring` of radius 1, a unit `box` and `cylinder` that stand on their position, a two-metre `terrain` or `city` tile, where `terrain` is a valley that rises toward x = −1 and x = 1 and ends in steep sides, and ballistic `sparks`. Set `tube` on rings, `count` on cities or sparks, and `seed` on procedural shapes. What stands after `*` in the table goes by its name, as in `roll=15`. Material options include `metallic`, `roughness`, `grain`, `reflection`, `emission`, `transmission`, `thickness`, `brush` and `shadow`. Pass `traced=False` to keep an object out of reflections, bounced light and traced shadows. Traced geometry that stands still is prepared once, so leaving out small moving parts saves time on every frame. Give subjects a `name` for inspection and a numeric `tag` to distinguish surfaces in Metal.

### Letters and pictures

```python
s.text("ASHEN", (0, 0, .5), 1, font="Futura Bold", depth=.2, bevel=.03, color="#d8b06a", metallic=1, roughness=.2)
s.picture("poster.png", (2, 0, 0), 1.2, corner=.03)
s.picture("screen.png", (-2, 0, 0), 1.6, depth=.03, glow=1)
```

Both stand upright and face -y, toward a camera placed there. Turn them with `heading` or `rot`.

- **Letters** are closed solid meshes. `pos` is on the baseline and `size` is the height of a capital in metres. `depth`, `bevel` and `spacing` are shares of that height. `\n` starts a line, and `line` sets how far down in font sizes. `align` is `left`, `center` or `right`. The rest is what `s.add` takes.
- **Fonts** go by the name you know, such as `Didot Bold`, `Menlo` or `SF Pro Heavy`. An unknown name is an error that lists close ones. When a font lacks a letter, such as Japanese in Futura, another font on the computer supplies that letter. Emoji have no outline, so show them with a picture.
- **One letter at a time**: `letters=True` returns a list with an object for each letter, already in place, with its own middle as its origin. Change `position` and `transform` to fly them in. [Titles](examples/titles.py) does this, then passes a light over the metal.
- **Pictures** take a PNG or JPEG path, a movie, a Pillow image or a uint8 array of RGB or RGBA. A movie plays from its second `start` at `speed`, again and again. `pos` is the middle of the lower edge. `width`, `height`, `corner` and `depth` are metres, and the height follows from the picture. Clear parts are see-through. A picture with clear parts is one flat sheet, seen from both sides.
- **`glow`** goes from 0, a print lit by the scene, to 1, a screen about as bright as the picture itself. Higher blooms. Add `--lighting gi` for its light to fall on the room.
- Text and pictures that stay the same are built and uploaded once. Drawing into the same array sends it again, so you can also paint a screen yourself.

JSON scenes have the shapes `text` and `picture` with the same settings beside them. The material colors text. Animate `objects.ID.glow` with a track. Run `./run.sh agent describe object text` or `picture` for details.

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

`studio.cloth` simulates sheets and strands on the CPU. `sheet(width, height, columns, rows)` makes the points and quads of a panel, `weave(points, quads)` joins its particles, `Cloth(points, links, ...).record(seconds, wind=...)` runs the motion once and returns a function of time, and `Fabric(...).mesh(points, color, roughness=.85, metallic=0)` turns a pose into a smooth two-sided mesh, with a hex color or linear RGB. Pins hold particles in place. Bodies are tapered capsules `[ax, ay, az, radius, bx, by, bz, radius]` that the cloth cannot pass through, one or a list of them. Wind, pins and bodies can be functions of time. Cloth does not collide with itself. Run `./run.sh agent describe studio.cloth` for every argument and a short banner that works. Both are for Python shots. In JSON use [`copies`](#copies-and-groups). Swarms also draw on [Linux and CUDA](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#what-differs-from-the-mac). Cloth on Linux needs a [C++ compiler](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#cloth-and-strands).

### Custom Metal

All six module-level strings are optional. Keep scene-specific code in the shot file. See [First Light](examples/observatory.py) for a moving camera, custom geometry, shader hooks and music, or [Meadow](examples/meadow.py) for wind in `MOVE`.

| String | Available inputs and output |
| --- | --- |
| `COMMON` | Shared Metal Shading Language helpers. `coreGrain(float3)` and `studioHash(float3)` are available. |
| `SKY` | Write `sky` using the world-space `ray` and time `t`. |
| `MOVE` | Bend or shift a mesh on the GPU before it is drawn. Change `at` in world space, and `normal`, `albedo` or `emission` if needed. Read `local` (the mesh's own coordinates), `tag`, `t` and `view`. It runs for each vertex and each motion sample. Shadows and traced rays use the unmoved mesh. What throws a shadow is also lit and shaded as if it had not moved, so give something that travels far `shadow=False` or a new position in `build`. With this hook every copy of a swarm is drawn, also outside the frame, since it may move in. |
| `MATERIAL` | Change a surface before light falls on it: `base` (linear color), `n`, `roughness`, `metalness` and `emission`. Set `clear` from 0 to 1 to let that share of the light behind come through. Set `unlit = true` to show `base` as it is and trace nothing, which suits glows, screens and holograms. Read `p`, `v`, `in.local`, `tag` and `t`. Traced secondary hits use the material passed to `s.add`. |
| `SURFACE` | Write `rgb` after lighting and reflections. Use world position `p`, normal `n`, direction to camera `v`, `light`, `tag` and `t`. `in.local` is the position in the mesh's own coordinates, for detail that moves with an object. Set `clear` here too when it depends on the light. Set `mark` from 0 to 1 to hand `POST` a clean mask of the surface. It runs in the raster mirror pass. Traced secondary hits use Core materials. |
| `POST` | Write `color` in the final Metal pass with top-left `uv`, pixel `xy`, `t` and read-only `image`. `mark` holds the mask written in `SURFACE`, and `1.f-image.read(at).a` reads it at a neighbor. Clamp neighboring coordinates. Enhanced modes supply linear light in `image` and display-encoded values in `color`. HDR values may exceed one before PQ conversion. |

Give each kind of surface a whole-number `tag` from 0 to 63 and branch on it, as in `if (tag == 1.f)`. On the Mac `MOVE`, `MATERIAL` and `SURFACE` compile once for every tag in the picture, and each copy keeps only its own branches. A costly surface then slows only the objects that wear it. In a test shader with a heavy effect in eleven branches, a 1280 × 720 sample went from 108 to 13 ms on the M5 Max. Other tag values work and share one copy with every branch in it. The first frame of a new shader takes up to about a second longer while the copies compile.

`clear` drops whole samples in a fixed pattern, so it needs many of them to look smooth. Use `--subframes 24` with `--quality film`. This shot stands a see-through figure in lamplight.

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

### Lamps

A JSON scene lists its lamps by name beside `light`. `position` is required. Animate them with tracks such as `lamps.desk.power`.

```json
"lamps": {
  "desk": {"position": [-1.6, -0.5, 1.9], "color": "#ffc58a", "power": 5, "radius": 0.06, "show": true},
  "strip": {"position": [-1, 2, 2.2], "to": [1, 2, 2.2], "color": "#a8d8ff", "power": 3},
  "spot": {"position": [2, -2, 4], "aim": [0, 0, 0], "spread": 30, "power": 40}
}
```

A bulb shines all round, `to` makes it a tube and `aim` a spotlight that opens `spread` degrees wide. `show` adds the glowing bulb or tube. A scene takes 64.

Set `light.air` to about 1 for a hazy room and the beams show. A lamp's own `air` sets how much that one shows. The sun draws shafts through windows the same way.

Every lamp casts soft shadows in all presets on a Mac with ray tracing. In film each sample tests a few lamps, picked by how much light they give, so thirty lamps cost about as much as three. Walls that see every lamp stay free of grain. Shadows and beams get smoother with more samples, so use `--quality film --subframes 24` for a finished shot. [Films](FILMS.md) do that by themselves. Add `--lighting gi` for light that bounces.

[Meadow](examples/meadow.py) plants 60,000 still blades once and lets `MOVE` blow them about. Its six seconds render in 15 seconds at 1080p60 on the M5 Max, with 24 motion samples per frame and an open lens.

```sh
./run.sh shot examples/meadow.py render --quality film --aperture 16 --subframes 24 --size full --fps 60
```

## Data edits and agent tools

Run `./run.sh agent describe` to list built-ins and schema sections. For example, `./run.sh agent describe light area_radius` returns one field, and a path such as `camera.focus` or `views.detail.focus` does the same. A question in plain words works too: `./run.sh agent describe "how do I make letters glow"`. `./run.sh agent guide --ask` and `ashen_guide` with `ask` give the same answers to the same words. MCP clients can use `ashen_guide` for the short list and `ashen_schema` for the scene and track targets.

For additional examples see [cuts, focus and geometry reuse](DIRECTING.md), [terrain, hair and coat](MOVEMENT.md), [speaking faces](PERFORMANCE.md), [impacts, splashes and wind](DYNAMICS.md), [transmission, brushed metal and lighting](OPTICS.md) and [room sound](SOUND.md#dialogue-and-room-sound).

Use `start` for a [gold sphere above water](examples/start.json), `halo` for the [mirrored corridor](examples/halo.json), `person` for an [editable character](examples/person.json) or `arrival` for a [walk, turn and sit](examples/arrival.json). The CLI also accepts a path ending in `.json` or `-` for JSON on stdin. Run `./run.sh agent guide` for a compact example.

Use [routes](CHARACTERS.md#direct-a-route) to chain actions. Check `routes` in the validation result for timing. To add footsteps, pipe `{"action":"render","scene":"arrival","footsteps":true}` to `./run.sh agent call`. For MCP send the same fields without `action` to `ashen_render`.

Use `pickup` for the [mug scene](examples/pickup.json). The procedural `mug` and `carrier` shapes are 0.16 m tall with a base at Z = 0. Animate the prop and set [timed grasps](CHARACTERS.md#pick-up-a-prop) on the person. For MCP try `ashen_inspect` with `{"scene":"pickup","at":1.45}`. Check the active hand's `held` flag during the hold and `grasp_summary` after the render.

### Edit without losing a take

This example changes the sphere to blue and adds a camera move. Save the revision returned by the first command. Use that ID as `SCENE` on the next call.

```sh
./run.sh agent preview start --at 2 --patch '{"materials":{"gold":{"color":"#008ACC"}},"tracks":{"camera.eye":[[0,[1,-8,3]],[4,[-2,-5,1]]]}}'
```

```sh
./run.sh agent board SCENE
./run.sh agent render SCENE --size full --fps 60 --codec h264
```

The 20-character ID names a local revision under `takes/scenes/`. Pass it as the scene with a new `--patch` or `--patch @changes.json` to create another revision. Patches merge objects, replace whole arrays and remove keys with JSON null. Keys of a track can also change one at a time, named by their second. `{"tracks":{"camera.eye":{"2":[1,-7,3],"4":null}}}` sets the key at 2 seconds, adds it if there is none, and removes the one at 4. The rest stay. The same works for cuts, as in `{"cuts":{"1.2":{"view":"camera"}}}`, also in a scene that has none yet. When the last key goes, the track or the list of cuts goes with it. Earlier revisions remain available. Use `edit` to save without drawing. To resume in another checkout, pass the take’s `scene.json` as the scene.

Use `./run.sh agent frame start --subject orb --fill .75` for a static camera fitted to the subject. A subject can be a part of somebody, such as [`hero.head`](CHARACTERS.md#frame-a-portrait). This replaces camera animation in the new revision only. For animated framing, edit the camera track instead.

### Scene format

- Use the string `"1"` for `version`. Include `duration` in seconds, a camera with `eye` and `target`, named materials and named objects. Coordinates use metres with Z up. Angles are degrees. A material needs a hex color. Each object names a shape and a material.
- Use `wide`, `portrait` or `square` for `aspect`. Use XYZ arrays for position, rotation and scale. Set a seed on procedural shapes to repeat a result.
- Tracks use dotted property names such as `objects.orb.position` and ordered pairs of seconds and values. Set `"ease":"smooth"` for easing. Linear interpolation is the default. Values hold outside the key range. A track overrides the static field.
- For exact field names and ranges, request `schema`. Run `validate` for timeline and material checks. The data interface allows 1 MiB, 128 named objects, 750,000 triangles and up to 60 seconds per film. A row of copies counts once toward both limits. A copy with its own `except` or track counts as one more object.
- Framing boxes are normalized left, top, right and bottom edges. Coordinates outside 0 to 1 indicate cropping. An object crossing the camera plane may lack a box. Read `found` for hidden faces and other [faults a viewer would notice](#what-a-viewer-would-notice), and inspect the preview for composition.

### Copies and groups

Write a thing once and say how it repeats. The first copy, number 0, stands as written.

| Write | Get |
| --- | --- |
| `"copies": {"count": 7, "step": [0, 3.4, 0]}` | A row |
| `"copies": [{"count": 9, "step": [1, 0, 0]}, {"count": 5, "step": [0, 2, 0]}]` | A grid, which is a row of rows |
| `"copies": {"count": 300, "around": [0, 0, 0]}` | A ring. Add `turn` for the degrees between two copies and `step` to climb, as in a spiral stair |
| `"copies": {"count": 40, "along": [[6, 0, 0], [6, 9, 0]], "curve": true}` | A fence along a path that begins where the first one stands |

A group holds named objects in `objects` instead of a shape and a material. Its position, rotation, scale and copies hold for all of them. `except` changes one copy, or leaves it out with `false`.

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

Write an exception as if its copy were the first one. In a list of copies the number is `2.0`, with the last way last. Use the same names everywhere. `bay` is all of it, `bay.light` the light in every copy, `bay.3.light` one of them. A track named `objects.bay.3.position` moves one copy, and `agent frame SCENE --subject bay.3.light` frames it. Copies of a thing draw together, so hundreds cost little. Things that fall, splash, hold a prop or walk on a terrain stay outside groups and copies.

### Ways to move

A key can say how it gets there instead of where it ends. It begins at the key before it, or at second 0 from the field itself, so one key is enough.

| Key | What happens |
| --- | --- |
| `"camera.eye": [[8, {"around": [0, 0, 1]}]]` | One orbit in 8 seconds. Add `turn` for fewer degrees, below 0 for the other way round, and `step` to climb |
| `"camera.eye": [[8, {"around": "hero", "turn": 90}]]` | An orbit round something that moves |
| `"camera.eye": [[8, {"follow": "hero"}]]` | Goes along with `hero` at the distance it had. Give `camera.target` the same key to keep `hero` in the middle. `hero.head` or `hero.left_hand` follows that part |
| `"objects.car.position": [[6, {"along": [[4, 0, 0], [4, 9, 0]], "curve": true}]]` | Drives through the points at an even pace, its front to the way ahead. `"face": false` keeps its own direction |

Plain keys and ways mix in one track. `[[0, [0, -6, 2]], [4, {"around": [0, 0, 1], "turn": 180}], [6, [0, 6, 4]]]` orbits halfway, then moves to a point. Ways also work for the `views` that cuts go to, for lamps and for groups. `./run.sh agent describe way` lists the fields.

## Connecting an MCP client

Run [setup](ONBOARDING.md) on the rendering Mac. In the checkout, `pwd -P` gives the absolute directory. Append `/run.sh` and use that path in your client's local stdio configuration. The executable and the client must have access to the same checkout. Use the client's own configuration format if it differs from this example.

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

The client starts the process. There is no network listener or background service to start separately. The server speaks [MCP over stdio](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) and handles one call at a time. Configure a timeout long enough for the film or use the CLI for long exports.

### First tool calls

For setup alone, call `ashen_capabilities` with `{}` and `ashen_preview` with `{"scene":"start"}`. Show the thumbnail. A client with local file access can also open the PNG and verify the Metal receipt. For a requested Cinema film, the following example uses Halo.

| Call | Arguments | Check |
| --- | --- | --- |
| `ashen_capabilities` | `{}` | Read `device` and `suggested_render`. |
| `ashen_board` | `{"scene":"halo","quality":"cinema","fps":60}` | Inspect six moments in order. |
| `ashen_preview` | `{"scene":"halo","at":1.5,"quality":"cinema"}` | Look at the returned JPEG. Keep the revision. |
| `ashen_render` | `{"scene":"halo","quality":"cinema","dry_run":true}` | On a compatible Mac, expect 180 frames of 1080p60 HEVC HDR. |
| `ashen_render` | `{"scene":"halo","quality":"cinema"}` | Use `file` and `receipt` to inspect the finished movie. |

The example assumes Cinema support. Apply any required lighting and scale overrides to every draw and the codec only to the render. For an edit, pass `patch` as a JSON object and substitute the returned revision for `halo` on the next call. MCP accepts a scene object, built-in name or revision. `ashen_bring` also reads a local picture or [model file](MODELS.md) by its path. [Pictures in a scene](#letters-and-pictures) are added on the CLI, then used by revision. Other file paths, Python scripts, custom Metal and soundtrack code stay on the CLI.

Check `isError` and parse JSON in `content[0].text`. Use `path` and `message` to repair a bad argument. Previews and boards also return a JPEG thumbnail. Movies and receipts stay on the rendering Mac. A client without file access can report the returned path and render metadata. It cannot verify the movie from the path alone.

### All 18 tools

The CLI column follows `./run.sh agent`. Replace `SCENE` with a built-in name, revision or local JSON path.

| MCP tool | CLI | Result |
| --- | --- | --- |
| `ashen_capabilities` | `capabilities` | GPU, modes and suggested settings |
| `ashen_guide` | `guide` | Compact example and editing hints. Add `ask` for one answer |
| `ashen_schema` | `schema` | Scene schema and animatable fields |
| `ashen_read` | `read SCENE` | Scene document |
| `ashen_validate` | `validate SCENE` | Semantic checks, triangle count and duration |
| `ashen_edit` | `edit SCENE --patch @changes.json` | Saved revision and JSON path |
| `ashen_bring` | `bring FILE` | A [3D model](MODELS.md) with its pictures, bones and clips, a whole picture turned into a [place to fly through](PICTURES.md#a-whole-picture-as-a-place), or one figure turned into a [solid one that moves](PICTURES.md). Repeat with `next` until `ready`. |
| `ashen_sculpt` | `sculpt NAME` | A person, creature or thing [sculpted from plain strokes](SCULPTING.md). Send `set` until it looks right and `move` to see it walk, wave or fly. |
| `ashen_export` | `export NAME` | A sculpture, a figure from pictures, a model or a scene as a [`.glb` or `.usdz` file](MODELS.md#open-it-somewhere-else) for Blender, a game engine, a web page or an iPhone, with its bones and moves. |
| `ashen_inspect` | `inspect SCENE --at 1` | Projected bounds, how much of each object shows and [what a viewer would notice](#what-a-viewer-would-notice), without drawing |
| `ashen_frame` | `frame SCENE --subject orb` | Static camera on an object. For a [character](CHARACTERS.md#frame-a-portrait), use `hero.head`, `hero.left_hand` or another [part](CHARACTERS.md#frame-a-portrait). |
| `ashen_preview` | `preview SCENE --at 1` | One PNG and framing summary |
| `ashen_board` | `board SCENE` | Six moments in reading order |
| `ashen_render` | `render SCENE` | Movie from scene data. Add `soundtrack` for [music and effects](SOUND.md). |
| `ashen_film` | `film NAME` | A [whole film](FILMS.md) from a list of shots, with sound, titles and copies to share. Repeat with `next` until `ready`. |
| `ashen_watch` | `watch MOVIE` | One picture of a whole movie and a list of what a person would notice |
| `ashen_sound` | `sound SECONDS` | Stereo WAV, with optional musical parts and timed cues |
| `ashen_score` | `score TAKE` | New soundtrack for a movie, using the returned `take`. The local CLI also accepts a path. |

## Output

| Option | Values |
| --- | --- |
| `--size` / `size` | `draft` 640 × 360, `hd` 1280 × 720, `full` 1920 × 1080, `4k` 3840 × 2160, or exact even pixels such as `1080x1350`, 64 to 8192 a side |
| `--fps` / `fps` | 24, 25, 30, 50, 60 (default) or 120 |
| `--codec` / `codec` | `h264` SDR MP4, `hevc` SDR MP4 at about 60% of the size, `prores` SDR ProRes 422 MOV, `hdr` HEVC Main 10 MP4 |

Portrait swaps dimensions. Square uses the shorter side. Exact pixels are taken as they are. Stills default to HD. Boards use six draft frames. Films default to 1080p60. Frame count rounds to the nearest whole frame, starting at time zero. The quick preset uses two samples. Other presets default to one for draft and four for larger sizes.

All four codecs require hardware encoding. SDR movies use RGB8 input. HDR keeps RGBA16Float scene light through scaling, applies a highlight roll-off toward 1,000 nits with a 203-nit reference white, converts to Rec.2020 PQ and writes video-range 10-bit 4:2:0. Playback depends on the display and player.

### Render at 120 fps

Use 120 fps for fast motion or footage you plan to slow down in an editor. Each frame samples the scene at its own time. The movie duration and audio timing stay the same. At 120 fps a 180° shutter covers 1/240 second. Match `--fps` on previews and boards so motion blur agrees with the export.

```sh
./run.sh agent describe render fps
./run.sh agent render halo --size 4k --fps 120 --quality film --dry-run
./run.sh agent render halo --size 4k --fps 120 --quality film
```

For Python, add `--fps 120` to `./run.sh shot FILE.py render`. For a single JSON request, pipe `{"action":"render","scene":"halo","fps":120}` to `./run.sh agent call`. MCP `ashen_render` takes the same fields without `action`.

Check `plan.frames` and, for Film, `plan.scene_samples`. At the same settings 120 fps doubles the frame count and scene draws versus 60 fps. Render time depends on the scene and Mac. A dry run plans the shot without opening an encoder. Confirm the chosen codec on a short export. Full-speed viewing needs a player and display capable of 120 Hz.

### Verify a take

1. Check the exit status or tool result. Open the returned `file` on the rendering Mac. A CLI scene error returns a nonzero exit and a JSON error. Launcher and build failures may appear on stderr.
2. Read the `receipt`. Check `device.name`, `device.backend`, `plan`, `frames`, `fps`, `seconds` and `codec` for a movie. Compare `device.internal_size` with `device.output_size`. For ray modes, `device.ray_pass_frames` counts geometry passes, including each subframe, and `device.acceleration_builds` counts scene builds.
3. Check the file itself when possible. If FFprobe is available, replace the path below with the returned movie. Inspect the first, middle and last moments. Report whether the film has audio.

```sh
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,channels,color_transfer,color_primaries "takes/NAME/film.mp4"
```

Find the editable `scene.json` or `shot.py` beside the render receipt. For a film with audio, deliver the returned `file` (`scored.mp4` or `scored.mov`). The original `film.mp4` or `film.mov` stays silent. To change the music without redrawing, use [agent score](SOUND.md#add-recordings-or-revise-a-movie) with the silent film. To reapply a Python shot’s soundtrack, keep the original render receipt alongside the movie and run `./run.sh shot FILE.py score --film takes/NAME/film.mp4`.

See [troubleshooting](MAC.md#troubleshooting) for setup and export problems.
