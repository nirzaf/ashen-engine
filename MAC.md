# Mac reference

[Install Ashen](ONBOARDING.md) · [Agent guide](AGENTS.md) · [Feature index](FEATURES.md) · [Quality and export](STUDIO.md#choosing-render-quality) · [Troubleshooting](#troubleshooting)

Use the launcher from the checkout root. `./run.sh help` lists the main commands. Running `./run.sh` alone previews the gold sphere in the Mac engine ZIP or renders a Bridge photo in the full checkout. Use `./run.sh agent preview start` for one small Studio still. Shot commands print JSON. Bridge commands print progress and the take folder.

Run `./run.sh app` to watch a shot. `./run.sh agent listen` waits for one note. Use `./run.sh agent point TAKE .5 .5` to ask [what is in the middle](STUDIO.md#what-they-pointed-at).

## Open a film and change it

The bar at the top of the Mac app has three places. **Live** goes along with what your agent makes. **Library** (⇧⌘L) shows everything made here, back to the first day, and finds a film by its name. **Open…** (⌘O) is the Finder window, beginning where the Ashen you watch keeps its films or takes, for a movie, a picture (HEIC and TIFF too), a scene or a folder from anywhere on the Mac. Library and Open work before an Ashen is set up, too. Dropping it on the window does the same. Or tell your agent which one you want to see, and it opens there with `./run.sh show FILE`. A folder shows its films, scenes and pictures, and stays in the list for next time. A Python scene is a program, so one that has not run on this Mac asks first. The Python files it imports from beside it belong to that. It asks again when one of them is new, or was changed or moved. While a scene is drawn for the first time, Escape stops it.

Click the picture anywhere and write what should change. Your agent gets your words with the spot, the second and what you saw when you began to write. Words you have not sent stay with their film, and the note says so when the film has changed since. Look at something else or quit, and they are there when you come back. Escape in the field takes them back. When your agent wants to show you something while you write, it waits until you are done. To change it with your own hands, press ⌘E or the button with the sliders.

- Click a thing in the picture or pick it in the list on the left. Its colors, sizes and lights are on the right, the rest under **More**.
- The picture follows while you move a slider. A large town can take a while to be built again.
- Hold Option and drag to look around. Scroll to go closer.
- ⌘Z takes a change back. Each shot of a film has its own changes, and they wait there when you leave, also after you quit.
- **Keep** (⌘S) makes a new take, a picture of that moment. The one you had stays, and the scene with your changes lies in `takes/` for the next film. When a Python shot reads files beside it, Keep puts those files and the editable script in the new take’s folder. You can go on while it is made. Quit meanwhile and Ashen finishes the take first, for two minutes at most. What you changed waits if it did not come.

Changing things needs the scene the film was made from. The app finds it by the receipt beside the movie when both belong together, or takes the only scene in the folder. Without one you can still point and write, as you can where a fade, a blend or a title is on the picture.

Opening another Ashen folder, or `./run.sh app` in it, shows what is made there. The app goes on drawing with its own engine, not the one in that folder. The one exception is a worktree of the Ashen you chose, listed in that Ashen’s own `.git`: what lies in it is drawn by its engine. **File › Watch Another Folder…** makes the engine in a folder the one the app works with. A card asks before the app first brings an Ashen outside `~/Ashen` up to date and uses it. After your yes it follows every update you choose. A git checkout only moves forward, and one with changes of its own stays as it is. When its disk is away, the card comes once it is back.

The strip shows the takes of the folder you watch. While you are live, the app goes where your agent works, in that folder or in a worktree of it, and stays with one until it rests for a few seconds. What lies in the other worktrees waits behind **Other work**. Outside the editor, ⌘D compares a take with its neighbour. Press it again to return. ⌘L goes live. ⌘R shows what is open in the Finder.

## Bridge

Rendering the original flight requires the [full repository](ONBOARDING.md#2-get-the-engine) with terrain and artwork. You can score a local copy of the finished video using just the Mac engine ZIP.

| Command | What it renders |
| --- | --- |
| `./run.sh photo` | The full-quality view under the arch |
| `./run.sh gate` | The original opening, arch and arrival |
| `./run.sh crossing` | Two seconds as the camera flies under the arch |
| `./run.sh full` | The eight-second original at 30 fps |
| `./run.sh full --fps 60` | The same route with 480 independently sampled frames |
| `./run.sh full --fps 120` | The eight-second route with 960 frames. Allow room for twice as many PNGs as at 60 fps. |
| `./run.sh still` | A 640 × 360 single-sample draft |
| `./run.sh preview` | A 48-frame draft at 6 fps |

Full-size modes use 1920 × 1080 with eight time and subpixel offsets per frame. At 60 and 120 fps the shutter covers the same fraction of a shorter frame interval. Preview and still keep their fixed draft sampling. The launcher prints each new take folder. It never resumes over a previous flight.

- Choose `--format mp4` (default), `--format webm`, `--format both` or `--format png` for videos. All modes retain lossless PNGs.
- MP4 uses AVFoundation and requires hardware H.264 encoding. To retry an interrupted export, run `./run.sh encode takes/NAME` on a completed `preview`, `crossing` or `full` take. It preserves existing movies. WebM uses the original Pillow writer.
- A finished render includes `receipt.json` and `settings.json`. The receipt identifies the shader, device, input checks, camera samples, scene geometry and timings. A missing receipt means the take is incomplete.
- Use `./run.sh photo --edit Lower.json` for the alternate camera. To direct a shot, copy a take's settings to a new file and pass its path after `--edit`. Adjust `lower_metres` from 0 to 3, the three `sun_xyz` components from −1 to 1 with Z above 0.05, `stone_rgb` multipliers from 0 to 2 and the `slate_blocks` switch. The gate always uses the original settings.
- Run `./run.sh compare OLD NEW` with two Metal take folder names under `takes/` using the same mode and frame rate. Open `takes/Compare.html` to inspect the pair. Use `--output Another.html` for another comparison.

### Score the flight

After `./run.sh full --fps 60`, replace `NAME` with the printed take folder name. Then run

```sh
./run.sh agent score takes/NAME/Bridge-60fps.mp4 --mix @examples/bridge_sound.json
```

The [nine cues](examples/bridge_sound.json) follow the eight-second camera move. Listen for wind moving across the frame, fire at each side and a low hit at the arch. The returned `file` points to a new scored MP4. The same [audio tools](SOUND.md) work on other films.

## Direct an original film

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k
```

[First Light](examples/observatory.py) runs for six seconds. It has its own stereo score. See [Python shots](STUDIO.md#python-shots) for the script API, [JSON scenes](STUDIO.md#data-edits-and-agent-tools) for editable data and [characters](CHARACTERS.md) for people and motion.

## Core and custom scenes

```sh
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh core render courtyard --light east --output takes/courtyard.png
./run.sh core sequence mobile --frames 60 --fps 60 --output takes/mobile
./run.sh gallery shot "First light"
./run.sh gallery scene "First scene"
```

The gallery creates editable `shot.py` and `scene.py` copies in `takes/gallery/` and a local Gallery.html. Keep each take name unique. Add `--film` for a gallery movie. Run `./run.sh script my_scene.py` for a trusted custom script importing `ashen_core`. The standard scene, material, geometry, camera, PNG and sequence APIs come from [Core](Ashen%20Core/API.md). The native renderer supports 1×, 2× and 4× multisampling where supported by the device. The device report uses `backend` and `name`.

The optional ordered pass API preserves frame planning, ordered stages, sample timing, resource cleanup and trace output. A Python pack can write top-down RGB8 to the NumPy display or batch its samples in a native renderer as Bridge does. A third-party pack that issues ModernGL calls needs its own port. The Windows installer, Windows receipts and raw GL context are outside the Mac interface.

## Performance on the M5 Max

Frames per second in these guides describe playback. Rendering runs offline. These are individual runs on one M5 Max. Timing varies by scene, settings, hardware and shader cache.

### Film at native 4K60

Both shots rendered at 3840 × 2160 with 60 output frames per second. Each sample draws the scene again before the engine combines the samples into one frame.

| Shot | Playback | Frames | Samples per frame | Render and encode |
| --- | ---: | ---: | ---: | ---: |
| [Astra 6.3 · Tidal Engine](examples/astra_tidal_engine.py) (five shots with sound) | 17.5 s | 1,050 | 4 | 25.73 s |
| [Escapement](examples/escapement.py) (macro focus pull) | 3 s | 180 | 12 | 3.58 s |

To reproduce the dial shot from the repository root, run `./run.sh shot examples/escapement.py render --size 4k --fps 60 --aperture 4 --subframes 12`.

### Geometry on the GPU

Each mesh is uploaded once and stays on the GPU. A new pose sends one small record per object with its position, rotation and material. The GPU places the meshes for the camera, the shadow map and ray tracing. The engine also prepares the next frames while earlier ones finish.

These timings compare that design with the previous one, which moved every vertex on the CPU. Each figure is the average of 60 raster Film frames with four samples per frame. Other work was running on the Mac.

| Shot | Size | Before | After |
| --- | --- | ---: | ---: |
| Escapement | 1080p | 54.8 ms | 7.0 ms |
| Tidal Engine | 1080p | 118.6 ms | 14.6 ms |
| First Light | 1080p | 227.8 ms | 27.4 ms |
| Crossing (walking figure) | 1080p | 402.9 ms | 39.6 ms |
| Tidal Engine | 4K | 188.6 ms | 30.2 ms |
| First Light | 4K | 388.6 ms | 54.9 ms |

Frames with ray reflections or GI spend most of their time tracing rays, so shots like Halo take about as long as before. People are still shaped on the CPU for every pose.

### Halo

With native Cinema, `./run.sh agent render halo --quality cinema --size full --fps 60 --codec h264` took **186.10 seconds** for three seconds of 1080p60 SDR footage. Automatic geometry refined the scene from 99,044 to 259,604 triangles. Metal reused one acceleration structure for 720 ray passes over 180 frames. The six-frame Cinema board took 1.23 seconds.

At 1.5 seconds, the native 4K Cinema preview took 4.16 seconds and used 382,036 triangles. Check the [full-size frame](https://github.com/embwl0x/ashen-engine/blob/main/docs/halo-cinema.webp) before planning a long shot. For quick lighting decisions, start with `--quality quick`.

The earlier Cinema preset rendered the same camera move in 36.32 seconds using one scene sample, the base meshes and MetalFX scaling from 1440 × 810 to 1920 × 1080. That run used HEVC HDR. The two timings reflect different rendering and encoding settings.

### Bridge render times

The Bridge runs used macOS 27.0.1. Timings include scene preparation, drawing and lossless PNG output. They exclude first-time installation, Python startup, kit verification and video conversion.

| Renderer | Frames | Draw loop | Total render |
| --- | ---: | ---: | ---: |
| Earlier Mac port with OpenGL and Metal sample averaging | 240 | 63.69 s | 107.25 s |
| Native Metal at 30 fps | 240 | 36.75 s | 41.35 s |
| Native Metal at 60 fps | 480 | 51.64 s | 55.55 s |

The matched 30 fps run completed **2.59× faster**. The draw loop itself was **1.73× faster**. The new path also overlaps up to four PNG writers with drawing, so the total gain includes CPU scheduling and output changes. The earlier renderer checked each sample average against the CPU. The new one averages quantized samples entirely on the GPU. The 60 fps MP4 took another 15.56 seconds to encode. At full quality the 60 fps take rendered about 8.6 frames per second offline. Performance varies by machine, load and shader cache state.

The two 30 fps runs used identical time and subpixel samples and the same generated mesh of 1,752,391 triangles. RGB structural similarity (SSIM) compared with the earlier PNGs ranged from 0.99896 to 0.99979 at frames 0, 80, 126, 143, 174 and 239. The images differ slightly. Both MP4s decoded to eight seconds with evenly spaced presentation timestamps. The M5 Max was the only machine used for this comparison. Other Apple Silicon models and macOS versions remain unverified. Intel Macs are unsupported.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Launcher reports the wrong architecture or missing tools | Follow the [native Mac checks](ONBOARDING.md). If a GUI agent cannot find a command, compare its PATH with the shell where the command works. |
| Setup did not finish | Read the reason above that line. Mostly it is the internet connection or disk space: the first setup needs about 450 MB. Then run the same command again. It keeps what is already downloaded. |
| Packages are damaged, or a file is missing in `.venv-metal` | Run `./run.sh setup`. It checks the Python version and lock file and tries to open NumPy, SciPy and Pillow. If a check fails it replaces the environment. Takes are not touched. Leave hash verification enabled. |
| `agent`, `halo` or `person` is unknown | Check the repository URL and branch. The current fork includes `mac/studio/quality.py` and `examples/person.json`. Restart the MCP process after updating its checkout. |
| An update did not finish | Nothing of yours is lost. Read the reason, then run `./run.sh update` again or press **Try Again** in the app. If the computer stopped halfway, the next command in the folder finishes the update first. [What an update keeps](ONBOARDING.md#stay-up-to-date) |
| An action rejects a flag | [Check the action’s arguments](STUDIO.md#which-arguments-go-where). A storyboard takes `--size`. Save `--codec` for a render. |
| A Python shot fails | Read `file`, `line` and `chain` in the answer. Try that moment with `./run.sh shot FILE.py preview --at SECOND --dry-run`. It builds the scene without drawing it, which a large one can take a while for. [Error fields](STUDIO.md#when-something-fails) |
| A scene revision is unavailable | Check which checkout the agent or MCP client uses. For JSON, pass the earlier take’s `scene.json` in the CLI or its contents as the MCP `scene`. For Python use the original script and assets. |
| Ray tracing, MetalFX or HEVC is unavailable | Read `./run.sh agent capabilities`. Apply the suggested settings when they satisfy the brief. For a basic preview use `./run.sh agent preview start` with default settings. Disclose any requested feature that cannot run. |
| MCP cannot launch or times out | Run setup first. Use an executable absolute launcher path, `agent` and `serve` as separate arguments, and a timeout long enough for the movie. Check for a completed take before retrying. [MCP guide](STUDIO.md#connecting-an-mcp-client) |
| Scene edits disappear | Pass the latest revision ID and the quality options again. If an animation track drives the field, update the track. |
| The score fails | Locate the silent film and receipt. Fix the score, then [rescore the take](STUDIO.md#output). |
| Bridge MP4 encoding fails | Run `./run.sh encode takes/NAME` on a completed Bridge take. This command expects the original PNG sequence and receipt. |

Ashen keeps the shaders it has built in `~/Library/Caches/Ashen/shaders`, up to 1.5 GB, and its own code ready to run in `~/Library/Caches/Ashen/bytecode`, so that later starts are quick. The parts of sculptures wait in a folder whose name begins with `ashen-clay` in the temporary folder. They take a twentieth of the free disk, at least 2 GB and at most 10. You can delete all three at any time.

## Code map

- [Core](mac/ashen_core/renderer.py) sends meshes and object records to [Metal scene rendering](mac/metal/Core.mm), including slope-corrected shadows, sky, water reflections and multisample resolve.
- [Bridge](mac/flight.py) builds the original scene and camera constants. [Bridge.mm](mac/metal/Bridge.mm) submits the visibility bake, shadows, scene, effects, grading and final RGB resolve. [Bridge.metal](mac/metal/Bridge.metal) contains the shader code.
- [The crew](mac/studio/crew.py) spreads all work in Python over the free cores, and [once](mac/studio/once.py) makes a costly thing one time for all of them.
- [Turns](mac/metal/Turns.h) lets every Ashen process on a Mac share the graphics chip with the screen. Each stretch of drawing holds one of six turns until the chip has finished it, and a process that ends gives its turns back.
- [Agent commands](mac/studio/agent.py) share [quality settings](mac/studio/quality.py) and [render planning](mac/studio/render.py) with Python shots.
- [Nature](mac/metal/Nature.metal) draws volumes, water and weather. [Fall](mac/metal/Fall.h) moves cloth and [Contact](mac/metal/Contact.h) keeps its layers apart. [Folds](mac/metal/Folds.metal) maps the creases a face makes.
- [Core shaders](mac/metal/Core.metal) handle direct and indirect light, reflections, grading and PQ conversion. [Core.mm](mac/metal/Core.mm) keeps meshes on the GPU, builds acceleration structures and runs MetalFX.
- [Sound](mac/studio/sound.py) combines [instruments](mac/studio/orchestra.py), [effects](mac/studio/effects.py) and recordings, then exports a WAV or scores a movie.
- [Video export](mac/metal/Encode.mm) accepts RGB8 for H.264 and SDR HEVC, RGB16 for ProRes 422 and 4444, P010 for HDR and PNG sequences from Bridge. AVFoundation can encode ProRes on the CPU. H.264 and HEVC need a hardware encoder.
- The full repository retains both complete original release directories. The Bridge launcher verifies their manifests and records access to the seven artwork maps, terrain and native shader file. The original GLSL files are retained for reference.

See [the project overview](README.md) for artwork attribution and links to the original notices and licence terms.
