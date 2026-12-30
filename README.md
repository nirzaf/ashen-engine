# Ashen · Studio City

Ashen is an agent-first film engine. Describe a film in one sentence. Your agent builds the scene, moves the camera, adds sound and gives you the movie and the files to change it. Ashen runs on your computer.

The original [Ashen](https://ashenengine.com/) is a free 3D filmmaking engine for Windows. [Watch films made with it](https://ashenengine.com/creations/).

> Follow a walker past the last open shops in the rain, then rise above the roofs to show the harbour at dawn.

[![Stained glass bursts, a tower builds itself while the camera races up it, and the sun rises over a city above the clouds](docs/the-climb.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/the-climb-4k60)

[**Watch in 4K60 with sound · 188 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/the-climb-4k60/The-Climb-4K60.mp4) · [**1080p60 · 45 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/the-climb-4k60/The-Climb-1080p60.mp4)

The last 34 seconds of a film an agent made with Ashen on a Mac. The glass, the city, the tower and the sky are built in code and drawn by the engine. The animation is silent and shows excerpts.

## Make your first film

**On an Apple Silicon Mac with macOS 13 or later**, [download the Mac app](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.dmg). Open the disk image, drag Ashen into Applications and open it there. Choose **Set Up Ashen** or use the copy it finds. The app includes the engine. Keep the folder it shows you, usually `~/Ashen`.

**Give this to an agent that can run commands and see files on your computer.** The app lets you watch and edit. Leave it open while the agent works. Replace the last sentence with your idea.

> Use https://github.com/embwl0x/ashen-engine and follow AGENTS.md. Use my local Ashen folder or set it up. If the Mac app is open, listen for my notes. Check the film and give me the movie and editable scene. Make a five-second flight from a lantern in a shop window to a snowy town by the sea.

Watch **Live** in the Mac app. Click the picture and write “Keep the camera move, make this sign blue.” With the scene you can also [edit by hand](MAC.md#open-a-film-and-change-it). Open an earlier take from **Library**.

**On Linux**, give the same request to the agent. [Linux setup](LINUX.md#set-up) works even without a graphics card. **On Windows**, the [original kits](WINDOWS.md) have their own films and instructions.

[Agent instructions](AGENTS.md) · [What to make](FEATURES.md) · [Mac terminal setup](ONBOARDING.md) · [Mac ZIP](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.zip) · [Linux download](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) · [Full source with Bridge](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip)

## Studio City

Start at a doorstep and fly to the skyline in one shot. Change the hour, the trades along a street or the years a town has stood empty. Names like `harbour` give you settings to change. You can design your own town.

| Tell the agent | Start with |
| --- | --- |
| “Build a market beside a waterfall.” | [Town and shops](STUDIO.md#draw-a-house-or-a-town) · [Land and water](STUDIO.md#land) · [Weather](STUDIO.md#world) |
| “Have someone turn and say ‘Meet me at the lake.’” | [Mouth poses and voice](PERFORMANCE.md) · [Sound](SOUND.md) |
| “Fly into this painting.” | [A picture as a place](PICTURES.md#a-whole-picture-as-a-place) |
| “Make this drawing walk.” | [Figures from pictures](PICTURES.md) · [Sculpting](SCULPTING.md) on Mac and Linux |
| “Use my model and give me the scene for Blender.” | [Model import](MODELS.md) · [Export a JSON scene or Python shot](CONNECT.md#there-and-back) |
| “Open this scene in Blender, Godot, Unity or Unreal and keep both in step.” | [Connect other programs](CONNECT.md) |
| “Cut from the lighthouse to the keeper.” | [Several shots with titles and sound](FILMS.md) · [The Lightkeeper](examples/lightkeeper/film.json) |

## One shot from the terminal

After [Mac](ONBOARDING.md) or [Linux](LINUX.md) setup, run from the engine folder. [Metropolis](examples/metropolis.json) is a two-second street scene.

Run `./run.sh agent board metropolis`. Open `file` and review any warnings about the camera, signs or traffic. Then draw the film with `./run.sh agent render metropolis --soundtrack auto`.

Run `./run.sh agent watch MOVIE` with the render's `file` path. Open `look`, check `found` and listen to the movie. Keep its folder under `takes/` for changes.

[Agent workflow](AGENTS.md#first-picture) · [Plain text](llms.txt) · [Python](STUDIO.md#python-shots) · [JSON edits](STUDIO.md#data-edits-and-agent-tools) · [MCP](STUDIO.md#connecting-an-mcp-client) · [Render settings](STUDIO.md#choosing-render-quality) · [Known limits](QUALITY.md) · [CUDA](gpu/README.md)

## Music and sound effects

[**Listen to the Ashen theme**](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Ashen-Theme.wav) · [**Watch Bridge with sound**](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Bridge-Scored-1080p60.mp4)

Add `--soundtrack auto` to a render for orchestral music and accents timed to likely cuts. You can also score an existing video without redrawing a frame, or compose a theme with a few lines of notes.

```sh
./run.sh agent render halo --soundtrack auto
./run.sh agent sound 8 --mix @examples/ashen_theme.json
./run.sh agent score /path/to/movie.mp4 --soundtrack cinematic --cue 2:reveal
```

The engine synthesizes stereo WAVs locally. For dialogue use an installed Mac voice or install eSpeak NG on Linux. [Sound guide](SOUND.md) · [Editable theme](examples/ashen_theme.json) · [Bridge cue sheet](examples/bridge_sound.json)

## Cinema on Metal

| Standard | Cinema |
| --- | --- |
| [![Sphere in the Halo corridor with raster lighting](docs/halo-standard-preview.webp)](docs/halo-standard.webp) | [![The same sphere reflecting the corridor behind the camera](docs/halo-cinema-preview.webp)](docs/halo-cinema.webp) |

Both SDR previews show Halo at 1.5 seconds. Open either image at native 4K to inspect the light strips in the sphere and the rings reflected in the floor.

Studio automatically smooths curves and rounds the edges of boxes and cylinders. [Geometry settings](STUDIO.md#automatic-geometry) apply across CLI, Python shots and MCP. On a Mac with ray tracing and hardware HEVC, Cinema combines four native-resolution samples per frame with adaptive ray-traced reflections, one diffuse bounce and 10-bit HDR video.

```sh
./run.sh agent preview halo --quality cinema --size 4k --at 1.5
./run.sh agent render halo --quality cinema --dry-run
./run.sh agent render halo --quality cinema
```

Use `--quality quick` for MetalFX lighting drafts, `--quality master` for eight native samples or `--codec h264` for SDR delivery. [See how the presets work](STUDIO.md#choosing-render-quality).

## Films

### Four techniques to try

Each silent MP4 pairs with an editable example. The camera, motion, lighting and materials are in the source.

| Film | Look for | Source |
| --- | --- | --- |
| [Halo · 1080p60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Halo-Native-Cinema-1080p60.mp4) | The light strips reflected in a moving view of the sphere | [JSON](examples/halo.json) |
| [Escapement · 4K60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Escapement-4K60.mp4) | Focus shifting from the front of the dial to its gears | [Python](examples/escapement.py) |
| [The Crossing · 4K60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/The-Crossing-4K60.mp4) | A camera tracking a walking character above water | [Python](examples/crossing.py) |
| [Afterglow · 4K60](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Afterglow-4K60.mp4) | The eyes leading a head turn | [Python](examples/afterglow.py) |

### Astra 6.3 Orrery

[![A solar eclipse reveals a brass orrery with orbiting planets and the Astra 6.3 title](docs/astra-orrery.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/astra-orrery-4k60)

[**Download Astra in 4K60**](https://github.com/embwl0x/ashen-engine/releases/download/astra-orrery-4k60/Astra-6.3-Orrery-4K60.mp4) · 8 seconds · stereo · 95 MiB

For an editable film with a score, try [Astra 6.3 · The Tidal Engine](ASTRA.md) or [First Light](examples/observatory.py).

### Bridge flight

[![Flight through a burning arch toward the cathedral](docs/bridge-flight.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/mac-studio-sound)

[**Bridge with stereo sound**](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Bridge-Scored-1080p60.mp4) · [Silent original](https://github.com/embwl0x/ashen-engine/releases/download/mac-metal-rc6/Ashen-Metal-60fps.mp4) · [Full-resolution still](docs/bridge-metal.png) · 8 seconds · 1080p60 · 51 MiB each

Nick’s original flight uses a dedicated Metal renderer. The Bridge and Orrery animations run at 20 fps. Each downloadable film in those two sections contains 480 frames at 60 fps.

## Render Bridge on your Mac

Run these commands from the [full checkout](ONBOARDING.md#2-get-the-engine) with the original terrain and artwork.

```sh
./run.sh photo
./run.sh full --fps 60
```

The first command renders the arch. The second saves `Bridge-60fps.mp4`, PNGs, settings and a receipt in a fresh take folder. [Bridge controls](MAC.md#bridge)

## Credits

Surface measurements come from [ambientCG](https://ambientcg.com/) (CC0 1.0).

Head shapes for age, sex and weight come from [MakeHuman](https://www.makehumancommunity.org/) (CC0 1.0). The head model uses [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit) from the USC Institute for Creative Technologies, under the [MIT license](mac/studio/head.LICENSE).

The body mesh, shape targets and rig are from MakeHuman (CC0), gathered in [Anny](https://github.com/naver/anny) by NAVER LABS Europe.

Walks and runs were measured on [100STYLE](https://zenodo.org/records/8127870) by Ian Mason, Sebastian Starke and Taku Komura ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Dances and everyday movements were measured on data obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). That database was created with funding from NSF EIA-0196217. Ashen contains none of the recordings.

The [body measurements](CHARACTERS.md#measured-bodies) use height and body mass index curves based on [CDC NHANES 2015–18](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf).

Nick created and directed Ashen Engine and Ashen Reach. This is an independent fork of [Ashen Engine](https://github.com/nkieswetter/ashen-engine). Eligible original code is covered by the [Apache License 2.0](Ashen%20Core/LICENSE.txt).

The additions by embw_l0x are under the [Apache License 2.0](LICENSE). Keep the [notice](NOTICE) and check [artwork credits and terms](Ashen%20Core/WHAT_CAN_I_DO.md) when sharing a film.

Three contributors brought Ashen to Linux.

- [nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA, and added its Film and High quality, 3D models, solid letters, cloth, places from pictures and spoken dialogue.
- [qxp1X](https://github.com/qxp1X) made movies keep their color with FFmpeg 8, got X11 displays working and turned one picture into a figure on Linux.
- [ptyll](https://github.com/ptyll) brought sculpting to Linux, with skin, eyes, hair and cloth lit as on the Mac. Everywhere, they made the color of one stroke stay on that stroke, taught figures to skate, let hair follow lines you draw and made crowds that share a body lighter to draw.

Their code is copyright of its authors.

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. The Bridge demo uses the original camera path and filtered textures, rendered in Metal at 60 fps. Its README animation is a reduced preview. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

See the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the original credits, licence terms and disclaimers.
