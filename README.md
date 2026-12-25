# Ashen Engine for Apple Silicon

Make short films on a Mac with native Metal rendering, or on [Linux](LINUX.md) with OpenGL. Give a local agent a brief, edit a JSON scene, or write a Python shot with custom Metal shaders and sound. This independent fork of [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine) includes the original Bridge flight.

[**Download Mac DMG**](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.dmg) · [**Engine ZIP**](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.zip) · [**Agent instructions**](AGENTS.md) · [**Features**](FEATURES.md) · [**Films**](FILMS.md) · [**Sound**](SOUND.md) · [**Mac setup**](ONBOARDING.md) · [**MCP tools**](STUDIO.md#connecting-an-mcp-client) · [**Python shots**](STUDIO.md#python-shots) · [Full source with Bridge](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip)

[**Linux engine**](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) · [Linux setup](LINUX.md) · [Optional NVIDIA CUDA backend](gpu/README.md)

## Astra 6.3 · The Tidal Engine

[![A traveler crosses a causeway under an eclipse, a brass instrument turns and the camera dives into a field of ice](docs/astra-tidal-engine.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/astra-tidal-engine-4k60)

[**4K60 original · 310 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-4K60.mp4) · [**1080p60 download · 40 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-1080p60.mp4) · [Editable source](examples/astra_tidal_engine.py) · [Recreate the film](ASTRA.md)

The full 17.5-second film has a stereo score and 1,050 frames rendered on Apple Silicon. The silent animation above shows excerpts at about 15 fps. Listen for the mechanical pulse and the pause before the title. One Python shot builds the traveler, mechanism, ice field, eclipse and lettering. A single line selects the built-in `astra` score. The film uses no external art or audio files.

## Give this repo to your agent

**1. Set up once.** Send this to an agent with terminal access on your Apple Silicon Mac.

> Set up https://github.com/embwl0x/ashen-engine on my Mac. Follow AGENTS.md, show me a Metal preview and ask for my idea when it’s ready.

The agent checks your Mac, reuses an existing copy or installs Ashen, then renders one still. You may need to accept Apple’s developer tools installer. Keep the folder the agent gives you so you can reopen it in a new session.

**2. Give it an idea.** A sentence is enough.

> Here’s my idea. Skim across a black lake at dawn. As the camera rises, reveal a city of gold rings reflected in the water. Make a five-second widescreen film I can share.

The agent can build the scene, check a storyboard and deliver the movie with editable source. For a revision, try “Keep the camera move, make the rings copper and slow the reveal.” Ashen runs locally without a model account or API key.

For a character shot, try “Follow a walker from the side, then move in for a portrait.” Ashen generates [stylized adult characters](CHARACTERS.md) from geometry and motion controls. See [The Crossing](examples/crossing.py) for a tracking shot and [Afterglow](examples/afterglow.py) for a close-up. Both run without external models or motion clips.

## A whole film from one list

```sh
./run.sh agent film lightkeeper
./run.sh agent film lightkeeper --final
```

[The Lightkeeper](examples/lightkeeper) is four shots and one short [list](examples/lightkeeper/film.json). Ashen draws them side by side, blends and joins them, adds music, effects and titles, then watches the film from start to end. Your agent gets one picture of all of it and a list of what a person would notice, such as a jump, a black stretch or a hit that misses its sound. Change one shot and only that one is drawn again. A large finished film also comes as a smaller copy to upload and one for a phone. [Make your own](FILMS.md)

## Connect any agent with terminal access

The [newest download](https://github.com/embwl0x/ashen-engine/releases/latest) includes [an app that shows every shot while it is drawn](ONBOARDING.md), [hair and clothes that swing](SCULPTING.md#hair-and-clothes-that-move), [a way out to Blender, game engines and the iPhone](MODELS.md#open-it-somewhere-else), [figures made from a few pictures of a person](PICTURES.md#a-person-from-several-pictures), [pictures you can fly through](PICTURES.md#a-whole-picture-as-a-place), [whole films from a list of shots](FILMS.md), [your own 3D models](MODELS.md), [people and creatures sculpted from scratch](SCULPTING.md), [people shaped after a picture](SCULPTING.md#make-it-look-like-a-picture), [pictures that come to life](PICTURES.md), [lamps, spotlights and beams of light](STUDIO.md#lamps), [titles and playing screens](FILMS.md#titles), [wind and bending shapes](STUDIO.md#custom-metal), [swarms and cloth](STUDIO.md#swarms-and-cloth), [camera cuts and focus pulls](DIRECTING.md), [terrain and wind](MOVEMENT.md), [speaking portraits](PERFORMANCE.md), [water and falling props](DYNAMICS.md), [glass and area lights](OPTICS.md) and [dialogue mixing](SOUND.md#dialogue-and-room-sound).

Studio defaults to 1080p60 and supports [up to 120 fps](STUDIO.md#render-at-120-fps). Direct [routes](CHARACTERS.md#direct-a-route), [prop handling](CHARACTERS.md#pick-up-a-prop) and [automatic footsteps](SOUND.md#follow-a-character). See [render checks and current limits](QUALITY.md).

Use the launcher directly. Ashen accepts command flags or a [single JSON request](STUDIO.md#one-json-request) over standard input. MCP is optional. Run these commands after setup to list built-in scenes, inspect one control and preview a shot.

```sh
./run.sh agent describe
./run.sh agent describe camera focus
printf '%s\n' '{"action":"preview","scene":"reverse","at":1.2}' | ./run.sh agent call
```

## Render on Linux

The Linux launcher renders Core, Studio and Bridge headlessly through OpenGL and EGL. It can use a GPU or Mesa llvmpipe on the CPU. Install the [Linux prerequisites](LINUX.md#set-up), download the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) and run `./run.sh setup`. It makes [whole films](FILMS.md) too, with lamps, beams of light, metal, glass and titles, and draws [your own 3D models](LINUX.md#import-a-model), [solid letters](LINUX.md#solid-letters) and [cloth in the wind](LINUX.md#cloth-and-strands). Turning pictures into figures or places and sculpting need a Mac. `--quality film`, the default, gives the Mac's film look and `--quality high` adds screen-space occlusion, reflections and bounce light ([Linux quality](LINUX.md#quality)). For Core and Studio on NVIDIA workers, see the [CUDA guide](gpu/README.md). The Mac launcher continues to use Metal.

## Manual setup

You’ll need Apple Silicon, macOS 13 or later, Apple Command Line Tools or Xcode, and [uv](https://docs.astral.sh/uv/getting-started/installation/). [Start here if anything is missing](ONBOARDING.md).

**Mac app.** Open the [Mac DMG](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.dmg), drag Ashen to Applications and choose **Set Up Ashen**. It puts the engine in `~/Ashen`, ready to use, or brings the Ashen you already have up to date, and shows everything your agent makes while it is being drawn. Nothing else to install. When there is a newer Ashen it says so and brings the app and the engine up to date with one click.

**Terminal installation.** Download the [Mac engine ZIP](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.zip) and extract it. The engine includes Metal, Studio, the agent tools, editable examples, sound synthesis and guides. First setup downloads Python and the pinned packages. Movies with sound and dialogue need nothing more. The original Bridge demo needs the [full source with artwork](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip).

In Terminal, start in the folder containing the extracted `ashen-engine` directory.

```sh
cd ashen-engine
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start
```

Open the PNG at `file` and check the Metal device in `receipt`. [Troubleshooting](MAC.md#troubleshooting)

## First render

For an optional example film, run

```sh
./run.sh agent board halo
./run.sh agent render halo
```

The board shows six moments from [Halo](examples/halo.json). The render creates a silent three-second H.264 movie at 1080p60. Each command that renders a shot prints JSON with a `file` path and a `receipt` under `takes/`.

## Music and sound effects

[**Listen to the Ashen theme**](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Ashen-Theme.wav) · [**Watch Bridge with sound**](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Bridge-Scored-1080p60.mp4)

Add `--soundtrack auto` to a render for orchestral music and accents timed to likely cuts. You can also score an existing video without redrawing a frame, or compose a theme with a few lines of notes.

```sh
./run.sh agent render halo --soundtrack auto
./run.sh agent sound 8 --mix @examples/ashen_theme.json
./run.sh agent score /path/to/movie.mp4 --soundtrack cinematic --cue 2:reveal
```

The engine synthesizes stereo WAVs locally. On a Mac, movies with sound, imported clips and dialogue work without installing anything else. Dialogue uses the installed macOS voice. [Sound guide](SOUND.md) · [Editable theme](examples/ashen_theme.json) · [Bridge cue sheet](examples/bridge_sound.json)

## Film on Metal

Studio renders with the Film preset by default, at every size. It samples the moving scene four times per frame and blends the light on the GPU. Use it for sweeping landscapes, fine lines, particles and custom shaders. The [mechanical dial](examples/escapement.py) demonstrates a moving focus plane.

```sh
./run.sh shot examples/escapement.py board --quality film --aperture 4
./run.sh shot examples/escapement.py render --size 4k --fps 60 --aperture 4 --subframes 12
```

Use `--quality standard` for the faster single-pass look. [Film controls and render cost](STUDIO.md#film-and-focus) · [All presets](STUDIO.md#choosing-render-quality)

## Cinema on Metal

| Standard | Cinema |
| --- | --- |
| [![Sphere in the Halo corridor with raster lighting](docs/halo-standard-preview.webp)](docs/halo-standard.webp) | [![The same sphere reflecting the corridor behind the camera](docs/halo-cinema-preview.webp)](docs/halo-cinema.webp) |

Both SDR previews show Halo at 1.5 seconds. Open either image at native 4K to inspect the light strips in the sphere and the rings reflected in the floor.

Studio automatically smooths curves and rounds the edges of boxes and cylinders. [Geometry settings](STUDIO.md#automatic-geometry) apply across CLI, Python shots and MCP. Cinema combines four native-resolution samples per frame with adaptive ray-traced reflections, one diffuse bounce and 10-bit HDR video.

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

Astra is a showcase film made with Core, custom Metal shaders and an original score. For an editable film with a score, try [First Light](examples/observatory.py).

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

The first command renders the arch. The second saves `Bridge-60fps.mp4`, PNGs, settings and a receipt in a fresh take folder. Allow about 2 GB for setup and a full take. [Bridge controls](MAC.md#bridge)

## Guides

| I want to… | Start here |
| --- | --- |
| Install Ashen or resume work on a Mac | [Setup](ONBOARDING.md) · [Troubleshooting](MAC.md#troubleshooting) |
| Direct a film with an agent | [Agent guide](AGENTS.md) · [Plain-text index](llms.txt) · [JSON revisions](STUDIO.md#data-edits-and-agent-tools) · [MCP connection](STUDIO.md#connecting-an-mcp-client) |
| Watch your agent work in a Mac app | `./run.sh app` |
| Make a film of several shots, or check a finished one | [Film guide](FILMS.md) · `./run.sh agent film lightkeeper` · `./run.sh agent watch movie.mp4` |
| Score a film or make a WAV | [Sound guide](SOUND.md) · [Write a theme](SOUND.md#compose-a-theme) · [Mix recordings](SOUND.md#add-recordings-or-revise-a-movie) |
| Make and animate a person | [Character guide](CHARACTERS.md) · [Body and gesture example](CHARACTERS.md#change-a-build-and-gesture) · [Editable scene](examples/person.json) |
| Fly through a picture | [A picture as a place](PICTURES.md#a-whole-picture-as-a-place) · `./run.sh agent bring citadel` |
| Bring a drawing or photo to life | [Picture guide](PICTURES.md) · `./run.sh agent bring fox` |
| Turn pictures of one person from several sides into a figure that moves | [Several pictures](PICTURES.md#a-person-from-several-pictures) · `./run.sh agent bring FOLDER` |
| Bring in your own `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` model with its pictures, bones and clips | [Model guide](MODELS.md) · `./run.sh agent bring robot.glb` |
| Sculpt a person, a creature or any object | [Sculpting guide](SCULPTING.md) · `./run.sh agent sculpt sam --start person` |
| Open what you made in Blender, a game engine, a web page or on an iPhone | [Export guide](MODELS.md#open-it-somewhere-else) · `./run.sh agent export sam` |
| Direct a performance | [Walk to a bench with footsteps](CHARACTERS.md#direct-a-route) · [Animate a pointing hand](CHARACTERS.md#inspect-a-hand) |
| Pick up a prop | [Timed grasps](CHARACTERS.md#pick-up-a-prop) · [Mug](examples/pickup.json) · [Two-hand carrier](examples/carrier.request.json) |
| Review film quality | [Improvement list and shot review priorities](QUALITY.md) |
| Export a 4K movie | [Choose resolution and lighting](STUDIO.md#choosing-render-quality) · [Choose a format](STUDIO.md#output) · [Render at 120 fps](STUDIO.md#render-at-120-fps) |
| Write a scene or a shader | [Shot API](STUDIO.md#python-shots) · [Metal hooks](STUDIO.md#custom-metal) · [Core constructors](Ashen%20Core/API.md#constructors-and-limits) |
| Understand the performance numbers | [Render times on an M5 Max](MAC.md#performance-on-the-m5-max) |
| Use the original Windows kits | [Windows guide](WINDOWS.md) |

## Credits

Nick created and directed Ashen Engine and Ashen Reach. This fork is an independent Mac adaptation. Eligible original code is covered by the [Apache License 2.0](Ashen%20Core/LICENSE.txt).

What embw_l0x added is under the [Apache License 2.0](LICENSE) too. Use it, change it and sell what you make with it. If you share the code, pass on the license and the [notice](NOTICE). The films and pictures you make are yours.

The Linux version is the work of two contributors:

- [nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA, and added its Film and High quality, 3D models, solid letters and cloth.
- [qxp1X](https://github.com/qxp1X) made movies keep their color with FFmpeg 8 and got X11 displays working.

Their code is copyright of its authors.

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. The Bridge demo uses the original camera path and filtered textures, rendered in Metal at 60 fps. Its README animation is a reduced preview. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

See the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the original credits, licence terms and disclaimers.
