# Ashen Engine for Apple Silicon

Make short films on a Mac with native Metal rendering. Give a local agent a brief, edit a JSON scene, or write a Python shot with custom Metal shaders and sound. This independent fork of [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine) includes the original Bridge flight.

[**Agent instructions**](AGENTS.md) · [**Features**](FEATURES.md) · [**Mac setup**](ONBOARDING.md) · [**MCP tools**](STUDIO.md#connecting-an-mcp-client) · [**Python shots**](STUDIO.md#python-shots) · [**Linux**](LINUX.md) · [**Download source**](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip)

## Astra 6.3 · The Tidal Engine

[![A traveler crosses a causeway under an eclipse, a brass instrument turns and the camera dives into a field of ice](docs/astra-tidal-engine.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/astra-tidal-engine-4k60)

[**4K60 original · 310 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-4K60.mp4) · [**1080p60 download · 40 MiB**](https://github.com/embwl0x/ashen-engine/releases/download/astra-tidal-engine-4k60/Astra-6.3-The-Tidal-Engine-1080p60.mp4) · [Editable source](examples/astra_tidal_engine.py) · [Recreate the film](ASTRA.md)

The full 17.5-second film has a stereo score and 1,050 frames rendered on Apple Silicon. The silent animation above shows excerpts at about 15 fps. Listen for the mechanical pulse and the pause before the title. One Python shot builds the traveler, mechanism, ice field, eclipse, lettering and score with no external art or audio files.

## Give this repo to your agent

**1. Set up once.** Send this to an agent with terminal access on your Apple Silicon Mac.

> Set up https://github.com/embwl0x/ashen-engine on my Mac. Follow AGENTS.md, show me a Metal preview and ask for my idea when it’s ready.

The agent checks your Mac, reuses an existing copy or installs Ashen, then renders one still. You may need to accept Apple’s developer tools installer. Keep the folder the agent gives you so you can reopen it in a new session.

**2. Give it an idea.** A sentence is enough.

> Here’s my idea. Skim across a black lake at dawn. As the camera rises, reveal a city of gold rings reflected in the water. Make a five-second widescreen film I can share.

The agent can build the scene, check a storyboard and deliver the movie with editable source. For a revision, try “Keep the camera move, make the rings copper and slow the reveal.” Ashen runs locally without a model account or API key.

For a character shot, try “Follow a walker from the side, then move in for a portrait.” Ashen generates [stylized adult characters](CHARACTERS.md) from geometry and motion controls. See [The Crossing](examples/crossing.py) for a tracking shot and [Afterglow](examples/afterglow.py) for a close-up. Both run without external models or motion clips.

## Manual setup

You’ll need Apple Silicon, Apple Command Line Tools or Xcode, and [uv](https://docs.astral.sh/uv/getting-started/installation/). [Start here if anything is missing](ONBOARDING.md).

```sh
git clone https://github.com/embwl0x/ashen-engine.git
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

## Film on Metal

Studio renders 4K movies with the Film preset by default. It samples the moving scene four times per frame and blends the light on the GPU. Use it for sweeping landscapes, fine lines, particles and custom shaders. The [mechanical dial](examples/escapement.py) demonstrates a moving focus plane.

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

Astra is a showcase film made with Core, custom Metal shaders and FFmpeg. For an editable film with a score, try [First Light](examples/observatory.py).

### Bridge flight

[![Flight through a burning arch toward the cathedral](docs/bridge-flight.webp)](https://github.com/embwl0x/ashen-engine/releases/tag/mac-metal-rc6)

[**Download Bridge in 1080p60**](https://github.com/embwl0x/ashen-engine/releases/download/mac-metal-rc6/Ashen-Metal-60fps.mp4) · [Full-resolution still](docs/bridge-metal.png) · 8 seconds · silent · 51 MiB

Nick’s original flight uses a dedicated Metal renderer. The Bridge and Orrery animations run at 20 fps. Each downloadable film in those two sections contains 480 frames at 60 fps.

## Render Bridge on your Mac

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
| Make and animate a person | [Character guide](CHARACTERS.md) · [Editable example](examples/person.json) |
| Export a 4K movie | [Choose resolution and lighting](STUDIO.md#choosing-render-quality) · [Choose a format](STUDIO.md#output) |
| Write a scene or a shader | [Shot API](STUDIO.md#python-shots) · [Metal hooks](STUDIO.md#custom-metal) · [Core constructors](Ashen%20Core/API.md#constructors-and-limits) |
| Understand the performance numbers | [Render times on an M5 Max](MAC.md#performance-on-the-m5-max) |
| Render headless on Linux, with or without a GPU | [Linux guide](LINUX.md) |
| Use the original Windows kits | [Windows guide](WINDOWS.md) |

## Credits

Nick created and directed Ashen Engine and Ashen Reach. This fork is an independent Mac adaptation. Eligible original code is covered by the [Apache License 2.0](Ashen%20Core/LICENSE.txt).

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. The Bridge demo uses the original camera path and filtered textures, rendered in Metal at 60 fps. Its README animation is a reduced preview. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

See the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) for the original credits, licence terms and disclaimers.
