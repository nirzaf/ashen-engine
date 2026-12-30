# Ashen for Linux

Give a local agent this folder, your film idea and [AGENTS.md](../../../AGENTS.md). OpenGL needs no display, even on CPU.

Install [packages and uv](../../../LINUX.md#set-up) first. Check ARM64 build tools, C++ for cloth, sculpture and places, and eSpeak NG for speech.

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

Setup fetches Python and locked packages including FFmpeg. Check the device, `file` and `receipt`. Keep this folder.

- [Start a film](../../../AGENTS.md#first-picture) · `./run.sh agent board metropolis` shows six moments. Film is the default. [High](../../../LINUX.md#quality) adds screen-space light.
- [Places from pictures](../../../PICTURES.md#a-whole-picture-as-a-place) · `./run.sh agent bring citadel`. Outline foreground objects in your own pictures. [A figure from one picture](../../../PICTURES.md) · `./run.sh agent bring fox`. Several sides of one figure need a Mac.
- [Models](../../../LINUX.md#import-a-model) · `./run.sh agent bring FILE.glb`. [Sculpting](../../../SCULPTING.md) · `./run.sh agent sculpt NAME --start traveler`.
- [Other ideas](../../../FEATURES.md) · [Linux limits](../../../LINUX.md#what-differs-from-the-mac) · [Optional CUDA](../../../gpu/README.md)

Linux, CUDA, places from pictures and speech by [nirzaf](https://github.com/nirzaf). Movie colour and X11 support by [qxp1X](https://github.com/qxp1X). Sculpting and stroke colour by [ptyll](https://github.com/ptyll).

The original Bridge flight needs terrain and textures from the [full repository](https://github.com/embwl0x/ashen-engine).

`LICENSE` and `NOTICE` cover this version. Based on Ashen Engine by Nick, copyright 2026. See the LICENSE.txt, NOTICE and NOTICES.md files under Ashen Core and Ashen Bridge for credits and terms.
