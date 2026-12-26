# Ashen Engine for Linux · Studio Director

This folder is the extracted engine. It draws through OpenGL without a display, on a GPU or on the CPU alone. Install the [system packages and uv](LINUX.md#set-up), then run:

```sh
./run.sh setup
./run.sh agent preview start --quality film
```

Open the PNG at `file`. The first setup downloads Python and the locked dependencies, FFmpeg included.

Give `AGENTS.md` to an agent, or try the scenes yourself:

```sh
./run.sh agent render reverse --quality film
./run.sh agent preview glass --quality high
./run.sh shot examples/observatory.py render --quality film --size full
```

`film` gives the same look as the Mac's Film quality. `high` adds reflections, see-through glass and bounced light from what is on screen. `LINUX.md` has [the qualities and their times](LINUX.md#quality) and [what differs from the Mac](LINUX.md#what-differs-from-the-mac). `STUDIO.md` covers scenes, Python shots and MCP. Models, sculpting, figures from one picture and places from a picture work here. Figures from several pictures need a Mac.

This package has everything but the original Bridge flight, whose terrain and textures are in the [full repository](https://github.com/embwl0x/ashen-engine).

`LICENSE` and `NOTICE` cover this version. Based on Ashen Engine by Nick, copyright 2026. Linux and CUDA rendering by [nirzaf](https://github.com/nirzaf). See the LICENSE.txt, NOTICE and NOTICES.md files under Ashen Core and Ashen Bridge for credits and terms.
