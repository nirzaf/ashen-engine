# Ashen for Apple Silicon

Keep this folder with your takes. Give a local agent its path and your idea.

> Follow AGENTS.md. Fly from a shop window up over a harbour at dusk. Check the film and give me the movie and editable scene.

**From the Mac app** · Setup is included. Use the folder the app shows. Open **Live** to watch or [change a shot](../../MAC.md#open-a-film-and-change-it).

**From the ZIP** · Check [Mac prerequisites](../../ONBOARDING.md#1-find-the-mac-and-check-the-tools), then run `./run.sh setup`. Setup downloads Python and the locked packages.

```sh
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

Open `file` and verify the Metal device in `receipt`. Reuse a verified installer take when available. Continue with [the brief](../../AGENTS.md#first-picture). [Troubleshooting](../../MAC.md#troubleshooting)

- For a place, adapt [Harbour](../../examples/harbour.py) or run `./run.sh agent describe s.city,s.world`.
- For a spoken line, match [mouth keys](../../examples/dialogue.json) to [voice](../../examples/dialogue.mix.json). Try `./run.sh agent render dialogue --mix @examples/dialogue.mix.json`.
- See the [feature index](../../FEATURES.md), [several shots](../../FILMS.md), [sound](../../SOUND.md) or [MCP](../../STUDIO.md#connecting-an-mcp-client).

This package contains the Mac engine and selected Core sources. The original Bridge scene requires terrain and textures from the [full repository](https://github.com/embwl0x/ashen-engine). Downloadable videos and audio previews are optional.

`LICENSE` and `NOTICE` cover this version. Based on Ashen Engine by Nick, copyright 2026. See the LICENSE.txt, NOTICE and NOTICES.md files under Ashen Core and Ashen Bridge for credits and terms. This independent Mac adaptation adds Metal rendering, Studio tools and audio.
