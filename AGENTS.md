# Ashen · Studio City

Make the film the user asked for. Choose missing details unless a decision blocks the shot. Work from the folder with `run.sh`. Keep originals and takes local unless asked to share. Review Python and local imports before execution, even for dry runs.

Reuse the user's engine (often `~/Ashen` on Mac). For a new install use [Mac setup](ONBOARDING.md) (ZIP for a terminal) or [Linux setup](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) (local `LINUX.md`). Bridge needs the full repository. [Windows](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) uses separate kits. Check `./run.sh agent capabilities`. Offer an update if the reply includes `update`. For setup alone, show one verified preview, folder, device and limits, then ask “What would you like to see?”

## First picture

Commands follow `./run.sh`. Choose the closest start.

| Wish | Start |
| --- | --- |
| Whole place | Adapt [Metropolis](examples/metropolis.json) or [Harbour](examples/harbour.py). `agent describe s.city,s.land,s.world`. A plain JSON city is a 2 m tile. Give it `town` or `size` for streets. |
| Someone speaking | Copy [mouth keys](examples/dialogue.json) to `takes/idea.json` and [voice mix](examples/dialogue.mix.json) to `takes/voice.json`. Match both timelines. Render with `--mix @takes/voice.json` ([speech](PERFORMANCE.md), eSpeak NG on Linux). |
| Picture, several sides of one figure, 3D file | `agent bring PICTURE`, `agent bring FOLDER --kind person` or `agent bring FILE.glb`. [Places](PICTURES.md#a-whole-picture-as-a-place), [models](MODELS.md) and [figures from one picture](PICTURES.md) on both systems, from several sides on Mac. |
| Blender, Godot, Unity, Unreal, any file or program | `agent export SCENE` or `agent export SHOT.py` (one way). For JSON use `agent bring FILE` for changes or `agent link SCENE` for both at once. Use `agent bring FILE --kind scene` for a new world. [Connect](CONNECT.md) also teaches unknown kinds. |
| Original character or prop | `agent sculpt NAME --start traveler` or `--start blank` · [Sculpt](SCULPTING.md) · [Actions](CHARACTERS.md#deeds) |
| Several shots | `agent film NAME`, edit [takes/films/NAME/film.json](FILMS.md), rerun for a draft. Even a ready draft needs `agent film NAME --final`. Check the final sheet, findings and audio. Deliver `movie` and sources. |
| Revision | Recover settings from `receipt.json`. Start from `scene.json`, revision ID or `shot.py` with assets. Change any overriding track. [Save separately](STUDIO.md#edit-without-losing-a-take). |
| Anything else | [Feature index](FEATURES.md) or `agent describe "how do I make letters glow"` |

For bring, sculpt and film, open `look` if present and follow `do` until `ready`. Check `next` first. Fix findings before rendering a sculpture. For models, fix `missing` with `change`, check `notes` and adapt `use`.

## Single shot

1. Try `agent describe object bottle` with the desired shape. Adapt its framed `json` or `python` into `takes/idea.json` or `takes/idea.py`. Animate the subject or add a `camera.eye` track as in [Metropolis](examples/metropolis.json). Metres, Z up, front −Y, degrees. Python `t` is seconds, `s.u` runs from 0 to 1.
2. Run `agent validate takes/idea.json` or `agent validate takes/idea.py`. Read `checked`, any `found` and `estimate.assumes`. Run `agent board takes/idea.json` or `shot takes/idea.py board`. Open `file`. Check framing, motion and contacts. Fix and repeat. For detail use `preview` with `--at SECONDS`.
3. Replace `board` with `render`. Expect Film and 1080p60 H.264 by default. Repeat quality and fps on each draw. For [sound](SOUND.md) try `--soundtrack auto`, `--footsteps` or `--impacts`. Plan long draws with `--dry-run` and check `plan.scene_samples`. Even a dry run needs Metal on Mac.
4. Check exit status or MCP `isError`. [Fix errors](STUDIO.md#when-something-fails). Run `agent watch MOVIE` on the returned `file`, inspect `look` and any `found`, listen and [verify the receipt](STUDIO.md#verify-a-take). Deliver that file and editable source, duration, output and internal sizes, fps and audio status. Report render time separately. If blocked, give source, launch command and what remains unchecked.

## Other requests

- [Mac viewer](MAC.md#open-a-film-and-change-it) · `app` watches work. `show PATH` opens it. While the user watches, leave `agent listen` running in the background. Act on `person_watching` first, then listen again. Read `on`, `change` and `only_this`. Retry with `agent point TAKE X Y --at S`.
- [JSON](STUDIO.md#one-json-request) · `agent call` reads stdin. [MCP](STUDIO.md#connecting-an-mcp-client) · `agent serve`, use `ashen_guide` with `ask`.
- Engine work · Start with the relevant [open limit](QUALITY.md). Pass a plain module function and items to [crew](mac/studio/crew.py) via `each` or `every` for reuse. Never start threads or processes for speed or specify core counts. Record evidence and limits. Keep useful sources and both original kits intact. Clean up only your disposable reviews.
