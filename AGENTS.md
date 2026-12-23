# Ashen on Apple Silicon

Work from the root of [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). [Feature index](FEATURES.md) · [Shot and MCP reference](STUDIO.md) · [Troubleshooting](MAC.md#troubleshooting)

## What did the user ask for?

- **Engine improvements** — use the relevant open item or documented limit in [the quality checklist](QUALITY.md) within the requested scope. Record render evidence and remaining limits. Keep the source for useful examples and clean up only the disposable reviews you created.
- **Setup** — reuse the current install. For a mounted DMG, follow [disk image setup](ONBOARDING.md#2-get-the-engine) and work from the installed copy. For a new terminal download, choose the [Mac engine ZIP](ONBOARDING.md#2-get-the-engine) unless the user needs the original Bridge assets or full repository. Follow [Mac setup](ONBOARDING.md) through step 3. Verify one preview and its Metal receipt. Reuse the installer preview when available. Show the still, checkout path, GPU and any relevant limits. If there’s no brief yet, stop here and ask “What would you like to see?”
- **A new idea** — reuse the checkout or complete setup first. Choose unspecified details creatively. Ask only when a missing decision blocks the shot.
- **A revision** — start with the previous take’s `scene.json` or revision ID for JSON, or the working `shot.py` and its assets for Python. Recover quality and delivery settings from `receipt.json`. Save changes separately and keep the earlier take.

Keep the original `Ashen Core/` and `Ashen Bridge/` kits intact. On Windows use [the Windows guide](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md). A hosted agent without Mac access can supply source and a launch command. Claim a render only when you have its output.

## Connect from any local agent

Use `./run.sh agent preview start` with terminal access alone. For a tool that launches processes, [pipe one JSON object](STUDIO.md#one-json-request) to `./run.sh agent call` and parse stdout. No plugin or agent-specific code is required. Use `./run.sh agent describe` for action names or `./run.sh agent describe render quality` for one field. On older installations without `agent call`, use the ordinary CLI commands below. MCP clients can use `./run.sh agent serve`.

## Turn a brief into a film

Check `./run.sh agent capabilities` or MCP `ashen_capabilities` for GPU support. Honor the requested subject, motion, framing, duration, sound and format. The default shareable film is 1080p60 H.264 MP4.

| Need | Route |
| --- | --- |
| Editable scene or small change | `./run.sh agent guide` gives a small scene. Use `./run.sh agent schema` for exact fields. [JSON and tracks](STUDIO.md#data-edits-and-agent-tools) |
| People and movement | [Character guide](CHARACTERS.md) · [Editable person](examples/person.json). Use `./run.sh agent describe person` for proportions and gestures. Inspect `gait`, `contacts` and sole positions, then check the silhouette and foot contact in motion. |
| High-quality motion and fine detail | [Film and focus](STUDIO.md#film-and-focus). Use `--quality film` across boards, previews and final export. Automatic at 4K. Check `plan.scene_samples` before a long movie. |
| High frame rate | Check `./run.sh agent describe render fps` or `frame_rates` in capabilities. Use [120 fps](STUDIO.md#render-at-120-fps) when requested. Verify the movie's frame count, duration and rate. Report render time separately. |
| Polished metal, hard surfaces and reflections | Choose `--quality cinema` for native ray lighting. [Automatic geometry](STUDIO.md#automatic-geometry) applies to all presets. Check `geometry.budget_limited` in the receipt. Use `--geometry original` for deliberate facets. |
| A picture the user wants brought to life | Run `./run.sh agent bring PICTURE`, look at the sheet in `look`, do what `do` says, then run `next`. Repeat until `ready` is true. [Picture guide](PICTURES.md) |
| A person, creature or thing made from scratch | Run `./run.sh agent sculpt NAME`, with `--start person` for a human. Look at the sheet in `look`, do what `do` says and send `change`. Repeat until it looks right, then run `move` to see it walk, wave or fly. [Sculpting guide](SCULPTING.md) |
| Connected MCP client | Call `ashen_preview` with `{"scene":"start"}` or the user's scene. [All 15 tools](STUDIO.md#all-15-tools) accept data only. [Client setup](STUDIO.md#connecting-an-mcp-client) |
| Music, sound effects or recordings | Add `--soundtrack auto` to a render or use `./run.sh agent score MOVIE` on a finished film. MCP uses `ashen_score` with the returned `take`. [Sound guide](SOUND.md) · [Original music](examples/ashen_theme.json) |
| Original meshes, shaders or sample synthesis | Write a trusted Python file in a fresh folder. Review before executing, even for dry runs. [Short example](STUDIO.md#python-shots) · [Complete film](examples/observatory.py) |
| Fields, crowds, waves or wind | Place copies with [`s.swarm`](STUDIO.md#swarms-and-cloth) and bend them on the GPU with the [`MOVE` hook](STUDIO.md#custom-metal). Give each kind of surface a whole-number `tag` so its shader stays small. Start from [Meadow](examples/meadow.py). |
| A room lit by bulbs or tubes, a hologram or a ghost | Add [`lamps`](STUDIO.md#lamps) to the scene and draw with `--lighting gi`. See-through and glowing surfaces use the [`MATERIAL` hook](STUDIO.md#custom-metal) in Python with `--subframes 24`. |
| Multiple shots with music and titles | [Astra 6.3](ASTRA.md) shows the five shots, render flags and edit points. Use the local CLI for Python. Preview at 4.95 seconds to check the mechanism. |
| Original Bridge flight | `./run.sh photo` for the arch and `./run.sh full --fps 60` for the movie. [Bridge guide](MAC.md#bridge) |

Replace `SCENE` with a `.json` path, a saved revision or a name from `./run.sh agent describe`. For Python replace `FILE.py` with the trusted script path. The examples below ship in Studio Director. If a requested example is missing, [upgrade alongside the existing installation](ONBOARDING.md#2-get-the-engine). Keep the original takes and use their scene files for revisions.

| Starting point | Discover one control | Review |
| --- | --- | --- |
| [reverse, daybreak](DIRECTING.md) | `agent describe scene cuts` | Inspect the active view and focus on both sides of a cut. |
| [windwalk](MOVEMENT.md) | `agent describe person ground` | Check sole positions, balance, pack and coat clearance. |
| [dialogue](PERFORMANCE.md) | `agent describe person speech` | Add `--mix @examples/dialogue.mix.json` and compare voice timing with the mouth. |
| [keyfall, shallows](DYNAMICS.md) | `agent describe object drop` | Add `--impacts` to keyfall. Check contact times and spray. |
| [glass](OPTICS.md) | `agent describe material transmission` | Use `--lighting reflections` for refraction. |
| [Footsteps and speech](SOUND.md#dialogue-and-room-sound) | `agent describe render surfaces` | Run `./run.sh agent call < examples/foley.request.json` and check `plan.sound.footfall_counts`. |

Prefix each discovery command with `./run.sh`. For MCP use `ashen_guide`, `ashen_schema` and the render tool's input schema.

For [prop handling](CHARACTERS.md#pick-up-a-prop), check `./run.sh agent describe person grasp` on the installed copy. Use `./run.sh agent inspect pickup --at 1.45` to see a hold. Check `grasp_summary` for missed contacts after rendering.

For a sequence of actions, run `./run.sh agent validate arrival` and check `routes.hero.cut_short`. Try `./run.sh agent render arrival --footsteps` to hear the contacts or `./run.sh agent call < examples/gesture.request.json` to see a hand close-up.

| Step | JSON | Python |
| --- | --- | --- |
| Storyboard | `./run.sh agent board SCENE` | `./run.sh shot FILE.py board` |
| Still | `./run.sh agent preview SCENE --at 0` | `./run.sh shot FILE.py preview --at 0` |
| Plan | `./run.sh agent render SCENE --dry-run` | `./run.sh shot FILE.py render --dry-run` |
| Export | `./run.sh agent render SCENE` | `./run.sh shot FILE.py render` |

## When the brief includes sound

Check `sound` in the capability report. Music and effects WAVs work after setup. Movies with sound and spoken dialogue need FFmpeg. Check `sound.dialogue` for local voice support. Scoring an existing movie also needs ffprobe.

- **New film** — add `--soundtrack auto` to the plan and render. For a precise hit, use `--soundtrack cinematic --cue 2:reveal` with the time in seconds. A plain JSON render is silent. For dropped objects add `--impacts`. For a talking character, pair [mouth poses](PERFORMANCE.md) with [timed dialogue](SOUND.md#dialogue-and-room-sound).
- **Audio only** — run `./run.sh agent sound 8 --mix @examples/ashen_theme.json` or call `ashen_sound` with `seconds` and [musical parts or cues](SOUND.md#direct-a-mix).
- **Change the score** — reuse the returned movie `take` with `./run.sh agent score TAKE --replace-audio --soundtrack ambient` or `ashen_score` with `replace_audio: true`. Omit the replacement flag to layer sound over the first audio track. The CLI also accepts a movie path.

Deliver the returned `file` and keep the mix for edits. For a Studio render, `film.mp4` or `film.mov` is the silent picture. The full audio settings are in the receipt under `plan.sound` for rendered scenes or `sound` for standalone audio commands.

## Check and deliver

1. Inspect the six-frame board before export. Preview important moments with `--at` in seconds. Edit a moving property’s track when it overrides a static value.
2. Repeat quality flags and `--fps` on each draw. Use `--size` on preview and render, and `--codec` only on render. [4K60 example](STUDIO.md#a-4k60-shot) · [Presets](STUDIO.md#choosing-render-quality)
3. Check exit status or MCP `isError`. Use `path` and `message` to repair errors. Pass the returned JSON revision to subsequent calls.
4. [Verify the take](STUDIO.md#verify-a-take). Return the movie, editable source location, duration, dimensions, playback rate and audio status. Distinguish internal and output resolution. Keep takes local unless the user asks to share them.
