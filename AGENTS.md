# Ashen on Apple Silicon

Work from the root of [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). [Feature index](FEATURES.md) · [Shot and MCP reference](STUDIO.md) · [Troubleshooting](MAC.md#troubleshooting)

## What did the user ask for?

- **Engine improvements** — use the relevant open item or documented limit in [the quality checklist](QUALITY.md) within the requested scope. Record render evidence and remaining limits. Keep the source for useful examples and clean up only the disposable reviews you created.
- **Setup** — reuse the current install. With the Mac app, the engine is ready in `~/Ashen`, or in the folder of an Ashen that was on the Mac before and that the app brought up to date. The line the app copies for you names it. For a new terminal download, choose the [Mac engine ZIP](ONBOARDING.md#2-get-the-engine) unless the user needs the original Bridge assets or full repository. Follow [Mac setup](ONBOARDING.md) through step 3. Verify one preview and its Metal receipt. Reuse the installer preview when available. Show the still, checkout path, GPU and any relevant limits. If there’s no brief yet, stop here and ask “What would you like to see?”
- **A new idea** — reuse the checkout or complete setup first. Choose unspecified details creatively. Ask only when a missing decision blocks the shot.
- **A revision** — start with the previous take’s `scene.json` or revision ID for JSON, or the working `shot.py` and its assets for Python. Recover quality and delivery settings from `receipt.json`. Save changes separately and keep the earlier take.

Keep the original `Ashen Core/` and `Ashen Bridge/` kits intact. On Linux follow [the Linux guide](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) and render with `--quality film` or `high`; the same commands and scenes work there, a hosted workspace without a GPU included. On Windows use [the Windows guide](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md). An agent that can run neither can supply source and a launch command. Claim a render only when you have its output.

## Connect from any local agent

Use `./run.sh agent preview start` with terminal access alone. For a tool that launches processes, [pipe one JSON object](STUDIO.md#one-json-request) to `./run.sh agent call` and parse stdout. No plugin or agent-specific code is required. Use `./run.sh agent describe` for action names or `./run.sh agent describe render quality` for one field. On older installations without `agent call`, use the ordinary CLI commands below. MCP clients can use `./run.sh agent serve`.

## Turn a brief into a film

Check `./run.sh agent capabilities` or MCP `ashen_capabilities` for GPU support. Honor the requested subject, motion, framing, duration, sound and format. The default shareable film is 1080p60 H.264 MP4.

| Need | Route |
| --- | --- |
| Editable scene or small change | `./run.sh agent guide` gives a small scene. Use `./run.sh agent schema` for exact fields. [JSON and tracks](STUDIO.md#data-edits-and-agent-tools) |
| People and movement | [Character guide](CHARACTERS.md) · [Editable person](examples/person.json). Use `./run.sh agent describe person` for proportions and gestures. Inspect `gait`, `contacts` and sole positions, then check the silhouette and foot contact in motion. |
| High-quality motion and fine detail | [Film and focus](STUDIO.md#film-and-focus). `--quality film` is the default at every size, for boards, previews and the final export alike. Check `plan.scene_samples` before a long movie. |
| High frame rate | Check `./run.sh agent describe render fps` or `frame_rates` in capabilities. Use [120 fps](STUDIO.md#render-at-120-fps) when requested. Verify the movie's frame count, duration and rate. Report render time separately. |
| Polished metal, hard surfaces and reflections | Every preset shows real surroundings in metal and glass. Choose `--quality cinema` for bounced light too. [Automatic geometry](STUDIO.md#automatic-geometry) applies to all presets. Check `geometry.budget_limited` in the receipt. Use `--geometry original` for deliberate facets. |
| A picture the user wants brought to life. A whole scene becomes a place the camera flies through, one figure on a plain backdrop becomes a figure that walks | Run `./run.sh agent bring PICTURE`, look at the sheet in `look`, do what `do` says, then run `next`. Repeat until `ready` is true. [Picture guide](PICTURES.md) |
| Pictures of one person or character from several sides | Put them in a folder named by side, such as `front-0.jpg`, `right-90.jpg` and `back-180.jpg`, and run `./run.sh agent bring FOLDER`. If sides are missing, `pictures` has the words for an image tool and the name to save each under. When `ready` is true, `better` says what would improve it. [Guide](PICTURES.md#a-person-from-several-pictures) |
| A model the user already has as a `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` file | Run `./run.sh agent bring FILE.glb`, look at the sheet in `look`, do what `do` says until `ready` is true. `use` holds the line for a scene. [Model guide](MODELS.md) |
| A person who looks like a picture, solid from every side | Run `./run.sh agent sculpt NAME --start person`, then `--set '{"match": {"body": {"picture": "standing.jpg"}}}'` for the whole figure and `"face"` with a close picture for the face. Do what `do` says until `ready` is true. [Guide](SCULPTING.md#make-it-look-like-a-picture) |
| A person, creature or thing made from scratch | Run `./run.sh agent sculpt NAME`, with `--start person` for a woman, `--start man` for a man, [five more people](SCULPTING.md#start-with-a-person) or `--start traveler` for one in a jacket and boots. Change a face with [`shift`](SCULPTING.md#change-a-face-by-its-places). Look at the sheet in `look`, do what `do` says and send `change`. Repeat until it looks right, then run `move` to see it walk, wave or fly. [Sculpting guide](SCULPTING.md) |
| Something from here in Blender, a game engine, a web page or on an iPhone | Run `./run.sh agent export NAME`, with `--format usdz` for an iPhone. Read `left_behind` to the user. [Guide](MODELS.md#open-it-somewhere-else) |
| Connected MCP client | Call `ashen_preview` with `{"scene":"start"}` or the user's scene. [All 18 tools](STUDIO.md#all-18-tools) accept data only. [Client setup](STUDIO.md#connecting-an-mcp-client) |
| Music, sound effects or recordings | Add `--soundtrack auto` to a render or use `./run.sh agent score MOVIE` on a finished film. MCP uses `ashen_score` with the returned `take`. [Sound guide](SOUND.md) · [Original music](examples/ashen_theme.json) |
| Original meshes, shaders or sample synthesis | Write a trusted Python file in a fresh folder. Review before executing, even for dry runs. [Short example](STUDIO.md#python-shots) · [Complete film](examples/observatory.py) |
| Words on the picture | [`titles`](FILMS.md#titles) in a film, `s.title` in Python |
| A sign, logo, poster or a screen that plays a movie | Use [`s.text` and `s.picture`](STUDIO.md#letters-and-pictures) in Python or the shapes `text` and `picture` in JSON. Any font on the Mac works by its name. Set `glow` to 1 for a screen. Start from [Titles](examples/titles.py). |
| Fields, crowds, waves or wind | Place copies with [`s.swarm`](STUDIO.md#swarms-and-cloth) and bend them on the GPU with the [`MOVE` hook](STUDIO.md#custom-metal). Give each kind of surface a whole-number `tag` so its shader stays small. Start from [Meadow](examples/meadow.py). |
| A room lit by bulbs, tubes or spotlights, beams in the dust, a hologram or a ghost | Add [`lamps`](STUDIO.md#lamps) to the scene and `air` to its light. Their shadows need no flag. `--lighting gi` adds bounced light. See-through and glowing surfaces use the [`MATERIAL` hook](STUDIO.md#custom-metal) in Python with `--subframes 24`. |
| A film of several shots, with music and titles | Run `./run.sh agent film NAME`, list the shots in its `film.json`, look at the sheet in `look`, do what `do` says, then run `next`. Repeat until `ready` is true and draw it with `--final`. It joins, scores, titles and watches the film for you and draws only what changed. Try `./run.sh agent film lightkeeper`. [Film guide](FILMS.md) |
| A window where the user watches you work | `./run.sh app` on a Mac opens Ashen.app. It shows every render while it is drawn, every look you take on the way and every take as it lands. Run `./run.sh show PICTURE "what it is"` for a picture you made or looked at some other way. When the user points at a spot and says something, your next answer from Ashen has it under `person_watching`, with the file, the second, the spot and in `seen` a picture of what they saw. Do that first. It also stays in `notes.json` beside the take. |
| To see a finished movie | Run `./run.sh agent watch MOVIE`. One picture shows all of it, and `found` lists jumps, stalls, black frames and sound off its mark. `--near SECOND` looks closer. |
| One Python timeline with several shots | [Astra 6.3](ASTRA.md) shows the five shots, render flags and edit points. Use the local CLI for Python. Preview at 4.95 seconds to check the mechanism. |
| Original Bridge flight | `./run.sh photo` for the arch and `./run.sh full --fps 60` for the movie. [Bridge guide](MAC.md#bridge) |

Replace `SCENE` with a `.json` path, a saved revision or a name from `./run.sh agent describe`. For Python replace `FILE.py` with the trusted script path. The examples below ship in Studio Director. If a requested example is missing, run `./run.sh update`. It keeps takes and the user's own files. Offer it too when an answer has `update` in it. Keep the original takes and use their scene files for revisions.

| Starting point | Discover one control | Review |
| --- | --- | --- |
| [reverse, daybreak](DIRECTING.md) | `agent describe scene cuts` | Inspect the active view and focus on both sides of a cut. |
| [windwalk](MOVEMENT.md) | `agent describe person ground` | Check sole positions, balance, pack and coat clearance. |
| [dialogue](PERFORMANCE.md) | `agent describe person speech` | Add `--mix @examples/dialogue.mix.json` and compare voice timing with the mouth. |
| [keyfall, shallows](DYNAMICS.md) | `agent describe object drop` | Add `--impacts` to keyfall. Check contact times and spray. |
| [glass](OPTICS.md) | `agent describe material transmission` | Clear in every preset. Use `--lighting reflections` for thick or nested glass. |
| [Footsteps and speech](SOUND.md#dialogue-and-room-sound) | `agent describe render surfaces` | Run `./run.sh agent call < examples/foley.request.json` and check `plan.sound.footfall_counts`. |

Prefix each discovery command with `./run.sh`. `describe` also takes a question in plain words, a path such as `camera.focus` or a name such as `s.camera`. For MCP use `ashen_guide`, with the same words in `ask`, `ashen_schema` and the render tool's input schema.

For [prop handling](CHARACTERS.md#pick-up-a-prop), check `./run.sh agent describe person grasp` on the installed copy. Use `./run.sh agent inspect pickup --at 1.45` to see a hold. Check `grasp_summary` for missed contacts after rendering.

For a sequence of actions, run `./run.sh agent validate arrival` and check `routes.hero.cut_short`. Try `./run.sh agent render arrival --footsteps` to hear the contacts or `./run.sh agent call < examples/gesture.request.json` to see a hand close-up.

| Step | JSON | Python |
| --- | --- | --- |
| Storyboard | `./run.sh agent board SCENE` | `./run.sh shot FILE.py board` |
| Still | `./run.sh agent preview SCENE --at 0` | `./run.sh shot FILE.py preview --at 0` |
| Plan | `./run.sh agent render SCENE --dry-run` | `./run.sh shot FILE.py render --dry-run` |
| Export | `./run.sh agent render SCENE` | `./run.sh shot FILE.py render` |

## When the brief includes sound

Check `sound` in the capability report. Movies with sound, scores, clips and WAVs work after setup with nothing else to install. Check `sound.dialogue` for local voice support.

- **New film** — add `--soundtrack auto` to the plan and render. For a precise hit, use `--soundtrack cinematic --cue 2:reveal` with the time in seconds. A plain JSON render is silent. For dropped objects add `--impacts`. For a talking character, pair [mouth poses](PERFORMANCE.md) with [timed dialogue](SOUND.md#dialogue-and-room-sound).
- **Audio only** — run `./run.sh agent sound 8 --mix @examples/ashen_theme.json` or call `ashen_sound` with `seconds` and [musical parts or cues](SOUND.md#direct-a-mix).
- **Change the score** — reuse the returned movie `take` with `./run.sh agent score TAKE --replace-audio --soundtrack ambient` or `ashen_score` with `replace_audio: true`. Omit the replacement flag to layer sound over the first audio track. The CLI also accepts a movie path.

Deliver the returned `file` and keep the mix for edits. For a Studio render, `film.mp4` or `film.mov` is the silent picture. The full audio settings are in the receipt under `plan.sound` for rendered scenes or `sound` for standalone audio commands.

## Check and deliver

1. For a film, follow `do` until `ready` is true and look at the sheet yourself. For a single shot, inspect the six-frame board before export. Preview important moments with `--at` in seconds. Edit a moving property’s track when it overrides a static value.
2. Repeat quality flags and `--fps` on each draw. Use `--size` on preview and render, and `--codec` only on render. [4K60 example](STUDIO.md#a-4k60-shot) · [Presets](STUDIO.md#choosing-render-quality)
3. Check exit status or MCP `isError`. Use `path` and `message` to repair errors. Pass the returned JSON revision to subsequent calls.
4. [Verify the take](STUDIO.md#verify-a-take). Return the movie, editable source location, duration, dimensions, playback rate and audio status. Distinguish internal and output resolution. Keep takes local unless the user asks to share them.
