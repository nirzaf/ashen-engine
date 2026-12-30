# What can Ashen make?

[First film](AGENTS.md#first-picture) · [Mac](ONBOARDING.md) · [Linux](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) · [Windows kits](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md)

Work beside `run.sh`. Prefix table commands with `./run.sh agent` unless they start with `./`. Use `s.` lines in a Python shot. Read Python and its local imports before running it.

Use `describe` for installed examples and shapes, `describe s` for Python calls and `describe camera.focus` for one field. A name such as `harbour`, `granite` or `denim` fills in settings. Read the row, change it or supply your own.

## Pick a shot

| The user wants | Start here | Try |
| --- | --- | --- |
| One object, framed | Adapt the returned `json` or `python` | `describe object bottle` |
| Streets, people, cars and lights | [Metropolis](examples/metropolis.json) · [City](STUDIO.md#city) | `board metropolis` |
| A climb from a doorway to the coast | [Harbour](examples/harbour.py) · [Towns](STUDIO.md#draw-a-house-or-a-town) | `describe s.city,s.world,s.land` |
| A person with a speaking part | [Mouth keys](examples/dialogue.json) and [voice](examples/dialogue.mix.json) share seconds. [Align both](PERFORMANCE.md). | `render dialogue --mix @examples/dialogue.mix.json` |
| A picture, a model or an original character | [Choose the source](#bring-in-a-picture-or-model) | `bring FILE.glb` |
| Several shots, titles, sound and copies to share | [Make a film](FILMS.md) · [Four shots](examples/lightkeeper/film.json) | `film lightkeeper` for a draft, then `film lightkeeper --final` |
| A change to a JSON take | [Keep the original](STUDIO.md#edit-without-losing-a-take). Read `receipt.json` for settings. Change the track if it controls the field. | `edit SCENE --patch @changes.json` |

## Build a place

A plain JSON `city` makes a 2 m tile. Give it `town` or `size` for streets. For a wet night set `s.world(hour=19.2, wet=1)` before `s.city(town="neon", seed=8)`. See [Arcade](examples/arcade.py). For a harbour on a fjord call `s.land("fjord")` before `s.city(town="harbour")`.

| Need | Example | Try |
| --- | --- | --- |
| Roads between destinations, a hall and local trades | [Spring Road](examples/spring_road.py) | `describe town harbour` |
| Shops, hours, goods, flats and signs | [Masks](examples/masks.py) · [Shopfront](examples/shopfront.json) · [Copper](examples/copper.json) | `describe room masks` or `describe sign blade` |
| Roofs, bridges, canals and additions | [Lanterns](examples/lanterns.json) · [Guild Lane](examples/guild.py) | `describe building timber` |
| Hillside plots, retaining walls and different builders | [Hillside](examples/hillside.py) · [Neighbours](examples/neighbours.py) | `describe town.variation` |
| Streets that fill by the hour | [Nightlife](examples/nightlife.py) | `s.city(town="neon", bustle=2)` |
| One car, a park or a tower rising beside the road | [Aurora Drive](examples/aurora-drive.json) | `board examples/aurora-drive.json` |
| Age a street over two centuries | [Reclaimed](examples/reclaimed.py) | `s.world({"like":"abandoned","years":lambda t:-200*t/6})` |
| Peaks, passes, riverbanks and falls | [Land](STUDIO.md#land) · [Pass](examples/high-pass.py) · [Brook](examples/brook.py) · [Ledge](examples/ledge.py) | `s.land("falls")` |
| A rock arch, scree or boulders | [Rock gate](examples/rock-gate.py) | `describe arch` |
| Roots to canopy, woods and fields | [Plants](STUDIO.md#plants-and-cover) · [Growth](examples/growth.json) · [Farmland](examples/farmland.py) | `describe s.plant,s.cover,s.ground` |
| Sky, clouds and daylight | [Orbit](examples/orbit.py) · [Cloud sea](examples/cloud_sea.py) · [Daylight](STUDIO.md#daylight) | `s.light(time=18.2, clouds=.3)` |
| Rain, waves, fire or wind | [Storm cove](examples/storm_cove.py) · [Weather](STUDIO.md#fire-water-and-weather) | `s.world("storm", hour=19.8, wind=(2.4,-3.6))` |
| Measured surfaces or a photo at real scale | [Matter](examples/matter.py) · [Materials](STUDIO.md#what-things-are-made-of) | `describe made granite` |
| Glass, brushed metal, lamps or shafts of light | [Optics](OPTICS.md) · [Lamplight](examples/lamplight.py) · [Lamps](STUDIO.md#lamps) | `describe s.lamp,material.transmission` |

Run `validate examples/lanterns.json`. For a sign, car or camera inside a building, use `inspect examples/lanterns.json --at 1` with the time in `found`. [Check the fix](STUDIO.md#what-a-viewer-would-notice) on a board. Passing traffic and small overlaps can escape detection.

For Python run `validate takes/idea.py` after reading the shot and its local imports. Read `checked`, any `found` and `estimate.assumes` before `./run.sh shot takes/idea.py board`.

## Bring in a picture or model

For each sheet open `look` and read `do`. Resolve any missing textures with `change` first. For a model, `next` can skip missing textures or start a render. When `ready` is true, adapt the result to the film.

| Source | What to check | Try |
| --- | --- | --- |
| [One landscape or room](PICTURES.md#a-whole-picture-as-a-place) | Outline foreground objects on Linux. Check hidden edges on the move. | `bring PICTURE --kind place` |
| [Isolated figure](PICTURES.md) | Check the backdrop, joints and silhouette. | `bring fox` |
| [Several sides of one person](PICTURES.md#a-person-from-several-pictures) on Mac | Label angles and compare outlines. Try `bring FOLDER --near 'front-0 jaw'` for a view named `front-0.jpg`. | `bring FOLDER --kind person` |
| [A figure from pictures that speaks and feels](PICTURES.md#a-face-that-speaks-and-feels) on Mac | Add [pictures of its looks](PICTURES.md#looks-of-its-own) for smiles, blinks and sounds of its own. Check open lips and the widest smile close up, from the front and both sides. | `describe feel` or `describe speech` |
| [Different pictures in one film](FILMS.md#make-a-video-from-a-folder-of-pictures) | Check each camera move on the draft sheet. | `film FOLDER` |
| [GLB, glTF, FBX, OBJ, STL, PLY or USD](MODELS.md) | Keep textures beside the file. Read `missing` and `notes`. Check height and clip start. Board the returned `scene` or adapt `use`. | `bring FILE.glb` |
| [Sculpture from scratch](SCULPTING.md) | Change strokes, pose, hair and hanging clothes. Stroke colour stays local. | `sculpt NAME --start traveler` |
| [Hard things](SCULPTING.md#what-a-stroke-does) | Wheels, vases, frames, cases and stairs from turned and drawn outlines, bevelled edges, repeats and hollow walls. | `sculpt NAME --set '{"bowl":{"body":{"add":"turned","outline":[[0,0],[2,0],[7,6]],"thick":0.3}}}'` |
| [Match a face](SCULPTING.md#make-it-look-like-a-picture) or [body](SCULPTING.md#the-whole-figure) | Mark corresponding places on the picture and sculpture. | `sculpt NAME --set '{"match":{"face":{"picture":"face.jpg"}}}'` |
| [Take the result elsewhere](MODELS.md#open-it-somewhere-else) | Check `left_behind` for omissions and static poses. Inspect signs, wheels, clips and clothes in the destination. A [Python shot](CONNECT.md#there-and-back) goes one way. For a scene add `--sound TAKE` for a WAV. | `export NAME --format glb`, `export NAME --format usdz` or `export SHOT.py` |
| [A scene to Blender, Godot, Unity, Unreal or another program and back](CONNECT.md) | For a new world use `bring FILE --kind scene`. For changes read `changed` and `notes`. Compare both pictures. | `bring FILE` |
| [Two programs at once](CONNECT.md#both-programs-at-once) | Start with a JSON scene. Keep the second command running. | `link SCENE`, then `link NAME --live` |
| [Any other kind of file](CONNECT.md#a-kind-of-file-ashen-does-not-know) | Fill in the small file it begins, then compare pictures. | `bring FILE.xyz` or `export NAME --format xyz` |

## Direct people and animals

| Need | Example | Try |
| --- | --- | --- |
| Measured bodies, pose or reach | [Body](examples/body.py) · [Salute](examples/salute.json) · [Measurements](CHARACTERS.md#measured-bodies) | `describe body athlete` or `describe goal wave` |
| Age, features or expressions | [Growing](examples/growing.json) · [Faces](examples/faces.json) · [Reply](examples/reply.json) | `describe who 45` or `describe feel "tired but amused"` |
| Glance, turn and smile | [Listening](examples/listening.py) · [Afterglow](examples/afterglow.py) | `describe person speech` |
| Coats, shoes, fabric and hair | [Dress a walker](CHARACTERS.md#dressing-a-walker) · [Tailor](examples/tailor.json) · [Parting](examples/parting.json) | `describe wear shirt`, `describe fabric denim`, `describe hair bob` |
| Sew panels, wrap a scarf or soak a coat | [Selvedge](examples/selvedge.json) · [Downpour](examples/downpour.json) | `describe wear "a long raincoat, too big, soaked"` |
| Walk, turn, sit, stand or carry weight | [Routes](CHARACTERS.md#direct-a-route) · [Windwalk](MOVEMENT.md) | `render arrival --footsteps` |
| Reach, grip, drink or lift together | [Deeds](CHARACTERS.md#deeds) · [Interval](examples/interval.py) · [Carrier](examples/carrier.request.json) | `describe verb drink` or `inspect pickup --at 1.45` |
| Time a dance to music | [Deeds](CHARACTERS.md#deeds) · [In time with music](PICTURES.md#in-time-with-music) | `describe person.do.bpm` |
| Fingers and wrist | [Inspect a hand](CHARACTERS.md#inspect-a-hand) | `call < examples/gesture.request.json` |
| Companions and crowds | [Crowds](CHARACTERS.md#crowds) · [Pavement](examples/pavement.json) · [Folk](examples/folk.json) | `board crowd` |
| Animal shape and gait | [Joints](CHARACTERS.md#other-joints) · [Herd](examples/herd.py) · [Paces](examples/paces.py) | `describe rig dog` or `describe under` |

## Film, sound and review

| Need | Example | Try |
| --- | --- | --- |
| Bank round obstacles and hit marks | [Flight](DIRECTING.md#camera-flight) · [Orrery](examples/orrery.py) | `board flight` |
| Cut, reverse or pull focus | [Directing](DIRECTING.md) · [Escapement](examples/escapement.py) | `board reverse` |
| Attach a lamp, camera or object to a joint, hinge or copy | [Riding on something](STUDIO.md#riding-on-something) | `describe object.on` |
| Copies and motion paths | [Groups](STUDIO.md#copies-and-groups) · [Ways](STUDIO.md#ways-to-move) | `read halo` |
| Impact dust and sound, plus dents, scratches and chips on Mac | [What is hit](DYNAMICS.md#what-is-hit-remembers-it) · [Strike](examples/strike.json) | `describe blow` |
| Drop, build, shatter or splash | [Dynamics](DYNAMICS.md) · [Shallows](examples/shallows.json) | `render beacon --impacts` |
| Wind, cloth and swarms | [Folds, moving bodies and elastic hems](STUDIO.md#swarms-and-cloth) · [Standard](examples/standard.py) · [Meadow](examples/meadow.py) | `describe studio.cloth` |
| Titles, signs, pictures and playing screens | [Text](STUDIO.md#letters-and-pictures) · [Titles](FILMS.md#titles) | `describe s.text,s.picture,s.title` |
| New meshes or shader effects | [Python](STUDIO.md#python-shots) · [Custom Metal](STUDIO.md#custom-metal) · [Astra](ASTRA.md) | `describe s.mesh` |
| Hear traffic, crowds, surf and falls from the camera | [Sound](SOUND.md). Use `--soundtrack auto` to include music. | `render metropolis --soundtrack effects` |
| Music, cues, recordings or a new mix | [Theme](examples/ashen_theme.json) · [Rescore](SOUND.md#add-recordings-or-revise-a-movie) | `sound 8 --mix @examples/ashen_theme.json` or `score MOVIE --soundtrack auto` |
| A change from the [Mac app](MAC.md#open-a-film-and-change-it) | Run `./run.sh show PATH` to open it. [Locate the edit](STUDIO.md#what-they-pointed-at) with `change` or `only_this`. | `listen`, `point TAKE .68 .45`, `describe HAND` |
| Land things on their sound | [Three stones](examples/landing.py) · [One list for both](SOUND.md#land-on-the-sound) | `./run.sh shot examples/landing.py render` |
| Compare a new version, or keep its sound | [Side by side](STUDIO.md#compare-two-versions) · [The same sound](SOUND.md#add-recordings-or-revise-a-movie) | `watch NEW --beside EARLIER` or `score NEW --keep-sound EARLIER` |
| Check several moments or the finished movie | Inspect faces, hands, contacts, cuts, flicker and audio. [Verify the take](STUDIO.md#verify-a-take). | `preview halo --at 0,1,2` or `watch MOVIE` |

For Python changes start from the take’s `shot.py` and adjacent files. Try `./run.sh agent describe HAND` for [edits by name](STUDIO.md#change-a-shot-by-name). For a film, keep the list and source files together. Check [focus](FILMS.md#who-stays-sharp) and use `./run.sh agent film NAME --near 2` to review the cut around two seconds.

## Choose a renderer

Single shots default to Film at every size on Metal and Linux OpenGL. A movie defaults to 1080p60 H.264. Repeat quality and fps on each draw. Use `render halo --fps 120 --dry-run` to check the [plan](STUDIO.md#overrides-and-planning). Metal planning requires a device.

- [Metal](STUDIO.md#choosing-render-quality) · `standard` for one pass. With ray tracing use `quick` for MetalFX drafts, `cinema` for four native subframes or `master` for eight. Those two default to HDR. [`photo`](STUDIO.md#light-like-a-photograph) carries all light along real paths for close shots that should look like a photograph. Check `capabilities` for HEVC or choose `--codec h264` on render. On Mac use `--codec prores` for 10-bit ProRes 422 or `--codec prores4444` for 12-bit ProRes 4444.
- [OpenGL](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#quality) · Runs headless, even on CPU. `high` adds screen-space lighting. Check compiler, speech and font requirements. [CUDA](https://github.com/embwl0x/ashen-engine/blob/main/gpu/README.md) has a smaller feature set.
- [Core](MAC.md#core-and-custom-scenes) · `./run.sh core render meridian --output takes/meridian.png`. For the original [Bridge](MAC.md#bridge) use `./run.sh photo` in the full repository.

For [one JSON request](STUDIO.md#one-json-request) try `./run.sh agent call < examples/lake.request.json`. For [MCP](STUDIO.md#connecting-an-mcp-client) launch `./run.sh agent serve`. Ask `ashen_guide` with `ask` for a field or run `./run.sh agent schema` for the complete scene format. Use the local launcher for Python.
