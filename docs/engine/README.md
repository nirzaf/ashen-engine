# Ashen Engine for Apple Silicon · Studio Director

Start with `AGENTS.md` for an agent or `ONBOARDING.md` for manual setup. This folder is already the extracted engine. Check the prerequisites in step 1, then go to step 3.

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start
```

Open the PNG at `file` and check the Metal device in `receipt`. Keep this directory for future work. The first setup downloads Python and the locked dependencies. Movies with sound, local recordings and spoken dialogue need nothing more. Speech uses the installed macOS voice.

An agent can use the launcher directly without a plugin. Try `./run.sh agent describe` for actions and `./run.sh agent call < examples/lake.request.json` for a three-second movie with sound.

Start with [a two-angle scene](DIRECTING.md) or choose [glass and light](OPTICS.md), [carrying a load](MOVEMENT.md), [dialogue](PERFORMANCE.md) or [water and physical interaction](DYNAMICS.md). Run `./run.sh agent describe person speech` to see one field. To revise an older shot, pass its saved `scene.json` to the launcher in this folder. Revision IDs are local to each installation.

For cloth in the wind over 4,000 moving stones, try `./run.sh shot examples/standard.py --quality film --subframes 24 --at 2.3`. See [swarms and cloth](STUDIO.md#swarms-and-cloth) to use them in your own Python shots.

For wind through a field of poppies, try `./run.sh shot examples/meadow.py --quality film --aperture 16 --subframes 24 --at 1`. Its [`MOVE` shader hook](STUDIO.md#custom-metal) bends 60,000 blades of grass on the GPU.

To make a person from scratch, try `./run.sh agent sculpt sam --start person`, then `./run.sh agent sculpt sam --move walk`. To bring a drawing to life, try `./run.sh agent bring fox`. For a 3D model of your own, run `./run.sh agent bring robot.glb` with its path. Every answer says what to do next.

Studio defaults to 60 fps. For 120 fps, try `./run.sh agent render halo --fps 120`. See [frame rates and timing](STUDIO.md#render-at-120-fps) for 4K and JSON options.

Use `FEATURES.md` for a map of the engine, `STUDIO.md` for MCP and Python, `CHARACTERS.md` for people, `PICTURES.md` to bring a drawing or photo to life, `MODELS.md` for your own 3D models, `SCULPTING.md` to make a person or anything else from scratch, `SOUND.md` for scoring and `ASTRA.md` for a complete film. Editable examples live in `examples/`.

Run `./run.sh agent board arrival` for a walk, turn and seated pose. Try `./run.sh agent call < examples/gesture.request.json` for individual finger animation. `QUALITY.md` tracks verified improvements and open work.

For [prop handling](CHARACTERS.md#pick-up-a-prop), try `./run.sh agent board pickup` for a mug or `./run.sh agent call < examples/carrier.request.json` for a two-handed lift.

This package contains the Mac engine and selected Core sources. The original Bridge scene requires terrain and textures from the [full repository](https://github.com/embwl0x/ashen-engine). Downloadable videos and audio previews are optional.

`LICENSE` and `NOTICE` cover this version. Based on Ashen Engine by Nick, copyright 2026. See the LICENSE.txt, NOTICE and NOTICES.md files under Ashen Core and Ashen Bridge for credits and terms. This independent Mac adaptation adds Metal rendering, Studio tools and audio.
