# Ashen · Connect

[Agent workflow](AGENTS.md) · [Models](MODELS.md) · [Shot reference](STUDIO.md)

Take a whole scene to another program, change it there and bring it home. Bring in a world somebody made elsewhere. Work in both programs at once. Teach Ashen a kind of file it has never seen. Ashen needs none of the other programs to do its own work. Use these commands on Mac or Linux. [Windows](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) has separate kits.

## There and back

```bash
./run.sh agent export metropolis
./run.sh agent bring takes/exports/metropolis.glb
```

Use the path in `file` or run `back` when present. A scene leaves with its shapes, materials and pictures, sun, lamps and sky, cameras with their flights, zooms and cuts, groups, and motion, people and crowds included. Open the file elsewhere, change what you like, save it as `.glb` or USD and pass that file to `bring`.

Only what somebody changed comes back. `changed` says it in words, such as `crate moved, turned`. All else stays the scene it was, with its people, cities, tracks and effects still made by Ashen. A thing whose shape or pictures were changed comes back as a [model](MODELS.md) in its place. The answer has the JSON path in `file`, the revision ID in `scene`, and a picture of it in `look`. Compare that with the other program before you go on.

- `left_behind` says what could not go along, and `notes` what could not come back. Read both.
- Keep the custom properties when you save elsewhere, called extras in glTF. The root’s `ashen` property holds the original scene. Names can stand in for missing marks on individual things. In Blender’s glTF export tick Include > Custom Properties, Cameras and Punctual Lights.
- Use `--sound TAKE` with a scene to send a take’s sound along as a `.wav`. The command line also takes a movie or sound file. A `.glb` holds the sound too. Look for `sky` for the `.hdr`.
- Read the Python shot and its local imports before `./run.sh agent export takes/idea.py`. This runs the shot and takes its shapes, motion, cuts and light. It goes one way, as its calls are a program. For changes both ways use a JSON scene.
- A file from elsewhere usually opens as one model. For its cameras, lamps and separate things use `--kind scene` or run `world` when offered. In a new scene Ashen keeps one sun and up to 64 lamps. Above 100 objects it groups those with fewer triangles into `rest`. Add returned `sounds` at render time with `--clip SECONDS:FILE`.

## Kinds of files

| File | In | Out | What it holds |
| --- | --- | --- | --- |
| `.glb`, `.gltf` | yes | `.glb` | The most. Start here for Blender, Godot, Unity, Unreal and the web. |
| `.usd`, `.usda`, `.usdc`, `.usdz` | yes | `.usdz` | Whole scenes with cameras and lamps, for iPhone, Quick Look, Houdini, Maya, Omniverse and Unreal. One clip. |
| `.fbx` | yes | with Blender | Things, clips, bones, cameras and lamps. Its lamps have no unit, so compare their strength. |
| `.obj` | yes | yes | Shapes as they stand at the start, with materials and pictures in files beside it. For programs that open nothing newer. |
| `.stl` | yes | yes | The bare shape in millimetres, for 3D printing and CAD |
| `.ply` | yes | yes | Shapes with a color at every point, for scans and MeshLab |
| `.blend` | with Blender | with Blender | Everything Blender can pass on |
| `.abc` | with Blender | with Blender | Shapes, cameras and movement, no materials |
| `.dae`, `.bvh`, `.x3d`, `.svg`, `.3mf` | with Blender, where that version opens them | teach it | |
| Any other | teach it | teach it | What you teach |

Where the table says Blender, Ashen starts the one on this computer by itself, out of sight. Set `BLENDER` to the path of another. Without Blender, save the file as `.glb` where it came from.

To go straight from one file to another, try `./run.sh agent export robot.fbx --format glb`.

Blender, Godot, Unity and Unreal have [live links](#both-programs-at-once). The other programs named here read these files too, but were not tried.

## A kind of file Ashen does not know

Give the file its own extension. The command line reserves `.json` for scenes. Run `bring` or `export` as always, with `--format` for a new kind to write. The answer names a small Python file in `takes/ways/`, already begun, and, for a new reader, shows how the file starts. Fill in `read`, `write` or both, then run the same command again. From then on Ashen knows that kind.

1. Find out how the file is built. Read its description or look at its first bytes.
2. Fill the `stage`, the one open description of a world that every kind goes through. The file you fill in explains it.
3. Look at the picture in the answer beside one from the program the file came from. Fix the file until both match.

These Python readers and writers run only from the command line, every time. MCP and `agent call` cannot run them, even after you have used them from the shell. Read one from somebody else before you use it.

## Both programs at once

```bash
./run.sh agent link SCENE
./run.sh agent link NAME --live
```

The first takes a JSON scene, makes a folder, `takes/links/NAME`, and says how to open it on the other side. The second keeps both in step until you stop it. Leave it running in the background. Things you move, turn, resize, tint, add or take away on one side change on the other, lamps and cameras too, and Ashen’s picture of the scene shows in the other program.

| Program | How |
| --- | --- |
| Blender 4.2 or later | Edit > Preferences > Add-ons > Install from Disk, choose [connect/blender/ashen.py](connect/blender/ashen.py). Open the sidebar of the 3D view with N, choose Ashen, link the folder. The world opens in a scene of its own called Ashen, and your other scenes stay as they are. Return to Object Mode to sync. Tick **Ashen looks through this view** to follow the 3D view. |
| Godot 4 | Copy [connect/godot/ashen.gd](connect/godot/ashen.gd) into the project, put it on an empty Node3D and set Folder. It works in the editor and in a running game. Set Through to a Camera3D for Ashen’s view. Look holds the picture. Turn Things off if a game makes and removes things all the time. |
| Unity 6 | In the Package Manager add `com.unity.cloud.gltfast` by name. Copy [connect/unity/Ashen.cs](connect/unity/Ashen.cs) into Assets, put it on an empty GameObject and set Folder. It works in the editor and in play mode. Set Through to a Camera for Ashen’s view. Look holds the picture. Turn Things off if a game makes and removes things all the time. |
| Unreal Editor 5 | Enable Python Editor Script, Interchange, glTF Exporter and Procedural Mesh Component. Copy [connect/unreal/ashen.py](connect/unreal/ashen.py) into Content/Python. In the Python console run `import ashen`, then `link = ashen.link("PATH")` with the folder. What lies in the new Ashen folder of the Outliner belongs to both programs. Set `link.through` to a camera actor for Ashen’s view and `link.at` to the second to show. `link.look` holds the picture. `link.leave()` ends it. On a Mac it needs Apple’s Metal Toolchain, `xcodebuild -downloadComponent MetalToolchain`. |
| Any other | It takes part by reading and writing small files in that folder. [link.py](mac/studio/link.py) begins with all there is to know. A program that can only save whole files can write `world-1.glb`, `world-2.glb` and so on in its own subfolder. USD works too. |

- Move the orb in `start` with `./run.sh agent link start --set '{"objects":{"orb":{"position":[1,0,1.35]}}}'`. All sides update at once.
- `--wait 60` waits up to a minute for changes. Create `takes/links/NAME/stop` to end `--live`.
- Any number of programs can share one link. When two change the same place of the same thing, the last one counts. What one takes away stays away.
- If Ashen cannot take a change, check `wrong` in `changed`. Correct the edit and send it again.
- A thing of Ashen’s that you hang under something else there moves with it. In Ashen it stays in its own group.
- Unity was tried in version 6000.7 with the Universal Render Pipeline, and Unreal in version 5.9, both without a window. Other render pipelines and versions were not tried. Unreal sends shapes, cameras and lamps. A character of your own with bones stays there, and so does a dent in your own mesh that keeps its size and its number of triangles, unless the mesh allows CPU access. Patches with stepped edges on a face in Unity are its shadow map. Shorten Max Distance or raise the resolution of the shadows in the URP asset.
- The scene as it stands is always in `takes/links/NAME/scene.json`. Render that.

## What stays in Ashen

Light inside skin, the shine of hair, your own shaders, sparks, smoke, dust, spray, fog and weather, reflections and global light as Ashen draws them. Water, cloth and other fine motion leaves as some of its moments, each melting into the next. Other programs light the same things in their own way, so their picture is close and not the same. On Linux, surfaces Ashen draws by rule, such as bricks, bark and windows, leave in plain colors. On a Mac they leave as pictures, including what a Python shot’s `MATERIAL` paints at the start.
