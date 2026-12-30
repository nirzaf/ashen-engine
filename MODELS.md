# Bring in your own 3D models

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Pictures to figures](PICTURES.md) · [Sculpting](SCULPTING.md) · [Export](#open-it-somewhere-else) · [Connect](CONNECT.md)

Use a local `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl`, `.ply` or USD file. For whole scenes and other kinds see [Connect](CONNECT.md). Prefer a `.glb` with embedded textures. Keep external files beside the model.

## One command

```bash
./run.sh agent bring robot.glb
```

Use your file path. For `missing` pictures, [locate them](#pictures) or run `next` (`--set '{"without_pictures":true}'`) to continue without them.

Open `look` for four views and a moment from each of the first eight clips. Check `size_m` and orientation. When `ready` is true, `next` renders the sample scene. For a custom shot use `use.json` or `use.python` with the saved `model` name, then [board and verify](STUDIO.md#from-a-sentence-to-a-movie).

| Field | What it holds |
| --- | --- |
| `do` | The one thing to do now |
| `change`, `size` | Ready lines that turn the model round or give it its real height |
| `next` | The exact line to run when you agree |
| `use` | One line each for a JSON scene and a Python shot |
| `clips`, `shapes`, `bones` | What it can play, the names of its face shapes and how many bones it has. `start` on a clip says it stands still until that second. Send the same [`start`](#use-it-in-a-scene) to begin where it moves, as the lines in `next` and `use` do. |
| `materials` | Which picture went where, by material |
| `notes` | Up to 12 notes on what Ashen left out |

For a whole scene with cameras and lights run `world` when offered, or add `--kind scene` to the file command. On Mac use `--kind model` to take a returning scene as one thing.

The returned `model` names the copy in `takes/models/`. Run `bring` with its name for the same answer again, or with the file after you exported a new version.

Keep the original model file unchanged at the same path. Ashen can reread it when the importer changes. Without it, Ashen can still draw the saved copy but cannot change its import settings.

On Linux, import files and change settings with the [local launcher](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#import-a-model). For MCP and `agent call`, use the saved name in place of the path.

On Mac, over MCP call `ashen_bring` with `{"model": "/path/robot.glb"}`. `./run.sh agent call` takes `{"action": "bring", "model": "/path/robot.glb"}`.

## Pictures

Pictures inside the file are used as they are. Others are looked for beside the file and in folders there such as `textures`. For an `.fbx` file Ashen also looks where the file says they were. All other kinds only get pictures from their own folder and from the one you name.

For `.fbx` and `.obj` files Ashen also finds the rest of a set by its names: `Robot_BaseColor.png` brings `Robot_Normal.png`, `Robot_Roughness.png`, `Robot_Metallic.png`, `Robot_AO.png`, `Robot_Emission.png` and `Robot_Opacity.png` with it.

If some are missing, the answer lists them and asks for their folder. You can also put them where the file looks for them. If the model file has not changed since, the next use of the model finds them there.

```bash
./run.sh agent bring robot --set '{"pictures": "/path/to/textures"}'
```

PNG, JPEG, TGA, TIFF, PSD, DDS, BMP, GIF and WebP work, up to 8192 pixels a side. Larger ones are scaled down. Pictures can shrink further to fit 1.5 GiB per model.

## Set it right

Send only what changes. `null` resets a top-level setting or a whole material, as in `{"materials":{"Body":null}}`. Inside a material it can turn off a picture.

| Need | `--set` |
| --- | --- |
| It lies down or faces away | `{"turn": [90, 0, 180]}`, −360 to 360 degrees about X, Y and Z |
| It came in the wrong size | `--height 1.8`, from 0.01 to 100 metres. For other sizes `--set '{"height":0.005}'` takes 0.001 to 10,000 metres. |
| Another picture for a material | `{"materials": {"Body": {"base": "body.png", "normal": "body_n.png"}}}`. Also `rough`, `gloss`, `metal`, `ao`, `glow`, `opacity` and `packed` for one picture that holds occlusion, roughness and metal. |
| Plain numbers for a material | `{"materials": {"Body": {"color": "#aa3322", "roughness": 0.4, "metallic": 1}}}`. Roughness, metal and `see_through` run from 0 to 1, `glows` from 0 to 100. `"*"` stands for every material, and a file without materials has one called `plain`. |
| Bumps that look pressed in | `{"materials": {"Body": {"normals": "directx"}}}`, or `opengl` if it already was |
| Keep the place it has in its file | `{"keep_origin": true}`. Otherwise it stands on the floor in the middle. |
| Leave out colors painted on its corners | `{"vertex_colors": false}` |

## Use it in a scene

Use the saved model name and actual clip, shape and bone names. In this JSON fragment `floor` is an existing material.

```json
"robot": {"shape": "model", "model": "robot", "material": "floor", "position": [0, 0, 0], "rotation": [0, 0, 30],
          "clip": [{"clip": "Walk", "from": 0, "to": 3}, {"clip": "Wave", "from": 3, "blend": 0.4}],
          "shapes": {"Smile": 0.7}, "pose": {"Head": [0, 0, 20]}}
```

- `clip` is one name, or a list of up to 24 clips with `from` and `to` in seconds of the scene. `start` is where in the clip it begins, `speed` runs from −10 to 10 and `loop` repeats it by default. Set `loop` to `false` to stop at the end. For reverse play set `start` near the end and give a negative `speed`. `blend` takes 0 to 10 seconds to ease in from the last clip, by default 0.3. `"none"` holds the pose it was built in. Without `clip` it plays its first one.
- `shapes` sets up to 200 face shapes by name. Start with 0 to 1. The limits are −2 and 2. Move one over time with a track such as `"objects.robot.shapes.Smile": [[0, 0], [1, 1]]`.
- `pose` turns bones in degrees, on top of the clip. It also turns parts without bones, such as a lid or a wheel, by their name.
- Position, rotation and scale move with [tracks](STUDIO.md#scene-format) as they do for any object. It keeps its own colors and pictures unless you give its material a [made](STUDIO.md#what-things-are-made-of) finish.

In Python [`s.model`](STUDIO.md#python-shots) also takes a `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` or `.ply` path.

```python
parts = s.model("robot", (0, 0, 0), clip="Walk", heading=30)
hand = next(iter(parts.values())).joints["Hand.R"]       # where a bone is now
s.lamp(hand, "#66ccff", power=2, radius=.03)

s.model("robot", places, heading=angles)                 # N places make a crowd
```

## Size and speed

Check `polygons` and `size_m` after import. Use `./run.sh agent board SCENE` with the saved scene ID to check framing through the clip. Large models need more memory, especially with large textures.

The limit of 750,000 triangles for JSON scenes does not count models.

## Open it somewhere else

```bash
./run.sh agent export traveler
./run.sh agent export traveler --format usdz --move wave
```

`traveler` is a [sample sculpture](examples/sculptures/traveler/sculpture.json). Substitute the name of a sculpture, a figure from pictures, a model or a scene, a saved revision or a `.json` file. The command line also takes [Python shots and files from other programs](CONNECT.md#there-and-back). The answer holds the path of the file in `takes/exports/`, its size, triangles, bones and clips, and one sentence in `left_behind` for each thing that had to stay. The same export again takes the place of its file. Anything else, or a file you changed, is kept, and the new one gets the move, the triangles or a number in its name.

| File | Opens in | Moves |
| --- | --- | --- |
| `.glb`, the default | Blender, Unity, Unreal, Godot, three.js and most other programs | Each exported move as its own clip |
| `.usdz` | iPhone, iPad and Quick Look on a Mac | One if available. Name it with `--move`. Ashen prefers `walk`, then the first clip it can play. |
| `.stl`, `.obj`, `.ply` | 3D printing and CAD, older 3D programs, scan tools | A still pose, halfway through the one named with `--move` |

| What you export | What comes along |
| --- | --- |
| A sculpture | Its shape, colors, roughness and metal in pictures, its hair as strands, its bones, and moves such as walk, wave and fly |
| A figure from pictures | Its shape, pictures, bones, moves and animated coat or skirt where present |
| A model | The meshes, pictures, bones, clips and face shapes it came with. A material made to ignore light still does, and holes and picture edges stay as they were set. |
| A scene | Moving people, crowds, cars, water, plants and towns, with materials, sun, lamps, sky, cameras, zooms and cuts. [Groups](STUDIO.md#copies-and-groups) stay groups, and copies share one shape. [Bring it home](CONNECT.md#there-and-back) after you changed it elsewhere. |

- Walk and run stay in place. Move at `metres_per_second` to keep feet from sliding. In a scene the figure moves itself.
- Export aims for 100,000 triangles per sculpture or figure, with as many again for a sculpture’s hair. The fine shape stays in a picture. Choose 500 to 20,000,000 with `--triangles 30000`, or take every triangle and strand with `--full`.
- Skin closed in under clothes is left out, so it can’t come through them when the person moves. To take the clothes off or change them in another program, use `--full`, which keeps it.
- If two things share a name, say which with `--kind sculpture`, `figure`, `model` or `scene`.
- Over MCP call `ashen_export` with `{"name": "traveler", "format": "usdz"}`.

### What stays in Ashen

- Light inside skin, pores, the shine of hair, brushed lines on metal and your own Metal shaders. Other programs draw the plain surface.
- Sparks, smoke, dust and spray.
- In a JSON scene a place keeps its opening pose and a movie screen its first picture. A figure keeps the light in its pictures and one shape from every side.
- A `.usdz` has no face shapes and plays at most one clip. Glass is only see-through there. Color, glow, roughness and metal keep their starting values where a picture sets them.
- For figures and sculptures, export a scene for `turn`, `skate`, `small_wave`, `beckon`, `clap`, `shrug`, `talk`, `sit`, `rise` and named dances beyond `dance`.
- `.fbx`, `.blend` and `.abc` are written with Blender when it is on this computer. For any other kind see [Connect](CONNECT.md).

## What it reads

| File | What comes in | Size and up |
| --- | --- | --- |
| `.glb`, `.gltf` | glTF 2.0: meshes, materials with their pictures, colors on corners, bones, face shapes and clips. Also the small number kinds that keep files short. | Metres |
| `.fbx` | FBX from 6.0, text and binary, 32 and 64 bit: polygons with any number of corners, hard and smooth edges, more than one material on a mesh, copies of one mesh, pivots, every rotation order, animated nodes, bones, face shapes with steps in between, and see-through pictures | Any unit and any up axis |
| `.obj` | Polygons, groups, colors on points, and the materials and pictures of its `.mtl` file | Taken as metres with Y up |
| `.stl` | Triangles, text and binary | Taken as millimetres with Z up |
| `.ply` | Polygons and colors on points, text and binary | Taken as metres with Z up |

The last three do not say their unit. The answer tells you how tall the model came out. If that is wrong, send its real height with `--height`. If it lies down, send `turn`.

When an `.obj`, `.stl` or `.ply` file does not say which edges are smooth, faces that meet at less than 40 degrees look round and the rest stay sharp.

- Not every glTF file can be opened. When one needs Draco, meshopt or KTX2 pictures, Ashen says so and what to turn off when you export it again. glTF 1.0 has to be saved as 2.0.
- For [`EXT_mesh_gpu_instancing`](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Vendor/EXT_mesh_gpu_instancing), copies share one mesh and follow the node's motion. Ashen draws each copy as a model part, so very large groups can be expensive. Custom instance attributes such as `_COLOR` are listed in `notes` and left out. For a skinned mesh, export each copy as a separate object. Until then a file that can do without its copies opens with one of them, and `notes` says so.
- `KHR_materials_unlit` keeps the base color, texture and vertex colors independent of scene lights. Cutouts and translucent surfaces keep their alpha settings. Fog, exposure and finishing effects still apply. This is useful for scans with baked lighting.
- For glTF `MASK` materials, the surface and its shadow compare `alphaCutoff` with the product of texture, material and vertex opacity. The default threshold is 0.5. Equal values are visible. Use `BLEND` for partial transparency.
- On Linux, glTF base color, finish, occlusion, normal and emissive maps can each have their own UV set (`TEXCOORD_0` through `TEXCOORD_7`), offset, scale and rotation. An additional set must be present on every primitive using the material. Occlusion can use its own coordinates even when stored in the same image as metallic and roughness. On Mac all maps still need the same UV set and transform. Check `notes` for omitted maps.
- On Linux, each map can repeat, clamp to its edge or mirror on each axis. Linux also follows the file’s filters when enlarging or shrinking a texture. For sharp pixel art, set both `magFilter` and `minFilter` to `9728` (nearest) in the glTF sampler. Occlusion can use its own sampler even when it shares an image with metallic and roughness. Separate images can have different resolutions. On Mac, pictures repeat and use Ashen’s filters.
- Clear coat, sheen, brushed shine and rainbow shine are drawn as plain ones, with a note. Glass is see-through but does not bend light.
- A `.ply` file with only points or a Gaussian splat has no surface to draw. Make a mesh from it first.

- Skinning is linear. A file made for dual quaternions says so in `notes` and may look thinner at a twisted joint.
- NURBS and patches are left out. Turn them into polygons before you export.
- In a model, `cameras`, `lights` and `shapes` list up to 80 names each. Only a scene uses the cameras and lights.
- Hair and cloth simulated in another program come in only when they were baked to bones or face shapes.
- FBX files from before 2011 were tested with converted copies, not with originals of that time. If one looks wrong, save it again as FBX 2013 or later.
