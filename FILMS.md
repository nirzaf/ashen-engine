# Make a whole film

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Sound](SOUND.md)

A film is a list of shots. Ashen draws each one, joins them, adds music, effects and titles, watches the result from start to end and tells you what a person would notice. You decide what it looks like.

## One command, repeated

```bash
./run.sh agent film lightkeeper
```

That draws the film that ships with Ashen, four shots around a lighthouse. Use a name of your own for a new one. Every run answers with the same fields. Look at the picture in `look`, do what `do` says, then run `next`. Stop when `ready` is true and the full size is drawn.

| Field | What it holds |
| --- | --- |
| `look` | One picture of the whole film: six moments of every shot, the sound and the motion on one time line. What was found is marked on it. |
| `found` | What a person would notice, each with `at` in seconds, `what` it is and how to `fix` it |
| `do`, `next` | The one thing to do now, and the exact line to run after it |
| `movie` | The film so far. A small draft first, the finished one after `--final`. |
| `share`, `phone` | Smaller copies made with the finished film: one to upload, one to send to a phone |
| `drawing` | How far it is and about how long it still takes. It goes on by itself, so ask again whenever you like. |
| `ready` | True when nothing is left to put right |

```bash
./run.sh agent film lightkeeper --final
```

The draft is 720 pixels high at 30 frames a second. It shows the timing and the framing in under a minute. `--final` draws the full size with 24 motion samples per frame.

Only what changed is drawn again. Edit one shot and the others are kept, down to pieces of two seconds. A film that was stopped goes on where it was. Changing only sound or titles is quick.

## Make a video from a folder of pictures

```bash
./run.sh agent film ~/Pictures/harbor
```

Hand over a folder of photos, drawings or images and get a film back. Every picture becomes a shot the camera moves through, with the people in it breathing and blinking, light running along what glows, music and fades. The shots follow the names of the files, so `01.jpg` comes first. Contact sheets and storyboards in the folder are left out. No 3D work and no script is needed.

Then direct it by naming a shot:

```bash
./run.sh agent film harbor --set '{"shots": {"03-storm": {"seconds": 6, "camera": {"move": "into", "look": "person_1"}}}}'
```

A picture also works as one shot of any other film. Give its path as the `scene`. `./run.sh agent describe shot camera` lists the moves. [How a picture becomes a place](PICTURES.md#a-whole-picture-as-a-place).

## Who stays sharp

In a film with people the lens follows whoever speaks, else whoever acts, else whoever the camera looks at. It glides from one to the next and the rest falls soft. Say `"focus": "hero"` on a shot to stay with someone, `"hero.left_hand"` for a detail, or `false` to keep everything sharp. The same words work as `focus` on the camera of a [JSON scene](DIRECTING.md).

## Write the list

The film lives in `takes/films/NAME`. Put the shots there as JSON scenes or [Python shots](STUDIO.md#python-shots), then list them in `film.json` by hand or with `--set`.

```json
{
  "title": "Harbor",
  "size": "4k",
  "shots": [
    {"name": "open", "scene": "open.json", "seconds": 4,
     "titles": [{"text": "HARBOR", "at": 1, "seconds": 2.5, "place": "center", "size": 0.09}]},
    {"name": "crane", "scene": "crane.py", "cues": [{"at": 2.4, "kind": "impact"}]},
    {"name": "walk", "scene": "arrival", "seconds": 5, "fade": 0.5, "footsteps": true}
  ],
  "sound": {"soundtrack": "cinematic"},
  "fade_out": 1
}
```

```bash
./run.sh agent film harbor --set '{"fade_out": 2, "sound": {"soundtrack": "ambient"}}'
```

`--set` changes only what it names. A list replaces the whole list and `null` removes a field. `--set @changes.json` reads the change from a file.

| For each shot | |
| --- | --- |
| `scene` | A `.json` scene, a `.py` shot, a movie, a built-in scene such as `halo`, a saved revision, or the scene itself |
| `name` | What the sheet and the findings call it |
| `seconds`, `from` | How long it runs in the film, and the second of the scene it starts at. Without them it runs whole. |
| `fade` | Seconds to blend in over the end of the shot before. The first shot fades in from black. |
| `cues` | [Sound effects](SOUND.md) timed from the start of this shot, so they move along with it |
| `titles` | [Words on the picture](#titles) |
| `footsteps`, `impacts` | Sound at every step and landing, worked out from the motion |
| `patch` | Changes to a JSON scene for this shot alone, to show one scene from several sides |
| `look` | [Render settings](STUDIO.md#overrides-and-planning) for this shot, such as `{"exposure": 0.5}` or `{"quality": "cinema"}` |

| For the film | |
| --- | --- |
| `size` | `hd`, `full` (default), `4k`, or exact pixels such as `1080x1350` |
| `aspect` | `wide`, `portrait` or `square` |
| `fps` | 24, 25, 30, 50, 60 (default) or 120 |
| `codec` | `h264`, `hevc`, `prores` or `hdr`. HDR takes no fades or titles yet. |
| `sound` | [Music options](SOUND.md), a sound file, a `.py` file with `score(t)`, or `false` for a silent film. Cues here count from the start of the film. |
| `titles` | Words that stay across cuts, timed from the start of the film |
| `fade_out` | Seconds to go to black at the end |
| `look` | Render settings for every shot |
| `fine` | Findings that are meant to be so |

`./run.sh agent describe filmed` lists every field with its range.

Shots that share a set can share its code. A shot can `import` any Python file that lies beside it, as the [four shots of The Lightkeeper](examples/lightkeeper) do with `island.py`. Change that file and every shot that uses it is drawn again.

## Titles

```json
"titles": [{"text": "THE LIGHTKEEPER", "place": [0.5, 0.86], "size": 0.042, "font": "Futura Medium", "spacing": 0.32, "at": 1.4, "seconds": 3.2, "fade": 0.8}]
```

They lie on the finished picture, sharp at any size. `place` is `center`, `top`, `bottom left` and so on, or `[x, y]` from 0 to 1 from the top left. `size` is the height of a capital as a share of the picture. Any font on the Mac works by its name, and `\n` starts a line. `shade` is the soft dark behind the letters, 0 for none. In a Python shot, `s.title("Words", "bottom left", opacity=...)` does the same for one frame. For letters that stand in the scene, use [`s.text`](STUDIO.md#letters-and-pictures).

## What it notices

| Finding | What it means |
| --- | --- |
| `jump` | Something pops from one frame to the next where no cue marks a hit |
| `stutter`, `still` | Frames repeat, or nothing moves for two seconds |
| `black`, `dark`, `bright`, `empty` | The camera sees nothing, or too little, or a burnt or bare picture |
| `timing` | A hit in the sound misses the hit in the picture by a few frames. `moved` says by how much. |
| `clipping`, `quiet`, `silence`, `no sound`, `length` | The sound crackles, is too soft, drops out, is missing or ends at the wrong time |

Look closer before you change anything.

```bash
./run.sh agent film harbor --near crane
./run.sh agent film harbor --near 6.4
```

A shot by its name gives nine moments of it. A second gives nine frames in a row. If a finding is meant to be so, add its `id` to `fine` and it is not brought up again. The numbers cannot tell whether a shot is beautiful. Open the sheet, then watch the movie.

## Watch any movie

```bash
./run.sh agent watch movie.mp4
./run.sh agent watch movie.mp4 --near 35.9
```

The same sheet and the same findings for a movie from anywhere, a take, or a film by its name.

## Over MCP

Call `ashen_film` with `{"film": "harbor"}` and follow `next`. The sheet comes back as an image. `ashen_watch` takes `{"movie": "harbor"}`. For safety these calls use JSON scenes, built-ins and revisions, and read files only from the film's own folder. Python shots and Python scores need the command line.

## Good to know

- Films work the same on [Linux](LINUX.md), with the fonts of that computer.
- Up to five helpers draw at once, each a process of its own. `--stop` ends them and keeps what is finished. They end by themselves when the film is done.
- Pieces are kept in the film's `pieces` folder. Delete that folder to win the space back. The film can be drawn again from its shots.
- The finished sound is set to about −14 LUFS, where most sites play films.
- The engine never replaces a movie that it did not make.
