# Make a whole film

[Agent workflow](AGENTS.md) · [Shot reference](STUDIO.md) · [Sound](SOUND.md)

For one scene use [render](STUDIO.md#from-a-sentence-to-a-movie). For several, the agent writes a shot list. Ashen draws, joins, scores and checks the film. Review Python shots, local imports and scores before running them.

## One command, repeated

```bash
./run.sh agent film harbor --set '{"shots":[{"name":"open","scene":"halo"},{"name":"walk","scene":"arrival","footsteps":true}]}'
```

Use a fresh name for this example. For a new film run `./run.sh agent film NAME`. The list starts empty. [Write the list](#write-the-list) and run the same command again. The first `next` sets the list to one example shot. For the four-shot example run `./run.sh agent film lightkeeper` after reviewing [its sources](examples/lightkeeper).

Follow `do` and run `next` while drawing. **A draft can say `ready:true`.** Open `look`, review `found` and play `movie` before asking for full size.

| Field | What it holds |
| --- | --- |
| `look` | One picture of the whole film: two to six moments of every shot, the sound and the motion on one time line. What was found is marked on it. |
| `found` | Up to 12 findings, each with `at` in seconds, `what` it is and how to `fix` it. JSON scenes and Python shots are also checked for [hidden faces, cut-off heads and feet off the floor](STUDIO.md#what-a-viewer-would-notice). |
| `do`, `next` | The one thing to do now, and the exact line to run after it |
| `movie` | The film so far. A small draft first, the finished one after `--final`. |
| `share`, `phone` | For a finished film, `share` aims for 480 MiB and `phone` for 6 to 28 MiB by length. Both can point to `movie` if it fits. ProRes gets separate copies when possible. |
| `drawing` | How far it is and about how long it still takes. If memory is short it waits for another film to finish, then starts by itself. |
| `ready` | True when no outstanding finding is marked `wrong`. Hints can remain. |

```bash
./run.sh agent film harbor --final
```

After `--final`, check the new sheet and play the final `movie`. Give the user that path, `film.json`, the shots and their assets. Include `share` or `phone` if useful. Report size, fps, duration and audio.

The draft fits the short side within 720 pixels. It runs at 24 fps for a 24 fps film, 25 for 25 or 50, and 30 otherwise. Linux drafts turn off shutter motion. Check the titles, sound and framing here.

`--final` draws at the chosen size. Film starts at 24 subframes. It uses 32 for focus in Python or for named or automatic focus in JSON without a focus track. Places from pictures get 48. On a ray tracing Mac it can [share light between frames](STUDIO.md#fast-motion). Set `look.subframes` to choose the count yourself.

An engine update can invalidate earlier pieces. Within one version Ashen reuses unchanged work. Edit one shot and the others are kept, down to pieces of two seconds. Make a shot shorter, blend into it or fade out the end and only the pieces that look different are new. A film that was stopped goes on where it was. Changing only sound or titles is quick. The folder of a film can be moved or renamed and keeps what is drawn.

## Make a video from a folder of pictures

```bash
./run.sh agent film ~/Pictures/harbor
```

Use a picture folder without `film.json` on Mac or Linux OpenGL. Ashen takes the first 200 selected JPG, JPEG, PNG or WebP files and adds camera moves, music and fades. Number files in order, such as `01.jpg`, `02.jpg`. It skips hidden files and names containing preview, thumbnail, storyboard or contact sheet. If at least three names start with digits and they make up at least half the selection, it keeps only those numbered files.

Use the returned `film` for `FILM_ID`. Check `left_out` for up to 20 skips. Add more pictures by editing `shots`. On Linux use a C++17 compiler and [outline foreground objects](PICTURES.md#a-whole-picture-as-a-place) yourself. Use the returned `picture` command to correct a place. Use a shot name and a target in that place.

```bash
./run.sh agent film FILM_ID --set '{"shots": {"03-storm": {"seconds": 6, "camera": {"move": "into", "look": "person_1"}}}}'
```

A picture also works as one shot of any other film. Give its path as the `scene`. `./run.sh agent describe shot camera` lists the moves. [How a picture becomes a place](PICTURES.md#a-whole-picture-as-a-place).

## Who stays sharp

In JSON shots the lens favours speech keys and moving mouths, then action, then subjects near the centre. It glides from one to the next and the rest falls soft. Sound alone does not direct focus. Say `"focus": "hero"` on a shot to stay with someone, `"hero.left_hand"` for a detail, or `false` to keep everything sharp. A shot’s choice overrides even a moving focus in a [JSON scene](DIRECTING.md) or [Python shot](STUDIO.md#python-shots). A choice for the whole film leaves the camera’s own focus alone. In Python, `"auto"` keeps the camera target sharp.

## Write the list

The film lives in `takes/films/NAME`. Put the shots there as JSON scenes or [Python shots](STUDIO.md#python-shots), then list them in `film.json` by hand or with `--set`. To keep a film somewhere else, pass that folder and its shots with `--set`.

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

`--set` edits named fields. Lists replace lists. `null` removes a field or a shot by its full name. Read edits with `--set @changes.json`.

| For each shot | |
| --- | --- |
| `scene` | A picture, a `.json` scene, a `.py` shot, an `.mp4`, `.mov` or `.m4v` movie, a built-in scene such as `halo`, a saved revision, or the scene itself |
| `name` | Up to 48 characters. Avoid leading whitespace, `.`, `-` or `_`. The sheet and findings use this name. |
| `seconds`, `from` | Show 0.1 to 600 seconds. Start at `from` in seconds, 0 to 3,600. Leave out `seconds` to show the rest. |
| `speed` | 0.05 to 20. Try `0.5` for slow motion, which takes twice as long in the film, or `2` for double speed. The cues, titles and dialogue of the shot go along, so nothing has to be timed again. |
| `fade` | 0 to 5 seconds to blend in over the end of the shot before. The first shot fades in from black. |
| `cues` | [Sound effects](SOUND.md) timed from the start of this shot, so they move along with it |
| `dialogue` | [Spoken lines](SOUND.md#dialogue-and-room-sound) timed from the start of this shot, such as `[{"at": 0.5, "duration": 1.6, "text": "Meet me at the lake."}]` |
| `titles` | [Words on the picture](#titles) |
| `footsteps`, `impacts` | For JSON shots. For a Python shot in a film, give `cues` instead. |
| `camera` | [Move through a picture](PICTURES.md#a-whole-picture-as-a-place). Try `{"move":"orbit","close":0.4}`. |
| `focus` | [Keep a subject sharp](#who-stays-sharp) by name, or give a distance in metres. This overrides the film’s choice. |
| `patch` | Changes to a JSON scene for this shot alone, to show one scene from several sides |
| `look` | [Render settings](STUDIO.md#overrides-and-planning) for this shot, such as `{"exposure": 0.5}` or `{"quality": "cinema"}` |

| For the film | |
| --- | --- |
| `size` | `draft`, `hd`, `full` (default), `4k`, or exact pixels such as `1080x1350` (even sides from 64 to 8192, regardless of `aspect`) |
| `aspect` | `wide`, `portrait` or `square` |
| `fps` | 24, 25, 30, 50, 60 (default) or 120 |
| `codec` | `h264`, `hevc`, `prores`, plus `prores4444` and `hdr` on Mac. Leave out fades and movie clips for HDR. |
| `sound` | [Music options](SOUND.md), a sound file, a `.py` file with `score(t)`, or `false` for a silent film. Omit `sound` for shot cues and dialogue alone. Use `true` for automatic music or `{"soundtrack":"off"}` for a mix without music. Cues here count from the start of the film. |
| `titles` | Words that stay across cuts, timed from the start of the film |
| `fade_out` | 0 to 10 seconds to go to black at the end |
| `look` | Render settings for every shot |
| `focus` | Try `"auto"` to follow the speaker or `false` to keep everything sharp. |
| `fine` | List up to 200 finding IDs to leave out, such as `["open jump"]` |

Use up to 200 shots. Each takes up to 64 cues, 32 titles and 32 spoken lines. Up to 64 more titles can span cuts. Try `./run.sh agent describe filmed` or `./run.sh agent describe shot speed`.

Shots that share a set can share its code. A shot can `import` any Python file that lies beside it, as the [four shots of The Lightkeeper](examples/lightkeeper) do with `island.py`. Change that file and every shot that uses it is drawn again.

A movie as a shot brings its picture only. To hear its own sound too, add the file to `clips`, from the second its shot starts in the film. `trim` is the shot's `from`. At normal speed with sound enabled, check `found` for `own sound` and a suggested fix.

```json
"sound": {"soundtrack": "ambient", "clips": [{"file": "harbor.mp4", "at": 9.5, "trim": 2, "duration": 4}]}
```

## Titles

```json
"titles": [{"text": "THE LIGHTKEEPER", "place": [0.5, 0.86], "size": 0.042, "font": "Futura Medium", "spacing": 0.32, "at": 1.4, "seconds": 3.2, "fade": 0.8}]
```

They lie on the finished picture, sharp at any size. `place` is `center`, `top`, `bottom left` and so on, or `[x, y]` from 0 to 1 from the top left. Titles in the same place stand on the same line, whatever letters are in them. `size` is the height of a capital as a share of the picture’s height, from 0.002 to 1. It starts at 0.05. A title fades in and out over 0.35 seconds each way. Set `fade` from 0 to 5. A title that would leave the picture, as many would in `portrait`, gets smaller and then takes more lines, so one list of titles serves every `aspect`. Use a font installed on the rendering computer, and `\n` starts a line. `shade` is the soft dark behind the letters, 0 for none. In a Python shot, `s.title("Words", "bottom left", opacity=...)` does the same for one frame. At an exact `(x, y)` it stays as you place it, so that credits can roll in and out. For letters that stand in the scene, use [`s.text`](STUDIO.md#letters-and-pictures).

## What it notices

| Finding | What it means |
| --- | --- |
| `jump` | Something pops from one frame to the next where no cue marks a hit |
| `odd frame` | One frame is unlike the frames before and after it, while those are like each other |
| `flicker` | Brightness changes back and forth across frames. Check the place, times and size of the change. Confirm draft hints at full size. |
| `stutter`, `still` | Frames repeat, or motion stops for the shorter of two seconds and 80% of the interval checked |
| `black`, `dark`, `bright`, `empty` | The camera sees nothing, or too little, or a burnt or bare picture |
| `timing` | A hit in the sound misses the hit in the picture by a few frames. `moved` says by how much. |
| `own sound` | A movie shot has sound that the film does not play |
| `drowned` | An impact, tick, drum or ice cue barely rises above the preceding sound |
| `clipping`, `quiet`, `silence`, `no sound`, `length` | The sound crackles, is too soft, drops out, is missing or ends at the wrong time |

Look closer before you change anything.

```bash
./run.sh agent film harbor --near crane
./run.sh agent film harbor --near 6.4
```

A shot by its name gives nine moments of it. A second gives nine frames in a row. If a finding is meant to be so, add its `id` to `fine` and it is not brought up again. The second of a kind in one shot is called `crane jump 2`. Open the sheet and play the movie before accepting a finding.

## Watch any movie

```bash
./run.sh agent watch movie.mp4
./run.sh agent watch movie.mp4 --near 35.9
```

Pass a movie path, take ID or film name. Use the take ID to check against a single shot’s saved cues. Open `look` and check `found`. Use `--near` with a reported second to see adjacent frames. For a film, `watch` uses the shot times saved in `pieces` and leaves out the findings in `fine`. It returns up to 12 findings. No script that lies beside a movie is run.

## Over MCP

Call `ashen_film` with `{"film": "harbor"}` and follow `next`. The sheet comes back as an image. `ashen_watch` takes `{"movie": "harbor"}`. Use a film name or watch a take by ID. `ashen_film` accepts built-ins, revisions and JSON scenes. Keep any files it reads, including pictures and movies, inside the film folder. Python shots and Python scores need the command line.

## Good to know

- On [Linux OpenGL](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#quality) use `standard`, `film` or `high` for quality. Spoken lines need [eSpeak NG](SOUND.md#dialogue-and-room-sound).
- A film draws on every core the computer has to spare. `--wait 5` asks for an answer after five seconds while drawing goes on. The default is 90 seconds in Terminal and 40 over MCP. `--stop` ends the draw and keeps what is finished.
- The mixer aims for −14.5 LUFS, boosting by at most 9 dB. A file or Python score given directly as `sound` skips this step. Turn `music` or `effects` down in `sound` and that part gets quieter, while the rest stays as loud as it was. Up to `2` brings it forward.
- If a movie or sheet would replace somebody else’s file, Ashen leaves that file alone and numbers its own, for example `draft-2.mp4` or `look-2.jpg`. Use the paths in the answer.
