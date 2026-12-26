# Music and sound design

[Hear the theme](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Ashen-Theme.wav) · [Watch the scored Bridge flight](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Bridge-Scored-1080p60.mp4) · [Recreate the flight](MAC.md#score-the-flight)

Run from the checkout root. Ashen synthesizes music and effects locally at 48 kHz stereo. No samples, network calls or keys are needed. Use `./run.sh agent capabilities` to see the available soundtracks, voices, cues and audio tools under `sound`.

| Goal | Command |
| --- | --- |
| Render a new film with music and accents | `./run.sh agent render halo --soundtrack auto` |
| Match sound to a character's footsteps | `./run.sh agent render arrival --footsteps` |
| Walk from stone onto a rug with music and a spoken line | `./run.sh agent call < examples/foley.request.json` |
| Score a speaking portrait | `./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24` |
| Score an existing film without redrawing | `./run.sh agent score /path/to/film.mp4` |
| Place two effects without music | `./run.sh agent sound 3 --cue 0.5:whoosh --cue 1.6:impact:0.7` |
| Hear an original theme | `./run.sh agent sound 8 --mix @examples/ashen_theme.json` |
| Recreate the Astra soundtrack | `./run.sh agent sound 17.5 --soundtrack astra` |
| Score the original eight-second Bridge flight | `./run.sh agent score /path/to/bridge.mp4 --mix @examples/bridge_sound.json` |

Everything here works with the standard Mac setup. WAVs use 16-bit PCM. For movies the engine mixes in floating point and encodes AAC at 320 kb/s with the Mac's own encoder. Linux uses the FFmpeg that comes with its setup.

Use the returned `file`. Each run creates a fresh take. The `receipt` keeps the full cue sheet and detected accents under `sound` or `plan.sound`. Replies summarize long lists. Use `--dry-run` to check timings and options before export. Cut detection runs during production.

## Follow a character

Use `--footsteps` on a JSON render or `"footsteps":true` in a render request. Ashen places a synthesized step at each landing in a continuous walk, run or [route](CHARACTERS.md#direct-a-route). Sculptures and figures that `walk`, `run` or `turn` with `do` are heard too. Left and right feet differ a little in pitch, turns are softer and pauses are silent. Use `--soundtrack ambient` to include music. With only footsteps, the rest of the track is silent.

Every step and every [impact](DYNAMICS.md#drop-a-prop) is heard from where the camera is at that moment, after cuts, groups and copies. A foot that lands on the left of the picture sounds from the left. In a shot of a whole person or closer, steps have their full level. In a wider shot they get quieter, down to a tenth, and never go silent. Copies that move in step land up to 50 ms apart, the same way each time.

Use `--dry-run` to check `plan.footsteps` and `plan.sound.cues`, which has one entry with `at`, `pan` and `gain` for each step. Generated sounds do not count toward the limit of 128 cues and 512 sounds. The timing follows the rig. For Python or an existing movie, supply timed `footstep` cues explicitly.

### Change floors during a walk

The [rug crossing](examples/foley.request.json) places the first two steps on stone and the next two on carpet. A surface timeline applies to all walkers. Place the change just before the first landing on the new floor. Check the foot positions with `agent inspect` if you adjust stride or tempo. Ashen does not infer sound from the visible floor material.

```sh
./run.sh agent render person --footsteps --fps 30 --mix '{"room":"studio","surfaces":[{"at":0,"material":"stone"},{"at":0.95,"material":"carpet"}]}' --dry-run
```

Use `plain`, `stone`, `carpet`, `wood`, `gravel` or `water`. Start at zero and give up to 64 changes in increasing time order. To override the timeline on a particular cue, set `"material":"wood"` on that `footstep`. Inspect `footfall_counts` under `plan.sound` for the number of steps on each surface, including repeats.

### Dialogue and room sound

Set `room` to `studio` for close reflections or `hall` for a longer stereo decay. The default `dry` leaves the generated mix unchanged. The room processes the generated score, effects and speech. It leaves imported clips and the existing movie's audio alone. Allow space at the end of the shot for the tail.

```json
{
  "soundtrack":"ambient", "music":0.45, "room":"studio", "duck":0.72,
  "dialogue":[{"at":0.35,"duration":1.5,"text":"Meet me at the lake.","gain":1}]
}
```

Speech uses the default installed macOS voice through `say`. On Linux it uses [eSpeak NG](https://github.com/espeak-ng/espeak-ng) when `espeak-ng` is installed (`sudo apt install espeak-ng`). There a `voice` is a language such as `en-gb`, its name such as `English (Great Britain)`, or a variant such as `Alicia`, as `espeak-ng --voices` and `espeak-ng --voices=variant` list them. Give a line `"voice":"Daniel"` for another one, so that two people can talk. `say -v '?'` lists what is installed. Check `sound.dialogue` in capabilities. A dry run checks the inputs without speaking. The actual sound depends on the installed system voice. The text is saved in the receipt. For a performed voice, bring a local recording with `--clip`.

- Give up to 32 phrases, each with `at`, `duration` (0.12–30 seconds) and `text` (1–320 printable characters without square brackets). The phrase must fit inside the output. Leave gaps for pauses. Stay near a normal speaking rate. If timing is too far from the synthesized length, the error suggests a duration.
- Set each phrase's `gain` from 0 to 2. During speech, `duck` lowers the generated music in advance of the line and restores it gradually. The default 0.72 leaves 28% of the music level. Zero leaves it unchanged. This control does not change footstep levels or apply to imported clips.
- For visible dialogue, match [phrase windows](examples/dialogue.mix.json) to the [mouth poses](examples/dialogue.json). Speech and facial animation share the shot clock. The agent authors the mouth timing, so check the rendered line for lip alignment.
- With speech or room processing, inspect `generated_peak` in the completed sound receipt. This is the largest absolute generated sample before adding existing audio and local clips, with 1 equal to full scale.

## Pick a soundtrack

| Setting | What you hear |
| --- | --- |
| `auto` | Cinematic music with accents at likely picture cuts. With no detected cuts, an accent lands 70% through the film. |
| `cinematic` | Strings, brass, choir-like voices, bass and drums. Add your own timed effects. |
| `ambient` | Slower harmonies without drums or brass. |
| `tension` | Tighter intervals and faster percussion. |
| `astra` | [The Tidal Engine](ASTRA.md) arrangement including the flybys and title break. Use 17.5 seconds and the default seed for the original timing. |
| `effects` | Only the cues, musical parts, dialogue and clips you specify. |
| `off` | Render silently, including Python shots with a score. Omit all other audio options. |

A plain JSON render is silent. With no audio direction, `score` uses `auto` and `sound` uses `cinematic`. Providing cues, parts, dialogue or clips alone selects `effects`. Set an explicit soundtrack to layer them over a preset. Use `--music` and `--effects` from 0 to 2 for generated levels. Both default to 1. Set `--sound-seed` to vary the performance, default 633.

Automatic accents use changes in small grayscale frames sampled eight times per second. A flash can count as a cut. The engine skips automatic cues within 0.55 seconds of explicit ones. For exact timing, choose `cinematic` and mark the beats yourself. Timelines run from 0.01 to 3600 seconds. Long scores crossfade between movements, so preset themes can recur.

## Direct a mix

Pass an inline JSON object or `--mix @file.json`. CLI flags replace matching fields, including whole arrays. Times are in seconds from the start of the film. Use [Bridge](examples/bridge_sound.json) for a complete camera pass or [Ashen theme](examples/ashen_theme.json) for original music.

```json
{
  "soundtrack": "ambient",
  "music": 0.55,
  "cues": [
    {"at": 0, "kind": "rain", "duration": 6, "gain": 0.5},
    {"at": 0.4, "kind": "footstep", "count": 5, "every": 0.45},
    {"at": 3, "kind": "flyby", "pan": 1, "end_pan": -1},
    {"at": 4.2, "kind": "reveal"}
  ]
}
```

Repeat `--cue seconds:kind[:gain]` for simple placements. Choose from 21 cues.

| Family | Kinds |
| --- | --- |
| Impacts and rhythm | `impact`, `drum`, `footstep`, `tick`, `thunder` |
| Movement and transitions | `flyby`, `whoosh`, `rise`, `hush`, `reveal` |
| Surroundings | `wind`, `rain`, `ocean`, `fire`, `ice` |
| Pitched sounds and synthesis | `bell`, `chime`, `engine`, `laser`, `tone`, `noise` |

- `at` marks the start, except for `rise` (end), `flyby` and `whoosh` (center). A `reveal` builds up, dips the generated mix, then hits at `at`. A `hush` briefly dips that mix. These dips leave recordings and the input film's audio alone.
- Shape sounds with `duration` (0.02–12), `gain` (0–3), `attack`, `release`, `pan` and `end_pan` (−1 left to 1 right). Use `pitch` in semitones (−24 to 24) for pitched components. Sounds that reach past the start or the end of the film fade there.
- For `tone` and `laser`, use `wave` (`sine`, `triangle`, `square`, `saw`), `hz` and `end_hz` (20–12000) to sweep the pitch. On `noise`, the frequencies set the filter band.
- Set `count` and `every` to repeat a cue up to 128 times. Allow up to 128 cue entries and 512 placements including repeats, besides the footsteps and impacts the engine adds. Every placement must precede the end.

## Compose a theme

```sh
./run.sh agent sound 4 --mix '{"parts":[{"voice":"strings","notes":"D3+A3:4 Bb2+F3:2 C3+G3:2"},{"voice":"brass","notes":"- D4 F4 A4:2 G4 E4:2"}]}'
```

Each part has a `voice` (`strings`, `brass`, `choir`) and `notes`. Set `at` to offset the part in seconds, `bpm` for tempo (30–300, default 120) and `gain` for level (0–3). Parts play together. Use `--music` to control their combined level.

Separate notes with spaces. Use uppercase A–G and octave 1–7, with optional sharp or flat. One token lasts one beat. Write `F#4:0.5` for half a beat, `D3+A3+F4:2` for a two-beat chord and `-` for a rest. Use up to 16 parts, six pitches per chord and 1024 note events per mix. Each token lasts 0.08 to 12 seconds.

## Add recordings or revise a movie

```sh
./run.sh agent score /path/to/film.mp4 --clip 0.4:/path/to/voice.wav --cue 2:bell
./run.sh agent score /path/to/film.mp4 --replace-audio --soundtrack tension
```

The local CLI accepts MP4, MOV and M4V movies, and MKV, WebM and AVI when FFmpeg is installed. It copies the first video stream into MP4, MOV or MKV. Other video streams, subtitles and extra tracks are omitted. By default it keeps the first audio track in the mix and lowers generated audio to 23%. Use `--replace-audio` to omit the previous soundtrack in the new take. The original file stays intact.

Repeat `--clip` for up to 16 local recordings, such as M4A, MP3, WAV, AIFF or FLAC, or a movie with sound. For precise edits use `"clips":[{"at":1,"file":"voice.wav","trim":0.3,"duration":2,"gain":0.8}]` inside a mix. Paths are relative to the checkout or absolute. Trim skips seconds at the beginning of the recording. A broken sample in a recording plays as silence. Keep your recordings for revisions.

## MCP and Python

MCP uses the same mix fields as top-level arguments. Pass data only. Local clip and movie paths stay on the CLI.

| Tool | Arguments |
| --- | --- |
| `ashen_render` | `{"scene":"halo","soundtrack":"auto"}` |
| `ashen_sound` | `{"seconds":3,"parts":[{"voice":"choir","notes":"D4+A4:6"}],"cues":[{"at":1,"kind":"bell"}]}` |
| `ashen_score` | `{"take":"shot-abcdefgh","soundtrack":"tension","replace_audio":true}` |

Substitute the actual `take` returned by a movie render or score. Use `ashen_capabilities` for the sounds, voices and rooms you can choose. See [MCP setup](STUDIO.md#connecting-an-mcp-client).

For a trusted [Python shot](STUDIO.md#python-shots), set `SOUNDTRACK = "astra"` or assign the mix dictionary to `SOUNDTRACK`. An explicit `--soundtrack` replaces that setting. To generate arbitrary samples, define `score(t)` instead. Built-in audio options take precedence over that callback. To add effects to an existing custom score, run `agent score` on its finished movie.
