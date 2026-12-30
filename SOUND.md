# Music and sound design

[Hear the theme](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Ashen-Theme.wav) · [Watch the scored Bridge flight](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sound/Bridge-Scored-1080p60.mp4) · [Recreate the flight](MAC.md#score-the-flight)

Run from the engine root. Ashen makes stereo music and effects locally at 48 kHz. Check `sound` in `./run.sh agent capabilities`. `voices` lists instruments. For speech check `dialogue` and the [system voices](#dialogue-and-room-sound).

| Goal | Command |
| --- | --- |
| Render a new film with music and accents | `./run.sh agent render halo --soundtrack auto` |
| Hear a street without music | `./run.sh shot examples/arcade.py render --soundtrack effects` after reviewing the script |
| Match sound to a character's footsteps | `./run.sh agent render arrival --footsteps` |
| Walk from stone onto a rug with music and a spoken line | `./run.sh agent call < examples/foley.request.json` |
| Score a speaking portrait | `./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24` |
| Score an existing film without redrawing | `./run.sh agent score /path/to/film.mp4` |
| Place two effects without music | `./run.sh agent sound 3 --cue 0.5:whoosh --cue 1.6:impact:0.7` |
| Hear an original theme | `./run.sh agent sound 8 --mix @examples/ashen_theme.json` |
| Recreate the Astra soundtrack | `./run.sh agent sound 17.5 --soundtrack astra` |
| Score the original eight-second Bridge flight | `./run.sh agent score /path/to/bridge.mp4 --mix @examples/bridge_sound.json` |

WAVs use 16-bit PCM. For movies the engine mixes in floating point and encodes AAC at 320 kb/s with the Mac's own encoder. Linux uses the FFmpeg that comes with its setup.

Use the returned `file`. Each run creates a fresh take. The `receipt` keeps the full cue sheet and detected accents under `sound` or `plan.sound`. Replies summarize long lists. Use `--dry-run` to check timings and options before export. Cut detection runs during production.

## Follow a character

Try `./run.sh shot examples/last_step.py render --size draft --footsteps --impacts`. In Python, automatic sounds take the cast, routes and starting positions from second zero. Keep them present then. Use `--cue` for events you animate yourself. Both paths take `--soundtrack`, `--cue` and `--mix`.

Use `--footsteps` on a JSON or Python render or `"footsteps":true` in a render request. Ashen places a synthesized step at each landing in a continuous walk, run or [route](CHARACTERS.md#direct-a-route). Sculptures and figures that `walk`, `run`, `turn`, dance or `hop` with `do` are heard too. Left and right feet differ a little in pitch, turns are softer and pauses are silent. Use `--soundtrack ambient` to include music. A [world](STUDIO.md#world) adds wind and rain, with a lower patter near roofs, and gives steps a crunch on snow or a splash on wet ground. For silence use `--soundtrack off` alone.

Every step and every [impact](DYNAMICS.md#drop-a-prop) is heard from where the camera is at that moment, after cuts, groups and copies. A foot that lands on the left of the picture sounds from the left. In a shot of a whole person or closer, steps have their full level. In a wider shot they get quieter, down to a tenth, and never go silent. Copies that move in step land up to 50 ms apart, the same way each time.

Use `--dry-run` to check `plan.footsteps` and `plan.sound.cues`, which has one entry with `at`, `pan` and `gain` for each step. Generated sounds do not count toward the limit of 128 cues and 512 sounds. The timing follows the rig. For a Python shot inside `film.json` or an existing movie, give timed `footstep` cues.

### Change floors during a walk

The [rug crossing](examples/foley.request.json) places the first two steps on stone and the next two on carpet. A surface timeline applies to all walkers. Place the change just before the first landing on the new floor. Check the foot positions with `agent inspect` if you adjust stride or tempo. Ashen does not infer sound from the visible floor material.

```sh
./run.sh agent render person --footsteps --fps 30 --mix '{"room":"studio","surfaces":[{"at":0,"material":"stone"},{"at":0.95,"material":"carpet"}]}' --dry-run
```

Use `plain`, `stone`, `carpet`, `wood`, `gravel`, `snow` or `water`. Start at zero and give up to 64 changes in increasing time order. To override the timeline on a particular cue, set `"material":"wood"` on that `footstep`. Inspect `footfall_counts` under `plan.sound` for the number of steps on each surface, including repeats.

### Dialogue and room sound

Set `room` to `studio` for close reflections or `hall` for a longer stereo decay. The default `dry` leaves the generated mix unchanged. The room processes the generated score, effects and speech. It leaves imported clips and the existing movie's audio alone. Allow space at the end of the shot for the tail.

```json
{
  "soundtrack":"ambient", "music":0.45, "room":"studio", "duck":0.72,
  "dialogue":[{"at":0.35,"duration":1.5,"text":"Meet me at the lake.","gain":1}]
}
```

Speech uses the default installed macOS voice through `say`. Set `voice` on each line to use different speakers. `say -v '?'` lists what is installed. On Linux it uses [eSpeak NG](https://github.com/espeak-ng/espeak-ng) when `espeak-ng` is installed (`sudo apt install espeak-ng`). There a `voice` is a language such as `en-gb`, its name such as `English (Great Britain)`, or a variant such as `Alicia`, as `espeak-ng --voices` and `espeak-ng --voices=variant` list them. Check `sound.dialogue` in capabilities. A dry run checks the inputs without speaking. The actual sound depends on the installed system voice. The text is saved in the receipt. For a performed voice, bring a local recording with `--clip`.

- Give up to 32 phrases with `at`, `duration` (0.12–30 seconds) and `text` (1–320 printable characters without square brackets). Start before the end. Up to 1/24 second of overrun is trimmed. Longer overruns fail. Leave gaps for pauses. At extreme speeds the error suggests a duration.
- Set each phrase's `gain` from 0 to 2. During speech, `duck` lowers the generated music in advance of the line and restores it gradually. The default 0.72 leaves 28% of the music level. Zero leaves it unchanged. This control does not change footstep levels or apply to imported clips.
- For visible dialogue, match [phrase windows](examples/dialogue.mix.json) to the [mouth poses](examples/dialogue.json). Speech and facial animation share the shot clock. The agent authors the mouth timing, so check the rendered line for lip alignment.
- With speech or room processing, inspect `generated_peak` in the completed sound receipt. This is the largest absolute generated sample before adding existing audio and local clips, with 1 equal to full scale.

## Pick a soundtrack

Give a word, combine words or fill in just the fields you care about. The first word has more weight. An unfamiliar word blends the two closest spellings. Check `sound.score.rows` to see what played.

```sh
./run.sh agent sound 20 --sound-name "Cold Harbour" --soundtrack "neon dread"
./run.sh agent describe soundtrack neon
./run.sh agent sound 12 --soundtrack '{"like":"cathedral","key":"Eb","mode":[0,1,5,7],"metre":3,"space":0.9}' --cue 8:reveal
```

| Start with | What you hear |
| --- | --- |
| `neon` | A slow Phrygian synth pulse over bass and short drums |
| `dread` | A drone, close bowed metal tones and a double heartbeat |
| `cathedral` | Organ chords, choir and a tolling bell |
| `machine` | Driven bass, struck iron and ticks |
| `frost` | High glass and strings in a wide space |
| `requiem` | Felt piano and one low string line |
| `storm` | Deep drums and brass |
| `void` | Sub bass and reversed swells |
| `dawn`, `wonder` | Piano and reed, or bright bells and choir |
| `chase`, `tender` | Fast broken chords, or a quiet piano line |
| `cinematic`, `ambient`, `tension` | Full orchestra, slow open fifths, or a fast string pulse |
| `auto` | A blend from the seed and any known night, town, snow, storm or fast cuts. Adds accents at likely cuts. |
| `astra` | The fixed [Tidal Engine](ASTRA.md) score. Use 17.5 seconds and its default seed of 633 for the original. |
| `effects` | Scene sound, cues, parts, speech and clips without a score |
| `off` | Silence, including Python shots with a score. Omit all other audio options. |

### Sound from the scene

Use `./run.sh agent render metropolis --soundtrack effects` for street sound without music. Give `--soundtrack auto` for music too. An explicit soundtrack other than `off` lets the renderer follow passing vehicles, distant traffic, crowds, nearby steps, surf and waterfalls. An explicit cue of the same kind replaces that layer. Use gain 0 to mute it. Ashen fills up to 128 cue slots with scene sounds after counting your cues, footsteps and impacts.

Wind and rain can sound even without flags. They come from the drawn frames and may be absent from a dry run. Use `--soundtrack off` alone for silence. In [film.json](FILMS.md#write-the-list) use `"sound":false` for silence. There `"sound":{"soundtrack":"off"}` still allows shot cues and dialogue.

`score` defaults to `auto` and `sound` to `cinematic`. Parts, cues, dialogue or clips alone select `effects`. Name a soundtrack for music with them. Set `--music` and `--effects` from 0 to 2. Both default to 1.

### Give the film its own theme

The shot name or movie filename without its extension sets `sound_seed`. When scoring a take, Ashen first looks for its saved name or revision. An unnamed shot uses its revision. A WAV without a name uses its length. Set `sound_name` in a mix or `--sound-name` on the command line to keep a theme across edits. For a multi-shot film, put `sound_name` in the film's `sound` object. An explicit `--sound-seed` wins. The plan and take receipt keep the seed. Use the same name, timing, scene and settings to repeat a score.

The composer writes one timeline. A short tune returns over new chords, turns upside down and stretches out at the main downbeat. Voices enter in stages. The music dips before the hit, fills out and fades at the end. Longer scores change their playing and harmony in sections. Notes and hall reflections continue across audio blocks.

The loudest requested `reveal` sets the downbeat, even with `--effects 0`. Otherwise the strongest detected cut wins. Detection compares small gray frames eight times a second. A flash can count as a cut. If the Mac cannot decode frames, Ashen tries FFmpeg when installed. Otherwise it uses the planned timing. Without a measured strength, the cut nearest 70% wins. With no cuts the seed picks a time. Tempo can bend up to 6%. A short opening bar takes up any larger difference. The receipt gives the requested or chosen `tempo`, actual `bpm`, `downbeat` in seconds and `motif` in scale steps under `score`. Automatic effects skip accents within 0.55 seconds of cues without a `path`.

Use `./run.sh agent describe soundtrack` for fields. A named row and a custom score use the same controls.

- `like` starts from a word or blend. Omit it to start from `auto`.
- `key` takes a note such as C or Bb, or 0 to 11 starting at C. Set `mode` to `minor`, `major`, `phrygian`, `locrian`, `harmonic minor`, `whole tone`, `hollow fifths` or rising semitones from 0 through 11 starting at 0.
- `tempo` is beats per minute, 25 to 240. `metre` is beats per bar, 1 to 12.
- Set `tension`, `weight`, `warmth`, `dirt`, `space`, `motion` and `light` from 0 to 1. They shape intervals, bass level, softness, drive, hall size, rhythm and brightness.
- `roles` replaces the players with 1 to 12 entries. Each takes a `voice` and a `role`. Choose `drone`, `held` chords, `pulse`, `broken` chords, `motif`, `toll`, `swell` into the next bar or `beat`. Set `register` to a MIDI note from 24 to 96, `gain` from 0 to 3 or `count` from 1 to 24 for evenly spaced accents per bar on beat, pulse or broken chords.

```json
{
  "soundtrack": {
    "like": "frost",
    "motion": 0.7,
    "roles": [
      {"role":"drone","voice":"organ","register":40},
      {"role":"motif","voice":{"like":"glass","attack":0.08},"register":70},
      {"role":"beat","voice":"iron","count":3,"gain":0.6}
    ]
  }
}
```

## Direct a mix

Pass an inline JSON object or `--mix @file.json`. CLI flags replace matching fields, including whole arrays. Times are in seconds from the start of the film. A mix can last 0.01 to 3,600 seconds. Use [Bridge](examples/bridge_sound.json) for a complete camera pass or [Ashen theme](examples/ashen_theme.json) for original music.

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

Repeat `--cue seconds:kind[:gain]` for simple placements. The 21 cue kinds take these controls.

| Family | Kinds |
| --- | --- |
| Impacts and rhythm | `impact`, `drum`, `footstep`, `tick`, `thunder` |
| Movement and transitions | `flyby`, `whoosh`, `rise`, `hush`, `reveal` |
| Surroundings | `wind`, `rain`, `ocean`, `fire`, `ice` |
| Pitched sounds and synthesis | `bell`, `chime`, `engine`, `laser`, `tone`, `noise` |

- `at` marks the start, except for `rise` (end), `flyby` and `whoosh` (center). A `reveal` builds up, dips the generated mix, then hits at `at`. A `hush` briefly dips that mix. These dips leave recordings and the input film's audio alone.
- Shape sounds with `duration` (0.02–12), `gain` (0–3), `attack`, `release`, `pan` and `end_pan` (−1 left to 1 right). Use `pitch` in semitones (−24 to 24) for pitched components. Sounds that reach past the start or the end of the film fade there.
- For `tone` and `laser`, use `wave` (`sine`, `triangle`, `square`, `saw`), `hz` and `end_hz` (20–12000) to sweep the pitch. On `noise`, the frequencies set the filter band.
- Set `count` and `every` to repeat a cue up to 128 times. Allow up to 128 cue entries and 512 placements including repeats, besides the footsteps and impacts the engine adds. Ashen skips repeats past the end and rejects a cue only if none of it can be heard.

### Land on the sound

In a Python shot, time what lands and what it sounds like with one list. [Three stones](examples/landing.py) shows it whole.

```python
from studio.events import Timeline
LANDS = Timeline(60, {"stone": {"frame": 72, "gain": 1.5}, "coin": {"frame": 90, "kind": "tick"}})
SOUNDTRACK = {"cues": LANDS.cues()}
```

Let the motion end at `LANDS.time("stone")` in seconds. An entry takes the fields of a cue without `at`, and is an `impact` unless you name another `kind`. Drafts at another frame rate keep the same seconds. `agent watch` can flag a [drowned cue](FILMS.md#what-it-notices).

### Move a sound past the camera

```sh
./run.sh agent sound 3 --mix '{"cues":[{"kind":"flyby","at":1.5,"duration":2,"path":[[-1,0.2,-1,12,1.1],[0,1,0,2,1],[1,0.2,1,12,0.9]]}]}'
```

Give up to 64 keys in increasing time order. Each holds seconds relative to `at` (−12 to 12), level (0 to 1), pan (−1 to 1), distance in metres and pitch ratio (0.5 to 1.5). A flyby with a path starts at its first key. In a film, shot `speed` retimes the path with the cue.

## Compose a theme

```sh
./run.sh agent sound 4 --mix '{"parts":[{"voice":"strings","notes":"D3+A3:4 Bb2+F3:2 C3+G3:2"},{"voice":"brass","notes":"- D4 F4 A4:2 G4 E4:2"}]}'
```

Each part has a `voice` and `notes`. Set `at` to offset the part in seconds, `bpm` for tempo (30–300, default 120) and `gain` for level (0–3). Parts play together. Use `--music` to control their combined level.

Separate notes with spaces. Use uppercase A–G and octave 1–7, with optional sharp or flat. One token lasts one beat. Write `F#4:0.5` for half a beat, `D3+A3+F4:2` for a two-beat chord and `-` for a rest. Use up to 16 parts, six pitches per chord and 1024 note events per mix. Each token lasts 0.08 to 12 seconds.

### Shape a voice

Parts and score roles use the same instruments. Start with `strings`, `brass`, `choir`, `bass`, `pulse`, `glass`, `bell`, `felt`, `metal`, `organ`, `reed`, `reverse`, `sub`, `drum`, `iron`, `tick` or `heartbeat`. Use `./run.sh agent describe instrument bell` to see a row. Replace the name with any fields, optionally starting from `like`.

```sh
./run.sh agent sound 4 --mix '{"parts":[{"voice":{"like":"bell","ratios":[[1,1,1.7],[2.71,0.4,0.6]],"burst":0.1},"notes":"C4:4 Bb3:4"}]}'
```

- `slope` sets how fast higher partials fade. `odd` keeps odd harmonics only. Each peak in `formants` gives frequency in Hz, width in octaves and gain above the spectral `floor`. Use `ratios` instead for struck sounds. Each triple gives frequency ratio, gain and decay time in seconds.
- The filter opens from `closed` to `cutoff` in Hz and closes as the note falls. Set `attack`, `hold`, `fall` and `release` in seconds and `sustain` from 0 to 1. Short notes fit the attack and release inside the note. Set `reverse` to true for a swell.
- `glide`, `vibrato` and `detune` use cents. Set `players` from 1 to 12, stereo `width` from 0 to 1 and `drive` from 0 to 4.
- `breath` adds steady noise. `burst` adds a short strike. Both run from 0 to 1. A `drop` of 1 starts at twice the written frequency. Set `double` to true for a second stroke in a beat role.

## Add recordings or revise a movie

```sh
./run.sh agent score /path/to/film.mp4 --clip 0.4:/path/to/voice.wav --cue 2:bell
./run.sh agent score /path/to/film.mp4 --replace-audio --soundtrack tension
```

The local CLI accepts MP4, MOV and M4V movies, and MKV, WebM and AVI when FFmpeg is installed. It copies the first video stream into MP4, MOV or MKV. Other video streams, subtitles and extra tracks are omitted. By default it keeps the first audio track in the mix and lowers generated audio to 23%. Use `--replace-audio` to omit the previous soundtrack in the new take. The original file stays intact.

To change only the picture of a movie whose sound is right, render the new picture at the same length and give it the earlier sound, bit for bit.

```sh
./run.sh agent score NEW_TAKE --keep-sound EARLIER_TAKE
```

Repeat `--clip` for up to 16 local recordings, such as M4A, MP3, WAV, AIFF or FLAC, or a movie with sound. For precise edits use `"clips":[{"at":1,"file":"voice.wav","trim":0.3,"duration":2,"gain":0.8}]` inside a mix. Relative paths start in the engine folder for a single shot and beside `film.json` for a film. Absolute paths work on the command line. Trim skips seconds at the beginning of the recording. A broken sample in a recording plays as silence. Keep your recordings for revisions.

For [other programs](CONNECT.md#there-and-back), `./run.sh agent export SCENE --sound TAKE` writes a WAV beside the scene. When `bring` returns `sounds`, add the files with `--clip SECONDS:FILE`.

## MCP and Python

MCP uses the same mix fields as top-level arguments. Pass data only. Local clip and movie paths stay on the CLI.

| Tool | Arguments |
| --- | --- |
| `ashen_render` | `{"scene":"halo","soundtrack":"auto"}` |
| `ashen_sound` | `{"seconds":3,"parts":[{"voice":"choir","notes":"D4+A4:6"}],"cues":[{"at":1,"kind":"bell"}]}` |
| `ashen_score` | `{"take":"shot-abcdefgh","soundtrack":"tension","replace_audio":true}` |

Substitute the actual `take` returned by a movie render or score. Use `ashen_capabilities` for the sounds, voices and rooms you can choose. See [MCP setup](STUDIO.md#connecting-an-mcp-client).

For a trusted [Python shot](STUDIO.md#python-shots), set `SOUNDTRACK = "astra"` or assign the mix dictionary to `SOUNDTRACK`. An explicit `--soundtrack` replaces that setting. To generate arbitrary samples, define `score(t)` instead. Built-in audio options take precedence over that callback. To add effects to an existing custom score, run `agent score` on its finished movie.
