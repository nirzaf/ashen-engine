# Direct a speaking portrait

Time the mouth and voice separately. `person.speech` moves the lips. `dialogue` in the mix speaks the words. Use both files for [the three-second portrait](examples/dialogue.json) saying “Meet me at the lake.” Copy the [mix](examples/dialogue.mix.json) and the scene for a new line.

Check `sound.dialogue` in `./run.sh agent capabilities`. Mac uses `say`. Linux needs [eSpeak NG](SOUND.md#dialogue-and-room-sound). For a recording replace the mix with `--clip 0:voice.wav`.

```sh
./run.sh agent describe person speech
./run.sh agent inspect examples/dialogue.json --at 0.55
./run.sh agent preview dialogue --at 0.55,0.99,1.31,1.84 --size draft --fps 24
./run.sh agent board examples/dialogue.json --fps 24
./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24
```

Play the returned `file`. Adjust mouth keys to the actual voice. For final size repeat the render without `--size draft` and [verify the take](STUDIO.md#verify-a-take).

<a id="speak-a-line"></a>

## Mark the sounds

Give the person `"head":45` or write `s.person(head=45, speech=keys)` for a [measured head](CHARACTERS.md#faces-and-feelings). A walker takes the same `speech` keys in `who`. See [a short answer](examples/answer.json). In [a reply](examples/reply.json) the line is “We’ll meet by the lake.” Use `U` for W and `M` for B and P. The lips lead the jaw. The example is silent.

For a [sculpture with a mouth](SCULPTING.md#let-it-speak), put up to 1,024 keys in `objects.hero.face.speech`. In Python pass `face={"speech": keys}` to `s.sculpt`.

In `objects.hero.person.speech`, place keys at the **centers** of the mouth poses. Times are seconds from the beginning of the shot, in strictly increasing order. Use up to 128 keys. The engine eases between poses and holds the first and last outside the keyed interval. Start and end with `rest` for a silent lead-in and tail.

To move a line with a [deed](CHARACTERS.md), put `speech` on the deed. Count seconds from its start. Give the deed or a beat a `feel` such as `"joy"`.

A [figure from pictures](PICTURES.md#a-face-that-speaks-and-feels) takes the same `speech` and `feel` in its `face`. With pictures such as `look-say-A.jpg` it speaks with [lips of its own](PICTURES.md#looks-of-its-own).

```json
{"speech":[{"at":0,"sound":"rest"},{"at":0.18,"sound":"M"},
           {"at":0.31,"sound":"E"},{"at":0.49,"sound":"T"},
           {"at":0.56,"sound":"rest"}]}
```

| Pose | Visible action |
| --- | --- |
| `rest`, `M` | Resting mouth or pressed lips for M, B and P |
| `A`, `E` | Lower the jaw or spread the lips and show the incisors |
| `O`, `U` | Round and project the lips with greater or smaller jaw opening |
| `F`, `S` | Show teeth in a narrow opening |
| `L`, `T` | Lift the tongue behind the upper teeth |

For manual animation, `mouth` overrides the speech list with four numbers from 0 to 1 in opening, rounding, visible teeth and tongue elevation order. Key `smirk` from −1 to 1 to lift the right or left corner respectively. Both fields support scene tracks. Keep the same seed, jaw width and styling across camera cuts.

## Review timing and light

Read `framing.hero.mouth` from the inspection result. Check the second M at 0.55 s, the open vowel at 0.99 s, the tongue at 1.31 s and the relaxed mouth at 1.84 s. The smile starts at 2.04 s. For a different voice check word boundaries again.

```sh
./run.sh agent preview examples/dialogue.json --at 0.99 --size hd --quality film --shutter 0 --lighting gi --patch '{"light":{"area_position":[-0.66,-1,1.95],"area_radius":0.32,"power":3,"direction":[-0.66,-1,0.32]}}'
./run.sh agent preview examples/dialogue.json --at 0.99 --size hd --quality film --shutter 0 --lighting gi --patch '{"light":{"direction":[-0.63,0.69,0.36],"ambient":0.5,"power":3.8},"objects":{"hero":{"seed":31,"person":{"jaw":0.6,"cut":"swept"}}}}'
```

These previews use ray tracing on a supported Mac and screen-space lighting on Linux. Omit `--lighting gi` for raster. Compare the inner eye corners, tear line, lip edge, cheek texture and hair roots. Preview large jaw openings from the angle of the shot. See [character controls](CHARACTERS.md) and [audio options](SOUND.md).
