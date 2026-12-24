# Direct a speaking portrait

The [three-second scene](examples/dialogue.json) mouths “Meet me at the lake,” pauses and smiles. The [mix](examples/dialogue.mix.json) speaks the three phrases on a shared timeline with a quiet score. Speech uses the installed macOS voice. The [engine setup](ONBOARDING.md) is all it needs.

```sh
./run.sh agent describe person speech
./run.sh agent inspect examples/dialogue.json --at 0.55
./run.sh agent board examples/dialogue.json
./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24
```

## Mark the sounds

In `objects.hero.person.speech`, place keys at the **centers** of the mouth poses. Times are seconds from the beginning of the shot, in strictly increasing order. Use up to 128 keys. The engine eases between poses and holds the first and last outside the keyed interval. Start and end with `rest` for a silent lead-in and tail.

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

Use the same list in Python with `s.person(speech=keys)`. For manual animation, `mouth` overrides the speech list with four numbers from 0 to 1 in opening, rounding, visible teeth and tongue elevation order. Key `smirk` from −1 to 1 to lift the right or left corner respectively, with smaller changes to that cheek, lid and brow. Both fields support scene tracks. Keep the same seed, jaw width and styling across camera cuts.

## Review timing and light

Read `framing.hero.mouth` from the inspection result. Check the second M at 0.55 s, the open vowel at 0.99 s, the tongue at 1.31 s and the relaxed mouth at 1.84 s. The smile starts at 2.04 s. The mouth keys approximate the example line. They are independent of the audio. Listen for word boundaries and adjust the keys for the chosen voice or a new recording. Changing a phrase in the mix does not change the mouth poses.

```sh
./run.sh agent preview examples/dialogue.json --at 0.99 --size hd --quality film --shutter 0 --lighting gi --patch '{"light":{"area_position":[-0.66,-1,1.95],"area_radius":0.32,"power":3,"direction":[-0.66,-1,0.32]}}'
./run.sh agent preview examples/dialogue.json --at 0.99 --size hd --quality film --shutter 0 --lighting gi --patch '{"light":{"direction":[-0.63,0.69,0.36],"ambient":0.5,"power":3.8},"objects":{"hero":{"seed":31,"person":{"jaw":0.6,"cut":"swept"}}}}'
```

The two previews use ray tracing. For a raster preview, omit `--lighting gi` and expect a directional shadow. Compare the inner eye corners, tear line, lip edge, cheek texture and hair roots. The face uses stylized geometry with a hinged lower jaw and patches for the tongue and teeth. Extreme profiles and large jaw openings need a dedicated preview. See [character controls](CHARACTERS.md) and [audio options](SOUND.md).
