# Studytomy · The Moment Understanding Begins

This [Linux](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md#set-up) example combines six scenes, titles, narration and music in 55 seconds at 30 fps. Review the scripts first. From the engine root, preview the 3D shot without the logo or audio.

```sh
./run.sh setup
./run.sh shot examples/studytomy/studytomy_intro.py preview --at 43
```

## Build the intro

Use a fresh copy of the example. Supply the full logo on white as `Logo.jpg` and Inter SemiBold as `fonts/Inter-SemiBold.otf`, or set `STUDYTOMY_LOGO` and `STUDYTOMY_FONT` to absolute paths. The logo layers use the row fractions in `produce.py`. Adjust those for different artwork. The final command needs `ffmpeg` on PATH with libx264 and AAC.

For narration use a separate Python environment with the following packages and model files. Stop on any error.

```sh
cd examples/studytomy
python3 -m venv .tts && .tts/bin/pip install kokoro-onnx==0.6.1 soundfile pyloudnorm scipy
mkdir -p models fonts
curl -fL -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -fL -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
.tts/bin/python tts.py && .tts/bin/python music.py && .tts/bin/python mix.py
```

Check `vo/lines.json`, listen to `mix.wav` and review the separate captions in `studytomy-intro.srt`. The mix targets −16 LUFS. Run the compositor from this folder.

```sh
../../.venv-linux/bin/python -I -B produce.py --size 4k --samples 2 --blur 2 --out film.mp4
ffmpeg -i film.mp4 -i mix.wav -map 0:v -map 1:a -c:v libx264 -crf 17 -preset slow -pix_fmt yuv420p \
       -c:a aac -b:a 256k -movflags +faststart studytomy-intro-4k.mp4
```

Check the final MP4 with `../../run.sh agent watch examples/studytomy/studytomy-intro-4k.mp4`. Paths passed to the launcher start at the engine root. Check narration against the titles and the final logo. The MP4 command leaves captions separate.
