"""British English narration with Kokoro-82M (voice bf_emma) through kokoro-onnx."""
import json, sys
from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = Path(__file__).resolve().parent
LINES = [
    ("q", 0.9, "Every great discovery begins with a single question."),
    ("beyond", 7.7, "What if learning could take you beyond the pages of a textbook?"),
    ("alive", 17.0, "Imagine seeing concepts come alive, exploring ideas, and discovering how things really work."),
    ("pace", 26.9, "With A.I.-assisted learning and expert teacher guidance, every student can learn at their own pace."),
    ("potential", 37.0, "Turn curiosity into understanding, practice into confidence, and knowledge into limitless possibilities."),
    ("brand", 49.75, "Studytommy. Epitome of ee-tutoring."),
]
voice = sys.argv[1] if len(sys.argv) > 1 else "bf_emma"
speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.92
k = Kokoro(str(HERE / "models/kokoro-v1.0.onnx"), str(HERE / "models/voices-v1.0.bin"))
(HERE / "vo").mkdir(exist_ok=True)
out = []
for name, at, text in LINES:
    audio, rate = k.create(text, voice=voice, speed=speed if name != "brand" else speed * .88, lang="en-gb")
    path = HERE / "vo" / f"{name}.wav"
    sf.write(path, audio, rate)
    out.append(dict(name=name, at=at, text=text, seconds=round(len(audio) / rate, 2), rate=rate))
    print(name, at, round(len(audio) / rate, 2), "ends", round(at + len(audio) / rate, 2))
(HERE / "vo" / "lines.json").write_text(json.dumps(out, indent=2))
