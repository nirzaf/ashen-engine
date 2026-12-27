"""Spoken lines on Linux: the Mac's dialogue, room and ducking code, reading each line with eSpeak NG instead of `say`.

eSpeak NG is an optional system program, like FriBidi for titles: `sudo apt install espeak-ng` on Debian or Ubuntu,
`sudo dnf install espeak-ng` on Fedora. Without it `sound.dialogue` stays false and a line asks for it. A line's `voice`
takes what `espeak-ng --voices` lists: a language such as en-us, its name such as English (America), or a variant
such as Alex, which reads in English. MBROLA voices need data that eSpeak NG does not carry, so they are left out.
"""
from difflib import get_close_matches
from functools import cache
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess

from .schema import Problem

_MAC = Path(__file__).resolve().parents[3] / "mac" / "studio" / "dialogue.py"
_spec = importlib.util.spec_from_file_location("studio.mac_dialogue", _MAC)
_mac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mac)

SAY = shutil.which("espeak-ng") or "/usr/bin/espeak-ng"
ROOMS, RATE = _mac.ROOMS, _mac.RATE
CHECK = "Check that espeak-ng reads this voice: espeak-ng --voices lists them"
MISSING = "Install espeak-ng for spoken lines, such as sudo apt install espeak-ng"


@cache
def voices():
    """Every voice by the names a person would type, as what espeak-ng takes after -v."""
    out = {}
    for arg, variant in (("--voices", False), ("--voices=variant", True)):
        told = subprocess.run([SAY, arg], capture_output=True, text=True, timeout=35).stdout.splitlines()[1:]
        for row in told:
            cols = row.split(None, 4)
            if len(cols) < 5 or cols[4].startswith("mb/"):
                continue
            # A file name may hold a space, as "Mr serious" does. Other languages follow it in brackets.
            language, name, file = cols[1], cols[3].replace("_", " "), re.split(r"\s{2,}|\s+\(", cols[4].rstrip())[0]
            if variant:
                out.setdefault(name.casefold(), "en+" + file.removeprefix("!v/"))
            else:
                # Two voices can share a language, such as yue. The second is only reached by its file.
                out.setdefault(name.casefold(), file if language.casefold() in out else language)
                out.setdefault(language.casefold(), language)
    return out


def voiced(name, field):
    """The voice of that name. eSpeak NG would read the line in another one without a word."""
    if name is None or name.casefold() in voices():
        return name and voices()[name.casefold()]
    near = get_close_matches(name.casefold(), voices(), 5, .5)
    raise Problem(field, f"No voice called {name} on this computer. " + ("Close to it: " + ", ".join(near) + ". " if near else "") +
                  "espeak-ng --voices lists the languages and espeak-ng --voices=variant the variants")


def synthesized(text, voice, folder):
    """A WAV file of the text, read from standard input so that it is never taken for an option or a path."""
    path = Path(folder) / "line.wav"
    subprocess.run([SAY, *(["-v", voice] if voice else []), "-w", str(path)], input=text.encode("utf-8"),
                   capture_output=True, timeout=35, check=True)
    return path


# The Mac module's own code calls these, so it reads with eSpeak NG too.
_mac.SAY, _mac.CHECK, _mac.MISSING, _mac.voices, _mac.voiced, _mac.synthesized = SAY, CHECK, MISSING, voices, voiced, synthesized
stretch, spoken, duck, impulse, finish = _mac.stretch, _mac.spoken, _mac.duck, _mac.impulse, _mac.finish
