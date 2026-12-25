"""A part of a take, drawn again as large as someone wants to see it. The Mac app asks for it when a
person goes closer than the dots of a film. One question a line comes in, one answer a line goes out,
and the scene stays ready in between."""
from contextlib import redirect_stdout
from dataclasses import dataclass
import json
import os
from pathlib import Path
import select

import numpy as np

from . import live
from .direct import Script
from .quality import OPTIONS, resolve
from .render import Drawing, dimensions
from .scene import Shot
from .surfaces import Refinement
from .update import changed, use
from .view import Camera

REST = 40                                    # seconds without a question until this ends


@dataclass(frozen=True)
class Part(Camera):
    """The same camera, looking through a part of its picture: left, top, width and height from 0 to 1."""
    box: tuple = (0, 0, 1, 1)
    shape: float = 1.

    def matrix(self, aspect):
        whole = super().matrix(self.shape)
        x, y, w, h = self.box
        whole[0] = (whole[0]-(2*x+w-1)*whole[3])/w
        whole[1] = (whole[1]-(1-2*y-h)*whole[3])/h
        return whole


class Closer(Drawing):
    box, shape = (0, 0, 1, 1), 1.

    def seen(self, scene, camera):
        return super().seen(scene, Part(**vars(camera), box=self.box, shape=self.shape))


def ours(*files):
    """Going closer is only looking, so it runs no Python that did not run here before."""
    if not all(live.script(f).exists() for f in files):
        raise ValueError("This Python shot has not run on this Mac since it came here or was changed")


class NotHere(ValueError):
    """The film shows more than one shot drawn alone at this moment, so its own picture is the right one."""


def alone(film, k):
    """Whether a frame of a film is one shot and nothing else, without a fade, a blend or a title."""
    piece = next(p for p in film.pieces() if p.start <= k < p.start+p.frames)
    task, i = piece.task, k-piece.start
    return not (task["dim"] or any(l["fade"] for l in task["layers"]) or any(first <= i < last for first, last, _ in (w["show"] for w in task.get("words", ()))))


def source(take, movie, at):
    """The shot a take shows at a second: what to draw it from, its second in there, how long it runs, its look, its rate and its shape."""
    take = Path(take)
    if (take/"film.json").is_file():
        from .film import Film
        scenes = [s["scene"] for s in json.loads((take/"film.json").read_text())["shots"]]
        ours(*(take/Path(s).expanduser() for s in scenes if isinstance(s, str) and s.lower().endswith(".py")))
        film = Film(take, final=Path(movie).name != "draft.mp4")
        k = min(film.frames-1, max(0, round(at*film.fps)))
        shot = [s for s in film.shots if s["start"] <= k < s["start"]+s["frames"]][-1]
        if shot["kind"] == "movie":
            raise NotHere("This shot is a movie, so there is nothing to draw again")
        if not alone(film, k):
            raise NotHere("A fade, a blend or a title is on the picture")
        draw, fps = film.draw(shot, film.final), film.fps/shot["speed"]             # frames in a second of the shot
        return shot["name"], draw.get("file") or draw["data"], draw["from"]+(k-shot["start"])/fps, draw["from"]+draw.get("seconds", 0), draw["look"], fps, film.wide/film.high
    receipt = json.loads((take/"receipt.json").read_text())
    file = take/"shot.py"
    if file.is_file():
        ours(file)
    return "", str(file) if file.is_file() else json.loads((take/"scene.json").read_text()), at, at, receipt["options"], receipt.get("fps", 60), receipt["width"]/receipt["height"]


class Ready:
    """The scene of the last question."""
    key = draw = None

    def close(self):
        if self.draw:
            self.draw.__exit__(None, None, None)
        self.key = self.draw = None

    def __call__(self, ask):
        name, what, at, until, look, fps, shape = source(ask["take"], ask["media"], ask["at"])
        w, h = (max(64, min(4096, int(v)//2*2)) for v in ask["size"])
        fine = 2**min(3, max(0, round(-np.log2(max(1e-3, ask["box"][3])))))      # round things get more sides the closer they are
        key = ask["take"], ask["media"], name, w, h, fine
        if key != self.key:
            self.close()
            shot = Script(what) if isinstance(what, str) else Shot(what)
            look = {k: v for k, v in look.items() if k in OPTIONS and k not in ("codec", "scale")}
            if look.get("quality", "film") == "film":
                look["subframes"] = max(16, look.get("subframes", 0), 48 if getattr(shot, "places", None) else 32 if getattr(shot, "soft", False) else 0)
            if getattr(shot, "has_focus", False) and not getattr(shot, "soft", False):
                look.setdefault("aperture", 6)
            plan, settings = resolve(look, "closer", "full", w, h, 1, fps)
            shot.data["duration"] = max(shot.data["duration"], until)
            draw = Closer(shot, plan, settings, (w, h), action="closer", reusable=False)
            if draw.refine:
                draw.refine = Refinement(shot.data, h*fine)
            draw.__enter__()
            self.key, self.draw = key, draw
        self.draw.box, self.draw.shape = tuple(ask["box"]), shape
        return self.draw.start(min(at, self.draw.duration))()


def main():
    from PIL import Image
    ready, out, asks = Ready(), os.fdopen(os.dup(1), "w"), os.fdopen(os.dup(0))
    os.dup2(2, 1)                                                              # a shot may print, or read what is typed
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    try:
        while select.select([asks], [], [], REST)[0] and (line := asks.readline()):
            ask = json.loads(line)
            try:
                with use():
                    if changed():                                              # the app asks the new engine
                        break
                    Image.fromarray(ready(ask)).save(ask["out"], "JPEG", quality=95, subsampling=0)
                said = {"file": ask["out"]}
            except NotHere as exc:
                said = {"no": str(exc), "here": True}
            except Exception as exc:
                ready.close()
                said = {"no": str(exc) or type(exc).__name__}
            print(json.dumps(said), file=out, flush=True)
    finally:
        ready.close()
    return 0
