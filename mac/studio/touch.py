"""Touch-ups: what many pictures of someone cannot agree on, drawn once and put back from exactly there.

Ashen draws the figure as it is now, from a few cameras of its own. An image tool draws the same views again with clean
hair and clothes. Saved under the names given, they go back on the figure from the very cameras they were drawn over, only
at the heights they were asked for, so a face that is right stays as it is. The second round is drawn over the first, so
both show the same thing where they meet."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .shared import put

START = "over-"
#        name, side, above level, middle of the picture above the chin and its width in centimetres, from and to above the chin, how much it is worn before the others, what is asked for
VIEWS = (((("right", 72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("left", -72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("crown", 0, 42), (20, 39), (9, 60), .4, "hair")),
         ((("chest", 0, 15), (-4, 54), (-28, 6), 2.2, "clothes"), (("back", 180, 15), (-4, 54), (-28, 6), 2., "clothes"), (("nape", 180, 35), (20, 39), (9, 60), .5, "hair")))
FAR = 300.
ASK = {"clothes": "Make the shoulders, the collar, the chest and the upper arms clean and crisp: whole edges, straight seams, every button, strap and badge once, no smears, no doubled lines and no stray patches. Where cloth and skin are mixed up, put them right as the other pictures have them. Leave the face and the hair exactly as they are.",
       "hair": "Make the hair clean: fine crisp strands that run one way, each bun, braid or curl one whole shape, no smears and no patches. The outline of the hair stays. Leave the face and the clothes exactly as they are."}


def camera(here, name):
    """The camera a picture was drawn over, by the name it was saved under."""
    file = here/"over"/(Path(name).stem+".json"); return json.loads(file.read_text()) if file.is_file() else None


def wanted(name, figure, reading, here):
    """The next views to be drawn over, each drawn now, or none when all are there."""
    from .figures import load, stage
    from .render import glimpse
    from .scene import Shot
    have = {Path(n).stem for n in (*reading["around"], *reading["without"])}; todo = next(([v for v in some if START+v[0][0] not in have] for some in VIEWS if any(START+v[0][0] not in have for v in some)), [])
    if not todo or getattr(figure, "chin", None) is None or "head" not in figure.named: return []
    made = load(name); k = made.height/170; at = made.limbs[made.named["head"]].joints.mean(0)[:2]/k; rest, mover = made.stance, made.mover; was = mover.stance; (here/"over").mkdir(exist_ok=True); out = []
    level = [(n, a) for n, a in reading["around"].items() if not n.startswith(START)]
    edge = np.asarray(Image.open(here/"around"/min(level, key=lambda q: abs(q[1]))[0]).convert("RGB").resize((64, 64)), float)[:12, [*range(8), *range(56, 64)]]/255; back = (np.median(edge, (0, 1))**2.2).round(4).tolist()      # before the backdrop of its own pictures
    try:
        made.stance = mover.stance = {"turns": {}}                       # its arms where they were in the pictures
        for (what, side, tip), (z, wide), band, pull, ask in todo:
            mid = [float(at[0]), float(at[1]), figure.chin+z]; stem = START+what; turn = np.radians([-side, tip]); d = np.array([np.sin(turn[0])*np.cos(turn[1]), -np.cos(turn[0])*np.cos(turn[1]), np.sin(turn[1])]); eye = np.array(mid)+d*FAR
            plan = stage(name, figure, [{"life": 0}], aspect="square"); plan["camera"] = dict(eye=(eye*k).round(5).tolist(), target=(np.array(mid)*k).round(5).tolist(), fov=float(np.degrees(2*np.arctan(wide/2/FAR)))); plan["objects"].pop("ground")
            plan["light"] = {"direction": [0, -.6, .7], "power": .05, "ambient": .03, "fog": 0, "clouds": 0, "horizon": back, "zenith": back}
            guide = here/"over"/f"{stem}.jpg"; put(guide, glimpse(Shot(plan), at=0, size="1024x1024", quality="film"), quality=95); put(here/"over"/f"{stem}.json", json.dumps(dict(side=side, tip=tip, far=FAR, at=mid, size=1/wide, band=[figure.chin+b for b in band], pull=pull)))
            near = sorted(level, key=lambda q: abs((q[1]-side+180) % 360-180))[:2]
            out.append(dict(side=side, save_as=f"{stem}.jpg", over=str(guide.resolve()), draw=f"Draw {guide.name} again from exactly the same camera, with everything at the same place and the same size. {ASK[ask]} Take the look from {' and '.join(n for n, _ in near)}, which I give you as well. The same light and brightness, no bright rim round the figure, the same plain backdrop."))
    finally: made.stance, mover.stance = rest, was
    return out
