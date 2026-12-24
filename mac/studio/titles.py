"""Words that lie on the finished picture: a title, a name, a caption. They stay sharp and even,
whatever the camera, the light or the lens does behind them."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

FONT = "Helvetica Neue Bold"
PLACES = {f"{y} {x}".strip(): (h, v) for y, v in (("top", .07), ("", .5), ("bottom", .93)) for x, h in (("left", .055), ("", .5), ("right", .945))}
PLACES["center"] = PLACES.pop("")


@lru_cache(maxsize=64)
def _cut(text, font, align, spacing, line, high):
    """How much of each pixel the words cover, for capitals `high` pixels tall, and where their first baseline starts."""
    from .letters import cover
    return cover(text, font, align, spacing, line, high)


@lru_cache(maxsize=64)
def _shade(text, font, align, spacing, line, high):
    a = _cut(text, font, align, spacing, line, high)
    room = max(2, round(high*.5))
    soft = gaussian_filter(np.pad(a, room), high*.14)
    return np.minimum(1, soft*1.25), room


def title(text, place="bottom", size=.05, color="#ffffff", *, opacity=1, font=FONT, align=None, spacing=0, line=1.3, shade=.5):
    """Settings of one title, checked. `size` is the height of a capital as a share of the picture's height."""
    if not isinstance(text, str) or len(text) > 2000:
        raise ValueError("A title is up to 2,000 letters between quotes")
    if isinstance(place, str):
        if place not in PLACES:
            raise ValueError("Place a title at "+", ".join(PLACES)+" or at (x, y) from 0 to 1")
        x, y = PLACES[place]
        align = align or ("left" if "left" in place else "right" if "right" in place else "center")
    else:
        x, y = (float(v) for v in place)
    if not .002 <= size <= 1 or not 0 <= opacity <= 1 or not 0 <= shade <= 1:
        raise ValueError("Use a size from 0.002 to 1, and an opacity and shade from 0 to 1")
    if len(color) != 7 or color[0] != "#":
        raise ValueError("Use a color such as #ffd9a0")
    rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
    return dict(text=text, x=x, y=y, size=float(size), rgb=rgb, opacity=float(opacity), shade=float(shade),
                how=(font, align or "center", float(spacing), float(line)))


def _lay(image, mask, x, y, rgb, share):
    """Blend one color through a mask, as far as it lies in the picture."""
    h, w = image.shape[:2]
    a, b, c, d = max(0, y), min(h, y+mask.shape[0]), max(0, x), min(w, x+mask.shape[1])
    if a >= b or c >= d:
        return
    m = (mask[a-y:b-y, c-x:d-x]*np.float32(share))[..., None]
    part = image[a:b, c:d]
    if image.dtype == np.uint16:
        rgb = np.asarray(rgb, np.float32)*257
    part[:] = np.rint(part*(1-m)+np.float32(rgb)*m)


def over(image, titles):
    """The picture with its titles on it."""
    titles = [t for t in titles if t["opacity"] > 0 and t["text"].strip()]
    if not titles:
        return image
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Titles go on SDR films. Choose h264, hevc or prores")
    image = np.array(image)
    h, w = image.shape[:2]
    for t in titles:
        high = max(2, round(t["size"]*h))
        mask = _cut(t["text"], *t["how"], high)
        align = t["how"][1]
        x = round(t["x"]*w-mask.shape[1]*{"left": 0, "center": .5, "right": 1}[align])
        y = round(t["y"]*h-mask.shape[0]*(0 if t["y"] < .33 else 1 if t["y"] > .67 else .5))
        if t["shade"]:
            soft, room = _shade(t["text"], *t["how"], high)
            _lay(image, soft, x-room, y-room+max(1, round(high*.05)), (0, 0, 0), t["shade"]*t["opacity"])
        _lay(image, mask, x, y, t["rgb"], t["opacity"])
    return image
