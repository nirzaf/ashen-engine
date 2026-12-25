"""Words that lie on the finished picture: a title, a name, a caption. They stay sharp and even,
whatever the camera, the light or the lens does behind them."""
from functools import lru_cache
import unicodedata

import numpy as np
from scipy.ndimage import gaussian_filter

FONT = "Helvetica Neue Bold"
PLACES = {f"{y} {x}".strip(): (h, v) for y, v in (("top", .07), ("", .5), ("bottom", .93)) for x, h in (("left", .055), ("", .5), ("right", .945))}
PLACES["center"] = PLACES.pop("")
ROOM = .89                                           # of the picture that a title may fill, from margin to margin


@lru_cache(maxsize=64)
def _cut(text, font, align, spacing, line, high):
    """How much of each pixel the words cover, for capitals `high` pixels tall, and how far below its top the first and
    the last line of letters stand."""
    from .letters import cover
    return cover(text, font, align, spacing, line, high)


@lru_cache(maxsize=64)
def _shade(text, font, align, spacing, line, high):
    a = _cut(text, font, align, spacing, line, high)[0]
    room = max(2, round(high*.5))
    soft = gaussian_filter(np.pad(a, room), high*.14)
    return np.minimum(1, soft*1.25), room


@lru_cache(maxsize=4096)
def _extent(text, font, align, spacing, line):
    """How wide and how tall words are, in capitals."""
    ink, first, last = _cut(text, font, align, spacing, line, 64)
    return (ink.shape[1]-2)/64, (last-first)/64+1


def _words(row):
    """A line in the parts that may stand on lines of their own: words, and in scripts without spaces every letter that no closing mark follows."""
    parts = [""]
    for a, b in zip(row, row[1:]+" "):
        parts[-1] += a
        if a.isspace() and not b.isspace() or b.isprintable() and unicodedata.category(b)[0] != "P" and "W" in map(unicodedata.east_asian_width, (a, b)):
            parts.append("")
    return [p for p in parts if p.strip()]


def _broken(text, how, room):
    """The words on as few lines as fit in `room` capitals, each about as long as the others."""
    font, align, spacing, line = how
    wide = lambda s: _extent(s, *how)[0]
    out = []
    for row in text.split("\n"):
        parts = _words(row)
        long = [wide(p.strip()) for p in parts]
        after = [wide("H H" if p[-1].isspace() else "HH")-2*wide("H") for p in parts]

        def lay(most):
            lines, at = [], most+1
            for p, w, gap in zip(parts, long, [0, *after]):
                if at+gap+w > most:
                    lines.append("")
                    at, gap = 0, 0
                lines[-1] += p
                at += gap+w
            return lines
        low, high = max(long, default=0), max(room, max(long, default=0))
        fewest = len(lay(high))
        for _ in range(12):
            middle = (low+high)/2
            low, high = (low, middle) if len(lay(middle)) == fewest else (middle, high)
        out += [s.strip() for s in lay(high)] or [""]
    return "\n".join(out)


def _held(t, h, tall):
    """Where along its height a title is held. At (x, y) by its top near the top and by its foot near the bottom. In
    between the hold glides, slowly enough that a title on its way up never stops or turns back, however tall it is."""
    return min(1, max(0, .5+(t["y"]-.5)*min(5/3, .4*h/tall))) if t["hold"] is None else t["hold"]


def fitted(t, w, h):
    """The title as it stands in a picture of this size. One that would leave it gets smaller, down to the size it has in
    a wide picture, where its height is a share of the shorter side. From there on it takes more lines, and only a word
    that is too long by itself, or more lines than the picture has room for, gets smaller still."""
    if not t["text"].strip():
        return t
    share = {"left": 0, "center": .5, "right": 1}[t["how"][1]]
    text, high = t["text"], t["size"]*h
    wide, tall = _extent(text, *t["how"])
    left, top = t["x"]*w-share*wide*high, t["y"]*h-_held(t, h, tall*high)*tall*high
    beside, beyond = left < -1 or left+wide*high > w+1, top < -1 or top+tall*high > h+1
    if not (beside or beyond):
        return t
    if beside:
        if wide*t["size"]*min(w, h) > ROOM*w:
            high = t["size"]*min(w, h)
            text = _broken(text, t["how"], ROOM*w/high)
            wide, tall = _extent(text, *t["how"])
        high = min(high, ROOM*w/wide)
    high = min(high, ROOM*h/tall)
    edge, wide, tall = (1-ROOM)/2, wide*high/w, tall*high/h
    out = dict(t, text=text, size=high/h)
    if beside:
        out["x"] = min(max(t["x"], edge+share*wide), 1-edge-(1-share)*wide)
    top = t["y"]-_held(t, h, tall*h)*tall
    return out if 0 <= top <= 1-tall else dict(out, y=min(max(top, edge), 1-edge-tall), hold=0)


def alike(titles, w, h):
    """Titles as they stand in a film of this size. Those of one size and font stay as large as each other."""
    out, sizes = [fitted(t, w, h) for t in titles], {}
    for t, f in zip(titles, out):
        kind = t["size"], t["how"]
        sizes[kind] = max(t["size"]*min(w, h)/h, min(f["size"], sizes.get(kind, 1)))
    return [dict(f, size=min(f["size"], sizes[t["size"], t["how"]])) for t, f in zip(titles, out)]


def title(text, place="bottom", size=.05, color="#ffffff", *, opacity=1, font=FONT, align=None, spacing=0, line=1.3, shade=.5, fit=None):
    """Settings of one title, checked. `size` is the height of a capital as a share of the picture's height. `fit` keeps
    it in the picture. Without it only what stands at a named place is kept, so that credits can roll through (x, y)."""
    if not isinstance(text, str) or len(text) > 2000:
        raise ValueError("A title is up to 2,000 letters between quotes")
    if isinstance(place, str):
        if place not in PLACES:
            raise ValueError("Place a title at "+", ".join(PLACES)+" or at (x, y) from 0 to 1")
        x, y = PLACES[place]
        hold = 0. if "top" in place else 1. if "bottom" in place else .5
        align = align or ("left" if "left" in place else "right" if "right" in place else "center")
    else:
        x, y = (float(v) for v in place)
        hold = None
    if not .002 <= size <= 1 or not 0 <= opacity <= 1 or not 0 <= shade <= 1:
        raise ValueError("Use a size from 0.002 to 1, and an opacity and shade from 0 to 1")
    if len(color) != 7 or color[0] != "#":
        raise ValueError("Use a color such as #ffd9a0")
    rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
    return dict(text=text, fit=hold is not None if fit is None else fit, x=x, y=y, hold=hold, size=float(size), rgb=rgb, opacity=float(opacity), shade=float(shade),
                how=(font, align or "center", float(spacing), float(line)))


def _lay(image, mask, x, y, rgb, share):
    """Blend one color through a mask, as far as it lies in the picture."""
    h, w = image.shape[:2]
    a, b, c, d = max(0, y), min(h, y+mask.shape[0]), max(0, x), min(w, x+mask.shape[1])
    if a >= b or c >= d:
        return
    m = (mask[a-y:b-y, c-x:d-x]*np.float32(share))[..., None]
    part = image[a:b, c:d]
    if image.dtype == np.uint16:                             # full-range RGB of a high-precision SDR movie
        rgb = np.asarray(rgb, np.float32)*257
    mixed = part*(1-m)+np.float32(rgb)*m
    part[:] = np.rint(mixed) if image.dtype.kind == "u" else mixed


# HDR frames are P010: ten bits of PQ in BT.2020, with color for every two by two pixels. Titles are laid on them as
# on SDR, in steps the eye finds even, where 1 is the white of paper, 203 nits. So they weigh and shade the same.
_WIDE = np.float32([[.627404, .329283, .043313], [.069097, .919540, .011363], [.016391, .088013, .895596]])


def _even(signal):
    """PQ to a gamma of 2.2, with 1 at 203 nits."""
    p = np.clip(signal, 0, 1)**(32/2523)
    return (np.maximum(p-3424/4096, 0)/(2413/128-2392/128*p))**(16384/2610/2.2)*(1e4/203)**(1/2.2)


def _pq(even):
    p = (np.maximum(even, 0)**2.2*.0203)**(2610/16384)
    return ((3424/4096+2413/128*p)/(1+2392/128*p))**(2523/32)


def _hdr(frame, lays):
    """Lay the masks on the part of a P010 frame that they cover. The rest of it stays as it is, bit for bit."""
    h, w = len(frame)*2//3, frame.shape[1]
    top, left = (max(0, min(l[i] for l in lays))//2*2 for i in (2, 1))
    foot, right = (min(n, -(-max(l[i]+l[0].shape[k] for l in lays)//2)*2) for n, i, k in ((h, 2, 0), (w, 1, 1)))
    if top >= foot or left >= right:
        return
    luma, chroma = frame[top:foot, left:right], frame[h+top//2:h+foot//2, left:right]
    y = ((luma >> 6)-np.float32(64))/876
    b, r = (((chroma[:, k::2] >> 6)-np.float32(512)).repeat(2, 0).repeat(2, 1)/896*n for k, n in ((0, 1.8814), (1, 1.4746)))
    old = _even(np.dstack((y+r, y-(.0593*b+.2627*r)/.678, y+b))).astype("f4")
    new = old.copy()
    for mask, across, down, rgb, share in lays:
        _lay(new, mask, across-left, down-top, (_WIDE @ (np.float32(rgb)/255)**2.2)**(1/2.2), share)
    hit = (new != old).any(2)
    e = _pq(new)
    y = e @ np.float32([.2627, .678, .0593])
    luma[hit] = np.rint(64+876*y[hit]).astype(np.uint16) << 6
    hit = hit.reshape(len(hit)//2, 2, -1, 2).any((1, 3))
    for k, c, n in ((0, 2, 1.8814), (1, 0, 1.4746)):
        mean = (e[..., c]-y).reshape(len(hit), 2, -1, 2).mean((1, 3))/n
        chroma[:, k::2][hit] = np.rint(512+896*mean[hit]).astype(np.uint16) << 6


def over(image, titles):
    """The picture with its titles on it, RGB8, RGB16, linear float RGB or P010."""
    titles = [t for t in titles if t["opacity"] > 0 and t["text"].strip()]
    if not titles:
        return image
    image, hdr = np.array(image), image.dtype == np.uint16 and image.ndim == 2      # RGB16 has three channels, P010 two planes
    linear = image.dtype.kind == "f"
    if linear:                                               # HDR before it is encoded, where 1 is paper white
        kind, image = image.dtype, np.maximum(image, 0).astype("f4")**(1/2.2)
    h, w = len(image)*2//3 if hdr else len(image), image.shape[1]
    for t in titles:
        if t["fit"]:
            t = fitted(t, w, h)
        high = max(2, round(t["size"]*h))
        mask, first, last = _cut(t["text"], *t["how"], high)
        align = t["how"][1]
        x = round(t["x"]*w-mask.shape[1]*{"left": 0, "center": .5, "right": 1}[align])
        # Placed by its lines, from the top of a capital to the foot of the last line, whatever letters stand in them.
        tall = last-first+high+2
        y = round(t["y"]*h-tall*_held(t, h, tall)-(first-high-1))
        lays = [(mask, x, y, t["rgb"], t["opacity"])]
        if t["shade"]:
            soft, room = _shade(t["text"], *t["how"], high)
            lays.insert(0, (soft, x-room, y-room+max(1, round(high*.05)), (0, 0, 0), t["shade"]*t["opacity"]))
        if hdr:
            _hdr(image, lays)
            continue
        for mask, across, down, rgb, share in lays:
            _lay(image, mask, across, down, np.float32(rgb)/255 if linear else rgb, share)
    return (image**2.2).astype(kind) if linear else image
