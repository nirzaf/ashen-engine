"""Eyes and ears for an agent. A film becomes one picture that shows how it goes, and a
list of what a person would notice: a jump, a hole, a dead stretch, a sound off its mark."""
from pathlib import Path
import math
import sys

import numpy as np
from PIL import Image, ImageDraw

from .schema import Problem
from .shared import font

W, H = 240, 135                   # small enough to go through a film quickly, fine enough to see a pop
WIDE = 1600
INK, DIM, LINE, HOT = (236, 238, 242), (138, 146, 158), (46, 51, 60), (255, 92, 76)


def clock(t):
    return f"{int(t//60)}:{t%60:05.2f}" if t >= 60 else f"{t:.2f} s"


def where(cell, across, down):
    """Words for a part of the picture."""
    x, y = (cell[1]+.5)/across, (cell[0]+.5)/down
    up, side = "top" if y < .36 else "bottom" if y > .64 else "", "left" if x < .36 else "right" if x > .64 else ""
    return f"at the {up} {side}".strip().replace("  ", " ") if up or side else "in the middle"


def found_again(before, after, y, x, half=20, reach=12):
    """The best match, 0 to 1, of the patch around a point of one frame in the frame before it."""
    h, w = after.shape
    half = min(half, h//4, w//4)
    y, x = int(min(max(y, half), h-half)), int(min(max(x, half), w-half))
    patch = after[y-half:y+half, x-half:x+half]
    area = np.pad(before, reach, mode="edge")[y-half:y+half+2*reach, x-half:x+half+2*reach]
    tiles = np.lib.stride_tricks.sliding_window_view(area, patch.shape)[::2, ::2]
    a = patch-patch.mean()
    b = tiles-tiles.mean((2, 3), keepdims=True)
    # Two units of noise, so that flat places count as the same.
    noise = 4*a.size
    return float((((b*a).sum((2, 3))+noise)/np.sqrt(((b*b).sum((2, 3))+noise)*((a*a).sum()+noise))).max())


def neighbours(times, at, offsets):
    """Consecutive source frames around the picture on screen at a given time."""
    i = max(0, int(np.searchsorted(times, at+1e-4, "right"))-1)
    return [times[min(max(i+k, 0), len(times)-1)] for k in offsets]


class Reel:
    """Every frame of a movie, small and grey, and what follows from one to the next."""

    def __init__(self, path, shots=None):
        import media
        self.path = Path(path)
        self.index = media.frame_index(path) if hasattr(media, "frame_index") else None
        about = self.index[0] if self.index else media.info(path)
        if not about["width"]:
            raise Problem("film", f"{self.path.name} holds no pictures")
        self.fps, self.seconds, self.size = about["fps"], about["seconds"], (about["width"], about["height"])
        w, h = (W, max(2, round(W*self.size[1]/self.size[0]/2)*2)) if self.size[0] >= self.size[1] else (max(2, round(W*self.size[0]/self.size[1]/2)*2), W)
        self.shape = h, w
        # Where the shots are known, a Mac keeps the pictures for the sheet on the way instead of reading the film twice.
        self.kept, more = {}, {}
        if shots and sys.platform == "darwin":
            *_, cell_w, cell_h, at = grid(self, shots)
            self.kept = {self.near(t): None for row in at for t in row}
            more["also"] = cell_w, cell_h, self.kept
        # A film at 120 frames a second still shows its jumps at 60.
        step = max(1, round(self.fps/60))
        self.bright, self.high, self.low, self.flat = [], [], [], []
        self.change, self.cells = [0.], []
        before = kept = None
        self.rate = self.fps/step
        # A film that stands still shimmers a little from its compression. Pictures half a second apart tell the difference.
        samples, self.drift = [], []
        times = self.index[1] if self.index else None
        interval = max(1, round(self.rate/2))/self.rate
        next_sample = -math.inf
        for i, frame in enumerate(self.frames(w, h, gray=True, **more)):
            if i % step:
                continue
            x = frame.astype(np.float32)
            self.bright.append(float(x.mean()))
            self.high.append(float((x > 250).mean()))
            self.low.append(float(np.percentile(x, 96)))
            if i//step % 6 == 0:
                self.flat.append(self.empty(x))
            t = times[i] if times is not None else i/self.fps
            if t >= next_sample-1e-6:
                samples.append(i//step)
                next_sample = t+interval
                if kept is not None:
                    self.drift.append(float(np.abs(x-kept).mean()))
                kept = x
            if before is not None:
                d = np.abs(x-before)
                self.change.append(float(d.mean()))
                self.cells.append(self.tiles(d))
            before = x
        if not self.bright:
            raise Problem("film", f"{self.path.name} holds no pictures")
        self.change, self.bright, self.high, self.low = (np.array(a) for a in (self.change, self.bright, self.high, self.low))
        self.cells = np.array([np.zeros((9, 16))]+self.cells, np.float32)
        self.count = len(self.bright)
        self.times = times[::step] if times is not None else np.arange(self.count)/self.rate
        self.samples = np.asarray(samples)
        self.edges = np.append(self.times, max(self.seconds, self.times[-1]))

    def frames(self, w, h, **options):
        import media
        if self.index:
            options["index"] = self.index
        return media.frames(self.path, w, h, **options)

    def boundary(self, t, *, after=False):
        """Index of the first sampled frame at or after t, allowing for rounding."""
        if after:
            return int(np.searchsorted(self.times, t+1e-6, "right"))
        return int(np.searchsorted(self.times, t-1e-6))

    def near(self, t):
        """A second of the film that has a picture."""
        last = self.index[1][-1] if self.index else self.seconds-1/self.fps
        return round(min(max(t, 0), last), 5)

    @staticmethod
    def tiles(x, down=9, across=16):
        h, w = (x.shape[0]//down)*down, (x.shape[1]//across)*across
        return x[:h, :w].reshape(down, h//down, across, w//across).mean((1, 3))

    def alike(self, moments, spots=None):
        """For frames by number: how much of the one before can still be found in each, moved a little or lit
        otherwise. At a spot, or in nine places, the least first. Beside it the same for the steps before and after."""
        h, w = self.shape
        moments = [int(i) for i in moments]
        steps = {i: [min(max(k, 0), self.count-1) for k in range(i-2, i+2)] for i in moments}
        wanted = sorted({k for s in steps.values() for k in s})
        frames = dict(zip(wanted, self.frames(w, h, at=self.times[wanted], gray=True)))
        out = {}
        for i in moments:
            y, x = (h/9, w/16)
            places = [((spots[i][0]+.5)*y, (spots[i][1]+.5)*x)] if spots else [(h*a, w*b) for a in (.2, .5, .8) for b in (.2, .5, .8)]
            four = [frames[k].astype(np.float32) for k in steps[i]]
            out[i] = np.sort([[found_again(a, b, *p) for p in places] for a, b in zip(four, four[1:])], 1)
        return out

    def empty(self, x):
        """The share of the picture with nothing in it."""
        h, w = (x.shape[0]//9)*9, (x.shape[1]//16)*16
        blocks = x[:h, :w].reshape(9, h//9, 16, w//16)
        return float((blocks.std((1, 3)) < 1.1).mean())

    def usual(self, a, span=7):
        """The middle value of what surrounds each frame, without the frame itself."""
        pad = np.pad(a, [(span, span)]+[(0, 0)]*(a.ndim-1), mode="edge")
        around = np.stack([pad[span+k:len(pad)-span+k] for k in range(-span, span+1) if k], 0)
        return np.median(around, 0)


def finding(kind, at, what, fix, wrong=True, **more):
    return dict(id=f"{more['shot']} {kind}" if "shot" in more else kind, at=round(float(at), 3), what=what, fix=fix, wrong=wrong, **more)


def runs(mask):
    """Start and end of every stretch that holds."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def pictures(reel, shots, meant, fade_out):
    """What stands out in the picture, shot by shot."""
    found, times = [], reel.edges
    # A frame that is not like its neighbours on either side.
    usual = reel.usual(reel.change)
    small = reel.usual(reel.cells)
    allowed = np.zeros(reel.count, bool)
    for at in meant:
        a = reel.boundary(at)
        start = max(0, min(a-2, reel.boundary(at-.06)))
        stop = max(a+3, reel.boundary(at+.06, after=True))
        allowed[start:stop] = True
    ending = reel.boundary(shots[-1]["end"]-fade_out)
    for s in shots:
        a, b = reel.boundary(s["start"]), reel.boundary(s["end"])
        lead_in = max(a+2, reel.boundary(s["start"]+s["fade"])+1)
        tail = min(b, ending) if fade_out else b
        if b-a < 4:
            continue
        name, inside = s["name"], np.arange(lead_in, max(lead_in, tail))
        if len(inside):
            d, u = reel.change[inside], usual[inside]
            calm = np.minimum(reel.change[np.maximum(inside-1, 0)], reel.change[np.minimum(inside+1, reel.count-1)])
            whole = (d > 2.6*u+.9) & (d > 2.0*calm+.5) & ~allowed[inside]
            cell, near = reel.cells[inside], small[inside]
            part = ((cell > 5*near+16) & (cell > 4*np.minimum(reel.cells[np.maximum(inside-1, 0)], reel.cells[np.minimum(inside+1, reel.count-1)])+10)) & ~allowed[inside][:, None, None]
            score = np.where(whole, d/(u+.5), 0)+part.reshape(len(inside), -1).max(1)*(cell.reshape(len(inside), -1).max(1)/12)
            hot = [int(k) for k in np.argsort(-score) if score[k] > 0]
            kept = []
            for k in hot:
                if len(kept) < 40 and all(abs(times[inside[k]]-times[inside[j]]) > .15 for j in kept):
                    kept.append(k)
            spots = {k: np.unravel_index(int((cell[k]-near[k]).argmax()), cell[k].shape) for k in kept}
            same = reel.alike(inside[kept], {int(inside[k]): spots[k] for k in kept}) if kept else {}
            # Fast things are found a little further on and a lamp that flickers leaves every edge in place.
            # What cannot be found again came from nowhere.
            kept = [k for k in kept if (m := same[int(inside[k])][:, 0])[1] < .72 and m[1] < min(m[0], m[2])-.12]
            if len(kept) > 6:
                t = times[inside[kept[0]]]
                found.append(finding("jump", t, f"The picture jumps {len(kept)} times in {name}, first at {clock(times[min(inside[kept])])}.",
                                     "Make its motion follow from t alone, without random numbers that change per frame. If it is meant to flicker, leave it.", wrong=False, shot=name, pair=True))
            else:
                for k in kept[:3]:
                    t = times[inside[k]]
                    spot = spots[k]
                    found.append(finding("jump", t, f"Something jumps from one frame to the next {where(spot, 16, 9)} of {name} at {clock(t)}, {t-s['start']:.2f} s into the shot.",
                                         "Let it move or grow over a few frames, or put a cue there if the hit is meant.", shot=name, pair=True))
            # Frames that stand still while the rest moves.
            still = d < .012
            if .04 < still.mean() < .8 and np.median(d[~still]) > .35:
                k = int(np.flatnonzero(still)[0])
                found.append(finding("stutter", times[inside[k]], f"{name} stutters. {still.mean():.0%} of its frames repeat the one before.", "Draw it at the film's own frame rate, or pick a movie with as many frames a second.", shot=name))
            first, last = np.searchsorted(reel.samples, [lead_in, tail])
            for x, y in runs(np.array(reel.drift[first:last-1]) < .3):
                t0, t1 = times[reel.samples[first+x]], times[reel.samples[first+y]]
                if t1-t0 >= min(2., .8*(times[tail]-times[lead_in])):
                    found.append(finding("still", t0, f"Nothing moves in {name} from {clock(t0)} to {clock(t1)}.", "Let the camera drift or something in the scene live.", shot=name))
                    break
        # How bright it is and how much it shows goes by what is not in a fade.
        a, b = (lead_in if s["fade"] else a), tail
        if b-a < 4:
            continue
        dark = runs(reel.low[a:b] < 9)
        for x, y in dark:
            ends = (x == 0 and s is shots[0]) or (y == b-a and s is shots[-1])
            if times[a+y]-times[a+x] > (1.5 if ends else .3):
                found.append(finding("black", times[a+x], f"{name} is black from {clock(times[a+x])} to {clock(times[a+y])}.", "Check that the camera stands outside of things and looks at something lit.", shot=name))
                break
        else:
            middle = slice(a+(b-a)//4, a+3*(b-a)//4+1)
            if np.median(reel.low[middle]) < 46:
                found.append(finding("dark", (times[a]+times[b])/2, f"{name} is very dark. Its brightest parts are at {np.median(reel.low[middle])/255:.0%}.", "Raise look.exposure for this shot, or bring a light closer.", wrong=False, shot=name))
        burnt = float(np.median(reel.high[a:b]))
        if burnt > .22:
            found.append(finding("bright", (times[a]+times[b])/2, f"{burnt:.0%} of {name} is burnt out to white.", "Lower look.exposure for this shot, or the power of its light.", wrong=False, shot=name))
        flat = np.median(reel.flat[a//6:max(a//6+1, b//6)] or [0])
        if flat > .72 and not dark:
            found.append(finding("empty", (times[a]+times[b])/2, f"{flat:.0%} of {name} is empty.", "Put something behind the subject or come closer, unless the space is meant.", wrong=False, shot=name))
    return found


# Sound.

def heavy(blocks, rate):
    """Loudness as people hear it, 0.4 s at a time, in LUFS. Takes the sound in pieces of any length."""
    from scipy.signal import lfilter
    def shelf(f0, gain, q):
        k, v, b = math.tan(math.pi*f0/rate), 10**(gain/20), 10**(gain/20*.4996667741545416)
        a0 = 1+k/q+k*k
        return [(v+b*k/q+k*k)/a0, 2*(k*k-v)/a0, (v-b*k/q+k*k)/a0], [1, 2*(k*k-1)/a0, (1-k/q+k*k)/a0]
    def high(f0, q):
        k = math.tan(math.pi*f0/rate)
        a0 = 1+k/q+k*k
        return [1, -2, 1], [1, 2*(k*k-1)/a0, (1-k/q+k*k)/a0]
    parts = shelf(1681.974450955533, 3.999843853973347, .7071752369554196), high(38.13547087602444, .5003270373238773)
    held = [np.zeros((2, 2)) for _ in parts]
    step, tenths, left = round(.1*rate), [], np.zeros(0)
    for y in blocks:
        for k, part in enumerate(parts):
            y, held[k] = lfilter(*part, y, axis=0, zi=held[k])
        power = np.concatenate((left, (y**2).sum(1)))
        whole = len(power)//step*step
        tenths.append(power[:whole].reshape(-1, step).sum(1))
        left = power[whole:]
    sums = np.concatenate((*tenths, [left.sum()] if len(left) else []))
    sums = np.pad(sums, (0, max(0, 4-len(sums))))
    return -.691+10*np.log10(np.maximum(np.convolve(sums, np.ones(4), "valid")/(4*step), 1e-10))


def overall(blocks):
    loud = blocks[blocks > -70]
    if not len(loud):
        return -70.
    mean = lambda v: 10*np.log10(np.mean(10**(v/10)))
    return float(mean(loud[loud > mean(loud)-10])) if (loud > mean(loud)-10).any() else float(mean(loud))


def hits(env):
    """Moments that stand out to the ear, in seconds."""
    before = np.convolve(np.pad(env, (16, 0)), np.ones(16)/16)[15:15+len(env)]
    rise = env-before
    from scipy.ndimage import maximum_filter1d
    top = maximum_filter1d(rise, 401)
    return [i*.005 for i in np.flatnonzero((rise == maximum_filter1d(rise, 41)) & (rise > .45*top) & (rise > .03) & (rise > .5*before))]


def listen(path, reel, cues, silent):
    """What stands out in the sound, and where it stands to the picture."""
    import media
    about = media.info(path)
    if not about["sound"]:
        note = [] if silent else [finding("no sound", 0, "The film has no sound.", "Add {\"sound\": {\"soundtrack\": \"cinematic\"}} with set, or false if it is meant to be silent.", wrong=False)]
        return note, None
    x, rate = media.sound(path), 48000
    found = []
    loud, peak = overall(heavy((x[i:i+rate*20] for i in range(0, len(x), rate*20)), rate)), float(np.abs(x).max(initial=0))
    small = np.abs(x).max(1) if len(x) else np.zeros(1)
    flat = int((small > .9985).sum())
    info = dict(lufs=round(loud, 1), peak_db=round(20*math.log10(max(peak, 1e-5)), 1))
    if flat > 48:
        at = int(np.argmax(small > .9985))/rate
        found.append(finding("clipping", at, f"The sound hits the ceiling and crackles, first at {clock(at)}.", "Lower music or effects in sound, such as {\"sound\": {\"music\": 0.7}}."))
    elif loud < -27:
        found.append(finding("quiet", 0, f"The sound is quiet at {loud:.0f} LUFS. Films online sit near -14.", "Raise music or effects in sound.", wrong=False))
    env = np.sqrt(np.add.reduceat((x**2).mean(1), np.arange(0, len(x), 240))/240) if len(x) else np.zeros(1)
    for a, b in runs(env < 10**(-62/20)):
        t0, t1 = a*.005, b*.005
        if t1-t0 > 1.5 and t0 > .3 and t1 < reel.seconds-.3:
            found.append(finding("silence", t0, f"It falls silent from {clock(t0)} to {clock(t1)}.", "Let the music or a room tone run on, unless the silence is meant.", wrong=False))
            break
    if abs(len(x)/rate-reel.seconds) > .25:
        found.append(finding("length", min(len(x)/rate, reel.seconds), f"The sound lasts {len(x)/rate:.2f} s and the picture {reel.seconds:.2f} s.", "Give both the same length."))
    # A cue that is meant for a hit in the picture but misses it by a little.
    usual = reel.usual(reel.change)
    for c in cues:
        if c.get("exact") or any(c is not d and abs(c["at"]-d["at"]) < .3 for d in cues):
            continue                                 # worked out from the motion, or too close to another to tell apart
        if c["kind"] not in ("impact", "hit", "explosion", "boom", "reveal", "door", "click", "crash", "glass", "thud"):
            continue
        near = slice(max(1, reel.boundary(c["at"]-.3)), reel.boundary(c["at"]+.3, after=True))
        rise = reel.change[near]-1.5*usual[near]
        if len(rise) and rise.max() > 3 and rise.max() > 3*np.median(np.abs(rise))+2:
            off = float(reel.times[near.start+int(rise.argmax())])-c["at"]
            if abs(off) > .07:
                found.append(finding("timing", c["at"], f"The {c['kind']} at {clock(c['at'])} sounds {abs(off):.2f} s {'before' if off > 0 else 'after'} the picture hits.", f"Move the cue by {off:+.2f} s.", moved=round(off, 3)))
    info["wave"], info["hits"] = env, hits(env)
    return found, info


# The sheet.

def strips(count):
    """How many moments of each shot fit on one sheet that can still be read."""
    return 6 if count <= 5 else 5 if count <= 8 else 4 if count <= 14 else 3 if count <= 24 else 2


def grid(reel, shots):
    """The moments of each shot that go on the sheet, their size and how many shots stand side by side."""
    n = strips(len(shots))
    rows_of = 1 if n > 3 else 2                        # shots side by side when there are many
    cell_w = WIDE//(n*rows_of)
    cell_h = round(cell_w*reel.size[1]/reel.size[0])
    if cell_h > 300:
        cell_h, cell_w = 300, round(300*reel.size[0]/reel.size[1])
    return n, rows_of, cell_w, cell_h, [[s["start"]+(s["end"]-s["start"])*(k+.5)/n for k in range(n)] for s in shots]


def sheet(path, reel, shots, found, info, cues, title=""):
    n, rows_of, cell_w, cell_h, at = grid(reel, shots)
    pairs = [f for f in found if f.get("pair")][:3]
    frame = 1/reel.fps
    around = []
    for p in pairs:
        if reel.index:
            # Findings are rounded to milliseconds. Recover the nearest source frame.
            source = reel.index[1]
            t = source[np.argmin(abs(source-p["at"]))]
            around.append(neighbours(source, t, range(-2, 2)))
        else:
            around.append([p["at"]+d*frame for d in (-1.5, -.5, .5, 1.5)])
    images = {t: image for t, image in reel.kept.items() if image is not None}
    wanted = sorted({reel.near(t) for row in at+around for t in row}-images.keys())
    images.update(zip(wanted, reel.frames(cell_w, cell_h, at=wanted)))
    get = lambda t: Image.fromarray(images[reel.near(t)])
    label, gap, head, graph = 22, 6, 34, 150
    lines = -(-len(shots)//rows_of)
    tall = head+lines*(cell_h+label+gap)+graph+(len(pairs)*(cell_h+label+gap)+label if pairs else 0)
    out = Image.new("RGB", (WIDE, tall), (16, 18, 22))
    draw = ImageDraw.Draw(out)
    title = title or reel.path.stem
    draw.text((8, 7), title, fill=INK, font=font(18, title))
    words = f"{clock(reel.seconds)}   {reel.size[0]}x{reel.size[1]}   {reel.fps:g} fps"+(f"   {info['lufs']:g} LUFS" if info else "   no sound")
    draw.text((WIDE-8, 9), words, fill=DIM, font=font(15), anchor="ra")
    marked = {f.get("shot") for f in found if f["wrong"]}
    for i, s in enumerate(shots):
        x0, y0 = (i % rows_of)*(WIDE//rows_of), head+(i//rows_of)*(cell_h+label+gap)
        face = font(15, s["name"])
        draw.text((x0+8, y0+2), s["name"], fill=HOT if s["name"] in marked else INK, font=face)
        draw.text((x0+8+draw.textlength(s["name"], font=face)+10, y0+3), f"{clock(s['start'])} to {clock(s['end'])}", fill=DIM, font=font(13))
        for k in range(n):
            out.paste(get(at[i][k]), (x0+k*cell_w, y0+label))
    y = head+lines*(cell_h+label+gap)
    timeline(draw, (8, y, WIDE-8, y+graph-8), reel, shots, found, info, cues)
    y += graph
    if pairs:
        draw.text((8, y), "Look here. Four frames in a row around each jump.", fill=HOT, font=font(15))
        y += label
        for p, row in zip(pairs, around):
            draw.text((8, y+2), f"{p['shot']}  {clock(p['at'])}", fill=INK, font=font(14, p["shot"]))
            for k, t in enumerate(row):
                x = k*(cell_w+4)
                if x+cell_w <= WIDE:
                    out.paste(get(t), (x, y+label))
            y += cell_h+label+gap
    out.save(path, quality=88)


def timeline(draw, box, reel, shots, found, info, cues):
    """Sound above, motion below, cuts as lines and findings in red."""
    x0, y0, x1, y1 = box
    wide, middle = x1-x0, y0+62
    place = lambda t: x0+wide*min(1, max(0, t/reel.seconds))
    for s in shots:
        draw.line([(place(s["start"]), y0), (place(s["start"]), y1)], fill=LINE, width=2)
    if info:
        env = info["wave"]
        cols = np.array([env[a:b].max(initial=0) for a, b in zip(*(lambda e: (e[:-1], np.maximum(e[1:], e[:-1]+1)))(np.linspace(0, len(env), wide+1).astype(int)))])
        high = (np.clip((20*np.log10(np.maximum(cols, 1e-4))+54)/54, 0, 1)*27).astype(int)
        for x in range(wide):
            draw.line([(x0+x, y0+34-high[x]), (x0+x, y0+34+high[x])], fill=(92, 158, 232))
    # Hold each sample until the next one, retaining peaks within a pixel.
    edges = np.linspace(0, reel.seconds, wide+1)
    starts = np.maximum(0, np.searchsorted(reel.times, edges[:-1], "right")-1)
    stops = np.searchsorted(reel.times, edges[1:])
    cols = np.array([reel.change[a:b].max(initial=0) for a, b in zip(starts, stops)])
    top = max(4., float(np.percentile(reel.change, 99)))
    high = np.clip(np.sqrt(cols/top), 0, 1)*(y1-22-middle-6)
    draw.line([(x0+x, y1-22-high[x]) for x in range(wide)], fill=(240, 190, 96), width=1)
    for c in cues:
        x = place(c["at"])
        draw.polygon([(x-4, middle-1), (x+4, middle-1), (x, middle+6)], fill=(120, 220, 170))
    for f in found:
        if f["wrong"]:
            x = place(f["at"])
            draw.line([(x, y0), (x, y1-20)], fill=HOT, width=2)
    step = next(s for s in (.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if reel.seconds/s <= 16)
    for k in range(int(reel.seconds/step)+1):
        draw.text((place(k*step), y1-16), clock(k*step) if reel.seconds >= 60 else f"{k*step:g}", fill=DIM, font=font(12), anchor="ma" if 0 < k else "la")
    draw.text((x0, y0-6), "sound", fill=DIM, font=font(11))
    draw.text((x0, middle+2), "motion", fill=DIM, font=font(11))


def cuts(reel):
    """Where a movie that came without a list of shots cuts from one to the next. Two views of one room share walls and
    floor, so a quarter of the places lost is enough, if most of the others changed too. Around a thing that jumps they stay."""
    usual = reel.usual(reel.change, 9)
    hits = [i for i in np.flatnonzero((reel.change > 4*usual+3))]
    kept = []
    for i in hits:
        if not kept or reel.times[i]-reel.times[kept[-1]] > .3:
            kept.append(int(i))
    same = reel.alike(kept[:199]) if kept else {}
    return [i for i in kept[:199] if same[i][1][2] < .62 and same[i][1][4] < min(same[i][0][4], same[i][2][4])-.12]


def film(path, look, *, shots=None, cues=(), silent=False, fade_out=0, title="", known=()):
    """Watch a movie from start to end. Gives the sheet and what stands out, the worst first. `known` was found before."""
    path = Path(path)
    reel = Reel(path, shots)
    if not shots:
        edges = [0, *cuts(reel), reel.count]
        shots = [dict(name=f"shot {i+1}" if len(edges) > 2 else path.stem, start=reel.edges[a], end=reel.edges[b], fade=0) for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    heard, info = listen(path, reel, cues, silent)
    meant = [c["at"] for c in cues if c["kind"] not in ("footstep", "rise")]+(info["hits"] if info else [])
    found = pictures(reel, shots, meant, fade_out)
    found = sorted([*map(dict, known), *found, *heard], key=lambda f: (not f["wrong"], f["at"]))
    kinds = {}
    for f in sorted(found, key=lambda f: f["at"]):               # the second of a kind gets a number, so that `fine` can name each
        kinds[f["id"]] = nth = kinds.get(f["id"], 0)+1
        f["id"] += f" {nth}"*(nth > 1)
    sheet(look, reel, shots, found, info, cues, title)
    out = dict(look=str(look), found=[{k: v for k, v in f.items() if k != "pair"} for f in found])
    if info:
        out["sound"] = {k: info[k] for k in ("lufs", "peak_db")}
    return out


def close(path, look, *, shot=None, at=None):
    """A closer look at one shot, or at the frames around one moment."""
    import media
    index = media.frame_index(path) if hasattr(media, "frame_index") else None
    about = index[0] if index else media.info(path)
    if not about["width"]:
        raise Problem("film", f"{Path(path).name} holds no pictures")
    frame = 1/about["fps"]
    if shot:
        times = [shot["start"]+shot["seconds"]*(k+.5)/9 for k in range(9)]
    elif index:
        times = neighbours(index[1], at, range(-4, 5))
    else:
        times = [at+k*frame for k in range(-4, 5)]
    last = index[1][-1] if index else about["seconds"]-frame/2
    times = [min(max(t, 0), last) for t in times]
    w = 640 if about["width"] >= about["height"] else 360
    h = round(w*about["height"]/about["width"])
    out = Image.new("RGB", (3*w, 3*h), (16, 18, 22))
    draw = ImageDraw.Draw(out)
    order = sorted(range(9), key=lambda k: times[k])
    options = dict(index=index) if index else {}
    for k, image in zip(order, media.frames(path, w, h, at=[times[k] for k in order], **options)):
        x, y = k % 3*w, k//3*h
        out.paste(Image.fromarray(image), (x, y))
        words = f"{times[k]:.3f} s"
        draw.rectangle([x, y, x+draw.textlength(words, font=font(16))+12, y+24], fill=(16, 18, 22))
        draw.text((x+6, y+3), words, fill=INK, font=font(16))
    out.save(look, quality=90)
