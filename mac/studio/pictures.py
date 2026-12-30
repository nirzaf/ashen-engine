"""A picture on a flat panel: a print, a poster, a logo or a screen."""
from collections import OrderedDict
from pathlib import Path
from weakref import ref

import numpy as np
from PIL import Image, ImageOps
import scipy

from .model import Solid
from .once import ByteCache
from .paint import MOST, ROOM, Paint, bleed, straight

DARK = 0xff000000                                    # the back and the edge of a panel, as packed RGBA
pictures = ByteCache(ROOM)


class Held:
    """A picture that is on the GPU, and the panels that show it."""

    def __init__(self, rgba):
        clear, veil = rgba[..., 3], 0
        if clear.min() < 250:
            # A cut-out has edges a dot or two wide. Smoke, glass and soft shadows fade over many.
            near = scipy.ndimage.maximum_filter(clear, 5).astype(int)-scipy.ndimage.minimum_filter(clear, 5)
            soft = (clear > 13) & (clear < 242) & (near < 200)
            veil = 2 if soft.sum() > .01*(clear > 13).sum() else 1
            rgba = bleed(rgba)
        # A picture repeats on the GPU. Lead its border on, or its far side shows in the edge.
        self.rim = max(8, max(rgba.shape)//64)
        self.shape = rgba.shape[:2]
        wide = np.pad(rgba, ((self.rim,)*2, (self.rim,)*2, (0, 0)), "edge")
        wide.flags.writeable = False
        self.wide, self.veil, self.finishes = wide, veil, OrderedDict()

    def finished(self, roughness, metallic):
        """The same pixels with another surface. A few stay, as two prints of one picture can hang in a room."""
        key = roughness, metallic
        if key in self.finishes:
            self.finishes.move_to_end(key)
            return self.finishes[key]
        while len(self.finishes) > 3: self.finishes.popitem(last=False)
        paint = Paint([self.wide, None, None, None], [1, 1, 1, 1, roughness, metallic, 0, 1, 0, 0, 0, self.veil, 0, 0, 0, 0])
        self.finishes[key] = paint, {}
        return self.finishes[key]

    def panel(self, source, width, height, corner, depth, roughness, metallic):
        height = height or width*self.shape[0]/self.shape[1]
        for name, value in (("width", width), ("height", height)):
            if not 1e-4 <= value <= 10000:
                raise ValueError(f"Choose a {name} from 0.0001 to 10,000 metres")
        if not 0 <= corner <= min(width, height)/2*(1+1e-6) or not 0 <= depth <= 100:
            raise ValueError("A corner is a radius in metres, up to half of the shorter side. Depth is metres too")
        key = width, height, corner, depth
        paint, panels = self.finished(roughness, metallic)
        if key not in panels:
            if len(panels) > 7:
                panels.clear()
            panels[key] = self.cut(*key, paint)
            pictures.put(source, self)
        return panels[key]

    def cut(self, width, height, corner, depth, paint):
        a = np.linspace(0, np.pi/2, 33) if corner else np.zeros(1)
        x, z = width/2-corner, height/2-corner
        rim = np.concatenate([np.column_stack((sx*x+corner*np.cos(a+turn), sz*z+corner*np.sin(a+turn)))
                              for sx, sz, turn in ((1, 1, 0), (-1, 1, np.pi/2), (-1, -1, np.pi), (1, -1, 3*np.pi/2))])
        rows, cols = self.shape
        shown = np.column_stack(((.5+rim[:, 0]/width)*cols, (.5-rim[:, 1]/height)*rows))
        shown = (shown+self.rim)/(np.array([cols, rows])+2*self.rim)
        n, y = len(rim), depth/2
        flat = lambda y, face: (np.column_stack((rim[:, 0], np.full(n, y), rim[:, 1]+height/2)), np.tile([0., face, 0.], (n, 1)))
        fan = np.column_stack((np.zeros(n-2, int), np.arange(1, n-1), np.arange(2, n)))
        if self.veil or not depth:              # one sheet, seen from both sides
            (p, q), ink, corners = flat(-y, -1), np.full(n, 0xffffffff, "u4"), fan
            shown = [shown]
        else:
            side = np.roll(rim, -1, 0)-rim
            out = np.column_stack((side[:, 1], -side[:, 0]))/np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
            ends = np.stack((rim, np.roll(rim, -1, 0)), 1).reshape(-1, 2)
            if corner:                                 # round where the rim is, flat between
                own = (ends-np.sign(ends)*[x, z])/corner
            else:
                own = np.repeat(out, 2, 0)
            p, q = zip(flat(-y, -1), flat(y, 1), *((np.column_stack((ends[:, 0], np.full(2*n, v), ends[:, 1]+height/2)), np.column_stack((own[:, 0], np.zeros(2*n), own[:, 1]))) for v in (-y, y)))
            p, q = np.concatenate(p), np.concatenate(q)
            i = 2*n+2*np.arange(n)[:, None]
            corners = np.concatenate((fan, fan[:, ::-1]+n, i+[0, 2*n, 2*n+1], i+[0, 2*n+1, 1]))
            ink = np.r_[np.full(n, 0xffffffff, "u4"), np.full(5*n, DARK, "u4")]
            shown = [shown, shown, *[np.stack((shown, np.roll(shown, -1, 0)), 1).reshape(-1, 2)]*2]
        arrays = [np.ascontiguousarray(p, "f4"), np.ascontiguousarray(q, "f4"),
                  np.column_stack((np.concatenate(shown).astype("f4"), ink.view("f4"))), np.ascontiguousarray(corners.ravel(), "u4")]
        for v in arrays:
            v.flags.writeable = False
        sheet = Solid(*arrays, paint)
        sheet.read = True                              # its side toward -y is there to be seen
        return sheet


def opened(file):
    """The picture in a file, the right way up and with 8 bits to a colour."""
    with Image.open(file) as im:
        return narrow(ImageOps.exif_transpose(im))


def narrow(im):
    """Pillow cuts 16 bits of grey off at 255, which is white. Here they keep their shades."""
    return Image.fromarray((np.asarray(im).astype("f4")/257+.5).clip(0, 255).astype("u1")) if im.mode.startswith("I") else im


def kept(homes, name, im):
    """The name under which some homes hold a picture that was brought in. Another picture that took the name keeps it, and this one gets the next."""
    base, n = name, 1
    while here := next((h/name for h in homes if any((h/name/f).is_file() for f in ("reading.json", "picture.png"))), None):
        if (here/"picture.png").is_file():
            with Image.open(here/"picture.png") as old:
                if old.size == im.size and old.convert(im.mode).tobytes() == im.tobytes():
                    break
        n += 1
        name = f"{base[:36]}-{n}"
    return name


def dots(source):
    """A file, a Pillow image or an array as rows of 8-bit RGBA."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] not in (3, 4) or not source.size:
            raise ValueError("A picture from an array needs rows of uint8 RGB or RGBA")
        a = source if source.shape[2] == 4 else np.dstack((source, np.full(source.shape[:2], 255, "u1")))
        if max(a.shape) <= MOST:
            return a
        source = Image.fromarray(a)
    im = narrow(source).convert("RGBA")
    if max(im.size) > MOST:
        im.thumbnail((MOST, MOST), Image.LANCZOS)
    return np.asarray(im)


def asset(source, kind):
    """Register the file even when its pixels are already here."""
    from .once import hangs
    from .reel import looked
    path = Path(source).expanduser()
    if not path.is_file():
        raise ValueError(f"No {kind} at {source}")
    return path, (str(path.resolve()), hangs(looked, str(path.absolute())))


def held(source):
    """Keep one set of pixels for every material. A mutable source may have been drawn on since."""
    if isinstance(source, (str, Path)):
        path, key = asset(source, "picture")
        if old := pictures.get(key): return key, old
        try: rgba = dots(opened(path))
        except MemoryError: raise
        except Exception:
            raise ValueError(f"{path.name} is not a picture Ashen can read. Use PNG or JPEG") from None
        return key, Held(rgba)
    if not isinstance(source, (np.ndarray, Image.Image)):
        raise ValueError("A picture is the path of a PNG or JPEG, a Pillow image or a uint8 array")
    key = id(source)
    fixed = isinstance(source, np.ndarray) and not source.flags.writeable
    old = pictures.get(key)
    if old and old.source() is source:
        if fixed and old.before is None or old.before is not None and np.array_equal(old.before, source):
            return key, old
    made = Held(dots(source))
    made.source = ref(source, lambda _: pictures.forget(key))
    made.before = None if fixed else np.asarray(source).copy()
    return key, made


class Reel:
    """A movie as pictures by the second. It reads ahead in order and keeps the last few."""

    def __init__(self, path):
        import media
        self.kept, self.want = OrderedDict(), 0
        # FFmpeg already indexes each timestamp. Reuse that index for both
        # the cache and the decoder when a movie changes frame rate.
        options = {}
        if hasattr(media, "frame_index"):
            options["index"] = media.frame_index(path)
            self.about, self.times = options["index"]
        else:
            self.about, self.times = media.info(path), None
        w, h = self.about["width"], self.about["height"]
        small = min(1, 1920/max(w, h))
        self.frames = media.frames(path, round(w*small), round(h*small), at=self.asked(), **options)

    def asked(self):
        while True:
            yield self.want

    def at(self, t):
        t %= self.about["seconds"]
        if self.times is None:
            k = int(t*self.about["fps"]+1e-6)
        else:
            k = max(0, int(np.searchsorted(self.times, t+1e-4, "right"))-1)
        if k not in self.kept:
            self.want = (k+.5)/self.about["fps"] if self.times is None else self.times[k]
            image = next(self.frames)
            image.flags.writeable = False
            self.kept[k] = image
            while len(self.kept) > 6:
                self.kept.popitem(last=False)
        return self.kept[k]


_reels, MOVIES = OrderedDict(), (".mp4", ".mov", ".m4v")


def movie(source):
    return isinstance(source, (str, Path)) and Path(source).suffix.lower() in MOVIES


def playing(source, t):
    """The picture a movie shows at a second. Any other picture stays what it is."""
    if not movie(source):
        return source
    path, key = asset(source, "movie")
    if key not in _reels:
        for old in [k for k in _reels if k[0] == key[0]]+list(_reels)[:-15]:        # the same movie before it changed, and the longest unused
            if old in _reels: _reels.pop(old).frames.close()
        _reels[key] = Reel(path)
    _reels.move_to_end(key)
    return _reels[key].at(max(0, t))


def panel(source, width=1, height=None, corner=0, depth=.004, roughness=.55, metallic=0):
    """The mesh of a picture: upright, facing -y, the middle of its lower edge at the origin."""
    key, picture = held(source)
    return picture.panel(key, float(width), height and float(height), float(corner), float(depth), float(roughness), float(metallic))


def shine(glow):
    """Colour and emission that turn a print into a screen. A screen is dark until it shines."""
    if not 0 <= glow <= 100:
        raise ValueError("Choose a glow from 0 to 100. 1 shows a picture about as bright as it is")
    grey = round(255-175*min(glow, 1))
    return dict(color=f"#{grey:02x}{grey:02x}{grey:02x}", emission=float(1.25*glow/straight(grey/255)))
