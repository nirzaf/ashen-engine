"""What a model file holds, told the same way whatever its format.

fbx.py, gltf.py and plain.py each read their own kind of file and hand over a
`Found`. model.py cuts it into parts, bends them and plays its clips.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import wraps
import os
from urllib.parse import unquote

import numpy as np

# A scan can have tens of millions of corners, so the long lists are 32-bit and go through in batches.
BATCH = 1 << 20


class Broken(ValueError):
    pass


def careful(work):
    """Files come from strangers. Whatever a crooked one trips over is told in plain words."""
    @wraps(work)
    def inner(*args, **more):
        try:
            return work(*args, **more)
        except Broken:
            raise
        except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError, RecursionError, OSError):
            raise Broken("The file is damaged or not complete") from None
        except MemoryError:
            raise Broken("The file asks for more memory than this Mac has") from None
    return inner


def batches(n, size=BATCH):
    return [slice(i, min(i+size, n)) for i in range(0, n, size)]


def together(work, jobs):
    """Run jobs side by side. numpy lets go of the interpreter while it sorts and adds."""
    if len(jobs) < 2:
        return [work(j) for j in jobs]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, jobs))


def spans(values):
    return np.concatenate(([0], np.cumsum(values))).astype(int)


def beside(here, name):
    """A file that a model names, only ever from the model's own folder."""
    where = (here/unquote(name).replace("\\", "/")).resolve()
    if not where.is_relative_to(here.resolve()):
        raise Broken(f"The file asks for {name[:80]}, which is outside its own folder. Put everything it needs beside it")
    beside.asked.add(where)
    return where


beside.asked = set()                                # so an import knows what else to look at when it runs again


def turn(angles, order):
    """Rotation matrices of N rows of XYZ degrees. Order "XYZ" turns about X first."""
    a = np.radians(np.asarray(angles, float))
    c, s = np.cos(a), np.sin(a)
    out = None
    R = np.zeros((3, len(a), 3, 3))
    for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
        R[k, :, k, k] = 1
        R[k, :, i, i] = R[k, :, j, j] = c[:, k]
        R[k, :, i, j], R[k, :, j, i] = -s[:, k], s[:, k]
    for axis in order:
        m = R["XYZ".index(axis)]
        out = m if out is None else m @ out
    return out


@dataclass
class Form:
    """One surface. Its corners carry a normal, places on pictures and a colour, and stand at points.
    Without `points` every point is one corner. Its faces are `sizes` corners each, or triangles of corners in `tri`."""
    P: np.ndarray
    points: np.ndarray = None
    sizes: np.ndarray = None
    tri: np.ndarray = None
    normals: np.ndarray = None
    groups: np.ndarray = None                       # which faces are smooth together, for a file without normals
    soft: float = None                              # or up to how many degrees faces are smooth together
    sheets: dict = field(default_factory=dict)      # rows of right and up
    colors: np.ndarray = None
    slots: np.ndarray = None                        # which of its materials each corner wears
    skin: tuple = None                              # from `held`, the nodes that are its bones, and their matrices
    looks: list = field(default_factory=list)       # face shapes: a number of `shapes` and its steps


@dataclass
class Drawn:
    """A surface and the nodes that show it."""
    name: str
    nodes: list
    form: object                                    # a function, so only one surface at a time is unpacked
    wears: object                                   # a function from a node to the keys of its materials
    names: list = None                              # what the part in each slot is called, if the file says
    split: bool = False                             # one of several surfaces of a node, each with its own material


@dataclass
class Found:
    version: int
    form: str
    maker: str
    axes: np.ndarray                                # to metres with Z up and the front at -Y
    nodes: list
    tree: dict
    own: np.ndarray                                 # what moves the shape of a node but not what hangs from it
    base: np.ndarray                                # place, turn and size of every node, amounts of the shapes, what shows, and fourth numbers of turns
    drawn: list
    materials: dict                                 # keys and names
    look: object                                    # a function from a key and the pictures nearby to what paint.py needs
    shapes: list = field(default_factory=list)
    clips: list = field(default_factory=list)
    dim: set = field(default_factory=set)           # nodes that are not meant to be seen
    levels: dict = field(default_factory=dict)      # nodes whose children are spare levels of detail
    skipped: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    cameras: list = field(default_factory=list)
    lights: list = field(default_factory=list)
    unit: str = ""                                  # what a file without a unit was taken to be in
    closed: bool = True                             # pictures come from its own folder only
    instances: dict = field(default_factory=dict)   # node to local translations, quaternions and scales


def upright(above, order=0):
    """The tree of nodes that have a place, a turn and a size and nothing else."""
    n = len(above)
    none = np.zeros((n, 3))
    return dict(above=np.array(above, int), order=np.full(n, order), how=np.ones(n, int), T=none, R=none, S=none+1,
                pre=none, post=none, Roff=none, Rp=none, Soff=none, Sp=none)


def alone(name, form, wears=(), names=None, **more):
    """A file that is one thing in one place."""
    tree = upright([-1])
    return dict(nodes=[name], tree=tree, own=np.eye(4)[None], base=np.array([0., 0, 0, 0, 0, 0, 1, 1, 1, 1]), drawn=[Drawn(name, [0], form, lambda _: wears, names)], **more)


def held(p, w, b, points, bones):
    """Which bones hold every point, as rows of bones and shares, from lists of points, weights and bones."""
    if bones > 65000:
        raise Broken("A skin in this file has more than 65,000 bones")
    order = np.lexsort((-w, p))
    p, w, b = p[order], w[order], b[order]
    rank = np.arange(len(p))-np.searchsorted(p, p)
    whole = np.bincount(p, w, points)
    four = np.bincount(p[rank < 4], w[rank < 4], points)
    ways = 8 if (whole-four > .01*np.maximum(whole, 1e-9)).any() else 4
    table = np.zeros((points, 2*ways))
    keep = rank < ways
    table[p[keep], rank[keep]] = b[keep]
    table[p[keep], ways+rank[keep]] = w[keep]
    total = table[:, ways:].sum(1)
    loose = total < 1e-6                              # no bone holds it, so it follows the node of the shape
    table[loose, 0], table[loose, ways] = bones, 1
    table[:, ways:] /= table[:, ways:].sum(1, keepdims=True)
    share = np.floor(table[:, ways:]*65535+.5)
    share[:, 0] += 65535-share.sum(1)
    table[:, ways:] = share
    return table.astype("<u2")


def clip(name, whole, stem, taken, begin, end, layers, rows):
    """One animation with all its curves in one table. A row is a channel, a layer, and the keys of its curve."""
    # "Armature|Walk" reads better as "Walk", unless another take has that name.
    tail = name.split("|")[-1]
    if [n.split("|")[-1] for n in whole].count(tail) == 1:
        name = tail
    name = name.strip() or "clip"
    if name.lower() in ("mixamo.com", "take 001", "") and len(whole) == 1:
        name = stem
    moving = [k[0] for _, _, k in rows if len(k[0]) > 1]
    if end <= begin:
        begin, end = (min(t[0] for t in moving), max(t[-1] for t in moving)) if moving else (0., 0.)
    keys = [np.concatenate([r[2][j] for r in rows]) for j in range(6)]
    plain, k = name, 1
    while any(name == c["name"] for c in taken):
        name, k = f"{plain} {k+1}", k+1
    return dict(name=name, begin=begin, end=end, layers=layers, channel=np.array([r[0] for r in rows]), layer=np.array([r[1] for r in rows]),
                start=spans([len(r[2][0]) for r in rows]), t=keys[0], v=keys[1], mode=keys[2], slopes=np.stack(keys[3:5], 1), heavy=keys[5].reshape(-1, 2))
