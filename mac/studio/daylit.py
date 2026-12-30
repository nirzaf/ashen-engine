"""A figure from pictures in the light of a scene.

A picture is the colour of a thing times the light it was taken in. That light falls the same way on everything in it, so
two places side by side, of one colour and facing two ways, tell it. Taken out, the colour stays, and the light of the
scene lies on it as on everything else there."""
import numpy as np
from scipy.spatial import cKDTree

from .bones import smooth
from .crew import hands


def _ways(n):
    x, y, z = n.T; return np.stack((x, y, z, x*y, y*z, x*z, x*x-y*y, 3*z*z-1), 1)


def cast(p, n, colour, many=20000):
    """How light the pictures are on a face that looks each way, as eight numbers for `_ways`: the light they were taken in."""
    some = np.sort(np.random.default_rng(0).permutation(len(p))[:many]); p, n, c = p[some], n[some], np.maximum(colour[some], 0); total = c.sum(1)
    near = cKDTree(p).query(p, [8, 20, 40], workers=hands())[1]; a, b = np.repeat(np.arange(len(p)), 3), near.ravel(); a, b = (q[b < len(p)] for q in (a, b)); hue = c/np.maximum(total, 1e-4)[:, None]
    ok = (np.linalg.norm(p[a]-p[b], axis=1) < .05*np.ptp(p[:, 2])) & (np.abs(hue[a]-hue[b]).sum(1) < .12) & ((n[a]*n[b]).sum(1) < .9); a, b = a[ok], b[ok]
    if len(a) < 500: return np.zeros(8)
    A = _ways(n[a])-_ways(n[b]); y = np.log(np.maximum(total[a], .01)/np.maximum(total[b], .01)); w = np.ones(len(y))
    for _ in range(12): x = np.linalg.solve((A*w[:, None]).T @ A+.01*len(y)*np.eye(8), (A*w[:, None]).T @ y); off = np.abs(y-A @ x); w = 1/np.maximum(off/max(np.median(off), 1e-6), .3)      # a line drawn on a cloth is no light, and counts little
    return x


def flesh(colour, face):
    """How much each place is skin: it has the hue of the face, and in the face itself also what is painted on it. A face of no human colour has none."""
    hue = lambda c: c/np.maximum(c.sum(1, keepdims=True), 1e-4)
    if not face.any() or not np.all(np.diff(one := np.median(hue(colour[face]), 0)) < 0): return np.zeros(len(colour))
    off = np.linalg.norm(hue(colour)-one, axis=1)
    return np.where(face, smooth(.28, .12, off), np.exp(-(off/.07)**2))*np.clip(colour.sum(1)/max(.3*np.median(colour[face].sum(1)), 1e-4)-.5, 0, 1)


def told(p, n, colour, face, hair):
    """What the chip needs of every vertex in one number, coreTold in Core.metal: how much it is skin, or that it is hair, and how light the pictures have it for the way it faces."""
    return (2*np.where(hair, 32, np.round(31*flesh(colour, face)))+.5+np.clip(_ways(n) @ cast(p, n, colour), -.5, .5)).astype("f4")
