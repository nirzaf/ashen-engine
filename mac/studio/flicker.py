"""How steady the light of a film is. Each patch of the picture is followed along its way and what its light does there is
written down. Light that changes and comes straight back, again and again, flickers, whatever it is: a lamp, a wall, a shadow."""
from functools import partial

import numpy as np

from .threads import batches, together

SMALL, LARGE = 4, 8               # half a patch in the small picture and in the one twice its size, which hold the same patches
LONG, EVERY, OFTEN = 24, 6, 10    # a stretch of frames, the frames to the next one and how many of its changes must not last
FOUND, FAST, LOW = .3, 2.5, 3.    # what may be left of a patch found again, small pixels a frame the eye still follows, levels of 255
FEW, MUCH = 10, 35                # what a place adds up to before it is worth the larger picture, and before a person sees it


def patches(a, half):
    """The mean of each patch. They lie half over each other and fade out to their edges."""
    rise = ((np.arange(half)+.5)/half**2).astype(np.float32)
    for _ in range(2):
        b = a[..., :a.shape[-1]//half*half].reshape(*a.shape[:-1], -1, half)
        a = ((b@rise)[..., :-1]+(b@rise[::-1])[..., 1:]).swapaxes(-1, -2)
    return a


def between(size, count):
    """How much each of `count` patches counts at each pixel, or at each patch of a finer picture."""
    x = np.clip((np.arange(size)+.5)*(count+1)/size-1, 0, count-1)
    return np.maximum(0, 1-np.abs(x[:, None]-np.arange(count))).astype(np.float32)


def halved(a):
    a = a[:, :a.shape[1]//2*2, :a.shape[2]//2*2]
    return (a[:, ::2, ::2]+a[:, 1::2, ::2]+a[:, ::2, 1::2]+a[:, 1::2, 1::2])/4


def moved(p, u, v):
    """Pictures with every pixel taken from where it was."""
    n, h, w = p.shape
    x, y = np.clip(np.arange(w, dtype=np.float32)-u, 0, w-1.001), np.clip(np.arange(h, dtype=np.float32)[:, None]-v, 0, h-1.001)
    i, j = y.astype(np.int32), x.astype(np.int32)
    x -= j
    y -= i
    i = i*w+j+np.arange(n, dtype=np.int32)[:, None, None]*(h*w)
    p = p.ravel()
    over, under = p.take(i), p[w:].take(i)
    over += x*(p[1:].take(i)-over)
    under += x*(p[w+1:].take(i)-under)
    return over+y*(under-over)


def step(p, q, u, v, half, light=False):
    """Better motion of each patch from picture p to q. With `light` also how much brighter it got beyond its motion, and the
    share of it that neither motion nor light explains."""
    n, h, w = q.shape
    down, across = between(h, u.shape[1]), between(w, u.shape[2]).T
    m = moved(p, down@(u@across), down@(v@across))
    a, d = (m+q)/2, q-m
    gx, gy = np.zeros_like(a), np.zeros_like(a)
    gx[..., 1:-1], gy[:, 1:-1] = (a[..., 2:]-a[..., :-2])/2, (a[:, 2:]-a[:, :-2])/2
    mx, my, md = (patches(c, half) for c in (gx, gy, d))
    xx, yy, xy = patches(gx*gx, half)-mx*mx+2, patches(gy*gy, half)-my*my+2, patches(gx*gy, half)-mx*my
    xd, yd, sure = patches(gx*d, half)-mx*md, patches(gy*d, half)-my*md, xx*yy-xy*xy
    s, t = np.clip((xd*yy-yd*xy)/sure, -2, 2), np.clip((yd*xx-xd*xy)/sure, -2, 2)
    if not light:
        return u-s, v-t
    d -= gx*(down@(s@across))+gy*(down@(t@across))
    brighter = patches(d, half)
    rest = np.maximum(patches(d*d, half)-brighter**2, 0)
    return u-s, v-t, brighter, rest/(patches(q*q, half)-patches(q, half)**2+4)      # two units of noise, so that flat places count as the same


def follow(large, some):
    """The motion of each patch from some frames to the next, its light and what is left of it, in the small picture."""
    a = halved(large[some.start:some.stop+1].astype(np.float32))
    b = halved(a)
    n, h, w = b.shape
    u = v = np.zeros((n-1, h//SMALL-1, w//SMALL-1), np.float32)
    for _ in range(2):
        u, v = step(b[:-1], b[1:], u, v, SMALL)
    h, w = a.shape[1]//SMALL-1, a.shape[2]//SMALL-1
    down, across = between(h, u.shape[1]), between(w, u.shape[2]).T
    u, v = (2*(down@(x@across)) for x in (u, v))
    return np.stack(step(a[:-1], a[1:], u, v, SMALL, True), -1)


def closer(large, way, some):
    """The same for some of the frames in the picture twice as large."""
    p, q = large[some].astype(np.float32), large[some+1].astype(np.float32)
    u, v, light, rest = step(p, q, 2*way[some, ..., 0], 2*way[some, ..., 1], LARGE, True)
    return np.stack((u/2, v/2, light, rest), -1)


def there_and_back(light):
    """How much of each change the next one or two take back, or how much of the last one or two it takes back itself."""
    back = np.zeros_like(light)
    for a, out in ((light, back), (light[..., ::-1], back[..., ::-1])):
        now, then = a[..., :-1], a[..., 1:].copy()
        for more in (0, a[..., 2:]):
            then[..., :-1] += more
            np.maximum(out[..., :-1], np.where(now*then < 0, np.minimum(np.abs(now), np.abs(then)), 0), out=out[..., :-1])
    return back


def restless(way):
    """How far the light of each patch goes there and back again and again, in stretches that begin every few frames."""
    return np.concatenate(together(partial(stretches, way), batches(len(range(0, len(way)-LONG+1, EVERY)), 10)))


def stretches(way, some):
    from scipy.ndimage import uniform_filter
    _, h, w, _ = way.shape
    way = way[some.start*EVERY:some.stop*EVERY+LONG]
    n = np.arange(some.stop-some.start)[:, None, None]*EVERY
    y, x = (np.broadcast_to(a, (len(n), h, w)).astype(np.float32) for a in np.mgrid[:h, :w])
    inside, seen = np.ones(y.shape, bool), []
    motion_x, motion_y, light, rest = (np.ascontiguousarray(way[..., k]).ravel() for k in range(4))
    at = (n*h+np.arange(h)[:, None])*w+np.arange(w)
    for k in range(LONG):
        u, v = motion_x.take(at), motion_y.take(at)
        x, y = x+u/SMALL, y+v/SMALL
        inside &= (y > -.5) & (y < h-.5) & (x > -.5) & (x < w-.5)
        at = ((n+k)*h+np.clip(np.rint(y), 0, h-1).astype(int))*w+np.clip(np.rint(x), 0, w-1).astype(int)
        seen.append((light.take(at), rest.take(at), np.hypot(u, v)))
        at += h*w
    light, rest, speed = (np.stack(a, -1) for a in zip(*seen))
    steady = light-np.median(light, -1, keepdims=True)                  # a slow fade is no flicker
    back = np.minimum(there_and_back(light), there_and_back(steady))
    back[rest >= FOUND] = 0
    turns = (steady[..., :-1]*steady[..., 1:]).sum(-1) < -.1*(steady**2).sum(-1)        # what comes back goes the other way next
    calm = uniform_filter((rest < FOUND).mean(-1), (0, 7, 7), mode="nearest") > .75     # in a whirl nothing is found again for sure
    keep = inside & turns & calm & (np.median(speed, -1) < FAST)
    far = np.zeros(keep.shape, np.float32)
    far[keep] = np.partition(back[keep], -OFTEN)[:, -OFTEN]
    return far


def places(rough):
    """Where and when it is restless: what each such place adds up to, and its part of the stretches and patches. The worst first."""
    from scipy.ndimage import find_objects, label
    marks, _ = label(rough > LOW, np.ones((3, 3, 3)))
    found = []
    for k, box in enumerate(find_objects(marks) if marks.any() else (), 1):
        own = np.where(marks[box] == k, rough[box], 0)
        worst = np.unravel_index(int(own.argmax()), own.shape)
        found.append((float(own.sum()), float(own.max()), [s.start+int(i) for s, i in zip(box, worst)], box))
    return sorted(found, key=lambda f: -f[0])


def flicker(large):
    """What restless() says of frames in a row. The small picture tells where it may be so, the larger one whether it is."""
    large = np.stack(large)
    if len(large) <= LONG or min(large.shape[1:]) < 4*LARGE:
        return np.zeros((0, *(max(1, n//LARGE-1) for n in large.shape[1:])), np.float32)
    way = np.concatenate(together(partial(follow, large), batches(len(large)-1, 8)))
    rough, look = restless(way), np.zeros(len(way), bool)
    for total, _, _, (when, *_) in places(rough):
        if total > FEW:
            look[when.start*EVERY:when.stop*EVERY+LONG] = True
    if not look.any():
        return np.zeros_like(rough)
    some = np.flatnonzero(look)
    way[some] = np.concatenate(together(partial(closer, large, way), [some[s] for s in batches(len(some), 8)]))
    rough = restless(way)
    rough[~look[np.arange(len(rough))*EVERY]] = 0
    return rough
