"""What the engine draws, for other programs: every thing with the look its shader gives it, and every way it moves.

A scene is asked for its pictures' own objects at every moment. The look of a surface is what the engine's own shader says of
it, drawn flat into the pictures of its unwrapped mesh. What bends gets bones that are found from how its points move."""
from collections import Counter
from copy import copy
from functools import cached_property, lru_cache, partial
from hashlib import blake2b
import re
import sys

import numpy as np

from .crew import each, every, once
from .glb import TURN, Piece, apart, eight, linear, quaternions, srgb
from .lighter import Sheet, facing, unit
from .once import lasting
from .threads import together

PLAIN = sys.platform == "linux"
CLIP = "float4 clip = view.camera*p;"
LEAF = "            if (leaf.z <= 0.f) discard_fragment();\n"
SKY = "fragment float4 coreSky(CoreSky in [[stage_in]], constant CoreView &view [[buffer(1)]]) {"
END = "#if ASHEN_SHINING\n    // Light adds to the picture"
# Four pictures: colour, then opacity with roughness and metal, the way it faces against the mesh, and its own light.
FLAT = """
    {
        const int asks = int(view.directionAndPower.w+.5f);
        float3 up = normalize(in.normal), along = px-up*dot(up,px), over = cross(up,along);
        if (dot(over,py) > 0.f) over = -over;
        float whole = 1.f;
#if ASHEN_GROW
        if (in.finish.z < .19f) whole = blade(in.finish).z > 0.f ? 1.f : 0.f;
#endif
        const float3 colour = saturate(base);
        const float3 said = asks == 0 ? select(1.055f*pow(colour,float3(1.f/2.4f))-.055f,12.92f*colour,colour <= .0031308f)
            : asks == 1 ? float3(whole,roughness*(1.f-.9f*saturate(in.reflection)),metalness)
            : asks == 2 ? float3(dot(n,normalize(along+1e-20f)),dot(n,normalize(over+1e-20f)),dot(n,up))*.5f+.5f
            : log2(1.f+64.f*max(aglow+base*emission,0.f))/14.f;
        return CoreSurfaceResult(float4(said,1.f));
    }
"""


def flat(source, night=0.):
    """The shader of a shot, changed so that it draws each mesh into its own pictures and tells what a surface is, not how it is lit.
    How dark it is outside says which windows are lit."""
    text = source.decode() if source else composed()
    a, b = text.index("WHOLE inline void citySurface"), text.index("static CityLook cityLook")
    town = text[a:b].replace("if (ASHEN_SOLAR)", "if (false)").replace("ASHEN_SOLAR", "true").replace("ASHEN_DAY", "true").replace("cityNight(view)", f"{night:.5f}f")                  # what a town paints of its light where no ray looks stays away
    text = text[:a]+town+text[b:]
    for old, new in ((CLIP, "const float3 spread = float3(o.points[i^1u]); float4 clip = float4(spread.x*2.f-1.f,1.f-2.f*spread.y,.5f,1.f);"), (LEAF, ""), (SKY, SKY+" return float4(.5f,.5f,1.f,1.f);"),
                     ("    float3 v = normalize(eyeVector);\n#if ASHEN_LIFE == 3", "    float3 v = n;\n#if ASHEN_LIFE == 3"), (END, FLAT+END)):
        if old not in text: raise RuntimeError("The shader has changed. drawn.py no longer finds its way in it")
        text = text.replace(old, new)
    return text.encode()


def faces(source=None):
    """A shader that says of every dot which triangle is there. The point beside each corner holds its number."""
    text = source or composed()
    for old, new in (("float4(casts ? stood : at, 1), float3(o.points[i]), lies", "float4(casts ? stood : at, 1), float3(o.points[i^1u]), lies"), (SKY, SKY+" return float4(0.f,0.f,0.f,1.f);"), (END, "    return CoreSurfaceResult(float4(in.local,1.f));\n"+END)):
        if old not in text: raise RuntimeError("The shader has changed. drawn.py no longer finds its way in it")
        text = text.replace(old, new)
    return text.encode()


def composed():
    from .direct import CORE
    return CORE.read_text().replace("// CORE_NATURE", (CORE.parent/"Nature.metal").read_text()).replace("// CORE_FOLDS", (CORE.parent/"Folds.metal").read_text())


class Bare:
    """Only what the chip asks of a mesh."""

    def __init__(self, **q): self.__dict__.update(q)


class Flat:
    """The chip as a painter: a surface with its places in a picture goes in, what its shader says of every dot comes out."""

    def __init__(self, source, scene):
        sun = scene.sun; ease = lambda a, b, v: (lambda t: t*t*(3-2*t))(np.clip((v-a)/(b-a), 0, 1)); night = 1-ease(.02, .2, -np.asarray(sun.direction, float)[2]/max(np.linalg.norm(sun.direction), 1e-9))*ease(.18, 1.12, sun.power)
        self.source, self.easel, self.scene = flat(source, night), {}, copy(scene); self.scene.__dict__.update(daylight=0, lamps=[], glows=[], mirrors=(), reflection_z=None, _static_token=None)
        self.hooked = source is not None and b"// ASHEN_MATERIAL" not in source      # the shot has a say in every surface

    def close(self): [q.close() for q in self.easel.values()]; self.easel = {}

    def met(self, p, f, views, wide=1280, high=720):
        """Which triangles some view of a scene really meets, with nothing of the same mesh before them. Points are in metres of the scene."""
        from ashen_core import Renderer
        k = np.arange(1, len(f)+1); at = np.zeros((6*len(f), 3), "f4"); at[::2] = p[f.ravel()]; at[1::2] = (np.stack((k & 255, k >> 8 & 255, k >> 16), 1)/255.).repeat(3, 0); way = np.repeat(unit(facing(p, f)), 6, 0).astype("f4"); row = np.zeros((1, 36), "f4"); row[0, [0, 5, 10, 12, 17, 22]] = 1; row[0, 24:29] = 1, 1, 1, -1, .5
        self.scene.objects = [Bare(mesh=Bare(positions=at, normals=way, corners=np.arange(0, len(at), 2, "u4")), records=row, count=1, casts_shadow=False, traced=False, light=False, material=Bare(reflection=0), reach=np.array([1e6], "f4"))]; hit = np.zeros(len(f)+1, bool); eye = Renderer(wide, high, 64, 1, source=faces())
        for v in views: a = eye.render(self.scene, v, shadows=False).astype(int); hit[np.minimum(np.unique(a[..., :3] @ [1, 256, 65536]), len(f))] = True
        eye.close(); return hit[1:]

    def __call__(self, p, n, more, f, uv, row, size):
        """Four pictures as rows of bytes: colour, what is solid with how rough and how much metal, which way it faces, and its light."""
        from ashen_core import Camera, Renderer, Sun
        if size not in self.easel: self.close(); self.easel[size] = Renderer(size, size, 64, 1, source=self.source)
        at = np.zeros((2*len(p), 3), "f4"); at[::2] = p; at[1::2, :2] = uv; mesh = Bare(positions=at, normals=np.repeat(np.asarray(n, "f4"), 2, 0), corners=np.asarray(f, "u4").ravel()*2, **({} if more is None else {more[0]: np.repeat(more[1], 2, 0)}))
        r = np.array(row, "f4").reshape(1, 36); r[0, 27] = -1; r[0, [29, 35]] = (0, 1e6) if r[0, 30] == -22 else r[0, [29, 35]]; one = Bare(mesh=mesh, records=r, count=1, casts_shadow=False, traced=False, light=False, material=Bare(reflection=0), reach=np.array([1e6], "f4")); self.scene.objects = [one]; out = []
        for asks in range(4): self.scene.sun = Sun(power=float(asks)); out.append(self.easel[size].render(self.scene, Camera((0, -5, 1), (0, 0, 1)), shadows=False))
        return out


class Told:
    """The same without a chip that can be asked, as on Linux: one colour and finish for each triangle, from the numbers its things carry."""
    hooked = False

    def __init__(self, source, scene): self.easel = {}

    def close(self): pass

    def __call__(self, p, n, more, f, uv, row, size):
        """Four pictures of cards: a plain leaf on each that has one, and a plain colour on all others."""
        four = [np.zeros((size, size, 3), "u1") for _ in range(4)]; four[2][:] = 128, 128, 255
        for k in range(0, len(p), 4):
            (x, y), (x1, y1) = np.floor(uv[k:k+4].min(0)*size).astype(int), np.ceil(uv[k:k+4].max(0)*size).astype(int); high, wide = np.mgrid[1:0:complex(y1-y), -1:1:complex(x1-x)]; on = np.abs(wide) < .6*np.sin(np.pi*high**.8) if more[1][k, 5] < .19 else np.ones_like(wide, bool)
            four[0][y:y1, x:x1] = eight(srgb(more[1][k, :3]*(1 if more[1][k, 5] < .19 else (.3, .27, .24)))); four[1][y:y1, x:x1] = np.stack((on*255, on*180, on*0), 2)
        return four

    def told(self, p, n, more, f, row):
        """Colour, finish as solid, rough and metal, and light of every triangle."""
        from .flatten import _mean_finish, flatten, inks
        from .matter import recipes
        r = np.array(row, "f4").reshape(1, 36); r[0, [29, 35]] = (0, 0) if r[0, 30] == -22 else r[0, [29, 35]]; surface = {"surface": np.asarray(more[1], "f4")[:, :6]} if more is not None and more[0] == "surface" else {}
        if r[0, 30] == 32: r[0, 30] = 0; surface = {k: inks(v) for k, v in surface.items()}      # its parts are of several materials
        one = Bare(mesh=Bare(positions=np.asarray(p, "f4"), normals=np.asarray(n, "f4"), corners=np.asarray(f, "u4").ravel(), **surface), records=r, count=1, material=Bare(matter=0), casts_shadow=False); rows = flatten(Bare(objects=[one]), shadows=False)[0].reshape(-1, 3, 15).mean(1); color, rough, metal, glow = np.clip(rows[:, 6:9], 0, 1), rows[:, 9], rows[:, 10], rows[:, 13]
        if r[0, 30] >= 32: tint, rough_, metal_ = _mean_finish(recipes[int(r[0, 30])-32][0]); color, rough, metal = color*tint, rough*0+rough_, metal*0+metal_
        return color.astype(float), np.c_[np.ones(len(rows)), np.clip(rough*(1-.9*np.clip(rows[:, 12], 0, 1)), 0, 1), np.clip(metal, 0, 1)].astype(float), color.astype(float)*np.maximum(glow, 0)[:, None]


def grown_over(picture, known):
    """A picture carried on past the rims of what is known, first from beside and then from ever wider means, so nothing bleeds in."""
    a = picture.astype("f4"); w = known.astype("f4")[..., None]; levels = []; a *= w
    while min(a.shape[:2]) > 1:
        levels.append((a, w)); half = lambda v: (v[::2, ::2]+v[1::2, ::2]+v[::2, 1::2]+v[1::2, 1::2]); b, m = half(a), half(w); a, w = b/np.maximum(m, 1), np.minimum(m, 1); a *= 1.
    a = a/np.maximum(w, 1e-6)
    for fine, w in levels[::-1]: a = np.where(w > 0, fine, a.repeat(2, 0).repeat(2, 1))
    return np.uint8(np.clip(a+.5, 0, 255))


def light(picture): return (2**(picture.astype("f4")/255*14)-1)/64

# ---- bones for what bends ------------------------------------------------------------------------------------
def rigid(p, y, w):
    """The turns and places that carry points nearest to where they are seen at every moment, for each set of shares: points by three,
    moments by points by three, sets by points."""
    w = w/np.maximum(w.sum(1, keepdims=True), 1e-20); a = w @ p; b = np.einsum("bn,tnk->tbk", w, y); H = np.einsum("bn,ni,tnj->tbij", w, p, y, optimize=True)-a[None, :, :, None]*b[:, :, None]
    U, _, V = np.linalg.svd(H); V = V.transpose(0, 1, 3, 2); U = U.transpose(0, 1, 3, 2); V[..., 2] *= np.sign(np.linalg.det(V @ U))[..., None]; R = V @ U; return R, b-np.einsum("tbij,bj->tbi", R, a)


def carried(p, R, T): return np.einsum("tbij,nj->tbni", R, p, optimize=True)+T[:, :, None]


def held(p, y, R, T, most=4):
    """Which bones hold each point, and how much. `y` is where it is seen."""
    B = R.shape[1]; k = min(8, B); out, own = np.zeros((len(p), min(most, B))), np.zeros((len(p), min(most, B)), int)
    for i in range(0, len(p), 4096):
        q = carried(p[i:i+4096], R, T); Y = y[:, i:i+4096]; off = ((q-Y[:, None])**2).sum(3).sum(0); pick = np.argsort(off, 0)[:k].T; n = np.arange(len(pick)); A = q[:, pick, n[:, None]]-Y[:, :, None]      # moments, points, bones, three
        G = np.einsum("tnai,tnbi->nab", A, A, optimize=True); G += (np.trace(G, axis1=1, axis2=2)[:, None]*1e-6+1e-12)[:, None]*np.eye(k); on = np.ones((len(pick), k), bool)
        def solve(on):
            for _ in range(k):                                           # least squares whose shares add up to one, without those that would push
                g = np.where(on[:, :, None] & on[:, None], G, 0)+np.eye(k)*(~on)[:, :, None]*G.max((1, 2))[:, None, None]; w = np.linalg.solve(g, on[:, :, None].astype(float))[..., 0]*on; w /= np.maximum(w.sum(1, keepdims=True), 1e-30); low = w < -1e-9
                if not low.any(): break
                on = on & ~low
            return np.maximum(w, 0)
        w = solve(on); m = out.shape[1]; top = np.argsort(-w, 1)[:, :m]; on = np.zeros_like(on); np.put_along_axis(on, top, np.take_along_axis(w, top, 1) > 1e-3, 1); w = solve(on); out[i:i+4096] = np.take_along_axis(w, top, 1); own[i:i+4096] = np.take_along_axis(pick, top, 1)
    return own, out/out.sum(1, keepdims=True)


def fitted(p, y, near, most=48):
    """Bones for points that move together: as few as carry nearly all of them to within `near` of where they are at every moment."""
    N = np.arange(len(p)); R, T = rigid(p, y, np.ones((1, len(p))))

    def split(wrong, own, many):
        """A new bone where most is wrong, for the points beside the worst one that go the way it goes."""
        new, wrong = [], wrong.copy()
        for _ in range(many):
            a = wrong.argmax()
            if wrong[a] <= near: break
            i = np.flatnonzero(own == own[a]); go = np.sqrt(((y[:, i]-y[:, [a]]-(p[i]-p[a]) @ R[:, own[a]].transpose(0, 2, 1))**2).sum(2).mean(0)); far = np.linalg.norm(p[i]-p[a], axis=1); some = i[np.argsort(go+.15*far*go.max()/max(far.max(), 1e-9))[:max(6, len(i)//4)]]
            one = np.zeros(len(p)); one[some] = 1; new.append(one); wrong[some] = 0; wrong[np.linalg.norm(p-p[a], axis=1) < far.max()*.3] = 0
        return rigid(p, y, np.array(new)) if new else None
    had = 0
    while had < R.shape[1] < min(12, most):                              # first as stiff pieces, until a new one only takes the place of another
        had = R.shape[1]; off = ((carried(p, R, T)-y[:, None])**2).sum(3).mean(0); own = off.argmin(0); more = split(np.sqrt(off.min(0)), own, min(R.shape[1], min(12, most)-R.shape[1]))
        if more is None: break
        R, T = np.concatenate((R, more[0]), 1), np.concatenate((T, more[1]), 1)
        for _ in range(4):
            own = ((carried(p, R, T)-y[:, None])**2).sum(3).mean(0).argmin(0); w = (own == np.arange(R.shape[1])[:, None]).astype(float); w = w[w.sum(1) > 3]; R, T = rigid(p, y, w)
    had = 0
    while True:                                                          # then mixed
        for turn in range(5):
            j, w = held(p, y, R, T); q = carried(p, R, T); B = R.shape[1]
            if turn == 4: break
            full = np.zeros((B, len(p))); np.add.at(full, (j.ravel(), N.repeat(j.shape[1])), w.ravel()); full_ = np.einsum("bn,tbnk->tnk", full, q); keep = full.sum(1) > .5
            for b in np.flatnonzero(keep): s = full[b]; rest = full_-s[:, None]*q[:, b]; r, t = rigid(p, (y-rest)/np.maximum(s, 1e-3)[:, None], (s*s)[None]); R[:, b], T[:, b] = r[:, 0], t[:, 0]; full_ = rest+s[:, None]*carried(p, r, t)[:, 0]
            R, T = R[:, keep], T[:, keep]
        got = np.sqrt(((np.einsum("nk,tnkc->tnc", w, q.transpose(0, 2, 1, 3)[:, N[:, None], j])-y)**2).sum(2).mean(0)); error = float(np.quantile(got, .99))
        if error < near or B >= most or B <= had or (more := split(got, j[:, 0], min(4, most-B))) is None: return R, T, error
        had = B; R, T = np.concatenate((R, more[0]), 1), np.concatenate((T, more[1]), 1)


# ---- what the camera sees of it --------------------------------------------------------------------------------
class Lens:
    """Every place the cameras of a scene look from, and how large something is in their pictures of 1080 rows."""

    def __init__(self, views, wide=16/9, rows=1080):
        self.views = views; self.eye = np.array([v.eye for v in views], float); fov = np.array([v.fov for v in views], float); self.focal = rows/2/np.tan(np.radians(fov)/2); self.rows, self.wide = rows, wide
        back = unit(self.eye-np.array([v.target for v in views], float)); up = np.where(np.abs(back[:, 2:]) > .999, [0, 1., 0], [0, 0, 1.]); right = unit(np.cross(up, back)); self.axes = np.stack((right, np.cross(back, right), -back), 1)

    def dots(self, p, n=None, reach=0.):
        """How many dots a metre takes at each place at best, and whether it is ever in a picture."""
        best, seen = np.zeros(len(p)), np.zeros(len(p), bool)
        for eye, axes, focal in zip(self.eye, self.axes, self.focal):
            q = (p-eye) @ axes.T; far = np.maximum(np.linalg.norm(q, axis=1)-reach, .05); size = focal/far; z = np.maximum(q[:, 2], 1e-3); edge = 1.08*self.rows/2+size*reach
            on = (q[:, 2] > -reach) & (np.abs(q[:, 0])*focal/z < edge*self.wide) & (np.abs(q[:, 1])*focal/z < edge)
            if n is not None: on &= ((eye-p)*n).sum(1) > -.05*far
            seen |= on; best = np.maximum(best, np.where(on, size, size/8))
        return best, seen


def halved(f, long, rows):
    """Triangles cut at the middle of every edge that is too long, so that those beside them are cut there too. `rows` is what each corner
    holds, `long` says which edges between two corners are."""
    for _ in range(12):
        e = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1); pair, back = np.unique(e, axis=0, return_inverse=True); back = back.reshape(3, -1).T; cut = long(rows[pair[:, 0]], rows[pair[:, 1]])
        if not cut.any() or len(f) > 4000000: return f, rows
        new = np.full(len(pair), -1); new[cut] = len(rows)+np.arange(cut.sum()); rows = np.concatenate((rows, (rows[pair[cut, 0]]+rows[pair[cut, 1]])/2)); m = new[back]; many = (m >= 0).sum(1); out = [f[many == 0]]
        for k in range(3):                                               # turned so that the cut edges come first
            a, b, c = (np.roll(np.arange(3), -k)[j] for j in range(3)); i = np.flatnonzero((many == 1) & (m[:, a] >= 0)); A, B, C, M = f[i, a], f[i, b], f[i, c], m[i, a]; out += [np.stack((A, M, C), 1), np.stack((M, B, C), 1)]
            i = np.flatnonzero((many == 2) & (m[:, a] >= 0) & (m[:, b] >= 0)); A, B, C, M, N = f[i, a], f[i, b], f[i, c], m[i, a], m[i, b]; out += [np.stack((M, B, N), 1), np.stack((A, M, N), 1), np.stack((A, N, C), 1)]
        i = many == 3; A, B, C = f[i].T; M, N, O = m[i].T; out += [np.stack(q, 1) for q in ((A, M, O), (M, B, N), (O, N, C), (M, N, O))]; f = np.concatenate(out)
    return f, rows


# ---- everything that is drawn, at every moment -----------------------------------------------------------------
def mark(a): return blake2b(np.ascontiguousarray(a).tobytes(), digest_size=9).digest()


def shape(mesh):
    """A mesh told from others by a few of its points, as every process makes its own."""
    p = mesh.positions; step = max(1, len(p)//97); c = getattr(mesh, "corners", None); return len(p), getattr(mesh, "stride", 0), 0 if c is None else len(c), mark(np.asarray(p[::step], "f4")), b"" if c is None else mark(np.asarray(c[::max(1, len(c)//97)]))


def called(o, owner):
    """What a copy goes by at every moment, however finely it is cut then: a series, in which each has a number, and which piece of it this is."""
    from .flatten import motion_ids
    known = str(getattr(o, "known_as", None) or owner); rows = motion_ids(o); rows = getattr(o, "rows", None) if rows is None else rows
    if hasattr(o, "who") or ".batch" in known:
        cut = re.search(r"\.batch\d+(?:\.(\d+|hair)(?=\.|$))?", known)
        if cut: return known[:cut.start()]+known[cut.end():]+" people", cut[1] or "", rows      # a town has a number of its own beside them
    if hasattr(o, "records") and len(o.records) and o.records[0, 30] == -20 and (cut := re.search(r"\.\d+\.(\d+)$", known)): return re.sub(r"\.0$", "", known[:cut.start()]), "" if cut[1] == "0" else cut[1], rows
    return known, "", rows


def rows(o):
    """The numbers of every copy as the chip gets them: where it stands, its finish and its own data."""
    from .swarm import Swarm
    return o.records if hasattr(o, "records") else Swarm.of(o, np.eye(3)[None], np.zeros((1, 3))).records


def things(shot, scene, skip=()):
    """Every drawn thing with the name it hangs under and what it goes by. The pieces of what broke share a name and get numbers."""
    names = list(shot.meshes); had = Counter()
    for i, o in enumerate(scene.objects):
        own = names[i] if i < len(names) else str(getattr(o, "owner", None) or "")
        if i >= len(names) and own not in names: own = next((own[:k] for k in range(len(own), 0, -1) if own[:k] in names and own[k] in ".-"), own)
        if own in skip or getattr(o, "body", None) or plant(o) or getattr(o, "unseen", False) or not len(getattr(o, "records", (0,))): continue
        series, piece, ids = called(o, own); series += " in pieces "+shape(o.mesh)[3].hex() if getattr(o, "in_pieces", False) else "";      # built and broken it falls into other pieces
        n = len(getattr(o, "records", (0,))); begun = had[series, piece]; had[series, piece] += n
        yield own, series, piece, begun+np.arange(n) if ids is None and begun else ids, o


def moment(shot, skip, known, t):
    """What is drawn at a time. Rows somebody has already go by their mark alone."""
    from .nature import floating
    scene, view = shot.frame(float(t)); out = []; bodies = {}; water = (getattr(scene, "_nature", None) or {}).get("water"); water and floating(scene, float(scene.surface_time), water, [])
    for o in scene.objects:
        if getattr(o, "body", None):
            M = np.c_[o.transform, o.position].astype(float); one = bodies.setdefault(o.body["key"], [M, np.array(o.mesh.bones, "f4"), False]); one[2] |= bool(np.abs(M-one[0]).max() > 1e-6)
    origins, counts = {}, {}
    if "objects" in shot.data:
        graph = shot.sample(float(t))
        for key in shot.data["objects"]:
            if key in skip: continue
            a = graph.origin(key)
            origins[key], counts[key] = np.column_stack((a.R[0], a.T[0])), len(a.T)
    for own, series, piece, ids, o in things(shot, scene, skip):
        r = np.asarray(rows(o), "f4"); count = counts.get(own, 1)
        if count > 1:
            # Distance can split the rows into unequal batches. Only the first outer frame is removed below.
            keep = o.outer == 0 if hasattr(o, "outer") else slice(0, max(1, len(r)//count))
            r = r[keep].copy()
            if not len(r): continue
            if ids is not None: ids = ids[keep].copy()
        m = mark(r); out.append((own, series, piece, None if ids is None else np.asarray(ids), m, None if m in known else r, shape(o.mesh)))
    return out, view, float(getattr(scene, "surface_time", t)), bodies, origins


def copies(ids, n):
    """Structured motion ids become (number, birth) pairs, also when looking up a bending piece."""
    return range(n) if ids is None else np.asarray(ids).tolist()


def bends(shot, skip, asked, some, whole, t):
    """The points of what bends, at a time: a few of each, or all of them and the way they face."""
    out = {}
    for own, series, piece, ids, o in things(shot, shot.frame(float(t))[0], skip):
        for i in copies(ids, len(getattr(o, "records", (0,)))):
            key = series, i, piece
            if key in asked and len(o.mesh.positions) == asked[key] and hasattr(o.mesh, "rest"): out[key] = (np.zeros((1, 3, 4), "f4")+np.eye(3, 4) if o.mesh.bones is None else np.array(o.mesh.bones), {(int(a), int(b)): float(w) for a, b, w in o.mesh.amounts}), None
            elif key in asked and len(o.mesh.positions) == asked[key]: out[key] = np.array(o.mesh.positions[some[asked[key]]], "f4"), (np.array(o.mesh.positions, "f4"), np.array(o.mesh.normals, "f4")) if whole else None
    return out


class Reel:
    """All that is drawn in a scene, followed from moment to moment."""

    def __init__(self, shot, skip=(), rate=30):
        self.shot, self.skip, long = shot, frozenset(skip), float(shot.data["duration"]); self.times = np.linspace(0, long, max(2, int(np.ceil(long*rate))+1)).astype("f4").astype(float); self.times[-1] = min(self.times[-1], long)
        first = moment(shot, self.skip, (), 0.); self.held = {m: r for *_, m, r, _ in first[0]}; seen = [first, *each(partial(moment, shot, self.skip, frozenset(self.held)), self.times[1:])]
        self.bodies = [q[3] for q in seen]; self.views = [q[1] for q in seen]; self.lens = Lens(self.views[::max(1, len(seen)//24)]); self.own, self.track = {}, {}
        self.chains = {key: square(np.stack([q[4][key] for q in seen])) for key in first[4]}
        for k, (what, *_) in enumerate(seen):
            for own, series, piece, ids, m, r, form in what:
                self.held.setdefault(m, r)
                for row, i in enumerate(copies(ids, len(self.held[m]))):
                    self.own.setdefault((series, i), own)
                    self.track.setdefault((series, i), {}).setdefault(piece, []).append((k, m, row, form))

    def stand(self, key, piece):
        """Where a piece is over time, as matrices, and when it is there at all."""
        got = self.track[key][piece]; k = np.array([q[0] for q in got]); r = np.stack([self.held[m][row] for _, m, row, _ in got]); return k, r

    @cached_property
    def soft(self):
        """What keeps its corners while its points move."""
        out = {}
        for key, pieces in self.track.items():
            for piece, got in pieces.items():
                forms = [f for *_, f in got]
                if not forms[0][1] and len({f[3] for f in forms}) > 1: many = Counter(f[0] for f in forms); n = many.most_common(1)[0][0]; same = [f for f in forms if f[0] == n]; out[(*key, piece)] = n if len({f[3] for f in same}) > 1 and len({f[4] for f in same}) == 1 else None      # another cut has other corners
        return {k: n for k, n in out.items() if n}


# ---- what a surface looks like ---------------------------------------------------------------------------------
def welded(mesh):
    """Points, the way they face, whatever else each holds, and triangles. Corners that say the same are one point."""
    p, n = np.asarray(mesh.positions, "f4"), np.asarray(mesh.normals, "f4"); more = next(((k, np.asarray(getattr(mesh, k))) for k in ("lying", "surface") if getattr(mesh, k, None) is not None), None)
    if hasattr(mesh, "corners"): return p, n, more, np.asarray(mesh.corners).reshape(-1, 3).astype(np.int64), np.arange(len(p))
    key = np.round(np.c_[p/max(np.abs(p).max(), 1e-9)*1e5, unit(n)*1e3, getattr(mesh, "ways", p[:, :0])]).astype(np.int64); key = key if more is None else np.c_[key, np.ascontiguousarray(more[1], "f4").view("i4").reshape(len(p), -1)]
    _, one, f = np.unique(key, axis=0, return_index=True, return_inverse=True); return p[one], n[one], more and (more[0], more[1][one]), f.reshape(-1, 3), one


def alike(v, near): return not len(v) or float(np.ptp(np.quantile(v, (.001, .999), axis=0), axis=0).max(initial=0)) <= near


class Dress:
    """Surfaces of a scene as materials with pictures. A picture is as fine as the cameras of the scene can see it."""

    def __init__(self, stage, flat, lens, most=8192): self.stage, self.flat, self.lens, self.most = stage, flat, lens, most

    def pictured(self, name, mesh, row, place, still=True):
        """A surface unwrapped and painted. `place` is where it stands when a camera is closest. Its colours, bumps and light go in pictures.
        What is `still` gets no more dots than each part of it needs."""
        if isinstance(self.flat, Told): return self.inked(name, mesh, row, place)
        p, n, more, f, one = welded(mesh); A, b = place[:, :3], place[:, 3]; w = p @ A.T+b; back = np.linalg.inv(A).T; data = [p, n, one[:, None].astype(float), *([] if more is None else [more[1]])]; wide = np.cumsum([0]+[v.shape[1] for v in data]); held = np.concatenate(data, 1).astype(float)
        far = lambda q: np.min([np.linalg.norm(q-e, axis=1) for e in self.lens.eye[::max(1, len(self.lens.eye)//8)]], 0)

        def long(a, c): a, c = a[:, :3] @ A.T+b, c[:, :3] @ A.T+b; return np.linalg.norm(a-c, axis=1) > np.maximum(.5*far((a+c)/2), 1.5)
        f, held = halved(f, long, held); w = held[:, :3] @ A.T+b; full = facing(w, f)*np.sign(np.linalg.det(A)); area = np.linalg.norm(full, axis=1)/2; size, seen = self.lens.dots(w[f].mean(1), unit(full), np.sqrt(area)/2); size = np.minimum(size, 300); sets = [np.ones(len(f), bool)]
        if not still: size[:] = np.quantile(size, .9)
        elif len(f) > 5000 and (area*size**2)[seen].sum() > 4e6:         # what a view really meets has pictures of its own
            near = np.zeros(len(held), bool); near[f[self.flat.met(w, f, self.lens.views)].ravel()] = True; seen &= near[f].any(1); size[~seen] /= 3; fine = area*size**2 > 40; sets = [seen, ~seen & fine, ~seen & ~fine]
        else: size[~seen] /= 8
        level = np.maximum(np.round(np.log2(np.maximum(size, 1e-3))), -7).astype(int); out = []
        for k, on in enumerate(sets):
            if not on.any(): continue
            if k == 2: own, g = np.unique(f[on], return_inverse=True); q = held[own]; out += [(*v[:-1], np.round(q[v[-1], 6]).astype(int)) for v in self.inked(name, Bare(positions=q[:, :3].astype("f4"), normals=q[:, 3:6].astype("f4"), corners=g, **({} if more is None else {more[0]: q[:, 7:].astype("f4")})), row, place)]; continue
            key, g = np.unique(np.c_[f[on].ravel(), level[on].repeat(3)], axis=0, return_inverse=True); q = held[key[:, 0]]; dots = (area[on]*4.**level[on]).sum()/.4; size = int(np.clip(2**np.round(np.log2(max(np.sqrt(dots), 16))), 128, self.most >> k)); sheet = Sheet(q[:, :3] @ A.T, g.reshape(-1, 3), size, 2.**key[:, 1], 2); q = q[sheet.source]; P, N = q[:, :3].astype("f4"), q[:, 3:6].astype("f4")
            look = self.painted(name, sheet.size, *self.flat(P, N, None if more is None else (more[0], q[:, 7:].astype("f4")), sheet.f, sheet.uv, stood(row, place), sheet.size)); out.append((P, N, sheet.f, look, sheet.uv.astype("f4"), None, np.round(q[:, 6]).astype(int)))
        return out

    def painted(self, name, size, base, done, bump, glow):
        """Those four pictures as a material, with plain numbers for what is the same everywhere."""
        on = np.abs(done[..., 0].astype(int)-128) > 1; q = {}; pick = lambda a: a[on]; jobs = {}
        if not on.any(): return self.stage.look(name)
        c, d, b, g = map(pick, (base, done, bump, glow))
        if alike(c, 3): q["color"] = (*linear(np.median(c, 0)/255.), 1.)
        else: jobs["base"] = base
        if alike(d[:, 1:], 6): q["rough"], q["metal"] = (float(v)/255 for v in np.median(d[:, 1:], 0))
        else: jobs["finish"] = done; q["metal"] = 1.
        if (np.abs(b[:, :2].astype(int)-127).max(1) > 7).mean() > 2e-3: jobs["normal"] = bump
        top = float(np.quantile(light(g), .9999)) if len(g) else 0.
        if top > .05:
            if alike(g, 3): q["glow"] = tuple(light(np.median(g, 0)))
            else: q["glow"] = (top,)*3; jobs["shine"] = eight(srgb(light(glow)/top))
        q |= zip(jobs, together(lambda a: grown_over(a, on), jobs.values())); return self.stage.look(name, **q)

    def inked(self, name, mesh, row, place, size_=0.):
        """What is small in every picture: a colour in each corner, and one material for all that shines alike. A triangle that is
        large enough to look into, at `size_` dots a metre, and has more than one colour or light in it gets a picture after all."""
        p, n, more, f, one = welded(mesh); T = len(f); wide = int(2**np.ceil(np.log2(np.sqrt(T)))); cell = 4; size = max(64, wide*cell); k = np.arange(T); x, y = (k % wide)*cell, k//wide*cell; c = f.ravel()
        uv = np.stack((np.stack((x, x+cell, x), 1), np.stack((y, y, y+cell), 1)), 2).reshape(-1, 2)/size                    # each triangle in a small square of its own
        if isinstance(self.flat, Told): color, rough, shine = self.flat.told(p, n, more, f, row); rich = np.zeros(T, bool)
        else:
            base, done, bump, glow = self.flat(p[c], n[c], None if more is None else (more[0], more[1][c]), k.repeat(3)*3+np.tile([0, 1, 2], T), uv, stood(row, place), size)
            if np.any(size_):
                some = [(y+j, x+i) for i in (0, 1, 2) for j in (0, 1, 2) if i+j < 3]; most = lambda *pictures: np.max([np.ptp([a[q].astype(int) for q in some], 0).max(1) for a in pictures], 0); dots = np.linalg.norm(facing(p, f), axis=1)/2*size_**2
                rich = (dots > 24) & (most(base, glow) > 40) | (dots > 400) & (most(base, glow, done, bump) > 8)
            else: rich = np.zeros(T, bool)
            mean = lambda a, to: np.mean([to(a[y+j, x+i]) for i in (0, 1, 2) for j in (0, 1, 2) if i+j < 3], 0); color = mean(base, lambda v: linear(v/255.)); rough = mean(done, lambda v: v/255.); shine = mean(glow, light)
        shine[shine.max(1) < .05] = 0
        kind = np.c_[np.round(rough[:, 1]*4), np.round(rough[:, 2]*2), np.round(np.log2(shine+.06)*1.2)].astype(int); kinds, own, many = np.unique(kind, axis=0, return_inverse=True, return_counts=True); out = []; own = own.ravel(); big = (many >= min(.02*T, many.max())) | (kinds[:, 2:].max(1) >= -1); own = np.flatnonzero(big)[np.abs(kinds[:, None]-kinds[big]).sum(2).argmin(1)][own]; own[rich] = -1
        for j in range(len(kinds)):
            i = np.flatnonzero(own == j)
            if not len(i): continue
            some = np.round(srgb(color[i])*7).astype(int); key = np.c_[f[i].ravel(), some.repeat(3, 0)]; key, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True); g = back.reshape(-1, 3); ink = np.zeros((len(key), 3)); np.add.at(ink, g.ravel(), color[i].repeat(3, 0)); ink /= np.bincount(g.ravel(), minlength=len(key))[:, None]
            top = shine[i].mean(0); look = self.stage.look(name, rough=float(rough[i, 1].mean()), metal=float(rough[i, 2].mean()), glow=tuple(top) if top.max() > .05 else (0., 0., 0.)); v = key[:, 0]; out.append((p[v], n[v], g, look, None, ink.astype("f4"), one[v]))
        if rich.any(): out += [(*q[:-1], one[q[-1]]) for q in self.pictured(name, Bare(positions=p, normals=n, corners=f[rich], **({} if more is None else {more[0]: more[1]})), row, place, False)]
        return out


def stood(row, place):
    """A row of numbers for the chip with another place."""
    r = np.array(row, float); r[:12].reshape(3, 4)[:] = place; turn = r[12:24].reshape(3, 4); turn[:, :3] = np.linalg.inv(place[:, :3]).T; return r


@lru_cache(8)
def combed(mesh):
    """The shape under the bones. A thread of fur holds the way it runs where others hold the way they face, and turns to every eye. Here it lies along the skin it grows from."""
    m = mesh.rest; s = getattr(m, "surface", None)
    if s is None or not (hair := np.abs(s[:, 5]+19) < .5).any(): return m
    t, half = unit(m.normals[hair].astype(float)), s[hair, 4:5].astype(float); up = np.where(np.abs(t[:, 2:]) < .95, (0, 0, 1.), (0, 1., 0)); mid = m.positions[hair]-unit(np.cross(t, up))*half; skin = m.normals[s[hair, 3].astype(int)].astype(float); out = unit(skin-t*(skin*t).sum(1, keepdims=True))
    p, n, f = m.positions.copy(), m.normals.copy(), np.asarray(m.corners).reshape(-1, 3).copy(); p[hair], n[hair] = mid+unit(np.cross(t, out))*half, unit(skin); back = hair[f[:, 0]] & ((facing(p, f)*n[f[:, 0]]).sum(1) < 0); f[back] = f[back][:, ::-1]
    return Bare(positions=p, normals=n, surface=s, corners=f.ravel())


def shown(p, n, kind, f):
    """The triangles of somebody that can come to light. What lies close under cloth would show through it wherever a bone holds the two a hair apart."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    over = np.flatnonzero((kind < -4.5) & (kind > -12.5))                 # past that it is the skin, fur and horn of an animal
    if not len(over): return f
    _, one = np.unique(np.round(p*2e4).astype(int), axis=0, return_inverse=True); one = one.ravel(); g = one[f]; count = one.max()+1; _, own = connected_components(coo_matrix((np.ones(2*len(g)), (g[:, :2].T.ravel(), g[:, 1:].T.ravel())), (count, count))); own = own[one]
    d, j = cKDTree(p[over]).query(p, 24, distance_upper_bound=.024*np.ptp(p[:, 2])/1.7); there = np.isfinite(d); j = over[np.where(there, j, 0)]; way = p[j]-p[:, None]; hid = (there & (own[j] != own[:, None]) & ((way*n[:, None]).sum(2) > .5*d) & ((n[j]*n[:, None]).sum(2) > .3)).any(1)
    for _ in range(2): bare = np.zeros(count, bool); bare[one[f[~hid[f].all(1)].ravel()]] = True; hid &= ~bare[one]      # not up to the hem, which swings
    return f[~hid[f].all(1)]


# ---- plants ----------------------------------------------------------------------------------------------------
class Everywhere:
    """A camera that has everything in its picture, as finely as the nearest of the cameras of a scene needs it."""

    def __init__(self, view): self.eye, self.target, self.fov, self.view = view.eye, view.target, view.fov, view
    def matrix(self, aspect): m = self.view.matrix(aspect); m[3] = 0, 0, 0, 1e9; return m


def plant(o): return hasattr(o.mesh, "rule") or getattr(o, "covered", False)


def planted(shot, reel):
    """Every plant and whatever else grows on a place, with the name it hangs under and as finely as it is ever seen."""
    from .grow import distance, seen
    scene, view = shot.frame(0.); scene = copy(scene); names = list(shot.meshes); objects = scene.objects = [copy(o) if plant(o) else o for o in scene.objects]; before = {id(o) for o in objects}
    for i, o in enumerate(objects):
        if not plant(o): continue
        if i < len(names): o.known_as = names[i]
        else: o.known_as = getattr(o, "known_as", None) or getattr(o, "owner", None) or f"growth{i}"
        if hasattr(o, "records") and not hasattr(o, "nearest"): o.nearest = distance(o.records[:, 3:12:4], reel.lens.eye)
        if hasattr(o, "view"): o.view = {}
    scene.settled = near = Everywhere(view); scene.plant_eyes = tuple(map(tuple, reel.lens.eye)); seen(scene, near, 16/9, 1080); out = []
    for o in scene.objects:
        known = str(getattr(o, "known_as", None) or getattr(o, "owner", None) or "")
        if known.startswith(("plant.", "cover.")): known = re.sub(r"\.\d+\.\d+$", "", known.split(".", 1)[1])
        elif id(o) in before: continue
        own = next((known[:k] for k in range(len(known), 0, -1) if known[:k] in names and (k == len(known) or known[k] in ".-")), known)
        if o.count and own not in reel.skip: out.append((own, o))
    return out


def ranges(r, whole):
    """Which triangles of a plant each copy shows, with copies that ask for nearly the same as one."""
    a, b = r[:, 29].astype(int), np.minimum(r[:, 35].astype(int), whole); key = np.c_[a > 0, np.round(np.log2(np.maximum(b-a, 1))*1.5)]; _, own = np.unique(key, axis=0, return_inverse=True); own = own.ravel()
    for j in range(own.max(initial=-1)+1): i = np.flatnonzero(own == j); most = i[np.argmax((b-a)[i])]; yield i, a[most], b[most]


def leaves(dress, name, p, n, s, f, row, size):
    """Cards that each show a leaf or a shoot: one picture with holes for all that are alike, and the colour of every leaf in its corners."""
    own, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 3); p, n, s = p[own], n[own], s[own]; code = np.round(s[:, 5].astype(float)*16777216).astype(int); deep = (code >> 17) & 3; step = np.where(deep == 3, 2, 8); lot = np.where(deep == 1, 0, np.floor(s[:, 4]/step+1e-3)).astype(int); lot[(deep == 0)] = 0
    y = s[:, 4]-lot*step; lot[deep == 3] = 0; kinds, kind = np.unique(np.c_[code, lot], axis=0, return_inverse=True); kind = kind.ravel(); wide = int(np.ceil(np.sqrt(len(kinds)))); edge = np.linalg.norm(p[f[:, 1]]-p[f[:, 0]], axis=1); own_ = kind[f[:, 0]]; scale = np.linalg.norm(row[:12].reshape(3, 4)[:, 2])
    tall = np.array([np.median(np.linalg.norm(p[f[own_ == k]].max(1)-p[f[own_ == k]].min(1), axis=1)) for k in range(len(kinds))])*scale; tile = int(np.clip(2**np.ceil(np.log2(max(tall.max()*size, 1))), 64, 512)); page = int(2**np.ceil(np.log2(wide*tile))); room = .04
    x0, y0 = (np.arange(len(kinds)) % wide)*tile/page, np.arange(len(kinds))//wide*tile/page; t = tile/page; corner = np.array([[-1, 0], [1, 0], [1, 1], [-1, 1.]]); spot = lambda k, x, v: np.stack((x0[k]+t*(.5+x*(.5-room)), y0[k]+t*(1-room-v*(1-2*room))), -1)
    k = np.arange(len(kinds)).repeat(4); q = np.tile(corner, (len(kinds), 1)); step_ = np.where((kinds[:, 0] >> 17) & 3 == 3, 2, 8)[k]; top = np.maximum(np.quantile(s[:, :3], .98, axis=0), 1e-4); flat = np.zeros((len(k), 6), "f4"); flat[:, :3] = top; flat[:, 3], flat[:, 4], flat[:, 5] = q[:, 0], q[:, 1]*.9999+kinds[k, 1]*step_, kinds[k, 0]/16777216
    at = np.stack((q[:, 0]*tall[k]*.35, q[:, 1]*tall[k]*.8, k*.37), 1); r = np.array(row, float); r[24:27] = 1; r = stood(r, np.eye(3, 4)); r[30], r[32:35] = -22, (0, 0, 1)
    base, done, bump, _ = dress.flat(at, np.tile([0, 0, 1.], (len(k), 1)), ("surface", flat), np.arange(len(kinds))[:, None, None]*4+np.array([[0, 1, 2], [0, 2, 3]]), spot(k, q[:, 0], q[:, 1]), r, page)
    on = done[..., 0] > 200; base = np.dstack((grown_over(base, on), np.uint8(on)*255)); look = dress.stage.look(name+"_leaves", base=base, rough=float(np.median(done[..., 1][on]))/255 if on.any() else .7, veil=1, cutoff=.4); ink = np.clip(s[:, :3]/top*np.clip(row[24:27], 0, 1), 0, 1)
    return (p, n, f, look, spot(kind, s[:, 3], y).astype("f4"), ink.astype("f4"), own)


def bark(dress, name, p, n, s, f, row):
    """Stems. Their corners say how thick the stem is, how far round it they are and how far along, so one piece of bark goes round all of them."""
    own, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 3); p, n, s = p[own], n[own], s[own]; units = np.floor(s[:, 3]/8); turn = s[:, 3]-8*units-.5; wide, tall, page = .3, .6, 512; q = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); flat = np.ones((4, 6), "f4"); flat[:, 3], flat[:, 4], flat[:, 5] = 8*27+.5+q[:, 0]*5.6, 40+q[:, 1]*tall, np.round(np.median(s[:, 5]))
    r = np.array(row, float); r[24:27] = 1; r = stood(r, np.c_[np.eye(3), [0, 0, 5]]); r[30], r[32:35] = -22, (0, 0, 1); four = dress.flat(np.stack((q[:, 0]*wide, 0*q[:, 0], q[:, 1]*tall), 1), np.tile([0, -1., 0], (4, 1)), ("surface", flat), [[0, 1, 2], [0, 2, 3]], np.stack((q[:, 0], 1-q[:, 1]), 1), r, page)
    look = dress.painted(name+"_bark", page, *four); dress.stage.looks[look].ways = ((33648, 33648, 0, 0),)*4; round_ = 2*np.maximum(1, np.round(units*.012566/(2*wide))); return (p, n, f, look, np.stack((turn/(2*np.pi)*round_, 1-s[:, 4]/tall), 1).astype("f4"), np.clip(s[:, :3]*np.clip(row[24:27], 0, 1), 0, 1).astype("f4"), own)


def foliage(dress, name, mesh, corners, row, place, size):
    """A plant as pieces: its leaves, its stems and whatever else it has."""
    p, n, s, f = mesh.positions, unit(mesh.normals), mesh.surface, np.asarray(corners).reshape(-1, 3).astype(np.int64); k = s[f[:, 0], 5]; out = []
    if (leaf := k < .19).any(): out.append(leaves(dress, name, p, n, s, f[leaf], row, size))
    if (stem := k >= 32).any(): out.append(bark(dress, name, p, n, s, f[stem], row))
    if (rest := ~leaf & ~stem).any(): own, g = np.unique(f[rest], return_inverse=True); out += [(*q[:-1], own[q[-1]]) for q in dress.inked(name, Bare(positions=p[own], normals=n[own], surface=s[own], corners=g), row, place)]
    return out


# ---- into the stage --------------------------------------------------------------------------------------------
LEGS, BONES, NODES, MADE = 24, 40, 1500, 3000000      # from how many dots of height on somebody's legs are seen to move, most bones of one thing, most copies that are nodes of their own, and most points of all moments of a thing that is made anew
square = lambda M: np.concatenate((M, np.broadcast_to([0, 0, 0, 1.], (*M.shape[:-2], 1, 4))), -2)


def kept(v, near, k):
    """The rows of a track that are needed, when what lies between is found on straight lines."""
    on = np.zeros(len(v), bool); on[[0, -1]] = True; todo = [(0, len(v)-1)]
    while todo:
        a, b = todo.pop()
        if b-a < 2: continue
        u = (k[a+1:b,None]-k[a])/(k[b]-k[a]); off = np.abs(v[a+1:b]-(v[a]+(v[b]-v[a])*u)).max(1); j = int(off.argmax())
        if off[j] > near: j += a+1; on[j] = True; todo += [(a, j), (j, b)]
    return np.flatnonzero(on)


def special(m):
    """A material that says more than the numbers of a copy do."""
    return id(m) if m is not None and (getattr(m, "transmission", 0) or getattr(m, "brush", 0)) else 0


class Part:
    """One piece of one copy: what it is made of when it is seen best, and where it is over time."""

    def __init__(self, **q): self.__dict__.update(q)


class Drawn:
    """Everything that is drawn in a scene, laid under the nodes of its things."""

    def __init__(self, out, shot, clip, skip=(), names=None):
        """`names` says what the materials of some things are called."""
        self.names = names or {}; self.out, self.shot, self.stage, self.clip = out, shot, out.stage, clip; self.reel = R = Reel(shot, skip); scene, _ = shot.frame(0.); self.flat = (Told if PLAIN else Flat)(getattr(shot, "source", None), scene); PLAIN and out.say("On Linux what Ashen draws by rule, such as bricks, bark and windows, leaves in plain colors. On a Mac it leaves as pictures."); self.dress = Dress(self.stage, self.flat, R.lens); self.bones, self.looks, self.under, self.worn, self.turned = {}, {}, {}, {}, {}
        self.f = R.times.astype("f4"); views = R.views; self.eyes = np.array([v.eye for v in views], float); full = Lens(views); self.axes, self.focal = full.axes, full.focal; self.parts()
        self.jointed()
        for own, o in planted(shot, R): self.under.setdefault(own, []).append(o)
        if self.under:                                                   # a plant that is another one by the end has grown or turned its leaves
            last, _ = shot.frame(float(R.times[-1])); turned = getattr(last, "season", None) != getattr(scene, "season", None)
            self.changed = {n for n, a, b in zip(shot.meshes, scene.objects, last.objects) if repr(getattr(a.mesh, "rule", 0)) != repr(getattr(b.mesh, "rule", 0))} | (set(self.under) if turned else set())

    def size(self, k, at, reach):
        """Dots a metre takes at some moments, an eighth of it where the picture ends before."""
        d = at-self.eyes[k]; q = np.einsum("nij,nj->ni", self.axes[k], d); far = np.maximum(np.linalg.norm(d, axis=1)-reach, .05); size = self.focal[k]/far; z = np.maximum(q[:, 2], 1e-3); edge = 1.1*540+size*reach
        on = (q[:, 2] > -reach) & (np.abs(q[:, 0])*self.focal[k]/z < edge*16/9) & (np.abs(q[:, 1])*self.focal[k]/z < edge); return np.where(on, size, size/8)

    def parts(self):
        """Every copy of every thing, each cut as it is when the camera sees it best."""
        R = self.reel; self.things, self.anew, asked = {}, {}, {}
        for key, pieces in R.track.items():
            main = "" if "" in pieces else next(iter(pieces)); k, r = R.stand(key, main); W = r[:, :12].reshape(-1, 3, 4).astype(float); size = self.size(k, W[:, :, 3], np.linalg.norm(W[:, :, 0], axis=1)); best = int(size.argmax()); forms = [q[3] for q in pieces[main]]
            if len({f[:3] for f in forms}) > 1 and len(R.track) < 1e9 and forms[best][0] > 60000 and not forms[best][1]: best = int(np.argmax([f[2] for f in forms]))      # a town is cut for each stretch of the way, and the fullest cut serves all of it
            at = int(k[best])
            for piece in pieces:
                k_, r_ = R.stand(key, piece); i = np.flatnonzero(k_ == at); shapes = [q[3] for q in pieces[piece]]
                if len({f[3] for f in shapes}) > max(3, len(shapes)/3) and not shapes[0][1] and (*key, piece) not in R.soft:      # other corners in nearly every picture
                    few = np.unique(np.linspace(0, len(k_)-1, int(np.clip(MADE/max(f[0] for f in shapes), 2, 24))).astype(int)); near = np.abs(np.arange(len(k_))[:, None]-few).argmin(1); self.anew[R.own[key]] = len(few)
                    for j, i in enumerate(few): own = near == j; self.things.setdefault(R.own[key], []).append(Part(own=R.own[key], series=key[0], id=key[1], piece=piece, form=shapes[i], row=r_[i].astype(float), k=k_[own], W=r_[own, :12].reshape(-1, 3, 4).astype(float), at=int(k_[i]), size=float(size[best]), loops=None)); asked.setdefault(int(k_[i]), set()).add((key[0], piece, shapes[i]))
                    continue
                if not len(i): continue
                i = int(i[0]); form = R.track[key][piece][i][3]; self.things.setdefault(R.own[key], []).append(Part(own=R.own[key], series=key[0], id=key[1], piece=piece, form=form, row=r_[i].astype(float), k=k_, W=r_[:, :12].reshape(-1, 3, 4).astype(float), at=at, size=float(size[best]), loops=r_[:, 24:27] if form[1] else None)); asked.setdefault(at, set()).add((key[0], piece, form))
        self.what, had, near = {}, set(), {}
        for at in sorted(asked, key=lambda k: -len(asked[k])):
            if asked[at] <= had: continue
            for own, series, piece, ids, o in things(self.shot, self.shot.frame(float(R.times[at]))[0], R.skip):
                key = series, piece, shape(o.mesh)
                near[series, piece, at] = o                                # a town is cut anew by every process, so one may not know the cut of another
                if key not in self.what: self.what[key] = o; had.add(key)
        soft = R.soft; bent = {}
        for part in (q for some in self.things.values() for q in some):
            part.o = self.what.get((part.series, part.piece, part.form)) or near.get((part.series, part.piece, part.at)); part.rig = hasattr(getattr(part.o, "mesh", None), "rest"); part.soft = part.rig or (part.series, part.id, part.piece) in soft and part.o is not None
            if part.o is None: continue
            p = part.o.mesh.positions; part.tall = float(np.ptp(p[:part.form[1] or None], axis=0).max()*np.linalg.norm(part.W[0, :, 2]))
            if part.soft: bent[part.series, part.id, part.piece] = part
        if bent:                                                         # look once more, at the points of what bends
            asked = {k: q.form[0] for k, q in bent.items()}; some = {n: np.random.default_rng(n).permutation(n)[:1500] for n in set(asked.values())}; T = len(R.times); few = partial(bends, self.shot, R.skip, asked, some, False); all_ = partial(bends, self.shot, R.skip, asked, some, True)
            whole = sorted({*np.linspace(0, T-1, min(T, 24)).astype(int), *(q.at for q in bent.values())}); got = each(few, R.times); full = dict(zip(whole, each(all_, [R.times[k] for k in whole])))
            for key, part in bent.items():
                k = [j for j in part.k if key in got[j]]
                if part.rig: part.seen = np.array(k), np.stack([got[j][key][0][0] for j in k]), [got[j][key][0][1] for j in k]; continue
                w = [j for j in k if j in full and key in full[j]]; part.seen = (np.array(k), np.stack([got[j][key][0] for j in k]), some[part.form[0]], np.array(w), np.stack([full[j][key][1][0] for j in w]), {j: full[j][key][1][1] for j in w}, full[part.at][key][1] if part.at in w else full[w[0]][key][1])

    # what bends
    def walks(self, q):
        """Whether this copy bends so near that it needs bones."""
        return bool(q.rig or (q.soft or q.form[1]) and q.size*q.tall > LEGS)

    def jointed(self):
        """Bones for everything that bends. Copies that share their movement share them."""
        jobs = {}
        for q in sorted((q for some in self.things.values() for q in some if q.o is not None and self.walks(q) and not q.rig), key=lambda q: -q.size):
            key = (q.series, q.id, q.piece) if q.soft else (q.form, q.piece)
            if key in jobs: continue
            near = max(min(q.tall, 2.5)/1500, .6/max(q.size, 1e-6))/max(np.linalg.norm(q.W[0, :, 2]), 1e-9)
            if q.soft: k, few, some, w, full, _, (p, _) = q.seen; jobs[key] = p, some, near, few, np.searchsorted(k, w), full
            else: m = q.o.mesh; P = np.asarray(m.positions).reshape(-1, m.stride, 3); some = np.random.default_rng(1).permutation(m.stride)[:1500]; at = np.linspace(0, len(P)-1, min(len(P), 40)).astype(int); jobs[key] = P[0], some, near, P[:, some], at, P[at]
        self.bones = dict(zip(jobs, every(boned, list(jobs.values())))); self.flows, self.off = {}, {}
        for q in (q for some in self.things.values() for q in some if q.o is not None and q.soft and not q.rig and (q.series, q.id, q.piece) in jobs):
            key = q.series, q.id, q.piece; own, much, R, T, _ = self.bones[key]; k, few, _, w, full, _, (p, _) = q.seen; at = np.searchsorted(k, w); miss = lambda a, b: float(np.quantile(np.sqrt(((a-b)**2).sum(2)).max(0), .99))
            bones = miss(np.stack([np.einsum("nk,nkc->nc", much, np.einsum("nkij,nj->nki", R[i][own], p)+T[i][own]) for i in at]), full)
            if bones < 3*jobs[key][2]: continue
            some = np.unique(np.linspace(0, len(w)-1, int(np.clip(MADE/3/len(p), 2, 24))).astype(int)); x = np.interp(k, w[some], np.arange(len(some))); a = np.minimum(x.astype(int), len(some)-2); u = (x-a)[:, None, None]; y = few[at[some]]
            if miss(y[a]*(1-u)+y[a+1]*u, few) < bones/2: self.flows[key] = some      # waves, which no few bones can make
            elif bones*q.size > 4: self.off[q.own] = max(self.off.get(q.own, 0), bones)

    def bend(self, q):
        """The points of a thing at rest, which bones hold each of them and how much, and every turn and place of those over the scene."""
        if q.rig:                                                        # its own bones say it best
            M = q.seen[1]; m = q.o.mesh
            if m.skin is None: own, much = np.zeros((len(m.rest.positions), 1), int), np.ones((len(m.rest.positions), 1))
            else: ways = m.skin.shape[1]//2; own, much = m.skin[:, :ways].astype(int), m.skin[:, ways:]/65535.; best = np.argsort(-much, axis=1)[:, :4]; own, much = np.take_along_axis(own, best, 1), np.take_along_axis(much, best, 1); much = much/np.maximum(much.sum(1, keepdims=True), 1e-9)
            rest = combed(m); return rest.positions, unit(rest.normals), own, much, M[..., :3].astype(float), M[..., 3].astype(float)
        if q.soft: own, much, R, T, _ = self.bones[q.series, q.id, q.piece]; p, n = q.seen[-1]; return p, n, own, much, R, T
        own, much, R, T, _ = self.bones[q.form, q.piece]; m = q.o.mesh; a, b, u = q.loops.T; a, b = (a/m.stride).astype(int) % len(R), (b/m.stride).astype(int) % len(R); u = u[:, None, None]
        x, _, y = np.linalg.svd(R[a]*(1-u[..., None])+R[b]*u[..., None]); return m.positions[:m.stride], m.normals[:m.stride], own, much, x @ y, T[a]*(1-u)+T[b]*u

    # laying it out
    def surface(self, part, group):
        """The pieces one mesh is made of, each with where its points came from."""
        from .scene import Surface
        o, row, name = part.o, part.row, part.own if not part.piece else f"{part.own}_{part.piece}"; mesh, m = combed(o.mesh) if hasattr(o.mesh, "rest") else o.mesh, getattr(o, "material", None); place = part.W[np.flatnonzero(part.k == part.at)[0]]; from .export import finish, laid, plain, taken
        if part.soft and not part.rig and not hasattr(mesh, "corners"): full = part.seen[4]; mesh = copy(mesh); mesh.ways = np.einsum("knc,kcj->nj", full, np.random.default_rng(3).normal(size=(len(full), 3, 3)))/max(np.abs(full).max(), 1e-9)*1e5      # points that lie on each other now may part, and at every moment each adds its own share
        if mesh.__dict__.get("stride") or part.form[1]:
            k = mesh.stride; first = 0; mesh = Bare(positions=mesh.positions[first:first+k], normals=mesh.normals[first:first+k], surface=mesh.surface[:k], corners=mesh.corners); row = row.copy(); row[24:27] = 0
        if hasattr(mesh, "paint") and hasattr(mesh, "wrap"): look = self.out.shown(mesh, m, name); return [(q.p @ TURN, q.n @ TURN, q.f, q.look, q.uv, q.ink, q.source if part.soft else None) for q in self.out.panel(mesh, plain(mesh, look), name)]
        more = getattr(mesh, "surface", None); more = more if more is not None else getattr(mesh, "lying", None); size = part.size*np.linalg.norm(place[:, 2])
        if more is None and not self.flat.hooked and (abs(row[30]) <= .02 or 1.5 <= row[30] < 32):
            color = row[24:27].astype(float); mine = m is not None and np.abs(color-m.linear_rgb()).max() < 2e-3; given = mine and not part.piece and getattr(part, "series", None) == part.own and part.own in self.names; word = self.names[part.own] if given else name; key = (word, *np.round(row[[15, 19, 24, 25, 26, 28, 29]], 4), special(m))
            if key not in self.looks:
                self.looks[key] = self.out.shown(mesh, m, word) if special(m) else self.stage.look(word, (*color, 1.), float(row[28]*(1-.9*row[15])), float(row[29]), tuple(color*row[19]))
                said = self.shot.data.get("materials", {}).get(word) or {}
                if given and "color" in said and np.abs(np.subtract(Surface(said["color"]).linear_rgb(), color)).max() < 1e-3: self.stage.looks[self.looks[key]].of = word
            q = plain(mesh, self.looks[key]); return [(q.p @ TURN, q.n @ TURN, q.f, q.look, None, None, q.source if part.soft else None)]
        tall = size*np.ptp(mesh.positions, axis=0).max(); f = np.asarray(mesh.corners).reshape(-1, 3) if hasattr(mesh, "corners") else np.arange(len(mesh.positions)).reshape(-1, 3)
        if more is not None and hasattr(mesh, "corners") and (more[:, 5] < -4.5).any() and (row[30] == -21 or -13.5 < row[30] < 32): mesh = Bare(positions=mesh.positions, normals=mesh.normals, surface=more, corners=shown(mesh.positions, unit(mesh.normals), more[:, 5], f)); f = mesh.corners
        if -13.5 < row[30] < 32 and more is not None and (more[:, 5] < 0).mean() > .5:                # somebody, with skin, hair and cloth
            piece = taken(self.stage, once(laid, [(mesh.positions, unit(mesh.normals), more[:, :6], f, np.arange(len(mesh.positions))[:, None].repeat(4, 1), np.zeros((len(mesh.positions), 4)))], 1 << 62), name); return [(piece.p @ TURN, piece.n @ TURN, piece.f, piece.look, piece.uv, None, piece.bones[:, 0])]
        if row[30] == -21 and tall < 200:                                 # somebody far off
            from .flatten import dressed
            ink = np.array(mesh.surface[:, :3], "f4"); dressed(ink[None], mesh.surface, row[None].astype("f4")); return [(mesh.positions, unit(mesh.normals), f, self.look("cloth", rough=.85), None, np.clip(ink, 0, 1).astype("f4"), np.arange(len(mesh.positions)))]
        a, b, c = (mesh.positions[f[:, k]] for k in range(3)); dots = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2*size**2; still = all(q.still and not self.walks(q) for q in group or ())
        if still and dots > 40*len(f) and tall > 60: return self.dress.pictured(name, mesh, row, place, len(group or ()) < 2)      # what one copy hides another shows
        if still and np.abs(mesh.positions).max() > 4:                    # its parts stand far from its middle, as the lamps of a crossing do, so each triangle is measured where it is
            size = np.max([self.dress.lens.dots((a+b+c)/3 @ W[:, :3].T+W[:, 3])[0]*np.linalg.norm(W[:, 2]) for W in (q.W[0] for q in group)], 0); tall = 31
        return self.dress.inked(name, mesh, row, place, size if tall > 30 else 0.)

    def look(self, name, **q):
        """A material that many share."""
        if name not in self.looks: self.looks[name] = self.stage.look(name, **q)
        return self.looks[name]

    def groups(self, parts):
        """Copies that look the same, each kind with the one that is seen largest first. Of many colours far off the commonest few stay."""
        from scipy.cluster.vq import kmeans2
        kinds = {}
        for q in parts:
            r = q.row; mine = [r[15], r[19], r[23], *r[27:31], *r[31:36]]; q.ink = [0, 0, 0] if q.form[1] else list(r[24:27])
            if r[30] == -20: mine[7:11] = r[32], 0, r[34], r[35]           # how far a car has come is no look
            if r[30] == -21: mine[8:12] = 0, 0, 0, 0; q.ink += [(int(v) >> k & 255)/255 for v in r[32:36] for k in (0, 8, 16)]      # the dyes of somebody
            kinds.setdefault((q.piece, q.form, special(getattr(q.o, "material", None)), *np.round(mine, 4), q.soft and q.id), []).append(q)
        for some in kinds.values():
            far = [q for q in some if q.size*q.tall < 200]; ink = np.array([q.ink for q in far]); own = np.unique(np.round(ink, 3), axis=0, return_inverse=True)[1].ravel() if far else []
            if len(far) and own.max() > 7: _, own = kmeans2(ink, 8, seed=1, minit="++")
            sets = {}; [sets.setdefault(int(k), []).append(q) for q, k in zip(far, own)]; [sets.setdefault(tuple(np.round(q.ink, 3)), []).append(q) for q in some if q.size*q.tall >= 200]
            for q in sets.values(): yield sorted(q, key=lambda q: -q.size)

    def lay(self, key, node, chain, count=1):
        """Everything that goes by a name, under its node. `chain` is where that node is over time. Of a thing in many places in a group only one is laid."""
        parts = [q for q in self.things.get(key, ()) if q.o is not None and not getattr(q.o, "light", False)]; back = np.linalg.inv(chain); fixed, whole = [], 0
        far = float(max((np.abs(q.W[:, :, 3]).max() for q in parts), default=1)); say = self.out.say
        if any(getattr(q.o, "light", False) for q in self.things.get(key, ())): say(f"The beams and streaks of light of {key} are Ashen's own. They stay here.")
        if key in self.off: say(f"{key} moves in finer ways than bones can follow. In places it is {100*self.off[key]:.0f} cm off, as in the folds of cloth or a splash.")
        if key in self.anew: say(f"{key} is made anew for every picture. {self.anew[key]} of its moments come along, one after another.")
        if any((q.soft or q.form[1]) and not self.walks(q) for q in parts): say(f"Far off, where nobody sees a leg, the people of {key} go their way without moving their legs.")
        if any(q.row[30] == -20 and getattr(q.o.mesh, "surface", None) is not None and (np.round(np.asarray(q.o.mesh.surface)[:, 5]*128).astype(int) % 16 == 11).any() for q in {id(q.o.mesh): q for q in parts}.values()): say(f"The traffic lights of {key} keep the color they start with.")
        if any(np.any(o.records[:, 32:34]) for o in self.under.get(key, ())): say(f"The wind in the plants of {key} is Ashen's own. They stand still there.")
        if key in self.under and key in self.changed: say(f"{key} grows or turns its leaves in Ashen. There it stays as it is at the start.")
        for q in parts: q.L = back[q.k] @ square(q.W); q.still = len(q.k) == len(self.f) and np.abs(q.L-q.L[0]).max(0)[:, :3].max() < 1e-4 and np.abs(q.L-q.L[0])[:, :, 3].max() < 2e-6*far+1e-5
        for group in self.groups(parts):
            legs = [q for q in group if self.walks(q)]; rest = [q for q in group if not self.walks(q)]
            made = self.surface(group[0], group); whole += sum(len(q[2]) for q in made)*len(group)
            for q in legs: self.walk(key, node, q, made)
            still = [q for q in rest if q.still]; moving = [q for q in rest if not q.still]
            if len(still) == 1: fixed += [self.piece(m, still[0].L[0]) for m in made]
            elif still: self.many(key, node, [self.piece(m) for m in made], np.array([q.L[0] for q in still]))
            if moving:
                mesh = self.stage.put(key, [self.piece(m) for m in made])
                for q in moving: self.track(self.stage.add(f"{key}_{q.piece or 'copy'}", node, mesh=mesh), q.k, q.L)
        for o in self.under.get(key, ()): whole += self.plants(key, node, o, back[0], count, fixed)
        if fixed: self.stage.nodes[node].mesh = self.stage.put(key, fixed)
        return whole

    def piece(self, made, L=None):
        """A piece as the file holds it, set into its place when it has one of its own."""
        p, n, f, look, uv, ink, _ = made
        if L is None:
            key = id(p); self.turned.setdefault(key, (p, (p @ TURN.T).astype("f4"), (n @ TURN.T).astype("f4"))); return Piece(*self.turned[key][1:], f, look, uv, ink)
        if np.abs(L-np.eye(4)).max() > 1e-6: p, n = p @ L[:3, :3].T+L[:3, 3], unit(n @ np.linalg.inv(L[:3, :3]))
        return Piece((p @ TURN.T).astype("f4"), (n @ TURN.T).astype("f4"), f if np.linalg.det(L[:3, :3]) > 0 else np.asarray(f)[:, ::-1], look, uv, ink)

    def many(self, key, node, pieces, L):
        """Copies that keep their places: nodes up to a sensible number, and one node that holds them all above it."""
        at, R, size = apart(L[:, :3]); at, turn, size = at @ TURN.T, quaternions(TURN @ R @ TURN.T), size[:, [0, 2, 1]]; mesh = self.stage.put(key, pieces)
        if len(L) > NODES: self.stage.add(key+"_copies", node, mesh=mesh, copies=(at.astype("f4"), turn.astype("f4"), size.astype("f4")))
        else: [self.stage.add(key+"_copy", node, mesh=mesh, move=tuple(a), turn=tuple(q), size=tuple(s)) for a, q, s in zip(at, turn, size)]

    def track(self, node, k, L):
        """Where something goes, seen from the node it hangs under. While it is not there it has no size."""
        at, R, size = apart(L[:, :3])
        if len(k) != len(self.f):
            # Between lives only the two ends of the hidden stretch matter.
            last = len(self.f)-1
            rows = np.unique(np.clip(np.r_[0, k-1, k, k+1, last], 0, last))
            i = np.minimum(np.searchsorted(k, rows), len(k)-1)
            at, R, size = at[i], R[i], size[i]
            size[rows != k[i]] = 1e-5
            k = rows
        self.moves(node, at, R, size, k)

    def moves(self, node, at, R, size=None, k=None):
        if k is None: k = np.arange(len(at))
        n = self.stage.nodes[node]
        for word, v, near in (("move", at @ TURN.T, 4e-4), ("turn", quaternions(TURN @ R @ TURN.T), 4e-4), *((("size", size[:, [0, 2, 1]], 1e-4),) if size is not None else ())):
            setattr(n, word, tuple(v[0]))
            if np.abs(v-v[0]).max() > near/4: i = kept(v, near, k); self.clip.tracks.append((node, word, self.f[k[i]], v[i].astype("f4")))

    def walk(self, key, node, q, made):
        """Something that bends, on bones of its own."""
        if not q.still or np.abs(q.L[0]-np.eye(4)).max() > 1e-6: node = self.stage.add(f"{key}_{q.id}", node); self.track(node, q.k, q.L)
        if q.soft and not q.rig and (q.series, q.id, q.piece) in self.flows: return self.flow(key, node, q, made)
        p, n, own, much, R, T = self.bend(q); faces = sorted({a for w in q.seen[2] for a in w}) if q.rig else []; key_, first = (id(made), id(own)), own; full = np.zeros((R.shape[1], 1)); np.add.at(full, (own.ravel(), 0), much.ravel()); heart = np.zeros((R.shape[1], 3)); [np.add.at(heart, own[:, k], much[:, k, None]*p) for k in range(own.shape[1])]; heart /= np.maximum(full, 1e-9)
        from .export import shares
        joints = [self.stage.add(f"{key}_bone", node) for _ in heart]; _, Q, wide = apart(np.concatenate((R, T[..., None]), 3)) if q.rig else (None, R, None); [self.moves(j, np.einsum("tij,j->ti", R[:, b], heart[b])+T[:, b], Q[:, b], wide[:, b] if wide is not None and np.abs(wide[:, b]-1).max() > 1e-3 else None, q.seen[0] if q.soft else q.k) for b, j in enumerate(joints)]; binds = np.tile(np.eye(4), (len(joints), 1, 1)); binds[:, :3, 3] = -heart @ TURN.T; self.stage.skins.append((joints, binds)); share = shares(much); own = np.pad(own, ((0, 0), (0, 4-own.shape[1]))); share = np.pad(share, ((0, 0), (0, 4-share.shape[1]))); pieces = []
        if key_ not in self.worn:
            for m in made: s = m[6]; s = np.arange(len(p)) if s is None else s; part = self.piece((p[s], n[s], *m[2:])) if q.soft else self.piece(m); part.bones, part.weights = own[s], share[s]; part.shapes = [self.pushed(q.o.mesh.shapes[a:a+b], len(p), s) for a, b in faces]; pieces.append(part)
            self.worn[key_] = self.stage.put(key, pieces, [f"shape {i+1}" for i in range(len(faces))]), made, first
        skin = self.stage.add(key+"_skin", node, mesh=self.worn[key_][0], skin=len(self.stage.skins)-1)
        if faces:
            w = np.array([[row.get(a, 0) for a in faces] for row in q.seen[2]], "f4"); self.stage.nodes[skin].shapes = tuple(w[0])
            if np.ptp(w, axis=0).max() > 1e-4: self.clip.tracks.append((skin, "shapes", self.f[q.seen[0]], w))

    def flow(self, key, node, q, made):
        """Something that moves as no bones do, as its shape at some moments, each melting into the next."""
        k, _, _, w, full, facing_, (p, n) = q.seen; some = self.flows[q.series, q.id, q.piece]; rows = np.zeros(len(some), [("p", "f4", (len(p), 3)), ("n", "f4", (len(p), 3))]); pieces = []
        for r, j in zip(rows, some): r["p"], r["n"] = full[j]-p, unit(facing_[w[j]])-unit(n)
        for m in made:
            s = m[6]; s = np.arange(len(p)) if s is None else s; part = self.piece((p[s], unit(n)[s], *m[2:])); part.shapes = [self.pushed({"at": slice(None), "p": r["p"], "n": r["n"]}, len(p), s) for r in rows]; pieces.append(part)
        x = np.interp(k, w[some], np.arange(len(some))); much = np.maximum(0, 1-np.abs(x[:, None]-np.arange(len(some)))).astype("f4"); node = self.stage.add(key+"_flow", node, mesh=self.stage.put(key, pieces, [f"moment {i+1}" for i in range(len(some))]), shapes=tuple(much[0])); self.clip.tracks.append((node, "shapes", self.f[k], much))
        self.out.say(f"{key} moves as no bones do. {len(some)} of its moments come along, each melting into the next.")

    def pushed(self, row, many, s):
        """A shape of a face, for the points a piece was given."""
        P, N = np.zeros((2, many, 3), "f4"); P[row["at"]], N[row["at"]] = row["p"], row["n"]; P, N = P[s] @ TURN.T.astype("f4"), N[s] @ TURN.T.astype("f4"); at = np.flatnonzero((P != 0).any(1) | (N != 0).any(1)); return at, P[at], N[at]

    def plants(self, key, node, o, back, count, fixed):
        """What grows, each kind cut as finely as its nearest copy needs it."""
        r = o.records[:max(1, len(o.records)//count)].astype(float); mesh = o.mesh; whole = 0
        if not len(r): return 0
        size = self.reel.lens.dots(r[:, 3:12:4])[0]*np.linalg.norm(r[:, 2:12:4], axis=1); leafy = hasattr(mesh, "rule"); c = getattr(mesh, "corners", None); c = np.arange(len(mesh.positions)) if c is None else np.asarray(c)
        for i, a, b in ranges(r, len(c)//3) if leafy else ((np.arange(len(r)), 0, len(c)//3),):
            best = i[size[i].argmax()]; place = r[best, :12].reshape(3, 4); L = back @ square(r[i, :12].reshape(-1, 3, 4))
            if leafy: made = foliage(self.dress, key, mesh, c[3*a:3*b], r[best], place, size[best])
            else: made = self.surface(Part(o=o, soft=False, rig=False, own=key, piece="", form=(0, 0), row=r[best], W=place[None], k=np.array([0]), at=0, size=size[best]/max(np.linalg.norm(place[:, 2]), 1e-9)), None)
            whole += sum(len(q[2]) for q in made)*len(i)
            if len(i) == 1: fixed += [self.piece(m, L[0]) for m in made]
            else: self.many(key, node, [self.piece(m) for m in made], L)
        return whole


@lasting
def boned(job):
    """Bones for one thing that bends: its points at rest, some of them at every moment, and all of them at a few."""
    p, some, near, few, at, full = job; few, some, whole = few.astype(float), p[some].astype(float), p.astype(float); steps = np.unique(np.linspace(0, len(few)-1, min(len(few), 48)).astype(int)); R, T, error = fitted(some, few[steps], near, BONES); own, much = held(some, few[steps], R, T)
    share = np.zeros((R.shape[1], len(some))); np.add.at(share, (own.ravel(), np.arange(len(some)).repeat(own.shape[1])), much.ravel()); R, T = follow(some, few, share, R, T, steps); own, much = held(whole, full.astype(float), R[at], T[at]); return own, much, R, T, error


def follow(p, y, share, R, T, steps):
    """The turns of some bones at every moment, starting from those that are known nearby."""
    near = np.abs(np.arange(len(y))[:, None]-steps).argmin(1); R, T = R[near].copy(), T[near].copy()
    if len(y) > 48: return tuple(np.concatenate(v) for v in zip(*[follow(p, y[i], share, R[i], T[i], np.arange(len(i))) for i in np.array_split(np.arange(len(y)), len(y)//48+1)]))
    q = carried(p, R, T); all_ = np.einsum("bn,tbnk->tnk", share, q)
    for _ in range(3):
        for b in range(R.shape[1]):
            s = share[b]
            if s.sum() < .5: continue
            rest = all_-s[:, None]*q[:, b]; r, t = rigid(p, (y-rest)/np.maximum(s, 1e-3)[:, None], (s*s)[None]); R[:, b], T[:, b] = r[:, 0], t[:, 0]; q[:, b] = carried(p, r, t)[:, 0]; all_ = rest+s[:, None]*q[:, b]
    return R, T
