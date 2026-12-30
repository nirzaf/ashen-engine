"""A figure laid over its own pictures, each from the very camera it was found to have.

Ashen draws the figure once from every one of those cameras and holds each drawing against its picture: the outline, the
marks of the face, the light and how sharp it is. What differs is gathered into places, called by the part of the body
they lie on, the worst first. So nobody has to go looking for what is wrong, and nobody has to believe it either: every
one of them can be looked at close, the picture and the figure side by side."""
import json
import re
from colorsys import hsv_to_rgb as hsv
from copy import copy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, label, map_coordinates, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from . import lean, touch
from .around import REACH, STEPS, brim, notice, smooth
from .match import View
from .schema import Problem
from .shared import font, whole
from .crew import hands
from .threads import together

GREY = np.array([.3, .5, .2]); LEAST = {"line": .5, "light": .07, "marks": .22, "sharp": .45, "torn": .1}      # what a viewer would notice: centimetres, a share of full light, centimetres on a face, and how much of the detail
SHOWN = 6                                             # how many places an answer names


def written(here, code, pictures, found):
    """The cameras, the outlines and the marks of the face, kept beside the figure."""
    names = [n for n in pictures if n in found["views"]]; views = [found["views"][n] for n in names]; marks = {n: np.asarray(q, float).round(2).tolist() for n, q in (found.get("marks") or {}).items() if n in names}
    with whole(here/"overlay.npz") as new: np.savez_compressed(new, key=code, names=json.dumps(names), v=np.stack([v.v for v in views]), far=np.array([v.far for v in views]), mid=np.stack([v.mid for v in views]), marks=json.dumps(marks), **{f"own{i}": np.packbits(pictures[n].mask > .5, axis=1) for i, n in enumerate(names)}, size=np.array([[pictures[n].wide, pictures[n].tall] for n in names]))


class Laid:
    """Every picture with the figure drawn from the same place."""

    def __init__(self, here, name, figure):
        self.here, self.name, self.figure = here, name, figure
        with np.load(here/"overlay.npz") as z:
            self.names = json.loads(str(z["names"])); self.size = z["size"]; self.marks = {k: np.array(q) for k, q in json.loads(str(z["marks"])).items()}
            self.views = {n: View(v, float(f), m) for n, v, f, m in zip(self.names, z["v"], z["far"], z["mid"])}; self.own = {n: np.unpackbits(z[f"own{i}"], axis=1, count=int(self.size[i][0])).astype(bool) for i, n in enumerate(self.names)}

        near = {n for n, m in self.own.items() if m[-3:].any(0).mean() > .12}; self.close = near if len(near) > 2 else set(); self.head = self.close or set(self.names)      # the head is held against close pictures, the body against whole ones
        self.body = set(self.names)-self.close if len(self.names)-len(self.close) > 2 else set(self.names)

    def picture(self, n):
        w, h = self.size[self.names.index(n)]; im = ImageOps.exif_transpose(Image.open(self.here/"around"/n)).convert("RGB"); return np.asarray(im if im.size == (w, h) else im.resize((int(w), int(h)), Image.LANCZOS))

    def drawn(self, names, most=1344, other=None, clay=False, feel=None, poses=None):
        """Draw the mesh and mask from each saved camera. By default only the camera moves.
        Optional poses are keyed by picture filename in the original rest frame. Use the
        same pose on both backgrounds. feel selects one expression per frame."""
        from .figures import stage
        from .quality import resolve
        from .render import Drawing
        from .scene import Shot
        k = self.figure.height/170; keys = {"eye": [], "target": [], "fov": [], "roll": []}; back = {"horizon": [], "zenith": []}; K = len(names); at = [round(i/8, 4) for i in range(2*K)]
        for i, t in enumerate(at):
            n = names[i % K]; v = self.views[n]; w, h = self.size[self.names.index(n)]; far = v.far; mid, _ = v.line(np.array([w/2, h/2])); eye = v.mid+v.turn.T @ np.array([0, -far, 0]); d = mid-eye; d /= np.linalg.norm(d); right = np.cross(d, [0, 0, 1]); right /= np.linalg.norm(right); up = np.cross(right, d); own = v.turn[0]
            keys["eye"].append([t, (eye*k).tolist()]); keys["target"].append([t, (mid*k).tolist()]); keys["fov"].append([t, float(np.degrees(2*np.arctan(max(w, h)/2/np.exp(v.v[3])/far)))]); keys["roll"].append([t, float(np.degrees(np.arctan2(-(own @ up), own @ right)))]); [q.append([t, [0, 0, 0] if i < K else [1, 1, 1]]) for q in back.values()]
        plan = stage(self.name, self.figure, [{"life": 0, **({"face": {"feel": [[t, feel[i % K]] for i, t in enumerate(at)]}} if feel else {})}], aspect="square", duration=at[-1]+1); plan["objects"].pop("ground"); plan["camera"] = {"eye": keys["eye"][0][1], "target": keys["target"][0][1], "fov": keys["fov"][0][1]}
        if poses:
            # Keep each reference pose identical for the dark and light mask passes.
            plan["objects"]["figure_0"]["pose"] = [
                {"at": t, "pose": poses.get(names[i % K], {})} for i, t in enumerate(at)]
        plan["light"] = {"direction": [0, -.6, .7], "power": .05, "ambient": .03, "fog": 0, "clouds": 0, "horizon": [0, 0, 0], "zenith": [0, 0, 0]}; plan["tracks"] = {**{f"camera.{a}": q for a, q in keys.items()}, **{f"light.{a}": q for a, q in back.items()}}
        if clay: plan["light"].update(power=2.2, ambient=.22); plan["tracks"]["light.direction"] = [[t, (self.views[names[i % K]].turn.T @ [-.55, -.75, .6]).tolist()] for i, t in enumerate(at)]
        made = other or self.figure
        own = made.rest.worn.seen["own"][:, 0]; thin = ((own[:, 2] > 0) & (own[:, 0] != -127)).any()
        if clay: made = copy(made); made.rest = copy(made.rest); look = np.zeros_like(made.rest.surface); look[:, :3] = .5; look[:, 3] = .8; look.setflags(write=False); made.rest.surface = look; made.rest.worn = None
        mover = made.mover; rest = made.stance, mover.stance; S = int(min(most, self.size.max())); options = {"quality": "film", "subframes": 2, "shutter": 0, "samples": 4, "bloom": 0, "detail": 0}; how, settings = resolve(options, "preview", "hd", S, S, 1, 60); out = {}      # as a film shows it, or thin cloth looks darker than it will
        try:
            made.stance = mover.stance = {"turns": {}, **{k: v for k, v in (rest[0] or {}).items() if k in ("photo_hands", "finger_keys")}}      # use the open reference pose
            shot = Shot(plan); shot.meshes.update({k: made for k in shot.meshes if k.startswith("figure")})
            with Drawing(shot, how, settings, (S, S), action="preview") as draw: seen = [np.asarray(draw(t)()).copy() for t in at]
        finally: made.stance, mover.stance = rest
        most_ = .92 if thin and not clay else .43      # through thin cloth some of the backdrop shows
        def cut(i):
            n = names[i]; w, h = (int(q) for q in self.size[self.names.index(n)]); M = max(w, h); x, y = (M-w)//2, (M-h)//2; a, b = (np.asarray(Image.fromarray(q[..., :3]).resize((M, M), Image.LANCZOS))[y:y+h, x:x+w] for q in (seen[i], seen[i+K])); lit = (b.astype(int)-a).max(2); return feel[i] if feel else n, (a, lit < most_*np.percentile(lit[::4, ::4], 99.5))
        return dict(together(cut, range(K)))

    def places(self):
        """Points on the body with a name, in centimetres."""
        k = self.figure.height/170; out = {}; L = {l.name: l.joints/k for l in self.figure.limbs}; chin = self.figure.chin; most = 170 if chin is None else chin+30
        for n, q in L.items():
            side = n.split("_")[0]+" "
            if "arm" in n: out.update({side+w: p for w, p in (("shoulder", q[0]), ("upper arm", (q[0]+q[1])/2), ("elbow", q[1]), ("forearm", (q[1]+q[2])/2), ("wrist", q[2]), ("hand", q[-1]))})
            elif "leg" in n: out.update({side+w: p for w, p in (("hip", q[0]), ("thigh", (q[0]+q[1])/2), ("knee", q[1]), ("shin", (q[1]+q[2])/2), ("ankle", q[2]), ("foot", q[-1]))})
            elif n == "body": out.update({"hips": q[0], "waist": (q[0]+q[1])/2 if len(q) > 1 else q[0], "chest": q[-1]-[0, 0, 5]})
        if "head" in L and chin is not None: x, y = L["head"][-1][:2]; f = y-10; out.update({"collar": np.array([L["head"][0][0], L["head"][0][1], chin-8]), "neck": np.array([x, y-1, chin-3]), "chin": np.array([x, f, chin]), "mouth": np.array([x, f-1, chin+4]), "nose": np.array([x, f-1, chin+7]), "eyes": np.array([x, f, chin+10]), "forehead": np.array([x, f, chin+15]), "hair": np.array([x, y, chin+20]), "back of the head": np.array([x, y+9, chin+10]), "nape": np.array([x, y+6, chin+1]), **{f"{s} ear": np.array([x+z*7.5, y, chin+8.]) for s, z in (("right", -1), ("left", 1))}, **{f"{s} jaw": np.array([x+z*5.5, y-4, chin+2.5]) for s, z in (("right", -1), ("left", 1))}, "buns": np.array([x, y+4, chin+27])})
        self.above = {"neck", "chin", "mouth", "nose", "eyes", "forehead", "hair", "back of the head", "nape", "right ear", "left ear", "right jaw", "left jaw", "buns"}
        return out or {"top": np.array([0, 0, .8*most]), "middle": np.array([0, 0, .5*most]), "foot": np.array([0, 0, .1*most])}

    def called(self, n, px, spots):
        """The part of the body a place in a picture lies on: the nearest, and of two behind each other the one in front."""
        v = self.views[n]; names = list(spots); p = np.stack([spots[a] for a in names]); s = np.exp(v.v[3]); far = np.linalg.norm(v(p)-px, axis=1)/s-.25*((p-p.mean(0)) @ v.eye); return names[int(far.argmin())]

    def compared(self, n, drawn, spots):
        """What differs in one picture: numbers for the whole of it, and the places."""
        g, b = drawn; a = self.own[n]; v = self.views[n]; H = max(1, int(np.exp(v.v[3])/14)); s = float(np.exp(v.v[3]))/H; rgb = self.picture(n)[::H, ::H]/255.; g = g[::H, ::H]/255.; a, b = a[::H, ::H], b[::H, ::H]; h, w = a.shape; inn = np.zeros_like(a); e = max(3, int(.4*s)); inn[e:-e, e:-e] = True
        A, B = (distance_transform_edt(~m)-distance_transform_edt(m) for m in (a, b)); ea, eb = (m & ~binary_erosion(m) & inn for m in (a, b)); miss = np.concatenate((np.abs(B[ea]), np.abs(A[eb])))/s; fit = {"line": float(np.minimum(miss, 3).mean()) if len(miss) > 50 else 0.}; out = []
        def gathered(m, much, kind, least):
            tag, many = label(m); size = np.bincount(tag.ravel(), minlength=many+1)/s**2
            for i in np.argsort(-size[1:])[:4]+1:
                if size[i] < least: continue
                y, x = np.nonzero(tag == i); q = np.array([x.mean(), y.mean()]); place = self.called(n, q*H, spots); off = float(np.quantile(np.abs(much[y, x]), .8))
                if kind == "line" and place.split()[-1] in ("elbow", "forearm", "wrist", "hand"):      # an arm hangs a little otherwise in every picture: what it has too much on one side and too little on the other is how it is held, and no width
                    j, i_ = (slice(max(0, int(c-9*s)), int(c+9*s)) for c in q[::-1]); extra, gone = (b & ~a)[j, i_].sum(), (a & ~b)[j, i_].sum(); off *= abs(float(extra)-gone)/max(extra+gone, 1)
                    if off < LEAST["line"]: continue
                out.append(dict(kind=kind, picture=n, place=place, size=float(size[i]), off=off, sign=float(np.sign(np.median(much[y, x]))), near=[int(q[0]*H), int(q[1]*H), int(max(14*s, 2.2*max(np.ptp(x), np.ptp(y)))*H)]))
        solid_ = lambda m: gaussian_filter(m.astype(float), .3*s) > .5       # a hair is thinner than this
        more, less = solid_(b & ~a & inn), solid_(a & ~b & inn); gathered(more & (gaussian_filter((A > LEAST["line"]*s).astype(float), .2*s) > .3), A/s, "line", .25); gathered(less & (gaussian_filter((B > LEAST["line"]*s).astype(float), .2*s) > .3), -B/s, "line", .25)
        both = a & b; soft = gaussian_filter(both.astype(float), .5*s)+1e-3; ya, yb = (gaussian_filter((c @ GREY)*both, .5*s)/soft for c in (rgb, g)); d = (yb-ya); deep = both & (distance_transform_edt(both) > .5*s); fit["light"] = float(np.abs(d[both]).mean()) if both.any() else 0.
        if deep.any(): d = d-np.median(d[deep]); gathered(deep & (np.abs(d) > LEAST["light"]), d, "light", 1.5)
        fine = [np.sqrt(gaussian_filter((q-gaussian_filter(q, .25*s))**2, .8*s)) for q in (rgb @ GREY, g @ GREY)]; much = fine[1]/np.maximum(fine[0], 1e-3); inside = distance_transform_edt(both) > 1.2*s; gathered(inside & (fine[0] > .02) & (much < 1-LEAST["sharp"]), 1-much, "sharp", 4.); fit["sharp"] = float(np.clip(much[inside & (fine[0] > .012)], 0, 1.5).mean()) if (inside & (fine[0] > .012)).any() else 1.
        edge = lambda q: np.hypot(*np.gradient(gaussian_filter(q @ GREY, .1*s)))*s; torn = np.maximum(edge(g)-1.25*maximum_filter(gaussian_filter(edge(rgb), .1*s), int(1.1*s) | 1)-.05, 0)*(distance_transform_edt(both) > .6*s); torn = gaussian_filter(torn, .25*s); fit["torn"] = float(100*(torn > .025).sum()/max(both.sum(), 1))      # an edge on the figure where its picture has none near, in hundredths of all there is to see
        gathered(torn > .025, 4*torn, "torn", .12)
        return n, fit, out

    def found_on(self, im, many):
        """The marks of the face in a drawing, or None where these eyes see none."""
        from .eyes import NAMES
        faces = notice(im/255.)[1].get("faces") or []
        try: c = np.concatenate([np.asarray(faces[0]["marks"][a], float).reshape(-1, 2) for a in NAMES])
        except (IndexError, KeyError, TypeError, ValueError): return None
        return c if len(c) == many else None

    def faces(self, drawn):
        """The marks of the face as the same eyes find them in the drawing."""
        from .eyes import NAMES, PART
        out, off = [], []; words = {"contour": "jaw", "nose": "nose", "lips": "mouth", "left_eye": "eyes", "right_eye": "eyes", "left_brow": "brows", "right_brow": "brows"}
        for n, m in self.marks.items():
            if n not in drawn or -self.views[n].eye[1] < .55 or n not in self.head: continue      # from the side these eyes guess
            if (c := self.found_on(drawn[n][0], len(m))) is None: continue
            s = np.exp(self.views[n].v[3]); d = (c-m)/s; mid = np.median(d, 0); off.append(float(np.linalg.norm(d, axis=1).mean()))
            for i, a in enumerate(NAMES):
                e = d[PART == i]
                if a in words and (far := float(np.linalg.norm(e.mean(0)))) > LEAST["marks"]: q = m[PART == i].mean(0); x, y = e.mean(0).tolist(); out.append(dict(kind="marks", picture=n, place=words[a], size=9., off=far, sign=1., way=" and ".join([f"{abs(y):.1f} cm too {'low' if y > 0 else 'high'}"]*(abs(y) > .12)+[f"{abs(x):.1f} cm too far {'right' if x > 0 else 'left'} in the picture"]*(abs(x) > .12)), near=[int(q[0]), int(q[1]), int(14*s)]))
        return out, float(np.mean(off)) if off else None

    def lit(self, rounds=5):
        """The light along its outline, put right by what is seen: drawn, held against the pictures step by step in from the edge, and corrected. The new table, or None where nothing glows or it was right."""
        made = self.figure
        if not made.coat.rings[1]: return None
        even = made.coat.even; first = even[-3*STEPS:].reshape(3, STEPS, 4).copy(); now = first; most = first[0, :3, 3]; bare = lambda c: -most*np.log(1-np.minimum(c/most, .97)); light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)
        level = [n for n in self.names if not n.startswith("over-") and abs(self.views[n].turn[1][2]) < .3]; some = [[n for n in level if (n in self.close) == near] for near in (True, False)]; some = [[q[i] for i in np.unique(np.linspace(0, len(q)-1, min(4, len(q))).round().astype(int))] for q in some]
        def along(n, im, on):
            """What a picture shows at every step in from an outline."""
            deep = (STEPS-1)*np.sqrt(np.maximum(brim(im/255., on, np.exp(self.views[n].v[3])), 0)/REACH); on = deep > 0; c = light(im/255.); out = np.full((STEPS, 3), np.nan)
            for k in range(1, STEPS):
                m = on & (np.abs(deep-k) < .5)
                if m.sum() > 300: out[k] = np.median(c[m], 0)
            return out
        real = {n: along(n, self.picture(n), self.own[n]) for q in some for n in q}; best = None
        for r in range(rounds+1):
            made.coat.even = np.concatenate((even[:-3*STEPS], now.reshape(-1, 4))).astype(even.dtype); seen = self.drawn([n for q in some for n in q]); off = [[(real[n], along(n, *seen[n])) for n in q] for q in some]
            miss = float(np.nanmean([np.abs(a-b)[2:-2] for q in off for a, b in q]))
            if best is None or miss < best[0]: best = miss, now
            if r == rounds: break
            now = now.copy()
            for near, tables in ((0, (2,)), (1, (1, 0))):              # a head is mostly skin and hair, a body mostly cloth
                if not off[near]: continue
                add = np.stack([np.nan_to_num(np.nanmean([bare(np.clip(q[i], 0, .97)) for q in off[near]], 0)) if np.isfinite([q[i] for q in off[near]]).any() else np.zeros((STEPS, 3)) for i in (0, 1)]); add = add[0]-add[1]; add -= add[-1]*np.linspace(0, 1, STEPS)[:, None]**2; add[0] = add[1]
                for j in tables: t = gaussian_filter(np.maximum(0, now[j, :, :3]+.8*add), (.5, 0), mode="nearest"); top = int(t.sum(1)[:5].argmax()); q = t[top:]; t[top:] = .5*(np.minimum.accumulate(q)+np.maximum.accumulate(q[::-1])[::-1]); now[j, :, :3] = t      # light only ever fades on its way in
        made.coat.even = self.figure.coat.even = np.concatenate((even[:-3*STEPS], best[1].reshape(-1, 4))).astype(even.dtype); return None if best[1] is first else made.coat.even

    def rimmed(self, rounds=2):
        """How strong the light along the outline is at every spot, put right by what is seen. A pale boot shines far more along its edge than the dark cloth over it. In steps of 32 for twice as much, or None where nothing glows."""
        made = self.figure
        if not made.coat.rings[1]: return None
        own = made.rest.worn.seen["own"][:, 0]; ears = (own[:, 0] == -127) & (own[:, 3] == 4); own[:, 3] = 0; k = np.float32(170/self.figure.height); p, n = made.rest.positions*k, made.rest.normals; even = made.coat.even; most = even[-3*STEPS:-3*STEPS+3, 3].astype("f4"); names = [a for a in self.names if not a.startswith("over-")]; light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); bare = lambda c: -most*np.log(1-np.minimum(c/most, .97))
        dark = even.copy(); dark[-3*STEPS:, :3] = 0; made.coat.even = dark; plain = self.drawn(names); made.coat.even = even; much = np.zeros(len(p), "f4")
        some = np.arange(0, len(p), 6); far, at = cKDTree(np.c_[p[some], 1.5*n[some]]).query(np.c_[p, 1.5*n], 4, workers=hands())
        parts = self.hanging()
        for r in range(rounds):
            seen = self.drawn(names)
            def told(a):
                v = self.views[a]; s = np.exp(v.v[3]); g, b = seen[a]; H = max(1, int(.1*s)); mine, his = (brim(c/255., m, s)[::H, ::H] for c, m in ((self.picture(a), self.own[a]), (g, b))); rim = (np.minimum(mine, his) > .12) & (np.maximum(mine, his) < 1.4) & (np.abs(mine-his) < .5); q, g, o = (bare(light(c[::H, ::H]/255.)) for c in (self.picture(a), g, plain[a][0])); want, has = (gaussian_filter(np.where(rim, np.maximum(c-o, 0).sum(2), 0), .5*s/H) for c in (q, g)); u = v(p); square = -(n @ v.turn[1]); d = (p-v.mid) @ v.turn[1]; h, w = self.own[a].shape; i = np.flatnonzero((square > -.1) & (square < .85) & (u > 1).all(1) & (u < [w-2, h-2]).all(1)); c = max(1., .4*s); cell = (u[i]/c).astype(int); wide = int(w/c)+1; cell = cell[:, 1]*wide+cell[:, 0]; front = np.full(wide*(int(h/c)+1), 1e9); np.minimum.at(front, cell, d[i]); i = i[d[i] < front[cell]+1.5]; at_ = [u[i, 1]/H-.5, u[i, 0]/H-.5]; return i, *(map_coordinates(m, at_, order=1, mode="nearest") for m in (want, has))
            up, down = np.zeros(len(p), "f4"), np.zeros(len(p), "f4")
            for i, a, b in together(told, names): up[i] += a; down[i] += b
            a, b = up[some], down[some]; tree_ = cKDTree(np.c_[p[some], 1.5*n[some]]); d, j = tree_.query(np.c_[p[some], 1.5*n[some]], 48, workers=hands()); w = np.exp(-(d/1.2)**2)
            step = np.log2(((a[j]*w).sum(1)+.02)/((b[j]*w).sum(1)+.02)); w = np.exp(-(far/.6)**2)+1e-6; much = np.clip(much+self.evenly(parts, np.minimum(up, down)+1e-6, (step[at]*w).sum(1)/w.sum(1)), -2, 1.25); own[:, 3] = np.round(32*much)
        if ears.any(): i = np.flatnonzero(own[:, 0] != -127); near = 1-smooth(1.5, 3, cKDTree(p[ears]).query(p[i], distance_upper_bound=4)[0].clip(0, 9)); own[i, 3] = np.round(own[i, 3]*(1-near)+np.minimum(own[i, 3], -16)*near)      # an ear hides the hair round it, so what is learned there is not the hair's, and a fold above an ear would shine out
        return own[:, 3].copy()

    def hanging(self):
        """The forearms and the hands, each with how much of every spot is of it. No two pictures have an arm hang in one place, so what lies under a spot of it in a picture is as often its sleeve or its edge, and no light of that very spot."""
        f = self.figure; w, bone = f.bind["weight"]/65535., f.bind["bone"]; alone = (f.rest.worn.seen["own"][:, 2:, 0] == -127).all(1) if f.rest.worn.seen["own"].shape[1] > 2 else np.zeros(len(w), bool); out = []
        for l in f.limbs:
            if "arm" not in l.name: continue
            a, b = f.start[f.named[l.name]]+1, f.start[f.named[l.name]+1]; much = (w*((bone >= a) & (bone < b))).sum(1)
            for m in (np.where(alone, 0, much), np.where(alone, much, 0)):
                i = np.flatnonzero(m > 0)
                if len(i): out.append((i, m[i].astype("f4")))
        return out

    @staticmethod
    def evenly(parts, much, step):
        """One step for all of a part, the one its pictures ask for on the whole."""
        flat = step.ndim == 1; step = step[:, None] if flat else step
        for i, w in parts: c = much[i]*w; step[i] += w[:, None]*((step[i]*c[:, None]).sum(0)/max(float(c.sum()), 1e-6)-step[i])
        return step[:, 0] if flat else step

    def crisped(self):
        """How much the detail of the pictures has to be raised for the figure to show as much of it as they do, for what a spot wears was mostly taken from another side."""
        coat = self.figure.coat; level = [n for n in self.names if not n.startswith("over-") and abs(self.views[n].turn[1][2]) < .3]; names = [q[i] for near in (True, False) if (q := [n for n in level if (n in self.close) == near]) for i in np.unique(np.linspace(0, len(q)-1, min(3, len(q))).round().astype(int))]
        def kept_(much):
            coat.rings[3] = round(1000*much); drawn = self.drawn(names)
            def told(n):
                s = np.exp(self.views[n].v[3]); g, b = drawn[n]; m = distance_transform_edt(self.own[n] & b) > 1.5*s; fine = [np.std((gaussian_filter(c, .15*s)-gaussian_filter(c, .7*s))[m]) for c in (self.picture(n) @ GREY, g @ GREY)] if m.sum() > 500 else [1, 1]; return np.log(fine[1]/max(fine[0], 1e-3))
            return float(np.mean(together(told, names)))
        a, b = 0., .4; has, now = kept_(a), kept_(b); much = float(np.clip(b*(np.log(.9)-has)/max(now-has, 1e-3), 0, .6)); coat.rings[3] = round(1000*much); self.figure.coat.rings[3] = coat.rings[3]; self.kept = round(float(np.exp(has)), 2), round(float(np.exp(now)), 2); return much

    def shining(self, made, p, n, names, fine_=.5, reach=1.1):
        """How a figure's light is held against its pictures: which of it is thin cloth, a way to ask one picture and its drawing which spots they tell of, how surely and how much lighter or darker each has to be, and a way to spread that over patches."""
        light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); own_ = made.rest.worn.seen["own"][:, 0]; thin, cut = own_[:, 2] > 0, own_[:, 0] > 0
        def spots(a):
            """Which places a picture shows, where, and how squarely. Thin cloth hides nothing, and counts where nothing lies behind it. The cut side of a collar is in none."""
            v = self.views[a]; s = np.exp(v.v[3]); h, w = self.own[a].shape; u = v(p); d = (p-v.mid) @ v.turn[1]; square = np.where(cut, 0, -(n @ v.turn[1])); i = np.flatnonzero((square > .25) & (u > 1).all(1) & (u < [w-2, h-2]).all(1)); c = max(1., .3*s); cell = (u[i]/c).astype(int); wide = int(w/c)+1; at = cell[:, 1]*wide+cell[:, 0]; front = np.full(wide*(int(h/c)+1), 1e9); under = ~thin[i]; np.minimum.at(front, at[under], d[i][under]); ahead = minimum_filter(front.reshape(-1, wide), 2*int(np.ceil(1.2*s/c))+1).ravel(); keep = np.where(under, (d[i] < front[at]+.5) & (d[i] < ahead[at]+3.5), front[at] > 1e8); i = i[keep]; return i, u[i].astype("f4"), square[i]      # right beside an arm nobody can tell whose light it is
        where = dict(zip(names, together(spots, names))); seen_ = made.rest.worn.seen; share = seen_["face"].astype("f4"); share /= np.maximum(share.sum(1, keepdims=True), 1); alone, whose = seen_["own"][:, 0, 1]/127*smooth(.7, .95, share.max(1)), share.argmax(1); wears = {a: j for j, a in enumerate(self.wears())}      # a nose stands out so far that no two pictures have its sides in one place, so in a face what one alone paints is lit as that one shows it
        # light lies on a surface in broad patches, so spots that lie together and face one way change together
        at_ = np.c_[p, 2.*n]; cell = np.unique(np.floor(np.c_[p/fine_, 1.5*n, thin]).astype(int), axis=0, return_inverse=True)[1].ravel(); many_ = np.bincount(cell); mid = np.stack([np.bincount(cell, at_[:, j])/many_ for j in range(6)], 1); tree = cKDTree(mid); d, near = tree.query(mid, 40, workers=hands()); wide = np.exp(-(d/reach)**2); d, to = tree.query(at_, 6, workers=hands()); fine = 1/(d+.15)**2; fine /= fine.sum(1, keepdims=True)
        def patch(much, step, solve=lambda V, w, all_: V/np.maximum(w, 1e-6)[:, None]*np.clip(w/all_/.3, 0, 1)[:, None]):
            """Broad patches of what single spots say, and from them every spot again."""
            W = np.bincount(cell, much); V = np.stack([np.bincount(cell, much*step[:, j]) for j in range(step.shape[1])], 1); V = solve((V[near]*wide[..., None]).sum(1), (W[near]*wide).sum(1), (many_[near]*wide).sum(1)); return (V[to]*fine[..., None]).sum(1).astype("f4")
        def told(a, seen):      # what is three times as bright or as dark is another thing, as a shirt beside a bare shoulder, and no light
            s = np.exp(self.views[a].v[3]); g, b = seen; H = max(1, int(.12*s)); q, g = light(self.picture(a)[::H, ::H]/255.), light(g[::H, ::H]/255.); both = (self.own[a] & b)[::H, ::H]; s = s/H; deep = distance_transform_edt(both) > .9*s; fine_ = [gaussian_filter(c.mean(2), .1*s)+.004 for c in (q, g)]; deep = deep & (np.abs(np.log(fine_[0]/fine_[1])) < 1); soft = lambda c: gaussian_filter(c*deep, .55*s); many = soft(np.ones(deep.shape, "f4")); step = np.stack([np.log((soft(q[..., j])+.004*many+1e-6)/(soft(g[..., j])+.004*many+1e-6)) for j in range(3)], -1); i, u, square = where[a]; at = [u[:, 1]/H-.5, u[:, 0]/H-.5]
            return i, np.where(whose[i] == wears.get(a, -1), 1, 1-alone[i])*square**2*np.clip(map_coordinates(many, at, order=1, mode="nearest")*2, 0, 1), np.stack([map_coordinates(step[..., j], at, order=1, mode="nearest") for j in range(3)], 1)
        return thin, told, patch

    def swung(self, rounds=4, ridge=.05, reach=.95, fine=.45):
        """How the light of every spot goes with the side it is seen from. A throat lies in the shadow of the jaw from the side and is lit from the front, and one light for both is wrong twice. What it wears then, or None where that brings nothing."""
        made = self.figure; seen = made.rest.worn.seen; k = np.float32(170/self.figure.height); p, n = made.rest.positions*k, made.rest.normals; names = [a for a in self.names if not a.startswith("over-") and abs(self.views[a].turn[1][2]) < .5]
        if len(names) < 6 or seen.shape[1] < 2: return None
        _, told, patch = self.shining(made, p, n, names, fine, reach); parts = self.hanging(); ways = {}; held = seen["own"][:, 1].copy(); was = getattr(made.coat, "swing", 0); K = 5; up = np.triu_indices(K); swing = np.zeros((len(p), 4), "f4"); best = None; tint = 64*(1+256+65536)
        for a in names: e = -self.views[a].turn[1][:2]; e = e/np.linalg.norm(e); ways[a] = np.array([1, e[0], e[1], e[0]**2-e[1]**2, 2*e[0]*e[1]])
        def solve(V, w, all_):
            A = np.zeros((len(V), K, K)); A[:, up[0], up[1]] = V[:, :len(up[0])]; A = np.maximum(A, A.transpose(0, 2, 1))+np.minimum(A, A.transpose(0, 2, 1))*(1-np.eye(K)); sure = A[:, 0, 0].copy(); A[:, range(K), range(K)] += ridge*np.r_[.3, 1, 1, 1, 1]*sure[:, None]+.002*w[:, None]+1e-6; return np.linalg.solve(A, V[:, len(up[0]):, None])[:, 1:, 0]
        for r in range(rounds+1):
            seen["own"][:, 1] = np.round(127*np.clip(swing, -1, 1)); made.coat.swing = tint; drawn = self.drawn(names); sums = np.zeros((len(p), len(up[0])+K), "f4"); much, off, along = np.zeros(len(p), "f4"), 0., np.zeros(4)
            for a, (i, w, step) in zip(names, together(lambda a: told(a, drawn[a]), names)):
                three = np.clip(step, -1.2, 1.2); step = three.mean(1); along += [*(w*step) @ three, (w*step) @ step]; f = ways[a]; much[i] += w; off += float((w*np.abs(step)).sum()); sums[i] += w[:, None]*np.concatenate((np.tile(np.outer(f, f)[up], (len(i), 1)), step[:, None]*f), 1)
            off /= max(float(much.sum()), 1e-6); tint = tint if r else int(np.round(64*np.clip(along[:3]/max(along[3], 1e-6), .3, 2)) @ [1, 256, 65536])
            if best is None or off < best[0]-1e-4: best = off, swing.copy()
            if r == 0: first = off
            if r == rounds: break
            swing = np.clip(swing+patch(np.ones(len(p), "f4"), sums, solve), -1, 1)
            for i, w in parts: swing[i] *= 1-w[:, None]
        whole_ = np.flatnonzero((seen["own"][:, 0, 0] != -127) & (np.abs(best[1]).max(1) > 0)) if best[0] < first else ()      # over a slight crease, as beside hair on a forehead, light goes on: a step there is a line nobody drew
        if len(whole_) > 1000:
            q = p[whole_]; cell, back = np.unique(np.floor(np.c_[q/.3, n[whole_]*.8+.5]).astype(int), axis=0, return_inverse=True); back = back.ravel(); many = np.bincount(back); mean = lambda v: np.stack([np.bincount(back, v[:, j])/many for j in range(v.shape[1])], 1); mid, face, had = mean(q), mean(n[whole_]), mean(best[1][whole_]); d, j = cKDTree(mid).query(mid, 60, distance_upper_bound=2.2, workers=hands()); on = np.isfinite(d); j = np.where(on, j, 0); w = np.where(on, np.exp(-(np.where(on, d, 9)/.9)**2), 0)*many[j]*smooth(.2, .7, (face[j]*face[:, None]).sum(2)); w[:, 0] = np.maximum(w[:, 0], 1e-6); calm = had
            for _ in range(2): calm = (calm[j]*w[..., None]).sum(1)/w.sum(1, keepdims=True)
            d, j = cKDTree(mid).query(q, 8, workers=hands()); w = np.exp(-(d/.35)**2)*np.maximum((face[j]*n[whole_][:, None]).sum(2), 0)+1e-9; best[1][whole_] = np.clip((calm[j]*w[..., None]).sum(1)/w.sum(1, keepdims=True), -1, 1)
        self.swings = round(first, 4), round(best[0], 4); good = best[0] < first
        seen["own"][:, 1] = np.round(127*best[1]) if good else held; made.coat.swing = self.figure.coat.swing = tint if good else was; return (seen["own"][:, 1].copy(), tint) if good else None

    def relit(self, rounds=3):
        """How light and what colour every spot is, put right by what is seen: the figure is drawn from every camera and held against its picture, and a throat that came out as light as the face over it gets its own shade back. What it wears and its colours, or None where nothing is off."""
        made = self.figure; seen, look = made.rest.worn.seen, made.rest.surface; k = np.float32(170/self.figure.height); p, n = made.rest.positions*k, made.rest.normals; names = [a for a in self.names if not a.startswith("over-")]; light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4")
        first = seen["see"].copy(), look[:, :3].copy(); see, tone = seen["see"].astype("f4"), first[1].copy(); best = None; self.off = []; hue, bright = np.zeros((len(p), 3), "f4"), np.zeros((len(p), 1), "f4")
        thin, told, patch = self.shining(made, p, n, names); parts = self.hanging()
        for r in range(rounds+1):
            drawn = self.drawn(names)
            total, much, apart = np.zeros((len(p), 3), "f4"), np.zeros(len(p), "f4"), np.zeros(len(p), "f4")
            for i, w, step in together(lambda a: told(a, drawn[a]), names): step = np.clip(step, -1.2, 1.2); total[i] += w[:, None]*step; much[i] += w; apart[i] += w*step.mean(1)**2
            step = total/np.maximum(much, 1e-3)[:, None]*np.clip(much/.6, 0, 1)[:, None]; off = float(np.abs(step[much > .6]).mean()); self.off.append(round(off, 3))
            if best is None or off < best[0]: best = off, seen["see"].copy(), look[:, :3].copy()
            if r == rounds: break
            mean = total.mean(1)/np.maximum(much, 1e-3); apart = np.maximum(apart/np.maximum(much, 1e-3)-mean**2, 0); step *= (mean**2+.002)[:, None]/(mean**2+.002+2*apart)[:, None]      # no two pictures have the feet in one spot, and where they do not agree what is painted stays
            step = self.evenly(parts, np.minimum(much, 1.), patch(np.minimum(much, 1.), step)); step[thin] = step[thin].mean(1, keepdims=True); step = .7*np.clip(step, -.5, .5);      # cloth has the backdrop in it, whose color is not its own
            mean = step.mean(1, keepdims=True); hue = np.clip(hue+step-mean, -.2, .2)      # in what is nearly black a trace of another color would grow into a stain
            see = np.clip(see*np.exp(mean), 0, 255); bright = bright+mean; tone = first[1]*np.exp(bright+hue); tone /= np.maximum(tone.max(1, keepdims=True)/.97, 1); self.put(made, see, tone)
        self.put(made, best[1], best[2]); return None if best[0] >= self.off[0] else (best[1], best[2])

    def put(self, made, see, tone):
        """What a figure wears, changed in place. The last bit of how light a spot is tells whether a raised arm pulls it out of the armpit, and stays."""
        from . import figures
        held = made.rest.worn.seen["see"]; made.rest.worn.seen["see"] = np.clip(np.round(see/2)*2, 0, 254).astype("u1") | held & 1; look = made.rest.surface; was = look.flags.writeable; look.setflags(write=True); look[:, :3] = tone; look.setflags(write=was)

    def leans(self):
        """What is left between the outline of the figure and that of every picture, kept as how the figure leans when it is looked at from there."""
        f = self.figure; k = f.height/170; f.lean = None; names = [n for n in self.names if not n.startswith(touch.START)]; seen = self.drawn(names, 1100); p, n = f.rest.positions/k, f.rest.normals; arms = np.zeros(f.start[-1]+1, bool)
        for l in f.limbs:
            if "arm" in l.name: i = f.named[l.name]; arms[f.start[i]:f.start[i+1]] = True
        arms = arms[np.minimum(f.bind["bone"][:, 0], f.start[-1])]; bare = lambda name: bool(re.search(r"bare|no.?arms", name, re.I)); own = np.flatnonzero(arms); grid, shift, tale = lean.fitted(p, n, {a: (self.views[a], self.own[a], seen[a][1], self.picture(a), seen[a][0]) for a in names}, lambda name: own if bare(name) else own[:0], firm={a: (c, m) for a, m in self.marks.items() if a in seen and a in self.head and -self.views[a].eye[1] > .55 and (c := self.found_on(seen[a][0], len(m))) is not None})
        if len(shift) < 3: return None
        names = list(shift); at = grid.at; chin = f.chin if self.close and f.chin is not None else 999.; high = np.clip((at[:, 2]-chin+10)/6, 0, 1); limb = arms[cKDTree(p[::9]).query(at, workers=hands())[1]*9]
        counts = np.stack([high if a in self.close else (1-high)*(~limb if bare(a) else 1) for a in names]); d = dict(low=grid.low, n=grid.n, on=grid.on, counts=counts.astype("f4"), side=(side := np.stack([self.views[a].eye for a in names])), shift=lean.shared(np.stack([shift[a] for a in names]), counts, side).astype("f4"))
        with whole(self.here/"lean.npz") as new: np.savez_compressed(new, names=json.dumps(names), **d)
        f.lean = lean.Lean(d, f); return tale

    def judged(self):
        """The places, worst first, each with where it shows most, and the numbers for the whole."""
        some = self.names; self.last = drawn = self.drawn(some); spots = self.places(); each = together(lambda n: self.compared(n, drawn[n], spots), some); marks, off = self.faces(drawn); every = [q for n, _, o in each for q in o if n in (self.head if q["place"] in self.above else self.body)]+marks; told = {}
        for q in every: told.setdefault((q["kind"], q["place"], q["sign"]), []).append(q)
        weigh = lambda q: q["off"]/LEAST[q["kind"]]*min(3., q["size"]**.5); worth = {"line": 1., "marks": 1.6, "light": .7, "sharp": .5, "torn": 1.6}; face = {"chin", "mouth", "nose", "eyes", "brows", "jaw", "right jaw", "left jaw", "forehead"}
        out = []
        for (kind, place, sign), q in told.items():
            top = max(q, key=weigh); each_ = {}; [each_.__setitem__(a["picture"], max(weigh(a), each_.get(a["picture"], 0))) for a in q]; many = len([n for n in self.marks if n in self.head and -self.views[n].eye[1] > .55] if kind == "marks" else self.head if place in self.above else self.body); value = worth[kind]*sum(min(a, 6) for a in each_.values())/max(3, many)*(1.6 if place in face else 1.);      # one picture alone may show something else than the rest
            top = sorted((a for a in q if weigh(a) >= .999*each_[a["picture"]]), key=weigh)[len(each_)//2]; off_, stem = top["off"], Path(top["picture"]).stem
            says = {"line": f"{off_:.1f} cm too {'wide' if sign > 0 else 'thin'}", "light": f"too {'light' if sign > 0 else 'dark'}", "marks": top.get("way") or f"{off_:.1f} cm off", "sharp": "smeared, the picture is sharper", "torn": "a tear or an edge that is not in the picture"}[kind]
            out.append((value, dict(place=place, what=says, picture=top["picture"], pictures=len({a["picture"] for a in q}), near=f"{stem} {place}", at=top["near"])))
        fit = {k: round(float(np.mean([f[k] for _, f, _ in each])), 3) for k in ("line", "light", "sharp", "torn")}
        if off is not None: fit["face"] = round(off, 3)
        self.each = {n: f for n, f, _ in each}; self.found = [q for _, q in sorted(out, key=lambda q: -q[0])]; return self.found[:SHOWN], fit

    def tile(self, n, box, wide, drawn=None):
        """One place four times: the picture, the figure, half and half, and both outlines."""
        g, b = (drawn or self.last)[n]; a = self.picture(n); x, y, w = box; r = w/2; high = int(wide*1.); H, W = a.shape[:2]; half = a.copy(); c = int(np.clip(x, 0, W)); half[:, c:] = g[:, c:]; line = a//3+30; t = max(1, int(w/420))
        for m, col in ((self.own[n], (255, 220, 0)), (b, (255, 40, 40))): e = m & ~binary_erosion(m, iterations=t); line[e] = col
        row = Image.new("RGB", (4*wide, high)); [row.paste(Image.fromarray(q).crop((int(x-r), int(y-r), int(x+r), int(y+r))).resize((wide-4, high-4), Image.LANCZOS), (i*wide+2, 2)) for i, q in enumerate((a, g, half, line))]; d = ImageDraw.Draw(row)
        for i, word in enumerate((Path(n).stem[:34], "the figure", "half and half", "yellow: picture, red: figure")): d.text((i*wide+10, high-12), word, font=font(max(15, wide//32), word), fill="white", stroke_width=3, stroke_fill="black", anchor="lb")
        return row

    def page(self, out, wide=480):
        """The worst places under each other, with their words."""
        rows = []
        for i, q in enumerate(out):
            row = self.tile(q["picture"], q["at"], wide); word = f"{i+1}. {q['place']}: {q['what']}"; ImageDraw.Draw(row).text((10, 10), word, font=font(24, word), fill=(255, 225, 120), stroke_width=3, stroke_fill="black", anchor="la"); rows.append(row)
        page = Image.new("RGB", (4*wide, sum(r.height for r in rows) or 40)); y = 0
        for r in rows: page.paste(r, (0, y)); y += r.height
        return page

    def was(self):
        """The figure before the last change, or None."""
        from .sides import kept
        old = self.here/"before"
        if not (old/"worn.npz").is_file(): return None
        with np.load(old/"worn.npz") as z: return kept(old, z, json.loads((self.here/"reading.json").read_text()))

    def painted(self, n, box, many=640):
        """Which picture every spot of a place wears, each in a color of its own, and how much of the place each has."""
        v = self.views[n]; k = self.figure.height/170; p, f = self.figure.rest.positions/k, self.figure.rest.worn.seen["face"]; x, y, w = box; u = (v(p)-[x-w/2, y-w/2])/w; i = np.flatnonzero((u > 0).all(1) & (u < 1).all(1) & (self.figure.rest.normals @ v.turn[1] < 0)); cells = 100; at = (u[i]*cells).astype(int); at = at[:, 1]*cells+at[:, 0]; depth = (p[i]-v.mid) @ v.turn[1]; front = np.full(cells*cells, 1e9); np.minimum.at(front, at, depth); near_ = minimum_filter(front.reshape(cells, cells), 5).ravel(); i = i[depth < near_[at]+1.2]; best = np.where(f[i].max(1) > 60, f[i].argmax(1), -1)
        g = (np.stack(np.meshgrid(np.arange(cells), np.arange(cells)), -1).reshape(-1, 2)+.5)/cells; d, j = cKDTree(u[i]).query(g); who = np.where(d < 2.5/cells, best[j], -2).reshape(cells, cells); names = self.wears(); tint = lambda a: (200, 200, 200) if a == -1 else tuple(int(255*c) for c in hsv(a*.381966 % 1, .65, .95)); seen, count = np.unique(who[who > -2], return_counts=True); order = seen[np.argsort(-count)]; im = np.zeros((cells, cells, 3), "u1")
        for a in seen: im[who == a] = tint(a)
        im = Image.fromarray(im).resize((many-4, many-4), Image.NEAREST); d = ImageDraw.Draw(im); called = lambda a: "no picture" if a == -1 else names[a]; much = {a: float(count[seen == a][0]/max(count.sum(), 1)) for a in order}; share = {n: round(sum(much[a] for a in order if called(a) == n), 2) for n in dict.fromkeys(map(called, order))}
        for r, a in enumerate(order[:7]): word = f"{much[a]*100:.0f}% {called(a).split('.')[0][:34]}"; d.text((10, 10+24*r), word, font=font(18, word), fill=tint(a), stroke_width=3, stroke_fill="black", anchor="la")
        return im, share

    def wears(self):
        """The names of the pictures a figure wears, as its coat numbers them."""
        if getattr(self.figure, "wears", None): return self.figure.wears
        sides = {n: np.degrees(np.arctan2(self.views[n].turn[1][0], self.views[n].turn[1][1])) for n in self.names}; way = min((1, -1), key=lambda w: sum(min(abs((w*b-a+180) % 360-180) for b in sides.values()) for a, *_ in self.figure.coat.start)); sides = {n: way*a for n, a in sides.items()}; return [min(sides, key=lambda n: abs((sides[n]-a+180) % 360-180)+20*abs(np.exp(self.views[n].v[3])/s-1)) for a, s, *_ in self.figure.coat.start]

    def taken_apart(self, n, box, top):
        """Under a place and its outlines: its shape without paint, the figure before with its own, and which picture painted what."""
        x, y, w = box; old = self.was(); wide = 640; tiles = [("its shape, no paint", self.drawn([n], 2048, clay=True)[n][0])]
        if old is not None: tiles += [("the figure before", self.drawn([n], 2048, old)[n][0]), ("its shape before", self.drawn([n], 2048, old, True)[n][0])]
        row = Image.new("RGB", (4*wide, wide)); d = ImageDraw.Draw(row); im, self.share = self.painted(n, box); row.paste(im, (3*wide+2, 2)); d.text((3*wide+10, wide-12), "which picture painted it", font=font(20), fill="white", stroke_width=3, stroke_fill="black", anchor="lb")
        for i, (word, a) in enumerate(tiles): row.paste(Image.fromarray(a).crop((int(x-w/2), int(y-w/2), int(x+w/2), int(y+w/2))).resize((wide-4, wide-4), Image.LANCZOS), (i*wide+2, 2)); d.text((i*wide+10, wide-12), word, font=font(20), fill="white", stroke_width=3, stroke_fill="black", anchor="lb")
        page = Image.new("RGB", (4*wide, 2*wide)); page.paste(top, (0, 0)); page.paste(row, (0, wide)); return page

    def shows(self, n, spots, reach=5.):
        """The places a picture shows, with nothing much before them and not cut off by its edge."""
        v = self.views[n]; k = self.figure.height/170; p = self.figure.rest.positions[::3]/k; u = v(p)/np.exp(v.v[3])/.6; c = np.floor(u-u.min(0)).astype(int); wide = c[:, 0].max()+1; at = c[:, 1]*wide+c[:, 0]; deep = (p-v.mid) @ v.turn[1]; front = np.full(at.max()+1, 1e9); np.minimum.at(front, at, deep); clear = deep < front[at]+1.5; toward = self.figure.rest.normals[::3] @ v.eye > .3; tree = cKDTree(p); w, h = self.size[self.names.index(n)]; out = []
        for a, q in spots.items():
            i = np.array(tree.query_ball_point(q, reach), int); i = i[toward[i]] if len(i) else i; x, y = v(q); r = reach*np.exp(v.v[3])
            if len(i) > 40 and clear[i].mean() > .6 and -.2*r < x < w+.2*r and r < y+.6*r and y+.6*r < h: out.append(a)
        return out

    def apart(self, n, box, dots=88):
        """How unlike a place looks on its picture and on the figure: 0 for the same, 1 for nothing in common. A little out of place is no difference, and neither is a little lighter."""
        x, y, w = box; crop = lambda q: np.asarray(Image.fromarray(q).crop((int(x-w/2), int(y-w/2), int(x+w/2), int(y+w/2))).resize((dots, dots), Image.BOX), "f4")/255; g, b = self.last[n]; a, g = (gaussian_filter((crop(q) @ GREY)*(m := crop(o.astype("u1")*255)), .8)+.25*m for q, o in ((self.picture(n), self.own[n]), (g, b))); a, g = (q-gaussian_filter(q, 14) for q in (a, g)); r = 7; mid = a[r:-r, r:-r]; best = 9.
        for i in range(-r, r+1):
            for j in range(-r, r+1): q = g[r+i:dots-r+i, r+j:dots-r+j]; best = min(best, float(((mid-q)**2).mean()/((mid**2).mean()+(q**2).mean()+.0008)))
        return best

    def everything(self, wide=320, across=6, most=36):
        """Every part of the body on every picture that shows it, beside the same of the figure and its bare shape, the least alike first. Paint hides a crooked arm."""
        spots = self.places(); some = self.names; self.last = self.drawn(some); box = lambda n, a: [*(int(q) for q in self.views[n](spots[a])), int((14 if a in self.above else 20)*np.exp(self.views[n].v[3]))]; every = [(n, a, box(n, a)) for n, them in zip(some, together(lambda n: self.shows(n, spots), some)) for a in them if n in (self.head if a in self.above else self.body) and not (re.search(r"bare|no.?arms", n.lower()) and a.split()[-1] in ("shoulder", "arm", "elbow", "forearm", "wrist", "hand"))]
        far = together(lambda q: self.apart(q[0], q[2]), every); self.ranked = sorted(((round(f, 3), *q) for f, q in zip(far, every)), key=lambda q: -q[0]); some = self.ranked[:most]; clay = self.drawn(list(dict.fromkeys(n for _, n, *_ in some)), clay=True); page = Image.new("RGB", (across*wide, wide*-(-3*len(some)//across))); d = ImageDraw.Draw(page)
        for i, (f, n, a, (x, y, w)) in enumerate(some):
            for j, q in enumerate((self.picture(n), self.last[n][0], clay[n][0])): at = ((3*i+j) % across*wide, (3*i+j)//across*wide); page.paste(Image.fromarray(q).crop((int(x-w/2), int(y-w/2), int(x+w/2), int(y+w/2))).resize((wide-(4 if j == 2 else 0), wide-4), Image.LANCZOS), at); word = (f"{i+1}. {a} {f:.2f}", Path(n).stem[:22], "its shape")[j]; d.text((at[0]+8, at[1]+6), word, font=font(18, word), fill=(255, 225, 120), stroke_width=3, stroke_fill="black", anchor="la")
        return page, list(dict.fromkeys(n for _, n, *_ in some))

    def closer(self, near):
        """A place by name, in one picture or in those that see it best, as large as the page allows."""
        if str(near).lower().strip() in ("everything", "all"): return self.everything()
        spots = self.places(); words = str(near).lower().strip(); more = {m: q for m, q in {"face": ("eyes", "chin"), "head": ("hair", "chin"), "brows": ("eyes", "eyes"), "jaw": ("left jaw", "right jaw")}.items() if all(a in spots for a in q)}; stems = {Path(n).stem.lower(): n for n in self.names}; one = next((stems[s] for s in sorted(stems, key=len, reverse=True) if words.startswith(s)), None) or next((n for s, n in stems.items() if len(words.split()[0]) > 1 and s.startswith(words.split()[0])), None) if words and words not in spots and words not in more else None      # `left hand` is a place, also beside a picture called left-90
        place = words[len(Path(one).stem):].strip() if one and words.startswith(Path(one).stem.lower()) else " ".join(words.split()[1:]) if one else words
        if (place or not one) and place not in spots and place not in more: raise Problem("near", f"Name a picture, a place, or both, such as '{Path(self.names[0]).stem} {next(iter(spots))}'. Places: {', '.join([*spots, *more])}")
        at = lambda n: self.views[n](np.mean([spots[a] for a in more[place]], 0) if place in more else spots[place])
        if one and not place: w, h = self.size[self.names.index(one)]; some = [(one, [int(w/2), int(h/2), int(max(w, h))])]
        else:
            across = 26 if place in ("face", "head", "hair", "buns", "collar", "chest", "waist", "hips") else 18; fits = []
            for n in [one] if one else self.names:
                w, h = self.size[self.names.index(n)]; x, y = at(n); s = float(np.exp(self.views[n].v[3])); p = spots[more[place][0]] if place in more else spots[place]; facing = float((p-np.mean(list(spots.values()), 0)*[1, 1, 0]-[0, 0, p[2]]) @ self.views[n].eye)
                if one or (0 < x < w and 0 < y < h): fits.append((min(s, 30)/30+facing/12, n, [int(x), int(y), int(across*s)]))
            some, turns = [], []
            for _, n, box in sorted(fits, key=lambda q: -q[0]):
                e = self.views[n].eye
                if all(e @ o < .9 for o in turns): turns.append(e); some.append((n, box))
                if len(some) == 4: break
            if not some: raise Problem("near", f"No picture shows the {place}")
        drawn = self.drawn([n for n, _ in some], 2048); wide = 960 if len(some) == 1 else 640; rows = [self.tile(n, box, wide, drawn) for n, box in some]; page = Image.new("RGB", (4*wide, sum(r.height for r in rows))); [page.paste(r, (0, i*r.height)) for i, r in enumerate(rows)]
        if len(some) == 1: page = self.taken_apart(*some[0], page.resize((2560, 640), Image.LANCZOS))
        return page, [n for n, _ in some]
