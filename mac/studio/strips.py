"""An arm, straightened. No two pictures of one person hold an arm in quite the same spot, but every one of them shows the same sleeve ending
over the same wrist. Laid out straight, from the shoulder down, they can be put on top of each other, and each paints the arm where it has it."""
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

STEP, WIDE = .15, 9.                              # centimetres between two dots of a strip, and how far it reaches to each side


class Strip:
    """The line of an arm on one picture: where a place so far down it and so far across it lies."""

    def __init__(self, path, q, view, end):
        self.size = np.exp(view.v[3]); at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; self.a = np.arange(0, end+6, STEP); u = q.on(view(np.stack([np.interp(self.a, at, path[:, j]) for j in range(3)], 1))); way = np.gradient(u, axis=0); way = gaussian_filter1d(way, 1.6/STEP, axis=0, mode="nearest"); self.short = np.linalg.norm(way, axis=1)/STEP/self.size      # how much of its length this side shows
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); self.u, self.across = u, np.stack((-way[:, 1], way[:, 0]), 1)

    def at(self, a, c):
        """The dots for places on it."""
        a, c = np.broadcast_arrays(a, c); f = lambda v: np.stack([np.interp(a, self.a, v[:, j]) for j in (0, 1)], -1); return f(self.u)+(c*self.size)[..., None]*f(self.across)

    def of(self, u, a):
        """How far across it dots lie that are so far down."""
        f = lambda v: np.stack([np.interp(a, self.a, v[:, j]) for j in (0, 1)], -1); return ((u-f(self.u))*f(self.across)).sum(-1)/self.size


def look(d, u): return map_coordinates(d, [u[..., 1]-.5, u[..., 0]-.5], order=1, mode="nearest")


def sides(strip, q, a, mid, half):
    """The middle and half the width of the arm where the backdrop shows on both sides of it. Not a number where it does not."""
    c = np.arange(-WIDE, WIDE+.01, .05); on = look(q.away, strip.at(a[:, None], mid[:, None]+c)) < 0; seed = int(WIDE/.05); out = np.full((len(a), 2), np.nan)
    for i, row in enumerate(on):
        s = seed+int(np.argmin(np.where(row, np.abs(c), 99))-seed) if row.any() else seed
        if not row[s] or abs(c[s]) > 3: continue
        off = np.flatnonzero(~row); lo, hi = off[off < s], off[off > s]
        if len(lo) and len(hi) and .6*half[i] < (w := (c[hi[0]]-c[lo[-1]])/2) < 1.5*half[i]+.3: out[i] = mid[i]+(c[hi[0]]+c[lo[-1]])/2, w
    return out


def there(one, to, x):
    """The dots for places so far down an arm on a picture and so far across it, from -1 to 1. Across is square to how that picture holds it."""
    a, (s, mid, _), (m, h), *_ = one; turn = gaussian_filter1d(np.gradient(m-mid, STEP), 4/STEP, mode="nearest"); c = x*np.interp(to, a, h); return s.at(to-np.interp(to, a, turn)*c, np.interp(to, a, m)+c)


def cheapest(cost, step):
    """The cheapest way down a table, a little to the side at every row."""
    side = (-2, -1, 0, 1, 2); best, came = cost[0], []
    for row in cost[1:]: near = np.stack([np.r_[np.full(max(o, 0), 9e9), best[max(-o, 0):len(best)-max(o, 0)], np.full(max(-o, 0), 9e9)]+step*abs(o) for o in side]); pick = near.argmin(0); came.append(np.arange(len(best))-np.array(side)[pick]); best = row+near.min(0)
    line = [int(best.argmin())]
    for back in came[::-1]: line.append(int(back[line[-1]]))
    return np.array(line[::-1])


def even(a, v, w, blur):
    """A line through what is known of it, and on through what is not."""
    ok = np.isfinite(v) & (w > 0); return gaussian_filter1d(np.interp(a, a[ok], v[ok]), blur/STEP, mode="nearest")


def found(path, wrist, elbow, start, p, arc, ref, side, pictures, views, tell=lambda *a: None, only=False):
    """How an arm lies on each picture. `p` are places on it and `arc` how far down it they are, `ref` the picture its shape is from.
    For each picture: its strip, the arm of the solid there and the arm of the picture there, by how far down, and what of the wrist it paints."""
    end = wrist+4; a = np.arange(start, end, STEP); bins = ((arc-start)/STEP).astype(int); inside = (bins >= 0) & (bins < len(a)); low = (a > elbow-3) & (a < wrist+3); t = np.clip((a-elbow)/(wrist-elbow), -.4, 1.3); base, lines, down = {}, {}, {}
    def solid(s, view, q):
        c = s.of(q.on(view(p[inside])), arc[inside]); lo, hi = np.full(len(a), 99.), np.full(len(a), -99.); np.minimum.at(lo, bins[inside], c); np.maximum.at(hi, bins[inside], c); ok = hi-lo > 1; v = np.where(ok, 1., 0); return ok.any() and (even(a, np.where(ok, (lo+hi)/2, np.nan), v, .3), even(a, np.where(ok, (hi-lo)/2, np.nan), v, .15))
    def down_it(k):                                # how light it is from the shoulder down, a sleeve, its rolled end, skin, a strap, how much is drawn there, and where it steps in
        s, (mid, half) = base[k][0], lines[k]; x = look(pictures[k].rgb.mean(2), s.at(a[:, None], mid[:, None]+half[:, None]*np.linspace(-.6, .6, 13))); x = np.stack((np.median(x, 1), 2*np.sqrt(np.abs(np.gradient(gaussian_filter1d(x, .1/STEP, axis=0), axis=0)).mean(1)), half)); return gaussian_filter1d(x, .25/STEP)-gaussian_filter1d(x, 3/STEP, mode="nearest")
    def fit(k, model):
        best = (-1, 0., 0.); use = (1., .7, 1.) if k in clear else (1., .7, 0.)
        for d in np.arange(-2.7, 2.71, .15):
            for e in np.arange(-3, 3.01, .3):
                to = a[low]+d+e*(t[low]-.4); much = 0.
                for w, x, m in zip(use, drawn[k], model): y = np.interp(to, a, x); m = m[low]; y, m = y-y.mean(), m-m.mean(); much += w*float((y*m).sum()/max(np.sqrt((y*y).sum()*(m*m).sum()), 1e-9))/sum(use)
                best = max(best, (much-.01*abs(d)-.015*abs(e), float(d), float(e)))
        return best
    for k, q in pictures.items():
        s = Strip(path, q, views[k], end)
        if not (on := solid(s, views[k], q)): continue      # it sees the arm from its end
        base[k] = s, *on; got = sides(s, q, a, *base[k][1:]); ok = np.isfinite(got[:, 0]); known = ok & (a > elbow-6)
        if known.sum() > .8*(a > elbow-6).sum(): lines[k] = even(a, got[:, 0], ok, .3), even(a, got[:, 1], ok, .1)
    if ref not in lines: return {}
    clear = set(lines)
    for k, q in pictures.items():                  # before the body no backdrop shows. There it is where a line of light runs down both of its edges, not far from where its joints are
        if k in lines or k not in base: continue
        s, mid, half = base[k]; at = [q.body.get(f"{side}_{n}_joint") for n in ("forearm", "hand")]
        if any(v is None for v in at): continue
        x0, y0 = (float(s.of(np.array(v, float)[None], np.array([d]))[0]-np.interp(d, a, mid)) for v, d in zip(at, (elbow, wrist))); x0, y0 = np.clip((x0, y0), -4, 4); g = q.rgb.mean(2); g = gaussian_filter(g, .12*s.size)-gaussian_filter(g, .5*s.size); g = np.clip(g/max(np.percentile(g, 97), 1e-6), -1, 1); best = (-9,)
        for spread, sizes in ((np.arange(-2, 2.1, .4), (.85, 1., 1.15)), (np.arange(-.3, .31, .15), (.92, .96, 1., 1.04, 1.08)), (np.arange(-.1, .11, .05), (.98, 1., 1.02))):
            _, x1, y1, z1 = best if len(best) > 1 else (0, x0, y0, 1.)
            for x in spread+x1:
                for y in spread+y1:
                    for z in sizes:
                        m, h = (mid+x+(y-x)*t)[low], (half*z1*z)[low]; l, r = (look(g, s.at(a[low], m+w*h)).mean() for w in (-1, 1)); e = min(l, r)+.3*max(l, r)-.03*(abs(x-x0)+abs(y-y0))
                        if e > best[0]: best = e, x, y, z1*z
        if len(best) < 4: continue
        e, x, y, z = best
        if e > .2:                                 # and from there along both edges, little by little
            m, h, o = mid+x+(y-x)*t, half*z, np.arange(-1.5, 1.51, .1); l, r = (gaussian_filter1d(look(g, s.at(a[:, None], (m+w*h)[:, None]+o)), .5/STEP, axis=0) for w in (-1, 1)); l, r = (np.where(np.isfinite(v), v, 0) for v in (l, r)); off = o[cheapest(1.5-np.minimum(l, r)-.3*np.maximum(l, r)+.05*np.abs(o), .06)]
            lines[k] = m+gaussian_filter1d(off, .6/STEP, mode="nearest")*np.clip((a-elbow+3)/6, 0, 1), h
    drawn = {k: down_it(k) for k in lines}; model = drawn[ref]; down[ref] = 1., 0., 0.; goes = lambda k: a+(down[k][1]+down[k][2]*(np.maximum(t, 0)-.4))*np.clip((a-start)/(elbow-start), 0, 1)      # up to the shoulder it dies away
    plain = np.median([drawn[k][0][low].std() for k in lines]) < .024
    if plain: down = dict.fromkeys(lines, down[ref])      # bare skin has nothing drawn on it that could be there twice or tell how far down a place is, so each picture lies as it is
    for _ in range(0 if plain else 2):             # first beside the one the shape is from, then beside what they all show
        for k in lines:
            if k != ref: down[k] = fit(k, model)
        model = np.mean([[np.interp(goes(k), a, x)/max(x[low].std(), 1e-6) for x in drawn[k]] for k in clear if down[k][0] > .5], 0)
    tell("sleeve", {k[:9]: (round(e[0], 2), round(e[1], 1), round(e[2], 1), round(float((lines[k][0]-base[k][1])[low].mean()), 1)) for k, e in down.items()})
    good = {k: (a, base[k], lines[k], goes(k)) for k in down if down[k][0] > (.4 if k in clear else .25)}      # one before the body has its two edges to go by as well
    if only: return {k: (*v, k in clear) for k, v in good.items()}
    share, more = agree(good, [k for k in good if k in clear], path, wrist, p, arc, pictures, views, tell) if ((arc > wrist-4) & (arc < wrist+.5)).any() else ({}, {}); tell("wrist", {k[:9]: [round(float(v[0]-wrist), 1), *(round(float(np.degrees(np.median(x)))) for x in v[2:])] for k, v in share.items()})
    return {k: (*v[:3], v[3]+more.get(k, (0,))[0]*np.clip((a-wrist+12)/8, 0, 1), more.get(k, (0., 1., 0., 0., None))[1:], share.get(k)) for k, v in good.items()}


def about(path):
    """Two ways square to a forearm, to tell the places round it apart."""
    down = (path[2]-path[1])/np.linalg.norm(path[2]-path[1]); one = np.cross(down, [0., 1, 0]); one /= np.linalg.norm(one); return down, one, np.cross(down, one)


def agree(good, clear, path, wrist, p, arc, pictures, views, tell=lambda *a: None, most=6):
    """A watch is a small thing for many pictures to share. A few that show the wrist all round between them and meet along lines where both show
    the same, and from where down the arm and from where to where round it each of them has it. What is worn
    round an arm goes straight round it, and that tells how far each picture has the arm leaning to the eye. One with the arm before the body
    is first moved up or down to where it meets the others best, for no backdrop tells how far down it a place is. All that comes second."""
    down, one, two = about(path); full = 2*np.pi; ring = np.radians(np.arange(0, 360, 3.)); out, face = around_there(path, p, arc, wrist, ring); far = np.arange(wrist-7, wrist+3, .1); grey = {k: pictures[k].rgb.mean(2) for k in good}; see, show, at, more, worn, laid = {}, {}, {}, {}, {}, {}
    def seen(k, d=0., lean=1., slope=0., aside=0.):
        a, (s, _, half), _, to = good[k]; q, view = pictures[k], views[k]; u = q.on(view(path[2][None])); _, l = view.line(u); l = l[0]/np.linalg.norm(l[0]); see[k] = -(face@l)/np.sqrt(max(1-(l@down)**2, 1e-6)); at[k] = np.angle((np.exp(1j*ring)*np.clip(see[k], 0, 1)**4).sum()); right = np.cross(l, down); right *= np.sign(np.diff(s.of(q.on(view(path[2]+np.array([[0.], [1]])*right)), np.array([wrist, wrist])))[0])/np.linalg.norm(right)
        way = np.array([np.interp(wrist, s.a, v) for v in s.across.T])@[[0, -1], [1, 0]]; x = out@right; x = 2*(x-x.min())/np.ptp(x)-1; low = ((q.on(view(path[2]+out))-u)@way)/s.size/np.interp(wrist, s.a, s.short)      # what of an arm is nearer lies lower or higher than its middle where it leans to the eye
        laid[k] = np.stack((lean*low+slope*np.interp(wrist-1, a, half)*x, .97*x+aside)); g = look(grey[k], there(good[k], (np.interp(far, a, to)+d)[:, None]+laid[k][0], laid[k][1])); return g-np.median(g[30:42, see[k] > .5])
    def seam(i, j):
        """The line down between two where they differ least."""
        way = np.arange(at[i], at[i]+(at[j]-at[i]) % full, ring[1])
        if not 5 < len(way) < 45: return 9., None
        spot = np.broadcast_arrays(np.arange(first, len(far))[:, None], (way % full)/ring[1]); a, b = (map_coordinates(v, spot, order=1, mode="grid-wrap") for v in (show[i], show[j])); d = gaussian_filter(a-b, .7)
        fine = lambda v: np.hypot(*np.gradient(gaussian_filter(v, .7)))      # and a line through what is drawn there would leave two halves of it: what stands off an arm is in no two pictures at one place
        cost = fine(a-b)+.6*np.abs(d)+3*(fine(a)+fine(b))+sum(3*np.maximum(.42-np.interp(way, ring, see[k], period=full), 0) for k in (i, j))+.002; line = cheapest(cost, .15)
        return float(cost[np.arange(len(cost)), line].mean()+.15*np.abs(np.diff(line)).mean()), gaussian_filter1d(way[line], 1.5, mode="nearest")
    kept = lambda: {k: (*v, laid[k] if worn.get(k) else None) for k, v in more.items()}
    def straight(k, d=0.):
        """How much the arm of a picture leans to the eye, and how it slopes, where what is drawn round it is straightest."""
        def much(lean, slope): g = np.gradient(gaussian_filter(seen(k, d, lean, slope), (1.5, .7)), axis=0)[:, see[k] > .6]; return (g.mean(1)**2).mean(), (g**2).mean()
        ways = [(l, r) for l in np.arange(0, 2.1, .25) for r in np.arange(-.2, .21, .1)]; one, all_ = np.array([much(*w) for w in ways]).T; worth = one/np.median(all_)-[.01*abs(l-1)+.05*abs(r) for l, r in ways]; l, r = ways[int(worth.argmax())]; known = np.median(all_) > .006**2
        tell("straight", k[:9], round(float(l), 2), round(float(r), 1), round(float(worth.max()), 2), round(float(np.sqrt(np.median(all_))), 4), bool(known)); worn[k] = bool(known); return (float(l), float(r)) if known else (1., 0.)
    for k in clear: more[k] = 0., *straight(k), 0.; show[k] = seen(k, *more[k])
    if not clear: return {}, {}
    lines = lambda k: gaussian_filter1d(np.abs(np.gradient(show[k], axis=0))[:, see[k] > .5].mean(1), 2, mode="nearest"); drawn = np.mean([lines(k) for k in clear], 0)
    edges = lambda v: gaussian_filter(np.gradient(v, axis=0), (1.5, 1)); others = {k: edges(show[k]) for k in clear}
    for k in good:
        if k in clear: continue
        def alike(d, l, r, aside, others=others):    # held against every other where both see the same side of it
            show[k] = seen(k, d, l, r, aside); mine = edges(show[k]); own_ = float(np.corrcoef(lines(k), drawn)[0, 1]); much, sure = 0., 1e-6
            for o, his in others.items():
                w = np.clip(np.minimum(see[k], see[o])-.3, 0, 1); part = float(w.sum())
                if part < 2: continue
                x, y = (v-(v*w).sum(1).sum()/(part*len(v)) for v in (mine, his)); much += part*float((x*y*w).sum()/max(np.sqrt((x*x*w).sum()*(y*y*w).sum()), 1e-9)); sure += part
            g = np.gradient(gaussian_filter(show[k], (1.5, .7)), axis=0)[:, see[k] > .6]; return .5*own_+much/sure+float((g.mean(1)**2).mean()/max((g**2).mean(), 1e-9))      # and what is worn goes straight round
        at_, some = (0., 1., 0., 0.), [(d, l, 0., o) for d in np.arange(-4.8, 4.81, .3) for l in (0., .7, 1.4) for o in np.arange(-.45, .46, .15)]      # how high it is, how it leans and how far round it sits go together: right in the wrong place is no help
        for few in (None, (.1, .2, .1, .07)):
            if few: some = [tuple(a+n*w for a, n, w in zip(at_, np.array(q)-(2, 1, 1, 1), few)) for q in np.ndindex(5, 3, 3, 3)]
            at_ = max(some, key=lambda q: alike(*q)-.02*abs(q[0])-.2*abs(q[1])-.1*abs(q[2])-.1*abs(q[3]))      # the plainest of those that fit nearly as well: a lean bends what is round
        far_ = {o: (at[o]-at[k]+np.pi) % full-np.pi for o in others}; beside_ = [{o: others[o] for o, v in far_.items() if np.radians(15) < w*v < np.radians(110)} for w in (-1, 1)]
        if all(beside_): at_ = (*at_[:3], float(np.mean([max(np.arange(-.6, .61, .05), key=lambda o: alike(*at_[:3], o, some)-.1*abs(o)) for some in beside_])))      # those to its left and those to its right never quite agree where a thing sits, so it lies midway between what they say
        show[k] = seen(k, *at_); like = float(np.corrcoef(lines(k), drawn)[0, 1]); straight(k, at_[0]); more[k] = tuple(float(v) for v in at_) if like > .4 else (0., 1., 0., 0.); show[k] = seen(k, *more[k]); tell("beside", k[:9], round(like, 2), np.round(at_, 1).tolist())
    if sum(worn.values()) < 3: return {}, kept()       # bare skin has nothing that could be there twice
    for _ in range(2):                             # and then all that show something worn there, each beside the others
        for k in [k for k in show if worn[k]]:
            rest = [lines(o) for o in show if worn[o] and o != k]
            if len(rest) < 2: continue
            tried = []
            for d in more[k][0]+np.arange(-1.6, 1.61, .1): show[k] = seen(k, d, *more[k][1:]); tried.append((float(np.corrcoef(lines(k), np.mean(rest, 0))[0, 1]), float(d)))
            like, d = max(tried); more[k] = (d if like > .7 else more[k][0], *more[k][1:]); show[k] = seen(k, *more[k])
    tell("heights", {k[:9]: round(more[k][0], 1) for k in show})
    drawn = np.mean([lines(k) for k in show], 0); quiet = gaussian_filter1d(drawn, 6, mode="nearest")[6:41]; first = 6+int(np.argmin(quiet+1e-4*np.abs(np.arange(35)-30))); top, rows = far[first], far[first:]
    names = sorted(show, key=at.get); meets = {(i, j): seam(i, j) for i in names for j in names if i != j}
    def worth(some): return -round(min(float(np.any([see[k] > .5 for k in some], 0).mean()), .99), 2), (sum(meets[i, j][0] for i, j in zip(some, some[1:]+some[:1])) if len(some) > 1 else 0)+.02*len(some)
    some = min((c for n in range(1, min(most, len(names))+1) for c in combinations(names, n)), key=worth); tell("meets", worth(some), [k[:9] for k in some])
    if len(some) < 2: return {some[0]: (top, rows, np.full(len(rows), -np.pi), np.full(len(rows), np.pi))}, kept()
    meet = [meets[i, j][1] for i, j in zip(some, some[1:]+some[:1])]
    if any(v is None for v in meet): return {}, kept()
    beside = lambda v, k: v-full*np.round((np.median(v)-at[k])/full); return {k: (top, rows, beside(meet[n-1], k), beside(meet[n], k)) for n, k in enumerate(some)}, kept()


def step(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def around_there(path, p, arc, wrist, ring):
    """The wrist of a solid cut across: where it is from its middle at each of these angles, and the way it faces there."""
    _, *ways = about(path); near = (arc > wrist-4) & (arc < wrist+.5); t = around_it(path, p, arc)[near] % (2*np.pi); i = np.round(t/ring[1]).astype(int) % len(ring); many = np.bincount(i, minlength=len(ring)); ok = many > 0; c = []
    for w in ways: v = np.bincount(i, (p[near]-path[2])@w, len(ring))/np.maximum(many, 1); v = gaussian_filter1d(np.interp(ring, ring[ok], v[ok], period=2*np.pi), 1.5, mode="wrap"); c.append(v-(v.min()+v.max())/2)
    x, y = c; nx, ny = np.roll(y, -1)-np.roll(y, 1), np.roll(x, 1)-np.roll(x, -1); n = np.maximum(np.hypot(nx, ny), 1e-6); return x[:, None]*ways[0]+y[:, None]*ways[1], (nx/n)[:, None]*ways[0]+(ny/n)[:, None]*ways[1]


def around_it(path, p, arc):
    """Where round an arm places lie, seen from the middle of it there. The line of its bones is not its middle."""
    _, *ways = about(path); v = [(p-path[2])@w for w in ways]; i = np.round((arc-arc.min())/.25).astype(int); out = []
    for c in v:
        lo, hi = np.full(i.max()+1, 99.), np.full(i.max()+1, -99.); np.minimum.at(lo, i, c); np.maximum.at(hi, i, c); ok = hi-lo > 1; at = np.arange(len(lo)); lo, hi = (gaussian_filter1d(np.interp(at, at[ok], e[ok]), 2, mode="nearest") for e in (lo, hi)); x = (arc-arc.min())/.25; out.append((c-np.interp(x, at, (lo+hi)/2))/np.interp(x, at, (hi-lo)/2))
    return np.arctan2(out[1], out[0])


def paints(one, path, wrist, p, arc, top):
    """How far places on an arm are to be left to a picture."""
    share = one[-1]; below = step(top-3, top+.3, arc)      # over a long stretch of skin, where nothing is drawn that could be there twice
    if share is None: return 1-below
    lo, hi = (np.interp(arc, share[1], e) for e in share[2:]); off = np.abs((around_it(path, p, arc)-(lo+hi)/2+np.pi) % (2*np.pi)-np.pi); return 1-below*(1-step(wrist+2, wrist+3, arc))*step(-.05, .05, off-(hi-lo)/2)


def moved(one, u, arc, begin, path, p, wrist):
    """From where the solid has places on an arm to where a picture has them, in its dots."""
    a, (s, mid, half), _, to, (lean, slope, _, laid), _ = one; w = np.clip((arc-begin)/5, 0, 1); w = w*w*(3-2*w); c = s.of(u, arc); x = (c-np.interp(arc, a, mid))/np.interp(arc, a, half); level = to = np.interp(arc, a, to)+np.maximum(arc-a[-1], 0)
    way = np.stack([np.interp(arc, s.a, v) for v in s.across.T], 1)@[[0, -1], [1, 0]]; low = ((u-s.at(arc, c))*way).sum(1)/s.size/np.interp(arc, s.a, s.short); to = to+((lean-1)*low+slope*c)*np.clip((arc-a[-1]+13)/6, 0, 1)      # by the wrist as straight as it is worn
    by = there(one, to, x)-s.at(arc, c)
    if laid is not None:                           # and what is worn there from the very places it was found straight at
        spot = around_it(path, p, arc)/np.radians(3) % 120; d, x = (map_coordinates(v, [spot], order=1, mode="grid-wrap") for v in laid); g = np.clip((arc-a[-1]+13)/6, 0, 1)*(1-step(wrist+1.5, wrist+3.5, arc)); by += g[:, None]*(there(one, level+d, x)-u-by)
    return by*w[:, None]


class Tube:
    """A forearm as all the pictures have it between them. Each shows how far it reaches to two sides, and what they say together is the shape of it:
    skin, that runs on evenly, and cloth over it, that ends in an edge. One outline alone, made round, would lay every ragged dot of it round the arm as a ring."""
    TURN = np.radians(np.arange(0, 360, 5.))

    def __init__(self, hand, pictures, views, tell=lambda *a: None):
        self.ok, self.sees = False, {}; path = self.path = hand.path; self.elbow, self.wrist = np.linalg.norm(path[1]-path[0]), np.linalg.norm(np.diff(path[:3], axis=0), axis=1).sum(); self.down, self.one, self.two = about(path)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; far = np.arange(hand.root, self.wrist+3.5, STEP); turn = self.TURN[::2]; out = np.arange(0, 9, .1); mid = np.stack([np.interp(far, at, path[:, j]) for j in range(3)], 1); way = np.cos(turn)[:, None]*self.one+np.sin(turn)[:, None]*self.two
        q = mid[:, None, None]+out[:, None]*way[:, None]; q = q.reshape(-1, 3); gone = hand.rough(q).reshape(len(far), len(turn), len(out)) > 0; r = np.where(gone.any(2), out[gone.argmax(2)], np.nan); ok = np.isfinite(r) & (r > .5); p = (mid[:, None]+r[..., None]*way)[ok]; arc = np.broadcast_to(far[:, None], r.shape)[ok]
        if len(pictures) < 4 or not len(p): return
        got = found(path, self.wrist, self.elbow, hand.root, p, arc, hand.k, hand.name.split("_")[0], pictures, views, tell, True)
        if len(got) < 4 or hand.k not in got: return
        a = self.a = np.arange(self.elbow-3, self.wrist+3, STEP); bone = path[2]+(a-self.wrist)[:, None]*self.down; edges, angles, trust, lean = [], [], [], {}
        for k, (b, (s, *_), (m, h), to, sure) in got.items():
            q, view = pictures[k], views[k]; _, l = view.line(q.on(view(path[2][None]))); l = l[0]/np.linalg.norm(l[0]); right = np.cross(l, self.down); right /= np.linalg.norm(right); u = q.on(view(bone)); near = np.linalg.norm(q.on(view(bone+right))-u, axis=1)/s.size      # what is nearer looks wider
            if s.of(q.on(view(path[2]+right)[None]), np.array([self.wrist]))[0] < 0: right = -right
            go = np.interp(a, b, to); m, h = np.interp(go, b, m)/near, np.interp(go, b, h)/near; edges += [m+h, h-m]; t = np.arctan2(right@self.two, right@self.one); angles += [t, t+np.pi]; trust += [1. if sure else .4]*2; lean[k] = right
        E, angles, trust = np.array(edges), np.array(angles) % (2*np.pi), np.array(trust); known = (a > self.elbow+1) & (a < self.wrist-3); n = round(.6/STEP); E3 = gaussian_filter1d(E, .25/STEP, axis=1, mode="nearest"); drop = np.zeros_like(E); drop[:, n:-n] = E3[:, :-2*n]-E3[:, 2*n:]; wide = (drop[::2]+drop[1::2])/2; drop = np.where(known, drop, 0)
        i = drop.argmax(1); deep = drop[np.arange(len(E)), i]; self.cloth = bool(np.median(deep) > .35); self.rim = np.zeros(3); round_ = np.stack((np.ones(len(angles)), np.cos(angles), np.sin(angles)), 1); ends = a[i]
        if self.cloth:                             # a rolled sleeve ends straight round the arm or a little aslant
            w = trust*np.minimum(deep, 1)
            for _ in range(12): self.rim = np.linalg.solve((round_*w[:, None]).T@round_+np.diag([1e-6, .3, .3]), (round_*w[:, None]).T@ends+[0, 0, 0]); off = np.abs(ends-round_@self.rim); w = trust*np.minimum(deep, 1)/(1+(off/.4)**2)
            fine = np.abs(ends-round_@self.rim) < 1.2; ends = np.where(fine, ends, round_@self.rim)
        tell("rim", self.cloth, self.rim.round(2).tolist(), np.round(ends, 1).tolist())
        begins = self.rim[0]+2 if self.cloth else self.elbow+2; skin = (a > begins) & (a < self.wrist-2)      # a forearm is straight, so where its skin runs says how a picture holds it
        if skin.sum() < 1/STEP: return                       # a sleeve down to the wrist leaves none of it to go by
        for j in range(0, len(E), 2): m = (E[j]-E[j+1])/2; f = np.polyfit(a[skin]-self.wrist, m[skin], 1); line = np.polyval(f, a-self.wrist); E[j] -= line; E[j+1] += line
        k = list(got).index(hand.k); m = (np.array(edges[2*k])-np.array(edges[2*k+1]))/2; self.off = np.polyfit(a[skin]-self.wrist, m[skin], 1); self.right = lean[hand.k]
        skin = self.told(E, a, np.where(a[None] > np.where(self.cloth, ends+.5, -np.inf)[:, None], 1., np.nan), angles, trust); self.covers = []
        if self.cloth: s = np.arange(-14, .01, STEP); S = np.stack([np.interp(e+s, a, v) for e, v in zip(ends, E)]); self.covers.append((s, self.reach(self.told(S, s, np.where((s < -.45) & (ends[:, None]+s > a[0]), 1., np.nan), angles, trust), .15), self.rim, None, .25))
        low = np.flatnonzero(a > begins); band = self.worn(a[low], gaussian_filter1d(skin[low, 0], .2/STEP))
        def ended(v):                              # from where it is narrowest it is the hand the pictures show, and that has a shape of its own
            i = np.flatnonzero(a > self.wrist-4); i = i[int(gaussian_filter1d(v[i, 0], .3/STEP).argmin())]; v = v.copy(); v[i:] = v[i]; return v
        if band:                                   # a strap lies on the arm: under it the skin goes straight on, and it is as thick in its middle as at its ends
            lo, hi, top = band; m = (a > lo-.5) & (a < hi+.5); line = np.stack([np.interp(a, a[~m], v[~m]) for v in skin.T], 1); deep = np.mean([[np.interp(c, a, skin[:, j]-line[:, j]) for j in range(5)] for c in np.linspace(lo+.35*(hi-lo), hi-.35*(hi-lo), 5)], 0); skin = line = ended(line); s = np.arange(lo-hi, .01, STEP); on = np.stack([np.interp(hi+s, a, v) for v in line.T], 1)+deep; self.covers.append((s, self.reach(on, .1), np.array([hi, 0, 0]), hi-lo, .12))
        else: skin = ended(skin)
        tell("band", band); self.skin = self.reach(skin, 1.); self.ok = True

    @staticmethod
    def worn(a, r):
        """From where to where something narrow is worn round it: a place that stands out from the line that goes on evenly above and below it."""
        hull = []
        for q in zip(a, r):
            while len(hull) > 1 and (hull[-1][0]-hull[-2][0])*(q[1]-hull[-2][1]) <= (hull[-1][1]-hull[-2][1])*(q[0]-hull[-2][0]): hull.pop()
            hull.append(q)
        off = r-np.interp(a, *np.array(hull).T); i = int(off.argmax())
        if off[i] < .15: return None
        on = off > .5*off[i]; lo = i-int(np.argmin(np.r_[on[:i+1][::-1], False])); hi = i+int(np.argmin(np.r_[on[i:], False])); lo, hi = a[lo+1], a[hi-1]; return (float(lo), float(hi), float(off[i])) if .8 < hi-lo < 4 else None

    def told(self, E, a, use, angles, trust):
        """How far a shape reaches round it, at every height: a middle, a size and how flat it is, from what so many sides say of it."""
        B = lambda t: np.stack((np.ones(len(t)), np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)), 1); X = B(angles); hold = np.diag([1e-6, .5, .5, 1., 1.]); out = np.full((len(a), 5), np.nan)
        for i in range(len(a)):
            ok = np.isfinite(use[:, i])
            if ok.sum() < 6: continue
            w = trust*ok
            for _ in range(5): c = np.linalg.solve((X*w[:, None]).T@X+hold, (X*w[:, None]).T@np.where(ok, E[:, i], 0)); w = trust*ok/(1+((E[:, i]-X@c)/.15)**2)
            out[i] = c
        ok = np.isfinite(out[:, 0]); c = np.stack([np.interp(a, a[ok], v[ok]) for v in out.T], 1); first = int(np.argmax(ok))
        if first and a[-1] > 0: f = np.polyfit(a[first:first+round(4/STEP)], c[first:first+round(4/STEP)], 1); c[:first] = f[0]*a[:first, None]+f[1]      # on under the cloth as it was going
        return c

    def reach(self, c, blur):
        """From how far it reaches to every side to how far away its surface is there."""
        t = self.TURN; h = gaussian_filter1d(c, blur/STEP, axis=0, mode="nearest")@np.stack((np.ones(len(t)), np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t))); front = np.cos(t[:, None]-t); return np.min(np.where(front > .2, h[:, None, :]/np.maximum(front, .2), 99), 2)

    def place(self, p):
        """How far down the arm places are, how far from the middle of it, and which way round."""
        v = p-self.path[2]; t = v@self.down; m = np.polyval(self.off, t); x, y = v@self.one-m*(self.right@self.one), v@self.two-m*(self.right@self.two); return t+self.wrist, np.hypot(x, y), np.arctan2(y, x) % (2*np.pi)

    def __call__(self, p):
        arc, r, turn = self.place(p); j = turn/self.TURN[1]; f = lambda F, i: map_coordinates(np.c_[F, F[:, :1]], [i, j], order=1, mode="nearest"); d = r-f(self.skin, (arc-self.a[0])/STEP)
        for at, F, rim, long, e in self.covers:      # its end is as round as folded cloth
            s = arc-(rim[0]+rim[1]*np.cos(turn)+rim[2]*np.sin(turn)); o = r-f(F, (s-at[0])/STEP); s = s if long is None else np.abs(s+long/2)-long/2; o = np.hypot(np.maximum(o+e, 0), np.maximum(s+e, 0))+np.minimum(np.maximum(o, s)+e, 0)-e; d = np.minimum(d, o)
        return d

    def skinned(self, p):
        """How surely places on it are bare skin, clear of the cloth over it and of what is worn round it."""
        arc, _, turn = self.place(p); w = 1-step(self.wrist-5, self.wrist+3, arc)      # it goes over into the hand little by little, with no line where it ends
        if not self.cloth: w = w*step(self.elbow, self.elbow+2, arc)
        for _, _, rim, long, _ in self.covers: s = arc-(rim[0]+rim[1]*np.cos(turn)+rim[2]*np.sin(turn)); w = w*(step(.3, .8, s) if long is None else step(.1, .5, np.abs(s+long/2)-long/2))
        return w

    def clear(self, p):
        """Which places lie below the cloth that comes down over it, or below the elbow where none does."""
        arc, _, turn = self.place(p); ends = [rim[0]+rim[1]*np.cos(turn)+rim[2]*np.sin(turn) for _, _, rim, long, _ in self.covers if long is None]; return arc > np.max(ends+[np.full(len(p), self.elbow)], 0)

    def evened(self, p, light, told):
        """How sure places are skin, and how much lighter or darker every picture has to be painted there. One is a little lighter than the next, and where one takes over
        from another a step would run down the arm. So how light the skin is in the large comes from all that show it, each against its own usual, and one picture alone says what is fine."""
        w = self.skinned(p); arc, _, turn = self.place(p); n = len(self.TURN); i = np.clip(np.round((arc-self.a[0])/.2), 0, 199).astype(int)*n+np.round(turn/self.TURN[1]).astype(int) % n
        def broad(v, much): a, b = (gaussian_filter(np.bincount(i, q, 200*n).reshape(200, n), (3, 2), mode=("nearest", "wrap")).ravel()[i] for q in (v*much, much)); return a/np.maximum(b, 1e-9), b
        logs = [np.log(np.maximum(v, 1e-3)) for v, *_ in told]; total, much = np.zeros(len(p)), np.zeros(len(p))
        for v, (_, sure, _) in zip(logs, told):
            sure = sure*w; m = sure > .05
            if m.sum() > 200: total += sure*(v-np.median(v[m])); much += sure
        if (much > .05).sum() < 200: return None
        want, known = broad(total/np.maximum(much, 1e-6), much); want = np.where(known > 1e-3*known.max(), want, 0)+np.median(np.log(np.maximum(light[w > .5], 1e-3)))
        fine = [v-broad(v, w*sure+1e-6)[0] for v, (_, sure, _) in zip(logs, told)]; gains = []
        for j, (v, (*_, share)) in enumerate(zip(logs, told)):      # a scrap of cloth on it that no other picture has there is not on the skin. What two of them have stays
            lo, hi, seen = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p))
            for o, (f, (_, sure, _)) in enumerate(zip(fine, told)):
                if o != j: s = sure*w; seen += s; f = f*step(.02, .1, s); lo, hi = np.minimum(lo, f), np.maximum(hi, f)
            only = fine[j]-np.clip(fine[j], lo-.06, hi+.06); gains.append(np.exp(np.clip(want-broad(v, w*(share+1e-6))[0], -1, 1)-only*step(.05, .2, seen)))
        return w, gains

    def bared(self, p):
        """Places on it as they would lie without what is worn round it, whose edges are no part of the arm."""
        p = np.array(p, float); arc, r, turn = self.place(p)
        for at, _, rim, long, _ in self.covers:
            if long is None: continue
            i = np.flatnonzero((arc > rim[0]-long-.3) & (arc < rim[0]+.3) & (r < 9)); under = map_coordinates(np.c_[self.skin, self.skin[:, :1]], [(arc[i]-self.a[0])/STEP, turn[i]/self.TURN[1]], order=1, mode="nearest"); p[i] += np.minimum(under-r[i], 0)[:, None]*(np.cos(turn[i])[:, None]*self.one+np.sin(turn[i])[:, None]*self.two)
        return p

    def held(self, p):
        """How much of the solid at these places is this."""
        arc, r, _ = self.place(p); return step(self.elbow-1, self.elbow+2, arc)*(1-step(self.wrist+7, self.wrist+9, arc))*(1-step(7, 9, r))

    def into(self, p, hand):
        """The arm as it goes over into a hand: past the wrist it runs out little by little inside the heel of it, which is nearly as thick as the wrist."""
        own = self(p); t = self.place(p)[0]-self.wrist; ends = own+1.7*step(0, 9, t); flat = np.cross(self.down, self.right); y = (np.asarray(p)-self.path[2])@flat; turn = np.arctan2(flat@self.two, flat@self.one)
        deep = [np.interp((turn+o) % (2*np.pi), self.TURN, self.skin[-1], period=2*np.pi)-.1 for o in (0, np.pi)]; slab = np.maximum(y-deep[0], -y-deep[1])-4*step(2.5, 6, t); near = np.maximum(1.4-np.abs(slab-hand), 0)/1.4; hand = np.maximum(hand, slab)+.35*near*near*(1-step(3, 5, t))      # it widens to the sides, not to the palm and the back
        near = np.maximum(.8-np.abs(ends-hand), 0)/.8; both = np.minimum(ends, hand)-.2*near*near; w = step(-.5, 1.5, t); return own+w*(both-own)
