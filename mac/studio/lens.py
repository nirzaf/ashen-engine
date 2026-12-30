"""How finely towns, hills and actors are cut hangs on the lens. Between two cuts of a film it is learned once how the camera
goes and where it asks for a new cut, always from the first moment on. So each time has its own lens, whatever was drawn before."""
import numpy as np

from .crew import each, within
from .once import whole
from .reel import Reader

LEAP = 16                                    # spacing of samples along a camera move


class Way(dict):
    """The lenses while a shot's way is learned. Every new cut is noted, and the town that already stands is what is asked for."""
    def __init__(self, built=()):
        super().__init__()
        self.built = dict(built)


class Asked(Way):
    """The lenses while one look is taken by itself. It notes what is asked for, in order, for whoever puts the looks together."""
    def __init__(self, built=()):
        super().__init__(built)
        self.asks = []


def undo(lenses):
    """A call that brings back the lenses as they are now."""
    held, built, asks = dict(lenses), dict(getattr(lenses, "built", ())), list(getattr(lenses, "asks", ()))

    def back():
        lenses.clear()
        lenses.update(held)
        if isinstance(lenses, Way): lenses.built = built
        if isinstance(lenses, Asked): lenses.asks = asks
    return back


def hold(lenses, key, eye, fov, pixels):
    """Whoever acts keeps the lens they were first seen with."""
    if isinstance(lenses, Asked): lenses.asks.append((hold, key, eye, fov, pixels))
    return lenses.setdefault(key, (eye, pixels, fov))


def pitch(fov, pixels):
    """Metres across one pixel at a metre from the eye."""
    return 2*np.tan(np.radians(fov*.5))/pixels


def projection(ahead,fov,aspect,turn=None):
    """Forward in local axes and the least forward share of any ray in the picture."""
    length = np.linalg.norm(ahead)
    if not length: return ()
    corner = 1/np.sqrt(1+(1+aspect**2)*np.tan(np.radians(fov*.5))**2)
    ahead = ahead/length
    if turn is not None:
        # Measure depth in units of the largest stretch of this copy.
        high,_,low = np.linalg.svd(turn,compute_uv=False)
        ahead = ahead@turn/high
        corner *= low/high
    return tuple(ahead),corner


def depth(delta,projection):
    """Out of frame, keep the scale at the corner for shadows and reflections."""
    radius = np.linalg.norm(delta,axis=-1)
    if not projection: return radius
    ahead,corner = projection
    return np.maximum(delta@ahead,radius*corner)


def view(lenses, key, eye, fov, pixels, projection=()):
    if isinstance(lenses, Asked): lenses.asks.append((view, key, eye, fov, pixels, projection))
    lens = tuple(eye), pitch(fov,pixels), projection
    old = lenses.get(key)
    # Survey.cut shares unchanged houses. Holding the eye here misses a close approach or a slow zoom.
    if old != lens: lenses[key] = lens
    return lenses.built.setdefault(key, old or lens) if isinstance(lenses, Way) else lens


def heads(scene,camera):
    """Eye centres relative to the lens, in units of the distance where a 25 mm eye spans eighty pixels."""
    from .flatten import motion_ids
    from .later import Later
    out = {}
    step = pitch(camera.fov,scene.pixels)
    for o in scene.objects:
        if "face_key" not in vars(o): continue
        mesh = o.mesh
        if type(mesh) is Later and "mesh" not in vars(mesh):
            call = mesh.call
            head,scale = call[0](*call[1:],still="head")
        else:
            head,scale = mesh.joints["eyes"],mesh.head_scale
        if hasattr(o,"records"):
            rows = o.records[:,:12].reshape(-1,3,4)
            turn,at = rows[:,:,:3],rows[:,:,3]
        else: turn,at = o.transform,o.position
        size = scale*np.linalg.norm(turn,ord=2,axis=(-2,-1))
        delta = (turn@head+at-camera.eye)*(3200*step/np.maximum(size,1e-12))[...,None]
        out[o.face_key] = np.atleast_2d(delta),motion_ids(o)
    return out


def faces(now, before):
    """The closest approach along each relative move, even when the camera stands still."""
    for key,(p,ids) in now.items():
        if np.any(np.linalg.norm(p,axis=1)<=1):
            yield key
            continue
        if key not in before: continue
        q,old = before[key]
        if ids is not None and old is not None:
            if ids.dtype.names != old.dtype.names: continue
            _,i,j = np.intersect1d(ids,old,assume_unique=True,return_indices=True)
            p,q = p[i],q[j]
        elif ids is not old or p.shape!=q.shape: continue
        d = q-p
        u = np.clip(-(p*d).sum(1)/np.maximum((d*d).sum(1),1e-20),0,1)
        if np.any(np.linalg.norm(p+u[:,None]*d,axis=1)<=1): yield key


def keep_faces(lenses,lo,now):
    # Every snapshot shares this set, including those before a close approach.
    before = getattr(lenses,"previous",{})
    lenses.setdefault(("faces",lo),set()).update(faces(now,before.get(lo,{})))
    before[lo] = now


def looked(shot,time,scene,camera,asks):
    if shot.has_faces: asks.append((keep_faces,shot.interval(time)[1],heads(scene,camera)))
    return camera,asks


def moments(shot,lo,hi,keys,time):
    times = set(np.linspace(lo,hi,2+int((hi-lo)*2))) | {k for k in keys if lo<k<hi}
    if shot.has_faces: times.update(((lo+hi)/2,time))
    return times


def detail(shot,time,still):
    """A single look can move freely. An animation read outside Drawing needs the same survey per cut."""
    if still or not shot.has_faces: return ()
    lenses = shot.sites.get("lenses",{})
    if shot.data.get("look"): return set(faces(heads(*shot.frame(time,still=True)),{}))
    _,lo,hi = shot.interval(time)
    if ("faces",lo) in lenses: return lenses["faces",lo]
    held = shot.sites.setdefault("faces",{})
    key = lo,hi,getattr(shot,"picture_height",None),getattr(shot,"piece_detail",None)
    if key not in held:
        keys = (t for track in shot.data.get("tracks",{}).values() for t,_ in track)
        try:
            walk(shot,moments(shot,lo,hi,keys,time))
            held[key] = shot.sites["lenses"]["faces",lo]
        finally:
            shot.sites["lenses"] = lenses
    return held[key]


class Looks(Reader):
    """Where the camera of a shot is at one time after another, and what it asked of the lenses, while everything stands as it was
    cut for these. Nothing is made for it, so every core can take some."""
    builds = True

    def __init__(self, shot, lenses):
        self.shot, self.lenses = shot, lenses

    def __reduce__(self):
        return type(self), (self.shot, self.lenses)

    def sample(self, times):
        from .scene import Shot
        # Only data can be lent inside another shot's Home. A script needs the Reader and its own imports.
        return each(self.function if within() and isinstance(self.shot, Shot) else self, times)

    def function(self, time):
        lenses = self.shot.sites["lenses"] = Asked(self.lenses)
        scene,camera = self.shot.frame(time, still=True)
        return looked(self.shot,time,scene,camera,lenses.asks)


class Places(Looks):
    """The camera with the place of each town."""
    def function(self, time):
        self.shot.sites["lenses"] = {**self.lenses, "still": True}
        return self.shot.look(time)


def walk(shot, times, first=None, here=None):
    """The camera at each of these times and at some between, where it is fast, and its lenses there with the camera they were made for."""
    built = dict(shot.sites.get("lenses", {}))
    # Reuse the opening look unless it made requests we need to replay in order.
    known = {first:looked(shot,first,*here,[])} if first in times and shot.has_faces and not built else {}
    cameras, lenses, shot.sites["lenses"] = whole(survey, shot, sorted(times), built, known)
    return cameras, lenses


def survey(shot, times, built, known):
    way = Way(built)
    look = Looks(shot, built)
    seen, new = dict(known), [t for t in times if t not in known]
    while new:
        seen.update(zip(new, look.sample(new)))
        rows = sorted(seen)
        new = [(a+b)/2 for a, b in zip(rows, rows[1:]) if b-a > .02 and np.linalg.norm(np.subtract(seen[b][0].eye, seen[a][0].eye)) > LEAP]
    cameras, lenses, settled = {}, {}, None
    way.previous = {}
    for t in sorted(seen):
        (camera, asks), before = seen[t], dict(way)
        for ask, *what in asks: ask(way, *what)
        if settled is None or any(way[k] is not before.get(k) for k in way): settled = camera
        cameras[t], lenses[t] = camera, (dict(way), settled)
    del way.previous
    return cameras, lenses, way


CLEAR = .5                                   # metres that whatever moves or is parked in a town keeps from the lens
PASS = .2                                    # and somebody who drives and steers round it, who may have a parked car on the other side


def passage(shot, town):
    """Every place the lens is in through the whole film as somebody in this town sees it, wherever the town itself goes. Rows of a
    second and a point, close enough together that nothing slips through between two of them. Learned once, from looks at the camera
    alone: every tenth of a second, at each cut and key, and halved wherever it does not go straight."""
    if "passage" not in shot.sites:
        shot.sites["passage"] = {}                                    # nothing is asked while it is being learned
        kept = shot.sites.get("lenses")
        try:
            shot.sites["passage"] = whole(route,shot,kept)
        finally:
            shot.sites.pop("lenses",None)
            if kept is not None: shot.sites["lenses"] = kept
    return shot.sites["passage"].get(town)


def route(shot,kept):
    end = shot.data["duration"]
    cuts = np.array([cut["at"] for cut in shot.data.get("cuts",())],float)
    times = np.r_[np.linspace(0,end,2+int(10*end)),cuts,cuts-1e-6,[t for name,keys in shot.data.get("tracks",{}).items() if name.startswith(("camera","views","objects")) for t,*_ in keys]]
    times = np.unique(np.clip(times,0,end)).tolist()
    held = shot.sites["lenses"] = {**(kept or {}),"still":True}
    looks = [shot.look(times[0])]                             # what had no lens yet has one from here on, the same for all looks
    look = Places(shot,held)
    looks += look.sample(times[1:])
    towns = list(dict.fromkeys(k for _,at in looks for k in at))
    def seen(t,look):
        eye,at = look
        # A town that is not there at a time is far away.
        return np.r_[t,np.ravel([np.linalg.solve(at[k][1],np.subtract(eye,at[k][0])) if k in at else np.full(3,1e6) for k in towns])]
    path = [seen(*q) for q in zip(times,looks)]
    spans = list(zip(path,path[1:]))
    while spans := [(a,c) for a,c in spans if c[0]-a[0]>.004]:
        # All that are still open at once, so every core has some.
        halves = [(a[0]+c[0])/2 for a,c in spans]
        rows = [seen(*q) for q in zip(halves,look.sample(halves))]
        bent = [(a,m,c) for (a,c),m in zip(spans,rows) if abs(m-(a+c)/2).max()>.03]
        path += [m for _,m,_ in bent]
        spans = [q for a,m,c in bent for q in ((a,m),(m,c))]
    path.sort(key=lambda row: row[0])
    path = np.array(path)
    long = np.diff(path[:,0])
    far = np.linalg.norm(np.diff(path[:,1:],axis=0).reshape(len(long),-1,3),axis=2).max(1,initial=0)
    far[long<=.004] = 0                                           # over a cut it goes nowhere
    steps = np.maximum(1,np.ceil(np.maximum(long*20,far/.4))).astype(int)
    path = np.vstack([*(a+(c-a)*np.arange(n)[:,None]/n for a,c,n in zip(path,path[1:],steps)),path[-1:]])
    return {k:path[:,[0,*range(3*i+1,3*i+4)]] for i,k in enumerate(towns)}


def past(host):
    """The passage by this town, or nothing when there is no film."""
    rows = getattr(host,"passage",None)
    return np.zeros((0,4)) if rows is None else rows
