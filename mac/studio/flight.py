"""Plan once in metres and seconds. A shutter sample only has to read one spline."""
from heapq import heappush, heappop
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import ways
from .flatten import motion_ids
from .focus import point
from .schema import Problem


def through(shot, name, view, check=None):
    from ashen_core import Scene
    from .scene import pose, dynamics, lamps
    data = shot.data
    key = "camera" if name == "camera" else "views."+name
    path = "$."+key+".fly"
    tracks = data.get("tracks", {})
    if key+".eye" in tracks:
        raise Problem(path, "Give the flight places in via or remove the eye track")
    cuts = [{"at":0, "view":"camera"}, *data.get("cuts", [])]
    spans = [(a["at"], b["at"]) for a, b in zip(cuts, [*cuts[1:], {"at":data["duration"]}]) if a["view"] == name and a["at"] < b["at"]]
    lo, hi = (spans[0][0], spans[-1][1]) if spans else (0, data["duration"])

    def sample(t):
        p, scene = pose(data, t, weather=True), Scene()                # in the town that is filmed, not in one of another hour
        if shot.joined: scene.lamps = lamps(p)
        if check:
            scene.still, scene.check = True, type(check)(t)
        dynamics.apply_drops(shot.drops, p, t)
        camera = shot.view_at(p,t,raw=True,view=name,local=True)
        shot.stand(scene, p, t, p.get("state", p["light"]).get("wind", [0.,0.]),camera=camera)
        return scene, shot.meshes, camera["target"]

    keys = {t for k, v in tracks.items() if k.startswith(("objects.", "groups.", key+".")) for t, _ in v if lo < t < hi}
    still = shot.static and key+".target" not in tracks
    return plan(sample, lo, hi, path, shot, shot.actions, view.get("fov",45), items=data["objects"], still=still, keys=keys, eye=view["eye"], on=view.get("on"), **view["fly"])


def length(v):
    return np.linalg.norm(v, axis=-1)


def blocks(mesh):
    """Keep each addressed building together, including the roof and overhangs."""
    q = mesh.positions.reshape(-1,4,3)
    starts = sorted(mesh.plots)
    return grouped(q.min(1),q.max(1),np.searchsorted(starts,np.arange(len(q)),side="right")[:,None])


def grouped(low,high,group):
    _,order = np.unique(group,axis=0,return_inverse=True)
    order = order.ravel()
    i = order.argsort()
    at = np.r_[0,np.flatnonzero(np.diff(order[i]))+1]
    return np.minimum.reduceat(low[i],at),np.maximum.reduceat(high[i],at)


def parts(mesh):
    """Keep air between separate fixtures and under long arms. Do this once in mesh space."""
    p = mesh.positions
    faces = (p if getattr(mesh,"corners",None) is None else p[mesh.corners]).reshape(-1,3,3)
    low,high = faces.min(1),faces.max(1)
    group = np.zeros(low.shape,int)
    for k in range(3):
        i = low[:,k].argsort()
        group[i[1:],k] = np.cumsum(low[i[1:],k]>np.maximum.accumulate(high[i[:-1],k])+.05)
    if np.ptp(p,0).max()>10:
        group = np.column_stack((group,np.round((low+high)/6)))
    return grouped(low,high,group)


def boxes(one, shape, cache):
    """Keep the holes in arches, gaps between buildings and valleys in the ground."""
    from .notice import points
    city = getattr(one.mesh,"alive",0)==20 and hasattr(one.mesh,"size")       # its cars are alive too
    swarm = hasattr(one,"records")
    if not city and not swarm:
        p, corners, _ = points(one.mesh)
    elif swarm:
        p = one.mesh.positions
    settled = cache.setdefault(shape,{}) if not city and not swarm and not p.flags.writeable else {}      # such a mesh keeps its size
    if one.mesh in settled: low,high = settled[one.mesh]
    elif city:
        key = (one.mesh,one.transform.tobytes(),tuple(one.position))
        if key in cache: return cache[key]
        low,high = blocks(one.mesh)
    elif shape == "terrain":
        n = len(one.mesh.axes[0])
        grid = one.mesh.positions[:n*n].reshape(n,n,3)
        p = np.lib.stride_tricks.sliding_window_view(grid,(5,5),axis=(0,1))[::4,::4].reshape(-1,3,25).transpose(0,2,1)
        low, high = p.min(1), p.max(1)
        low[:,2] = min(-.01, low[:,2].min()-.01)
    elif shape == "ring" or shape == "city":
        p = p.reshape(36 if shape == "ring" else len(p)//36,-1,3)
        low, high = p.min(1), p.max(1)
    elif swarm and shape not in ("box","cylinder","sphere"):
        if one.mesh not in cache: cache[one.mesh] = parts(one.mesh)
        low,high = cache[one.mesh]
    elif not swarm and shape in (None,"model","place") and corners is not None and np.ptp(p,0).max() > 3:
        # Neighbouring triangles usually belong to the same wall. Bound small patches separately.
        faces = p[np.asarray(corners).reshape(-1,3)]
        order = np.arange(0,len(faces),max(2,len(faces)//512))
        low, high = np.minimum.reduceat(faces.min(1),order), np.maximum.reduceat(faces.max(1),order)
    else:
        low, high = p.min(0)[None], p.max(0)[None]
    settled[one.mesh] = low,high
    if swarm:
        rows = one.records[:, :12].reshape(-1,3,4)
        turn, at = rows[:,:,:3], rows[:,:,3]
    else:
        turn, at = one.transform[None], one.position[None]
    mid = (turn @ ((low+high)*.5).T).transpose(0,2,1)+at[:,None]
    # Use the object's own axes. A non-uniformly scaled group can shear them.
    axes = turn/np.maximum(np.linalg.norm(turn,axis=1)[:,None],1e-12)
    axes[np.abs(axes.transpose(0,2,1) @ axes-np.eye(3)).max((1,2)) > 1e-5] = np.eye(3)
    half = (.5*(high-low)) @ np.abs(turn.transpose(0,2,1) @ axes)
    result = np.column_stack((mid.reshape(-1,3), half.reshape(-1,3), np.repeat(axes.reshape(-1,9),len(low),0)))
    if city: cache[key] = result
    return result


def snapshot(scene, names, target, items, subject, path, cache):
    """One row per solid or copy, in the same order from one look to the next."""
    names = list(names)
    who, detail = ways.under(subject, [*names, *(k[:i] for k in names for i,c in enumerate(k) if c==".")]) if isinstance(subject,str) else ("","")
    aim, out, radius = [], {}, 0.
    for i, one in enumerate(scene.objects):
        name = getattr(one,"owner",None) or (names[i] if i < len(names) else str(i))
        shape = items.get(name,{}).get("shape",getattr(one,"studio_primitive",(None,))[0])
        if shape in ("dust","smoke","spray","sparks") or not getattr(one,"count",1) or getattr(one,"light",False):
            continue
        if shape=="city" and getattr(one,"owner",None) and getattr(one,"known_as",None):
            shape = None                  # the cars share the city name in JSON
        b = boxes(one,shape,cache)
        own = bool(who and any(ways.spelled(who).fullmatch(name[:i]) for i in range(1,len(name)+1) if i==len(name) or name[i]=="."))
        if own:
            if detail:
                q = point(getattr(one,"joints",None) or {},detail)
                if q is not None:
                    aim.append(q)
            else:
                reach = np.einsum("nij,nj->ni",abs(b[:,6:].reshape(-1,3,3)),b[:,3:6])
                aim.extend([(b[:,:3]-reach).min(0),(b[:,:3]+reach).max(0)])
        elif not isinstance(subject,str):
            # A point inside a solid is a look at its surface. A thin rim in front can cross its centre.
            local = np.einsum("ni,nij->nj",target-b[:,:3],b[:,6:].reshape(-1,3,3))
            radius = max(radius,(b[:,3:6]-abs(local)).min(1).max())
        clear = own or getattr(one.material,"transmission",0) > .3
        # The traffic of a city belongs to the city and is not it. Its parts are known by name, since their number changes from moment to moment.
        part = getattr(one,"known_as",None)
        nth = next(n for n in range(len(out)+1) if (name,part,n) not in out) if part else i if i >= len(names) else 0
        key = (name,part,nth)
        out[key] = np.column_stack((b,np.full(len(b),clear))), motion_ids(one)
    if isinstance(subject,str):
        if not aim:
            raise Problem(path+".subject", f"Cannot find {subject}. Choose a name or part in the shot")
        target = (np.min(aim,0)+np.max(aim,0))*.5
        if not detail: radius = .5*np.ptp(aim,axis=0).min()
    return out, np.asarray(target,float), radius


class Airspace:
    """Intersect the camera's travel and its line of sight with the same moving boxes."""

    def __init__(self, times, frames, room, road):
        self.road = road
        rows = []
        for key in dict.fromkeys(k for f in frames for k in f):
            poses = [f.get(key,(None,None)) for f in frames]
            fixed = all(np.array_equal(x,poses[0][0]) and np.array_equal(ids,poses[0][1]) for x,ids in poses[1:])
            spans = [(times[0],times[-1],poses[0],poses[0])] if fixed else zip(times,times[1:],poses,poses[1:])
            for a,b,(x,i),(y,j) in spans:
                if x is None and y is None:
                    continue
                if i is not None and j is not None and not np.array_equal(i,j):
                    # Follow surviving copies by number. Hold arrivals and departures where they appeared.
                    _, left, right = np.intersect1d(i,j,assume_unique=True,return_indices=True)
                    u,v = x.reshape(len(i),-1,16),y.reshape(len(j),-1,16)
                    still = np.vstack((np.delete(u,left,0),np.delete(v,right,0))).reshape(-1,16)
                    x,y = np.vstack((u[left].reshape(-1,16),still)),np.vstack((v[right].reshape(-1,16),still))
                elif x is None or y is None or len(x) != len(y):
                    x = y = np.vstack([p for p in (x,y) if p is not None])
                mid, end, axes = x[:,:3], y[:,:3], x[:,6:15].reshape(-1,3,3)
                extent = abs(axes.transpose(0,2,1) @ y[:,6:15].reshape(-1,3,3))
                half = np.maximum(x[:,3:6], np.einsum("nij,nj->ni",extent,y[:,3:6]))
                rows.append(np.column_stack((mid,half,x[:,6:],(end-mid)/(b-a),np.tile([a,b],(len(x),1)))))
        r = np.vstack(rows) if rows else np.empty((0,21))
        self.mid, self.half, self.axes = r[:,:3], r[:,3:6], r[:,6:15].reshape(-1,3,3)
        self.clear, self.velocity, self.begin, self.end = r[:,15], r[:,16:19], r[:,19], r[:,20]
        self.groups = []
        duration = self.end-self.begin
        travel = self.velocity*(duration*.5)[:,None]
        radius = length(self.half)+length(travel)
        # Index moving copies by time as well, so only their nearby poses are candidates.
        # A sea the size of the world mustn't make us visit every tree in the forest.
        moving = duration < times[-1]-times[0]
        bands = 2*np.floor(np.log2(radius+room))+moving if len(r)>80 else np.zeros(len(r))
        for band in np.unique(bands):
            j = np.flatnonzero(bands == band)
            size = max(room,radius[j].max())
            clock = 2*size/duration[j].max() if moving[j].all() else 0
            tree = cKDTree(np.column_stack((self.mid[j]+travel[j],clock*(self.begin[j]+self.end[j])*.5))) if len(j)>40 else None
            self.groups.append((j,tree,radius[j].max(),size,clock))

    def nearest(self, place, when):
        """Step onto the faces of the enclosing boxes, nearest first. A face may be inside the next wall."""
        todo,seen = [(0,tuple(place))],set()
        while todo and len(seen)<512:
            _,p = heappop(todo)
            if p in seen: continue
            seen.add(p)
            t,pad = when(p)
            i = (self.begin<=t)&(t<=self.end)
            mid = self.mid[i]+self.velocity[i]*(t-self.begin[i,None])
            axes,half = self.axes[i],self.half[i]+pad
            local = np.einsum("ni,nij->nj",p-mid,axes)
            depth = (half-abs(local)).min(1)
            if depth.max(initial=-1)<0: return [float(x) for x in p]
            j = depth.argmax()
            for sign in (-1,1):
                for q in p+axes[j].T*(sign*(half[j]+.02)-local[j])[:,None]:
                    heappush(todo,(length(q-place),tuple(q.round(3))))

    def route(self, a,b,lo,hi,goal,pad,fine):
        """Find a way through free cells. Price time behind a wall and leave room to round the corners."""
        span = length(b-a)
        unit = min(span/3,max(span/(48 if fine else 33),pad*(.58 if fine else 1.05)))
        margin = max(5,round(span/unit*.32))
        start = np.maximum(0,np.rint((a-b)/unit).astype(int))+[margin,margin,margin//2]
        end = start+np.rint((b-a)/unit).astype(int)
        shape = np.maximum(start,end)+margin+1
        origin = a-start*unit
        # Sweep a moving box only where we could meet it, allowing for a change of pace in a bend.
        travel = self.velocity*((self.end-self.begin)*.5)[:,None]
        mid = self.mid+travel
        half = np.einsum("nij,nj->ni",abs(self.axes),self.half)+abs(travel)
        along = (mid-a) @ ((b-a)/span)
        reach = length(half)+pad+.12*span
        i = (self.begin<=hi)&(self.end>=lo)&(along+reach>=(self.begin-lo)*span/(hi-lo))&(along-reach<=(self.end-lo)*span/(hi-lo))
        i &= ((mid+half+pad>=origin)&(mid-half-pad<=origin+unit*shape)).all(1)
        low,high = ((mid[i]-origin+sign*half[i])/unit for sign in (-1,1))
        def fill(inset,mask):
            grid = np.zeros(shape,bool)
            left = np.maximum(0,np.ceil(low[mask]-inset).astype(int))
            right = np.minimum(shape,np.floor(high[mask]+inset).astype(int)+1)
            for (x,y,z),(u,v,w) in zip(left,right):
                if x<u and y<v and z<w: grid[x:u,y:v,z:w] = True
            return grid
        solid = fill(pad/unit+(.16 if fine else .39),slice(None))
        if self.road is not None:
            for k,z in enumerate(origin[2]-self.road+np.arange(shape[2])*unit):
                gap = max(.6,.43*z)
                if gap>=pad: break
                if z>0: solid[:,:,k] = fill(gap/unit,slice(None))[:,:,k]
        solid[tuple(start)] = solid[tuple(end)] = False
        wall = fill(0,self.clear[i]==0)
        free = ~solid
        cells = np.argwhere(free)
        distance = distance_transform_edt(free)[tuple(cells.T)]
        del solid,free
        weight = np.clip((cells-start) @ (end-start)/sum((end-start)**2),0,1)
        off = length(cells-start-weight[:,None]*(end-start))
        cost = 1+.42/np.maximum(distance,1)**2+.025*off
        # Trace coarse rays through the same map. A glimpse behind a corner can be worth the shorter way.
        focus = (goal-origin)/unit
        ray = focus-cells
        far = np.max(abs(ray),1)
        dark = np.zeros(len(cells),bool)
        for k in range(1,max(shape)):
            j = np.flatnonzero(~dark & (far>k))
            if not len(j): break
            q = np.rint(cells[j]+ray[j]*(k/far[j])[:,None]).astype(int)
            inside = ((q>=0)&(q<shape)).all(1)
            far[j[~inside]] = 0
            dark[j[inside]] = wall[tuple(q[inside].T)]
        cost += 2*dark
        # Join each pair of neighbours once. Diagonals cost their true length.
        # At most 48 steps plus two margins per axis. Keep edge indices compact
        # and release the edge lists before the shortest-path search.
        ids = np.full(shape,-1,dtype=np.int32)
        ids[tuple(cells.T)] = np.arange(len(cells),dtype=np.int32)
        edges = []
        for move in (np.indices((3,3,3)).reshape(3,-1).T-1)[14:]:
            u = ids[tuple(slice(max(0,-d),n-max(0,d)) for d,n in zip(move,shape))]
            v = ids[tuple(slice(max(0,d),n-max(0,-d)) for d,n in zip(move,shape))]
            ok = (u>=0)&(v>=0)
            x,y = u[ok],v[ok]
            edges.append((x,y,length(move)*(cost[x]+cost[y])))
        x,y,w = map(np.concatenate,zip(*edges))
        del edges
        graph = csr_matrix((w,(x,y)),shape=(len(cells),)*2)
        del x,y,w
        first,last = ids[tuple(start)],ids[tuple(end)]
        _,prev = dijkstra(graph,directed=False,indices=first,return_predecessors=True)
        path = [last]
        while path[-1]!=first:
            if prev[path[-1]]<0: return None
            path.append(prev[path[-1]])
        line = origin+unit*cells[path[::-1]]
        line[-1] = b
        return line

    def hit(self, start, end, time, until, pad, sight=False, measure=False):
        shape = start.shape[:-1]
        start, end = start.reshape(-1,3), np.broadcast_to(end,start.shape).reshape(-1,3)
        time, until, pad = (np.broadcast_to(v,shape).ravel() for v in (time,until,pad))
        blocked = np.zeros(len(start),bool)
        closest = np.inf
        segments = np.arange(len(start))
        delta = None
        for indices, tree, radius, size, clock in self.groups:
            if tree is None:
                i,j = np.repeat(segments,len(indices)), np.tile(indices,len(start))
            else:
                # Cover a long line of sight with small balls. One ball would take in half the city.
                if delta is None:
                    delta = end-start
                    distance = length(delta)
                    padding = np.sqrt(3)*pad
                count = np.clip(np.ceil(distance/(2*size)),1,32).astype(int)
                rows = np.repeat(segments,count)
                u = (np.arange(len(rows))+.5-np.repeat(count.cumsum()-count,count))/count[rows]
                mid = start[rows]+u[:,None]*delta[rows]
                span = radius+padding+.5*distance/count
                reach = np.hypot(span,size+.5*clock*(until-time)) if clock else span
                near = tree.query_ball_point(np.column_stack((mid,clock*(time[rows]+until[rows])*.5)),reach[rows])
                i = np.repeat(rows,[len(q) for q in near])
                if not len(i): continue
                j = indices[np.concatenate(near).astype(int)]
            keep = (time[i] <= self.end[j]) & (until[i] >= self.begin[j])
            if sight:
                keep &= self.clear[j] == 0
            i, j = i[keep], j[keep]
            if not len(i): continue
            # In the box frame both motions reduce to a single segment against three pairs of planes.
            axes, mid, velocity, first = self.axes[j], self.mid[j], self.velocity[j], self.begin[j]
            def local(p,t):
                return np.einsum("ni,nij->nj",p[i]-mid-(t[i]-first)[:,None]*velocity,axes)
            a = local(start,time)
            if measure:
                closest = min(closest,length(np.maximum(0,abs(a)-self.half[j])).min())
                continue
            b = local(end,until)
            half = self.half[j]+pad[i,None]
            d = b-a
            d[abs(d)<1e-12] = 1e-12
            x,y = (-half-a)/d,(half-a)/d
            enter, leave = np.minimum(x,y).max(1), np.maximum(x,y).min(1)
            if sight:
                hit = (enter<=1) & (leave>=0) & (abs(b)>half).any(1)
            else:
                dt = until[i]-time[i]
                hit = (enter<=np.minimum(1,(self.end[j]-time[i])/dt)) & (leave>=np.maximum(0,(first-time[i])/dt))
            blocked[i[hit & (enter<=leave)]] = True
        return closest if measure else blocked.reshape(shape)


def course(points, pins, dates, t, timed):
    """Measure the curve first. Match the speeds on either side of each appointment."""
    s = np.r_[0,length(np.diff(points,axis=0)).cumsum()]
    line = CubicSpline(s,points,bc_type="natural")
    u = np.r_[np.linspace(s[:-1],s[1:],33,endpoint=False).T.ravel(),s[-1]]
    far = np.r_[0,length(np.diff(line(u),axis=0)).cumsum()]
    if timed:
        metres = far[pins*33]
        speed = np.diff(metres)/np.diff(dates)
        join = 2/(1/speed[:-1]+1/speed[1:])
        distance = CubicHermiteSpline(dates,metres,np.r_[speed[0],join,speed[-1]])(t)
    else:
        if len(pins)>2:
            # Keep untimed places on the final spline too, at their actual distances after detours.
            t = np.unique(np.round(np.r_[t, dates[0]+far[pins[1:-1]*33]/far[-1]*(dates[-1]-dates[0])],10))
        distance = far[-1]*(t-dates[0])/(dates[-1]-dates[0])
    along = CubicSpline(far,u,bc_type="natural")(distance)
    return line(along), t


def debris(shot,actions,frames,times,eyes,aims,fov):
    """Follow the pieces from their entrance and from the blow. The finished solid stands only in between."""
    from .pieces import prepare
    from .view import Camera
    for key,(members,schedule) in actions.items():
        _,seats,at,_ = schedule
        for building in (True,False):
            if building and (not seats or seats[-1]<=times[0]): continue
            if not building and (at is None or at>times[-1]): continue
            parts = prepare(shot,key,schedule,building)
            # A single moving chunk can carry both a wall and its windows.
            i,names,low,high = zip(*parts.bounds)
            i,low,high = np.array(i),np.array(low),np.array(high)
            offset = (low+high)*.5-parts.center[i]
            for t,eye,aim,frame in zip(times,eyes,aims,frames):
                if (building and t>=seats[-1]) or (not building and t<at): continue
                clear = {k[0]:frame.pop(k)[0][0,15] for k in list(frame) if k[0] in members}
                camera = Camera(eye,aim,fov)
                shift,turn = parts.pose(t,camera,building)
                mid = parts.center[i]+shift[i]+np.einsum("nij,nj->ni",turn[i],offset)
                box = np.column_stack((mid,(high-low)*.5,turn[i].reshape(-1,9),[clear.get(k,1) for k in names]))
                frame[key,building] = box,None


def plan(sample, lo, hi, path, shot, actions, fov, eye, to, subject=None, via=(), at=None, clearance=None, bank=1,
         items=None, still=False, keys=(), on=None):
    start = perf_counter()
    points = np.array([eye,*via,to],float)
    step = length(np.diff(points,axis=0))
    if np.any(step < 1e-5):
        raise Problem(path, "Give each leg two different places")
    dates = np.r_[lo,at,hi] if at is not None else lo+(hi-lo)*np.r_[0,step.cumsum()]/step.sum()
    if len(dates) != len(points) or np.any(np.diff(dates)<=0):
        raise Problem(path+".at", f"Give one increasing second per place in via, between {lo:g} and {hi:g}")
    if on:
        # Each mark belongs to its carrier at the instant the eye goes through it.
        points = np.array([shot.sample(t).find(on).point(p)[0] for t,p in zip(dates,points)])
        step = length(np.diff(points,axis=0))
        at = dates[1:-1]
        if np.any(step < 1e-5): raise Problem(path,"Give each leg two different places in the world")
    if not 0<=bank<=2 or clearance is not None and not .05<=clearance<=100:
        raise Problem(path, "Choose bank from 0 to 2 and clearance from .05 to 100 metres")
    speed = step/np.diff(dates)
    room = clearance or .22+.08*speed.max()
    events = [t for _,(_,seats,hit,_) in actions.values() for t in [*seats,hit] if t is not None and lo<t<hi]
    times = np.unique(np.round([*np.linspace(lo,hi,min(121,max(5,int(np.ceil(10*(hi-lo)))+1))), *keys, *dates, *events],10))
    times[0],times[-1] = lo,hi
    cache = {}
    frames, aims, radii = zip(*(snapshot(*sample(float(t)),items or {},subject,path,cache) for t in (times[:1] if still else times)))
    if actions:
        # Arrivals depend on the view. Estimate it from the marks before looking for a way through.
        debris(shot,actions,frames,times,CubicSpline(dates,points,bc_type="natural")(times),aims,fov)
    road = None if clearance else min((k[2][2] for k in cache if isinstance(k,tuple)),default=None)
    if road is not None:
        room = min(room,4.2)                     # the street limits the search radius too
    world = Airspace(times,frames,room,road)

    def space(v,z):
        if clearance: return np.full_like(v,clearance)
        # At car height the lanes, rather than the speed, set the limit.
        gap = .22+.08*v
        if road is not None:
            gap = np.minimum(gap,np.clip(.43*(z-road),.6,4.2))
        return gap

    gaps = space(1.1*speed,np.maximum(points[:-1,2],points[1:,2]))
    for k,place in enumerate(points):
        def when(q):
            # Moving a mark can change both the passing time and the room needed there.
            trial = points.copy()
            trial[k] = q
            d = length(np.diff(trial,axis=0))
            if at is None:
                return lo+(hi-lo)*d[:k].sum()/max(1e-8,d.sum()),space(d.sum()/(hi-lo),max(q[2],place[2]))
            v = d/np.diff(dates)
            return dates[k],space(v[max(0,k-1):k+1].max(),max(q[2],place[2]))
        free = world.nearest(place,when)
        if not np.array_equal(place,free):
            mark = "eye" if not k else "to" if k==len(points)-1 else f"via[{k-1}]"
            if free is None: raise Problem(path,f"No room at {mark}. Move it outside the obstacle or give the flight more time")
            raise Problem(path, f"No room at {mark}. Try {free}")
    radius = min(radii)
    target = CubicSpline(times,np.broadcast_to(aims,(len(times),3)),bc_type="natural")
    pins = np.arange(len(points))
    timed = at is not None
    samples = min(1801,max(97,round((hi-lo)*48)+1,round(step.sum()*3)))
    grid = np.unique(np.round([*np.linspace(lo,hi,samples),*times],10))

    def check(line,pins):
        p,t = course(line,pins,dates,grid,timed)
        goal = target(t)
        d,dt = np.diff(p,axis=0),np.diff(t)[:,None]
        gap = space(np.minimum(length(d)/dt[:,0],speed.max()*1.1),np.minimum(p[:-1,2],p[1:,2]))
        # A cubic never bows farther from a chord than either of its two inner Bezier controls.
        slope = CubicSpline(t,p)(t,1)
        bow = np.maximum(length(slope[:-1]*dt-d),length(slope[1:]*dt-d))/3
        tight = world.hit(p[:-1],p[1:],t[:-1],t[1:],gap+bow)
        if tight.any():
            # A narrow gap can use part of the extra room for speed. Respect an explicit clearance.
            i = np.flatnonzero(tight)
            if clearance or world.hit(p[i],p[i+1],t[i],t[i+1],.75*gap[i]+bow[i]).any(): return None
        look = goal-p
        if np.any(length(look[:,:2])<.06*length(look)+1e-6): return None
        # Check every chord for contact. A few dozen looks suffice to judge a reveal.
        j = np.linspace(0,len(t)-1,min(81,len(t)),dtype=int)
        look = look[j]
        front = goal[j]-np.minimum(1.2*radius/length(look),.9)[:,None]*look
        hidden = world.hit(p[j],front,t[j],t[j],.035,True)
        if radius and hidden.any():
            right = np.cross(look,[0,0,1])
            right = right/length(right)[:,None]
            for side in (right,-right,np.broadcast_to([0,0,1],look.shape)):
                i = hidden.nonzero()[0]
                if not len(i): break
                hidden[i] &= world.hit(p[j[i]],front[i]+.85*radius*side[i],t[j[i]],t[j[i]],.02,True)
        if isinstance(subject,str) and hidden[t[j]>=(lo+hi)*.5].all():
            unseen.append(subject)
            return None
        return hidden.mean()+.2*tight.any(),p,t,goal

    unseen = []
    best = check(points,pins)
    for fine in (False,True):
        if best and best[0]<.14: break
        goals = target(.5*(dates[:-1]+dates[1:]))
        if fine and radius:
            # Try to reveal the near edge of a broad subject as we round the corner.
            goals += radius*np.sign(.5*(points[:-1]+points[1:])-goals)*[1,1,0]
        legs = [world.route(a,b,x,y,g,pad,fine)
                for a,b,x,y,g,pad in zip(points,points[1:],dates,dates[1:],goals,gaps)]
        if any(leg is None for leg in legs): continue
        # Give the filter the same number of points per metre on both sides of a mark.
        spans = [np.r_[0,length(np.diff(leg,axis=0)).cumsum()] for leg in legs]
        pitch = sum(s[-1] for s in spans)/sum(len(s)-1 for s in spans)
        counts = [max(3,round(s[-1]/pitch)) for s in spans]
        pins = np.r_[0,np.cumsum(counts)]
        line = np.vstack([points[0],*(CubicSpline(s,leg)(np.linspace(0,s[-1],n+1)[1:]) for s,leg,n in zip(spans,legs,counts))])
        for blur in (3.,1.6,.8,.35):
            smooth = gaussian_filter1d(np.pad(line,((12,12),(0,0)),mode="reflect",reflect_type="odd"),blur,axis=0)[12:-12]
            # Spread each correction on both sides of the mark to pass it without a kink.
            w = np.exp(-.5*((np.arange(len(line))[:,None]-pins)/(1.7*blur))**2)
            smooth += w @ np.linalg.solve(w[pins],points-smooth[pins])
            choice = check(smooth,pins)
            if choice:
                if not best or choice[0]<best[0]: best = choice
                if choice[0]<.2: break
    if not best and unseen:
        raise Problem(path,f"Something stands in front of {subject} the whole second half. Move the last place or add one in via")
    if not best:
        raise Problem(path,"No clear way between these places. Add a place in via or give the flight more time")
    _,p,t,goal = best
    eye = CubicSpline(t,p)
    v, acc = eye(t,1), eye(t,2)
    gaze = goal-p
    right = np.column_stack((gaze[:,1],-gaze[:,0],np.zeros(len(t))))/length(gaze[:,:2])[:,None]
    # Speed changes alone are not turns. A sideways look sees little of a bank.
    across = np.column_stack((v[:,1],-v[:,0],np.zeros(len(t))))/np.maximum(length(v)[:,None],1e-6)
    side = (across*acc).sum(1)*(right*across).sum(1)
    lean = 12*np.tanh(side/(6+.6*length(v)))
    # Only sustained turns deserve a lean. Leave the horizon level at the ends.
    grid = np.linspace(lo,hi,len(t))
    roll = gaussian_filter1d(np.interp(grid,t,lean),max(1,.16/(grid[1]-grid[0])))
    roll *= bank*np.sin(np.clip(np.minimum(grid-lo,hi-grid)/.38,0,1)*np.pi/2)**2
    closest,reach = None,max(1.,room)
    while len(world.mid):
        closest = world.hit(p,p,t,t,reach,measure=True)
        if closest<=reach:
            closest = round(float(closest),3)
            break
        reach *= 2
    return Flight(t,p,goal,np.interp(t,grid,roll),start,closest)


class Flight:
    def __init__(self,t,eyes,goal,roll,start,closest):
        self.closest = closest
        self.eyes = eyes
        self.line = CubicSpline(t,np.column_stack((eyes,goal,roll)))
        self.seconds = round(perf_counter()-start,3)

    def __call__(self,t):
        a = self.line(max(self.line.x[0], min(t, self.line.x[-1])))       # another view can be on screen before or after this flight
        return dict(eye=tuple(a[:3]),target=tuple(a[3:6]),roll=float(a[6]))

    def inspect(self,t,camera):
        a = self.line(t).round(5)
        return dict(eye=a[:3].tolist(),target=a[3:6].tolist(),roll=round(float(camera.roll),5),
                    metres_per_second=round(float(length(self.line(t,1)[:3])),3),plan_seconds=self.seconds,min_clearance_m=self.closest)
