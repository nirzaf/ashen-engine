"""The two sides of the same cut. Keep the skin, close the wound and move the solid about its own middle."""
from copy import copy
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, QhullError, Voronoi

from ashen_core import Mesh
from .crew import each
from .flatten import motion_ids
from .machine import fits
from .once import whole
from .schema import Problem
from .swarm import turns
from .world import settle


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def islands(edges, n):
    return connected_components(coo_matrix((np.ones(len(edges)), edges.T), (n,n)), directed=False)[1]


def cap(lines, normal, rough, rng):
    """Triangulate between the cut edges. An outline may surround several holes, or be one of many."""
    u = unit(np.cross(normal, np.eye(3)[np.argmin(abs(normal))]))
    axes = np.array([u, np.cross(normal,u)]).T
    origin = lines[0,0]
    flat = (lines-origin) @ axes
    size = abs(flat).max()
    if not size:
        return None
    # The same edge arrives twice, sometimes from triangles with different normals and colours.
    _, first, edges = np.unique(np.round(flat.reshape(-1,2)/size, 9), axis=0, return_index=True, return_inverse=True)
    p = flat.reshape(-1,2)[first]/size
    edges = edges.reshape(-1,2)
    owner = np.flatnonzero(edges[:,0]!=edges[:,1])
    edges = edges[owner]
    lo,hi = np.zeros(len(owner)),np.ones(len(owner))
    if len(edges)<3:
        return None
    outside = len(p)
    if rough:
        dots = (np.indices((10,10)).reshape(2,-1).T+rng.uniform(.1,.9,(100,2)))/10
        p = np.vstack((p, p.min(0)+dots*np.ptp(p,axis=0)))
    # A long edge beside a narrow hole can lose its place in a Delaunay triangulation.
    # Split it on both skins too, so there are no T junctions along the rim.
    for _ in range(16):
        try:
            net = Delaunay(p)
        except QhullError:
            return None
        f, n = net.simplices, len(p)
        a,b = np.roll(f,1,1),np.roll(f,-1,1)
        pair = lambda a,b: np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b)
        rim, sides = pair(*edges.T), pair(a,b)
        missing = ~np.isin(rim,sides)
        if not missing.any():
            break
        l,r = edges[missing].T
        mid = np.arange(n,n+len(l))
        half = (lo[missing]+hi[missing])*.5
        owner = np.r_[owner[~missing],owner[missing],owner[missing]]
        lo = np.r_[lo[~missing],lo[missing],half]
        hi = np.r_[hi[~missing],half,hi[missing]]
        p = np.vstack((p,(p[l]+p[r])*.5))
        edges = np.vstack((edges[~missing],np.c_[l,mid],np.c_[mid,r]))
    else:
        return None
    # All triangles reached without crossing the outline are on the same side of it.
    i,j = np.where((net.neighbors>=0)&~np.isin(sides,rim))
    labels = islands(np.c_[i,net.neighbors[i,j]],len(f))
    x,y = p[f[np.unique(labels, return_index=True)[1]]].mean(1).T
    (ax,ay),(bx,by) = p[edges].transpose(1,2,0)
    inside = []
    for h,k in zip(x,y):
        m = (ay>k)!=(by>k)
        inside.append(np.count_nonzero(ax[m]+(k-ay[m])*(bx[m]-ax[m])/(by[m]-ay[m])>h)%2)
    f = f[np.array(inside,dtype=bool)[labels]]
    if not len(f):
        return None
    q = origin+size*p @ axes.T
    if rough:
        # The two pieces meet on one ragged surface. Keep the boundary on the original skin.
        d = q[outside:outside+100]
        d += normal*rng.uniform(-.022,.022,(len(d),1))*size
    return q[f], owner, lo[:,None], hi[:,None]


def cut(tri, normal, at, glass, rough, rng, wrapped=False):
    """A corner carries XYZ, normal and six values of finish or wrap. Interpolate them together."""
    d = (tri[:,:,:3]-at) @ normal
    count = (d>0).sum(1)
    cross = (count==1)|(count==2)
    if not cross.any():
        return tri[count==0],tri[count==3]
    # Start each crossing triangle at the corner on its own side.
    small = count[cross]==1
    side = (d[cross]>0)==small[:,None]
    row = (side.argmax(1)[:,None]+np.arange(3))%3
    a,b,c = tri[cross][np.arange(len(row))[:,None],row].transpose(1,0,2)
    da,db,dc = np.take_along_axis(d[cross],row,1).T[:,:,None]
    e,f = a+(b-a)*(da/(da-db)),a+(c-a)*(da/(da-dc))
    cover = cap(np.stack((e[:,:3],f[:,:3]),1),normal,rough,rng)
    if cover is None:
        return None
    points,i,lo,hi = cover
    # e--f bounds a triangle on one side and a quad on the other.
    left,right = (e[i]+(f[i]-e[i])*t for t in (lo,hi))
    single = np.stack((a[i],left,right),1)
    double = np.stack((left,b[i],right),1)
    last = np.stack((b,c,f),1)
    face = np.empty((*points.shape[:2],tri.shape[2]))
    face[:,:,:3] = points
    face[:,:,3:6] = unit(normal+unit(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])))[:,None]
    finish = face[:,:,6:]
    finish[:] = e[:,6:].mean(0)
    if wrapped=="building":
        finish[:] = .025,.021,.019,.5,0,6/128
    elif wrapped:
        finish[:,:,2:5] *= .68
    elif glass:
        finish[:,:,:3] = .35*finish[:,:,:3]+.65*np.array([.92,.97,1.])
        finish[:,:,3:6] = .63,.02,.26
        finish[:,:,6:] *= .35
    elif rough:
        shade = rng.uniform(.57,.78,(len(face),1,1))
        finish[:,:,:3] *= shade
        finish[:,:,3:6] = .89,.02,.65
        finish[:,:,6:] *= shade
    other = face[:,::-1].copy()
    other[:,:,3:6] *= -1
    return (np.concatenate((tri[count==0],single[~small[i]],double[small[i]],last[small],face)),
            np.concatenate((tri[count==3],single[small[i]],double[~small[i]],last[~small],other)))


def skin(one, matrix, rgb):
    """Open an indexed or plain mesh in metres. Unpack the vertex colours before taking averages."""
    mesh = one.mesh
    if hasattr(mesh,"skin"):
        from .export import still
        mesh = still(mesh)
    look, m = one.material, matrix[:,:3]
    p,n = mesh.positions @ m.T+matrix[:,3], unit(mesh.normals @ np.linalg.inv(m))
    if hasattr(mesh,"wrap"):
        colors = np.ascontiguousarray(mesh.wrap[:,2]).view("u1").reshape(-1,4)
        finish = np.c_[mesh.wrap[:,:2],colors]
        if getattr(mesh,"map_uv",None) is not None:
            finish = np.c_[finish,mesh.map_uv.reshape(len(p),-1)]
    elif hasattr(mesh,"surface"):
        finish = mesh.surface
    else:
        # The last number says how much of the source colour survives on a cut.
        finish = np.broadcast_to([*rgb,look.roughness,look.metallic,look.grain,1.],(len(p),7))
    v = np.column_stack((p,n,finish))
    return v[getattr(mesh,"corners",slice(None))].reshape(-1,3,v.shape[1])


def fragment(one, matrix, tri):
    # Back to the original local coordinates so a material painted by a shader stays put.
    v,m = tri.reshape(-1,tri.shape[2]),matrix[:,:3]
    p = (v[:,:3]-matrix[:,3]) @ np.linalg.inv(m).T
    n = unit(v[:,3:6] @ m)
    n[np.linalg.norm(n,axis=1)<.5] = [0,0,1]
    mesh = settle(Mesh(p,n))
    if hasattr(one.mesh,"wrap") or hasattr(one.mesh,"skin"):
        ink = np.clip(v[:,8:12]+.5,0,255).astype("u1")
        mesh.wrap = np.column_stack((v[:,6:8].astype("f4"),ink.view("f4")))
        mesh.paint = getattr(one.mesh,"rest",one.mesh).paint
        mesh.corners = np.arange(len(v),dtype="u4")
        mesh.corners.flags.writeable = mesh.wrap.flags.writeable = False
        if v.shape[1]>12:
            mesh.map_uv = v[:,12:].astype("f4").reshape(len(v),-1,2)
    else:
        mesh.surface = np.ascontiguousarray(v[:,6:12],"f4")
        if hasattr(one.mesh,"course"):
            mesh.alive = one.mesh.alive
        mesh.mixed = getattr(getattr(one.mesh,"rest",one.mesh),"mixed",False)
        mesh.surface.flags.writeable = False
        if v.shape[1]==13:
            mesh.tint = v[:,12].astype("f4")
    return mesh


def separate(tri):
    """Letters and the buildings of a city already come apart."""
    p = tri[:,:,:3].reshape(-1,3)
    _,v = np.unique(np.round((p-p.min(0))/max(1e-12,np.ptp(p,axis=0).max()),7),axis=0,return_inverse=True)
    f = v.reshape(-1,3)
    group = islands(np.vstack((f[:,:2],f[:,1:])),int(v.max())+1)[f[:,0]]
    order = group.argsort(kind="stable")
    return np.split(tri[order],np.flatnonzero(np.diff(group[order]))+1)


def pane(tri, axes, span, hit, rng):
    """Rings of seeds round the puncture make short chips there and long blades at the rim."""
    a = np.arange(14)*np.pi/7+rng.uniform(0,.4)
    seeds = [np.zeros(2)]
    for k,r in enumerate((.028,.068,.145,.285,.49,.78)):
        b = a+rng.normal(0,.075,len(a))+(k%2)*np.pi/28
        seeds.extend(np.c_[np.cos(b),np.sin(b)]*rng.uniform(.86,1.15,(len(a),1))*r*span)
    seeds = np.array(seeds)
    pairs = Voronoi(seeds).ridge_points
    for i,s in enumerate(seeds):
        part = tri
        near = pairs[(pairs==i).any(1)].sum(1)-i
        for j in near[np.argsort(np.linalg.norm(seeds[near]-s,axis=1))]:
            n = unit(axes @ (seeds[j]-s))
            at = hit+axes @ ((s+seeds[j])*.5)
            halves = cut(part,n,at,True,False,rng)
            if halves is None or not len(halves[0]):
                break
            part = halves[0]
        else:
            yield part


def bounds(parts):
    return np.min([q[2] for q in parts],0),np.max([q[3] for q in parts],0)


def block(i,tri):
    p = tri[:,:,:3].reshape(-1,3)
    return i,tri,p.min(0),p.max(0)


def divide(parts, count, breaking, rng, wrapped):
    """Run a single fault through the structure. Carry small fittings with the wall they belong to."""
    if count<=1:
        yield parts
        return
    lo,hi = bounds(parts)
    size = hi-lo
    for _ in range(3):
        axis = (size*rng.uniform(.75,1.25,3)*[1,1,1.35]).argmax()
        n = np.eye(3)[axis]
        if breaking:
            n = unit(n+rng.normal(0,.48,3))
        ratio = rng.uniform(.36,.64) if breaking else (count//2)/count+rng.uniform(-.008,.008)
        at = lo+size*ratio
        left,right = [],[]
        for i,tri,a,b in parts:
            d = ((a+b)*.5-at) @ n
            if tri is None or abs(d)>=.5*((b-a)@abs(n)) or (b-a).max()<size.max()*.23:
                (left if d<0 else right).append((i,tri,a,b))
                continue
            pair = cut(tri,n,at,False,breaking,rng,wrapped.get(i))
            if pair is None:
                if len(parts)==1:
                    break
                (left if d<0 else right).append((i,tri,a,b))
                continue
            for half,side in zip(pair,(left,right)):
                if len(half):
                    side.append(block(i,half))
        else:
            if left and right:
                k = max(1,min(count-1,round(count*ratio)))
                yield from divide(left,k,breaking,rng,wrapped)
                yield from divide(right,count-k,breaking,rng,wrapped)
                return
    yield parts


def times(build, breaks, path):
    """The first second, the seats on the beat, the blow and its point."""
    start, seats = 0., []
    if build is not None:
        if isinstance(build,dict) and "cues" in build:
            seats = build["cues"]
        else:
            spec = build if isinstance(build,dict) else {"to":build}
            start,end = spec.get("from",0),spec["to"]
            if spec.get("beat",120)<=0:
                raise Problem(path+".build.beat","Use a positive tempo in beats per minute")
            if end<=start:
                raise Problem(path+".build","Finish after the start")
            step = 60/spec["beat"] if "beat" in spec else (end-start)/min(12,max(1,round((end-start)*6)))
            # Count back from the last landing. Leave the first wave time to come into view.
            first = start+min(.21,(end-start)*.3)
            count = (end-first)/step if step else float("inf")
            if not np.isfinite(count) or not fits(128*np.ceil(count)):    # seconds also go into a set of moments to check
                raise Problem(path+".build.beat", f"{spec.get('beat')} beats a minute over {end-start:g} seconds makes {count:.3g} cues. Lower the tempo or shorten the build.")
            seats = np.arange(end,first,-step)[::-1].tolist()
        if not seats or seats[0]<=0 or any(b<=a for a,b in zip(seats,seats[1:])):
            raise Problem(path+".build.cues","List the landing seconds in increasing order, after zero")
    blow = breaks if isinstance(breaks,dict) else {"at":breaks}
    at = blow["at"]
    if at is not None and seats and at<seats[-1]:
        raise Problem(path+".break","Finish building before it breaks")
    return start,seats,at,blow.get("hit")


def lifetime(schedule):
    """A support stands from its last landing up to, but excluding, its blow."""
    _,seats,at,_ = schedule
    return (seats[-1] if seats else 0.), (at if at is not None else float("inf"))


def actions(data):
    groups = {}
    for key,item in data["objects"].items():
        outer = None
        for name in [*(l for l in data.get("layout",{}).get(key,()) if isinstance(l,str)),key]:
            spec = item if name==key else data["groups"][name]
            if "build" in spec or "break" in spec:
                where = data.get("paths",{}).get(name,"$.objects."+name)
                if outer:
                    raise Problem(where,f"{outer} builds or breaks the whole group, so leave build and break off its parts")
                outer = data.get("origins",{}).get(name,(name,))[0]
                if item["shape"] in ("person","figure","place","sparks","spray","reeds","dust","smoke","pool","picture","sculpture"):
                    raise Problem(where,"Give break or build a solid shape, text, or a closed model")
                groups.setdefault(outer,([],times(spec.get("build"),spec.get("break"),where)))[0].append(key)
    return groups


def matrices(one):
    if hasattr(one,"records"):
        return one.records[:,:12].reshape(-1,3,4).astype(float)
    return np.column_stack((one.transform,one.position))[None]


def aligned(o, other):
    """Take motion and colour by copy number. A missing copy keeps its pose at the event."""
    here,there = motion_ids(o),motion_ids(other)
    if here is None: return other
    if there is None or here.dtype.names != there.dtype.names: return o
    if np.array_equal(here,there): return other
    _,i,j = np.intersect1d(here,there,assume_unique=True,return_indices=True)
    live = copy(o)
    live.material,live.records = other.material,o.records.copy()
    live.records[i] = other.records[j]
    return live


def hull_of(p):
    try:
        hull = ConvexHull(p)
    except QhullError:
        return p,1e-9,(np.eye(3),np.ones(3))
    x,y,z = p[hull.simplices].transpose(1,0,2)
    area = np.linalg.norm(np.cross(y-x,z-x),axis=1)
    normals,ids = np.unique(hull.equations[:,:3].round(4),axis=0,return_inverse=True)
    return p[hull.vertices],hull.volume,(normals,np.bincount(ids.ravel(),area))


class Pieces:
    def __init__(self, objects, breaking, hit, rng, origins):
        from .scene import corners
        self.objects,self.matrices = objects,[matrices(o) for o in objects]
        self.pieces,self.glass,self.bounds = [],None,[]
        self.draw = [[] for _ in objects]
        boxes, units = [],[]
        for j,(o,ms) in enumerate(zip(objects,self.matrices)):
            p = corners(o.mesh) @ ms[:,:,:3].transpose(0,2,1)+ms[:,None,:,3]
            boxes.extend(p)
            units.extend((j,k) for k in range(len(ms)))
        if not units:
            raise Problem("pieces","Give a solid or at least one copy at the event time")
        box = np.array(boxes)
        # A lens may single out one copy. Cut and throw them in the original order.
        if origins:
            ranks = [(name,number) for name,order in origins for number in product(*order)]
            order = sorted(range(len(units)),key=ranks.__getitem__)
            units,box = [units[i] for i in order],box[order]
        low,high = box.min((0,1)),box.max((0,1))
        self.hit = np.asarray(hit) if hit is not None else (low+high)/2
        self.span = max(1e-9,np.linalg.norm(high-low))
        def store(parts):
            points = []
            for i,tri,a,b in parts:
                j,k = units[i]
                mesh = None if tri is None else fragment(objects[j],self.matrices[j][k],tri)
                self.draw[j].append((len(self.pieces),k,mesh))
                points.append(box[i] if tri is None else tri[:,:,:3].reshape(-1,3))
                if a is None: a,b = box[i].min(0),box[i].max(0)
                self.bounds.append((len(self.pieces),objects[j].owner,a,b))
            self.pieces.append(np.vstack(points))
        # Assemble authored parts whole. A long row can stand for thousands of very fine meshes.
        from .sculpt import triangle_count
        if len(units)>1 and not breaking:
            for i in range(len(units)):
                store([(i,None,None,None)])
            return
        parts,wrapped = [],{}
        # Keep a large row of windows in a single draw as it goes with the wall.
        budget = 750000
        whole = set()
        for j,(o,ms) in enumerate(zip(objects,self.matrices)):
            cost = triangle_count(o.mesh)*len(ms)
            small = np.linalg.norm(ms[:,:,:3] @ np.ptp(o.mesh.positions,axis=0),axis=1).max(initial=0)<.10*self.span
            if len(units)>1 and (cost>budget or len(ms)>256 or small):
                whole.add(j)
            else:
                budget -= cost
        for i,(j,k) in enumerate(units):
            one,m = objects[j],self.matrices[j][k]
            if j in whole:
                parts.append((i,None,box[i].min(0),box[i].max(0)))
                continue
            rgb = one.records[k,24:27] if hasattr(one,"records") else one.material.linear_rgb()
            if hasattr(one.mesh,"wrap") or hasattr(one.mesh,"skin"):
                wrapped[i] = True
            elif hasattr(one.mesh,"course"):
                wrapped[i] = "building"
            tri = skin(one,m,rgb)
            if len(units)==1:
                axes = unit(m[:,:3].T)
                dims = np.ptp(box[i] @ axes.T,axis=0)
                thin,u,v = dims.argsort()
                if breaking and one.material.transmission>.2 and dims[thin]<.18*dims[u] and not wrapped:
                    self.glass = axes[thin]*(-1 if axes[thin,1]<0 else 1)
                    face = axes[[u,v]].T
                    center = (low+high)/2
                    reach = .44*dims[[u,v]]
                    self.hit = center+face @ np.clip((self.hit-center) @ face,-reach,reach)
                    for piece in pane(tri,face,self.span,self.hit,rng):
                        store([block(i,piece)])
                    if self.pieces:
                        return
                    self.glass = None
                if hasattr(one.mesh,"course"):
                    course = one.mesh.course
                    for j in np.unique(course):
                        level = tri[course==j]
                        if breaking:
                            # Split each solid separately so a fault misses the gaps behind the trim.
                            for piece in divide([block(i,q) for q in separate(level)],3,True,rng,wrapped):
                                store(piece)
                        else:
                            store([block(i,level)])
                    return
                groups = separate(tri)
                if len(groups)>1:
                    for part in groups:
                        count = (5 if len(groups)<40 else 2) if breaking and len(groups)<500 else 1
                        for piece in divide([block(i,part)],count,breaking,rng,wrapped):
                            store(piece)
                    return
            parts.append(block(i,tri))
        count = 19 if breaking else 12
        for piece in divide(parts,count,breaking,rng,wrapped):
            store(piece)

    def cracks(self,scene,t,pane):
        """Before a pane opens, let light catch the rims of its future shards, outwards from the hit."""
        from .scene import Surface
        normal = self.glass
        if normal is None:
            return
        if not hasattr(self,"lines"):
            edges = []
            for p in self.pieces:
                a = p.reshape(-1,3,3)
                b = np.roll(a,-1,1)
                side = np.ptp(a @ normal,axis=1)>.0001*self.span
                rim = side[:,None] & (abs((a-b) @ normal)<1.e-7*self.span)
                edges.append(np.stack((a[rim],b[rim]),1))
            lines = np.concatenate(edges)
            self.lines = lines[np.linalg.norm(lines[:,0]-self.hit,axis=1)<np.linalg.norm(lines[:,1]-self.hit,axis=1)]
        a,b = self.lines.transpose(1,0,2)
        d = np.linalg.norm(a-self.hit,axis=1)
        width = .0014*self.span*np.clip((1+t/.14)*.75-d/self.span,0,.18)/.18
        seen = width>0
        if seen.any():
            a,b = a[seen],b[seen]
            n = np.where(((a-self.hit) @ normal>0)[:,None],normal,-normal)
            w = unit(np.cross(n,b-a))*width[seen,None]
            p = np.stack((a-w,a+w,b),1)+.0002*self.span*n[:,None]
            lines = scene.add(Mesh(p.reshape(-1,3),np.repeat(n,3,0)),Surface("#a3daea",.23,.54,emission=.3),casts_shadow=False)
            old = self.matrices[0][0]
            lines.transform = pane.transform @ np.linalg.inv(old[:,:3])
            lines.position = pane.position-lines.transform @ old[:,3]
            lines.owner = pane.owner

    def prepare(self, schedule, floor, rng, previous, dt):
        start,seats,at,_ = schedule
        low,high = np.array([p.min(0) for p in self.pieces]),np.array([p.max(0) for p in self.pieces])
        for parts in self.draw:
            if parts and parts[0][2] is None:
                parts.sort(key=lambda p:p[1])
        self.center = c = (low+high)/2
        self.radius = np.linalg.norm(high-low,axis=1)/2
        n = len(c)
        self.axis = unit(rng.normal(size=c.shape))
        if seats:
            # Work up in courses, the heaviest of a course first.
            course = np.round((low[:,2]-low[:,2].min())/max(1e-8,np.ptp(low[:,2]))*12)
            order = np.lexsort((c[:,0],-np.prod(high-low,axis=1),course))
            self.when = np.empty(n)
            self.when[order] = np.asarray(seats)[np.rint(np.linspace(0,len(seats)-1,n)).astype(int)] if n>1 else seats[-1]
            self.flight = np.minimum(self.when-start,rng.uniform(.36,.64,n))
            self.angle = rng.uniform(-2.1,2.1,n)
            self.side = rng.uniform(-2.2,2.2,n)
            self.land = self.when
            return
        d = c-self.hit
        r = np.linalg.norm(d,axis=1)/self.span
        near = np.exp(-r/.28)
        self.floor = floor
        # A millimetre chip would hop right out of the picture on a full-sized bounce.
        self.scale = min(1.,np.sqrt(self.span/.15))
        if self.glass is not None:
            self.when = at+(r-r.min())*self.scale/11.5
            self.vel = self.glass*((.45+2.45*near)*rng.uniform(.8,1.25,n))[:,None]+unit(d)*((.22+1.35*near)*rng.uniform(.75,1.25,n))[:,None]
            self.vel[:,2] += .15*near
            self.vel *= self.scale
            self.floor = floor+np.arange(n)*self.span*.000006
            self.axis = unit(np.cross(self.glass,unit(d))+rng.normal(0,.48,c.shape))
            self.speed = (2.6+7.5*near)*rng.uniform(.7,1.35,n)
            self.gravity = 9.81
        else:
            self.when = at+(r-r.min())*.32*self.scale
            size = self.span
            self.gravity = max(12.,size*5.3)
            power = np.sqrt(size*self.gravity)*.32
            self.vel = (unit(d)*[1,1,.21]+rng.normal(0,.32,c.shape))*power*(.6+near[:,None])
            self.vel[:,2] += power*rng.uniform(.14,.52,n)
            # A tall wall needs room for its storeys to fall clear of one another.
            if (high[:,2].max()-low[:,2].min())>.72*size:
                middle = (high.max(0)+low.min(0))*.5
                self.vel[:,:2] += unit(c[:,:2]-middle[:2])*(.57*power)
            self.speed = rng.uniform(1.8,5.6,n)
        self.speed /= self.scale
        # Carry each centre along at the velocity it had just before the blow, even inside a turning group.
        self.at,self.carry = at,np.zeros_like(c)
        for parts,ms,old in zip(self.draw,self.matrices,previous):
            if not parts or ms.shape!=old.shape or np.array_equal(ms,old):
                continue
            i,k = np.array([q[:2] for q in parts]).T
            local = np.linalg.solve(ms[k,:,:3],(c[i]-ms[k,:,3])[:,:,None])
            delta = ms[k]-old[k]
            self.carry[i] = ((delta[:,:,:3] @ local)[:,:,0]+delta[:,:,3])/dt
        self.vel += self.carry
        # Find the first contact with the ground on the falling part of the arc.
        self.hulls,volume,faces = zip(*each(hull_of,(p-m for p,m in zip(self.pieces,c))))
        self.volume = np.array(volume)
        vz = self.vel[:,2]
        height = c[:,2]+self.carry[:,2]*(self.when-at)
        # A support that breaks before a piece arrives never interrupts its flight.
        offset = self.floor-floor
        b = np.full(n,np.inf)
        shelf = np.empty(n,int)
        for i,(level,end) in enumerate(self.levels):
            a = np.maximum(0,vz/self.gravity)
            last = a+np.sqrt(np.maximum(0,2*(height-level)/self.gravity)+a*a)
            for _ in range(14):
                t = (a+last)*.5
                z = height+vz*t-.5*self.gravity*t*t
                up = z>self.bottom(turns(self.axis,t*self.speed),level+offset)
                a,last = np.where(up,t,a),np.where(up,last,t)
            hit = np.isinf(b)&(self.when+last<end)
            b[hit],shelf[hit] = last[hit],i
            if np.isfinite(b).all(): break
        self.land = self.when+b
        level,until = np.asarray(self.levels)[shelf].T
        self.floor = level+offset
        # All pieces on a shelf leave it together, from rest. Only a landing starts another wait.
        self.falls = []
        for i,(level,start) in enumerate(self.levels[:-1]):
            ids = np.flatnonzero(shelf==i)
            if not len(ids): continue
            for j in range(i+1,len(self.levels)):
                below,end = self.levels[j]
                drop = level-below
                land = start+np.sqrt(2*drop/self.gravity)
                if land<end:
                    self.falls.append((ids,start,land,drop))
                    shelf[ids] = j
                    break
        # Tip onto a broad face near the contact. A pane always comes to rest flat.
        rest = []
        for (normals,area),M in zip(faces,turns(self.axis,b*self.speed)):
            if self.glass is not None:
                rest.append(self.glass*(-1 if M[2]@self.glass>0 else 1))
            else:
                score = area*(1.1-normals @ M[2])**4
                rest.append(normals[score.argmax()])
        self.hop = np.clip((self.gravity*b-vz)*.32/self.gravity,.13*self.scale,.26*self.scale)
        self.hop = np.minimum(self.hop,until-self.land)
        down = (turns(self.axis,(b+.5*self.hop)*self.speed) @ unit(np.array(rest))[:,:,None])[:,:,0]
        self.tip = unit(np.cross(down,[0,0,-1]))
        self.angle = np.arccos(np.clip(-down[:,2],-1,1))

    def bottom(self,M,floor):
        return floor-np.array([(p @ m[2]).min() for p,m in zip(self.hulls,M)])

    def pose(self,t,camera,building):
        if building:
            # From over the top edge of this view. The last stretch is a straight, fast drop.
            m = camera.matrix(1.)
            up,right = unit(m[1,:3]),unit(m[0,:3])
            u = np.clip((self.when-t)/self.flight,0,1)
            reach = np.linalg.norm(self.center-camera.eye,axis=1)
            half = reach/np.linalg.norm(m[1,:3])
            high = 1.25*half+(1.3+1/np.linalg.norm(m[1,:3]))*self.radius-(self.center-camera.eye) @ up
            bend = (self.side*half*u*u)[:,None]*right
            rise = (high*u)[:,None]*up
            return rise+bend, turns(self.axis,self.angle*u*u)
        g = np.maximum(t-self.when,0)
        after = np.maximum(t-self.land,0)
        fly = g-after
        u = np.minimum(1,after/self.hop)
        spin = fly+self.hop*u*(1-.5*u)
        M = turns(self.tip,self.angle*u*u*(3-2*u)) @ turns(self.axis,self.speed*spin)
        drift = self.carry*(np.minimum(t,self.when)-self.at)[:,None]
        shift = drift+self.vel*(fly+.095*self.scale*(1-np.exp(-6*after/self.scale)))[:,None]
        base = self.bottom(M,self.floor)-self.center[:,2]
        for ids,start,land,drop in self.falls:
            now = np.broadcast_to(t,self.land.shape)[ids]
            base[ids] -= np.where(now>=land,drop,.5*self.gravity*np.maximum(0,now-start)**2)
        shift[:,2] = np.where(after>0,base+.5*self.gravity*self.hop**2*u*(1-u),
                              np.maximum(base,drift[:,2]+self.vel[:,2]*fly-.5*self.gravity*fly**2))
        return shift,M

    def place(self,scene,indices,building,camera):
        from .scene import corners
        shift,R = self.pose(scene.surface_time,camera,building)
        for idx,o,ms,parts in zip(indices,self.objects,self.matrices,self.draw):
            if not parts:
                continue
            i,k = np.array([q[:2] for q in parts]).T
            m = R[i] @ ms[k]
            m[:,:,3] += self.center[i]+shift[i]-(R[i] @ self.center[i,:,None])[:,:,0]
            # Intact copies stay in one draw. Cut copies keep their own finish and shader data.
            crowd = hasattr(o,"records")
            live = aligned(o,scene.objects[idx])
            if crowd:
                normals = R[i] @ o.records[k,12:24].reshape(-1,3,4)[:,:,:3]
                if live.count!=o.count:
                    live = o
            old,new = o.material,live.material
            finish = lambda m: (m.roughness,m.metallic,m.grain)
            changed = finish(old)!=finish(new)
            tint = np.subtract(live.records[:,24:27],o.records[:,24:27]) if crowd else np.subtract(new.linear_rgb(),old.linear_rgb())
            painted = changed or tint.any()
            batches = [slice(None)] if crowd and parts[0][2] is None else [slice(q,q+1) for q in range(len(k))]
            placed,whole = [],[]
            for rows in batches:
                mesh = parts[rows.start or 0][2] or o.mesh
                one = live.subset(k[rows]) if crowd else copy(live)
                if painted and hasattr(mesh,"tint"):
                    mesh = copy(mesh)
                    mesh.surface = mesh.surface.copy()
                    mesh.surface[:,:3] += mesh.tint[:,None]*(tint[k[rows]] if crowd else tint)
                    if changed:
                        mesh.surface[mesh.tint==1,3:] = finish(new)
                    mesh.surface.flags.writeable = False
                M = m[rows]
                one.mesh = mesh
                one.transform,one.position = M[0,:,:3],M[0,:,3]
                one.in_pieces,one.known_as = True,None
                box = corners(mesh) @ M[:,:,:3].transpose(0,2,1)+M[:,None,:,3]
                one.whole = box.reshape(-1,3)
                if crowd:
                    one.records[:,:12] = M.reshape(-1,12)
                    one.records[:,12:24].reshape(-1,3,4)[:,:,:3] = normals[rows]
                    one.low,one.high = one.whole.min(0),one.whole.max(0)
                    if hasattr(one,"balls"):
                        one.balls[:,:3] = box.mean(1)
                placed.append(one)
                whole.append(one.whole)
            placed[0].whole = np.concatenate(whole)
            scene.objects[idx] = placed[0]
            scene.objects.extend(placed[1:])


def prepare(shot,key,schedule,building):
    _,seats,at,_ = schedule
    token = key,building,seats[-1] if building else at,getattr(shot,"piece_detail",None)
    if token not in shot.pieces:
        shot.pieces[token] = whole(planned,shot,token,shot.sites.get("lenses"))
    return shot.pieces[token]


def planned(shot,token,lenses):
    from .scene import corners
    key,building,time,_ = token
    scene,_ = shot.frame(min(time,shot.data["duration"]),raw=True)
    if key not in scene.actions:
        raise Problem(key,"Keep this in the shot at the time it breaks or finishes building")
    # A Python shot may compute the point of impact from a moving prop. Read it at the blow.
    indices,(start,seats,at,hit) = scene.actions[key]
    objects = [scene.objects[i] for i in indices]
    whole = list(scene.objects)                          # before any of it is cut finer
    layout = shot.data.get("origins",{})
    origins = [layout.get(o.owner,(o.owner,())) for o in objects] if layout else []
    split = {name for o,(name,_) in zip(objects,origins) if name!=o.owner}
    if token[-1]:
        from .surfaces import Refinement
        detail = Refinement(shot.data,token[-1])
        detail.levels.clear()          # keep copies in their original order
        if not building:
            for o in objects:          # keep a pane flat and the cuts through crowds small
                o.in_pieces = hasattr(o,"records") or o.material.transmission>.2 or layout.get(o.owner,(None,))[0] in split
        detail.apply(scene,getattr(shot,"meshes",()))
    rng = np.random.default_rng(735)
    plan = Pieces(objects,not building,hit,rng,origins if split else None)
    low = np.min([p.min(0) for p in plan.pieces],0)
    high = np.max([p.max(0) for p in plan.pieces],0)
    absent,ends = set(indices),{}
    for group,schedule in scene.actions.values():
        start_at,end_at = lifetime(schedule)
        if not start_at<=time<end_at: absent.update(group)
        else: ends.update(dict.fromkeys(group,end_at))
    def under(o):
        p = corners(o.mesh) @ o.transform.T+o.position
        a,b = p.min(0),p.max(0)
        return (a,b) if (b[:2]>=low[:2]).all() and (a[:2]<=high[:2]).all() else None
    def free(some):
        return ((o,ends.get(i,np.inf)) for i,o in enumerate(some) if i not in absent and not hasattr(o,"records") and getattr(o,"_nature_tag",None)!="water")
    below = [(box[1][2],end) for o,end in free(scene.objects) if (box := under(o)) and box[1][2]<=low[2]+1e-5]
    # Keep only supports that outlast everything above them. Zero is a fallback, never a shelf above a real floor.
    below.append((min(0.,low[2],*(z for z,_ in below)),np.inf))
    plan.levels = []
    for z,end in sorted(below,reverse=True):
        if not plan.levels or end>plan.levels[-1][1]: plan.levels.append((z,end))
    floor = plan.levels[0][0]
    # What they land on, the highest first. Relief may lie a little above the shape it grows from, and a piece may dip into it.
    tops = [(o,*box,end) for o,end in free(whole) if hasattr(o,"owner") and (box := under(o))]
    tops.sort(key=lambda top: -top[2][2])
    plan.tops = []
    since = time
    for z,until in plan.levels:
        plan.tops.extend((o,a,b,since,min(until,end)) for o,a,b,end in tops if end>since and abs(b[2]-z)<.03)
        since = until
    previous,dt = [],min(time,1/240)
    if not building and dt>0:
        before,_ = shot.frame(time-dt,raw=True)
        if key in before.actions:
            previous = [matrices(aligned(o,before.objects[i])) for o,i in zip(objects,before.actions[key][0])]
    plan.prepare((start,seats if building else [],at,hit),floor,rng,previous,dt)
    return plan


def apply(shot,scene,camera):
    for key,(indices,schedule) in scene.actions.items():
        _,seats,at,_ = schedule
        building = bool(seats and scene.surface_time<seats[-1])
        if building or at is not None and scene.surface_time>=at:
            prepare(shot,key,schedule,building).place(scene,indices,building,camera)
        elif at is not None and at-scene.surface_time<.14 and len(indices)==1 and scene.objects[indices[0]].material.transmission>.2:
            prepare(shot,key,schedule,False).cracks(scene,scene.surface_time-at,scene.objects[indices[0]])


def impacts(shot,seconds,actions,told):
    """One thump per wave, a little scatter of lighter hits as fragments land. Where they leave marks each sounds by its own weight and stuff."""
    from . import marks
    for key,(_,schedule) in actions.items():
        start,seats,at,_ = schedule
        for building in (True,False):
            if not (seats if building else at is not None and at<seconds):
                continue
            plan = prepare(shot,key,schedule,building)
            last = -1
            if building:
                land,points,own = plan.land,plan.center,{}
            else:
                times,groups,hits,_ = zip(*marks.contacts(plan))
                land,ids,points = np.concatenate(times),np.concatenate(groups),np.concatenate(hits)
                own = marks.voices(plan,told,land,ids)
            for t in np.unique(land):
                if t>=seconds or t-last<.035:
                    continue
                last = t
                glass = plan.glass is not None
                cue = dict(kind="tick" if glass else "impact",pitch=8 if glass else -3,
                           gain=1.25 if building else .49,duration=.12 if glass else .24)|own.get(t,{})
                yield float(t),None,points[land==t].mean(0),[cue]
