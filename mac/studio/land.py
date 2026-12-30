"""Uplift, drainage and cover on one survey shared by the camera and the people in it."""
import json
from copy import copy
import numpy as np
import scipy

from .crew import once, several
from .once import lasting, stamp, hangs
from .grow import row, added, STANDING, ROOM, GRAVEL, GROUNDS, distance_to, habitat
from .sculpt import Figure, indices, norm, pigment, xyz
from .world import settle, sampler


BASE = dict(scale=3600,relief=1850,reach=60000,angle=17,rough=.64,rain=.67,ice=.24,frost=.46,wind=.16,
            rock="#82776b",grass="#838246",wood="#354637",trees=890,forest=dict(like="fir",branching=41,litter=0),snow=1480,rivers=0,clear=1,green=38,forms=[],detail=1,
            underfoot=[dict(plant=GRAVEL,density=18,size=[.4,2.3]),*GROUNDS["meadow"]["pieces"],
                dict(plant=dict(like="boulder",height=.51),density=4,size=[.15,3.6],slope=[10,54]),*GROUNDS["shore"]["pieces"]])
TROUGH = dict(path=[[500,-100000],[-430,-2900],[0,0],[230,1450],[-810,4250],[-3450,6650]],radius=2700,
              level=0,profile=[[0,1],[.05,.999],[.16,.977],[.4,.71],[.76,.22],[1,0]],bend=.35)
LANDS = {k:BASE|v for k,v in {
    "model":dict(scale=1.2,relief=.79,reach=1,center=[0,0],base=-.01,detail=.24,underfoot=[],forest=False,
                  forms=[dict(TROUGH,path=[[0,-2],[0,2]],radius=1,bend=.12,profile=[[0,1],[.14,1],[.46,.48],[1,0]])]),
    "hills":dict(scale=760,reach=16000,relief=110,rough=.17,ice=0,frost=.05,snow=4000,trees=66,rock="#7d7460",grass="#7c8a42",
                 forest=dict(like="oak",litter=0)),
    "plain":dict(scale=2100,reach=20000,relief=5,rough=.12,ice=0,frost=.03,snow=4000,trees=-1,forest=False,grass="#8f9150"),
    "valley":dict(scale=2300,reach=30000,relief=640,ice=.5,snow=4000,trees=520,forms=[dict(TROUGH,radius=1500)]),
    "desert":dict(scale=1500,reach=20000,relief=16,rough=.1,ice=0,frost=0,rain=0,wind=1,snow=9000,trees=-1,forest=False,spacing=170,
                  rock="#c9985f",grass="#d3a56c",underfoot=[],made="sand"),
    "canyon":dict(scale=1300,reach=16000,relief=190,step=38,rain=.5,wind=.6,ice=0,snow=9000,trees=-1,forest=False,underfoot=[GRAVEL],
                  rock="#b5653f",grass="#c08a5c",forms=[dict(path=[[420,-9000],[-160,-700],[0,0],[190,620],[-330,1700],[260,9000]],radius=330,
                  height=-330,bend=.4,profile=[[0,1],[.22,.97],[.36,.62],[.6,.5],[.72,.14],[1,0]])]),
    "island":dict(scale=640,reach=20000,relief=26,sea=30,rough=.5,ice=0,snow=9000,trees=210,forest=dict(like="palm",litter=0),center=[0,0],
                  sand="#e6d3a6",clear=22,green=62,wood="#46602c",grass="#6f8636",rock="#6f665a",
                  forms=[dict(path=[[-330,-150],[-120,40],[120,0],[300,190]],radius=900,height=150,bend=.5,spurs=14,profile=[[0,1],[.1,.86],[.34,.44],[.6,.2],[.8,.125],[1,.09],[1.55,.066],[1.8,0]]),
                         dict(at=[-90,30],radius=520,height=170,bend=.6,spurs=9,profile=[[0,.9],[.06,1],[.2,.76],[.34,.4],[.6,.2],[1,0]]),
                         dict(at=[270,170],radius=380,height=90,bend=.6,spurs=5,profile=[[0,1],[.08,.93],[.4,.35],[1,0]])],
                  underfoot=[dict(plant=dict(like="bush",height=3.4,litter=0,color="#4f7a2c"),density=.03,size=[.5,1.9],patch=60,shore=[1.6,1e9],slope=[0,60]),*BASE["underfoot"]]),
    "brook":dict(scale=14,reach=100,relief=.32,forest=False,frost=.05,rock="#75604d",grass="#81914e",
                 forms=[dict(path=[[0,-140],[.25,-3],[0,1],[-1,4],[1,9],[0,140]],radius=1.64,
                        profile=[[0,1],[.54,.9],[.86,.24],[1,0]],height=-.57,water=-.16)]),
    "falls":dict(scale=53,reach=250,relief=4,center=[0,0],forest=False,frost=.03,sea=2.7,
                 forms=[dict(path=[[-270,1],[-22,4],[-9,3],[-5,1],[0,0],[6,1],[15,-3],[270,1]],radius=12,height=30,profile=[[-.071,1],[.067,0]]),
                        dict(path=[[0,-260],[0,1],[2,14],[0,270]],radius=6,height=-1.86,water=-.32,profile=[[0,1],[.54,.9],[1,0]])]),
    "alps":dict(ice=.94,relief=2460,snow=1230,rough=.68,rock="#756e68",forms=[TROUGH]),
    "arch":dict(scale=32,reach=310,center=[0,0],relief=3.2,sea=5,forest=False,base=4.5,step=3.8,rough=1.1,trees=-1,
                forms=[dict(at=[0,0],radius=21,height=21,bend=.78,profile=[[0,.9],[.35,1],[.65,.84],[1,0]]),
                       dict(below=True,path=[[0,-50],[0,50]],radius=9,height=13,profile=[[0,1],[.55,.85],[.85,.53],[1,0]])]),
    "fjord":dict(ice=1,relief=1910,sea=94,snow=1240,trees=460,
                 forms=[dict(TROUGH,radius=1680,path=[[300,-6000],[0,0],[-320,2100],[1400,5300]])]),
    "badlands":dict(relief=310,scale=870,reach=14000,step=52,rain=1.4,wind=.7,ice=0,trees=-1,forest=False,underfoot=[GRAVEL],
                    rock="#bb6943",grass="#c79461",forms=[dict(TROUGH,radius=740)]),
    "volcano":dict(relief=405,rough=.63,rock="#544e50",trees=570,snow=2860,rain=1.45,
                   forms=[dict(at=[0,7300],radius=7300,height=3180,bend=.42,spurs=17,profile=[[0,.74],[.069,1],[.4,.42],[.78,.09],[1,0]]),
                          dict(at=[-2390,5100],radius=1540,height=480,profile=[[0,.7],[.18,1],[.53,.31],[1,0]])]),
    "coast":dict(scale=770,reach=20000,relief=110,sea=11,trees=60,forest=False,angle=-10,step=69,
                 forms=[dict(path=[[-410,-3000],[340,950],[-520,2700],[0,7000]],radius=530,height=-156,bend=.83,
                             profile=[[-.075,0],[0,.23],[.029,1]])])
}.items()}


def lift(x,y,r,rng):
    # Fold along the strike. Each smaller fault breaks and displaces the larger faces.
    a = np.radians(r["angle"])
    u,v = (x*np.cos(a)-y*np.sin(a))/r["scale"],(x*np.sin(a)+y*np.cos(a))/r["scale"]
    def rock(u,v):
        return scipy.ndimage.map_coordinates(rng.standard_normal((256,256),dtype="f4"),[u,v],order=3,mode="grid-wrap",prefilter=False)
    bend = rock(u,v)+.31*rock(u*4,v*4)
    u,v = u+.27*bend,v+.25*rock(u*.81,v)
    z = .52+.4*rock(u*.74,v*.63)
    for k in range(7):
        slip = rock(u*1.38,v*.85)
        # A fold narrower than two cells of the survey would only comb the slopes it cannot show.
        cell = np.maximum(*(np.hypot(np.gradient(u,axis=i),np.gradient(v,axis=i)) for i in (0,1)))
        z += (.46**k)*(.41-abs(slip))*(1 if not k else r["rough"]*1.3)*np.clip(2-2*cell,0,1)
        u,v = 1.82*u+.71*v+.13*slip,1.82*v-.71*u
    return (.02+np.maximum(0,z)**1.24)*r["relief"],bend


def drain(z, *, levels=True):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    # On the cheapest tree joining every hollow to the sea, the highest sill on
    # the way out gives the lake level. A little of the lower end breaks ties downhill.
    i = np.arange(z.size).reshape(z.shape)
    rim = np.r_[i[0],i[-1],i[1:-1,0],i[1:-1,-1]]
    a = np.concatenate([i[:-1].ravel(),i[:,:-1].ravel(),i[:-1,1:].ravel(),rim])
    b = np.concatenate([i[1:].ravel(),i[:,1:].ravel(),i[1:,:-1].ravel(),np.full(len(rim),z.size)])
    h = np.append(z,z.min()-1)
    cost = np.maximum(h[a],h[b])-h.min()+1+1e-9*np.minimum(h[a],h[b])
    graph = csr_matrix((cost,(a,b)),shape=(len(h),len(h)))
    del i,rim,a,b,cost
    tree = minimum_spanning_tree(graph)
    del graph
    to = breadth_first_order(tree,z.size,directed=False)[1]
    del tree
    to[-1] = z.size
    # Double each downstream jump, accumulating rain once for each upstream site.
    # Erosion only needs the flow. Follow the sills too when placing rivers.
    flow = np.ones(len(h))
    while to.min()<z.size:
        flow += np.bincount(to,flow,minlength=len(h))
        if levels: h = np.maximum(h,h[to])
        to = to[to]
    return np.log(flow[:-1]).reshape(z.shape),h[:-1].reshape(z.shape) if levels else None


class Land(Figure):
    sandy = False
    bare = clear = None              # the land before a town was cut into it, and what that keeps free of plants

    def grove(self,route,plots=(),legs=()):
        """The groups of copies of each kind of plant, the forest first."""
        from .grow import plant
        # A tree stays where it was before the town came, and grass stands on the ground as it is now.
        def fills(kind): return plant(kind["plant"] if isinstance(kind,dict) and "plant" in kind else kind,seed=self.seed).rule[2].get("fill")
        return several([(once,grove,self if self.bare and fills(kind) else self.bare or self,i,route,self.clear,plots,legs) if kind else (list,)
                        for i,kind in enumerate(self.plants)])

    def view(self,eye,pixels,fov):
        """Split the nearest faces for the grain of the rock. Keep every point on its original face."""
        i,j = (round(np.interp(v,a,np.arange(len(a)))) for a,v in zip(self.axes[::-1],eye))
        cell = max(np.gradient(a)[k] for a,k in zip(self.axes,(j,i)))
        steps = round(np.clip(12*np.sqrt(pixels/1080*45/fov),3,24))
        if max(abs(eye[0]-self.axes[1][i]),abs(eye[1]-self.axes[0][j]))>steps*cell: return self
        return once(Land.close,self,i,j,round(eye[2]/cell),cell,steps)

    def close(self,i,j,height,cell,steps):
        from .grow import divide
        face = self.corners.reshape(-1,3)
        x,y = (np.interp(v,a,np.arange(len(a))) for a,v in zip(self.axes[::-1],self.positions.T))
        d = np.maximum.reduce((abs(x-i),abs(y-j),abs(self.positions[:,2]/cell-height)))/steps
        near = (d<1)[face].any(1)
        if not near.any(): return self
        # Carry distance along each edge so both its faces agree where to stop.
        ids = face[near]
        tri = np.concatenate([a[ids] for a in (self.positions,self.normals,self.surface,d[:,None])],2)
        def pitch(mid):
            r = mid[:,:,12]
            return np.where(r<1,cell*(.085+1.6*r*r),np.inf)
        q = divide(tri,pitch,13)
        if len(q)//3+len(face)-len(ids)>ROOM: return self
        p,n,paint = q[:,:3],q[:,3:6],q[:,6:12]
        x,y = (np.interp(a,axis,np.arange(len(axis))) for a,axis in zip(p.T,self.axes[::-1]))
        z = p[:,2]/self.grain
        grain = xyz(np.sin(7*x+3*y+z),np.cos(6*y-4*x+z),0)
        n = norm(n+grain*(.12*self.rough*np.clip(1-q[:,12:],0,1)))
        mesh = copy(self)
        mesh.positions,mesh.normals,mesh.surface = (np.vstack((a,b.astype("f4"))) for a,b in
            zip((self.positions,self.normals,self.surface),(p,n,paint)))
        mesh.corners = np.r_[face[~near].ravel(),len(self.positions)+np.arange(len(q),dtype="u4")]
        mesh.damp = np.r_[self.damp[~near],paint[::3,3]/.39]
        return settle(mesh)

    def at(self,x,y):
        """Height in metres, the same or the water over it as top, slope in degrees, normal, soil, dampness and log upstream area."""
        sample,solid = sampler(self.axes,x,y)
        n = norm(xyz(*map(sample,self.normals.T)))
        z = sample(self.positions[:,2])
        if self.bottom is not None: solid = solid & (z>sample(self.bottom))
        top = z if self.water is None else np.maximum(z,sample(self.water))
        return dict(height=z,top=top,solid=solid,normal=n,slope=np.degrees(np.arccos(n[...,2].clip(-1,1))),
                    dampness=sample(self.wet),flow=sample(self.flow),soil=sample(self.soil))


@lasting
def grove(land,index,route,clear=None,plots=(),legs=()):
    """The plants of one kind round a flight, as groups of copies: single ones near it, and further off whole stands."""
    from .grow import plant, debris
    from .swarm import Swarm, turns
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(land.seed+index)
    piece = land.plants[index]
    if not isinstance(piece,dict) or "plant" not in piece: piece = dict(plant=piece)
    tree = plant(piece["plant"],seed=land.seed)
    spec = tree.rule[2]
    h = spec.get("height",3)
    # Sample concentric strips along the flight. A bend can overlap itself, so only
    # the nearest station plants a given foot. Halve the rate in each dimension.
    density = piece.get("density",.024 if not index else .63/h**2)
    if not density or "shore" in piece and land.water is None: return []
    pitch = 1/np.sqrt(density)
    route,sites = np.asarray(land.route or route,float),[]
    span = pitch*land.detail*(42 if not index else 18)
    n = max(1,int(4*(span/pitch)**2))
    for k in range(max(1,int(np.ceil(np.log2(h*(23 if not index or h>1.8 and "body" not in spec else 45 if spec.get("fill") else 7)/pitch))))):
        radius = span*2**k
        stations = []
        for leg in np.split(route,legs):
            stations.append(leg[0])
            for a,b in zip(leg,leg[1:]):
                steps = int(np.ceil(np.linalg.norm(b-a)/radius))
                if steps+len(stations)>ROOM: raise ValueError("Split the route at a cut or lower density to fit the survey")
                stations.extend(np.linspace(a,b,1+steps)[1:])
        stations = np.asarray(stations)
        stations = stations[abs(land.at(*stations[:,:2].T)["height"]-stations[:,2])<radius*3]
        if not len(stations): continue
        if len(stations)*n>ROOM: raise ValueError("Too many planting sites along the flight. Lower density or split the move at a cut")
        xy = np.repeat(stations[:,:2],n,axis=0)+rng.uniform(-radius,radius,(len(stations)*n,2))
        q = np.column_stack((xy,sampler(land.axes,*xy.T)[0](land.positions[:,2])))
        d,j = cKDTree(stations).query(q)
        sites.append(q[(d<radius)&(d>=radius*.5 if k else True)&(j==np.arange(len(q))//n)])
    if not sites: return []
    if clear:
        *cut,(over,low,step) = clear
        near = None if spec.get("fill") else cKDTree(cut[0])
        def free(p):
            """Trees and rocks keep away from all that a town has dug. Grass grows up to the kerb and the wall."""
            q = (p@cut[1].T+cut[2])[:,:2]
            if near: return near.query(q,distance_upper_bound=3)[0]>1.8
            i = np.rint((q-low)/step).astype(int)
            inside = ((i>=0)&(i<over.shape)).all(1)
            inside[inside] = over[tuple(i[inside].T)]
            return ~inside
    p,ring = np.vstack(sites),np.repeat(np.arange(len(sites)),list(map(len,sites)))
    def bears(p):
        """What a foot stands on, and whether this plant may stand there."""
        site = land.at(*p[:,:2].T)
        lo,hi = piece.get("slope",(0,39))
        good = (site["slope"]>=lo)&(site["slope"]<=hi)&site["solid"]
        if land.water is not None:
            above = p[:,2]-sampler(land.axes,*p[:,:2].T)[0](land.water)
            a,b = piece.get("shore",(.034,np.inf))
            good &= (above>=a)&(above<=b)
        return site,good&free(p) if clear else good
    lean = np.zeros((len(p),2),"f4")
    if tree.cuts[0] or spec.get("fill"):
        # A foot further off speaks for four times as many trees at each ring, and stands for all of them on the plane
        # through its ground. Where the ground bends more than that, or some of it bears none, four smaller stands do.
        done = [(p[ring==0],lean[ring==0],ring[ring==0])]
        left = p[ring>0],ring[ring>0],np.maximum(0,ring[ring>0]-2)
        while len(left[0]):
            q,k,last = left
            wide = pitch*2.**k[:,None]
            rim = np.repeat(q,4,axis=0)
            rim[:,:2] += (wide[:,None]*np.array([[1,0],[-1,0],[0,1],[0,-1]])).reshape(-1,2)
            rim[:,2] = sampler(land.axes,*rim[:,:2].T)[0](land.positions[:,2])
            edge = rim[:,2].reshape(-1,4)
            fit = bears(rim)[1].reshape(-1,4).all(1)&(np.abs(edge.reshape(-1,2,2).mean(2)-q[:,2:]).max(1)<.1*wide[:,0])
            done.append((q[fit],(edge[:,::2]-edge[:,1::2])[fit]/(2*wide[fit]),k[fit]))
            go = ~fit&(k>last)                               # smaller than this one would not see it from there
            q,k,last = np.repeat(q[go],4,axis=0),np.repeat(k[go],4)-1,np.repeat(last[go],4)
            q[:,:2] += rng.normal(0,.4,(len(q),2))*pitch*2.**(k+1)[:,None]
            q[:,2] = sampler(land.axes,*q[:,:2].T)[0](land.positions[:,2])
            done.append((q[k==0],np.zeros((np.sum(k==0),2),"f4"),k[k==0]))
            left = q[k>0],k[k>0],last[k>0]
        p,lean,ring = (np.concatenate(v) for v in zip(*done))
    else: ring = np.zeros(len(p),int)
    (site,keep),z = bears(p),p[:,2]
    wet,grade = site["dampness"],site["slope"]
    high = np.clip((land.line-z)/max(h,.42*land.line),0,1) if not index else 1
    if not index and land.sea is not None: keep &= z>land.sea+h*.21
    patch = habitat(p,piece.get("patch",None if index else 2*h),land.seed+index,land.trail,None,piece.get("damp"),wet,None,None,.68)
    # Little but palms roots in the sand of a beach.
    earth = np.clip(3*site["soil"],0,1) if index and land.sandy and "body" not in spec else 1
    keep &= rng.random(len(p))<high*patch*(1+.59*wet)*earth
    if not keep.any(): return []
    track = cKDTree(route)
    scale = rng.uniform(*piece.get("size",[.55,1.32]),len(p))*(.44+.56*high)
    yaw = rng.uniform(0,6.28,keep.sum())
    turn = turns([0,0,1],yaw)
    if spec.get("fill"):
        scale = np.column_stack((scale,scale,scale))
        scale[:,:2] *= np.where(ring>0,1,np.clip(track.query(p)[0]/(pitch*land.detail*18),1,2.6))[:,None]
        if land.trail: scale[:,2] *= np.clip(distance_to(land.trail,p)-.35,.12,1)
    elif spec.get("body",{}).get("fractures"):
        # The largest fragments roll furthest. Three feet give a resting plane even across a crease.
        scale = debris(scale,piece.get("size",[.55,1.32]))*(1.2-.012*grade).clip(.46,1.2)
        scale *= np.clip(.86+.12*site["flow"],.86,1.08)
        # Large rocks displace smaller ones. Small chips can still lodge between them.
        j = np.flatnonzero(keep)
        if len(j)>1:
            radius = .58*h*spec.get("spread",.56)*scale
            d,k = cKDTree(p[j]).query(p[j],k=min(len(j),9))
            near = j[k[:,1:]]
            keep[j] &= ~((radius[near]>radius[j,None])&(d[:,1:]<radius[near]+radius[j,None])).any(1)
            turn,yaw = turn[keep[j]],yaw[keep[j]]
        if "shore" in piece:
            yaw = np.arctan2(*site["normal"][keep,1::-1].T)+1.57+.31*np.sin(yaw)
            turn = turns([0,0,1],yaw)
        foot = p[keep]
        a = yaw[:,None]+np.arange(3)*2.0944
        r = (.37*tree.radius*scale[keep])[:,None]
        x,y = foot[:,0:1]+r*np.cos(a),foot[:,1:2]+r*np.sin(a)
        z = sampler(land.axes,x,y)[0](land.positions[:,2])
        q = xyz(x,y,z)-foot[:,None]
        axis = norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
        turn = turns(np.cross([0,0,1],axis),np.arccos(axis[:,2].clip(-1,1))) @ turn
        p[keep,2] = np.minimum(foot[:,2],z.mean(1))-h*scale[keep]*(.09+.32*site["soil"][keep])
    tint = rng.uniform(.62,1.16,keep.sum())
    if spec.get("body",{}).get("fractures"): tint *= 1-.51*wet[keep]
    # Clear after choosing every foot and colour so nothing beyond a wall changes.
    rows = np.flatnonzero(keep)
    bands = ring[rows]
    free = np.ones(len(rows),bool)
    if plots:
        xy = p[rows,:2]
        width = scale[rows,0] if scale.ndim==2 else scale[rows]
        margin = width*spec.get("footprint",tree.radius)
        margin += np.where(bands,pitch*2.**bands*width,0)
        for low,high,edges in plots:
            i = np.flatnonzero(free&(np.maximum(low-xy,xy-high)<=margin[:,None]).all(1))
            for a,b,c in np.frombuffer(edges,float).reshape(-1,3):
                if not len(i): break
                i = i[xy[i,0]*a+xy[i,1]*b+c<=margin[i]]
            free[i] = False
    groups = []
    for k in range(bands.max(initial=0)+1):
        band = bands==k
        pick = band&free
        if not pick.any(): continue
        # Positions and scales still use survey rows. Turns and tints use surviving rows.
        chosen = rows[pick]
        places = p[chosen]
        many = Swarm(tree,places,turn[pick],scale[chosen],color=tint[pick,None]*np.ones(3))
        if k:
            # Upright trees on a slope: the plane they stand on leans, and they do not.
            slant = np.tile(np.eye(3,dtype="f4"),(many.count,1,1))
            slant[:,2,:2] = lean[chosen]
            many.stand,many.pitch = k,float(pitch)
            many.placed(slant@many.records[:,:12].reshape(-1,3,4)[:,:,:3],np.eye(4))
            many.reach = many.reach+1.6*pitch*2**k
        many.ids,many.view = np.flatnonzero(free[band]),{}
        many.nearest = track.query(places+many.records[:,2:12:4]*h*.5)[0]
        groups.append(many)
    return groups


def land(kind="alps",*,eye=None,pixels=1080,fov=45,seed=0,fn=None,picture=None,**fields):
    r = BASE|row(kind,LANDS)
    r |= {k:added(r[k],v) if k in STANDING else v for k,v in fields.items()}
    picture = r.pop("picture",picture)
    if min(r["scale"],r["reach"],r["detail"])<=0: raise ValueError("Use positive scale, reach and detail, such as detail=1")
    n = max(8,round(266*r["detail"]))
    solid = "base" in r or any(form.get("below") for form in r["forms"])
    faces = (16 if solid else 8)*n*n
    if faces>ROOM: raise ValueError(f"Keep land within {ROOM} triangles on this machine. Try detail={r['detail']*(ROOM/faces)**.5*.95:.3g}")
    if picture is not None and not isinstance(picture,str):
        a = np.asarray(picture,"f4")
        picture = a.shape,a.tobytes()
    if "route" in r and (not len(r["route"]) or any(len(p)!=3 for p in r["route"])): raise ValueError("Give route in XYZ metres, such as [[0,-5,2],[0,4,2]]")
    if solid: r.setdefault("base",0)
    for piece in (r["forest"],*r["underfoot"]):
        if isinstance(piece,dict) and piece.get("density",0)<0:
            raise ValueError("Use density=0 or a positive number of plants per square metre")
    if "grass" not in fields: r["grass"] = once(grown_over,json.dumps(r["underfoot"]),r["grass"])
    center = tuple(r.get("center",(0,0)))
    if fn: fn = once(sampled,fn,r["reach"],r["scale"],n,center)
    mesh = once(survey,json.dumps(r),seed,n,center,fn,picture)
    return mesh if eye is None else mesh.view(eye,pixels,fov)


def spread(reach,scale,n):
    """How far from the middle a survey is taken, closest near it."""
    t = np.linspace(-1,1,2*n+1)
    inner = min(2.4*scale,.84*reach)
    return inner*(.48*t+.52*t**3)+(reach-inner)*t**13


def sampled(fn,reach,scale,n,center):
    """The heights a function of the shot gives there. The land is known by them, and not by the function."""
    return np.asarray(fn(*np.meshgrid(*(spread(reach,scale,n)+c for c in center))),float)


def sliced(p, n, f, face, above):
    """Cut triangles along the line where `above` is nothing and keep the part over it."""
    inside = above[face]>0
    ids = [face[inside.all(1)].ravel()]
    for count in (1,2):
        i = inside.sum(1)==count
        j = (inside[i]==(count==1)).argmax(1)
        a,b,c = np.take_along_axis(face[i],(j[:,None]+np.arange(3))%3,1).T
        start,cuts = len(p),[]
        for k in (b,c):
            t = (above[a]/(above[a]-above[k]))[:,None]
            cuts.append([q[a]+(q[k]-q[a])*t for q in (p,n,f)])
        p,n,f = (np.vstack((q,*new)) for q,new in zip((p,n,f),zip(*cuts)))
        above = np.r_[above,np.zeros(2*len(a))]
        u = start+np.arange(len(a))
        v = u+len(a)
        ids += [xyz(a,u,v).ravel()] if count==1 else [xyz(u,b,c).ravel(),xyz(u,c,v).ravel()]
    return p.astype("f4"),n.astype("f4"),f.astype("f4"),np.concatenate(ids).astype("u4")


def grown_over(plants, earth):
    """The colour of earth under what grows on it, as an eye far above the blades sees the two."""
    from .grow import plant
    leaves = []
    for piece in json.loads(plants):
        if not isinstance(piece,dict) or "plant" not in piece: piece = dict(plant=piece)
        if "shore" in piece or "slope" in piece: continue
        tuft = plant(piece["plant"],seed=0)
        spec = tuft.rule[2]
        if spec.get("body",{}).get("fractures") or not tuft.corners.size: continue
        a,b,c = tuft.positions[tuft.corners.reshape(-1,3)].transpose(1,0,2)
        area = np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5
        dye = (tuft.surface[tuft.corners[::3],:3]*area[:,None]).sum(0)/max(1e-9,area.sum())
        leaves.append((area.sum()*piece.get("density",.63/spec.get("height",3)**2),dye))
    whole = sum(a for a,_ in leaves)
    if not whole: return earth
    dye = sum(a*c for a,c in leaves)/whole
    # Half of a leaf's face turns away, and what lies between the blades is in their shade.
    hidden = 1-np.exp(-.5*whole)
    dye = pigment(earth)*(1-hidden)+dye*hidden*.8
    return "#"+"".join(f"{round(255*(12.92*v if v<.0031308 else 1.055*v**(1/2.4)-.055)):02x}" for v in dye.clip(0,1).tolist())


def brink(z,water,axes):
    """A stream thins as it nears the edge it falls over, and only a skin of it goes across."""
    from scipy.ndimage import gaussian_filter,maximum_filter,minimum_filter
    from scipy.spatial import cKDTree
    dy,dx = np.gradient(water,*axes)
    wet,high = water>z,maximum_filter(water,15)
    tall = high-minimum_filter(water,15)
    lip = wet&(np.hypot(dx,dy)>1.25)&(high-water<.25*tall)
    if not lip.any(): return water
    x,y = np.meshgrid(*axes[::-1])
    away,near = cKDTree(np.column_stack((x[lip],y[lip]))).query(np.column_stack((x[wet],y[wet])))
    skin = np.minimum((water-z)[wet],.14+.13*away)
    # The pool under the wall is close to the edge too, and stays as deep as it is.
    above = water[wet]>(water-.4*tall)[lip][near]
    thin = water.copy()
    thin[wet] = np.where(above,z[wet]+skin,water[wet])
    return np.where(wet&(thin<water),np.clip(gaussian_filter(thin,1.2),z+.05,water),water)


def carved(mesh,z,axes,r,seed):
    """Rock on a steep face. A survey has one height at each place, so a wall is a few long triangles. Here it gets rows
    of its own, and beds and joints that stand out and fall back as they go up. All of it follows from the place alone,
    so faces keep their edges in common."""
    from scipy.ndimage import maximum_filter,minimum_filter,gaussian_filter,map_coordinates
    from .grow import divide
    from .threads import batches,together
    cell = np.maximum.outer(*(np.gradient(a) for a in axes))
    high,low = maximum_filter(z,9),minimum_filter(z,9)
    soft = gaussian_filter(z,1.5)
    dy,dx = np.gradient(soft,*axes)
    steep = np.hypot(dx,dy)
    sure = np.clip((steep-1.7)/1.4,0,1)*np.clip((high-low)/(4*cell)-1,0,1)
    face = mesh.corners.reshape(-1,3)
    take = (sure.ravel()[face]>0).any(1)
    if not take.any(): return mesh
    tri = np.concatenate([a[face[take]] for a in (mesh.positions,mesh.normals,mesh.surface)],2)
    def at(q,*fields):
        sample = sampler(axes,q[...,0],q[...,1])[0]
        return [sample(f.ravel()) for f in fields]
    # As fine as the wall asks, and never more faces than the survey itself has.
    p,q,o = tri[:,:,:3].transpose(1,0,2)
    area = np.linalg.norm(np.cross(q-p,o-p),axis=1)/2
    step = cell.ravel()[face[take]].min(1)
    most = min(len(face),ROOM-len(face))
    coarse = max(1.5,(4.2*(area/step**2).sum()/max(1,most))**.5)
    def pitch(mid):
        step,here = at(mid,cell,sure)
        return coarse*step/np.clip(4*here,1e-9,1)  # it fades in, or a sliver beside even ground is cut for ever
    try: q = divide(tri,pitch,3)
    except ValueError: return mesh
    points,own = np.unique(q[:,:3],axis=0,return_inverse=True)
    own = own.ravel()
    grid = np.random.default_rng(seed+11).standard_normal((32,32,32)).astype("f4")
    def noise(*p): return 2.9*map_coordinates(grid,p,order=3,mode="grid-wrap",prefilter=False)
    def shape(some):
        p = points[some].astype(float)
        x,y,h = p.T
        top,foot,here,step,gx,gy,mild = at(p,high,low,sure,cell,dx,dy,soft)
        bed = np.maximum(min(r["scale"]*.043,3.7),5*step)
        tall = np.maximum(1e-6,top-foot)
        rise = np.clip(np.minimum(h-foot,top-h)/(.13*tall),0,1)
        hold = rise*rise*(3-2*rise)*here
        layer = (h+.17*x-.07*y)/bed+.5*noise(.12*x/bed,.12*y/bed,.2*h/bed)
        part = layer-np.floor(layer)
        # A ledge is as wide as the faces that draw it can follow.
        wide = np.clip(3.2*coarse*step/bed,.24,.8)
        turn = np.clip((part-1+wide)/wide,0,1)
        layer = np.floor(layer)+turn*turn*(3-2*turn)
        out = .42*noise(.36*x/bed,.36*y/bed,.83*layer)+.2*np.tanh(3*noise(.8*x/bed,.8*y/bed+7,.21*h/bed))\
             +.5*noise(.11*x/bed+3,.11*y/bed,.13*h/bed)-.62
        out *= bed*np.minimum(1,tall/(6*bed))*hold
        lean = np.maximum(1e-9,np.hypot(gx,gy))
        way = np.column_stack((-gx,-gy))/lean[:,None]
        # The squares of the survey leave a wall in steps. Each point goes to where the even slope has its height.
        out += here*np.clip((mild-h)/np.maximum(lean,1),-1.6*step,1.6*step)
        spot = np.column_stack((x+way[:,0]*out,y+way[:,1]*out))
        # A fall has worn back what stood in its way.
        for fall in mesh.falls:
            swift = np.hypot(*fall["flow"][:2])
            run = np.array(fall["flow"][:2])/swift
            q,half = spot-fall["pos"][:2],fall["lip"]*fall["radius"]
            free = swift*np.sqrt(.204*np.maximum(0,fall["pos"][2]-h))
            free -= np.minimum(1.3*fall["radius"],.3*np.maximum(0,fall["pos"][2]-h))
            beside = np.clip((1.5-abs(q@[-run[1],run[0]])/half)/.45,0,1)
            back = np.clip(q@run-free,0,.12*fall["height"])*beside*beside*(3-2*beside)*here
            spot -= back[:,None]*run
        return np.column_stack((spot,h)),hold
    points,hold = (np.concatenate(v) for v in zip(*together(shape,batches(len(points),60000))))
    a,b,c = points[own.reshape(-1,3)].transpose(1,0,2)
    flat = np.cross(b-a,c-a)
    new = np.zeros_like(points)
    for k in range(3): np.add.at(new,own.reshape(-1,3)[:,k],flat)
    share = np.clip(5*hold,0,1)[own,None]
    start = len(mesh.positions)
    mesh.whole = start,mesh.corners,mesh.damp
    mesh.positions = np.vstack((mesh.positions,points[own])).astype("f4")
    mesh.normals = np.vstack((mesh.normals,norm(q[:,3:6]*(1-share)+norm(new)[own]*share))).astype("f4")
    mesh.surface = np.vstack((mesh.surface,q[:,6:12])).astype("f4")
    mesh.corners = np.r_[face[~take].ravel(),start+np.arange(len(q))].astype("u4")
    mesh.damp = np.r_[mesh.damp[~take],q[::3,9]/.39].astype("f4")
    return mesh


def uncarved(mesh):
    """The land as it was surveyed, one height at each place, for what builds on it."""
    if not getattr(mesh,"whole",None): return mesh
    start,corners,damp = mesh.whole
    plain = copy(mesh)
    plain.positions,plain.normals,plain.surface = (a[:start] for a in (mesh.positions,mesh.normals,mesh.surface))
    plain.corners,plain.damp,plain.whole = corners,damp,None
    return settle(plain)


@lasting
def survey(key,seed,n,center,heights,picture):
    r = json.loads(key)
    rng = np.random.default_rng(seed)
    reach,scale = r["reach"],r["scale"]
    span = spread(reach,scale,n)
    axes = [span+c for c in center[::-1]]
    x,y = np.meshgrid(*axes[::-1])
    z,bend = lift(x,y,r,rng)
    if heights is not None: z += heights
    if picture:
        if isinstance(picture,str):
            from .pictures import opened
            hangs(stamp,picture)
            a = np.asarray(opened(picture).convert("L"))/255
        else: a = np.frombuffer(picture[1],"f4").reshape(picture[0])
        z += r.get("rise",scale)*scipy.ndimage.map_coordinates(a,[(.5-y/scale)*(len(a)-1),(.5+x/scale)*(a.shape[1]-1)],order=1,mode="nearest")
    bottom = np.full_like(z,r["base"]) if "base" in r else None
    sea,water = r.get("sea"),None
    for form in r["forms"]:
        radius = form.get("radius",scale*.43)
        path = form.get("path",[form.get("at",[0,0])])
        if radius<=0 or not path: raise ValueError("Give a positive radius and at=[x,y] or path=[[0,0],[100,250]]")
        d,round_,run = np.hypot(x-path[0][0],y-path[0][1]),np.arctan2(y-path[0][1],x-path[0][0]),0
        for (a,b),(c,e) in zip(path,path[1:]):
            u,v = c-a,e-b
            f = np.clip(((x-a)*u+(y-b)*v)/max(.000001,u*u+v*v),0,1)
            gap = np.hypot(x-a-u*f,y-b-v*f)
            if len(path)>1: round_,run = np.where(gap<=abs(d),(run+f*np.hypot(u,v))/radius,round_),run+np.hypot(u,v)
            d = np.where(gap<=abs(d),np.copysign(gap,(x-a)*v-(y-b)*u),d)
        # A form is added to the ground or brought to a level, and its profile says how much of it is there. The older
        # mix counts the other way, 0 for the given height and 1 for the old ground.
        flat,mix = "level" in form,form.get("mix")
        if flat and (mix or "height" in form): raise ValueError("Give a form level, the height the ground is brought to, or height, what is added to it")
        p,h = np.asarray(form.get("profile",[[0,0],[.65,0],[1,1]] if mix else [[0,1],[.65,1],[1,0]] if flat else [[0,1],[1,0]])).T
        if np.any(np.diff(p)<=0): raise ValueError("Put profile distances in increasing order, such as [[0,1],[1,0]]")
        d = d/radius
        # Leave the line and its neighbouring samples in place. Roughen the flanks.
        if warp:=form.get("bend"):
            cell = np.hypot(*np.gradient(d))
            free = np.clip(abs(d)/np.maximum(cell,1e-12)-1.5,0,1)
            distance = d*np.exp(warp*bend*free.astype("f4"))
        else: distance = d
        h = np.interp(abs(distance) if p[0]>=0 else distance,p,h)
        if spurs:=form.get("spurs"):
            # Rain cuts valleys down a flank and leaves sharp ridges between them. They fork on the way down, and no two are alike.
            far = np.clip(abs(d),0,1)
            turn = round_*round(spurs)/2+(.9*bend+.6*np.sin(3*bend+5*far))*np.minimum(1,3*far)+(d<0)*1.3
            fine = np.hypot(*np.gradient(turn))
            fine = np.where(fine>2,0,fine)                    # where the count starts again
            def cut_(phase,step):
                w = .12+1.3*step                              # a crest no sharper than the survey can show
                return (np.sqrt(np.sin(phase)**2+w*w)-w)*np.clip(1.6-1.5*step,0,1)
            valley = cut_(turn,fine)+.42*np.clip(3*far-.8,0,1)*cut_(2*turn+1.1+bend,2*fine)
            deep_ = np.clip(.68*valley*(1+.35*bend),0,.85)*np.clip(2.6-2.4*far,0,1)*h
            # As deep as its sides can stand: about half as deep as it is wide.
            most = .62*2*np.pi*far/spurs*radius/max(1e-9,abs(form.get("height",radius*.7)))*valley
            h = h-deep_*most/np.maximum(1e-9,deep_+most)*1.25
        amount = form.get("height",0 if mix else radius*.7)
        skin = bottom if form.get("below") else z
        if "water" in form:
            # Beside a level the water has a height of its own and lies flat. Beside a height it follows the
            # old slope across the cut, even where it falls.
            stands = form["water"] if flat else scipy.ndimage.gaussian_filter(z,.65)+form["water"]
            level = stands-np.maximum(0,abs(d)-1)*radius
            water = level if water is None else np.maximum(water,level)
        if flat: skin[:] = skin+(form["level"]-skin)*h
        else: skin[:] = amount+(skin-amount)*h if mix else skin+amount*h
    if step:=r.get("step"):
        layer = z/step+.38*bend+.15*np.sin(z/step*1.74+bend)
        z += step*(.62+.22*np.tanh(bend*3))*(np.clip((layer%1-.38)*4.2,0,1)-layer%1)
    if spacing:=r.get("spacing"):
        a = np.radians(r["angle"])
        wave = ((x*np.cos(a)+y*np.sin(a))/spacing+.7*bend)%1
        z += spacing*r["wind"]*.17*np.minimum(wave/.74,(1-wave)/.26)
    # Lose detail across the narrow axis too, or a long cell carries a needle to the horizon.
    pitch = np.maximum.outer(np.gradient(span),np.gradient(span))
    z += (scipy.ndimage.gaussian_filter(z,.81)-z)*np.clip(3*pitch/scale-.09,0,1)
    # An unsupported face sheds its excess to the foot. Transfer across the same edge in both directions.
    for _ in range(4):
        for axis in (0,1):
            gap = np.diff(z,axis=axis)
            excess = np.maximum(0,abs(gap)-np.diff(span).reshape((-1,1) if axis==0 else (1,-1))*1.46)
            flux = np.sign(gap)*excess*min(.46,r["frost"])
            z += np.diff(flux,axis=axis,prepend=0,append=0)
    # On a sheer drop a little ripple at the lip must not run all the way down the wall.
    wall = np.clip((np.hypot(*np.gradient(z,*axes))-3)*.18,0,1)
    z += wall*(scipy.ndimage.gaussian_filter(z,1.42)-z)*.79
    flow,_ = drain(z,levels=False)
    pitch = np.minimum(np.minimum.outer(np.gradient(span),np.gradient(span)),scale*.015)
    dy,dx = np.gradient(z,*axes)
    steep = np.hypot(dx,dy)
    hollow = np.clip(scipy.ndimage.gaussian_filter(z,2)-z,-pitch,pitch)
    cut = r["rain"]*scipy.ndimage.gaussian_filter(flow,.79)+r["ice"]*scipy.ndimage.gaussian_filter(flow,2.1)
    z -= pitch*steep**2/(.32+steep**2)*(.6*cut/(1+.13*steep**2)+r["wind"]*np.maximum(0,dx)/(1+steep))
    z += r["frost"]*.41*hollow*np.clip(steep-.46,0,1)
    # Fractures continue through a carved face. A little snow projects past the lip in lee.
    chips = rng.standard_normal(z.shape)
    fault = .44*scipy.ndimage.gaussian_filter(chips,.67)+1.7*scipy.ndimage.gaussian_filter(chips,2.1)
    edge = np.clip(steep-.16,0,1)
    z += pitch*r["rough"]*edge*(fault+np.clip((z-r["snow"])/scale*9,0,1)*np.clip(-dy,0,1))
    # Break the exposed rock along dipping beds. A ledge can close the gap under a roof.
    bed = min(scale*.043,3.7)
    joint = (z+.17*x-.07*y)/bed+.17*fault
    z += edge*r["rough"]*np.minimum(.27*bed,.48*pitch*(1+steep))*np.tanh(3*np.sin(joint*6.28))
    z += wall*bed*(np.tanh(4*fault)+.62*np.sin(joint*2.6+fault))*.63
    if bottom is not None: bottom += pitch*fault*r["rough"]
    if r["rivers"]>0:
        from scipy.ndimage import minimum_filter
        # Cut a bed below the overflow. On either bank tuck the water back into the rock.
        flow,spill = drain(z)
        river = scipy.ndimage.gaussian_filter(np.clip(flow-np.log(r["rivers"])+.5,0,1),1.67)
        # Continue the lake level under the first dry triangle or the edge follows its teeth.
        pools = spill>z+.01
        shore = minimum_filter(np.where(pools,spill,np.inf),3)
        level = np.where(pools,spill,np.where(np.isfinite(shore),shore,z-pitch*(.028+np.maximum(0,.085-river)*9)))
        water = level if water is None else np.maximum(water,level)
        z -= .19*pitch*river
    if sea is not None: water = np.full_like(z,sea) if water is None else np.maximum(water,sea)
    if water is not None and any("water" in form for form in r["forms"]): water = brink(z,water,axes)
    dy,dx = np.gradient(z,*axes)
    normal,steep_ = norm(xyz(-dx,-dy,1)),np.hypot(dx,dy)
    bank = np.clip(hollow/np.maximum(pitch,scale*.006),-1,1)
    wet = np.clip(.11*r["rain"]*scipy.ndimage.gaussian_filter(flow,1.4)+.23*bank+.17,0,1)
    if water is not None: wet = np.maximum(wet,np.clip(1-(z-water)*2.3,0,1))
    soil = np.clip(5.7*(normal[:,:,2]-(.79 if r["green"]==38 else np.cos(np.radians(r["green"]))))+bank*.23,0,1)
    if water is not None: soil *= np.clip((z-water)*4,0,1)
    # Waves wash the earth off a shore and leave the stones.
    if sea is not None: soil *= np.clip((z-sea-.5-.6*np.clip(fault,-.8,1))/1.3,0,1)
    line = max(1,scale*.093)
    # By a lake or the sea the trees come down to where the ground floods, further in one bay than in the next.
    dry = 1 if sea is None else np.clip((z-sea-.7-.9*np.maximum(0,bend+.5*fault))/1.6,0,1)
    wood = np.clip((r["trees"]-z)/line+.36*bend+wet,0,1)*soil*dry
    if not r["forest"]: wood.fill(0)
    if trail:=r.get("trail"):
        worn = np.clip(1.4-distance_to(trail,xyz(x,y,z).reshape(-1,3)).reshape(z.shape),0,1)
        soil,wood = soil*(1-worn),wood*(1-worn)
    cold = np.clip((z-r["snow"])/line+.57*bank+.56*normal[:,:,1]+r["wind"]*normal[:,:,0]+.26*bend,-1,1)
    tint = pigment(r["rock"])+(pigment(r["grass"])-pigment(r["rock"]))*soil[...,None]
    tint += (pigment(r["wood"])-tint)*wood[...,None]
    sand = np.zeros_like(z)
    if sea is not None and r.get("sand"):
        # The sea leaves its sand where a shore is gentle, and rock where it is steep.
        reach_ = (z-sea)/(3.2+1.6*np.clip(bend,-1,1))
        sand = np.clip(3-3*reach_,0,1)*np.clip((.34-steep_)/.12,0,1)
        tint += (pigment(r["sand"])-tint)*sand[...,None]
        soil,wet = soil*(1-sand),np.where(z>sea+.4,wet*(1-.8*sand),wet)
    tint *= np.maximum(.17,.85-.46*bank+.28*bend+.27*fault*soil)[...,None]
    # Where it never rains nothing greens the soil. The ground says so with three more.
    paint = np.column_stack((tint.reshape(-1,3),wet.ravel()*.39,3+cold.ravel(),-33-(soil+sand*(2-soil)).ravel()-3*(r["rain"]<=0))).astype("f4")
    mesh = Land(xyz(x,y,z).reshape(-1,3),normal.reshape(-1,3),paint,indices(len(z),len(z)))
    mesh.route,mesh.detail,mesh.trail,mesh.bottom = tuple(map(tuple,r.get("route",()))),n/266,r.get("trail"),None
    mesh.rough,mesh.grain = r["rough"],span[n+1]
    mesh.made,mesh.sandy = r.get("made","rock"),bool(sand.any())
    if bottom is not None:
        # At a crossing both skins share the same edge. Omit the empty cells on the other side.
        bottom[[0,-1],:] = z[[0,-1],:]
        bottom[:,[0,-1]] = z[:,[0,-1]]
        mesh.bottom = bottom.astype("f4").ravel()
        gap = (z-bottom).ravel()
        face = mesh.corners.reshape(-1,3)
        inside = gap[face]>0
        faces = [face[inside.all(1)]]
        dy,dx = np.gradient(bottom,*axes)
        lower = norm(xyz(dx,dy,-1)).reshape(-1,3)
        rim,normals = [],[]
        start = z.size
        for count in (1,2):
            i = inside.sum(1)==count
            j = (inside[i]==(count==1)).argmax(1)
            a,b,c = np.take_along_axis(face[i],(j[:,None]+np.arange(3))%3,1).T
            for k in (b,c):
                t = (gap[a]/(gap[a]-gap[k]))[:,None]
                rim.append(mesh.positions[a]+(mesh.positions[k]-mesh.positions[a])*t)
                normals.append(norm((mesh.normals[a]+lower[a])*(1-t)+(mesh.normals[k]+lower[k])*t))
            u = start+np.arange(len(a))
            v = u+len(a)
            start += 2*len(a)
            faces.extend([xyz(a,u,v)] if count==1 else [xyz(u,b,c),xyz(u,c,v)])
        if not len(faces[0]) and start==z.size: raise ValueError("The whole land is below its base. Lower base or raise a form")
        mesh.positions = np.vstack((mesh.positions,*rim,xyz(x,y,bottom).reshape(-1,3))).astype("f4")
        mesh.normals = np.vstack((mesh.normals,*normals,lower)).astype("f4")
        mesh.surface = np.vstack((paint,np.broadcast_to([*pigment(r["rock"]),.18,2,-33],(start,6)))).astype("f4")
        # A narrow lip weathers as one piece through the last few cells.
        mesh.surface[:z.size] += (mesh.surface[start:]-paint)*np.clip(1-gap[:,None]/(pitch.ravel()[:,None]*4),0,1)
        top = np.vstack(faces)
        mesh.corners = np.vstack((top,np.where(top<z.size,top+start,top)[:,::-1])).ravel()
    mesh.axes,mesh.wet,mesh.soil,mesh.flow,mesh.sea,mesh.reach = axes,wet.ravel(),soil.ravel(),flow.ravel(),sea,reach
    mesh.runs = r["rivers"]>0 or any("water" in form for form in r["forms"])          # its water slopes, and no one mirror plane holds it
    a,b = center
    # From a dry headland move out over the water to see the cliff.
    i = n
    if sea is not None and z[n,n]>sea and (z[n]<sea).any():
        i = np.where(z[n]<sea,abs(abs(span)-.5*scale),np.inf).argmin()
    rise = .29*max(0,z.max()-3*r["relief"])
    start = max(z[n,i],sea if sea is not None else -np.inf)+.04*scale
    mesh.outlook = ((a+span[i],b,start+rise),(a,b+scale,.19*z.max()+rise)) if bottom is None else (
        (a+.52*scale,b-1.8*scale,max(start*.35,(sea if sea is not None else -np.inf)+.06*scale)),(a,b,.5*z.max()))
    mesh.water,mesh.stream,mesh.falls = (None if water is None else water.ravel()),None,[]
    if water is not None:
        # The same triangles above and below give a continuous, slanting waterline.
        deep = water-z if bottom is None else np.where(bottom>water,4,water-z)
        faces = (mesh.corners if bottom is None else indices(len(z),len(z))).reshape(-1,3)
        ids = faces[(deep.ravel()[faces]>0).any(1)].ravel()
        if len(ids):
            dy,dx = np.gradient(water,*axes)
            slope = np.hypot(dx,dy)
            rush = scipy.ndimage.gaussian_filter(np.clip(2.6*slope-.11,0,1),1.8)
            froth = np.maximum.reduce((rush,scipy.ndimage.gaussian_filter(np.minimum(slope,3),5)*.83,.42*np.exp(-12*abs(deep))))
            dye = pigment(r["rock"])*(.7+.28*fault[...,None])
            clear = max(r["clear"],1e-9)
            if clear!=1:
                # Water takes the red out of what lies under it first, then the green, and gives back its own blue.
                fade = np.exp(-2*np.maximum(0,deep)[...,None]*(np.array([.31,.04,.03])+.4/clear))
                dye += (pigment(r["sand"])-dye)*sand[...,None] if r.get("sand") else 0
                dye = dye*fade+np.array([.006,.21,.24])*(1-fade)
            # Give each lip its own cross-stream coordinate and drop. Carry both down to the pool.
            from scipy.ndimage import binary_dilation, label, maximum
            steep = (slope>1.25)&(deep>0)
            falls,count = label(binary_dilation(steep,np.ones((3,3)),2))      # strands of one cliff are one fall
            falls *= steep
            drop,held,calm = np.zeros_like(z),[],np.ones_like(z)
            points,normal = xyz(x,y,water),norm(xyz(-dx,-dy,1))
            if count:
                flow_x,flow_y = (np.bincount(falls.ravel(),v.ravel()) for v in (-dx,-dy))
                angle = np.arctan2(flow_y,flow_x)[falls]
                u,v = np.cos(angle),np.sin(angle)
                lip = maximum(water,falls,np.arange(count+1))[falls]
                drop = np.where(falls,lip-water+.025,0)
                if drop.max()>.16*scale:
                    i,j = np.unravel_index(drop.argmax(),drop.shape)
                    d = 1.52*drop[i,j]
                    mesh.outlook = ((x[i,j]+d*u[i,j],y[i,j]+d*v[i,j],water[i,j]+.12*d),(x[i,j],y[i,j],water[i,j]+.31*d))
                # What drops free of the rock is a body of water and air. The skin of the stream ends at its lip and
                # begins again in the pool.
                for k in range(1,count+1):
                    own = falls==k
                    high,low = water[own].max(),water[binary_dilation(own,iterations=2)].min()
                    H = high-low
                    if H<.4: continue
                    way = norm(np.array([flow_x[k],flow_y[k]]))
                    side = np.array([-way[1],way[0]])
                    edge = high-min(.08*H,.12)
                    rim = own&(abs(water-edge)<.12*H)
                    at = xyz(x[rim],y[rim],water[rim])
                    along,start = at[:,:2]@side,np.quantile((at[:,:2]@way)[at[:,2]>=np.quantile(at[:,2],.5)],.8)
                    half = max(.12,.42*np.ptp(along))
                    # It leaves as fast as it must to clear the rock below.
                    under = own&(water<edge-.2*H)
                    speed = np.quantile((x[under]*way[0]+y[under]*way[1]-start)/np.sqrt(.204*(edge-water[under])),.9) if under.any() else 1
                    mid = way*start+side*.5*(along.min()+along.max())
                    body = max(.06,half/14)
                    mesh.falls.append(dict(pos=(*mid.tolist(),float(edge)),radius=float(body),lip=float(half/body),height=float(edge-low),
                                           flow=(*(way*np.clip(speed,.4,5)).tolist(),-2.3*float(H)**.5)))
                    calm[binary_dilation(own,iterations=9)&(water>edge-.6*H)] = .12        # smooth and dark until it lets go
                    drop[own&(water>low+.4*H)] = 0
                    near = own.ravel()[ids.reshape(-1,3)].any(1)
                    held.append((ids.reshape(-1,3)[near],edge,min(.4*H,.2),low+min(.02*H,.12)))
                    ids = ids.reshape(-1,3)[~near].ravel()
                # Breakers spread over the pool, further than the small ripples at the lip.
                impact = scipy.ndimage.gaussian_filter(np.clip(drop,0,3),8)
                froth = (froth+3*impact)*scipy.ndimage.gaussian_filter(calm,2)
                mesh.surface[:z.size,3] = np.maximum(mesh.surface[:z.size,3],.64*np.minimum(1,impact.ravel()*3))
            paint = np.column_stack((dye.reshape(-1,3),np.zeros(z.size),6+(deep/clear).clip(0,4).ravel(),-32-np.minimum(.86,froth).ravel())).astype("f4")
            points,normal = points.reshape(-1,3),normal.reshape(-1,3)
            for face,edge,over,pool in held:
                points,normal,paint,more = sliced(points,normal,paint,face,pool-points[:,2])
                ids = np.r_[ids,more]
                # Over the lip the skin thins out, and by then the sheet carries all of it.
                k,face = np.unique(face,return_inverse=True)
                paint = np.vstack((paint,paint[k]))
                paint[len(points):,3] = (edge-points[k,2])/over
                face = face.reshape(-1,3)+len(points)
                points,normal = np.vstack((points,points[k])),np.vstack((normal,normal[k]))
                points,normal,paint,more = sliced(points,normal,paint,face,points[:,2]-edge+over)
                ids = np.r_[ids,more]
            mesh.stream = settle(Figure(points,normal,paint,ids))
    mesh.damp = mesh.wet[mesh.corners[::3]%z.size] if bottom is None else np.tile(mesh.wet[top[:,0]%z.size],2)
    mesh.plants,mesh.line,mesh.seed = [r["forest"],*r["underfoot"]],r["trees"],seed
    if bottom is None: mesh = carved(mesh,z,axes,r,seed)
    return settle(mesh)
