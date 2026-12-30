"""Measured people in a continuous underlayer. Rest and posed meshes are in metres, Z up."""
from functools import cache, cached_property, partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import doing
from .clay import normals, pose_normals, subdivide
from .sculpt import norm, rotate
from .crew import once
from .schema import PHYSIQUE, Problem, validate
from .steps import WALK, RUN, between, course, ease, spin, tread

PEOPLE = dict(athlete=dict(age=26,muscle=.91,bmi=23,proportions=.72),
              stocky=dict(bmi=33,muscle=.66,proportions=.34),toddler=dict(age=2))
GRIP = dict(relaxed=[.24,.18,.24,.29,.34],open=[0]*5,fist=[.84,1,1,1,1],
            handle=[.82,.79,.8,.82,.83],phone=[.42,.36,.46,.54,.69],cup=[.61,.48,.54,.57,.59])
SIDE = (("_l",1),("_r",-1))
AXES = ("female male","baby child young old","minmuscle averagemuscle maxmuscle",
        "minweight averageweight maxweight","minheight averageheight maxheight",
        "uncommonproportions averageproportions idealproportions","african asian caucasian")


@cache
def kit():
    with np.load(Path(__file__).with_suffix(".npz")) as data: k = SimpleNamespace(**data)
    k.basis = k.basis.astype("f4")/30000
    k.weights = k.weights.astype("f4")
    k.weights /= k.weights.sum(1,keepdims=True)
    k.bones = k.bones.tolist()
    k.terms = [n.split("-") for n in k.names.tolist()]
    return k


def sample(who):
    q = dict(like=who) if isinstance(who,str) else who.copy()
    validate(q,PHYSIQUE,"body")
    if "like" in q:
        name = q.pop("like")
        if name not in PEOPLE: raise ValueError("Try describe body or give a row such as dict(age=38)")
        q = PEOPLE[name] | q
    if min(q.get(k,1) for k in "height weight bmi waist shoulder inseam shoe arms".split())<=0:
        raise ValueError("Give positive measures in cm and kg with inseam shorter than height")
    if not sum(q.get("ancestry",[1])): raise ValueError("Give three ancestry shares such as [1,1,1]")
    rng = np.random.default_rng(q.setdefault("seed",0))
    sex = q.setdefault("sex",int(rng.integers(2)))
    age = q.setdefault("age",rng.uniform(18,84))
    years = [1,2,5,10,15,20,25,45,65,85]
    def curve(f,m):
        return np.interp(age,years,(1-sex)*np.array(f)+sex*np.array(m))
    h = curve([75,86,109,139,162,163,163,163,160,156],[76,88,110,139,171,176,176,176,174,169])
    bmi = curve([17,16,16,18,21,24,26.2,28.6,29.2,26],[17,16,16,18,21,24,26.5,29.1,28.9,26])
    q.setdefault("height",rng.normal(h,h*.041))
    if q["height"]<10: raise Problem("who.height","Give the height in cm, such as 175")
    q.setdefault("bmi",bmi*np.exp(rng.normal(0,np.interp(age,[5,16,25],[.09,.17,.24-.05*sex]))))
    q.setdefault("weight",q["bmi"]*(q["height"]/100)**2)
    q["bmi"] = q["weight"]/(q["height"]/100)**2
    q.setdefault("muscle",np.clip(rng.normal(.46+.09*sex-.004*max(0,age-45),.16),0,1))
    q.setdefault("proportions",rng.beta(3,3))
    q.setdefault("ancestry",rng.dirichlet([1]*3).tolist())
    return q,h


def shape(k,q,h):
    age = q["age"]
    a = np.array(q["ancestry"])
    lean = np.interp(age,[2,10,21],[15,16,21])+3*(q["muscle"]-.5)
    axes = [[1-q["sex"],q["sex"]], [np.interp(age,[1,11,25,90],r) for r in np.eye(4)]]
    for v in (q["muscle"],.44+(q["bmi"]-lean)/25,.5+2.2*(q["height"]/h-1),q["proportions"]):
        axes.append(np.maximum(0,1-abs(2*np.clip(v,0,1)-np.arange(3))))
    mix = dict(universal=1)
    for words,values in zip(AXES,axes+[a/a.sum()]): mix.update(zip(words.split(),values))
    c = np.ones(len(k.terms),"f4")
    for i,terms in enumerate(k.terms):
        for word in terms: c[i] *= mix[word]
    delta = ((c@k.blend)@k.basis).reshape(-1,3)[k.back]
    delta[k.flip,0] *= -1
    return (k.v+delta).astype(float)


def seam(p,a,b):
    # Walk both rims in the same direction, taking the shorter next diagonal.
    b = np.roll(b,np.argmin(np.linalg.norm(p[b]-p[a[0]],axis=1))*-1)
    if (p[b[1]]-p[b[-1]])@(p[a[1]]-p[a[-1]])<0: b = np.r_[b[0],b[:0:-1]]
    f,i,j = [],0,0
    while i<len(a) or j<len(b):
        u,v = a[i%len(a)],a[(i+1)%len(a)]
        x,y = b[j%len(b)],b[(j+1)%len(b)]
        if j==len(b) or i<len(a) and np.linalg.norm(p[v]-p[x])<np.linalg.norm(p[y]-p[u]):
            f.append([v,u,x]); i+=1
        else:
            f.append([x,y,u]); j+=1
    return f


def fit(k,p,q):
    n = len(k.weights)
    j = dict(zip(k.bones,p[n:]))
    if "shift" in q:
        if set(q["shift"])-j.keys(): raise ValueError("Shift a bone from describe body such as hand_l")
        shift = np.array([q["shift"].get(b,(0,0,0)) for b in k.bones])
        p[:n] += k.weights@shift*.01
        p[n:] += shift*.01
    z = p[:,2]
    z -= z[:n].min()
    height = q["height"]*.01
    p *= height/z[:n].max()
    # The centre seam crosses between the legs at vertex 11806.
    if "inseam" in q:
        if q["inseam"]>=q["height"]: raise ValueError("Give a taller height in cm than the inseam")
        z[:] = np.interp(z,[0,z[11806],height],[0,q["inseam"]*.01,height])
    for suffix,s in SIDE:
        foot = (k.v[:,2]<-.675)&(k.v[:,0]*s>0)
        if "shoe" in q:
            y = j["foot"+suffix][1]
            p[foot,1] = y+(p[foot,1]-y)*(.01*q["shoe"]/np.ptp(p[:n,1][foot[:n]]))
        arm = np.clip((k.v[:,0]*s-.15)*9,0,1)*np.clip((k.v[:,2]-.05)*10,0,1)
        pivot = j["upperarm"+suffix]
        if "arms" in q:
            wrist = j["hand"+suffix]
            reach = np.minimum(1,np.linalg.norm(p-pivot,axis=1)/np.linalg.norm(wrist-pivot))
            p += (arm*reach)[:,None]*(wrist-pivot)*(q["arms"]-1)
    if "shoulder" in q:
        d = (q["shoulder"]*.01-j["upperarm_l"][0]+j["upperarm_r"][0])*.5
        p[:,0] += d*np.clip(k.v[:,0]/.166,-1,1)*np.clip((.61-k.v[:,2])*12,0,1)*np.clip((k.v[:,2]-.16+np.maximum(0,abs(k.v[:,0])-.2))/.22,0,1)
    p[:,1] += q.get("hump",0)*.01*np.exp(-((k.v[:,2]-.46)/.12)**2)*np.clip(k.v[:,1]*14,0,1)
    # Pin the section on either side of the tape. It stays fixed when fitting mass.
    x,y,r = k.v.T
    core = (abs(x)<.22)&(r>-.61)&(r<.58)
    taper = core*np.clip(np.minimum(.58-r,r+.61)*8,0,1)*np.clip((.22-abs(x))*15,0,1)*np.clip((.5-r)*10,0,1)
    if "waist" in q:
        t = k.t[core[k.t].all(1)]
        a,b,c = t.T
        level = j["spine_02"][2]
        hits = []
        for u,v in ((a,b),(b,c),(c,a)):
            cross = (z[u]<level)!=(z[v]<level)
            u,v = u[cross],v[cross]
            hits.extend(zip(np.flatnonzero(cross),p[u,:2]+(p[v,:2]-p[u,:2])*((level-z[u])/(z[v]-z[u]))[:,None]))
        line = np.array([point for _,point in sorted(hits,key=lambda h:h[0])])
        tape = np.linalg.norm(line[::2]-line[1::2],axis=1).sum()
        band = core*np.clip(2-abs(z-level)/(.04*height),0,1)
        p[:,:2] *= 1+band[:,None]*(q["waist"]*.01/tape-1)
        taper *= 1-band
    # Signed volume at unit density is quadratic in a change of girth.
    t = np.vstack((k.t,seam(p,k.ring,k.collar)))
    move = p[:,:2].copy()
    move[:,0] -= np.sign(x)*np.clip(-r*12,0,1)*np.interp(r,[-.61,-.36,.05],[j[b+"_l"][0] for b in ("foot","calf","thigh")])
    move *= taper[:,None]
    def mass(d):
        v = p.copy()
        v[:,:2] += d*move
        a,b,c = v[t].transpose(1,0,2)
        return (a*np.cross(b,c)).sum()*1000/6
    m = mass(0)
    lo,hi = mass(-1)-m,mass(1)-m
    b = (hi-lo)/2
    change = q["weight"]-m
    disc = b*b+2*(hi+lo)*change
    if disc<0: raise ValueError("Weight too low for these measurements. Omit weight or reduce the girths.")
    p[:,:2] += move*(2*change/(b+disc**.5))
    return j


def frame(d,across):
    z = norm(np.asarray(d))
    if not z.any(): raise ValueError("Give a nonzero limb direction, for example [0,-1,0]")
    if not np.any(across) or abs(z@norm(np.asarray(across)))>.9999: across = np.eye(3)[np.argmin(abs(z))]
    y = norm(np.cross(z,across))
    return np.stack((np.cross(y,z),y,z),1)


def arc(a,b,u):
    """Carry the side axis through the swing, then share the remaining twist over the interval."""
    axis = between(a[:,2],b[:,2])
    if np.linalg.norm(axis)>=179.999: axis = a[:,1]*180
    end = spin(axis)@a
    twist = np.degrees(np.arctan2(end[:,1]@b[:,0],end[:,0]@b[:,0]))
    return spin(u*axis)@a@rotate(z=u*twist)


GOALS = dict(
    walk=dict(travel=.72), run=dict(travel=1.1,run=1,lean=9), limp=dict(travel=.49,limp=.7),
    tired=dict(travel=.49,tired=.9), climb=dict(route=[dict(stairs=4)]),
    sit=dict(seat=[0,.36,.44],lean=7,lap=.72), squat=dict(drop=.32,lean=36,reach_l=[.1,-.9,.21],reach_r=[-.1,-.9,.21]),
    raise_arm=dict(reach_l=[.12,-.12,.98],fingers_l=[0,0,1],edge_l=[-1,0,0]),
    wave=dict(play="wave",side="left"),
    hips=dict(reach_l=[.015,-.06,-.66],reach_r=[-.015,-.06,-.66],elbow_l=[1,.35,0],elbow_r=[-1,.35,0],
              fingers_l=[-.45,-.62,-.55],fingers_r=[.45,-.62,-.55]),
    folded=dict(reach_l=[-.55,-.36,-.29],reach_r=[.54,-.36,-.52],elbow_l=[.52,-.34,-1],elbow_r=[-.52,-.34,-1],
                fingers_l=[-1,.3,.32],fingers_r=[1,.3,.12],edge_l=[0,0,1],edge_r=[0,0,1]),
    carry=dict(reach_l=[.02,-.64,-.55],reach_r=[-.02,-.64,-.55],grip_l="handle",grip_r="handle",lean=-4),
    lean=dict(lean=16,reach_l=[.1,-.9,-.2],reach_r=[-.1,-.9,-.2],fingers_l=[0,0,1],fingers_r=[0,0,1]),
    dance=dict(play="dance"),
    point=dict(play="point",side="left"),
    drink=dict(reach_l=[-.23,-.48,.13],elbow_l=[.6,-.3,-1],fingers_l=[-.5,-.62,.73],grip_l="cup"),
    pick_up=dict(beats=[dict(at=0),dict(at=.65,hand_l=[.3,-.44,1.1],lean=14,grip_l="open"),
                        dict(at=.87,hand_l=[.3,-.44,1.1],lean=14,grip_l="cup"),
                        dict(at=1.48,hand_l=[.26,-.3,1.32],grip_l="cup")]),
    take=dict(reach_l=[.06,-.89,-.32],fingers_l=[0,-1,0],edge_l=[0,0,1],grip_l="cup"))
GOALS.update({k:dict(play=k) for k in (*doing.DANCES,*doing.LAST) if k not in GOALS})


def intention(row):
    if not isinstance(row,(str,dict)): raise ValueError("Give a goal name or a row like {lean:12}")
    q = dict(like=row) if isinstance(row,str) else row
    name = q.get("like")
    if name and name not in GOALS: raise ValueError("Try describe goal or write a goal such as {lean:12}")
    return GOALS.get(name,{}) | q


def goals(do,t):
    if not isinstance(do,list): return [(1,do)]
    if not all(isinstance(q,dict) and "at" in q for q in do): raise ValueError("Give each goal an at in seconds")
    keys = [q["at"] for q in do]
    if not keys or any(a>=b for a,b in zip(keys,keys[1:])): raise ValueError("Give increasing seconds in at, starting at 0")
    i = np.searchsorted(keys,t)
    if i==0 or i==len(keys): return [(1,do[-1 if i else 0])]
    f = (t-keys[i-1])/(keys[i]-keys[i-1])
    if f==1: return [(1,do[i])]
    f = f*f*(3-2*f)
    return [(1-f,do[i-1]),(f,do[i])]


def gap(hold,points):
    if callable(hold): return np.asarray(hold(points.reshape(-1,3))).reshape(points.shape[:-1])
    delta = np.abs(points-hold["center"])-hold.get("half",0)
    return np.linalg.norm(np.maximum(delta,0),axis=-1)+np.minimum(delta.max(-1),0)-hold.get("radius",0)


def clear(b,p,rows):
    # The closest surface must belong to another limb. Never push a hand away from its own wrist.
    n = None
    for suffix,s in SIDE:
        arm,fore,hand = b.arms[s]
        if not len(fore): continue
        if any("reach"+suffix in r or "hand"+suffix in r or "lap" in r for _,r in rows):
            if n is None: n = normals(p,b.triangles)
            other = Body(points=p[~arm],normals=n[~arm])
            d,i = other.tree.query(p[fore],distance_upper_bound=.045)
            near = np.isfinite(d)
            a,i = fore[near],i[near]
            push = .001-((p[a]-other.points[i])*other.normals[i]).sum(1)
            p[a] += other.normals[i]*np.clip(push,0,.018)[:,None]
        for w,row in rows:
            if "hold"+suffix not in row: continue
            if "touch" in row:
                # Settle the soft tips on the surface after skinning. Keep the knuckle fixed.
                w = sum(a*q.get("touch",0) for a,q in rows)
                curl = sum(a*q.get("grasp",0) for a,q in rows)
                obj = row["hold"+suffix]
                for f in ("thumb","index","middle","ring","pinky"):
                    weight = b.weights[hand,list(b.joints).index(f+"_03"+suffix)]
                    tip = hand[weight>.5]
                    if not len(tip): continue
                    d = gap(obj,p[tip])
                    x = p[tip[d.argmin()]]
                    grad = norm(gap(obj,x+np.eye(3)*.0001)-gap(obj,x-np.eye(3)*.0001))
                    p[hand] -= np.minimum(1,2*weight[:,None])*grad*curl*np.clip(d.min()-.0003,-.01,.01)
            obj = row["hold"+suffix]
            d = gap(obj,p[hand])-.0007
            inside = hand[d<0]
            if not len(inside):
                if "touch" in row: break
                continue
            v = np.stack([gap(obj,p[inside]+e)-gap(obj,p[inside]-e) for e in np.eye(3)*.0001],1)
            p[inside] -= norm(v)*np.maximum(d[d<0,None],-.012)*w
            if "touch" in row: break


def last_free(distance):
    # A pad already inside may come out, but never drive deeper or go back in.
    best = np.maximum.accumulate(np.minimum(distance,0),axis=0)
    hit = distance<best-1e-9
    return np.where(hit.any(0),np.maximum(0,hit.argmax(0)-1),len(distance)-1)


def between_fingers(chain):
    """Segment distances between neighbouring fingers at each curl."""
    a,b = chain[:,:-1,:-1,None],chain[:,1:,None,:-1]
    u,v = chain[:,:-1,1:,None]-a,chain[:,1:,None,1:]-b
    def dot(x,y): return (x*y).sum(-1)
    d = a-b
    uu,uv,vv = dot(u,u),dot(u,v),dot(v,v)
    du,dv = dot(d,u),dot(d,v)
    # Closest points on the two lines, then on the segments if either ran past an end.
    x = np.clip((uv*dv-vv*du)/np.maximum(uu*vv-uv*uv,1e-20),0,1)
    y = np.clip((uv*x+dv)/np.maximum(vv,1e-12),0,1)
    x = np.clip((uv*y-du)/np.maximum(uu,1e-12),0,1)
    return np.linalg.norm(d+u*x[...,None]-v*y[...,None],axis=-1)


def close(j,suffix,s,H,at,curls,hold,steps_per_curl,thickness):
    # Sweep the pads in hand space. Stop each finger at its first contact, even on a thin handle.
    wrist = j["hand"+suffix]
    palm = j["middle_01"+suffix]-wrist
    across = j["index_01"+suffix]-j["pinky_01"+suffix]
    along,side = norm(palm),frame(palm,across)[:,0]
    names = [f+"_0" for f in ("thumb","index","middle","ring","pinky")]
    joints = np.array([[j[f+str(i)+suffix] for i in (1,2,3)] for f in names])
    angles = np.tile([65.,91.,58.],(5,1))
    angles[0] = [72,22,34]
    axis = np.tile(-s*side,(5,1))
    axis[0] = along*s
    segments = np.diff(joints,axis=1)
    segments = np.concatenate((segments,segments[:,1:]*.90),1)
    length = np.linalg.norm(palm)
    pad = length*np.array([.105,.082,.085,.079,.069])
    point = joints[:,0]-wrist
    # The bind hand is splayed. A closing hand brings its fingers side by side, an open one keeps a small fan.
    n = norm(np.cross(across,palm))
    flat = segments[1:,0]-np.outer(segments[1:,0]@n,n)
    fan = np.arctan2(np.cross(along,flat)@n,flat@along)
    abduct = np.zeros((5,3))
    abduct[1:] = (np.radians([-4,0,3,7])*np.clip(1-1.4*curls[1:],0,1)-fan)[:,None]*n
    steps = np.linspace(0,1,max(9,int(steps_per_curl)))
    if hold is not None:
        # An open thumb can already be inside a wide grip. Swing it back towards the wrist first.
        sweep = Rotation.from_rotvec(-s*side*np.radians(70*steps[:,None])).as_matrix()
        thumb = np.cumsum(segments[0],axis=0)
        samples = point[0]+(thumb@sweep.transpose(0,2,1))
        free = gap(hold,samples@H.T+at).min(1)>pad[0]
        if free.any(): abduct[0] = -s*side*np.radians(70*steps[free.argmax()])
    parent = Rotation.from_rotvec(abduct).as_matrix()
    axis = np.einsum("fi,fij->fj",axis,parent)
    if hold is None and np.max(curls)>.5:
        # Sweep the whole chain against the palm. Closing the last joint alone can bury the other two.
        way = parent
        tips = []
        for i in range(3):
            axes = axis.copy()
            if i: axes[0] = n
            v = np.radians(angles[:,i]*curls)[:,None]*axes
            way = way@Rotation.from_rotvec((steps[:,None,None]*v).reshape(-1,3)).as_matrix().reshape(-1,5,3,3)
            tips.append((way@segments[:,i,:,None])[...,0])
        bones = point[:,None]+np.cumsum(np.stack(tips,2),axis=2)
        hit = (bones[:,:,2]@along<length) & (bones[:,:,2]@(-s*n)<thickness+pad)
        stop = np.where(hit.any(0),np.maximum(0,hit.argmax(0)-1),len(steps)-1)
        roots = np.broadcast_to(point[1:,None],bones[:,1:,:1].shape)
        for _ in range(3):
            folded = bones[np.minimum(np.arange(len(steps))[:,None],stop[1:]),np.arange(1,5)]
            gap_to = between_fingers(np.concatenate((roots,folded),2))
            free = last_free(gap_to-(pad[1:-1]+pad[2:])[:,None,None]).min((1,2))
            if np.all(free==len(steps)-1): break
            stop[1:-1] = np.minimum(stop[1:-1],free)
            stop[2:] = np.minimum(stop[2:],free)
        # The thumb closes last, across the folded fingers.
        closed = bones[stop[1:],np.arange(1,5)]
        thumb = bones[:,0]
        thumb = np.concatenate((thumb,.5*(thumb[:,:-1]+thumb[:,1:])),1)
        gap_to = np.linalg.norm(thumb[:,:,None,None]-closed,axis=-1)
        touch = (gap_to<pad[0]+pad[1:,None]).any((1,2,3))
        stop[0] = max(0,touch.argmax()-1) if touch.any() else len(steps)-1
        curls = curls*steps[stop]
    out = {}
    if hold is None: steps = np.ones(1)
    for i in range(3):
        v = np.radians(angles[:,i]*curls)[:,None]*axis
        rot = Rotation.from_rotvec((steps[:,None,None]*v).reshape(-1,3)).as_matrix().reshape(-1,5,3,3)
        if hold is not None:
            d = ((parent@rot)@segments[:,i,:,None])[...,0]
            points = (point[:,None]+d[:,:,None,:]*np.array([.5,1])[None,None,:,None])@H.T+at
            stop = last_free(gap(hold,points)-pad[:,None]).min(1)
            rot = rot[stop,np.arange(5)]
        else: rot = rot[0]
        parent = parent@rot
        point = point+(parent@segments[:,i,:,None])[...,0]
        out.update({f+str(i+1)+suffix:m for f,m in zip(names,rot if i else parent)})
        axis[0] = norm(np.cross(across,palm))
    return out


def build_factors(q):
    return np.clip([(q["age"]-48)/40,(13-q["age"])/11,(q["bmi"]-22)/18],0,1)


def pace_at(scale,old,child,wide,travel,fast,tired):
    stride = scale*travel*(1-.27*old-.13*child-.12*wide-.19*tired)
    period = (1.05-.36*fast)*np.sqrt(scale/1.75)*(1+.18*old+.1*wide+.16*tired)
    return stride,period


def footprint(place,v,s,home,scale,child,wide):
    here,facing = place(v)
    return here+facing@(home+[s*(.04+.023*wide+.021*child)*scale,0,0]),facing[:,0]


def strides(track,scale,old,child,wide):
    """A keyed walk. Sample both the gait and the ground mark at each landing, even when seeking backwards."""
    placed = any("to" in r or "heading" in r for r in track)
    def key(r):
        stride,period = pace_at(scale,old,child,wide,r.get("travel",0),r.get("run",0),r.get("tired",0))
        return r["at"],r.get("period",period),0 if placed else r.get("_stride",stride),0 if placed else r.get("turn",0)
    clock,when,walked = course(tuple(map(key,track)))
    def place(v):
        t = when(v)
        if placed:
            rows = goals(track,t)
            return sum(w*np.asarray(r.get("to",(0,0,0))) for w,r in rows),rotate(z=sum(w*r.get("heading",0) for w,r in rows))
        point,h = walked(t)
        return point,rotate(z=h)
    def going(v):
        a,b = place(v-.5)[0],place(v+.5)[0]
        run = sum(w*r.get("run",0) for w,r in goals(track,when(v)))
        return WALK.to(RUN,run).at(np.linalg.norm(b-a)/(when(v+.5)-when(v-.5))/np.sqrt(scale/1.75))
    return clock,when,place,going


def timed_steps(track,q,seconds):
    """Read the same prints for sound and ground as for the leg solve."""
    if not isinstance(track,list) or not track: return
    track = [intention(r) for r in track]
    if any("route" in r for r in track) or not any(r.keys() & {"to","heading","turn","travel"} for r in track): return
    old,child,wide = build_factors(q)
    scale = q["height"]*.01
    clock,when,place,going = strides(track,scale,old,child,wide)
    previous = {}
    for i in range(int(2*clock(seconds))+1):
        p = i*.5
        suffix,s = SIDE[i%2]
        t = when(p)
        if t>seconds or any("foot"+suffix in r for _,r in goals(track,t)): continue
        gait = going(p)
        point = footprint(place,p+gait.over,s,np.zeros(3),scale,child,wide)[0]
        if s not in previous:
            previous[s] = footprint(place,p-1+going(p-1).over,s,np.zeros(3),scale,child,wide)[0]
        if np.linalg.norm(point-previous[s])>.01*scale:
            yield float(t),s,1 if gait.duty<.5 else .8,point
        previous[s] = point


def skeleton(b,u,walk,turn,grip,aim,rows,ground,track,adjust=None,bend_back=0):
    from .person import hinge, soft_min
    from .locomotion import plan_route
    j,q = b.joints,b.who
    def get(k,base=0): return sum(w*np.asarray(r.get(k,base)) for w,r in rows)
    old,child,wide = build_factors(q)
    scale = q["height"]*.01
    tired,fast = get("tired"),get("run")
    stride,period = pace_at(scale,old,child,wide,get("travel",.72 if walk else 0),fast,tired)
    stride,period = get("_stride",stride),get("period",period)
    if period<=0: raise ValueError("Give a positive period in seconds, such as 1.05")
    origin = get("to",[0.,0.,0.]).astype(float)
    heading = get("heading")
    route = next((r["route"] for _,r in rows if "route" in r),None)
    path = plan_route(dict(route=route,height=scale,motion="run" if fast>.5 else "walk")).pose(u,1+.42*wide) if route else None
    if path:
        origin += rotate(z=heading)@path.origin*scale/1750
        heading += path.heading
    direct,deed = rows[0][1].get("_step"),rows[0][1].get("_path")
    path = direct or deed or path
    timed = not (path or walk) and isinstance(track,list) and any(
        r.keys() & {"to","heading","turn","travel","_stride","period","run"} for r in track)
    rate = get("turn")
    phase = u if walk else u/period
    length = abs(stride)
    pace = min(1,length/(.5*scale))
    if timed:
        clock,when,place,going = strides(track,scale,old,child,wide)
        phase = clock(u)
        before,after = place(phase-.5),place(phase+.5)
        length = np.linalg.norm(after[0]-before[0])
        pace = min(1,length/(.5*scale)+np.linalg.norm(after[1]-before[1]))
        period = when(phase+.5)-when(phase-.5)
    else:
        def place(v,start=origin):
            h = v*period*rate
            mid = rotate(z=heading+.5*h)
            return start-mid[:,1]*(stride*v*np.sinc(h/360)),rotate(z=heading+h)
    origin,world = place(phase if not walk else 0)
    if path:
        tilt,swing,pace = path.weight,path.swing,path.activity
        period,length = path.seconds,path.stride*scale/1750
        if deed: deed.support = {}
    step = 2*np.pi*phase
    if not path: tilt,swing = np.sin(step),np.cos(step-.28)
    dance = np.sin(2*np.pi*u*get("beat",1))*get("sway")
    lean = 1+8*old+1.6*child+8*tired+get("lean")+1.6*(q["muscle"]-.55)
    # A body sways at rest only as far as both feet share its weight.
    rock = tilt*pace+(.36*np.cos(q["seed"]+.25*np.sin(step))*(1-pace)+dance)*(path.shared if path else 1)
    shift = np.array([(.024+.015*child)*rock+.035*dance+.023*get("limp"),.43*get("drop"),-get("drop")-.023*dance**2])*scale
    if direct: shift += get("_shift")
    seat = sum(w for w,r in rows if "seat" in r)
    if seat or path and path.seated:
        if seat:
            target = sum(w*np.asarray(r["seat"]) for w,r in rows if "seat" in r)/seat
            seat_at = world.T@(target-origin)
        else:
            seat = path.seated
            seat_at = np.array([0,.2*scale,path.move.seat*scale/1750])
            rows[0][1]["_seat"] = seat,origin+world@seat_at
        shift = (1-seat)*shift+seat*(seat_at-j["pelvis"]+[0,0,.041*scale])
        if not deed: lean += 25*4*seat*(1-seat)
    if deed:
        _,dx,dy,roll,pitch,twist,pendulum,follow = rows[0][1]["_motion"]
        shift[:2] += [dx,dy]
        lean -= pitch
    if adjust is not None: shift += world.T@adjust
    if bend_back:
        lean += bend_back
        shift[1] += .08*scale*np.sin(np.radians(bend_back))
    # Let an outlying wrist draw the torso forward before the elbow runs out of reach.
    for suffix,_ in SIDE:
        if any("hand"+suffix in r for _,r in rows) and not seat and not rows[0][1].get("_bind"):
            arm,elbow,wrist = (j[a+suffix] for a in ("upperarm","lowerarm","hand"))
            reach = np.linalg.norm(elbow-arm)+np.linalg.norm(wrist-elbow)
            d = world.T@(get("hand"+suffix,origin+world@wrist)-origin)-arm-shift
            strain = max(0,np.linalg.norm(d)-reach)
            lean += min(32.,140*strain/scale)*max(0,-norm(d)[1])
            shift[2] -= min(.18*scale,strain)*max(0,-norm(d)[2])
    yaw = 6*swing*pace+11*dance
    # The hip over the leg that carries stands high, the other one drops, and the back bends the other way.
    tip = 3*rock+tilt*pace
    R = dict(pelvis=rotate(y=-tip,z=-yaw),spine_01=rotate(.38*lean,2*rock),
             spine_03=rotate(.62*lean,3*rock,2*yaw),neck_01=rotate(-.84*lean,-rock,-.7*yaw))
    if direct:
        twist = get("_twist")
        R["pelvis"] = rotate(y=-tip,z=.34*twist-yaw)
        R["spine_03"] = rotate(.62*lean,3*rock,2*yaw+.66*twist)
        R["neck_01"] = rotate(-.93*lean,-rock,-yaw)
    if deed:
        breath = get("breath")
        yaw += 6*(twist-swing*pace)
        R["spine_01"] = rotate(.32*lean,rock+.28*roll,.54*yaw)
        R["spine_02"] = rotate(.38*lean,2*rock+.4*roll,.78*yaw)
        R["spine_03"] = rotate(.30*lean-breath,2*rock+.32*roll,.68*yaw)
    if any("gaze" in r for _,r in rows):
        for bone,share,lag in (("neck_01",.74,0),("spine_03",.26,.14)):
            keys = goals(track,u-lag) if isinstance(track,list) else rows
            target = sum(w*np.asarray(r.get("gaze",origin+world@[0,-2,scale*.9])) for w,r in keys)
            d = world.T@(target-origin)-j["head"]-shift
            azimuth = np.arctan2(d[0],-d[1])
            limit = np.radians(105)
            if abs(azimuth)>limit and isinstance(track,list):
                # Keep the side from which the gaze went behind us. On the far side turn back through centre.
                angles = [azimuth]
                for key in reversed(track):
                    if key["at"]>=u-lag: continue
                    v = rotate(z=-key.get("heading",0))@(np.asarray(key.get("gaze",target))-key.get("to",[0,0,0]))-j["head"]
                    entry = np.arctan2(v[0],-v[1])
                    angles.append(entry)
                    if abs(entry)<=limit: break
                if azimuth*np.unwrap(angles[::-1])[-1]<0:
                    azimuth = -np.sign(azimuth)*limit*(1-2*ease(np.pi,limit,abs(azimuth)))
            pitch,yaw = np.clip(np.degrees([np.arctan2(-d[2],np.linalg.norm(d[:2])),azimuth]),[-46,-105],[52,105])
            R[bone] = rotate(share*pitch,0,share*yaw)@R[bone]
    legs,rounds,pinned = [],[],[]
    gait = path.gait if path else going(phase) if timed else WALK.to(RUN,fast).at(length/period/np.sqrt(scale/1.75))
    # Stiff old joints and a sore leg bend the knee less, tired ones and a load more.
    size = 1-.25*old+.4*tired+.6*get("load")
    # The ankles go round below the hip joints, wherever a body has them.
    if gait: shift[1] += pace*(j["foot_l"][1]-j["thigh_l"][1])
    for suffix,(s,lag,home) in b.legs.items():
        hip,knee,heel,ball = (j[a+suffix] for a in ("thigh","calf","foot","ball"))
        v = (path.rounds[s or 1] if path and gait else phase+lag)%1
        # A foot keeps the gait it landed with, and takes on the next one as it swings there.
        n = np.floor(phase+lag)
        here,there = (going(n+i-lag) for i in (0,1)) if timed else (gait or WALK,)*2
        pitch,lift,f,_ = tread(here,v,scale,old)
        if timed:
            # Keep the take-off time of the planted foot while changing to the new landing.
            mix = ease(here.duty,1,v)
            pitch += mix*(there.roll(v)*(1-.28*old)-pitch)
            v = gait.at_phase(v,here.duty)
        pitch *= pace
        lift *= pace
        width = (.068-.028*pace+.023*wide+.021*child)*scale
        angle = s*(8-4*pace)
        if path:
            at,angle,pitch,_ = path.feet[s or 1]
            spot = origin+world@(home+at*scale/1750)
            lift = 0
        elif rate or timed:
            # Sample the path when the hips pass over each footprint, even mid-turn.
            previous,next_ = (footprint(place,v,s,home,scale,child,wide) for v in (n-lag+here.over,n+1-lag+there.over))
            spot = (1-f)*previous[0]+f*next_[0]
            way = world.T@((1-f)*previous[1]+f*next_[1])
            angle = 4*s+np.degrees(np.arctan2(way[1],way[0]))
        else: spot = origin+world@(home+[s*width,stride*(v-here.over-f),0])
        fixed = any("foot"+suffix in r for _,r in rows)
        if deed: deed.support[suffix] = deed.feet[s or 1][-1]
        pinned.append(fixed)
        if fixed:
            pitch = lift = 0
            spot = get("foot"+suffix,spot)
            if deed:
                # This pose owns its footprints. The balance solve and the deed report use the same support.
                floor = at[2]*scale/1750 if deed.move.rise else 0.
                deed.support[suffix] = abs(spot[2]-origin[2]-floor)<.001
        at = world.T@(spot-origin)
        yaw = rotate(z=angle)
        floor = 0.
        if ground:
            x,y = spot[:2]
            r = .035*scale
            if hasattr(ground,"heights"):
                a,c,d,e = ground.heights(spot[:2]+r*np.array([[1,0],[-1,0],[0,1],[0,-1]]))
            else: a,c,d,e = ground(x+r,y),ground(x-r,y),ground(x,y+r),ground(x,y-r)
            grade,floor = [(a-c)/(2*r),(d-e)/(2*r)],(a+c+d+e)/4
            yaw = world.T@frame([-grade[0],-grade[1],1],world@yaw[:,0])
        toe = max(0,pitch)+min(0,pitch+34)
        F = yaw@rotate(-pitch)
        sole = b.soles[suffix]
        # Fix the heel, then the ball joint, then the toe. The joint lies above the sole.
        if pitch>0:
            target = at+(yaw-F)@[0,.021*scale,-heel[2]]
        else:
            tip = np.array([0,sole[:,1].min()-heel[1],-heel[2]])
            target = at+yaw@tip+(yaw@rotate(-toe))@(ball-heel-tip)-F@(ball-heel)
        # Seat the rolled sole vertically without moving the print along the slope.
        toes = yaw@rotate(-toe)
        if ground:
            local = (sole-heel)@F.T
            ahead = sole[:,1]<ball[1]
            local[ahead] = (sole[ahead]-ball)@toes.T+F@(ball-heel)
            xy = ((local+target)@world.T+origin)[:,:2]
            height = (np.max(ground.heights(xy)-local[:,2]) if hasattr(ground,"heights")
                      else max(ground(x,y)-z for (x,y),z in zip(xy,local[:,2])))
        else:
            base = (sole-heel)@F[2]
            height = -np.where(sole[:,1]<ball[1],(sole-ball)@toes[2]+F[2]@(ball-heel),base).min()
        target[2] = at[2]+lift+height
        a,c = np.linalg.norm(knee-hip),np.linalg.norm(heel-knee)
        delta = target-j["pelvis"]-R["pelvis"]@(hip-j["pelvis"])-shift
        legs.append([suffix,s,hip,knee,heel,F,pitch-toe,delta,a,c])
        rounds.append((v,delta[2]+shift[2],np.linalg.norm(delta[:2]),a+c,heel[2]-hip[2]+floor,size*(1-.6*get("limp")*(s<0))))
    near = pace*bool(gait)
    if near:
        v,up,flat,long,rest,size = np.array(rounds).T
        ride,roll,rise = gait.ride(v,up,flat,long,rest,length,period,size,get("gravity",9.81))
        for leg,more,up,fixed in zip(legs,near*roll,near*rise,pinned):
            if fixed: continue
            # Roll about the actual ball joint. Only a released foot may rise freely.
            back = leg[4]-j["ball"+leg[0]]
            angle = min(15.,np.degrees(more/max((leg[5]@back)[1],.03*scale)))
            foot = leg[5]@rotate(angle)
            leg[7] += (foot-leg[5])@back+[0,0,up]
            leg[5],leg[6] = foot,leg[6]-angle
    room = [d[2]+np.sqrt(max(0,(a+c)**2-d[:2]@d[:2])) for *_,d,a,c in legs]
    dz = room[0]
    for one in room[1:]: dz = soft_min(dz,one,.025-.023*near)
    dz = reach = dz-.002+.0015*near
    if direct and not ground or seat or get("drop") or dance or get("_air") or deed and adjust is not None: dz = min(0,dz)
    if near: dz += pace*(soft_min(ride,reach,.002)-dz)
    shift[2] += dz
    R["Root"] = world
    lap = {}
    for suffix,s,hip,knee,heel,foot,bend,d,a,c in legs:
        d[2] -= dz
        pole = [s*(.13+get("drop")),-1,0]
        if any("knee"+suffix in r for _,r in rows): pole = get("knee"+suffix,pole)
        upper = hinge(np.zeros(3),d,pole,a,c)
        lap[suffix] = j["pelvis"]+shift+R["pelvis"]@(hip-j["pelvis"])+get("lap")*upper+[0,0,.078*scale]
        if deed and seat:
            lap[suffix] += [s*.018*scale,0,.006*scale]
        thigh = frame(upper,[1,0,0])@frame(knee-hip,[1,0,0]).T
        calf = frame(d-upper,[1,0,0])@frame(heel-knee,[1,0,0]).T
        R["thigh"+suffix],R["calf"+suffix],R["foot"+suffix] = R["pelvis"].T@thigh,thigh.T@calf,calf.T@foot
        R["ball"+suffix] = rotate(bend)
    if set(turn)-j.keys(): raise ValueError("Use a bone from describe body such as upperarm_l")
    def local(bone): return rotate(*turn[bone])@R[bone] if bone in turn else R[bone]
    chest,base = local("pelvis"),j["pelvis"]+shift
    last = j["pelvis"]
    for name in ("spine_01","spine_02","spine_03"):
        R.setdefault(name,np.eye(3))
        base += chest@(j[name]-last)
        last,chest = j[name],chest@local(name)
    if bind:=rows[0][1].get("_bind"):
        head = base+chest@(j["neck_01"]-last)
        face = chest@R["neck_01"]
        head += face@(j["head"]-j["neck_01"]+rows[0][1]["_eyes"])
        bind(origin+world@head,world@face,world@chest,rows)
        if adjust is None and not seat:
            # A low grip needs both knees. Allow for the last few cm of shoulder travel.
            hands = {k:get("hand"+k,origin+world@j["hand"+k])-origin for k,_ in SIDE if any("hand"+k in r for _,r in rows)}
            depth = max((j["pelvis"][2]-p[2] for p in hands.values()),default=0)
            low = np.clip(depth/(.22*scale),0,1)
            lower = 0.
            for suffix,p in hands.items():
                arm,elbow,wrist = (j[k+suffix] for k in ("upperarm","lowerarm","hand"))
                d = world.T@p-base-chest@(arm-last)
                length = np.linalg.norm(arm-elbow)+np.linalg.norm(elbow-wrist)
                lower = max(lower,-d[2]-np.sqrt(max(0,(length+(.004-.018*low)*scale)**2-d[:2]@d[:2])))
            if not bend_back and low and lower>.18*scale and get("touch"):
                bend_back = min(46,190*(lower/scale-.18))*get("touch")*low
                return skeleton(b,u,walk,turn,grip,aim,rows,ground,track,None,bend_back)
            if lower>.001:
                room = max(0,j["pelvis"][2]+shift[2]-.15*scale)
                room = min(room,.16*scale+low*room)
                return skeleton(b,u,walk,turn,grip,aim,rows,ground,track,[0,0,-min(room,lower)*get("touch")],bend_back)
    for suffix,s in SIDE:
        collar,arm,elbow,wrist = (j[a+suffix] for a in ("clavicle","upperarm","lowerarm","hand"))
        a,c = np.linalg.norm(elbow-arm),np.linalg.norm(wrist-elbow)
        # Upper arms swing about a line a little behind the body, in a run far behind it. The elbow closes as the arm comes ahead.
        # From walks and runs of some forty people.
        back = s*(pendulum if deed else swing if direct else pace*swing)
        sweep = 17+5*fast-5*tired-4*old
        swing_arm = back*sweep+(get("_breath") if direct else .46*follow if deed else 0)
        flex = 13+pace*(14+75*fast)-(11+3*fast)*back+6*child
        behind = 5+20*fast*pace-lean
        upper = rotate(swing_arm+behind,s*(-7-7*wide-8*child))@[0,0,-a]
        bent = rotate(swing_arm+behind-flex,s*(-4-5*wide),-s*14*fast*pace)
        lower = bent@[0,0,-c]
        palm = j["middle_01"+suffix]-wrist
        across = j["index_01"+suffix]-j["pinky_01"+suffix]
        # The thumb goes along as the elbow closes. On a forearm that comes up it is on top and the palm faces the body.
        hand,edge = lower,bent@[0,-1,0]
        high = abs(turn.get("upperarm"+suffix,[0,0,0])[1])
        if suffix[1:] in aim:
            upper,lower,hand,edge = aim[suffix[1:]]
            upper,lower = norm(np.array(upper))*a,norm(np.array(lower))*c
        shoulder = base+chest@(collar-last)
        for _,row in rows:
            if (axes:=row.get("_align"+suffix)) is not None:
                way = chest.T@world.T@axes
                row["fingers"+suffix],row["edge"+suffix] = -way[:,1],way[:,2]
        weight = sum(w for w,r in rows if "hand"+suffix in r or "reach"+suffix in r or "lap" in r)
        C = np.eye(3)
        rest = upper+lower
        # Key the bend plane and palm at the ends of a reach. A chord through the shoulder
        # shortens the arm, and projecting an edge anew at every point can reverse it.
        blend = weight and len(rows)==2 and all("hand"+suffix not in r and "lap" not in r for _,r in rows)
        def minimum(r):
            if any(k+suffix in r for k in ("hand","elbow","hold")) or "lap" in r: return abs(a-c)
            return np.sqrt(a*a+c*c+2*a*c*np.cos(np.radians(150)))
        if blend:
            def reach(row):
                if "reach"+suffix not in row:
                    return frame(rest,upper),np.linalg.norm(rest),frame(lower,edge),frame(hand,edge)
                d = np.asarray(row["reach"+suffix])*(a+c)
                if not np.any(d): d = np.array([0.,0.,-.001])
                length = np.clip(np.linalg.norm(d),minimum(row),a+c)
                pole = chest.T@row.get("elbow"+suffix,[s*.55,.32,-1])
                goal = norm(d)*length
                fore = goal-hinge(np.zeros(3),goal,pole,a,c)
                side = row.get("edge"+suffix,[0,0,1])
                return frame(d,pole),length,frame(fore,side),frame(row.get("fingers"+suffix,fore),side)
            (v,left),(f,right) = rows
            first,r0,B0,H0 = reach(left)
            last_arm,r1,B1,H1 = reach(right)
            direction = arc(first,last_arm,f)
            goal = direction[:,2]*(v*r0+f*r1)
            upper = hinge(np.zeros(3),goal,direction[:,0],a,c)
            lower = goal-upper
            fore = arc(B0,B1,f)
            edge = spin(between(fore[:,2],lower))@fore[:,0]
            palm_frame = arc(H0,H1,f)
        for iteration in range(3 if weight and not blend else 1):
            if weight and not blend:
                root = shoulder+chest@C@(arm-collar)
                goal = sum(w*(lap[suffix]-root if "lap" in r and "hand"+suffix not in r and not (deed and "reach"+suffix in r) else world.T@(np.asarray(r["hand"+suffix])-origin)-root if "hand"+suffix in r else
                              chest@((a+c)*np.asarray(r["reach"+suffix])) if "reach"+suffix in r else chest@rest) for w,r in rows)
                if np.linalg.norm(goal)<1e-6: goal = np.array([0.,0.,-.001])
                goal = norm(goal)*np.clip(np.linalg.norm(goal),sum(w*minimum(r) for w,r in rows),a+c)
                pole = get("elbow"+suffix,[s*.55,.32,-1])
                if deed and seat and not any("hand"+suffix in r for _,r in rows):
                    pole = [s*.88,.43,-.32]
                upper = chest.T@hinge(np.zeros(3),goal,pole,a,c)
                lower = chest.T@goal-upper
                hand = get("fingers"+suffix,norm(lower))
                edge = get("edge"+suffix,[0,0,1])
                if get("lap") and not any("hand"+suffix in r for _,r in rows):
                    hand = (1-seat)*hand+seat*np.array([0,-1,-.07])
                    edge = (1-seat)*np.asarray(edge)+seat*np.array([-s,0,0])
            if direct:
                if "_palm"+suffix in row:
                    axis = norm(-lower)
                    start = np.array([0,.8,.6])
                    tangent = norm([1,0,0]-(start+axis)*axis[0]/max(.001,1+start@axis))
                    palm_turn = np.column_stack((tangent,np.cross(axis,tangent),axis))@rotate(*row["_palm"+suffix])
                    hand,edge = -palm_turn[:,2],-palm_turn[:,1]
                if (hold:=row.get("_hold"+suffix)) is not None:
                    way = chest.T@world.T@hold.basis
                    hand = (1-hold.reach)*norm(lower)-hold.reach*way[:,1]
                    edge = [0,0,1] if hold.reach<.01 else way[:,2]
            if iteration==2 and (direct or deed or any("hand"+suffix in r for _,r in rows)): break
            rise = high or np.degrees(np.arccos(np.clip(-upper[2]/a,-1,1)))
            C = rotate(y=-s*max(0,rise-45)*.24,z=-s*max(0,-upper[1]/a)*17)
        R["clavicle"+suffix] = C
        A = spin(between(elbow-arm,upper if high else C.T@upper))
        twist = np.eye(3) if high else C.T
        B = frame(twist@lower,twist@edge)@frame(wrist-elbow,across).T
        R["upperarm"+suffix],R["lowerarm"+suffix] = A,A.T@B
        if rows[0][1].get("_wrists"): continue
        if not blend: palm_frame = frame(hand,edge)
        if s>0 and (wave:=get("wave")): palm_frame = rotate(y=24*np.sin(11*u)*wave)@palm_frame
        R["hand"+suffix] = B.T@twist@palm_frame@frame(palm,across).T
        curl = grip.get(suffix[1:],"relaxed") if isinstance(grip,dict) else grip
        def curls(key):
            if isinstance(key,str) and key in GRIP: return np.array(GRIP[key])
            if isinstance(key,str) or len(key)!=5: raise ValueError("Give five curls from thumb to little finger or try fist")
            return np.asarray(key)
        hold = next((r["hold"+suffix] for _,r in rows if "hold"+suffix in r),None)
        fingers = sum(w*curls(r.get("grip"+suffix,"fist" if "hold"+suffix in r else curl)) for w,r in rows)
        H = world@chest@C@B@R["hand"+suffix]
        at = origin+world@(shoulder+chest@(C@(arm-collar)+upper+lower))
        R.update(close(j,suffix,s,H,at,fingers,hold,b.pixels*.025,b.thickness[s]))
    for bone,r in turn.items(): R[bone] = rotate(*r)@R.get(bone,np.eye(3))
    bones = j.keys()
    M = np.array([R.get(b,np.eye(3)) for b in bones])
    rest = np.array([j[b] for b in bones])
    T = rest-(M@rest[:,:,None])[:,:,0]
    T[0] = origin+world@shift
    for i,h in enumerate(b.parent):
        if h>=0: T[i],M[i] = M[h]@T[i]+T[h],M[h]@M[i]
    # For a held pose, bring the weighted centre back inside the supporting soles.
    standing = deed and path.move.kind in ("wait","hold") and "_air" not in rows[0][1] and any(
        "foot"+k in r for _,r in rows for k,_ in SIDE) and all(np.array_equal(r["to"],track[0]["to"]) for r in track)
    conflict = any(k=="pelvis" or k=="Root" or k.startswith(("thigh_","calf_","foot_","ball_")) for k in turn)
    if adjust is None and not (pace or seat or path and not standing or turn and (not standing or conflict) or walk or timed or ground) and any(rows[0][1]):
        at = dict(zip(bones,(M@rest[:,:,None])[:,:,0]+T))
        centre = .204*at["pelvis"]+.33*at["spine_03"]+.08*at["head"]
        for suffix,_ in SIDE:
            centre += sum(w*at[name+suffix] for name,w in (("thigh",.05),("calf",.064),("foot",.033),("lowerarm",.027),("hand",.019)))
        feet = np.array([world.T@at["foot"+suffix] for suffix in b.legs])
        if standing:
            support = feet[[deed.support[k] for k in b.legs],:2]
            if not len(support): return M,T
        else: support = feet[feet[:,2]<feet[:,2].min()+.02,:2]
        xy = (world.T@centre)[:2]
        offset = np.clip(xy,support.min(0)-scale*np.array([.016,.067]),support.max(0)+.012*scale)-xy
        if standing and len(support)==1:
            # Transfer the load as the other sole leaves the floor. The planted leg follows only part way.
            offset = (support[0]-xy)*np.clip(np.ptp(feet[:,2])/(.06*scale),0,1)
        if np.linalg.norm(offset)>.001:
            return skeleton(b,u,walk,turn,grip,aim,rows,ground,track,world@np.r_[offset,0.])
    return M,T


def skin(b,M,T):
    # Dual quaternions keep the diameter of a turning wrist.
    r = Rotation.from_matrix(M).as_quat(canonical=True)
    for i,h in enumerate(b.parent):
        if h>=0 and r[i]@r[h]<0: r[i]*=-1
    d = np.column_stack((T*r[:,3:]+np.cross(T,r[:,:3]),-(T*r[:,:3]).sum(1)))
    q = b.skin@np.column_stack((r,d))
    q /= np.linalg.norm(q[:,:4],axis=1,keepdims=True)
    v,w,x,y = q[:,:3],q[:,3:4],q[:,4:7],q[:,7:]
    p = b.points+w*x-y*v+np.cross(v,x+2*(np.cross(v,b.points)+w*b.points))
    # Let the inside of a fold shorten. A rigid blend balloons at the armpit.
    i = b.fold
    A = (b.skin[i]@M.reshape(-1,9)).reshape(-1,3,3)
    linear = (A@b.points[i,:,None])[:,:,0]+b.skin[i]@T
    p[i] += .72*(linear-p[i])
    for _ in range(3): p[i] += b.relax*(b.around@p-p[i])
    return p


def cut(p,attr,t,d):
    # A triangle across the hem has one corner alone. Cut both edges from there.
    inside = d[t]>=0
    count = inside.sum(1)
    split = (count==1)|(count==2)
    one = count[split]==1
    row = t[split]
    a,b,c = np.take_along_axis(row,(np.argmax(inside[split]==one[:,None],1)[:,None]+np.arange(3))%3,1).T
    i,j = np.tile(a,2),np.r_[b,c]
    f = (d[i]/(d[i]-d[j]))[:,None]
    u,v = np.arange(len(p),len(p)+len(i)).reshape(2,-1)
    def extend(x): return np.vstack((x,x[i]+f*(x[j]-x[i])))
    return extend(p),extend(attr),np.vstack((t[~split],np.c_[a,u,v],np.c_[u,b,c],np.c_[u,c,v])),np.r_[count[~split]==3,one,~one,~one]


class Body(SimpleNamespace):
    @cached_property
    def tree(self): return cKDTree(self.points)

    def distance(self,points):
        """Signed distance near the cloth, in metres. Project on the nearest tangent plane."""
        _,i = self.tree.query(points)
        return ((points-self.points[i])*self.normals[i]).sum(-1)

    def join(self,ring):
        """Append another neck rim in winding order. Returns points, triangles and smooth normals."""
        p = np.vstack((self.points,ring))
        t = np.vstack((self.triangles,seam(p,self.ring,np.arange(len(self.points),len(p)))))
        return p,t,normals(p,t)

    def pose(self,u=0,*,walk=False,turn=None,grip="relaxed",aim=None,do=None,ground=None):
        """For do give a goal name, a row or rows with at in seconds. Ground takes x,y and returns height in metres.
        Give hold_l or hold_r a signed distance on rows of XYZ points, or a center with half sizes and radius.
        Without do, u is one turn of a walk or a quiet breath. Add local XYZ degrees by bone. Grip takes five curls from thumb to little finger, or l and r rows. For aim give l or r four directions along the upper arm, forearm, fingers and toward the index finger."""
        return self.flesh(*self.stand(u,walk=walk,turn=turn,grip=grip,aim=aim,do=do,ground=ground))

    def stand(self,u=0,*,walk=False,turn=None,grip="relaxed",aim=None,do=None,ground=None):
        """The bones alone, as flesh() takes them. They cost little, so a prop can follow a hand before the body is made."""
        if isinstance(do,list): do = [intention(r) for r in do]
        elif do is not None:
            do = intention(do)
            if "beats" in do:
                beats = do.pop("beats")
                do.pop("like",None)
                do = [intention(r)|do for r in beats]
        from .led import lead, leads, stands, told as asked
        first = do[0] if isinstance(do,list) and do else do or {}
        led = first["_led"] if "_led" in first else None if walk else asked(self,do,u)
        if led and "_led" not in first:
            # Everything goes on from where a dance has come to.
            way,turned = led[1]["home"]
            def went(r): return r if stands(r,led[1]["sits"]) else r|dict(to=np.asarray(r.get("to",(0,0,0)))+rotate(z=r.get("heading",0))@[*way,0],heading=r.get("heading",0)+turned)
            do = [went(r) for r in do] if isinstance(do,list) else went(do)
        rows = goals(do if do is not None else {},u)
        if len(rows)==2:
            (a,left),(b,right) = rows
            for suffix,_ in SIDE:
                key = "hold"+suffix
                if key in left and key in right and isinstance(left[key],dict) and isinstance(right[key],dict):
                    obj = {k:a*np.asarray(left[key].get(k,0))+b*np.asarray(right[key].get(k,0)) for k in left[key].keys()|right[key].keys()}
                    left[key] = right[key] = obj
        def has(*names): return sum(w for w,r in rows if any(n in r for n in names))
        if led:
            # What sits, walks, stands on a given place, holds, reaches or looks at something stays with it. There a hand leaves what it does only for something to do.
            below = led[1]["fixed"] if "fixed" in led[1] else sum(w*stands(r,led[1]["sits"]) for w,r in rows)
            keep = dict(body=below,head=sum(w for w,r in rows if "gaze" in r and "_led" not in r))
            for i,(k,_) in enumerate(SIDE): keep["hand"+k] = 1 if aim and k[1:] in aim else max(has("hand"+k,"reach"+k,"hold"+k),below*(1-led[1]["soon"][i]*(not led[1]["sits"])))
            origin = sum(w*np.asarray(r.get("to",(0,0,0)),float) for w,r in rows)
            world = rotate(z=sum(w*r.get("heading",0) for w,r in rows))
        # A phrase that has the whole body leaves nothing of the pose below.
        if led and led[0]>.9999 and len(self.legs)==2 and "_bind" not in rows[0][1] and not any(keep.values()): M,T = np.tile(world,(len(self.joints),1,1)),np.tile(origin,(len(self.joints),1))
        else: M,T = skeleton(self,u,walk,turn or {},grip,aim or {},rows,ground,do)
        if led:
            for k,_ in SIDE: keep["hand"+k] = max(keep["hand"+k],has("hand"+k))      # what is held may only be known once the body stands
            if led[0]: M,T = lead(self,M,T,*led,origin,world,turn or {},keep,ground)
        path = rows[0][1].get("_path")
        if led and path and (not path.support or leads(led[0],below)): path.support = (path.support or {})|{k:led[1]["down"][i] for i,(k,_) in enumerate(SIDE)}
        told = [(w,{k:v for k,v in r.items() if k.startswith(("reach","hand","hold")) or k in ("lap","touch","grasp","seat","seat_half")}) for w,r in rows]
        if "_seat" in rows[0][1]:
            weight,target = rows[0][1]["_seat"]
            told.append((weight,dict(seat=target)))
        if hasattr(self,"neck"): self.neck.carry(M,T)
        return M,T,told,bool(do),bool(ground),4*np.pi*u if walk else None

    def flesh(self,M,T,rows,do=True,ground=True,swing=None):
        """The body round bones that stand already."""
        p = skin(self,M,T)
        if hasattr(self,"neck"): self.neck.skin(p,M,T)
        if do:
            clear(self,p,rows)
            for weight,row in rows:
                if "seat" not in row: continue
                h = row["seat"][2]
                contact = self.sitting
                if "seat_half" in row:
                    # A broad cushion also supports the backs of the thighs up to its front edge.
                    above = np.all(abs(p[:,:2]-row["seat"][:2])<=row["seat_half"],axis=1)
                    thighs = [list(self.joints).index("thigh"+side) for side,_ in SIDE]
                    contact = contact | (above & (self.weights[:,thighs].sum(1)>.5))
                p[contact,2] += np.maximum(0,h-p[contact,2])*weight
        if swing is not None: p[:,2] += self.soft*np.sin(swing-.9)
        j = dict(zip(self.joints,(M@np.array(list(self.joints.values()))[:,:,None])[:,:,0]+T))
        floor = p[self.feet,2].min() if not do and not ground and self.feet.any() else 0
        p[:,2] -= floor
        for pos in j.values(): pos[2] -= floor
        n = pose_normals(p,self.triangles)
        if self.neighbours is not None:
            # Accentuate the small changes in slope across a nail, knuckle or tendon.
            n = norm(n+self.fine*(n-self.neighbours@n))
        return Body(bands=self.bands,hems=self.hems,points=p,triangles=self.triangles,normals=n,joints=j,uv=self.uv,
                    weights=self.weights,ring=self.ring,cloth=self.cloth,who=self.who,frames=M,pixels=self.pixels)

    def mesh(self,color,skin):
        from .sculpt import Figure, Sculpt
        figure = Sculpt()
        for _,m in self.parts(color,skin): figure.parts.append((m.positions,m.normals,m.surface,m.corners))
        mesh = Figure(*figure.shared())
        mesh.joints = self.joints
        return mesh

    def parts(self,color,skin):
        from .sculpt import Figure, pigment, SKIN, FABRIC
        p,t = self.points,self.triangles
        hems = self.hems.copy()
        for mask,base,end,h,col in self.bands if hasattr(self,"frames") else ():
            a = self.joints[base]
            hems[mask,col] = (p[mask]-a)@norm(self.joints[end]-a)-h
        attr = np.column_stack((self.uv,self.normals,hems))
        if self.pixels>1400: p,attr,t = subdivide(p,attr,t)
        p,attr,t,fabric = cut(p,attr,t,attr[:,5])
        bare,t = t[~fabric],t[fabric]
        if self.who["age"]<18: p,attr,t,pants = cut(p,attr,t,attr[:,6])
        else: pants = np.zeros(len(t),bool)
        for faces,dye,label,kind in ((t[~pants],color,"",FABRIC),(t[pants],"#233246",".pants",FABRIC),(bare,skin,".skin",SKIN)):
            if not len(faces): continue
            ids,f = np.unique(faces,return_inverse=True)
            surface = np.empty((len(ids),6),"f4")
            surface[:,:3],surface[:,3:5],surface[:,5] = pigment(dye),attr[ids,:2]*2200,kind
            yield label,Figure(p[ids],norm(attr[ids,2:5]),surface,f.ravel().astype("u4"))

    def draw(self,s,color="#355064",pos=(0,0,0),*,name="body",skin="#b0866c",heading=0):
        """Draw a smooth suit in a Python shot. Pass head=True to body for the fitting head."""
        for label,mesh in self.parts(color,skin):
            s.add(mesh,pos=pos,rot=(0,0,heading),name=name+label)


def body(who=None,*,pixels=1080,head=False):
    """Start with athlete, stocky, toddler or a row. Give seed, age in years, weight in kg, height, waist, shoulder, inseam and shoe in cm.
    Sex runs from 0 to 1, as do muscle and proportions. Ancestry takes three shares. Set arms as a ratio, hump in cm, shift by bone in XYZ cm or missing to a list of bones.
    Add extra legs by their foot offsets in XY metres, as in legs=[[0,.21]].
    Pixels is the tallest projection in this shot. Points, normals, triangles, uv, weights, joints and ring share the same rest frame."""
    k = kit()
    q,h = sample({} if who is None else who)
    p = shape(k,q,h)
    j = fit(k,p,q)
    t = np.vstack((k.t,seam(p,k.ring,k.collar))) if head else k.t[~k.head[k.t[:,0]]]
    for bone in q.get("missing",[]):
        if bone not in k.bones: raise ValueError("Try a bone from describe body such as calf_l")
        skip = np.array([n==bone for n in k.bones])
        for i,parent in enumerate(k.parent): skip[i] |= parent>=0 and skip[parent]
        keep = k.weights[:,skip].sum(1)<.6
        cut = t[keep[t].sum(1)==2]
        rim = np.vstack([cut[:,[d,(d+1)%3]][~keep[cut[:,d-1]]] for d in range(3)])
        t = t[keep[t].all(1)]
        if len(rim):
            start = rim[0,0]
            fan = np.column_stack((rim,np.full(len(rim),start)))
            t = np.vstack((t,fan[(rim!=start).all(1)]))
    # Each coarser point survives the previous collapse. Slide into place before dropping the triangles.
    weights = k.weights
    for limit,target in ((700,k.mid),(240,k.far)):
        if pixels>=limit: break
        if pixels>limit*.6:
            mix = (limit-pixels)/(.4*limit)
            p[:len(target)] += (p[target]-p[:len(target)])*mix
            weights = (1-mix)*k.weights+mix*k.weights[target]
            break
        t = target[t]
        t = t[(t!=np.roll(t,1,1)).all(1)]
    ids,t = np.unique(t,return_inverse=True)
    t = t.reshape(-1,3)
    v = p[ids]
    w = weights[ids]
    # Which point each one ends on when the mesh is drawn as from some metres off, and from further. A hand stays a hand.
    own = np.arange(len(v))
    coarser = [np.where(ids[at:=np.searchsorted(ids,to[ids]).clip(max=len(ids)-1)]==to[ids],at,own) for to in (k.mid,k.far)]
    parent = kit().parent.tolist()
    legs = {suffix:(s,i*.5,np.zeros(3)) for i,(suffix,s) in enumerate(SIDE)}
    soles = {b:p[(k.v[:,2]<-.69)&(k.v[:,0]*s>0)] for b,s in SIDE}
    ring = np.searchsorted(ids,k.ring)
    # An extra hip carries the same measured chain. Bury its top ring inside the pelvis.
    for i,offset in enumerate(q.get("legs",[])):
        suffix = "_"+str(i+2)
        home = np.array([*offset,0.])
        leg = [k.bones.index(a+"_l") for a in ("thigh","calf","foot","ball")]
        take = np.flatnonzero(w[:,leg].sum(1)>.48)
        if not len(take): raise ValueError("Keep thigh_l as the pattern for extra legs")
        use = np.full(len(v),-1)
        use[take] = np.arange(len(take))+len(v)
        faces = use[t]
        t = np.vstack((t,faces[faces.min(1)>=0]))
        move = .38*home-[j["thigh_l"][0],0,0]
        root = np.clip((k.v[ids[take],2]+.11)/.14,0,1)[:,None]
        v = np.vstack((v,v[take]+move-.38*root*home))
        ids = np.r_[ids,ids[take]]
        row = w[take].copy()
        row[:,leg] = 0
        w = np.vstack((np.pad(w,((0,0),(0,4))),np.c_[row,w[take][:,leg]]))
        for h,index in enumerate(leg):
            parent.append(len(parent)-1 if h else 1)
            bone = k.bones[index]
            j[bone[:-2]+suffix] = j[bone]+move
        legs[suffix] = 0,(i+1)/(len(q["legs"])+1)*.5,home
        soles[suffix] = soles["_l"]+move
    soft = np.exp(-((k.v[ids,2]-.09)/.14)**2)*np.clip((q["bmi"]-19)/20,0,1)*.009
    near = (~k.cloth[ids]&~k.head[ids])[:,None]*np.clip((pixels-650)/1800,0,.45)
    edge = t.ravel()
    neighbours = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel()))) if near.any() else None
    x,y,z = k.v[ids].T
    # Only points near the cuts need a signed distance. Keep the plane square to the posed bone.
    hems = np.c_[np.where(k.cloth[ids],.02,-.02),np.where((z<.16)&(abs(x)<.32),.02,-.02)]
    h = q["height"]*.01
    bands = [(np.flatnonzero((z>.54)&(abs(x)<.125)),"neck_01","spine_03",-.018*h,0)]
    if q["age"]<18: bands.append((np.flatnonzero((abs(z-.16)<.1)&(abs(x)<.26)),"spine_02","pelvis",.016*h,1))
    for suffix in legs:
        band = w[:,list(j).index("foot"+suffix)]+w[:,list(j).index("calf"+suffix)]
        bands.append((np.flatnonzero((z<-.57)&(band>.15)),"foot"+suffix,"calf"+suffix,.034*h,0))
    fold = np.flatnonzero((w[:,[3,4,5,6,13,14,17,18,19,20]].sum(1)>.02)&(w.max(1)<.999))
    around = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel())),shape=(len(v),len(v)))[fold]
    relax = np.minimum(.48,2*(1-w[fold].max(1)))[:,None]*min(1,pixels/650)
    arms,thickness = {},{}
    for suffix,s in SIDE:
        wrist = j["hand"+suffix]
        palm = j["middle_01"+suffix]-wrist
        across = j["index_01"+suffix]-j["pinky_01"+suffix]
        inside = -s*norm(np.cross(across,palm))
        thickness[s] = ((v[w[:,k.bones.index("hand"+suffix)]>.5]-wrist)@inside).max(initial=0)
        arm = w[:,17+(s<0):len(k.bones):2].sum(1)
        fore = arm-w[:,k.bones.index("upperarm"+suffix)]
        hand = fore-w[:,k.bones.index("lowerarm"+suffix)]
        bands.append((np.flatnonzero((abs(x)>.34)&(x*s>0)),"hand"+suffix,"lowerarm"+suffix,.012*h,0))
        arms[s] = arm>.15,np.flatnonzero(fore>.65),np.flatnonzero(hand>.3)
    return Body(coarser=coarser,bands=bands,parent=parent,legs=legs,arms=arms,sitting=(w[:,1]+w[:,3]+w[:,4]>.65)&(z>-.1),fold=fold,around=around,relax=relax,hems=hems,points=v,pixels=pixels,fine=near,neighbours=neighbours,triangles=t,normals=normals(v,t),joints=j,uv=k.uv[ids],weights=w,ring=ring,
                cloth=k.cloth[ids],who=q,skin=csr_matrix(w),feet=k.v[ids,2]<-.69,soles=soles,soft=soft,thickness=thickness)


def stride(people,keys=24):
    """Bake one walk for a row of bodies at the same detail. Call the result with a phase per person for points and normals."""
    def loop(b):
        frames = [b.pose(i/keys,walk=True) for i in range(keys)]
        return np.array([[f.points,f.normals] for f in frames],"f4")
    data = np.stack([loop(b) for b in people])
    def at(u):
        t = np.asarray(u)%1*keys
        i = np.arange(len(data))
        j = t.astype(int)%keys
        a,b = data[i,j],data[i,(j+1)%keys]
        p,n = (a+(b-a)*np.asarray(t%1,"f4").reshape(-1,1,1,1)).transpose(1,0,2,3)
        return p,norm(n)
    return at


def walkers(people):
    """Fresh flat-ground walks at crowd distance. Pass one phase per person. Matching two-legged meshes, in place."""
    from scipy.sparse import block_diag
    from .person import soft_min
    count = len(people)
    if len({len(b.points) for b in people})!=1 or any(len(b.legs)!=2 for b in people):
        raise ValueError("Give walkers matching pairs of legs and the same detail, or use pose for each")
    points,normal = (np.stack([getattr(b,k) for b in people]).astype("f4") for k in ("points","normals"))
    # Below a pixel the fingers ride with the hand. Blend transforms once for both points and normals.
    weights = []
    for b in people:
        w = b.weights[:,:23].copy()
        for i in (0,1): w[:,21+i] += b.weights[:,23+i::2].sum(1)
        weights.append(csr_matrix(w))
    bind = block_diag(weights,format="csr")
    j = np.array([list(b.joints.values())[:23] for b in people])
    scale,age,bmi = np.array([[b.who[k] for k in ("height","age","bmi")] for b in people],float).T
    scale *= .01
    old,child,wide = np.clip([(age-48)/40,(13-age)/11,(bmi-22)/18],0,1)
    stride = .72*scale*(1-.27*old-.13*child-.12*wide)
    def rot(x=0,y=0,z=0):
        return Rotation.from_euler("xyz",np.stack(np.broadcast_arrays(x,y,z),-1),degrees=True).as_matrix()
    def apply(M,v): return (M@v[...,None])[...,0]
    def down(d):
        z = norm(d)
        y = norm(np.cross(z,[1,0,0]))
        return np.stack([np.cross(y,z),y,z],-2)
    rest = {a:down(j[:,a+2]-j[:,a]) for a in (3,4,17,18,19,20)}
    for i in (0,1): rest[5+i] = down(j[:,8+i]-j[:,5+i])
    parent = kit().parent[:23]
    period = 1.05*np.sqrt(scale/1.75)*(1+.18*old+.1*wide)
    gait = WALK.at(stride/period/np.sqrt(scale/1.75))
    def at(phases):
        u = np.asarray(phases)
        if u.shape!=(count,): raise ValueError("Give walkers one phase for each person")
        t = 2*np.pi*u
        sway,swing = np.sin(t),np.cos(t-.28)
        M = np.broadcast_to(np.eye(3),(count,23,3,3)).copy()
        M[:,1] = rot(0,-4*sway,-6*swing)
        M[:,2] = rot(1+8*old,2*sway,12*swing)
        M[:,15] = rot(-7*old,0,-5*swing)
        shift = np.zeros_like(j[:,0])
        shift[:,0] = (.024+.015*child)*scale*sway
        shift[:,1] = j[:,8,1]-j[:,3,1]
        legs,rounds = [],[]
        for i,(_,s) in enumerate(SIDE):
            v = (u+.5*i)%1
            pitch,lift,f,passed = tread(gait,v,scale,old)
            foot = rot(-pitch,0,4*s)
            ankle = j[:,8+i]
            pivot = np.stack((np.zeros(count),np.where(pitch>0,.021*scale,-.082*scale),-ankle[:,2]),1)
            goal = apply(rotate(z=4*s)-foot,pivot)
            goal[:,0] += s*(.04+.023*wide+.021*child)*scale
            goal[:,1] += stride*(passed-f)
            goal[:,2] += ankle[:,2]+lift
            delta = goal-j[:,1]-shift-apply(M[:,1],j[:,3+i]-j[:,1])
            a,c = (np.linalg.norm(j[:,x+i]-j[:,y+i],axis=1) for x,y in ((3,5),(5,8)))
            flat = np.linalg.norm(delta[:,:2],axis=1)
            rounds.append((v,delta[:,2],flat,a+c,ankle[:,2]-j[:,3+i,2]))
            legs.append([a,c,foot,goal])
            move = s*swing*(22-6*old)
            arm = rot(move,-s*(7+7*wide+8*child))@np.diag([1,-1,-1])@rest[17+i]
            fore = rot(move-19+7*s*sway,-s*(4+5*wide))@np.diag([1,-1,-1])@rest[19+i]
            M[:,17+i],M[:,19+i] = arm,arm.swapaxes(1,2)@fore
        ride,roll,rise = gait.ride(*np.array(rounds).transpose(1,0,2),stride,period,1-.25*old)
        room = []
        for leg,more,up in zip(legs,roll,rise):
            a,c,foot,goal = leg
            ball = np.stack((0*a,-.082*scale,-j[:,8+len(room),2]),1)
            leg[2] = foot@rot(np.minimum(15,np.degrees(more/np.maximum(-apply(foot,ball)[:,1],.03*scale))))
            leg[3] = goal+apply(foot-leg[2],ball)+up[:,None]*[0,0,1]
            d = leg[3]-j[:,1]-shift-apply(M[:,1],j[:,3+len(room)]-j[:,1])
            room.append(d[:,2]+np.sqrt(np.maximum(0,(a+c)**2-(d[:,:2]**2).sum(1))))
        shift[:,2] = soft_min(ride,soft_min(*room,.002)-.0005,.002)
        for i,(a,c,foot,goal) in enumerate(legs):
            d = goal-j[:,1]-shift-apply(M[:,1],j[:,3+i]-j[:,1])
            m = (1+(a*a-c*c)/(d*d).sum(1))*.5
            front = norm(np.cross(d,np.cross([0,-1,0],d)))
            upper = d*m[:,None]+front*np.sqrt(np.maximum(0,a*a-m*m*(d*d).sum(1)))[:,None]
            thigh,calf = down(upper).swapaxes(1,2)@rest[3+i],down(d-upper).swapaxes(1,2)@rest[5+i]
            M[:,3+i],M[:,5+i],M[:,8+i] = M[:,1].swapaxes(1,2)@thigh,thigh.swapaxes(1,2)@calf,calf.swapaxes(1,2)@foot
        T = j-apply(M,j)
        T[:,0] = shift
        for i,h in enumerate(parent[1:],1): T[:,i],M[:,i] = apply(M[:,h],T[:,i])+T[:,h],M[:,h]@M[:,i]
        mat = (bind@np.concatenate((M,T[...,None]),3).reshape(-1,12).astype("f4")).reshape(count,-1,3,4)
        return apply(mat[...,:3],points)+mat[...,3],norm(apply(mat[...,:3],normal))
    return at


# A stroke is a chain of joint centres and radii. A foot ends in a planted pad.
# A fifth measure is depth across the bone. Make bilateral rows explicit for describe.
def pair(name,path,**fields):
    return {name+k:dict(fields,path=[[s*x,*p] for x,*p in path]) for k,s in SIDE}


RIGS = dict(
    dog=dict(color="#95542f",kg=24,belly="#dfac72",coat=dict(like="fur",length=2.3),
        form=[dict(path=[[0,-.425,.715]],radius=.032,rise=-.009),dict(path=[[.07,-.41,.632],[.075,-.385,.655]],radius=.03,rise=.007),
              dict(path=[[.033,-.53,.583]],radius=.022,rise=.004),dict(path=[[0,-.45,.70],[0,-.53,.632]],radius=.014,rise=-.002)],segments=dict(
        trunk=[[0,.331,.431,.021],[0,.284,.446,.096,.118],[0,.19,.45,.114,.142],[0,.078,.465,.093,.113],
               [0,-.05,.432,.123,.152],[0,-.167,.424,.131,.18],[0,-.242,.432,.106,.151],[0,-.299,.465,.034,.08]],
        neck=dict(path=[[0,-.172,.428,.122,.16],[0,-.262,.512,.108,.134],[0,-.315,.589,.086,.101],[0,-.37,.645,.072]],coat=dict(length=3.4)),
        head=dict(level=1,path=[[0,-.285,.646,.036],[0,-.364,.655,.082,.088],[0,-.424,.637,.075,.077],
             [0,-.464,.616,.054,.051],[0,-.52,.6,.042,.037],[0,-.546,.601,.028,.026]]),
        muzzle=dict(color="#a9683c",join=True,square=.55,coat=dict(length=.7),path=[[0,-.41,.592,.056,.034],[0,-.49,.579,.042,.025],[0,-.551,.586,.028,.021]]),
        lip=dict(color="#4a2a22",mouth=True,path=[[0,-.452,.566,.052,.0014],[0,-.505,.563,.043,.0016],[0,-.553,.569,.028,.001]]),
        nose=dict(color="#231b1c",coat=False,wet=.55,nostril=1.1,square=.45,path=[[0,-.54,.601,.028,.022],[0,-.566,.605,.028,.023],[0,-.579,.606,.023,.017]]),
        tail=dict(swing=[12,0,33],lag=.23,coat=dict(length=5,tuft=.3),path=[[0,.258,.5,.037],[0,.38,.487,.036],[0,.51,.467,.029],[0,.603,.49,.021],[0,.685,.548,.004]]),
        **pair("eye",[[.04,-.421,.663,.019],[.066,-.46,.666,.017]],eye="#895326"),
        **pair("ear",[[.049,-.349,.692,.037,.02],[.081,-.356,.704,.034,.014],[.093,-.363,.66,.016,.042],[.095,-.381,.588,.005,.012]],color="#5b321f",cup=.25,open=[-.5,0,-1],coat=dict(length=1.3,lie=[0,.2,-1]),swing=[11,4,3],lag=.12),
        **pair("fore",[[.078,-.196,.465,.064,.109],[.093,-.136,.291,.044,.064],[.09,-.201,.087,.022,.026],[.09,-.217,.027,.022]],foot="toes",swell=[.13,.06,-.12],under=dict(elbow=dict(at=1,size=.8),cord=dict(at=2,size=.5))),
        **pair("hind",[[.074,.222,.458,.078,.114],[.094,.121,.276,.06,.074],[.094,.262,.122,.025,.031],[.091,.221,.027,.022]],foot="toes",swell=[.1,-.08,-.12],under=dict(stifle=dict(at=1,size=.6),hock=dict(at=2,size=.8),cord=dict(at=2,size=.5))))),
    horse=dict(color="#6b3420",kg=485,coat=dict(length=.6),
        marks=[dict(color="#1c1210",on=["fore","hind"],below=.56,soft=.7),dict(color="#2a1a14",near=[0,-1.67,1.4,.17],soft=.8)],
        form=[# the hollow over the eye, the brow, the round plate of the jaw and the ridge under it
              dict(path=[[.1,-1.355,1.905],[.108,-1.40,1.885]],radius=.048,rise=-.018),dict(path=[[.135,-1.39,1.76],[.115,-1.49,1.665]],radius=.038,rise=.008),
              dict(path=[[.115,-1.27,1.70]],radius=.15,rise=.022,flat=.4),dict(path=[[.11,-1.22,1.56],[.1,-1.34,1.56],[.075,-1.47,1.52]],radius=.075,rise=-.008),
              # the long straight bone of the nose and the flat beside it
              dict(path=[[0,-1.38,1.89],[0,-1.60,1.55]],radius=.05,rise=.008),dict(path=[[.08,-1.47,1.68],[.065,-1.57,1.55]],radius=.05,rise=-.01),
              # a long nostril that flares, lips without a rim, and a knob on the chin
              dict(path=[[.062,-1.668,1.445],[.082,-1.652,1.487],[.066,-1.612,1.515]],radius=.02,rise=-.016,color="#140b09"),
              dict(path=[[.04,-1.685,1.47],[.092,-1.648,1.51],[.082,-1.60,1.528]],radius=.03,rise=.008),
              dict(path=[[0,-1.625,1.365]],radius=.055,rise=.016),
              # windpipe and jugular furrow, and the shoulder blade's front edge
              dict(path=[[.09,-1.13,1.66],[.13,-.98,1.51],[.16,-.86,1.36]],radius=.055,rise=-.009),
              dict(on="trunk",path=[[6.2,.95,.6],[5.9,1,-.1],[6.0,.9,-.55]],radius=.55,rise=-.03),
              dict(on="trunk",path=[[5.3,1,.3],[5.5,1,-.25]],radius=.9,rise=.05),
              dict(on="trunk",path=[[1.3,.9,.55],[1.8,1,-.1]],radius=.9,rise=.05),
              dict(on="trunk",path=[[2.4,1,.45],[2.8,1,-.4]],radius=.6,rise=-.03)],segments=dict(
        trunk=dict(path=[[0,.96,1.27,.08],[0,.842,1.28,.27,.30],[0,.608,1.275,.325,.345],[0,.31,1.23,.285,.315],
               [0,.002,1.165,.315,.375],[0,-.38,1.175,.315,.43],[0,-.63,1.19,.27,.40],[0,-.82,1.18,.155,.258]],under=dict(chest=6.3)),
        neck=[[0,-.476,1.23,.215,.36],[0,-.735,1.405,.135,.33],[0,-.977,1.66,.098,.235],[0,-1.227,1.845,.08,.145]],
        mane=dict(path=[[.015,-.48,1.62,.02],[.015,-.726,1.755,.03],[.015,-1.07,1.955,.028],[.01,-1.19,1.975,.012]],color="#140e0d",join=False,
                  coat=dict(length=23,width=.28,count=14000,spread=.05,tuft=.45,curl=.05,lie=[1,.4,-1.3])),
        forelock=dict(path=[[0,-1.205,1.995,.016],[0,-1.268,1.99,.012]],color="#140e0d",join=False,
                      coat=dict(length=17,width=.3,count=2600,spread=0,tuft=.15,lie=[.02,-1,-.55])),
        head=dict(level=1,square=.55,under=dict(vein=dict(at=2,size=.6)),path=[[0,-1.102,1.877,.072],[0,-1.263,1.81,.122,.19],[0,-1.39,1.71,.108,.162],[0,-1.518,1.545,.074,.103],[0,-1.615,1.44,.075,.098],[0,-1.672,1.385,.055,.055]]),
        tail=dict(path=[[0,.95,1.42,.045],[0,1.09,1.36,.038],[0,1.18,1.17,.028],[0,1.22,.96,.012]],color="#1a1210",join=False,
                  coat=dict(length=64,width=.3,count=12000,spread=.03,tuft=.7,curl=.07,lie=[0,.42,-1]),swing=[8,11,4],lag=.31),
        **pair("ear",[[.07,-1.21,1.945,.042,.028],[.1,-1.213,2.03,.052,.022],[.092,-1.243,2.105,.004,.008]],cup=.85,open=[.3,-1,0],inner="#3b2117",swing=[5,0,7],lag=.2),
        **pair("lip",[[.026,-1.70,1.388,.0025],[.066,-1.668,1.382,.006],[.084,-1.625,1.386,.0045],[.088,-1.59,1.392,.002]],color="#2e1c16",mouth=True),
        muzzle=dict(color="#452418",join=True,square=.75,path=[[0,-1.575,1.475,.082,.1],[0,-1.668,1.385,.066,.062]]),
        **pair("eye",[[.095,-1.362,1.825,.036],[.128,-1.378,1.826,.031]],eye="#1c0e06"),
        **pair("fore",[[.135,-.618,1.25,.11,.21],[.172,-.565,.87,.085,.125],[.17,-.60,.46,.04,.054],[.168,-.59,.215,.034,.042],[.166,-.668,.095,.046]],
                      foot="hoof",swell=[.1,.04,-.16,0],under=dict(muscle=1,elbow=1,knee=2,cord=2,fetlock=3,vein=1)),
        **pair("hind",[[.155,.645,1.27,.15,.28],[.185,.47,.87,.105,.16],[.188,.755,.50,.043,.06],[.18,.725,.225,.037,.047],[.176,.642,.095,.047]],
                      foot="hoof",swell=[.16,.06,-.14,0],under=dict(muscle=dict(at=1,turn=130,size=1.1),stifle=1,hock=2,cord=2,fetlock=3)))),
    cat=dict(color="#8d7458",kg=4.3,belly="#d8c9ae",coat=dict(like="fur",length=1.6),
        marks=[dict(color="#35261a",stripes=4.6,share=.36,soft=.4,on=["trunk","neck","tail"]),dict(color="#35261a",stripes=3.2,along=[0,0,1],share=.3,on=["fore","hind"]),
               dict(color="#35261a",stripes=1.9,along=[1,0,0],share=.3,near=[0,-.235,.365,.05]),dict(color="#eadfcb",near=[0,-.29,.29,.035],soft=.6),
               dict(color="#2a1d13",near=[0,.36,.4,.07],soft=.6)],segments=dict(
        trunk=[[0,.19,.255,.02],[0,.15,.255,.066,.074],[0,.06,.25,.062,.07],[0,-.04,.245,.064,.078],[0,-.11,.245,.058,.074],[0,-.155,.24,.02,.03]],
        neck=[[0,-.1,.26,.054,.062],[0,-.15,.295,.046,.05],[0,-.185,.33,.038]],
        head=dict(level=1,path=[[0,-.165,.345,.02],[0,-.205,.352,.06,.053],[0,-.248,.34,.054,.047],[0,-.27,.327,.031,.028]]),
        muzzle=dict(join=True,square=.3,coat=dict(length=.5),path=[[0,-.255,.317,.033,.024],[0,-.28,.312,.025,.019]]),
        mouth=dict(color="#6a463a",mouth=True,path=[[0,-.268,.301,.014,.0007],[0,-.286,.3,.01,.0007],[0,-.296,.303,.001,.0007]]),
        nose=dict(color="#8c4f4a",coat=False,wet=.6,nostril=.8,square=.6,path=[[0,-.286,.32,.0075,.0042],[0,-.295,.32,.0084,.0045],[0,-.3,.317,.0036,.002]]),
        tail=dict(swing=[10,0,24],lag=.3,coat=dict(length=2.6,tuft=.3),path=[[0,.17,.27,.022],[0,.27,.265,.022],[0,.35,.3,.02],[0,.385,.37,.018],[0,.36,.44,.012]]),
        **pair("eye",[[.02,-.235,.352,.011],[.03,-.268,.351,.0112]],eye="#b6a23c"),
        **pair("ear",[[.031,-.21,.386,.026,.014],[.042,-.212,.42,.02,.008],[.05,-.214,.448,.002]],cup=.6,open=[.25,-1,0],coat=dict(length=.6),swing=[4,0,6],lag=.2),
        **pair("whisker",[[.016,-.288,.309,.00025],[.052,-.291,.305,.0002],[.092,-.273,.29,.00006]],color="#f1ead9",coat=False,join=False,wet=.2),
        **pair("whiskers",[[.015,-.289,.304,.00025],[.048,-.29,.292,.0002],[.08,-.27,.266,.00006]],color="#f1ead9",coat=False,join=False,wet=.2),
        **pair("bristle",[[.014,-.29,.313,.00025],[.047,-.3,.318,.0002],[.085,-.289,.313,.00006]],color="#f1ead9",coat=False,join=False,wet=.2),
        **pair("fore",[[.043,-.105,.24,.033,.045],[.047,-.075,.15,.022,.029],[.043,-.112,.045,.015],[.043,-.122,.016,.015]],foot="toes",swell=[.12,.05,0],under=dict(elbow=dict(at=1,size=.8))),
        **pair("hind",[[.042,.13,.25,.04,.058],[.055,.075,.15,.03,.038],[.052,.165,.072,.015],[.05,.14,.016,.014]],foot="toes",swell=[.1,-.05,-.1],under=dict(hock=dict(at=2,size=.6))))),
    heron=dict(color="#87929c",kg=2.4,coat=dict(like="feathers",length=2.6,vane=.8,width=.24),
        marks=[dict(color="#2c3442",near=[0,.4,.48,.13],soft=.7),dict(color="#2a2f3a",near=[.085,-.13,.66,.055],soft=.5)],segments=dict(
        trunk=[[0,.36,.487,.018],[0,.1,.566,.104,.116],[0,-.126,.609,.121,.143],[0,-.25,.657,.069]],
        neck=dict(color="#e1ded2",join=True,coat=dict(length=1.6,vane=.35),path=[[0,-.188,.611,.093],[0,-.311,.702,.063],[0,-.295,.807,.037],[0,-.214,.941,.034],[0,-.235,1.038,.033],[0,-.314,1.066,.038]]),
        ruff=dict(color="#e8e6de",path=[[0,-.318,.71,.02],[0,-.32,.665,.012]],join=False,coat=dict(length=11,vane=.55,count=110,lie=[0,-.05,-1],spread=.18,fringe=0)),
        head=dict(level=1,color="#dfded7",coat=dict(length=1,vane=.2),path=[[0,-.219,1.052,.033],[0,-.306,1.067,.05,.055],[0,-.39,1.063,.03],[0,-.432,1.059,.0175,.019]]),
        beak=dict(color="#d68829",coat=False,wet=.3,horn=True,path=[[0,-.368,1.061,.023,.026],[0,-.435,1.06,.018,.019],[0,-.622,1.053,.001]]),
        **pair("gape",[[.022,-.372,1.056,.0022],[.0185,-.44,1.055,.0018],[.002,-.615,1.053,.0009]],color="#4a2f1a",mouth=True),
        **pair("eye",[[.033,-.35,1.081,.013],[.046,-.353,1.081,.009]],eye="#f7c83d"),
        **pair("crest",[[.033,-.362,1.099,.006],[.029,-.28,1.108,.009],[.008,-.11,1.072,.0014]],color="#242936",coat=dict(length=.8,vane=.3)),
        **pair("wing",[[.055,-.178,.653,.058],[.092,.013,.612,.051,.113],[.081,.246,.543,.031,.076],[.041,.406,.502,.004]],color="#6a7684",coat=dict(like="feathers",vane=2,width=.31),swing=[0,0,4],flap=1),
        **pair("leg",[[.049,.013,.576,.031],[.054,-.053,.4,.014],[.046,.102,.269,.012],[.05,-.039,.012,.011]],foot="claw",color="#65513c",coat=False))),
    lizard=dict(color="#6c8b3a",kg=.34,belly="#c6c16c",coat=dict(like="scales",length=.8,vane=.65),segments=dict(
        trunk=[[0,.184,.071,.03],[0,.119,.068,.069,.052],[0,-.026,.064,.082,.057],[0,-.146,.069,.063,.052],[0,-.21,.09,.051]],
        head=dict(level=.65,path=[[0,-.164,.093,.046],[0,-.24,.122,.071,.057],[0,-.296,.123,.053,.042],[0,-.366,.119,.023,.017]]),
        tail=dict(path=[[0,.108,.071,.05],[0,.215,.058,.041],[.04,.367,.035,.029],[.13,.56,.019,.016],[.09,.81,.008,.004]],swing=[0,0,18],lag=.38),
        **pair("eye",[[.05,-.279,.14,.022],[.065,-.284,.145,.015]],eye="#d99819"),
        **pair("fore",[[.049,-.129,.07,.02],[.121,-.064,.051,.015],[.155,-.158,.013,.012]],foot="claw",under=dict(elbow=1)),
        **pair("hind",[[.056,.114,.069,.029],[.142,.046,.058,.022],[.152,.163,.026,.014],[.177,.132,.012,.011]],foot="claw",under=dict(knee=dict(at=1,size=.7))))),
    beetle=dict(color="#213931",kg=.036,made=dict(like="copper",across=.06,metal=.61,color="#35735d",contrast=.4),segments=dict(
        trunk=[[0,.181,.067,.01],[0,.148,.073,.065,.06],[0,.053,.083,.096,.077],[0,-.05,.091,.079,.06]],
        chest=[[0,-.026,.083,.07,.061],[0,-.073,.086,.077,.064],[0,-.127,.079,.057,.049]],
        head=[[0,-.093,.065,.05],[0,-.155,.076,.059,.041],[0,-.194,.076,.037,.025]],
        **pair("jaw",[[.031,-.156,.066,.019],[.046,-.211,.078,.014],[.013,-.25,.084,.002]],color="#181719"),
        **pair("eye",[[.044,-.158,.085,.016],[.063,-.166,.089,.014]],eye="#241713",lid=False),
        seam=dict(color="#0a0d0c",join=False,path=[[0,.172,.1,.002],[0,.12,.15,.0035],[0,.053,.158,.0035],[0,-.05,.147,.002]]),
        **pair("feel",[[.044,-.184,.087,.007],[.086,-.205,.15,.004],[.111,-.277,.18,.007]],swing=[20,0,9]),
        **pair("fore",[[.048,-.089,.067,.014],[.104,-.156,.092,.009],[.148,-.19,.008,.006]],foot="claw"),
        **pair("middle",[[.054,.003,.068,.015],[.143,-.009,.106,.01],[.196,.004,.008,.006]],foot="claw"),
        **pair("hind",[[.052,.075,.063,.014],[.112,.128,.105,.011],[.157,.199,.008,.006]],foot="claw"))),
    whale=dict(color="#2f4556",kg=7500,belly="#b4bcc2",coat=False,segments=dict(
        trunk=[[0,3.5,1.7,.127],[0,2.77,1.5,.202,.35],[0,1.67,1.39,.41,.562],[0,.35,1.46,.771,.792],[0,-.95,1.53,.868,.889],[0,-2.14,1.53,.757,.773],[0,-2.94,1.46,.5,.55],[0,-3.44,1.41,.154,.18]],
        chin=dict(color="#a3adb6",join=True,path=[[0,-.8,1.21,.633,.516],[0,-2.18,1.201,.662,.5],[0,-3.125,1.214,.45,.241],[0,-3.49,1.34,.158,.063]]),
        fin=[[0,.53,2.031,.114,.367],[0,.772,2.254,.09,.24],[0,1.113,2.559,.012]],
        **pair("lip",[[.15,-3.47,1.37,.028],[.51,-2.96,1.34,.032],[.77,-2.15,1.39,.028],[.82,-1.9,1.45,.006]],color="#151c24",join=False),
        **pair("eye",[[.714,-2.028,1.48,.088],[.79,-2.044,1.49,.048]],eye="#583929"),
        **pair("wing",[[.59,-1.41,1.28,.25,.368],[1.15,-.94,.892,.156,.287],[1.775,.154,.538,.024,.078]],swing=[9,9,0],lag=.12),
        **pair("fluke",[[.001,3.213,1.65,.09,.5],[.618,3.38,1.67,.07,.44],[1.481,3.997,1.81,.015,.04]],swing=[18,0,0],lag=.26))))


# What shows from under a skin, drawn on whatever bone carries it: path [along, out, front] counts joints from the one
# it is named at, then points away from the midline and forward on a limb, up on a body. radius and rise are in widths
# of the bone there, turn goes round the bone, both draws the inner side too, flat makes a plate and hair a tuft.
UNDER = dict(
    elbow=[dict(path=[[0,0,-1],[-.14,0,-1]],radius=1,rise=.32)],
    stifle=[dict(path=[[0,0,1]],radius=.9,rise=.22)],
    knee=[dict(path=[[-.07,0,1],[.07,0,1]],radius=1.6,rise=.34,flat=.65),dict(path=[[0,1,.25]],radius=1.3,rise=.2,flat=.5,both=True),
          dict(path=[[.03,.4,-1]],radius=.8,rise=.4),dict(path=[[-.19,0,1]],radius=.8,rise=-.1),dict(path=[[.19,0,1]],radius=.8,rise=-.1)],
    hock=[dict(path=[[0,0,-1],[-.09,0,-1]],radius=1,rise=.7),dict(path=[[-.6,0,-1],[-.12,0,-1]],radius=.6,rise=.28),
          dict(path=[[-.55,.95,-.5],[-.1,.95,-.45]],radius=.6,rise=-.2,both=True)],
    cord=[dict(path=[[.1,0,-1],[.92,0,-1]],radius=.6,rise=.4),dict(path=[[.14,1,-.4],[.86,1,-.4]],radius=.55,rise=-.22,both=True)],
    fetlock=[dict(path=[[0,0,-.5]],radius=1.7,rise=.26,flat=.3),dict(path=[[.08,0,-1]],radius=1,hair=7)],
    muscle=[dict(path=[[.12,.65,.45],[.42,.6,.35]],radius=1.15,rise=.22),dict(path=[[.18,1,-.2],[.8,.85,-.05]],radius=.42,rise=-.08)],
    chest=[dict(path=[[0,.45,-.55],[.45,.4,-.85]],radius=.8,rise=.08,both=True),dict(path=[[-.6,0,-.7],[0,0,-.8],[.7,0,-.9]],radius=.32,rise=-.07)],
    vein=[dict(path=[[.05,1,.32],[.2,1,.18],[.38,1,.16],[.55,1,.1]],radius=.15,rise=.035),dict(path=[[.2,1,.18],[.36,.85,.5]],radius=.11,rise=.028)])
HOOF = dict(slope=50,heel=72)
PADS = dict(sole=dict(toes=1,length=2,width=1.12),toes=dict(toes=4,length=1.55,width=1.2,nail=.25,pad=.74),
            hoof=dict(toes=1,width=1.5,wall=dict(HOOF),color="#2e2521"),claw=dict(toes=3,length=5,width=3.4,thick=.5,nail=1.6))
PACES = dict(walk=dict(duty=.63,stride=1.14,offset=.23,bounce=.026),
             trot=dict(duty=.48,stride=1.62,offset=.5,bounce=.057),
             gallop=dict(duty=.32,stride=2.26,offset=.55,pair=.16,bounce=.091),
             hop=dict(duty=.31,stride=.98,offset=.1,pair=0,bounce=.27),
             crawl=dict(duty=.76,stride=.86,offset=.5,bounce=.012,bend=.21),
             fly=dict(duty=0,stride=2.2,bounce=.13,wing=1),
             swim=dict(duty=0,stride=1.65,bounce=.046,bend=.12))


def pattern(row,names):
    row = dict(like=row) if isinstance(row,str) else row
    name = row.get("like")
    if name and name not in names: raise ValueError("Try "+", ".join(names)+" or give fields instead of like")
    defaults = names.get(name,{})
    return defaults|{k:defaults[k]|v if isinstance(v,dict) and isinstance(defaults.get(k),dict) else v for k,v in row.items()}


def jointed(text):
    """Give segments by name with [x,y,z,radius,depth] along each bone in metres. Depth defaults to radius.
    Give a leg foot="toes" or dict(toes=5,width=2), the head level=1, an ear swing=[10,0,0], lag=.15.
    coat is "fur", "feathers", "scales", False for bare skin or a row: length, width and vane in cm, color, tip,
    tuft, curl, spread, fringe (longer underneath), lie [x,y,z] and count. marks paint it: a color with on
    (segment names), near [x,y,z,radius], face [x,y,z], below a height, spots or stripes so many cm, share, soft.
    A head is cut by its parts: eye="#895326" has a socket and lids, nostril=1 bores a nose, mouth=True draws a
    lip line, cup=.5 makes a thin ear open toward `open`, square=.5 squares a muzzle, and form=[dict(path=[[x,y,z]],
    radius=.03,rise=.01)] raises or hollows the skin on both sides; flat=.6 makes it a plate and hair=4 a tuft.
    What shows under a skin is asked by name on the bone it belongs to, under=dict(knee=2,cord=2,fetlock=3),
    or drawn there: a form with on="fore" has path [[along,out,front]] in joints along the bone and its widths.
    horn=True grows a part in layers, and foot=dict(like="hoof",toes=2,wall=dict(slope=50)) stands it on two
    cones. Legs that touch at rest grow into one skin, so keep them apart. Try describe rig dog, under or gait."""
    spec = json.loads(text)
    base = pattern(spec,RIGS)
    rows = RIGS.get(spec.get("like"),{}).get("segments",{})
    parts = {}
    for k,value in (rows|base.get("segments",{})).items():
        row = dict(path=value) if isinstance(value,list) else value
        if k in rows:
            old = rows[k]
            row = (dict(path=old) if isinstance(old,list) else old)|row
        if "path" not in row: raise ValueError(f"Give {k} a path such as [[0,0,.4,.12],[0,-.3,.5,.08]]")
        raw = np.array([v+[v[-1]] if len(v)==4 else v for v in row["path"]],float)
        p,r = raw[:,:3],raw[:,3:]
        length = np.linalg.norm(np.diff(p,axis=0),axis=1)
        if length.min()<=0 or r.min()<=0: raise ValueError(f"Separate the joints of {k} and give positive radii such as .03")
        kg = row.get("kg",np.pi*1000*(length*(r[:-1]*r[1:]).mean(1)).sum())
        if kg<=0: raise ValueError(f"Give {k} positive kg or leave it out for weight by volume")
        parts[k] = dict(row,p=p,r=r,kg=kg,length=length)
    if not parts: raise ValueError("Give segments with paths, as in describe rig dog")
    centre = np.average([r["p"].mean(0) for r in parts.values()],axis=0,weights=[r["kg"] for r in parts.values()])
    feet = {k:r for k,r in parts.items() if r.get("foot")}
    for i,r in enumerate(sorted(feet.values(),key=lambda r:r["p"][0,1])):
        r["order"] = i
    h = max((r["length"].sum() for r in feet.values()),default=np.ptp(np.vstack([r["p"] for r in parts.values()]),axis=0).max()*.45)
    return base,parts,feet,centre,h


def swept(table,m,swell=()):
    """Joints and radii drawn out along a bone. A swell thickens the middle of a segment, a negative one leaves its joints knobbed."""
    from .sculpt import profile
    line = profile(table,m).T
    at = np.arange(len(line))/m
    k = np.minimum(at.astype(int),len(table)-2)
    if len(swell): line[:,3:] *= (1+np.asarray((*swell,*[0]*len(table)),float)[k]*np.sin(np.pi*(at-k)))[:,None]
    return line


def mantle(rows,step):
    # One skin over overlapping muscles. Sample small ellipsoids only inside their own boxes.
    from scipy.ndimage import gaussian_filter,map_coordinates
    from .cloth import surface_nets
    lines = []
    for row in rows:
        p,r = row["p"],row["r"]
        count = max(3,int(row["length"].max()/step))
        line = swept(np.c_[p,r],count,row.get("swell",()))
        tangent = norm(np.gradient(line[:,:3],axis=0))
        side = norm(np.cross(tangent,[1,.01,.01]))
        across = np.cross(side,tangent)
        axes = np.stack((across,side,tangent),2)
        radii = np.column_stack((line[:,3:],np.maximum(step*1.3,.7*line[:,3:].min(1))))
        lines.append((line[:,:3],axes,radii,2+4*row.get("square",0)))
    low = np.min([(p-r.max(1)[:,None]).min(0) for p,_,r,_ in lines],0)-3*step
    high = np.max([(p+r.max(1)[:,None]).max(0) for p,_,r,_ in lines],0)+3*step
    size = np.ceil((high-low)/step).astype(int)+1
    field = np.full(size,step*2,"f4")
    for points,axes,radii,power in lines:
        own = np.full(size,step*2,"f4")
        for c,R,r in zip(points,axes,radii):
            radius = np.linalg.norm(R*r,axis=1)+2*step
            a,b = np.floor((c-radius-low)/step).astype(int),np.ceil((c+radius-low)/step).astype(int)
            grid = np.ogrid[tuple(map(slice,a,b))]
            x,y,z = [g*step+d for g,d in zip(grid,low-c)]
            d = sum(np.abs((x*u+y*v+z*w)/h)**power for (u,v,w),h in zip(R.T,r))
            area = own[tuple(map(slice,a,b))]
            np.minimum(area,(d**(1/power)-1)*r.min(),out=area)
        # Where one limb meets another the skin fills the angle between them instead of creasing.
        fill = min(4*step,.5*float(np.median(radii[:,:2].min(1))))
        near = (field<1.9*step)&(own<1.9*step)
        meet = np.maximum(0,fill-np.abs(field[near]-own[near]))**2/(4*fill)
        np.minimum(field,own,out=field)
        field[near] -= meet
    field = gaussian_filter(field,.75)
    def sample(q): return map_coordinates(field,((q-low)/step).T,order=1,mode="nearest")
    p,quads = surface_nets(sample,low,high,step)
    t = quads[:,[0,1,2,0,2,3]].reshape(-1,3)
    return p,normals(p,t),t.ravel().astype("u4")


def apart(v,path,reach):
    """How far points are from a drawn line, or from a spot, on either side of the body. What is out of its reach is
    infinitely far, and costs next to nothing."""
    q = v*np.stack((np.where(v[:,0]<0,-1,1),np.ones(len(v)),np.ones(len(v))),1) if path[:,0].mean()>-1e-6 else v
    near = np.flatnonzero(((q>path.min(0)-reach)&(q<path.max(0)+reach)).all(1))
    whole,q = np.full(len(q),np.inf),q[near]
    out = np.linalg.norm(q-path[0],axis=1) if len(path)==1 else np.full(len(q),np.inf)
    for a,b in zip(path[:-1],path[1:]):
        t = np.clip((q-a)@(b-a)/max((b-a)@(b-a),1e-12),0,1)
        out = np.minimum(out,np.linalg.norm(q-a-t[:,None]*(b-a),axis=1))
    whole[near] = out
    return whole


def carved(v,no,attrs,w,tri,forms,spared):
    """Raise, hollow and colour the skin where the forms say, cutting it finer there first. Each form is a drawn line
    or one spot, how far it reaches, how much it rises, a colour, how flat its top is and how much longer the coat
    grows there. It holds on both sides of the body."""
    from scipy.sparse import vstack
    s,field,own,worn = attrs
    edge = float(np.median(np.linalg.norm(v[tri[:,0]]-v[tri[:,1]],axis=1)))
    for step in range(3):
        close = np.zeros(len(v),bool)
        # A third cut under colour alone, so the edge of a lip or a lid does not show the triangles. A form far
        # broader than the triangles is smooth on them already.
        for path,radius,_,dye,*_ in forms:
            reach = radius*(1.7 if step<2 else 1.1)
            if (step<2 and radius<7*edge/2**step) or dye is not None: close |= apart(v,path,reach)<reach
        cut_ = (worn&~np.isin(own,spared))[tri].all(1)&close[tri].any(1)
        if not cut_.any(): break
        chosen = tri[cut_]
        edges = np.sort(chosen[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        edges,back = np.unique(edges,axis=0,return_inverse=True)
        a,b = edges.T
        mid = (len(v)+back.reshape(-1,3))
        i,j,k = chosen.T
        x,y,z = mid.T
        tri = np.vstack((tri[~cut_],np.stack((i,x,z,x,j,y,z,y,k,x,y,z),1).reshape(-1,3)))
        v,no = np.vstack((v,(v[a]+v[b])/2)),np.vstack((no,norm(no[a]+no[b])))
        s,field = np.vstack((s,(s[a]+s[b])/2)),np.vstack((field,(field[a]+field[b])/2))
        own,worn = np.r_[own,own[a]],np.r_[worn,worn[a]&worn[b]]
        w = vstack((w,(w[a]+w[b])*.5),format="csr")
    ids = np.flatnonzero(worn&~np.isin(own,spared))
    # A drawn line is laid onto the skin, so a row only has to say roughly where it runs.
    skin_ = cKDTree(v[ids])
    for n,(path,radius,*rest) in enumerate(forms):
        line = np.vstack([a+(b-a)*np.linspace(0,1,9)[:,None] for a,b in zip(path[:-1],path[1:])] or [path])
        far,i = skin_.query(line)
        line = np.where(far[:,None]<radius*2.5,v[ids][i],line)
        for _ in range(6): line[1:-1] = .5*line[1:-1]+.25*(line[:-2]+line[2:])
        forms[n] = line,radius,*rest
    def height(q):
        out = np.zeros(len(q))
        for path,radius,rise,_,flat,_ in forms:
            if rise: out += rise*np.clip((1-(apart(q,path,radius)/radius)**2)/max(1-flat*flat,.05),0,1)**2
        return out
    q,n = v[ids],no[ids]
    lift = height(q)
    u = norm(np.cross(n,np.where(abs(n[:,2:])<.9,[0,0,1.],[0,1.,0])))
    other = np.cross(n,u)
    e = .0008
    slope = u*((height(q+u*e)-height(q-u*e))/(2*e))[:,None]+other*((height(q+other*e)-height(q-other*e))/(2*e))[:,None]
    for path,radius,_,dye,_,hair in forms:
        if hair!=1: field[ids,0] *= 1+(hair-1)*np.clip(1.6-1.6*apart(q,path,radius)/radius,0,1)
        if dye is None: continue
        far = apart(q,path,1.2*radius)/radius
        here = np.clip(1.6-1.6*far,0,1)
        s[ids,:3] += (dye-s[ids,:3])*here[:,None]
        field[ids,0] *= np.clip((far-.6)*2,0,1)              # nothing hangs across a line that was drawn
        field[ids,12] += (.25-field[ids,12])*here
    v,no = v.copy(),no.copy()
    v[ids] = q+n*lift[:,None]
    no[ids] = norm(n-slope)
    return v,no,(s,field,own,worn),w,tri


def hide(text,color,detail,px):
    """Cut once along the bones. A root and all its fibres share the same skin weights."""
    from .sculpt import Figure,Sculpt,pigment,indices,FABRIC,LEATHER,EYE
    from .model import outer
    from .hair import COATS,painted,pelt,smooth_
    from .head import kit
    from .matter import recipe
    base,parts,feet,centre,h = once(jointed,text)
    f,links = Sculpt(),[]
    first = 0
    joined,told = [],{}
    # One field over the skin says how its coat lies, how long and broad it is, and what colour: everything
    # that shows of the coat is read from it, strands, pieces and the shading of the skin under them.
    marks = base.get("marks",[])
    fields = []
    ends = {k:[swept(np.c_[r["p"],r["r"]],6)] for k,r in parts.items()}
    nose = min((q for r in parts.values() for q in r["p"]),key=lambda q:q[1])
    def depth(q,own):
        """How deep in the other parts a point lies, below zero inside."""
        return min((np.min(np.linalg.norm(x[:,:3]-q,axis=1)-x[:,3:].mean(1)) for k,(x,) in ends.items() if k!=own),default=0)
    def lies(v,no,q,a=None,along=None,k=None,row=None,wet=0):
        """One part's share of the field: length in m, lie, broad, curl, spread, tuft, tip, wet and the marks it is named by."""
        out = np.zeros((len(v),14+len(marks)),"f4")
        out[:,12] = wet
        if not q: return out
        L = q.get("length",2)/100
        if row is None: d = np.tile(along,(len(v),1))
        else:
            p = row["p"]
            # Legs, tails and ears flow from where they are rooted. The body flows back from the nose.
            rooted = k in feet or "swing" in row or "flap" in row
            turned = depth(p[0],k)>depth(p[-1],k) if rooted else np.linalg.norm(p[0]-nose)>np.linalg.norm(p[-1]-nose)
            way = norm(np.gradient(p,axis=0))*(-1 if turned else 1)
            d = np.stack([np.interp(a,np.arange(len(p)),way[:,i]) for i in range(3)],1)
            far = a/(len(p)-1) if not turned else 1-a/(len(p)-1)
        if "lie" in q: d = np.tile(norm(np.asarray(q["lie"],float)),(len(v),1))
        scale = np.ones(len(v))
        if "count" not in q:
            # Short on the face and down the legs, long underneath, at the throat and behind the thighs.
            scale *= .2+.8*smooth_(.02*h,.42*h,np.linalg.norm(v-nose,axis=1))
            if k in feet and row is not None: scale *= 1-.72*smooth_(.05,.75,far)*(1-.5*np.clip(no[:,1],0,1))
            scale = np.maximum(scale,.6*min(1,q.get("vane",0)/q.get("length",2)))   # a scale stays a scale on a snout
            thick = q.get("fringe",.5)
            scale *= 1+thick*np.maximum(np.clip(-no[:,2],0,1),.7*np.clip(no[:,1],0,1)*(k in feet))
        out[:,0] = L*scale
        out[:,1:4] = d
        out[:,4:8] = min(1,q.get("vane",0)/max(q.get("length",2),1e-6)),q.get("curl",0),q.get("spread",.35),q.get("tuft",.5)
        if "tip" in q: out[:,8],out[:,9:12] = 1,shade(q["tip"])
        out[:,14:] = [any(k==n or k.startswith(n+"_") for n in m.get("on",[])) for m in marks]
        return out
    def shade(x): return pigment(x) if isinstance(x,str) else np.asarray(x,float)
    # A head is its skull and what is cut into it: sockets and brows at the eyes, nostrils, the line of the mouth,
    # and whatever rises or hollows that the rows draw in form.
    skull = max((r["r"].max() for r in parts.values() if r.get("level")),default=h*.18)
    forms = []
    def shape(path,radius,rise,dye=None,flat=0,hair=1): forms.append((np.asarray(path,float).reshape(-1,3),radius,rise,dye,flat,hair))
    def stroke(x,on,at=0,size=1,turn=0):
        """Lay one form on the bones it names: on the left of a pair, since a form holds on both sides."""
        named = [parts[k] for k in parts if any(k==n or k.startswith(n+"_") for n in np.atleast_1d(on))]
        if not named: raise ValueError(f"A form is on {on}. Name segments such as "+", ".join(parts))
        for r in [r for r in named if r["p"][:,0].mean()>-1e-6] or named:
            for mirror in (1,-1) if x.get("both") else (1,):
                line,width = [],[]
                for along,out,front in x["path"]:
                    a = np.clip(at+along,0,len(r["p"])-1)
                    i = min(int(a),len(r["p"])-2)
                    p,thick = (q[i]+(q[i+1]-q[i])*(a-i) for q in (r["p"],r["r"]))
                    way = norm(np.gradient(r["p"],axis=0))
                    way = norm(way[i]+(way[i+1]-way[i])*(a-i))
                    # Forward on a limb, which stands, and up on a body, which lies.
                    ahead = np.array([0,-1.,0]) if abs(way[2])>abs(way[1]) else np.array([0,0,1.])
                    ahead = norm(ahead-way*(ahead@way))
                    aside_ = np.cross(way,ahead)
                    aside_ *= np.sign(aside_[0]) or 1
                    c,s_ = np.cos(np.radians(turn)),np.sin(np.radians(turn))
                    out,front = mirror*(out*c-front*s_),out*s_+front*c
                    line.append(p+aside_*out*thick[0]+ahead*front*thick[1])
                    width.append(thick[0])
                unit = np.mean(width)*size
                shape(line,x.get("radius",1)*unit,x.get("rise",0)*unit,shade(x["color"]) if "color" in x else None,x.get("flat",0),x.get("hair",1))
    for x in (*base.get("form",[]),*(x for r in parts.values() for x in r.get("form",[]))):
        if "on" in x: stroke(x,x["on"])
        else: shape(x["path"],x.get("radius",skull*.3),x.get("rise",0),shade(x["color"]) if "color" in x else None,x.get("flat",0),x.get("hair",1))
    for k,row in parts.items():
        if row["p"][:,0].mean()<-1e-6 and k[-2:]=="_r" and k[:-2]+"_l" in parts: continue
        for name,places in row.get("under",{}).items():
            for q in places if isinstance(places,list) else [places]:
                q = q if isinstance(q,dict) else dict(at=q)
                word = q.get("like",name)
                if word not in UNDER: raise ValueError(f"Nothing under a skin is called {word}. Try "+", ".join(UNDER)+", or draw it in form with on")
                for x in UNDER[word]: stroke(x,k,q.get("at",0),q.get("size",1),q.get("turn",0))
    for k,row in parts.items():
        p,r = row["p"],row["r"]
        if "nostril" in row:
            # A comma on each side of the front, its tail running out and back, and a groove down between them.
            wide = r[-1,0]
            tip = p[-1]+norm(p[-1]-p[0])*r[-1].min()*.5
            middle = abs(tip[0])<wide*.5
            if middle: tip = tip+[wide*.55,0,0]
            hole = wide*.42*row["nostril"]
            shape(tip,hole*.8,-hole*.7,pigment("#080605"))
            shape([tip,tip+[.75*hole,.35*hole,.1*hole],tip+[hole,1.1*hole,.75*hole]],hole*.5,-hole*.4,pigment("#080605"))
            if middle:
                front = tip-[tip[0],0,0]
                shape([front+[0,0,.9*hole],front-[0,0,1.6*wide]],hole*.45,-hole*.4,pigment("#0e0a09"))
        if "mouth" in row:
            # A wide flat row is a lip seen from above, so the line runs down both its sides.
            line = p+np.c_[r[:,0]*(r[:,0]>3*r[:,1]),0*r[:,0],0*r[:,0]]
            gape = skull*.065
            # The upper lip hangs over the lower: full above the line, tucked in below.
            shape(line+[0,0,gape],gape*1.6,gape*.75)
            shape(line,gape*.7,-gape*.3,shade(row.get("color","#2a1712")))
            shape(line-[0,0,gape],gape*1.2,-gape*.25)
    owners,skins = [],[]
    def put(k,field,skin=True):
        """Keep the field and whose it is beside the part just drawn."""
        fields.append(field)
        owners.append(np.full(len(field),list(parts).index(k)))
        skins.append(np.full(len(field),skin))
    def horn(root,end_,wet=.35):
        """Horn, beak, claw and hoof grow in layers from a dull root to a paler worn end: the part just drawn says
        how far along each point is, and the shader draws the growth."""
        v,no,attr,_ = f.parts[-1]
        way = np.asarray(end_,float)-root
        along = np.clip((v-root)@way/max(way@way,1e-12),0,1).astype("f4")
        attr[:,:3] = attr[:,:3]*(.66+.34*along)[:,None]+pigment("#c2ab88")*(.1*along**4)[:,None]
        field = lies(v,no,None,wet=wet)
        field[:,0],field[:,1:4],field[:,13] = .002+.006*along,norm(way),1
        return field
    for k,row in parts.items():
        p,r = row["p"],row["r"]
        n = len(p)
        ink = pigment(row.get("color",base.get("color",color)))
        made = row.get("made",base.get("made"))
        coat = row.get("coat",base.get("coat") if "eye" not in row and "made" not in row else None)
        q = pattern(coat,COATS) if coat else None
        if q and q.get("length",2)<=0: raise ValueError(f"Give {k} a coat length in cm such as 2, or coat false")
        if q and "color" in q: ink = shade(q["color"])
        if q: told[list(parts).index(k)] = q.get("count"),q.get("width",0)/100
        kind = -32-recipe(made) if made and not q else FABRIC
        skin = bool(q) or not made
        if "mouth" in row:
            first += n
            continue
        if "eye" in row:
            # The same corneal pole, triangles and iris coordinates as a portrait.
            b,_,tri,_ = kit()
            faces = tri[(tri.min(1)>=21451)&(tri.max(1)<23021)]
            ids,t = np.unique(faces,return_inverse=True)
            way = norm(p[-1]-p[0])
            axes = frame(way,[1,0,0])@rotate(-90)
            points = b[ids]-b[21451]
            normal = norm(points-[0,1.21,0])
            v = p[-1]+points@axes.T*r[-1,0]/1.35
            attr = np.column_stack((np.tile(pigment(row["eye"]),(len(ids),1)),points[:,[0,2]]/1.15,np.full(len(ids),EYE)))
            f.parts.append((v,normal@axes.T,attr.astype("f4"),t.ravel().astype("u4")))
            links.append(np.full(len(ids),first))
            put(k,lies(v,normal,None),False)
            # Lids lie over the ball above and below an almond opening, each edged with a dark rim.
            up = norm([0,0,1]-way*way[2])
            side = np.cross(up,way)
            # The point of a row is the front of the eye. Its ball lies behind it.
            ball,round_ = p[-1]-way*r[-1,0]*.9,r[-1,0]*.92
            az = np.linspace(-1.75,1.75,25)
            open_ = np.clip(1-(az/1.3)**2,0,1)
            for sign,most in ((1,.6),(-1,.46)) if row.get("lid",True) else ():
                edge = sign*most*open_**.7
                u = np.linspace(0,1,7)
                el = edge[:,None]+(sign*1.2-edge)[:,None]*u
                way_ = np.cos(el)[...,None]*(np.cos(az)[:,None,None]*way+np.sin(az)[:,None,None]*side)+np.sin(el)[...,None]*up
                thick = (1.07+.04*np.minimum(1,u*5)-.32*u*u)[None,:,None]            # and sink into the skin behind the rim
                grid = (ball+way_*thick*round_).reshape(-1,3)
                i = np.arange(len(grid)).reshape(25,7)
                a_,b_,c_,d_ = i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]
                quads = np.stack((a_,b_,c_,a_,c_,d_) if sign<0 else (a_,c_,b_,a_,d_,c_),-1).ravel()
                coat_ = pattern(base["coat"],COATS) if base.get("coat") else None
                dye = np.r_[pigment(base.get("color",color))*.72,0,0,FABRIC]
                f.parts.append((grid,way_.reshape(-1,3),np.tile(dye,(len(grid),1)).astype("f4"),quads.astype("u4")))
                links.append(np.full(len(grid),first))
                put(k,lies(grid,way_.reshape(-1,3),coat_ and dict(coat_,length=coat_.get("length",2)*.12),along=up*sign,k=k,wet=.3))
                f.tube(ball+way_[2:-2,0]*round_*1.08,np.tile(round_*.06*np.clip(open_[2:-2]+.4,0,1)[:,None],2),pigment("#1d130f"),LEATHER,6,guide=way)
                links.append(np.full(len(f.parts[-1][0]),first))
                put(k,lies(*f.parts[-1][:2],None,wet=.7))
            first += n
            continue
        if "cup" in row:
            # A thin shell, rounded across and open to one side, with its own skin inside.
            line = swept(np.c_[p,r],6)
            along = norm(np.gradient(line[:,:3],axis=0))
            face = np.asarray(row.get("open",[0,-1,0]),float)*[-1 if p[:,0].mean()<0 else 1,1,1]
            face = norm(face-along*(along@face)[:,None])
            across = norm(np.cross(along,face))
            x = np.linspace(-1,1,13)
            wide,deep = line[:,3:].max(1)[:,None],line[:,3:].min(1)[:,None]
            mid = line[:,None,:3]+across[:,None]*(wide*x)[...,None]+face[:,None]*(row["cup"]*wide*(x*x-.4))[...,None]
            lining = shade(row["inner"]) if "inner" in row else ink*.6+pigment("#b97a70")*.22
            grid_ = np.arange(mid[...,0].size).reshape(mid.shape[:2])
            a_,b_,c_,d_ = grid_[:-1,:-1],grid_[1:,:-1],grid_[1:,1:],grid_[:-1,1:]
            quads = np.stack((a_,b_,c_,a_,c_,d_),-1).ravel()
            for side_,dye,long_ in ((-1,ink,1),(1,lining,.3)):
                v = mid+side_*face[:,None]*(deep*.45*np.sqrt(1-x*x))[...,None]
                no = norm(np.cross(np.gradient(v,axis=0),np.gradient(v,axis=1))).reshape(-1,3)
                if (no*np.repeat(face,13,0)).sum()*side_<0: no = -no
                v = v.reshape(-1,3)
                attr = np.tile(np.r_[dye,0,0,FABRIC],(len(v),1)).astype("f4")
                if side_>0: attr[:,:3] *= np.tile(1-.55*(1-x*x),len(line))[:,None]        # an ear is dark down its hollow
                f.parts.append((v,no,attr,quads.astype("u4")))
                link = np.repeat(np.clip(np.arange(len(line))/6,0,n-1),13)
                links.append(first+link)
                coat_ = q and dict(q,length=q.get("length",2)*long_)
                put(k,horn(p[0],p[-1]) if row.get("horn") else lies(v,no,coat_,link,k=k,row=row,wet=.15),skin)
            first += n
            continue
        # Round off both ends without a separate ball at any joint.
        axis = norm(np.diff(p,axis=0))
        # A squared part ends flatter, as a nose pad does.
        cap = np.array([p[0]-axis[0]*r[0].min()*.63,p[-1]+axis[-1]*r[-1].min()*.63*(1-.6*row.get("square",0))])
        table = np.c_[np.vstack((cap[0],p,cap[1])),np.vstack((r[0]*.013,r,r[-1]*.013))]
        m = 3+detail
        line = swept(table,m,[0,*row["swell"]] if "swell" in row else ())
        a = np.clip(np.arange(len(line))/m-1,0,n-1)
        guide = np.eye(3)[np.argmax(np.min(1-abs(axis),axis=0)+[.23,0,0])]
        f.tube(line[:,:3],line[:,3:],ink,kind,10+6*detail,guide=guide,square=row.get("square",0))
        v,no,s,t = f.parts[-1]
        link = np.repeat(a,len(v)//len(a))
        # The back takes the darker guard hairs, the belly the softer undercoat.
        s[:,:3] *= .94-.26*no[:,2:3]
        if "belly" in base and "color" not in row:
            s[:,:3] += (pigment(base["belly"])-s[:,:3])*np.clip(-2.4*no[:,2:3]-.59,0,1)
        s[:,3:5] *= 1000
        # No hide is one colour. Patches a few hand widths across, then flecks.
        z = v/h
        s[:,:3] *= (1+.09*np.sin(z@[9,4,7]+2*np.sin(z@[3,11,5]))+.06*np.sin(z@[31,19,23]+3*np.sin(z@[17,29,13])))[:,None]
        links.append(first+link)
        put(k,horn(p[0],p[-1],row.get("wet",.3)) if row.get("horn") else lies(v,no,q,link,k=k,row=row,wet=row.get("wet",0)),skin)
        # A leg that is broad at the root shares the skin however thin its shin.
        inside = row.get("join","color" not in row and not row.get("flap") and not row.get("swing") and r.max()>.09*h and r.min()>(.016 if row.get("foot") else .028)*h)
        if inside: joined.append((row,len(f.parts)-1))
        if k in feet:
            foot = pattern("sole" if row["foot"] is True else row["foot"],PADS)
            toes = foot.get("toes",3)
            end = p[-1]
            z = min(r[-1,0]*1.45,max(.001,end[2]))
            span = r[-1,0]*foot.get("width",1.35)
            length = r[-1,0]*foot.get("length",2)
            dye = pigment(foot["color"]) if "color" in foot else ink*(.94 if q else .8)
            fur_ = q and dict(q,length=q.get("length",2)*.4,count=None)
            if wall:=foot.get("wall"):
                # A cone standing on the ground, wider below: the front slopes, the heel is steeper and lower,
                # and a soft band of skin rims the top. Two toes split it.
                wall = dict(HOOF,**wall) if isinstance(wall,dict) else HOOF
                tall,thick = max(end[2],.002),r[-1,0]
                run,back = (1/np.tan(np.radians(np.clip(wall[x],20,89))) for x in ("slope","heel"))
                wide = foot.get("width",1.45)
                # The band's hair hangs over the top of the wall, so the horn comes out from under it.
                fringe = q and dict(q,length=max(q.get("length",2)*.75,60*thick),count=None)
                turn = np.linspace(0,2*np.pi,29)
                c,s_ = np.cos(turn),np.sin(turn)
                c,s_ = np.sign(c)*np.abs(c)**.85,np.sign(s_)*np.abs(s_)**.85
                def cone(x,half,heights,swell):
                    out = []
                    for h_,fat in zip(heights,swell):
                        drop = tall*max(0,1-h_)
                        across = half*(1+(wide-1)*max(0,1-h_))*fat
                        ahead = np.where(s_>0,thick*1.04+drop*run,thick*.95+drop*back)*fat
                        rim = tall*h_+.24*tall*np.clip(s_,-1,1)*min(h_,1)
                        out.append(np.c_[end[0]+x+across*c,end[1]-ahead*s_,np.maximum(.001,rim)])
                    return np.array(out)
                for i in range(toes):
                    x = (2*i+1-toes)*thick*wide*.5
                    half = thick if toes==1 else thick*.62
                    f.patch(cone(x,half,(1.2,1.03,.9),(.9,1.09,1.05)),ink*.9,LEATHER,loop=True)
                    links.append(np.full(len(f.parts[-1][0]),first+n-1))
                    put(k,lies(*f.parts[-1][:2],fringe,along=np.array([0,-.3,-1.])/1.044,k=k),skin)
                    sole = cone(x,half,(.95,.86,.55,.25,.08,0),(1,1.02,1.01,1.005,.99,.94))
                    f.patch(np.concatenate((sole,sole[-1:]*.02+sole[-1:].mean(1,keepdims=True)*.98)),dye,LEATHER,loop=True)
                    links.append(np.full(len(f.parts[-1][0]),first+n-1))
                    put(k,horn(end+[x,0,0],[end[0]+x,end[1]-thick-tall*run,0]))
                toes = 0
            if pad:=foot.get("pad"):
                # A rounded paw the toes hardly leave.
                f.tube([end+[0,.5*z,.1*z],end+[0,-.2*length,-.05*z],end+[0,-pad*length,-.45*z],end+[0,-pad*length-.3*z,-.6*z]],
                       np.array([[span*.5,z*.8],[span*.98,z*.82],[span*.8,z*.55],[.001,.001]]),dye,LEATHER,16)
                links.append(np.full(len(f.parts[-1][0]),first+n-1))
                put(k,lies(*f.parts[-1][:2],fur_,along=np.array([0,-1.,-.3])/1.044,k=k),skin)
            for i in range(toes):
                x = (2*i+1-toes)/toes
                d = length*(1-.23*abs(x))
                tip = end+[x*span,-d,-.4*z]
                f.tube([end+[0,.45*z,0],end+[x*span*.57,-.49*d,-.16*z],tip,tip+[0,-.41*z,0]],
                       np.array([[span*.54,z*.9],[1.35*span/toes,z*.84],[1.18*span/toes,.6*z],[.001,.001]])*[[1,1],*[[foot.get("thick",1)]*2]*3],dye,kind if made else LEATHER,12)
                if made and not q: f.parts[-1][2][:,3:5] *= 1000
                links.append(np.full(len(f.parts[-1][0]),first+n-1))
                # Toes wear a short coat of their own, lying forward.
                put(k,lies(*f.parts[-1][:2],fur_,along=norm(tip-end),k=k),skin)
                if nail:=foot.get("nail"):
                    base_,point = tip-[0,.22*z,0],tip+[x*z*.2,-z*nail,-.48*z]
                    f.tube([base_,(base_+point)/2+[0,0,.1*z*nail],point],[.18*z,.13*z,.02*z],dye*.3,LEATHER,8)
                    links.append(np.full(len(f.parts[-1][0]),first+n-1))
                    put(k,horn(base_,point,.6))
        first += n
    smooth = None
    adj = None
    if len(joined)>1:
        limbs,ids = zip(*joined)
        step = max(h,np.ptp(np.vstack([q["p"] for q in limbs]),axis=0).max()*.45)/(33+detail*10)
        # A shin thinner than the grid comes out ragged, so the grid follows the thinnest joined limb.
        step = min(step,max(h/90,.65*min(q["r"].min() for q in limbs)))
        p,no,patches = mantle(limbs,step)
        v,_,s,_ = zip(*(f.parts[i] for i in ids))
        tree = cKDTree(np.vstack(v))
        d,i = tree.query(p,8)
        w = np.exp(-d/step)
        w /= w.sum(1,keepdims=True)
        dye = np.vstack(s)[i[:,0]].copy()
        dye[:,:3] = (np.vstack(s)[i,:3]*w[:,:,None]).sum(1)
        smooth = np.concatenate([links[i] for i in ids])[i],w
        # Joined muscles lie under the shared skin, so their field blends onto that.
        under = np.vstack([fields[i] for i in ids])[i]
        # Only coated skin says what a coat is like, so bare skin beside it does not thin it out.
        kind = w*(under[:,:,0]>0)
        kind = np.where(kind.sum(1,keepdims=True)>0,kind,w)
        kind = kind/kind.sum(1,keepdims=True)
        mine = np.concatenate([owners[i] for i in ids])[i[:,0]]
        f.parts = [part for j,part in enumerate(f.parts) if j not in ids]+[(p,no,dye,patches)]
        for column in (links,fields,owners,skins): column[:] = [x for j,x in enumerate(column) if j not in ids]
        blend = (under*w[:,:,None]).sum(1)
        blend[:,4:12] = (under[:,:,4:12]*kind[:,:,None]).sum(1)
        fields.append(blend.astype("f4"))
        owners.append(mine)
        skins.append(np.full(len(p),True))
        edges = patches.reshape(-1,3)
        adj = csr_matrix((np.ones(edges.size,"f4"),(edges.ravel(),edges[:,[1,2,0]].ravel())),shape=(len(p),)*2)
        adj = adj.multiply(1/np.maximum(1,adj.sum(1))).tocsr()
    v,no,s,t = f.shared()
    link = np.concatenate(links) if links else np.empty(0)
    rows = np.arange(len(link))
    def weights(x):
        return csr_matrix((np.ones(len(link),"f4"),(rows,x.astype(int))),shape=(len(link),first))
    a = (link%1).astype("f4")
    w = weights(np.floor(link)).multiply((1-a)[:,None])+weights(np.ceil(link)).multiply(a[:,None])
    from scipy.sparse import vstack
    if smooth:
        link,a = smooth
        rows = np.repeat(np.arange(len(link)),link.shape[1])
        frac = link%1
        mix = csr_matrix(((a*(1-frac)).ravel(),(rows,np.floor(link).astype(int).ravel())),shape=(len(link),first))
        mix += csr_matrix(((a*frac).ravel(),(rows,np.ceil(link).astype(int).ravel())),shape=mix.shape)
        # Share each joint's pull along the skin, without pulling a leg towards its neighbour.
        mix = mix.astype("f4")
        for _ in range(3): mix = (mix+adj@mix)*.5
        # Where a limb meets the body the skin gives over a hand's width, or a swung leg crumples it.
        reach = max(1,round(.06*h/step))
        of = np.repeat(np.arange(len(mine)),np.diff(adj.indptr))
        near = np.zeros(len(mine),bool)
        near[of[mine[of]!=mine[adj.indices]]] = True
        for _ in range(reach): near |= adj@near.astype("f4")>0
        keep,move = diags((~near).astype("f4")),diags(near.astype("f4"))
        for _ in range(2*reach*reach): mix = keep@mix+move@((mix+adj@mix)*.5)
        # A hundredth of a joint moves nothing anyone can see and costs as much as a whole one.
        mix.data[mix.data<.04] = 0
        mix.eliminate_zeros()
        mix = mix.multiply(1/mix.sum(1)).tocsr().astype("f4")
        w = vstack((w,mix),format="csr")
    field,own,worn = np.vstack(fields),np.concatenate(owners),np.concatenate(skins)
    d = field[:,1:4]                                                    # smoothed where joined parts meet
    if adj is not None:
        tail = len(v)-adj.shape[0]
        for _ in range(4): d[tail:] = (d[tail:]+adj@d[tail:])*.5
        # Each limb was coloured by its own facing, which would show as an edge where it meets another.
        for _ in range(12): s[tail:,:3] = (s[tail:,:3]+adj@s[tail:,:3])*.5
    tri = t.reshape(-1,3).astype(int)
    # An eye sits in the skull, wherever near the skin its row puts it, with a socket round it and a brow over it.
    seen = [(k,r["p"][-1],r["r"][-1,0]) for k,r in enumerate(parts.values()) if "eye" in r]
    if seen:
        skin_ = np.flatnonzero(worn&~np.isin(own,[k for k,_,_ in seen]))
        near = cKDTree(v[skin_])
        v = v.copy()
        for k,at,size in seen:
            far,i = near.query(at)
            i = skin_[i]
            look = list(parts.values())[k]["p"]
            was = norm(look[-1]-look[0])
            at,size = at-was*size*.9,size*.92
            aim = was
            if far<size*3:
                # It looks out between where its row aims it and where the skin faces.
                out = no[i]*[np.sign(at[0]*no[i,0]) or 1,1,1]
                aim = norm(was+out)
                turn = Rotation.align_vectors(aim[None],was[None])[0].as_matrix()
                seat = v[i]-out*size*.85
                v[own==k] = seat+(v[own==k]-at)@turn.T
                no[own==k] = no[own==k]@turn.T
                at = seat
            # The skull is hollowed under the ball and dark round the opening, with a brow over it.
            shape(at+aim*size,size*1.45,-size*.34)
            shape(at+aim*size,size*1.15,0,pigment("#140d0a"))
            shape([at+[0,.45*size,1.5*size],at+[0,-.85*size,1.25*size]],size*1.5,size*.3)
    if forms: v,no,(s,field,own,worn),w,tri = carved(v,no,(s,field,own,worn),w,tri,forms,[k for k,_,_ in seen])
    L,d,broad,curl,spread,tuft = field[:,0],field[:,1:4],field[:,4],field[:,5],field[:,6],field[:,7]
    tipped,tip,wet,horny,on = field[:,8],field[:,9:12],field[:,12],field[:,13]>.5,field[:,14:]
    # The lie runs along the skin, and weight bends long hair down.
    flat_ = d-no*(d*no).sum(1,keepdims=True)
    flat_[:,2] -= np.clip(L/.04,0,1)*.6*np.linalg.norm(flat_,axis=1)
    d = norm(flat_-no*(flat_*no).sum(1,keepdims=True))
    coated = worn&(L>1e-4)
    ink = s[:,:3].copy()
    if marks:
        ink[coated] = painted(ink[coated],[dict(m,color=shade(m["color"])) for m in marks],v[coated],no[coated],on[coated])
    tips = np.minimum(ink*1.14+.004,.95)
    tips += (tip-tips)*tipped[:,None]
    s[coated,:3] = ink[coated]
    # Each vertex says to the shader: the lie times its length, and how broad a piece is (bare skin, how wet).
    level = np.where(horny,8,np.where(L>1e-4,np.rint(np.clip(broad,0,1)*5),np.rint(np.clip(wet,0,1)*5)))
    lie = d*np.where(coated,L,0)[:,None]
    s[worn,3:5] = lie[worn,:2]
    s[worn,5] = (-(13+level)+np.clip(.4*lie[:,2],-.45,.45))[worn]
    grown,roots = [],[]
    skinned = tri[worn[tri].all(1)]
    for mesh,root in pelt(v,no,skinned,(L,d,broad,curl,spread,tuft,ink,tips,own),told,px):
        grown.append(mesh)
        roots.append(root)
    # A triangle carries one code, so where two coats meet its corners are doubled.
    code = np.where(worn,level,-1)
    mixed = (code[tri]!=code[tri[:,:1]])&(code[tri]>=0)&(code[tri[:,:1]]>=0)
    twins = np.empty(0,int)
    if mixed.any():
        pairs,back = np.unique(np.stack((tri[mixed],code[np.repeat(tri[:,:1],3,1)[mixed]].astype(int)),1),axis=0,return_inverse=True)
        twins = pairs[:,0]
        more = s[twins].copy()
        more[:,5] += level[twins]-pairs[:,1]
        tri[mixed] = len(v)+back.ravel()
        v,no,s,w = np.vstack((v,v[twins])),np.vstack((no,no[twins])),np.vstack((s,more)),vstack((w,w[twins]),format="csr")
    t = tri.ravel()
    for mesh,root in zip(grown,roots):
        t = np.concatenate((t,mesh.corners+len(v)))
        v,no,s = np.vstack((v,mesh.positions)),np.vstack((no,mesh.normals)),np.vstack((s,mesh.surface))
        w = vstack((w,w[root]),format="csr")
    s,t = s.astype("f4"),t.astype("u4")
    w.eliminate_zeros()
    # The GPU bends it: the four heaviest joints of each vertex, as coreSkin reads them.
    w = w.tocoo()
    order = np.lexsort((-w.data,w.row))
    r,c,d = w.row[order],w.col[order],w.data[order]
    rank = np.arange(len(r))-np.searchsorted(r,r)
    keep = rank<4
    skin,share = np.zeros((len(v),8),"u2"),np.zeros((len(v),4),"f4")
    skin[r[keep],rank[keep]],share[r[keep],rank[keep]] = c[keep],d[keep]
    skin[:,4:] = np.rint(share/share.sum(1,keepdims=True)*65535)
    rest = Figure(v.astype("f4"),no.astype("f4"),s.astype("f4"),t.astype("u4"))
    # A creature with a coat is drawn by the coat's law. One made of a material, like a beetle, is not.
    return rest,skin,outer(rest.positions,skin[:,0],first),13 if (rest.surface[:,5]<-12.5).any() else 21


def creature(text,rows,t,origin,heading,color,gravity,lens=None,wind=(0,0),check=None):
    from .person import hinge
    from .later import Later
    from .locomotion import finite, poses
    base,parts,feet,centre,h = once(jointed,text)
    kg = base.get("kg",sum(r["kg"] for r in parts.values()))
    start = steps = 0
    world = rotate(z=heading)
    for row in rows:
        g = row.get("gravity",gravity)
        if g<=0: raise ValueError("Give positive gravity in metres per second squared, as in 1.62")
        travel = finite(row.get("travel",2*h if "approach" in row else 0),"person.do")
        if row.get("speed",1)<=0: raise ValueError("Give a positive speed, for example 1.2")
        duration = row.get("seconds",row["beats"][-1]["at"] if row.get("beats") else max(1,abs(travel)/np.sqrt(g*h)*2.6))/row.get("speed",1)
        end = finite(row.get("by",start+duration),"person.do")
        if end<=start: raise ValueError("End each deed after the previous one")
        speed = abs(travel)/(end-start)/np.sqrt(g*h)
        # Change from four beats to diagonal pairs to a gathered stride as ground speed rises.
        gait = pattern(row.get("gait",base.get("gait","swim" if not feet else "gallop" if speed>1.32 else "trot" if speed>.68 else "walk")),PACES)
        duty = gait.get("duty",.63)
        if duty>=1 or kg<=0 or gait.get("stride",1)<=0: raise ValueError("Use duty below one and positive kg and stride, for example .6, 15 and 1.2")
        strides = abs(travel)/(h*gait.get("stride",1.12))*(kg/(160*h**3))**.055
        count = max(1,round(finite(strides,"person.do")))
        if travel: steps += count
        poses(steps,path="person.do")
        if check:
            check.times.update((start,end))
            beats = row.get("beats")
            if beats and beats[-1]["at"]>0:
                for beat in beats: check.times.add(start+beat["at"]*(end-start)/beats[-1]["at"])
        if t<=end or row is rows[-1]: break
        origin = origin-world[:,1]*travel
        start = end
    u = np.clip((t-start)/(end-start),0,1)
    phase = 2*np.pi*u*count
    active = np.sin(np.pi*np.clip(min(u,1-u)*count*2,0,.5)) if travel else 0
    samples = goals(row.get("beats",row),u*row.get("beats",[dict(at=1)])[-1]["at"])
    origin = np.asarray(origin)-world[:,1]*travel*u
    # Give each foot a whole swing, including the first and last. Between swings its print stays put.
    delays = {}
    for k,r in feet.items():
        i = r["order"]
        delays[k] = r.get("phase",(gait.get("pair",.5)*(i%2)+i//2*gait.get("offset",.23))%1)
    pads,planted = {},[]
    span = count+max(delays.values(),default=0)
    for k,delay in delays.items():
        pad = feet[k]["p"][-1].copy()
        if duty and travel:
            # End stance before the hip outruns the print, including the longer opening and closing steps.
            now = u*span
            reach = .42*h*span/abs(travel)
            # A late starter takes a shorter first step. An early finisher closes to rest.
            first = -1 if delay>reach else 0
            last = count if span-count-delay>reach else count-1
            a = np.clip(np.floor(now-delay),first,last)
            left = 0 if a==first else a+delay
            right = span if a==last else a+1+delay
            off = min(left+reach,a+delay+.5*duty)
            on = max(right-reach,a+delay+1-.5*duty)
            if a<0 or a>=count:
                stance = min(reach,.5*duty*(right-left))
                off,on = left+stance,right-stance
            x = np.clip((now-off)/(on-off),0,1)
            pad[1] += travel*(now-left-(right-left)*x*x*(3-2*x))/span
            pad[2] += min(.22*h,.15*abs(travel)/span)*np.sin(np.pi*x)**2
            if x==0 or x==1: planted.append(k)
        elif duty: planted.append(k)
        pads[k] = pad
    beat = phase*(1 if gait.get("pair",.5)<.4 else 2)
    lift = h*(.005*np.sin(2*t)+active*gait.get("bounce",.03)*(.27-np.cos(beat)))
    sway = .034*h*active*np.sin(phase)
    bend = gait.get("bend",.04)*active
    def spine(p,level):
        wave = phase-(p[...,1]-centre[1])/h
        up = lift*(1-.84*level)+h*bend*(1-level)*np.sin(wave)*(.16 if duty else 1)
        return p+np.stack((sway+h*bend*np.cos(wave),.012*h*active*np.cos(wave),up),-1)
    steady = [r for r in parts.values() if r.get("level")]
    air = world[:2,:2].T@wind+[0,travel/(end-start)]
    joints,posed = {},[]
    for k,r in parts.items():
        rest = r["p"]
        motion = np.sin(phase-6.28*r.get("lag",0))*active+.16*np.sin(3*t+rest[0,1]/h)
        angles = np.asarray(r.get("swing",[0,0,0]),float)*motion
        wing = r.get("flap",0)*gait.get("wing",0)*np.sign(rest[0,0])
        angles[1] += wing*64*motion
        angles[:2] += r.get("lag",0)*air[::-1]*2
        p = spine(rest,r.get("level",0))
        if steady and k not in feet:
            # Nearby features ride the same head, even as the neck bends.
            anchor = min(steady,key=lambda q:np.linalg.norm(q["p"]-rest.mean(0),axis=1).min())
            distance = np.linalg.norm(anchor["p"]-rest.mean(0),axis=1).min()
            share = np.clip((anchor["r"].max()*2.65-distance)/(.14*h),0,1)
            mid = anchor["p"].mean(0)
            p += share*(rest+spine(mid,anchor["level"])-mid-p)
        if wing:
            p = (p-p[0])@rotate(z=-79*wing).T+p[0]
        p = (p-p[0])@rotate(*angles).T+p[0]
        if (k in feet and duty) or any(k in beat.get("contacts",{}) for _,beat in samples):
            target = pads.get(k,p[-1])
            p[-1] = sum(w*(world.T@(beat["contacts"][k]-origin) if k in beat.get("contacts",{}) else target) for w,beat in samples)
            if len(p)>=3:
                # Fold the long heel back over the toes, then close the knee in its own bend plane.
                distal = rest[2:]-rest[-1]
                roll = 35*(p[-1,1]-rest[-1,1])/h
                p[2:] = p[-1]+distal@rotate(roll).T
                a,b = r["length"][:2]
                d = p[2]-p[0]
                p[0] += norm(d)*max(0,np.linalg.norm(d)-.997*(a+b))
                p[1] = hinge(p[0],p[2],rest[1]-.5*(rest[0]+rest[2]),a,b)
        joints[k] = origin+world@p[-1]
        posed.append(p)
    rest = np.vstack([r["p"] for r in parts.values()])
    posed = np.vstack(posed)
    # Rotate every section from its rest tangent to the posed tangent.
    edges = np.cumsum([len(r["p"]) for r in parts.values()])-1
    ids = np.arange(len(rest))
    a,b = ids-1,ids+1
    a[np.r_[0,edges[:-1]+1]] += 1
    b[edges] -= 1
    x,y = norm(rest[b]-rest[a]),norm(posed[b]-posed[a])
    q = np.column_stack((np.cross(x,y),1+(x*y).sum(1)))
    q[np.linalg.norm(q,axis=1)<1e-8] = [1,0,0,0]
    M = world@Rotation.from_quat(q).as_matrix()
    M[edges[[k in feet for k in parts]]] = world
    shift = origin+posed@world.T-(M@rest[:,:,None])[:,:,0]
    # Choose the cut once per shot, so roots stay in place through the stride.
    detail,px = 1,.0012
    if lens:
        eye,pixels,fov = lens
        span = np.linalg.norm(eye-world@centre)*np.tan(np.radians(fov*.5))
        detail = max(1,round((pixels*h/max(h*.1,span)/500)**.5))
        # What one dot of the picture covers on the nearest joint says how fine the coat has to be.
        near = np.linalg.norm(eye-np.vstack([r["p"] for r in parts.values()])@world.T,axis=1).min()
        px = float(2**(np.round(2*np.log2(2*max(.02,near)*np.tan(np.radians(fov*.5))/pixels))/2))
    return Later((once,hide,text,color,detail,px),partial(coated,np.concatenate((M,shift[:,:,None]),2).astype("f4")),
                 origin_frame=(world,origin),joints=joints,frames=dict(zip(parts,M[edges])),grasps={},deed=dict(start=start,end=end,planted=planted))


def coated(bones,cut):
    """A creature that was cut, on its bones."""
    from .model import Moved,bent
    rest,skin,reach,alive = cut
    mesh = Moved(rest,skin,bones,None,[],bent(rest.positions[reach],skin[reach],bones))
    mesh.alive = alive
    return mesh
