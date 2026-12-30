"""Seek a list of deeds. The path, the fingers and the prop all read the same clock."""
from bisect import bisect_left
from copy import copy
from heapq import heappop, heappush
from functools import cache, cached_property, partial
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import numpy as np

from ashen_core import Renderer
from . import clay, doing, led, weight
from .body import GOALS, SIDE, body, goals
from .later import Later
from .joins import anchored
from .crew import every, once
from .locomotion import ease, finite, plan_route, poses, treads
from .sculpt import Figure, Sculpt, norm, rotate, pigment
from .steps import between, spin
from .shared import drop

ALONE = "in no shot"                           # the past of what stands in no shot
HERE = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()

VERBS = {
    "walk":dict(approach=.38), "run":dict(approach=.48,run=1,lean=9),
    "limp":dict(approach=.38,limp=.85,speed=.75),
    "sit":dict(sitting=True,seconds=.83), "stand up":dict(sitting=False,seconds=.74),
    "wait":dict(seconds=1), "turn":dict(route=[dict(turn=90)]),
    "climb":dict(rungs=True), "jump off":dict(flight=.15,land=[0,.56,0]),
    "shake hands":dict(join_r=[0,0,0],beat=2.1,bob=.047,seconds=1.8),
    "dance in hold":dict(join_l=[.39,0,0],join_r=[-.39,0,0],play="sway",bpm=78,beat=0,seconds=4),
    "hug":dict(join_l=[.17,-.25,.1],join_r=[-.17,-.25,-.08],lean=13,aside=.075,feel=dict(smile=.34),seconds=2.3),
    "fight stance":dict(reach_l=[-.12,-.64,.25],reach_r=[.2,-.37,.26],grip_l="fist",grip_r="fist",drop=.06,lean=15),
    "scratch":dict(reach_r=[.25,-.18,.48],fingers_r=[.7,0,.8],grip_r="cup",lean=8),
    "throw":dict(release=.4,velocity=[0,-3,2.5]),
    "drop":dict(release=.1,velocity=[0,0,0]),
    "hand over":dict(beats=[dict(at=0,touch=1,grasp=1,carry=1),dict(at=.62,touch=1,grasp=1,offer=1),
                            dict(at=.85,touch=1,offer=1),dict(at=1.35,offer=1)]),
    "put back":dict(back=True,beats=[dict(at=0,touch=1,grasp=1,carry=1),dict(at=.65,touch=1,grasp=1,lean=12),
                            dict(at=.8,touch=1,lean=12),dict(at=1.24)]),
    "pour":dict(beats=[dict(at=0,carry=1),dict(at=.6,carry=1,tilt=72),dict(at=1.3,carry=1,tilt=96),dict(at=1.96,carry=1)]),
    "stir":dict(beats=[dict(at=0),dict(at=.52,touch=1,lean=10),dict(at=.65,touch=1,grasp=1,lean=10),
                       dict(at=2.2,touch=1,grasp=1,lean=10,turns=2),dict(at=2.36,touch=1,lean=10,turns=2),dict(at=2.8,turns=2)]),
    "drink":dict(beats=[dict(at=0),dict(at=.55,touch=1,lean=9),dict(at=.7,touch=1,grasp=1,lean=9),
                       dict(at=1.38,touch=1,grasp=1,sip=1,tilt=-19),
                       dict(at=1.9,touch=1,grasp=1,sip=1,tilt=-51),
                       dict(at=2.65,touch=1,grasp=1,lean=9),dict(at=2.8,touch=1,lean=9),dict(at=3.3)]),
    "take":dict(beats=[dict(at=0),dict(at=.54,touch=1,lean=12),dict(at=.7,touch=1,grasp=1,lean=12),
                        dict(at=1.24,touch=1,grasp=1,carry=1)]),
    "open":dict(beats=[dict(at=0),dict(at=.52,touch=1,lean=10),dict(at=.7,touch=1,grasp=1,lean=10),
                        dict(at=1.6,touch=1,grasp=1,swing=68),dict(at=2,swing=68)]),
    "stumble":dict(beats=[dict(at=0),dict(at=.23,lean=34,drop=.11,reach_l=[.32,-.83,.24],reach_r=[-.51,-.64,.48]),
                         dict(at=.49,lean=29,drop=.16,reach_l=[.61,-.5,.29],reach_r=[-.75,-.52,.05]),dict(at=1.24)]),
    "jump":dict(flight=.23),
    "move":dict(transport=True,hand="both",route=[dict(walk=1.5)]),
    "help":dict(transport=False,hand="both",route=[dict(walk=-1.5)]),
}
VERBS["catch"] = VERBS["take"]
VERBS["taste"] = dict(VERBS["drink"],speed=1.5)
VERBS.update({k.replace("_"," "):v|(dict(seconds=doing.LAST.get(k,8)) if "play" in v else {}) for k,v in GOALS.items() if k.replace("_"," ") not in VERBS})
# Leave these lengths open until we know how much time the next deadline leaves.
SHORT = dict(wave=1.35,point=1.35,dance=1.35,talk=2.4)
UNTIMED = VERBS|{k:GOALS[k] for k in SHORT}
PACE = {"slowly":dict(speed=.66),"in a hurry":dict(speed=1.45),"tired":dict(speed=.76,tired=1),
        "angry":dict(speed=1.25,lean=7,grip_l="fist",grip_r="fist")}

NUMBERS = {w:i for i,w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
AMOUNT = r"([+-]?\d*\.?\d+|"+"|".join(NUMBERS)+r")"
SECONDS = r"\s*(?:s|secs?|seconds?)"
TURNS = {"left":90,"right":-90,"around":180}
DIRECTIONS = TURNS.keys() | {"forward","forwards","back","backward","backwards"}


def amount(m): return finite(float(NUMBERS.get(m[1],m[1])),"person.do")


def measured(verb,words,height):
    """A distance, angle or time in place of a prop. Left is positive in the person's frame."""
    if verb=="wait":
        if m:=re.fullmatch(AMOUNT+SECONDS+"?",words): return dict(seconds=amount(m))
    if verb not in ("walk","run","limp","turn"): return
    parts = words.split()
    way = parts.pop(0) if parts[0] in DIRECTIONS else parts.pop() if parts[-1] in DIRECTIONS else ""
    words = " ".join(parts)
    if verb=="turn":
        m = re.fullmatch(AMOUNT+r"\s*(?:°|deg|degrees?)?",words)
        if words and not m: return
        angle = TURNS.get(way,180 if way.startswith("back") else 90)
        if m: angle = amount(m)*(-1 if way=="right" else 1)
        return dict(route=[dict(turn=angle)])
    m = re.fullmatch(AMOUNT+r"\s*(cm|m|metres?|meters?)?",words)
    if words and not m: return
    distance = amount(m)*(.01 if m[2]=="cm" else 1) if m else height
    route = [dict(turn=TURNS[way])] if way in TURNS else []
    return dict(route=route+[dict(walk=-distance if way.startswith("back") else distance)])


def read(word,verbs=VERBS,notice=None,height=1.75,props=()):
    q = dict(like=word) if isinstance(word,str) else word.copy()
    name = q.pop("like","").strip()
    if not name and (isinstance(word,str) or "like" in word): raise ValueError("Give a deed such as wave or wait 1 s")
    if name in verbs: return verbs[name]|q
    name = name.replace("_"," ")
    # After each modifier, try the whole name again before taking another word off it.
    while True:
        if name in verbs: return verbs[name]|q
        verb = max((k for k in verbs if name.startswith(k+" ")),key=len,default="")
        if verb and props and "thing" not in q:
            target = name[len(verb)+1:]
            while prefix:=re.match(r"(?:from|to|on|with|the|a|at) ",target):
                target = target[prefix.end():]
                for key in (target.replace(" ","_"),target):
                    if key in props: return dict(verbs[verb],thing=key)|q
        if mood:=next((m for m in PACE if name.startswith(m+" ") or name.endswith(" "+m)),None):
            q = PACE[mood]|q
            name = name.removeprefix(mood+" ").removesuffix(" "+mood)
        elif by:=re.search(" by "+AMOUNT+SECONDS+"?$",name):
            q.setdefault("by",amount(by))
            name = name[:by.start()]
        elif duration:=re.search(" (?:for|in) "+AMOUNT+SECONDS+"$",name):
            q.setdefault("seconds",amount(duration))
            name = name[:duration.start()]
        else: break
    if name and not verb and not isinstance(word,str): raise ValueError(f"No row called {name}. Try describe verb {name} or give beats")
    if name and not verb:
        from difflib import get_close_matches
        phrase = re.split(r" (?:from|to|on|with|the|a|at) ",name,1)[0]
        verb = get_close_matches(phrase,verbs,1,0)[0]
        if notice is not None: notice[phrase] = verb
        name = verb+name[len(phrase):]
    base = verbs.get(verb,{})
    if name!=verb:
        words = name[len(verb):].strip()
        if move:=measured(verb,words.lower(),height):
            base = {k:v for k,v in base.items() if k!="approach"}|move
        else:
            q.setdefault("thing",re.sub(r"^(?:(?:from|to|on|with|the|a|at) )+","",words).replace(" ","_"))
    return base|q


def beside(function):
    """For what follows from a mesh and is wanted again: it is worked out once and lives as long as the mesh does."""
    all_of = WeakKeyDictionary()

    def found(mesh,*rest):
        mine = all_of.setdefault(mesh,{})
        if rest not in mine: mine[rest] = function(mesh,*rest)
        return mine[rest]
    return found


@beside
def sites(mesh):
    # Look down the local upright. A loop sticking out past the rim gives a second, thinner grip.
    p = mesh.positions
    lo,hi = p.min(0),p.max(0)
    ring = p[p[:,2]>=hi[2]-.002*(hi[2]-lo[2])]
    top = .5*(ring.min(0)+ring.max(0))
    mid = top.copy()
    mid[2] = (hi[2]+lo[2])*.5
    r = np.ptp(p[:,1])*.5
    out = dict(seat=top,opening=top,hold=mid,edge=ring[ring[:,1].argmin()],hinge=[lo[0],mid[1],lo[2]],radius=r,rim=np.ptp(ring[:,1])*.5)
    # A back or an armrest may be higher than the broadest flat top.
    tri = (p[mesh.corners] if hasattr(mesh,"corners") else p).reshape(-1,3,3)
    a,b,c = tri.transpose(1,0,2)
    area = np.cross(b-a,c-a)
    level = area[:,2]>.99*np.linalg.norm(area,axis=1)
    if level.any():
        _,group = np.unique(a[level,2].round(4),return_inverse=True)
        surface = np.bincount(group,area[level,2]).argmax()
        seat = tri[level][group==surface].reshape(-1,3)
        out["seat"] = .5*(seat.min(0)+seat.max(0))
    for suffix,s in SIDE:
        end = (hi if s>0 else lo)[0]
        tip = p[s*(p[:,0]-end)>-.016]
        if s*(end-mid[0])>1.15*r and np.ptp(tip[:,1])<r and np.ptp(tip[:,2])>.32*np.ptp(p[:,2]):
            out["hold"+suffix] = [end-s*np.ptp(tip[:,1])*.5,mid[1],mid[2]]
            out["radius"] = np.ptp(tip[:,1])*.5
    out["span"] = hi[2]-lo[2]
    out["bottom"] = getattr(mesh,"inside_bottom",lo[2])
    out["handle"] = out.get("hold_l",out.get("hold_r",mid))
    return out


@beside
def faces(mesh,scale):
    from scipy.spatial import cKDTree
    p = mesh.positions*scale
    tri = p[mesh.corners] if hasattr(mesh,"corners") else p
    tri = tri.reshape(-1,3,3)
    edges = np.roll(tri,-1,axis=1)-tri
    normal = np.cross(edges[:,0],edges[:,1])
    ok = np.linalg.norm(normal,axis=1)>1e-13
    if not ok.any(): raise ValueError("Give a solid prop with triangle faces")
    centers = tri.mean(1)
    bins = np.frexp(np.linalg.norm(tri-centers[:,None],axis=-1).max(1))[1]
    groups = []
    for power in np.unique(bins[ok]):
        ids = np.flatnonzero(ok & (bins==power))
        groups.append((cKDTree(centers[ids]),ids,2.**power))
    return groups,tri,edges,norm(normal),tri.min(1),tri.max(1),{}


def contact(obj,points):
    # A triangle cannot beat the nearest centre if it lies farther away than its own radius beyond it.
    scale = np.linalg.norm(obj.transform,axis=0)
    axes = obj.transform/scale
    p = (points-obj.position)@axes
    groups,tri,edges,n,lo,hi,recent = faces(obj.mesh,tuple(scale))
    # A closed grip stays rigid in prop space. The nearest distance can only change by
    # the distance moved, so a face more than twice that far behind cannot overtake.
    key = tuple(np.round(p.mean(0),2))
    if key in recent:
        old,i,ids = recent[key]
        if old.shape==p.shape and np.max(np.abs(old-p))<.00028:
            d,N = project(p,i,ids,tri,edges,n)
            return d,N@axes.T
    bound = np.minimum.reduce([tree.query(p)[0] for tree,_,_ in groups])+.001
    pairs = []
    for tree,index,radius in groups:
        near = tree.query_ball_point(p,bound+radius)
        pairs.append((np.repeat(np.arange(len(p)),list(map(len,near))),index[np.concatenate(near).astype(int)]))
    i,ids = map(np.concatenate,zip(*pairs))
    # A long handle can have hundreds of narrow triangles with the same bounding sphere.
    # Reject their boxes before making the three edge vectors for every pad sample.
    keep = np.ones(len(i),bool)
    for axis in range(3):
        keep &= (lo[ids,axis]<=p[i,axis]+bound[i]) & (hi[ids,axis]>=p[i,axis]-bound[i])
    i,ids = i[keep],ids[keep]
    distance,N = project(p,i,ids,tri,edges,n,recent,key)
    return distance,N@axes.T


def project(p,i,ids,tri,edges,n,recent=None,key=None):
    e,N = edges[ids],n[ids]
    d = p[i,None]-tri[ids]
    above = (d[:,0]*N).sum(-1)
    inside = (np.cross(e,d)*N[:,None]).sum(-1).min(-1)>=0
    along = np.clip((d*e).sum(-1)/(e*e).sum(-1),0,1)
    distance = np.where(inside,abs(above),np.linalg.norm(d-e*along[...,None],axis=-1).min(-1))
    best = np.full(len(p),np.inf)
    np.minimum.at(best,i,distance)
    if recent is not None:
        keep = distance<=best[i]+.001
        if len(recent)>=16: recent.pop(next(iter(recent)))
        recent[key] = p,i[keep],ids[keep]
    hit = np.flatnonzero(distance==best[i])
    hit = hit[np.unique(i[hit],return_index=True)[1]]
    return np.copysign(distance[hit],above[hit]),N[hit]


def player(row):
    from .cast.neck import Spine
    b = body(json.loads(row))
    b.neck = Spine(b)
    b.rest = np.array(list(b.joints.values()))
    b.offsets = b.rest-b.rest[b.parent]
    depth = np.zeros(len(b.parent),int)
    for n,parent in enumerate(b.parent[1:],1): depth[n] = depth[parent]+1
    b.levels = [(ids,np.asarray(b.parent)[ids],b.offsets[ids]) for ids in
                (np.flatnonzero(depth==k) for k in range(1,depth.max()+1))]
    b.hands = {}
    names = list(b.joints)
    for k,_ in SIDE:
        arm,fore,hand = (names.index(n+k) for n in ("upperarm","lowerarm","hand"))
        fingers = [hand]
        for n,parent in enumerate(b.parent):
            if parent in fingers: fingers.append(n)
        b.hands[k] = arm,fore,fingers
    # Round the outer edge of the bent elbow with the same fold weights as the armpit.
    elbow = b.weights[b.fold,19:21].sum(1)
    b.relax[:,0] += .21*np.minimum(elbow,1-elbow)*2
    return b


def climb(levels,place,facing,h):
    # Keep three points planted while the next foot or hand goes up.
    feet = [place+facing@[s*.052*h,0,0] for _,s in SIDE]
    def grip(z,s):
        return min(levels,key=lambda r:abs(r[2]-z-.82*h))+facing@[s*.11*h,.053*h,.021*h]
    hands = [grip(place[2],s) for _,s in SIDE]
    beats = [dict(at=0)]
    steps = [r for r in levels if r[2]<=levels[-1][2]-.72*h] or levels[:1]
    poses(len(steps)+1,2+3*(len(steps)+1),"person.do.rungs")
    for i,rung in enumerate([*steps,steps[-1]]):
        a = i%2
        hands[1-a] = grip(rung[2],2*a-1)
        foot = rung+facing@[(1-2*a)*.052*h,.09*h,0]
        for spot in (feet[a],(feet[a]+foot)*.5+facing@[0,.06*h,.06*h],foot):
            feet[a] = spot
            beats.append(dict(at=.23*len(beats),foot_l=feet[0],foot_r=feet[1],to=np.mean(feet,0)+facing@[0,.127*h,-.07*h],
                              knee_l=[1.4,-1,0],knee_r=[-1.4,-1,0],hand_l=hands[0],hand_r=hands[1],lean=6,
                              fingers_l=[0,-1,.15],fingers_r=[0,-1,.15],edge_l=[-1,0,0],edge_r=[1,0,0],grip_l="handle",grip_r="handle"))
    beats.append(dict(beats[-1],at=beats[-1]["at"]+.33))
    return beats


def movement(key,path,seconds,seat0,seat1,load,gravity,tired,limp,drop,impairment):
    from scipy.interpolate import CubicSpline
    from .locomotion import balance
    b = once(player,key)
    j,q = b.joints,b.who
    h = q["height"]*.01
    old = np.clip((q["age"]-45)/40,0,1)
    reserve = (1-.42*old-.21*tired)*np.sqrt(23/q["bmi"])/(1+.4*impairment)
    n = poses(path.summary["steps"],len(drop))
    u = np.linspace(0,1,n)
    # The acceleration terms in the normal equations grow as dt^-4. Keep the static terms resolvable.
    dt = max(seconds/(n-1),2*np.finfo(float).eps**.25)
    steps = [path.pose(t*path.starts[-1],1+.42*np.clip((q["bmi"]-22)/18,0,1)) for t in u]
    feet = np.array([[p.feet[s][0][:2] for _,s in SIDE] for p in steps])*h/1750
    planted = np.array([[p.feet[s][-1] for _,s in SIDE] for p in steps],float)
    planted[planted.sum(1)==0] = 1          # in the air between two steps
    planted[:,1] *= 1-.86*limp
    support = (feet*planted[:,:,None]).sum(1)/planted.sum(1)[:,None]
    # During double support it costs less to stay near the middle of the stride.
    support[:,1] *= .35
    rise = np.array([p.move.rise*p.activity for p in steps])*h/1750
    depth = np.interp(u,*zip(*drop))*h
    hip = np.column_stack((np.zeros(n),.43*depth))
    hip[:,1] -= .16*rise
    free = np.ones(n)
    seated = np.zeros(n)
    if seat0 or seat1:
        v = u if seat0 else 1-u
        if seat0 and seat1: v = np.zeros(n)
        # Take pressure off the seat before leaving it. On the way down the feet brake the fall.
        off = np.clip((v-.21-.1*old)/(.79-.1*old),0,1)
        seated = 1-off**2*(3-2*off)
        free = np.clip((v-.07)/.26,0,1)
        seat = np.array(seat0 or seat1)
        hip += seated[:,None]*seat[:2]
        depth += seated*(j["pelvis"][2]-seat[2]-.041*h)
        support[:,1] -= .04*h*seated
    # Segment centres along the fitted chain. Both upper arms hang from the shoulders.
    length = j["head"][2]-j["pelvis"][2]
    lever = sum(m*(j[k][2]-j["pelvis"][2]) for m,k in
                ((.32,"spine_02"),(.10,"upperarm_l"),(.081,"head")))/length
    cargo = np.array([0,-.2*h])*np.interp(u,*zip(*load))[:,None]/q["weight"]
    # Estimate the knee line from the two measured lengths before solving. Wide foot
    # separation and a low seat leave less room to bring the hips over the ankles.
    thigh = np.linalg.norm(j["thigh_l"]-j["calf_l"])
    shin = np.linalg.norm(j["calf_l"]-j["foot_l"])
    reach = np.maximum(0,thigh+shin-depth)
    knee = .5*(hip+feet.mean(1))
    knee[:,1] -= np.sqrt(np.maximum(0,thigh*shin-.25*(reach**2+np.sum((hip-feet.mean(1))**2,1))))
    # Draw a load into the hips so its moment can be shared with the trunk.
    brace = -1.52*cargo
    shift,bend = balance(dt,gravity,j["pelvis"][2]-depth,lever,hip+brace,support,cargo,reserve,free,knee)
    # Keep the hips pinned at full contact. Give the shoulders time to catch up to the pelvis.
    envelope = np.minimum(1,5*np.minimum(u,1-u))[:,None]
    shift = ((shift-hip)*envelope+brace*(1-envelope))*(1-seated[:,None]**4)
    bend = np.degrees(np.arctan((bend*envelope-brace*(1-envelope))/length))
    bend[:,1] *= 1-.27*old
    yaw = np.array([p.swing*p.activity for p in steps])
    delayed = lambda v,s: np.interp(u-s/seconds,u,v)
    return CubicSpline(u,np.column_stack((seated,shift,bend,delayed(yaw,.085+.1*impairment),delayed(yaw,.02+.2*impairment),
                                          delayed(bend[:,1],.13)-bend[:,1])),bc_type="clamped")


def sewn(key,style,color):
    """The clothes, the head and the hair of a person, cut to size."""
    from .cast import BONES, dressed, person, tailor
    b = once(player,key)
    opts = json.loads(style)
    seed = b.who["seed"]
    head = opts.get("head",{})
    q = person(head,0)
    from .hairwords import HOLDS, read, restyled
    cut = opts.get("cut","swept")
    locks = opts.get("locks",0)
    plain = dict(swept=dict(length=8,sweep=.85,curl=.22),none=dict(length=0))
    style = dict(plain[cut] if cut in plain else read(cut))
    if "bun" in style: style.update(bun=[0,8,168,5.2],volume=1.28,hairline=-.8,sweep=.55,part=.32)
    own = "hair" not in q
    h = q["hair"] = restyled(restyled(None,q.get("hair",style)),opts.get("hair"))
    if locks and h.get("length",8) and not any(h.get(k) for k in HOLDS):
        layers = [a["hair"] for a in (opts,head) if isinstance(a,dict) and isinstance(a.get("hair"),dict)]
        loose = any(a.get("tie",1) is None for a in layers)
        h["length"] = next((a["length"] for a in layers if loose and "length" in a),10+38*locks)
        if not loose: h["ponytail"] = [0,10,160]
    if own: h["density"] = 1.65*h.get("density",1)
    q.setdefault("skin",opts.get("skin","#b0866c"))
    q.setdefault("male",b.who["sex"])
    q.setdefault("age",b.who["age"])
    q.update(height=b.who["height"]*.01,wear=opts.get("wear","work"),feel={})
    if "head" not in opts:
        q.update(spread=.54,wish=dict(jaw=1.8*opts.get("jaw",0)-.65,open=.45+opts.get("style",0),arch=.4,width=-.8,length=1.15))
    elif "jaw" in opts:
        if isinstance(q.get("wish"),str): q["wish"] = dict(like=q["wish"])
        q.setdefault("wish",{}).setdefault("jaw",1.8*opts["jaw"])
    if "eyes" in opts: q["face"] = dict(q.get("face",{}),eyes=opts["eyes"])
    dye = [int(c.lstrip("#"),16) for c in (color,opts.get("trousers","#263046"),"#b88047","#34201b")]
    w,_ = dressed(q,0,0,dye,np.random.default_rng(seed),seed)
    if "shoes" in opts: w["wear"] = [dict(g,color=opts["shoes"]) if "shoe" in g else g for g in w["wear"]]
    return dye,w["height"],tailor(w,b,1,0 if opts.get("_close") or getattr(Renderer,"draws_pieces",False) else 1,BONES,False,fine=None)


def ways(p):
    """How every joint is turned, and the ground, which is not."""
    return np.concatenate((p.frames,np.eye(3)[None]))


def strands(key,style,color,j):
    """The hair of a person, single hairs up close (0) and fewer, wider ones from further away (1)."""
    return once(sewn,key,style,color)[2][3](j)


SINGLE = 420                                 # dots a metre from where on the single hairs of a head show


class Dressed(Figure):
    """The drawing uses pieces. The hair is joined to the figure only for who measures or exports it."""
    def __init__(self,body,hair,turn,shift,ink,t):
        self.body,self.strands,self.turn,self.shift = body,hair,turn,shift
        self.surface,self.corners = ink,t

    @cached_property
    def tips(self): return self.strands.positions@self.turn.T+self.shift

    @cached_property
    def positions(self): return np.vstack((self.body.positions,self.tips))

    @cached_property
    def normals(self): return np.vstack((self.body.normals,self.strands.out@norm(self.turn).T))

    @property
    def ends(self):
        p,q = self.body.positions,self.strands.bounds()@self.turn.T+self.shift
        return np.minimum(p.min(0),q.min(0)),np.maximum(p.max(0),q.max(0))


def stitches(b,v):
    # Stitches follow the skin at the cuff, rigid pieces follow a joint. The joints come first, then the ground, and the skin from the end.
    joints = np.array(list(b.joints.values()))
    bone = v[:,9].astype(int)
    bone = np.where(bone<0,bone,np.minimum(bone,len(joints)))
    offset = np.ascontiguousarray(v[:,:3]-np.concatenate((joints,[[0,0,0]],b.points[::-1]))[bone],"f4")
    n0 = np.ascontiguousarray(v[:,3:6],"f4")
    limb = np.where(bone<0,b.weights.argmax(1)[-1-bone],bone)
    bone = (bone%(len(joints)+1+len(b.points))).astype("i4")
    index = np.arange(len(v),dtype="i4")
    def carry(p,some=slice(None)):
        """Where joints and skin take the stitches of a pose."""
        spin = np.concatenate((ways(p),(b.skin@p.frames.reshape(-1,9)).reshape(-1,3,3)[::-1])).astype("f4")
        at = np.concatenate((list(p.joints.values()),[[0,0,0]],p.points[::-1])).astype("f8",copy=False)
        take = np.ascontiguousarray(index[some])
        return clay.carried(take,bone,offset,n0,spin,at)
    return carry,limb


def costume(key,style,color):
    """The same stitches and layers at every distance."""
    from .cast.drape import layered, trimmed
    v,_,panels,*_,crown = once(sewn,key,style,color)[2]
    carry,limb = stitches(once(player,key),v)
    layers = [trimmed(parts,v,WEAVE)[::2] for parts in layered(panels)]
    return v,panels,crown,carry,limb,layers


def appearance(key,style,color,fine):
    """Fit the chosen face into the drawing. The cloth keeps its original vertex numbers."""
    from .cast import Neck, kind_of, split
    from .cast.cut import beneath, finer, neckline, seen
    from .hair import EYES, Worn
    from .tress import Ground
    b = once(player,key)
    opts = json.loads(style)
    locks = opts.get("locks",0)
    dye,height,(v,t,panels,hair,play,place,ids,throat,_,crown) = once(sewn,key,style,color)
    _,_,_,carry,limb,layers = once(costume,key,style,color)
    drawn_panels = panels
    # Long hair hangs over the trunk and the shoulders as they are at the moment, folds and all.
    apart = [i for i,k in enumerate(b.joints) if k.startswith(("lowerarm","thumb","index","middle","ring","pinky"))]
    lies = beneath(v,panels,list(b.joints))[0]&~np.isin(limb,apart)
    if fine:
        start,end,first,last = play.cut[-4:]
        play,face,tri,rim = finer(play,b)
        shift = start+len(face)-end
        v = np.vstack((v[:start],face,v[end:]))
        t = np.r_[t[:first],tri,t[last:]+shift*(t[last:]>=end)]
        place = place.copy()
        place[5] += shift
        throat = rim,throat[1]
        drawn_panels = [(a+shift,c+shift,q) if a>=end else (a,c,q) for a,c,q,*_ in panels]
        carry,_ = stitches(b,v)
        lies = np.r_[lies[:start],np.zeros(len(face),bool),lies[end:]]
    some,back,pressed,bound = seen(v,t,drawn_panels)
    t = back[t].astype("u4")
    close = neckline(b,ids,t,([],throat[1]),height,len(bound)>0)
    local = place.copy()
    local[4:] = back[place[4:].astype(int)-1]+1
    neck = Neck(b,v[some],t,ids,back[throat[0]],local,pressed,bound)
    visible,t = neck.v,neck.t
    del neck.v,neck.t
    ink = visible[:,[6,7,8,10,11,12]].copy()
    # A single figure uses the iris and hair finishes directly, without the crowd instance tags.
    kind = ink[:,5]
    separate = getattr(Renderer,"draws_pieces",False)
    if not separate:
        # Keep the moving lips in the numbering of the whole figure, before adding the hair.
        from .head import moving_mouth
        inside = moving_mouth(ink)
        lips = int(place[4])-1-ink[inside,3:5].astype(int)
        ink[inside,3:5] = -1-back[lips]
        kind[inside&(kind<-9)] += 7
    flesh = (kind<-8)&(kind>-9.5)
    ink[flesh,3:5] = (visible[flesh][:,[0,2]]-.37*visible[flesh,1:2])*1000
    ink[:,5] = np.select([(kind<-10.5)&(kind>-12),(kind<-9.5)&(kind>-12),(kind<-9.15)&(kind>-12),flesh],[-3,-4,-2,-1],kind)
    # The whole figure, for all who measure or export it, has the hair of some way off where the close one has a drawing of its own.
    far = 0 if opts.get("_close") and not separate else 1
    hair = once(strands,key,style,color,far)
    for i,c in enumerate(dye):
        mask = ink[:,0]==-1-i
        ink[mask,:3] = pigment(f"#{c:06x}")*ink[mask,1:2]
    if fine: back = np.r_[back[:end],back[end+shift:]]
    drawn = [back[own] for own,_ in layers]
    # Close by, skin, eyes and hair have a drawing of their own, as in a crowd. The whole mesh stays for all who measure or export it.
    parts = []
    if separate:
        real = ink.copy()
        real[:,3:] = visible[:,10:13]
        parts = split(kind_of(visible[:,12]),t,real,visible,np.arange(len(visible)),local)
        parts = [(kind,take,look*np.array([1,1,1,1,place[3],1],"f4") if kind==11 else look,corners) for kind,take,look,corners in parts]
    hem = next((np.unique(back[a:last]) for a,_,panel,*_,last in panels if "length" in panel and panel.get("flare")),()) if opts.get("coat") else ()
    home = place[:3]+[0,0,.01*EYES*place[3]]-b.joints["head"]
    ink.flags.writeable = t.flags.writeable = False
    if hair:
        full = np.vstack((ink,np.column_stack((hair.surface[:,:3],hair.streak,np.full(len(hair.streak),-3,"f4")))))
        all_t = np.concatenate((t,hair.corners+len(visible)))
        full.flags.writeable = all_t.flags.writeable = False
        strength = opts.get("locks",hair.loose)
        ground,at = None,100*(visible[:,:3]-place[:3])/place[3]-[0,0,EYES]
        low,high = (100*edge(0)-[0,0,EYES] for edge in (hair.box.min,hair.box.max))
        if low[2]<-9:
            lies = np.union1d(np.flatnonzero(lies[some]),neck.band)
            within = np.full(len(visible),-1)
            within[lies] = np.arange(len(lies))
            faces = within[t.reshape(-1,3)]
            ground = Ground(at[lies],faces[(faces>=0).all(1)],low,high)
    woven = np.min(ink[:,5])<-32
    def draw(p,tick,actor,past,target=None,air=None):
        R = p.frames[list(b.joints).index("head")]
        eyes = p.joints["head"]+R@home
        if target is not None:
            gaze = R.T@norm(target-eyes)
            actor["feel"].update(right=24*np.clip(gaze[0]*2,-1,1),up=24*np.clip(gaze[2]*2,-1,1))
        delta,dn = play(tick,0,actor)
        pos,n = carry(p,some)
        n[:len(ids)] = p.normals[ids]
        for (own,lie),at,off in zip(layers,drawn,settled(past,tick,key,style,color) if past and panels else ()):
            film = at[:len(off)]
            pos[at],n[at] = (q[0] for q in lie((pos[film]+np.einsum("ijk,ik->ij",ways(p)[limb[own[:len(off)]]],off))[None],n[None,film]))
        close(pos[None],n[None])
        start = back[int(place[4])]
        pos[start:start+len(delta)] += delta@R.T*(.01*place[3])
        n[start:start+len(dn)] += dn@R.T
        pos,n = neck.extend(pos,n)
        C = p.frames[neck.spine.chest]
        neck.pose(pos,n,C,p.joints["spine_03"]-C@b.joints["spine_03"],R,delta*(.01*place[3]))
        mesh = Figure(pos,n,ink,t)
        if hair:
            shift = eyes-R[:,2]*(.01*EYES*place[3])
            R = R.astype("f4")
            chest = "spine_03"
            C = p.frames[list(b.joints).index(chest)]
            below = p.joints[chest]+C@(place[:3]-b.joints[chest])
            gust = (0,0,0)
            if strength and air is not None:
                gust = (np.r_[air,0]*(.015*strength)@R/place[3]).astype("f4")
            turn = R*float(place[3])
            head,below = np.c_[turn,shift],np.c_[C*place[3],below]
            under = ground and (lambda: ground.now((pos[lies[ground.take]]-below[:,3])@below[:,:3]*(100/place[3]**2)-[0,0,EYES]))
            worn = Worn.between(hair,head,below,gust,under=under)
            mesh = Dressed(mesh,worn,turn,shift.astype("f4"),full,all_t)
            if not separate: mesh = Figure(mesh.positions,mesh.normals,full,all_t)
        mesh.pieces = []
        for kind,take,look,corners in parts:
            at = pos[take]
            if kind==11:
                # The renderer goes from an edge to the middle of a strand by the way the strand runs now.
                along = n[take][::2]
                middle,side = (at[::2]+at[1::2])/2,norm(np.cross(along,np.where(abs(along[:,2:])<.95,[0,0,1],[0,1,0])))*look[::2,4:5]
                at = np.stack((middle+side,middle-side),1).reshape(-1,3)
            piece = Figure(at,n[take],look.ravel()[:6*len(look)].reshape(-1,6),corners)
            if look.shape[1]==9: piece.lying = look
            piece.alive = kind
            if kind==21: mesh.clothes = piece,take
            mesh.pieces.append(piece)
        if hair and separate:
            # The hair stays as it was uploaded and is bent on the chip. Whoever draws it takes single hairs where they show.
            mesh.closer = {len(mesh.pieces):(eyes,SINGLE,(once,strands,key,style,color,0))}
            mesh.turned = {len(mesh.pieces):(turn,shift)}
            mesh.pieces.append(worn)
        mesh.marks = {}
        if len(hem): mesh.marks["coat_hem"] = pos[hem[pos[hem,2].argmin()]]
        if hair and locks: mesh.marks["hair_tip"] = worn.tip(turn,shift)
        if woven: mesh.alive = 21
        mesh.head_scale = b.who["height"]/175
        return mesh,eyes
    return draw


class Shown:
    """A shot in which somebody can be looked up at any moment. In another process it is opened again, but only if it is asked.
    What stands in no shot does at all times what it was written down to do. Some shots tell of everybody at once."""
    def __init__(self,shot=None,written=(),call=None,duration=0,together=False):
        self.shot,self.written,self.call,self.duration,self.together = shot,written,call,shot.data["duration"] if shot else duration,together

    def __reduce__(self):
        return Shown,(None,self.written or (self.shot and self.shot.__reduce__()),self.call,self.duration,self.together)

    def moment(self,who,t):
        """For each person the bones, turn and place, and the wind."""
        if self.call:
            made,wind = {who:SimpleNamespace(mesh=SimpleNamespace(call=(*self.call[:2],t,*self.call[3:])),transform=np.eye(3),position=np.zeros(3))},self.call[-1]
        else:
            if not self.shot: self.shot = once(self.written[0],*self.written[1])
            made,wind = self.shot.moment(who,t)
        out = {}
        for k,one in made.items():
            call = one.mesh.call
            M,T,rows,*more = call[0](*call[1:],still=True)
            # The touch of a finger moves no cloth.
            rows = [(w,{a:x for a,x in row.items() if not a.startswith("hold")}) for w,row in rows]
            turn = one.transform/np.linalg.norm(one.transform,axis=0)
            out[k] = (M,T,rows,*more),turn,np.asarray(one.position,float),np.asarray(wind,float)[:2]
        return out


def glimpse(shown,who,i):
    from .cast.drape import KEYS
    return shown.moment(who,min(i/KEYS,shown.duration))


WEAVE = 2


def hung(past,k,key,style,color):
    """What clothes do in one stretch of a shot, as the way of every stitch off the place where skin alone would take it, seen
    from its limb. So it fits at any moment in between. Gives where that is kept, or how a stretch starts at a key if k is
    -1 less that key."""
    from .cast import CODE
    from .cast.drape import KEYS, LONG, OVER, stretch
    shown,who = past
    last = max(1,int(np.ceil(shown.duration*KEYS-1e-6)))
    first,end = (k*LONG,min(last,(k+1)*LONG)) if k>=0 else (-1-k,-1-k)
    early = max(0,first-OVER)
    seen = [q[who] if who in q else None for q in every(partial(glimpse,shown,None if shown.together else who),range(early,end+1))]
    b,(v,panels,crown,carry,limb,layers) = once(player,key),once(costume,key,style,color)
    # Somebody who comes later or leaves sooner stands as he was first or last seen.
    known = [i for i,q in enumerate(seen) if q]
    if not known:
        # He may be there at no key of this stretch, or only between two.
        found = (glimpse(shown,None if shown.together else who,i) for step in (1,1/8,1/32) for i in sorted(np.arange(0,last+step,step),key=lambda i:abs(i-first)))
        seen,known = [next(q[who] for q in found if who in q)]*len(seen),range(len(seen))
    seen = [seen[min(known,key=lambda j:abs(i-j))] for i in range(len(seen))]
    if k>=0:
        name = hashlib.sha256(repr((CODE,HERE,WEAVE,key,style,first-early,end<last)).encode())
        for (M,T,rows,*more),*rest in seen:
            name.update(repr((rows,more)).encode())
            for a in (M,T,*rest): name.update(np.ascontiguousarray(a,"f8"))
        name = name.hexdigest()[:20]
        if (clay.held(name)/"size.npy").exists(): return name
    @cache
    def stood(i):
        bones,turn,place,_ = seen[i-early]
        p = b.flesh(*bones)
        p.points,p.normals,p.frames = p.points@turn.T+place,p.normals@turn.T,turn@p.frames
        p.joints = {k:turn@x+place for k,x in p.joints.items()}
        return p
    def carried(bodies,ids): return map(np.stack,zip(*(carry(p,ids) for p in bodies)))
    fell = stretch(b,v,panels,crown,stood,carried,lambda ids:np.array([seen[i-early][3] for i in ids]),k,last,WEAVE,
                   lambda at:once(hung,past,-1-at,key,style,color))
    if k<0: return [q[2:] for q in fell]
    kept,size = {},[]
    for n,((own,_),(_,_,film,_)) in enumerate(zip(layers,fell)):
        ids = own[:film.shape[1]]
        off = np.empty(film.shape,"f4")
        for i,x in enumerate(film):
            p = stood(first+i)
            off[i] = np.einsum("ikj,ik->ij",ways(p)[limb[ids]],x-carry(p,ids)[0])
        size.append(abs(off).max()/32767)
        kept[f"layer{n}"] = np.rint(off/size[-1]).astype("i2")
    clay.keep(clay.held(name),dict(kept,size=np.array(size)))
    return name


def settled(past,t,key,style,color):
    """How far each layer of cloth lies off the skin at a moment."""
    from .cast.drape import KEYS, LONG
    last = max(1,int(np.ceil(past[0].duration*KEYS-1e-6)))
    t = np.clip(t,0,past[0].duration)
    i = min(int(t*KEYS),last-1)
    ends = i/KEYS,min((i+1)/KEYS,past[0].duration)
    u = np.clip((t-ends[0])/max(1e-9,ends[1]-ends[0]),0,1)
    call = past,i//LONG,key,style,color
    i %= LONG
    for again in range(3):
        # What lay unused for long may be gone, also while it is read.
        folder = clay.held(hung(*call) if again else once(hung,*call))
        try: return [(off[i]*(1-u)+off[i+1]*u)*size for n,size in enumerate(clay.read(folder/"size.npy")) for off in [clay.read(folder/f"layer{n}.npy")]]
        except (OSError,ValueError,EOFError):
            if again==2: raise
            drop(folder)


def head(b,bones):
    """The centre of the eyes and the scale of the actor, without making the clothes."""
    from .cast.cut import socket
    centre,_ = socket(b.who["height"],(b.points[b.ring]*100).mean(0))
    skull = list(b.joints).index("head")
    return bones[0][skull]@(centre*.01)+bones[1][skull],b.who["height"]/175


def casting(settings,seed):
    """Who somebody is and what he wears, as costume() takes it."""
    get = settings.get
    h,hips,build = get("height",1.75),get("hips",1),get("build",1)
    load,coat,locks = get("load_kg",0),get("coat",0),get("locks",0)
    style = settings.copy()
    if "who" not in settings and "physique" not in settings:
        sex = float(get("cut")!="bun" and get("jaw",0)>-.4 and not locks)
        who = dict(age=27,sex=sex,height=100*h,bmi=(19.6+2*sex)*build**1.6,muscle=get("muscle",.35),
                   proportions=.8,shoulder=h*(21+2*sex)*get("shoulders",1),inseam=h*46*get("leg_length",1))
        if hips!=1: who["shift"] = {"thigh"+k:[s*10*(hips-1),0,0] for k,s in SIDE}
        if "waist" in settings: who["waist"] = h*(41+3*sex)*build*settings["waist"]
        style["who"] = who
    # Close trousers that hang clean under a jacket, or under a long coat.
    length = 1 if isinstance(coat,str) else coat
    top = dict(like="work",length=58+40*length,ease=2.4,flare=7*length,folds=.6) if coat else \
          "jacket" if get("tailored") else dict(like="work",ease=.75,sleeve=60,pockets=0,opening=.2,collar=4.5,folds=.5)
    if isinstance(coat,str): top["color"] = coat
    style.setdefault("wear",[dict(like="jeans",ease=.55,folds=.3),top,*(["boots"] if coat else [])])
    if load:
        wear = style["wear"]
        style["wear"] = [*(wear if isinstance(wear,list) else [wear]),dict(like="pack",color="accent")]
    style.setdefault("skin","#b0866c")
    if "head" not in style: style.setdefault("eyes","#57827a")
    who = style.get("who",style.get("physique"))
    key = json.dumps(dict(seed=seed)|(dict(like=who) if isinstance(who,str) else who))
    style = {k:style[k] for k in ("head","hair","cut","skin","wear","eyes","trousers","shoes","locks","jaw","style","coat","_close") if k in style}
    rows = settings.get("do",())
    if any("speech" in d for d in settings.get("verbs",{}).values()): rows = deeds(settings,{})
    if "speech" in settings or any(isinstance(d,dict) and "speech" in d for d in rows):
        style["_close"] = True
    return key,json.dumps(style)


def acted(past,t,settings,seed,color,pos,heading,props,lens,wind,check=None,source=None,company=None):
    """Somebody who does something. Who names no other thing hangs on none, and is only written down. Who does may move it,
    and the next line may ask where it is now, so the bones move at once and the body round them is written down."""
    linked = "rig" not in settings and (source[1] in company.made if source and company and company.made
                                         else handles(deeds(settings,props))[1])
    if check or "rig" in settings or linked:
        if past is ALONE:
            call = perform,None,t,settings,seed,color,pos,heading,{k:copy(v) for k,v in props.items()},lens,wind
            past = Shown(call=call,duration=t),None
        made = act(t,settings,seed,color,pos,heading,props,lens,wind,check,source=source if linked else None,company=company)
        return Later((clad,past,*made),person=True) if type(made) is tuple else made
    call = t,settings,seed,color,pos,heading,{},lens,wind
    if past is ALONE: past = Shown(call=(perform,None,*call),duration=t),None
    return Later((perform,past,*call),person=True)


def perform(past,t,settings,seed,color,pos,heading,props,lens,wind,*,still=False):
    # A standalone clothing sample must not move the props of another sample.
    made = act(t,settings,seed,color,pos,heading,{k:copy(v) for k,v in props.items()},lens,wind)
    return clad(past,*made,still=still) if type(made) is tuple else made


def wanted(beat,settings,h):
    """A beat with the word it goes by read out."""
    return read(beat,VERBS|{k:read(v,height=h) for k,v in settings.get("verbs",{}).items()}) if "like" in beat else beat


def contacts(beats,props,animal=False):
    if not any("contacts" in q for q in beats): return beats
    beats = [q.copy() for q in beats]
    for beat in beats:
        targets = {}
        for joint,point in beat.get("contacts",{}).items():
            if isinstance(point,str):
                name,_,site = point.rpartition(".")
                if name not in props: raise ValueError(f"Give a prop and point such as cup.rim for {joint}")
                obj = props[name]
                spec = sites(obj.mesh)|getattr(obj,"sites",{})
                local = spec.get("edge" if site=="rim" else site)
                if np.shape(local)!=(3,): raise ValueError(f"Give {name} a point called {site} in sites")
                point = obj.position+obj.transform@local
            if not animal and joint not in ("hand_l","hand_r","foot_l","foot_r","seat","gaze","to"):
                raise ValueError(f"Use a hand, foot, seat, gaze or to for {joint}, for example hand_l")
            targets[joint] = point
        if targets:
            if animal: beat["contacts"] = targets
            else: beat.update(targets)
    return beats


def grip_site(name,row,obj):
    given = getattr(obj,"sites",{})
    spec = sites(obj.mesh)|given
    site = row.get("site")
    if site:
        if site=="rim": site = "edge"
        if site not in spec or np.shape(spec[site])!=(3,): raise ValueError(f"Give {name} a {site} point in sites, in local XYZ")
        spec["hold"] = spec[site]
    if pair:=row.get("handles"):
        for (k,_),point in zip(SIDE,pair):
            if point not in spec: raise ValueError(f"Give {name} a {point} point in sites")
            spec["hold"+k] = spec[point]
    elif "hold" in given or site:
        for k in ("hold_l","hold_r"):
            if k not in given: spec.pop(k,None)
    return obj.position,obj.transform,spec


def choose(name,row,site,place,facing,size):
    P,M,spec = site
    side = "both" if spec.get("kg",0)>2*size or spec["rim"]*np.linalg.norm(M[:,1])>.11*size else (
        "left" if facing[:,0]@(P+M@spec.get("hold_l",spec["hold"])-place)>0 else "right")
    handles = [spec["hold"+k] for k,_ in SIDE if "hold"+k in spec] or [spec["hold"]]
    order = sorted(handles,key=lambda v:facing[:,0]@M@v,reverse=True)
    holds = dict(_l=order[0],_r=order[-1])
    scale = np.linalg.norm(M,axis=0)
    across = facing[:,0]@M[:,2]/scale[2]
    bar = abs(across)>.9 and spec["span"]*scale[2]>5*spec["radius"]*scale[1]
    if bar and len(handles)==1 and not row.get("site"):
        offset = np.sign(across)*min(.115*1.75*size/scale[2],.39*spec["span"])
        holds = {k:handles[0]+np.array([0,0,s*offset]) for k,s in SIDE}
    return SimpleNamespace(name=name,site=site,home=site,side=row.get("hand",side),handles=holds,bar=bar,when=None,taken=True)


def variation(seed,pos,heading):
    return .055*np.sin(seed*2.37+pos[0]*3.4+heading*.017)


def phase_at(u,delay):
    return u+delay*np.sin(np.pi*u)**2


def instant(start,end,delay,f):
    if delay and 0<f<1:
        from scipy.optimize import brentq
        f = brentq(lambda u:phase_at(u,delay)-f,0,1)
    return start+(end-start)*f


def along(path,plan,walked,place,heading):
    pose = path.pose(walked,plan["hips"])
    travel = rotate(z=heading)@(pose.origin*plan["height"]/1750)
    return pose,travel,place+travel,heading+pose.heading


def acquisition(at,f,start,end):
    """The last grasp before the weight comes off the support, on the actor's own clock."""
    from scipy.optimize import brentq
    def error(u): return phase_at(u,at(start+u*(end-start))[2]["delay"])-f
    u = brentq(error,max(0,f-.055),min(1,f+.055)) if error(f) else f
    return start+u*(end-start)


def acquire(at,when,join):
    grip,target,d = at(when,gaze=True)
    grip.when = when
    bones,grips = join(when,grip,stance(when,grip,target,wrists=True,**d))[:2]
    b = once(player,d["actor"][0])
    joints = np.matvec(bones[0],b.rest)+bones[1]
    grip.taken = bool(grips) and all(np.linalg.norm(joints[b.hands[k][2][0]]-w)<.0001 for k,w in grips.items())
    return grip


def loose(b,made):
    """Local turns, the root and where the eyes rest. The offsets between joints are fixed."""
    M,T = made[0][:2]
    turn = np.swapaxes(M[b.parent],1,2)@M
    turn[0] = M[0]
    return turn,np.array([M[0]@b.joints["Root"]+T[0],made[3]])


def seam(before,now):
    """The last pose and velocity, limited to the travel seen in the last beat."""
    from scipy.spatial.transform import Rotation
    d = before[-1]
    start = d["end"]
    b = once(player,d["actor"][0])
    seconds = start-d["start"]
    beats = d["beats"]
    if beats and len(beats)>1: seconds *= (beats[-1]["at"]-beats[-2]["at"])/d["span"]
    long = min(.35,seconds,now[-1]["end"]-now[-1]["start"])
    h = min(.0001,.001*long)
    # At zero weight a reach no longer supplies an elbow plane. Take the limit from inside.
    def posed(dt): return loose(b,stance(start-h-dt,*before[:-1],**d))
    turn,at = posed(0)
    def travel(dt):
        M,P = posed(dt)
        return Rotation.from_matrix(turn@M.transpose(0,2,1),assume_valid=True).as_rotvec(),at-P
    rate = []
    for near,far,seen in zip(travel(h),travel(2*h),travel(.25*long)):
        v = (8*near-3*far)*(.5*long/h)
        length = lambda a: np.linalg.norm(a,axis=1,keepdims=True)
        rate.append(v*np.minimum(1,4*length(seen)/np.maximum(1e-12,length(v))))
    first = loose(b,stance(now[-1]["start"],*now[:-1],**now[-1]))[1]
    return turn,at-first,rate


def carried(t,grip,d,made,before,facts,sample):
    """A deed starts in the pose the last ended with. The difference dies away as the new deed goes on."""
    from scipy.spatial.transform import Rotation
    start,end,key = d["start"],d["end"],d["actor"][0]
    long = min(.35,end-start)
    s = (t-start)/long
    if not before or s>=1: return made
    b = once(player,key)
    j,offsets = b.rest,b.offsets
    if "seam" not in facts: facts["seam"] = once(seam,before,sample(start,grip))
    last,gap,rate = facts["seam"]
    still,going = 1-s**3*(10-15*s+6*s*s),s*(1-s*s*(6-8*s+3*s*s))
    turn,at = loose(b,made)
    turned = Rotation.from_matrix(last@turn.transpose(0,2,1),assume_valid=True).as_rotvec()
    turn = Rotation.from_rotvec(still*turned+going*rate[0]).as_matrix()@turn
    at += still*gap+going*rate[1]
    M,P = np.empty_like(turn),np.empty_like(j)
    M[0],P[0] = turn[0],at[0]
    for ids,parents,steps in b.levels:
        outer = M[parents]
        M[ids],P[ids] = outer@turn[ids],P[parents]+np.matvec(outer,steps)
    # Bring the wrist to the grip as the hand closes. Carry every finger from the reachable wrist.
    M0,_,told = made[0][:3]
    for k,(arm,fore,fingers) in b.hands.items() if grip else ():
        hand = fingers[0]
        wrist = made[1].get(k)
        if wrist is None:
            grasp = sum(w*q.get("grasp",0) for w,q in told if "hold"+k in q and "hand"+k in q)
            if not grasp: continue
            wrist = next(q["hand"+k] for _,q in told if "hold"+k in q and "hand"+k in q)
            f = ease(ease(grasp/.99))
            wrist = P[hand]+f*(wrist-P[hand])
            delta = Rotation.from_matrix(M0[fingers]@M[fingers].transpose(0,2,1),assume_valid=True)
            M[fingers] = Rotation.from_rotvec(f*delta.as_rotvec()).as_matrix()@M[fingers]
        else: M[fingers] = M0[fingers]
        P[fore],P[hand] = weight.bent(P[arm],wrist,np.linalg.norm(offsets[fore]),np.linalg.norm(offsets[hand]),P[fore]-P[arm])
        for a,c in ((arm,fore),(fore,hand)): M[a] = spin(between(M[a]@offsets[c],P[c]-P[a]))@M[a]
        for n in fingers[1:]:
            parent = b.parent[n]
            P[n] = P[parent]+M[parent]@offsets[n]
    return ((M,P-(M@j[:,:,None])[:,:,0],*made[0][2:]),*made[1:3],at[-1],*made[4:])


def deeds(settings,props,h=1.75,notice=None,verbs=VERBS):
    verbs = verbs|{k.replace("_"," "):read(v,verbs,height=h,props=props) for k,v in settings.get("verbs",{}).items()}
    if "rig" in settings:
        from .body import PACES
        verbs = {k:dict(approach=1,gait=k) for k in PACES}|verbs
        if "run" not in settings.get("verbs",{}): verbs["run"] = dict(verbs["run"],speed=1.8)
    do = settings.get("do","wait")
    return [read(w,verbs,notice,h,props) for w in ([do] if isinstance(do,str) else do)]


def speech(rows,starts,base):
    """The lips lead the jaw. Sample both from the same keys on either side of a deed change."""
    keys,lead,release = {},set(),set()
    for j,(row,at) in enumerate(zip(rows,starts)):
        if not (said:=row.get("speech")):
            stop = starts[j+1] if j+1<len(starts) else float("inf")
            keys.update((q["at"],q["sound"]) for q in base if at<=q["at"]<stop)
            continue
        if j and not rows[j-1].get("speech"): lead.add(at+said[0]["at"])
        if j+1<len(rows) and not rows[j+1].get("speech"): release.add(at+said[-1]["at"])
        keys.update((at+q["at"],q["sound"]) for q in said)
    # Across a short pause interpolate directly. Never put a rest over a spoken key.
    times = sorted(keys)
    for a,b in zip([None,*times],[*times,None]):
        if a not in release and b not in lead: continue
        stop = 0 if a is None else a+(0 if keys[a]=="rest" else .35)
        start = float("inf") if b is None else max(0,b-(0 if keys[b]=="rest" else .3))
        if stop<=start:
            if a in release: keys.setdefault(stop,"rest")
            if b in lead: keys.setdefault(start,"rest")
    return [dict(at=t,sound=keys[t]) for t in sorted(keys)]


def handles(rows):
    """Which things these deeds can move, and which they only look at or touch."""
    moved,read,held = {},{},None
    for i,row in enumerate(rows):
        name = row.get("thing")
        if name: read.setdefault(name,i)
        if name and moves_prop(row):
            moved[name] = i
            held = name if keeps(row,row.get("beats"),held==name) else None
        elif held:
            moved[held] = i
            if not keeps(row,row.get("beats"),True): held = None
        for q in (row,*row.get("beats",())):
            for v in q.get("contacts",{}).values():
                if isinstance(v,str): read.setdefault(v.rpartition(".")[0],i)
    return moved,read


def keeps(row,beats,held):
    if "release" in row or "transport" in row: return False
    if beats and any("carry" in q or "offer" in q for q in beats): return beats[-1].get("carry")
    return held


GRIP = {"touch","grasp","carry","swing","offer"}
PART = GRIP | {"thing","site","handles","hand","back","transport","release","sip","tilt","turns",
               "at","by","seconds","speed","tired","impaired","route","run","approach","sitting","rungs","flight","gravity","bpm","beat"}
FOOTWORK = PART | {"play","land","big","side","seat","travel","foot_l","foot_r","_walks"}


def moves_prop(row):
    return row.get("transport") or "release" in row or any(q.keys() & GRIP for q in row.get("beats",[row]))


class Props(dict):
    """The unhandled objects of one instant. Read tracks only as they are needed."""
    def __init__(self,names,raw):
        self.names,self.raw = names,raw

    def __iter__(self): return iter(self.names)
    def __contains__(self,k): return k in self.names
    def __len__(self): return len(self.names)
    def __missing__(self,k):
        self[k] = self.raw(k)
        return self[k]


def put(obj,t,point,axes,velocity=None,release=0,fall=0,gravity=0):
    if velocity is not None:
        dt = min(t-release,fall)
        point = point+velocity*dt-[0,0,gravity*.5*dt*dt]
    obj.position,obj.transform,obj.moved,obj.moving = point,axes,True,True


class Hands:
    """Each hold starts where the last left off. Only its owner can release it."""
    def __init__(self):
        self.holds,self.made,self.samples = {},{},{}
        self.moving,self.cast = set(),None

    def sample(self,when):
        if not self.shot: return self.samples[self.time]
        when = min(when,self.shot.data["duration"])
        if when not in self.samples: self.samples[when] = self.shot.cast(when)
        return self.samples[when]

    def pose(self,owner,d,relative,when):
        who,_,at = owner
        items,players = self.sample(when)
        q = d.copy()
        if self.shot and when!=at and who in players:
            opts,_,base,turn = players[who]
            _,_,pos,original = self.samples[at][1][who]
            if relative: q["place"] = d["place"]+np.subtract(base,pos)
            q["heading"] += turn-original
            if not (d["plan"]["route"] or "flight" in d["row"] or "release" in d["row"]):
                q["delay"] = variation(d["actor"][1],base,q["heading"])
            q["actor"] = (*d["actor"][:3],opts)
        items = Props(items,lambda k,raw=items:self.read(raw,k,when,owner))
        for field in ("support","seat"):
            if isinstance(k:=q[field],str):
                p,m,s = grip_site(k,{},items[k])
                q[field] = p+m@s["seat"]
        if q["beats"]: q["beats"] = contacts(q["beats"],items)
        if "contacts" in q["row"]: q["row"] = contacts([q["row"]],items)[0]
        return items,q

    def begin(self,when,owner,hand,d,relative,last):
        holds = self.holds.setdefault(hand.name,[])
        if holds: holds[-1].end = min(holds[-1].end,when)
        carrying = keeps(d["row"],d["beats"],d["held"]==hand.name)
        end = owner[2] if last and carrying else min(d["end"],owner[2])
        hold = SimpleNamespace(start=when,end=end,owner=owner,hand=hand,pose=d,relative=relative,flight=None,now=None)
        holds.append(hold)
        return hold

    def read(self,items,name,when,own=None,*,who=None):
        # Holds are solved in the acting body's frame. Pass a prop between actors in scene coordinates.
        spaces = getattr(items,"spaces",{})
        if own: who = own[0]
        obj = items[name]
        for hold in reversed(self.holds.get(name,())):
            if hold.start>when or hold.owner==own: continue
            hand,d = hold.hand,hold.pose
            at = min(when,hold.end)
            if hold.flight and when>=hold.end: change = hold.flight
            elif at==self.time and hold.now: change = hold.now
            else:
                _,q = self.pose(hold.owner,d,hold.relative,at)
                change = stance(at,hand,None,**q)[2] or hand.site[:2]
            obj = copy(obj)
            put(obj,when,*change)
            source = self.sample(at)[0] if at!=when and hasattr(items,"spaces") else items
            if frame:=getattr(source,"spaces",{}).get(hold.owner[0]):
                R,T = frame
                obj.position,obj.transform = R@obj.position+T,R@obj.transform
            break
        if frame:=spaces.get(who):
            R,T = frame
            obj = copy(obj)
            obj.position,obj.transform = np.linalg.solve(R,obj.position-T),np.linalg.solve(R,obj.transform)
        return obj

    def run(self,actors,order=(),stop=None):
        # Break ties in the order the actors stood at the event, even if one has since left.
        ends = [at for at,_ in order]
        def enqueue(when,i,k,g):
            j = bisect_left(ends,when)
            rank = order[j][1].get(k,i) if j<len(order) else i
            heappush(queue,(when,rank,i,k,g))
        queue = []
        for i,(k,g) in enumerate(actors.items()): enqueue(0.,i,k,g)
        while queue:
            now,_,i,k,g = heappop(queue)
            try:
                when = next(g)
                while when==now: when = next(g)
                enqueue(when,i,k,g)
            except StopIteration as done:
                self.made[k] = done.value
                if stop is not None and k==stop: return

    def apply(self,props,t,names=None):
        for name in self.moving if names is None else names:
            if name in props:
                props[name].moving = True
                obj = self.read(props,name,t)
                if obj is not props[name]: put(props[name],t,obj.position,obj.transform)


def same_part(who,before,now,props,fields=FOOTWORK):
    # A change of footwork can start a new set of landings without ending a hold.
    if isinstance(who,int) and before[1]!=now[1]: return False
    def lines(settings):
        def action(q):
            if fields is FOOTWORK:
                q = wanted(q,settings,settings.get("height",1.75))
                if "contacts" in q: q = q|q["contacts"]
            return {k:v for k,v in q.items() if k in fields}
        return settings.get("tempo",1),[[action(q) for q in (row,*row.get("beats",()))] for row in deeds(settings,props)]
    return lines(before[0])==lines(now[0])


def together(shot,t,props,players,hands,check=None,only=None,steps=None,until=None):
    """Follow the things each actor needs back to the people who moved them.
    For speech, keep today's cast but run its clock up to the requested deed."""
    hands.shot,hands.time,hands.samples[t] = shot,t,(props,players)
    if until is not None: hands.samples[np.inf] = hands.samples[t]
    known = getattr(shot,"targets",None)
    order,since = [],{}
    if known is None:
        known = {k:handles(deeds(v[0],props)) for k,v in players.items()}
        # Work back from each exit to the entrance. A returning name has a new
        # interval, so it cannot take or release something twice.
        later = {k:k for k in players}
        fields = FOOTWORK if steps is not None else PART
        for at,cast,targets in reversed(list(shot.history(t))):
            earlier = {}
            for who,target in targets.items():
                k = later.get(who)
                if k is None or known[k]!=target or not same_part(who,cast[who],players[who],target[1],fields):
                    k = who,at
                    known[k] = target
                earlier[who] = k
            since.update((k,at) for k in set(later.values())-set(earlier.values()))
            order.append((at,{k:i for i,k in enumerate(earlier.values())}))
            later,players = earlier,cast
        order.reverse()
    limits = {}
    if only is not None:
        need = {name for name,i in known[only][1].items() if until is None or i<until} if only in known else {only}
        while need:
            name = need.pop()
            for who,(moved,used) in known.items():
                if who!=only and name in moved and moved[name]>limits.get(who,-1):
                    limits[who] = moved[name]
                    need.update(k for k,i in used.items() if i<=limits[who])
    actors,stamp = {},[]
    for k in known:
        who,at = k if isinstance(k,tuple) else (k,t)
        if steps is None:
            if only is not None and k not in limits and k!=only: continue
            if at<t and not known[k][0]: continue
            if not known[k][1] and k not in since: continue
        items,cast = hands.sample(at)
        settings,seed,pos,heading = cast[who]
        if "rig" in settings: continue
        stamp.append((k,since.get(k),cast[who]))
        landings = steps.setdefault((who,at,since.get(k,-1)),[]) if steps is not None else None
        limit = limits.get(k) if only!=k else None
        if at<t and limit is None and steps is None: limit = max(known[k][0].values())
        if until is not None and at==t: at = np.inf
        actors[k] = sequence(at,settings,seed,None,pos,heading,items,check=check,source=(shot,who),
                             hands=hands,props_only=limit,landings=landings,since=since.get(k,-1),until=until)
    if len(actors)>1 or order: hands.cast = hashlib.sha1(json.dumps(stamp,default=str).encode()).digest()
    hands.run(actors,order,stop=only if until is not None else None)


def timings(shot,t):
    """Read each actor's deed book and landings in the same pass."""
    hands,steps = Hands(),{}
    together(shot,t,*shot.cast(t),hands,steps=steps)
    return hands,steps


def act(t,settings,seed,color,pos,heading,props,lens=None,wind=(0,0),check=None,*,source=None,landings=None,company=None):
    if source:
        hands = company or Hands()
        shot,who = source
        if not hands.made:
            together(shot,t,*shot.cast(t),hands,check)
            hands.apply(props,t)
        made = hands.made[who]
        return (made[0],casting(settings,seed)[1],color,*made[3:7],np.asarray(wind),*made[8:-1],lens)
    hands = Hands()
    hands.shot,hands.time,hands.samples[t] = None,t,(props,{})
    hands.run({None:sequence(t,settings,seed,color,pos,heading,props,lens,wind,check,landings=landings,hands=hands)})
    hands.apply(props,t)
    return hands.made[None]


def sequence(t,settings,seed,color,pos,heading,props,lens=None,wind=(0,0),check=None,*,source=None,landings=None,props_only=None,hands,since=-1,until=None):
    """Resolve named places on the original mesh, in its own units, before moving anything. Moves the props and gives what
    clad() needs for the person. An animal comes whole."""
    notice = {}
    if "rig" in settings:
        from .body import creature
        rows = deeds(settings,props,notice=notice)
        for row in rows:
            if "beats" in row: row["beats"] = contacts(row["beats"],props,True)
            elif "contacts" in row: row.update(contacts([row],props,True)[0])
            if route:=row.pop("route",None):
                if len(route)!=1 or "walk" not in route[0] or "travel" in row:
                    raise ValueError("Give an animal one straight walk per deed, such as walk 3 m or walk back 2 m")
                row["travel"] = route[0]["walk"]
        spec = settings["rig"]
        mesh = creature(json.dumps(dict(like=spec) if isinstance(spec,str) else spec),rows,t,pos,heading,color,settings.get("gravity",9.81),lens,wind,check)
        if notice: mesh.deed["read_as"] = notice
        return mesh
    from .cast.cut import socket
    key,style = casting(settings,seed)
    b = once(player,key)
    h = b.who["height"]*.01
    center,_ = socket(b.who["height"],(b.points[b.ring]*100).mean(0))
    home = center*.01-b.joints["head"]
    size = h/1.75
    hips,age = 1+.42*np.clip((b.who["bmi"]-22)/18,0,1),np.clip((b.who["age"]-45)/40,0,1)
    planted,failed = [],set()
    before = held = missed = chair = None
    actor = key,seed,home,settings
    place,seat,last,start = np.asarray(pos,float),None,None,0.
    relative = True
    steps,book,who = 0,{},None
    if source: shot,who = source
    if source and until is None:
        books = shot.sites.setdefault("deeds",{})
        entry = who,since
        stamp = json.dumps((key,settings,pos,heading,seed,getattr(props,"spaces",{})),default=str),hands.cast
        if entry not in books or books[entry][0]!=stamp: books[entry] = stamp,book
        else: book = books[entry][1]
    if "rows" not in book: book["rows"] = deeds(settings,props,h,notice,UNTIMED),notice
    rows,notice = book["rows"]
    def journey(row,route,kg):
        burden = kg/(kg+.14*b.who["weight"])
        plan = dict(route=route,height=h,stride=1-.41*burden,motion="run" if row.get("run") else "walk",hips=hips)
        return burden,plan,plan_route(plan) if route else None
    def timing(row,path,beats):
        # Count the shortest unassigned gesture. Going forward it can take longer if there is room.
        step = path.starts[-1] if path else 0
        approach = step if "sitting" in row else 0
        span = 1 if approach else beats[-1]["at"] if beats else step or 1.35
        waits = sum(m.seconds for m in path.moves if m.kind=="wait") if path else 0.
        total = approach+row.get("seconds",span if "by" in row else SHORT.get(row.get("play"),span))
        return total,waits,step,approach,span
    def duration(row,total,waits,kg):
        speed = row.get("speed",1)*settings.get("tempo",1)
        strain = age+.64*row.get("tired",0)
        speed /= 1+.24*row.get("impaired",0)+strain*(.72 if "sitting" in row else .24)+.65*kg/b.who["weight"]
        return waits+(total-waits)*np.sqrt(size)/speed
    def deadlines(kg):
        # Count back from each by. Before a change of load or an unknown distance keep the old timing.
        limits,latest = {},None
        first = next((j for j,q in enumerate(rows) if "thing" in q),len(rows))
        for j in reversed(range(len(rows))):
            q = rows[j]
            if "by" in q:
                waits = sum(step.get("wait",0) for step in q.get("route",()))
                latest = q["by"]-max(waits,q.get("release",0))
            elif latest is not None:
                if "seconds" not in q and q.get("play") in SHORT: limits[j] = latest
                inherited = q.get("sitting") and j>first
                if latest<=0 or inherited or q.keys() & {"thing","flight","release","rungs"} or q.get("speed",1)<=0:
                    latest = -np.inf
                    continue
                route = list(q.get("route",()))
                if "approach" in q: route.append(dict(walk=h))
                _,_,path = journey(q,route,kg)
                total,waits,*_ = timing(q,path,q.get("beats"))
                latest -= duration(q,total,waits,kg)
        return limits
    starts,initial_heading = [0.],heading
    for i,row in enumerate(rows):
        owner = who,i,t
        facts = book.setdefault(i,{})
        hold = None
        facing = rotate(z=heading)
        poses(0,len(row.get("beats",())),"person.do")
        for k in ("seconds","by","approach","speed"):
            if k in row: finite(row[k],"person.do."+k)
        name = row.get("thing")
        gravity = row.get("gravity",settings.get("gravity",9.81))
        if gravity<=0: raise ValueError("Give positive gravity, for example 1.62")
        kg = 0
        if held and hands.holds[held.name][-1].owner[0]!=who:
            failed.add(held.name)
            held = None
        name = name or (last if row.get("sitting") else None) or (held.name if held else None)
        beats = row.get("beats")
        # Release, flight and climbing supply their own beats. None starts a pickup.
        lift = None
        if beats and not ("release" in row or "flight" in row or row.get("rungs")):
            lift = next((j for j,q in enumerate(beats[1:],1) if q.get("carry") and
                         beats[j-1].get("grasp") and not beats[j-1].get("carry")),None)
        pickup = lift and beats[lift-1].get("touch") and beats[lift-1]["grasp"]>.99
        if not pickup and (name in failed or not name and failed) and (
                "release" in row or "transport" in row or any(q.get("carry") or q.get("offer") for q in beats or [row])):
            # Leave the time and movement of the empty-handed gesture.
            row = {k:v for k,v in row.items() if k not in ("release","transport","thing","beats","touch","grasp","offer","carry")}
            if beats: row.setdefault("seconds",beats[-1]["at"])
            beats = lift = None
            name = None
        grip = held if held and held.name==name else None
        if grip and pickup:
            pickup = lift = None
            beats = [dict(q,touch=1,grasp=1,carry=1) for q in beats]
        if name:
            if name not in props: raise ValueError(f"Give {name} a name in the scene before the person")
            obj = props[name]
            if moves_prop(row): hands.moving.add(name)
            initial = hands.read(hands.sample(start)[0],name,start,who=who) if start>since and ("approach" in row or row.get("sitting") or row.get("rungs")) else obj
            P,M,spec = grip.site if grip else grip_site(name,row,initial)
            kg = spec.get("kg",0)
            last = name
        route = row.get("route",[])
        # Stand just in front of the seat, with the back behind the hips.
        sitting = row.get("sitting") or i+1<len(rows) and rows[i+1].get("sitting")
        if "approach" in row or row.get("sitting") and name and np.linalg.norm((P+M@spec["seat"]-place)[:2])>.31*h:
            distance,finish = h,0
            if name and ("approach" not in row or row.get("thing")):
                delta = P+M@spec["seat"]-place
                if sitting: delta -= .19*h*norm(M[:,1])
                angle = np.degrees(np.arctan2(delta[0],-delta[1]))
                distance = np.linalg.norm(delta[:2])-(0 if sitting else row["approach"]*size)
                turn = (angle-heading+180)%360-180
                finish = (np.degrees(np.arctan2(M[1,0],M[0,0]))-angle+180)%360-180 if sitting else 0
                route = [dict(turn=turn)] if abs(turn)>.01 else []
            if distance>.001: route = [*route,dict(walk=distance)]
            if abs(finish)>.01: route.append(dict(turn=finish))
        if held and "approach" in row and not sitting:
            name,grip = held.name,held
            obj = props[name]
            P,M,spec = grip.site
            kg = spec.get("kg",0)
        burden,plan,path = journey(row,route,kg)
        if path:
            steps += path.summary["steps"]
            poses(steps,path="person.do")
        if row.get("rungs"):
            if not name or "rungs" not in spec: raise ValueError("Give the ladder sites with rungs, a list of local XYZ centres from the bottom up")
            beats = climb([P+M@v for v in spec["rungs"]],place,facing,h)
        if min(row.get(k,1) for k in ("speed","seconds","flight","release"))<=0:
            raise ValueError("Give positive speed, seconds, flight and release, for example speed=1.2")
        if "flight" in row:
            land = np.array(row.get("land",place),float)
            top = max(place[2],land[2])+row["flight"]
            up,down = np.sqrt(2*(top-np.array([place[2],land[2]]))/gravity)
            air = up+down
            beats = [dict(at=0),dict(at=.31,drop=.1,lean=22),dict(at=.45),
                     dict(at=.45+up,reach_l=[.6,-.23,.48],reach_r=[-.67,-.23,.41]),
                     dict(at=.45+air),dict(at=.61+air,drop=.16,lean=32),dict(at=1.1+air)]
        carrying = [0,-(.38-.12*burden)*size,(.64-.2*burden)*h]
        if "release" in row:
            if not name: raise ValueError("Name a prop or take it first")
            release = row["release"]
            if source and "velocity" not in facts:
                players = hands.sample(start+release)[1]
                now = deeds(players[who][0],props,h) if who in players else []
                facts["velocity"] = now[i].get("velocity",[0,0,0]) if i<len(now) and "release" in now[i] else None
            if facts.get("velocity") is not None: row = dict(row,velocity=facts["velocity"])
            speed_z = row.get("velocity",[0,0,0])[2]
            height = carrying[2]-M[2]@spec["hold"]+(obj.mesh.positions@M[2]).min()
            def fall_time(z): return (speed_z+np.sqrt(speed_z**2+2*gravity*max(0,z)))/gravity
            fall = fall_time(height)
            beats = [dict(at=0,touch=1,grasp=1,carry=1),dict(at=release,touch=1,grasp=1,carry=1),
                     dict(at=release+max(.45,fall),carry=1,lean=8)]
        # Take the strain before the load starts to move. Only retime the gap before lift.
        if burden and lift:
            pause = .39*burden
            beats = beats[:lift]+[dict(q,at=q["at"]+pause) for q in beats[lift-1:]]
            lift += 1
        if beats and any(a["at"]>=b["at"] for a,b in zip(beats,beats[1:])): raise ValueError("Give beats increasing at times in seconds")
        total,waits,step,approach,span = timing(row,path,beats)
        word = row.get("play")
        if word in SHORT and "seconds" not in row and "by" not in row:
            if ("limits",kg) not in book: book["limits",kg] = deadlines(kg)
            full = approach+VERBS[word]["seconds"]
            if start+duration(row,full,waits,kg)<book["limits",kg].get(i,np.inf): total = full
        end = row.get("by",start+duration(row,total,waits,kg))
        if end<=start or span<=0: raise ValueError("Give a positive duration or a later by in seconds")
        if i+1<len(rows): starts.append(end)
        if props_only is None and i+1==until: return starts
        if path:
            # Waits are in seconds. Only movement and any following sit share the change of pace.
            available = end-start-waits
            moving = step-waits
            if available<0 or available==0 and (moving or approach):
                raise ValueError("Leave time for the steps after the waits")
            if moving:
                plan["tempo"] = (total-waits if approach else moving)/available
                path = plan_route(plan)
                step = path.starts[-1]
        delay = 0 if route or "flight" in row or "release" in row else variation(seed,pos,heading)
        if "release" in row:
            span = end-start
            if start+release>np.nextafter(end,np.inf): raise ValueError("Release the prop by the end of the deed")
            launch = min(end,start+release)
            if launch<end: beats[-1]["at"] = span
        if check:
            check.times.update((start,end))
            for beat in beats or (): check.times.add(instant(start,end,delay,beat["at"]/span))
        support = seat
        if "sitting" in row: seat = (name or place+facing@[0,.19*h,.25*h]) if row["sitting"] else None
        following = rows[i+1].get("thing") if i+1<len(rows) else None
        pins = None
        if "play" in row:
            pins = led.support([wanted(q,settings,h) for q in beats] if beats else row,route,seat)
            # Beats fall in the seconds of the shot. Two who hold each other sway to the same side of the room.
            row = row|dict(beat=row.get("beat",start)-start,side="left" if "meet" in row and facing[0,0]<0 else row.get("side","right"))
        d = dict(actor=actor,plan=plan,row=row,name=name,
                 held=held.name if held else None,place=place,heading=heading,support=support,seat=seat,
                 beats=beats,span=span,start=start,end=end,delay=delay,gravity=gravity,burden=burden,kg=kg,pins=pins,
                 carrying=carrying,approach=approach,flight=(land,air) if "flight" in row else None)
        if seat is not None or support is not None: d["chair"] = chair
        def at(when,hand=None,gaze=False):
            hand = hand or grip
            if when<=since: when = float(np.nextafter(since,np.inf))
            items,q = hands.pose(owner,d,relative,when)
            if name and (not hand or hand.when is not None and (when<hand.when or not hand.taken)):
                site = grip_site(name,row,items[name])
                if hand: hand = SimpleNamespace(**(vars(hand)|dict(site=site)))
                else:
                    p,a = q["place"],q["heading"]
                    if pickup and path: _,_,p,a = along(path,plan,min(when-start,step),p,a)
                    hand = choose(name,row,site,p,rotate(z=a),size)
            if row.get("rungs"):
                p,m,s = hand.site
                q["beats"] = climb([p+m@v for v in s["rungs"]],q["place"],rotate(z=q["heading"]),h)
                q["span"] = q["beats"][-1]["at"]
            target = items[following].position if gaze and when>end-.48 and following in items else None
            return hand,target,q

        def join(when,hand,made):
            previous = before
            if start>since and before and when-start<.35 and "seam" not in facts and row.get("thing"):
                target = hands.read(hands.sample(start)[0],row["thing"],start,owner).position
                previous = before[0],target,before[2]
            return carried(when,hand,d,made,previous,facts,at)

        if start>since and name and not pickup and (grip or moves_prop(row)) and (not source or who in hands.sample(start)[1]):
            if "first" not in facts:
                if not grip: facts["first"] = at(start)[0]
                else:
                    hand = copy(grip)
                    if row.get("back"): hand.site = hand.home
                    else:
                        previous = hands.read(hands.sample(start)[0],name,start,who=who)
                        hand.site = previous.position,previous.transform,hand.site[2]
                    facts["first"] = hand
            grip = facts["first"]
            hold = hands.begin(start,owner,grip,d,relative,i==len(rows)-1)
        released = "release" in row and t>=launch
        if released: yield launch
        if released and hold and hands.holds[name][-1] is hold and (not source or facts["velocity"] is not None):
            if "move" not in facts:
                hand,aim,q = at(launch)
                point,axes,v = stance(launch,hand,aim,launch=True,**q)
                rise = point[2]-q["place"][2]+(obj.mesh.positions@axes[2]).min()
                facts["move"] = point,axes,v,launch,fall_time(rise),gravity
            if check: check.times.add(launch+facts["move"][-2])
            hold.end,hold.flight = launch,facts["move"]
        if source and name and row.get("sitting"):
            if "chair" not in facts:
                q = at(end)[2]
                p,a = q["place"],q["heading"]
                if path: _,_,p,a = along(path,plan,step,p,a)
                facts["chair"] = tuple(np.round(rotate(z=a).T@(q["seat"]-p),6))
            d["chair"] = chair = facts["chair"]
        if seat is None: chair = None
        if pickup and name and "when" not in facts:
            facts["when"] = acquisition(at,beats[lift-1]["at"]/span,start,end)
        if pickup and name and check: check.times.add(facts["when"])
        if pickup and name and t>=facts["when"]:
            yield facts["when"]
            if "grip" not in facts:
                if facts["when"]<=since or source and who not in hands.sample(facts["when"])[1]:
                    grip = at(facts["when"])[0]
                    grip.taken,grip.when = False,facts["when"]
                else: grip = acquire(at,facts["when"],join)
                facts["grip"] = grip
            grip = facts["grip"]
            if grip.taken: hold = hands.begin(grip.when,owner,grip,d,relative,i==len(rows)-1)
            (failed.discard if grip.taken else failed.add)(name)
            missed = None if grip.taken else grip
            if missed:
                held = None
                d["beats"] = beats = [dict(q,carry=0) for q in beats]
        def plant(time,leg,gain,foot):
            # First shot instant whose local clock has reached contact.
            when = float(start+time)
            if when-start<time: when = float(np.nextafter(when,np.inf))
            if since<when<=t:
                point = place+facing@foot
                planted.append((when,point))
                if landings is not None: landings.append((when,leg,gain,point))
        if path:
            walked = min(t-start,step)
            for time,leg,gain,foot in treads(plan,walked):
                if time>walked: break
                landing = path.pose(time,plan["hips"])
                plant(time,leg,gain,(landing.origin+rotate(z=landing.heading)@foot)*(.001*size))
        if pins is not None and pins!=1:
            def clock(dt): return span*phase_at(dt/(end-start),delay)
            for time,leg,gain,foot in led.landings(b,row,end-start,seed,pins,clock):
                if time>t-start: break
                plant(time,leg,gain,foot)
        if t<end or i==len(rows)-1 or i==props_only: break
        yield end
        if "end" not in facts: facts["end"] = at(end)
        before = facts["end"]
        grip,_,done = before
        beats = done["beats"]
        if "play" in row:
            way,turned = led.deed(b,row,end-start,end-start,seed,pins,span)[1]["home"]
            place = place+facing@[*way,0]
            heading += turned
        tail = beats[-1] if beats else {}
        if "to" in tail: place,relative = np.asarray(tail["to"]),False
        if "flight" in row: place,relative = land,"land" not in row and relative
        if hold:
            held = grip if keeps(row,beats,d["held"]==name) else None
        if path:
            path = path.moves[-1]
            travel = facing@(path.origin*size*.001)
            place = place+travel
            heading += path.heading
        start = end

    if landings is not None: return book
    if props_only is not None: return
    yield float("inf")
    grip,target,d = at(t,gaze=True)
    made = join(t,grip,stance(t,grip,target,**d))
    bones,grips,moved,eyes_at,samples,state,path,facing,origin = made
    holding = hold and hands.holds[name][-1] is hold and not released
    if holding:
        if t<=hold.end: hold.now = moved or grip.site[:2]
        obj = hands.read(props,name,t,who=who)
    def val(k): return sum(w*q.get(k,0) for w,q in samples)
    from .head import feeling
    reach,grasp = val("touch"),val("grasp")
    effort = min(1,abs(state[4])*.021+kg*grasp/b.who["weight"]*2+val("drop")*3)
    mood = dict(smile=settings.get("smile",.08-.21*effort),brows=settings.get("brow",.12*reach-.33*effort),
                jawOpen=.14*effort,mouthPucker=.42*val("sip"))
    if smirk:=settings.get("smirk"): mood["mouthSmile_L" if smirk>0 else "mouthSmile_R"] = .49*abs(smirk)
    mood.update(feeling(row.get("feel",{})))
    for weight,beat in samples:
        for k,v in feeling(beat.get("feel",{})).items():
            if "feel" not in row: mood[k] = mood.get(k,0)+weight*v
    actor = dict(seed=seed,feel=mood)
    if "mouth" in settings: actor["mouth"] = settings["mouth"]
    if "speech" not in book:
        said = settings.get("speech",())
        last = max((j for j,q in enumerate(rows) if q.get("speech")),default=-1)
        if last>=0:
            # The last line needs its start, and its end if the actor's own keys resume.
            need = min(last+bool(said),len(rows)-1)
            if need>=len(starts):
                # Seek on the same clock without moving the props in this frame.
                ahead = Hands()
                if source:
                    together(shot,t,*hands.samples[t],ahead,only=who,until=need)
                else:
                    ahead.shot,ahead.time,ahead.samples[np.inf] = None,np.inf,hands.samples[t]
                    ahead.run({who:sequence(np.inf,settings,seed,color,pos,initial_heading,props,hands=ahead,until=need)})
                starts = ahead.made[who]
            said = speech(rows,starts,said)
        book["speech"] = said
    if book["speech"]: actor["speech"] = book["speech"]
    # What is drunk from, as it is held now.
    cups = []
    for cup in {r.get("thing") for r in rows[:i+1] if any(q.get("sip") for q in r.get("beats",[]))}:
        if cup not in props: continue
        vessel = hands.read(props,cup,t,who=who)
        if vessel.transform[2,2]>0:
            shape = sites(vessel.mesh)
            spec = shape|getattr(vessel,"sites",{})
            cups.append((vessel.position.copy(),vessel.transform.copy(),spec["rim"]*.89,np.array(spec["opening"],float),shape["bottom"]))
    gripped = grips and holding and (name,obj.mesh,np.array(obj.position,float),np.array(obj.transform,float),grips)
    raised = val("lift") or row.get("rungs") or "flight" in row and .45<span*min(1,(t-start)/(end-start))<.45+air
    deed = dict(start=round(start,4),end=round(end,4),planted=[k for k in b.legs if path.support[k] and not raised])
    if missed and t>=missed.when: deed["missed"] = missed.name
    if notice: deed["read_as"] = notice
    return key,style,color,bones,t,actor,eyes_at,np.asarray(wind),gripped,cups,deed,planted,(facing,origin),lens


def stance(t,grip,target,*,actor,plan,row,name,held,place,heading,support,seat,beats,span,start,end,delay,
           gravity,burden,kg,carrying,approach,flight,pins,wrists=False,chair=None,launch=False):
    key,seed,home,settings = actor
    b = once(player,key)
    h = plan["height"]
    route = plan["route"]
    size = h/1.75
    impairment = row.get("impaired",0)
    u = np.clip((t-start)/(end-start),0,1)
    still = plan_route(dict(route=[dict(wait=1)],height=h))
    course = plan_route(plan) or still
    step = course.starts[-1] if plan["route"] else 0
    walked = np.clip(t-start,0,step)
    if approach:
        f = step/(end-start)
        u = max(0,(u-f)/(1-f))
    path,travel,place,heading = along(course,plan,walked,place,heading)
    facing = rotate(z=heading)
    if "flight" in row:
        land,air = flight
        elapsed = np.clip(span*u-.45,0,air)
        place += (land-place)*(elapsed/air)+[0,0,gravity*.5*elapsed*(air-elapsed)]
    if grip: P,M,spec = grip.site
    if "sitting" in row: beats = [dict(at=0),dict(at=span)]
    if "play" in row:
        phrase = led.deed(b,row,t-start,end-start,seed,pins,span*phase_at(u,delay))
        way,turned = phrase[1]["home"]
        place,heading = place+facing@[*way,0],heading+turned
        facing = rotate(z=heading)
    carry = place+facing@carrying
    if launch: return carry-M@spec["hold"],M,facing@row.get("velocity",[0,0,0])
    if "transport" in row:
        if not name: raise ValueError("Give the object to move, as in move the sofa")
        if row["transport"]: P = P+travel
        beats = [dict(at=a,touch=1,grasp=1) for a in (0,span)]
    if not beats:
        pose = {} if route else row
        # A phrase comes and goes by itself, so what is held beside it is held from start to end.
        beats = [dict(pose,at=0),dict(pose,at=span)] if "play" in row else [dict(at=0),dict(pose,at=.32*span),dict(pose,at=.76*span),dict(at=span)]
    if name and (held==name or beats[0].get("carry")) and not any("touch" in q for q in beats):
        beats = [dict(touch=1,grasp=1,carry=1)|q for q in beats]
    def local(point): return None if point is None else chair or tuple(np.round(facing.T@(point-place),6))
    load = tuple((r["at"]/span,kg*r.get("grasp",0)) for r in beats)
    drop = tuple((r["at"]/span,r.get("drop",0)) for r in beats)
    duration = end-start
    if approach:
        if walked<step: seat,duration = None,step
        else: course,duration = still,duration-step
    motion = once(movement,key,course,duration,local(support),local(seat),load,gravity,row.get("tired",0),row.get("limp",0),drop,impairment)
    state = motion(walked/step if approach and walked<step else u)
    if "sitting" in row and (seat is not None or support is not None):
        amount = 1-state[0] if support is not None else state[0]
        u = .5-np.sin(np.arcsin(np.clip(1-2*amount,-1,1))/3)
    u = phase_at(u,delay)
    beat_time = u*span
    if "release" in row and beat_time>row["release"]:
        # Ease the arm out of the grip even when there is little time to follow through.
        release = row["release"]
        # The beat interpolation already comes to rest. Ease only the departure from the hand.
        f = (beat_time-release)/(span-release)
        beat_time = release+(span-release)*f*f*(2-f)
    samples = goals(beats,beat_time)
    def val(k): return sum(w*q.get(k,0) for w,q in samples)
    def seated(p): return {} if p is None else dict(seat=p,lap=.56,lean=7)
    look = place+facing@[0,-2,.91*h-.41*size*(seat is not None)]
    if "meet" in row: look = np.asarray(row["meet"])+facing@[0,-.35,.29]
    if name and not route and "sitting" not in row and not held and not row.get("rungs"):
        attention = ease(u*5)*ease((1-u)*5)*(1-val("sip"))
        look += attention*(P+M@spec["hold"]-look)
    phase = 1.68*t+seed
    look += facing@[.09*np.sin(phase*.64)+.025*path.lead,0,.06*np.cos(phase)]
    look += facing@[2*np.sin(np.radians(settings.get("look",0))),0,2*np.sin(np.radians(settings.get("nod",0)))]
    if "sitting" in row and (seat is not None or support is not None): look[2] += .41*size*(1-u)*(1 if seat is not None else -1)
    look[2] += val("sip")*.53*size
    base = dict(to=place+[0,0,val("lift")],heading=heading,_path=path,_motion=state,_eyes=home,gaze=look,
                breath=np.sin(phase),lean=.8*np.sin(phase)+row.get("lean",0)*np.sin(np.pi*u),
                tired=row.get("tired",0),limp=row.get("limp",0),run=row.get("run",0),
                gravity=gravity,load=kg*val("grasp")/b.who["weight"])
    if wrists: base["_wrists"] = True
    brace = burden*val("grasp")
    base["breath"] += brace*(2.6*np.sin(4.7*t+seed)-2*val("carry"))
    base["lean"] += brace*(13-16*val("carry"))
    if "play" in row:
        base["_led"] = phrase
        if route: base["_walks"] = 1
    if "flight" in row:
        base["_air"] = 0<elapsed<air
        lift = np.sin(np.pi*elapsed/air)**2
        for k,s in SIDE:
            base["foot"+k] = place+facing@[s*.052*h,lift*.052*h*s,lift*(.064+.03*s)*h]
    state[3] += np.degrees(row.get("aside",0)/(.34*h))*ease(u/.32)*ease((1-u)/.24)
    eyes_at = look.copy()
    if target is not None:
        aim = target-look
        eyes_at += ease(1+(t-end)/.48)*aim
        look += .32*ease(1+(t-end)/.20)*aim
    track = []
    for beat in beats:
        one = seated(support if beat["at"]==0 else seat)
        q = base|one|wanted(beat,settings,h)
        q.pop("like",None)
        q.pop("route",None)
        q.pop("beats",None)
        for k,s in SIDE:
            if "join"+k not in q: continue
            if "meet" not in row: raise ValueError("Give both people the same meet point in metres, for example [0,0,1.2]")
            palm = np.asarray(row["meet"])+facing@q["join"+k]+[0,0,q.get("bob",0)*np.sin(2*np.pi*t*q.get("beat",1))]
            q["hand"+k] = palm+facing@[s*.018,.087,0]
            q.setdefault("elbow"+k,[s,.12,-.35])
            q["fingers"+k],q["edge"+k],q["grip"+k] = [0,-1,0],[0,0,1],"cup"
            q["_align"+k] = facing
        if q.get("grasp"):
            q["drop"] = q.get("drop",0)+burden*(.19-.16*q.get("carry",0))
        track.append(q)
    reach,grasp = val("touch"),val("grasp")
    grips = {}
    moved = None
    if val("offer") and "meet" not in row: raise ValueError("Give the handover point as meet=[x,y,z] in metres")
    if reach or val("swing") or val("offer"):
        if not name: raise ValueError("Give a thing to reach for, as in drink from the cup")
        def bind(eyes,R,chest,active):
            nonlocal moved
            scale = np.linalg.norm(M,axis=0)
            pivot = M@spec["hinge" if val("swing") else "hold"]
            D = rotate(z=val("swing"))@facing@rotate(val("tilt"))@facing.T
            at = anchored(P+pivot,D,pivot) if val("swing") or val("tilt") else np.array(P,float)
            lip = eyes+R@[0,-.092*size,-.068*size]
            rim = M@spec["opening"]+facing[:,1]*spec["rim"]*scale[1]
            at += val("sip")*(lip-D@rim-at)
            at -= facing[:,1]*(.18*size*val("sip")*(1-val("sip")))
            if val("offer"):
                at = carry+val("offer")*(np.asarray(row["meet"])-carry)-D@M@spec["hold"]
            else: at += val("carry")*(carry-D@M@spec["hold"]-at)
            angle = val("turns")*2*np.pi
            at += facing@[.047*np.sin(angle),.047*(1-np.cos(angle)),0]
            moved = at,D@M
            for suffix,s in SIDE:
                if grip.side not in ("both","left" if s>0 else "right"):
                    for _,q in active:
                        if q.get("touch"): q.setdefault("reach"+suffix,[s*(.15+.36*burden),.12+.27*burden,-.91])
                    continue
                handle = grip.handles[suffix]
                center = at+D@M@handle
                radius = spec["radius"]*scale[1]
                orient = D@facing@rotate(z=-s*57*val("sip"))
                # Wrap over a transverse bar. The index finger runs along its axis.
                if grip.bar: orient = D@facing@rotate(y=-s*90)
                # Come round the side of the handle. A straight line from the lap cuts through the cup.
                wrist = center+orient@[s*(radius+(.021+.15*(1-reach))*size),.105*size,.09*size*(1-reach)]
                surface = partial(bar,center,radius,orient)
                if grasp>.99: grips[suffix] = wrist
                for _,q in active:
                    if q.get("touch"):
                        q["hand"+suffix] = wrist
                        q.setdefault("elbow"+suffix,[s*.32,.18,-1])
                        q["fingers"+suffix] = -chest.T@orient[:,1]
                        q["edge"+suffix] = chest.T@orient[:,2]
                        q["hold"+suffix] = surface
                        q["grip"+suffix] = [.12+grasp*max(.23,.88-25*radius/size)]+[.12+.88*grasp]*4
        for q in track: q["_bind"] = bind
    # The body reads its own clock for breathing and small gestures.
    for q in track: q["at"] = t+(q["at"]-beat_time)
    bones = b.stand(t,do=track,turn=settings.get("pose"))
    # The pelvis can lead the body independently of the route. Its unweighted root goes with it.
    M,T = bones[:2]
    T[0] = T[1]+(M[1]-M[0])@b.joints["pelvis"]
    return bones,grips,moved,eyes_at,samples,state,path,facing,base["to"]


def bar(center,radius,axes,points):
    """How far points are from a round bar."""
    return np.linalg.norm((points-center)@axes[:,:2],axis=1)-radius


def surface(position,M,radius,opening,bottom):
    """Slice the finite cup horizontally. Where the slice meets the bottom its edge is a chord."""
    a = np.linspace(0,2*np.pi,65)
    ring = radius*np.column_stack((np.cos(a),np.sin(a)))@M[:,:2].T
    top = position+M@opening
    z = min(-.25*radius*M[2,2],ring[:,2].min()-.001)
    gap = z+(opening[2]-bottom)*M[2,2]-ring[:,2]
    cut = gap.min()<0
    if cut:
        if gap.max()<=0: return
        # Start outside the slice so the surviving arc is continuous across the rim seam.
        start = gap[:-1].argmin()
        order = (start+np.arange(len(ring)))%(len(ring)-1)
        gap,ring = gap[order],ring[order]
        i = np.flatnonzero((gap[:-1]>0)!=(gap[1:]>0))
        ends = ring[i]+np.diff(ring,axis=0)[i]*(gap[i]/(gap[i]-gap[i+1]))[:,None]
        ring = np.vstack((ends[0],ring[gap>0],ends[1],ends[0]))
    edge = top+ring+(z-ring[:,2:])*M[:,2]/M[2,2]
    centre = edge[:-1].mean(0) if cut else top+z*M[:,2]/M[2,2]
    return np.stack((np.broadcast_to(centre,edge.shape),edge))


def clad(past,key,style,color,bones,t,actor,look,wind,gripped,cups,deed,planted,origin_frame,fine,still=False):
    """The body and the clothes of somebody whose bones stand already."""
    if still: return head(once(player,key),bones) if still=="head" else bones
    b,dress = once(player,key),once(appearance,key,style,color,fine)
    p = b.flesh(*bones)
    report = {}
    if gripped:
        name,mesh,position,transform,grips = gripped
        obj = SimpleNamespace(mesh=mesh,position=position,transform=transform)
    for k,wrist in grips.items() if gripped else ():
        # The curl stops at the straight grip. Fit the soft pads to the bends of the real handle.
        pads = [np.flatnonzero(p.weights[:,list(b.joints).index(f+"_03"+k)]>.5) for f in ("thumb","index","middle","ring","pinky")]
        ids = np.concatenate(pads)
        if not len(ids): continue
        d,n = contact(obj,p.points[ids])
        p.points[ids] += n*np.clip(.0003-d,0,.008)[:,None]
        d,_ = contact(obj,p.points[ids])
        near = [round(float(v.min()*1000),2) for v in np.split(d,np.cumsum(list(map(len,pads)))[:-1]) if len(v)]
        error = float(np.linalg.norm(p.joints["hand"+k]-wrist))
        report["left" if k=="_l" else "right"] = dict(prop=name,phase="hold",held=error<.001,
            target_m=wrist.round(6).tolist(),error_m=round(error,6),pads_mm=near)
    if report:
        from .clay import normals
        p.normals = normals(p.points,p.triangles)
    mesh,eyes = dress(p,t,actor,past,look,wind)
    # Intersect a horizontal plane with the inside of the moving rim. Overflow lowers the plane.
    for cup in cups:
        water = surface(*cup)
        if water is None: continue
        liquid = Sculpt()
        liquid.parts.append((mesh.positions,mesh.normals,mesh.surface,mesh.corners))
        liquid.patch(water,pigment("#492313"),0,loop=True)
        whole = Figure(*liquid.shared())
        whole.__dict__.update({k:v for k,v in mesh.__dict__.items() if k not in whole.__dict__})
        if mesh.pieces: whole.pieces = [*mesh.pieces,Figure(*liquid.parts[1])]
        mesh = whole
    mesh.joints = p.joints|getattr(mesh,"marks",{})|dict(eyes=eyes)
    mesh.frames = dict(zip(p.joints,p.frames),eyes=p.frames[list(p.joints).index("head")])
    for k,s in SIDE:
        sole = b.feet & (b.points[:,0]*s>0)
        for label,sign in (("heel",1),("toe",-1)):
            edge = np.flatnonzero(sole & ((b.points[:,1]-b.joints[("foot" if sign>0 else "ball")+k][1])*sign>0))
            if len(edge): mesh.joints[label+k] = p.points[edge[b.points[edge,2].argmin()]]
    mesh.origin_frame = origin_frame
    mesh.deed,mesh.grasps = deed,report
    mesh.prints = [p for _,p in planted]
    mesh.print_times = [at for at,_ in planted]
    return mesh
