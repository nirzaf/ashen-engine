"""Rest meshes shared by all moves of a sculpture."""
from functools import lru_cache, partial
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .. import clay, body, doing, head as faces, face as features, hair, haircut, hairwords, human, led, sculpt, steps, tress
from ..crew import once
from ..once import lasting
from ..sculpt import Figure, rotate, norm
from .people import PEOPLE, PATTERN, row, person, garment
from ..hair import hanging, natural
from ..hairwords import styled
from ..matter import recipe
from .cut import cloth, neckline, seen, tailor, threads
from .neck import Neck, Spine
from . import drape


def locks(p,scale=1):
    """Keep the outline of the mass of strands. Individual ribbons vanish when clustered."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .. import cloth
    p = p/scale
    lo = p.min(0)-4
    grid = np.zeros(np.ceil(p.max(0)-lo+5).astype(int))
    np.add.at(grid,tuple((p-lo).round().astype(int).T),1)
    field = gaussian_filter(grid,.84)
    q,f = cloth.surface_nets(lambda x: 1.35-map_coordinates(field,(x-lo).T,order=1),lo,lo+grid.shape,1.2)
    t = cloth.triangles(f)
    return q*scale,clay.normals(q,t),np.ones((len(q),6)),t.ravel()


def cluster(p,n,c,cell):
    """Keep one vertex per cell, on the surface, with the average normal. Never join different parts."""
    grid = p/cell+[0,.5,.5]
    if np.max(cell)>11.5:
        # Put a cell boundary through each shin and forearm. A limb inside one cell becomes a line.
        x,y,z = p.T
        legs = z<98
        arms = (np.abs(x)>18)&(z>60)&(z<140)
        axis = np.where(arms,np.interp(z,[80,107,135],[31,25,17]),8)
        grid[:,0] = np.where(arms|legs,np.sign(x)*(1+(np.abs(x)>axis)+arms*2),grid[:,0])
        grid[:,1] = (y-1)/16
        grid[:,2] = np.where(z>140,7+(z-140)/10,(z+16)/22.3)
    x,y,z = np.floor(grid).astype('i8').T
    _,first,k = np.unique((x*1000003+y)*1000003+z,return_index=True,return_inverse=True)
    a,b,d = k[c.reshape(-1,3)].T
    t = np.stack((a,b,d),1)[(a!=b)&(a!=d)&(b!=d)]
    # Front and back of a fold can land on the same three points.
    r,s,u = np.sort(t,axis=1).T
    t = t[np.unique((r*len(first)+s)*len(first)+u,return_index=True)[1]]
    used,order = np.unique(t.ravel(),return_inverse=True)
    many = np.bincount(k)[:,None]
    mean = lambda q: np.stack([np.bincount(k,w) for w in q.T],1)/many
    q = mean(p)
    dist = ((p-q[k])**2).sum(1)
    near = np.full(len(q),np.inf)
    np.minimum.at(near,k,dist)
    take = near[k]==dist
    first[k[take]] = np.flatnonzero(take)
    normals = norm(mean(n)[used])
    zero = ~normals.any(1)
    normals[zero] = n[first[used[zero]]]
    return first[used],normals,order.astype("u4")


DOTS = (3.86,8.1,17.)


def cells(p,dot):
    x,y,z = p.T
    face = (z>144)&(y<-3)&(np.abs(x)<8)
    hand = (np.abs(x)>17)&(z<126)
    return dot/np.where(face,4 if dot<4 else 1.6,np.where(hand,1.78 if dot<4 else 1.3,1))[:,None]


def resolved(q,seed):
    seed = q.get("seed",q.get("body",{}).get("seed",seed))
    rng = np.random.default_rng([seed,41])
    given = q.get("body",{})
    if "like" in given: given = row(given,body.PEOPLE)
    for curl in q.get("grip",{}).values():
        if isinstance(curl,str) and curl not in body.GRIP: raise ValueError("Give five finger curls or try "+", ".join(body.GRIP))
    male = given.get("sex",q.get("sex",given.get("male",q.get("male",float(rng.beta(.32,.32))))))
    age = given.get("age",q.get("age",rng.uniform(18,80)))
    if isinstance(age,list):
        if age[1]<age[0]: raise ValueError("Give age from young to old, such as [60,85]")
        age = rng.uniform(*age)
    weight = given.get("weight",q.get("weight"))
    kg = weight if isinstance(weight,(int,float)) and weight>2 else None
    size = dict(seed=seed,age=age,sex=male)
    if "height" in q: size["height"] = q["height"]*100
    if "ancestry" in q: size["ancestry"] = q["ancestry"]
    size.update({k:v for k,v in given.items() if k in body.PHYSIQUE["properties"] and k not in ("arms","legs","muscle","waist")})
    if kg: size["weight"] = kg
    size["seed"] = seed
    if len(size.get("ancestry",[1]*3))!=3: raise ValueError("Give three ancestry shares such as [1,1,1]")
    if given.get("waist",0)>3: size["waist"] = given["waist"]
    size,_ = body.sample(size)
    bmi = np.interp(age,[2,10,18,45,85],[16,17,22,25,24])
    build = given.get("build",q.get("build",1+rng.normal(0,.105)))
    waist = given.get("waist",q.get("waist",build))
    if waist>3: waist = build
    if kg or "bmi" in given: build = waist = (size["bmi"]/bmi)**.42
    w = dict(q,seed=seed,height=size["height"]/100,age=age,male=male,build=build,waist=waist)
    if kg: w.pop("weight",None)
    skin,hair = w.get("skin",{}),w.get("hair",{})
    w["skin"] = dict(color=skin) if isinstance(skin,str) else skin.copy()
    w["hair"] = styled(hair)
    w["hair"].setdefault("length",round(rng.uniform(2,12+27*(1-male)),1))
    w["hair"].setdefault("curl",round(rng.uniform(0,1),2))
    if "eyes" not in w.get("face",{}):
        iris = rng.choice(["#352624","#49322b","#573d2d","#654f39","#596052","#536673"],p=[.29,.23,.18,.11,.09,.1])
        w["face"] = dict(w.get("face",{}),eyes=iris)
    features.identity(w)
    measures = w["body"]
    if not kg and "bmi" not in given:
        size["weight"] = bmi*w["height"]**2*(w["build"]*w["waist"])**.84
    size.pop("bmi")
    size.update(arms=measures["arms"],muscle=float(np.clip(measures["muscle"],0,1)))
    size.setdefault("shoulder",size["height"]*.21*measures["shoulders"])
    size.setdefault("inseam",size["height"]*np.interp(age,[2,10,18],[.34,.43,.46])*measures["legs"])
    size.setdefault("shift",{f"thigh_{k}":[s*10*(measures["hips"]-1),0,0] for k,s in SIDES})
    if "missing" in w: size["missing"] = [BONES.get(k,k) for k in w["missing"]]
    w["body"] = measures | {k:v for k,v in size.items() if k not in ("age","seed","height","sex")}
    return w


SIDES = (("l",1),("r",-1))
BONES = dict(body="pelvis",**{"body.1":"spine_03"},chest="spine_03",waist="spine_01",neck="neck_01")
for side,s in SIDES:
    for name,joint in zip("arm arm.1 arm.2 shoulder elbow hand leg leg.1 leg.2 knee foot".split(),
                          "upperarm lowerarm hand upperarm lowerarm hand thigh calf foot calf foot".split()):
        BONES[("left_" if s>0 else "right_")+name] = joint+"_"+side


@lru_cache(maxsize=256)
def one(text,seed): return json.dumps(resolved(json.loads(text),seed))


def dressed(value,index,base,dyes,rng,seed):
    q = person(value,index)
    # A full street is many of the same few people.
    w = json.loads(one(json.dumps(q),q.get("seed",q.get("body",{}).get("seed",seed))))
    w.setdefault("wear",PEOPLE[base]["wear"])
    for i,k in enumerate(("color","trousers","accent","hair")):
        c = w["hair"].pop("color",None) if k=="hair" else w.pop(k,None)
        if c: dyes[i] = int((rng.choice(c) if isinstance(c,list) else c)[1:],16)
    ink = (np.array([int(dyes[3])>>k&255 for k in (16,8,0)])/255)**2.2
    w["hair"].update(ink=ink.tolist(),tone=(natural(ink)+(np.array([.38,.36,.33])-natural(ink))*w["hair"]["grey"]).tolist())
    dyes[3] = int.from_bytes((255*np.clip(w["hair"]["tone"],0,1)**(1/2.2)).astype("u1").tobytes(),"big")
    wear = w["wear"]
    w["wear"] = [garment(g) for g in (wear if isinstance(wear,list) else [wear])]
    # What hangs open is worn over something, unless it says it is worn bare.
    tops = [g for g in w["wear"] if "length" in g and "span" not in g and g.get("top",140)>=135]
    if not any(g.get("bare") or g.get("opening",0)<2.5 for g in tops): w["wear"].insert(0,PATTERN["tee"]|(dict(color="#d9d4c8") if tops else {}))
    if not any("legs" in g or not g.get("opening") and "span" not in g and "panels" not in g and g.get("top",140)-g.get("length",0)<75 for g in w["wear"]): w["wear"].append(PATTERN["jeans"])
    w["wear"].extend(garment(g) for g in w.pop("carry",[]))
    if not any("shoe" in g for g in w["wear"]): w["wear"].append(PATTERN["shoes"])
    return w,w["height"]/1.69


def plays(w,move):
    """The word of weight.py for a move. Who walks or only holds a pose has none."""
    if move in ("walk","run") or w.get("pose") and move=="idle": return
    if move in (*doing.WORDS,*doing.DANCES,"dance","sit","rise"): return move
    raise ValueError(f'Unknown crowd action "{move}". Try walk, run, sit, wave, nod or dance')


def performance(b,w,move,u,pace=None,phrase=None,flesh=True):
    """Direct the measured joints. The body sets contact, balance and finger bends. `pace` has the seconds and metres of two steps.
    `phrase` gives the pose of weight.py on a seat, and how far somebody walks under it.
    Without `flesh` it is only how the bones turn and move."""
    a = 2*np.pi*u
    walk = move in ("walk","run")
    turn = dict(spine_03=[w.get("posture",0)+w.get("load",0)*.18+6*w.get("hurry",0),0,0],
                head=[-3*w.get("mood",0),0,0] if phrase else [3*np.cos(a)-3*w.get("mood",0),0,4*np.sin(a)])
    aim,grip,held = {},w.get("grip",{}).copy(),{}
    for side,d in SIDES:
        arm = "upperarm_"+side
        turn[arm] = [0,-d*(2+min(8,max([0]+[g.get("flare",0)*.55 for g in w["wear"]]))),0]
        for g in w["wear"]:
            if BONES.get(g.get("on"),g.get("on"))!="hand_"+side: continue
            curl = g.get("grip",0)
            if "grip" in g: grip.setdefault(side,"phone" if curl<0 else [curl]*5)
            if "grip" in g and "shape" in g: held["_"+side] = g
            if g.get("reading"): turn["head"] = [24,0,d*8]
            if "hold" in g: aim[side] = [(d*x,-y,z) for x,y,z in g["hold"]]+[(0,0,1)]
            elif g.get("reading"): aim[side] = [(d*.18,-.55,-1),(-d*.54,-1,1.15),(-d*.27,-.46,.85),(-d,0,0)]
            else: aim[side] = [(d*.32,0,-1),(d*.07,-.08,-1),(0,0,-1),(0,-1,0)]
    track,goal = w.get("pose",{}),dict(run=1,lean=9) if move=="run" else {}
    if walk and pace: goal.update(period=pace[0],_stride=pace[1])
    if isinstance(track,list):
        from ..bones import between_poses
        first,last,h = between_poses(track,u*track[-1]["at"])
        def blend(x,y):
            if isinstance(x,dict) and isinstance(y,dict):
                return {k:v for k in x|y if (v:=blend(x.get(k),y.get(k))) is not None}
            # A missing turn is zero. A missing target leaves the limb to the move.
            if isinstance(x,dict) or isinstance(y,dict): return x if h<.5 else y
            return (1-h)*np.asarray(0 if x is None else x)+h*np.asarray(0 if y is None else y)
        track = blend(first["pose"],last["pose"]) if last else first["pose"]
    if move=="sit":
        for g in w["wear"]:
            if "support" not in g: continue
            width,depth,height = g["scale"]
            top = np.asarray(g["offset"])*.01+[0,0,height]
            if g["support"]=="seat":
                goal.update(seat=top,seat_half=[width/2,depth/2])
            elif g["support"]=="feet":
                goal["lap"] = .72
                for side,d in SIDES:
                    # Place the middle of the sole over each half of the footrest.
                    heel = b.joints["foot_"+side]
                    sole = b.soles["_"+side][:,1]
                    goal["foot_"+side] = top+[d*width/4,heel[1]-(sole.min()+sole.max())/2,0]
    for name,v in track.items():
        k = BONES.get(name,name)
        if k not in b.joints: raise ValueError(f"No joint called {name}. Use a bone from describe body such as hand_l")
        if isinstance(v,dict) and "at" in v and k[:5] in ("pelvi","thigh","calf_","foot_"):
            # A seat or a foothold is a place in the world, and the joints between work it out.
            goal["seat" if k[0]=="p" else "foot"+k[-2:]] = np.array(v["at"])*.01
        elif isinstance(v,dict) and "at" in v and k.startswith(("hand_","upperarm_","lowerarm_")):
            goal["hand"+k[-2:]],goal["fingers"+k[-2:]] = np.array(v["at"])*.01,v.get("fingers",[0,-1,0])
        elif isinstance(v,dict) and ("at" in v or "offset" in v):
            target = np.array(v["at"])*.01-b.joints[k] if "at" in v else np.array(v["offset"])
            d = 1 if k.endswith("_l") else -1
            aim[k[-1]] = [target+[.12*d,.18,-.2],target-[.12*d,.18,-.2],v.get("fingers",[0,-1,0]),[0,0,1]]
        else: turn[k] = v.get("turn",[0]*3) if isinstance(v,dict) else v
    for side,_ in SIDES:
        if "hand_"+side in goal: turn.pop("upperarm_"+side,None)
        if move=="sit" and "seat" in goal:
            for bone in ("thigh_","calf_","foot_"): turn.pop(bone+side,None)
    if phrase:
        # The hips of who sits are over the place, as high as the knees where there is no seat.
        behind = .36*led.leg(b)
        seat = np.asarray(goal.get("seat",[0,0,b.joints["calf_l"][2]-.041*b.who["height"]*.01])) if move=="sit" else None
        q,walks = phrase(None if seat is None else (seat[2],behind))
        (x,y),face = q["home"]
        if seat is not None: x,y = x+seat[0],y+seat[1]-behind
        goal.update(_led=(1,q),_walks=walks,to=[x,y,0],heading=face)
    if not flesh: return b.stand(u,walk=walk,turn=turn,aim=aim,grip=grip,do=goal)[:2]
    f = b.pose(u,walk=walk,turn=turn,aim=aim,grip=grip,do=goal or None)
    for k,g in held.items():
        # Bring the finger pads onto the prop in its own moving frame.
        from ..direct import primitive
        points = primitive(g["shape"],0,None,g.get("tube",.06)).positions*g.get("scale",1)
        box = dict(center=(points.max(0)+points.min(0))*.5,half=np.ptp(points,axis=0)*.5)
        j = b.joints
        palm = f.frames[list(j).index("hand"+k)]@body.frame(j["hand"+k]-j["middle_01"+k],j["index_01"+k]-j["pinky_01"+k])
        center = f.joints["hand"+k]+palm@(np.asarray(g.get("offset",[0]*3))*.01)
        axes = palm@rotate(*g.get("turn",[0]*3))
        body.clear(b,f.points,[(1,{"hold"+k:lambda p:body.gap(box,(p-center)@axes),"touch":1,"grasp":1})])
    for v in track.values():
        if isinstance(v,dict) and "move" in v:
            delta = np.asarray(v["move"])*.01
            f.points += delta
            for joint in f.joints.values(): joint += delta
    return f


CODE = hashlib.sha1(b"".join(f.read_bytes() for f in (*sorted(Path(__file__).parent.glob("*.py")),*(Path(m.__file__) for m in (body,steps,doing,led,doing.phrases,doing.weight,faces,features,hair,haircut,hairwords,tress,human,clay,sculpt))))
                    +drape.KEY.encode()).hexdigest()


def figure(w,pixels,**more):
    q = {k:v for k,v in w["body"].items() if k in body.PHYSIQUE["properties"] and k!="legs"}     # legs is a length here and extra feet there
    b = body.body(dict(q,age=w["age"],seed=w["seed"],height=w["height"]*100,sex=w["male"],**more),pixels=pixels)
    b.neck = Spine(b)
    return b


def kept(what,names,make):
    """Arrays that hang on nothing but what. They stay on this Mac, so the next run has them too."""
    folder = clay.held(hashlib.sha1((CODE+repr(what)).encode()).hexdigest()[:20])
    try: return [clay.read(folder/(k+".npy")) for k in names]
    except (OSError,ValueError,EOFError): made = make()
    clay.keep(folder,dict(zip(names,made)))
    return made


def gait(key):
    """For a style and a move: seconds from one step to the next, seconds of the whole move, metres from print to print."""
    w,move = json.loads(key[0]),key[1]
    actions,track = w.get("moves"),w.get("pose")
    beat = (1+.06*np.sin(w["seed"])+.002*(w["age"]-35))*np.exp(-.2*w.get("hurry",0))/w.get("rhythm",1)
    word = plays(w,move)
    period = dict(walk=beat,run=.66*beat).get(move,3.2) if not word else doing.rounds(word,w["seed"])[0]*(1 if word in ("idle","sit","dance",*doing.DANCES) else beat)
    if isinstance(track,list): period = track[-1]["at"]
    if actions: period = max((q.get("to",0) for q in actions if isinstance(q,dict)),default=0)
    if period<=0: raise ValueError("End the pose or move after zero, for instance at 2 seconds")
    stride = 2*w.get("step",0)
    if not stride and (actions or move in ("walk","run")):
        stride = kept(("stride",key[0]),"m",lambda:[tread(w)])[0][0]*(1.57 if move=="run" else 1)
    return float(beat),float(period),stride


def tread(w):
    # During flat contact the sole moves back exactly as fast as the person travels.
    foot = figure(w,125,missing=[])
    heel = foot.weights[:,list(foot.joints).index("foot_l")].argmax()
    a,b = (np.float32(foot.pose(u,walk=True).points[heel,1]) for u in (.2,.4))
    return np.array([b-a],float)*5


def plainly(w,pace):
    """Somebody whose hair takes its dye from the instance, so many share what is made."""
    if "ink" in w["hair"]: w = dict(w,hair={k:v for k,v in w["hair"].items() if k!="ink"}|dict(tone=[.055,.037,.029]),step=pace[2]*.5)
    return w


class Loop:
    """One person's move, made as finely as it is seen, with its seconds and its step."""
    def __init__(self,style,move,pace):
        w = json.loads(style)
        self.own = style,move,pace
        self.period,self.step = pace[1],pace[2] if move in ("walk","run") and not w.get("moves") else 0
        self.alone = bool(w.get("moves") or any(k in w for k in ("mouth","feel","speech","look","together")) or any("sculpture" in q for q in w["wear"]))
        self.far = json.dumps(plainly(w,pace)),move,pace
        if w.get("moves"): self.route = route(w["moves"],pace)

    def key(self,j,head,seed=None,first=0):
        """What level() needs. Far away people who dress alike ask for the same."""
        far = j>=1 and head>=2 and not self.alone
        if far and j>=2: head = 2
        return (*(self.far if far else self.own),int(j),int(head),None if far or seed is None else int(seed),far,first)

    def __call__(self,*seen,ready=None):
        key = self.key(*seen)
        return ready[key] if ready and key in ready else once(level,key)


def levels(keys):
    """Two sizes can share the cut and the walk. Do neither fit until a kept size is missing."""
    if len(keys)==1: return (level(keys[0]),)
    both = lru_cache(maxsize=1)(partial(posed,*keys[0],True))
    return tuple(level(key,both) for key in keys)


def level(key,both=None):
    """A figure for each key of a move. The first carries what stays awake in between."""
    if not key[6]: return once(near,*key)
    # A material's number is this process's own, so what was kept hangs on it.
    w = json.loads(key[0])
    made = [cloth(q|part).get("surface") for q in w["wear"] for part in ({},*q.get("panels",()))]+[w["skin"].get("made")]
    def pack():
        j = key[3]
        p,n,s,t = both()[j-2] if both else posed(*key)
        size = np.abs(p).max()/32767
        return np.rint(p/size).astype("i2"),size,np.rint(n*127).astype("i1"),s,t.astype("u2" if len(s)<2**16 else "u4")
    p,size,n,s,t = kept((key,[recipe(q) for q in made if q]),"pznst",pack)
    t = t.astype("u4")
    return [Figure(a*np.float32(size),b/np.float32(127),s,t) for a,b in zip(p,n)]


class Awake:
    """What goes on in a person between two keys: the face, the turn of the head and the eyes on a page."""
    def __init__(self,person,play,chest,v,back,heads,place,neck,screen,head,bend):
        self.person,self.play,self.heads,self.place,self.head = person,play,heads,place,head
        target = back[int(place[4]):int(place[5])]
        cuts = np.r_[0,np.flatnonzero(np.diff(target)!=1)+1,len(target)]
        self.runs = [(slice(int(a),int(b)),int(target[a])) for a,b in zip(cuts,cuts[1:])]
        self.page = back[screen] if screen and head<2 else None
        self.chest,self.neck = chest,neck
        neck.band,neck.worn,neck.loose = back[neck.band],back[neck.worn],back[neck.loose]
        neck.close = back[neck.close]
        neck.pressed,neck.inside = back[neck.pressed],back[neck.inside]
        locks = np.arange(neck.size-len(bend),neck.size)
        self.locks = back[locks]
        self.follow = 1-bend
        self.roots = self.follow*(v[locks,:3]-place[:3])/place[3]
        self.ways = self.follow*v[locks,3:6]/place[3]
        self.reading,self.last = bool(screen),{}

    def __call__(self,p,n,t,j,turn,u):
        """Move the points and normals in place, u of the way from key j to the next."""
        heads,play = self.heads,self.play
        A = heads[j]*(1-u)+heads[(j+1)%len(heads)]*u
        if self.page is not None:
            turn = None
            x,y,z = (p[self.page].mean(0)-A@[0,-.07,1.568,1])@A[:,:3]
            right,up = np.degrees([np.arctan2(x,-y),np.arctan2(z,np.hypot(x,y))])
            d,dn = play(t,0,dict(self.person,feel=faces.expression(self.person,t)|dict(up=up+1.8,right=right)))
        elif play:
            lead = 0 if turn is None else 9*turn[1,0]
            if not self.head: d,dn = play(t,lead)
            else:                                                    # wanted several times at one moment, for every sample of a frame
                when = round(t*60)/60,round(lead,1)
                if when not in self.last: self.last = {when:play(*when)}
                d,dn = self.last[when]
        neck = self.neck
        B = self.chest[j]*(1-u)+self.chest[(j+1)%len(heads)]*u
        C,H = B[:,:3]/self.place[3],A[:,:3]/self.place[3]
        T = B[:,3]-C@self.place[:3]
        if turn is not None:
            new = turn@H
            spine = neck.spine
            bend,yaw = spine.bend(C.T@new)
            shift = spine.shift(C,T,new,bend)
            move = shift+new@self.place[:3]-turn@A[:,3]
            if len(self.locks):
                change = A[:,:3].T@(turn.T-np.eye(3))
                p[self.locks] += self.roots@change+self.follow*(turn@A[:,3]+move-A[:,3])
                n[self.locks] += self.ways@change
            before = p[neck.band]
            for src,start in self.runs:
                sl = slice(start,start+src.stop-src.start)
                p[sl] = p[sl]@turn.T+move
                n[sl] = n[sl]@turn.T
            previous = spine.bend(C.T@H)
            change = neck.high(bend,yaw)-neck.high(*previous)
            p[neck.band] += neck.blend*(before-p[neck.band]+neck.fixed*(change@C.T))
            neck.dress_at(p,n,C,T,bend,yaw,previous)
            A = np.c_[new*self.place[3],shift+new@self.place[:3]]
        if play:
            jaw = d[neck.jaw]
            d = d.copy()
            d[neck.jaw] *= 1-neck.blend[~neck.lower]
            p[neck.band] += neck.speech@(jaw@A[:,:3].T)*.01
            for src,start in self.runs:
                if src.start>=len(d): break
                a,r = d[src],dn[src]
                p[start:start+len(a)] += (a@A[:,:3].T)*.01
                if len(r): n[start:start+len(r)] += r@(A[:,:3].T/self.place[3])
        if len(neck.pressed): neck.tuck(p,C,T)
        neck.shade(p,n)
        neck.clear(p,n)
        return A


def turned(b,bodies):
    """The turn and the shift of every joint in some poses."""
    M = np.array([f.frames for f in bodies],"f4")
    T = np.array([list(f.joints.values()) for f in bodies],"f4")-(M@np.array(list(b.joints.values()))[:,:,None])[...,0]
    return np.concatenate((M,T[...,None]),3)


def carried(b,v,transforms):
    """Where joints and skin take the stitches v, with their normals. All the stitches nearest one skin point share its blend."""
    pick,joints = v[:,9].astype(int),len(b.joints)
    skin = csr_matrix(b.weights.astype("f4"))@transforms[:,:joints].transpose(1,0,2,3).reshape(joints,-1)
    mix = np.concatenate((transforms,skin.reshape(len(b.points),len(transforms),3,4)[::-1].transpose(1,0,2,3)),1)
    p,n = np.empty((2,len(transforms),len(v),3),"f4")
    for i,M in enumerate(mix):
        A = M[pick]
        p[i] = np.einsum("ijk,ik->ij",A[:,:,:3],v[:,:3])+A[:,:,3]
        n[i] = np.einsum("ijk,ik->ij",A[:,:,:3],v[:,3:6])
    return p,n


def turns_at(ways,far=.05,least=8):
    """The moments of a round between which joints go straight enough that nobody sees it, so cloth need only be hung there."""
    count,some = len(ways),{0}
    while len(some)<count:
        keys = np.array([*sorted(some),count])
        k = np.searchsorted(keys,np.arange(count),"right")-1
        u = ((np.arange(count)-keys[k])/(keys[k+1]-keys[k]))[:,None,None]
        off = np.linalg.norm(ways[keys[k]]*(1-u)+ways[keys[k+1]%count]*u-ways,axis=2).max(1)
        if off.max()<far and len(some)>=least: break
        some.add(int(off.argmax()) if off.max()>1e-6 else int(keys[:-1][np.diff(keys).argmax()]+np.diff(keys).max()//2))
    return np.array(sorted(some))


def evened(p,t,loose,times=8):
    """Spreads what is asked of the points of cloth evenly over it, and over a seam as if it were one piece."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(p[0]).query_pairs(.001,output_type="ndarray")
    pairs = pairs[(np.linalg.norm(p[:,pairs[:,0]]-p[:,pairs[:,1]],axis=2)<.002).all(0)&loose[pairs].all(1)]
    size = len(p[0])
    _,one = connected_components(csr_matrix((np.ones(len(pairs)),pairs.T),(size,size)),directed=False)
    several = np.bincount(one)
    gather = csr_matrix((1/several[one],(one,np.arange(size))),dtype="f4")
    tri = one[t.reshape(-1,3)]
    a,b = np.concatenate((tri,tri[:,[1,2,0]],tri[:,[2,0,1]])).T[:2]
    free = np.bincount(one,loose)>0
    a,b = a[free[a]],b[free[a]]
    alone = np.flatnonzero(np.bincount(a,minlength=len(several))==0)
    step = csr_matrix((np.ones(len(a)+len(alone),"f4"),(np.r_[a,alone],np.r_[b,alone])),(len(several),)*2)
    step = step.multiply(1/np.asarray(step.sum(1))).tocsr().astype("f4")
    def spread(q):
        q = gather@q
        for _ in range(times): q = .5*q+.5*(step@q)
        return q[one]
    return spread


def filled(b,v,t,p,n,transforms,between,when):
    """Poses at the moments between as well. The joints go as they really go, and what cloth and flesh do beside them goes evenly over."""
    if len(between)==len(transforms): return p,n
    keys = np.r_[when,len(between)]
    k = np.searchsorted(keys,np.arange(len(between)),"right")-1
    u = ((np.arange(len(between))-keys[k])/(keys[k+1]-keys[k])).astype("f4")[:,None,None]
    def over(q): return (1-u)*q[k]+u*q[(k+1)%len(q)]
    spread = evened(p,t,v[:,9]<0)
    # How far the joints go off the straight way between two poses.
    aside = [now-over(still) for now,still in zip(carried(b,v,between),carried(b,v,transforms))]
    aside = [spread(q.transpose(1,0,2).reshape(len(v),-1)).reshape(len(v),-1,3).transpose(1,0,2) for q in aside]
    return over(p)+aside[0],norm(over(n)+aside[1])


def advance(leg,t):
    start,at,yaw,speed,rate = leg
    dt = t-start
    angle = rate*dt
    return at+rotate(z=yaw+angle/2)@[0,-speed*dt*np.sinc(angle/360),0],yaw+angle


def route(actions,pace):
    """Integrate each straight or circular leg from its own starting point."""
    beat,period,stride = pace
    actions = [dict(move=q) if isinstance(q,str) else q for q in actions]
    spans = [(q.get("from",0),q.get("to",period),q) for q in actions]
    cuts = sorted({0,period,*(t for a,b,_ in spans for t in (a,b) if 0<t<period)})
    legs = []
    at,yaw = np.zeros(3),0
    for start,end in zip(cuts,cuts[1:]):
        speed = rate = 0
        for a,b,q in spans:
            if a<=start<b:
                if q["move"]=="turn": rate += q.get("by",90)/max(.001,b-a)
                if q["move"] in ("walk","run"): speed = stride/beat
        legs.append((start,at,yaw,speed,rate))
        at,yaw = advance(legs[-1],end)
    return actions,cuts[1:-1],legs


def along(route,t):
    _,cuts,legs = route
    return advance(legs[np.searchsorted(cuts,t)],t)


def last_key(period):
    return int(np.ceil(period*drape.KEYS))


def window(t,period):
    """Draw a few keys at a time within the current cloth stretch. Keep the final pair at the end."""
    last = last_key(period)
    x = min(1,max(0,t/period))*last
    i = min(int(x),last-1)
    return i-(i%drape.LONG)%drape.OVER,x


def acted(style,move,pace,seed,block=0):
    """The body of a person, its poses through a move, how far it has come at each, and the way of every joint, then also at
    all the moments between that show how fast it moves, and which of them the poses are. The same for every distance, so all of
    them wear the one cloth."""
    w = json.loads(style)
    person = w if seed is None else dict(w,seed=seed)
    (beat,period,stride) = pace
    actions,track = w.get("moves"),w.get("pose")
    step = stride if not actions and move in ("walk","run") else 0
    b = figure(person,1080)
    word,own = plays(w,move),person["seed"]
    keys = last_key(period)+1 if actions else max(14 if step else 8,2*len(track) if isinstance(track,list) else 0)
    indices = np.arange(keys) if not actions else np.arange(max(0,block*drape.LONG-drape.OVER),min(keys,(block+1)*drape.LONG+1))
    if actions:
        path = route(actions,pace)
        actions = path[0]
    frames,travel = [],[]
    spans = [(q["move"],q.get("from",0),q.get("to",period),led.how(q)) for q in actions or () if q["move"] not in ("turn",*faces.EYE_MOVES)]
    words = [(plays(w,m),a,None if q>=period else q,how) for m,a,q,how in spans if plays(w,m) not in (None,"idle")]
    def stood(u,seat): return led.many(b,word,own,u,seat),0
    def moved(t,going,seat):
        chair = (("seat",tuple(float(v/led.leg(b)) for v in seat)),) if seat else ()
        plays_now = tuple((m,a,z,how+chair if m=="sit" else how) for m,a,z,how in words)
        q = led.moment(b,plays_now,t,own)
        way,face = q["home"]; return dict(q,home=(way*(1-going),face*(1-going))),going
    moments,when,between = indices/(keys-bool(actions)),indices,None
    if word and not actions:
        fine = np.arange(doing.rounds(word,own)[1])
        moments = fine/len(fine)
        between = np.array([np.dstack(performance(b,w,move,u,(period,stride),partial(stood,u),False)) for u in moments])
        when = turns_at(np.stack([between[:,i,:,:3]@b.joints[k]+between[:,i,:,3] for i,k in enumerate(b.joints) if k[:4] in ("hand","foot","head","lowe")],1))
        indices,moments = moments[when]*keys,moments[when]
    for u in moments:
        act,phase,phrase = move,u,partial(stood,u) if word else None
        if actions:
            act,t = "idle",u*period
            for m,start,end,_ in spans:
                if start<=t<end and act not in ("walk","run"): act,phase = m,(t-start)/beat
            going = max((float(steps.ease(a,a+.3,t)*(1-steps.ease(q-.3,q,t))) for m,a,q,_ in spans if m in ("walk","run")),default=0)
            phrase = partial(moved,t,going) if plays(w,act) or act in ("walk","run") and (going<1 or words) else None
        f = performance(b,w,act,phase,(beat if actions else period,stride),phrase)
        if actions:
            at,yaw = along(path,u*period)
            travel.append(at)
            spin = rotate(z=yaw)
            f.points = f.points@spin.T+travel[-1]
            f.normals,f.frames = f.normals@spin.T,spin@f.frames
            f.joints = {k:spin@v+travel[-1] for k,v in f.joints.items()}
        frames.append(f)
    def worn_too(transforms,turns):
        extra = [np.tile(np.eye(3,4),(len(turns),1,1))]
        for g in w["wear"]:
            if "swing" in g:
                at = np.array(g.get("offset",[0,0,0]))*.01
                A = np.array([rotate(*(np.array(g["swing"])*np.sin(a+np.radians(g.get("phase",0))))) for a in turns*2*np.pi])
                extra.append(np.dstack((A,at-A@at)))
        return np.concatenate((transforms,np.stack(extra,1)),1).astype("f4")
    transforms = worn_too(turned(b,frames),indices/keys)
    return b,frames,travel,transforms,transforms if between is None else worn_too(between,fine/len(fine)),when


@lasting
def folds(style,move,pace,seed,weave,block=0):
    """How the clothes of a person fall through a whole move, off the place where skin alone would take them. They hang once,
    and whoever looks from further away takes his stitches from the same folds. Gives for each layer of cloth one film and what
    nobody sees of it."""
    w = json.loads(style)
    person = w if seed is None else dict(w,seed=seed)
    b,frames,_,transforms,between,when = once(acted,style,move,pace,seed,block)
    v,_,panels,*_,crown = tailor(person,b,weave-1,1,BONES,combed=False)
    keys,period = len(frames),pace[1]
    wind = np.array(w.get("wind",[0,0]))+[0,pace[2]/period if not w.get("moves") and move in ("walk","run") else 0]
    if w.get("moves"):
        first = block*drape.LONG
        early = max(0,first-drape.OVER)
        layers = drape.stretch(b,v,panels,crown,lambda i:frames[i-early],lambda bodies,ids:carried(b,v[ids],turned(b,bodies)),
                               lambda i:wind,block,last_key(period),weave)
        transforms = transforms[first-early:]
    else:
        bodies = drape.dressing(b,frames[0],7)
        layers = drape.dress(b,v,panels,crown,bodies+frames,lambda ids:carried(b,v[ids],np.concatenate((turned(b,bodies),transforms[:,:len(b.joints)]))),
                             np.r_[when,len(between)]*period/len(between),wind,weave,True,7)
    out = []
    for parts,deep,film,*_ in layers:
        off = film-carried(b,v[drape.picked(parts,v,weave)],transforms)[0]
        size = abs(off).max()/32767
        out.append((np.rint(off/size).astype("i2"),np.float32(size),deep))
    return out


def worn(style,move,pace,seed):
    """What the folds of somebody's clothes hang on. Nobody's hair or face does, and whoever walks is alike with every seed."""
    w = plainly(json.loads(style),pace)
    return json.dumps(w),move,pace,None if move in ("walk","run") and not w.get("moves") else seed


@lasting
def near(*key):
    """Somebody who is seen from close by, for the next command too."""
    return posed(*key)


def split(kinds,t,surface,v,own,place):
    """Skin, eyes, hair and clothes are drawn by code of their own. For each kind: which points it takes, their finish and its corners.
    `own` says where each point is in v, which knows the body at rest."""
    parts = []
    triangles = t.reshape(-1,3)
    left,middle,right = kinds[triangles].T
    material = np.where(middle==right,middle,left)
    for kind in np.unique(kinds)[::-1]:
        ids = np.flatnonzero(kinds==kind)
        take = slice(ids[0],ids[-1]+1)
        faces = triangles[material==kind]
        if not len(faces): continue
        ink = surface[take]
        if len(ink)>len(ids) or faces.min()<ids[0] or faces.max()>ids[-1]:
            # Copy boundary points into this draw, with the finish of a neighbour on the same face.
            take,source,corners = np.unique(faces.ravel(),return_index=True,return_inverse=True)
            other = kinds[take]!=kind
            edge = faces[source[other]//3]
            ink = surface[take]
            ink[other] = surface[edge[np.arange(len(edge)),(kinds[edge]==kind).argmax(1)]]
            corners = corners.astype("u4")
        else: corners = faces.ravel()-np.uint32(ids[0])
        if kind in (9,21):
            # A mouth names its lips in head order. Each draw has its own numbering.
            inside = (ink[:,3]<0)&(ink[:,4]<0)&(abs(ink[:,5]+(9.43 if kind==9 else 2.43))<.065)
            if inside.any():
                at = own[take]
                lips = int(place[4])-1-ink[inside,3:5].astype(int)
                ink = ink.copy()
                back = np.empty(len(v),int)
                back[at] = np.arange(len(at))
                ink[inside,3:5] = -1-back[lips]
        corners.flags.writeable = ink.flags.writeable = False
        if kind==9:
            # Keep one continuous pore field in the coordinates used for face lines.
            home = v[own[take],:3]
            home = (home-place[:3])/place[3]+[10,0,-.01*human.EYES]
            ink = np.concatenate((ink.ravel(),home.astype("f4").ravel())).reshape(-1,9)
            ink.flags.writeable = False
        elif kind==10:
            ink = sculpt.eye_frame(ink,corners,v[own[take],3:6])
        parts.append((int(kind),take,ink,corners))
    return parts


def kind_of(finish):
    """Which code draws a point: 9 skin, 10 eyes, 11 hair, 21 all that is worn."""
    return np.where((finish<-8.5)&(finish>-12),np.rint(-finish),21).astype(int)


def posed(style,move,pace,j,head,seed,shared,first=0,pair=False):
    """Tailor one person and take them through the whole move. For a shared loop give the arrays alone."""
    w = json.loads(style)
    actions,height = w.get("moves"),w["height"]
    person = w if seed is None else dict(w,seed=seed)
    own = worn(style,move,pace,seed)
    block,offset = divmod(first,drape.LONG)
    b,frames,travel,transforms,between,when = once(acted,*own,block)
    if actions:
        start = offset+min(block*drape.LONG,drape.OVER)
        take = slice(start,start+min(drape.OVER,drape.LONG-offset)+1)
        frames,travel,transforms = frames[take],travel[take],transforms[take]
        between = transforms
    # Both distant sizes take their skin and fittings from the same cut, even when only one is seen.
    distant = shared and j>=2
    v,t,panels,hair,play,place,bodyids,throat,screen,crown = tailor(person,b,2 if distant else j,head,BONES,shared=shared,pair=distant)
    p,n = carried(b,v,transforms)
    if shared:
        carry = b.neck.bands(b,v)
        if carry:
            for x,y,M in zip(p,n,transforms):
                C = M[b.neck.chest]
                carry(x,y,C[:,:3],C[:,3],M[b.neck.head,:,:3])
    chest = transforms[:,list(b.joints).index(BONES["chest"])].copy()
    # The distant cut is already sewn into the figure.
    weight = np.empty((0,1),"f4")
    if head>=2 and hair is not None:
        weight = hanging(hair.positions[:,2:],hair.fall)
        locks = slice(len(v)-len(weight),None)
        # On a shared walk the wind is in the figure's frame, as it is for the coat.
        drift = hair.fall**2*(.019*np.asarray(hair.wind,"f4"))
        hair = None
        for f,M in enumerate(chest):
            p[f,locks] += weight*(v[locks,:3]@M[:,:3].T+M[:,3]-p[f,locks])
            n[f,locks] += weight*(v[locks,3:6]@M[:,:3].T-n[f,locks])
            p[f,locks,:2] += drift
    for a,f in enumerate(frames):
        p[a,:len(bodyids)],n[a,:len(bodyids)] = f.points[bodyids],f.normals[bodyids]
    layers,hung = [],min(2,j+1)
    if panels:
        for parts,(film,size,under) in zip(drape.layered(panels),once(folds,*own,hung,block)):
            if actions: film = film[offset:offset+len(frames)]
            layers.append((parts,drape.taken(parts,v,hung,film*size,under,p)))

    def fit(j,t,p,n):
        weave = threads(j,shared)
        deep = np.zeros(len(v),bool)
        above = np.zeros(len(v),bool)
        tri = t.reshape(-1,3)
        for parts,take in reversed(layers):
            if distant and j==3:
                # Leave the buttons, pockets and facings with the closer weave.
                for _,end,*_,over in parts: deep[end:over] = True
                parts = [(*part[:-1],part[1]) for part in parts]
            film,under = take(weave)
            cover = tri[above[tri[:,0]]]
            own,_,lie = drape.trimmed(parts,v,weave,(p,n,cover,height) if len(cover) else None)
            deep[own[:film.shape[1]]] = under
            p[:,own],n[:,own] = lie(film,n[:,own[:film.shape[1]]])
            for a,end,q,*_ in parts:
                if q.get("_lining") and not q.get("_over"): above[a:end] = True
        bound = any(q.get("_strap") for _,_,q,*_ in panels)
        close = neckline(b,bodyids,t,throat if shared else ([],throat[1]),height,bound)
        close(p,n)
        if panels:
            t = t.reshape(-1,3)[~deep[t.reshape(-1,3)].all(1)].ravel()
            t = drape.lining(p,n,t,panels,b,bodyids,height,whole=not actions)
        if not shared: return t
        if j>=2:
            # Hair and fittings can go through the grid. Keep the sewn edges and closed face.
            fittings = np.arange(len(v))>=len(bodyids)
            for a,end,*_ in panels: fittings[a:end] = False
            portrait = slice(*place[4:].astype(int))
            finish = v[portrait,12]
            fittings[portrait] = (finish==-3)|(np.rint(finish)==-11)
            tri = t.reshape(-1,3)
            loose = fittings[tri].all(1)
            if loose.any():
                ids,c = np.unique(tri[loose],return_inverse=True)
                q = v[ids]
                cells = np.where(q[:,2:3]<.1*height,.031 if j==3 else .024,.068 if j==3 else .0005)
                cells[q[:,12]==-3] = .075 if j==3 else .014
                own,_,corners = cluster(q[:,:3]+np.column_stack((q[:,6]*4,q[:,12],np.zeros(len(q)))),q[:,3:6],c,cells*height/1.7)
                t = np.concatenate((tri[~loose].ravel(),ids[own[corners]]))
        some,t = np.unique(t,return_inverse=True)
        return *filled(b,v[some],t,p[:,some],n[:,some],transforms,between,when),v[some][:,[6,7,8,10,11,12]],t.astype("u4")

    if distant:
        if not pair: return fit(j,t[j-2],p,n)
        # Fitting changes the skin and cloth in place. Keep only what the second fit will need.
        keep = np.union1d(np.arange(len(bodyids)),t[1])
        saved = p[:,keep],n[:,keep]
        middle = fit(2,t[0],p,n)
        p[:,keep],n[:,keep] = saved
        return middle,fit(3,t[1],p,n)
    if shared: return fit(j,t,p,n)
    t = fit(j,t,p,n)
    pressed = bound = ()
    if panels:
        some,back,pressed,bound = seen(v,t,panels)
        v,p,n,t = v[some],p[:,some],n[:,some],back[t].astype("u4")
        place[4:] = back[place[4:].astype(int)-1]+1
        throat = back[throat[0]],throat[1]
        if screen: screen = back[screen].tolist()
    p,n = filled(b,v,t,p,n,transforms,between,when)
    neck = Neck(b,v,t,bodyids,throat[0],place,pressed,bound)
    v,t = neck.v,neck.t
    del neck.v,neck.t
    awake = play or "look" in w
    def fit_neck(x,y,bones):
        C,H = bones[neck.spine.chest],bones[neck.spine.head]
        x,y = neck.extend(x,y)
        neck.pose(x,y,C[:,:3],C[:,3],H[:,:3],final=not awake)
        return x,y
    p,n = zip(*(fit_neck(x,y,bones) for x,y,bones in zip(p,n,between)))
    kinds = kind_of(v[:,12])
    order = np.argsort(-kinds,kind="stable")
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    t = back[t].astype("u4")
    surface = v[order][:,[6,7,8,10,11,12]].copy()
    t.flags.writeable = surface.flags.writeable = False
    parts = split(kinds[order],t,surface,v,order,place)
    poses = [Figure(x[order],y[order],surface,t) for x,y in zip(p,n)]
    h = list(b.joints).index("head")
    heads,chest = (between[:,k].copy() for k in (h,list(b.joints).index(BONES["chest"])))
    for bone in (heads,chest):
        bone[:,:,3] += bone[:,:,:3]@place[:3]
        bone[:,:,:3] *= place[3]
    if hair is not None:
        hair.chest = chest
        low,high = (100*edge(0)-[0,0,human.EYES] for edge in (hair.box.min,hair.box.max))
        if low[2]<-9:
            at = 100*(v[neck.band,:3]-place[:3])/place[3]-[0,0,human.EYES]
            ground = tress.Ground(at,neck.tri,low,high)
            hair.nape = ground,back[neck.band[ground.take]],place[3]
    poses[0].parts = parts,hair,heads
    if actions: poses[0].travel = np.array(travel)
    if awake: poses[0].awake = Awake(person,play,chest,v,back,heads,place,neck,screen,head,weight)
    else:
        radii = np.sqrt(np.einsum("kij,kij->ki",p,p).max(1))
        for pose,r in zip(poses,np.maximum(radii,np.roll(radii,-1))): pose.radius = r
    return poses
