"""One loop per costume and move. A group keeps its members, even through the shutter."""
from copy import copy
from pathlib import Path
import hashlib
import json
import sys
from weakref import WeakKeyDictionary

import numpy as np
from scipy.spatial import cKDTree

from . import clay, ways
from .crew import every, once
from .once import lasting
from .schema import Problem
from . import cast as players, moves, steps
from .hair import Worn
from .hairwords import restyled, styled
from .sculpt import Figure, norm, rotate
from .swarm import Swarm

WARDROBE = range(len(players.PEOPLE))
COLOURS = ("263447 253835 333237 92765d 8e3e31 663245 c38332 a9a495 496277 2e5261 20232c 535540 d7cebc 273e55",
           "37343a 252a36 403831 3c5269 252527 817266 262d33 434748",
           "784332 af6945 e3a67b d28d63 f1ba94 613929 be8057",
           "201a1a 342321 502f20 191517 46322a b78452 843f2a 706760")
CODE = hashlib.sha1(b"".join(Path(m).read_bytes() for m in (__file__,moves.__file__,steps.__file__))).hexdigest()
outside = WeakKeyDictionary()                # the people of each town


def actor(q):
    """Cast rows give the wrist from the shoulder in metres."""
    row = {k:q[k] for k in ("seed","height","build","waist","skin","color","trousers","mouth") if k in q}
    row["body"] = {k:q[k] for k in ("hips","shoulders","muscle") if k in q}
    row["body"]["legs"] = q.get("leg_length",1)
    row["hair"] = dict(length=0 if q.get("cut")=="none" else 6+28*q.get("locks",0))
    if q.get("cut")=="bun": row["hair"]["like"] = "knot"
    elif q.get("cut","swept") not in ("swept","none"): row["hair"] = styled(q["cut"])
    if "hair" in q: row["hair"] = restyled(row["hair"],q["hair"])
    row["face"] = dict(jaw=1+.15*q.get("jaw",0),eyes=q.get("eyes","#473526"))
    row["feel"] = {k:q[k] for k in ("smile","blink") if k in q}
    if "brow" in q: row["feel"]["brows"] = q["brow"]
    if "gaze" in q: row["feel"].update(zip(("right","up"),np.asarray(q["gaze"])*24))
    row["pose"] = dict(head=[-q.get("nod",0),0,q.get("look",0)],chest=[0,0,q.get("twist",0)])
    for side,sign in (("left",1),("right",-1)):
        if side+"_palm" in q: row["pose"][side+"_hand"] = q[side+"_palm"]
        if side+"_wrist" in q: row["pose"][side+"_arm"] = dict(offset=q[side+"_wrist"])
        if "brow_"+side in q: row["feel"]["browOuterUp_"+side[0].upper()] = q["brow_"+side]
        if "smirk" in q: row["feel"]["mouthSmile_"+side[0].upper()] = max(0,.49*sign*q["smirk"])
    if not row["feel"]: del row["feel"]
    if "pose" in q: row["pose"].update(q["pose"])
    if "do" in q:
        move = q["do"]
        if isinstance(move,list) and len(move)==1: move = move[0]
        if not isinstance(move,str): raise Problem("cast.do",'Give one crowd action such as "wave". For a sequence use who.moves or s.person')
        row["do"] = move
    row["grip"] = {k[0]:q.get(k+"_fingers",[q.get(k+"_grip",.16)]*5) for k in ("left","right")}
    row.update(rhythm=q.get("tempo",1),load=q.get("load_kg",0))
    if "stride" in q: row["step"] = .55*q["stride"]
    row["wear"] = ["jeans",dict(like="suit" if q.get("tailored") else "jacket",color="color",length=53+33*q.get("coat",0)),dict(like="shoes",color=q.get("shoes","#483c35"))]
    return row


def reduction(f,dot):
    """Keep small features in a near face. Cut each garment apart from what it touches."""
    sample = copy(f)
    if dot < .05 and hasattr(f,"joints"):
        q = f.positions-f.joints["head"]
        face = np.minimum.reduceat(q[:,2],np.r_[0,1+np.flatnonzero(np.diff(f.panels))])>-.14
        sample.positions = f.positions+q*face[f.panels,None]*1.5
    if dot < .05 and not hasattr(f,"joints"): dot *= .48
    *_,c,own = clay.merged(sample,dot,f.panels)
    # Tiny folds and strands can fall onto the same three corners.
    tri = c.reshape(-1,3)
    a,b,d = np.sort(tri.astype("i8"),axis=1).T
    take = np.unique((a*len(own)+b)*len(own)+d,return_index=True)[1]
    used,order = np.unique(tri[np.sort(take)].ravel(),return_inverse=True)
    return order.astype("u4"),own[used]


def loop(style, move, key):
    """Thin the first pose. All later poses take exactly those vertices, in that order."""
    folder = clay.held(hashlib.sha1((CODE+style+move+key).encode()).hexdigest()[:20])
    try:
        period,step = clay.read(folder/"gait.npy")
        levels = [[clay.read(folder/f"{i}{k}.npy") for k in "pnsc"] for i in range(3)]
    except (OSError,ValueError,EOFError):
        pose,period,step = imported(json.loads(style),move)
        first = pose(0)
        levels, take = [], []
        for j,dot in enumerate((.041,.096,.19)):
            c,own = pose.cuts[j] if hasattr(pose,"cuts") else reduction(first,dot)
            levels.append([[],[],first.surface[own],c])
            take.append(own)
        # Interpolate the expensive poses once, including the two either side of the seam.
        keys = pose.keys
        for j in range(keys):
            f = pose(j/keys) if j else first
            for (p,n,*_), own in zip(levels,take):
                p.append(f.positions[own])
                n.append(f.normals[own])
        for level in levels:
            for i in (0,1):
                a = np.asarray(level[i])
                count = min(120,max(24,6*round(period*10)))
                x = np.arange(count)*keys/count
                b = x.astype(int)
                u = (x-b).astype("f4")[:,None,None]
                h,j,k,l = (a[(b+d)%keys] for d in (-1,0,1,2))
                level[i] = j+.5*u*(k-h+u*(2*h-5*j+4*k-l+u*(3*(j-k)+l-h)))
        clay.keep(folder, {"gait":[period,step], **{f"{i}{k}":a for i,row in enumerate(levels) for k,a in zip("pnsc",row)}})
    frames = []
    for p,n,s,c in levels:
        p.flags.writeable = n.flags.writeable = s.flags.writeable = c.flags.writeable = False
        frames.append([Figure(a,b,s,c) for a,b in zip(p,n)])
    return frames,float(period),float(step)


def smoothed(d, values, closed, reach=1.):
    """At any distance along a line, the middle of what lies up to `reach` metres before and behind it. At an end that nothing
    goes on from, less far."""
    long = d[-1]
    q,e = (np.vstack((values[:-1],values[:-1],values)),np.r_[d[:-1]-long,d[:-1],d+long]) if closed else (values,d)
    area = np.vstack((np.zeros(q.shape[1]),np.cumsum((q[1:]+q[:-1])/2*np.diff(e)[:,None],0)))
    def upto(x):
        k = np.clip(np.searchsorted(e,x,"right")-1,0,len(e)-2)
        x = (x-e[k])[:,None]
        return area[k]+x*q[k]+.5*x*x*(q[k+1]-q[k])/np.maximum(1e-12,e[k+1]-e[k])[:,None]
    def at(s):
        h = np.full(len(s),min(reach,long/8)) if closed else np.minimum(min(reach,long/8),np.minimum(s,long-s))
        out = np.stack([np.interp(s,d,v) for v in values.T],1)
        far = h>1e-4                                                  # at its very end a line stays where it is
        a,b = s[far]-h[far],s[far]+h[far]
        out[far] = (upto(b)-upto(a))/(b-a)[:,None]
        return out
    return at


def headed(s, d, way, closed):
    """Which way a line heads at each place, from the way its pieces head. One that closes goes on where it began."""
    middle = (d[1:]+d[:-1])/2
    if closed:
        whole = 2*np.pi*np.round((way[-1]-way[0])/(2*np.pi))
        middle,way = np.r_[middle[-1]-d[-1],middle,middle[0]+d[-1]],np.r_[way[-1]-whole,way,way[0]+whole]
    return np.interp(s,middle,way)


def rounded(p, d, heading, closed):
    """The line people take, and what lies beside it. Nobody turns a corner on the spot, and those who walk left or right of the
    others come round it at a pace they can walk."""
    angle = headed(d,d,np.radians(heading),closed)
    across = np.stack((np.cos(angle),np.sin(angle),angle*0),1)
    if len(p)<3 or np.ptp(heading)<8: return p,angle,closed,across
    s = np.linspace(0,d[-1],max(9,int(np.ceil(d[-1]/.15)))+1)
    on = np.column_stack((smoothed(d,p[:,:2],closed)(s),np.interp(s,d,p[:,2])))        # its height stays that of the ground
    if closed: on[-1] = on[0]
    step = np.diff(on,axis=0)
    way = np.unwrap(np.arctan2(step[:,0],-step[:,1]))
    way += 2*np.pi*np.round((angle[0]-way[0])/(2*np.pi))
    return on,headed(s,s,way,closed),closed,smoothed(d,across,closed)(s)


def road(points, width, n, rng, blocks=None, together=1):
    """Separate the two streams. Measure each lane along its own bends."""
    line = ways.line(tuple(tuple(p)+((0,) if len(p)==2 else ()) for p in points),True)
    if line is None: raise Problem("path","Give two different points")
    p, angle, closed, across = rounded(*line)
    if together>1:
        if together*.76>width: raise Problem("width",f"Give {together} abreast at least {together*.76:.2f} m")
        for group,lane,d,a,start,sign,closed in road(points,width/together,(n+together-1)//together,rng):
            middle = p+(lane-p)*together
            for k in range(together):
                ids = group*together+k
                way = middle+across*(.76*(k-(together-1)/2))
                keep = ids<n
                if keep.any(): yield ids[keep],way,d,a,start[keep],sign,closed
        return
    lanes = max(1,min(n,int(width/.81)))
    first = len(blocks[1]) if blocks else 0
    for k, ids in enumerate(np.array_split(rng.permutation(n-first)+first,lanes)):
        if not len(ids): continue
        shift = width*((k+.5)/lanes-.5)
        lane = p+across*shift
        if closed: lane[-1] = lane[0]
        d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(lane,axis=0),axis=1))]
        if blocks:
            _,block = np.unique(blocks[0][ids],axis=0,return_inverse=True)
            ids = ids[block.argsort()]
            count = np.bincount(block)
            order = np.arange(len(ids))-np.repeat(np.cumsum(count)-count,count)
            gap = d[-1]/np.repeat(count,count)
        else:
            gap = d[-1]/len(ids)
            order = np.arange(len(ids))
        if np.min(gap)<.85: raise Problem("path","Give the walkers more width or a longer path")
        start = (order+.5)*gap+rng.uniform(-.48,.48,len(ids))*(gap-.85)
        yield ids,lane,d,angle,start,1 if shift>0 else -1,closed


def field(area,n,rng):
    a,b = np.sort([p[:2] for p in area],axis=0)
    span = b-a
    cols = min(n,max(1,round(np.sqrt(n*span[0]/max(.1,span[1])))))
    rows = int(np.ceil(n/cols))
    gap = span/[cols,rows]
    if min(gap)<.65:
        cols = int(span[0]/.65)
        if cols*int(span[1]/.65)<n: raise Problem("area",f"Leave more room for {n} people")
        rows = int(np.ceil(n/cols))
        gap = span/[cols,rows]
    ij = rng.choice(cols*rows,n,replace=False)
    xy = a+(np.stack((ij%cols,ij//cols),1)+.5)*gap+rng.uniform(-.5,.5,(n,2))*(gap-.65)
    return np.column_stack((xy,np.zeros((n,2))))


def dyes(rng,n):
    return np.stack([rng.choice([int(v,16) for v in palette.split()],n) for palette in COLOURS],1)


def at_once(drawings):
    """What each Crowd.drawing() gives. All say first whom they need, so the crew makes everybody as one list and not
    a few for one crowd after another. All of them are of one moment."""
    drawings = list(drawings)
    keys = dict.fromkeys(key for one in drawings for key in next(one) if key)
    # One job for both distant sizes of the same cut. Start close fits and many layers early.
    groups = {}
    for key in keys:
        cut = (*key[:3],2,*key[4:]) if key[6] and key[3]==3 else key
        groups.setdefault(cut,[]).append(key)
    def cost(group):
        key = group[0]
        return key[3]==0,not key[6],len(json.loads(key[0])["wear"])
    jobs = sorted((tuple(sorted(group)) for group in groups.values()),key=cost,reverse=True)
    ready = {key:poses for group,made in zip(jobs,every(players.levels,jobs)) for key,poses in zip(group,made)}
    return [one.send(ready) for one in drawings]


class Crowd:
    def __init__(self, item, blocks=None,wind=(0,0),files=None,among=None):
        rng = np.random.default_rng(item.get("seed",0))
        n = self.count = item.get("count",len(item.get("places",())) or 40)
        self.lanes, self.toward = [], {}
        self.base = np.zeros((n,4))
        together = self.together = min(n,item.get("together",1))
        if files is not None: self.lanes = files
        elif "path" in item:
            self.lanes = list(road(item["path"],item.get("width",3.6),n,rng,blocks,together))
        elif "places" in item:
            for i,p in enumerate(item["places"]): self.base[i,:len(p)] = p
        else:
            self.base = field(item.get("area",[[-np.sqrt(n)/2]*2,[np.sqrt(n)/2]*2]),n,rng)
            self.base[:,3] = rng.normal(0,13,n)
        self.offset,self.aside,self.beside = 0,None,{}
        actions = np.atleast_1d(item.get("do","walk" if self.lanes else "idle"))
        moves = rng.choice(actions,n).astype(object)
        # A runner would catch the next walker. Keep moving and standing groups in separate lanes.
        if self.lanes and len(actions)>1:
            still = actions[~np.isin(actions,["walk","run"])]
            paces = [a for a in ("walk","run") if a in actions]+([None] if len(still) else [])
            for j,(ids,*_) in enumerate(self.lanes):
                move = paces[j%len(paces)]
                moves[ids] = move or rng.choice(still,len(ids))
        if blocks is not None:
            self.offset,talk = blocks
            pairs = np.arange(len(talk))
            self.base[pairs] = talk
            moves[pairs] = "talk"
        self.size = np.ones((n,3))
        self.stature = np.ones(n)
        self.dyes = dyes(rng,n)
        cast = item.get("cast",WARDROBE)
        looks, beats = rng.integers(len(cast),size=n), rng.integers(6,size=n)
        pace = np.zeros(n)
        if cast is WARDROBE:
            # Keep a pace to a lane. Neighbouring lanes draw from different parts of the company.
            deck = rng.permutation(len(cast))
            looks[:] = np.resize(deck,n)
            if self.lanes:
                bands = min(3,len(self.lanes))
                age = [players.PEOPLE[k]["age"]+rng.uniform(-18,18) for k in deck]
                casts = np.array_split(deck[np.argsort(age)[::-1]],bands)
                offset = rng.integers(bands)
                for j,(ids,*_) in enumerate(self.lanes):
                    band = (j+offset)%bands
                    looks[ids] = np.resize(rng.permutation(casts[band]),len(ids))
                    if len(ids)>1 and looks[ids[0]]==looks[ids[-1]]:
                        looks[ids[-2:]] = looks[ids[:-3:-1]]
                    pace[ids] = 1.16+.17*(band-(bands-1)/2)
            elif n>len(deck):
                tree = cKDTree(self.base[:,:2])
                nearby = tree.query(self.base[:,:2],k=len(deck),distance_upper_bound=1.65)[1]
                for i,close in enumerate(nearby):
                    worn = {looks[j] for j in close if j<i}
                    if looks[i] in worn: looks[i] = next((k for k in rng.permutation(deck) if k not in worn),looks[i])
            beats %= 2
        elif self.lanes:
            pace[:] = 1.16
        if together>1:
            pace[:] = 1.16
            beats = (np.arange(n)//together)%2
        self.speed, self.groups = pace.copy(), []
        groups, change = {}, item.get("except",{})
        self.fixed = [int(k) for k,v in change.items() if v and "position" in v]
        self.headings = [int(k) for k,v in change.items() if v and "heading" in v]
        self.straight = self.fixed if self.lanes else slice(None)
        self.looks = looks
        if among is not None:
            near = [*among,self]
            moments = [np.concatenate([q.places(t,np.eye(3)[None],np.zeros((1,3)),None)[0][0,:,:2] for q in near]) for t in (0,3,6)]
            self.looks,self.dyes = once(apart,moments,*(np.concatenate([getattr(q,k) for q in near]) for k in ("looks","dyes")),
                                        sum(q.count for q in among),item.get("seed",0),"who" in item)
            looks,self.dyes = self.looks,self.dyes.copy()
        self.present = np.ones(n,bool)
        self.gaze,self.seeds,known = {},{},{}
        seed = item.get("seed",0)
        sizes = rng.uniform(.962,1.038,n)
        for i in range(n):
            q = change.get(str(i),{})
            if q is False:
                self.present[i] = False
                continue
            if "position" in q: self.base[i,:len(q["position"])] = q["position"]
            if "heading" in q: self.base[i,3] = q["heading"]
            if (to:=q.get("toward",item.get("toward"))) is not None:
                self.toward.setdefault(to if isinstance(to,str) else tuple(to),[]).append(i)
            who, move = q.get("cast",cast[looks[i]]), q.get("do",moves[i])
            if "who" in q or ("who" in item and "cast" not in q) or isinstance(who,(int,dict)):
                value = q.get("who",who if "cast" in q else item.get("who",who))
                if value is who and isinstance(who,dict): value = actor(who)
                base = int(who) if isinstance(who,int) else i%len(WARDROBE)
                one = value.get("like") if isinstance(value,dict) else value
                # A numbered person keeps these clothes wherever they stand. In a street only the hair goes with the number.
                if isinstance(one,int): self.dyes[i,0 if among is None else 3:] = dyes(np.random.default_rng([one,43]),1)[0,0 if among is None else 3:]
                # All with one number are dressed alike, so a full street dresses each number once.
                if (number:=value if isinstance(value,int) else None) in known: w,height,self.dyes[i,3] = known[number]
                else: w,height = players.dressed(value,i,base,self.dyes[i],rng,seed+i)
                if number is not None: known[number] = w,height,self.dyes[i,3]
                if "look" in w: self.gaze[i] = w["look"]
                if cast is WARDROBE and "who" not in item and "who" not in q and "cast" not in q:
                    self.seeds[i] = seed+i
                    self.size[i] *= sizes[i]
                if any(wind): w.setdefault("wind",list(wind))
                if together>1: w["together"] = True
                if w.pop("ranks",False) and not self.lanes and "places" not in item:
                    cols = int(np.ceil(np.sqrt(n)))
                    a,b = np.sort(item.get("area",[[-cols/2]*2,[cols/2]*2]),axis=0)
                    self.base[i,:2] = a+(b-a)*np.array([i%cols+.5,i//cols+.5])/cols
                    self.base[i,3] = 0
                self.stature[i] = height*self.size[i,2]
                move = q.get("do",w.pop("do",move))
                who = {"dressed":w}
            moves[i] = move
            rate = pace[i]*(2.6 if move=="run" else 1) if move in ("walk","run") else 0
            key = json.dumps(who,sort_keys=True),move,beats[i],rate
            groups.setdefault(key,[]).append(i)
        keys = {}
        styles = {k:json.dumps(json.loads(k)["dressed"]) for k in {k for k,*_ in groups} if k[0]=="{"}
        acts = sorted({(styles[style],move) for style,move,*_ in groups if style in styles})
        paces = dict(zip(acts,every(players.gait,acts)))
        for (style,move,beat,rate),ids in sorted(groups.items()):
            who = json.loads(style)
            if isinstance(who,str) and style not in keys: keys[style] = source(who)
            if style in styles:
                w = who["dressed"]
                beat_,period,step = paces[styles[style],move]
                # They step as fast as they go, to a twentieth of a second, so that many share a loop.
                if rate and step and not w.get("moves"): period = round(20*step/rate)/20 or step/rate
                frames = players.Loop(styles[style],move,(beat_,period,step))
                period,step = frames.period,frames.step
                if step:
                    self.size[ids,1] = 1 if together>1 else self.size[ids,2].mean()
                    step *= self.size[ids[0],1]
                beat = None if w.get("moves") else 0 if w.get("pose") else beat*3 if together>1 else beat*2.71+2.292*w["seed"]
            else: frames,period,step = once(loop,style,move,keys.get(style,""))
            if rate and step: period = step/rate
            self.speed[ids] = step/period
            self.groups.append((np.array(ids),frames,period,None if beat is None else beat/6,not isinstance(who,str)))
        if not self.lanes and "places" not in item:
            chat = np.flatnonzero((moves=="talk")&self.present)
            if len(chat)>1:
                xy = self.base[chat,:2]
                dx,dy = (xy[cKDTree(xy).query(xy,2)[1][:,1]]-xy).T
                face = np.degrees(np.arctan2(dx,-dy))
                for k,angle in zip(chat,face):
                    if "heading" not in change.get(str(k),{}): self.base[k,3] = angle
        self.routes = [(ids,frames.route,period) for ids,frames,period,phase,_ in self.groups if phase is None]
        self.timed = {period:None for _,_,period in self.routes}
        self.batches = self.lens = None
        self.look = any(m in ("walk","run","talk") for m in moves) and n>1

    def __getstate__(self):
        """What it was last drawn with is not part of who they are."""
        return self.__dict__ | dict(batches=None,lens=None,beside={})

    def places(self,t,R,T,target,street_z=None):
        at, heading = self.base[:,:3].copy(), self.base[:,3].copy()
        lap = np.zeros(self.count,int)
        across = np.zeros((self.count,2))
        for j,(ids,p,d,a,start,sign,closed) in enumerate(self.lanes):
            along = start+sign*t*self.speed[ids]
            if not closed: lap[ids] = np.floor(along/d[-1]).astype(int)
            u = along%d[-1]
            at[ids] = np.stack([np.interp(u,d,v) for v in p.T],1)
            heading[ids] = np.degrees(np.interp(u,d,a))+(180 if sign<0 else 0)
            if callable(self.aside):
                if j not in self.beside: self.beside[j] = smoothed(d,np.stack((np.cos(a),np.sin(a)),1),closed)
                across[ids] = sign*self.beside[j](u)
        if callable(self.aside):
            # Nobody walks on a line drawn for them. Each keeps to one side of it, further where they pass somebody, and turns that way.
            side = self.aside(t)
            at[:,:2] += across*side[:,None]
            moving = self.speed!=0
            heading[moving] += np.degrees(np.arctan2((self.aside(t+.1)-side)[moving],.1*self.speed[moving]))
        at += self.offset
        at[self.fixed],lap[self.fixed] = self.base[self.fixed,:3],0
        if street_z: at[:,2] += street_z(at[:,:2])
        heading[self.headings] = self.base[self.headings,3]
        start = at @ R.transpose(0,2,1)+T[:,None]
        turn = R[:,None] @ ways.spin(heading)
        for to,ids in self.toward.items():
            point = target(to) if isinstance(to,str) else to
            dx,dy = np.subtract(point[:2],start[:,ids,:2]).transpose(2,0,1)
            turn[:,ids] = ways.spin(np.degrees(np.arctan2(dx,-dy)))*np.linalg.norm(R,axis=1)[:,None,None,:]
        start[:,self.straight] -= turn[:,:,:,1][:,self.straight]*(t*self.speed[self.straight,None])
        return start,turn,lap

    def travelled(self,start,turn,t):
        if self.routes:
            # Timed travel lives in the mesh. Measure from where it will be seen.
            start = start.copy()
            copies = self.count*np.arange(len(start)//self.count)[:,None]
            for ids,path,period in self.routes:
                at,_ = players.along(path,min(period,max(0,t)))
                start[ids+copies] += (turn[ids+copies]@(at*self.size[ids])[:,:,None])[...,0]
        return start

    def detail(self,start,turn,eye,aim,fov,pixels,t=0):
        from .lens import pitch
        start = self.travelled(start,turn,t)
        # A close camera can see a face long after the coat has left the frame.
        scale = self.stature[np.arange(len(start))%self.count]
        up = turn[:,:,2]*scale[:,None]
        focal = np.linalg.norm(up,axis=1)/pitch(fov,pixels)
        def dots(z,r):
            delta = start+up*z-eye
            dist = np.maximum(.001,np.linalg.norm(delta,axis=1))
            if aim is not None:
                # Behind the lens a passer-by still needs a shadow, but no individual lashes.
                ahead = delta@norm(np.subtract(aim,eye))
                half = np.arctan(2.14*np.tan(np.radians(fov/2)))
                off = np.sqrt(np.maximum(0,dist**2-ahead**2))*np.cos(half)-ahead*np.sin(half)>r*scale
                return np.where(off,0,focal/dist)
            return focal/dist
        body = np.searchsorted([-1340,-405,-96],-dots(.96,1.19))
        return np.stack((body,np.searchsorted([-1050,-370,-96],-dots(1.55,.42)/(scale**.5))))

    def drawing(self,t,name,eye,R,T,target,shadow=True,tag=0,city=False,fov=45,pixels=1080,density=1,aim=None,lens=None,check=None,street_z=None,placements=None):
        start,turn,lap = self.places(t,R,T,target,street_z)
        start,turn = start.reshape(-1,3),turn.reshape(-1,3,3)
        if check:
            # A whole cycle of clothes per face would cost as much as the film. Keep the actual paths and focus points.
            from ashen_core import box
            for _, path, period in self.routes:
                check.times.update((*path[1],period))
            yield []
            start = self.travelled(start,turn,t)
            keep = np.tile(self.present,len(R))
            height = np.tile(self.stature,len(R))
            main = Swarm(box(.34,.22,1.8),start[keep],turn[keep],height[keep])
            main.outline = True
            check.crowd += main.count
            self.locate(main,start,turn)
            yield [main]
            return
        def sidestep(at,step):
            # On a hill the other side of the pavement is at a different height.
            if street_z:
                xy = (at-T[0])@R[0,:,:2]
                rise = street_z(xy+step@R[0,:,:2])-street_z(xy)
                step += rise[:,None]*R[0,:,2]
            return step
        if city and self.lanes:
            # In a town they walk round the camera as round anybody who stands in the way.
            far = np.asarray(eye)-start
            ahead,off = -(far*turn[:,:,1]).sum(1),(far*turn[:,:,0]).sum(1)
            near = np.clip(.85-abs(off),0,None)*np.clip(1.6-abs(ahead)/2,0,1)*((far[:,2]>-.3)&(far[:,2]<2.4))
            # Each placement repeats the same people in the same order.
            aside = near.reshape(-1,self.count)
            aside[:,self.speed==0] = 0
            aside[:,self.fixed] = 0
            start += sidestep(start,-turn[:,:,0]*(np.where(off<0,-1,1)*near)[:,None])
        if lens is not None:
            # Each shot owns its sampled views. The same crowd may also be placed more than once.
            placement = pixels,R.tobytes(),T.tobytes(),tuple(tuple(target(k)) for k in self.toward if isinstance(k,str))
        if lens is not None and (self.lens is not lens or self.placement!=placement):
            # Keep the same cut through a camera move. A distant back still casts a shadow.
            def need(t,c):
                a,b,_ = self.places(t,R,T,target,street_z)
                return self.detail(a.reshape(-1,3),b.reshape(-1,3,3),c["eye"],c["target"],c.get("fov",45),pixels,t)
            self.detail_needed = np.minimum.reduce([need(at,c) for at,c in lens])
            self.lens,self.placement = lens,placement
        body,head = self.detail_needed if lens is not None else self.detail(start,turn,eye,aim,fov,pixels,t)
        level = 4*body+head
        # All still set the pace and spacing. Only those out at this hour need clothes.
        rows = np.arange(len(start))
        here = np.asarray(density)[rows%self.count] if np.ndim(density) else (rows*.618034+.37)%1<density
        some = not np.all(here)
        if self.timed:
            for period,previous in self.timed.items():
                first,_ = players.window(t,period)
                if first!=previous:
                    self.batches = None
                    self.timed[period] = first
        def wanted():
            """Who is seen, by which poses and how finely."""
            asked = []
            for ids,frames,period,phase,dye in self.groups:
                own = (ids+self.count*np.arange(len(R))[:,None]).ravel()
                made = callable(frames)
                levels = level[own] if made else np.maximum(0,body[own]-1)
                first = self.timed[period] if phase is None else 0
                for k in np.unique(levels):
                    visible = own[levels==k]
                    if made and k%4<2 and all(index%self.count in self.seeds for index in visible):
                        asked.extend((np.array([index]),frames,(*divmod(k,4),self.seeds[index%self.count],first),period,phase,dye) for index in visible if here[index])
                    elif not some or here[visible].any():
                        asked.append((visible,frames,(*divmod(k,4),None,first) if made else k,period,phase,dye))
            keys = [frames.key(*seen) for _,frames,seen,*_ in asked if callable(frames)]
            return asked,keys
        old = lambda: self.batches is None or not np.array_equal(level,self.level) or not np.array_equal(here,self.here)
        asked,keys = wanted() if old() else (None,())
        ready = yield keys
        if old():                                                    # the same crowd may stand in two places, and the other came first
            self.level,self.here = level,here
            self.batches,loops = [],{}
            for visible,frames,seen,period,phase,dye in asked or wanted()[0]:
                poses = frames(*seen,ready=ready) if callable(frames) else frames[seen]
                if sys.platform=="darwin" and callable(frames) and not hasattr(poses[0],"parts"):
                    loops.setdefault(id(poses),(poses,[],[]))[1].append(visible)
                    loops[id(poses)][2].extend([(1/period,phase)]*len(visible))
                else: self.batches.append((visible,poses,period,phase,dye))
            self.clock = np.zeros((len(start),5))
            for poses,ids,times in loops.values():
                base = poses[0]
                if not hasattr(base,"loop"):
                    p,n = [np.vstack([getattr(m,k) for m in poses]) for k in ("positions","normals")]
                    ink = np.tile(base.surface,(len(poses),1))
                    p.flags.writeable = n.flags.writeable = ink.flags.writeable = False
                    base.loop = Figure(p,n,ink,base.corners)
                    base.loop.stride = len(base.positions)
                    base.loop.radius = np.sqrt(np.einsum("ij,ij->i",p,p).max())
                pick = np.concatenate(ids)
                self.clock[pick,:2] = times
                self.clock[pick,2:] = len(poses),base.loop.stride,base.loop.radius
                self.batches.append((pick,poses,None,0,True))
        if not self.batches:
            yield []
            return
        look,tilt = np.zeros((2,len(start)))
        if self.look:
            # A passing face holds attention while it is ahead and within conversational distance.
            focus = [i for pick,poses,*_ in self.batches if hasattr(poses[0],"awake") for i in pick]
            if focus:
                d,near = cKDTree(start).query(start[focus],2)
                delta = start[near[:,1]]-start[focus]
                across,ahead = np.einsum("ni,nij->nj",delta,turn[focus])[:,:2].T
                if self.together>1: look[focus] = 14*np.sign(across)*(.6+.4*np.sin(t*2+np.asarray(focus)))
                if self.lanes and self.together==1:
                    # Make room as opposite streams pass.
                    close = np.clip(1.05-d[:,1],0,.22)*np.clip(.62-ahead,0,1)
                    aside = (turn[focus,:,1]*turn[near[:,1],:,1]).sum(1)<0
                    if city: aside &= self.speed[np.asarray(focus)%self.count]!=0
                    start[focus] += sidestep(start[focus],-turn[focus,:,0]*(aside*close*np.sign(across)*.49)[:,None])
                look[focus] += 20*np.tanh(2*across)*np.clip(2.15-d[:,1],0,1)*np.clip(.72-ahead,0,1)
        for i,point in self.gaze.items():
            copies = slice(i,None,self.count)
            across,back,up = np.einsum("ni,nij->nj",point-start[copies],turn[copies]).T
            look[copies] = np.clip(np.degrees(np.arctan2(across,-back)),-65,65)
            tilt[copies] = np.clip(np.degrees(np.arctan2(1.57*self.stature[i]-up,np.hypot(across,back))),-35,42)
        # Pack the placements once. Only a batch's pose and shadow bounds differ.
        own = rows%self.count
        ids = rows+len(start)*lap[own] if placements is None else placements[rows//self.count]*self.count+own
        pool = Swarm(self.batches[0][1][0],start,turn,self.size[own],shadow=shadow,traced=False,ids=ids,tag=tag,data=self.dyes[own])
        scale = self.size.max(1)[own]
        # The keys live on the GPU. Advance every clock in the same pass over the records.
        rate,phase,count,stride,radius = self.clock.T
        loop = count>0
        if loop.any():
            keys = count[loop]
            j,u = np.divmod((rate[loop]*t+phase[loop])*keys,1)
            pool.records[loop,24:27] = np.column_stack((j%keys*stride[loop],(j+1)%keys*stride[loop],u))
            # Rays know a loop by its first key alone, and whoever has walked on from there would lie in his own shade, black.
            # So they pass him, as they do what throws no shadow. Windows and the sun's shadow still have him.
            pool.records[loop,27:31] = [-1,-1,0,-21]
            pool.reach[loop] = radius[loop]*scale[loop]
        def facing():
            # A turn changes the mesh. Everyone still looking straight can keep sharing it.
            for pick,poses,period,phase,dye in self.batches:
                if some: pick = pick[here[pick]]
                act = getattr(poses[0],"awake",None)
                if act and not act.reading and phase is not None:
                    turned = (look[pick]!=0)|(tilt[pick]!=0)
                    for k in pick[turned]:
                        yield np.array([k]),poses,period,phase,dye,rotate(tilt[k],0,look[k])
                    pick = pick[~turned]
                if len(pick): yield pick,poses,period,phase,dye,None
        out = []
        for pick,poses,period,phase,dye,spin in facing():
            group = pool.subset(pick)
            group.owner,group.known_as,group.who = name,f"{name}.batch{pick[0]}",pick
            group.batch,group.detail = group.known_as,level
            if not hasattr(poses[0],"parts"): group.form = poses[0]              # all its poses have the same corners
            if period is None:
                group.mesh = poses[0].loop
                reach = group.reach[:,None]
                group.low,group.high = (start[pick]-reach).min(0),(start[pick]+reach).max(0)
                out.append(group)
                continue
            if phase is None:
                first,x = players.window(t,period)
                j,u = divmod(x-first,1)
            else:
                x = (t/period+phase)*len(poses)
                j,u = divmod(float(x),1)
            mesh = poses[int(j)%len(poses)]
            act = getattr(poses[0],"awake",None)
            p,n = mesh.positions,mesh.normals
            if u>1e-6 or act:
                b = poses[(int(j)+1)%len(poses)]
                p,n = mesh.positions+u*(b.positions-mesh.positions),mesh.normals+u*(b.normals-mesh.normals)
                if act: awake = act(p,n,t,int(j)%len(poses),spin,u)
            # Both keys enclose their linear blend. A gaze or breath can change the extent.
            radius = mesh.radius if not act and hasattr(mesh,"radius") else np.sqrt(np.einsum("ij,ij->i",p,p).max())
            reach = radius*scale[pick,None]
            group.reach = reach[:,0].astype("f4")
            group.low,group.high = (start[pick]-reach).min(0),(start[pick]+reach).max(0)
            if dye: group.records[:,30] = -21
            if hasattr(poses[0],"parts"):
                parts,hair,heads = poses[0].parts
                for kind,take,ink,corners in parts:
                    piece = group if kind==21 else group.subset(slice(None))
                    piece.mesh = Figure(p[take],n[take],ink.ravel()[:6*len(ink)].reshape(-1,6),corners)
                    if ink.shape[1]==9: piece.mesh.lying = ink
                    if kind!=21:
                        piece.records = group.records.copy()
                        piece.records[:,30] = -kind
                        piece.known_as += "."+str(kind)
                    out.append(piece)
                if hair is not None:
                    piece = group.subset(slice(None))
                    piece.records = group.records.copy()
                    piece.records[:,30] = -11
                    count = players.last_key(period)+1 if phase is None else len(poses)
                    def between(bone): return bone[int(j)%len(bone)]*(1-u)+bone[(int(j)+1)%len(bone)]*u
                    a = awake if act else between(heads)
                    chest = between(hair.chest)
                    under = None
                    if hasattr(hair,"nape"):
                        ground,at,size = hair.nape
                        points = (p[at]-chest[:,3])@chest[:,:3]*(100/size**2)-[0,0,players.human.EYES]
                        under = lambda ground=ground,points=points:ground.now(points)
                    place = piece.records[:,:12].reshape(-1,3,4)
                    normal = piece.records[:,12:24].reshape(-1,3,4)
                    place[:,:,3] += place[:,:,:3]@a[:,3]
                    place[:,:,:3] = place[:,:,:3]@a[:,:3]
                    normal[:,:,:3] = normal[:,:,:3]@a[:,:3]
                    # Wind is in world metres. Carry its wave down the hair in head coordinates
                    # so a shadow, a ray and the picture all use the same bent mesh.
                    wind = .019*np.r_[hair.wind,0.]
                    sway = np.array([.011*np.sin(2*np.pi*x/count),.006*np.sin(4*np.pi*x/count),0.])
                    cuts = {}
                    for row,frame in enumerate(place):
                        one = piece.subset(slice(row,row+1))
                        one.who = pick[row:row+1]
                        one.batch = f"{name}.batch{pick[row]}"
                        one.known_as = one.batch+".hair"
                        gust,wave = np.linalg.solve(frame[:,:3],np.stack((wind+sway,.28*wind),1)).T
                        height = 18*frame[2]
                        height[3] += 5*t
                        if not wind.any(): height[:] = 0
                        key = (*gust,*wave,*height)
                        if key not in cuts: cuts[key] = Worn.between(hair,a,chest,gust,((*wave,0),height),under)
                        one.mesh = cuts[key]
                        box = one.mesh.bounds()@frame[:,:3].T+frame[:,3]
                        one.low,one.high = box.min(0),box.max(0)
                        one.balls = np.r_[(one.low+one.high)/2,np.linalg.norm(one.high-one.low)/2][None]
                        out.append(one)
            else:
                group.mesh = mesh if p is mesh.positions else Figure(p,n,mesh.surface,mesh.corners)
                out.append(group)
            if phase is None:
                path = poses[0].travel
                at = (1-u)*path[int(j)]+u*path[(int(j)+1)%len(path)]
                start[pick] += (turn[pick]@(at*self.size[own[pick]])[:,:,None])[:,:,0]
        if not city:
            if len(R)>1:
                for part in out: part.outer = part.who//self.count
            self.locate(out[0],start,turn)
        yield out

    def locate(self,main,start,turn):
        feet = start.reshape(-1,self.count,3)
        rise = turn[:,:,2].reshape(feet.shape)*self.stature[None,:,None]
        main.whole = np.concatenate((feet[:,self.present],(feet+1.8*rise)[:,self.present])).reshape(-1,3)
        main.position = main.whole.mean(0)
        foot, mid = feet.mean(0), (feet+.9*rise).mean(0)
        main.joints = {str(i)+suffix:q[i] for i in np.flatnonzero(self.present) for suffix,q in ((".foot",foot),(".middle",mid))}


@lasting
def apart(moments,looks,ink,first,seed,clothed):
    """Give each from the first on a look and dyes unlike those of whoever is near them at one of the moments. The nearer two are,
    the less they share. Who wears what a costume says differs in dye and in body."""
    rng = np.random.default_rng([seed,89])
    pairs = []
    for at in moments:
        i,j = np.sort(cKDTree(at).query_pairs(11,output_type="ndarray"),1).T
        pairs.append((i,j,1/(1+((at[i]-at[j])**2).sum(1)/16)))
    i,j,w = map(np.concatenate,zip(*pairs))
    order = np.argsort(j,kind="stable")
    i,w,ends = i[order],w[order],np.searchsorted(j[order],np.arange(len(looks)+1))
    wear = [{str(g) for g in p["wear"]} for p in players.PEOPLE]
    head = np.array([[p["hair"]["length"]/6,2*p["male"],p["height"]*9] for p in players.PEOPLE])
    like = np.array([[len(a&b)/len(a|b) for b in wear] for a in wear])*.6+.4*np.exp(-np.abs(head[:,None]-head).sum(2))
    rgb = lambda v: np.stack([v>>k&255 for k in (16,8,0)],-1)/255
    looks,ink = looks.copy(),ink.copy()
    seen = rgb(ink[:,:2])
    for k in range(first,len(looks)):
        near,close = i[ends[k]:ends[k+1]],w[ends[k]:ends[k+1]]
        if not len(near): continue
        tries = dyes(rng,12)
        hue = np.clip(1-4*np.linalg.norm(rgb(tries[:,:2])[:,None]-seen[near],axis=3),0,1)@[.75,.25]
        cost = np.tensordot(close,((0 if clothed else like[looks[near]][:,:,None])+hue.T[:,None])**2,1)
        look,dye = np.unravel_index(np.argmin(cost+rng.uniform(0,.02,cost.shape)),cost.shape)
        if not clothed: looks[k] = look
        ink[k],seen[k] = tries[dye],rgb(tries[dye,:2])
    return looks[first:],ink[first:]


def company(key):
    """The same people for every frame. `name` keeps two alike crowds apart, which may be seen from different distances."""
    options,name,wind = key
    from .schema import OBJECT,validate,check_crowd
    item = json.loads(options)
    for k,v in item.items(): validate(v,OBJECT[k],"crowd."+k)
    check_crowd(item,"crowd")
    return Crowd(item,wind=wind)


def streets(mesh,density,seed,cold,wind):
    """The people on the pavements of a town, for as long as there is that town and until the weather turns."""
    mine,now = outside.setdefault(mesh,{}),(cold,wind)
    if mine.get((density,seed),(None,))[0]!=now: mine[density,seed] = now,strolling(mesh,density,seed,cold,wind)
    return mine[density,seed][1]


BROAD = 1.85                                 # metres of a pavement round a block that are walked on


def strolling(mesh,density,seed,cold,wind,blocks=None,among=()):
    """Stay between the trees and the shop fronts. Blocks gives the block of each person."""
    centres,pitch = mesh.blocks
    rng = np.random.default_rng(seed+(58 if blocks is None else 61))
    n = max(1,round(len(centres)*pitch*min(.39*density,2.6)))         # no more than have room to walk
    which = np.arange(n)%len(centres)
    rng.shuffle(which)
    if blocks is not None: which,n = blocks,len(blocks)
    offset = centres[which].copy()
    offset[:,2] = .16
    half = pitch*.5-11
    # Round each corner without cutting through the shops.
    side = [(x,half) for x in np.linspace(2-half,half-2,9)]
    path = [tuple((ways.spin(a)[:2,:2] @ p).tolist()) for a in range(0,-360,-90) for p in side]
    pairs = np.arange(2*min(n//6,len(centres)*4,round(len(centres)*density*.64)) if blocks is None else 0)
    corners = rng.choice(len(centres)*4,len(pairs)//2,replace=False)
    offset[pairs] = np.repeat(centres[corners//4],2,axis=0)
    offset[pairs,2] = .16
    angle = np.repeat(90*(corners%4),2)
    spot = np.tile([[half+1.35,half,0],[half+.38,half+1.42,0]],(len(corners),1))
    talk = np.column_stack((np.einsum("nij,nj->ni",ways.spin(angle),spot),angle+np.tile([215,35],len(corners))))
    item = dict(count=n,path=path+[path[0]],width=BROAD,seed=seed)
    if cold: item["who"] = "winter"
    return Crowd(item,(offset,talk),wind,among=among)


def source(name):
    from . import sculpture, models
    if name in sculpture.names():
        return sculpture.CODE+json.dumps(sculpture.read(name))
    if name in models.names(): return str((models.folder(name)/"model.json").stat().st_mtime_ns)
    raise Problem("cast",f"No sculpture or model called {name}")


def imported(name,move):
    """Bring the bends and the colours of a named character into the same loop as a person."""
    from . import sculpture, models, bones
    cuts = None
    period, step, travel = 1.,0.,np.zeros(3)
    if name in sculpture.names():
        made = sculpture.load(name)
        mover = made.bones.mover if made.bones else None
        if move!="idle" and (not mover or move not in mover.able):
            raise Problem("cast",f"{name} cannot {move}. Choose "+(", ".join(sorted(mover.able)) if mover else "idle"))
        if move in ("walk","run"):
            period, speed = (mover.round,mover.pace) if move=="walk" else (mover.quick_round,mover.dash)
            step = period*speed
            travel[1] = -step
        elif mover and move in moves.LIMBS: period = mover.lasts(move)
        # Cut the resting parts once, before bending. Only these vertices need follow the bones.
        if mover: made.hung()
        rows = []
        for name_,f in made.meshes.items():
            kind = made.doc["parts"].get(name_,{})
            if kind.get("grow")=="hair" and len(f.raw)>2000:
                stride = max(2,len(f.raw)//160000)
                points = f.positions[::stride]
                unit = max(.01,np.ptp(points,axis=0).max()/65)
                p,n,_,c = players.locks(points/unit)
                p *= unit
                own = cKDTree(points).query(p)[1]*stride
            else:
                part = f.seen(.008)
                p,n,c = part.positions,part.normals,part.corners
                own = part.own if part is not f else np.arange(len(p))
            ink = f.look[own]
            if f.mixed: ink = f.mixed.inked(ink)
            if "eye" in kind: ink[:,:3] = np.where((np.linalg.norm(ink[:,3:5],axis=1)<1)[:,None],.018,.29)
            ink[:,3:] = [.74,0,0]
            for j,dot in enumerate(players.DOTS):
                cell = players.cells(p*100,dot) if kind.get("from")=="body" else dot*(.2 if "eye" in kind else .7 if f.hair else 1)
                pick,N,t = players.cluster(p*100,n,c,cell*made.height/1.7)
                if len(t): rows.append((j,name_,p[pick],N,ink[pick],t,f.tie(own[pick]) if mover else None))
        if not any(r[0]==0 for r in rows): raise Problem("cast",f"{name} has no parts large enough for a crowd")
        cuts = []
        for j in range(3):
            start,size,tri,take = 0,0,[],[]
            for level,_,p,_,_,c,_ in rows:
                if level==j:
                    tri.append(c+size)
                    take.append(np.arange(start,start+len(p)))
                    size += len(p)
                start += len(p)
            cuts.append((np.concatenate(tri),np.concatenate(take)) if tri else cuts[-1])
        def parts(t):
            posed = made.at(t,[dict(move=move,around=True)] if mover else ())[0]
            for _,part,p,n,s,c,bind in rows:
                if mover:
                    matrices = posed[part].bones
                    p = bones.bent(p,bind,matrices)
                    n = np.einsum("nk,nkij,nj->ni",bind["weight"].astype("f4"),matrices[bind["bone"],:3,:3],n)
                yield p,n,s,c
    else:
        made = models.load(name)
        clip = next((c for c in made.clips if move.lower() in c.name.lower()),None)
        if not clip and move!="idle": raise Problem("cast",f"Give {name} a {move} clip or use idle")
        if clip: period = max(.1,clip.length)
        if move in ("walk","run"):
            # A clip can travel or walk on the spot. The lowest shoe moves back by the stride either way.
            p = np.array([made.points(t,clip.name,most=5000) for t in np.linspace(0,period-.00001,25)])
            travel = np.median(p[-1]-p[0],axis=0)
            low = p[:-1,:,2]
            planted = low<low.min(1,keepdims=True)+.025
            step = max(0,24*np.median(np.diff(p[:,:,1],axis=0)[planted])-travel[1])
        def parts(t):
            from .export import still
            for _,f,M in made.at(t,clip.name if clip else "none")[0]:
                rest = still(f)
                p,n = rest.positions,rest.normals
                w,paint = rest.wrap,rest.paint
                ink = (w[:,2].copy().view("u1").reshape(-1,4)[:,:3]/255)**2.2*paint.numbers[:3]
                if (pic:=paint.pictures[0]) is not None:
                    x,y = (w[:,:2]%1*pic.shape[1::-1]).astype(int).T
                    ink *= (pic[y,x,:3]/255)**2.2
                yield p @ M[:3,:3].T+M[:3,3],n @ np.linalg.pinv(M[:3,:3]),np.column_stack((ink,np.tile([.65,0,0],(len(p),1)))),rest.corners

    def pose(u):
        rows = list(parts(period*u))
        p,n,s = (np.concatenate(a).astype("f4") for a in list(zip(*rows))[:3])
        p -= travel*u
        sizes = [len(a) for a,*_ in rows]
        c = np.concatenate([row[3].ravel()+i for i,row in zip(np.cumsum([0,*sizes]),rows)]).astype("u4")
        mesh = Figure(p,norm(n),s,c)
        mesh.panels = np.repeat(np.arange(len(rows)),sizes)
        return mesh
    if cuts: pose.cuts = cuts
    pose.keys = 20 if step else max(10,round(7*period))
    return pose,period,step
