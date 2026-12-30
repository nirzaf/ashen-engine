"""Who rents the shops of a house, and the room behind the glass.

A trade is a row of ROOMS with `goods`: what, how it is laid out and how many to a bay. What is a row of WARES, a vehicle
of FLOW, an object of the scene or a form written on the spot. A way of laying out is a row of LAID. A name nobody described
gets its sign, people, a till and what any shop could have lying there, so nothing belies it.

The room is real as far as it can be told apart. It hangs on the inside of the wall and brings its own light, worked out
here for every corner, so it looks the same in a mirror, by any renderer and in every frame."""
from functools import lru_cache
from math import gcd
import json
import numpy as np

from .schema import LAID, ROOMS, SIGNS, TRADES, WARES
from .sculpt import norm, pigment

UNIT = np.array([[x,y,z] for z in (0,1) for x,y in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])
SIDES = np.array([[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]])
SEEN = .1                                               # metres a pixel, beyond which a window is only bright
tint = lru_cache(maxsize=512)(pigment)


def trade(word):
    """The whole row of a trade, by its name, by what its sign says or by its fields. Only a room that can sell is one. Any
    other word is what a sign says."""
    from .urban import row
    sells = {k:q for k,q in ROOMS.items() if "goods" in q}
    if isinstance(word,str):
        found = sells.get(word) or next((q for k,q in sells.items() if q["goods"] and word.casefold() in (k,str(q.get("name")).casefold())),None)
        return {**(found or ROOMS["shop"]),**({} if word in sells else dict(name=word))}
    out = row(ROOMS,{"like":"shop",**word})
    if "goods" not in out: raise ValueError(f"Nothing is sold in {word['like']}. Leave out like, or give goods such as [[\"book\",\"shelf\"]]")
    out = {**ROOMS["shop"],**out}
    if "name" not in out and out["goods"] and isinstance(out["goods"][0][0],str): out["name"] = out["goods"][0][0].upper()
    return out


def shuffled(given,others,q):
    """The trade of the q-th tenant of a town. The given ones come round once in every hand that is dealt, in an order of its own.
    Between them live a home, a trade of any high street and one that has closed for good."""
    more = (len(given)+1)//2
    size = len(given)+more
    def dealt(hand): return np.random.default_rng([hand%2**31,size,71]).permutation(size)
    hand,place = divmod(q,size)
    order = dealt(hand)
    if order[0]==dealt(hand-1)[-1]: order[[0,-1]] = order[[-1,0]]
    k = int(order[place])
    if k<len(given): return given[k]
    k = hand*more+k-len(given)
    if k%3==1 or not others: return ROOMS["home"]
    other = others[k*13%len(others)]
    return {**other,"hours":[]} if k%3==2 else other


def leases(choices,words,counts,streets,lot,seed,opened,only=False):
    """One tenant after the other along the streets, each with as many bays as the trade takes. Who has the corner has it
    on both streets. Gives [tenant, side, first bay, end, trade]. `choices` naming no trade mean one of `words`. What was
    asked for is mixed with what else a street has, unless there is to be nothing `only` that."""
    out,m,sides = [],0,len(counts)
    step = next(k for k in range(max(1,int(len(choices)*.382)),99) if gcd(k,len(choices))==1)
    hop = next(k for k in range(max(1,int(len(words)*.382)),999) if gcd(k,len(words))==1)
    def told(choice):
        """What a choice says of itself, where it leaves the trade open. That holds whoever moves in."""
        t = trade(choice)
        if t["goods"] or "name" in t: return t,None
        return t,{**{k:v for k,v in t.items() if v!=ROOMS["shop"].get(k)},**({k:v for k,v in choice.items() if k!="like"} if isinstance(choice,dict) else {})}
    some = [told(q) for q in choices]
    given = [t for t,own in some if own is None]
    ways = [own for _,own in some if own]+[{}]*(not given and words is not TRADES and any(own=={} for _,own in some))
    given += [{**trade(k),**own} for own in ways for k in words]
    others = [ROOMS[k] for k in TRADES if ROOMS[k]["name"] not in {t.get("name") for t in given}]
    def rents(m):
        if given and not only: return shuffled(given,others,lot*2+m)
        # Neighbours take different trades, whichever of the two houses they are in.
        t,own = some[(lot*2+m)*step%len(some)]
        return t if own is None else {**trade(words[(lot*2+m)*hop%len(words)]),**own}
    for i,n in enumerate(counts):
        if i not in streets: continue
        j = 0
        while j<n:
            t = rents(m)
            wide = max(1,t["wide"])
            k = n if n-j-wide<max(1,wide/2) else j+wide          # nobody rents the scrap that is left over
            out.append([m,i,j,k,t])
            j,m = k,m+(k<n or (i+1)%sides not in streets)
    for q in out:
        if q[0]==m and sides>1: q[0],q[4] = 0,out[0][4]           # the last corner closes the ring
        lit = opened(q[4])
        q[4] = {**q[4],"lit":lit,"shut":not lit and (not q[4]["hours"] or np.random.default_rng([seed,q[0],31]).random()<.6)}
    return out


def fitted(rents,starts,bays,seed,parts):
    """What each tenant puts on its stretch of wall: every part once, with the bays that have it."""
    from .urban import fittings
    book = {}
    def put(names,where):
        for name in names:
            key = json.dumps(name)
            if key not in book: book[key] = name,np.zeros(bays,bool)
            book[key][1][where] = True
    for n,(m,i,j,k,t) in enumerate(rents):
        r = np.random.default_rng([seed,m,37])
        where = np.arange(starts[i]+j,starts[i]+k)
        door = where[len(where)//2 if len(where)>2 else r.integers(len(where))]
        for name in [*t.get("parts",[]),*(t["stock"][r.integers(len(t["stock"]))] if t.get("stock") else [])]:
            wide = parts[name].get("wide") if isinstance(name,str) and name in parts else name.get("wide") if isinstance(name,dict) else None
            if not wide: put([name],where)
            elif t["shut"]: put(["roller"],where)
            elif n and rents[n-1][0]==m: put([wide],where)          # one door is enough
            else:
                put([name],[door])
                put([wide],where[where!=door])
    return [dict(part,bays=where) for name,where in book.values() for part in fittings([name])]


def lathe(section,n):
    """A turned piece and the number of its colour. It is open underneath."""
    a = np.arange(n+1)*2*np.pi/n
    z,r = np.array([q[:2] for q in section],float).T
    p = np.stack((r[:,None]*np.sin(a),-r[:,None]*np.cos(a),np.repeat(z[:,None],n+1,1)),2)
    q = np.stack((p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]),2).reshape(-1,4,3)
    top = np.stack((p[-1,:-1],p[-1,1:],np.broadcast_to([0,0,z[-1]],(n,3)),np.broadcast_to([0,0,z[-1]],(n,3))),1)
    colors = [c[2] if len(c)>2 else None for c in section[1:]]
    return np.concatenate((q,top)),[c for c in colors for _ in range(n)]+colors[-1:]*n


def pipe(path,r,n=4):
    from .urban import cross
    p = np.asarray(path,float)
    axis = norm(np.gradient(p,axis=0))
    side = norm(cross(axis,np.where(abs(axis[:,:1])<.8,[[1.,0,0]],[[0,1.,0]])))
    a = np.arange(n+1)*2*np.pi/n
    rim = p[:,None]+r*(np.cos(a)[:,None]*side[:,None]+np.sin(a)[:,None]*cross(axis,side)[:,None])
    return np.stack((rim[:-1,:-1],rim[:-1,1:],rim[1:,1:],rim[1:,:-1]),2).reshape(-1,4,3)


def forms(what):
    """The forms of a ware by name or as they are written."""
    from .traffic import FLOW
    from .urban import row
    if isinstance(what,str):
        if what in WARES: what = WARES[what]
        elif what in FLOW: what = {**FLOW[what],"thick":.022}
        else: raise ValueError(f"No ware called {what}. Try describe ware, name an object added before the town or give its form")
    return [row(WARES,q) if "like" in q else q for q in (what if isinstance(what,list) else [what])]


@lru_cache(maxsize=256)
def shaped(name,fine):
    """The faces of a ware, coarser as `fine` goes from 0 to 3, a color for each or None for the copy's own, and the colors to choose from."""
    points,inks = [],[]
    rows = forms(json.loads(name))
    n = (10,7,5,4)[fine]
    for q in rows:
        first = len(points)
        own = (q.get("colors") or [None])
        own = own[0] if q is not rows[0] and "at" not in q else None
        def add(p,ink):
            points.append(p)
            inks.extend(ink if isinstance(ink,list) else [ink]*len(p))
        if "turned" in q: add(*lathe(q["turned"],n if "at" not in q else max(3,n-3)))
        if "cut" in q:
            # A sheet with a soft edge: the outline, and the same drawn in on the face.
            rim,deep = np.asarray(q["cut"],float),q.get("deep",.03)
            mid = rim.mean(0)
            out = [np.column_stack((c[:,0],np.full(len(c),y),c[:,1])) for c,y in ((rim,deep*.5),(rim,-deep*.15),(mid+(rim-mid)*.8,-deep*.5))]
            for a,c in zip(out,out[1:]): add(np.stack((a,np.roll(a,-1,0),np.roll(c,-1,0),c),1)[:,::-1],None)
            face = out[-1]
            hub = np.broadcast_to([*face.mean(0)-[0,deep*.12,0]],face.shape)
            add(np.stack((np.roll(face,-1,0),face,hub,hub),1),None)
        for ink,x,y,w,d,lo,hi in q.get("boxes",[]): add((UNIT*[w,d,hi-lo]+[x,y,lo])[SIDES[:5]],{"pane":"#354249","lamp":"#ffdfae"}.get(ink,ink))
        for path in q.get("tubes",[]): add(pipe(path,q.get("thick",.013),4 if fine else 6),None)
        for x,y,r in q.get("wheels",[]):
            a = np.arange(17)*2*np.pi/16
            add(pipe(np.column_stack((np.zeros(17)+x,y+r*np.cos(a),r+r*.95*np.sin(a))),.05*r),"#1c1c1d")
        if "at" in q:
            part,ink = np.concatenate(points[first:]),inks[-sum(map(len,points[first:])):]
            del points[first:],inks[len(inks)-len(ink):]
            for k,at in enumerate(q["at"]): add(part+at,[c or q["colors"][k*7%len(q["colors"])] for c in ink])
        elif own: inks[-sum(map(len,points[first:])):] = [c or own for c in inks[-sum(map(len,points[first:])):]]
    return np.concatenate(points),inks,rows[0].get("colors") or ["#8a8d90"]


def ware(what,fine,models):
    """A ware ready to be copied. An object of the scene keeps its size and stands on its lowest point."""
    if isinstance(what,str) and what in models and what not in WARES:
        m,ink = models[what]
        p = np.asarray(m.positions,float)[np.asarray(getattr(m,"corners",np.arange(len(m.positions)))).reshape(-1,3)[:,[0,1,2,2]]]
        return p-[*(p.reshape(-1,3).max(0)+p.reshape(-1,3).min(0))[:2]*.5,p[...,2].min()],[None]*len(p),[ink]
    return shaped(json.dumps(what),fine)


def outlined(q,ink,bands):
    """A ware as it stands out against the shelf: no more bands from foot to top than hold its shape, each in the color most
    of it has there. The front is bent a little, so it has a lit and a shaded side as the ware has."""
    (x0,y0,z0),(x1,y1,z1) = q.reshape(-1,3).min(0),q.reshape(-1,3).max(0)
    a,c = q.reshape(-1,3),np.roll(q,-1,1).reshape(-1,3)
    z = np.linspace(z0,z1,33)
    level = z.clip(z0+(z1-z0)*.002,z1-(z1-z0)*.002)[:,None]
    sides = np.array([[np.inf]*33,[-np.inf]*33])
    for k in range(0,len(a),9999):
        (e,_,foot),(g,_,head) = a[k:k+9999].T,c[k:k+9999].T
        rise = head-foot
        f = np.where(rise,(level-foot)/np.where(rise,rise,1),-1)
        met = (f>=0)&(f<=1)
        across = e+f*(g-e)
        sides = np.array([np.minimum(sides[0],np.where(met,across,np.inf).min(1)),np.maximum(sides[1],np.where(met,across,-np.inf).max(1))])
    met = np.isfinite(sides[0])
    if met.any(): sides = np.array([np.interp(z,z[met],s[met]) for s in sides])
    else: sides = np.array([[x0]*33,[x1]*33])                    # it lies flat
    at = [0,32]
    while len(at)<=bands:
        off = abs(sides-[np.interp(z,z[at],s[at]) for s in sides]).max(0)
        if off.max()<.06*max(x1-x0,z1-z0): break
        at = sorted((*at,int(off.argmax())))
    area = abs((q[:,2,0]-q[:,0,0])*(q[:,3,2]-q[:,1,2])-(q[:,2,2]-q[:,0,2])*(q[:,3,0]-q[:,1,0]))
    foot,head = q[...,2].min(1),q[...,2].max(1)
    faces,inks = [],[]
    ym,names = (y0+y1)/2,sorted(set(ink),key=str)
    which = np.array([names.index(k) for k in ink])
    for i,k in zip(at,at[1:]):
        (l0,l1),(r0,r1) = sides[:,[i,k]]
        shown = area*np.clip(np.minimum(head,z[k])-np.maximum(foot,z[i]),0,None)/np.maximum(1e-9,head-foot)
        faces += [[(l0,ym,z[i]),((l0+r0)/2,y0,z[i]),((l1+r1)/2,y0,z[k]),(l1,ym,z[k])],[((l0+r0)/2,y0,z[i]),(r0,ym,z[i]),(r1,ym,z[k]),((l1+r1)/2,y0,z[k])]]
        if not shown.any(): shown = np.linalg.norm(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1]),axis=1)
        inks += [names[int(np.bincount(which,shown,len(names)).argmax())]]*2
    faces.append([(l1,ym,z1),((l1+r1)/2,y0,z1),(r1,ym,z1),((l1+r1)/2,y1,z1)])
    if len(at)==2: faces = (UNIT*[x1-x0,y1-y0,z1-z0]+[(x0+x1)/2,ym,z0])[SIDES[[0,4]]]      # one band is a box
    return np.asarray(faces,float),inks[:1]*2 if len(at)==2 else [*inks,inks[-1]]


def emblem(t):
    """The first thing a shop sells, drawn in neon: lines of [across, up] in a square of one metre."""
    if t.get("tubes"): lines = t["tubes"]
    elif not t["goods"] or isinstance(t["goods"][0][0],str) and t["goods"][0][0] not in WARES: lines = []
    else:
        lines = []
        for q in forms(t["goods"][0][0]):
            if "turned" in q and "at" not in q:
                half = [[r,z] for z,r,*_ in q["turned"]]
                lines.append([*half,*[[-r,z] for r,z in half[::-1]],half[0]])
            if "cut" in q: lines.append([*q["cut"],q["cut"][0]])
            for path in q.get("tubes",[]): lines.append([[x+y*.4,z] for x,y,z in path])
            for _,x,y,w,d,lo,hi in q.get("boxes",[])[:6]:
                if max(w,hi-lo)>.02: lines.append([[x+a*w/2,z] for a,z in ((-1,lo),(1,lo),(1,hi),(-1,hi),(-1,lo))])
    if not lines: return []
    p = np.concatenate([np.asarray(q,float) for q in lines])
    mid,size = (p.max(0)+p.min(0))/2,np.ptp(p,0).max()
    return [((np.asarray(q)-mid)/size).tolist() for q in lines]


class Run:
    """The part of a tenant's room behind one stretch of wall. X runs along the wall, Y in from it and Z up from the floor.
    An end is how fast the side moves in with depth, and whether the room goes on round that corner."""
    def __init__(self,t,length,ends,front,back,height,seed,lit):
        self.t,self.length,self.ends,self.front,self.back,self.height,self.seed,self.lit = t,length,ends,front,back,height,seed,lit

    def reach(self,y,keep=.1):
        """How far the room goes to either side at some depth."""
        (a,on),(c,off) = self.ends
        return y*a+keep*(not on),self.length-y*c-keep*(not off)

    def lights(self):
        """Where its lamps hang."""
        n = max(1,round(self.length/1.6))
        return np.array([[self.length*(i+.5)/n,self.front+f*(self.back-self.front),self.height-.1] for i in range(n) for f in (.22,.72)])

    def laid(self):
        """Every way of laying out in this room, once: the row, where it stands and what lies on it."""
        from .urban import row
        plain = self.t["inside"]
        goods = [list(q)+[None]*(3-len(q)) for q in self.t["goods"] or plain[np.random.default_rng([*self.seed[:2],9]).integers(len(plain))]]
        if not goods: return
        if goods[0][1] in ("shelf","table","counter","wall"): goods.insert(0,[goods[0][0],"window",None])
        book = {}
        for what,how,many in goods: book.setdefault(json.dumps(how),[]).append((what,many))
        for how,wares in book.items():
            lay = row(LAID,json.loads(how))
            y = lay["at"] if lay["at"]<0 else lay["at"]+self.front
            yield lay,float(np.clip(y if y>=0 else self.back+y,self.front+.1,self.back-.05)),wares

    def people(self):
        """Who stands inside: one behind the counter or before the shelves, the rest wherever there is room."""
        r = np.random.default_rng([*self.seed,5])
        out = []
        if not self.lit or self.back-self.front<1.7: return out
        for i in range(self.t["people"]):
            y = self.back-.66 if not i else r.uniform(self.front+1,self.back-1.7) if self.back-self.front>2.9 else self.front+1
            lo,hi = self.reach(y,.45)
            if hi>lo: out.append((r.uniform(lo,hi),y,r.uniform(-30,30) if not i else r.uniform(0,360)))
        return out

    def draw(self,pixel,models):
        """Faces and the light they send, both in the room's own metres."""
        r = np.random.default_rng(self.seed)
        faces,inks,shade = [],[],[]
        t,H = self.t,self.height
        def put(p,ink,dim=1.):
            """`dim` is how much of the lamps gets there."""
            faces.append(p)
            inks.append(np.broadcast_to(ink,(len(p),3)))
            shade.append(np.broadcast_to(dim,p.shape[:2]))
        def sheet(a,c,e,g,ink,m,n):
            """A wall in m by n pieces, so that the light on it can change along the way."""
            s,q = np.linspace(0,1,m+1)[:,None,None],np.linspace(0,1,n+1)[None,:,None]
            p = (1-q)*((1-s)*np.array(a,float)+s*np.array(c,float))+q*((1-s)*np.array(g,float)+s*np.array(e,float))
            put(np.stack((p[:-1,:-1],p[1:,:-1],p[1:,1:],p[:-1,1:]),2).reshape(-1,4,3),tint(ink))
        def box(x,y,w,d,lo,hi,ink,dim=1.):
            put((UNIT*[w,d,hi-lo]+[x,y,lo])[SIDES[:5] if near else SIDES[[0,4]]],tint(ink) if isinstance(ink,str) else ink,dim)
        near = pixel<.03
        m = max(2,round(self.length/(.7 if near else 1.6)))
        (a,c),(e,g) = self.reach(self.front,.05),self.reach(self.back,.05)
        wall = t.get("walls","#cdbfa6")
        sheet((a,self.front,0),(c,self.front,0),(g,self.back,0),(e,self.back,0),"#7b5e44" if t.get("hours",[0])[0]>8 else "#8d857a",m,4)
        sheet((e,self.back,H),(g,self.back,H),(c,self.front,H),(a,self.front,H),"#b9b4aa",m,3)
        sheet((e,self.back,0),(g,self.back,0),(g,self.back,H),(e,self.back,H),wall,m,5)
        backed = sum(map(len,faces))                         # the last sheet sets how bright the room is
        for x0,x1,(_,goes_on),turned in ((a,e,self.ends[0],False),(c,g,self.ends[1],True)):
            if goes_on: continue
            q = [(x0,self.front,0),(x1,self.back,0),(x1,self.back,H),(x0,self.front,H)]
            sheet(*([q[1],q[0],q[3],q[2]] if turned else q),wall,4,5)
        wood = ("#5c4029","#7a5a3a","#3d3733","#8f8778")[int(r.integers(4))]
        for lay,y,wares in self.laid():
            lo,hi = self.reach(y,.12)
            if hi-lo<.3: continue
            ups = [z for z in lay["up"] if z<H-.3] or [max(0,H-.35)]
            deep,hang = lay.get("deep",0),lay.get("hang")
            if deep:
                for z in ups: box((lo+hi)/2,y,hi-lo,deep,max(0,z-.035),z,wood)
                if lay.get("body"): box((lo+hi)/2,y+.03,hi-lo-.04,deep-.08,0,max(ups)-.03,wood)
                elif len(ups)>1:
                    for x in np.linspace(lo,hi,2+int((hi-lo)/1.25)): box(x,y,.035,deep,0,min(H,max(ups)+.38),wood)
                else:
                    for x in np.linspace(lo+.06,hi-.06,2+int((hi-lo)/1.7)): box(x,y,.05,deep*.8,0,ups[0]-.03,wood)
            elif hang: box((lo+hi)/2,y,hi-lo,.028,ups[0],ups[0]+.028,"#4a4845")
            for i,(what,many) in enumerate(wares):
                x0,x1 = lo+(hi-lo)*i/len(wares)+.03,lo+(hi-lo)*(i+1)/len(wares)-.03
                # As fine as its pixels ask for, and never more faces than twice the pixels the shop is wide.
                q,ink,dyes = ware(what,3,models)
                size = np.ptp(q.reshape(-1,3),axis=0)
                across,copies = size.max()/pixel,(x1-x0)/max(.02,size[0]*lay.get("gap",1.2))
                for fine in range(int(across<200)+int(across<90)+int(across<40),4):
                    q,ink,dyes = ware(what,fine,models)
                    if len(q)*copies*len(ups)<2*self.length/pixel: break
                else: across = min(across,13)
                turn = np.radians(lay.get("turn",0))
                q = q@np.array([[np.cos(turn),np.sin(turn),0],[-np.sin(turn),np.cos(turn),0],[0,0,1]])
                # Where that cannot be afforded it is its outline, down to a front and a top. A bottle stays a bottle.
                if across<14: q,ink = outlined(q,ink,int(np.clip(min(size.max()/pixel/3,self.length/pixel/max(1,copies*len(ups))),1,6)))
                flat = q.reshape(-1,3)
                size,thick,tall = np.ptp(flat[:,0]),np.ptp(flat[:,1]),flat[:,2].max()
                gap = max(.02,size*lay.get("gap",1.2))
                fit = max(1,int((x1-x0)/gap))
                want = fit if many is None else min(fit,max(1,-(-many*max(1,round(self.length/4.75))//len(ups))))
                at = x0+(x1-x0)*(np.arange(want)+.5)/want if want<.7*fit else (x0+x1)/2+gap*(np.arange(want)-(want-1)/2)
                # A table is full to the back, each row in the gaps of the one before.
                rows = min(3,max(1,int(deep*.9/(thick*1.2)))) if many is None and len(ups)==1 and deep else 1
                at = np.array([(x+gap*.25*(e%2*2-1)*(rows>1),y+thick*1.2*(e-(rows-1)/2)) for e in range(rows) for x in at])
                palette = np.array([tint(k) for k in dyes])
                own = np.array([tint(k) if k else (0,0,0) for k in ink])
                bare = np.array([k is None for k in ink])
                # Its dice are thrown for every place, however few of them are drawn, so nothing changes color on the way there.
                chance = r.random((len(ups),len(at),5))
                lump = max(1,int(np.ceil(3*pixel/gap)))              # what is smaller than a few pixels goes together
                if lump>1:                                           # a front and a top will do
                    q = (UNIT*[gap*lump*.9,thick,tall]+[0,flat[:,1].mean(),0])[SIDES[[0,4]]]
                    own,bare,at,chance = np.zeros((2,3)),np.ones(2,bool),at[lump//2::lump],chance[:,lump//2::lump]
                for k,z in enumerate(ups):
                    keep = chance[k,:,0]<(.94 if many is None and lump==1 else 1)
                    n = int(keep.sum())
                    if not n: continue
                    die = chance[k,keep]
                    big = .94+.11*die[:,1,None,None,None]
                    lean = (.24*die[:,2,None,None]-.12)*(lump==1)
                    p = q[None]*big
                    p = np.stack((p[...,0]+p[...,1]*lean,p[...,1]-p[...,0]*lean,p[...,2]),-1)
                    if hang: p[...,2] -= tall*big[...,0]
                    p[...,2] += z
                    p[...,:2] += (at[keep]+np.column_stack(((die[:,3]-.5)*.3*max(0,gap-size),np.zeros(n))))[:,None,None]
                    color = np.where(bare[None,:,None],palette[(die[:,4]*len(palette)).astype(int)][:,None]*(.8+.35*(die[:,3]*7%1)[:,None,None]),own[None])
                    # Things stand in their own shade at the foot, and under the board above them towards the wall.
                    dim = .5+.5*np.clip((p[...,2]-z+(tall if hang else 0))/max(.05,tall*.45),0,1)
                    if len(ups)>1 and k+1<len(ups) and deep:
                        dim = dim*np.clip(1.1-.75*np.clip((p[...,1]-(y-deep/2))/deep,0,1)-.55*np.clip(1-(ups[k+1]-p[...,2])/.16,0,1),.22,1)
                    put(p.reshape(-1,4,3),color.reshape(-1,3),dim.reshape(-1,4))
        p,ink,dim = (np.concatenate(q) for q in (faces,inks,shade))
        n = np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1])
        n /= np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True))
        light = np.zeros(p.shape[:2])
        for lamp in self.lights():
            d = lamp-p
            far = (d*d).sum(-1)
            light += np.maximum(0,(d*n[:,None]).sum(-1)/np.sqrt(far))/(far+.25)
        light = .16+.84*dim*light/max(.05,light[backed-5*m:backed].mean())
        # Corners and the foot of every wall keep some of the dark.
        y,z = p[...,1],p[...,2]
        light *= .62+.38*np.clip(np.minimum(np.minimum(z,H-z)*2.2+.1,1),0,1)*np.clip((self.back-y)*1.6+.45,0,1)
        light *= .85*t["bright"] if self.lit else .03
        if self.lit and near:
            for x,y,z in self.lights():
                p = np.concatenate((p,(UNIT*[.5,.09,.05]+[x,y,z+.04])[SIDES]))
                ink,light = np.concatenate((ink,np.ones((6,3)))),np.concatenate((light,np.full((6,4),4.)))
        return p,ink,light


def glow(t):
    """The color of a tenant's lamps with its strongest part at one, and as one number for the renderer."""
    c = np.array(tint(t["light"]))
    c = c/c.max()
    return c,float(np.rint(c*31)@[1,32,1024])


def boarded(rents,lengths,counts,seed,neon,age):
    """The signs of every tenant: its board on each street, and one that hangs out over the pavement where such things are done."""
    from .urban import row
    met = set()
    for m,i,j,k,t in rents:
        r = np.random.default_rng([seed,m,53])
        bay,name = lengths[i]/counts[i],t.get("name","")
        at = dict(side=i,across=(j+k)/2*bay-lengths[i]/2,tenant=m,name=name or "sign")
        own = [{**at,"width":min((k-j)*bay*.93,7.5),"text":name,**row(SIGNS,q)} for q in t["sign"]]
        if name and m not in met and r.random()<neon:
            at.update(within=(j*bay-lengths[i]/2+.3,k*bay-lengths[i]/2-.3),across=at["across"]+r.uniform(-.3,.3)*(k-j)*bay,up=r.uniform(.98,1.24),fault=age**3*.22)
            if t.get("blade"): own.append({**at,**row(SIGNS,t["blade"][r.integers(len(t["blade"]))])})
            else:
                lines,ink = emblem(t),t.get("ink",t["light"])
                size = r.uniform(1.15,1.5)
                own.append({**at,"turn":90,"out":1.14,"height":size,"back":"#141b21","color":ink,"glow":5,"radius":.02,
                            **(dict(width=size,tubes=[(np.array(q)*size*.8).tolist() for q in lines]) if lines else dict(width=1.9,height=.86,text=name))})
        met.add(m)
        for q in own: yield q if t["lit"] else {**q,"glow":0}


def facing(v):
    """The way a shop window faces, carried above the light of its room in 64ths of a circle, so that its glass can show the street."""
    return 64*(1+np.rint(np.arctan2(v[1],v[0])*32/np.pi)%64)


def panes(rents,counts,path):
    """What a window comes to from so far off that nothing in it can be told: a color, its light at the four corners and the lamps' own."""
    n = int(counts.sum())
    ink,light,tone = np.zeros((n,3)),np.zeros((n,4)),np.zeros(n)
    first = np.cumsum(counts)-counts
    for _,i,j,k,t in rents:
        at = slice(first[i]+j,first[i]+k)
        ink[at],tone[at] = np.array(tint(t["walls"]))*.8,glow(t)[1]
        u = path[(i+1)%len(path)]-path[i]
        light[at] = np.array([.42,.42,.8,.8])*(.85*t["bright"] if t["lit"] else .03)+facing([u[1],-u[0]])
    return ink,light,tone


def shine(rents,p,lengths,counts,low,h):
    """The lamps of a town's light for each shop that is open: one tube along its windows, as strong as they are wide."""
    from .scene import glow as lamp
    out = []
    for _,i,j,k,t in rents:
        if not t["lit"]: continue
        a,c = p[i],p[(i+1)%len(p)]
        u,bay = (c-a)/lengths[i],lengths[i]/counts[i]
        # Up in the room, where its lamps hang. Right behind the glass it would burn out every face at the window.
        # It shines the way a window does: straight out the most, nothing along its own wall, so the reveal and the
        # awning are lit and the wall above is left to the signs.
        way = np.array([u[1],-u[0]])
        a,c = (np.array([*(a+u*x-way*1.3),low+h*.62]) for x in (j*bay+.4,k*bay-.4))
        out.append(lamp(a,t["light"],6*(k-j)*t["bright"],.25,to=c,aim=(*((a+c)[:2]/2+way),low+h*.62),spread=179))
    return out


def rooms(b,rents,p,lengths,counts,low,h,deep,inner,seed,pixel,seen):
    """Draw the rooms behind the walls that can be seen into, and say who stands there."""
    sides = len(p)
    along = np.roll(p,-1,0)-p
    along /= lengths[:,None]
    by = {(i,j):n for n,(_,i,j,k,_) in enumerate(rents)}
    end = {(i,k):n for n,(_,i,j,k,_) in enumerate(rents)}
    def bend(i):
        """How a room turns with the corner before side i."""
        a,c = along[i-1],along[i]
        turn = np.arctan2(a[0]*c[1]-a[1]*c[0],a@c)
        return np.tan(turn/2)
    ends,back = [],{}
    for n,(m,i,j,k,t) in enumerate(rents):
        before = end.get(((i-1)%sides,counts[i-1])) if not j else None
        after = by.get(((i+1)%sides,0)) if k==counts[i] else None
        ends.append([(0,False) if q is None else (max(0,bend(c)),rents[q][0]==m) for q,c in ((before,i),(after,(i+1)%sides))])
        # Where two walls meet a room is only as deep as leaves it a back wall, and as deep on both.
        back[m] = min(back.get(m,inner),max(deep+.6,((k-j)*lengths[i]/counts[i]-1)/max(.01,ends[n][0][0]+ends[n][1][0])))
    for n,(m,i,j,k,t) in enumerate(rents):
        if t["shut"] or not any(seen[q[1]] for q in rents if q[0]==m): continue
        bay = lengths[i]/counts[i]
        run = Run(t,(k-j)*bay,ends[n],deep,back[m],h-.12,[seed,m,i],t["lit"])
        q,ink,light = run.draw(pixel,b.models)
        u = along[i]
        v = np.array([u[1],-u[0]])
        at = p[i]+u*j*bay
        def place(x,y): return at+x[...,None]*u-y[...,None]*v
        b.baked.append((len(b.faces),ink,light+facing(v),np.full(len(q),glow(t)[1])))
        b.faces.append((np.dstack((place(q[...,0],q[...,1]),low+.02+q[...,2])),2,"#808080",b.dice))
        people = tuple((*place(np.array(x),np.array(y)).tolist(),float(low+.02),float(np.degrees(np.arctan2(u[1],u[0]))+turn)) for x,y,turn in run.people())
        if people: b.folk.append((f"{b.marks[-1][2]}.shop{i}.{j}",people))      # by its house, side and window
