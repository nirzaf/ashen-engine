"""What a house shows above the street: lines of light on its edges, its tenants' names in large letters and what stands on its roof.

Each is a row of fields. Nobody has to ask for them. A house takes them by the same powers of density, technology, trade and neon
that decide about its balconies, and by how high it is."""
from functools import lru_cache
import json
import numpy as np

from .schema import INKS, LIGHTS, PALE, ROOFTOP, SIGNS, SHOWN, WORN
from .sculpt import norm, pigment

tint = lru_cache(maxsize=512)(pigment)
WAYS = dict(street=(0,-1),right=(1,0),back=(0,1),left=(-1,0))      # as somebody in the street sees the house
WINDS = dict(north=(0,1),east=(1,0),south=(0,-1),west=(-1,0),northeast=(1,1),southeast=(1,-1),southwest=(-1,-1),northwest=(-1,1))


def towards(side,p,axes):
    """The number of a wall, said as a number, by what it looks on or by a point of the compass."""
    if side is None or not isinstance(side,str): return side
    if side not in WAYS and side not in WINDS: raise ValueError(f"No side called {side}. Try street, back, left, right or a compass point such as northwest")
    way = norm(np.array(WAYS[side],float)@axes if side in WAYS else np.array(WINDS[side],float))
    along = np.roll(p,-1,0)-p
    size = np.linalg.norm(along,axis=1)
    out = along[:,::-1]*[1,-1]/size[:,None]
    # Of the walls that look the same way it is the longest, and then the one furthest out.
    return int(np.argmax(np.round(out@way,2)*9+size/size.max()+.1*((p+along/2)@way)/np.abs(p).max()))


def chosen(rows,local,r,share):
    """Of rows with a chance in powers of what a place is like, those that this house has. `share` is how much the town shows at all."""
    out = []
    for q in rows:
        chance = q.get("chance",1)
        if isinstance(chance,dict): chance = np.prod([local[k]**v for k,v in chance.items()])
        if r.random()<share*chance*q.get("often",1): out.append({k:v for k,v in q.items() if k not in ("chance","often")})
    return out


def lines(s,local,seed):
    """The lines of light on a house, each with one color. Said by hand it has them, unsaid it depends on where it stands."""
    from .urban import row
    r = np.random.default_rng([seed,61])
    own = str(r.choice(INKS if r.random()<local["neon"] else PALE))
    out = []
    for q in chosen(WORN,local,r,s.get("skyline",0)) if s.get("lights") is None else s["lights"]:
        q = {"width":.11,"out":.28,"glow":5,"span":[0,1],"color":own,**row(LIGHTS,q)}
        if isinstance(q["color"],list): q["color"] = q["color"][int(r.integers(len(q["color"])))]
        if r.random()<(q.get("chance",1) if not isinstance(q.get("chance"),dict) else 1): out.append(q)
    return out


def sections(s,p,axes,heights,coarse=1):
    """The outline of a house from the ground up: from where, to where, at the foot and at the head."""
    n = len(heights)-1
    f,out = 1,[]
    if s.get("twist") or s.get("shift") or s.get("taper"):
        def at(j):
            t = j/max(1,n-1)
            a = t*s.get("twist",0)
            q = p@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])*(1-t*s.get("taper",0))
            return q+s.get("shift",0)*np.sin(t*13)*s["width"]*axes[0]
        stops = np.unique(np.r_[np.arange(0,n,coarse),n-1])
        return [(heights[a],heights[c],at(a),at(c)) for a,c in zip(stops,stops[1:])]+[(heights[n-1],heights[n],at(n-1),at(n-1))]
    cuts = sorted({0,n,*(int(k) for k in s.get("setbacks",{}) if int(k)<n)})
    for a,c in zip(cuts,cuts[1:]):
        f = s.get("setbacks",{}).get(str(a),f)
        out.append((heights[a],heights[c],p*f,p*f))
    return out


def level(cuts,z):
    """The outline of a house at one height."""
    lo,hi,q,t = next((c for c in cuts if c[0]<=z<c[1]),cuts[-1] if z>cuts[0][0] else cuts[0])
    f = np.clip((z-lo)/(hi-lo),0,1)
    return q*(1-f)+t*f


def drawn(line,cuts,heights,axes):
    """One line as strokes from point to point round a house that stands at the origin."""
    out,low,top = [],heights[0],heights[-1]
    side = towards(line.get("side"),cuts[0][2],axes)
    def outward(q,far):
        """The outline a little further out, its corners along the middle of the two walls."""
        u = norm(np.roll(q,-1,0)-q)
        n = u[:,::-1]*[1,-1]
        m = n+np.roll(n,1,0)
        return q+m*far/np.maximum(.5,(m*n).sum(1))[:,None]
    ups = [low+(top-low)*t for t in line.get("up",[])]
    if "every" in line: ups += list(heights[line["every"]:-1:line["every"]])
    if "storey" in line and line["storey"]<len(heights): ups.append(heights[line["storey"]])
    for z in ups:
        q = outward(level(cuts,z),line["out"])
        for i in range(len(q)):
            if side is None or i==side: out.append((np.r_[q[i],z],np.r_[q[(i+1)%len(q)],z]))
    a_,c_ = (low+(top-low)*t for t in line["span"])
    for x in line.get("across",[]):
        for lo,hi,q,t in cuts:
            if hi<=a_ or lo>=c_: continue
            foot,head = outward(q,line["out"]),outward(t,line["out"])
            u = norm(np.roll(q,-1,0)-q)
            bent = (u*np.roll(u,1,0)).sum(1)<.9                      # a round house has no corners
            # The narrow walls of a round one share their lines, five metres apart.
            apart = max(1,round(5/np.linalg.norm(q[1]-q[0]))) if x%1 else 1
            for i in range(0,len(q),apart):
                j = (i+1)%len(q)
                if side is not None and i!=side and (x%1 or j!=side): continue
                if not x%1 and not bent[i]: continue
                a,c = (np.r_[m[i]*(1-x)+m[j]*x,z] for m,z in ((foot,lo),(head,hi)))
                e,g = (np.clip((z-lo)/(hi-lo),0,1) for z in (a_,c_))
                out.append((a+(c-a)*e,a+(c-a)*g))
    return out


def beams(marks):
    """What the lines of a house throw on the walls and streets around it."""
    from .scene import glow
    out = []
    for line,strokes in marks:
        for a,c in strokes:
            long = np.linalg.norm(c-a)
            if long>.1: out.append(glow(a,line["color"],.1*line["width"]*long*line["glow"]**2*.4,.3,to=c))
    return out


def outlined(seed,s,xy,turn,z,hour):
    """The light that the lines of a house throw, whoever looks at it."""
    from .urban import footprint, standard
    if s.get("soffit") or s.get("abandoned",0)>.5 or s.get("lights")==[] or s.get("rooms",True)==[]: return []
    s = dict(s,hour=hour)
    p,_,axes,levels,_ = footprint(s,turn)
    heights,at = np.r_[0,np.cumsum(levels)]+s.get("lift",0),np.array([*xy,z])
    lit = lines(s,standard(s,levels,seed),seed)
    if not lit: return []
    cuts = sections(s,p,axes,heights,max(1,len(levels)//4))
    return beams([(line,[(a+at,c+at) for a,c in drawn(line,cuts,heights,axes)]) for line in lit])


def trace(b,marks,at,pixel):
    """Draw the lines of a house. One that is thinner than a pixel gets as wide as one and as much paler."""
    from .urban import SIGN, TRIM, IRON
    for line,strokes in marks:
        wide = max(line["width"],.8*pixel)
        ink = (*np.array(tint(line["color"]))*16777216*line["glow"]/1.6*line["width"]/wide,b.dice)
        for a,c in strokes:
            b.tube(SIGN,ink,[(*(q+at),wide/2) for q in (a,c)],6 if pixel<.02 else 4)
            if pixel<.03: b.tube(TRIM,IRON,[(*(q+at)*[1,1,1]-[0,0,line["width"]*.8 if a[2]==c[2] else 0],line["width"]*.3) for q in (a,c)],4)


def things(s):
    """The rows of what stands on a roof when somebody said so."""
    from .urban import row
    out = []
    for q in s.get("rooftop") or ():
        out.append({**row(ROOFTOP,q),"chance":1,"often":1,**(q if isinstance(q,dict) else {})})
        if not out[-1].get("forms"): raise ValueError(f"Give forms to what stands on the roof, or like with a name such as {next(iter(ROOFTOP))}")
    return out


def furnish(b,s,local,seed,top,axes,at,z,tall,pixel,kept):
    """What stands on a flat roof with this outline. Everything gets a free place of its own, clear of what is built there, given as middles and half sizes."""
    from .urban import GRASS, SIGN, TRIM
    r = np.random.default_rng([seed,73])
    rows = list(ROOFTOP.values()) if s.get("rooftop") is None else things(s)
    share = s.get("skyline",0) if s.get("rooftop") is None else 1
    q = top@axes.T
    mid,half = (q.max(0)+q.min(0))/2,(q.max(0)-q.min(0))/2-.5
    round_ = len(top)>6
    taken = [(np.array(p)-mid,e) for p,e in kept]
    for row_ in rows:
        many = row_.get("many",1)
        chance = row_.get("chance",1)
        if isinstance(chance,dict): chance = np.prod([local[k]**v for k,v in chance.items()])
        for _ in range(many):
            size,dice,place = np.array(row_.get("area",[2,2]),float)/2,r.random(),r.uniform(-1,1,(9,2))
            if dice>=share*chance*row_.get("often",1): continue
            room = half-size
            if (room<=0).any(): continue
            for x in place:
                x = x*room*(.68 if round_ else 1)
                if all((abs(x-p)>=size+e).any() for p,e in taken): break
            else: continue
            taken.append((x,size))
            foot = (mid+x)@axes+at
            if b.way is not None and (np.abs((b.way[:,:2]-foot)@axes.T)<size+1).all(1).any(): continue      # the lens comes by here
            up = tall*row_["grows"] if "grows" in row_ else 1
            for form in row_["forms"]:
                glow = form.get("glow",0)
                ink = (*np.array(tint(form.get("color","#7a7f82")))*16777216*glow/1.6,b.dice) if glow else form.get("color","#7a7f82")
                kind = SIGN if glow else GRASS if form.get("kind")=="grass" else TRIM
                for u,v,lo,w,d,h in form.get("boxes",[]):
                    if not glow and max(w,d,h*up)<pixel: continue
                    b.boards((kind,ink),(foot+u*axes[0]+v*axes[1])[None],z+(lo+h/2)*up,axes[:1],-axes[1:],np.array([w]),d,h*up)
                for path in form.get("tubes",[]):
                    radius = max(q[3] for q in path)
                    dye = ink
                    if glow and radius<.35*pixel: dye = (*np.array(ink[:3])*radius/(.35*pixel),b.dice)
                    b.tube(kind,dye,[(*(foot+u*axes[0]+v*axes[1]),z+t*up,max(m,.35*pixel)) for u,v,t,m in path],4 if radius<.2 else 10)


def names(s,local,seed,shops):
    """The large signs of a house that nobody asked for: whose they are, what they say and in which neon."""
    r = np.random.default_rng([seed,67])
    known = [t for *_,t in shops if t["lit"] and t.get("name")]
    if not known: return []
    out = []
    for q in chosen(SHOWN,local,r,s.get("skyline",0)):
        t = known[int(r.integers(len(known)))]
        out.append(says(q,t,r))
    return out


def says(q,t,r):
    """A sign that says nothing yet, for one tenant."""
    from .shops import emblem
    from .urban import row
    q = row(SIGNS,q)
    ink = t.get("ink") or str(r.choice(INKS))
    q.setdefault("color",ink)
    q.setdefault("name",t["name"])
    if q.pop("drawn",False) and (own:=emblem(t)): q["emblem"] = own
    else: q.setdefault("text",t["name"])
    return q
