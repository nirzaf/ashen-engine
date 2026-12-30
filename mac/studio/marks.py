"""What is hit remembers it. A drop, the pieces of a break and a blow a shot states itself all give the same record: when,
where, which way out of the surface, how far it slid, its energy and how wide and how round the thing was. What that leaves
follows from the energy and the two stuffs alone. The softer one gives most, what is brittle chips, what flows raises a rim."""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import zlib

import numpy as np

from ashen_core import Mesh

G = 9.81
SPENT = .8                                       # the share of a blow that goes into the two stuffs. The rest is sound and shaking. What springs back is told by each stuff
MOST = 1500                                      # marks one break leaves on one thing, the hardest blows first
CROWD = 48                                       # marks one pixel looks through
# What strikes in a blow of the shot's own: kilos, metres a second, metres across, how sharp, and what it is made of.
STRIKERS = dict(
    hammer=dict(mass=.6,speed=7,wide=.024,sharp=.1,stuff="steel"),
    bullet=dict(mass=.008,speed=380,wide=.009,sharp=.5,stuff="brass"),
    claw=dict(mass=12,speed=3,wide=.005,sharp=.75,stuff=dict(hard=400,brittle=.2,heavy=1900),slide=.17,count=4,gap=.021),
    knife=dict(mass=.3,speed=2.5,wide=.0016,sharp=.8,stuff="steel",slide=.16),
    stone=dict(mass=1.2,speed=9,wide=.05,sharp=.5,stuff="granite"))
MARKS = {"anyOf":[{"type":"number","minimum":0,"maximum":100},{"type":"boolean","enum":[False]}],
         "description":"What drops, breaks and blows leave on what they hit. 1 is true to life, 5 leaves what five times the energy would and false nothing."}
BLOWS = np.dtype([("at","f8"),("hit","3f8"),("face","3f8"),("slide","3f8"),("lasts","f8"),("energy","f8"),("round","f8"),("wide","f8"),("by","i4")])


def BLOW(array, number, record, XYZ, NAMED, STUFF):
    """The field `blows` of an object, independent of the schema module's initialization order."""
    fields = dict(
        at=number(0,3600), hit={**XYZ,"description":"Where it lands, in world metres. The nearest point of the surface takes it."},
        like={"type":"string","enum":list(STRIKERS),"description":"What strikes. Each of its fields is open: describe blow hammer."},
        mass={**number(.0001,100000),"description":"Kilos."}, speed={**number(.01,5000),"description":"Metres a second."},
        wide={**number(.0002,10),"description":"How wide the striking end is, in metres."},
        sharp={**number(0,1),"description":"0 is flat, .5 a ball and 1 a point or an edge."},
        stuff={"anyOf":[NAMED,record(dict(STUFF,like=NAMED))],"description":"What strikes is made of."},
        way={**XYZ,"description":"The way it comes in. Without it, straight at the surface."},
        slide={"anyOf":[number(0,100),XYZ],"description":"How far it drags along the surface in metres, or XYZ to say which way."},
        count=number(1,40,"integer"), gap={**number(0,10),"description":"Metres from one of several to the next."})
    return {**array(record(fields,"at","hit"),1,64), "description":'What hits this thing, such as [{"at":1,"hit":[0,0,1.2],"like":"hammer"}]. The mark, its dust and its sound follow from both stuffs. Strikers are '+", ".join(STRIKERS)+"."}


@dataclass(frozen=True)
class Told:
    """All that strikes in a shot: drops with what they fall on, blows as (thing, path, fields), and how much of a mark a thing takes."""
    drops: dict
    blows: list
    much: object


@dataclass
class Batch:
    """The blows of one source on one thing, and how that thing lay when they came."""
    owner: str
    part: object
    transform: np.ndarray
    position: np.ndarray
    on: dict
    by: list
    blows: np.ndarray
    known: dict = field(default_factory=dict)

    def left(self, much):
        """Its marks, worked out once."""
        if much not in self.known: self.known[much] = rows(self,much)
        return self.known[much]


def parts(objects, owner):
    """The solid parts of a thing. Each has a name of its own that stays, however many there are at a moment."""
    return [o for o in objects if getattr(o,"owner",None)==owner and not hasattr(o,"records")]


def linear(color):
    from .matter import rgb
    return rgb(color)


@lru_cache(maxsize=512)
def written(key):
    from .matter import resolve
    return resolve(json.loads(key))


def stuff(mat):
    """The numbers of what a thing is made of, and its colour, metal and roughness. What nobody says follows from how it looks."""
    said, metal = getattr(mat,"stuff",None), mat.metallic
    color = np.array(mat.linear_rgb(),float)
    if code := getattr(mat,"matter",0):
        from .matter import recipes
        row = recipes[code-32][0]
        d = {k:row[k] for k in ("hard","brittle","spring","heavy","skin","under")}
        metal = max(metal,row["metal"])
        color = color*(linear(row["color"]) if "color" in row else .5)
    elif getattr(mat,"transmission",0)>.2:
        d = dict(hard=5500,brittle=1,spring=0,heavy=2500,skin=0,under=None)
    else:
        d = dict(hard=120*15**metal,brittle=.05*(1-metal),spring=.2*(1-metal),heavy=900*8.7**metal,skin=.04*(mat.roughness<.35)*(1-metal),under=None)
    if said is not None:
        row = written(json.dumps(said))
        bare = isinstance(said,dict) and "like" not in said
        d.update({k:row[k] for k in d if not bare or k in said})
    return dict(d,color=color,metal=metal,rough=mat.roughness)


def loose(said):
    """The stuff of a striker that is no thing in the scene."""
    row = written(json.dumps(said))
    return dict({k:row[k] for k in ("hard","brittle","spring","heavy","skin","under","metal")},color=linear(row.get("color","#8b8478")),rough=row.get("roughness",.5))


def below(on):
    """What shows where a mark goes through the skin: the same stuff in another tone, another stuff, or how much whiter the broken face is."""
    if under := on["under"]:
        if under[0]=="#": return np.minimum(linear(under)/np.maximum(on["color"],.01),8),-1,on["metal"],.7
        row = loose(under)
        return row["color"],1,row["metal"],.32 if row["metal"]>.5 else .85
    return np.full(3,.5*on["brittle"]**2*(1-on["metal"])),0,on["metal"],.3 if on["metal"]>.5 else max(.75,on["rough"])


def powder(one):
    return one["color"]+(.88-one["color"])*.55*one["brittle"]*(1-one["metal"])


def leave(batch, much=1):
    """What each blow leaves: its half width and depth, how far it cracks and how far its dust reaches, in metres, and the cubic metres
    of dust from both. A blow goes in as far as its energy can push the stuff aside, first the skin and then what is under it. The
    shape of what struck says how wide it is at each depth."""
    b, on = batch.blows, batch.on
    under = loose(on["under"]) if on["under"] and on["under"][0]!="#" else on
    by = {k:np.array([one[k] for one in batch.by],float)[b["by"]] for k in ("hard","brittle","spring")}
    energy = b["energy"]*SPENT*much*(1-under["spring"])*(1-by["spring"])
    struck, skin = by["hard"]*1e6, on["skin"]*1e-3 if on["under"] else 1.
    # Of two stuffs that press on each other the softer takes most of the energy. Each cubic metre costs it as much as it is hard.
    layers = [(one["hard"]*1e6,1+7*one["brittle"]) for one in (on,under)]
    cost = [hard*(hard+struck)/struck/chips for hard,chips in layers]
    long = np.linalg.norm(b["slide"],axis=1)
    def half(d): return np.minimum(np.sqrt(2*b["round"]*d)+1.2*d,.6*b["wide"])*(1+.7*under["brittle"])
    def level(d): return np.clip(1-(.5*b["wide"])**2/(2*b["round"]*d),0,1)                  # how much of the dent is a wall round a flat floor
    def aside(d): return d*half(d)*(np.pi/2*half(d)*(1+level(d))+(4/3+2/3*level(d))*long)
    def spent(d): return cost[0]*aside(np.minimum(d,skin)), cost[1]*(aside(d)-aside(np.minimum(d,skin)))
    low, high = np.full(len(b),1e-9), np.full(len(b),10.)
    for _ in range(48):
        d = np.sqrt(low*high)
        some = sum(spent(d))<energy
        low, high = np.where(some,d,low), np.where(some,high,d)
    w, each = half(d), spent(d)
    lost = sum(e/c*one["brittle"] for e,c,one in zip(each,cost,(on,under)))
    shed = sum(e*hard/((hard+struck)*struck) for e,(hard,_) in zip(each,layers))*(1+7*by["brittle"])
    brittle = np.where(d>1.5*skin,under["brittle"],on["brittle"])
    crack = np.where(brittle>.6,w*(1+3*brittle**4*np.cbrt(energy)),0)
    dust = .5*np.column_stack((lost,shed*by["brittle"]))                                # the rest flies off as chips
    loose_ = dust.sum(1)
    reach = 2.5*w+np.minimum(16*np.cbrt(loose_),7*np.sqrt(loose_/np.maximum(long,1e-9)))
    thick = loose_/(np.pi*reach**2+2*reach*long)
    # What the softer striker leaves on its way, as a film some hundredths of a millimetre thick.
    film = 1-np.exp(-shed/(w*(np.pi*w+2*long))/1.5e-5)
    # A blunt dent only stretches paint and varnish. A steep one tears them, and whatever slides cuts them.
    torn = np.minimum(np.clip((d/w-.22*(1-on["brittle"]))/.3,0,1)+(long>3*w),1)
    return dict(half=w,deep=d,crack=crack,dust=dust,reach=reach,thick=thick,film=film,torn=torn,brittle=brittle,level=level(d))


def rows(one, much):
    """The marks of one batch as the chip reads them, in metres on the thing as it was then, with its size, what to tell of each and its puffs of dust."""
    size = np.linalg.norm(one.transform,axis=0)
    back, turn, b, on = np.linalg.inv(one.transform), one.transform/size, one.blows, one.on
    left = leave(one,much)
    keep = (left["half"]>3e-5)&(left["deep"]>1.5e-6)
    b, left = b[keep], {k:v[keep] for k,v in left.items()}
    m = np.zeros((len(b),36),"f4")
    m[:,:3], m[:,3] = (b["hit"]-one.position) @ back.T*size, left["half"]
    m[:,4:7], m[:,7] = b["slide"] @ turn, left["deep"]
    m[:,8:11], m[:,11] = b["face"] @ turn, left["reach"]
    color, whole, metal, rough = below(on)
    m[:,12:15], m[:,15] = color, whole
    m[:,16:19], m[:,19] = np.array([p["color"] for p in one.by])[b["by"]], .6*left["film"]
    own, other = left["dust"].T
    total = own+other
    tint = (own[:,None]*powder(on)+other[:,None]*np.array([powder(p) for p in one.by])[b["by"]])/np.maximum(total,1e-30)[:,None]
    m[:,20:23], m[:,23] = tint, 1-np.exp(-left["thick"]/2.5e-5)
    m[:,24], m[:,25], m[:,26], m[:,27] = b["at"], b["lasts"], np.where(left["torn"]>0,on["skin"]*1e-3/np.maximum(left["torn"],1e-3),1) if on["skin"] else np.maximum(left["brittle"],left["torn"])-1, left["crack"]
    m[:,28], m[:,30], m[:,31], m[:,32] = left["brittle"], metal, rough, left["level"]
    m[:,33] = np.clip(1-on["heavy"]/1500,0,1)                                        # solid wood would weigh as much without its pores
    m[:,29] = np.modf(np.abs(b["hit"] @ [127.1,311.7,74.7])+b["at"]*17.3)[0]*31
    told = np.column_stack((b["at"],2e3*left["half"],1e3*left["deep"],1e3*np.linalg.norm(b["slide"],axis=1)))
    return size, m, told, [(at,hit,face,9*np.cbrt(v),c) for at,hit,face,v,c in zip(b["at"],b["hit"],b["face"],total,tint) if v>1e-9]


def stretched(m, by):
    """Marks on a thing that has changed its size since. They grow with it: `by` is how many times along each of its axes."""
    if np.allclose(by,1,atol=1e-9): return m
    m = m.copy()
    up = np.linalg.norm(m[:,8:11]/by,axis=1)
    wide = np.sqrt(((by*by).sum()-(by*by*m[:,8:11]**2).sum(1))/2)
    m[:,:3] *= by; m[:,4:7] *= by
    m[:,8:11] = m[:,8:11]/by/up[:,None]
    m[:,[3,11,27]] *= wide[:,None]
    m[:,7] /= up
    m[:,26] = np.where(m[:,26]>0,m[:,26]/up,m[:,26])
    return m


def crowded(some, power):
    """What a pixel looks through where very many marks lie on each other, in their order: the last ones, and the hardest of those before."""
    if len(some)<=CROWD: return some
    before = np.array(some[:-CROWD//2])
    return sorted(before[np.argsort(-power[before],kind="stable")[:CROWD//2]].tolist())+some[-CROWD//2:]


class Marks:
    """What blows have left on one thing, as the chip reads it (CoreMarks in Core.metal), and as somebody asks about it."""
    def __init__(self, batches, much):
        some = [one.left(much) for one in batches]
        self.puffs = [p for *_,puffs in some for p in puffs]
        self.count = sum(len(m) for _,m,*_ in some)
        if not self.count: return
        size, told = some[0][0], np.concatenate([told for _,_,told,_ in some])
        order = np.argsort(told[:,0],kind="stable")
        self.told, m = told[order], np.concatenate([stretched(m,size/own) for own,m,*_ in some])[order]
        # A grid of short lists, so a pixel only looks at what lies near it.
        pad = np.maximum.reduce((3.2*m[:,3],m[:,11],m[:,27]))[:,None]+1e-4+.01*np.abs(m[:,8:11])                  # relief may lift the surface that much
        a, b = np.minimum(m[:,:3],m[:,:3]+m[:,4:7])-pad, np.maximum(m[:,:3],m[:,:3]+m[:,4:7])+pad
        low, span = a.min(0), np.ptp(np.concatenate((a,b)),axis=0)
        cell = max(span.max()/96,float(np.median(b-a))*.5,1e-4)
        while np.prod(cells := np.floor(span/cell).astype(int)+1)>20000: cell *= 1.2
        lists, power = {}, m[:,3]*m[:,7]
        for i,(p,q) in enumerate(zip(np.floor((a-low)/cell).astype(int),np.floor((b-low)/cell).astype(int))):
            for z in range(p[2],q[2]+1):
                for y in range(p[1],q[1]+1):
                    for x in range(p[0],q[0]+1): lists.setdefault(x+cells[0]*(y+cells[1]*z),[]).append(i)
        entries = [crowded(lists.get(k,[]),power) for k in range(np.prod(cells))]
        starts = np.cumsum([0,*map(len,entries)])+np.prod(cells)+1
        words = np.fromiter((i for some in entries for i in some),"u4",starts[-1]-starts[0])
        head = np.zeros(12,"f4")
        head[:3], head[4:7], head[7] = size, low, 1/cell
        head[8:12] = np.array([*cells,len(m)],"u4").view("f4")
        self.table = np.concatenate((head.view("u4"),m.ravel().view("u4"),starts.astype("u4"),words))

    def report(self, t):
        """The marks that are there at a moment: how many, and the widest, the deepest and the longest in millimetres."""
        there = self.told[self.told[:,0]<=t]
        return dict(count=len(there),last_s=round(float(there[-1,0]),4),**{k:round(float(v),3) for k,v in zip(("wide_mm","deep_mm","long_mm"),there[:,1:].max(0))})


def spots(points, most=4):
    """Where a shape, given by the corners of its triangles, touches what is under it, no two close together, and how round it is at each."""
    a, b, c = points.reshape(-1,3,3).transpose(1,0,2)
    out = np.cross(b-a,c-a)
    beneath = np.repeat(out[:,2]*np.sign((a*out).sum())<-.05*np.linalg.norm(out,axis=1),3)
    z = points[:,2]-points[:,2].min()
    size = float(np.ptp(points,axis=0).max())
    low = np.unique(points[z<max(1e-5,.0005*size)].round(6),axis=0)
    chosen = [low[np.argmax(np.linalg.norm(low[:,:2]-points[:,:2].mean(0),axis=1))]]
    while len(chosen)<most:
        gap = np.min([np.linalg.norm(low-c,axis=1) for c in chosen],axis=0)
        if gap.max()<.12*size: break
        chosen.append(low[gap.argmax()])
    rounds = []
    for c in chosen:
        near = np.linalg.norm(points[:,:2]-c[:2],axis=1)
        some = beneath&(z>.002*size)&(near<.3*size)
        # A ball rises slowly from where it stands, an edge at once. What looks down on it from above says nothing.
        rounds.append(float(np.clip(((near[some]**2+z[some]**2)/(2*z[some])).min(),.004*size,.5*size)) if some.any() else .01*size)
    return np.array(chosen), np.array(rounds)


def blows(n, **fields):
    out = np.zeros(n,BLOWS)
    for k,v in fields.items(): out[k] = v
    return out


def joined(items):
    return np.concatenate(items) if items else np.zeros(0,BLOWS)


def fallen(name, drop):
    """The contacts of a drop and its last slide, one after another. It keeps its attitude, so it always lands on the same spots, never evenly."""
    points, rounds = spots(drop.shape)
    rng, out, n = np.random.default_rng(zlib.crc32(name.encode())), [], len(points)
    base = dict(face=[0,0,1],round=rounds,wide=np.minimum(10*rounds,np.ptp(drop.shape,axis=0).max()))
    ends = [*drop.flights[1:],drop.slide]
    for arc,after in zip(drop.flights,ends):
        if after is None or after.start>=drop.broken: break
        fall = arc.velocity[2]-G*(after.start-arc.start)
        spent = fall**2-after.velocity[2]**2+arc.velocity[:2]@arc.velocity[:2]-after.velocity[:2]@after.velocity[:2]
        out.append(blows(n,at=after.start,hit=after.position+points,slide=[*(arc.velocity[:2]+after.velocity[:2])*.0012,0],
                         energy=.5*drop.mass*max(0,spent)*rng.dirichlet(np.full(n,.7)),**base))
    end = min(drop.settle,drop.broken,drop.until)
    if drop.slide and end>drop.slide.start:
        position,velocity,_ = drop.state(end)
        way = position-drop.slide.position
        spent = drop.slide.velocity@drop.slide.velocity-velocity@velocity
        fine = np.maximum(.00015,.01*rounds)                            # it is a burr that scratches, not the whole foot
        out.append(blows(n,at=drop.slide.start,hit=drop.slide.position+points,slide=way,lasts=end-drop.slide.start,
                         energy=.5*drop.mass*max(0,spent)*rng.dirichlet(np.full(n,.7)),face=[0,0,1],round=fine,wide=20*fine))
    return out


def weights(plan, by):
    kinds = np.zeros(len(plan.center),int)
    for j,parts in enumerate(plan.draw):
        for i,*_ in parts: kinds[i] = j
    return plan.volume*np.array([one["heavy"] for one in by])[kinds], kinds


def lowest(plan, t, share):
    shift, M = plan.pose(t,None,False)
    out = []
    for i,(p,m) in enumerate(zip(plan.hulls,M)):
        q = p @ m.T
        low = q[q[:,2]<q[:,2].min()+share*plan.radius[i]+1e-9]
        out.append(plan.center[i]+shift[i]+low)
    return out


def contacts(plan):
    """Each piece first hits on its own arc, then falls with the others on the same shelf."""
    def points(t,ids):
        low = lowest(plan,t,0)
        return np.array([low[i][low[i][:,2].argmin()] for i in ids])
    ids = np.arange(len(plan.land))
    yield plan.land,ids,points(plan.land,ids),0
    for ids,_,land,drop in plan.falls:
        yield np.full(len(ids),land),ids,points(land,ids),drop


def landings(plan, by):
    """The first contact, the slap and slide as the piece tips onto its broad side, and any further falls."""
    n, land, rest = len(plan.center), plan.land, plan.land+plan.hop
    mass, kinds = weights(plan,by)
    rng = np.random.default_rng(311)
    hits = contacts(plan)
    _,_,first,_ = next(hits)
    last = lowest(plan,rest,.03)
    other = np.array([p[np.linalg.norm(p-f,axis=1).argmax()] for p,f in zip(last,first)])
    more = np.array([p[rng.integers(len(p))] for p in last])
    v = plan.vel-np.outer(plan.gravity*(land-plan.when),[0,0,1])
    flat = v*[1,1,0]
    sharp = np.clip(.02*plan.radius,.0002,.02)
    face = dict(face=[0,0,1],by=kinds)
    way = flat*(.095*plan.scale*np.exp(-6*plan.hop/plan.scale))[:,None]
    drag = .35*mass*G*np.linalg.norm(way,axis=1)*.5
    slides = dict(at=rest,slide=way,lasts=-plan.scale/6,round=np.maximum(.0002,.1*sharp),wide=.3*plan.radius)
    out = [blows(n,at=land,hit=first,slide=flat*.002,energy=.45*mass*(v**2).sum(1),round=sharp,wide=.6*plan.radius,**face),
           blows(n,at=rest,hit=other,slide=flat*.001,energy=.5*mass*G*plan.radius,round=2*sharp,wide=.6*plan.radius,**face),
           blows(n,hit=other,energy=drag*rng.uniform(.3,1.5,n),**slides,**face),
           blows(n,hit=more,energy=drag*rng.uniform(.1,.8,n),**slides,**face)]
    for times,i,points,drop in hits:
        out.append(blows(len(i),at=times,hit=points,energy=.9*mass[i]*plan.gravity*drop,
                         round=2*sharp[i],wide=.6*plan.radius[i],face=[0,0,1],by=kinds[i]))
    return joined(out)


def shattered(shot, key, schedule):
    from .pieces import prepare
    plan = prepare(shot,key,schedule,False)
    if not plan.tops: return []
    by = [stuff(o.material) for o in plan.objects]
    all_ = landings(plan,by)
    out, free = [], np.ones(len(all_),bool)
    for o,low,high,start,end in plan.tops:
        mine = free & ((all_["hit"]>=low)&(all_["hit"]<=high))[:,:2].all(1)
        mine &= (all_["at"]>=start)&(all_["at"]<end)
        if len(plan.levels)>1: mine &= abs(all_["hit"][:,2]-high[2])<.03
        free &= ~mine
        if not mine.any(): continue
        some = all_[mine]
        some["hit"][:,2] = high[2]
        some = some[np.sort(np.argsort(-some["energy"],kind="stable")[:MOST])]
        out.append(Batch(o.owner,getattr(o,"part",None),o.transform,np.asarray(o.position,float),stuff(o.material),by,some))
    return out


def nearest(points, p):
    """The point of each triangle that lies closest to p, by its shares of the three corners."""
    a, b, c = points.transpose(1,0,2)
    u, v, w = b-a, c-a, p-a
    uu, uv, vv, wu, wv = ((x*y).sum(1) for x,y in ((u,u),(u,v),(v,v),(w,u),(w,v)))
    det = np.maximum(uu*vv-uv*uv,1e-30)
    s, t = (vv*wu-uv*wv)/det, (uu*wv-uv*wu)/det
    inside = (s>=0)&(t>=0)&(s+t<=1)
    ways = [(a,np.clip(wu/np.maximum(uu,1e-30),0,1),u,0),(a,np.clip(wv/np.maximum(vv,1e-30),0,1),v,1)]
    edge = np.clip(((p-b)*(c-b)).sum(1)/np.maximum(((c-b)**2).sum(1),1e-30),0,1)
    shares = [np.column_stack((1-s-t,s,t)),np.column_stack((1-ways[0][1],ways[0][1],0*s)),np.column_stack((1-ways[1][1],0*s,ways[1][1])),np.column_stack((0*s,1-edge,edge))]
    gap = np.array([np.linalg.norm((q[:,:,None]*points).sum(1)-p,axis=1) for q in shares])
    gap[0,~inside] = np.inf
    best = gap.argmin(0)
    return np.array(shares)[best,np.arange(len(a))], gap.min(0)


def then(shot, at):
    """The things of the shot at a second. Only the last such moment is kept, as blows often come together."""
    if getattr(shot,"last_blow",(None,))[0]!=at: shot.last_blow = at, shot.frame(min(at,shot.data["duration"]),raw=True)[0].objects
    return shot.last_blow[1]


def stated(shot, owner, path, spec):
    """A blow the shot states itself, on the surface as it lies at that second."""
    from .schema import Problem
    row = dict(mass=1,speed=5,wide=.02,sharp=.3,stuff="steel",count=1,gap=.02) | STRIKERS.get(spec.get("like"),{}) | spec
    at, hit = row["at"], np.array(row["hit"],float)
    there = then(shot,at)
    some = parts(there,owner)
    if not some and not any(getattr(o,"owner",None)==owner for o in there):
        raise Problem(path,f"{owner} is not in the shot at {at:g} s. Strike it by its name while it is there")
    if not some or any(hasattr(o,"known") or not hasattr(o.mesh,"positions") or any(hasattr(o.mesh,k) for k in ("bones","skin","smoke","grove")) for o in some):
        raise Problem(path,f"Strike one solid thing. {owner} is a set of copies, a plant or somebody with bones, and keeps no marks")
    found = []
    for o in some:
        corners = getattr(o.mesh,"corners",np.arange(len(o.mesh.positions))).reshape(-1,3)
        points = (o.mesh.positions @ o.transform.T+o.position)[corners]
        shares, gap = nearest(points,hit)
        k = gap.argmin()
        found.append((gap[k],o,shares[k] @ points[k],shares[k] @ o.mesh.normals[corners[k]] @ np.linalg.inv(o.transform)))
    gap, _, _, face = min(found,key=lambda f:f[0])
    # Where relief lies on the thing it grew from, what is outermost takes the blow.
    gap, o, point, face = max((f for f in found if f[0]<gap+.01),key=lambda f: f[2]@face)
    face = face/np.linalg.norm(face)
    if gap>max(.05,.25*np.linalg.norm(np.ptp(o.mesh.positions,axis=0)*np.linalg.norm(o.transform,axis=0))):
        raise Problem(path+".hit",f"This is {gap:.3g} m away from {owner}. Its nearest point is {point.round(3).tolist()}")
    way = np.array(row.get("way",-face),float)
    way /= max(1e-9,np.linalg.norm(way))
    along, lean = way-face*(way@face), max(.12,-float(way@face))
    slide = row.get("slide",0)
    if np.ndim(slide): drag = np.array(slide,float); drag -= face*(drag@face)
    else:
        if np.linalg.norm(along)<.05: along = np.array([0,0,-1.])-face*-face[2]                  # nobody says which way, so it drags down
        if np.linalg.norm(along)<.05: along = np.array([1.,0,0])-face*face[0]
        drag = along/np.linalg.norm(along)*(slide or 0)
    # A slanting blow draws its mark out as far as its width covers.
    if not np.any(drag): drag = (way-face*(way@face))/lean*row["wide"]*.7
    n, long = row["count"], np.linalg.norm(drag)
    rng = np.random.default_rng(zlib.crc32(f"{owner}{float(at)}{(hit.round(4)+0).tolist()}".encode()))
    side = np.cross(face,drag/long if long else np.cross(face,[.3,.5,.8]))
    side /= max(1e-9,np.linalg.norm(side))
    share = np.arange(n)-(n-1)/2
    start = point+np.outer(share*row["gap"],side)+(drag*rng.uniform(-.09,.09,n)[:,None] if n>1 else 0)
    ways = drag*(rng.uniform(.8,1.05,n)[:,None] if n>1 else 1)+np.outer(share*long*.035,side)
    rounds = row["wide"]*.5*(5**(1-2*row["sharp"]) if row["sharp"]>.5 else (.5/max(.01,row["sharp"]))**1.5)
    rows = blows(n,at=at,hit=start,face=face,slide=ways,lasts=2*long/row["speed"] if row.get("slide") else 0,energy=.5*row["mass"]*row["speed"]**2*rng.dirichlet(np.full(n,4.)),round=rounds,wide=row["wide"])
    return [Batch(owner,getattr(o,"part",None),o.transform,np.asarray(o.position,float),stuff(o.material),[loose(row["stuff"])],rows)]


def behind(shot, start, end, check=False):
    """What gets to the place of a blow out of the thing it hits or from its far side, as a swing that turns the wrong way:
    the second, who, on what, which way is out of the surface, and whether it turned."""
    told = shot.told() if hasattr(shot,"drops") else shot.contacts().told()
    out, last = [], {}
    blows = sorted((b for b in told.blows if start<=b[2]["at"]<end or check and b[2]["at"]==end),key=lambda b:b[2]["at"])
    for i,(owner,path,spec) in enumerate(blows if check else blows[:48]):
        at = spec["at"]
        before, last[owner] = last.get(owner,-1), at
        # Limit the search for a backwards swing, never the check that each blow reaches.
        skip = i>=48 or at-before<.1 or at==end
        if skip and not check: continue
        [one] = stated(shot,owner,path,spec)
        if skip: continue
        hit, face = one.blows["hit"][0], one.blows["face"][0]
        there, near = then(shot,at), max(.03,1.5*float(one.blows["wide"][0]))
        met = []
        for name in dict.fromkeys(getattr(o,"owner",None) for o in there):
            for k,o in enumerate(parts(there,name) if name!=owner else ()):
                if not hasattr(o.mesh,"positions") or any(hasattr(o.mesh,w) for w in ("bones","skin","smoke","grove")): continue
                points = o.mesh.positions @ o.transform.T+o.position
                if (points.min(0)>hit+near).any() or (points.max(0)<hit-near).any(): continue
                corners = getattr(o.mesh,"corners",np.arange(len(points))).reshape(-1,3)
                if (gap := nearest(points[corners],hit)[1].min())<near: met.append((gap,name,k,o))
        ways = []
        for t in {max(0,at-d) for d in (.03,.06,.1)} if met else ():
            then_ = then(shot,t)
            on = next((o for o in parts(then_,owner) if getattr(o,"part",None)==one.part),None)
            for gap,name,k,o in met if on is not None else ():
                if len(was := parts(then_,name))<=k: continue
                # Where the spot of it that lands was, as the thing it lands on sees it.
                turn = one.transform @ np.linalg.inv(on.transform) @ was[k].transform @ np.linalg.inv(o.transform)
                way = turn @ (hit-o.position)+one.transform @ np.linalg.solve(on.transform,was[k].position-on.position)+one.position-hit
                if abs(way@face)>max(.005,.2*np.linalg.norm(way)): ways.append((gap,-abs(way@face),way@face<0,name,not np.allclose(turn,np.eye(3),atol=.01)))
        if ways:
            *_, wrong, name, turns = min(ways)                                      # what lies closest, where it was farthest away
            if wrong: out.append((at,name,owner,face,turns))
    return out


def dropped(shot, name, drop, support, rows):
    """One contact of a drop, for each copy of what falls, on the support as it is at that second."""
    objects = then(shot,rows["at"][0])
    on = max(parts(objects,support),key=lambda o: (o.mesh.positions @ o.transform[2]).max()+o.position[2],default=None)
    by = next((o for o in objects if getattr(o,"owner",None)==name),None)
    if on is None or by is None: return []
    if name in shot.data.get("layout",{}):
        from .scene import pose
        from .ways import frames
        some = []
        for R,T in zip(*frames(shot.data,name,pose(shot.data,min(drop.slide.start if drop.slide else rows["at"][0],shot.data["duration"])))):
            one = rows.copy()
            one["hit"], one["slide"] = rows["hit"] @ R.T+T, rows["slide"] @ R.T
            some.append(one)
        rows = joined(some)
    return [Batch(support,getattr(on,"part",None),on.transform,np.asarray(on.position,float),stuff(on.material),[stuff(by.material)],rows)]


def struck(shot, scene, told):
    """Everything that has struck something by now, and how the pieces of a break will as they fall. Each is worked out once for the whole shot."""
    if not hasattr(shot,"struck"): shot.struck, shot.falls, shot.scarred = {}, {}, {}
    def once(key, make, *given):
        if key not in shot.struck: shot.struck[key] = make(*given)
        return [(key,b) for b in shot.struck[key]]
    out, t = [], scene.surface_time
    for name,(drop,support) in told.drops.items():
        if name not in shot.falls: shot.falls[name] = fallen(name,drop)
        for k,rows in enumerate(shot.falls[name]):
            if t>=rows["at"][0] and told.much(support): out += once(("drop",name,k),dropped,shot,name,drop,support,rows)
    for owner,path,spec in told.blows:
        if t>=spec["at"] and told.much(owner): out += once(("blow",owner,json.dumps(spec,sort_keys=True,default=list)),stated,shot,owner,path,spec)
    for key,(_,schedule) in scene.actions.items():
        if schedule[2] is not None and t>=schedule[2]: out += once(("break",key),shattered,shot,key,schedule)
    return out


def apply(shot, scene, told):
    """Give each thing the marks it has so far. They lie in its own coordinates, so its pieces keep them too."""
    if not told.drops and not told.blows and not any(s[2] is not None for _,s in scene.actions.values()): return
    each = {}
    for key,b in struck(shot,scene,told):
        if much := told.much(b.owner): each.setdefault((b.owner,b.part,much),[]).append((key,b))
    if not each: return
    for (owner,part,much),some in each.items():
        some.sort(key=lambda one: one[1].blows["at"].min())                      # so that what comes later only adds to it
        word, kept = tuple(key for key,_ in some), shot.scarred.setdefault((owner,part,much),{})
        if word not in kept:
            kept[word] = Marks([b for _,b in some],much)
            if len(kept)>2: del kept[next(iter(kept))]                              # an exposure may see it before and after a blow
        o = next((o for o in parts(scene.objects,owner) if getattr(o,"part",None)==part),None)
        if o is not None and kept[word].count and kept[word].told[0,0]<=scene.surface_time:
            o.marks = kept[word]
            puff(scene,o,scene.surface_time)


def voice(gain, kg, on, by):
    """The sound of a landing. Heavy things sound lower and duller, hard ones brighter, and what springs back is hushed."""
    shift = np.clip(4*np.log2(.12/kg),-12,8)+np.clip(5*np.log10(min(on["hard"],by["hard"])/120),-10,8)
    gain *= 1-.75*max(on["spring"],by["spring"])**2
    low = float(np.clip(.4+.25*np.log10(kg/.12),.3,1.1))
    pitch = lambda p: round(float(np.clip(p+shift,-24,24)),2)
    return [dict(kind="tick",gain=gain,pitch=pitch(-5),duration=.14),dict(kind="impact",gain=gain*low,pitch=pitch(10),duration=.22)]


def voices(plan, told, land, ids):
    """How the pieces of a break sound that land on something which keeps their marks, by the second of each."""
    if not plan.tops: return {}
    mass, _ = weights(plan,[stuff(o.material) for o in plan.objects])
    mass = mass[ids]
    glass = plan.glass is not None
    usual = .02 if glass else .5
    out,free = {},np.ones(len(mass),bool)
    for o,_,_,start,end in plan.tops:
        if not told.much(o.owner): continue
        mine = free & (land>=start) & (land<end)
        if not mine.any(): continue
        m = mass[mine]
        on = stuff(o.material)
        pitch = (8 if glass else -3)+np.clip(2*np.log2(usual/m),-6,6)+np.clip(3*np.log10(on["hard"]/120),-6,4)
        gain = np.clip(.49*(m/usual)**.25,.2,1.2)*(1-.75*on["spring"]**2)
        out.update({t:dict(pitch=round(float(np.clip(p,-24,24)),2),gain=round(float(g),4)) for t,p,g in zip(land[mine],pitch,gain)})
        free &= ~mine
        if not free.any(): break
    return out


def strikes(shot, told, seconds):
    """The blows a shot states itself as sounds, at their points in world metres."""
    for owner,path,spec in told.blows:
        if spec["at"]>=seconds: continue
        row = STRIKERS.get(spec.get("like"),{}) | spec
        kg, speed = row.get("mass",1), row.get("speed",5)
        on = next((o for o in then(shot,spec["at"]) if getattr(o,"owner",None)==owner),None)
        if on is not None: yield spec["at"],None,spec["hit"],voice(min(1.8,np.sqrt(kg*speed)),kg,stuff(on.material),loose(row.get("stuff","steel")))


def puff(scene, one, t):
    """The dust of a hard blow. It leaps off the surface, hangs and thins out."""
    from .environment import AIR_CORNERS, AIR_TIPS
    from .scene import Surface
    for k,(at,hit,face,size,color) in enumerate(one.marks.puffs):
        age, lasts = t-at, .5+2.2*np.sqrt(size)
        if not 0<=age<lasts: continue
        rng = np.random.default_rng(int(at*1e4)+k)
        n = int(np.clip(1200*size,48,160))
        way = rng.normal(size=(n,3))
        way = way/np.linalg.norm(way,axis=1)[:,None]+face*.8
        way = np.where((way@face<0)[:,None],way-2*np.outer(way@face,face),way)*rng.uniform(0,.55,n)[:,None]
        go = 1-np.exp(-age*(3/np.sqrt(size)))
        life = lasts*rng.uniform(.45,1,n)
        wide = size*.5*rng.uniform(.4,1,n)*(.25+.75*go)*np.sqrt(np.clip(1-age/life,0,1))
        middle = hit+way*size*go+[0,0,-.12*age*age]+face*.3*wide[:,None]
        p = middle[:,None]+AIR_TIPS*wide[:,None,None]
        mesh = Mesh(p[:,AIR_CORNERS].reshape(-1,3).astype("f4"),np.tile(AIR_TIPS[AIR_CORNERS],(n,1)).astype("f4"))
        mesh.smoke = np.repeat(rng.uniform(0,1,n),len(AIR_CORNERS))
        dust = scene.add(mesh,Surface("#%02x%02x%02x"%tuple(int(round(255*np.clip(c,0,1)**(1/2.2))) for c in color),roughness=1),casts_shadow=False)
        dust.traced, dust.owner, dust.known_as = False, one.owner, f"{one.owner}.dust{k}"
