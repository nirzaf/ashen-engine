"""Analytic drop trajectories and time-addressable local environment meshes."""
from bisect import bisect_right
from dataclasses import dataclass
from math import sqrt

import numpy as np
from ashen_core import Mesh, box, cylinder, ring

SHAPES = ("key", "pool", "spray", "reeds", "dust", "smoke")
G = 9.81


def FIELDS(array, number, record, ID):
    """Object fields, independent of the schema module's initialization order."""
    drop = record(dict(support={"type":"string", "pattern":ID}, at=number(0,60),
                       mass=number(.001,500), friction=number(.01,2),
                       restitution=number(0,.85), velocity=array(number(-30,30))), "support")
    splash = record(dict(at=number(0,60), xy=array(number(-500,500),2,2),
                         strength=number(.05,2)), "at","xy")
    return {"drop":{**drop, "description":"Release a rigid shape above a static box. Use kg, seconds and XYZ velocity in m/s."},
            "splashes":{"anyOf":[array(splash,1,32),{"type":"string","pattern":ID}],
                        "description":"Local metre splash events with at, xy, strength. Or a person ID for automatic route landings."}}


def check(data):
    from .schema import Problem
    objects = data["objects"]
    tracks, laid, paths = data.get("tracks",{}), data.get("layout",{}), data.get("paths",{})
    def moves(name):
        return any(f"objects.{name}.{field}" in tracks for field in ("position","rotation","scale"))
    for name,item in objects.items():
        path = paths.get(name,"$.objects."+name)
        shape = item["shape"]
        if "drop" in item:
            spec = item["drop"]
            support = spec["support"]
            contact = objects.get(support,{})
            if shape not in ("box","cylinder","sphere","ring","key","mug","carrier","bottle") or moves(name):
                raise Problem(path+".drop","Use a rigid primitive without transform tracks")
            if support in laid or contact.get("shape")!="box" or "drop" in contact or moves(support) or any(contact.get("rotation",[])):
                raise Problem(path+".drop.support","Choose a stationary box with no rotation or drop")
            if spec.get("at",0)>=data["duration"]:
                raise Problem(path+".drop.at","Release before the end of the shot")
        if "splashes" in item:
            if shape not in ("pool","spray"):
                raise Problem(path+".splashes","Use splashes on pool or spray")
            actor = item["splashes"]
            if isinstance(actor,str):
                figure = objects.get(actor,{}) if actor not in laid else {}
                if (figure.get("shape")!="person" or not figure.get("person",{}).get("route")
                        or moves(actor) or any(figure.get("rotation",[0,0,0])[:2])):
                    raise Problem(path+".splashes","Use a route character without extra transform tracks or tilt, or supply timed events")
                if moves(name):
                    raise Problem(path+".splashes","Use a stationary emitter with automatic route timing")
        if shape in SHAPES[1:] and (any(item.get("rotation",[])) or f"objects.{name}.rotation" in tracks):
            raise Problem(path+".rotation","Keep weather and water world aligned. Use light.wind to aim the breeze")


@dataclass
class Flight:
    start: float
    position: np.ndarray
    velocity: np.ndarray


class Drop:
    """Rigid translation against the top of a stationary box, with fixed orientation."""
    def __init__(self, item, mesh, support, path="drop", until=float("inf")):
        from .schema import Problem
        from .sculpt import rotate
        spec = item["drop"]
        self.mass = spec.get("mass",.12)
        mu = spec.get("friction",.4)
        self.decel = mu*G
        restitution = spec.get("restitution",.26)
        if not 0<=restitution<=.85 or mu<=0 or self.mass<=0:
            raise Problem(path,"Choose restitution from 0 to 0.85 and positive friction and mass")
        p = np.array(item.get("position",[0,0,0]),float)
        self.initial = p.copy()
        v = np.array(spec.get("velocity",[0,0,0]),float)
        shape = mesh.positions * np.asarray(item.get("scale",1.))
        shape = shape @ rotate(*item.get("rotation",())).T
        base = np.asarray(support.get("position",[0,0,0]))
        scale = np.asarray(support.get("scale",[1,1,1]))
        floor = float(base[2]+scale[2]-shape[:,2].min())
        if p[2]<floor-1e-7:
            raise Problem(path,"Raise the object above its support")
        low = base[:2]-scale[:2]*.5-shape[:,:2].min(axis=0)
        high = base[:2]+scale[:2]*.5-shape[:,:2].max(axis=0)
        t = spec.get("at",0.)
        self.flights,self.hits = [],[]
        landing = None
        # Each flight is one closed-form arc. A contact changes velocity by
        # its normal impulse and a Coulomb-limited tangential impulse.
        while True:
            self.flights.append(Flight(t,p.copy(),v.copy()))
            speed = sqrt(v[2]**2 + 2*G*max(0.,p[2]-floor))
            dt = (v[2]+speed)/G
            p += v*dt
            p[2] = floor
            t += dt
            if landing is None:
                landing = t
            rebound = speed*restitution
            if rebound<.055:
                rebound = 0.
            delta = speed+rebound
            tangent = float(np.linalg.norm(v[:2]))
            v[:2] *= max(0.,1-mu*delta/max(1e-12,tangent))
            if speed>.01:
                self.hits.append(dict(at=round(float(t),7),impulse_ns=round(float(self.mass*delta),6)))
            v[2] = rebound
            if not rebound:
                break
        self.slide = Flight(float(t),p.copy(),v.copy())
        self.settle = float(t+np.linalg.norm(v[:2])/self.decel)
        self.starts = [arc.start for arc in self.flights]
        # Tangential travel is monotonic on a horizontal support. What it does after the shot is nobody's concern.
        for at in (landing,min(self.settle,until)):
            xy = self.state(at)[0][:2]
            if landing<=until and (np.any(xy<low-1e-6) or np.any(xy>high+1e-6)):
                raise Problem(path+".support","Move the landing and slide fully over the box or widen it")

    def state(self,t):
        i = bisect_right(self.starts,t)-1
        if i<0:
            return self.initial,np.zeros(3),"waiting"
        if t<self.slide.start:
            arc = self.flights[i]
            dt = t-arc.start
            return (arc.position+dt*arc.velocity-[0,0,.5*G*dt**2],
                    arc.velocity-[0,0,G*dt],"fall" if not i else "bounce")
        dt = min(self.settle,t)-self.slide.start
        span = self.settle-self.slide.start
        u = min(1.,dt/span) if span else 1.
        return (self.slide.position+dt*(1-.5*u)*self.slide.velocity,
                (1-u)*self.slide.velocity,"slide" if t<self.settle else "rest")

    def report(self,t):
        p,v,phase = self.state(t)
        return dict(phase=phase,position_m=p.round(6).tolist(),velocity_m_s=v.round(6).tolist(),
                    mass_kg=self.mass,rest_s=round(self.settle,7),impacts=self.hits)


class Drops(dict):
    """The falling things of a scene by name, and the scene they fall in."""
    def __init__(self,data):
        super().__init__()
        self.data = data


def prepare(data,meshes):
    objects = data["objects"]
    result = Drops(data)
    for name,item in objects.items():
        if "drop" in item:
            result[name] = Drop(item,meshes[name],objects[item["drop"]["support"]],"$.objects."+name+".drop",data["duration"])
        if isinstance(item.get("splashes"),str):
            # Emitter coordinates differ even when two objects share a source.
            from .environment import Weather, landings
            contacts = landings(item,objects[item["splashes"]],data["duration"])
            meshes[name] = Weather(dict(item,splashes=contacts))
    return result


def apply_drops(drops,p,time):
    for name,drop in drops.items():
        p["objects"][name]["position"] = drop.state(time)[0].tolist()


def impact_cues(drops,seconds):
    from .schema import Problem
    from .sound import heard
    contacts = []
    for name,drop in drops.items():
        for hit in drop.hits:
            if hit["at"]>=seconds:
                break
            gain = min(1.8,sqrt(hit["impulse_ns"]))
            contacts.append((hit["at"],name,np.zeros(3),[dict(kind="tick",gain=gain,pitch=-5,duration=.14),
                                                         dict(kind="impact",gain=gain*.4,pitch=10,duration=.22)]))
    if not contacts:
        raise Problem("impacts","Include a dropped prop that lands before the cut")
    return heard(drops.data,drops,seconds,contacts)


def key_mesh():
    """A brass skeleton key. All dimensions in metres, flat on the XY plane."""
    from .sculpt import rotate
    pieces = []
    def add(mesh,pos,rotation=None):
        mat = np.eye(3) if rotation is None else rotation
        pieces.append((mesh.positions@mat.T+pos,mesh.normals@mat.T))
    along = rotate(y=90)
    add(ring(.016,.0038,88,18),(-.042,0,.005))
    for side in (-1,1):
        add(ring(.0065,.00145,48,12),(-.026,.009*side,.005))
    add(cylinder(.0037,.087,48),(-.028,0,.005),along)
    for x in (-.02,-.016,.032,.037):
        add(cylinder(.005,.0025,48),(x,0,.005),along)
    add(box(.018,.008,.006),(.049,-.005,.002))
    for x,length in ((.042,.008),(.049,.004),(.056,.01)):
        add(box(.004,.002+length,.006),(x,-.008-length*.5,.002))
    return Mesh(*(np.vstack(group) for group in zip(*pieces)))


def geometry(item):
    if item["shape"]=="key":
        return key_mesh()
    from .environment import Weather
    return Weather(item)


def animate(mesh,item,time,wind):
    if isinstance(mesh,Mesh):
        return mesh
    return mesh.at(time,wind,item.get("scale",1.))


def wet_shoes(instance,p,frames,own):
    """Darken leather and fabric touched by shallow water in this pose. `frames` says where the copies of a thing are."""
    from .sculpt import LEATHER,FABRIC
    mesh = instance.mesh
    pools = [(R@np.asarray(pool.get("position",[0,0,0]))+T,np.linalg.norm(R[:2,:2],axis=0)*np.asarray(pool.get("scale",[1,1,1]))[:2])
             for k,pool in p["objects"].items() if pool["shape"]=="pool" for R,T in zip(*frames(k))]
    if not pools:
        return
    local = mesh.positions @ instance.transform.T + instance.position
    fabric = (mesh.surface[:,5]==LEATHER)|(mesh.surface[:,5]==FABRIC)
    shades = []
    for R,T in zip(*frames(own)):
        shade = np.ones(len(local))
        for center,size in pools:
            point = local@R.T+T-center
            footprint = np.all(np.abs(point[:,:2])<1.5*size,axis=1)
            damp = np.clip((.046-point[:,2])/.043,0.,1.)*footprint*fabric
            shade = shade*(1-.48*damp)
        shades.append(shade)
    # Copies share one pair of shoes, only as wet as those of the driest.
    mesh.surface[:,:3] *= np.max(shades,axis=0)[:,None]
