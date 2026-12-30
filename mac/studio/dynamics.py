"""Analytic drop trajectories and time-addressable local environment meshes."""
from bisect import bisect_right
from dataclasses import dataclass
from math import sqrt

import numpy as np
from ashen_core import Mesh, box, cylinder, ring

SHAPES = ("key", "pool", "spray", "reeds", "dust", "smoke")
RIGID = ("box","cylinder","sphere","ring","key","mug","carrier","bottle")
G = 9.81


def FIELDS(array, number, record, ID):
    """Object fields, independent of the schema module's initialization order."""
    drop = record(dict(support={"type":"string", "pattern":ID}, at=number(0,3600),
                       mass=number(.001,500), friction=number(.01,2),
                       restitution=number(0,.85), velocity=array(number(-30,30))), "support")
    splash = record(dict(at=number(0,60), xy=array(number(-500,500),2,2),
                         strength=number(.05,2)), "at","xy")
    return {"drop":{**drop, "description":"Release a rigid shape above a static box. Use kg, seconds and XYZ velocity in m/s."},
            "splashes":{"anyOf":[array(splash,1,32),{"type":"string","pattern":ID}],
                        "description":"Local metre splash events with at, xy, strength. Or the ID of somebody whose steps fall in it."}}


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
            if "on" in item or "on" in contact:
                raise Problem(path+".drop",'Place the falling object and its support in world coordinates, without "on"')
            if shape not in RIGID or moves(name):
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
                opts = figure.get("person",{})
                if not (figure.get("shape")=="person" and "rig" not in opts and (opts.keys()&{"route","do"} or opts.get("motion","idle")!="idle")
                        or figure.get("shape") in ("figure","sculpture") and figure.get("do") or isinstance(figure.get("goal"),list)):
                    raise Problem(path+".splashes","Name somebody who walks, dances or has a list to do, outside groups and copies, or supply timed events")
                if moves(name):
                    raise Problem(path+".splashes","Use a stationary emitter with automatic steps")
        if shape in SHAPES[1:] and not ("on" in item and shape in ("spray","dust","smoke")) and (any(item.get("rotation",[])) or f"objects.{name}.rotation" in tracks):
            raise Problem(path+".rotation","Keep weather and water world aligned. Use light.wind to aim the breeze")


@dataclass
class Flight:
    start: float
    position: np.ndarray
    velocity: np.ndarray


class Drop:
    """Rigid translation against the top of a stationary box, with fixed orientation."""
    def __init__(self, item, mesh, support, path="drop", until=float("inf"), broken=None):
        from .schema import Problem
        from .joins import place
        spec = item["drop"]
        self.broken = float("inf") if broken is None else broken
        until = min(until,self.broken)
        self.mass = spec.get("mass",.12)
        mu = spec.get("friction",.4)
        self.decel = mu*G
        restitution = spec.get("restitution",.26)
        if not 0<=restitution<=.85 or mu<=0 or self.mass<=0:
            raise Problem(path,"Choose restitution from 0 to 0.85 and positive friction and mass")
        p = np.array(item.get("position",[0,0,0]),float)
        self.initial = p.copy()
        v = np.array(spec.get("velocity",[0,0,0]),float)
        turn, at = place(item)
        shape = mesh.positions @ turn.T + (at-p)
        self.shape = shape[mesh.corners] if hasattr(mesh,"corners") else shape
        _, base = place(support)
        scale = np.asarray(support.get("scale",[1,1,1]))
        floor = float(base[2]+scale[2]-shape[:,2].min())
        if p[2]<floor-1e-7:
            raise Problem(path,"Raise the object above its support")
        low = base[:2]-scale[:2]*.5-shape[:,:2].min(axis=0)
        high = base[:2]+scale[:2]*.5-shape[:,:2].max(axis=0)
        t = spec.get("at",0.)
        built,self.until = support.get("lifetime",(0.,float("inf")))
        self.flights,self.hits = [],[]
        self.slide = self.release = None
        self.settle = float("inf")
        landing = None
        # Each flight is one closed-form arc. A contact changes velocity by
        # its normal impulse and a Coulomb-limited tangential impulse.
        while True:
            self.flights.append(Flight(t,p.copy(),v.copy()))
            speed = sqrt(v[2]**2 + 2*G*max(0.,p[2]-floor))
            dt = (v[2]+speed)/G
            if not built<=t+dt<self.until:
                break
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
            contact = round(float(t),7)
            if speed>.01 and contact<self.broken:
                self.hits.append(dict(at=contact,impulse_ns=round(float(self.mass*delta),6)))
            v[2] = rebound
            if not rebound:
                self.slide = Flight(float(t),p.copy(),v.copy())
                self.settle = float(t+np.linalg.norm(v[:2])/self.decel)
                break
        self.starts = [arc.start for arc in self.flights]
        if landing is None: return
        if self.slide and self.until<float("inf"):
            pos,vel,_ = self.state(self.until)
            self.release = Flight(self.until,pos,vel)
        # Tangential travel is monotonic on a horizontal support. What it does after the shot is nobody's concern.
        last = min(self.settle,self.until) if self.slide else self.starts[-1]
        for at in (landing,min(last,until)):
            xy = self.state(at)[0][:2]
            if landing<=until and (np.any(xy<low-1e-6) or np.any(xy>high+1e-6)):
                raise Problem(path+".support","Move the landing and slide fully over the box or widen it")

    def state(self,t):
        t = min(t,self.broken)
        i = bisect_right(self.starts,t)-1
        if i<0:
            return self.initial,np.zeros(3),"waiting"
        released = self.release is not None and t>=self.until
        if released or not self.slide or t<self.slide.start:
            arc = self.release if released else self.flights[i]
            dt = t-arc.start
            return (arc.position+dt*arc.velocity-[0,0,.5*G*dt**2],
                    arc.velocity-[0,0,G*dt],"fall" if not i or released else "bounce")
        dt = min(self.settle,t)-self.slide.start
        span = self.settle-self.slide.start
        u = min(1.,dt/span) if span else 1.
        return (self.slide.position+dt*(1-.5*u)*self.slide.velocity,
                (1-u)*self.slide.velocity,"slide" if t<self.settle else "rest")

    def report(self,t):
        if t>=self.broken:
            return dict(phase="broken",impacts=self.hits)
        p,v,phase = self.state(t)
        return dict(phase=phase,position_m=p.round(6).tolist(),velocity_m_s=v.round(6).tolist(),
                    mass_kg=self.mass,rest_s=round(self.settle,7) if self.settle<self.until else None,impacts=self.hits)


class Drops(dict):
    """The falling things of a scene by name, and the scene they fall in."""
    def __init__(self,data):
        super().__init__()
        self.data = data


def prepare(data,meshes,actions=None):
    if actions is None:
        from . import pieces
        actions = pieces.actions(data)
    schedules = {name:schedule for group,schedule in actions.values() for name in group}
    objects = data["objects"]
    result = Drops(data)
    for name,item in objects.items():
        if "drop" in item:
            key = item["drop"]["support"]
            support = objects[key]
            if key in schedules:
                from .pieces import lifetime
                support = dict(support,lifetime=lifetime(schedules[key]))
            broken = schedules[name][2] if name in schedules else None
            result[name] = Drop(item,meshes[name],support,"$.objects."+name+".drop",data["duration"],broken)
    return result


def apply_drops(drops,p,time):
    for name,drop in drops.items():
        p["objects"][name]["position"] = drop.state(time)[0].tolist()


def impact_cues(shot,seconds):
    from .schema import Problem
    from .sound import heard
    contacts, stage = [], shot
    if hasattr(shot,"drops"):
        drops,actions,told = shot.drops,shot.actions,shot.told()
    else:
        stage = shot.contacts()        # a Python shot says what falls as it is built
        drops,actions,told = stage.drops,stage.scene.actions,stage.told()
    if actions:
        from .pieces import impacts
        contacts.extend(impacts(shot,seconds,actions,told))
    from . import marks
    for name,drop in drops.items():
        for hit in drop.hits:
            if hit["at"]>=seconds:
                break
            gain, support = min(1.8,sqrt(hit["impulse_ns"])), told.drops[name][1]
            objects = {o.owner:o for o in reversed(marks.then(shot,hit["at"])) if hasattr(o,"owner")} if told.much(support) else {}
            contacts.append((hit["at"],name,np.zeros(3),marks.voice(gain,drop.mass,marks.stuff(objects[support].material),marks.stuff(objects[name].material))
                             if told.much(support) else [dict(kind="tick",gain=gain,pitch=-5,duration=.14),dict(kind="impact",gain=gain*.4,pitch=10,duration=.22)]))
    contacts.extend(marks.strikes(shot,told,seconds))
    hits = heard(drops.data,drops,seconds,contacts,stage.flights,stage)
    if not hits:
        raise Problem("impacts","Include a drop, a blow, a break or a build that lands before the cut")
    return hits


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
    body = getattr(mesh,"body",mesh)
    kind = np.rint(body.surface[:,5])
    fabric = np.flatnonzero((kind==LEATHER)|(kind==FABRIC))
    if not len(fabric): return
    local = body.positions[fabric] @ instance.transform.T + instance.position
    shades = []
    for R,T in zip(*frames(own)):
        shade = np.ones(len(local))
        for center,size in pools:
            point = local@R.T+T-center
            footprint = np.all(np.abs(point[:,:2])<1.5*size,axis=1)
            damp = np.clip((.046-point[:,2])/.043,0.,1.)*footprint
            shade = shade*(1-.48*damp)
        shades.append(shade)
    # Copies share one pair of shoes, only as wet as those of the driest.
    shade = np.max(shades,axis=0)
    if not (shade<1).any(): return
    mesh.surface = mesh.surface.copy()
    mesh.surface[fabric,:3] *= shade[:,None]
    if hasattr(mesh,"clothes"):
        piece,take = mesh.clothes
        wet = np.ones(len(body.positions))
        wet[fabric] = shade
        piece.surface = piece.surface.copy()
        piece.surface[:,:3] *= wet[take,None]
