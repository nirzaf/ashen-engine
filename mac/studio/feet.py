"""Each time somebody's foot comes down: the second, the side (1 is left), how hard, and the middle of the sole in metres from
where he stands at the start. A walking step is .8 hard. Plants, water and the sound of steps all read it here."""
import json

import numpy as np

from .locomotion import all_steps, deed_steps, footfalls, plan_route, travelled, treads
from .movement import Footing
from .person import tall
from .schema import Problem
from .sculpt import rotate


SOLE = .062         # from the ankle of somebody 1.75 m tall to the middle of the sole


def person(opts, seconds, ground=None):
    """Somebody who walks a route, or walks and runs without one. `ground` tells the height of the land under points."""
    route, hips = plan_route(opts), opts.get("hips",1)
    for t,side,hard,foot in treads(opts,seconds):
        if t>=seconds: continue
        gone,facing,unit = travelled(opts,t)
        yaw = route.pose(t,hips).feet[side][1] if route else 0
        spot = (gone+facing@(foot+rotate(z=yaw)@[0,-1000*SOLE,0]))*unit
        if ground: spot[2] = ground(spot[None])[0]
        yield t,side,hard,spot


def figure(mover, do, pose, heading, seconds):
    """A figure or a sculpture that walks, runs, dances or hops."""
    from .doing import until
    from .moves import steered
    if not mover.walkers or not do: return []
    do,way = steered(do,pose)
    long = until(seconds)
    known = mover.__dict__.setdefault("trod",{})
    key = json.dumps(do,default=float),heading,long
    if key not in known:
        walked = [(t,side,hard,mover.sole(do,t,heading,side,spot)) for t,side,hard,spot in footfalls(mover,do,heading,long)]
        known[key] = sorted([*walked,*mover.landings(do,long,heading)],key=lambda row: row[0])
    turn = rotate(z=way or 0)
    return [(t,side,hard,turn@spot) for t,side,hard,spot in known[key] if t<seconds]


def land(ground, at, turn, scale=1):
    """The height of the land `ground`, as mesh, place and turn, for somebody who stands `at` a place."""
    return Footing(ground,at,turn,scale,np.eye(3),np.zeros(3),1.).heights


def placed(item):
    return np.asarray(item.get("position",[0,0,0]),float),rotate(*item.get("rotation",()))


def steps(shot, name, seconds, walked=None):
    """What anybody in a shot does up to a second."""
    item = shot.data["objects"].get(name,{})
    opts = item.get("person",{})
    if "do" in opts or hasattr(shot,"deed_seats") and item.get("shape","person")=="person":
        rows = deed_steps(shot,name,seconds) if walked is None else walked.get(name,())
        if rows or "do" in opts or not item: return rows
    if item["shape"]=="person":
        if "rig" in opts: return []
        ground = shot.data["objects"].get(opts.get("ground"))
        if ground:
            at,turn = placed(ground)
            ground = land((shot.meshes[opts["ground"]],at,turn*np.asarray(ground.get("scale",1))),*placed(item),item.get("scale",1))
        return list(person(tall(opts,item.get("seed",0)),seconds,ground))
    if item["shape"]=="measured" and isinstance(item.get("goal"),list):
        from .body import sample,timed_steps
        return list(timed_steps(item["goal"],sample(item.get("physique","athlete"))[0],seconds))
    if item["shape"] in ("figure","sculpture"):
        bones = shot.meshes[name] if item["shape"]=="figure" else shot.sculptures[name].bones
        if bones: return figure(bones.mover,item.get("do"),item.get("pose"),shot.headings.get(name),seconds)
    return []


def cues(shot, seconds):
    """The sound of every step of everyone, heard from where the camera is."""
    from .sound import heard
    walked = {}
    if getattr(shot,"deeds",None) or hasattr(shot,"deed_seats"):
        for name,*step in all_steps(shot,seconds): walked.setdefault(name,[]).append(step)
    contacts = [(t,name,spot,[dict(kind="footstep",count=1,pitch=.55*side,gain=hard)])
                for name in shot.data["objects"] for t,side,hard,spot in steps(shot,name,seconds,walked)]
    if not contacts:
        raise Problem("footsteps","Include a walk, run, turn, stairs or a dance with a landing before the cut")
    return heard(shot.data,shot.drops,seconds,contacts,shot.flights,shot)


def splashes(shot, pool, who):
    """Where the steps of somebody hit a pool, as its own events."""
    item = shot.data["objects"][pool]
    at,size = np.asarray(item.get("position",[0,0,0])),np.asarray(item.get("scale",[1,1,1]))
    out = []
    for t,_,hard,spot in steps(shot,who,shot.data["duration"]):
        hit = shot.sample(t).origin(who).point(spot)[0]-at
        if np.any(np.abs(hit[:2])>1.5*size[:2]) or not -.20<=hit[2]<=.001: continue
        out.append(dict(at=t,xy=hit[:2],strength=min(1.5,hard/.82)))
    if len(out)>64: raise Problem("splashes","Use at most 64 steps in one pool, or author timed splashes")
    return out
