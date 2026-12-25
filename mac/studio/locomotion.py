"""Plan finite actions in rig space. Any shutter sample can seek directly to a pose."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, pi, sin

import numpy as np

from .schema import Problem
from .sculpt import rotate


PLANT = .09  # Fraction of a transfer spent resting on both feet at each end.


def cycle_seconds(motion, tempo):
    return (.72 if motion=="run" else 1.04)/tempo


def travelled(opts, time):
    """How far a character has gone in rig millimetres, the way it faces and the size of a millimetre."""
    unit, route = opts.get("height",1.75)/1750, plan_route(opts)
    if route:
        pose = route.pose(time,opts.get("hips",1))
        return pose.origin,rotate(z=pose.heading),unit
    motion, incline = opts.get("motion","idle"), opts.get("incline",0)
    stride = 0 if motion=="idle" or opts.get("in_place") else (1820 if motion=="run" else 1160)*opts.get("stride",1)*opts.get("leg_length",1)
    origin = np.array([0.,-stride*time/cycle_seconds(motion,opts.get("tempo",1)),0.])
    return rotate(x=-incline)@origin if incline else origin,np.eye(3),unit


def treads(opts, seconds):
    """When a character plants a foot, on which side (1 is left) and how loud, and where in rig millimetres from its origin."""
    route, hips = plan_route(opts), opts.get("hips",1)
    if route:
        for m in route.moves:
            if m.kind not in ("walk","stairs","turn"):
                continue
            for k in range(m.count):
                t = m.start+(k+1-PLANT)*m.seconds/m.count
                side = (-1 if m.angle<0 else 1)*(-1)**k
                yield t,side,.48 if m.angle else .82,route.pose(t,hips).feet[side][0]
    elif opts.get("motion") in ("walk","run"):
        from .person import step
        motion, incline = opts["motion"], opts.get("incline",0)
        period = cycle_seconds(motion,opts.get("tempo",1))
        stride = (1820 if motion=="run" else 1160)*opts.get("stride",1)*opts.get("leg_length",1)
        for side,phase in ((1,0),(-1,.5)):
            foot = rotate(x=-incline)@step(0,motion,side,hips,stride)[3]["sole"]
            first = (phase-opts.get("phase",0))%1*period
            for k in range(ceil((seconds-first)/period-1e-9)):
                yield first+k*period,side,1 if motion=="run" else .8,foot


def footfalls(mover, do, heading, seconds):
    """The same for a figure or a sculpture, read from the path its feet follow, in metres from where it stands."""
    from .steps import ease as rise, flat
    kept, mover.paths = mover.paths, {}
    mover.at(do,0,heading)
    path, = mover.paths.values()
    mover.paths = kept
    path.lay(seconds)
    long, turned = mover.long, np.radians(path.face(path.x))
    for leg in mover.walkers:
        slow, fast = mover.lag[leg.name], mover.fast_lag[leg.name]
        rounds = path.phase+slow*(1-path.quick)+fast*path.quick
        for i in np.flatnonzero(np.diff(np.floor(rounds))>0):
            k = np.floor(rounds[i+1])
            t = float(path.x[i]+(k-rounds[i])/(rounds[i+1]-rounds[i])*(path.x[i+1]-path.x[i]))
            if not 0<=t<seconds:
                continue
            at,world,way,true,face,quick = path.read(t,path.at,path.world,path.way,path.true,turned,path.quick)
            over = mover.gait.over*(1-quick)+mover.fast.over*quick
            lag = slow*(1-quick)+fast*quick
            before, here = (path.place(leg,k-n-lag+over) for n in (1,0))
            # A foot that hardly moves makes no step. A shorter step and a smaller figure are softer.
            much = float(rise(.012*long,.45*long,np.linalg.norm(here[0]-before[0])+abs(here[1]-before[1])*max(leg.size,.1*long)))
            if much>.1:
                spot = flat(world,face-true)+flat(here[0]-at,face-way)
                yield t,int(mover.sided(leg.name)),(.8+.2*quick)*much*min(1,max(.3,long/.88)),np.array([*spot,0.])


def footstep_cues(shot, seconds):
    """A cue for every step of everyone who walks, heard from where the camera is."""
    from .moves import steered
    from .scene import pose
    from .sound import heard
    from .ways import went
    contacts = []
    for name,item in shot.data["objects"].items():
        steps = ()
        if item["shape"]=="person":
            opts = item.get("person",{})
            steps = []
            for t,side,gain,foot in treads(opts,seconds):
                if t<seconds:
                    p = pose(shot.data,min(t,shot.data["duration"]))
                    now = p["objects"][name]
                    gone = went(shot,name,now,t,rotate(*now.get("rotation",())),lambda kind,key: p[kind][key])
                    _,facing,unit = travelled(opts,t)
                    steps.append((t,side,gain,gone+facing@foot*unit))
        elif item.get("do") and item["shape"] in ("figure","sculpture"):
            bones = shot.meshes[name] if item["shape"]=="figure" else shot.sculptures[name].bones
            if bones and bones.mover.walkers:
                do,way = steered(item["do"],item.get("pose"))
                steps = [(t,side,gain,rotate(0,0,way or 0)@foot) for t,side,gain,foot in footfalls(bones.mover,do,shot.headings.get(name),seconds)]
        contacts += [(t,name,point,[dict(kind="footstep",count=1,pitch=.55*side,gain=gain)]) for t,side,gain,point in steps]
    if not contacts:
        raise Problem("footsteps","Include a walk, run, turn or stairs with a landing before the cut")
    return heard(shot.data,shot.drops,seconds,contacts)


def ease(t):
    u = min(1.,max(0.,t))
    return u*u*(3-2*u)


@dataclass(frozen=True)
class Move:
    kind: str
    start: float
    seconds: float
    origin: np.ndarray
    heading: float
    # One move consists of 'count' transfers, including a closing step.
    count: int = 1
    tread: float = 0.
    rise: float = 0.
    angle: float = 0.
    seat: float = 0.


def plan_route(settings, path="person"):
    moves = settings.get("route")
    if not moves:
        return None
    if (settings.get("motion")=="run" or settings.get("in_place") or
            settings.get("phase",0) or settings.get("incline",0)):
        raise Problem(path+".route","Use a route without run, phase, incline or in_place")
    commands = tuple(tuple(sorted(move.items())) for move in moves)
    return _plan(commands, settings.get("height",1.75), settings.get("tempo",1),
                 settings.get("leg_length",1), settings.get("stride",1), path)


@lru_cache(maxsize=64)
def _plan(commands, height, tempo, leg_length, stride, path):
    unit = height/1750
    step_length = 580*leg_length*stride
    moves = []
    origin = np.zeros(3)
    heading = start = seat = 0.
    for index, pairs in enumerate(commands):
        spec = dict(pairs)
        key = f"{path}.route[{index}]"
        if seat and not ("stand" in spec or "wait" in spec):
            raise Problem(key,"Stand before another move")
        if "wait" in spec:
            move = Move("wait",start,spec["wait"],origin,heading,seat=seat)
        elif "sit" in spec or "stand" in spec:
            if "sit" in spec:
                seat = spec["sit"]/unit
                if not 330 <= seat <= 600:
                    raise Problem(key,f"Choose a seat between {330*unit:.4g} and {600*unit:.4g} metres for this height")
                kind = "sit"
            else:
                if not seat or not spec["stand"]:
                    raise Problem(key,"Use stand=true after a sit")
                kind = "stand"
            move = Move(kind,start,1.14/tempo,origin,heading,seat=seat)
            if kind=="stand":
                seat = 0.
        elif "turn" in spec:
            angle = spec["turn"]
            if not angle:
                raise Problem(key,"Give a nonzero angle in degrees")
            count = 2*ceil(abs(angle)/60)
            move = Move("turn",start,count*.335/tempo,origin,heading,count,angle=angle)
            heading += angle
        else:
            if "walk" in spec:
                distance = spec["walk"]/unit
                n = max(1,ceil(distance/step_length-1e-9))
                kind,tread,rise = "walk",distance/n,0.
                seconds = .52/tempo
            else:
                n = abs(spec["stairs"])
                if not n:
                    raise Problem(key,"Use a positive stair count to climb or a negative one to descend")
                tread = spec.get("tread",.32)/unit
                rise = spec.get("rise",.16)/unit*(1 if spec["stairs"]>0 else -1)
                if not 280<=tread<=510*leg_length or abs(rise)>215*leg_length:
                    low = max(.22,280*unit)
                    high = min(.55,510*leg_length*unit)
                    limit = min(.23,215*leg_length*unit)
                    raise Problem(key,f"For this figure use tread {low:.5g} to {high:.5g} m and rise up to {limit:.5g} m")
                kind,seconds = "stairs",.62/tempo
            move = Move(kind,start,(n+1)*seconds,origin,heading,n+1,tread,rise)
            origin = origin + rotate(z=heading) @ [0,-n*tread,n*rise]
        moves.append(move)
        start += move.seconds
    return Route(moves,origin,heading,seat,start,unit)


class Route:
    def __init__(self,moves,origin,heading,seat,duration,unit):
        self.moves = moves + [Move("hold",duration,1.,origin,heading,seat=seat)]
        self.starts = tuple(m.start for m in self.moves)
        self.summary = dict(duration_s=round(duration,6),end_m=(origin*unit).round(6).tolist(),
                            heading=heading, ends_seated=bool(seat),
                            steps=sum(m.count for m in moves if m.kind in ("walk","turn","stairs")))

    def pose(self,time,hips):
        index = max(0,bisect_right(self.starts,time)-1)
        m = self.moves[index]
        t = min(1.,max(0.,(time-m.start)/m.seconds))
        width = 91*hips
        if m.kind in ("wait","hold","sit","stand"):
            seated = float(bool(m.seat))
            if m.kind in ("sit","stand"):
                seated = ease(t if m.kind=="sit" else 1-t)
            feet = {s:(np.array([s*width,0.,0.]),s*6,0.,True) for s in (-1,1)}
            return Pose(m,index,m.origin,m.heading,feet,seated=seated)

        # The first and last transfers cover half a step each. Position
        # and velocity match the constant-speed middle and both rest poses.
        k = min(m.count-1,int(t*m.count))
        u = t*m.count-k
        side = (-1 if m.angle<0 else 1)*(-1)**k
        progress = k-.5+u
        if k==0:
            progress = .5*u*u
        elif k==m.count-1:
            progress = m.count-1-.5*(1-u)**2
        step = np.array([0.,-m.tread,m.rise])
        origin = m.origin+rotate(z=m.heading) @ (step*progress)
        angle = m.angle*ease(t)
        heading = m.heading+angle
        up = min(1.,max(0.,(u-PLANT)/(1-2*PLANT)))
        loft = sin(pi*up)**2
        feet = {}
        for s in (-1,1):
            swinging = s==side
            phase = up if swinging else 0.
            pitch = 0.
            if m.kind=="turn":
                # The inside foot opens the turn, then the other closes.
                before = (k+int(not swinging))//2
                yaw = m.angle*2*(before+ease(phase))/m.count-angle
                point = rotate(z=yaw) @ [s*width,0.,0.]
                if swinging:
                    point[2] += 49*loft
            else:
                yaw = 0.
                a,b = (max(0,k-1),min(m.count-1,k+1)) if swinging else (k,k)
                x = z = ease(phase)
                if m.rise and swinging:
                    # The trailing foot crosses two risers. Stagger its lifts
                    # so the knee does not snap up through both at toe-off.
                    climb = phase if m.rise>0 else 1-phase
                    z = ease(climb/.37)
                    if b-a==2:
                        z = .5*(z+ease((climb-.33)/.36))
                    x = ease((climb-.28)/.72)
                    if m.rise<0:
                        x,z = 1-x,1-z
                point = np.array([s*width,0.,0.])+step*(a-progress)
                point[1] -= m.tread*(b-a)*x
                point[2] += m.rise*(b-a)*z
                if swinging:
                    point[2] += (72 if m.rise else 79)*loft
                    if not m.rise:
                        pitch = -22*sin(2*pi*phase)*sin(pi*phase)
            feet[s] = point,yaw+6*s,pitch,not swinging or u<=PLANT or u>=1-PLANT

        strength = ease(t*m.count)*ease((1-t)*m.count)
        weight = -side*sin(pi*u)**2
        swing = (feet[-1][0][1]-feet[1][0][1])/580
        return Pose(m,index,origin,heading,feet,weight=weight,swing=swing,
                    activity=strength,lift=loft,lead=max(-22,min(22,m.angle*.18))*sin(pi*t))


@dataclass
class Pose:
    move: Move
    index: int
    origin: np.ndarray
    heading: float
    feet: dict
    weight: float = 0.
    swing: float = 0.
    activity: float = 0.
    lift: float = 0.
    lead: float = 0.
    seated: float = 0.
