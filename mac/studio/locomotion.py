"""Plan finite actions in rig space. Any shutter sample can seek directly to a pose."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property,lru_cache
from math import ceil, isfinite, pi, sin

import numpy as np

from .schema import Problem
from .sculpt import rotate
from .steps import WALK,RUN,tread


STEPS = "walk","run","stairs","turn"
MAX_STEPS = 2048
PLANT = .09  # Fraction of a transfer spent resting on both feet at each end.


def cycle_seconds(motion, tempo):
    return (.72 if motion=="run" else 1.04)/tempo


def going(opts):
    """How a person walks or runs without a route: the gait, how far a round takes them in rig millimetres and its seconds."""
    run, size = opts["motion"]=="run", opts.get("height",1.75)/1.75
    stride, period = (1820 if run else 1160)*opts.get("stride",1)*opts.get("leg_length",1), cycle_seconds(opts["motion"],opts.get("tempo",1))
    return (RUN if run else WALK).at(stride/period/1000*size**.5),stride,period


def travelled(opts, time):
    """How far a character has gone in rig millimetres, the way it faces and the size of a millimetre."""
    unit, route = opts.get("height",1.75)/1750, plan_route(opts)
    if route:
        pose = route.pose(time,opts.get("hips",1))
        return pose.origin,rotate(z=pose.heading),unit
    motion, incline = opts.get("motion","idle"), opts.get("incline",0)
    _,stride,period = (None,0,1) if motion=="idle" or opts.get("in_place") else going(opts)
    origin = np.array([0.,-stride*time/period,0.])
    return rotate(x=-incline)@origin if incline else origin,np.eye(3),unit


def treads(opts, seconds):
    """When a character plants a foot, on which side (1 is left) and how loud, and where in rig millimetres from its origin."""
    route, hips = plan_route(opts), opts.get("hips",1)
    if route:
        for m in route.moves:
            if m.kind not in STEPS:
                continue
            for k in range(m.count):
                t = m.landing(k)
                side = (-1 if m.angle<0 else 1)*(-1)**k
                yield t,side,.48 if m.angle else 1 if m.kind=="run" else .82,route.pose(t,hips).feet[side][0]
    elif opts.get("motion") in ("walk","run"):
        from .person import step
        motion, incline = opts["motion"], opts.get("incline",0)
        gait, stride, period = going(opts)
        for side,phase in ((1,0),(-1,.5)):
            foot = rotate(x=-incline)@step(0,gait,side,hips,stride)[0]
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
        rounds = path.rounds[leg.name]
        for i in np.flatnonzero(np.diff(np.floor(rounds))>0):
            k = np.floor(rounds[i+1])
            t = float(path.x[i]+(k-rounds[i])/(rounds[i+1]-rounds[i])*(path.x[i+1]-path.x[i]))
            if not 0<=t<seconds:
                continue
            at,world,way,true,face,quick = path.read(t,path.at,path.world,path.way,path.true,turned,path.quick)
            before, here = (path.fall(leg,k-n)[0] for n in (1,0))
            # A foot that hardly moves makes no step. A shorter step and a smaller figure are softer.
            much = float(rise(.012*long,.45*long,np.linalg.norm(here[0]-before[0])+abs(here[1]-before[1])*max(leg.size,.1*long)))
            if much>.1:
                spot = flat(world,face-true)+flat(here[0]-at,face-way)
                yield t,int(mover.sided(leg.name)),(.8+.2*quick)*much*min(1,max(.3,long/.88)),np.array([*spot,0.])


def all_steps(shot,seconds):
    """Read the cast within each stretch of a Python shot. Keep only landings in that stretch."""
    from .act import timings
    script = getattr(shot,"script",None)
    source = script or shot
    t = min(seconds,shot.data["duration"])
    if script: t = float(np.nextafter(t,0.))
    hands,steps = timings(source,t)
    names,places = {},{}
    for (who,end,_),contacts in sorted(steps.items(),key=lambda item:item[0][2]):
        props,players = hands.samples[end]
        if script and end not in names:
            names[end] = {o.face_key:k for k,o in props.items() if hasattr(o,"face_key")}
        name = names[end][who] if script else who
        settings,seed,pos,heading = players[who]
        if script and name not in shot.data["objects"]:
            shot.data["objects"][name] = dict(shape="person",position=pos,rotation=(0,0,heading),person=settings,seed=seed)
        item = shot.data["objects"][name]
        # Deeds include position and heading. The placement still supplies scale and tilt.
        turn = rotate(z=heading)
        for at,side,gain,point in contacts:
            if at>=seconds: continue
            if script:
                if at not in places: places[at] = script.cast(at)[1]
                if who not in places[at]: continue
            local = np.linalg.solve(turn,point-pos)
            if script and not shot.joined:
                # Sound uses the frame recorded at zero. Move the print there from the frame of the landing.
                _,_,base,angle = places[at][who]
                spot = base+rotate(z=angle)@local
                local = rotate(z=-item["rotation"][2])@(spot-item["position"])
            yield name,at,side,gain,local


def deed_steps(shot,name,seconds):
    return [(t,side,gain,point) for k,t,side,gain,point in all_steps(shot,seconds) if k==name]


def footstep_cues(shot,seconds):
    from .feet import cues
    return cues(shot,seconds)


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
    size: float = 1.  # Height over 1.75 m.

    @cached_property
    def gait(self):
        if self.kind in ("walk","run","stairs"):
            return (RUN if self.kind=="run" else WALK).at(self.tread*self.count/self.seconds/1000*self.size**.5)

    @property
    def plant(self): return self.gait.duty-.5 if self.gait else PLANT

    def span(self,n):
        """When footprint n is stepped on and left, in transfers. A walk starts and ends on both feet, a run too."""
        lands,leaves = n-self.plant,n+1+self.plant
        return min(lands,self.count-.06) if n>0 else min(lands,0),max(leaves,self.count) if n==self.count-1 else max(leaves,.06)

    def landing(self,k):
        """The time at which transfer k puts its foot down."""
        u = self.span(k+1)[0]-k
        if self.rise:
            lo,hi = 0.,1.
            for _ in range(40):
                mid = (lo+hi)/2
                if riser(mid)<u: lo = mid
                else: hi = mid
            u = hi
        return float(self.start+(k+u)*self.seconds/self.count)


def riser(u):
    """On stairs the body waits over the new foot, then hurries the other one past the riser."""
    return u-.076*np.sin(2*pi*u)


def finite(value, path):
    try:
        if isfinite(value): return value
    except OverflowError:
        pass
    raise Problem(path,"Give a finite distance in metres, angle in degrees or time in seconds, such as walk 3 m")


def poses(steps, beats=0, path="person.route"):
    """Bound both footfalls and the samples used to balance the body between them."""
    if finite(steps,path)>MAX_STEPS or 3*beats>7*MAX_STEPS+1:
        raise Problem(path,f"Keep a route within {MAX_STEPS} steps and {7*MAX_STEPS+1} poses. Shorten the walk or turn, use fewer beats or split it across shots.")
    return max(17,7*steps+1,3*beats)


def plan_route(settings, path="person"):
    moves = settings.get("route")
    if not moves:
        return None
    if settings.get("in_place") or settings.get("phase",0) or settings.get("incline",0):
        raise Problem(path+".route","Use a route without phase, incline or in_place")
    poses(len(moves),path=path+".route")
    commands = tuple(tuple(sorted(move.items())) for move in moves)
    return _plan(commands, settings.get("height",1.75), settings.get("tempo",1),
                 settings.get("leg_length",1), settings.get("stride",1), path, settings.get("motion")=="run")


@lru_cache(maxsize=64)
def _plan(commands, height, tempo, leg_length, stride, path, run):
    unit = height/1750
    step_length = (910 if run else 580)*leg_length*stride
    moves = []
    origin = np.zeros(3)
    heading = start = seat = 0.
    steps = 0
    for index, pairs in enumerate(commands):
        spec = dict(pairs)
        key = f"{path}.route[{index}]"
        for value in spec.values(): finite(value,key)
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
            steps += count
            poses(steps,path=key)
            move = Move("turn",start,count*.335/tempo,origin,heading,count,angle=angle)
            heading += angle
        else:
            if "walk" in spec:
                distance = spec["walk"]/unit
                n = max(1,ceil(finite(abs(distance)/step_length,key)-1e-9))
                kind,tread,rise = "run" if run else "walk",distance/n,0.
                seconds = cycle_seconds(kind,tempo)/2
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
            steps += n+1
            poses(steps,path=key)
            move = Move(kind,start,(n+1)*seconds,origin,heading,n+1,tread,rise,size=height/1.75)
            origin = origin + rotate(z=heading) @ [0,-n*tread,n*rise]
        moves.append(move)
        start = finite(start+move.seconds,key)
    return Route(moves,origin,heading,seat,start,unit,steps)


class Route:
    def __init__(self,moves,origin,heading,seat,duration,unit,steps):
        self.moves = moves + [Move("hold",duration,1.,origin,heading,seat=seat)]
        self.starts = tuple(m.start for m in self.moves)
        self.summary = dict(duration_s=round(duration,6),end_m=(origin*unit).round(6).tolist(),
                            heading=heading, ends_seated=bool(seat),steps=steps)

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
            # Before a step the weight leaves the middle, and afterwards it settles there.
            shared = ease(min((max(q.start-time,time-q.start-q.seconds) for q in self.moves if q.kind in STEPS),default=1.)/.7)
            return Pose(m,index,m.origin,m.heading,feet,seated=seated,shared=shared)

        # The first and last transfers cover half a step each. Position
        # and velocity match the constant-speed middle and both rest poses.
        k = min(m.count-1,int(t*m.count))
        u = t*m.count-k
        if m.rise:
            u = riser(u)
        side = (-1 if m.angle<0 else 1)*(-1)**k
        progress = k-.5+u
        if k==0:
            progress = .5*u*u
        elif k==m.count-1:
            progress = m.count-1-.5*(1-u)**2
        strength = ease(t*m.count)*ease((1-t)*m.count)
        # The hips pass over a foot before the middle of its time on the ground.
        if m.gait: progress += (m.gait.duty-2*m.gait.over)*strength
        step = np.array([0.,-m.tread,m.rise])
        origin = m.origin+rotate(z=m.heading) @ (step*progress)
        angle = m.angle*ease(t)
        heading = m.heading+angle
        up = min(1.,max(0.,(u-PLANT)/(1-2*PLANT)))
        loft = sin(pi*up)**2
        feet,rounds = {},{}
        for s in (-1,1):
            swinging = s==side
            phase = up if swinging else 0.
            pitch = 0.
            stands = not swinging or u<=PLANT or u>=1-PLANT-1e-10
            if m.kind=="turn":
                # The inside foot opens the turn, then the other closes.
                before = (k+int(not swinging))//2
                yaw = m.angle*2*(before+ease(phase))/m.count-angle
                point = rotate(z=yaw) @ [s*width,0.,0.]
                if swinging:
                    point[2] += 49*loft
            else:
                yaw = 0.
                # Count from this foot's last landing, including the two feet at rest.
                n = k-swinging
                # Converting the sound cue back from seconds can lose the last bit.
                if n+2<=m.count and k+u>=m.span(n+2)[0]-1e-10: n += 2
                elif n>0 and k+u<m.span(n)[0]-1e-10: n -= 2
                lands,leaves = m.span(n)
                stands = k+u<=leaves
                phase = 0. if stands else (k+u-leaves)/(m.span(n+2)[0]-leaves)
                v = m.gait.duty*max(0.,k+u-lands)/(leaves-lands) if stands else m.gait.duty+(1-m.gait.duty)*phase
                rounds[s] = v
                roll,lift,x,_ = tread(m.gait,v,1750)
                a,b = (min(m.count-1,max(0,i)) for i in (n,n+2))
                z = 0.
                if m.rise and not stands:
                    # Clear the near riser before coming forward, and the next before landing.
                    climb = phase if m.rise>0 else 1-phase
                    z = ease(climb/.37)
                    if b-a==2: z = .5*(z+ease((climb-.33)/.36))
                    x = ease((climb-.28)/.72)
                    if m.rise<0: x,z = 1-x,1-z
                    lift += 72*sin(pi*phase)**2
                point = np.array([s*width,0.,0.])+step*(a-progress)
                point[1] -= m.tread*(b-a)*x
                point[2] += m.rise*(b-a)*z+lift
                pitch = roll*strength
            feet[s] = point,yaw+6*s,pitch,bool(stands)

        weight = -side*sin(pi*u)**2
        swing = (feet[-1][0][1]-feet[1][0][1])/580
        return Pose(m,index,origin,heading,feet,weight=weight,swing=swing,
                    gait=m.gait,rounds=rounds,seconds=2*m.seconds/m.count,stride=2*abs(m.tread),
                    activity=strength,lift=loft,shared=0.,lead=max(-22,min(22,m.angle*.18))*sin(pi*t))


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
    # How far both feet share the weight. It is 0 while they step.
    shared: float = 1.
    # How the feet go round: the gait, the place of each in its round, the seconds that takes and the way it covers.
    gait: object = None
    rounds: dict = None
    support: dict = None
    seconds: float = 1.
    stride: float = 0.


def balance(dt,gravity,height,lever,hip,support,load,reserve,free,knee=None):
    """Minimise support error and joint moments together. Distances are horizontal metres,
    moments divided by body weight. The two unknowns at each knot are hip and trunk travel."""
    from scipy.sparse import diags, eye, vstack
    from scipy.linalg import solveh_banded
    n = len(hip)
    basis = eye(2*n,format="csr")
    x,y = basis[::2],basis[1::2]
    del basis
    # Reflect the end samples for zero velocity. The pressure centre leads a falling mass.
    d = diags([1.,-2.,1.],[-1,0,1],shape=(n,n),format="csr")
    d[0,0] = d[-1,-1] = -1
    acc = d/(dt*dt)
    centre = x+lever*y
    z = np.asarray(height).reshape(-1,1)
    acceleration = acc@centre
    pressure = centre-acceleration.multiply(z/gravity)
    # Angular acceleration and gravity both contribute to the moment about the hip.
    torque = lever*(y-acceleration.multiply(.35*z/gravity))
    anchor = np.asarray(free)[:,None]
    costs = [(pressure, support-load, 6*anchor),
             (torque, -load, 1.), (centre, support-load, 1.3*anchor/reserve),
             (x, hip, 1.4+14*(1-anchor)),(y, 0, .42),
             (acc@x,0,.022/reserve),(acc@y,0,.012/reserve)]
    if knee is not None:
        # Below the thigh, the knee carries the upper links and their load with a shorter lever.
        costs.append((.86*centre-acceleration.multiply(.46*z/gravity),.86*knee-load,.9*anchor/reserve))
    A = vstack([a.multiply(w) for a,_,w in costs],format="csr")
    b = np.vstack([np.broadcast_to(v*w,hip.shape) for _,v,w in costs])
    H = A.T@A
    band = np.zeros((6,2*n))
    for k,row in enumerate(band): row[:2*n-k] = H.diagonal(-k)
    result = solveh_banded(band,A.T@b,lower=True)
    return result[::2],result[1::2]
