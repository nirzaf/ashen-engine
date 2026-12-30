"""Seekable terrain contact, carried weight and secondary character motion."""
from math import exp, sin
import numpy as np

from .schema import Problem


class Footing:
    """Sample the same two triangles per cell as the survey, in rig millimetres."""
    def __init__(self, ground, position, rotation, scale, facing, origin, unit):
        mesh,offset,matrix = ground
        if (np.linalg.norm(matrix[:2,2])>1e-6 or matrix[2,2]<=0 or
                np.linalg.norm(rotation[:2,2])>1e-6 or rotation[2,2]<=0):
            raise Problem("person.ground","Keep terrain and character upright. Rotate about Z only")
        self.axes = mesh.axes
        self.floor = mesh.positions[:,2]
        self.bottom = getattr(mesh,"bottom",None)
        model = rotation*np.asarray(scale)*unit
        self.offset = np.asarray(position)+model@origin-offset
        self.xy = np.linalg.solve(matrix[:2,:2],np.column_stack(((model@facing)[:2,:2],self.offset[:2])))
        self.z = matrix[2,2],model[2,2]

    def heights(self, points):
        xy = points[...,:2]@self.xy[:,:2].T+self.xy[:,2]
        from .world import sampler
        sample,solid = sampler(self.axes,*np.moveaxis(xy,-1,0))
        z = sample(self.floor)
        if self.bottom is not None: solid = solid & (z>sample(self.bottom))
        if not np.all(solid): raise Problem("person.ground","Keep the whole path including toes on solid land")
        return (z*self.z[0]-self.offset[2])/self.z[1]

    def root_height(self):
        # Average the immediate support area rather than bobbing with each pebble.
        return self.heights(np.array([[0,0],[-68,0],[68,0],[0,68],[0,-68]])).mean()


def response(events, t, mass, rotation):
    """Closed form impulse response of a damped upper body at any shutter time."""
    offset = np.zeros(2)
    for event in events:
        dt = t-event["at"]
        if 0<dt<2.5:
            offset += np.array(event["impulse"])*1000/mass*exp(-4.4*dt)*sin(8*dt)/8
    return np.clip(rotation[:2,:2].T@offset,-76,76)


def balance(joints, mass, load, displacement, contacts, scale, unit):
    # Segment weights sum to one before adding the pack. A support margin is a
    # static diagnostic only. A moving body can deliberately cross this boundary.
    com = .20*joints["pelvis"]+.33*joints["chest"]+.08*joints["head"]
    stance = []
    support = []
    for label in ("left","right"):
        def at(part):
            return joints[label+"_"+part]
        com += (.05*at("hip")+.064*at("knee")+.033*at("ankle")+.027*at("elbow")+.021*at("wrist"))
        if contacts[label]:
            stance.append(label)
            support.append(at("sole")[:2])
    if load:
        com = (com*mass+joints["pack"]*load)/(mass+load)
    joints["center_of_mass"] = com
    margin = None
    if support:
        a,b = support[0],support[-1]
        ab = b-a
        fraction = np.clip((com[:2]-a)@ab/max(1,ab@ab),0,1)
        delta = com[:2]-a-ab*fraction
        margin = round(float((50-np.linalg.norm(delta))*unit*np.min(scale)),5)
    return dict(load_kg=load,stance=stance,support_margin_m=margin,
                response_m=round(float(np.linalg.norm(displacement)*unit),5))


def ride(t, wind, carry, facing, acting=False):
    """Relative air and the turn over the same interval as a walk, in the rider's axes."""
    R,p = carry(t)
    dt = min(.22,t)
    before,q = carry(t-dt) if dt else (R,p)
    velocity = (p-q)/dt if dt else np.zeros(3)
    air = np.linalg.solve(R,np.r_[wind,0.]-velocity)
    turn = np.linalg.solve(before,R)[:,0]
    lag = np.clip(np.arctan2(turn[1],turn[0]),-.85,.85)
    # A deed is dressed in its parent's axes. A walking rig adds the lag after its own turn.
    if acting: air[0] += 6*lag
    return (facing@air)[:2],lag


def flow(t, wind, frame, route, pose, speed, hips, turn=0.):
    # Lag is analytic, so nonsequential camera samples give the same result.
    air = frame[:2,:2].T@wind
    lag = 0.
    if pose:
        past = route.pose(max(0,t-.22),hips)
        lag = np.clip(np.radians(pose.heading-past.heading),-.85,.85)
        speed = np.linalg.norm(pose.origin-past.origin)/220
    return np.clip(air+[0,speed],-12,12),lag+turn
