"""Prop-led hand constraints. All targets are sampled at the current shutter time."""
from dataclasses import dataclass
from math import pi, sin

import numpy as np
from scipy.spatial.transform import Rotation

from .locomotion import ease
from .sculpt import norm


@dataclass
class Hold:
    prop: str
    phase: str
    world: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    point: np.ndarray
    reach: float
    curl: float
    middle: np.ndarray
    start: float
    end: float
    blend: float


def targets(entries, time, transform, position, rotation, scale):
    """Convert current prop anchors into person-local metres before the gait transform."""
    result = {}
    for spec in entries:
        progress = 1+min(time-spec["start"],spec["end"]-time)/spec.get("blend",.55)
        if progress<=0:
            continue
        offset,matrix = transform(spec["prop"])
        axes = matrix/np.linalg.norm(matrix,axis=0)
        basis = rotation.T @ axes
        for label in ("left","right"):
            if label in spec:
                world = offset+matrix@spec[label]
                center = (rotation.T @ (world-position))/scale
                phase = "reach" if time<spec["start"] else "release" if time>spec["end"] else "hold"
                middle = (rotation.T @ (offset+matrix@[0,0,spec[label][2]]-position))/scale
                result[label] = Hold(spec["prop"],phase,world,center,basis,np.asarray(spec[label],float),
                                     ease(progress/.74),ease((progress-.74)/.26),middle,spec["start"],spec["end"],spec.get("blend",.55))
    return result


def grip_center(side):
    return np.array([-side*28.,-3.,-68.])


def summarize(report, name, grasps, time):
    """Keep one record per hand and prop, excluding the opening and closing arcs."""
    for side,grasp in grasps.items():
        if grasp["phase"]!="hold":
            continue
        key = f"{name}.{side}.{grasp['prop']}"
        summary = report.setdefault("grasp_summary",{}).setdefault(
            key,dict(samples=0,missed=0,max_error_m=0.,worst_at=round(time,6)))
        summary["samples"] += 1
        summary["missed"] += int(not grasp["held"])
        if grasp["error_m"]>summary["max_error_m"]:
            summary.update(max_error_m=grasp["error_m"],worst_at=round(time,6))


UPPER,FORE = 316.,255.
# What a body does without effort: lean ahead and aside, turn at the waist (degrees) and sink (mm).
EASY = np.array([36.,14.,24.,190.])
FURTHEST = np.array([82.,30.,48.,545.])


def over(x, limit, scale):
    """How far something goes past what is comfortable."""
    return np.maximum(0.,x-limit)/scale


def turning(v):
    """Rotation matrices of a row of rotation vectors, in degrees."""
    return Rotation.from_rotvec(v,degrees=True).as_matrix()


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def dot(a, b):
    return (a*b).sum(-1)


def bent(body, seated):
    """The turn of the trunk about the hips, and where the hips go to keep it over the feet."""
    pitch,aside,twist,sink = body.T
    zero = 0*pitch
    trunk = turning(np.column_stack((pitch,aside,zero)))@turning(np.column_stack((zero,zero,twist)))
    away = trunk[...,2]*[-185.,-185.,0.]
    away[:,1] += .16*sink
    away[:,2] = -sink
    return trunk,away*(1-seated)


def thigh(body, hips, seated):
    """How far the thighs are raised in degrees, from hanging straight down. The trunk folds onto them and no further."""
    tall = 860-body[:,3]
    leg = np.minimum(np.hypot(tall,hips[:,1]),872)
    raised = np.arctan2(hips[:,1],tall)+np.arccos(np.clip((445**2+leg**2-430**2)/(890*leg),-1,1))
    return np.degrees(raised)*(1-seated)+88*seated


class Arm:
    """One hand on a handle, and everything about it that an arm can and cannot do.

    The hand has three freedoms: round the handle, oblique across it, and the elbow round the line from the
    shoulder to the wrist. A handle can be taken four ways: either end up, from either side of it."""
    ways = ((1,0),(-1,0),(1,180),(-1,180))

    def __init__(self, hold, side, pelvis, origin, facing, height, shoulder):
        self.side,self.pelvis,self.shoulder = side,pelvis,shoulder
        self.center = facing.T@(hold.center/height-origin)-pelvis
        self.frame = facing.T@hold.basis
        out = np.array([hold.point[0],hold.point[1],0.])
        self.free = np.linalg.norm(out)<.001
        self.out = self.frame@(np.array([1.,0.,0.]) if self.free else norm(out))
        self.body = facing.T@(hold.middle/height-origin)-pelvis
        self.round = max(0.,np.linalg.norm(self.center-self.body)-45)

    def ease(self, way):
        """Where the hand starts. A plain stick has no side, so it comes from where the shoulder is."""
        near = (self.shoulder-self.center)@self.hand(way,np.array([[0.,0,0],[90.,0,0]]))[...,2].T
        return [np.degrees(np.arctan2(near[1],near[0])) if self.free else 0.,0.,0.]

    def hand(self, way, own):
        end,back = self.ways[way]
        turn,oblique = np.radians(back+own[:,0]),np.radians(own[:,1])
        down = -end*self.frame[:,2]
        straight = self.side*np.cross(self.out,down)
        elbow = np.cos(turn)[:,None]*straight+np.sin(turn)[:,None]*self.out
        along = np.cos(oblique)[:,None]*down+np.sin(oblique)[:,None]*elbow
        elbow = np.cos(oblique)[:,None]*elbow-np.sin(oblique)[:,None]*down
        return np.stack((np.cross(along,elbow),along,elbow),-1)

    def pose(self, way, own, trunk, hips):
        """The hand, the wrist, the shoulder and the way the elbow points."""
        hand = self.hand(way,own)
        wrist = self.center-hand@grip_center(self.side)
        shoulder = hips+trunk@self.shoulder
        return hand,wrist,shoulder,self.pole(wrist-shoulder,trunk,own)

    def pole(self, line, trunk, own):
        line = unit(line)
        pole = trunk@[self.side*130.,90.,-245.]
        pole = unit(pole-line*dot(pole,line)[:,None])
        swing = np.radians(own[:,2])[:,None]
        return np.cos(swing)*pole+np.sin(swing)*np.cross(line,pole)

    def strain(self, way, own, trunk, hips):
        """Everything uncomfortable about it, as a row of numbers to make small."""
        hand,wrist,shoulder,pole = self.pose(way,own,trunk,hips)
        line = wrist-shoulder
        far = np.linalg.norm(line,axis=-1)
        r = np.clip(far,75,569)
        line = line/far[:,None]
        along = (UPPER**2-FORE**2+r*r)/(2*r)
        elbow = shoulder+line*along[:,None]+pole*np.sqrt(np.maximum(0,UPPER**2-along**2))[:,None]
        fore = unit(elbow-wrist)
        # How the wrist bends, toward the palm or the back and toward the thumb or the little finger.
        x,y,z = np.moveaxis((fore[:,None]@hand)[:,0],-1,0)
        bend = np.degrees(np.arccos(np.clip(z,-1,1)))/np.maximum(np.hypot(x,y),1e-9)
        # How the forearm rolls. With the thumb toward the upper arm it does not.
        upper = shoulder-elbow
        across = upper-fore*dot(upper,fore)[:,None]
        thumb = -hand[...,1]
        thumb = thumb-fore*dot(thumb,fore)[:,None]
        roll = np.degrees(np.arctan2(dot(np.cross(across,thumb),fore),dot(across,thumb)))
        crook = np.linalg.norm(across,axis=-1)/UPPER
        # The trunk and what is held take room.
        spots = wrist[:,None]+fore[:,None]*FORE*np.array([.3,.55,.8,1.])[:,None]
        q = (spots-hips[:,None])@trunk
        beside = np.hypot(q[...,0]*.82,q[...,1])+np.maximum(0,q[...,2]-430)
        clear = np.linalg.norm(spots-self.body,axis=-1)
        turn = own[:,0]
        aside = () if self.free else (.25*turn/60,over(turn,25 if self.ways[way][1] else 75,9),over(-turn,25,9))
        rows = [over(far,490,40),over(far,540,5),over(-far,-150,25),
                over(abs(bend*x),45,8),over(abs(bend*y),26,7),over(abs(roll),78,12)*np.sqrt(crook),
                .5*own[:,1]/15,over(abs(own[:,1]),24,3),.5*own[:,2]/45,over(elbow[:,2]-shoulder[:,2],0,70),
                *aside,*(over(-beside,-168,20)).T]
        if self.round:
            rows.extend(over(-clear,-self.round-44,9).T)
        return np.stack(rows,-1)


def settle(arms, ways, seated, before=None):
    """Find how somebody stands and holds the arms for all of this at once, with the least effort, downhill
    from how it was before or from standing at ease."""
    size = np.concatenate((EASY,np.tile([30.,15.,40.],len(arms))))
    def felt(x):
        frame = x[:,:4]*EASY
        trunk,hips = bent(frame,seated)
        # A little movement costs as much for what it gives as a large one, so nobody stirs without need.
        effort = x[:,:4]*np.sqrt((x[:,:4]**2+.06)**-.5+.5)*[1,1,1,1+30*seated]
        past = over(abs(frame),FURTHEST,FURTHEST*.05)
        back = 3*np.minimum(0,x[:,[0,3]])
        fold = over(frame[:,:1]+thigh(frame,hips,seated)[:,None],143,4)
        crouch = over(frame[:,3:],45+9*np.maximum(0,frame[:,:1]),45)      # knees give way under somebody who leans
        return np.concatenate((effort,past,back,fold,crouch,*(arm.strain(way,x[:,4+3*i:7+3*i]*size[4:7],trunk,hips)
                                                  for i,(arm,way) in enumerate(zip(arms,ways)))),1)
    x = (np.concatenate((np.zeros(4),*(arm.ease(way) for arm,way in zip(arms,ways)))) if before is None else before)/size
    now = felt(x[None])[0]
    damp = 1.
    step = 1e-4*np.eye(len(x))
    for _ in range(40):
        slope = (felt(np.concatenate((x+step,x-step)))).reshape(2,len(x),-1)
        slope = (slope[0]-slope[1])/2e-4
        pull,shape = slope@now,slope@slope.T
        for _ in range(6):
            move = -np.linalg.solve(shape+damp*np.eye(len(x)),pull)
            move /= max(1.,np.abs(move).max()/.8)
            then = felt((x+move)[None])[0]
            if then@then<now@now:
                break
            damp *= 4
        else:
            break
        x,now = x+move,then
        damp = max(1e-3,damp*.3)
        if np.abs(move).max()<1e-4:
            break
    return x*size,float(now@now)


class Asked(BaseException):
    """Ends the building of a character as soon as it is known where it stands and what its hands are after."""


class Grip:
    """How one character holds things through a shot.

    What a body does now follows from what it did before: a hand keeps the way it took a prop, and nobody jumps
    from one good pose to another. So a hold is worked out from its start, a quarter of a second at a time, and
    every moment lies on a smooth line through that. `ask` tells the arms and how far somebody sits at any time.
    Where it cannot tell about the start, a moment is worked out by itself, so it never matters which one came first."""
    pace = .25

    def __init__(self, ask):
        self.ask,self.known,self.taken,self.lines = ask,{},{},{}

    def about(self, t, labels):
        """The arms and the seat at a moment, or None when these hands are not after anything then."""
        if t not in self.known:
            self.known[t] = self.ask(t)
        found = self.known[t]
        return found if found and all(k in found[0] for k in labels) else None

    def way(self, label, hold, now):
        """The easiest of the ways to take it. The back of a hand has little room beside the prop."""
        key = label,hold.start
        if key not in self.taken:
            start = self.about(hold.start,[label])
            arms,seated = start or now
            arm = arms[label]
            costs = [settle([arm],[way],seated)[1]+(1 if back else 0) for way,(_,back) in enumerate(arm.ways[:2 if arm.free else 4])]
            if not start:
                return int(np.argmin(costs))
            self.taken[key] = int(np.argmin(costs))
        return self.taken[key]

    def at(self, t, holds, labels, now):
        """What the trunk and these hands do at a moment."""
        some = [holds[k] for k in labels]
        ways = [self.way(k,holds[k],now) for k in labels]
        first = max(h.start for h in some)
        low,high = max(h.start-h.blend for h in some),min(h.end+h.blend for h in some)
        if first>=high:                                 # one hand lets go before the other is there
            first = (low+high)/2
        done = self.lines.setdefault((*labels,*(h.start for h in some)),{})
        if not done:
            start = self.about(first,labels)
            arms,seated = start or now
            found = settle([arms[k] for k in labels],ways,seated)[0]
            if not start:
                return found
            done[0] = found
        def knot(k):
            step = 1 if k>0 else -1
            for i in range(0,k,step):
                if i+step not in done:
                    when = first+(i+step)*self.pace
                    about = self.about(when,labels) if low<when<high else None
                    if about:
                        arms,seated = about
                        done[i+step] = settle([arms[k] for k in labels],ways,seated,done[i])[0]
                    else:
                        done[i+step] = done[i]
            return done[k]
        u = (t-first)/self.pace
        i = int(np.floor(u))
        u -= i
        a,b,c,d = (knot(i+k) for k in (-1,0,1,2))
        return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)))


def stance(grip, time, holds, arms, seated):
    """How far the trunk goes ahead, aside and round and how far it sinks, with the arms set for their holds."""
    body = np.zeros(4)
    for label,arm in arms.items():
        arm.way,arm.own = grip.way(label,holds[label],(arms,seated)),np.zeros(3)
    # Each hand comes and goes by its own time, and the body with it.
    for some in ([k] for k in arms) if len(arms)<2 else ([*arms],*([k] for k in arms)):
        part = np.prod([holds[k].reach if k in some else 1-holds[k].reach for k in arms])
        if part>0:
            found = grip.at(time,holds,some,(arms,seated))
            body += part*found[:4]
            for i,k in enumerate(some):
                arms[k].own += part/holds[k].reach*found[4+3*i:7+3*i]
    return body


def reach(hold, arm, trunk, shoulder, wrist, elbow, hand_rot, digits):
    """Bring the wrist in from outside the handle, then close the fingers."""
    w,side = hold.reach,arm.side
    basis = arm.hand(arm.way,arm.own[None])[0]
    goal = arm.pelvis+arm.center-basis@grip_center(side)
    arc = sin(pi*w)
    wanted = (1-w)*wrist+w*goal+arc*np.array([side*83.,0.,166.])
    delta = wanted-shoulder
    length = np.linalg.norm(delta)
    if length<1e-6:
        delta,length = np.array([0.,0.,-1.]),1.
    soft = min(length,569)-max(0.,60-abs(length-569))**2/240      # an arm slows down before it is straight
    near = length+arc*(soft-length)
    wrist = shoulder+delta*(np.clip(near,75,569)/length)
    pole = arm.pole((wrist-shoulder)[None],trunk[None],arm.own[None])[0]
    pole = (1-w)*(elbow-shoulder)+w*np.linalg.norm(elbow-shoulder)*pole
    if w<1:
        twist = Rotation.from_matrix(basis@hand_rot.T).as_rotvec()
        basis = Rotation.from_rotvec(w*twist).as_matrix()@hand_rot
    digits = tuple(f*(1-w) for f in digits)
    return wrist,pole,basis,digits


def wrap_angles(start,length):
    """Aim each phalanx tangent to a 9 mm handle, allowing room for the finger pad."""
    hand = np.array([0.,-start[2]])
    center = np.array([28.,68.])
    angles = []
    for fraction,radius in zip((.46,.31,.23),(18.5,17.5,16.5)):
        delta = center-hand
        # The radius is opposite the offset angle in the tangent triangle.
        angle = np.arctan2(delta[1],delta[0])+np.arcsin(min(1,radius/np.linalg.norm(delta)))
        hand += length*fraction*np.array([np.cos(angle),np.sin(angle)])
        angles.append(pi/2-angle)
    return np.unwrap(angles)
