"""A parametric adult figure with continuous time, planted steps and two-link limbs."""
from math import sin, cos, pi, sqrt
from functools import lru_cache, partial

import numpy as np
from ashen_core import Mesh
from scipy.spatial.transform import Rotation

from .sculpt import Sculpt, Figure, triangle_count, SKIN, FABRIC, LEATHER, pigment, rotate, norm, profile, xyz
from .portrait import portrait
from .locomotion import cycle_seconds, plan_route
from .grasp import Arm, Asked, bent, grip_center, reach as reach_handle, stance, turning, wrap_angles
from . import movement
from .anatomy import neck as shaped_neck


def hinge(a, b, pole, upper, lower):
    """Analytic two-bone IK. A pole vector determines the bend plane."""
    d = b-a
    r = max(np.linalg.norm(d), .01)
    axis = d/r
    bend = norm(pole-axis*np.dot(pole, axis))
    if np.linalg.norm(bend) < .5:                # the pole lies along the limb
        bend = norm(np.cross(axis, [0,0,1] if abs(axis[0])>.9 else [1,0,0]))
    along = (upper**2-lower**2+r*r)/(2*r)
    return a + axis*along + bend*sqrt(max(0, upper**2-along**2))


def limb(s, a, joint, b, sections, color, kind, guide=(1, 0, 0), seat=None):
    # Round the centreline across the joint with a quadratic arc tangent
    # to both bones. Sample more rings where the cloth changes direction.
    k, w, h = np.array(sections).T
    grid = np.unique(np.r_[k,.83,.88,.91,.94,.975,1.,1.03,1.065,1.10,1.14,1.17])
    w,h = np.interp(grid,k,w),np.interp(grid,k,h)
    k = grid
    path = np.where((k<1)[:,None], a + k[:,None]*(joint-a), joint + (k-1)[:,None]*(b-joint))
    span = .21
    mask = abs(k-1)<span
    u = ((k[mask]-1+span)/(2*span))[:,None]
    path[mask] = joint+span*((1-u)**2*(a-joint)+u**2*(b-joint))
    # Compress the inside of a bent sleeve or trouser leg. The outside
    # stays taut and the patch normals follow the new fabric surface.
    inside = norm(a-joint)+norm(b-joint)
    bend = min(1.,np.dot(inside,inside)*.5)
    ridge = (np.cos((k-1)*70)*.055-.062)*np.exp(-((k-1)/.116)**2)
    def folds(points):
        radial = points-path[:,None]
        compression = np.maximum(0,norm(radial)@norm(inside))**2
        points += radial*(compression*(bend*ridge[:,None]))[...,None]
        if seat is not None:
            # The front lip of the seat ends partway along the thigh.
            support = np.clip((.49-k)/.11,0,1)
            points[:,:,2] += np.maximum(0,seat-points[:,:,2])*support[:,None]
        return points
    s.tube(path, np.column_stack((w,h)), color, kind, 24, guide, deform=folds)


@lru_cache(maxsize=24)
def hand(side, skin, digits, wrap=0., opening=0.):
    palm = Sculpt()
    color = pigment(skin)
    # A flattened, continuous section from inside the cuff to the knuckles.
    z,w,h = profile([(-87,1,27),(-79,9,36),(-69,12,39),(-51,14,41),
                     (-34,15,37),(-14,17,31),(1,18,27),(17,19,26),(25,3,9)],4)
    angle = np.linspace(0,2*pi,41)
    y = -3+h[:,None]*np.sin(angle)
    x = w[:,None]*np.sign(np.cos(angle))*abs(np.cos(angle))**.65
    # Soft pads on the palm side and shallow tendons on the back.
    pad = np.exp(-((y+22)/15)**2-((z[:,None]+36)/26)**2)
    knuckles = np.cos((y+12)*2*pi/19)*np.exp(-((z[:,None]+61)/25)**2)
    x += side*np.where(x*side<0,-5*pad,1.1*knuckles)
    palm.patch(xyz(x,y,z[:,None]),color,SKIN,loop=True)
    markers = {"palm":np.array([-side*16,-4,-41])}
    names = ("index","middle","ring","little")
    for j, length in enumerate((76, 83, 79, 63)):
        y = -31+19*j
        # Flex at the knuckle and both interphalangeal joints. The little
        # finger closes first and spread diminishes as the hand closes.
        flex = digits[j+1]**(1.12-.12*j)
        angles = np.radians(np.cumsum([4+72*flex, 5+91*flex, 3+54*flex]))
        path = [np.array([0.,y,-70.+abs(j-1)*2])]
        if wrap:
            angles += wrap*(wrap_angles(path[0],length)-angles)
        for angle, frac in zip(angles,(.46,.31,.23)):
            segment = norm(np.array([-side*sin(angle), (j-1.5)*.085*(1-flex)*(1-wrap), -cos(angle)]))
            delta = length*frac*segment
            path.extend((path[-1]+.28*delta,path[-1]+.72*delta,path[-1]+delta))
        for joint in (3,6):
            path[joint] = .7*path[joint]+.15*(path[joint-1]+path[joint+1])
        tip = path[-1]+5*segment
        path.extend((tip-2*segment,tip))
        markers[names[j]+"_tip"] = tip
        palm.tube(path, [10,9.5,9.1,9.5,8.6,8.2,8.3,7.8,7.4,6.6,5.1,.5], color, SKIN, 14, (0,1,0))
        # The nail follows the last phalanx even as the finger curls back.
        back = side*norm(np.cross(segment,[0,1,0]))
        basis = np.column_stack((back,np.cross(segment,back),segment))
        palm.oval(tip-9*segment+6.25*back,(1.4,4.8,6.3),
                  color*.78+np.array([.18,.102,.086]),SKIN,basis,12)
    grip = digits[0]
    markers["thumb_tip"] = np.array([-side*(31+19*grip),-57+34*grip,-84+8*grip])
    thumb = np.array([(0,-21,-21),(-side*8,-39,-42),(-side*(18+12*grip),-52+10*grip,-62),
                      (-side*(29+18*grip),-57+28*grip,-79+6*grip),markers["thumb_tip"]])
    if opening:
        # Clear the top bend of an upright handle before closing the thumb.
        open_thumb = np.array([(0,-21,-21),(-side*9,-36,-30),(-side*22,-46,-35),
                               (-side*36,-48,-39),(-side*42,-49,-42)])
        thumb += opening*(open_thumb-thumb)
        closed = np.array([(0,-21,-21),(-side*11,-37,-34),(-side*27,-45,-42),
                           (-side*44,-42,-48),(-side*51,-42,-57)])
        thumb += wrap*(closed-thumb)
        markers["thumb_tip"] = thumb[-1]
    # Interpolate a little webbing at the base and round the thumb pad.
    u = np.linspace(0,4,17)
    path = np.column_stack(profile(thumb,4))
    palm.tube(path,np.interp(u,[0,1,1.6,2,2.8,3.4,3.8,4],[16,15,12,12.5,10.4,9,6,1]),
              color,SKIN,16)
    return palm,markers


@lru_cache(maxsize=1)
def outsole():
    """Longitudinal sole profile and signed arc length from the ankle."""
    y, w, h = profile([(-64,2,42),(-56,33,80),(-30,42,102),(6,45,113),(37,44,104),
                       (75,47,81),(113,52,59),(158,50,51),(191,34,39),(202,1,24)], 3)
    z = .016*np.minimum(0,y+43)**2 + .0046*np.maximum(0,y-144)**2
    arc = np.r_[0,np.cumsum(np.hypot(np.diff(y),np.diff(z)))]
    return y,w,h,z,arc-np.interp(0,y,arc)


@lru_cache(maxsize=16)
def shoe(color):
    boot = Sculpt()
    sole = pigment("#24242a")
    for upper in (False, True):
        # Cross sections from heel to toe. The sole stays tangent to Z=0.
        y,w,h,base,_ = outsole()
        a = np.linspace(0, 2*pi, 29)
        z0 = base+10 if upper else base
        height = np.maximum(1,h-z0) if upper else np.full_like(base,15)
        z = z0[:,None]+height[:,None]*((np.sin(a)+1)*.5)**1.7
        boot.patch(xyz(w[:,None]*np.cos(a), -y[:,None], z), pigment(color) if upper else sole,
                   LEATHER, loop=True)
    return boot


def step(phase, motion, side, hips, stride):
    """Roll over the rendered sole with a fixed ground reference in stance."""
    idle = motion == "idle"
    running = motion == "run"
    stance = .365 if running else .6
    t = 0 if idle else max(0, (phase-stance)/(1-stance))
    # A quintic transition between fixed footprints with zero ground speed
    # at both contact boundaries, plus a toe roll and a heel-first landing.
    ease = t**3*(10+t*(-15+6*t))
    # At a run the foot lands closer to the centre of mass, leaving more
    # travel for push-off. Heel recovery keeps the toes clear in flight.
    forward = side*39 if idle else stride*(phase-stance*.5-ease+(.046 if running else 0))
    lift = (238 if running else 58)*sin(t*pi)**2*(1+.5*sin(2*pi*t))
    heel, toe = (5,38) if running else (12,28)
    def ramp(x):
        u = min(1., max(0., x))
        return u*u*(3-2*u)
    if idle:
        pitch = 0
    elif phase <= stance:
        pitch = heel*(1-ramp(phase/.1))-toe*ramp((phase-stance+.16)/.16)
    else:
        pitch = -toe + (toe+heel)*ramp((t-.18)/.75)
        pitch -= (23 if running else 9)*sin(pi*min(1,t/.59))**2
    foot = np.array([side*(121 if idle else 76)*hips,forward,lift])
    return roll(foot,side*(10 if idle else 4),pitch,idle or phase<=stance)


def roll(foot,heading,pitch,contact):
    yaw = rotate(z=heading)
    orientation = yaw @ rotate(x=-pitch)
    y,_,_,z,arc = outsole()
    # Roll without sliding by matching the arc traversed to the ground
    # distance. Use the actual lowest vertex even at a steep toe-off.
    i = np.argmin(-y*orientation[2,1]+z*orientation[2,2]) if pitch else np.argmin(abs(y))
    sole = foot + yaw @ [0,-arc[i],0]
    origin = sole - orientation @ [0,-y[i],z[i]]
    marks = {"sole":sole,"heel":origin+orientation@[0,-y[0],z[0]],
             "toe":origin+orientation@[0,-y[-1],z[-1]]}
    return origin+orientation@[0,0,80], orientation, contact, marks


def soft_min(a, b, width):
    """Smoothly approach a reach limit without crossing it."""
    return min(a,b)-max(0.,width-abs(a-b))**2/(4*width)


def outside(points, centers, radii, frame, above, amount):
    """Move cloth out of a row of ellipsoids, each point out of the one it is deepest in and toward the side it lies on."""
    away = ((points[...,None,:]-centers)@frame)/radii
    k = np.linalg.norm(away,axis=-1).argmin(-1)
    away = np.take_along_axis(away,k[...,None,None],-2)[...,0,:]
    inside = np.maximum(0,1-(away**2).sum(-1))
    way = norm(away+above[k]@frame+1e-6)
    along = (away*way).sum(-1)
    step = np.where(inside>0,np.sqrt(along**2+inside)-along,0)
    return points+amount*(step[...,None]*way*radii[k])@frame.T


def rides(joint):
    """The part of the body a joint turns with."""
    if joint in ("head","eyes"):
        return "head"
    if joint == "chest" or joint.endswith("_shoulder"):
        return "chest"
    if joint == "pelvis" or joint.endswith("_hip"):
        return "pelvis"
    side,_,part = joint.partition("_")
    if side in ("left","right") and (part in ("wrist","palm","grip_center") or part.endswith("_tip")):
        return side+"_hand"


def attach(instance, joint, offset=(0,0,0), rot=(0,0,0)):
    """Where to add a prop so that it moves and turns with a joint: `s.add(shape, color, **hero.at("head", (0,0,.15)))`.
    The offset is in metres and both follow the body part. +X is the character's left, -Y is ahead, +Z is up."""
    part = rides(joint) if joint in instance.joints else None
    if part is None:
        raise ValueError(f"Attach to one of {', '.join(sorted(k for k in instance.joints if rides(k)))}")
    frame = instance.frames[part]
    m = frame @ rotate(*rot)
    angles = np.degrees([np.arctan2(m[2,1],m[2,2]),-np.arcsin(np.clip(m[2,0],-1,1)),np.arctan2(m[1,0],m[0,0])])
    return dict(pos=instance.joints[joint]+frame@np.asarray(offset,float),rot=tuple(float(a) for a in angles))


def rig(instance):
    """Expose the posed world-space joints to Python shots and data inspection."""
    instance.joints = {key: instance.transform @ point + instance.position
                       for key, point in instance.mesh.joints.items()}
    turned = {key: instance.transform @ frame for key, frame in instance.mesh.frames.items()}
    instance.frames = {key: frame/np.linalg.norm(frame,axis=0) for key, frame in turned.items()}
    instance.at = partial(attach,instance)
    instance.contacts = instance.mesh.contacts
    instance.gait = instance.mesh.gait
    instance.balance = dict(instance.mesh.balance)
    if instance.balance:
        instance.balance["center_m"] = instance.joints["center_of_mass"].round(6).tolist()
    instance.grasps = {}
    for label,hold in instance.mesh.holds.items():
        anchor = instance.joints[label+"_grip_center"]
        error = float(np.linalg.norm(anchor-hold.world))
        instance.grasps[label] = dict(prop=hold.prop,phase=hold.phase,target_m=hold.world.round(6).tolist(),
                                      error_m=round(error,6),curl=round(hold.curl,4),
                                      held=bool(hold.phase=="hold" and error<.001))
    return instance


@lru_cache(maxsize=24)
def figure_triangles(cut, coat=False, locks=False, pack=False, tailored=False):
    # Cache the topology of the selected clothing, hair and gear.
    mesh = Person({}, "#ffffff").build(0, {"cut":cut, "coat":coat, "locks":locks,
                                           "load_kg":int(pack), "tailored":tailored})
    return triangle_count(mesh)


class Person:
    """One mesh per figure preserves inspection, camera fitting and ray visibility."""
    def __init__(self, item, color):
        self.seed = item.get("seed", 0)
        self.color = color

    def build(self, time, opts, holds=None, *, wind=(0,0), ground=None,
              position=(0,0,0), rotation=None, scale=1, grip=None):
        s = Sculpt()
        get = opts.get
        style = get("style", 0)
        skin = get("skin", "#b97452")
        hair = get("hair", "#34201b")
        eyes = get("eyes", "#57827a")
        cloth = pigment(self.color)
        pants = pigment(get("trousers", "#263046"))
        shoulder = get("shoulders", 1)
        hips = get("hips", 1)
        build = get("build", 1)
        muscle = get("muscle", .35)-.35
        waist = get("waist", 1)
        leg_scale = get("leg_length", 1)
        height = get("height", 1.75)/1750
        motion = get("motion", "idle")
        route = plan_route(opts)
        pose = route.pose(time,hips) if route else None
        incline = get("incline",0)
        slope = rotate(x=-incline) if incline else None
        run = motion == "run"
        moving = motion != "idle"
        stride = (1820 if run else 1160)*get("stride",1)*leg_scale
        period = cycle_seconds(motion,get("tempo",1))
        cycle = time/period + get("phase", 0)
        theta = cycle*2*pi
        weight = sin(theta+(.36 if run else -.23)) if moving else sin(1.51*time+.27*self.seed)*.48
        swing = cos(theta-.16) if moving else 0
        bob = -cos(2*theta-(2.1 if run else .83)) if moving else 0
        breath = sin(2.4*time+.71*self.seed)
        distance = 0 if get("in_place",False) or not moving else stride
        travel = distance*time/period
        base_height = (882 if run else 919) if moving else 946
        leg_delta = 875*(leg_scale-1)
        pelvis = np.array([(19 if run else 32)*weight,0.,base_height+leg_delta+bob*(48 if run else 19)])
        turn = swing*(10 if run else 7)*get("stride",1)
        lean = (14 if run else (4 if moving else 0)) + incline*.36
        seated = 0.
        if pose:
            seated = pose.seated
            weight,swing = pose.weight,pose.swing
            bob = pose.lift-.5*pose.activity
            turn = 7*swing
            lean = (4+max(0,pose.move.rise)*.04)*pose.activity+5*seated+25*sin(pi*seated)
            stand_z = 946+leg_delta-39*pose.activity+28*pose.lift
            pelvis = np.array([51*weight,385*leg_scale*seated,
                               stand_z*(1-seated)+(pose.move.seat+115)*seated])
        twist = get("twist",0)
        tailored = get("tailored",False)
        hip_rot = rotate(0, -2.4*weight, twist*.34-turn)
        origin = np.array([0.,-travel,0.])
        facing = np.eye(3)
        if pose:
            facing,origin = rotate(z=pose.heading),pose.origin
        elif incline:
            origin = slope@origin
        rotation = np.eye(3) if rotation is None else rotation
        frame = rotation@facing
        load = get("load_kg",0)
        coat = get("coat",0)
        locks = get("locks",0) if get("cut")!="none" else 0
        events = get("pushes",())
        active = bool(load or events or ground is not None or coat or locks)
        mass = 72*build*(height/.001)**2
        displacement = movement.response(events,time,mass+load,frame)
        if load or events:
            # The pack pulls backwards. Counter with a small forward lean,
            # flex the knees and redistribute weight without moving the feet.
            lean += (load/(mass+load))*23*(1-seated)
            pelvis[2] -= (load*.73+.23*np.linalg.norm(displacement))*(1-seated)
            pelvis[:2] += .50*displacement
            pelvis[0] += 13*weight*(1-seated)
        if coat or locks:
            air,lag = movement.flow(time,wind,frame,route,pose,distance/period/1000,hips)
        if ground is not None:
            footing = movement.Footing(ground,position,rotation,scale,facing,origin,height)
            root_z = footing.root_height()
            origin = origin+np.array([0.,0.,root_z])
        torso = (464-leg_delta)/464
        rise = np.array([-12*weight, -lean*7.1*torso, (464-leg_delta)*cos(np.radians(lean))+3*breath])
        rise[:2] += .82*displacement
        chest_rot = rotate(lean-.10*displacement[1], 1.7*weight+.10*displacement[0], turn+twist)
        # Let the shoulder girdle follow a reaching hand.
        shifts,folds,stoop = {},0.,0.
        trunk = bow = np.eye(3)
        for side,label in ((-1,"right"),(1,"left")):
            hold = holds.get(label) if holds else None
            extension = .38*seated
            if hold:
                local_goal = facing.T @ (hold.center/height-origin)
                extension += hold.reach*np.clip((pelvis[1]+rise[1]-local_goal[1])/480,0,1)
            elif get(label+"_wrist") is not None:
                extension = np.clip(-get(label+"_wrist")[1]/.55,0,1)
            shifts[label] = np.array([-side*10.,-32.,8.])*extension
        sockets = {label:chest_rot @ (np.array([side*177*shoulder*(.78+.22*build+.055*muscle),0,-62 if tailored else -35])+shifts[label])
                   for side,label in ((-1,"right"),(1,"left"))}
        if holds:
            # Lean, turn and sink to what the hands are after.
            arms = {label:Arm(hold,1 if label=="left" else -1,pelvis,origin,facing,height,rise+sockets[label])
                    for label,hold in holds.items()}
            if grip is None:
                raise Asked(arms,seated)
            body = stance(grip,time,holds,arms,seated)
            (trunk,),(hips_to,) = bent(body[None],seated)
            pelvis = pelvis+hips_to
            hip_rot = turning(body[:3]*[.55,.4,.35])@hip_rot
            bow = turning(body[:3]*[.72,.5,.9])
            stoop = np.clip((body[0]+.11*body[3])/45,0,1)
            folds = stoop*stoop*(3-2*stoop)
            stoop = folds*(1-seated)
        # Solve both planted and swinging feet before placing the spine. Lower
        # the shared pelvis when a long stride would straighten either knee.
        legs, contacts = {}, {}
        reach = 872*leg_scale
        # A moving leg straightens over a few frames. Standing keeps its height.
        settle = 15+15*(pose.activity if pose else moving)
        for side,label in ((-1,"right"),(1,"left")):
            offset = hip_rot @ [side*91*hips,0,0]
            phase = (cycle + (.5 if side<0 else 0))%1
            if pose:
                ankle, foot_rot, contacts[label], marks = roll(*pose.feet[side])
            else:
                ankle, foot_rot, contacts[label], marks = step(phase,motion,side,hips,stride)
            if incline:
                ankle,foot_rot = slope@ankle,slope@foot_rot
                marks = {name:slope@v for name,v in marks.items()}
            if ground is not None:
                ankle,foot_rot,marks = footing.plant(ankle,foot_rot,marks,root_z,movement.sole_grid(outsole))
            delta = (pelvis+offset-ankle)[:2]
            limit = ankle[2]-offset[2]+sqrt(max(0,reach**2-delta@delta))
            pelvis[2] = soft_min(pelvis[2],limit,settle)
            legs[label] = offset,ankle,foot_rot,marks
        chest = pelvis + trunk @ rise
        chest_rot = trunk @ chest_rot
        # Bend the legs first. The jacket and coat lie over them.
        k,w,h = np.array([(0,70,84),(.12,85,107),(.28,83,98),(.5,77,86),(.76,64,70),
                          (.91,59,61),(.98,57,62),(1.06,57,56),(1.26,60,67),(1.45,58,60),
                          (1.68,49,48),(1.86,46,43),(1.92,49,47),(1.97,48,46),(2.04,39,37)]).T
        volume = 1+muscle*(.24*np.exp(-((k-.37)/.35)**2)+.30*np.exp(-((k-1.34)/.23)**2))
        volume *= 1-.13*np.exp(-(k/.18)**2)
        trousers = np.column_stack((k,w*hips**.55*volume,h*build**.6*volume))
        knees, bulk = {}, []
        along = np.linspace(.04,1.8,60)
        wide,deep = (np.interp(along,k,v)+8 for v in trousers.T[1:])
        for side,label in ((-1,"right"),(1,"left")):
            offset,ankle,*_ = legs[label]
            hip = pelvis+offset
            knee = knees[label] = hinge(hip,ankle,np.array([side*(.10+.45*stoop),-1,0]),445*leg_scale,430*leg_scale)
            f = along[:,None]
            bulk.append(np.where(f<1,hip+f*(knee-hip),knee+(f-1)*(ankle-knee)))
        bulk = np.concatenate(bulk),np.tile(wide,2),np.tile(deep,2)
        # Pelvis and a shaped long-sleeved jacket with a raised collar.
        s.oval(pelvis+[0,9,-9], ((157+7*seated)*hips,(112+6*seated)*build,106), pants, FABRIC, hip_rot, 32)
        upper = [(-20,199*shoulder,106,0),(9,184*shoulder,90,0),
                   (31,113,69,0),(49,72,64,0),(52,67,63,0),(87,67,63,0),(89,55,55,0)]
        if tailored:
            upper = [(-24,193*shoulder,101,1),(2,176*shoulder,86,4),(24,126,75,6),
                     (42,87,67,7),(52,69,63,5),(73,63,60,0),(75,55,53,0)]
        z, w, d, dy = profile([(-471,174*hips,128,5),(-462,180*hips,136,6),
                   (-447,180*hips,136,6),(-392,162*hips,118,1),(-317,139,103,0),
                   (-266,139,105,-1),(-196,156,120,-7),(-111,177*shoulder,130,-11),
                   (-65,187*shoulder,120,-9),*upper], 3)
        a = np.linspace(-pi, pi, 65)
        k = z[:,None]
        pleat = np.sin(.082*k+5*np.sin(2*a))*np.exp(-((k+380)/92)**2)*2.9
        mid = np.exp(-((k+280)/110)**2)
        rib = np.exp(-((k+90)/73)**2)
        width = 1+(waist-1)*mid+.12*muscle*rib
        depth = 1+(waist-1)*mid+(.17*muscle+.016*breath)*rib
        hem = np.clip((-k-350)/94,0,1)
        # The neckline always fits the neck, even on a very slim torso.
        fit = np.clip((40-k)/82,0,1)
        x = (w[:,None]*(1+.32*(build-1)*(1-hem)*fit)*width+pleat)*np.sin(a)
        y = dy[:,None]-(d[:,None]*(1+(build-1)*fit)*depth+pleat)*np.cos(a)
        if coat:
            # A jacket hem ends above the thigh. A long coat needs room
            # around both thigh caps all the way up to the hip seam.
            shape = (np.sin(a)**4+np.cos(a)**4)**(-.23)
            ease = hem*(1-.75*seated)
            x *= 1+ease*(shape*(1.09+.08*muscle)-1)
            y *= 1+ease*(shape*(1.08+.12*muscle)-1)
        # Keep the hem on the hips while the shoulders turn in opposition.
        local = xyz(x,y,np.where(k<0,k*torso,k))
        follow = np.clip((-k-155)/310,0,1)[...,None]
        follow = follow*follow*(3-2*follow)
        points = (local @ chest_rot.T+chest)*(1-follow) + (
            (local+[0,0,464-leg_delta]) @ hip_rot.T+pelvis)*follow
        # Lift the front hem over the thighs without moving the back seam.
        tuck = np.clip((-k-207)/264,0,1)**1.35
        front = np.clip((np.cos(a)+.22)*1.52,0,1)
        points[...,2] += (106*build**.6+9)*seated*tuck*front
        # The hem rides up over a raised thigh.
        lap = np.searchsorted(z,-266)
        hung = movement.drape(points[lap::-1],bulk)[0][::-1]
        points[:lap+1] += (1-folds)*(hung-points[:lap+1])
        # The fabric moves with the shoulders instead of detaching the sleeve from the back.
        for side,label in ((-1,"right"),(1,"left")):
            blade = np.clip(side*x/146,0,1)*np.exp(-((k+51)/124)**2)
            points += blade[...,None]*(chest_rot @ shifts[label])
        if folds:
            # Whoever bends down folds over the hips and the thighs, and the jacket lies on them.
            low = np.searchsorted(z,-120)
            upper = np.tile(along,2)<1.05
            near = np.where((np.arange(len(upper))<len(along))[:,None],*(knees[k]-pelvis-legs[k][0] for k in ("right","left")))
            above = chest-pelvis-norm(near)*(norm(near)@(chest-pelvis))[:,None]
            thighs = [v[upper][::2] for v in (bulk[0],np.column_stack((bulk[1],bulk[2],bulk[2]))+6,norm(above))]
            rear = pelvis+[[0,9,-9]],np.array([[172*hips,125*build,118]]),hip_rot,norm((chest-pelvis)[None])
            for solid in (rear,(*thighs[:2],np.eye(3),thighs[2]),rear):
                points[:low] = outside(points[:low],*solid,folds)
        s.patch(points, cloth, FABRIC, loop=True, uv=(x,k))
        # Piping and cuffs keep the silhouette readable at a distance.
        seam = points[:,32].copy()
        seam[:,1] -= 2
        s.tube(seam, np.full(len(seam), 2.5), cloth*1.7, LEATHER)
        for level in (2, len(z)-4):
            edge = points[level]
            s.tube(edge, np.full(len(edge), 3), cloth*.6, LEATHER, 8, (0,0,1))

        joints = {"pelvis":pelvis, "chest":chest}
        frames = {}
        if load:
            joints["pack"] = movement.pack(s,chest,chest_rot,cloth,points,z,load)
        clearance = 0
        rings = points[z<0]
        if coat:
            hanging,clearance = movement.skirt(s,points[0],bulk,cloth,coat,seated,time,air,lag)
            joints["coat_hem"] = hanging[-1,0]
            rings = np.concatenate((hanging[:0:-1],rings))
        body = movement.Girth(rings)
        for side in (-1, 1):
            label = "left" if side>0 else "right"
            offset,ankle,foot_rotation,marks = legs[label]
            hip = pelvis + offset
            knee = knees[label]
            joints.update({label+"_"+k:v for k,v in marks.items()})
            limb(s,hip,knee,ankle,trousers,pants,FABRIC,seat=pose.move.seat if seated else None)
            s.place(shoe(get("shoes","#382827")), ankle-foot_rotation @ [0,0,80], foot_rotation)
            arm = chest + trunk @ sockets[label]
            # Contralateral arm swing with a little phase lag at the wrist.
            swing_arm = side*(42 if run else 20)*cos(theta-.45)*get("stride",1) if moving else 1.5*breath
            if pose:
                swing_arm = side*19*swing-15*seated-13*sin(pi*seated)
            arm_angle = np.radians((14 if run else 7)+swing_arm)
            spread = side*(43*build+13*muscle+max(0,hips-shoulder)*120+1.4*np.linalg.norm(displacement))
            length = sqrt(316**2-spread**2)
            target = get(label+"_wrist")
            rest = max(seated**2,stoop) if target is None else 0.
            faces = rotate(z=twist*(1-rest))
            elbow = arm + faces @ [spread,length*sin(arm_angle),-length*cos(arm_angle)]
            flex = 88 if run else (22 if moving else 14)
            if pose:
                flex = 14+8*pose.activity-side*7*swing+48*seated
            elif moving:
                flex -= side*(11 if run else 7)*cos(theta-.88)
            fore = arm_angle-np.radians(flex)
            wrist = elbow + 255*faces @ norm(np.array([-side*(.20 if run else .025),sin(fore),-cos(fore)]))
            hand_rot = faces @ rotate(np.degrees(fore)*.82, side*4, -12*side)
            grip = get(label+"_grip",.64 if run else .21-.17*rest)
            if target is None and not rest:
                across = side*faces[:2,0]
                fist = wrist+hand_rot@[0,0,-55]
                out = body.beside(fist,27+33*grip,across)
                if out:
                    wrist = wrist+out*np.append(across,0)
                    elbow = hinge(arm,wrist,elbow-arm,316,255)
            if rest:
                # Put the palm on the upper leg. Wrist tracks still take priority.
                thigh = norm(knee-hip)
                top = np.eye(3)
                if stoop:                      # The thigh slopes under the palm of somebody who bends down.
                    flat = norm(np.array([0,0,1])-thigh*thigh[2])
                    top = turning(stoop*Rotation.from_matrix(np.column_stack((np.cross(flat,thigh),-thigh,flat))).as_rotvec(degrees=True))
                support = hip+.70*(knee-hip)+[side*10,0,0]+top[:,2]*(94*build**.6+6*muscle)
                away = support-arm
                length = np.linalg.norm(away)
                support = arm+away*(soft_min(length,565,30)/length)
                wrist += rest*(support-wrist)
                pole = (1-rest)*(elbow-arm)+rest*(trunk@[side*130,90,-245])
                elbow = hinge(arm,wrist,pole,316,255)
                hand_rot = rotate(np.degrees(fore)*.82*(1-rest)-82*rest,
                                  side*4*(1-rest),-12*side*(1-rest)) @ rotate(z=-side*82*rest)
                hand_rot = top @ hand_rot
            if target is not None:
                offset = np.asarray(target, float)*1000
                distance = np.linalg.norm(offset)
                if distance < .01:
                    offset = np.array([0.,0.,-1.])
                wrist = arm + norm(offset)*np.clip(distance,75,569)
                pole = faces @ [side*.68,.4,-1.]
                elbow = hinge(arm, wrist, pole, 316, 255)
                # Carry the hand from an arm held out ahead by the shortest turn. The palm
                # stays steady to every side and only turns over straight behind the shoulder.
                axis = norm(elbow-wrist)
                ahead = faces @ [0.,.8,.6]
                tangent = norm(faces[:,0]-(ahead+axis)*(faces[:,0]@axis)/max(1e-3,1+ahead@axis))
                tangent = norm(tangent-axis*(tangent@axis))
                hand_rot = np.column_stack((tangent,np.cross(axis,tangent),axis))
            if label+"_palm" in opts:
                hand_rot = hand_rot @ rotate(*get(label+"_palm"))
            digits = tuple(get(label+"_fingers",(grip,)*5))
            hold = holds.get(label) if holds else None
            if hold:
                wrist,pole,hand_rot,digits = reach_handle(hold,arms[label],trunk,arm,wrist,elbow,hand_rot,digits)
                elbow = hinge(arm,wrist,pole,316,255)
                joints[label+"_grip_center"] = wrist+hand_rot@grip_center(side)
            sleeve = [(-.19,1,1),(-.16,37,41),(-.10,57,62),(-.03,68,74),(.19,70,74),(.46,65,65),
                      (.8,56,58),(.96,55,55),(1.04,55,56),(1.24,56,57),(1.56,49,49),
                      (1.84,40,40),(1.87,42,42),(1.98,41,41),(2,32,32)]
            if tailored:
                sleeve[:7] = [(-.19,1,1),(-.165,20,28),(-.11,37,49),(-.03,50,61),(.19,58,65),(.46,57,60),(.8,53,55)]
            k,w,h = np.array(sleeve).T
            size = build**.5*(1+muscle*(.31*np.exp(-((k-.38)/.44)**2)+.19*np.exp(-((k-1.28)/.28)**2)))
            limb(s,arm,elbow,wrist,np.column_stack((k,w*size,h*size)),cloth,FABRIC,
                 guide=(1,0,0) if target is None and not hold else np.cross(elbow-arm,wrist-elbow))
            palm,tips = hand(side,skin,digits,hold.curl if hold else 0.,hold.reach if hold else 0.)
            s.place(palm, wrist, hand_rot)
            frames[label+"_hand"] = hand_rot
            joints.update({label+"_"+k:wrist+hand_rot@v for k,v in tips.items()})
            for key, value in zip(("hip","knee","ankle","shoulder","elbow","wrist"),
                                  (hip,knee,ankle,arm,elbow,wrist)):
                joints[label+"_"+key] = value

        neck = chest + chest_rot @ [0, 0, 19]
        head = chest + trunk @ rotate(z=twist) @ [-6*weight, -26-lean*3, 220-lean-bob*(11 if run else 6)-5*tailored]
        if not tailored:
            # Rise out of the collar, then bend to the head.
            faces = bow @ rotate(z=twist)
            path = profile([neck, neck+chest_rot@[0,0,70], head+faces@[0,8,-69], head+faces@[0,4,-20]],4).T
            s.tube(path, profile([(57,56),(51,52),(47,49),(48,50)],4).T, pigment(skin), SKIN, 32)
        face, skull = portrait(self.seed, get("jaw",0), style, skin, hair, eyes, get("cut","swept"))
        look = get("look", 0) + .9*sin(time*1.72)+turn*.15
        nod = get("nod",0) + .85*breath + bob*.52
        if pose:
            look += pose.lead
            nod -= 10*sin(pi*seated)
        rot = bow @ rotate(z=twist) @ rotate(-nod, 1.25*weight, look)*(1+style*.2)
        if tailored:
            shaped_neck(s,chest,chest_rot,head,rot,look-turn,skin)
        s.place(skull, head, rot)
        if locks:
            joints["hair_tip"],hits = movement.locks(s,head,rot,chest,pigment(hair),locks,time,
                                                    air,lag,build,joints.get("pack"))
            clearance += hits
        features = Sculpt()
        # Fast close, short hold and slower release. A keyed blink or gaze
        # always replaces the automatic performance.
        blink_t = (time+.45*self.seed+.9)%3.67-1.64
        u = min(1.,max(0.,1+blink_t/.065),max(0.,1-(blink_t-.022)/.119))
        blink = get("blink",u*u*(3-2*u))
        beat = time*1.37+self.seed*.41
        hold = int(np.floor(beat))
        u = min(1.,(beat-hold)/.085)
        slide = u*u*(3-2*u)
        def fixation(i):
            return np.array([.064*sin(2.32*i),.028*sin(3.97*i+.4)])
        gaze = get("gaze",fixation(hold)*(1-slide)+fixation(hold+1)*slide)
        mouth = face.expression(features,blink,gaze,get("smile",.16),get("brow",0),
                                get("smirk",0),get("mouth"),get("speech"),time,
                                (get("brow_right",0),get("brow_left",0)))
        s.place(features, head, rot)
        p, n, surface, corners = s.shared()
        joints.update(head=head, eyes=head+rot @ [0,-78,0])
        frames.update(head=rot, chest=chest_rot, pelvis=hip_rot)
        balance = {}
        if active:
            balance = movement.balance(joints,mass,load,displacement,contacts,scale,height)
            if coat or locks:
                balance.update(lag_degrees=round(float(np.degrees(lag)),3),clearance_corrections=clearance)
        if pose:
            p,n = p@facing.T,n@facing.T
            joints = {key:facing@point for key,point in joints.items()}
            frames = {key:facing@frame for key,frame in frames.items()}
        p += origin
        mesh = Figure(p*height,n,surface,corners)
        mesh.joints = {name:(point+origin)*height for name, point in joints.items()}
        mesh.frames = frames
        mesh.contacts = contacts
        mesh.balance = balance
        mesh.holds = holds or {}
        mesh.gait = {"motion":motion}
        mesh.mouth = mouth
        if pose:
            mesh.gait = dict(route.summary,motion=pose.move.kind,segment=pose.index,
                             heading_now=round(pose.heading,4),seated=round(seated,4))
        elif moving:
            # Relative to the rig, before extra scene transforms and tracks.
            first = get("phase",0)
            mesh.gait.update(cycle_seconds=period, travel_m=distance*height,
                             first_left_s=(-first%1)*period, first_right_s=((.5-first)%1)*period)
        return mesh
