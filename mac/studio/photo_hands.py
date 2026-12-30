"""Articulated hands on photo figures. All axes come from the hands in the saved rest mesh."""
import numpy as np
from scipy.spatial.transform import Rotation

from .steps import between, spin

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
RELAXED = (.21, .115, .16, .205, .245)


def unit(axis):
    return axis/max(np.linalg.norm(axis), 1e-9)


def fingers(limbs, palms):
    """Only enable the new motion on fully rigged photo hands."""
    result = {}
    # The ulna helper opts a hand into this rig. Keep standard and auto-rigged figures unchanged.
    helpers = {l.on for l in limbs if l.kind == "ulna"}
    for arm in palms:
        if arm not in helpers: continue
        children = {l.name.rsplit("_", 1)[-1]: l.name for l in limbs
                    if l.on == arm and l.kind == "finger" and len(l.joints) == 4
                    and np.linalg.norm(np.diff(l.joints, axis=0), axis=1).min() > 1e-6}
        if all(key in children for key in DIGITS):
            result[arm] = [children[key] for key in DIGITS]
    return result


def prepare(skeleton, data, rows, arm_rest=None):
    """Read artist-supplied rotations and flexion shapes on existing finger chains.

    Each curl key gives the local turns of three consecutive bones, in degrees.
    The signed rotation along a chosen axis drives the shape keys, including
    when a pose comes from IK or blended joint turns instead of a grip command.
    An optional rest rotation per rigged arm gives a garment room at the
    fingers. It applies in the shoulder parent frame, outside the hand keys.
    """
    controls, shapes = {}, []
    for names in skeleton.stance.get("photo_hands", {}).values():
        for name in names:
            if name not in data:
                continue
            channel = data[name]
            keys = np.asarray(channel["keys"], float)
            if keys.ndim != 3 or keys.shape[1:] != (3, 3) or len(keys) < 2:
                raise ValueError(f"Expected at least two sets of three joint rotations for {name}")
            fan = np.asarray(channel.get("spread", [0., 0., 0.]), float)
            if fan.shape != (3,) or not np.isfinite(fan).all() or not np.isfinite(keys).all():
                raise ValueError(f"Expected finite rotation vectors for {name}")
            controls[name] = (keys, fan)
            if not channel.get("shapes"):
                continue
            index = skeleton.start[skeleton.named[name]]
            joint = int(channel["driver"])
            if joint not in (1, 2):
                raise ValueError(f"Expected a middle or end joint for the flexion driver of {name}")
            axis = unit(keys[-1, joint])
            stops = np.array([0., *(v for v, _ in channel["shapes"])])
            if not axis.any() or not np.isfinite(stops).all() or not np.all(np.diff(stops) > 0):
                raise ValueError(f"Expected a nonzero axis and increasing flexion angles for {name}")
            if any(k not in rows for _, k in channel["shapes"]):
                raise ValueError(f"Missing a skin shape for {name}")
            shapes.append((index+joint, axis, stops, [rows[k] for _, k in channel["shapes"]]))
    # Keep the imported photo pose and explicit IK targets independent of
    # the small offset used when these arms hang at the figure's sides.
    if arm_rest:
        turns = skeleton.stance.get("turns", {})
        for arm, digits in skeleton.stance.get("photo_hands", {}).items():
            if arm not in turns or arm not in arm_rest or not all(d in controls for d in digits):
                continue
            offset = np.asarray(arm_rest[arm], float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f"Expected a finite rest rotation vector in degrees for {arm}")
            turns[arm] = spin(offset) @ turns[arm]
    if controls:
        skeleton.stance["finger_keys"] = controls
    return shapes


def keyed(control, digit, bend, opening):
    """Smoothly interpolate the authored rotation vectors through each key."""
    keys, fan = control
    t = bend*(len(keys)-1)
    i = min(int(t), len(keys)-2)
    a, b = keys[i:i+2]
    left = (b-keys[i-1])*.5 if i else b-a
    right = (keys[i+2]-a)*.5 if i+2 < len(keys) else b-a
    u = t-i
    turns = (a*(1+2*u)+left*u)*(1-u)**2 + (b*(3-2*u)+right*(u-1))*u**2
    return {digit: spin(fan*opening) @ spin(turns[0]),
            digit+".1": spin(turns[1]), digit+".2": spin(turns[2])}


def flexion(shapes, rotations):
    """Adjacent sparse skin corrections for the actual bend, relative to the parent."""
    for j, axis, stops, rows in shapes:
        turn = rotations[j-1].T @ rotations[j]
        angle = Rotation.from_matrix(turn).as_rotvec(degrees=True) @ axis
        if angle <= 0:
            continue
        i = min(np.searchsorted(stops, angle)-1, len(rows)-1)
        u = min(1., (angle-stops[i])/(stops[i+1]-stops[i]))
        if i and u < 1.:
            yield (*rows[i-1], 1.-u)
        yield (*rows[i], u)


def turn(mover, digit, amount, spread=0.):
    """Bend about each crease. Oppose the thumb across the palm before folding its tip."""
    limb = mover.limb(digit)
    names = mover.stance["photo_hands"][limb.on]
    i = names.index(digit)
    bend = np.clip(amount, -1., 1.)
    opening = np.clip(spread, -1., 1.) * (1-max(0., bend))
    control = mover.stance.get("finger_keys", {}).get(digit)
    if control is not None and bend >= 0:
        return keyed(control, digit, bend, opening)
    palm = mover.palms[limb.on]
    across = unit(mover.limb(names[-1]).joints[0]-mover.limb(names[1]).joints[0])
    axis = unit(np.cross(palm, across))
    middle = mover.limb(names[2]).joints
    if axis @ (middle[-1]-middle[0]) < 0: axis = -axis
    fan = unit(np.cross(axis, across))
    if i == 0:
        # Carry the metacarpal around the index finger. Its last joint folds
        # across the fist only after the pad has cleared the fingers.
        along = unit(mover.limb(limb.on).joints[3]-mover.limb(limb.on).joints[2])
        out = unit(np.cross(-palm, along))
        if out @ across > 0: out = -out
        directions = ((.335, .676, .658), (-.11, .793, .592), (-.954, .195, .228))
        parent = np.eye(3)
        turns = {}
        for k, (ray, (x, y, z)) in enumerate(zip(np.diff(limb.joints, axis=0), directions)):
            target = unit(out*x+palm*y+along*z)
            local = between(ray, parent.T @ target)
            parent = parent @ spin(local)
            u = bend if bend <= 0 else bend**(1+.19*k)
            q = spin(local*u*(.38 if bend < 0 else 1))
            turns[digit+(f".{k}" if k else "")] = q if k else spin(fan*(-18*opening)) @ q
        return turns
    # A common hinge direction keeps neighbours parallel through a deep grip.
    root = unit(np.cross(axis, palm))
    curl = bend if bend >= 0 else .24*bend
    yaw = (0, -10, -2, 5, 14)[i]*opening
    turns = {}
    for j, ray in enumerate(np.diff(limb.joints, axis=0)):
        hinge = unit(.8*root+.2*unit(np.cross(ray, palm)))
        # The middle joints tuck in first. A small delay at the knuckles
        # keeps a low grip from bending as deeply as the final fist.
        angle = ((76, 94, 56) if bend >= 0 else (68, 22, 12))[j]
        rotation = spin(hinge*angle*(curl**(1.23, 1.07, 1.28)[j] if curl > 0 else curl))
        turns[digit+(f".{j}" if j else "")] = spin(fan*yaw) @ rotation if not j else rotation
    return turns


def forearm(skeleton, index, R, T):
    """Remove axial roll near the elbow. The bindings blend it back in towards the wrist."""
    parent = skeleton.up[index]
    upper = skeleton.start[parent]
    elbow, wrist = skeleton.limbs[parent].joints[1:3]
    axis = unit(wrist-elbow)
    q = Rotation.from_matrix(R[upper].T @ R[upper+1]).as_quat()
    if q[3] < 0: q = -q
    roll = 2*np.arctan2(q[:3] @ axis, q[3])
    b = skeleton.start[index]
    R[b] = R[upper+1] @ Rotation.from_rotvec(-axis*roll).as_matrix()
    T[b] = T[upper+1]+(R[upper+1]-R[b]) @ elbow
