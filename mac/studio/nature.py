"""GPU-evaluated volumes, water and weather driven by the shared world state."""
from copy import copy
from functools import lru_cache
import math
import weakref
import numpy as np

from ashen_core import Mesh
from .flatten import mirror


def _color(value):
    if isinstance(value,str): return value
    from .glb import eight, srgb
    return "#"+eight(srgb(value)).tobytes().hex()


def _surface(color, **kw):
    from .scene import Surface
    return Surface(_color(color), **kw)


def _glow(*a, **kw):
    from .scene import glow
    return glow(*a, **kw)


def _resolve_world(*a, **kw):
    from .scene import world
    return world(*a, **kw)

# Open rows of one continuous GPU raymarched volume law (fire, smoke, steam, dust, fog, falls).
VOLUME_BASE = dict(radius=.38, height=3.0, sigma=1.2, heat=0., spread=.28, color=(.34, .38, .44),
                   flow=(0., 0., 1.6), scatter=.24, wisp=0., hug=0., soot=.36, lip=1., drop=0.,
                   slab=False, power=0., fire_color="#ff8e32")
VOLUMES = {
    "campfire": dict(radius=.26, height=2.20, sigma=.44, heat=1.22, spread=.13, color=(.54, .58, .64), flow=(0., 0., 1.90), scatter=.22, soot=.34, power=.52, fire_color="#ff9e44"),
    "fire":     dict(radius=.48, height=3.50, sigma=.95, heat=1.28, spread=.26, color=(.26, .28, .32), flow=(0., 0., 2.20), scatter=.24, soot=.36, power=5.5, fire_color="#ffa248"),
    "inferno":  dict(radius=1.65, height=13.0, sigma=5.20, heat=1.46, spread=.42, color=(.032, .030, .034), flow=(0., 0., 3.20), scatter=.24, soot=.98, power=95., fire_color="#ff7820"),
    "burning":  dict(radius=1.65, height=13.0, sigma=5.20, heat=1.46, spread=.42, color=(.032, .030, .034), flow=(0., 0., 3.20), scatter=.24, soot=.98, power=95., fire_color="#ff7820"),
    "chimney":  dict(radius=.16, height=6.80, sigma=2.65, heat=0.0, spread=.28, color=(.44, .47, .52), flow=(0., 0., 1.45), scatter=.24),
    "smoke":    dict(radius=.62, height=8.80, sigma=3.90, heat=0.0, spread=.38, color=(.13, .14, .16), flow=(0., 0., 1.75), scatter=.24),
    "steam":    dict(radius=.028, height=.38, sigma=1.35, heat=0.0, spread=.065, color=(.92, .95, 1.0), flow=(0., 0., .38), scatter=.55, wisp=1.0),
    "dust":     dict(radius=.48, height=8.20, sigma=2.45, heat=0.0, spread=.38, color=(.58, .47, .35), flow=(0., 3.4, .34), scatter=.48, hug=1.0),
    "fog":      dict(radius=500., height=2.10, sigma=.020, heat=0.0, spread=500., color=(.82, .86, .92), flow=(0., 0., .12), scatter=.52, slab=True),
    "falls":    dict(radius=.26, height=8.0, sigma=2.60, heat=0.0, spread=.15, color=(.88, .94, .99), flow=(0., -1.15, -6.5), scatter=.64, lip=6.5, drop=.85),
}

# Open rows of one continuous GPU liquid and wave law.
CHANNEL_REACH = 600.
BED_STEP = 2.75
GRAIN_CORNERS = np.indices((2,2,2),dtype="f4").reshape(3,8).T
WATER_BASE = dict(waves=None, chop=.65, gravity=9.81, shore=None, slope=.058, width=None,
                  flow=None, color="#062638", roughness=.035, metallic=0., foam=1., clarity=1.)
WATERS = {
    "calm":  dict(waves=.06, chop=.22, gravity=9.81, color="#072536"),
    "lake":  dict(waves=.09, chop=.28, gravity=9.81, color="#082938"),
    "sea":   dict(waves=.82, chop=.74, gravity=9.81, color="#062638"),
    "storm": dict(waves=2.25, chop=1.25, gravity=9.81, color="#061d2b"),
    "shore": dict(waves=.76, chop=.86, gravity=9.81, flow=(0., -1.), color="#08313e", shore=0., slope=.058),
    "river": dict(waves=.12, chop=.52, gravity=9.81, flow=(2.4, 0.), color="#0a2e34", width=22.),
}

# Open rows of one continuous 3D precipitation and particle law (reads rain/snow/wet/wind from s.world).
WEATHER_BASE = dict(fall=None, size=.0042, streak=.06, flutter=.12, velocity=(0., 0., -1.45),
                    color="#eef5ff", glow=0., puddles=0., lightning=0.)
WEATHERS = {
    "snow":     dict(fall=1.0, size=.0045, streak=.06, flutter=.13, velocity=(0., 0., -1.42), color="#eef5ff", glow=0., puddles=0., lightning=0.),
    "blizzard": dict(fall=1.85, size=.0048, streak=.15, flutter=.16, velocity=(0., 0., -2.10), color="#eef5ff", glow=0., puddles=0., lightning=0.),
    "rain":     dict(fall=1.0, size=.0011, streak=1.0, flutter=0., velocity=(0., 0., -9.80), color="#bed2eb", glow=0., puddles=.88, lightning=0.),
    "downpour": dict(fall=1.75, size=.0013, streak=1.1, flutter=0., velocity=(0., 0., -11.4), color="#bed2eb", glow=0., puddles=1.15, lightning=0.),
    "storm":    dict(fall=1.55, size=.0012, streak=1.05, flutter=0., velocity=(0., 0., -10.8), color="#bed2eb", glow=0., puddles=1.05, lightning=1.),
}

WAVE_DIRS = ((-.38, .925), (.26, .966), (-.16, .987), (.48, .877), (-.62, .785), (.11, .994))
WAVE_LEN = (34.0, 21.0, 13.5, 8.2, 4.9, 2.8)
WAVE_WT = (.34, .25, .17, .11, .08, .05)
EMPTY_CORNERS = np.empty(0, np.uint32)
EMPTY_CORNERS.flags.writeable = False

# JSON schema blocks imported by schema.py (one mechanism per class).
_NUM = {"type": "number"}
_POS = {"type": "number", "minimum": 0}
_COL = {"anyOf": [{"type": "string", "pattern": "^#(?:[a-fA-F0-9]{3}){1,2}$"}, {"type": "array", "items": _POS, "minItems": 3, "maxItems": 3}],
        "description": "Give a colour like #acf, #aaccee or three nonnegative linear RGB numbers"}
_XYZ = {"type": "array", "items": _NUM, "minItems": 3, "maxItems": 3}
_XY = {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 2}
VOLUME_SPEC = {"type": "object", "properties": {
    "on":{"type":"string"}, "like": {"type": "string"}, "kind": {"type": "string"}, "pos": _XYZ, "position": _XYZ,
    "size": {"anyOf": [_POS, _XYZ]}, "radius": dict(_POS,units="m"), "height": dict(_POS,units="m"), "density": _POS,
    "sigma": _POS, "heat": _POS, "spread": _POS, "color": _COL, "flow": dict(_XYZ,units="m/s"),
    "scatter": {"type": "number", "minimum": 0, "maximum": .95}, "wisp": _POS, "hug": _POS,
    "soot": _POS, "lip": _POS, "drop": _POS, "slab": {"type": "boolean"},
    "power": _POS, "fire_color": _COL, "seed": {"type": "integer", "minimum": 0},
}, "additionalProperties": False, "description": "GPU volume (campfire, fire, inferno, smoke, chimney, steam, dust, fog, falls or custom fields)."}
WATER_SPEC = {"anyOf": [{"type": "string"}, {"type": "object", "properties": {
    "like": {"type": "string"}, "kind": {"type": "string"}, "z": dict(_NUM,default=0,units="m"),
    "waves": dict(_POS,units="m or multiplier",description="Height from wind. Multiplies a named preset except sea. Minimum drawn .005 m."), "chop": _POS,
    "gravity": _POS, "shore": _NUM, "slope": _POS, "width": dict(_POS,units="m"), "flow": dict(_XY,units="m/s"),
    "wakes": {"type":"array","units":"m, m/s","description":"Boat wakes [x,y,vx,vy]. Eight wakes and ripples combined. Speed must exceed .05 m/s.", "items": {"type": "array", "items": _NUM, "minItems": 4, "maxItems": 4}},
    "ripples": {"type":"array","units":"m, s","description":"[x,y] with optional start second and amplitude. Eight wakes and ripples combined.", "items": {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 4}},
    "color": _COL, "roughness": {"type": "number", "minimum": 0, "maximum": 1},
    "metallic": {"type": "number", "minimum": 0, "maximum": 1}, "foam": _POS, "clarity": _POS,
}, "additionalProperties": False}], "description": "GPU water (calm, lake, sea, storm, shore, river or custom liquid/wave fields)."}
WEATHER_SPEC = {"anyOf": [{"type": "string"}, {"type": "object", "properties": {
    "like": {"type": "string"}, "kind": {"type": "string"}, "amount": _POS, "fall": _POS, "size": _POS,
    "streak": _POS, "flutter": _POS, "velocity": dict(_XYZ,units="m/s"), "color": _COL, "glow": _POS,
    "puddles": _POS, "lightning": {"anyOf": [{"type": "boolean"}, _POS]}, "seed": {"type": "integer", "minimum": 0},
}, "additionalProperties": False}], "description": "GPU weather particles, puddles and lightning (reads wind, rain, snow, wet and temperature from world)."}


def _state(scene):
    st = getattr(scene, "_nature", None)
    if st is None:
        st = scene._nature = {"water": None, "wakes": [], "vols": [], "weather": None, "bathy": None}
    return st


@lru_cache(maxsize=64)
def proxy_box(low, high):
    c = [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    pts, nrm = np.array([*c, c[0]], "f4"), np.tile(np.float32([0, 0, 1]), (9, 1))
    pts.flags.writeable = nrm.flags.writeable = False
    mesh = Mesh(pts, nrm)
    mesh.corners = EMPTY_CORNERS
    return mesh


@lru_cache(maxsize=4)
def water_sheet(reach=3200.):
    """Adaptive multi-scale grid: ~0.14 m near-shore core expanding smoothly to 3.2 km horizon with no seam."""
    near = np.linspace(-3.5, 3.5, 49)
    mid = 3.5 + 14.5 * (np.linspace(0., 1., 15)[1:] ** 1.35)
    outer = 18. + (reach - 18.) * (np.linspace(0., 1., 15)[1:] ** 2.95)
    ax = np.concatenate((-outer[::-1], -mid[::-1], near, mid, outer)).astype("f4")
    x, y = np.meshgrid(ax, ax, indexing="xy")
    pts = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size, "f4")))
    nrm = np.tile(np.float32([0., 0., 1.]), (len(pts), 1))
    n = len(ax)
    r = np.arange(n - 1, dtype=np.uint32)
    i0 = (r[:, None] * n + r[None, :]).ravel()
    idx = np.column_stack((i0, i0 + 1, i0 + n + 1, i0, i0 + n + 1, i0 + n)).ravel()
    if len(pts) % 3:
        pad = 3 - (len(pts) % 3)
        pts = np.vstack((pts, np.repeat(pts[-1:], pad, axis=0)))
        nrm = np.vstack((nrm, np.repeat(nrm[-1:], pad, axis=0)))
    pts.flags.writeable = nrm.flags.writeable = idx.flags.writeable = False
    m = Mesh(pts, nrm)
    m.corners, m.wave_surface = idx, True
    return m


def _wind(scene):
    w = getattr(scene, "world", None)
    if w and "wind" in w:
        return tuple(float(x) for x in w["wind"])
    return tuple(float(x) for x in getattr(scene, "wind", (0., 0.)))


def _ensure_world(scene, **updates):
    """Keep one world state on scene.world so CoreView.{climate, calendar, world} stays the single truth."""
    cur = getattr(scene, "world", None)
    if cur is None:
        cur = _resolve_world(None, {"wind": _wind(scene)})
        scene.world = cur
    for k, v in updates.items():
        if v is not None:
            cur[k] = v
    if "wind" in updates and updates["wind"] is not None:
        scene.wind = tuple(float(x) for x in updates["wind"])
    return cur


def footprint(scene):
    """A level for open water, or a level and half-width for a channel along X."""
    water = (getattr(scene, "_nature", None) or {}).get("water")
    if water and water["chan"]:
        return water["z"], water["chan"]
    return scene.reflection_z


def water_level(water, points):
    if isinstance(water, tuple):
        z, half = water
        return np.where(np.abs(points[..., 1]) <= half, z, -np.inf)
    return water


def _smooth(a, b, x):
    u = min(1., max(0., (x-a)/(b-a)))
    return u*u*(3.-2.*u)


def _bed(x, y, water, bathy, distance):
    """The same five taps and open edge as natDepth."""
    fade = _smooth(30., 39., distance) if bathy else 1.
    sea, slope = 25., np.zeros(2)
    if fade and water["shore"] is not None:
        shore = y-water["shore"]-coast(x)
        grade = water["slope"]*(.82 if shore<0 else 1.)
        sea = shore*grade
        slope = grade*np.array([-.081*math.cos(.045*x)-.099*math.cos(.11*x+1.3), 1.])
    if fade==1.: return sea, slope
    (ox,oy,_,_), grid = bathy
    def at(u,v):
        i,j = math.floor(u), math.floor(v)
        k = 32*j+i
        a,b = u-i,v-j
        return (1-b)*((1-a)*grid[k]+a*grid[k+1])+b*((1-a)*grid[k+32]+a*grid[k+33])
    u,v = (x-ox)/BED_STEP,(y-oy)/BED_STEP
    grad = np.array([at(u+.5,v)-at(u-.5,v), at(u,v+.5)-at(u,v-.5)])/BED_STEP
    return (1-fade)*at(u,v)+fade*sea, (1-fade)*grad+fade*slope


def _grain(x, y, z):
    """coreGrain at a floating hull."""
    p = np.array([x,y,z],"f4")
    cell = np.floor(p)
    f = p-cell
    f = f*f*(3-2*f)
    corners = GRAIN_CORNERS
    h = (cell+corners)*np.float32([.1031,.11369,.13787])%1
    h += (h*(h[:,[1,2,0]]+19.19)).sum(1,keepdims=True)
    return float(np.where(corners,f,1-f).prod(1) @ (((h[:,0]+h[:,1])*h[:,2])%1))


def water_surface(x, y, t, water, bathy=None, eye=None):
    """The swells, shore break and river current of natWaterDisplaceEx, before local wakes."""
    hs, z0, grav = water["waves"], water["z"], max(.2, water["gravity"])
    fx, fy = water["flow"]
    fl = math.hypot(fx, fy)
    ax, ay = (fx / fl, fy / fl) if fl > 1e-4 else (0., -1.)
    rx, ry = -ay, ax
    lscale = max(.45, math.sqrt(max(.25, hs)))
    foot = max(.08, math.dist(eye,(x,y,z0))/675.) if eye is not None else .08
    z, dzx, dzy, lag, shoal = 0., 0., 0., 0., 1.
    shallow = False
    if water["chan"]:
        shoal -= .45*_smooth(.65,1.,abs(y)/water["chan"])
        u,v = .95*x-.8*t*fx,.95*y-.8*t*fy
        def grain(a,b): return _grain(u+a,v+b,.35*t)
        z = (grain(0,0)-.5)*hs*.75/(1+2.5*foot**2)
        scale = 1.8*hs/(1+3*foot**2)
        dzx = scale*(grain(.2,0)-grain(-.2,0))
        dzy = scale*(grain(0,.2)-grain(0,-.2))
    elif bathy or water["shore"] is not None:
        depth, grad = _bed(x,y,water,bathy,math.dist(eye[:2],(x,y)) if eye is not None else 0.)
        shallow = depth<max(4.8*hs,2.4)
        if shallow:
            shoal = min(2.35,max(1.,(2.2*hs/max(depth,.14))**.38))*_smooth(0.,.24,depth)
            lag = .95*math.log1p(max(0.,2.4*hs-max(0.,depth)))*_smooth(-.05,.35,depth)
            g = math.hypot(*grad)
            sx,sy = -grad/g if g>1e-4 else (ax,ay)
            along = y*sx-x*sy
            if -.22<depth<.45 and hs>.16:
                ph = t*2.4+_grain(x*1.1,y*1.1,1.)*1.8+.35*math.sin(t*3.9+along*.25)
                z += (.018+.055*(.5+.5*math.sin(ph)))*_smooth(.16,.46,hs)*(1-_smooth(-.03,.30,depth))*_smooth(-.22,.06,depth)
            if hs>.20 and g>.02:
                peel = .55+.28*math.sin(along*.18+.42*t)+.17*math.cos(along*.31-.29*t+1.2)
                k = math.tau/max(7.5,11.5*hs)
                ph = k*min(36.,max(0.,depth)/max(g,.07))+math.sqrt(grav*k)*.86*t+.45*math.sin(along*.11+.7)+.25*math.cos(along*.23)
                c,s = math.cos(ph),math.sin(ph)
                zone = _smooth(.10,.48,depth)*math.exp(-((depth-1.15*hs)/max(.85*hs,.48))**2)
                rise = zone*hs*(.92+.45*peel)
                z += rise*(.85*c+.48*max(0.,c)**2.15)-zone*hs*.28*max(0.,-c)
                tilt = rise*k*(.95*s+1.55*max(0.,c)**1.35*_smooth(-.25,.75,s))
                dzx,dzy = sx*tilt,sy*tilt
    for i, ((dx0, dy0), wl0, wt) in enumerate(zip(WAVE_DIRS, WAVE_LEN, WAVE_WT)):
        kx_d, ky_d = dx0 * rx + dy0 * ax, dx0 * ry + dy0 * ay
        k = math.tau / (wl0 * lscale)
        amp = .52 * hs * wt * shoal / (1+1.9*(k*foot)**2)
        ph = k * (kx_d * x + ky_d * y) - math.sqrt(grav * k) * t + i * 1.71 - lag
        z += amp * math.cos(ph)
        s = -amp * k * math.sin(ph)
        dzx += s * kx_d
        dzy += s * ky_d
    if shallow and depth<.28: z *= _smooth(-.02,.28,depth)
    elif shallow and depth<.55: z = max(z,-.24*max(depth,0.))
    n = np.array([-dzx, -dzy, max(1., math.hypot(dzx,dzy)/2.6)], float)
    return z0+z, n / np.linalg.norm(n)


def add_falls(scene, t, falls, turns, places):
    """Give each ledge its sheet of water, both to see and to hear."""
    for fall in falls:
        x, y, _ = fall["flow"]
        across = np.array([-y, x, 0.])/np.hypot(x, y)
        for turn, at in zip(turns, places):
            width, height = np.linalg.norm(turn @ across), np.linalg.norm(turn[:, 2])
            # The time to fall grows as the square root of the drop.
            flow = turn @ fall["flow"]/np.sqrt(height)
            add_volume(scene, t, "falls", size=(width, width, height), **dict(fall, pos=turn @ fall["pos"]+at, flow=flow))


def add_volume(scene, t, kind=None, pos=(0, 0, 0), size=1., *, like=None, radius=None, height=None,
               density=1., sigma=None, heat=None, spread=None, color=None, flow=None, scatter=None,
               wisp=None, hug=None, soot=None, lip=None, drop=None, slab=None, power=None, fire_color=None, seed=0, frame=None):
    from .schema import Problem
    if isinstance(kind, (tuple, list, np.ndarray)):
        pos, kind = kind, (pos if isinstance(pos, str) else None)
    elif isinstance(kind, dict):
        d = dict(kind)
        return add_volume(scene, t, d.pop("kind", None), d.pop("pos", d.pop("position", pos)),
                          d.pop("size", size), like=d.pop("like", like), frame=frame, **d)
    base_name = like or kind
    if base_name is not None and base_name not in VOLUMES:
        raise Problem("volume", "Unknown volume " + repr(base_name) + "; try " + ", ".join(VOLUMES) + " or set fields directly")
    st = _state(scene)
    if len(st["vols"]) >= 16:
        raise Problem("volume", "Use up to 16 volumes in one frame")
    row = {**VOLUME_BASE, **(VOLUMES[base_name] if base_name else {})}
    for k, v in (("radius", radius), ("height", height), ("sigma", sigma), ("heat", heat), ("spread", spread),
                 ("color", color), ("flow", flow), ("scatter", scatter), ("wisp", wisp), ("hug", hug),
                 ("soot", soot), ("lip", lip), ("drop", drop), ("slab", slab), ("fire_color", fire_color)):
        if v is not None:
            row[k] = v
    r0, h0, sig0, spr0 = float(row["radius"]), float(row["height"]), float(row["sigma"]), float(row["spread"])
    is_slab = bool(row["slab"])
    pos, sz = np.asarray(pos, float), np.broadcast_to(np.asarray(size, float), (3,))
    if is_slab and not np.ndim(size):
        # A scalar sizes the preset. A vector already gives its dimensions in metres.
        sz = np.array([2*r0*size, 2*spr0*size, h0*size**.65])
    if frame is not None:
        R,T = frame
        pos,sz = R@pos+T,np.linalg.norm(R,axis=0)*sz
        row["flow"] = R@row["flow"]
    if is_slab:
        r_base, v_height, v_spread = max(.2, .5*sz[0]), max(.15, sz[2]), max(.2, .5*sz[1])
        sig_v = sig0 * float(density) / max(.35, (float(sz[2]) / max(h0, 1e-3)) if np.ndim(size) else float(size) ** .35)
    else:
        planar = .5 * (sz[0] + sz[1])
        r_base, v_height = max(.01, r0 * planar), max(.05, h0 * sz[2])
        v_spread = spr0 * (planar / max(sz[2], 1e-4)) ** .5
        sig_v = sig0 * float(density) / max(.25, planar ** .35)
    axis = np.asarray(row["flow"], float)
    if np.linalg.norm(axis) < 1e-5:
        axis = np.array([0., 0., 1.])
    c_in = row["color"]
    albedo = _surface(c_in).linear_rgb() if isinstance(c_in, str) else tuple(float(x) for x in c_in)
    temp = float(row["heat"])
    g_val = min(.95, max(.02, float(row["scatter"])))
    soot_k = min(.98, max(.02, float(row["soot"])))
    hug_q = round(min(1., max(0., float(row["hug"]))) * 31.)
    wisp_q = round(min(1., max(0., float(row["wisp"]))) * 31.)
    lip_q = round(min(1., max(0., (float(row["lip"]) - 1.) / 15.)) * 63.)
    drop_q = round(min(1., max(0., float(row["drop"]))) * 63.)
    packed_shape = -g_val if is_slab else float(hug_q + (wisp_q << 5) + (lip_q << 10) + (drop_q << 16)) + g_val
    packed_seed = float(int(seed) % 1024) + soot_k
    if drop_q and not is_slab and sig_v>0:
        st.setdefault("falls",[]).append((np.asarray(pos)+axis*(.5*v_height/np.linalg.norm(axis)),drop_q/63))
    st["vols"].append(np.array([(*pos, r_base), (*axis, v_height), (sig_v, temp, v_spread, packed_seed), (*albedo, packed_shape)], "f4"))

    pwr0 = float(row["power"]) if row["power"] else (12. if temp > .05 and base_name is None else 0.)
    emit_power = (pwr0 * (r_base / max(r0, 1e-3)) ** 1.15 * (temp / 1.22)) if power is None else float(power)
    lamps = list(getattr(scene, "lamps", ()))
    if temp > .05 and emit_power > 0. and len(lamps) < 64:
        s1, s2, s3 = seed * 1.7 + .3, seed * 2.9 + 1.1, seed * 4.3 + 2.4
        flick = 1. + .11 * math.sin(7.3 * t + s1) + .07 * math.sin(13.7 * t + s2) + .04 * math.sin(22.9 * t + s3)
        sway = r_base * .07 * np.array([math.sin(5.1 * t + s2), math.cos(6.3 * t + s1), .4 * math.sin(9.1 * t + s3)])
        up = axis / max(float(np.linalg.norm(axis)), 1e-6)
        f_col = _color(row["fire_color"])
        lamps.append(_glow(pos + up * (.24 * v_height if soot_k > .7 else .20 * v_height) + sway, f_col, emit_power * flick, min(9.5, max(.16, .65 * r_base)), air=.12))
        if soot_k > .7 and len(lamps) < 64:
            lamps.append(_glow(pos + up * (.48 * v_height) + sway * 1.4, f_col, .38 * emit_power * flick, min(9.5, max(.32, 1.15 * r_base)), air=.38))
        scene.lamps = lamps

    if is_slab:
        low, high = (-min(r_base, 80.), -min(v_spread, 80.), -.2), (min(r_base, 80.), min(v_spread, 80.), v_height)
        return proxy_box(tuple(np.round(low, 3)), tuple(np.round(high, 3)))
    spd = max(float(np.linalg.norm(axis)), 1e-6)
    up, wind = axis / spd, np.asarray(_wind(scene), float)
    hug_v, lip_v, drop_v = float(row["hug"]), max(1., float(row["lip"])), float(row["drop"])
    end = up * v_height + np.array([*(wind * (v_height / max(spd, .4)) * (.35 + .6 * (1. - hug_v)) * (1. + 1.4 * drop_v)), 0.])
    rad = r_base * lip_v + v_spread * (v_height ** .85) + .35 * v_height
    low, high = tuple(np.minimum(0., end) - rad), tuple(np.maximum(0., end) + rad)
    return proxy_box(tuple(np.round(low, 2)), tuple(np.round(high, 2)))


def add_water(scene, t, kind=None, z=0., *, like=None, waves=None, chop=None, gravity=None,
              shore=None, slope=None, width=None, flow=None, wakes=(), ripples=(), color=None,
              roughness=None, metallic=None, foam=None, clarity=None):
    from .schema import Problem
    if isinstance(kind, dict):
        d = dict(kind)
        return add_water(scene, t, d.pop("kind", None), d.pop("z", z), like=d.pop("like", like), **d)
    base_name = like or kind
    if base_name is not None and base_name not in WATERS:
        raise Problem("water", "Unknown water " + repr(base_name) + "; try " + ", ".join(WATERS) + " or set fields directly")
    row = {**WATER_BASE, **(WATERS[base_name] if base_name else {})}
    wx, wy = _wind(scene)
    wspd = math.hypot(wx, wy)
    if row["waves"] is None:
        row["waves"] = max(.06, min(2.4, .06 + .028 * (wspd ** 2)))
    if waves is not None:
        row["waves"] = float(waves) if (base_name in (None, "sea")) else float(waves) * row["waves"]
    if row["flow"] is None:
        row["flow"] = (wx * .35, wy * .35) if wspd > .2 else (1.4, -.9)
    for k, v in (("chop", chop), ("gravity", gravity), ("shore", shore), ("slope", slope), ("width", width),
                 ("flow", flow), ("color", color), ("roughness", roughness), ("metallic", metallic), ("foam", foam), ("clarity", clarity)):
        if v is not None:
            row[k] = v
    chan = max(0., float(row["width"] or 0.) * .5) if row["shore"] is None else 0.
    st = _state(scene)
    wk_list = list(st["wakes"])
    for item in wakes:
        pos, vel = item[:2] if len(item) == 2 and np.ndim(item[0]) else (item[:2], item[2:4])
        ang, spd = math.atan2(float(vel[1]), float(vel[0])), math.hypot(float(vel[0]), float(vel[1]))
        if spd > .05 and len(wk_list) < 8:
            wk_list.append((float(pos[0]), float(pos[1]), ang, -spd))
    for rp in ripples:
        rx, ry = float(rp[0]), float(rp[1])
        t0 = float(rp[2]) if len(rp) > 2 else -1e9
        amp = float(rp[3]) if len(rp) > 3 else 1.
        if len(wk_list) < 8:
            wk_list.append((rx, ry, -abs(t0) if t0 >= 0 else -1e9, max(.05, amp)))
    st["wakes"] = wk_list[:8]
    st["water"] = dict(
        waves=max(.005, float(row["waves"])), chop=max(0., float(row["chop"])), z=float(z),
        gravity=max(.2, float(row["gravity"])), flow=(float(row["flow"][0]), float(row["flow"][1])),
        shore=None if row["shore"] is None else float(row["shore"]), slope=max(.01, float(row["slope"])),
        chan=chan, foam=max(0., float(row["foam"])),
        clarity=max(0., float(row["clarity"])),
    )
    scene.reflection_z = float(z)
    mesh = water_sheet(CHANNEL_REACH if chan else 3200.)
    surf = _surface(row["color"], roughness=max(.005, float(row["roughness"])), metallic=float(row["metallic"]), reflection=1.)
    return mesh, surf


def lightning_state(t, strength=1., seed=0):
    """Pure-time multi-stroke lightning flash envelope and sky strike direction."""
    return _strike(t, strength, seed)[:2]


def _strike(t, strength, seed):
    if strength <= 0.:
        return 0., (0., 1., .32), 0.
    period = 1.9
    idx = math.floor((t + .22 * (seed % 7)) / period)
    lt = (t + .22 * (seed % 7)) - idx * period
    s1 = math.exp(-((lt - .78) / .042) ** 2)
    s2 = .78 * math.exp(-((lt - .90) / .055) ** 2)
    s3 = .42 * math.exp(-((lt - 1.02) / .085) ** 2)
    flash = float(strength) * min(2.2, s1 + s2 + s3)
    az = .55 * math.sin(idx * 2.399 + seed * 1.3)
    bx, by, bz = math.sin(az), math.cos(az), .24 + .05 * math.cos(idx * 1.7 + seed)
    bl = math.sqrt(bx * bx + by * by + bz * bz)
    return flash, (bx / bl, by / bl, bz / bl), idx * 7.13 + (seed % 65536) * 1.3 + 3.5


def add_weather(scene, t, kind=None, amount=None, *, like=None, fall=None, size=None, streak=None,
                flutter=None, velocity=None, color=None, glow_power=None, puddles=None, lightning=None, seed=0):
    from .schema import Problem
    if isinstance(kind, dict):
        d = dict(kind)
        k_in, l_in = d.pop("kind", None), d.pop("like", like)
        return add_weather(scene, t, k_in, d.pop("amount", amount), like=l_in, glow_power=d.pop("glow", glow_power),
                           **{k: v for k, v in d.items() if k in ("fall", "size", "streak", "flutter", "velocity", "color", "puddles", "lightning", "seed")})
    base_name = like or kind
    if base_name is not None and base_name not in WEATHERS:
        raise Problem("weather", "Unknown weather " + repr(base_name) + "; try " + ", ".join(WEATHERS) + " or set fields directly")
    row = {**WEATHER_BASE, **(WEATHERS[base_name] if base_name else {})}
    for k, v in (("fall", fall), ("size", size), ("streak", streak), ("flutter", flutter), ("velocity", velocity),
                 ("color", color), ("glow", glow_power), ("puddles", puddles), ("lightning", lightning)):
        if v is not None:
            row[k] = v
    # Synchronise into scene.world when a preset implies rain/snow/wetness, without duplicating state.
    w = getattr(scene, "world", None)
    rain_world = float(w.get("rain", 0.)) if w else 0.
    if amount is None:
        amount = 1. if any(v is not None for v in (base_name, fall, velocity, color)) else max(rain_world, 1.)
    amt = float(amount)
    if base_name in ("snow", "blizzard"):
        _ensure_world(scene, temperature=-4., snow=max(float((w or {}).get("snow", 0.)), min(1.5, amt * (.95 if base_name == "snow" else 1.35))),
                      rain=max(rain_world, amt * (.8 if base_name == "snow" else 1.3)))
    elif base_name in ("rain", "downpour", "storm"):
        _ensure_world(scene, wet=max(float((w or {}).get("wet", 0.)), min(1.2, amt * .95)),
                      rain=max(rain_world, amt * (1. if base_name == "rain" else 1.4)))
    fall_v = float(row["fall"] if row["fall"] is not None else 1.) * amt
    lit_in = row["lightning"]
    lit_k = float(1. if lit_in is True else (0. if lit_in is False else lit_in))
    rgb = _surface(row["color"]).linear_rgb() if isinstance(row["color"], str) else tuple(float(x) for x in row["color"])
    vel = tuple(float(x) for x in row["velocity"])
    pud = float(row["puddles"]) * min(1.35, max(amt, 0.) ** .8)
    _state(scene)["weather"] = dict(
        fall=max(0., fall_v), size=max(.0003, float(row["size"])), streak=max(0., float(row["streak"])),
        flutter=max(0., float(row["flutter"])), vel=vel, color=rgb, glow=max(0., float(row["glow"])),
        puddles=max(0., pud), lightning=max(0., lit_k), seed=int(seed),
    )
    flash, bdir = lightning_state(t, lit_k, seed)
    lamps = list(getattr(scene, "lamps", ()))
    if lit_k > 0. and flash > .01 and len(lamps) < 64:
        lpos = (bdir[0] * 180., bdir[1] * 180., max(65., bdir[2] * 260.))
        lamps.append(_glow(lpos, "#cfe2ff", 85000. * flash, 8.5, air=.08))
        scene.lamps = lamps


class Found:
    """What was found out about some arrays, for as long as all of them live. It keeps none of them alive."""

    def __init__(self, most):
        self.all, self.most = {}, most

    def __call__(self, arrays, key, find):
        name = (*map(id, arrays), *key)
        told = self.all.get(name)
        if told is None or any(r() is not a for r, a in zip(told[0], arrays)):
            answer = find()
            drop = lambda _, name=name, all=self.all: all.pop(name, None)
            told = self.all[name] = [weakref.ref(a, drop) for a in arrays], answer
            if len(self.all) > self.most: self.all.pop(next(iter(self.all)))
        return told[1]


_boxes, _depths, _ledges = Found(1 << 16), Found(64), Found(64)


def _mesh_aabb(mesh):
    """Its own box. A figure knows how far it reaches and is not asked for its points, which would make all of them."""
    if (ends := getattr(mesh, "ends", None)) is not None: return [e.astype(float) for e in ends]
    pos = mesh.positions
    return _boxes((pos,), (), lambda: (pos.min(0).astype(float), pos.max(0).astype(float)))


def _alive(mesh):
    """Whether the chip makes its points, from a rule or from bones. Such a thing is neither the ground nor a ledge."""
    return getattr(mesh, "rule", None) is not None or getattr(mesh, "rest", None) is not None


def _world_aabb(obj):
    """Fast O(1) world-space AABB from cached local AABB + object affine transform."""
    lo, hi = _mesh_aabb(obj.mesh)
    c = .5 * (lo + hi)
    e = .5 * (hi - lo)
    T = np.asarray(obj.transform, float)
    wc = T @ c + obj.position
    we = np.abs(T) @ e
    return wc - we, wc + we


def _crest(water):
    return water["z"] + 1.5 * water["waves"] + .25


def _sample_bathymetry(scene, water, eye):
    """Build (and cache strictly by exact positions array identity + exact transforms) a 32x32 depth grid."""
    if water["chan"]: return None
    z0 = water["z"]
    # The triangles follow the eye continuously. Only the sampled bed moves by whole cells.
    cx,cy = (np.floor(np.asarray(eye[:2]) / BED_STEP) + .5) * BED_STEP
    span = 31 * BED_STEP
    ox, oy = cx - .5 * span, cy - .5 * span
    # Its name holds the exact arrays and exact places (zero rounding), so a picture depends on its time alone.
    cands = []
    sig = [float(z0), float(cx), float(cy), water["shore"], float(water["slope"])]
    for obj in scene.objects:
        wd = getattr(obj, "_nature_tag", None)
        if wd in ("water", "snowcap") or getattr(obj, "unseen", False) or hasattr(obj, "records") or hasattr(obj, "_float_party"):
            continue
        if _alive(obj.mesh):
            continue
        lo, hi = _world_aabb(obj)
        if hi[0] < ox or lo[0] > ox + span or hi[1] < oy or lo[1] > oy + span:
            continue
        if lo[2] > _crest(water) or hi[2] < z0 - 22.:
            continue
        if max(hi[0] - lo[0], hi[1] - lo[1]) < 8.0:
            continue
        cands.append(obj)
        sig += np.asarray(obj.position, "f8").tobytes(), np.asarray(obj.transform, "f8").tobytes()
    return _depths([obj.mesh.positions for obj in cands], sig, lambda: _depth_grid(cands, z0, ox, oy, span, water))


def coast(x):
    return 1.8 * np.sin(x * .045) + .9 * np.sin(x * .11 + 1.3)


def _depth_grid(cands, z0, ox, oy, span, water):
    inv = 31. / span
    xs = np.linspace(ox, ox + span, 32)
    ys = np.linspace(oy, oy + span, 32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    # Default depth: gentle coastal slope if shore= was given without ground, else deep open water.
    if water["shore"] is not None:
        u_sea = (gy - water["shore"]) - coast(gx)
        z_bed = np.where(u_sea >= 0., z0 - water["slope"] * u_sea, z0 - water["slope"] * u_sea * .82)
        depth = (z0 - z_bed).astype("f4")
    else:
        depth = np.full((32, 32), 25., "f4")

    found_ground = False
    for obj in cands:
        mesh = obj.mesh
        pts = mesh.positions @ obj.transform.T + obj.position
        # Sample triangles for coarse meshes (tilted boxes / shore banks) and vertices for dense meshes.
        corners = getattr(mesh, "corners", None)
        # Count indexed faces before expanding them. Dense terrain uses only the original vertices.
        indexed = corners is not None and len(corners) > 0
        faces = corners.reshape(-1, 3) if indexed else pts.reshape(-1, 3, 3)
        if len(faces) <= 4000:
            tris = pts[faces] if indexed else faces
            # Barycentric-sample every triangle overlapping grid cells so tilted boxes give exact planes.
            t_lo = tris[:, :, :2].min(1)
            t_hi = tris[:, :, :2].max(1)
            hit = (t_hi[:, 0] >= ox) & (t_lo[:, 0] <= ox + span) & (t_hi[:, 1] >= oy) & (t_lo[:, 1] <= oy + span)
            for tri in tris[hit]:
                p0, p1, p2 = tri
                e1, e2 = p1[:2] - p0[:2], p2[:2] - p0[:2]
                det = e1[0] * e2[1] - e1[1] * e2[0]
                if abs(det) < 1e-6:
                    continue
                ix0 = max(0, int(math.floor((min(p0[0], p1[0], p2[0]) - ox) * inv)))
                ix1 = min(31, int(math.ceil((max(p0[0], p1[0], p2[0]) - ox) * inv)))
                iy0 = max(0, int(math.floor((min(p0[1], p1[1], p2[1]) - oy) * inv)))
                iy1 = min(31, int(math.ceil((max(p0[1], p1[1], p2[1]) - oy) * inv)))
                if ix1 < ix0 or iy1 < iy0:
                    continue
                rx = gx[iy0:iy1 + 1, ix0:ix1 + 1] - p0[0]
                ry = gy[iy0:iy1 + 1, ix0:ix1 + 1] - p0[1]
                u = (rx * e2[1] - ry * e2[0]) / det
                v = (e1[0] * ry - e1[1] * rx) / det
                inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)
                if inside.any():
                    z_tri = p0[2] + u * (p1[2] - p0[2]) + v * (p2[2] - p0[2])
                    sub = depth[iy0:iy1 + 1, ix0:ix1 + 1]
                    depth[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(inside, np.minimum(sub, z0 - z_tri), sub)
                    found_ground = True
        else:
            # Dense terrain / ground layer: vectorized cell scatter of vertex heights.
            in_box = (pts[:, 0] >= ox) & (pts[:, 0] <= ox + span) & (pts[:, 1] >= oy) & (pts[:, 1] <= oy + span)
            sub_p = pts[in_box]
            if len(sub_p):
                ix = np.clip(np.floor((sub_p[:, 0] - ox) * inv + .5).astype(int), 0, 31)
                iy = np.clip(np.floor((sub_p[:, 1] - oy) * inv + .5).astype(int), 0, 31)
                np.minimum.at(depth, (iy, ix), (z0 - sub_p[:, 2]).astype("f4"))
                found_ground = True
    if not found_ground and water["shore"] is None: return None
    return (ox, oy, water["shore"] or 0., water["slope"] if water["shore"] is not None else 0.), depth.ravel()


def _add_roof_snow_caps(scene, snow_w):
    """Build soft, rounded, eave-sagging subdivided snow blankets over elevated roof slabs."""
    if snow_w <= .05 or getattr(scene, "_nature_snowcaps", False):
        return
    from ashen_core.scene import Instance
    scene._nature_snowcaps = True
    # Pre-collect world AABBs to avoid placing snow caps on walls hidden under an overhanging roof.
    boxes = []
    for obj in scene.objects:
        if getattr(obj, "unseen", False) or hasattr(obj, "records") or getattr(obj, "_nature_tag", None):
            continue
        if getattr(obj.mesh, "rule", None) is not None:
            continue
        lo, hi = _world_aabb(obj)
        boxes.append((obj, lo, hi))
    added = []
    for obj, lo, hi in boxes:
        sx, sy, sz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        if min(sx, sy) < .75 or max(sx, sy) > 26. or hi[2] < .65 or sz > 3.2 or len(obj.mesh.positions) > 4096:
            continue
        T = np.asarray(obj.transform, float)
        w_up = T @ np.array([0., 0., 1.])
        w_up_len = float(np.linalg.norm(w_up))
        if w_up_len < 1e-5 or (w_up[2] / w_up_len) < .58:
            continue
        # Skip if another object hovers directly above this object's top center (e.g. cabin walls beneath a roof).
        cx, cy = .5 * (lo[0] + hi[0]), .5 * (lo[1] + hi[1])
        covered = False
        for other, olo, ohi in boxes:
            if other is obj:
                continue
            if olo[0] <= cx <= ohi[0] and olo[1] <= cy <= ohi[1] and olo[2] >= hi[2] - .35 and ohi[2] > hi[2] + .04:
                covered = True
                break
        if covered:
            continue
        lp = np.asarray(obj.mesh.positions, float)
        lx0, lx1 = float(lp[:, 0].min()), float(lp[:, 0].max())
        ly0, ly1 = float(lp[:, 1].min()), float(lp[:, 1].max())
        lz1 = float(lp[:, 2].max())
        if (lx1 - lx0) < .4 or (ly1 - ly0) < .4:
            continue
        # Downslope direction in local XY so snow sags heaviest along the lower eave.
        g_loc = np.linalg.solve(T, np.array([0., 0., -1.]))
        gl_xy = g_loc[:2]
        gl_n = float(np.linalg.norm(gl_xy))
        if gl_n > 1e-4:
            gl_xy = gl_xy / gl_n
        else:
            gl_xy = np.array([0., 0.])
        # Smooth closed 3D snow cushion: C-infinity rounded-rectangle squircle planform + plump crown + full 8-ring semicircular bullnose rim seated flush into the roof top (zero dark underside line, zero broken corner or back edge).
        k_snow = min(float(snow_w), 1.4)
        depth = min(1., (k_snow - .05) / .95)
        z_scale = max(float(np.linalg.norm(T[:, 2])), 1e-3)
        hx, hy = .5 * (lx1 - lx0), .5 * (ly1 - ly0)
        cx_l, cy_l = .5 * (lx0 + lx1), .5 * (ly0 + ly1)
        n_th = 84
        th = np.linspace(0., 2. * math.pi, n_th, endpoint=False)
        ct, st = np.cos(th), np.sin(th)
        # High-order squircle (p=14) cleanly wraps all four rectangular roof corners with soft rounded pillow corners (no exposed corners).
        sq = (np.abs(ct) ** 14 + np.abs(st) ** 14) ** (-1.0 / 14.0)
        bx, by = ct * sq, st * sq
        down_b = np.clip((bx * gl_xy[0] + by * gl_xy[1]) * .5 + .5, 0., 1.)
        # Generous soft wind-sculpted overhang clearing the roof box's own snow-lifted bevel on all sides & corners
        # (prevents lifted roof bevel edges or corners from poking through the snow cushion skirt).
        soft_wave = .86 + .08 * np.sin(th * 3.0 + .6) + .06 * np.cos(th * 5.0 - 1.1)
        over_scale = 1.0 + (.114 + .028 * down_b * soft_wave) * k_snow * depth
        # Smooth continuous dome + semicircular bullnose roll wrapping cleanly outside the roof edge before tucking under.
        r_dom = np.linspace(0.04, 0.92, 9)
        h_crown = (.26 + .06 * k_snow)
        h_rim = (.16 + .035 * k_snow) * (.88 + .12 * down_b)
        bull_r = .5 * h_rim
        tuck = -.052  # drapes cleanly below the roof top bevel outside the slab so zero dashes or corner scraps show
        # Top dome rings (r from 0.04 to 0.92) ending seamlessly at z = tuck + 2 * bull_r
        rings_x, rings_y, rings_z = [], [], []
        z_rim_top = tuck + 2.0 * bull_r
        for rv in r_dom:
            u_r = rv / 0.92
            arch = math.cos(.5 * math.pi * (u_r ** 1.6))
            px_r = cx_l + bx * (hx * over_scale * rv)
            py_r = cy_l + by * (hy * over_scale * rv)
            drift = .024 * np.sin(bx * rv * 2.4 + by * rv * 1.9 + .5) + .014 * np.cos(bx * rv * 4.1 - by * rv * 3.2)
            slope_plump = .020 * down_b * (u_r ** 1.2) * (1. - u_r)
            z_m = z_rim_top + (h_crown - z_rim_top) * arch + (drift + slope_plump) * k_snow * (1. - u_r ** 2)
            rings_x.append(px_r)
            rings_y.append(py_r)
            rings_z.append(lz1 + depth * z_m / z_scale)
        # 8-ring semicircular bullnose rim wrapping smoothly from z_rim_top (a=0) around equator (a=pi/2) to roof tuck (a=pi).
        bull_ang = np.linspace(0.20, math.pi, 8)
        for ang in bull_ang:
            s_a, c_a = math.sin(ang), math.cos(ang)
            r_out = 0.92 + 0.08 * s_a - 0.02 * max(0., -c_a)
            px_r = cx_l + bx * (hx * over_scale * r_out)
            py_r = cy_l + by * (hy * over_scale * r_out)
            eave_drape = -.016 * down_b * k_snow * max(0., s_a)
            z_m = tuck + bull_r * (1.0 + c_a) + eave_drape
            rings_x.append(px_r)
            rings_y.append(py_r)
            rings_z.append(lz1 + depth * z_m / z_scale)

        rx_a = np.stack(rings_x, axis=0)
        ry_a = np.stack(rings_y, axis=0)
        rz_a = np.stack(rings_z, axis=0)
        n_ring = rx_a.shape[0]
        # Add center apex vertex (index 0) and bottom center vertex (index -1) to make a 100% watertight closed mesh.
        apex_z = float(np.mean(rz_a[0]) + depth * .004 / z_scale)
        base_z = float(lz1 + depth * tuck / z_scale)
        ring_pts = np.stack([rx_a, ry_a, rz_a], axis=-1).reshape(-1, 3).astype("f4")
        all_pos = np.vstack([
            np.array([[cx_l, cy_l, apex_z]], "f4"),
            ring_pts,
            np.array([[cx_l, cy_l, base_z]], "f4"),
        ])
        bot_idx = len(all_pos) - 1
        j = np.arange(n_th, dtype=np.int32)
        jn = (j + 1) % n_th
        tri_list = [np.stack([np.zeros(n_th, np.int32), 1 + j, 1 + jn], axis=1)]
        for ri in range(n_ring - 1):
            r0 = 1 + ri * n_th
            r1 = 1 + (ri + 1) * n_th
            tri_list.append(np.stack([r0 + j, r1 + j, r1 + jn], axis=1))
            tri_list.append(np.stack([r0 + j, r1 + jn, r0 + jn], axis=1))
        r_last = 1 + (n_ring - 1) * n_th
        tri_list.append(np.stack([r_last + j, np.full(n_th, bot_idx, np.int32), r_last + jn], axis=1))
        tris = np.concatenate(tri_list, axis=0)
        e1 = all_pos[tris[:, 1]] - all_pos[tris[:, 0]]
        e2 = all_pos[tris[:, 2]] - all_pos[tris[:, 0]]
        fn = np.cross(e1, e2)
        vn = np.zeros_like(all_pos)
        for k in range(3):
            np.add.at(vn, tris[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)
        flat = tris.ravel()
        cap_mesh = Mesh(all_pos[flat], vn[flat].astype("f4"))
        cap_surf = _surface("#e6eef8", roughness=.76)
        # Even the first fraction of a millimetre is opaque. Let the roof colour show through it.
        if k_snow<.4:
            roof = obj.material
            cover = _smooth(.05,.4,k_snow)
            cap_surf = _surface((1-cover)*roof.linear_rgb()+cover*cap_surf.linear_rgb(),
                                roughness=(1-cover)*roof.roughness+cover*.76, metallic=(1-cover)*roof.metallic)
        cap_inst = Instance(cap_mesh, cap_surf, np.asarray(obj.position, float).copy(), T.copy(), True)
        cap_inst._nature_tag = "snowcap"
        if hasattr(obj,"_float_party"): cap_inst._float_party = obj._float_party
        added.append(cap_inst)
    scene.objects.extend(added)


def _float_bounds(obj):
    if not hasattr(obj,"records"): return _world_aabb(obj)
    lo,hi = _mesh_aabb(obj.mesh)
    rows = obj.records[:,:12].reshape(-1,3,4)
    mid = rows[:,:,:3] @ ((lo+hi)*.5) + rows[:,:,3]
    half = np.abs(rows[:,:,:3]) @ ((hi-lo)*.5)
    return (mid-half).min(0),(mid+half).max(0)


def _motion(hull, t, water, bathy, eye):
    from .joins import Frame
    ends = [_float_bounds(o) for o in hull]
    lo,hi = np.min([a for a,_ in ends],0),np.max([b for _,b in ends],0)
    sink,vel = hull[0]._float_opts
    px,py = ((lo+hi)*.5 if len(ends)>1 or hasattr(hull[0],"records") else hull[0].position)[:2]
    wz,wn = water_surface(px,py,t,water,bathy,eye)
    axis = np.cross([0., 0., 1.], wn)
    al = float(np.linalg.norm(axis))
    if al > 1e-5:
        ang = math.asin(min(1., al)) * .78
        k = axis / al
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(ang) * K + (1. - math.cos(ang)) * (K @ K)
    else:
        R = np.eye(3)
    draft = float(sink) if not isinstance(sink, bool) else .28 * (hi[2] - lo[2])
    line = np.array([px,py,lo[2]+draft])
    speed = math.hypot(*vel[:2]) if vel is not None else 0.
    # A stationary hull leaves ripples. Treating it as a rock flattens the breaker under it.
    wake = (px,py,math.atan2(vel[1],vel[0]),-speed) if speed>.15 else (px,py,-1e9,.85)
    return Frame(R,[px,py,wz]-R@line),wake


def _hulls(scene):
    # Only objects given to float set the draught, never their passengers.
    hulls = {}
    for obj in scene.objects:
        if getattr(obj,"_float_opts",None) and getattr(obj,"count",1):
            hulls.setdefault(obj._float_party,[]).append(obj)
    return hulls


def aboard(scene, parties, eye):
    """Cameras, lamps and sources need their hull's motion before the water is packed."""
    water = getattr(scene,"_nature",{}).get("water")
    if not water: return {}
    bed = _sample_bathymetry(scene,water,eye)
    scene._float_moves = {p:_motion(hull,scene.surface_time,water,bed,eye)
                          for p,hull in _hulls(scene).items() if p in parties}
    return {p:move for p,(move,_) in scene._float_moves.items()}


def floating(scene, t, water, wakes, bathy=None, eye=None):
    """Each hull and everything it carries share one waterline and one rigid motion."""
    z0, hs = water["z"], water["waves"]
    hulls = _hulls(scene)
    floated = dict(getattr(scene,"_float_moves",{}))
    owners = {}
    for i,obj in enumerate(scene.objects):
        if getattr(obj, "_nature_tag", None) == "water" or getattr(obj,"unseen",False) or not getattr(obj,"count",1): continue
        party = getattr(obj,"_float_party",None) or owners.get(getattr(obj,"owner",None))
        if party in hulls:
            if name:=getattr(obj,"known_as",None): owners[name] = party
            if party not in floated: floated[party] = _motion(hulls[party],t,water,bathy,eye)
            move,wake = floated[party]
            if obj is hulls[party][0] and len(wakes)<8: wakes.append(wake)
            scene.objects[i] = part = copy(obj)
            if hasattr(obj,"records"):
                part.records = obj.records.copy()
                if hasattr(obj,"whole"): part.whole = move.point(obj.whole)
                if hasattr(obj,"balls"): part.balls = np.column_stack((move.point(obj.balls[:,:3]),obj.balls[:,3]))
            move.put(part)
            if hasattr(part,"lights") and getattr(scene,"daylight",0) and getattr(scene,"world",{}).get("years",0)>=0:
                from .traffic import beams
                rows = part.records[:,:12].reshape(-1,3,4)
                beams(scene,part.lights,rows[:,:,3],rows[:,:,:3])
        elif len(wakes)<8 and not hasattr(obj,"records") and getattr(obj.mesh,"rule",None) is None:
            lo,hi = _world_aabb(obj)
            span = max(hi[:2]-lo[:2])
            if span<28. and lo[2]<_crest(water) and hi[2]>z0-2.5*hs-.1:
                wakes.append((.5*(lo[0]+hi[0]), .5*(lo[1]+hi[1]), max(.25,.46*span), 1.0))


def seen(scene, camera):
    """Pack volumes, water, wakes/rocks, bathymetry and weather into scene.atmosphere rows for both renderers."""
    st = getattr(scene, "_nature", None)
    w_state = getattr(scene, "world", None) or {}
    clim = getattr(scene, "climate", None)
    rain_w = float(w_state.get("rain", 0.))
    snow_w = max(float(w_state.get("snow", 0.)), float(clim[3]) if clim is not None and len(clim) >= 4 else 0.)
    wet_w = float(w_state.get("wet", 0.))
    has_world_wx = rain_w > 0. or snow_w > 0. or wet_w > 0.
    if st is None and not has_world_wx:
        return False

    t = float(scene.surface_time)
    eye = np.asarray(camera.eye, float)
    water = st["water"] if st else None
    vols = st["vols"][:16] if st else []
    wx = st["weather"] if st else None
    wakes = list(st["wakes"]) if st else []

    # Derive weather automatically from s.world(...) when s.weather() was not called explicitly.
    if wx is None and has_world_wx:
        cold = float(w_state.get("temperature", 20.)) <= 0.
        base = WEATHERS["snow" if cold else ("storm" if rain_w >= .95 and math.hypot(*_wind(scene)) >= 6. else "rain")]
        rgb = _surface(base["color"]).linear_rgb()
        lit_k = 1. if (not cold and rain_w >= .95 and math.hypot(*_wind(scene)) >= 6.) else 0.
        wx = dict(
            fall=rain_w * (1.2 if not cold else 1.15), size=base["size"], streak=base["streak"],
            flutter=base["flutter"], vel=base["velocity"], color=rgb, glow=0.,
            puddles=(.95 * min(1.2, wet_w) if not cold else 0.), lightning=lit_k, seed=0,
        )
        if lit_k > 0.:
            flash, bdir = lightning_state(t, lit_k, 0)
            lamps = list(getattr(scene, "lamps", ()))
            if flash > .01 and len(lamps) < 64:
                lamps.append(_glow((bdir[0] * 180., bdir[1] * 180., max(65., bdir[2] * 260.)), "#cfe2ff", 85000. * flash, 8.5, air=.08))
                scene.lamps = lamps

    if wx and wx["puddles"] > .05 and mirror(scene, camera.eye) is None:
        # Pools stand level with the floor, so one mirrored view shows what is in all of them. Rays find it in those higher up.
        floor = next((o for o in scene.objects if getattr(o, "floor", False)), None)
        if floor is not None: scene.reflection_z = float(floor.position[2]+(floor.mesh.positions @ floor.transform[2]).max())

    if snow_w > .05:
        _add_roof_snow_caps(scene, snow_w)
    bathy_pack = None
    if water is not None:
        z0 = water["z"]
        chan = water["chan"]
        for i,obj in enumerate(scene.objects):
            if getattr(obj, "_nature_tag", None) == "water" and getattr(obj.mesh, "wave_surface", False):
                scene.objects[i] = obj = copy(obj)
                obj.records = obj.records.copy()
                obj.records[0, 3] = eye[0]
                obj.records[0, 7] = 0. if chan else eye[1]
                obj.records[0, 11] = z0
                if chan:
                    obj.records[0, 5] = chan / CHANNEL_REACH
        bathy_pack = _sample_bathymetry(scene,water,eye)
        floating(scene, t, water, wakes, bathy_pack, eye)

    # Probe real rock ledges under any falling-water volume (found once for all subframes).
    ledge_rows = []
    has_ledges = 0
    for vr in vols:
        lrow = [0., 0., 0., 0.]
        if float(vr[3, 3]) >= 0.:
            bits = int(math.floor(float(vr[3, 3]) + 5e-4))
            drop_k = (bits >> 16) / 63.
            lip_r = 1. + 15. * (((bits >> 10) & 63) / 63.)
            if drop_k > .01:
                has_ledges = 1
                x0, y0, z0, r0 = (float(x) for x in vr[0])
                fx, fy, _, H = (float(x) for x in vr[1])
                fl = math.hypot(fx, fy)
                fwd = np.array([fx / fl, fy / fl]) if fl > 1e-3 else np.array([0., -1.])
                lat = np.array([-fwd[1], fwd[0]])
                w_lim = max(r0 * lip_r * 1.35, 1.2)
                f_lim = max(fl * math.sqrt(max(H, .5) * .204) + 3.2, 2.5)
                l_cands = []
                l_sig = [float(x0), float(y0), float(z0), float(H), float(w_lim), float(f_lim), *fwd.tolist()]
                for obj in scene.objects:
                    if getattr(obj, "unseen", False) or getattr(obj, "_nature_tag", None) in ("water", "snowcap") or hasattr(obj, "records"):
                        continue
                    if _alive(obj.mesh):
                        continue
                    lo, hi = _world_aabb(obj)
                    if hi[2] < z0 - H + .3 or lo[2] > z0 - .25:
                        continue
                    if hi[0] < x0 - w_lim - f_lim or lo[0] > x0 + w_lim + f_lim or hi[1] < y0 - w_lim - f_lim or lo[1] > y0 + w_lim + f_lim:
                        continue
                    l_cands.append(obj)
                    l_sig += np.asarray(obj.position, "f8").tobytes(), np.asarray(obj.transform, "f8").tobytes()

                def ledges():
                    row = [0., 0., 0., 0.]
                    hits_u = []
                    for obj in l_cands:
                        pts = obj.mesh.positions @ obj.transform.T + obj.position
                        rel = pts[:, :2] - np.array([x0, y0])
                        al, af = np.abs(rel @ lat), rel @ fwd
                        u = (z0 - pts[:, 2]) / max(H, .1)
                        nrm = obj.mesh.normals @ obj.transform.T
                        n_up = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-5)
                        m = (al < w_lim) & (af > -.6) & (af < f_lim) & (u > .14) & (u < .86) & (n_up > .38)
                        if m.any():
                            hits_u.extend(u[m].tolist())
                    if hits_u:
                        hits_u.sort()
                        picked = []
                        for uh in hits_u:
                            if not picked or uh - picked[-1] > .15:
                                picked.append(uh)
                            if len(picked) == 3:
                                break
                        row[:len(picked)] = picked
                        row[3] = min(1.4, max(.25, .11 * H))
                    return row
                lrow = _ledges([a for obj in l_cands for a in (obj.mesh.positions, obj.mesh.normals)], l_sig, ledges)
        ledge_rows.append(lrow)

    # Pad wakes to 8 whenever water is active so 32-subframe sweep() always sees identical atmosphere shape.
    n_wakes = 8 if water is not None else 0
    has_bathy = 1 if bathy_pack is not None else 0
    n_ledge = len(vols) if has_ledges else 0
    n_rows = 8 + n_wakes + 4 * len(vols) + (256 if has_bathy else 0) + n_ledge
    rows = np.zeros((n_rows, 4), "f4")
    rows[0] = (water["waves"] if water else 0., float(n_wakes), float(len(vols)), float(has_bathy + 2 * has_ledges))
    if water:
        rows[1] = (water["chop"], water["z"], water["gravity"], water["foam"])
        rows[2] = (water["flow"][0], water["flow"][1], water["chan"], water["clarity"])
        for i, wk in enumerate(wakes[:8]):
            rows[8 + i] = wk
    if bathy_pack is not None:
        rows[3] = bathy_pack[0]
        rows[8 + n_wakes + 4 * len(vols):8 + n_wakes + 4 * len(vols) + 256] = bathy_pack[1].reshape(256, 4)
    if has_ledges:
        l_off = 8 + n_wakes + 4 * len(vols) + (256 if has_bathy else 0)
        rows[l_off:l_off + n_ledge] = np.asarray(ledge_rows, "f4")
    if wx:
        rows[4] = (wx["fall"], wx["size"], wx["streak"], wx["flutter"])
        rows[5] = (*wx["vel"], wx["glow"])
        rows[6] = (*wx["color"], float(wx["seed"] % 512) + min(.99, wx["puddles"] * .5))
        flash, bdir, shape = _strike(t, wx["lightning"], wx["seed"])
        # All strikes face +Y. Two slopes leave a word for the channel shared by every return stroke.
        rows[7] = (bdir[0]/bdir[1], bdir[2]/bdir[1], shape, flash)
    for i, vr in enumerate(vols):
        rows[8 + n_wakes + 4 * i:8 + n_wakes + 4 * i + 4] = vr

    sky = getattr(scene, "atmosphere", ())
    if not len(sky):
        sky = np.zeros((11, 4), "f4")
        sky[6, 3] = 1.0
    else:
        sky = np.asarray(sky, "f4").copy()
    sky[10, 2] = float(n_rows)
    scene.atmosphere = np.vstack((sky, rows))
    return True


# Stage methods bound onto direct.Stage (keep direct.py connecting lines minimal).
def stage_volume(self, kind=None, pos=(0, 0, 0), size=1., *, like=None, radius=None, height=None,
                 density=1., sigma=None, heat=None, spread=None, color=None, flow=None, scatter=None,
                 wisp=None, hug=None, soot=None, lip=None, drop=None, slab=None, power=None, fire_color=None,
                 seed=0, name=None, on=None):
    """Add a GPU volume: campfire, fire, inferno, smoke, chimney, steam, dust, fog, falls or custom fields.
    Reads wind from s.world(). Describe volume campfire or describe volume falls to copy a row."""
    row = dict(kind=kind,pos=pos,size=size,like=like,radius=radius,height=height,
               density=density, sigma=sigma, heat=heat, spread=spread, color=color, flow=flow,
               scatter=scatter, wisp=wisp, hug=hug, soot=soot, lip=lip, drop=drop, slab=slab,
               power=power, fire_color=fire_color, seed=seed)
    if on is None: on = self.inside
    if on is not None: vars(self.scene).setdefault("sources",[]).append((on,row))
    else: add_volume(self.scene,self.t,**row)


def stage_water(self, kind=None, z=None, size=None, color=None, *, like=None, waves=None, chop=None,
                gravity=None, shore=None, slope=None, width=None, flow=None, wakes=(), ripples=(),
                roughness=None, metallic=None, foam=None, clarity=None, tag=0, name=None, **kwargs):
    """GPU ocean, lake, river, storm sea or shore waves at z, or, without a name or a wave of its own, a flat mirror floor when roughness >= 0.1 or tag != 0.
    Reads wind from s.world() and ground depth from scene meshes so surf breaks in sections and parts around rocks.
    Over the sea of a land put it a centimetre higher, and wakes=[(x,y,vx,vy)] draws the wake of a boat there.
    Describe water storm or describe water shore for a row."""
    if isinstance(kind, (int, float)):
        if z is not None:
            color, size = color if size is None else size, z
        z, kind = float(kind), None
    if isinstance(kind, dict) and z is None: z = kind.get("z")
    if z is None: z = 0.
    if size is None: size = 120
    wants_gpu = (isinstance(kind, (str, dict)) or like is not None or
                 any(v is not None for v in (waves, chop, gravity, shore, slope, width, flow, foam, clarity)) or
                 bool(wakes or ripples) or
                 (tag == 0 and (roughness is None or roughness < .1) and
                  (self.climate is not None or self.sky.get("time") is not None or self.sky.get("sun") is not None or bool(self.covers))))
    if not wants_gpu:
        self.scene.reflection_z = float(z)
        inst = self.add("box", _color(color if color is not None else "#072439"), (0, 0, float(z) - .05), (size, size, .05),
                        reflection=1, shadow=False, roughness=roughness if roughness is not None else .55,
                        metallic=metallic or 0, tag=tag, name=name, **kwargs)
        inst._nature_tag = "water"
        return inst
    mesh, surf = add_water(self.scene, self.t, kind, z, like=like, waves=waves, chop=chop, gravity=gravity,
                           shore=shore, slope=slope, width=width, flow=flow, wakes=wakes, ripples=ripples,
                           color=color, roughness=roughness, metallic=metallic, foam=foam, clarity=clarity)
    inst = self.swarm(mesh, [(0., 0., float(z))], color=surf.color, roughness=surf.roughness, metallic=surf.metallic,
                      reflection=1., shadow=False, tag=tag, name=name)
    inst._nature_tag = "water"
    return inst


def stage_float(self, obj, sink=True, velocity=None):
    """Float a placed object or group on GPU water waves so it bobs, pitches, rolls and leaves a wake."""
    items = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, (list, tuple)) else (obj,)
    party = object()
    options = (sink, None if velocity is None else tuple(float(x) for x in velocity))
    for item in items:
        for one in (item,*getattr(item,"fittings",())):
            one._float_party,one._float_opts = party,options
    return obj


def stage_weather(self, kind=None, amount=None, *, like=None, fall=None, size=None, streak=None,
                  flutter=None, velocity=None, color=None, glow=None, puddles=None, lightning=None, seed=0):
    """Add GPU 3D rain, snow, lightning, puddles or custom rising/falling particles (such as glowing purple ash).
    Reads wind, wet, snow, rain and temperature from s.world(). Describe weather storm for a row."""
    add_weather(self.scene, self.t, kind, amount, like=like, fall=fall, size=size, streak=streak,
                flutter=flutter, velocity=velocity, color=color, glow_power=glow, puddles=puddles,
                lightning=lightning, seed=seed)


stage_volume.called = "volume"                               # it puts nothing among the objects


def apply_json(scene, p, t):
    """Apply JSON volumes, water and weather sections onto a Core Scene."""
    if "water" in p:
        from .swarm import Swarm
        w = p["water"]
        mesh, surf = add_water(scene, t, w)
        z0 = _state(scene)["water"]["z"]
        inst = Swarm(mesh, [(0., 0., z0)], color=surf.color, roughness=surf.roughness, metallic=surf.metallic,
                     reflection=1., shadow=False)
        inst._nature_tag, inst.owner = "water", "$.water"
        scene.objects.append(inst)
    for item in (p.get("volumes") or {}).values():
        if "on" not in item: add_volume(scene, t, item)
    if "weather" in p:
        add_weather(scene, t, p["weather"])
