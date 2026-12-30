"""Data-only shots. No evaluation of user code or paths."""
from bisect import bisect_left, bisect_right
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from itertools import product
import json
import math
from operator import itemgetter
import re
import sys
from weakref import WeakKeyDictionary
import numpy as np

from ashen_core import Scene, Sun, Material
from ashen_core.scene import Instance
from .later import Posed, finish
from .focus import PARTS, Attention, lacks, part, point, sharp, split
from .schema import SKIES, CLOUDS, check, CITY, PLANT, Problem, MATERIAL, validate
from .world import geometry, settle, Sparks
from . import dynamics, ways, joins
from .pictures import movie
from .sculpt import rotate, triangle_count
from .view import Camera, near_plane

CUT_TIME = itemgetter("at")


# Triangles of a lone figure from a picture, and of several together. With more, each comes in its coarser skin. On Linux the
# processor bends and lays out all of them for every subframe.
FINE = (2_000_000, 1_000_000) if sys.platform == "linux" else (4_000_000, 4_000_000)


@dataclass(frozen=True)
class Surface(Material):
    color: str = "#ffffff"
    emission: float = 0
    tag: float = 0
    transmission: float = 0
    brush: float = 0
    thickness: float = 0
    made: object = field(default=None, hash=False)
    top: object = field(default=None, hash=False)
    wear: float = 0
    drinks: object = None                                  # how much rain soaks in, where the maker says
    stuff: object = field(default=None, hash=False)        # what a blow finds, where the maker says
    matter: int = field(default=0, init=False)

    def __post_init__(self):
        if isinstance(self.color, str) and len(self.color) == 4 and self.color[0] == "#":
            object.__setattr__(self, "color", "#"+"".join(2*c for c in self.color[1:]))        # #a64 is #aa6644
        for name in ("roughness", "metallic", "grain", "reflection"):
            if np.ndim(getattr(self, name)) or not 0<=getattr(self, name)<=1:
                raise Problem(name, f"Give one {name} from 0 to 1. Numbers of your own for each copy go in data of s.swarm, where the MOVE and MATERIAL hooks read them")
        super().__post_init__()
        if self.drinks is not None:
            validate(self.drinks, MATERIAL["drinks"], "drinks")
        if self.stuff is not None:
            validate(self.stuff, MATERIAL["stuff"], "stuff")
        if self.made is not None or self.top is not None or self.wear:
            for key in ("made","top","wear"):
                if getattr(self,key) is not None:
                    validate(getattr(self,key), MATERIAL[key], key)
            from .matter import recipe
            cover = recipe(self.top,told=True) if self.top else 0
            object.__setattr__(self, "matter", 32+recipe(self.made,cover,self.wear,True))
        if not (0<=self.transmission<=1 and 0<=self.brush<=1 and 0<=self.thickness<=.255):
            raise Problem("material","Use transmission and brush in 0..1, thickness in 0..0.255 metres")


def one_piece(look, mesh, scale):
    """A thing that fits into one piece of what it is laid in is one piece of it: a stone by a fire is not a wall of stones."""
    if not getattr(look,"matter",0): return look
    from .matter import recipes
    d = recipes[look.matter-32][0]
    if d["lay"]!="laid": return look
    across, down, _ = np.sort(np.ptp(mesh.positions,axis=0)*np.abs(scale))[::-1]
    long, broad = sorted(d["unit"],reverse=True)
    if across>1.1*long or down>1.5*broad: return look
    return replace(look,made=(dict(like=look.made) if isinstance(look.made,str) else dict(look.made))|{"lay":"free"})


def pictured(bright=1., life=1., takes=0.):
    """The finish of a picture that keeps its own light. How metallic it is says how much light runs along its streaks, and how
    rough how it takes a shadow, see `Place.takes`."""
    return Surface("#%02x%02x%02x" % ((round(255*bright),)*3), roughness=takes, metallic=min(1., life))


def sample(keys, t, smooth):
    if isinstance(keys, ways.Track):
        return keys.at(t)
    if t <= keys[0][0]:
        return keys[0][1]
    i = bisect_left(keys, t, lo=1, key=ways.KEY_TIME)
    if i == len(keys):
        return keys[-1][1]
    start, a = keys[i-1]
    end, b = keys[i]
    if isinstance(a, (str, dict, bool)) or isinstance(a, list) and a and isinstance(a[0], str):
        return b if t == end else a
    f = (t-start)/(end-start)
    if smooth:
        f = f*f*(3-2*f)
    return (np.asarray(a)*(1-f) + np.asarray(b)*f).tolist()


def world(value, light=None, season=None, t=0, tracks=None, local=None):
    """Resolve a moment without consulting the last frame. A cut can visit the hours in any order."""
    from .schema import WORLDS, WORLD, SEASONS
    from .grow import row
    given = dict(like=value) if isinstance(value,str) else dict(value or {})
    snow = given.get("snow")
    for k,v in given.items():
        if callable(v): given[k] = v(t)
        elif isinstance(v,list) and v and isinstance(v[0],(list,tuple)):
            given[k] = sample(v,t,False)
            tracks = {**(tracks or {}),"world."+k:v}
        validate(given[k],WORLD.get(k,{}),"world."+k)
    if "like" in given: given["like"] = given["like"].lower()
    state = row(given,WORLDS)
    season = row(season,SEASONS)
    state.update(season)
    if local: state.update({k:int(v) if isinstance(v,bool) else v for k,v in local.items()})
    sky = row(state.get("sky"),SKIES)
    sky.update({k:state[k] for k in ("clouds","haze","wind") if k in state})
    if "hour" in state: sky["time"] = state["hour"]
    sky.update(row(light,SKIES))
    hour,lat = sky.get("time",12),state.get("latitude",30)
    # Only the opening snow chooses a season. A thaw must not move the sun.
    opening = state.get("snow")
    if t and "day" not in state and "snow" not in (local or {}):
        source = "season.snow" if "snow" in season else "world.snow"
        if keys := (tracks or {}).get(source): opening = sample(keys,0,False)
        elif "snow" not in season and callable(snow): opening = snow(0)
    day = state.get("day",12 if opening else 172)
    phase = (day+182*(lat<0))%365
    if value is not None:
        sky.setdefault("time",hour)
        state.setdefault("tilt",23.44 if state.keys() & {"latitude","longitude","day"} else 0)
        if state["tilt"] or "longitude" in state or lat!=30:
            # Rotate the planet's pole into the local sky. Hour is at the prime meridian.
            a = math.radians((hour-6)*15+state.get("longitude",0))
            d = math.radians(state["tilt"])*math.sin((day-81)*math.tau/365)
            b = math.radians(90-lat)
            x,y,z = math.cos(d)*math.cos(a),-math.cos(d)*math.sin(a),math.sin(d)
            sky.setdefault("sun",[math.degrees(math.atan2(y*math.cos(b)+z*math.sin(b),x)),
                                  math.degrees(math.asin(z*math.cos(b)-y*math.sin(b)))])
        for k in ("bud","turn","fall"):
            state.setdefault(k,float(np.interp(phase,[64,101,145,245,285,330],
                [SEASONS[q][k] for q in ("winter","spring","summer","summer","autumn","winter")])))
    elif state.get("snow"):
        for k in ("bud","turn","fall"): state.setdefault(k,SEASONS["winter"][k])
    temp = state.get("temperature",-3 if state.get("snow") else round(26-.43*abs(lat)+.31*abs(lat)*math.cos((phase-190)*math.tau/365),2))
    precipitation = state.get("rain",0)
    snow = state.get("snow",precipitation if temp<=0 else 0) if temp<=0 else 0
    if precipitation:
        sky.setdefault("clouds",.7+.3*precipitation)
        sky.setdefault("fog",.0025*precipitation**1.5)     # a downpour hides what is half a kilometre away
    since = state.get("since")
    rate = max(.08,.014*temp)
    damp = 0 if since is None else math.exp(-since*rate)
    if tracks and since is None and temp>0:
        clock = tracks.get("world.hour") or tracks.get("light.time")
        for a,r in tracks.get("world.rain",()):
            if a>t: break
            hours = (hour-sample(clock,a,False))%24 if clock else (t-a)/3600
            damp = max(damp,math.sqrt(r)*math.exp(-hours*rate))
    rain = precipitation if temp>0 else 0
    wet = state.get("wet",max(damp,math.sqrt(rain),.18*snow))
    years = state.get("years",0)
    busy = float(np.interp(hour,[0,3,6,8,18,21,24],[.29,.055,.22,1,1,.73,.29]))
    # `bustle` makes a town fuller or emptier as a whole. Who only goes home follows the hour, a shop's guests its opening hours.
    # Lamps and windows go by the hour. An empty street keeps them, and people who are out late light more of them.
    usual = (1-.62*precipitation)*max(0,1+min(0,years)/12)**2
    out,awake = state.get("bustle",1)*usual,max(busy*usual,state.get("people",0))
    people = state.get("people",busy*out)
    state["guests"],state["wheels"] = state.get("people",out),state.get("traffic")
    state.update(hour=hour,day=day,latitude=lat,temperature=temp,years=years,people=people,wet=wet,snow=snow,
                 rain=precipitation,wind=sky.get("wind",[0,0]),sky=sky)
    state.setdefault("traffic",min(max(1,state.get("bustle",1)),busy*out))
    state.setdefault("lights",round(min(1,awake*1.6),4))
    if years<0: state.update(lights=0,traffic=0)
    return {**SEASONS["summer"],**state}


def outdoors(light):
    """The light of a town, which always stands under a real sky. Where nobody names an hour, the height of its light tells it."""
    from .grow import row
    told = row(light,SKIES)
    if told.get("time") is not None or told.get("bodies") is not None: return light
    sun = told.get("sun")
    if sun is None:
        x,y,z = direction(told.get("direction",Sun.direction),"light.direction")
        sun = [math.degrees(math.atan2(y,x)),math.degrees(math.asin(z))]
    return {**light,"sun":sun,"time":(18-12/math.pi*math.asin(min(1,max(-1,math.sin(math.radians(sun[1]))/.8660254))))%24}


def illuminate(s, light, state=None, inside=None):
    if state:
        from .grow import SEASONS
        s.world = state
        season = {k:state[k] for k in SEASONS["summer"]}
        if season!=SEASONS["summer"] or hasattr(s,"season"): s.season = season
        light = dict(state["sky"])
    s.daylight,s.atmosphere = daylight(light)
    if inside and not s.daylight and not light.get("area_radius"):
        for k,v in inside.items(): light.setdefault(k,v)
    s.sun = Sun(**{k:light[k] for k in ("direction","power","color") if k in light})
    for k,v in dict(clouds=0,stars=0,wind=(0,0),area_position=(0,0,0),area_radius=0,air=0,softness=.27,
                    ambient=Scene.ambient,fog=Scene.fog,horizon=Scene.horizon,zenith=Scene.zenith).items():
        setattr(s,k,light.get(k,v))
    s.panels = [{**p, "color": Material(p.get("color", "#ffffff")).linear_rgb()} for p in light.get("panels", ())]
    if "reflection_z" in light: s.reflection_z = light["reflection_z"]


def daylight(light):
    """Both renderers take the same rows. The first body also gets the shadow maps."""
    cloud = light.get("clouds",0)
    exposure = light.pop("exposure",None)
    named = isinstance(cloud,(str,dict))
    row = {"like":cloud} if isinstance(cloud,str) else cloud if named else {"cover":cloud}
    name = row.get("like","cumulus")
    if name not in CLOUDS: raise Problem("light.clouds.like","Try "+", ".join(CLOUDS)+" or leave out like")
    bank = {**CLOUDS[name],**row}
    cloud = light["clouds"] = bank["cover"]
    custom = named or exposure is not None or any(k in light for k in ("bodies","layers","ground","aurora","water"))
    bodies,layers = light.pop("bodies",None),light.pop("layers",[])
    water,ground,aurora = light.pop("water",0),light.pop("ground",(0,0,0)),light.pop("aurora",(0,0,0))
    real, time, sun, haze = (light.pop(k, None) for k in ("real","time","sun","haze"))
    if not real and time is None and sun is None:
        if not custom: return 0,()
        time = 12
    if time is not None and not 0 <= time <= 24: raise Problem("light.time","Give an hour from 0 to 24")
    haze = .26 if haze is None else haze
    if not 0 <= haze <= 1: raise Problem("light.haze","Use 0 to 1")
    if bodies is not None:
        if not bodies:
            for key in ("horizon","zenith"): light.setdefault(key,(0,0,0))
            light.setdefault("stars",0)
        first = bodies[0] if bodies else {}
        sun = first.get("sun",(115,32))
        light.setdefault("color",first.get("color",(1,.87,.68)))
        light.setdefault("power",first.get("power",3) if bodies else 0)
        light.setdefault("softness",min(20,first.get("radius",.27)))
    if sun is not None:
        if len(sun)!=2 or not -90 <= sun[1] <= 90: raise Problem("light.sun","Give azimuth and height from -90 to 90 degrees")
        a,h = np.radians(sun)
        way = np.array([math.cos(a)*math.cos(h), math.sin(a)*math.cos(h), math.sin(h)])
    elif time is not None:
        a = math.pi*(time-6)/12
        way = np.array([math.cos(a), -.5*math.sin(a), .8660254*math.sin(a)])
    else:
        way = direction(light.get("direction",Sun.direction),"light.direction")
    z = way[2]
    def rise(lo,hi):
        u = min(1.,max(0.,(z-lo)/(hi-lo)))
        return u*u*(3-2*u)
    # Slant optical depth, bounded even through the long path at the horizon.
    moon = bodies is None and z < -.12
    mass = 1/math.sqrt(max(0.,-z if moon else z)**2+.002)
    beam = np.exp(-mass*(np.array([.062,.129,.265])+.12*haze))
    # The horizon dips as the square root of height. Keep the beam for high peaks.
    natural = not moon and bodies is None and "power" not in light
    power = .038*(1-rise(-.22,-.12)) if moon else 4.5*rise(-.065,-.045)
    light["direction"] = tuple(-way if moon else way)
    light.setdefault("power",power*max(beam)*(1-.98*cloud**3))
    # Adapt to the light on an open grey card. Leave some of the long evening path warm.
    white = np.exp(np.array([0,.045,.119])*min(mass,4.))
    light.setdefault("color",(.59,.76,1.) if moon else tuple(white*beam/max(beam)))
    if bodies is not None and time is not None: z = .8660254*math.sin(math.pi*(time-6)/12)
    day = rise(-.105,.22)**.72
    gold = rise(-.14,-.02)*(1-rise(.0,.36))
    night = np.array([.0017,.0036,.008])*(1+1.8*rise(-.22,-.12)*(1-rise(-.11,.02)))
    zenith = night + day*np.array([.075,.218,.52]) + gold*np.array([.006,.03,.105])
    horizon = 2*night + day*np.array([1.14,1.32,1.47]) + gold*np.array([1.18,.38,.095])
    grey = .35*haze+.42*cloud
    light.setdefault("zenith",tuple(((1-grey)*zenith+grey*.48*horizon)**(1/2.2)))
    light.setdefault("horizon",tuple(horizon**(1/2.2)))
    light.setdefault("stars",.68*(1-rise(-.19,-.045))*(1-cloud))
    # A black target against the horizon retains 2% contrast at the visibility limit.
    light.setdefault("fog",.00002+.000745*haze**2.3)
    # The whole frame looks up into the same sky. Keep the long colour chains out of surface shaders.
    top,rim = np.asarray([light["zenith"],light["horizon"]])**2.2
    energy = np.asarray(light["color"])*light["power"]
    mu = light["direction"][2]
    dusk = min(1.,max(0.,(rim[0]-rim[2]-.03)/.45))
    dusk = dusk*dusk*(3-2*dusk)
    path = 5.8-2*haze+7*dusk
    up = top*(.86+.28*mu*mu)+energy*((.003+.012*haze)/max(.022,1.022-mu)**1.5)
    local = .46*top+np.array([.17,.19,.23])*(rim@[.3,.6,.1])
    wind = light.get("wind",(0,0))
    gain = 1 if exposure is None else .5 if exposure=="keep it dark" else -2**exposure
    rows = [(len(bodies or ()),len(layers),water,math.radians(light.get("softness",.4 if moon else .27))),
            (*ground,-1. if moon else float(natural)),(*aurora,max(aurora)),
            (*top,dusk),(*rim,path),(*energy,1/math.sqrt(mu*mu+.002)),(*up,gain),
            (*local,(1-haze)/6500+haze/580),
            (bank["base"],bank["height"],bank["scale"],bank["density"]),
            (*(wind if any(wind) and "wind" not in row else bank["wind"]),bank["stretch"],bank["detail"]),
            (0,0,0,1-rise(-.06,.15))]
    for i,b in enumerate(bodies or ()):
        a,h = np.radians(b.get("sun",(115,32)))
        d = (math.cos(a)*math.cos(h),math.sin(a)*math.cos(h),math.sin(h))
        color,power = (light["color"],light["power"]) if not i else (b.get("color",(1,.87,.68)),b.get("power",3))
        rows.extend([(*d,math.radians(b.get("radius",.27))),(*color,power),
                     (b.get("ring",1),math.radians(b.get("tilt",18)),b.get("glow",min(8,6*power)),b.get("shade",min(1,.1/max(.1,power))))])
    for layer in layers:
        rows.extend([(*layer.get("color",(.46,.57,.7)),layer.get("density",.04)),
                     (layer.get("level",0),layer.get("height",2),0,0)])
    sky = np.asarray(rows,"f4")
    if not np.isfinite(sky).all(): raise Problem("light","Use finite numbers that fit in a 32-bit float")
    return 1+haze,sky


def glow(position, color="#ffd2a0", power=1, radius=.03, to=None, aim=None, spread=60, air=1):
    """Pack one lamp for the renderer: two ends of a capsule, its light, and the way it shines."""
    light = power*np.array(Surface(color).linear_rgb())
    middle = np.asarray(position,float) if to is None else (np.asarray(position,float)+to)/2
    way = (0,0,-1) if aim is None else np.asarray(aim,float)-middle
    way = np.asarray(way,float)/max(1e-9,np.linalg.norm(way))
    return ((*position,radius),(*(position if to is None else to),0),(*light,air),
            (*way,-1 if aim is None else np.cos(np.radians(spread)/2)))


@lru_cache(maxsize=None)
def _bulb(shape):
    return settle(geometry(dict(shape=shape)))


def bulb(position, color="#ffd2a0", power=1, radius=.03, to=None, **_):
    """The glowing thing itself: a mesh, its material, where it is and how it is turned."""
    a = np.asarray(position,float)
    along = np.asarray(position if to is None else to,float)-a
    long = float(np.linalg.norm(along))
    turn = np.eye(3)*radius
    if long > 1e-6:
        z = along/long
        x = np.cross([0,1,0] if abs(z[1]) < .9 else [1,0,0],z)
        x /= np.linalg.norm(x)
        turn = np.column_stack([2*x*radius,2*np.cross(z,x)*radius,along])
    return _bulb("cylinder" if long > 1e-6 else "sphere"),Surface(color,emission=min(12,.5+power)),a,turn


def lamps(p):
    return [glow(**{k:v[k] for k in v if k not in ("show","on")}) for v in p.get("lamps",{}).values()]


def placed(prop):
    """Where a thing stands, and its axes."""
    turn,at = joins.place(prop)
    return at,turn


def deed_frame(item):
    """The deed already includes the actor's position and heading. Apply the remaining placement about that origin."""
    x,y,z = item.get("rotation",(0,0,0))
    if not (x or y or "pivot" in item or np.any(np.asarray(item.get("scale",1))!=1)): return
    at,turn = placed(item)
    turn = turn@np.linalg.inv(rotate(z=z).astype(float))
    return turn,at-turn@item.get("position",(0,0,0))


def pose(data, time, *, weather=False):
    if not 0 <= time <= data["duration"]:
        raise Problem("at", f"Choose seconds from 0 to {data['duration']}")
    # Only copy the branches we animate. Large lists of actions and
    # speech keys belong to the immutable scene, not to a shutter sample.
    out = dict(data,light=dict(data.get("light",{})))
    if any(item.get("drop") for item in data["objects"].values()):
        out["objects"] = {k:dict(v) for k,v in data["objects"].items()}
    turns = []
    smooth = data.get("ease") == "smooth"
    for name, keys in data.get("tracks", {}).items():
        dest,src = out,data
        *parts, field = data.get("split",{}).get(name) or name.split(".", 3 if ".shapes." in name else -1)      # a face shape may have dots in its name
        for key in parts:
            old = src.get(key,{})
            if key not in dest or dest[key] is old:
                dest[key] = dict(old)
            dest,src = dest[key],old
        if isinstance(keys, ways.Track):
            position, turn = keys.both(time)
            dest[field] = position.tolist()
            if turn and parts[0] in ("objects", "groups"):
                turns.append((dest, turn))
        else:
            dest[field] = sample(keys, time, smooth)
    # A rotation track can come after the path. Add its turn only once both are known.
    for dest, turn in turns:
        x, y, z = dest.get("rotation", (0, 0, 0))
        dest["rotation"] = [x, y, z+turn]
    if not weather: return out
    value = out.get("world")
    local = {}
    shapes = {item["shape"] for item in out["objects"].values()}
    if value is None and "city" in shapes and (out["light"] or "place" not in shapes): out["light"] = outdoors(out["light"])      # a room from a picture has its own
    for item in out["objects"].values():
        if item["shape"]!="city": continue
        local.update({k:item[k] for k in ("wet","snow","people","bustle") if k in item})
        if isinstance(town:=item.get("town"),dict) and "years" in town: local["years"] = town["years"]
    if value is not None or local or "season" in out or {"time","like","wind"} & out["light"].keys():
        out["state"] = world(value,out["light"],out.get("season"),time,data.get("tracks"),local)
    return out


def direction(value, path):
    length = np.linalg.norm(value)
    if length < 1e-7:
        raise Problem(path, "Direction must have nonzero length")
    return value / length


def axes(data):
    view = data["camera"]
    return (np.subtract(view["eye"], view["target"]),
            np.array(data["light"].get("direction", Sun.direction)))


def closest(way, a, b):
    """Where a way comes closest to zero between two moments."""
    for _ in range(24):
        times = np.linspace(a, b, 9)
        spots = np.array([way(t) for t in times])
        far = np.linalg.norm(spots, axis=1)
        k = int(far.argmin())
        if far[k] > np.linalg.norm(np.diff(spots, axis=0), axis=1).max():      # farther off than it goes from one look to the next
            break
        a, b = times[max(k-1, 0)], times[min(k+1, 8)]
    return spots[k]


def check_axes(data):
    # Each interval is a line segment even with smooth timing. Detect a
    # camera passing through its target between keys, before scheduling a film.
    names = ("camera.eye", "camera.target", "light.direction")
    tracks = {k: v for k, v in data.get("tracks", {}).items() if k in names}
    data = dict(data, objects={}, tracks=tracks)
    by_way = any(isinstance(v, ways.Track) for v in tracks.values())
    times = sorted({0, data["duration"], *(t for v in tracks.values() for t, _ in v)})
    ends = [axes(pose(data, t)) for t in times]
    for a, b, *pair in zip(times, times[1:], ends, ends[1:]):
        for i, (field, x, y) in enumerate(zip(("camera.eye", "light.direction"), *pair)):
            if not i and "fly" in data["camera"]:
                continue
            d = y-x
            if data.get("ease") == "smooth" and field == "camera.eye" and all(k in tracks for k in names[:2]):
                # Different key times give a cubic relative trajectory. Check
                # its stationary distances as well as both ends.
                samples = [axes(pose(data, a + f*(b-a)))[0] for f in (0, 1/3, 2/3, 1)]
                co = np.polynomial.polynomial.polyfit([0, 1/3, 2/3, 1], samples, 3)
                poly = sum(np.polynomial.Polynomial(c)**2 for c in co.T)
                near = min((np.polynomial.polynomial.polyval(r.real, co) for r in (0, 1, *poly.deriv().roots())
                            if np.isreal(r) and 0 <= r.real <= 1), key=np.linalg.norm)
            else:
                near = x + np.clip(-np.dot(x, d)/max(1e-20, np.dot(d, d)), 0, 1)*d
            if by_way and np.linalg.norm(near) < np.linalg.norm(d):              # a way bends between two looks, so go by the way itself
                near = closest(lambda t: axes(pose(data, t))[i], a, b)
            direction(near, "$." + field)


def built_in_turn(objects):
    """The names of all objects in their order, but the ground of a town and what hangs on a house before those, whatever they are called."""
    turn, met = [], set()
    def add(key):
        if key in met: return
        met.add(key)
        if objects[key]["shape"] in ("city","building"):
            for k in re.findall(r'"(?:ground|object)": "(.*?)"',json.dumps(objects[key])):
                if k in objects: add(k)
        turn.append(key)
    for key in objects: add(key)
    return turn


class Shot:
    def __init__(self, data, ready=None, apart=(), *, defer=False, city_pixels=1080):
        self.city_pixels = city_pixels
        self.written, self.asking, self.spots, self.carriers = data, [], {}, {}
        self.data = data = check(data, self.where, apart)       # as it is drawn, with every group and copy laid out
        self.joined = any("on" in v or "pivot" in v for kind in ("objects","groups","lamps","views","volumes") for v in data.get(kind,{}).values()) or "on" in data["camera"]
        by_way = [v for v in data.get("tracks",{}).values() if isinstance(v,ways.Track)]
        if not by_way:
            self.check_views()
        self.meshes = {}
        self.sculptures = {}
        self.models = {}
        self.places = {}
        self.cities,self.buildings,self.cars,self.crowds = {},{},{},{}
        self.routes,self.deeds,self.sites = {},[],{}
        self.triangles = surveyed = 0
        cache, cost, raised = {}, {}, {}
        sky = None
        opening,eye = None,data["camera"]
        if self.joined and any(o["shape"] in ("building","city") for o in data["objects"].values()):
            # Before meshes exist we can already place named frames. Joint views wait for stand().
            links = joins.links(data)
            named = set(ways.names(data)) | data.get("lamps",{}).keys()
            initial = joins.Frames({},links,posed=data)
            if all(v in named for v in initial.links.values()) and eye.get("on") in named | {None}:
                opening = initial
                if "on" in eye:
                    eye = dict(eye)
                    opening.find(eye.pop("on")).camera(eye)
        if any(item["shape"] == "plant" for item in data["objects"].values()):
            from .grow import plant, planted
            finish((), {key: planted(**{k:item[k] for k in (*PLANT,"height","seed") if k in item and k!="age"}) for key, item in data["objects"].items() if item["shape"] == "plant"})
        for key in built_in_turn(data["objects"]):
            item, before = data["objects"][key], self.triangles
            if item["shape"] == "land":
                from .land import land
                mesh = self.meshes[key] = land(item.get("land","alps"),seed=item.get("seed",0))
                self.triangles += triangle_count(mesh)
            elif item["shape"] == "plant":
                mesh = self.meshes[key] = plant(**{k:item[k] for k in (*PLANT,"height","seed") if k in item and k!="age"})
                self.triangles += triangle_count(mesh)
            elif item["shape"] in ("person","measured"):
                self.meshes[key] = None
                if {"do","rig"} & item.get("person",{}).keys(): self.deeds.append(key)
                elif item["shape"]=="person":
                    from .person import tall
                    from .locomotion import plan_route
                    item = data["objects"][key] = dict(item,person=tall(item.get("person",{}),item.get("seed",0)))
                    if route := plan_route(item["person"],f"objects.{key}.person"): self.routes[key] = route
            elif item["shape"] == "crowd":
                first = pose(data,0,weather=True)
                self.meshes[key] = self.crowds[key] = self.company(key,item,first.get("state"),first.get("state",first["light"]).get("wind",(0,0)))
            elif item["shape"] == "figure":
                from .figures import load
                self.meshes[key] = load(item["figure"])
                self.meshes[key].mover.at(item.get("do"), 0)
            elif item["shape"] == "sculpture":
                from .sculpture import load
                self.sculptures[key] = (ready or {}).get(item["sculpture"]) or load(item["sculpture"])
                made = self.sculptures[key]
                self.meshes[key] = made.meshes[made.main]
                try:
                    poses = item.get("pose")
                    for q in poses if isinstance(poses,list) else [{"pose":poses}]:
                        made.at(0, item.get("do"), q["pose"], item.get("life"), face=self.said(key), shapes=item.get("shapes"))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.shapely(key, lambda name: made.shapes.named(name))
            elif item["shape"] == "model":
                from .models import load
                if "model" not in item:
                    raise Problem(f"$.objects.{key}.model", "Name a model brought in with ./run.sh agent bring FILE.glb")
                made = self.models[key] = load(item["model"])
                self.meshes[key] = list(made.meshes.values())[0]
                try:
                    made.at(0, item.get("clip"), item.get("shapes"), item.get("pose"))
                except (ValueError, TypeError) as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.shapely(key, lambda name: made.at(0, "none", {name:0}))
            elif item["shape"] == "place":
                from .places import load
                made = self.places[key] = load(item["place"])
                try:
                    mine = made.parts(item.get("only"), item.get("without",()))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                if not mine:
                    raise Problem(f"$.objects.{key}.without", "Leave something of it in")
                self.meshes[key] = made.solids[mine[0]["name"],"shut" if mine[0].get("eye") else ""]
            elif item["shape"] == "text":
                from .letters import FONT, face, solid
                try:
                    face(item.get("font",FONT))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}.font", str(e)) from None
                try:
                    mesh = self.meshes[key] = solid(item["text"], **{k:item[k] for k in ("font","depth","bevel","align","spacing","line") if k in item})
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.triangles += triangle_count(mesh)
            elif item["shape"] == "picture":
                from .pictures import panel, playing
                look = data["materials"][item["material"]]
                try:
                    mesh = self.meshes[key] = panel(playing(item["picture"],0), **{k:item[k] for k in ("width","height","corner","depth") if k in item},
                                                    **{k:look[k] for k in ("roughness","metallic") if k in look})
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.triangles += triangle_count(mesh)
            elif item["shape"]=="car":
                from .traffic import motor
                self.cars[key] = list(data["objects"]).index(key)
                mesh = self.meshes[key] = motor(item.get("kind","car"),.22)[1]
                self.triangles += triangle_count(mesh)
            elif item["shape"]=="building" or item["shape"]=="city" and CITY.keys() & item.keys():
                from .urban import city, tower, terrain
                make,fields = (tower,("height","width","depth","style","color","sign","stack")) if item["shape"]=="building" else (city,CITY)
                try:
                    opts = {k:item[k] for k in ("seed",*fields) if k in item and k not in ("people","bustle")}
                    town = item.get("town")
                    opts["lens"] = self.outlook(key,data,eye,{},city_pixels,opening)
                    if make is city and (ground:=terrain(town,self.meshes)):
                        site = data["objects"].get(ground,{})
                        if not hasattr(self.meshes.get(ground),"positions"):
                            raise ValueError("Add a named ground mesh before the town")
                        turn = rotate(*item.get("rotation",())).T
                        offset = turn @ np.subtract(site.get("position",[0]*3),item.get("position",[0]*3))
                        matrix = turn @ rotate(*site.get("rotation",()))*np.asarray(site.get("scale",1))
                        opts["ground"] = self.meshes[ground],tuple(offset),tuple(matrix.ravel()),site.get("shape")=="terrain"
                    opts["models"] = tuple((k,m,data["materials"].get(data["objects"].get(k,{}).get("material"),{}).get("color","#ffffff")) for k,m in self.meshes.items())
                    if sky is None:
                        keys = {k:v for k,v in data.get("tracks",{}).items() if k.startswith(("world.","light."))}
                        sky = pose(dict(data,tracks=keys),0,weather=True)
                    state = sky.get("state")
                    if make is city:
                        opts["state"] = state
                    elif state and not (isinstance(opts.get("style"),dict) and "hour" in opts["style"]):
                        opts["hour"] = int(state["hour"])
                    mesh = self.meshes[key] = make(**opts)
                except ValueError as e:
                    raise Problem(f"$.objects.{key}",str(e)) from None
                if make is city:
                    if mesh.land: self.meshes[ground] = mesh.land
                    self.cities[key] = list(data["objects"]).index(key),opts
                    self.triangles += mesh.cost
                else:
                    self.buildings[key] = opts
                    raised[key] = mesh                       # only written down yet
            else:
                signature = (item["shape"],item.get("seed"),item.get("count"),item.get("tube"),
                             repr(item.get("splashes")))
                if signature not in cache:
                    cache[signature] = settle(geometry(item))
                mesh = self.meshes[key] = cache[signature]
                self.triangles += len(getattr(mesh,"corners",mesh.normals))//3
            if item["shape"] in ("land","plant","city"): surveyed += self.triangles-before  # as fine as the lens can see, whatever their size
            if self.triangles-surveyed > 750000:
                raise Problem("$.objects." + key, "Reduce the scene to 750,000 triangles or fewer")
            cost[key] = self.triangles-before
        try: finish([],raised)                               # all buildings together, on all cores
        except ValueError:
            for key,mesh in raised.items():
                try: mesh.made()
                except ValueError as e: raise Problem(f"$.objects.{key}",str(e)) from None
            raise
        for key,mesh in raised.items():
            self.meshes[key],cost[key] = mesh,triangle_count(mesh)
            self.triangles += cost[key]
            if self.triangles-surveyed>750000: raise Problem("$.objects."+key,"Reduce the scene to 750,000 triangles or fewer")
        self.meshes = {key:self.meshes[key] for key in data["objects"]}
        # A figure that walks and then turns stays where it walked to.
        turns = {k:data.get("tracks",{}).get(f"objects.{k}.rotation") for k in data["objects"]}
        self.headings = {k:(lambda t, keys=keys: sample(keys,t,data.get("ease")=="smooth")[2]) for k,keys in turns.items() if keys}
        brought = [m for k,m in self.meshes.items() if data["objects"][k]["shape"]=="figure"]
        several = len(brought)>1 or any(isinstance(link,tuple) for k in self.meshes if data["objects"][k]["shape"]=="figure" for link in data.get("layout",{}).get(k,()))
        times = lambda k: int(np.prod([len(link[0]) for link in data.get("layout",{}).get(k,()) if isinstance(link,tuple)],dtype=int)) if FINE[0]!=FINE[1] else 1      # Linux lays out every copy
        self.coarse = sum(len(m.skins[0]["f"])*times(k) for k,m in self.meshes.items() if data["objects"][k]["shape"]=="figure")>FINE[several]
        self.triangles += sum(len(m.skins[self.coarse]["f"]) for m in brought)
        self.triangles += sum(m.triangles for m in self.sculptures.values())+sum(m.triangles for m in self.models.values())+sum(m.triangles for m in self.places.values())
        for key in data.get("layout",{}).keys() & cost.keys():
            made = self.sculptures.get(key) or self.models.get(key)
            many = np.prod([len(link[0]) for link in data["layout"][key] if isinstance(link,tuple)], dtype=int)
            self.triangles += int(many-1)*(made.triangles if made else len(self.meshes[key].skins[self.coarse]["f"]) if data["objects"][key]["shape"]=="figure" else cost[key])
        self.pieces,self.actions = {},{}
        if any("build" in v or "break" in v for group in ("objects","groups") for v in data.get(group,{}).values()):
            from .pieces import actions
            self.actions = actions(data)
        self.hands,self.targets = set(),{}
        if self.deeds: self.dependants()
        self.drops = dynamics.prepare(data,self.meshes,self.actions)
        if by_way:
            for keys in by_way:
                keys.fill()
            self.check_views()
        # The sampled route is fixed once the ways have been filled. Keep segment
        # lengths so each shutter sample only measures the last partial segment.
        self.car_paths = {}
        for key in self.cars:
            if keys := data.get("tracks", {}).get(f"objects.{key}.position"):
                times, path = zip(*keys)
                lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
                self.car_paths[key] = times, path, lengths
        moving = any(made.bones and (data["objects"][k].get("do") or isinstance(data["objects"][k].get("pose"),list) or data["objects"][k].get("life",made.living) or self.said(k))
                     for k,made in self.sculptures.items()) or any(
                         made.moving and data["objects"][k].get("clip") != "none" for k,made in self.models.items())
        moving = moving or any(made.moving and data["objects"][k].get("life",1) for k,made in self.places.items())
        moving = moving or any(made.bones for made in self.sculptures.values()) and (any(data.get("light",{}).get("wind",())) or "light.wind" in data.get("tracks",{}))
        self.blows = [(k,f"{data.get('paths',{}).get(k,'$.objects.'+k)}.blows[{i}]",blow) for k,v in data["objects"].items() for i,blow in enumerate(v.get("blows",()))]
        self.covers = [([k for k in self.meshes if k==key or k.startswith(key+".")],v["cover"])
                       for group in ("objects","groups") for key,v in data.get(group,{}).items() if "cover" in v]
        self.covers += [([],dict(on=k,ground=v["ground"])) for k,v in data["objects"].items() if "ground" in v]
        moving = moving or "world" in data or self.covers or any(k in data for k in ("volumes","water","weather")) or any(v["shape"] in ("plant","land") for v in data["objects"].values())
        changing_light = any(k.startswith("light.") for k in data.get("tracks",{}))
        moving = moving or self.buildings and (changing_light or data.get("cuts") or "fly" in data["camera"] or
                  any(k.startswith("camera.") for k in data.get("tracks",{})) or any(self.meshes[k].moving for k in self.buildings))
        self.has_faces = any(v["shape"] in ("person","measured") and "rig" not in v.get("person",{}) for v in data["objects"].values())
        self.static = (not self.joined and not self.crowds and not self.cities and not self.cars and not self.actions and not self.drops and not self.blows and not moving and all(item["shape"] not in ("person","measured","figure","sparks",*dynamics.SHAPES[1:]) and not movie(item.get("picture"))
                       for item in data["objects"].values()) and not any(
                       key.startswith(("world.","objects.","groups.","materials.","light.direction","lamps.")) for key in data.get("tracks",{})))
        self.has_focus = (any(view.get("focus") for view in [data["camera"],*data.get("views",{}).values()])
                          or any(k.endswith(".focus") for k in data.get("tracks",{})))
        self.words = {path:view["focus"] for path,view in [("camera",data["camera"]),*((f"views.{k}",v) for k,v in data.get("views",{}).items())] if isinstance(view.get("focus"),str)}
        self.soft = bool(self.words) and not any(k.endswith(".focus") for k in data.get("tracks",{}))
        for key,item in data["objects"].items():
            if isinstance(item.get("splashes"),str):
                from .environment import Weather
                from .feet import splashes
                self.meshes[key] = Weather(dict(item,splashes=splashes(self,key,item["splashes"])))
        if not defer:
            self.direct(None)

    def direct(self,height,check=None):
        self.piece_detail = height
        data = self.data
        views = {"camera": data["camera"], **data.get("views", {})}
        marks = [p for v in views.values() if "fly" in v for p in [*v["fly"].get("via",()),v["fly"]["to"]]]
        if marks:
            self.data = dict(data,flight_eyes=marks)
        self.crowd_views = None
        if self.crowds and len(views)==1 and not marks and all(k.startswith("camera.") for k in data.get("tracks",{})):
            times = np.linspace(0,data["duration"],2+int(4*data["duration"]))
            self.crowd_views = [(t,self.view_at(pose(data,t),t)) for t in times] if self.joined else [(t,pose(data,t)["camera"]) for t in times]
        self.flights = {}
        for name, view in views.items():
            if "fly" in view:
                from .flight import through
                self.flights[name] = through(self, name, view, check)
        if self.flights:
            self.data = dict(data, flight_eyes=np.vstack([f.eyes for f in self.flights.values()]))
        if self.covers or any(hasattr(m,"grove") and any(m.plants) or hasattr(m,"rule") for m in self.meshes.values()):
            times = sorted({*np.linspace(0,data["duration"],2+int(2*data["duration"])),*(t for t,_ in data.get("tracks",{}).get("camera.eye",()))})
            if self.flights: self.sites["route"] = tuple(map(tuple,self.data["flight_eyes"]))
            elif self.joined: self.sites["route"] = tuple(tuple(self.view_at(pose(data,t),t)["eye"]) for t in times)
            else: self.sites["route"] = tuple(tuple(pose(data,t)["camera"]["eye"]) for t in times)
        if self.words:
            self.attention = Attention(data)
            scene, camera = self.frame(0, still=bool(check), check=check)
            for path,word in self.words.items():
                sharp(self,scene,camera,word,0,f"$.{path}.focus")  # a wrong name is told at once

    def check_views(self):
        data = self.data
        check_axes(data)
        for name,view in data.get("views",{}).items():
            prefix = f"views.{name}."
            tracks = {"camera."+k[len(prefix):]:v for k,v in data.get("tracks",{}).items()
                      if k.startswith(prefix)}
            check_axes(dict(data,camera=view,tracks=tracks))

    def __reduce__(self):
        # What direct() found out goes along, so nobody plans the same flights again or draws at another detail.
        return opened, (self.written, self.data["duration"], {k: v for k, v in self.sites.items() if k in ("route", "passage")},
                        {k: v for k, v in vars(self).items() if k in ("piece_detail", "picture_height", "picture_aspect", "flights", "crowd_views", "attention", "city_pixels")}, self.data.get("flight_eyes"))

    def interval(self, time):
        cuts = self.data.get("cuts")
        if not cuts:
            return "camera", 0., self.data["duration"]
        # The instant of a cut belongs to the incoming view.
        i = bisect_right(cuts, time, key=CUT_TIME)
        hi = math.nextafter(cuts[i]["at"], -math.inf) if i < len(cuts) else self.data["duration"]
        if not i:
            return "camera", 0., hi
        return cuts[i-1]["view"], cuts[i-1]["at"], hi

    def look(self, time):
        """Where the camera is, and each town, without the scene."""
        p = pose(self.data, time)
        if self.joined:
            dynamics.apply_drops(self.drops,p,time)
            frames = self.frames(p,time)
            return self.view_at(p,time,frames=frames)["eye"],{k:(f.T[0],f.R[0]) for k in self.cities for f in [frames.origin(k)]}
        return self.view_at(p,time)["eye"],{k:placed(p["objects"][k]) for k in self.cities}

    def view_at(self,p,time,raw=False,view=None,*,local=False,frames=None):
        if view is None: view = self.interval(time)[0]
        camera = dict(p["camera"] if view=="camera" else p["views"][view])
        if camera.pop("fly", None) and not raw:
            turn = camera.get("roll", 0)
            camera.pop("on",None)                    # the flight was planned in world metres
            camera.update(self.flights[view](time))
            camera["roll"] += turn
        if not local and "on" in camera:
            (frames or self.sample(time)).find(camera.pop("on")).camera(camera)
        return camera

    def frame(self, time, frozen=None, raw=False, still=False, *, check=None):
        """The scene and the camera at a time. With `still` only the camera counts, and what is only written down is not made."""
        p = pose(self.data, time, weather=True)
        dynamics.apply_drops(self.drops,p,time)
        light = p["light"]
        inside = next((k for k in self.places if (only := p["objects"][k].get("only")) is None or "room" in np.atleast_1d(only)), None)
        scene = Scene(surface_time=time)
        from .lens import detail
        scene.faces = detail(self,time,still or raw)
        scene.aspect = getattr(self,"picture_aspect",16/9)
        scene.still = still
        if check:
            scene.check = check
            check.actions(self.actions, self.told(), self.covers)
            for name, item in p["objects"].items():
                if item["shape"] == "person":
                    check.person(name, item.get("person", {}), item.get("seed", 0))
                elif item["shape"] == "measured":
                    check.actors.add(name)
                    check.moves(item.get("goal"))
                check.moves(item.get("do",item.get("clip")))
        if not still and not raw:
            from .lens import passage
            scene.passage = partial(passage, self)
        if inside:
            told = self.places[inside].sunlight
            inside = dict(told,direction=rotate(*p["objects"][inside].get("rotation",())) @ told["direction"])
        illuminate(scene,light,p.get("state"),inside)
        scene.outdoors = "world" in p
        wind = scene.wind
        scene.lamps = lamps(p)
        camera = self.view_at(p,time,raw,local=True)
        if look := self.data.get("look"): camera = dict(look)              # somebody looks around, and the film's own camera waits
        focus = camera.pop("focus",None)
        word = focus if isinstance(focus,str) else None
        scene.focus_m, scene.all_sharp = None if word else focus or None, focus is False
        breathing = 0 if word else camera.pop("breathing",0)
        camera.pop("breathing",None)
        if breathing:
            distance = scene.focus_m or np.linalg.norm(np.subtract(camera["eye"],camera["target"]))
            zoom = 1+breathing/max(.5,distance)
            camera["fov"] = math.degrees(2*math.atan(math.tan(math.radians(camera.get("fov",45))*.5)/zoom))
        if not self.data.get("cuts"): scene.plant_eyes = self.sites.get("route")
        if frozen is not None:
            scene.objects = frozen.objects
            scene.glows = getattr(frozen,"glows",())
            scene._static_token = frozen._static_token
        else:
            self.stand(scene, p, time, wind, camera=camera)
            if any(k in p for k in ("volumes","water","weather")):
                from .nature import apply_json
                apply_json(scene, p, time)
            if check:
                finish(scene.objects, {})
                return self.focused(scene, whole_view(scene, self.lens(camera), automatic="near" not in camera), word, time)
            if still: return scene,self.lens(camera)
            if self.covers or any(getattr(o.material,"made",None) for o in scene.objects):
                from .grow import cover
                cover(scene,self.meshes,self.covers,self.sites,camera["eye"],camera.get("fov",45),getattr(self,"piece_detail",None),self,self.sample)
        if self.actions or self.drops or self.blows:
            from . import marks
            from .pieces import apply
            owners = [*self.meshes, *(o.owner for o in scene.objects[len(self.meshes):])]
            for o,name in zip(scene.objects,owners):
                o.owner = name
            scene.actions = {k:([i for i,name in enumerate(owners) if name in keys],spec) for k,(keys,spec) in self.actions.items()}
            if not raw:
                marks.apply(self,scene,self.told())
                apply(self,scene,self.lens(camera))
        if raw:
            return scene,self.lens(camera)
        return self.focused(scene, whole_view(scene, self.lens(camera), automatic="near" not in camera), word, time)

    def told(self):
        """What strikes in this shot, and how much of a mark each thing takes."""
        from .marks import Told
        return Told({k:(d,self.data["objects"][k]["drop"]["support"]) for k,d in self.drops.items()},self.blows,
                    lambda name: float(self.data["objects"].get(name,{}).get("marks",self.data.get("marks",1))))

    def air(self, key, time, wind):
        """The wind as a figure feels it, in its own frame, and what tells where the scene carries it and, as `carry.wind`, what it feels at any time."""
        changes = {k:v for k,v in self.data.get("tracks",{}).items() if k in ("light.wind","world.wind","world.like")}
        if key not in self.carriers:
            carry = self.carriers[key] = ways.carrier(self,key)
            def blows(t):
                if not changes: return wind
                p = pose(dict(self.data,objects={},tracks=changes),min(t,self.data["duration"]),weather=True)
                return p.get("state",p["light"]).get("wind",[0.,0.])
            carry.wind = lambda t: np.linalg.solve(carry(t)[0],[*blows(t),0.])
        carry = self.carriers[key]
        if keys := self.data.get("tracks",{}).get("light.wind") or self.data.get("tracks",{}).get("world.wind"):
            from .bones import blown
            wind = blown(lambda t: sample(keys,t,self.data.get("ease")=="smooth"),time)
        return np.linalg.solve(carry(time)[0],[*wind,0.]) if any(wind) else None, carry if carry.moves or changes else None

    def shapely(self, key, find):
        """A face shape that moves has to be there as well."""
        for name in self.data.get("tracks",{}):
            if name.startswith(f"objects.{key}.shapes."):
                try:
                    find(name[len(f"objects.{key}.shapes."):])
                except ValueError as e:
                    raise Problem("$.tracks."+self.data.get("said",{}).get(name,name), str(e)) from None

    def said(self, key):
        """All that the face of a sculpture is asked for in this shot, in its object and in tracks."""
        face = dict(self.data["objects"][key].get("face",{}))
        for name, keys in self.data.get("tracks",{}).items():
            if name.startswith(f"objects.{key}.face."):
                face.setdefault(name.rsplit(".",1)[1], keys[0][1])
        return face or None

    def company(self, key, item, state, wind):
        """The people of a crowd, dressed for the weather."""
        from .crowd import company
        from .crew import once
        if state and state["temperature"]<9 and "cast" not in item: item = {"who":"winter",**item}
        return once(company,(json.dumps({k:v for k,v in item.items() if k not in ("shape","position","rotation","scale","casts_shadow","material")}),key,tuple(wind)))

    def outlook(self,key,p,camera,lenses,pixels,frames=None):
        """A shared mesh needs the detail of its nearest copy."""
        from .lens import view, projection, depth
        at,turn = placed(p["objects"][key])
        fov,aspect = camera.get("fov",45),getattr(self,"picture_aspect",16/9)
        ahead = np.subtract(camera["target"],camera["eye"])
        if frames:
            own = frames.origin(key)
            turns,places = own.R,own.T
        elif key in self.data.get("layout",{}):
            R,T = ways.frames(self.data,key,p)
            turns,places = R@turn,R@at+T
        else: turns,places = turn[None],np.asarray(at)[None]
        i = (depth(places-camera["eye"],projection(ahead,fov,aspect))/np.linalg.norm(turns,ord=2,axis=(1,2))).argmin()
        at,turn = places[i],turns[i]
        eye = np.linalg.solve(turn,np.subtract(camera["eye"],at))
        return view(lenses,key,eye,fov,pixels,projection(ahead,fov,aspect,turn))

    def sample(self,time,tracks=None):
        """Resolve a question about a frame without dressing the rest of the cast."""
        data = self.data if tracks is None else dict(self.data,tracks=tracks)
        p = pose(data,time,weather=True)
        dynamics.apply_drops(self.drops,p,time)
        return self.frames(p,time)

    def dependants(self):
        from .act import deeds,handles
        items = self.data["objects"]
        for who in self.deeds:
            self.targets[who] = handles(deeds(items[who]["person"],items))
            self.hands.update(self.targets[who][0])

    def frames(self,p,time):
        # Most questions need only placements. Make a body only for a moving root or a joint.
        def make(frames,key):
            wind = p.get("state",p["light"]).get("wind",(0,0))
            return self.stand(quiet(),p,time,wind,key,{},frames)
        return joins.Frames({},joins.links(p),posed=p,make=make,time=time,moving=self.hands)

    def cast(self,t,posed=None):
        """Only the tracks. A prop may be asked for while a track that follows it is being made."""
        from types import SimpleNamespace
        from .act import Props
        items = (posed or self.data)["objects"]
        def raw(k):
            item = items[k] if posed else ways.standing(self.data,"objects",k,t)
            if not posed and k in self.drops: item["position"] = self.drops[k].state(t)[0]
            at,M = placed(item)
            mesh = self.meshes[k]
            if k in self.models and k in self.hands:
                from .model import vertices
                from ashen_core import Mesh
                parts,_ = self.models[k].at(t,item.get("clip"),item.get("shapes"),item.get("pose"))
                # Find the grip in model coordinates, before the actor moves the root.
                points = [vertices(m,slice(None,None,1))@a[:3,:3].T+a[:3,3] for _,m,a in parts]
                mesh = Mesh.__new__(Mesh)
                mesh.positions = np.concatenate(points)
                mesh.corners = np.concatenate([m.corners+i for (_,m,_),i in zip(parts,np.cumsum([0,*map(len,points)]))])
            return SimpleNamespace(mesh=mesh,position=at,transform=M,sites=item.get("sites",{}))
        def person(k):
            item = items[k]
            if not posed:
                tracks = {path:v for path,v in self.data.get("tracks",{}).items() if path.startswith(f"objects.{k}.")}
                if tracks: item = pose(dict(self.data,objects={k:item},tracks=tracks),t)["objects"][k]
            return item["person"],item.get("seed",0),item.get("position",[0,0,0]),item.get("rotation",[0,0,0])[2]
        props = Props(items,raw)
        props.spaces = {k:frame for k in self.targets if (frame:=deed_frame(items[k] if posed else ways.standing(self.data,"objects",k,t)))}
        return props,Props(self.targets,person)

    def stand(self, scene, p, time, wind, only=None, camera=None, query=None):
        """Put everything into a scene as it is posed at a moment, or only one thing."""
        from .act import Shown
        looks = p["materials"]
        if query:
            name = p["objects"][only].get("material")
            looks = {name:looks[name]} if name in looks else {}
        materials = {k: Surface(**({"roughness":.55} | m if "made" in m else m)) for k, m in looks.items()}
        def transform(name): return placed(p["objects"][name])
        if camera is None: camera = dict(p["camera"])
        frames = self.frames(p,time) if self.joined and not only else None
        if frames and "on" in camera: frames.find(camera.pop("on")).camera(camera)
        scene.pixels = getattr(self,"picture_height",None) or getattr(self,"piece_detail",None) or self.city_pixels
        fine = getattr(scene,"faces",())
        def breeze(key):
            if frames and not still and frames.parent(key) is not joins.WORLD:
                from .movement import ride
                return ride(time,wind,ways.carrier(self,key),rotate(*p["objects"][key].get("rotation",())),key in self.deeds)
            return wind,0.
        def actor_lens(key,pos):
            if not camera: return
            eye = frames.parent(key).eye(camera["eye"],transform(key)[0]) if frames else np.subtract(camera["eye"],pos)
            return eye,scene.pixels,camera.get("fov",45)
        lenses = self.sites.setdefault("lenses",{})
        if self.buildings and not query:
            # As fine as the lens sees it, and open or shut as the hour says.
            from .urban import tower
            raised = {}
            for key,opts in self.buildings.items():
                if only and key!=only: continue
                new = {} if only else dict(lens=self.outlook(key,p,camera,lenses,scene.pixels,frames))
                if opts.get("hour") is not None and p.get("state"): new["hour"] = int(p["state"]["hour"])
                if any(opts[k]!=v for k,v in new.items()):
                    opts.update(new)
                    raised[key] = tower(**opts)
            if raised:
                finish([],raised)
                self.meshes.update(raised)
        if self.cities and not only and not query:
            from .urban import city, terrain
            for key,(_,opts) in self.cities.items():
                item = p["objects"][key]
                lens = self.outlook(key,p,camera,lenses,scene.pixels,frames)
                town = item.get("town")
                rows = scene.passage(key) if hasattr(scene,"passage") else None
                if lens!=opts["lens"] or town!=opts.get("town") or p.get("state")!=opts["state"] or rows is not None and rows is not opts.get("passage"):
                    opts.update(lens=lens,town=town,state=p.get("state"))
                    if rows is not None: opts["passage"] = rows
                    mesh = self.meshes[key] = city(**opts)
                    if mesh.land: self.meshes[terrain(town,{k:m for k,m,_ in opts["models"]})] = mesh.land
        shaped, modeled, shown, groups = {}, {}, {}, []
        roots = {}
        still = getattr(scene,"still",False)
        def past(key): return None if still else (Shown(self),key)
        actors,props = {},{}
        def dressed(item):
            opts = item.get("person",{})
            if "rig" not in opts and p.get("state",{}).get("temperature",20)<9:
                return {"coat":.92,**opts}
            return opts
        deeds = self.deeds if not only else [only] if only in self.deeds else ()
        if deeds or only in self.hands:
            from .act import acted,Hands,together
            from .lens import hold
            company = Hands()
            props,players = self.cast(time,None if only else p)
            if only in self.hands or any(self.targets[k][1] for k in deeds):
                together(self,time,props,players,company,getattr(scene,"check",None),only)
                if only not in self.deeds: company.apply(props,time,[only] if only else None)
        for name in deeds:
            entry = p["objects"][name]
            pos = entry.get("position",[0,0,0])
            lens = name in fine
            if "rig" in entry["person"]:
                lens = actor_lens(name,pos)
                if lens: lens = hold(lenses,("actor",name),lens[0],lens[2],lens[1])
            actors[name] = acted(past(name),time,dressed(entry),entry.get("seed",0),materials.get(entry.get("material"),Surface("#286776")).color,
                                 pos,entry.get("rotation",[0,0,0])[2],props,lens,breeze(name)[0],getattr(scene,"check",None),(self,name),company)
        def target(name):
            if name not in p["objects"]: raise Problem("toward",f"No object called {name}")
            return ways.whereabouts(self,name,time,frames) if frames else self.where(name,time)
        def drawing(key,item):
            mesh,(at,turn) = self.meshes[key],transform(key)
            if frames:
                outer = frames.parent(key)
                R,T = outer.R,outer.T
            else: R,T = ways.frames(self.data,key,p)
            if state:=p.get("state"): mesh = self.company(key,item,state,wind)
            return mesh.drawing(time,key,camera["eye"],R @ turn,R @ at+T,target,item.get("casts_shadow",True),fov=camera.get("fov",45),pixels=scene.pixels,aim=camera["target"],lens=getattr(self,"crowd_views",None),check=getattr(scene,"check",None))
        items = p["objects"] if only is None else {only:p["objects"][only]}
        if self.crowds and (not only or only in self.crowds):
            from .crowd import at_once
            crowds = iter(at_once(drawing(k,v) for k,v in items.items() if k in self.crowds))
        for key, item in items.items():
            mesh = self.meshes[key]
            if key in self.crowds:
                first,*rest = next(crowds)
                if only is not None: return first
                scene.objects.append(first)
                groups.extend(rest)
                continue
            if isinstance(mesh, Sparks):
                mesh = mesh.at(time)
            if item["shape"] == "figure":
                mesh = mesh.mesh(item.get("pose"),time,item.get("life",1),item.get("lit",False),item.get("do"),self.coarse,self.headings.get(key),*self.air(key,time,wind),**({"face":item["face"]} if item.get("face") else {}))
            if item["shape"] == "sculpture":
                made = self.sculptures[key]
                parts, places = made.at(time,item.get("do"),item.get("pose"),item.get("life"),self.headings.get(key),*self.air(key,time,wind),face=item.get("face"),shapes=item.get("shapes"))
                mesh = parts[made.main]
            if item["shape"] in dynamics.SHAPES:
                mesh = dynamics.animate(mesh,item,time,wind)
            if key in actors:
                mesh = actors[key]
            elif item["shape"] == "person":
                opts = dressed(item)
                from .person import built, later
                pos,turn,scale = item.get("position",[0,0,0]),rotate(*item.get("rotation",())),item.get("scale",1)
                holds = {}
                if opts.get("grasp"):
                    from .grasp import targets
                    holds = targets(opts["grasp"],time,transform,pos,turn,scale)
                ground = opts.get("ground")
                air,lag = breeze(key)
                make = partial(built,wind=air,turn_lag=lag,lens=key in fine,ground=(self.meshes[ground],*transform(ground)) if ground else None,position=pos,rotation=turn,scale=scale)
                dye = p["materials"].get(item.get("material"),{}).get("color","#286776")
                mesh = later(past(key),(make,None,time,item.get("seed",0),dye,opts,holds))
            if item["shape"] == "model":
                made = self.models[key]
                parts, nodes = made.at(time,item.get("clip"),item.get("shapes"),item.get("pose"))
                mesh = parts[made.main][1]
            if item["shape"] == "measured":
                dye = materials[item["material"]].color if "material" in item else "#355064"
                from .person import later, measured
                mesh = later(past(key),(partial(measured,lens=key in fine),None,time,item.get("physique","athlete"),item.get("goal"),dye))
                look = Surface("#ffffff")
            elif item["shape"] == "person":
                look = replace(materials.get(item.get("material"),Surface()),color="#ffffff")
            elif item["shape"] == "plant":
                from .grow import growing, plant
                if "season" in item and item["season"]!=mesh.rule[2].get("season"):
                    _,seed,row = mesh.rule
                    mesh = plant(row,seed=seed,season=item["season"])
                mesh = growing(mesh,item.get("age",1))
                look = materials.get(item.get("material"),Surface("#ffffff"))
                if "glow" in item: look = replace(look,emission=item["glow"])
            elif item["shape"]=="land":
                look = materials.get(item.get("material"))
                if not look or not look.matter: look = Surface(made=mesh.made,roughness=.7)
            else:
                look = materials[item["material"]]
            if item["shape"] == "place":
                made = self.places[key]
                shown[key] = made.at(time,item.get("life",1),item.get("only"),item.get("without",()),item.get("blinks"))
                (_, mesh, bright, shift), look = shown[key][0], None
                look = pictured(bright, item.get("life",1), mesh.takes)
            if item["shape"] == "model" and not look.matter:              # it brings its own colours
                look = Surface("#ffffff", emission=look.emission)
            if item["shape"] == "picture":
                from .pictures import panel, playing, shine
                shows = playing(item["picture"],time)
                if shows is not item["picture"] or f"materials.{item['material']}.roughness" in self.data.get("tracks",{}) or f"materials.{item['material']}.metallic" in self.data.get("tracks",{}):
                    mesh = panel(shows, **{k:item[k] for k in ("width","height","corner","depth") if k in item}, roughness=look.roughness, metallic=look.metallic)
                look = Surface(**shine(item.get("glow",0)))
            if key in self.cities or item["shape"]=="building":
                look = Surface("#ffffff")
            if key in self.cars:
                look = Surface(item.get("color","#f0a51e" if item.get("kind")=="taxi" else "#40546a"))
            if item["shape"] == "text":
                item = dict(item, scale=np.multiply(item.get("scale",1),item.get("size",1)))
            if item["shape"] in ("box","sphere","cylinder","ring"):
                look = one_piece(look, mesh, item.get("scale",1))
            instance = scene.add(mesh, look,
                                 **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
            instance.owner = key
            if item["shape"] in ("person","measured") and "rig" not in item.get("person",{}): instance.face_key = key
            if "sites" in item: instance.sites = item["sites"]
            if "pivot" in item: instance.position = joins.anchored(instance.position,instance.transform,item["pivot"])
            if getattr(props.get(key),"moving",False): instance.moving = True
            if getattr(props.get(key),"moved",False):
                instance.position,instance.transform = props[key].position,props[key].transform
            if item["shape"] in ("place","model") or key in actors: roots[key] = joins.drawn(instance)
            if item["shape"]=="terrain": instance.studio_primitive = ("terrain",None)
            if hasattr(mesh, "smoke"):                                    # it is mostly air, so it neither shades nor shows up solid in a mirror
                instance.casts_shadow = instance.traced = False
            if item["shape"] == "model":
                instance.part = parts[made.main][0]
                turn, at = instance.transform, instance.position
                modeled[key] = parts, turn, at, look, instance.casts_shadow
                instance.joints = {made.nodes[k]:turn @ nodes[k][:3,3]+at for k in (range(len(nodes)) if self.joined else made.bones)}
                instance.joint_axes = {k:turn@W[:3,:3] for k,W in zip(made.nodes,nodes)}
                instance.whole = np.concatenate([(m.positions if hasattr(m,"rest") else m.positions[::max(1,len(m.positions)//2000)]) @ M[:3,:3].T+M[:3,3] for _,m,M in parts]) @ turn.T+at
                instance.transform, instance.position = turn @ parts[made.main][2][:3,:3], turn @ parts[made.main][2][:3,3]+at
            if item["shape"] == "place":
                instance.part = shown[key][0][0]
                instance.joints = {k:instance.transform @ v+instance.position for k,v in self.places[key].joints(item.get("only")).items()}
                instance.position, instance.casts_shadow = instance.transform @ shift+instance.position, False
            if item["shape"] == "sculpture":
                instance.part = made.main
                shaped[key] = parts,instance
            if item["shape"] == "sculpture" and places:
                instance.joints = {k:instance.transform @ v+instance.position for k,v in places.items()}
                instance.joint_axes = {k:instance.transform@v for k,v in getattr(places,"frames",{}).items()}
            if item["shape"] == "sculpture" and len(parts) > 1:
                instance.whole = np.concatenate([m.positions if hasattr(m,"rest") else m.positions[::max(1,len(m.positions)//2000)] for m in parts.values()]) @ instance.transform.T+instance.position
            if item["shape"]=="person": instance.follows_body = True
            if key in actors:
                instance.material = Surface()
                from .person import acting
                instance.__class__,instance.known = Posed,acting
            elif item["shape"] == "person":
                from .person import rig
                instance.__class__,instance.known = Posed,rig
        if not still: finish(scene.objects,{})
        pool = not still and any(o["shape"]=="pool" for o in p["objects"].values())
        for (key,item),o in zip(items.items(),scene.objects):
            if key in actors:
                frame = deed_frame(item)
                o.transform,o.position = frame or (np.eye(3),np.zeros(3))
                # Grass reads the deed's prints in the parent frame. Keep the shared pose unplaced.
                if frame and not still and getattr(o.mesh,"prints",None):
                    o.mesh = copy(o.mesh)
                    o.mesh.prints = [o.position+o.transform@point for point in o.mesh.prints]
            if item["shape"] in ("figure","measured"):
                o.joints = {k:o.transform @ v+o.position for k,v in o.mesh.joints.items()}
                axes = o.mesh.frames if item["shape"]=="measured" else getattr(o.mesh.joints,"frames",{})
                o.joint_axes = {k:o.transform@v for k,v in axes.items()}
            if pool and item["shape"]=="person" and "rig" not in item.get("person",{}):
                dynamics.wet_shoes(o,p,lambda k: ways.frames(self.data,k,p),key)
            if only is not None and not query: return ways.put(o,*ways.frames(self.data,only,p))
            if getattr(o.mesh,"sea",None) is not None:
                scene.reflection_z = o.position[2]+o.transform[2,2]*o.mesh.sea
        for index, (key, lamp) in enumerate(() if query else p.get("lamps",{}).items()):
            if lamp.get("show"):
                mesh, look, at, turn = bulb(**lamp)
                one = scene.add(mesh,look,at,casts_shadow=False)
                one.owner = "lamp "+key                                  # whose it is, for all that comes after the objects. No object has a space in its name
                one.transform, one.traced = turn, False
                one.bulb = index
        for key,(parts,main) in shaped.items():
            for part,mesh in parts.items():
                if part != main.part:
                    one = replace(main,mesh=mesh)
                    one.owner,one.part = key,part
                    scene.objects.append(one)
        for key in modeled:
            made = self.models[key]
            # The main part already validated the placement and material. Keep
            # secondary parts in draw order without rebuilding the same rotation.
            parts, turn, at, look, shadow = modeled[key]
            for k, (part, mesh, M) in enumerate(parts):
                if k != made.main:
                    scene.objects.append(Instance(mesh, look, turn @ M[:3,3]+at, turn @ M[:3,:3], shadow))
                    scene.objects[-1].owner = key
                    scene.objects[-1].part = part
        for key in shown:
            item = p["objects"][key]
            for part, mesh, bright, shift in shown[key][1:]:
                one = scene.add(mesh, pictured(bright, item.get("life",1), mesh.takes), casts_shadow=False, **{k: item[k] for k in ("position","rotation","scale") if k in item})
                one.position, one.owner = one.transform @ shift+roots[key].T[0], key
                one.part = part
        if "layout" in self.data or self.joined or query:
            keys = [*items,*(o.owner for o in scene.objects[len(items):])]
            objects = dict(zip(items,scene.objects))
            parts = {}
            for k,o in zip(keys,scene.objects):
                if hasattr(o,"part"):
                    name = k+"."+o.part
                    parts[name],objects[name] = k,o
            if query:
                query.roots.update(roots)
                query.objects.update(objects)
                query.parts.update(parts)
                return objects[only]
            lamps = {i:v["on"] for i,v in enumerate(p.get("lamps",{}).values()) if "on" in v}
            if frames:
                frames.objects,frames.make = objects,None
                frames.roots.update(roots)
            else: frames = joins.Frames(objects,{},roots,p)
            frames.parts = parts
            scene.sources = [(v["on"],dict(kind={k:x for k,x in v.items() if k!="on"})) for v in p.get("volumes",{}).values() if "on" in v]
            frames.apply(scene,[None if k in self.crowds else k for k in keys],camera,lamps)

        scene.objects.extend(groups)
        if not still:
            for key,host in zip(p["objects"],scene.objects):
                if falls := getattr(host.mesh,"falls",None):
                    from .grow import places as placements
                    from .nature import add_falls
                    rows = placements(host)
                    add_falls(scene,time,falls,rows[:,:,:3],rows[:,:,3])
                if key not in self.cities and hasattr(host.mesh,"signs"):
                    from .urban import hang
                    hang(scene,host,time,key)
        if not getattr(scene,"check",None):
            for key,(i,_) in self.cities.items():
                from .urban import drive
                drive(scene,scene.objects[i],time,key,p["objects"][key].get("seed",0),camera["eye"],camera.get("fov",45),scene.pixels,camera["target"])
        if self.cars:
            from .traffic import wheel, reserve
            for key,i in self.cars.items():
                item = p["objects"][key]
                path, metres = [scene.objects[i].position], 0
                if key in self.car_paths:
                    times, path, lengths = self.car_paths[key]
                    k = max(0, bisect_left(times, time)-1)
                    at = item.get("position", [0, 0, 0])
                    metres = lengths[:k].sum()+np.linalg.norm(np.subtract(at, path[k]))
                rider = key if key in getattr(scene,"riding",()) else None
                wheel(scene,i,item.get("kind","car"),metres,path,camera["eye"],camera.get("fov",45),camera["target"],rider=rider)
            reserve(scene)

    def found(self, scene, name):
        """What a name stands for: one thing, or everything in a group."""
        own = ways.members(self.data, name)
        mine = [o for k, o in zip(self.meshes, scene.objects) if any(k == n or k.startswith(n+".") for n in own)]
        return mine[0] if name in self.meshes and len(mine) == 1 else Several(mine)

    def joints(self, name, one, detail, path):
        """The joints of a thing, sure to have this part of it."""
        own = getattr(one, "joints", None) or {}
        if not part(own, detail):
            parts = [k for k in ways.names(self.data) if k.startswith(name+".")]
            raise Problem(path, f"{name} is several things. Say whose {detail}, such as {parts[0]}.{detail}" if name in self.data.get("groups",{}) and parts
                          else f"{name} has copies. Say whose {detail} by its number, such as {name}.0.{detail}" if name in self.data.get("layout",{}) and not own
                          else lacks(name, own, detail))
        return own

    def where(self, name, t, *, on=None):
        """Where something is at a moment, for whatever goes with it: a thing, or a part of somebody such as hero.head."""
        if on:
            root, _ = ways.under(on, ways.names(self.data)+list(self.data.get("lamps", {})))
            frame = self.sample(t, self.near(root)).find(on)
            return frame.eye(self.where(name, t))
        whole, detail = ways.under(name, ways.names(self.data))
        moved = whole in self.hands
        if not detail and not moved:
            return ways.whereabouts(self, name, t)
        if (name,t) not in self.spots:
            if whole in self.asking:
                raise Problem("$.tracks", " follows ".join([*self.asking[self.asking.index(whole):],whole])+". Give one of them keys of its own")
            many = ways.members(self.data, whole)
            self.asking.append(whole)
            try:
                if moved:
                    self.spots[name,t] = self.sample(t,self.near(whole)).find(name).T.mean(0)
                else:
                    one = self.alone(whole,t) if many == [whole] and whole in self.meshes else None
                    self.spots[name,t] = point(self.joints(whole,one,detail,"$.tracks"),detail)
            finally:
                self.asking.pop()
        return self.spots[name,t]

    def near(self,name):
        """Only tracks upstream of a target. Another track may itself be following it."""
        keys,more = set(),[name]
        while more:
            key = more.pop()
            if key in keys: continue
            keys.add(key)
            item = self.data["objects"].get(key,self.data.get("groups",{}).get(key,self.data.get("lamps",{}).get(key,{})))
            if "on" in item:
                root,_ = ways.under(item["on"],ways.names(self.data)+list(self.data.get("lamps",{})))
                more.extend(ways.members(self.data,root) or [root])
            more.extend(k for k in self.data.get("layout",{}).get(key,()) if isinstance(k,str))
            person = item.get("person",{})
            if "ground" in person: more.append(person["ground"])
            more.extend(g["prop"] for g in person.get("grasp",()))
        near = ("world.","light.wind",*(f"{kind}.{k}." for kind in ("groups","objects","lamps") for k in keys))
        return {k:v for k,v in self.data.get("tracks",{}).items() if k.startswith(near)}

    def alone(self, name, t):
        """One thing at a moment, with what it stands on and holds posed around it. It tells where its joints are, not how its clothes fall."""
        tracks = self.near(name)
        if self.joined:
            frames = self.sample(t,tracks)
            return frames.parent(name).put(frames.object(name))
        p = pose(dict(self.data,tracks=tracks),t,weather=True)
        dynamics.apply_drops(self.drops,p,t)
        return self.stand(quiet(),p,t,p.get("state",p["light"]).get("wind",[0.,0.]),name)

    def moment(self, who, t):
        """Somebody at another time, only written down, and the wind."""
        if self.joined:
            frames = self.sample(t,self.near(who))
            p = frames.posed
            return {who:frames.parent(who).first(frames.object(who))},p.get("state",p["light"]).get("wind",[0.,0.])
        p = pose(self.data,t,weather=True)
        dynamics.apply_drops(self.drops,p,t)
        wind = p.get("state",p["light"]).get("wind",[0.,0.])
        return {who:self.stand(quiet(),p,t,wind,who)},wind

    def focused(self, scene, camera, word, time):
        if word:
            scene.focused_on = word
            scene.focus_m, scene.aperture_mm = sharp(self,scene,camera,word,time)
        return scene, camera

    def lens(self, camera):
        """Start with the target. Once everything stands, whole_view sees what comes closer."""
        view = Camera.aimed(**camera)
        if self.places:
            view = replace(view, near=camera.get("near",min(.03,view.near)), far=max(250.,6*max(m.room.far for m in self.places.values())))
        return view


def quiet():
    scene = Scene()
    scene.still = True
    return scene


_corners = WeakKeyDictionary()


def crate(low, high):
    """The eight corners of a box."""
    return np.array(list(product(*zip(low, high))), float)


def corners(mesh):
    """The eight corners of the box a mesh fills."""
    if mesh in _corners:
        return _corners[mesh]
    if (ends := getattr(mesh, "ends", None)) is not None: return crate(*ends)
    p = mesh.positions
    box = crate(p.min(0), p.max(0))
    if not p.flags.writeable:                                              # it stays as it is
        _corners[mesh] = box
    return box


def opened(written, duration, sites, known, eyes):
    """A shot as it is, in another process."""
    shot = Shot(written, defer=True, city_pixels=known.get("city_pixels",1080))
    shot.data["duration"] = duration
    if eyes is not None: shot.data = dict(shot.data, flight_eyes=eyes)
    vars(shot).update(known)
    shot.sites.update(sites)
    return shot


def whole_view(scene, camera, bends=False, automatic=True, extend=True):
    """Fit the planes to the scene. A shader can bring things closer, so never push near out when it bends them."""
    scene.near_fitted = automatic
    if not automatic and not extend: return camera
    eye = np.asarray(camera.eye, float)
    objects = [o for o in scene.objects if getattr(o, "count", 1)]
    boxes = [crate(o.low, o.high) if hasattr(o, "records") else corners(o.mesh) @ o.transform.T+o.position
             for o in objects]
    if not boxes:
        return camera
    boxes = np.array(boxes)
    low, high = boxes.min(1), boxes.max(1)
    gap = np.maximum(low-eye, eye-high)
    outside = np.linalg.norm(np.maximum(0, gap), axis=1)
    if automatic:
        from .swarm import clearance
        corner = 1/math.sqrt(1+(1+getattr(scene,"aspect",16/9)**2)*math.tan(math.radians(camera.fov/2))**2)
        limit = max(2*Camera.near, camera.near/(.9*corner))
        distance = outside.copy()
        for i in np.flatnonzero(outside < 2*Camera.near):
            o = objects[i]
            if hasattr(o, "records") or not outside[i]:
                distance[i] = max(outside[i], clearance(o, eye, limit))
        # Even a point at the corner of the picture is at least this far forward.
        ahead = np.subtract(camera.target, eye)
        ahead /= np.linalg.norm(ahead)
        depth = np.maximum(((boxes-eye) @ ahead).min(1), distance*corner).min()
        # Ease back to the target setting over one plane width. A floor a metre down need not change a street view.
        closest = float(distance.min())
        near = max(1e-5, min(.9*depth, max(near_plane(closest), closest-Camera.near)))
        if near < camera.near: camera = replace(camera, near=near)
    if not extend: return camera
    from .flatten import mirror
    water = 0 if (flat := mirror(scene, eye)) is None else abs(eye[2]-flat)       # a mirror image is seen from as far under the water
    reach = np.linalg.norm(boxes-eye, axis=2).max(1)+2*water
    # The far plane draws a level horizon on a ground or a sea the camera stands over, where its edge would slant.
    # Two degrees under the true one is near enough, so only a high camera sees more of it, or one that looks further.
    size, height = high-low, np.maximum(np.abs(low-eye), np.abs(high-eye))[:, 2]
    sheet = (size[:, 2] <= .02*size[:, :2].min(1)) & (low[:, :2] <= eye[:2]).all(1) & (eye[:2] <= high[:, :2]).all(1)
    far = float(np.where(sheet, np.minimum(reach, np.maximum(25*height, 2*np.linalg.norm(np.subtract(camera.target, eye)))), reach).max())
    if far <= camera.far:
        return camera
    if bends or not automatic:
        return replace(camera, far=1.01*far)
    # Depth far away is only as fine as the near plane allows. High above everything it can start further off.
    close = min(float(outside.min()), water or math.inf)
    high = min(.9*depth, .5*close, close-Camera.near, np.linalg.norm(np.subtract(camera.target,eye))-Camera.near)
    return replace(camera, near=max(camera.near, high), far=1.01*far)


class Several:
    """The parts of a group as one, for looking at them together."""
    def __init__(self, objects):
        self.whole = np.concatenate([reached(o) for o in objects])


def reached(instance):
    """Points in the world that show how far an object reaches."""
    if hasattr(instance, "whole"):
        return instance.whole
    if hasattr(instance,"records"):
        m = instance.records[:,:12].reshape(-1,3,4)
        return (corners(instance.mesh) @ m[:,:,:3].transpose(0,2,1)+m[:,None,:,3]).reshape(-1,3)
    return instance.mesh.positions @ instance.transform.T + instance.position


def bounds(instance):
    p = reached(instance)
    return p.min(axis=0), p.max(axis=0)


def around(shot, name, item, detail):
    """The middle of a part of somebody and how far it reaches, for a camera to fit."""
    joints, thing = shot.joints(name, item, detail, "subject"), shot.data["objects"].get(name,{})
    if thing.get("shape") == "model" and detail in joints:                # the name of a bone says nothing about its size
        return joints[detail], float(np.ptp(reached(item), axis=0).max())*.17
    mine, word = part(joints, detail), split(detail)[1]
    if f"{detail}.foot" in joints:                                       # all of somebody in a place
        mine = [f"{detail}.middle",f"{detail}.foot"]
        return joints[mine[0]], float(np.linalg.norm(joints[mine[0]]-joints[mine[1]]))*1.05
    if word == "chest":
        mine = [*mine,*part(joints,"head")]
    scale = np.linalg.norm(item.transform,axis=0).max()
    params, wide = thing.get("person",{}), {}
    if thing.get("shape") == "person":
        tall = params.get("height",1.75)*scale
    elif bones := shot.meshes[name] if thing.get("shape") == "figure" else getattr(shot.sculptures.get(name),"bones",None):
        tall = bones.height*scale                                        # its limbs know how thick they are
        wide = {l.name+(f".{k}" if k else ""):r*scale for l in bones.limbs for k,r in enumerate(l.radii)}
    else:
        tall = float(np.ptp(reached(item)[:,2]))
    points, wide = np.array([joints[k] for k in mine]), np.array([[wide.get(k,0)] for k in mine])
    centre = ((points-wide).min(0)+(points+wide).max(0))*.5
    size = PARTS.get(word,(None,.2))[1]*tall/1.75*(1+.2*params.get("style",0)*(word in ("head","chest")))
    return centre, max(size, 1.2*float((np.linalg.norm(points-centre,axis=1)+wide[:,0]).max()))      # and a little for hair and clothes


def reframe(shot, subject, time, occupancy, aspect):
    """Fit a sphere around a subject, preserving the view direction."""
    named, detail = ways.under(subject, ways.names(shot.data))
    if detail and "layout" in shot.data:                                    # one copy of many stands apart to be looked at
        shot = Shot(shot.written, apart=(subject,))
        named, detail = ways.under(subject, ways.names(shot.data))
    subject = named
    if not subject:
        raise Problem("subject", "Choose " + ", ".join(shot.meshes))
    scene, camera = shot.frame(time)
    item = shot.found(scene, subject)
    if detail:
        centre, radius = around(shot, subject, item, detail)
    else:
        lo, hi = bounds(item)
        centre = (lo+hi)*.5
        points = reached(item)
        radius = np.linalg.norm(points-centre, axis=1).max()
    slope = math.tan(math.radians(camera.fov/2)) * occupancy * min(aspect, 1)
    distance = max(radius + camera.near * 2, radius / math.sin(math.atan(slope)))
    eye = centre + distance * direction(np.subtract(camera.eye, camera.target), "camera.eye")
    if np.abs(eye).max() > 10000:
        raise Problem("subject", "Reduce subject scale or increase camera FOV. The camera would stand more than 10 km out")
    view = shot.interval(time)[0]
    now = pose(shot.data, time)
    lens = dict(now["camera"] if view == "camera" else now["views"][view])
    data = deepcopy(shot.written)
    data.pop("cuts",None)
    data.pop("views",None)
    data["tracks"] = {k:v for k,v in data.get("tracks",{}).items() if not k.startswith(("views.","camera."))}
    if lens.pop("fly", None) or "on" in lens:
        lens.pop("on",None)
        lens["roll"] = camera.roll
    data["camera"] = dict(lens, eye=eye.round(6).tolist(), target=centre.round(6).tolist(), fov=lens.get("fov",45))
    if lens.get("focus") and not isinstance(lens["focus"], str):
        del data["camera"]["focus"]                         # metres from the old eye no longer reach the subject
    return data


def framing(shot, scene, camera, aspect):
    matrix = camera.matrix(aspect)
    report = {}
    for name, obj in zip(shot.meshes, scene.objects):
        p = reached(obj)
        if not len(p):
            report[name] = {"frame":"outside"}
            continue
        clip = p @ matrix[:, :3].T + matrix[:, 3]
        w = clip[:, 3:]
        state = "inside"
        if np.any(np.all(clip[:, :3] < -w, axis=0) | np.all(clip[:, :3] > w, axis=0)):
            state = "outside"
        elif np.any(np.abs(clip[:, :3]) > w):
            state = "partial"
        record = report[name] = {"frame": state}
        if name in getattr(shot,"drops",{}):
            record["drop"] = shot.drops[name].report(scene.surface_time)
        if hasattr(obj, "joints"):
            record["joints"] = {k:v.round(5).tolist() for k,v in obj.joints.items()}
        if hasattr(obj.mesh,"deed"): record["deed"] = obj.mesh.deed
        if hit := next((o.marks for o in scene.objects if getattr(o,"owner",None)==name and hasattr(o,"marks")),None): record["marks"] = hit.report(scene.surface_time)
        if hasattr(obj, "contacts"):
            record["contacts"] = obj.contacts
            record["gait"] = obj.gait
            if getattr(obj,"balance",None):
                record["balance"] = obj.balance
            if hasattr(obj.mesh,"mouth"):
                record["mouth"] = obj.mesh.mouth
        if getattr(obj,"grasps",None): record["grasps"] = obj.grasps
        if w.min() > 1e-6:
            xy = clip[:, :2] / w * [.5, -.5] + .5
            record["box"] = np.concatenate((xy.min(0), xy.max(0))).round(3).tolist()
    return report
