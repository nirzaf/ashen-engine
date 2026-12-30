"""Listen to the same streets, cast and water as the camera, a cut at a time."""
from copy import copy
from types import SimpleNamespace

import numpy as np

from . import lens, nature, traffic, ways
from .scene import pose
from .sculpt import rotate
from .sound import Made
from .urban import Town, city
from .view import Camera


def sample(shot,t):
    if hasattr(shot,"build"):
        scene,camera = shot.frame(t,still=True)
        drivers = [(car.records[:,3:12:4],path) for car,path in getattr(scene,"drivers",())]
        # Keep no picture meshes between samples.
        return SimpleNamespace(**{k:vars(scene)[k] for k in ("towns","crowds","world","_nature") if k in vars(scene)}),camera,drivers
    # Pose only the sources. Even a bare look at a frame can dress a cast or recut every house.
    p = pose(shot.data,t,weather=True)
    frames = None
    if shot.joined:
        from .dynamics import apply_drops
        apply_drops(shot.drops,p,t)
        frames = shot.frames(p,t)
    v = shot.view_at(p,t,frames=frames)
    camera = Camera(**{k:v[k] for k in ("eye","target","roll","fov") if k in v})
    scene = SimpleNamespace(world=p.get("state",{}),towns={},crowds={})
    drivers = []
    falls = [k for k,m in shot.meshes.items() if getattr(m,"falls",None)]
    for key in (*shot.cities,*shot.cars,*shot.crowds,*falls):
        item = p["objects"][key]
        if frames:
            origin = frames.origin(key)
            at,turn = origin.T,origin.R
        else:
            r,d = ways.frames(shot.data,key,p)
            at = r@np.asarray(item.get("position",[0,0,0]))+d
            turn = r@rotate(*item.get("rotation",()))*np.asarray(item.get("scale",1))
        if key in shot.cities:
            opts = shot.cities[key][1]
            mesh = city(**dict(opts,town=item.get("town"),state=p.get("state"),bare=True))
            scene.towns[key] = Town(SimpleNamespace(mesh=mesh,seat=key,position=at[0]+turn[0]@mesh.origin,transform=turn[0]))
        elif key in shot.cars:
            keys = p.get("tracks",{}).get(f"objects.{key}.position")
            drivers.append((at,[x for _,x in keys] if keys else at[:1]))
        elif key in shot.crowds:
            people = shot.crowds[key]
            feet,facing,_ = people.places(t,turn,at,lambda name:shot.where(name,t))
            feet = people.travelled(feet.reshape(-1,3),facing.reshape(-1,3,3),t)
            scene.crowds[key] = people,feet.reshape(len(at),-1,3)[:,people.present].reshape(-1,3)
        else:
            nature.add_falls(scene,t,shot.meshes[key].falls,turn,at)
    if "water" in p: nature.add_water(scene,t,p["water"])
    for volume in p.get("volumes",{}).values():
        if "on" in volume:
            frame = frames.find(volume["on"])
            for row in zip(frame.R,frame.T):
                nature.add_volume(scene,t,{k:v for k,v in volume.items() if k!="on"},frame=row)
        else: nature.add_volume(scene,t,volume)
    return scene,camera,drivers


def heard(times,relative,right):
    distance = np.linalg.norm(relative,axis=-1)
    side = np.sum(relative*right,axis=-1)/np.maximum(.1,distance)
    level = 1/(1+(distance/4)**2)**.77
    # Positive on approach. A cut or a new lap never enters this derivative.
    ratio = 1-np.clip(np.gradient(distance,times,axis=0)/343,-.35,.35)
    return level,.88*side,distance,ratio


def moving(kind,t,values,**fields):
    gain,pan,distance,ratio = values
    peak = gain.max()
    at = t[gain.argmax()] if kind=="flyby" else t[0]
    path = np.column_stack((t-at,gain/peak,pan,distance,ratio))
    return Made(kind=kind,at=float(at),duration=float(t[-1]-t[0]),gain=round(float(peak),5),
                pan=round(float(pan[0]),3),end_pan=round(float(pan[-1]),3),path=path.round(6).tolist(),**fields)


class Listener:
    def __init__(self,shot,t):
        self.t = t
        # A look for sound must not choose the next geometry cut.
        kept = shot.sites.get("lenses")
        shot.sites["lenses"] = {**(kept or {}),"still":True}
        try:
            self.frames = [sample(shot,min(float(u),shot.data["duration"])) for u in t]
        finally:
            if kept is None: shot.sites.pop("lenses")
            else: shot.sites["lenses"] = kept
        self.eye = np.array([c.eye for _,c,_ in self.frames])
        right = np.array([c.matrix(1)[0,:3] for _,c,_ in self.frames])
        self.right = right/np.linalg.norm(right,axis=1)[:,None]
        self.cues = []
        self.road,self.voices = np.zeros((2,4,len(t)))
        self.wind = np.zeros(len(t))
        self.shot = shot

    def bed(self,bed,values,weight):
        gain,pan,dist,ratio = values
        energy = (gain*weight)**2
        for total,x in zip(bed,(1,pan,dist,ratio)): total += (energy*x).sum(1)

    def cars(self,points,there,laps,width=2,motor=True):
        t = self.t
        relative = points-self.eye[:,None]
        values = heard(t,relative,self.right[:,None])
        dist = values[2]
        weight = min(1.25,.7+.16*width) if motor else .32
        near = there&(dist<15)
        self.bed(self.road,values,weight*there*np.clip((dist-6)/9,0,1))
        for j in np.flatnonzero(near.any(0)):
            # A street can end and begin again at the far side of town.
            close = np.flatnonzero(near[:,j])
            gaps = (np.diff(close)>1)|(np.diff(laps[close,j])!=0)
            for ids in np.split(close,np.flatnonzero(gaps)+1):
                a,b = ids[0],ids[-1]
                if a and there[a-1,j] and laps[a-1,j]==laps[a,j]: a -= 1
                if b+1<len(t) and there[b+1,j] and laps[b+1,j]==laps[b,j]: b += 1
                if a==b: continue
                u,r,right = t[a:b+1],relative[a:b+1,j],self.right[a:b+1]
                # Project onto the nearest leg, retaining its true time even for a very fast crossing.
                step = np.diff(r,axis=0)
                f = np.clip(-(r[:-1]*step).sum(1)/np.maximum(1e-12,(step*step).sum(1)),0,1)
                k = np.linalg.norm(r[:-1]+step*f[:,None],axis=1).argmin()
                if .001<f[k]<.999:
                    def refine(x): return np.insert(x,k+1,x[k]+f[k]*(x[k+1]-x[k]),axis=0)
                    u,r,right = map(refine,(u,r,right))
                gain,*rest = heard(u,r,right)
                if gain.max()<.16: continue
                kind = "flyby" if 0<gain.argmax()<len(u)-1 else "engine"
                pitch = 12*np.log2(2/max(.65,width))*.62
                self.cues.append(moving(kind,u,(gain*.21*weight,*rest),pitch=round(float(pitch),3)))

    def crowd(self,groups):
        """A column for each numbered person, even when somebody leaves or joins halfway through."""
        width = max(people.count for people,_ in groups.values())
        first,feet = next(iter(groups.values()))
        copies = len(feet)//first.present.sum()
        points = np.zeros((len(self.t),copies*width,3))
        there = np.zeros(points.shape[:2],bool)
        casts = {}
        for j,(people,feet) in groups.items():
            if people not in casts:
                ids = np.flatnonzero(people.present)
                cols = (np.arange(copies)[:,None]*width+ids).ravel()
                casts[people] = cols,np.zeros(len(self.t),bool)
            cols,active = casts[people]
            points[j,cols],there[j,cols],active[j] = feet,True,True
        # An arrival has no speed from the origin, nor a departure back to it.
        j,k = np.nonzero(there[1:] & ~there[:-1])
        points[j,k] = points[j+1,k]
        j,k = np.nonzero(there[:-1] & ~there[1:])
        points[j+1,k] = points[j,k]
        for people,(cols,active) in casts.items():
            self.people(people,points[:,cols],active[:,None])

    def people(self,people,points,there):
        t = self.t
        relative = points-self.eye[:,None]
        values = heard(t,relative,self.right[:,None])
        dist = values[2]
        self.bed(self.voices,values,there)
        # Each group shares a clock. Read it only for those close enough to hear a heel.
        period,phase = np.zeros((2,people.count))
        for ids,frames,cycle,offset,_ in people.groups:
            if offset is not None:
                period[ids],phase[ids] = cycle,offset
            else: period[ids] = frames.own[2][0]
        # Keep the closest pair of walkers at each moment, even when a crowd crosses the lens.
        own = np.resize(np.flatnonzero(people.present),points.shape[1])
        walking = np.broadcast_to(people.speed[own]>0,dist.shape)
        if people.routes:
            walking = walking.copy()
            for ids,(_,_,legs),end in people.routes:
                begin,_,_,speed,_ = zip(*legs)
                active = np.array(speed)[np.searchsorted(begin,t,side="right")-1]>0
                walking[:,np.isin(own,ids)] = (active&(t<end))[:,None]
        steps = there&walking&(dist<6)
        if points.shape[1]>2:
            steps &= dist<=np.partition(np.where(steps,dist,np.inf),1,axis=1)[:,1:2]
        for j in np.flatnonzero(steps.any(0)):
            i = own[j]
            beat = period[i]/2
            for k in range(int(np.ceil(t[0]/beat+2*phase[i])),int(np.ceil(t[-1]/beat+2*phase[i]))):
                at = (k-2*phase[i])*beat
                if not t[0]<=at<t[-1]: continue
                ix = np.searchsorted(t,at)
                if not steps[ix,j]: continue
                g,p,d,q = (float(np.interp(at,t,x[:,j])) for x in values)
                if d>=6: continue
                self.cues.append(Made(kind="footstep",at=float(at),gain=round(.25*g*g,5),pan=round(p,4),
                    pitch=(-1)**k*.55,duration=min(.28,float(t[-1]-at)),path=[[0,1,p,d,q]]))

    def street(self,name,towns,states):
        mesh = towns[0].mesh
        # The same passage of the lens as in the picture, so the same cars stay, each on the same side.
        host = SimpleNamespace(mesh=mesh,passage=lens.passage(self.shot,towns[0].seat)-[0,*mesh.origin])
        origin,turn = (np.array([getattr(v,k) for v in towns]) for k in ("origin","turn"))
        def world(p): return p@turn.transpose(0,2,1)+origin[:,None]
        t = self.t[:,None]
        if mesh.tracks:
            lives = [traffic.activity(v.mesh,s) for v,s in zip(towns,states)]
            def life(*args): return np.array([f(*args) for f in lives])[:,None]
            for i,p,_,laps,_,keep in traffic.flowing(host,t,life):
                rule = mesh.tracks[i][-1]
                self.cars(world(p),keep,laps,rule.get("wide",2),rule.get("motor","car" in rule))
        for group in mesh.lanes:
            car,east,way,fixed,start,*_ = group
            p,_,laps = traffic.grid(mesh,east,way,fixed,start,t)
            share = [s.get("traffic",1) if v.mesh.share is None else v.mesh.share for v,s in zip(towns,states)]
            keep = (np.arange(len(start))*traffic.GOLD+.37)%1<np.array(share)[:,None]
            keep &= traffic.clear_lane(host,group)
            for j,(_,_,drivers) in enumerate(self.frames):
                if states[j].get("years",0)<0: keep[j] = False
                elif drivers: keep[j] &= traffic.open_lanes(towns[j],(path for _,path in drivers),fixed,east)
            self.cars(world(p),keep,laps,2+.4*car)
        host.mesh = mesh.pavement
        crowds = {}
        # The wind changes the cloth, not the walk.
        for j,state in enumerate(states):
            scene = SimpleNamespace(world=dict(state,wind=states[0].get("wind",(0,0))))
            for people,label,density in traffic.on_foot(scene,host,name,host.mesh.seed):
                if people not in crowds: crowds[people] = np.zeros((len(t),people.count),bool)
                crowds[people][j] = people.present & (density if np.ndim(density) else (np.arange(people.count)*traffic.GOLD+.37)%1<density)
        for people,there in crowds.items():
            if not there.any(): continue
            # Use the centre of each walk. Short sidesteps around other feet do not change its clock.
            people = copy(people)
            people.aside = None
            p = np.array([people.places(u,np.eye(3)[None],np.zeros((1,3)),None)[0][0] for u in self.t])
            if mesh.street_z:
                p[...,2] += mesh.street_z(p[...,:2].reshape(-1,2)).reshape(p.shape[:2])
            self.people(people,world(p)[:,people.present],there[:,people.present])
        if self.road.any() or self.voices.any():
            self.wind = np.maximum(self.wind,np.clip((self.eye[:,2]-origin[:,2]-6)/32,0,1))

    def listen(self):
        frames,t = self.frames,self.t
        scenes = [s for s,_,_ in frames]
        states = [getattr(s,"world",{}) for s in scenes]
        for name in getattr(scenes[0],"towns",{}):
            towns = [getattr(s,"towns",{}).get(name) for s in scenes]
            if all(towns): self.street(name,towns,states)
        for j in range(min(len(d) for _,_,d in frames)):
            p = np.array([d[j][0] for _,_,d in frames])
            moving_car = np.ptp(p,axis=0).max(1)>.001
            self.cars(p,np.broadcast_to(moving_car,p.shape[:2]),np.zeros(p.shape[:2]))
        crowds = {}
        for j,scene in enumerate(scenes):
            for name,group in getattr(scene,"crowds",{}).items():
                crowds.setdefault(name,{})[j] = group
        for groups in crowds.values(): self.crowd(groups)
        waters = []
        for scene,eye in zip(scenes,self.eye):
            world = getattr(scene,"_nature",{})
            spots = list(world.get("falls",()))
            w = world.get("water")
            if w and w["shore"] is not None:
                spots.append(([eye[0],w["shore"]+nature.coast(eye[0]),w["z"]],min(1,w["waves"]*w["foam"])))
            waters.append(spots)
        for source in zip(*waters):
            points,weight = zip(*source)
            gain,*rest = heard(t,points-self.eye,self.right)
            if max(weight): self.cues.append(moving("ocean",t,(gain*np.array(weight)*.54,*rest)))
        for bed,hz,end_hz,strength in ((self.road,90,260,.30),(self.voices,360,880,.09)):
            power,*sums = bed
            if not power.any(): continue
            gain = strength*np.tanh(np.sqrt(power)*.46)
            self.cues.append(moving("noise",t,(gain,*(x/np.maximum(power,1e-12) for x in sums)),hz=hz,end_hz=end_hz))
        if self.road.any() or self.voices.any():
            wind = np.array([np.linalg.norm(s.get("wind",(0,0)))/9 for s in states])+.34*self.wind
            if wind.any(): self.cues.append(moving("wind",t,(np.minimum(1,wind),t*0,t*0,t*0+1)))
        return self.cues


def cues(shot,seconds,asked):
    if hasattr(shot,"build"):
        if not shot.calls.intersection(("city","crowd","car","volume","water","land")): return []
    elif not (shot.cities or shot.cars or shot.crowds or "water" in shot.data or "volumes" in shot.data
              or any(getattr(m,"falls",None) for m in shot.meshes.values())): return []
    room = 128-len(asked)
    if room<=0: return []
    own = {c["kind"] for c in asked if not isinstance(c,Made)}
    cuts = [0,*[c["at"] for c in shot.data.get("cuts",[]) if 0<c["at"]<seconds],seconds]
    out = []
    for start,end in zip(cuts,cuts[1:]):
        for lo in np.arange(start,end,12):
            hi = min(lo+12,end)
            if hi-lo<.02: continue
            t = np.linspace(lo,np.nextafter(hi,lo),1+int(np.ceil((hi-lo)*4)))
            out.extend(c for c in Listener(shot,t).listen() if c["kind"] not in own and c["gain"] and c["duration"]>=.02)
            out = sorted(out,key=lambda c:-c["gain"]**2*c["duration"])[:room]
    return sorted(out,key=lambda c:c["at"])
