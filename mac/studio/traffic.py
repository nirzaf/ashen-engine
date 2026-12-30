"""Moving vehicles and walkers on the same centre lines as the paving."""
from collections import OrderedDict
from copy import copy
from functools import lru_cache, partial
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from ashen_core import Mesh
from .sculpt import norm, pigment
from .crew import each
from .once import whole
from .motor import motor, row
from .swarm import Swarm, turns
from .joins import Frame
from .world import settle


def ring(n, radius, angle=0, square=0):
    a = np.arange(n)*2*np.pi/n
    r = radius/np.maximum(abs(np.cos(a)),abs(np.sin(a)))**square
    return np.column_stack((np.cos(a+angle)*r,np.sin(a+angle)*r))


PAINTS = "#171820","#f7f5ed","#a2abb6","#575864","#14264d","#a41e19","#5d6b57","#1c4743"
STREET = ["car","hatch","suv","estate","saloon","sports"]          # what drives by when nobody says
LANES = [*STREET,"taxi"],["van"],["bus"]                           # what drives the lanes of a grid
FINE = .03,.08,.22,.32                                            # metres a step of the skin is wide, near and far


def drawn(scene,label,owner,kinds,which,at,turn,paint,ids,travel,eye,fov,tag=0,shadow=True,traced=True,target=None):
    """Cars at these places, each cut as finely as it is seen, on wheels that have rolled as far as it went.
    Gives where each part lies among the scene's objects and which of the cars it belongs to."""
    out,which = [],np.asarray(which)
    from .lens import pitch, depth, projection
    size = np.cbrt(np.abs(np.linalg.det(turn)))
    aim = projection(np.subtract(target,eye),fov,getattr(scene,"aspect",16/9)) if target is not None else ()
    turn = turn/size[:,None,None]
    stretched = not np.allclose(turn.transpose(0,2,1)@turn,np.eye(3),atol=1e-5)
    extent = size*np.linalg.norm(turn,ord=2,axis=(1,2)) if stretched else size
    seen = depth(at-np.asarray(eye),aim)*pitch(fov,getattr(scene,"pixels",1080))/extent
    level = np.searchsorted([.005,.02,.09],seen)
    for k in np.unique(which):
        for fine in np.unique(level[which==k]):
            rows = np.flatnonzero((which==k)&(level==fine))
            s,body,rest,wheels = motor(kinds[k],FINE[fine])
            for j,(mesh,axle) in enumerate([(body,None),(rest,None),*wheels]):
                pos,rot = at[rows],turn[rows]
                if axle:
                    pos = Frame(rot*size[rows,None,None],pos).point(axle)
                    rot = rot@turns([1,0,0],-travel[rows]/(size[rows]*axle[-1]))
                part = Swarm(mesh,pos,rot,scale=size[rows],color=paint[rows] if not j else "#ffffff",ids=ids[rows],tag=tag,shadow=shadow,traced=traced)
                if stretched: part.placed(rot*size[rows,None,None],np.eye(4))
                part.records[:,30] = -20
                part.owner,part.known_as = owner,f"{label}.{k}.{fine}.{j}"
                out.append((len(scene.objects),rows))
                scene.objects.append(part)
    return out


def lights(kind):
    """Where a car's lamps are: front and back end, and how far out and how high each pair is."""
    s = row(kind)
    front = s["axles"]/2+s["nose"]
    big = s["height"]>2.5
    return front,s["length"]-front,s["width"]*(.39 if big else .36),.62 if big else .8*s["bonnet"][0],s["width"]*(.41 if big else .34),.85*s["boot"][0]


def wheel(scene,i,kind,metres,path,eye=(0,0,0),fov=45,target=None,rider=None):
    """Put the car that stands at place i on its wheels. Cars point up the avenue (+Y) and a thing of a scene looks to -Y."""
    one = scene.objects[i]
    car = one if hasattr(one,"records") else Swarm.of(one,np.eye(3)[None],np.zeros((1,3)))
    if not car.count: return car
    car.records[:,:24].reshape(-1,6,4)[:,:,:2] *= -1
    car.records[:,32:35] = lights(kind)[0],metres,1
    car.known_as = getattr(one,"known_as",None)
    car.lights = lights(kind)
    place = car.records[:,:12].reshape(-1,3,4)
    first = len(scene.objects)
    parts = drawn(scene,car.known_as or getattr(one,"owner",None) or f"car{i}",getattr(one,"owner",None),[kind],np.zeros(len(place),int),place[:,:,3].copy(),place[:,:,:3].copy(),
          car.records[:,24:27],car.ids if car.ids is not None else np.arange(len(place)),np.full(len(place),float(metres)),eye,fov,car.material.tag,car.casts_shadow,bool(getattr(scene,"daylight",0)),target)
    if not hasattr(scene,"drivers"):
        scene.drivers = []
    if rider is not None: car.rider = rider
    for j,rows in parts[1:]:
        scene.objects[j].outer = rows
        if car.born is not None: scene.objects[j].born = car.born[rows]
    fleet = car
    # The thing itself becomes the first body. Copies seen from further off have one of their own among the parts.
    body,car = scene.objects.pop(first),car.subset(parts[0][1])
    car.outer = parts[0][1]
    car.mesh,car.reach = body.mesh,body.reach
    car.traced = bool(getattr(scene,"daylight",0))
    scene.objects[i] = car
    scene.drivers.append((car if car.count==fleet.count else fleet,path))
    car.fittings = tuple(scene.objects[first:])
    if hasattr(one,"_float_opts"):
        for part in (car,*car.fittings):
            part._float_party,part._float_opts = one._float_party,one._float_opts
    return car


def beams(scene,lamps,at,turn):
    """The two bars of light of each car, white ahead and red behind. They are lamps of the street, so a dry road shows
    them, water does not, and whoever walks in front of a car is lit by it."""
    from .urban import dusk
    if not len(at) or not (night:=dusk(scene)): return
    front,back,wide0,high0,wide1,high1 = np.broadcast_to(np.asarray(lamps,float),(len(at),6)).T
    frame = Frame(turn,at)
    rows = np.zeros((len(at),2,4,4))
    narrow = np.where(wide0<.1,.06,1.)                                     # a single small lamp is a scooter's
    for k,(sign,long,high,wide,color,aim,cone) in enumerate(((1,front,high0,wide0,(26,22,16),(0,1,-.07),46),(-1,back,high1,wide1,(1.5,.03,.01),(0,-1,-.6),150))):
        for j,e in enumerate((-1,1)):
            rows[:,k,j,:3] = frame.point(np.stack((e*wide,sign*(long+.1),high),1))
        rows[:,k,0,3] = .07
        rows[:,k,2,:3] = night*np.array(color)*(.3+.7*narrow[:,None])
        rows[:,k,3,:3] = norm(turn@np.array(aim,float))
        rows[:,k,3,3] = np.cos(np.radians(cone)/2)
    earlier = getattr(scene,"glows",())
    scene.glows = [*earlier,*rows.reshape(-1,4,4)]
    return len(earlier)


def open_lanes(town,paths,fixed,east):
    roads = [[],[]]
    for path in paths:
        p = (np.asarray(path)-town.origin) @ town.turn
        for axis in (0,1):
            a = p[:,axis]
            if len(a)>1:
                a = a[:-1][abs(np.diff(a))<=abs(np.diff(p[:,1-axis]))]
            roads[axis].extend(a)
    keep = np.ones(len(fixed),bool)
    for axis,a in enumerate(roads):
        if a:
            values = np.unique(fixed[east==axis])
            held = values[(abs(values[:,None]-a)<2.45).any(1)]
            keep &= (east!=axis)|~np.isin(fixed,held)
    return keep


def reserve(scene):
    if getattr(scene,"world",{}).get("years",0)<0: return
    solar = getattr(scene,"daylight",0)
    for car,_ in scene.drivers:
        if hasattr(car,"_float_opts") and getattr(scene,"_nature",{}).get("water"): continue  # its lamps go with the swell
        rows = car.records[:,:12].reshape(-1,3,4)
        at = rows[:,:,3].copy()
        if solar:
            beams(scene,car.lights,at,rows[:,:,:3])
            continue
        at[:,2] += .01
        beam = Swarm(POOL,at,rows[:,:,:3],light=True,data=car.records[:,32],tag=car.material.tag)
        if car.ids is not None: beam.ids,beam.born = car.ids,car.born
        beam.records[:,30] = -20
        beam.owner = "headlights"
        scene.objects.append(beam)
    # Keep the lane clear for the whole shot, including the approach to a turn.
    dark = set()
    for town in getattr(scene,"towns",{}).values():
        for parts,fixed,east,lit in town.traffic:
            keep = open_lanes(town,(path for _,path in scene.drivers),fixed,east)
            if not keep.all():
                for j,rows in parts: scene.objects[j] = scene.objects[j].subset(keep[rows])
                if lit is not None: dark.update(lit+2*k+j for k in np.flatnonzero(~keep) for j in (0,1))
    if dark: scene.glows = [row for k,row in enumerate(scene.glows) if k not in dark]


_quad = np.float32([[-2,-10,0],[2,-10,0],[2,16,0],[-2,-10,0],[2,16,0],[-2,16,0]])
POOL = settle(Mesh(_quad,np.tile(np.float32([0,0,1]),(6,1))))


def lanes(r,roads,pitch,density):
    # All crossings are a block apart. A car has cleared the last lane (5.7 m)
    # plus half a bus width and its own nose before the other stream arrives.
    rows = []
    span = pitch/4-10
    for east in (False,True):
        for road in roads:
            for way in (-1,1):
                for lane in (1.9,5.7):
                    for cell in roads[:-1]:
                        if r.random()>=min(.98,.69*density):
                            continue
                        bus = lane>4 and r.random()<.12
                        count = 1 if bus else min(int(2*span/7)+1,1+int(r.random()<.6*density)+int(r.random()<.17*density))
                        offsets = (0,) if bus else np.arange(count)*7+r.uniform(-span,span-7*(count-1))
                        for offset in offsets:
                            kind = 2 if bus else int(r.random()<.32)
                            rows.append((kind,east,way,road+lane*way*(-1 if east else 1),cell+offset+east*pitch/2))
    if not rows:
        return ()
    kind, east, way, fixed, start = np.array(rows).T
    colors = np.array([pigment(c) for c in (*PAINTS[:6],"#ffb52e",PAINTS[7])])
    paint = colors[r.choice(len(colors),len(rows),p=[.17,.23,.17,.12,.08,.09,.11,.03])]
    turn = turns([0,0,1],(1-way-east)*np.pi/2)
    return [(car,east[i],way[i],fixed[i],start[i],paint[i],turn[i]) for car in range(3) if len(i:=np.flatnonzero(kind==car))]


# Traffic rows describe both the vehicle and how it uses a street. Forward is +Y.
FLOW = dict(
    tram=dict(speed=7,gap=180,boxes=[["#34343a",0,0,2.16,11,.04,.57],["#a5251b",0,0,2.54,11.9,.54,1.42],
              ["#ffe9b5",0,0,2.49,11.8,1.42,3],["#424750",0,0,2.6,12,3,3.21],
              *[["pane",e*1.25,y,.06,1.1,1.48,2.77] for e in (-1,1) for y in np.arange(-5,6,1.24)],
              *[["pane",0,e*5.93,2.24,.05,1.48,2.61] for e in (-1,1)],
              *[["lamp",0,e*5.98,.28,.08,.73,.99] for e in (-1,1)]]),
    boat=dict(speed=2,gap=43,often=1,wide=1.4,seats=[[0,-1,0,180]],hull=[[-.46,-2],[.46,-2],[.69,-1],[.56,1.4],[0,2.6],[-.56,1.4],[-.69,-1]],
              boxes=[["#855135",0,y,1.08,.29,.41,.48] for y in (-1,.1,.95)]),
    cart=dict(speed=1.5,gap=51,stands=.5,wide=1.8,long=4.7,wheels=[[x,-.19,.59] for x in (-.79,.79)],
              boxes=[["#845634",0,0,1.39,2.1,.57,.69],["#31291e",0,-.19,1.82,.12,.53,.65],
                     *[["#865535",x,.95,.078,3.42,.52,.61] for x in (-.44,.44)],
                     *[[c,e*.65,0,.08,2.14,z,z+.131] for e in (-1,1) for z,c in zip([.69,.84,.99],["#90582c","#a56935","#a46a40"])],
                     *[["#623d21",e*.69,y,.076,.1,.55,1.22] for e in (-1,1) for y in (-.93,.91)],
                     *[["#976039",0,e*1.02,1.28,.08,z,z+.131] for e in (-1,1) for z in (.69,.84,.99)],
                     *[["#3c3630",x,-1.08,.061,.04,.56,1.13] for x in (-.51,.51)]]),
    # `often` is a vehicle's share of what drives through a street and `stands` of what is parked there, when nobody says.
    # Those with a motor are as many as the town has of them, and each keeps to streets that are wide enough. `long` is the
    # kerb it takes up, two metres when nobody says.
    scooter=dict(speed=5,gap=42,often=3,stands=2,motor=True,wide=.7,seats=[[0,-.26,.77,180]],hold=[.3,1.0],pedals=[.17,.25,.002,4],who=dict(like="street",carry=[]),paint=["#a33c33","#dcd6c8","#2f5d62","#23262b","#c98f35","#7d8f86","#31476b"],
              wheels=[[0,-.58,.23,.1],[0,.62,.23,.1]],
              tubes=[[[0,-.5,.27],[0,0,.22],[0,.3,.24]],[[0,.62,.23],[0,.5,.55],[0,.37,.98]],[[-.32,.29,1.01],[-.15,.36,1.0],[.15,.36,1.0],[.32,.29,1.01]]],
              shells=[["paint",[.27,-.42,.16,.42],[.36,-.45,.3,.72],[.52,-.47,.34,.86],[.65,-.45,.27,.8]],
                      ["#241d1d",[.65,-.36,.29,.74],[.71,-.36,.31,.76],[.77,-.37,.24,.66]],
                      ["paint",[.2,.11,.24,.42],[.26,.12,.34,.5]],
                      ["paint",[.26,.34,.34,.07],[.42,.4,.42,.09],[.66,.42,.4,.09],[.88,.39,.24,.1]],
                      ["paint",[.34,.62,.13,.44],[.42,.62,.12,.4],[.48,.6,.06,.2]],
                      ["#d8d3c8",[.9,.4,.16,.12],[.97,.42,.22,.2],[1.06,.4,.17,.15],[1.09,.38,.08,.08]]],
              boxes=[["lamp",0,.525,.11,.025,.94,1.02],["lamp",0,-.9,.13,.03,.55,.6]]),
    car=dict(speed=4,gap=60,often=1.1,stands=1.1,motor=True,wide=1.95,long=4.9,car=STREET,paint=list(PAINTS)),
    taxi=dict(speed=3,gap=70,often=.5,motor=True,wide=1.9,car="taxi",paint=["#f0a51e"]),
    van=dict(speed=4,gap=90,often=.4,motor=True,wide=1.96,car="van",paint=["#f7f5ed","#a2abb6","#14264d"]),
    delivery=dict(speed=0,gap=60,stands=.5,motor=True,wide=1.96,car="van",hours=[5,20],paint=["#f7f5ed","#a2abb6"],long=8,seats=[[.62,-3.62,0,214]],do="idle",
              boxes=[["#b48a58",-.35,-2.75,.52,.4,0,.36],["#a67c4c",-.3,-2.72,.4,.34,.36,.63],["#c29a68",.24,-2.7,.42,.38,0,.31]]),
    bicycle=dict(speed=4,gap=38,often=2,stands=2,wide=.6,seats=[[0,-.24,.88,180]],hold=[.16,1.04],pedals=[0,.33,.16,4],who=dict(like="street",carry=[]),wheels=[[0,y,.35] for y in (-.57,.57)],
              tubes=[[[0,-.57,.35],[0,-.24,.82],[0,.39,.84],[0,0,.33],[0,-.57,.35]],
                     [[0,-.24,.82],[0,0,.33]],[[0,.57,.35],[0,.31,1.02],[0,.16,1.04]], [[-.22,.16,1.04],[.22,.16,1.04]]],
              boxes=[["#513121",0,-.24,.18,.26,.82,.88]]))


def vehicles(rule):
    """The parts of a vehicle, each with the axle it turns on, and who rides it."""
    from .urban import Blocks, TRIM, PANE, LAMP, LIGHT, IRON
    from .crowd import Crowd
    pieces,coats = [],rule.get("paint",[]) if "shells" in rule else []
    for i,coat in enumerate(coats or ["#8d3a34"]):
        shell = Blocks()
        for color,*rings in rule.get("shells",[]):
            from scipy.interpolate import PchipInterpolator
            # Rings of height, place along, width and length, one above the other. One skin runs through them all and closes
            # at both ends over a rounded edge.
            a = ring(24,1)
            a = a*(np.abs(a)**4).sum(1,keepdims=True)**-.25
            rows = np.array(rings,float)
            rows = PchipInterpolator(range(len(rows)),rows)(np.linspace(0,len(rows)-1,1+3*(len(rows)-1)))
            bow = np.linspace(0,np.pi/2,4)[1:]
            for end,up in ((0,-1),(-1,1)):
                r = min(.03,*rows[end,2:]/8)
                rim = rows[end]+np.column_stack((up*r*np.sin(bow),0*bow,*[2*r*(np.cos(bow)-1)]*2))
                rim = np.vstack((rim,rim[-1]*[1,1,.4,.4],rim[-1]*[1,1,0,0]))
                rows = np.vstack((rows,rim) if up>0 else (rim[::-1],rows))
            z,y,w,l = rows.T[:,:,None]
            skin = np.stack((a[:,0]*w/2,y+a[:,1]*l/2,np.broadcast_to(z,(len(rows),len(a)))),2)
            on = np.roll(skin,-1,1)
            shell.smooth.append((len(shell.faces),len(shell.faces)+1,len(a)))
            shell.faces.append((np.stack((skin[:-1],on[:-1],on[1:],skin[1:]),2).reshape(-1,4,3),TRIM,coat if color=="paint" else color,shell.dice))
        if shell.faces: pieces.append((shell.mesh(0),None,(i,max(1,len(coats)))))
    body = Blocks()
    for color,*box in rule.get("boxes",[]):
        body.box(*{"pane":(PANE,LIGHT),"lamp":(LAMP,LIGHT) if rule.get("speed",3) else (TRIM,"#cbc6b6")}.get(color,(TRIM,color)),*box)
    def bent(blocks,ink,path,n):
        blocks.smooth.append((len(blocks.faces),len(blocks.faces)+1,n))
        blocks.tube(TRIM,ink,path,n)
    for path in rule.get("tubes",[]): bent(body,IRON,[(*p,.026) for p in path],8)
    if "hull" in rule:
        hull = np.array(rule["hull"])
        body.loft(TRIM,"#82412b",0,0,hull*.81,hull,-.22,.39)
        body.loft(TRIM,"#c69966",0,0,hull*1.04,hull*1.04,.39,.43)
    if body.boxes or body.faces: pieces.append((body.mesh(0),None,(0,1)))
    for x,y,r,*tyre in rule.get("wheels",[]):
        if r<=0: raise ValueError("Give a wheel as [x,y,positive radius] in metres")
        thick = tyre[0]/2 if tyre else .047*r
        hub,q = Blocks(),ring(32,r-thick)
        bent(hub,"#1b1a1b",[(0,*v,thick) for v in [*q,q[0]]],10 if tyre else 6)
        if tyre:                                        # a fat tyre sits on a dished rim and not on spokes
            for e in (-1,1): hub.tube(TRIM,"#a7a8a6",[(0,0,0,r-1.6*thick),(e*.5*thick,0,0,r-1.6*thick),(e*.9*thick,0,0,.3*r),(e*.9*thick,0,0,.001)],20)
        hub.tube(TRIM,IRON,[(-.12*r,0,0,.11*r),(.12*r,0,0,.11*r)])
        for a,c in zip(q[:16:2],q[16::2]) if not tyre else (): hub.tube(TRIM,IRON,[(0,*a,.026*r),(0,*c,.026*r)],4)
        pieces.append((hub.mesh(0),[x,y,r],(0,1)))
    who = rule.get("who","street")
    if crank:=rule.get("pedals"):
        y,z,r,travel = crank
        if not rule.get("seats") or min(r,travel)<=0: raise ValueError("Give seats and pedals=[y,z,radius,metres per turn], with positive radius and travel")
        _,seat,h,*_ = rule["seats"][0]
        fore,up = rule.get("hold",[seat+.4,h+.16])
        hub,keys = Blocks(),[]
        for e in (-1,1) if r>.05 else ():
            hub.tube(TRIM,IRON,[(0,0,0,.022),(e*.08,0,0,.022),(e*.08,0,-e*r,.019),(e*.16,0,-e*r,.019)])
        if hub.faces: pieces.append((hub.mesh(0),[0,y,z,travel/(2*np.pi)],(0,1)))
        for a in np.linspace(0,2*np.pi,13):
            pose = {"body":dict(at=[0,0,100*h]),"body.1":[14,0,0],"head":[-10,0,0]}
            for side,e in (("left",1),("right",-1)):
                pose[side+"_leg"] = dict(at=[e*12,100*(seat-y-e*r*np.sin(a))+9,100*(z+e*r*np.cos(a))+2])
                pose[side+"_arm"] = dict(at=[e*20,100*(seat-fore)+8,100*up+1],fingers=[0,-1,-.3])
            keys.append(dict(at=a*travel/(2*np.pi*max(.001,abs(rule.get("speed",3)))),pose=pose))
        who = dict(mix=[who],pose=keys)
    seats = [[x,y,0 if crank else z,*turn] for x,y,z,*turn in rule.get("seats",[])]        # a cyclist's seat is the saddle, everybody else's the floor
    if not pieces and "car" not in rule: raise ValueError("Give flow boxes, tubes, wheels, a hull or a car, or try cart")
    # About eight different people ride. A tram has that many in it and a cart is driven by one of them.
    looks,n = max(1,8//max(1,len(seats))),len(seats)
    rest = lambda k: {str(i):False for i in range(n*looks) if i//n!=k}
    return pieces,[Crowd({"places":seats*looks,"who":who,"do":rule.get("do","idle" if crank else "sit"),"except":rest(k)}) for k in range(looks)] if seats else []


def yields(q,length,label,priority):
    """Where a lane crosses those with the right of way, and when the next nose will reach each crossing."""
    waits = []
    for road,tree,d,pace,space in priority:
        if road==label: continue
        distance,index = tree.query(q)
        near = np.flatnonzero(distance<1)
        for group in np.split(near,np.flatnonzero(np.diff(near)>1)+1):
            if not len(group): continue
            k = group[distance[group].argmin()]
            waits.append((length[k],d[index[k]],pace,space))
    return waits


def routes(b,s,density,seed):
    from .urban import row
    if not density: return
    priority = []                                       # in order of right of way
    if "flow" not in s and not s.get("trams"):
        yield from usual(b,s,density,seed,priority)
        return
    streams = s.get("flow",["tram"])
    for value in streams if isinstance(streams,list) else [streams]:
        rule = row(FLOW,value)
        pieces,riders = vehicles(rule)
        if rule.get("gap",50)<=0: raise ValueError("Use a positive gap between vehicles, such as 25 metres")
        paths,long = [],sum(bulk(pieces,rule)[1:3])
        for label,length,p,left,*_ in b.tracks:
            if rule.get("street",label)!=label: continue
            q = p.copy()
            q[:,:2] += left*rule.get("across",0)
            n = max(1,min(round(density*length[-1]/rule.get("gap",50)),int(length[-1]/long)))      # no more than fit behind each other
            speed = rule.get("speed",3)
            gap = length[-1]/n
            waits = yields(q,length,label,priority) if speed else []
            if speed: priority.append((label,cKDTree(q),length,speed,gap))
            paths.append((length,q,(np.arange(n)+.26)*gap,waits))
        if paths: yield pieces,speed,paths,riders,rule


GOLD = .618034


def usual(b,s,density,seed,priority):
    """What drives and stands in a street when nobody says. All that share a lane go at one pace, so none runs into another.
    Each has a number, and as many are there as the hour brings people to the street."""
    motor = s.get("motor",s.get("technology",0))
    r = np.random.default_rng([seed,71])
    book = {k:v for k,v in FLOW.items() if ("hull" in v)==bool(s.get("canal"))}
    def deal(what,room,n):
        odds = {k:v[what]*(motor if v.get("motor") else 1-.8*motor) for k,v in book.items() if v.get(what) and v.get("wide",1)+.4<=room}
        odds = {k:v for k,v in odds.items() if v>.02}
        if not odds or n<1: return np.array([])
        p = np.cumsum(list(odds.values()))
        return np.array(list(odds))[np.searchsorted(p/p[-1],(np.arange(n)*GOLD+r.random())%1)]
    most,lanes = busiest(b),{}
    for label,length,p,left,half,walk in b.tracks:
        own = [i for i,(*_,street,_) in enumerate(b.walks) if street==label]
        life = most[own].sum()
        aside = .9*any(not b.walks[i][1] for i in own)                    # where people walk in the road
        stands = 2.15 if half>=2.5 else .8 if half>=1.7 and walk else 0   # where something stands at the kerb
        free = 2*half-stands-aside
        for across,sign,room in [(stands-half+free/4,1,free/2),(half-aside-free/4,-1,free/2)] if free>=4.4 else [((stands-aside)/2,1,free)]:
            q = p.copy()
            q[:,:2] += left*across
            n = min(int(length[-1]/11),int(life*.17*room/free*density*2+r.random()))
            kinds = deal("often",room,n)
            if not len(kinds): continue
            gap,pace = length[-1]/n,sign*3.3
            start,die = (np.arange(n)+.26)*gap,(np.arange(n)*GOLD+r.random())%1
            waits = yields(q,length,label,priority)
            priority.append((label,cKDTree(q),length,pace,gap))
            for k in set(kinds): lanes.setdefault((k,pace),[]).append((length,q,start[kinds==k],waits,own,die[kinds==k]))
        others = [cKDTree(q[:,:2]) for name,_,q,*_ in b.tracks if name!=label]
        n = int(length[-1]/6.5*min(1,density))
        parked,end = deal("stands",stands+.35,n) if stands else (),0
        for i,(k,off) in enumerate(zip(parked,r.uniform(-.2,.2,len(parked)))):
            # Nothing stands in what is before it, nor in whoever unloads that.
            long = FLOW[k].get("long",2)
            at = max((i+.5+off)/n*length[-1],end+long/2)
            if at+long/2>length[-1]: break
            end = at+long/2+.3
            q = p.copy()
            q[:,:2] -= left*(half-FLOW[k].get("wide",1)/2-.1)
            if any(tree.query([np.interp(at,length,x) for x in q[:,:2].T])[0]<half+walk+4+long/2 for tree in others): continue
            lanes.setdefault((k,0),[]).append((length,q,np.array([at]),[],own,np.zeros(1)))
    for (kind,pace),paths in sorted(lanes.items()):
        rule = dict(FLOW[kind],speed=pace)
        if not pace and "do" not in rule: rule.update(seats=[],pedals=[])   # nobody sits on what is parked
        pieces,riders = vehicles(rule)
        yield pieces,pace,paths,riders,rule


def full(hour,opens,lasts):
    """How full a shop is: empty as it opens and as it closes, fullest half way. One that never closes is always half full."""
    u = (hour-opens)%24/lasts
    return np.where(lasts>=24,.5,np.where(u<1,np.sin(np.pi*np.minimum(u,1))**.7,0))


def blocks(b):
    """The middle of each block of a grid, and how far apart they are."""
    return b.blocks


def frontage(b):
    """Which pavement each shop stands on, and how long each pavement is. On a grid the pavement goes round the block."""
    if hasattr(b,"near"): return b.near,b.long
    if not b.lines:
        centres,pitch = blocks(b)
        b.near = cKDTree(centres[:,:2]).query(b.draws[:,:2])[1] if len(b.draws) else np.zeros(0,int)
        b.long = np.full(len(centres),4*(pitch-22))
        return b.near,b.long
    b.long = np.array([np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p,*_ in b.walks])
    b.near = np.full(len(b.draws),-1)
    kerbs = [i for i,(_,room,*_) in enumerate(b.walks) if room]
    if len(b.near) and kerbs:
        own = np.concatenate([np.full(len(b.walks[i][0]),i) for i in kerbs])
        far,at = cKDTree(np.concatenate([b.walks[i][0][:,:2] for i in kerbs])).query(b.draws[:,:2],distance_upper_bound=9)
        b.near[far<9] = own[at[far<9]]
    return b.near,b.long


def stir(b,hour,people,guests):
    """How many are out on each pavement at this hour. Some are only on their way, by the metre. The rest come for the shops
    that are open, two for each guest inside. Where a pavement is narrow, a good part of them walks in the road beside it."""
    near,long = frontage(b)
    n,on = np.zeros((2,len(long)))
    came = near>=0
    np.add.at(on,near[came],2*guests*full(hour,*b.draws[came,5:7].T)*b.draws[came,7])
    if not b.lines: return on                             # those on their way walk there already
    for i,(_,room,beside,*_) in enumerate(b.walks):
        if room: n[i] += people*long[i]/17+on[i]
        else:
            n[i] += .4*on[beside]
            n[beside] -= .4*on[beside]
    return n


def busiest(b):
    """The most that any hour brings to each pavement."""
    if not hasattr(b,"most"): b.most = np.max([stir(b,h,1,1) for h in range(24)],0) if len(frontage(b)[1]) else np.zeros(0)
    return b.most


@lru_cache(maxsize=6)
def walkers(mesh,density,seed,cold,wind):
    """Everybody of the busiest hour, crowd by crowd, with the pavement each walks on and the number each has there. Those
    of a grid who are only on their way have none."""
    made = whole(walking,mesh,density,seed,cold,wind)
    if not made: return ()
    crowds,rows,posts = made
    law,first = lru_cache(maxsize=4)(passing(np.concatenate([c.speed for c,*_ in crowds]),rows,posts)),0
    for people,*_ in crowds:
        people.aside = lambda t,mine=slice(first,first+people.count): law(t)[mine]
        first += people.count
    return crowds


def walking(mesh,density,seed,cold,wind):
    from .crowd import BROAD,Crowd,road,streets,strolling
    rng = np.random.default_rng(seed)
    counts,room = np.ceil(busiest(mesh)*density),frontage(mesh)[1]/1.35       # no more than have room to walk
    for i,(_,_,beside,*_) in enumerate(mesh.walks if mesh.lines else ()):
        if beside is not None: counts[i] += max(0,counts[beside]-room[beside])       # the rest step down into the road
    counts = np.minimum(counts,room).astype(int)
    n = counts.sum()
    if not n and mesh.lines: return ()
    own = np.repeat(np.arange(len(counts)),counts)
    die = ((np.arange(n)-np.repeat(np.cumsum(counts)-counts,counts))*GOLD+.37)%1
    waiting = lingering(mesh,density,seed,cold,wind)
    among = [waiting[0]] if waiting else []
    # The files of each pavement: who walks in it, its line, how far along that each begins and which way he goes.
    files,crowds,side = [],[],lambda n: np.random.default_rng([seed,71]).uniform(-.17,.17,n)
    if mesh.lines:
        item = dict(**mesh.walkers,count=int(n),seed=seed)
        if cold and "cast" not in item: item.setdefault("who","winter")
        lanes,own_side,first = [],side(n),0
        for i,((p,room,*_,broad),count) in enumerate(zip(mesh.walks,counts)):
            if not count: continue
            found = list(road(p,broad,count,rng))
            for ids,q,d,a,start,sign,closed in found:
                # Anywhere there is room, so that they bunch and leave gaps and do not queue.
                slots = max(len(ids),int(d[-1]/.95))
                start = (np.sort(rng.choice(slots,len(ids),replace=False))+.5+rng.uniform(-.05,.05,len(ids)))*d[-1]/slots
                way = np.full(len(ids),sign)
                if len(found)==1 and room:
                    # Where only one has room they still come from both ends, and keep to their right.
                    way = np.where(rng.random(len(ids))<.5,1,-1)
                    own_side[first+ids] -= .1
                lanes.extend((first+ids[way==s],q,d,a,start[way==s],s,closed) for s in (1,-1) if (way==s).any())
                files.append((i,p,broad,first+ids,q,d,a,start,way))
            first += count
        crowds = [(Crowd(item,wind=wind,files=lanes,among=among),own,die)]
    else:
        # Round the blocks of a grid go those on their way and those who come for the shops, on the same pavement.
        out = copy(streets(mesh,density,seed,cold,wind))
        crowds,first,centres = [(out,None,None)],0,blocks(mesh)[0]*[1,1,0]
        if n: crowds.append((strolling(mesh,1,seed,cold,wind,own,[*among,out]),own,die))
        for people,*_ in crowds:
            at,middle = cKDTree(centres).query(people.offset*[1,1,0])[1],np.mean([q for _,q,*_ in people.lanes],0)
            for ids,q,d,a,start,sign,_ in people.lanes:
                for i in np.unique(at[ids]):
                    mine = at[ids]==i
                    files.append((i,middle+centres[i],BROAD,first+ids[mine],q+centres[i],d,a,start[mine],np.full(mine.sum(),sign)))
            first += people.count
        own_side = side(first)
    rows,posts = np.tile([len(counts),0,0,1.,0,0,0],(first,1)),[]            # whoever is in no file stays as he is
    for i,p,broad,ids,q,d,a,start,way in files:
        across = np.stack((np.cos(a),np.sin(a)),1)
        shift = (q[0,:2]-p[0,:2])@across[0]
        full = np.ones(len(ids))
        rows[ids] = np.column_stack((i*full,start,way,d[-1]*full,shift*full,shift+way*own_side[ids],broad/2*full))
        if waiting:
            u = np.arange(0,d[-1],.25)
            far,k = cKDTree(np.stack([np.interp(u,d,v) for v in q[:,:2].T],1)).query(waiting[0].base[:,:2],distance_upper_bound=3)
            for spot,k in zip(waiting[0].base[far<3,:2],k[far<3]):
                beside = (spot-[np.interp(u[k],d,v) for v in q[:,:2].T])@[np.interp(u[k],d,v) for v in across.T]
                posts.append((i,u[k]/d[-1],shift+beside))
    return crowds,rows,np.reshape(posts,(-1,3))


def passing(speed,rows,posts):
    """How far beside their lines people walk at a time. Two who come abreast make room for each other, two who meet do so earlier and
    each to their right, and all go round those who stand. Whoever is at home at this hour counts as well, so that nobody jumps when they come out."""
    street,start,sign,long,shift,rest,half = rows.T
    moving = speed!=0
    n,ease = len(rows),lambda x: np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
    whole = np.zeros(int(max(street))+1)
    whole[street.astype(int)] = long
    fixed = posts[:,1]*whole[posts[:,0].astype(int)]+1e4*posts[:,0]
    def aside(t):
        u = (start+sign*t*speed)/long%1
        end = ease(np.minimum(u,1-u)*long/3)                  # at the ends of a street they come and go
        u = np.concatenate((u*whole[street.astype(int)]+1e4*street,fixed))
        i,j = np.sort(cKDTree(u[:,None]).query_pairs(6,output_type="ndarray"),1).T
        far = abs(u[i]-u[j])
        both,post = j<n,(i<n)&(j>=n)&(far<3.2)
        a,b = i[both],j[both]
        gap = rest[a]-rest[b]
        meet = sign[a]!=sign[b]
        way = np.where(meet&(abs(gap)<.15),-sign[a],np.where(gap<0,-1,1))
        # One walker makes all the room when the other stands still.
        share = np.where(moving[a]==moving[b],.5,moving[a])
        push = np.maximum(0,.62-gap*way)*way*ease(np.where(meet,(6-far[both])/4.4,(1.9-far[both])/1.5))*end[a]*end[b]
        y = rest+np.bincount(a,push*share,n)-np.bincount(b,push*(1-share),n)
        y = np.clip(y,-half,half)
        a,side = i[post],posts[j[post]-n,2]
        for way in (1,-1):
            out = np.zeros(n)
            np.maximum.at(out,a,(side*way>0)*ease((3.2-far[post])/2.4)*np.maximum(0,y[a]*way-(side*way-.5))*end[a])
            y = y-way*out
        return sign*(np.clip(y,-half,half)-shift)
    return aside


@lru_cache(maxsize=6)
def lingering(mesh,density,seed,cold,wind):
    """Those who stand before the shops people stay at, in twos and threes at the kerb, where they are in nobody's way."""
    return whole(waiting,mesh,density,seed,cold,wind)


def waiting(mesh,density,seed,cold,wind):
    from .crowd import Crowd
    near,_ = frontage(mesh)
    r = np.random.default_rng([seed,83])
    posts = cKDTree(np.vstack((mesh.feet,[1e9,1e9])))
    places,own,number = [],[],[]
    for i in np.flatnonzero((near>=0)&(mesh.draws[:,8]>0)):
        x,y,nx,ny,width,*_,stay = mesh.draws[i]
        if mesh.lines: line,room = mesh.walks[near[i]][:2]
        else:
            # On a grid the middle of the pavement is as far from the middle of its block on every side.
            centres,pitch = blocks(mesh)
            line,room = np.array([[*([x,y]+np.array([nx,ny])*(pitch*.5-11-([x,y]-centres[near[i],:2])@[nx,ny])),.16]]),1.65
        if room<1.05: continue
        k = np.argmin(np.hypot(*(line[:,:2]-[x,y]).T))
        n,j = int(np.ceil(stay*density)),0
        along = r.uniform(-.2,.2)*width
        while j<n:
            many = min(n-j,2 if r.random()<.45 or room<1.4 else 3)
            at = line[k,:2]+np.array([nx,ny])*(room-.45)+np.array([-ny,nx])*along
            along += (1.7 if along<0 else -1.7)*(1+j//4)
            if posts.query(at)[0]>.75 and not (places and np.min(np.hypot(*(np.array(places)[:,:2]-at).T))<.75):     # nor in the next shop's group
                turn = r.uniform(0,2*np.pi)
                if room<1.4: turn = np.arctan2(-ny,-nx)+.1*(turn-np.pi)     # along a narrow pavement, so that others can pass
                for e in range(many):
                    a = turn+2*np.pi*e/many+r.uniform(-.3,.3)
                    out = np.array([np.sin(a),-np.cos(a)])*(.40 if many<3 else .47)
                    places.append((*(at+out).tolist(),float(line[k,2]),float(np.degrees(a)+180+r.uniform(-16,16))))
                    own.append(i)
                    number.append((j+e+.5)/stay)
            j += many
    if not places: return
    item = dict(places=places,do=["talk","talk","idle"],seed=seed+5)
    if cold: item["who"] = "winter"
    return Crowd(item,wind=wind,among=()),np.array(own),np.array(number)


_free = OrderedDict()


def free(host,bodies,find):
    """What find(passage) says of these bodies of a town: who stays clear of the lens through the whole film. Whoever does not is
    left out from its first moment to its last, so nothing comes or goes. Asked once for each film."""
    from .lens import past
    rows = past(host)
    if not len(rows): return
    known = rows.tobytes(),id(bodies)
    if known not in _free:
        _free[known] = find(rows),bodies                        # held, so that no other thing gets its number
        if len(_free)>64: _free.popitem(last=False)
    return _free[known][0]


def met(rows,at,ahead,size,clear=None):
    """Whether the lens comes within reach of each of these bodies. `at` and `ahead` are where they are and point at each row of
    the passage. `size` is half a width, how far they go to the front and back, and their height."""
    from .lens import CLEAR
    if clear is None: clear = CLEAR
    way = rows[:,None,1:]-at
    along = (way[...,:2]*ahead).sum(-1)
    aside = way[...,0]*ahead[...,1]-way[...,1]*ahead[...,0]
    wide,front,back,high = np.asarray(size,float).T
    return ((abs(aside)<wide+clear)&(along<front+CLEAR)&(along>-back-CLEAR)&(way[...,2]>-CLEAR)&(way[...,2]<high+CLEAR)).any(0)


def girth(kind,spare=.12):
    s = row(kind)
    front = s["axles"]/2+s["nose"]
    return s["width"]/2+spare,front,s["length"]-front,s["height"]


def bulk(pieces,rule,spare=.12):
    """How much room a vehicle of a stream takes, with whoever rides it."""
    sizes = [girth(k,spare) for k in (rule["car"] if isinstance(rule.get("car"),list) else [rule["car"]])] if "car" in rule else []
    for mesh,axle,_ in pieces:
        p = mesh.positions+(axle[:2]+axle[-1:] if axle and len(axle)==3 else axle[:3] if axle else [0,0,0])
        sizes.append((abs(p[:,0]).max(),p[:,1].max(),-p[:,1].min(),p[:,2].max()))
    for x,y,z,*_ in rule.get("seats",[]): sizes.append((abs(x)+.35,y+.4,.4-y,z+1.8))
    return np.max(sizes,0)


def gone(length,start,speed,waits,t):
    """How far along its street each one is, at one time or at a column of them. It holds short of a crossing where it gives way."""
    along = (start+t*speed)%length[-1]
    for crossing,other,pace,gap in waits:
        to = (crossing-along)/speed
        period = gap/abs(pace)
        after = ((t+to)-(other-.26*gap)/pace+period/2)%period-period/2
        clear = min(period*.45,2.4/abs(speed)+2.4/abs(pace))
        delay = np.where(abs(after)<clear,clear-after,0)
        # Hold short of the crossing, then take up the lost time before the loop ends.
        room = (length[-1]-crossing if speed>0 else crossing)/abs(speed)
        wait = np.clip(min(4/abs(speed),room*.6)-to,0,delay)*np.clip((room+to)/max(.01,room*.65),0,1)
        along -= speed*wait
    return along


class Course:
    """Who can stay in one lane through the film, and on which side of the camera."""

    def __init__(self,path,speed,size,rows):
        from .lens import CLEAR, PASS
        self.path,self.speed,self.rows = path,speed,rows
        start = path[2]
        self.need,self.high = size[0]+PASS+.02,size[3]+CLEAR
        need,times = self.need,rows[:,0]
        side,stays = None,np.ones(len(start),bool)
        if len(path)>4 and speed:
            _,(a,p,c) = self.going(rows[:,:1])
            off,much = self.pressed(p,norm((c-a)[...,:2]),rows[:,None,1:])
            push = much*np.maximum(0,need-np.abs(off))
            side = np.where(off<0,-1.,1.)
            cut = np.r_[True,np.diff(times)<=.005]
            for j in np.flatnonzero(push.any(0)):
                on = much[:,j]>0
                meeting = np.cumsum(on&(cut|~np.r_[False,on[:-1]]))*on
                for k in range(1,meeting.max()+1):
                    i = np.flatnonzero(meeting==k)
                    side[i,j] = side[i[push[i,j].argmax()],j]            # where it is tightest
            # Nobody swerves further than past somebody right in front of them.
            stays = ~(much*(need-side*off)>need+.05).any(0)
            side[:-1] = np.where(much[:-1]>0,side[:-1],side[1:])         # from here to the next row
        self.side = side
        p,way,_ = self(rows[:,:1])
        self.stays = stays&~met(rows,p,norm(way[...,:2]),size,PASS if speed and len(path)>4 else None)

    def going(self,t):
        length,q,start,waits = self.path[:4]
        along = gone(length,start,self.speed,waits,t)
        a,p,c = (np.stack([np.interp(along+d,length,x) for x in q.T],-1) for d in (-.4,0,.4))
        return along,(a,p,c)

    def pressed(self,p,ahead,lens):
        """How far to the side the lens is, and how much that matters here."""
        far = lens-p
        near = np.clip(1.25-np.abs((far[...,:2]*ahead).sum(-1))/11,0,1)
        low = np.clip((self.high+2-np.abs(far[...,2]))/2,0,1)
        return far[...,0]*ahead[...,1]-far[...,1]*ahead[...,0],near*near*(3-2*near)*low*low*(3-2*low)

    def __call__(self,t):
        side,need,rows = self.side,self.need,self.rows
        times = rows[:,0]
        along,(a,p,c) = self.going(t)
        if side is not None:
            when = np.asarray(t,float)[...,0] if np.ndim(t) else t
            lens = np.stack([np.interp(when,times,x) for x in rows[:,1:].T],-1)[...,None,:]
            to = side[np.clip(np.searchsorted(times,when,"right")-1,0,max(0,len(times)-2))]
            ahead = norm((c-a)[...,:2])
            def steered(v):
                off,much = self.pressed(v,ahead,lens)
                aside = to*much*np.maximum(0,need-to*off)
                return v-np.stack((ahead[...,1]*aside,-ahead[...,0]*aside,0*aside),-1)
            a,p,c = map(steered,(a,p,c))
        return p,(c-a)*(1 if self.speed>=0 else -1),along


def fleet(tracks,sizes,rows):
    """All that drives and is parked in the streets, stream by stream: how each lane goes and who of it is there. Whoever would touch
    the lens is left out for the whole film. So is, of two that would touch, the one that comes later in the day."""
    if not tracks: return []
    lanes = [(speed,paths,size,bulk(q,rule,0)) for (q,speed,paths,_,rule),size in zip(tracks,sizes)]
    return whole(streams,lanes,rows) if len(rows)>1 else streams(lanes,rows)


def stream(rows,lane):
    speed,paths,size,_ = lane
    return [Course(path,speed,size,rows) for path in paths]


def streams(lanes,rows):
    goes = each(partial(stream,rows),lanes)
    kept = [np.concatenate([at.stays for at in group]) for group in goes]
    fast = [(abs(speed),size[0]) for speed,_,_,size in lanes if speed]
    if not fast or rows[-1,0]<=rows[0,0]: return list(zip(goes,kept))
    # So often that two which meet head on come no more than half a width closer between two looks.
    step = max(.002,min(half for _,half in fast)/2/max(pace for pace,_ in fast))
    times = np.linspace(rows[0,0],rows[-1,0],2+int((rows[-1,0]-rows[0,0])/step))[:,None]
    first,clash,rank = np.cumsum([0,*map(len,kept)]),set(),[]
    for _,paths,*_ in lanes: rank.extend(d for q in paths for d in (q[5] if len(q)>4 else np.zeros(len(q[2]))))
    traffic = [(speed,size,group,k) for (speed,_,_,size),group,k in zip(lanes,goes,first)]
    parked = circles(traffic,times[:1],False)
    for pairs in each(partial(clashes,traffic,parked),np.array_split(times,1+len(times)//64)):
        clash.update(pairs)
    order,others = np.lexsort((np.arange(first[-1]),rank)).argsort(),{}
    for a,c in clash:
        a,c = sorted((a,c),key=lambda k:order[k])
        others.setdefault(c,set()).add(a)
    there = np.concatenate(kept)
    for k in sorted(others,key=lambda k:order[k]): there[k] = not any(there[j] for j in others[k])
    return list(zip(goes,np.split(there,first[1:-1])))


def circles(traffic,t,moving):
    """A row of circles as wide as it is for each vehicle, and whose they are."""
    out,kept = [],[]
    for speed,(half,front,back,_),group,k in traffic:
        kept.extend(at.stays for at in group)
        if bool(speed)!=moving: continue
        along = np.linspace(half-back,front-half,max(1,int(np.ceil((front+back)/(2*half)))))
        for at in group:
            n = len(at.stays)
            p,way,_ = at(t)
            out.append(((p[:,:,None]+norm(way)[:,:,None]*along[:,None]).reshape(len(t),-1,3),np.full(n*len(along),half),np.repeat(np.arange(n)+k,len(along))))
            k += n
    if not out: return np.zeros((len(t),0,3)),np.zeros(0),np.zeros(0,int)
    p,wide,own = np.concatenate([q[0] for q in out],1),*(np.concatenate([q[i] for q in out]) for i in (1,2))
    here = np.concatenate(kept)[own]
    return p[:,here],wide[here],own[here]


def clashes(traffic,parked,t):
    moving,wide,own = circles(traffic,t,True)
    still,wide_,own_ = parked
    wide,own = np.r_[wide,wide_],np.r_[own,own_]
    clash = set()
    for p in moving:
        p = np.concatenate((p,still[0]))
        a,c = cKDTree(p).query_pairs(2*wide.max(initial=0),output_type="ndarray").T
        hit = (own[a]!=own[c])&(np.linalg.norm(p[a]-p[c],axis=1)<wide[a]+wide[c])
        clash.update(zip(own[a[hit]].tolist(),own[c[hit]].tolist()))
    return clash


def standing(rows,places,street_z=None):
    """Which of those standing here are clear of the whole camera passage."""
    at = np.asarray(places,float)[:,:3]
    if street_z:
        at = at.copy()
        at[:,2] += street_z(at[:,:2])
    return ~met(rows,at[None],np.array([0.,1.]),(.35,.35,.35,1.9))


def unmet(host,places):
    kept = free(host,places,lambda rows: standing(rows,places,host.mesh.about["street_z"]))
    return np.ones(len(places),bool) if kept is None else kept


def shop_staff(host,folk):
    """Keep all the shops of a town in one entry, so they cannot evict one another."""
    if not folk: return ()
    kept = free(host,folk,lambda rows: [standing(rows,places) for _,places in folk])
    if kept is None: kept = (np.ones(len(places),bool) for _,places in folk)
    return zip(folk,kept)


def on_foot(scene,host,name,seed):
    state = getattr(scene,"world",{})
    share,guests = state.get("people",1),state.get("guests",state.get("people",1))
    if getattr(scene,"still",False) or not (share or guests) or not host.mesh.lines and not len(blocks(host.mesh)[0]): return
    weather = state.get("temperature",20)<9,tuple(state.get("wind",(0,0)))
    many = np.ceil(max(share,guests))
    town,hour = host.mesh,state.get("hour",19)
    for people,own,die in walkers(town,many,seed,*weather):
        if own is None: yield (people,name,share/many)
        else: yield (people,name if town.lines else name+".guests",die<(stir(town,hour,share,guests)/np.maximum(1e-9,busiest(town)*many))[own])
    if made:=lingering(town,many,seed,*weather):
        people,own,number = made
        yield (people,name+".lingering",(number<guests*full(hour,*town.draws[own,5:7].T))&unmet(host,people.base))


def pavement(scene,host,t,name,seed,eye,fov,pixels=1080):
    """Those on foot, as drawings for crowd.at_once()."""
    for people,label,there in on_foot(scene,host,name,seed):
        if people is not None and np.any(there>0): yield people.drawing(t,label,eye,host.transform[None],np.asarray(host.position)[None],None,
                                                                        host.casts_shadow,host.material.tag,True,fov,pixels,there,street_z=host.mesh.about["street_z"])


def flowing(host,t,life,lens=None):
    """A row for every vehicle of each stream, at one moment or a column of moments, as the town sees it: where it is, where it points,
    its lap, how far it has rolled and whether it is there. `lens` is where the eye is when no film is known."""
    mesh = host.mesh
    if not hasattr(mesh.pavement,"sizes"): mesh.pavement.sizes = [bulk(q[0],q[-1]) for q in mesh.tracks]
    sizes = mesh.pavement.sizes
    moves = free(host,mesh.tracks,partial(fleet,mesh.tracks,sizes)) or fleet(mesh.tracks,sizes,np.array([[t,*lens]]))
    for i,((_,speed,paths,_,rule),(goes,stays)) in enumerate(zip(mesh.tracks,moves)):
        if not speed and np.ndim(t): continue                    # what is parked makes no sound
        rows = []
        for go,(length,q,start,waits,*lane) in zip(goes,paths):
            p,way,along = go(t)
            lap = np.floor((start+t*speed)/length[-1])
            rows.append((p,way,lap,(along-start+length[-1]*lap)*np.sign(speed),lane[1]<life(lane[0],rule,speed) if lane else np.ones_like(along,bool)))
        at,way,laps,travel,there = (np.concatenate(x,1 if np.ndim(t) else 0) for x in zip(*rows))
        there = there&stays
        if there.any(): yield i,at,way,laps,travel,there


def activity(mesh,state):
    hour = state.get("hour",19)
    busy = busiest(mesh.pavement)
    now = stir(mesh.pavement,hour,state.get("people",1),state.get("guests",1))
    def life(own,rule,speed):
        share = mesh.share
        if share is None: share = now[own].sum()/max(1e-9,2*busy[own].sum()) if speed else 1
        if "hours" in rule:
            start,end = rule["hours"]
            share *= full(hour,start,(end-start)%24 or 24)>0
        return share
    return life


def grid(mesh,east,way,fixed,start,t):
    loop = mesh.size-16
    travel = start+way*t*10.5
    along = (travel+loop/2)%loop-loop/2
    p = np.stack(np.broadcast_arrays(np.where(east,along,fixed),np.where(east,fixed,along),.015),-1)
    if mesh.street_z: p[...,2] += mesh.street_z(p.reshape(-1,3)[:,:2]).reshape(along.shape)
    return p,travel*way,np.floor((travel+loop/2)/loop).astype(int)


def clear_grid(mesh,rows,group):
    car,east,way,fixed,start = group
    p,_,_ = grid(mesh,east,way,fixed,start,rows[:,:1])
    return ~met(rows,p,np.stack((way*east,way*(1-east)),1),np.max([girth(k) for k in LANES[car]],0))


def clear_lane(host,group):
    """Which cars of a lane of a grid stay clear of the lens."""
    lanes = host.mesh.lanes
    def clear(rows):
        road = SimpleNamespace(size=host.mesh.size,street_z=host.mesh.street_z)
        return whole(each,partial(clear_grid,road,rows),[lane[:5] for lane in lanes])
    kept = free(host,lanes,clear)
    if kept is None: return np.ones(len(group[4]),bool)
    return next(mask for lane,mask in zip(lanes,kept) if lane is group)


def ride(scene,host,t,name,town,daylight,eye,fov,pixels=1080,target=None):
    """Puts everything on wheels into the scene. Gives who rides, as drawings for crowd.at_once() and what to call them."""
    aboard = []
    mesh = host.mesh
    life = activity(mesh,getattr(scene,"world",{})) if mesh.tracks else None
    for i,at,delta,laps,travel,there in flowing(host,t,life,(np.asarray(eye)-host.position)@host.transform):
        pieces,speed,_,riders,rule = mesh.tracks[i]
        angle = np.arctan2(-delta[:,0],delta[:,1])
        pitch = np.arctan2(delta[:,2],np.linalg.norm(delta[:,:2],axis=1))
        turn = host.transform@(turns([0,0,1],angle)@turns([1,0,0],pitch))
        at = at@host.transform.T+host.position
        ids = np.arange(len(at))+len(at)*laps.astype(int)
        at,turn,ids,travel,number = at[there],turn[there],ids[there],travel[there],np.flatnonzero(there)*3+i
        if daylight and speed and any("lamp" in box for box in rule.get("boxes",())): beams(scene,(.7,.7,.04,.64,.04,.8),at,turn)
        if "car" in rule:
            kinds = rule["car"] if isinstance(rule["car"],list) else [rule["car"]]
            paint = np.array([pigment(c) for c in rule.get("paint",PAINTS)])
            which = np.floor(number*GOLD*7%1*len(kinds)).astype(int)
            drawn(scene,f"{name}.flow{i}.car",name,kinds,which,at,turn,paint[number%len(paint)],ids,travel,eye,fov,host.material.tag,host.casts_shadow,daylight,target)
            if speed: beams(scene,np.array([lights(k) for k in kinds])[which],at,turn) if daylight else None
        for k,people in enumerate(riders):
            mine = number%len(riders)==k
            if not mine.any(): continue
            aboard.append((people.drawing(t,name,eye,turn[mine],at[mine],None,host.casts_shadow,host.material.tag,True,fov,pixels,placements=ids[mine]),f".riders{i}.{k}"))
        for j,(body,axle,(coat,coats)) in enumerate(pieces):
            mine = number%coats==coat
            if not mine.any(): continue
            pos,rot = at[mine],turn[mine]
            if axle:
                pos = at+turn@axle[:3]
                rot = turn@turns([1,0,0],-travel/axle[-1])
            cars = Swarm(body,pos,rot,ids=ids[mine],tag=host.material.tag,shadow=host.casts_shadow)
            cars.owner,cars.known_as = name,f"{name}.flow{i}.{j}"
            cars.records[:,30] = -20
            scene.objects.append(cars)
    height = mesh.street_z or (lambda q: 0)
    lost = max(0,-getattr(scene,"world",{}).get("years",0))
    if lost and mesh.lanes:
        # The parked cars settle into the verge as the tyres go down.
        x,y = np.meshgrid(mesh.roads,mesh.roads[:-1]+mesh.pitch*.41)
        p = np.column_stack((x.ravel()+6.55,y.ravel(),np.full(x.size,-.14*min(1,lost/9))))
        p[:,2] += height(p[:,:2])
        kinds = STREET[:5]
        drawn(scene,f"{name}.parked",name,kinds,np.arange(len(p))%len(kinds),p@host.transform.T+host.position,host.transform@turns([0,0,1],.13*np.sin(p[:,1])),
              np.tile(pigment("#6d6652"),(len(p),1)),np.arange(len(p)),np.zeros(len(p)),eye,fov,traced=daylight,target=target)
    for group in mesh.lanes:
        car,east,way,fixed,start,paint,turn = group
        own = nth = np.arange(len(start))
        density = getattr(scene,"world",{}).get("traffic",1) if mesh.share is None else mesh.share
        if not lost and density<1:
            keep = (own*.618034+.37)%1<density
            if not keep.any(): continue
            east,way,fixed,start,paint,turn,own = (a[keep] for a in (east,way,fixed,start,paint,turn,own))
            # Lane clearance uses the original row. Lap IDs and models use the filtered order.
            nth = np.arange(len(start))
        at,travel,laps = grid(mesh,east,way,fixed,start,0 if lost else t)
        ids = nth+len(at)*laps
        if lost:
            at[:,2] -= .14*min(1,lost/9)
            turn = turn@turns([0,0,1],.17*np.sin(start))
        at, turn = at @ host.transform.T+host.position, host.transform @ turn
        kinds = LANES[car]
        if car==0:
            yellow = np.isclose(paint,pigment("#ffb52e"),atol=1e-4).all(axis=1)
            which = np.where(yellow,len(kinds)-1,np.floor(nth*GOLD*7%1*max(1,len(kinds)-1)).astype(int))
        else:
            which = np.zeros_like(nth)
        if not lost:
            keep = clear_lane(host,group)[own]
            if not keep.any(): continue
            at,turn,paint,ids,travel,which,fixed,east = (a[keep] for a in (at,turn,paint,ids,travel,which,fixed,east))
        parts = drawn(scene,f"{name}.cars{car}",name,kinds,which,at,turn,paint,ids,travel,eye,fov,host.material.tag,host.casts_shadow,daylight,target)
        if lost: continue
        lit = beams(scene,np.array([lights(k) for k in kinds])[which],at,turn) if daylight else None
        town.traffic.append((parts,fixed,east,lit))
        if daylight: continue
        # Without the sky's own light there are no lamps in the street either. Lay their pools on the road.
        beam = Swarm(POOL,at,turn,light=True,ids=ids,
                     data=np.array([lights(k)[0] for k in kinds])[which],tag=host.material.tag)
        beam.records[:,30] = -20
        beam.owner, beam.known_as = name, f"{name}.lights{car}"
        parts.append((len(scene.objects),np.arange(len(at))))
        scene.objects.append(beam)
    return aboard
