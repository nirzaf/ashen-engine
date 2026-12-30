"""One mesh for the blocks, swarms for trees, lamps and moving traffic.

A town is surveyed once: land, roads, plots, who lives there and the lamps. What the lens decides, mostly how finely a
house is drawn, waits as parts of their own. Each is drawn once for each thing the lens can ask of it, and a town is
those parts joined to the rest."""
import colorsys,json,os,sys,tempfile
from copy import copy
from functools import cache, lru_cache, partial
from types import SimpleNamespace
from zlib import crc32
import numpy as np
from .crew import every, once
from .later import Later
from .once import lasting
from . import skyline
from .schema import LIGHTS, ROOFTOP, Unwritten
from .traffic import lanes, pavement, ride, ring, routes, shop_staff

from .sculpt import Figure, norm, pigment, triangle_count
from .swarm import Swarm, turns
from .world import settle
from .schema import LIFE, ROOMS, TRADES, HOME, FRONT, GAPS, PARTS, SIGNS, STACK, STYLES, DISTRICTS, TOWNS
from .shops import SEEN, boarded, fitted, leases, rooms as showrooms, panes, shine

ROAD, WALK, ROOM, FACE, LAID, COURSE, TRIM, ROOF, LAMP, SIGN, AWNING, SIGNAL, DOOR, CAR, GRASS, PANE = range(16)
QUADS = [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]]
CORNERS = np.array([[x,y,z] for z in (-1,1) for x,y in ((-1,1),(1,1),(1,-1),(-1,-1))]).T*.5
WATER = 7+128*31
SLATE, IRON, LIGHT, HOMELY = "#424750", "#34343a", "#ffdfae", "#ffab5c"


CLOTH = ["#7c2525","#245c52","#404b60","#bd7928","#e0c6a0"]
# What a part of a town hands on besides its faces, in the order it was drawn.
LISTS = "signs","weeds","steam","roots","roofs","folk","spill"


def rect(w,d):
    return np.array([[w,-d],[w,d],[-w,d],[-w,-d]])*.5


# Roof sections are height, half span and (when different) half depth, all as shares.
ROOFS = dict(flat=[[0,1],[1,1]],gable=[[0,1],[1,0,1]],hip=[[0,1],[1,0,.48]],
             mansard=[[0,1],[.66,.79],[1,.24]],spire=[[0,1],[1,0]],
             thatch=[[0,1],[.15,.88],[.82,.23,.82],[1,0,.72]],
             dome=[[float(np.sin(a)),float(np.cos(a))] for a in np.linspace(0,np.pi/2,13)])


def row(book, value):
    fields = dict(like=value) if isinstance(value,str) else dict(value or {})
    base = fields.pop("like",None)
    if base is None: return fields
    if base not in book: raise ValueError(f"Unknown {base}. Start with {next(iter(book))} or give fields")
    if "storeys" in fields and "height" not in fields and "height" in book[base]: fields["height"] = None
    for k in ("front","fill"):
        if k in fields: fields[k] = {**book[base].get(k,{}),**fields[k]}
    return {**book[base],**fields}


def positions(spec,path,spacing):
    """Where along its wall a sign hangs, as the bay and the metres from the middle. One with a rhythm hangs in many bays."""
    side = spec.get("side",0)
    if not 0<=side<len(path): raise ValueError(f"Give sign side from 0 to {len(path)-1} on this wall")
    length = np.linalg.norm(path[(side+1)%len(path)]-path[side])
    count = max(1,round(length/spacing))
    at = spec.get("at","middle")
    bays = range(0,count,spec["rhythm"]) if "rhythm" in spec else [count//2 if at=="middle" else at]
    return [(k,spec.get("across",(k+.5)*length/count-length/2 if "rhythm" in spec or "at" in spec else 0)) for k in bays]


def free(hung,juts,street,signs):
    """Signs, each where nothing is in its way. One that hangs out over the street goes to the nearest gap between balconies,
    lamps and other signs, or under the balconies if there is no gap. With no room there either no shop hangs one.
    A sign somebody asked for always hangs, out before the balconies beside it, where no rail covers it."""
    for spec,path,lo,h,spacing,*rest,asked in sorted(hung,key=lambda q:not q[-1]):
        if abs(spec.get("turn",0))!=90:
            yield spec,path,lo,h,spacing,*rest
            continue
        side = spec.get("side",0)
        length = np.linalg.norm(path[(side+1)%len(path)]-path[side])
        tall,wide = spec.get("height",min(.79,h*.164))/2+.08,spec.get("depth",.074)/2+.12
        w = spec.get("width",min(4,length/max(1,round(length/spacing))*.82))
        for k,want in positions(spec,path,spacing):
            there,others = ([q[1:] for q in v if q[0]==side] for v in (juts,signs))
            z,out = lo+h*spec.get("up",.79),spec.get("out",.23)
            if asked:
                beside = [d for x,v,a,c,d in there if z-tall<c and z+tall>a and abs(want-x)<v+wide+1.2]
                out,there = max([out,*(d+.1+w/2 for d in beside)]),[]
            there += others
            left,right = spec.get("within",length*np.array([-.45,.45]))
            under = min((a for *_,a,_,_ in there if a>lo+h*.7),default=0)-tall
            for z in (z,) if asked else (z,under):
                if not asked and z-tall<street+2.2: continue
                # Room beside it to look at its letters: the further something stands out before them, the more.
                near = [(x,v+wide+.7*min(w,d-out+w/2)) for x,v,a,c,d in there if z-tall<c and z+tall>a and d>out-w/2]
                gaps = [x for x in (want,*(x+e*(v+.001) for x,v in near for e in (-1,1)))
                        if (x==want or left<=x<=right) and all(abs(x-y)>=v for y,v in near)]
                if gaps: break
            else:
                if not asked: continue
                gaps = [want]
            x = min(gaps,key=lambda x:abs(x-want))
            signs.append((side,x,.7,z-tall,z+tall,out+w/2))
            one = {k_:v for k_,v in spec.items() if k_ not in ("rhythm","at")}
            if isinstance(one.get("back"),list): one["back"] = one["back"][(k+rest[-1])%len(one["back"])]
            yield {**one,"across":x,"up":(z-lo)/h,"out":out,"width":w},path,lo,h,spacing,*rest


def lettering(b,spec,path,lo,h,spacing,r,pixel,number):
    from ashen_core import Mesh
    from .sculpt import Sculpt, rotate
    from .scene import _bulb, Surface
    side = spec.get("side",0)
    places = positions(spec,path,spacing)
    a,c = path[side],path[(side+1)%len(path)]
    u,length = norm(c-a),np.linalg.norm(c-a)
    v = u[::-1]*[1,-1]
    if "fill" in spec: spec = {"width":length*spec["fill"][0],"height":h*spec["fill"][1],**spec}
    bay = length/max(1,round(length/spacing))
    w,height = spec.get("width",min(4,bay*.82)),spec.get("height",min(.79,h*.164))
    depth,out,glow = spec.get("depth",.074 if height<2 else .22),spec.get("out",.23),spec.get("glow",0)
    turn = rotate(0,0,np.degrees(np.arctan2(*u[::-1]))+spec.get("turn",0))
    for k,x in places:
        if r.random()>=spec.get("chance",1): continue
        pos = np.r_[(a+c)*.5+u*x+v*out,lo+h*spec.get("up",.79)]
        if getattr(b,"way",None) is not None:
            from .lens import CLEAR
            if (abs((b.way-pos)@turn)<np.array([w,depth,height])/2+CLEAR).all(1).any(): continue
        text = spec.get("text")
        if isinstance(text,list): text = text[number*1009%len(text)]     # next door takes another word, with no memory of this one
        label = spec.get("name",text or "sign")
        def add(what,mesh,material,shift,size=1,both=False,flat=False):
            for e in ((1,-1) if both and abs(spec.get("turn",0))==90 else (1,)):
                face = turn*[e,e,1]
                # Named by where it hangs, in decimetres along the wall and up. So it keeps its name whatever else comes or goes.
                place = f"{side}-{(x+length/2)*10:.0f}-{pos[2]*10:.0f}-{what}"+"-back"*(e<0)
                item = b.marks[-1][2],label,place,mesh,material,pos+face@shift,face*size
                if material.emission>1 and not isinstance(mesh,tuple): b.spill.append(thrown(*item[3:]))
                if flat:
                    # Spread the projected area of the strokes over one face.
                    p = mesh.positions*size+shift
                    low,high = p.min(0),p.max(0)
                    a,c,d = (p[mesh.corners] if hasattr(mesh,"corners") else p).reshape(-1,3,3).transpose(1,0,2)
                    area = abs(cross(c-a,d-a)[:,1]).sum()*.25
                    width,tall = np.maximum((high-low)[[0,2]],pixel)
                    amount = min(1,area/(width*tall))
                    ink = (*np.array(tint(material.color))*16777216*amount,-glow if glow else b.dice)
                    mid = pos+face@((low+high)*.5)
                    b.boards((SIGN if glow else TRIM,ink),mid[None,:2],mid[2],face[None,:2,0],-face[None,:2,1],np.array([width]),0,tall)
                else: b.signs.append(item)
        if spec.get("roof") and pixel<.106:
            for x in (-.36,.36):
                b.tube(TRIM,IRON,[(*(pos[:2]+u*w*x),z,.053) for z in (lo-.22,pos[2])])
        if out>.32 and pixel<.078: b.tube(TRIM,IRON,[(*(pos[:2]-v*d),pos[2]+height*.5,.039) for d in (out,0)])
        lines = spec.get("tubes",[])
        if "emblem" in spec:
            lines = [(np.asarray(q)*min(w,height)*.92).tolist() for q in spec["emblem"]]
            spec = {"radius":max(.03,.014*min(w,height)),**spec}
        words = text
        if words:
            from .letters import solid
            how = {k:spec[k] for k in ("font","spacing") if k in spec}
            def fit(text):
                p = solid(text,**how,bevel=0,depth=.04).positions
                return min(w*.83/max(.01,np.ptp(p[:,0])),height*.68/max(.01,np.ptp(p[:,2])))
            # On a sign that is taller than wide the letters stand one under the other, where that makes them larger.
            try:
                if height>1.4*w and len(text)>1 and "\n" not in text and fit(tall:="\n".join(text.replace(" ","")))>1.2*fit(text): text = tall
                letters = solid(text,**how,bevel=0,depth=.04)
            except Unwritten as problem:                                     # one sign nobody can write is no reason to have no town
                blank(str(problem))
                words,spec = False,{**spec,"back":spec.get("back") or "#1c1a19"}
        if back:=spec.get("back"):
            color = back[(k+number)%len(back)] if isinstance(back,list) else back
            if text or "picture" in spec or lines:
                b.boards((TRIM,color),pos[None,:2],pos[2],turn[None,:2,0],-turn[None,:2,1],np.array([w]),depth if depth>pixel or spec.get("turn") else 0,height)
            else: add("board",_bulb("box"),Surface(color,roughness=.32,emission=glow),[0,0,-height/2],[w,depth,height])
        ink = Surface(spec.get("color","#ffe6bc"),emission=glow)
        if words:
            p = letters.positions
            size = min(w*.83/max(.01,np.ptp(p[:,0])),height*.68/max(.01,np.ptp(p[:,2])))
            add("word",letters,ink,-(p.min(0)+p.max(0))*.5*size-[0,depth/2+.025,0],size,True,size<=pixel*5)
        if "picture" in spec:
            from .pictures import shine
            add("picture",(spec["picture"],w,height,spec.get("speed",1),spec.get("start",0)),Surface(**shine(glow)),[0,-depth/2-.008,-height/2])
        wire = Sculpt()
        for line in lines:
            if spec.get("fault") and r.random()<spec["fault"]: continue
            wire.tube([[x,0,z] for x,z in line],[spec.get("radius",.032)]*len(line),1,0,steps=max(4,round(8/(1+pixel*60))),guide=(0,1,0))
        if gap:=spec.get("bulbs"):
            for e in (-1,1):
                for x in np.linspace(-.46*w,.46*w,1+int(w/gap)):
                    wire.oval([x,0,e*height*.425],spec.get("radius",.036),1,0,steps=8)
        if wire.parts:
            p,n,_ = wire.arrays()
            add("tubes",settle(Mesh(p,n)),ink,[0,-depth/2-.04,0],both=True,flat=max(np.ptp(p,0))<=pixel*4)


@cache
def blank(problem):
    """Say why a sign shows no words, once for all who draw this film."""
    try: os.close(os.open(os.path.join(tempfile.gettempdir(),f"ashen-blank-{os.getpgid(0)}-{crc32(problem.encode()):x}"),os.O_CREAT|os.O_EXCL))
    except FileExistsError: return
    except OSError: pass
    print(f"{problem}. Until then the signs that say it are lit boards.",file=sys.stderr)


def thrown(mesh,look,at,turn):
    """What bright signs throw, from just before their faces. A picture shows a tube far darker than it is, or its color
    would burn out, so the wall beside it gets more than the look of it says: the brighter the tube, the more."""
    from .scene import glow
    lo,hi = np.min(mesh.positions,0),np.max(mesh.positions,0)
    x,y,z = (hi-lo)*np.linalg.norm(turn,axis=0)
    area = .1*(x*y+y*z+z*x)
    return glow(at+turn@((lo+hi)/2)-turn[:,1]/np.linalg.norm(turn[:,1])*(.2+y/2),look.color,area*look.emission**2,area**.5)


def hang(scene,host,t,name,carried=False):
    from .grow import places
    from .ways import put
    frames = places(host)
    turns,spots = frames[:,:,:3],frames[:,:,3]
    if len(rows:=getattr(host.mesh,"glows",())):
        # What it throws goes with the lamps of the street, however finely the house is drawn.
        axes = turns.transpose(0,2,1)
        rows = np.broadcast_to(rows,(len(frames),*rows.shape)).copy()
        rows[:,:,:2,:3] = rows[:,:,:2,:3]@axes[:,None]+spots[:,None,None]
        rows[:,:,3,:3] = rows[:,:,3,:3]@axes
        # Lamps of the street go on at dusk. A shop burns the same all day, and by day the eye takes in about a quarter of it.
        night = dusk(scene)
        rows[:,:,2,:3] *= np.where(np.arange(rows.shape[1])<getattr(host.mesh,"posts",0),night,.27*getattr(scene,"world",{}).get("lights",1)+.73*night)[:,None]
        if rows[:,:,2].any():
            if carried: vars(scene).setdefault("carried_glows",[]).append((name,rows.reshape(-1,4,4)))
            else: scene.glows = [*getattr(scene,"glows",()),*rows.reshape(-1,4,4)]
    from .pictures import panel,playing
    from ashen_core.scene import Instance
    from dataclasses import replace
    lost = max(0,-getattr(scene,"world",{}).get("years",0))
    for i,(at,source) in enumerate(host.mesh.steam if not lost else ()):
        from .scene import Surface
        one = Instance(source.at(t,getattr(scene,"wind",(0,0)),1),Surface("#bcc9d3"),at,np.eye(3)*1.7,False)
        one.traced = False
        one = put(one,turns,spots)
        one.owner,one.known_as = name,f"{name}.steam{i}"
        scene.objects.append(one)
    dim = .22+.78*dusk(scene) if host.mesh.signs and getattr(scene,"daylight",0) else 1     # tubes pale against the sun
    names, suffix = set(), {}
    for lot,label,place,mesh,look,at,turn in host.mesh.signs:
        if dim<1: look = replace(look,emission=look.emission*dim)
        if lost:
            fade = .21+.79*np.exp(-lost*.024)
            look = replace(look,emission=0,color="#"+bytes(round(v*fade) for v in bytes.fromhex(look.color[1:])).hex())
        if isinstance(mesh,tuple):
            source,w,h,speed,start = mesh
            mesh = panel(playing(source,start+t*speed),w,h)
        one = put(Instance(mesh,look,at,turn,True),turns,spots)
        scene.objects.append(one)
        one.owner,one.part = name,".".join(filter(None,(lot,str(label))))
        own = f"{name}.{one.part}.{place}"
        one.known_as = own
        while one.known_as in names:
            suffix[own] = suffix.get(own, 1)+1
            one.known_as = f"{own}-{suffix[own]}"
        names.add(one.known_as)


def outline(points):
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3: raise ValueError("Give a footprint of at least three XY pairs")
    if np.array_equal(p[0],p[-1]): p = p[:-1]
    x,y = p.T
    area = x@np.roll(y,-1)-y@np.roll(x,-1)
    if not area or (np.diff(p,axis=0)==0).all(1).any(): raise ValueError("Use distinct corners enclosing an area")
    return p if area>0 else p[::-1]


def floors(levels,sides=4):
    if not isinstance(levels,int): return levels
    if sides*levels*2>750000: raise ValueError("Use fewer storeys or a simpler footprint to fit 750000 triangles")
    return [3.2]*levels


def fittings(parts,opening=None):
    for name in parts:
        part = row(PARTS,name) if not isinstance(name,str) or name in PARTS else dict(object=name)
        for x,y,t,l,m,n,*look in part.get("boards",[]):
            if look and look[0]=="pane" and x==0: part.setdefault("cut",[l,t-n/2,t+n/2])
        if opening:
            if part.get("under",0)>opening[1]: continue
            if part.get("opening"): part = refit(part,opening)
        yield part


def refit(part,opening):
    """A window, or what hangs in and beside one, made for an opening of another width, sill and head."""
    wide,sill,head = opening
    w,low,high = PARTS["window"]["cut"]
    if not (0<wide<=1 and 0<=sill<head<=1): raise ValueError("Use opening=[width,sill,head] in shares, such as [.5,.25,.8]")
    def across(x): return np.interp(x,[-.6,-w/2,w/2,.6],[-.6,-wide/2,wide/2,.6])
    def up(t): return np.interp(t,[0,low,high,1],[0,sill,head,1])
    boards = []
    for x,y,t,l,m,n,*look in part.get("boards",[]):
        a,c,e,f = across(x-l/2),across(x+l/2),up(t-n/2),up(t+n/2)
        thin,flat = l<.06,n<.1                             # a post keeps its width and a sill its height
        boards.append([across(x),y,up(t),l if thin else c-a,m,n if flat else f-e,*look] if thin or flat else [(a+c)/2,y,(e+f)/2,c-a,m,f-e,*look])
    return dict(part,boards=boards,**(dict(cut=[wide,sill,head]) if part.get("cut") else {}))


def keeps(room,hour):
    """Whether somebody is in at this hour."""
    a,c = room.get("hours",[17,24]) or (0,0)          # no hours at all: closed for good
    return room.get("hours")!=[] and (hour-a)%24<((c-a)%24 or 24)


def use_(q):
    """The row of a room. Whatever has a sign or goods is a shop."""
    return row(ROOMS,{"like":"shop",**q} if isinstance(q,dict) and q.keys()&{"name","goods"} else q)


def mixed(h):
    """One whole number into another without any pattern, the same here as in townMix of the shaders."""
    h = np.array(h,"u8").astype("u4")
    for shift,by in ((16,0x7feb352d),(15,0x846ca68b)): h = (h^h>>shift)*np.uint32(by)
    return h^h>>16


def tenants(wall,bay,storey,office=False,late=0):
    """How late each window burns, up to 1023 for never, and who lives behind it. What townWindow of the shaders says too, so
    a house keeps its lights when it goes from panes to paint."""
    key = np.asarray(wall,"i8")*12582917
    row = key+317*np.asarray(storey,"i8")
    one,few = mixed(row+bay),mixed(row+bay//(5 if office else 2)+0x9e3779b9)
    busy = (.28+.4*(mixed(key)&1023)/1023)*(1,.6,.1,0)[late]
    rank = few%65536/65536+(one%65536/65536.-few%65536/65536)*(.41 if office else .78)
    return np.minimum(1023,np.floor(400*rank/np.maximum(.001,busy))),one>>22


def standard(s,levels,seed):
    """What the place is like for whoever lives on the top floor of a house."""
    return list(tenancy(s,levels,seed))[-1][3]


def tenancy(s,levels,seed):
    # Renewals are independent of the camera and of which neighbours were drawn.
    r = np.random.default_rng(seed)
    n = len(levels)
    dense = s.get("density",min(.86,.15+n*.086))
    trade = s.get("trade",.86 if s.get("shops") else .11*dense)
    uses = s.get("rooms")
    if uses is None:
        home = "office" if s.get("front",{}).get("mirror") else "flat"
        uses = ["shop" if r.random()<trade else home,home]
        if n>3 and r.random()<trade: uses.insert(1,r.choice(["office","workshop","hotel"]))
    money,freedom = s.get("wealth",.54),1-s.get("law",.35)
    tech,heat = s.get("technology",.23+.63*dense),s.get("climate",.61)
    years = abs(s.get("years",s["age"]*80))
    # Balconies hang in line above each other on the street and on the yard. The gap to a neighbour has no room for them.
    ledge = [dict(q,sides=sorted({2,*s.get("streets",range(4))}),ledge=True) for q in fittings([s["balcony"]] if s.get("balcony") else [])]
    for j in range(n):
        wealth = money+(s.get("above",money)-money)*j/max(1,n-1)
        use = uses[min(j,len(uses)-1)]
        if isinstance(use,list):
            if not use: raise ValueError("Give at least one use per floor, or rooms=[] for a bare wall")
            choices = [q for q in use if "goods" in use_(q)]
            use = use[s["lot"]%len(use) if not j and "lot" in s else r.integers(len(use))]
        else: choices = [use]
        room = use_(use)
        if "goods" in room and not j and not s.get("lift"): room["choices"] = choices
        opened = keeps(room,s["hour"])
        local = dict(height=min(1,sum(levels)/45),heat=heat,technology=tech,density=dense,freedom=freedom,need=1/(1+2*wealth),
                     age=years/(years+15),wealth=wealth,trade=trade)
        local.update(law=1-freedom,climate=heat,neon=s.get("neon",0))
        local["gallery"] = min(1,dense*(freedom**.5+.27*local["neon"]))
        parts = [] if "choices" in room else list(fittings(room.get("parts",[]),s.get("opening")))
        if "balcony" in s and (lives:=room.get("lives")):
            # Each flat is let to somebody. What they do with it is one draw from what people here do.
            share = np.cumsum([q.get("often",1)*np.prod([local[k]**v for k,v in q.get("chance",{}).items()]) for q in lives])
            parts.extend(dict(part,share=(a,c)) for q,a,c in zip(lives,np.r_[0,share]/share[-1],share/share[-1]) for part in fittings(q["parts"],s.get("opening")))
            parts[:0] = [q for q in ledge if j>=q.get("first",1)]
        elif "choices" not in room and (stock:=room.get("stock")): parts.extend(fittings(stock[r.integers(len(stock))]))
        for bay,use in room.get("bays",{}).items():
            other = row(ROOMS,use)
            parts[:0] = [dict(part,at=int(bay),room=other) for part in fittings(other.get("parts",[]))]
        if not j and not s.get("lift") and "rooms" not in s:
            parts.extend([dict(PARTS["planter"],at=0,chance=trade*.44),dict(PARTS["bin"],chance=dense*tech*.52),
                          dict(PARTS["notice"],chance=trade*freedom*.29)])
        yield room,parts,opened,local


def beside(windows,hour):
    return windows(hour=hour)


def lets(s,room,path,seed):
    """The shops along the walls of a house: how long each wall is, how many bays it has and who rents them."""
    widths = np.linalg.norm(onward(path)-path,axis=1)
    counts = np.maximum(1,np.rint(widths/room.get("bay",s["bay"])).astype(int))
    if "choices" not in room: return widths,counts,[]
    streets = [i for i in s.get("streets",range(len(path))) if i<len(path)]
    return widths,counts,leases(room["choices"],s.get("trades") or TRADES,counts,streets,s["number"],seed,partial(keeps,hour=s["hour"]),s.get("only",False))


def shopfronts(seed,s,xy,turn,hour):
    """The street floor of a house, whoever looks: its outline, how long and how divided its walls are, how high it is and its shops."""
    s = dict(s,hour=hour)
    s.setdefault("number",seed)
    if s.get("soffit") or s.get("abandoned",0)>.5 or not s.get("rooms",any(q.get("cut") and not q.get("entry") for q in fittings(s["parts"]))): return
    p,_,_,levels,_ = footprint(s,turn)
    widths,counts,shops = lets(s,next(tenancy(s,levels,seed))[0],p,seed)
    return p+xy,widths,counts,levels[0],shops


def throws(seed,s,xy,turn,z,hour):
    """The light its shop windows throw on the street: a tube along each shop, behind the glass line."""
    if front:=shopfronts(seed,s,xy,turn,hour):
        p,widths,counts,h,shops = front
        return shine(shops,p,widths,counts,z,h)
    return []


def draws(house):
    """What a house brings to the street: for each shop the middle of its front, the way it faces, its width, when it opens and
    for how long, how many are in it and how many of them stand before the door."""
    out = []
    if front:=shopfronts(*(house[k] for k in ("seed","s","xy","turn")),12):
        p,widths,counts,_,shops = front
        for _,i,j,k,t in shops:
            if not t["hours"]: continue
            a,c = t["hours"]
            u,bay = (p[(i+1)%len(p)]-p[i])/widths[i],widths[i]/counts[i]
            out.append((*(p[i]+u*(j+k)*bay/2),u[1],-u[0],(k-j)*bay,a,(c-a)%24 or 24,t["people"],t["linger"]))
    return out


def footprint(s,turn):
    """The outline of a house, its court and its storeys, and how large a pixel may be before a wall goes flat."""
    w,d = s["width"],s["depth"]
    if s.get("curve",0)*2>750000: raise ValueError("Use fewer sides for curve to fit 750000 triangles")
    a = np.array([np.cos(turn),np.sin(turn)])
    axes = np.array([a,[-a[1],a[0]]])
    wing = s.get("wings",0)
    if "footprint" in s: p = outline(s["footprint"])
    elif s.get("curve"): p = ring(s["curve"],.5,-np.pi/2)*[w,d]
    elif 0<wing<.5 and sum(floors(s["storeys"]))>21:
        a = 1-2*wing
        flank = np.array([[1,-1],[1,-a],[.72,-a],[.72,a],[1,a],[1,1]])
        p = np.roll(np.vstack((flank,-flank)),1,0)*[w/2,d/2]
    else: p = np.roll(rect(w,d),1,0)
    p = p@axes
    court = s.get("court")
    inside = outline(court)@axes if isinstance(court,list) else p*float(court or 0)
    levels = floors(s["storeys"],len(p))
    if not len(levels) or min(w,d,s["bay"],*levels)<=0: raise ValueError("Give positive widths, bay and storey heights")
    # A tall, deeply cut opening still casts a long shadow across the square.
    return p,inside,axes,levels,min(.084,.031+max(0,s["reveal"]-.24)*.22+max(0,np.mean(levels)-3.8)*.01)


def shape(s,xy,turn,z):
    """All of a house that the choice of its detail asks about."""
    p,inside,_,levels,resolution = footprint(s,turn)
    paths = [p,inside[::-1]] if s.get("court") else [p]
    return (np.array(xy,float),z,max(s["width"],s["depth"]),np.vstack(paths)+xy,
            norm(np.vstack([np.roll(q,-1,0)-q for q in paths]))[:,::-1]*[1,-1],
            z+s.get("lift",0)+np.r_[0,np.cumsum(levels)],resolution,
            bool(s.get("twist") or s.get("shift") or s.get("taper")),bool(s.get("rooms")),bool(s.get("parts") or s.get("rooms")))


def nothing(*_,**__):
    """What stands on a plot that is kept free."""


def glance(lens,hour,way,q):
    return (*sight(lens,hour,*q),passing(way,*q[:3]))


def passing(way,xy,z,size):
    """Where the lens goes by this house in the whole film, near enough to touch what stands or hangs before its walls."""
    if not len(way): return None
    near = way[(np.linalg.norm(way[:,:2]-xy,axis=1)<.75*size+3)&(way[:,2]>z-1)]
    return near.tobytes() if len(near) else None


def dot(distance,scale):
    """Round down to share a cut without losing detail."""
    return float(2**(np.floor(2*np.log2(max(.001,distance*scale)))/2))


def sight(lens,hour,xy,z,size,walls,out,floor,resolution,moving,rooms,lived):
    """What the lens can ask of one house: how large a pixel is there, in half octaves, which walls stand before it,
    which face it and which floors are within reach. A house is drawn again only when one of these changes."""
    eye,scale = lens[:2] if lens else ((0,0,0),.0001)
    aim = lens[2] if lens and len(lens)>2 else ()
    rel = np.subtract(eye,(*xy,min(floor[-1],max(floor[0],eye[2]))))
    distance = np.linalg.norm(rel)
    i,j,ground = 0,len(floor)-1,True
    if aim:
        ahead,corner = aim
        # Nearest end of each storey along the view. The closest point to the eye bounds how little of that depth can show.
        along = (xy-eye[:2])@ahead[:2]+(floor-eye[2])*ahead[2]
        distance = max(along.min(),distance*corner)
        reach = np.minimum(along[:-1],along[1:])-.6*size
        dz = np.maximum(0,np.maximum(floor[:-1]-eye[2],eye[2]-floor[1:]))
        reach = np.maximum(reach,np.hypot(max(0,np.linalg.norm(rel[:2])-.6*size),dz)*corner)*scale
        seen = np.flatnonzero(reach<=resolution)
        i,j = (seen[0],seen[-1]+1) if len(seen) else (0,0)
        ground = reach[0]<=max(.068,resolution)
    elif lens:
        flat = max(0,np.linalg.norm(rel[:2])-.6*size)
        floor = floor[:-1]
        reach = (resolution/scale)**2-flat**2
        i,j = (np.searchsorted(floor,eye[2]-reach**.5),np.searchsorted(floor,eye[2]+reach**.5,"right")) if reach>0 else (0,0)
        if i>=j: i = j = 0
        ground = np.hypot(flat,floor[0]-eye[2])*scale<=max(.068,resolution)
    pixel = dot(distance-size,scale)
    check_near = lens and not moving and (ground or j or rooms)
    check_front = lived
    near = front = None
    if check_near or check_front:
        gap = ((np.asarray(eye[:2])-walls)*out).sum(1)
        if check_near: near = (gap*scale>=-.006).tobytes()
        if check_front: front = (gap>0).tobytes()
    return float(pixel),near,front,int(i),int(j),bool(ground),hour if lived else None


def inset(part,board):
    """Whether a board is set in its part's opening."""
    cut = part.get("cut")
    if not cut: return False
    x,y,t,l,m,n = board[:6]
    wide,sill,head = cut
    return y<=0 or bool(part.get("entry")) and t+n/2<=head and t-n/2>=sill-.008 and abs(x)+l/2<=wide/2+.001


def standing(part,board,bay,h):
    """How large a pixel may be before leaving this out moves less than a pixel: as far as it stands from the wall,
    and no further than its second size, so a slab outlasts a rail and a rail a baluster. What fills an opening is
    as large as it looks."""
    if not board: return max((q[1] for q in part.get("profile",[])),default=0)
    x,y,t,l,m,n = board[:6]
    if inset(part,board): return min(l*bay,n*h)
    return min(y+m/2,sorted((l*bay,m,n*h))[1])


def stands_out(part,low,high,lo,h):
    """How far the part of a storey that stands at `lo` comes out of the wall between two heights."""
    out = [y+m/2 for x,y,t,l,m,n,*_ in part.get("boards",[]) if lo+(t-n/2)*h<high and lo+(t+n/2)*h>low]
    if part.get("profile"): out.append(max(q[1] for q in part["profile"]) if any(low<lo+q[0]*h<high for q in part["profile"]) else 0)
    return max(out,default=0)


def touched(way,part,at,u,v,span,low,h):
    """Whether the lens comes within reach of a part on each of these bays. What lies flat on the wall is wall."""
    from .lens import CLEAR
    boxes = [(x-l/2,x+l/2,y-m/2,y+m/2,t-n/2,t+n/2) for x,y,t,l,m,n,*_ in part.get("boards",[])]
    if part.get("profile"): boxes.append((-.5,.5,0,1.1*max(q[1] for q in part["profile"]),min(q[0] for q in part["profile"])-.1,max(q[0] for q in part["profile"])))
    if "object" in part: boxes.append((-.5,.5,0,part.get("out",.2)+part.get("size",1),0,part.get("up",.5)+part.get("size",1)/h))
    if not boxes or max(q[3] for q in boxes)<.3: return np.zeros(len(at),bool)
    a,_,c,_,e,_ = np.min(boxes,0)
    _,b,_,d,_,f = np.max(boxes,0)
    rel = way[:,None,:2]-at
    x,y,z = (rel*u).sum(-1),(rel*v).sum(-1),way[:,None,2]-low
    return ((x>a*span-CLEAR)&(x<b*span+CLEAR)&(y>c-CLEAR)&(y<d+CLEAR)&(z>e*h-CLEAR)&(z<f*h+CLEAR)).any(0)


# House drawing asks these by the hundred thousand, where .any() and np.roll spend most of their time on ceremony.
some = np.count_nonzero
def onward(a):
    return np.concatenate((a[1:],a[:1]))


def house(b,seed,s,xy,turn,z,sight):
    """Draw one house as finely as `sight` asks. It depends on nothing else, so it can be drawn anywhere at any time."""
    s = dict(s)
    pixel,near,front,low,high,ground,hour,way = sight
    b.way = None if way is None else np.frombuffer(way).reshape(-1,3)
    near,front = (None if q is None else np.frombuffer(q,bool) for q in (near,front))
    p,inside,axes,levels,resolution = footprint(s,turn)
    w,d,court,wing = s["width"],s["depth"],s.get("court"),s.get("wings",0)
    number = s.setdefault("number",seed)                   # which shop of the street this is
    if low is None: low,high,ground = 0,len(levels)*(pixel<=resolution),pixel<=max(.068,resolution)   # an addition takes its owner's pixel
    lift = s.get("lift",0)
    heights = np.r_[0,np.cumsum(levels)]+z+lift
    b.roofs.append((*xy,heights[-1],w*d))
    start_face = len(b.faces)
    if "years" in s: s["abandoned" if s["years"]<0 else "age"] = min(1,abs(s["years"])/50)
    abandoned = s["abandoned"]
    age,broken,grown = (max(s[k],abandoned*f) for k,f in zip(("age","broken","grown"),(.87,.52,.61)))
    damage = sum(round(np.clip(v,0,1)*15)<<i for v,i in zip((age,broken,grown),(12,16,20)))
    def paint(color,made=None,part=TRIM):
        from .matter import recipe
        code = recipe(made) if made else 0
        if code<29: return part+damage+128*code,color
        # Longer addresses ride in the same slot as the panel coordinate.
        return (TRIM if part==DOOR else part)+damage+128*29, (*np.array(pigment(color))*16777216,code)
    wall,trim,cap = [paint(s[c],s[k]) for c,k in (("color","wall"),("trim","frame"),("cap","tiles"))]
    # What a joiner makes is wood or paint also where the house around it is stone.
    sash = s.get("sash",s["frame"])
    dyes = {None:trim,"cap":cap,"sash":paint(s["trim"],sash),"panel":paint(s.get("door",s["trim"]),sash,DOOR),
            "pane":(PANE+damage,"#a8d2ed"),"shop":(PANE+damage,"#c8b192"),"light":(SIGN,LIGHT),
            "cloth":(AWNING,s.get("awning","#9e402b"))}
    foot = s.get("foot")                                   # the street floor may be of something else
    def strip(low,high,look):
        b.faces.append((np.stack((low,onward(low),onward(high),high),1),*look,b.dice))
    def rim(f,h):
        return np.column_stack((xy+f,np.full(len(f),h)))
    def laid(ink,unit,part):
        if not unit: return ink
        if len(unit)!=2 or unit[0]<=0 or unit[1]<0: raise ValueError("Use [width, lap] in metres, [width,0] for seams or [] for a plain face")
        key = len(b.units)+1
        b.units[key] = [round(2048+64*np.log2(x)) if x else 0 for x in unit]
        return ink[0]-TRIM+part+key*2**24,ink[1]
    wall = dyes["wall"] = laid(wall,s.get("courses"),COURSE)
    upper = lower = wall
    if foot: lower = laid(paint(foot.get("color",s["color"]),foot.get("wall",s["wall"])),foot.get("courses"),COURSE)
    if s["parts"] and not lift and pixel<.14:
        plinth = paint("#968471","stone")
        strip(rim(p*1.013,z-.045),rim(p*1.013,z+.094),plinth)
        strip(rim(p*1.013,z+.094),rim(p,z+.11),plinth)
    if s.get("soffit") and not court:
        from .model import clip_ears
        under = rim(p,z+lift)
        ids = np.asarray(clip_ears(under))
        b.faces.append((under[ids[:,[2,1,0,0]]],*cap,b.dice))
    if lift:
        for point in p+xy: b.box(*trim,*point,.28,.28,z,z+lift)
        if s["parts"] and len(p)==4:
            b.boards(trim,np.asarray(xy)[None],z+lift-.09,axes[:1],-axes[1:],np.array([w]),d,.18)
    rules = list(fittings(s["parts"],s.get("opening")))
    if "awning" in s and not any("sag" in q for q in rules):
        rules.append(dict(PARTS["shade"],chance=1))
    r = np.random.default_rng(seed)
    s.setdefault("hour",19 if hour is None else hour)
    lived = s.get("rooms",any(q.get("cut") and not q.get("entry") for q in rules)) and not s.get("soffit")
    custom = s.get("rooms") and pixel<min(.077,min(s["bay"],min(levels))*.25)
    rooms = list(tenancy(s,levels,seed)) if lived else []
    def faced(parts): return [dict(q,side=skyline.towards(q["side"],p,axes)) if isinstance(q.get("side"),str) else q for q in parts]
    rules,rooms = faced(rules),[(room,faced(parts),*rest) for room,parts,*rest in rooms]
    roofline = roofed(s)
    level = not court and min(roofline[-1][1:])>.75
    flat = level and bool(s.get("rooftop"))
    if lived and "stack" not in s and level and len(levels)>2:
        s["stack"] = [dict(width=min(4,w*.31),depth=min(5,d*.36),storeys=[r.uniform(1.8,3.4)],parts=["vent"],
                      roof="flat",color=r.choice(["#9a8c78","#847b6f","#605950"]),rise=.21,lay=[],chimney=0),
                      ]
        flat |= s.get("rooftop") is None and s.get("skyline",0)>0
        if not flat and s.get("rooftop") is None: s["stack"].append(dict(curve=10,width=1.35,depth=1.35,storeys=[1.7],parts=[],roof="hip",rise=.25,lay=[],
                                            color="#617274",offset=[.24*w,0,heights[-1]+s["rise"]*roofline[-1][0]-z],chance=s.get("technology",.48)))
        if q:=s.get("added"):
            # The plot may have become narrower since somebody thought of building on the roof. Where roofs are not looked after it juts out.
            s["stack"][0] = dict(q,width=min(q["width"],w*.86),depth=min(q["depth"],d*.86)) if s.get("skyline",0) else q
    if lived: dyes["cloth"] = AWNING,s.get("awning",r.choice(CLOTH))
    signs = s.get("sign")
    # Coalesce storeys only while the most a corner can move between them fits in one pixel.
    travel = np.linalg.norm(p,axis=1).max()*(abs(s.get("twist",0))+abs(s.get("taper",0)))+13*w*abs(s.get("shift",0))
    stride = 1+int(pixel*max(1,len(levels)-1)/travel) if travel else 1
    around,local_ = [],None
    if (lived or flat) and len(levels) and abandoned<=.5:
        local_ = standard(s if lived else dict(s,rooms=None),levels,seed)
        cuts_ = skyline.sections(s,p,axes,heights,stride)
        around = [(line,skyline.drawn(line,cuts_,heights,axes)) for line in (skyline.lines(s,local_,seed) if lived else ())]
        skyline.trace(b,around,np.array([*xy,0]),pixel)
        if flat:
            head = cuts_[-1][3]*min(roofline[-1][1:])
            skyline.furnish(b,s,local_,seed,head,axes,np.array(xy,float),heights[-1]+s["rise"]*roofline[-1][0],heights[-1]-heights[0],pixel,
                            [(np.array(q.get("offset",[0,0])[:2],float),np.array([q.get("width",4),q.get("depth",5)])/2+.3)
                             for q in (dict(like=q) if isinstance(q,str) else q for q in s.get("stack",[]))])
        if signs is None and lived: b.large = skyline.names(s,local_,seed,(shopfronts(seed,s,xy,turn,s["hour"]) or [()])[-1])
    if signs is None:
        signs = [dict(side=i,storey=q.get("storey",0)) | row(SIGNS,k)
                 for q in rules for k in q.get("sign",[]) for i in range(len(p))
                 if q.get("side",i)==i and (front is None or front[i])]
    large = [] if s.get("sign") is not None else getattr(b,"large",[])
    b.large = []
    leaning = any(s.get(k) for k in ("twist","shift","taper","setbacks"))
    steps_ = skyline.sections(s,p,axes,heights) if leaning and (signs or large) else None
    hung,juts = [],[]
    for sign in [*(signs or ()),*large]:
        spec = row(SIGNS,sign)
        i = spec["side"] = skyline.towards(spec.get("side",0),p,axes)
        j = spec.get("storey",0)
        roof = spec.get("roof")
        if j>=len(levels): continue
        spacing = next((q["bay"] for q in rules if "bay" in q and q.get("storey",j)==j),s["bay"])
        origin = heights[-1]+s["rise"] if roof else heights[j]
        if roof: spec.setdefault("out",-.12)
        whole = "fill" in spec
        tall_ = heights[-1]-heights[0] if whole else 1 if roof else levels[j]
        if roof and whole: spec["up"] = spec.get("up",.03)+spec["fill"][1]/2
        low_ = origin if roof or not whole else heights[0]
        stood,bulge = p,0
        if not roof and not spec.get("turn"):
            mid,half = low_+tall_*spec.get("up",.79),(tall_*spec["fill"][1] if whole else spec.get("height",min(.79,levels[j]*.164)))/2
            if leaning and i<len(p):
                # On a wall that leans, turns or steps back it hangs where the wall is, and before whatever comes out furthest behind it.
                q = skyline.level(steps_,mid)
                n = norm(q[(i+1)%len(q)]-q[i])[::-1]*[1,-1]
                stood = q
                bulge = max(((skyline.level(steps_,z_)[[i,(i+1)%len(q)]]-q[i])@n).max() for z_ in np.linspace(mid-half,mid+half,7))
            k0,k1 = np.searchsorted(heights,(mid-half,mid+half),"right")-1
            spec.setdefault("out",max(.23,.08+max((stands_out(q,mid-half,mid+half,heights[k],levels[k]) for k in range(max(0,k0),min(len(levels),k1+1))
                            for q in rules+(rooms[k][1] if rooms else [])),default=0))+bulge)
        if abs(spec.get("turn",0))==90:
            # What else stands out from this house is known once its storeys are. The house itself keeps its own chances.
            for _ in positions(spec,p,spacing): r.random()
            hung.append((spec,stood+xy,low_,tall_,spacing,np.random.default_rng([seed,number,len(hung)]),number,True))
        else: lettering(b,spec,stood+xy,low_,tall_,spacing,r,pixel,number)
    pitch = np.mean(levels)
    front = s.get("front",{})
    opens = partial(keeps,hour=s["hour"])
    wide,sill,head = s.get("opening",[.52,.25,.81])
    office = bool(front.get("mirror",0))
    def seen_from_afar(k):
        """What the wall of a storey comes to once its windows are painted on it: how wide a bay is, how much of it is window,
        the light behind and whether everybody is up, a good half, a few or nobody."""
        room,parts,opened,_ = rooms[k] if rooms else ({},[],True,0)
        panes = [q for q in parts+rules if q.get("cut") and "at" not in q and q.get("storey",k)==k and k>=q.get("first",0) and any(x[6:7]==["pane"] for x in q.get("boards",[]))]
        if not panes: return None
        w_,a,c = next((q for q in panes if not q.get("entry")),panes[0])["cut"]
        spacing = next((q["bay"] for q in rules if "bay" in q and q.get("storey",k)==k),s["bay"])
        return room.get("bay",spacing),*(front["opening"] if "opening" in front else (w_,c-a)),room.get("light",HOMELY),up(room,opened)
    def up(room,opened): return 2 if abandoned>.5 else 0 if opened else 3 if "goods" in room else 1
    looks = [seen_from_afar(k) for k in range(len(levels))]
    keys = [mixed(seed*7+977*n_+np.arange(len(q)))%16384 for n_,q in enumerate((p,inside))]
    def afar(faces,k,to,n_,which=slice(None)):
        """A wall from storey k to `to` with its windows painted on."""
        if looks[k] is None: return b.faces.append((faces,*wall,b.dice))
        bay_,across,high_,light,late = looks[k]
        b.walls.append((keys[n_][which],k,to,shade12(light)+4096*late,bay_,across,high_,front.get("sills",1)+2*office+4*front.get("small",0)))
        b.faces.append((faces,-1,s["color"],b.dice))
    # A flat wall keeps its own panes until a window is about two pixels. Beyond that painted windows stand in.
    # A facade designed as a whole is its own painted likeness, so its flat walls are left to that: nothing stands out.
    painted = bool(front) or pixel>.25*min(s["bay"],pitch)
    least = np.inf if front else pixel
    # Gather unbroken runs of small floors into one wall. Keep the outline through the whole move.
    drawn = custom or (rules or rooms) and not front and pixel<min(.056,min(s["bay"],pitch)*.046)
    cuts = set(int(i) for i in s.get("setbacks",{}))
    moving = s.get("twist") or s.get("shift") or s.get("taper")
    if moving:
        cuts.update(range(0,len(levels),stride))
        cuts.add(len(levels)-1)
    if painted: cuts.update(k for k in range(1,len(levels)) if looks[k]!=looks[k-1])
    stops = [i for i in range(len(heights)) if drawn or i in cuts or i in (0,len(levels)) or
            low<high and low<=i<=high or i==1 and pixel<(.5 if foot else .068)]
    heights_ = heights[stops]

    # A pipe that leaks at some corner of the house wets it from the roof down.
    leak = np.random.default_rng([seed,29]).random(len(p))<.5*age
    above = {}
    f,base = 1,p
    for index,(lo,hi) in enumerate(zip(heights_,heights_[1:])):
        j = stops[index]
        wall = upper if j else lower
        g = s.get("setbacks",{}).get(str(j),f)
        if moving:
            t = j/max(1,len(levels)-1)
            a = t*s.get("twist",0)
            q = base@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])*(1-t*s.get("taper",0))
            q += s.get("shift",0)*np.sin(t*13)*w*axes[0]
            if j: strip(rim(p*f,lo),rim(q*g,lo),cap)
            p = q
        elif g!=f: strip(rim(p*f,lo),rim(p*g,lo),cap)
        f = g
        first = 0
        for n_,path in enumerate([p*f,inside[::-1]] if court else [p*f]):
            bottom = rim(path,lo)
            # Walls seen only from behind go flat, and so do floors out of reach, unless the tenant chose their windows.
            facing = np.ones(len(path),bool) if near is None else near[first:first+len(path)].copy()
            first += len(path)
            flat = not (rules or rooms) or stops[index+1]>j+1 or not drawn and pixel>max(.068,resolution)
            detailed = facing & (not flat and (custom or (low<=j<high if j else ground)))
            for look,which in ((True,~facing&~detailed),(painted,facing&~detailed)):
                if not some(which): continue
                a,c = bottom[which],onward(bottom)[which]
                faces = np.stack((a,c,c+[0,0,hi-lo],a+[0,0,hi-lo]),1)
                if look: afar(faces,j,stops[index+1],n_,which)
                else: b.faces.append((faces,*wall,b.dice))
                if s.get("curve") and which.all(): b.smooth.append((len(b.faces)-1,len(b.faces),len(path)))
            if not (rules or rooms): continue
            sides = onward(path)-path
            widths = np.linalg.norm(sides,axis=1)
            # A flat wall may stand for several floors. What sticks out from them is still furnished floor by floor.
            for k in range(j,stops[index+1]):
                low_,high_ = (lo,hi) if not flat else (heights[k],heights[k+1])
                h = high_-low_
                spacing = next((q["bay"] for q in rules if "bay" in q and q.get("storey",k)==k),s["bay"])
                course = rules
                if rooms:
                    room,parts,opened,local = rooms[k]
                    spacing = room.get("bay",spacing)
                    if spacing<=0: raise ValueError("Give the room a positive bay width in metres")
                    course = parts+rules
                counts = np.maximum(1,np.rint(widths/spacing).astype(int))
                shops = []
                if rooms:
                    r = np.random.default_rng([seed,k])
                    if "sign" not in s and (not court or not n_) and not abandoned:
                        signs = list(room.get("sign",[]))
                        blades = room.get("blade")
                        if "choices" in room: signs,blades = [],None
                        if blades and r.random()<local["neon"]:
                            signs.append(dict(across=r.uniform(-.34,.34)*widths[0],up=r.uniform(.89,1.24),fault=age**3*.22)
                                         | row(SIGNS,blades[r.integers(len(blades))]))
                        for choice in signs:
                            sign = row(SIGNS,choice)
                            if not opened: sign["glow"] = 0
                            hung.append((sign,path+xy,low_,h,spacing,r,number,False))
                    if "choices" in room and not n_:
                        widths,counts,shops = lets(s,room,path,seed)
                        course = fitted(shops,np.cumsum(counts)-counts,counts.sum(),seed,PARTS)+rules
                        if "sign" not in s and not abandoned:
                            for spec in boarded(shops,widths,counts,seed,local["neon"],age): hung.append((spec,path+xy,low_,h,spacing,r,number*7+spec["tenant"],False))
                        deep = next((q.get("reveal",s["reveal"]) for q in course if any(x[6:7]==["shop"] for x in q.get("boards",[]))),None)
                        if deep is not None and pixel<SEEN and not abandoned:
                            showrooms(b,shops,path+xy,widths,counts,low_,h,min(deep,.24*min(w,d)),min(5.2,.42*min(w,d)),seed,pixel,detailed)
                # Where steam rises is the house's own business, however far the lens is.
                stays = ["steam" in part or "object" in part and part.get("size",1)>=pixel or
                         any(standing(part,x,spacing,h)>=least or shops and x[6:7]==["shop"] for x in part.get("boards",[[]])) for part in course]
                if not (some(detailed) or any(stays)): continue
                if counts.sum()>375000: raise ValueError("Increase bay to fit the scene budget of 750000 triangles")
                ix = np.repeat(np.arange(len(path)),counts)
                bay = np.arange(len(ix))-np.repeat(np.cumsum(counts)-counts,counts)
                along = norm(sides)[ix]
                out = along[:,::-1]*[1,-1]
                span = widths[ix]/counts[ix]
                at = (path+xy)[ix]+along*((bay+.5)*span)[:,None]
                full,seen = detailed[ix],facing[ix]
                occupied,wetted = np.zeros(len(ix),bool),[]
                if shops: shown,lamps = full&(deep is not None and pixel<SEEN),panes(shops,counts,path)
                doors,ledges = occupied.copy(),occupied.copy()
                burns,who = tenants(keys[n_][ix],bay,k,office,up(room,opened) if rooms else 2 if abandoned>.5 else 0)
                # Rain runs off the eaves, drives round the corners of the house and splashes up from the street. The corners go
                # round the bay from below.
                rain = np.zeros((len(ix),4))
                rain[:,:2] = .9*(k==0)
                rain[:,2:] = .62*(k==len(levels)-1)
                for edge,ends in ((bay==0,(0,3)),(bay==counts[ix]-1,(1,2))):
                    wet = np.where(edge,.34+.6*leak[(ix+(ends[0]==1))%len(path)],0)[:,None]
                    rain[:,ends] = np.maximum(rain[:,ends],wet)
                for m_,(part,stay) in enumerate(sorted(zip(course,stays),key=lambda q:not q[0].get("entry"))):
                    if part.get("storey",k)!=k or k<part.get("first",0) and not part.get("ledge") or lift and part.get("ground"): continue
                    which = part.get("at")
                    keep = (ix==part.get("side",ix)) & (bay%part.get("rhythm",1)==0)
                    if "bays" in part: keep &= part["bays"]
                    if "sides" in part: keep &= np.isin(ix,part["sides"])
                    if part.get("on"): keep &= ledges
                    if "share" in part:
                        lot = np.abs(np.sin(ix*78.233+bay//2*12.9898+seed%9973*.137+k*37.719+n_*11.7)*43758.5453)%1
                        keep &= (lot>=part["share"][0])&(lot<part["share"][1])
                    if which is not None: keep &= bay==(counts[ix]//2 if which=="middle" else which)
                    cut = part.get("cut")
                    if cut: keep &= ~occupied
                    elif part.get("opening"): keep &= ~doors
                    # Each bay's lot is drawn from where it is, so it is the same however much else gets drawn.
                    def dice(salt): return np.abs(np.sin(np.arange(len(ix))*12.9898+seed%9973*.137+k*78.233+n_*11.7+m_*37.719+salt)*43758.5453)%1
                    if "chance" in part:
                        chance = part["chance"]
                        if isinstance(chance,dict):
                            if not rooms or not chance.keys()<=local.keys(): raise ValueError("Give a chance from 0 to 1 or room factors such as density and age")
                            chance = np.prod([local[key]**v for key,v in chance.items()])
                        keep &= dice(0)<chance
                    if b.way is not None and not cut and some(keep): keep[keep] = ~touched(b.way,part,at[keep],along[keep],out[keep],span[keep],low_,h)
                    if part.get("ledge"):
                        ledges |= keep
                    # Whatever stands out of the wall is in the way of a sign, a glazed bay as much as a balcony. A balcony is so
                    # whole, for people stand on it.
                    if hung and not n_ and some(keep) and part.get("boards"):
                        x,y,t,l,m,n = np.array([q[:6] for q in part["boards"]]).T
                        boxes = np.array([abs(x)+l/2,n/2-t,t+n/2,y+m/2]).T
                        for x,under,top,reach in boxes.max(0)[None] if part.get("ledge") else boxes[boxes[:,3]>.25]:
                            juts.extend((*q,low_-h*under,low_+h*top,reach) for q in
                                        zip(ix[keep],((bay+.5)*span-widths[ix]/2)[keep],span[keep]*x))
                    if cut:
                        occupied |= keep
                        if part.get("entry"): doors |= keep
                        wide,sill,head = cut
                        if not (0<wide<=1 and 0<=sill<head<=1): raise ValueError("Use cut=[width,sill,head] in shares, such as [.5,.25,.8]")
                        deep = min(part.get("reveal",s["reveal"]),.24*min(w,d))
                    close = keep&full
                    if not (some(close) or stay and some(keep)): continue
                    if rooms:
                        use,lit = part.get("room",room),opened
                        if use is not room:
                            lit = opens(use)
                    if some(close):
                        u,v,place,width = along[close],out[close],at[close],span[close]
                        if cut:
                            def opening(w,a,c,y):
                                q = np.empty((len(width),4,3))
                                q[:,:,:2] = (place+v*y)[:,None]+u[:,None]*width[:,None,None]*w*np.array([-.5,.5,.5,-.5])[:,None]
                                q[:,:,2] = low_+h*np.array([a,a,c,c])
                                return q
                            outer = last = opening(1,0,1,0)
                            hole = np.tile([1,1,.12,.12] if sill>.05 else [.5,.5,.12,.12],(len(width),1))      # most of it comes off the ends of a sill
                            wetted.append((len(b.faces),close,rain[close],hole))
                            b.damp.append(wetted[-1][:1]+wetted[-1][2:])
                            b.damp.append((len(b.faces)+1,hole,.4*hole))
                            for edge in (opening(wide,sill,head,0),opening(wide,sill,head,-deep)):
                                q = np.stack((last,last[:,[1,2,3,0]],edge[:,[1,2,3,0]],edge),2)
                                if s.get("curve") and not court and last is outer:
                                    b.rounded.append((len(b.faces),xy,axes.T@np.diag([w**-2,d**-2])@axes))
                                b.faces.append((q.reshape(-1,4,3),*wall,b.dice))
                                last = edge
                        if cut and rooms and lit and not abandoned and pixel<.037 and any(len(q)>6 and q[6]=="pane" for q in part.get("boards",())):
                            on = burns[close]<=480
                            if some(on):
                                x = .16 if part.get("entry") else 0
                                mid = place[on]+u[on]*(width[on]*x)[:,None]-v[on]*(deep-.065)
                                b.boards((SIGN,use.get("light",LIGHT)),mid,low_+h*(head-.075),u[on],v[on],width[on]*wide*.42,.041,.046)
                        if pixel<.013 and not abandoned:
                            for x,y,t,ink,section in part.get("turned",[]):
                                circle = ring(12 if pixel<.005 else 6,1)
                                for mid in place+u*(width*x)[:,None]+v*y:
                                    start = len(b.faces)
                                    for i,(a,m,*band) in enumerate(section):
                                        q = rim(circle*m+mid-xy,low_+t*h+a)
                                        if i: strip(prev,q,(TRIM,band[0] if band else ink))
                                        prev = q
                                    b.smooth.append((start,len(b.faces),len(circle)))
                    # What stands out from the wall stays on flat ones too, for as long as it can be told apart. On a wall
                    # turned away a high eye sees only what reaches past the eaves.
                    for key,group,coarse in (("plant",b.weeds,.12),("steam",b.steam,np.inf)):
                        if key not in part or pixel>coarse or abandoned: continue
                        x,y,t = part[key]
                        for pt in at[keep]+along[keep]*(span[keep]*x)[:,None]+out[keep]*y:
                            group.append((*pt,low_+t*h,b.dice*6,.27,0))
                    u,v,place,width = along[keep],out[keep],at[keep],span[keep]
                    if "object" in part and some(keep): b.objects(part,place,u,v,low_,width,h)
                    profile = part.get("profile",[])
                    if "sag" in part:
                        if len(profile)>1:
                            # Under a low storey it hangs flatter and reaches less far, so that heads stay clear of it and the sign in sight.
                            top,lip = profile[0][0],min(z for z,_ in profile)
                            flat = min(1,max(.1,top*h-1.82)/h/(top-lip))       # the floor lies a step above the pavement
                            profile = [(top-(top-z)*flat,m*(.4+.6*flat) if i else m) for i,(z,m) in enumerate(profile)]
                        for pos,axis,face,l,size,tint in zip(place,u,v,width,.64+.42*dice(2)[keep],dice(3)[keep]):
                            if len(profile)<2: raise ValueError("Give sag a profile with at least two points")
                            (a,y),(c,t) = profile[:2]
                            section = [(a+(c-a)*i-4*i*(1-i)*part["sag"]*flat/h,(y+(t-y)*i)*size) for i in np.linspace(0,1,7)]
                            section.extend((z,m*size) for z,m in profile[2:])
                            q = np.array([[(*(pos+axis*l*.48*e+face*m),low_+h*z) for e in (-1,1)] for z,m in section])
                            b.faces.append((np.stack((q[:-1,0],q[:-1,1],q[1:,1],q[1:,0]),1),AWNING,
                                            part.get("color",s.get("awning",CLOTH[int(tint*len(CLOTH))])),b.dice))
                            if pixel<.04:
                                for edge in q[:7].transpose(1,0,2):
                                    b.tube(TRIM,IRON,[(*edge[0],.026),(*edge[-1],.026)])
                        continue
                    if profile:
                        # On a flat wall a section is its outline, and a wall that carries it end to end has one length of it.
                        stands = standing(part,[],spacing,h)>=least
                        far = keep&~full&stands
                        whole = far&(np.bincount(ix[far],minlength=len(path))==counts)[ix]
                        one = whole&(bay==0)
                        flat_ = far&~whole
                        outline = [profile[0],max(profile,key=lambda q:q[1]),profile[-1]]
                        for u_,v_,place_,width_,section in ((along[close],out[close],at[close],span[close],profile),
                                (along[flat_],out[flat_],at[flat_],span[flat_],outline),
                                (along[one],out[one],at[one]+along[one]*((counts[ix][one]-1)*span[one]/2)[:,None],span[one]*counts[ix][one],outline)):
                            if not len(u_): continue
                            for (a,y),(c,t) in zip(section,section[1:]):
                                q = np.empty((len(u_),4,3))
                                q[:,:,:2] = place_[:,None]+u_[:,None]*width_[:,None,None]*np.array([-.5,.5,.5,-.5])[:,None]+v_[:,None]*np.array([y,y,t,t])[:,None]
                                q[:,:,2] = low_+h*np.array([a,a,c,c])
                                b.faces.append((q,*paint(part.get("color",s["trim"]),part.get("made",s["frame"])),b.dice))
                    for board in part.get("boards",[]):
                        x,y,t,l,m,n,*look = board
                        fills = inset(part,board)
                        dye = part.get("color",look[0] if look else None) or part.get("ink")
                        stands = dye=="shop" and bool(shops) or standing(part,board,spacing,h)>=least and not (fills and painted)
                        mask = (keep&seen if fills or y+m/2<=s["eaves"] else keep) if stands else close
                        if shops and dye=="shop": mask = mask&~shown           # the room itself is there
                        if not some(mask): continue
                        u,v,place,width = along[mask],out[mask],at[mask],span[mask]
                        ink = (ROOM,"#808080") if shops and dye=="shop" else dyes[dye] if dye in dyes else paint(dye,part.get("made"))
                        dark = rooms and not lit and (dye=="shop" or use is not room)
                        if ink[0]%16==PANE: ink = PANE+damage,use.get("light",HOMELY) if rooms else HOMELY
                        if not stands and min(width.max()*l,n*h)<pixel*1.25 and dye not in ("pane","panel"): continue
                        # Hardware travels with the leaf, lintels stay at the outer face.
                        depth = y-(deep if fills else 0)
                        mid = place+u*(width*x)[:,None]+v*depth
                        if abandoned and n*h<.04 and l>.9 and m<.05:
                            for a,c in zip(mid,u*width[:,None]*l):
                                b.tube(*ink,[(*(a+c*i),low_+t*h-.57*(1-4*i*i),.014) for i in np.linspace(-.5,.5,9)],4)
                            continue
                        angle,z_ = look[1] if len(look)>1 else 0,low_+t*h
                        # On a flat wall there is no hole and no side worth seeing: a board is its face, laid on the wall
                        # for what fills an opening, in the same order front to back.
                        flat_ = ~full[mask] if fills or m<4*pixel else np.zeros(len(mid),bool)
                        def bake(which):
                            if shops and dye=="shop": b.baked.append((len(b.faces),*(q[mask][which] for q in lamps)))
                            elif ink[0]%16==PANE: b.lit.append((len(b.faces),1023. if dark else burns[mask][which],who[mask][which]))
                        if some(flat_):
                            bake(flat_)
                            face = .03+y*.1-depth if fills else m*.5
                            b.boards(ink,(mid+v*face)[flat_],z_,u[flat_],v[flat_],width[flat_]*l,0,n*h,angle)
                        rest = ~flat_
                        if some(rest):
                            bake(rest)
                            b.boards(ink,mid[rest],z_,u[rest],v[rest],width[rest]*l,m if m>pixel else 0,n*h,angle)
                keep = full&~occupied
                if some(keep):
                    u,v = along[keep],out[keep]
                    if s.get("curve") and not court:
                        b.rounded.append((len(b.faces),xy,axes.T@np.diag([w**-2,d**-2])@axes))
                    wetted.append((len(b.faces),keep,rain[keep],None))
                    b.damp.append(wetted[-1][:1]+wetted[-1][2:])
                    b.boards(wall,at[keep],low_+h/2,u,v,span[keep],0,h)
                # A balcony sheds on the wall below it and splashes the one behind it.
                for _,which,wet,_ in wetted: wet[ledges[which],:2] = 1
                for _,which,wet,_ in above.get(n_,()):
                    if len(which)==len(ledges): wet[ledges[which],2:] = 1
                above[n_] = wetted
        # Damp reaches the first storey. Only rooted climbers reach higher.
        if not index and s.get("years",1)<0: start_face = len(b.faces)
    for sign in free(hung,juts,heights[0],list(s.get("posts",()))): lettering(b,*sign[:-1],pixel,sign[-1])
    # Draw the same section round every outline, including the eaves of the court.
    # A fascia closes the shadow below the overhang. It ends where the roof begins, under the lip of the first course.
    spread = 1+2*s["eaves"]/np.array([w,d])
    eave = ((p*f@axes.T)*spread)@axes
    if pixel<.19: strip(rim(eave,heights[-1]-.17),rim(eave,heights[-1]),trim)
    profile = roofline
    top = heights[-1]
    lay = s["lay"] if not s.get("curve") else []
    tiles = laid(cap,lay,LAID)
    if lay and pixel<.14 and rules:
        for a,c in zip(eave,np.roll(eave,-1,0)):
            if np.linalg.norm(a-c)>.3: b.tube(TRIM,IRON,[(*q,top-.076,.071) for q in (a+xy,c+xy)])
    last = rim(p*f,top-.17)
    start = len(b.faces)
    for t,radius,*other in profile:
        scale = np.array([radius,other[0] if other else radius])
        edge = ((p*f@axes.T)*spread*scale)@axes
        if court: edge = (edge+p*f)*.5
        new = rim(edge,top+s["rise"]*t)
        if t and s.get("rake"): new[:,2] += (edge@axes[0]/w+.5)*(top-z)*(1-s["rake"])
        if t==0:
            if pixel<.19: strip(last,rim(edge,top-.17),trim)
            start = len(b.faces)
        else:
            if not radius and other and other[0]==1 and len(p)==4 and not court and len(profile)==2 and "footprint" not in s:
                # Gable ends belong to the wall. Set the verge ahead of the plaster.
                ends = rim(p*f,top)
                peaks = rim(((p*f@axes.T)*[0,other[0]])@axes,top+s["rise"]*t)
                strip(ends,peaks,wall)
                b.faces[-1] = (b.faces[-1][0][::2],*wall,b.dice)
                strip(last,new,tiles)
                b.faces[-1] = (b.faces[-1][0][1::2],*tiles,b.dice)
                if pixel<.17:
                    for k in range(4): b.tube(*trim,[(*last[k],.085),(*new[k],.085)])
            else: strip(last,new,tiles if radius<1 else cap)
        last = new
    # For a lip larger than a pixel, carry the lower edge over the course below it.
    if lay and lay[1]>pixel and lay[1]>0 and pixel<.018 and len(profile)==2 and not court and radius<1:
        for k in range(start,len(b.faces)):
            faces,kind,color,dice = b.faces[k]
            if kind!=tiles[0]: continue
            bands = []
            for a,c,g,h in faces:
                span = np.linalg.norm((h+g-a-c)/2)
                rows = np.linspace(0,1,1+max(1,round(span/lay[1])))[:,None]
                left,right = a+rows*(h-a),c+rows*(g-c)
                lip = np.array([0,0,min(.024,lay[1]*.15)])*min(1,(.018-pixel)/.01)
                bands.extend([np.stack((left[:-1]+lip,right[:-1]+lip,right[1:],left[1:]),1),
                              np.stack((left[:-1],right[:-1],right[:-1]+lip,left[:-1]+lip),1)])
            b.faces[k] = (np.concatenate(bands),kind,color,dice)
    if lay and not radius and other and other[0] and pixel<.24 and len(p)==4:
        ridge = new[[0,2]]
        b.tube(*cap,[(*q,.12) for q in ridge],8)
    if rules and not court and not s.get("curve") and (b.dice*13)%1<s["chimney"]:
        pos = xy+np.array([.13*w,.24*d])@axes
        flue = paint("#b88868","brick")
        peak = top+s["rise"]+.5+b.dice
        # Keep the full outline as the pot and collar merge into the shaft.
        if pixel<peak+.34-(top-.1):
            b.box(*flue,*pos,.62,.62,top-.1,peak-.1 if pixel<.38 else peak+.34)
            if pixel<.78: b.box(*trim,*pos,.78,.78,peak-.2,peak)
            if pixel<.38: b.box(*flue,*pos,.38,.38,peak,peak+(.31 if pixel<.32 else .34))
            if pixel<.32: b.box(TRIM,"#231e1b",*pos,.32,.32,peak+.31,peak+.34)
    if s.get("curve") and len(profile)>2 and len(b.faces)>start:
        b.smooth.append((start,len(b.faces),len(p)))
    if court:
        # Match unequal rings by perimeter, starting at the closest pair of corners.
        inner = np.roll(inside,-np.linalg.norm(inside-p[0],axis=1).argmin(),axis=0)
        def around(q):
            q = np.vstack((q,q[0]))
            length = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
            return length/length[-1],q
        a,c = around(last),around(rim(inner,top))
        knots = np.union1d(a[0],c[0])[:-1]
        strip(*(np.column_stack([np.interp(knots,l,x) for x in q.T]) for l,q in (a,c)),cap)
    elif radius>1e-8:
        from .model import clip_ears
        ids = np.array([[0,1,2],[0,2,3]] if len(last)==4 and "footprint" not in s else clip_ears(last))
        b.faces.append((last[ids[:,[0,1,2,2]]],*cap,b.dice))

    if s.get("years",1)<=0: b.kept.append((start_face,len(b.faces)))
    if s.get("years",0)<0 and not lift and pixel<.19:
        # Root runners at the seams between bays. Shorter shoots spread at the foot.
        for a,c in zip(p,np.roll(p,-1,0)):
            n = max(1,round(np.linalg.norm(c-a)/s["bay"]))
            out = norm(c-a)[::-1]*[1,-1]
            for j in range(n):
                f = (b.dice*31+j*.618+a[0])%1
                if f<.32: continue
                pt = xy+a+(c-a)*(j/n)+out*.14
                b.roots.extend([(*pt,z,f,min(heights[-1]-z,2+f*6)/3),(*(pt+out*.14),z,1-f,.53)])
    if s.get("stack"): r = np.random.default_rng(seed)
    for value in s.get("stack",[]):
        addon = dict(like=value) if isinstance(value,str) else value
        if addon.get("like") in STACK: addon = row(STACK,addon)
        if r.random()>=addon.get("chance",1): continue
        section = design(addon,r)
        section.update(soffit=True,number=number)
        at = np.array(addon.get("offset",[0,0,top+s["rise"]*profile[-1][0]-z]),float)
        for i in range(addon.get("repeat",1)):
            own = r.integers(2**32)
            if way is not None:
                rel = (np.frombuffer(way).reshape(-1,3)-[*xy,z+at[2]])@np.vstack((np.c_[axes,[0,0]],[0,0,1])).T-[*at[:2],0]
                high = np.sum(floors(section["storeys"]))+section["rise"]
                if ((np.abs(rel[:,:2])<np.array([section["width"],section["depth"]])/2+1).all(1)&(rel[:,2]>-1)&(rel[:,2]<high+1)).any():
                    at += addon.get("step",[0,0,0])
                    continue                                   # the lens comes by here
            house(b,own,section,xy+at[:2]@axes,turn+np.radians(addon.get("turn",0)),z+at[2],
                  (pixel,None,None,None,None,None,hour,way))
            at += addon.get("step",[0,0,0])
    return base


tint = lru_cache(maxsize=512)(pigment)


def shade12(color):
    """A color in the twelve bits a painted wall has for the light behind its windows. See townLight."""
    return int(np.rint(np.sqrt(np.clip(tint(color),0,1))*15)@[256,16,1])


def dye(paint):
    return tint(paint) if isinstance(paint,str) else np.asarray(paint[:3])/16777216


def cross(a,b):
    a,b = np.asarray(a),np.asarray(b)
    return a[...,[1,2,0]]*b[...,[2,0,1]]-a[...,[2,0,1]]*b[...,[1,2,0]]


class Blocks:
    def __init__(self,models=None):
        self.street_z = self.limit = self.banks = None
        self.units,self.weeds,self.waits = {},[],[]
        self.models,self.marks,self.sites = models or {},[(0,0,"")],{}
        self.smooth,self.rounded,self.baked,self.damp = [],[],[],[]
        self.walls,self.lit = [],[]
        self.signs,self.kept,self.roofs,self.lights,self.steam = [],[],[],[],[]
        self.spill = []
        self.roots,self.folk,self.glows,self.windows,self.edges,self.houses = [],[],[],[],[],[]
        self.known,self.placed,self.lots,self.feet = {},{},[],[]
        self.boxes, self.faces, self.dice = [], [], .5
        self.trees,self.posts,self.grove,self.tracks,self.walks = [],[],[],[],[]
        self.mirrors = []                                            # its level streets and canals, as flatten.mirror takes them

    def pave(self,span,kind,color,z,x=0,y=0):
        q = np.stack(np.meshgrid(span+x,span+y),2)
        h = self.street_z(q) if self.street_z else np.zeros(q.shape[:2])
        p = np.dstack((q,z+h))
        tiles = np.stack((p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]),2)
        if kind==ROAD:
            lane = abs((span[1:]+span[:-1])*.5-self.roads[:,None]).min(0)<8
            tiles = tiles[lane[:,None]|lane]
            if self.limit: tiles = tiles[self.limit(tiles[:,:,:2].mean(1))<=0]
        self.faces.append((tiles.reshape(-1,4,3),kind,color,self.dice))
        if z:
            for edge in (p[0],p[:,-1],p[-1,::-1],p[::-1,0]):
                self.faces.append((edge[np.arange(len(edge)-1)[:,None]+[0,1,1,0]]-np.array([.5,.5,0,0])[:,None]*[0,0,1],kind,color,self.dice))

    def box(self, kind, paint, x,y,w,d,lo,hi):
        self.boxes.append((x,y,w,d,lo,hi,*dye(paint),self.dice if isinstance(paint,str) else paint[3],kind))

    def loft(self, kind, paint, x,y,a,b,lo,hi):
        # The same outline, turned or cut back at the next floor. Close the roof.
        bottom, top = (np.column_stack((p+[x,y], np.broadcast_to(z,len(p)))) for p,z in ((a,lo),(b,hi)))
        self.faces.append((np.stack((bottom,np.roll(bottom,-1,0),np.roll(top,-1,0),top),1),kind,paint,self.dice))
        mid = np.broadcast_to(top.mean(0),top.shape)
        self.faces.append((np.stack((top,np.roll(top,-1,0),mid,mid),1),kind,paint,self.dice))

    def tube(self, kind, paint, path, n=6):
        # A tapering pole or bough. Carry the section round each bend. Trim is drawn by the thousand, so
        # this does by hand what np.gradient, np.cross and np.roll do with far more ceremony.
        p = np.asarray(path)
        q = p[:,:3]
        along = np.empty(q.shape)
        along[0],along[-1],along[1:-1] = q[1]-q[0],q[-1]-q[-2],(q[2:]-q[:-2])*.5
        axis = norm(along)
        side = norm(cross(axis,(1,0,0) if abs(axis[0,0])<.8 else (0,1,0)))
        a,b = ring(n,1).T
        rim = q[:,None]+p[:,None,3:]*(a[:,None]*side[:,None]+b[:,None]*cross(axis,side)[:,None])
        strip = np.empty((len(p)-1,n,4,3))
        strip[:,:,0],strip[:,:,3] = rim[:-1],rim[1:]
        strip[:,:-1,1],strip[:,:-1,2] = rim[:-1,1:],rim[1:,1:]
        strip[:,-1,1],strip[:,-1,2] = rim[:-1,0],rim[1:,0]
        self.faces.append((strip.reshape(-1,4,3),kind,paint,self.dice))

    def boards(self,ink,mid,z,u,v,w,d,h,angle=0):
        # Make a whole course at once. The front faces out, the long edge runs along the wall.
        x,y,t = CORNERS
        dx,dz = w[:,None]*x,t*h
        if angle:
            a = np.radians(angle)
            dx,dz = dx*np.cos(a)+dz*np.sin(a),dz*np.cos(a)-dx*np.sin(a)
        points = np.empty((len(w),8,3))
        points[:,:,:2] = mid[:,None]+dx[:,:,None]*u[:,None]+(y*d)[:,None]*v[:,None]
        points[:,:,2] = z+dz
        # Glazing sits inside its surround. The back of a board is buried in the wall.
        sides = QUADS[:1] if not d or ink[0]%16 in (PANE,ROOM) else QUADS
        self.faces.append((points[:,sides].reshape(-1,4,3),*ink[:2],ink[2] if len(ink)>2 else self.dice))

    def objects(self,part,at,u,v,lo,width,h):
        name = part["object"]
        if name not in self.models: raise ValueError(f"Add {name} before this building or use a part such as window")
        model,ink = self.models[name]
        p = model.positions
        q = (p-(p.max(0)+p.min(0))*.5)/max(.0001,np.ptp(p,0).max())*part.get("size",1)
        q = q[np.asarray(getattr(model,"corners",np.arange(len(q)))).reshape(-1,3)[:,[0,1,2,2]]]
        for mid,a,c in zip(at,u,v):
            points = q.copy()
            points[:,:,:2] = mid+c*part.get("out",.2)+q[:,:,:2]@np.array([a,-c])
            points[:,:,2] += lo+h*part.get("up",.5)
            self.faces.append((points,TRIM,part.get("color",ink),self.dice))

    def mark(self,name):
        self.marks.append((len(self.boxes),len(self.faces),name))

    def later(self,look,draw):
        """Leave a place for what the lens decides: look(lens,hour) is all it can ask and draw(b,sight=...) draws it."""
        cut = len(self.boxes),len(self.faces),len(self.marks),*(len(getattr(self,k)) for k in LISTS)
        self.waits.append((cut,(look,draw,self.dice,self.marks[-1][2])))

    def lamp(self,at,size,turn,power,post=None):
        """A street lamp. Its glass is bright to look at and throws little sideways, or it would wash the color of every sign
        off the wall beside it. The most of its light goes down, so there is a pool under it and dark between it and the next."""
        from .scene import glow
        self.lights.append((*at,*size,turn,power*.03))
        self.feet.append(tuple(at[:2] if post is None else post))
        self.glows.append(glow((*at[:2],at[2]-.24),LIGHT,power*1.5,.5*min(size[:2]),aim=(*at[:2],at[2]-9),spread=112))

    def house(self,r,s,xy=(0,0),turn=0,z=0):
        """A house waits until the lens says how finely to draw it. Its dice are thrown now."""
        if "years" in s: s["abandoned" if s["years"]<0 else "age"] = min(1,abs(s["years"])/50)     # the street asks after this
        what = dict(seed=r.integers(2**32),s=dict(s,number=s.get("lot",len(self.waits))),xy=xy,turn=turn,z=z)
        if self.marks and self.marks[-1][2] not in self.known: self.known[self.marks[-1][2]],self.placed[self.marks[-1][2]] = s,what
        self.windows.append(partial(throws,**what))
        self.edges.append(partial(skyline.outlined,**what))
        self.houses.append(what)
        self.lots.append(len(self.waits))
        self.later(partial(glance,q=shape(s,xy,turn,z)),partial(house,**what))
        return what["s"]

    def mesh(self, weather):
        return join([self.arrays(weather)])

    def arrays(self, weather):
        """Every face with its corners, normals and finish, boxes first, and where each patch starts after them."""
        # One exact integer per face. Low seven bits are part and weather, then five
        # for made and four each for age, broken glass and growth.
        x,y,w,d,lo,hi,*look = np.array(self.boxes,"f4").reshape(-1,11).T
        xy = rect(2,2)[None]*np.stack((w,d),1)[:,None]*.5+np.stack((x,y),1)[:,None]
        v = np.concatenate([np.concatenate((xy,np.broadcast_to(z[:,None,None],(*xy.shape[:2],1))),2) for z in (lo,hi)],1)
        faces = [v[:,QUADS].reshape(-1,4,3)]
        colors,counts,units = [],[],[]
        for p,kind,paint,dice in self.faces:
            key,kind = divmod(kind,2**24) if kind>0 else (0,kind)
            if key: units.append((len(faces),self.units[key]))
            faces.append(p)
            if not isinstance(paint,str): dice = paint[3]
            colors.append((*dye(paint),dice,kind))
            counts.append(len(p))
        looks = np.vstack((np.stack(look,1),np.asarray(colors).reshape(-1,5))).astype("f4")
        p = np.concatenate(faces,dtype="f4")
        look = np.repeat(looks,np.r_[np.full(len(x),6),np.asarray(counts,int)],0)
        normal = np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1])
        normal[~normal.any(1),2] = 1  # Coincident edges at a step still pass through normalisation on OpenGL.
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        # Repeated windows need no extra faces. Store their section in place of the material recipe.
        wall = look[:,4]<0
        if self.walls:
            keys = np.concatenate([q[0] for q in self.walls])
            low,high,light,width,across,up,flags = np.repeat(np.array([q[1:] for q in self.walls],float),[len(q[0]) for q in self.walls],0).T
            look[wall,4] = FACE+128*(np.rint(across*127)+128*np.rint(up*127)+16384*flags)
        finish = np.column_stack((look[:,:4],look[:,4]*0,(look[:,4]+16*weather)/128))
        # Give every wall a whole number of bays, even as its outline twists between floors.
        finish = np.repeat(finish[:,None,:],4,1)
        span = np.linalg.norm(p[wall,1]-p[wall,0],axis=1)
        if self.walls:
            finish[wall,:,3] = np.stack((low,low,high,high),1)+1024.*keys[:,None]
            finish[wall,:,4] = np.clip(np.round(span/width),1,1023)[:,None]*np.array([0,1,1,0])/1024+light[:,None]
        kind = look[:,4].astype(int)%16
        finish[(kind==ROAD)&(look[:,3]<0),:,4] = [-1,-1,1,1]  # Across a road that bends, from gutter to gutter.
        offsets = np.cumsum([len(q) for q in faces])
        for a,c in self.kept: finish[offsets[a]:offsets[c],:,5] *= -1
        finish[kind==GRASS,:,5] = -abs(finish[kind==GRASS,:,5])
        normals = np.repeat(normal,4,0)
        if hasattr(self,"field"):
            start,end = start_field,end_field = offsets[self.field_index:self.field_index+2]
            l = round(len(self.field)**.5)
            # Average both tint and slope at the four copies of each field corner.
            for source,dest in ((self.field,finish[start:end,:,:3]),(normal[start:end],normals[4*start:4*end])):
                grid = np.pad(source.reshape(l,l,3),((1,1),(1,1),(0,0)),mode="edge")
                v = sum(grid[i:i+l+1,j:j+l+1] for i in (0,1) for j in (0,1))*.25
                dest[:] = np.stack((v[:-1,:-1],v[:-1,1:],v[1:,1:],v[1:,:-1]),2).reshape(dest.shape)
        panes = (kind==PANE)|(kind==DOOR)
        finish[panes,:,3:5] = [[0,0],[0,1],[1,1],[1,0]]
        # Whoever drew a window says how late it burns and who is behind it. Any other pane throws dice where it is.
        panes = kind==PANE
        burns = np.zeros((len(p),2))
        burns[panes] = np.stack(tenants(0,np.floor(p[panes].mean(1)@[13,17,7]).astype(int)%65536,0),1)
        for i,rank,who in self.lit: burns[offsets[i]:offsets[i+1]] = np.stack(np.broadcast_arrays(rank,who),1)
        finish[panes,:,3:5] += 2*burns[panes][:,None]
        for i,ink,light,tone in self.baked:
            part = finish[offsets[i]:offsets[i+1]]
            part[:,:,:3],part[:,:,3],part[:,:,4] = ink[:,None],light,tone[:,None]
        timber = ((kind==TRIM)|(((look[:,4].astype(int)>>7)&31)==10))&~(panes|wall)
        finish[timber,:,4] = (np.ptp(p[timber,:,2],axis=1)>np.linalg.norm(p[timber,1,:2]-p[timber,0,:2],axis=1))[:,None]
        for i,(a,c) in units:
            finish[offsets[i-1]:offsets[i],:,4] = a+4096*c
        for i,outer,inner in self.damp:
            # Water at the four corners of a bay and of the hole in it. It decides where paint and render let go.
            row_ = np.stack((outer,np.roll(outer,-1,1),np.roll(inner,-1,1),inner),2).reshape(-1,4) if inner is not None else outer
            part = finish[offsets[i]:offsets[i+1]]
            far = (int(look[offsets[i],4])>>7&31)==29                  # the address of its material stands before the point
            part[:,:,3] = part[:,:,3]+.02+.9*row_ if far else 2+row_
        for i,xy,matrix in self.rounded:
            lo,hi = offsets[i:i+2]
            normals[4*lo:4*hi,:2] = norm((p[lo:hi,:,:2]-xy)@matrix).reshape(-1,2)
        for start,end,n in self.smooth:
            lo,hi = offsets[[start,end]]
            q = normal[lo:hi].reshape(-1,n,3)
            side = norm(q+np.roll(q,1,1))
            edge = norm(np.concatenate((side[:1],side[1:]+side[:-1],side[-1:])))
            around = np.roll(edge,-1,1)
            normals[4*lo:4*hi] = np.stack((edge[:-1],around[:-1],around[1:],edge[1:]),2).reshape(-1,3)
        laid(p,6*len(x))
        n,normals = 6*len(x),normals.reshape(-1,4,3)
        out = SimpleNamespace(box=[a[:n] for a in (p,normals,finish)],face=[a[n:] for a in (p,normals,finish)],
                              starts=offsets-n,marks=self.marks,**{k:getattr(self,k) for k in LISTS})
        if hasattr(self,"field"): out.field = np.array((start_field-n,end_field-n))
        return out


def split(whole,cuts):
    """The still town between the places left for the lens."""
    last = 0,0,0,*[0]*len(LISTS)
    for cut in [*cuts,(len(whole.box[0])//6,len(whole.starts)-1,len(whole.marks),*(len(getattr(whole,k)) for k in LISTS))]:
        (i,j,m,*a),(k,l,n,*c) = last,cut
        lo,hi = whole.starts[j],whole.starts[l]
        part = SimpleNamespace(box=[q[6*i:6*k] for q in whole.box],face=[q[lo:hi] for q in whole.face],starts=whole.starts[j:l+1]-lo,
                               marks=[(x-i,y-j,name) for x,y,name in whole.marks[m:n]],
                               **{key:getattr(whole,key)[s:e] for key,s,e in zip(LISTS,a,c)})
        if hasattr(whole,"field") and lo<=whole.field[0]<hi: part.field = whole.field-lo
        yield part
        last = cut


@lasting
def built(job):
    """One waiting part of a town. Arguments in, arrays out, with nothing shared, so it can be drawn anywhere."""
    draw,sight,dice,lot,models,weather = job
    b = Blocks(models)
    b.dice,b.marks = dice,[(0,0,lot)]
    draw(b,sight=sight)
    out = b.arrays(weather)
    # Neighbours may be as tall and lap at the eaves. The next address is another hair up.
    for q in (out.box[0],out.face[0]): q[...,2] += 4e-4*(sum(str(lot).encode())%7)
    out.marks = []                                    # its lot was marked where it waits
    return out


def laid(p,boxes=0):
    """Lift what lies in the plane of an earlier face a hair off it. A sign on a wall would else flicker,
    and a ray would find now the one and now the other. The first quads are boxes, which grow and stay closed."""
    if len(p)<2 or len(p)==6==boxes: return p
    wide = float(abs(p).max())
    fine,hair = 2e-5+3e-7*wide,max(4e-4,6e-7*wide)     # float32 is coarser far out
    n = np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]).astype(float)
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    far = (n*p.mean(1,dtype=float)).sum(1)
    found = [pairs(p,n,far,shift,fine) for shift in (.37,.87)]     # what one sorting cuts apart the other keeps together
    i,j = np.unique(np.concatenate(found,1),axis=1)
    if not len(i): return p
    level = np.zeros(len(p),int)
    for _ in range(64):
        new = level.copy()
        np.maximum.at(new,j,level[i]+1)
        if (new==level).all(): break
        level = new
    off = n*(hair*np.where(level<8,level,7+level%2))[:,None]       # a long row that laps like scales goes no higher
    up = level>0
    for k in np.unique(np.flatnonzero(up[:boxes])//6):
        q = slice(6*k,6*k+6)
        on = abs(np.einsum("fvk,gk->fvg",p[q],n[q])-far[q])<4*fine
        p[q] += on@off[q]
    up[:boxes] = False
    p[up] += off[up][:,None]
    return p


def pairs(p,n,far,shift,fine):
    """Quads that share some of one plane and face the same way, the earlier first."""
    way = np.floor(n*256+shift).astype(np.int64)@[1,1<<12,1<<24]
    order = np.lexsort((far,way))
    runs = np.cumsum(np.r_[0,(np.diff(way[order])!=0)|(np.diff(far[order])>1e-4+4*fine)])
    order,runs = (a[np.bincount(runs)[runs]>1] for a in (order,runs))
    if not len(order): return np.zeros((2,0),int)
    # One long row, a plane after the other, so everything that shares a stretch of its plane is found at once.
    q,m = p[order].astype(float),n[order]
    first = np.r_[True,np.diff(runs)!=0]
    m = m[np.maximum.accumulate(np.where(first,np.arange(len(m)),0))]
    side = norm(np.cross(np.where(abs(m[:,2:])<.9,[[0,0,1.]],[[1.,0,0]]),m))
    flat = np.stack(((q*side[:,None]).sum(2),(q*np.cross(m,side)[:,None]).sum(2)),2)
    low,high = flat.min(1)+fine,flat.max(1)-fine
    def swept(k):
        a = low[:,k]+runs*(np.ptp(flat[...,k])+1)
        sort = np.argsort(a,kind="stable")
        return sort,np.maximum(np.searchsorted(a[sort],(a+high[:,k]-low[:,k])[sort])-np.arange(len(a))-1,0)
    # The storeys of a tower share their width and the houses of a street their height. Go along what tells them apart.
    ways = [swept(0),swept(1)]
    cost = [np.bincount(runs[sort],count,runs[-1]+1) for sort,count in ways]
    found = [np.zeros((2,0),int)]
    for k,(sort,count) in enumerate(ways):
        count = np.where((cost[k]<cost[1-k]) if k else (cost[0]<=cost[1]),1,0)[runs[sort]]*count
        # All the paving of a town lies in one plane. A million at a time, so that a large town needs no more room than a small one.
        for some in np.split(np.arange(len(sort)),np.flatnonzero(np.diff(np.cumsum(count)>>20))+1):
            many = count[some]
            i = np.repeat(some,many)
            j = i+1+np.arange(len(i))-np.repeat(np.cumsum(many)-many,many)
            i,j = sort[i],sort[j]
            meet = ((low[i]<high[j])&(low[j]<high[i])).all(1)
            i,j = i[meet],j[meet]
            for own in (0,1):                         # and no edge of either has the two on different sides
                edge = flat[(i,j)[own]]
                edge = np.roll(edge,-1,1)-edge
                out = np.stack((-edge[...,1],edge[...,0]),2)/np.maximum(np.linalg.norm(edge,axis=2,keepdims=True),1e-9)
                u,v = (np.einsum("nvk,nek->nev",flat[k],out) for k in (i,j))
                apart = (u.max(2)<v.min(2)+2*fine)|(v.max(2)<u.min(2)+2*fine)
                meet = ~(apart&(np.linalg.norm(edge,axis=2)>1e-6)).any(1)
                i,j = i[meet],j[meet]
            found.append(np.sort((order[i],order[j]),0))
    return np.concatenate(found,1)


def join(parts,reserve=()):
    """Put parts together in their order, every box and then every patch, as one hand would have drawn them."""
    p,normals,finish = (np.concatenate([q.box[i] for q in parts]+[q.face[i] for q in parts]) for i in range(3))
    ids = np.arange(len(p),dtype="u4")[:,None]*4+[0,1,2,0,2,3]
    ids = ids.reshape(-1,3)[np.column_stack((np.ones(len(p),bool),np.any(p[:,2]!=p[:,3],1))).ravel()]
    mesh = settle(Figure(p.reshape(-1,3),normals.reshape(-1,3),finish.reshape(-1,6),ids.astype("u4").ravel()))
    mesh.alive = 20
    boxes = sum(len(q.box[0]) for q in parts)
    stops,box,face = {},0,boxes
    for q in parts:
        for i,j,name in q.marks:
            if box+6*i<boxes: stops[box+6*i] = name
            stops[face+q.starts[j]] = name
        if hasattr(q,"field"): mesh.country = (*(4*(face+q.field)),*reserve)
        box,face = box+len(q.box[0]),face+len(q.face[0])
    from .environment import Weather
    mesh.signs,weeds,steam,roots,roofs,mesh.folk,spill = ([x for q in parts for x in getattr(q,k)] for k in LISTS)
    mesh.spill = np.reshape(spill,(-1,4,4))
    mesh.steam = [(q[:3],Weather(dict(shape="smoke",count=16,seed=hash(tuple(q[:3]))%2**31))) for q in steam]   # by where it rises
    # A tuft keeps its number, and so its growth form, however many the nearer houses put in their windows.
    ids,n = [],0
    for q in parts:
        first = (q.job+1)<<20 if hasattr(q,"job") else n
        ids.extend(range(first,first+len(q.weeds)))
        if not hasattr(q,"job"): n += len(q.weeds)
    mesh.tufts = np.array(ids,int)
    mesh.plots,mesh.roofs,mesh.weeds,mesh.roots = stops,np.asarray(roofs),weeds,roots
    return mesh


def history(s,given,r,v,years,rich,tall):
    """What became of the mean house `s` on one plot: who had it built and with how much money, how one built that year and what
    was done to it since. Fields in `given` were said by somebody and stay. `v` goes from all alike to no two alike."""
    if not v or not s.get("parts",True): return s
    s,q,n = dict(s),r.random(20),np.clip(r.normal(size=12),-2,2)          # always as many, so that no field said moves another
    def say(**fields): s.update({k:x for k,x in fields.items() if k not in given})
    say(wealth=rich*np.exp(v*n[0]*.8))
    money = np.log(s["wealth"]/rich) if rich and s["wealth"] else 0       # above or below what is usual here
    # A house is of its year. The newest ones have the most storeys and stand in the best repair.
    u = np.clip((1.7-abs(s["years"]/years))/1.4,0,1) if "years" in given and years else q[0]
    weather = (1.7-1.4*u)**(2*v)
    if years: say(years=years*weather)
    else: say(age=min(1,s.get("age",HOME["age"])*weather))
    eras = s.pop("eras",[])
    front = {**FRONT,**s["front"]} if "front" in s else None
    fill = {**s.get("fill",{}),**s} if front else s
    if eras and q[1]<1.6*v:
        era = dict(eras[min(len(eras)-1,int(u*len(eras)))])
        colors,caps = (s.pop(k,None) or era.pop(k,None) for k in ("colors","caps"))      # the town's own before the era's
        era = {k:x for k,x in era.items() if k not in ("colors","caps")}
        say(**era)
        if colors: say(color=colors[int(q[2]*len(colors))])
        if caps: say(cap=caps[int(q[3]*len(caps))])
        fill = {**fill,**s}
    # It has been painted since, a little lighter or darker than next door. Now and then somebody wants to be seen.
    bare = fill.get("wall") in ("brick","stone",None)
    loud = q[4]<.2*v and not bare
    def tinted(color,k,loud=False):
        h,l,c = colorsys.rgb_to_hls(*(int(color[i:i+2],16)/255 for i in (1,3,5)))
        if loud: h,l,c = .14*q[5]/.6 if q[5]<.6 else .4+.55*(q[5]-.6),.36+.24*q[6],.38+.22*q[7]      # earths, ochres, greens and blues
        l = np.clip(l*np.exp(v*n[k]*.17),.04,.93)
        rgb = colorsys.hls_to_rgb((h+v*n[k+1]*.012)%1,l,np.clip(c*np.exp(v*n[k+2]*.3),0,1))
        return "#"+"".join(f"{round(x*255):02x}" for x in rgb)
    if "color" in fill: say(color=tinted(fill["color"],1,loud))
    if "trim" in fill: say(trim=tinted(fill["trim"],2))
    if "cap" in fill: say(cap=tinted(fill["cap"],3))
    say(door=CLOTH[int(q[8]*len(CLOTH))])
    # The rhythm of a front is what its builder could span and what light the money bought.
    spread = v*np.array([.24*n[5]+.06*money,.2*n[6],.13*n[7]+.05*money])
    if front:
        front.update(bay=front["bay"]*np.exp(spread[0]*.6),opening=[float(1-(1-front["opening"][0])*np.exp(-spread[1])),float(min(.95,front["opening"][1]*np.exp(spread[2]*.7)))])
        say(front=front)
        return s
    say(bay=s["bay"]*np.exp(spread[0]))
    wide,sill,head = s.get("opening",PARTS["window"]["cut"])
    say(opening=[float(np.clip(wide*np.exp(spread[1]),.24,.94)),float(np.clip(head-(head-sill)*np.exp(spread[2]),.04,head-.2)),head])
    say(eaves=s["eaves"]*np.exp(v*n[8]*.5),rise=s["rise"]*np.exp(v*n[9]*.3))
    # Not every flat has a balcony, and where there are any the builder hung them in rows.
    if s.get("balcony","balcony") and q[9]<.45+.3*s.get("climate",.61)+.15*money:
        kind = s.get("balcony","balcony")
        say(balcony={**(dict(like=kind) if isinstance(kind,str) else kind),"rhythm":1+int(q[10]*2.4)})
    else: say(balcony="")
    if tall and not isinstance(s["storeys"],int):
        levels = list(s["storeys"])
        k = round(len(levels)*np.exp(v*(.5*n[10]+.35*money+.7*(u-.5))))
        higher = 1+v*(.05*n[11]+.05*money)
        levels = [x*higher for x in (levels+levels[-1:]*max(0,k-len(levels)))[:max(1,min(k,2*len(levels)+1))]]
        say(storeys=levels)
        flat = s.get("roof") in ("flat","parapet")
        if flat and len(levels)>1 and "stack" not in s and q[11]<v*(1.1-u):
            # Somebody built on the roof, with what was at hand.
            material,ink = [("wood","#7d6b58"),("rust","#9c5a40"),("paint","#8fa3a0"),("brick","#9c6a55")][int(q[12]*4)]
            say(added=dict(width=s["width"]*(.4+.35*q[13]),depth=s["depth"]*(.35+.3*q[14]),storeys=[2.5]*(1+(q[15]<.25)),wall=material,color=tinted(ink,1),
                           cap=tinted("#8a5a45",3),tiles="rust",roof=[[0,1],[1,1,.9]],rise=.3,eaves=.2,lay=[],chimney=0,parts=["window"],bay=2.1,opening=[.55,.3,.8]))
    if len(floors(s["storeys"]))>1 and q[16]<.9*v:
        material,ink,unit = [("stone","#8d8577",[.9,.45]),("clay","#3b4a48",[.16,.08]),("clay","#c9c4b6",[.3,.3]),("wood","#4a372b",[]),("plaster","#a08d74",[])][int(q[17]*5)]
        say(foot=dict(wall=material,color=tinted(ink,2),courses=unit))
    return s


def design(style,r,height=None,span=None,past=None):
    s = row(STYLES,style)
    h = height or s.get("height") or 14
    for tier in s.get("tiers",[]):
        if "below" not in tier or h<tier["below"] or h/(span or s.get("width",8))<tier.get("slim",0):
            s = {**row(STYLES,r.choice(tier["styles"])),**s}
            break
    if past: s = past(s if "front" in s or s.get("shops") else {**HOME,**s},tall=not (height or s.get("height")))
    for k in ("eras","colors","caps"): s.pop(k,None)
    if "storeys" not in s and s.get("crowns") and h>42: s = {**r.choice(s["crowns"]),**s}
    if "front" in s or s.get("shops"):
        front = {**FRONT,**s.get("front",{})}
        bay,floor = front["bay"],front["floor"]
        wide,up = front["opening"]
        if min(bay,floor)<=0 or min(wide,up)<0 or max(wide,up)>1:
            raise ValueError("Give front positive bay and floor in metres and opening shares from 0 to 1")
        given = s.keys()
        shop = s.get("shops",True)
        n = max(1,round((h-4.7*shop)/floor))
        sill = (1-up)/2
        boards = [[0,0,.5,wide,.06,up,"pane"]]
        if front["sills"]: boards += [[0,.055,t,wide+.11,.24,.042] for t in (sill-.021,1-sill+.021)]
        parts = [dict(cut=[wide,sill,1-sill],boards=boards)]*bool(wide*up)+["cornice","pipe"]
        if s.get("piers") or s.get("fins"): parts.append(dict(like="column",rhythm=max(1,round(s.get("piers",bay)/bay))))
        if s.get("braces"): parts.append(dict(like="brace",rhythm=s["braces"]))
        s = dict(dict(bay=bay,parts=parts,roof="flat",rise=.57,eaves=.16,lay=[],chimney=0,
                      storeys=[4.7]*shop+[floor]*n,tiles="concrete",cap=SLATE,frame="wood",trim="#5c5046",
                      courses=[.31,.11] if front["small"] else [.93,.44],**s.get("fill",{})),**s)
        if s.get("spire"): s.update(roof="spire",rise=h*s["spire"],setbacks={str(int(n*.5)):.83,str(int(n*.8)):.67})
        if s.get("sides"): s["curve"] = s["sides"]
        if span: s.update(width=span,depth=span*s.get("fins",1))
        if s.get("terrace") and h<=21 and "roof" not in given:
            s.update(roof=[[0,1],[1,.93,float(r.uniform(.34,.81))]],rise=2.3,lay=[.32,.2],chimney=.74,tiles="rock")
            if "bay" not in given: s["bay"] = s["terrace"]/max(1,round(s["terrace"]/bay))
    s = {**HOME,**s}
    if height or s.get("height"):
        h = height or s["height"]
        levels = np.asarray(floors(s["storeys"]))
        fit = h/(levels.sum()+s["rise"]+s.get("lift",0))
        s.update(storeys=levels*fit,rise=s["rise"]*fit,lift=s.get("lift",0)*fit)
    return s


def tower(height=None,width=None,depth=None,style="glass",color=None,seed=0,models=(),sign=None,stack=None,lens=None,hour=None):
    """One building, only written down, so that all of a frame are made together."""
    settings = dict(like=style) if isinstance(style,str) else dict(style)
    if hour is not None: settings.setdefault("hour",hour)
    if sign is not None: settings["sign"] = sign
    if stack is not None: settings["stack"] = stack
    settings.setdefault("only",True)                       # whoever asks for one house knows who lives there
    style = json.dumps(settings)
    asked = height,width,depth,style,color,seed
    rule,_,_ = planned(*asked)
    seen = glance(lens,rule.get("hour",19),(),shape(rule,(0,0),0,0))
    return Later((once,raised,asked,tuple(q for q in models if json.dumps(q[0]) in style),seen))


@lru_cache(maxsize=1024)
def planned(height,width,depth,style,color,seed):
    """What one building is, whatever looks at it: its row filled in and its dice."""
    r = np.random.default_rng(seed)
    dice = r.uniform(.35,.92)
    rule = design(json.loads(style),r,height)
    rule.update(width=width or rule["width"],depth=depth or rule["depth"],color=color or rule["color"])
    return rule,dice,r.integers(2**32)


@lasting
def raised(asked,models,seen):
    from .pictures import movie
    rule,dice,seed = planned(*asked)
    b = Blocks(models={k:q for k,*q in models})
    b.dice = dice
    walls = house(b,seed,rule,(0,0),0,0,seen)
    mesh = b.mesh(0)
    mesh.moving = bool(mesh.steam) or any(isinstance(m,tuple) and movie(m[0]) and m[3] for *_,m,look,at,turn in mesh.signs)
    mesh.foundation = walls
    limits = np.cumsum(floors(rule["storeys"]))+rule.get("lift",0)
    level = mesh.positions[mesh.corners.reshape(-1,3),2].mean(1)-mesh.normals[mesh.corners[::3],2]*.01
    mesh.course = np.searchsorted(limits,level)
    edges = np.reshape(skyline.outlined(seed,rule,(0,0),0,0,rule.get("hour",19)),(-1,4,4))
    mesh.posts = len(edges)
    mesh.glows = np.concatenate((edges,np.reshape(throws(seed,rule,(0,0),0,0,rule.get("hour",19)),(-1,4,4)),mesh.spill))
    return mesh


def posts(pitch,weather):
    b = Blocks()
    b.dice = pitch/128
    y = pitch/2-8.69
    for x in (-pitch/6,pitch/6):
        b.tube(TRIM,IRON,[(x,y,.16,.22),(x,y,.31,.22),(x,y,.98,.14),(x,y,1.12,.09),
                          (x,y,5.7,.058),(x,y+.15,6.24,.055),(x,y+.58,6.55,.05),(x,y+2,6.63,.046)],5)
        a = ring(7,1)*[.31,.62]
        b.loft(TRIM,IRON,x,y+2,a,a*.58,6.54,6.71)
    x,y = pitch/2-9,pitch/2-9.6
    b.tube(TRIM,IRON,[(x,y,.16,.19),(x,y,.48,.16),(x,y,4.96,.1),(x,y+.28,5.54,.09),
                      (x,y+1,5.91,.08),(x,y+13,5.81,.045)])
    b.box(SIGNAL,"#24232a",x,y+13,.24,.49,4.26,5.85)
    for z in (4.56,5.055,5.55):
        b.tube(SIGNAL,IRON,[(x+.11,y+13,z,.21),(x+.25,y+13,z,.18)],10)
    return b.mesh(weather)


def tree(settings):
    from .grow import plant
    rule = dict(settings) if isinstance(settings,dict) else dict(kind=settings) if isinstance(settings,str) else {}
    if "like" in rule: rule["kind"] = rule.pop("like")
    defaults = dict(height=7,seed=91)
    if settings is True: defaults["kind"] = "avenue"
    return plant(**{**defaults,**rule})


def park(b,r,x,y,width,color):
    # Four lawns with a gravel walk between them and seats facing the walk.
    def box(kind,ink,u,v,w,d,lo,hi):
        if b.street_z and w==d and w>1:
            b.pave(np.linspace(-w/2,w/2,9),kind,ink,hi,u,v)
        else:
            z = b.street_z([u,v])[0] if b.street_z else 0
            b.box(kind,ink,u,v,w,d,lo+z,hi+z)
    box(TRIM,"#c1ab8b",x,y,width,width,.16,.18)
    a = width/2-1.65
    for i in (-1,1):
        for j in (-1,1):
            u,v = x+i*(a/2+1.65),y+j*(a/2+1.65)
            box(GRASS,color or "#70873c",u,v,a,a,.18,.28)
            for dx,dy in ((-.28,-.27),(.25,-.26),(.17,.24),(-.29,.21)):
                at = np.array([u,v])+a*([dx,dy]+r.uniform(-.085,.085,2))
                b.grove.append((*at,.16+(b.street_z(at)[0] if b.street_z else 0),r.uniform(0,6.28),r.uniform(1.35,2.35),r.integers(3)))
            box(TRIM,IRON,x+i*1.84,y+j*1.84,.17,.17,.28,1.04)
            pt = [x+i*1.84,y+j*1.84]
            b.lamp((*pt,1.04+(b.street_z(pt)[0] if b.street_z else 0)),(.16,.16,.24),0,2)
            box(TRIM,IRON,x+i*1.84,y+j*1.84,.2,.2,1.28,1.34)
            for e in (-.7,.7):
                box(TRIM,IRON,u+e,y+j*1.23,.08,.54,.18,.62)
                box(TRIM,IRON,u+e,y+j*1.48,.08,.06,.62,1.08)
            for k in range(4):
                box(TRIM,"#aa683c",u,y+j*(1.02+.13*k),1.96,.11,.62,.68)
                box(TRIM,"#985032",u,y+j*1.43,1.96,.06,.76+.1*k,.84+.1*k)


def block(b,r,x,y,pitch,h,empty,address,lots=None,style=None,color=None,height=None,plots=None,lawn=False,paving=None,name=None,variation=.5,means=(0,.54),**fields):
    b.mark(address)
    box = b.box
    side = pitch-16
    b.dice = pitch/128
    ink = TRIM if paving else WALK,paving or (color if color and plots==0 and not lawn else "#888481")
    if b.street_z: b.pave(np.linspace(-side/2,side/2,13),*ink,.16,x,y)
    else: box(*ink,x,y,side,side,-.1,.16)
    for e in (-1,1):
        for flip in (False,True):
            b.posts.append((x,y,0,np.arctan2(-e if flip else 0,0 if flip else e)))
            if r.random()<.85:
                u,v = r.uniform(-3,3),e*(side/2-1.35)
                tx,ty = (x+v,y+u) if flip else (x+u,y+v)
                # Keep the five old crown draws in sequence so the same seed still finds the same street.
                for _ in range(5):
                    shape, green = r.random(10),r.integers(3)
                b.trees.append((tx,ty,.16,shape[0]*6.28,.84+.29*shape[1],green))
    width = side-9
    if lawn:
        return park(b,r,x,y,width,color)
    if plots==0 or empty and not (height or style or plots):
        return
    h = height or h
    frontage = r.uniform(17,29) if b.street_z else 22
    n = plots or (1 if h>78 and width<55 else max(2,round(width/frontage)))
    if n*n*12>750000: raise ValueError("Use fewer plots per block to fit 750000 triangles")
    def lot(r,edit):
        look = edit.get("style",style)
        if isinstance(look,list): look = look[r.integers(len(look))]
        tint = edit.get("color",color)
        if edit.get("plots")==0: return False
        b.dice = r.uniform(.35,.92)
        high = edit.get("height",height)
        look = row(STYLES,look or "skyline")
        if "storeys" not in look and ("front" in look or look.get("tiers")):
            distance = np.hypot(u,v)/b.roads[-1]
            high = high or max(8,h*r.uniform(.52,1.4)*max(.37,1.46-distance))
        vary = edit.get("variation",0 if "style" in edit and not edit.keys()&{"years","wealth"} else variation)
        own = {**fields,**({"rooms":[]} if look.get("rooms")==[] else {}),**{k:v for k,v in edit.items() if k in LIFE or k in ("sign","stack","years")}}
        given = {k for q in (fields,edit,style) if isinstance(q,dict) for k in q}
        given |= {"color"} if tint else set()
        given -= {k for k,x in zip(("years","wealth"),means) if k not in edit and fields.get(k)==x}
        rule = design({**look,**own},r,high,a-.38,past=partial(history,given=given,r=np.random.default_rng(r.bit_generator.seed_seq.spawn(1)[0]),
                                                              v=vary,years=means[0],rich=means[1]))
        if not edit and rule["parts"]:
            rule.update(width=min(a-.4,rule["width"]*r.uniform(.8,1.18)),depth=min(a-.4,rule["depth"]*r.uniform(.76,1.23)),
                        storeys=np.asarray(floors(rule["storeys"]))*r.uniform(.85,1.15))
            if len(rule["storeys"])>2: rule.setdefault("setbacks",{str(len(rule["storeys"])-1):r.uniform(.64,.94)})
            rule.setdefault("trade",.89)
        if tint: rule["color"] = tint
        rule.setdefault("door",r.choice(CLOTH))
        rule["streets"] = [0,*([1] if i==(0 if j else n-1) else []),*([2] if n==1 else []),*([3] if i==(n-1 if j else 0) else [])]
        if b.street_z:
            box(TRIM+128*2,"#837468",u,v,a,a,z-a*.24,z)
        b.house(r,rule,(u,v),np.pi if j else 0,z)
    for i in range(n):
        for j in range(n):
            u,v = x+width*((i+.5)/n-.5),y+width*((j+.5)/n-.5)
            a = width/n
            key = f"{address}/{i*n+j}"
            b.mark(key)
            z = .16
            if b.street_z: z += b.street_z([u,v+(1 if j else -1)*a*.5])[0]
            b.sites[key] = ([u,v,z],a)
            edit = (lots or {}).pop(key,{})
            lot(np.random.default_rng(edit.get("seed",r.integers(2**32))),edit)
    b.mark(address)


def district(value):
    fields = dict(like=value) if isinstance(value,str) else dict(value or {})
    if "kind" in fields: fields["like"] = fields.pop("kind")
    return row(DISTRICTS,fields)


def terrain(town,models,ground=None):
    if ground is None and isinstance(town,dict): ground = town.get("ground")
    if callable(ground): return ground
    for key in reversed(models):
        if (ground is None and hasattr(models[key],"at") and hasattr(models[key],"positions") or
            ground is models[key] or isinstance(ground,str) and key==ground): return key
    if ground is not None: raise ValueError("Add the ground first, then give its name or use ground=lambda x,y: .1*x")


@lru_cache(maxsize=8)
def landing(mesh,offset,turn,tile):
    # If the pin fell in the sea, find a dry shelf on the nearest shore.
    m = np.asarray(turn).reshape(3,3)
    x,y = np.linalg.solve(m[:2,:2],-np.array(offset[:2]))
    z = mesh.at(x,y)["height"]
    if mesh.sea is not None and z<=mesh.sea:
        p = mesh.positions[:len(mesh.axes[0])*len(mesh.axes[1])]
        from scipy.ndimage import uniform_filter
        up = mesh.normals[:len(p),2]
        shelf = uniform_filter(up.reshape(*map(len,mesh.axes)),7).ravel()
        cost = np.hypot(p[:,0]-x,p[:,1]-y)+3000*(1-shelf)+800*(1-up)+16*abs(p[:,2]-mesh.sea-4)
        if p[:,2].max()<=mesh.sea: raise ValueError("Lower sea until a bank shows, or give land a wider reach")
        x,y,z = p[np.argmin(np.where(p[:,2]>mesh.sea,cost,np.inf))]
    return m@[x,y,z]+offset


def layout(town):
    # Ground alone says where to build, not how to lay out the streets.
    if isinstance(town,dict) and "ground" in town:
        town = {k:v for k,v in town.items() if k!="ground"} or None
    return row(TOWNS,"city" if town is None else town)


def city(size=None,height=None,seed=0,traffic=None,wet=None,snow=False,square=False,blocks=None,town=None,ground=None,models=(),lens=None,state=None,passage=None,bare=False):
    rule = layout(town)
    if wet is not None and "wet" in rule: rule["wet"] = bool(wet)
    # Whoever draws the streets draws the town. What its row would build around and above them has to be said.
    if isinstance(town,dict) and "streets" in town:
        for k in ("extent","towers","skyline"):
            if k not in town: rule.pop(k,None)
    if isinstance(town,dict) and "height" in town and "towers" not in town: rule.pop("towers",None)
    for q in (rule,*(blocks or {}).values()):
        if isinstance(q,dict): skyline.things(q)                       # says what is wrong with a row before anything is built
    # Local names replace the inherited shopfront as a whole, including its pictogram.
    if isinstance(town,dict) and town.get("trades") and "rooms" not in town and rule.get("rooms"):
        rule["rooms"] = ["shop",*rule["rooms"][1:]]
    if state:
        if state.get("garland") and state["years"]>=0:
            rule["garland"] = state["garland"]
        # The town needs a mirror where water can lie. The shader takes the amounts from the world.
        wet,snow = bool(state["wet"]>0 or state["snow"]>0 or state["years"]<0),False
        if state["years"]: rule["years"] = state["years"]
    if "years" in rule and rule.keys()<={"years"}: rule.update(TOWNS["city"])
    # The street stays put. Age the stone in the shader and let the new trees grow in place.
    if rule.get("years",0)<0: rule["years"] = -1
    if ground and not callable(ground) and hasattr(ground[0],"at"):
        origin = landing(*ground)
        if lens: lens = tuple(lens[0]-origin),*lens[1:]
        if passage is not None: passage = passage-[0,*origin]
        if ground[0].sea is not None: rule["water"] = float(ground[0].sea*ground[2][-1]+ground[1][-1]-origin[-1])
        elif "water" in rule and not (isinstance(town,dict) and "water" in town): rule.pop("water")
    explicit = rule.keys() & {"streets","radial","rows","winding","canal","trams","terrace"}
    grow = rule.keys() & {"reasons","population","ruler","gates","homes","wealth","periods","spokes","pitch","avoid"}
    if not (rule.get("grid") or explicit) and (grow or ground or rule.keys() & {"relief","incline","trades","hall"} or town=={}):
        rule.setdefault("reasons",{"well":[0,0]})
    if explicit or "reasons" in rule: rule.pop("grid",None)
    if rule.get("reasons"):
        rule.setdefault("trades",list(rule["reasons"]))
        styles = rule.get("style",{})
        rule.setdefault("hall",dict(row(STYLES,styles[0] if isinstance(styles,list) else styles),storeys=4,roof="spire",rise=6))
    if "years" in rule and "reasons" in rule: rule["years"] = round(rule["years"])
    # Only meshes named by a part can change this street as the cast moves.
    changes,settlement = json.dumps(blocks or {}),json.dumps(rule)
    models = tuple(q for q in models if json.dumps(q[0]) in changes+settlement)
    # The survey has room for all who may drive. Each frame leaves out who does not.
    said = traffic if traffic is not None else (state or {}).get("wheels")
    own = bool(rule) and (rule.get("flow") or rule.get("trams")) and not rule.get("grid")
    traffic,share = 1,None
    if said is not None:
        if said<0: raise ValueError("Use traffic=0 or a positive traffic density")
        traffic,share = (said,1) if own else (int(np.ceil(said)),said/max(1,np.ceil(said)))
    elif state and state["years"]>=0 and own: traffic = state["traffic"]
    if "extent" in rule and not size:
        far = float(np.abs(boundary(rule["extent"])).max())
        if rule.get("grid"): size = max(92,2*far+16)
        elif "reasons" not in rule: size = 2*far+30
    size = size or rule.get("size",120)
    town = once(survey,size,height or rule.get("height",190),seed,traffic,wet or rule.get("wet",False),snow,square,
                changes,settlement,ground,models)
    if bare:
        mesh = town.bare()
        mesh.share = share
        return mesh
    return town.cut(lens,int((state or {}).get("hour",19)),share,np.zeros((0,4)) if passage is None else passage)


def grow(size,s,seed,floor):
    """Wear a cheaper track after each journey. Split shared stretches only at junctions."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    from collections import defaultdict
    r = np.random.default_rng(seed)
    step,ruler = s.get("spacing",11),s.get("ruler",0)
    pitch = s.get("pitch",3.6*step)
    m = max(1,round(size/(2*pitch)))
    n = 2*m*6+1
    if n*n>750000: raise ValueError("Increase pitch above size/140 to fit the street survey in memory")
    y,x = np.indices((n,n))-n//2
    xy = np.column_stack((x.ravel(),y.ravel()))*size/(n-1)
    z = floor(xy)
    level = s.get("water",-np.inf)
    mud = np.clip(1+level-z,0,1)
    if hasattr(floor,"at"):
        site = floor.at(xy)
        mud += np.maximum(0,site["dampness"]-.65)*site["flow"]*.14
    # Raising the ruler makes the surveyed axes cheap. A wheel of rays works like a grid.
    radius = np.linalg.norm(xy,axis=1)
    if rays:=s.get("spokes"):
        lines = np.minimum(np.abs(np.sin(np.arctan2(*xy.T[::-1])*rays/2))*radius*2/rays,abs((radius+pitch/2)%pitch-pitch/2))
    else: lines = np.minimum(abs((x+3)%6-3),abs((y+3)%6-3)).ravel()
    cost = 1+s.get("damp",3)*mud+24*(z<level)+s.get("altitude",0)*(z-z.min())
    cost *= 1+(1-ruler)*np.exp(5*gaussian_filter(r.normal(size=x.shape),2).ravel())+ruler*5*lines
    for a,b,d in s.get("avoid",[]): cost[np.hypot(*(xy-[a,b]).T)<d] *= 100
    edges = np.arange(n*n).reshape(n,n)
    a,b = np.hstack([np.array([edges[i],edges[j]]).reshape(2,-1) for i,j in
        [(np.s_[:-1],np.s_[1:]),(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:-1],np.s_[1:,1:]),(np.s_[1:,:-1],np.s_[:-1,1:])]])
    length = np.linalg.norm(xy[b]-xy[a],axis=1)
    price = length*(cost[a]+cost[b])*(1+s.get("slope",22)*((z[b]-z[a])/length)**2)
    graph = csr_matrix((price,(np.minimum(a,b),np.maximum(a,b))),shape=(n*n,n*n))
    dry = np.flatnonzero(z>=level)
    if not len(dry): raise ValueError("Lower water or raise the ground above it")
    survey = cKDTree(xy[dry])
    def snap(points): return dry[survey.query(points)[1]]
    hubs,weights,journeys = {},{},[]
    for name,value in s.get("reasons",{"well":[0,0]}).items():
        q = value if isinstance(value,dict) else dict(at=value)
        nodes = np.unique(snap(np.atleast_2d(q["at"])),return_index=True)
        nodes = nodes[0][np.argsort(nodes[1])]
        for k,i in enumerate(nodes):
            hubs[i] = name if not k else name+str(k)
            weights[i] = q.get("weight",1)
            if k: journeys.append((nodes[k-1],i,weights[i]*3))
    if not hubs: raise ValueError('Give reasons such as {"ford":[0,0]}')
    centre = max(weights,key=weights.get)
    homes = s.get("homes",round(s.get("population",size**2/(step*step)*1.5)/4))
    gates = dict(s.get("gates",{}))
    if "gates" not in s:
        for i in range(1 if homes<=1 else 5):
            t = i*2*np.pi/5+.23
            gates[f"gate{i}"] = [np.cos(t)*size,np.sin(t)*size]
    for i in hubs: journeys.append((i,centre,weights[i]))
    for key,point in gates.items():
        i = snap(point)
        gates[key] = xy[i]
        hubs.setdefault(i,key)
        journeys.append((i,centre,2))
    # Local trips link neighbouring outposts as well as the centre.
    ids = edges[::6,::6].ravel()
    ids = ids[(z[ids]>=level)&(radius[ids]<size*(.48+.26*ruler))]
    ids = ids[r.random(len(ids))<np.maximum(ruler,(1-radius[ids]/size*1.66)*min(1.32,homes/(4*m*m)))]
    if homes>1 and len(ids):
        links = cKDTree(xy[ids]).query_pairs(size/(2*m)*1.22)
        ids = snap(xy[ids]+r.normal(size=(len(ids),2))*pitch*.31*(1-ruler))
        for i in ids:
            journeys.append((i,centre,.46))
        journeys.extend((ids[i],ids[j],.24) for i,j in sorted(links))
    wear,near = defaultdict(float),defaultdict(set)
    for src,end,weight in journeys:
        if src==end: continue
        prev = dijkstra(graph,directed=False,indices=src,return_predecessors=True)[1]
        while end!=src:
            k = prev[end]
            a,b = sorted((k,end))
            if not wear[a,b]:
                lo,hi = graph.indptr[a:a+2]
                graph.data[lo+np.searchsorted(graph.indices[lo:hi],b)] *= .47+.53*ruler
            wear[a,b] += weight
            near[a].add(b)
            near[b].add(a)
            end = k
    junctions = {k for k in near if len(near[k])!=2 or k in hubs}
    streets,widths = {},{}
    for start in sorted(junctions,key=lambda k:k not in hubs):
        while near[start]:
            path = [start]
            i = start
            while True:
                j = min(near[i])
                near[i].remove(j)
                near[j].remove(i)
                path.append(j)
                i = j
                if i in junctions: break
            name = hubs.get(start,str(len(streets)))
            while name in streets: name += "_"
            p = xy[path].copy()
            for _ in range(4): p[1:-1] += (1-ruler)*.24*np.diff(p,n=2,axis=0)
            streets[name] = p.tolist()
            widths[name] = s.get("width",5)*(.42+.7*(1-np.exp(-wear[tuple(sorted(path[:2]))]/2)))
    streets.update(s.get("streets",{}))
    # Parcel values and founding dates belong to addresses, independent of the camera and year.
    worth = {}
    if not streets: raise ValueError("Place a gate away from the centre, or add streets")
    for name,p in streets.items():
        q = np.array(p)[:,:2]
        d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        lots = s.get("plots",int(d[-1]/step))
        for j in range(lots):
            t = (j+.5)*d[-1]/lots
            mid = [np.interp(t,d,v) for v in q.T]
            pull = max(w/(1+np.linalg.norm(xy[k]-mid)/pitch) for k,w in weights.items())
            for sign in "+-":
                worth[f"{name}{sign}{j}"] = pull*r.uniform(.68,1.24)*(1+.22*(j in (0,lots-1)))
    s["centre"],s["draw"] = xy[centre],hubs[centre]
    return streets,widths,gates,{key:(i+.5)/homes if homes else np.inf for i,key in enumerate(sorted(worth,key=worth.get,reverse=True))}


def boundary(extent):
    """The outline of a town that was said as a radius or as points."""
    return ring(40,extent)[:,:2] if isinstance(extent,(int,float)) else outline(extent)


def beyond(q,line):
    """How far outside an outline each point lies, less than 0 for those within."""
    a,to = line,np.roll(line,-1,0)-line
    rel = np.asarray(q,float)[...,None,:2]-a
    t = np.clip((rel*to).sum(-1)/(to*to).sum(-1),0,1)
    far = np.linalg.norm(rel-t[...,None]*to,axis=-1).min(-1)
    y,h = rel[...,1],to[:,1]
    over = (y>=0)!=(y-h>=0)
    side = over&(rel[...,0]<np.where(over,y/np.where(h==0,1,h),0)*to[:,0])
    return np.where(side.sum(-1)%2,-far,far)


def weave(s,given,seed):
    """Side and cross streets around the ones that were drawn, as far as the town reaches. They run with the longest straight of
    the first street and leave out what is there already."""
    line,r = boundary(s["extent"]),np.random.default_rng([seed,71])
    drawn = [np.asarray(p,float)[:,:2] for p in given.values()]
    q = drawn[0] if drawn else np.array([[0,-1.],[0,1]])
    legs = np.diff(q,axis=0)
    k = np.linalg.norm(legs,axis=1).argmax()
    u,mid = norm(legs[k]),(q[k]+q[k+1])/2 if drawn else line.mean(0)
    v = np.array([-u[1],u[0]])
    road = s.get("width",6)+2*s.get("kerb",1.35)
    gaps = dict(side=road+2*(s.get("yard",0)+15),cross=max(5.5*s.get("spacing",11),road+30))
    out = {k:p for k,p in given.items()}
    for word,(along,over,shift) in dict(side=(u,v,0),cross=(v,u,.3)).items():
        gap,number = gaps[word],0
        reach = ((line-mid)@over)/gap
        for n in range(int(np.floor(reach.min())),int(np.ceil(reach.max()))+1):
            at = n+shift+(r.uniform(-.09,.09) if n else 0)
            t = np.arange(((line-mid)@along).min(),((line-mid)@along).max(),2.)
            points = mid+over*at*gap+t[:,None]*along
            free = beyond(points,line)<0
            for p in drawn:
                for a,c in zip(p,p[1:]):
                    if abs(norm(c-a)@along)<.75: continue
                    f = np.clip((points-a)@(c-a)/((c-a)@(c-a)),0,1)
                    free &= np.linalg.norm(points-a-f[:,None]*(c-a),axis=1)>.62*gap
            ends = np.flatnonzero(np.diff(np.r_[0,free,0]))
            for a,c in zip(ends[::2],ends[1::2]-1):
                if t[c]-t[a]<max(24,2.2*s.get("spacing",11)): continue
                number += 1
                out[f"{word}{number}"[:-len(str(number))]+"abcdefghijklmnopqrstuvwxyz"[(number-1)%26]*(1+(number-1)//26)] = [points[a].tolist(),points[c].tolist()]
    return out


def paths(size,s,seed=0):
    if "extent" in s:
        s["streets"] = weave(s,s["streets"] if "streets" in s else {},seed)
        return s["streets"]
    if "streets" in s: return s["streets"]
    count = s.get("radial",0)
    rows = s.get("rows",1)
    many,word = (count,"radial") if count else (rows,"rows")
    room = max(1,int(size*(np.pi if count else 1)/s.get("width",6)))                 # side by side, at the rim for those that leave the middle
    if many>room: raise ValueError(f"{many} streets do not fit in {size:g} m. Use {word}={room} or fewer, or a larger size")
    lines = {}
    for i in range(count or rows):
        a = i*2*np.pi/(count or 1)
        t = np.linspace(0,1,max(3,round(size/3)) if s.get("winding") else 2)
        x = (.5*t if count else t-.5)*size
        y = (i-(rows-1)*.5)*size/rows if not count else 0
        y += s.get("winding",0)*np.sin(7*t+i)
        z = np.full(len(t),s.get("terrace",0)*i)
        lines[str(i)] = np.column_stack((x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a),z)).tolist()
    return lines


@lru_cache(maxsize=4)
def refine(mesh,offset,turn,size):
    # Keep the mountain survey and its boundary vertices. Only the cells in town
    # need to hold a wheel or a doorstep. Interpolate the rock and soil there too.
    from scipy.spatial import Delaunay
    from .land import uncarved
    mesh = uncarved(mesh)
    matrix = np.array(turn).reshape(3,3)
    mid = np.linalg.solve(matrix,-np.array(offset))
    radius = (size*.72+38)/np.linalg.norm(matrix[:2,:2],axis=0)
    y,x = mesh.axes
    i,j = [np.clip(np.searchsorted(a,c+[-r,r])+[-1,1],0,len(a)-1) for a,c,r in zip((x,y),mid,radius)]
    if i[0]==i[1] or j[0]==j[1]: raise ValueError("Centre land under the town or increase its reach")
    def axis(a,ends):
        lo,hi = a[ends]
        return np.linspace(lo,hi,2+max(2,round((hi-lo)/max(1.38,size/145))))[1:-1]
    u,v = np.meshgrid(axis(x,i),axis(y,j))
    shape = u.shape
    u,v = u.ravel(),v.ravel()
    k,h = np.searchsorted(x,u)-1,np.searchsorted(y,v)-1
    a,c = (u-x[k])/(x[k+1]-x[k]),(v-y[h])/(y[h+1]-y[h])
    d = np.maximum(0,a+c-1)
    weight = np.column_stack((1-a-c+d,a-d,c-d,d))
    ids = (h*len(x)+k)[:,None]+[0,1,len(x),len(x)+1]
    def extend(q):
        return np.vstack((q,np.einsum("ij,ijk->ik",weight,q[ids]))).astype("f4")
    land = copy(mesh)
    land.positions,land.surface,land.normals = map(extend,(mesh.positions,mesh.surface,mesh.normals))
    old = mesh.corners.reshape(-1,3)
    row,col = np.divmod(old,len(x))
    inside = ((row>=j[0])&(row<=j[1])&(col>=i[0])&(col<=i[1])).all(1)
    border = np.arange(len(x)*len(y)).reshape(len(y),-1)[j[0]:j[1]+1,i[0]:i[1]+1]
    top = np.r_[border[0],border[-1],border[1:-1,0],border[1:-1,-1],np.arange(len(mesh.positions),len(land.positions))]
    # The interior is regular. Triangulate only the join between the two grids.
    from .sculpt import indices
    inner = np.arange(len(top)-len(u),len(top)).reshape(shape)
    seam = np.r_[np.arange(inner[0,0]),inner[0],inner[-1],inner[1:-1,0],inner[1:-1,-1]]
    edges = seam[Delaunay(land.positions[top[seam],:2]).simplices]
    faces = np.vstack((edges[edges.min(1)<inner[0,0]],indices(*shape).reshape(-1,3)+inner[0,0]))
    land.corners = np.vstack((old[~inside],top[faces])).astype("u4").ravel()
    land.damp = land.surface[land.corners[::3],3]/.39
    return land,top,faces


def way_out(p,floor,water,length,grade,grid):
    # A road can spend distance on the contour. Price the work between survey
    # points too, so a short bridge can beat the long way round a gully.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    step = max(12,length/112)
    n = round(length/step)
    y,x = np.mgrid[-(n//2):n//2+1,:n+1]
    axis = norm(p*(abs(p)==max(abs(p))) if grid else p)
    xy = p+step*np.column_stack((x.ravel(),y.ravel()))@np.array([axis,axis[::-1]*[-1,1]])
    z = floor(xy)
    nodes = np.arange(len(z)).reshape(x.shape)
    pairs = []
    for i,j in ((1,0),(0,1),(1,1),(2,1),(1,2),(4,0),(4,4),(0,4)):
        for grid in (nodes,nodes[::-1]) if i*j else (nodes,):
            pairs.append([grid[:len(y)-j,:n+1-i].ravel(),grid[j:,i:].ravel()])
    a,c = np.hstack(pairs)
    run = np.linalg.norm(xy[a]-xy[c],axis=1)
    rise = abs(z[c]-z[a])/run
    earth = z[(a+c)//2]-.5*(z[a]+z[c])
    earth[run<step*3] = 0
    price = run*(1+60*rise**2+6000*np.maximum(0,rise-.7*grade)**2+9*(np.minimum(z[a],z[c])<water))
    price += np.minimum(8*earth**2,run*np.where(earth>0,34,18))
    # It goes on the way its street was going and turns further out.
    price += 5*step*abs(y.ravel()[a]-y.ravel()[c])*np.exp(-np.linalg.norm(xy[a]-p,axis=1)/70)
    start = nodes[len(y)//2,0]
    cost,prev = dijkstra(csr_matrix((price,(a,c)),shape=(len(z),)*2),directed=False,indices=start,return_predecessors=True)
    # It only has to get away from here, so it takes the valley or a pass rather than the summit.
    # And the last farm wants a level, dry yard.
    from scipy.ndimage import maximum_filter,minimum_filter
    lie = (maximum_filter(z.reshape(x.shape),3)-minimum_filter(z.reshape(x.shape),3)).ravel()/step
    path = [np.argmin(cost+(7*np.maximum(0,n-np.hypot(x,y).ravel())+.36*abs(y.ravel()))*step+np.where(z<water+1,1e6,4000*np.maximum(0,lie-.2)))]
    while path[-1]!=start: path.append(prev[path[-1]])
    if len(path)==1: path.insert(0,start+1)
    q = xy[path[::-1]]
    far = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    q = np.column_stack([np.interp(np.linspace(0,far[-1],2+int(far[-1]/9)),far,a) for a in q.T])
    # Ease the corners and move each stretch up or down the slope until the ground is where the road wants to be.
    from scipy.ndimage import gaussian_filter1d
    for _ in range(40):
        q[1:-1] += .22*np.diff(q,n=2,axis=0)
        h = floor(q)
        lean = np.column_stack([(floor(q+e)-floor(q-e))/8 for e in np.eye(2)*4])
        shift = lean*((gaussian_filter1d(h,4,mode="nearest")-h)/(.03+(lean**2).sum(1)))[:,None]
        q[1:-1] += (shift*np.minimum(.5,1.5/np.maximum(1e-9,np.linalg.norm(shift,axis=1)))[:,None])[1:-1]
    return q.tolist()


def met(way,ways):
    """A road out of town as far as the first other road it comes to, and where that is. None when it meets none."""
    for i,p in enumerate(way):
        for name,other in ways.items():
            k = np.linalg.norm(np.subtract(other,p),axis=1).argmin()
            if 0<k and i and np.linalg.norm(np.subtract(other[k],p))<16: return [*way[:i],other[k]],(name,other[k])
    return way,None


def bedded(land,surface,positions,offset,matrix,roads):
    """Let the ground give way to the roads out of town. It is split finely enough to hold them, cut back above them and filled
    below, at the slope loose earth stands at. Where it falls too far away it stays, and the road crosses on a bridge."""
    from scipy.spatial import cKDTree
    from .grow import divide
    path = np.concatenate([p for p,_ in roads])
    half = np.concatenate([np.where(open_,w/2+.7,-1) for p,(w,open_,_) in roads])
    # How far out on a bridge each sample lies. The bank falls away under it from its first pier.
    into = np.concatenate([np.linalg.norm(p[:,None,:2]-p[None,~over,:2],axis=2).min(1) if over.any() and not over.all() else over*99.
                           for p,(_,_,over) in roads])
    out = np.concatenate([np.linalg.norm(p[:,:2]-p[0,:2],axis=1) for p,_ in roads])
    near = cKDTree(path[:,:2])
    faces = land.corners.reshape(-1,3)
    world = np.column_stack((positions@matrix.T+offset,land.normals,surface,land.positions[:,2]))
    middle = world[faces,:2].mean(1)
    reach = np.linalg.norm(world[faces,:2]-middle[:,None],axis=2).max(1)+17+half.max()      # nothing on the rim of these may move
    some_ = np.zeros(len(faces),bool)
    for pick in (reach<40,reach>=40):          # the many small faces need not look far for a road
        if pick.any(): some_[pick] = near.query(middle[pick],distance_upper_bound=reach[pick].max())[0]<reach[pick]
    def pitch(mid):
        q = mid.reshape(-1,mid.shape[2])
        far,k = near.query(q[:,:2])
        return np.maximum(1.5+out[k]*.0016,(far-9)*.55).reshape(mid.shape[:2])
    q = divide(world[faces[some_]].astype(float),pitch,world.shape[1])
    far,k = near.query(q[:,:2])
    # Between two samples of a road its bed goes on straight.
    way = np.array([np.gradient(path[:,i]) for i in range(3)]).T
    way[1:-1][np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)[1:]>30] = 0
    along = np.clip(((q[:,:2]-path[k,:2])*way[k,:2]).sum(1)/np.maximum(1e-9,(way[k,:2]**2).sum(1)),-.5,.5)
    level = path[k,2]+along*way[k,2]-.07
    side = np.maximum(0,np.linalg.norm(q[:,:2]-path[k,:2]-along[:,None]*way[k,:2],axis=1)-half[k])
    # Where a hillside goes on and on a bank gets steeper, so that it always comes to an end at the ground.
    steep = .2*np.maximum(0,side-3)**2
    foot = level-side*.62-steep-1.4*into[k]-4*np.maximum(0,5-out[k])
    z = np.where((half[k]>0)&(far<16+half[k]),np.clip(q[:,2],np.minimum(foot,level),level+side*.95+steep),q[:,2])
    moved = z-q[:,2]
    kept = copy(land)
    n = len(land.positions)
    low = (np.column_stack((q[:,:2],z))-offset)@np.linalg.inv(matrix).T
    before = low.copy(); before[:,2] = q[:,12]
    earth = np.clip(abs(moved)*1.4,0,.8)[:,None]
    paint = q[:,6:12].copy()
    paint[:,:3] += (np.array([.17,.125,.08])*(.75+.5*np.sin(q[:,:1]*1.7+q[:,1:2]*.9)**2)-paint[:,:3])*earth
    kept.positions = np.vstack((land.positions,before)).astype("f4")
    kept.normals = np.vstack((land.normals,q[:,3:6])).astype("f4")
    kept.surface = np.vstack((surface,paint)).astype("f4")
    kept.corners = np.r_[faces[~some_].ravel(),n+np.arange(len(q),dtype="u4")].astype("u4")
    kept.damp = kept.surface[kept.corners[::3],3]/.39
    return kept,np.vstack((positions,low)).astype(positions.dtype)


def eased(land,mesh,ids):
    """Average the new face normals at coincident corners just along the cut."""
    p = land.positions
    changed = ids[(p[ids,2]!=mesh.positions[ids,2]).any(1)]
    if not len(changed): return
    a,c,d = p[changed].transpose(1,0,2)
    q,indices = np.unique(p[changed.ravel()],axis=0,return_inverse=True)
    normals = np.zeros_like(q)
    np.add.at(normals,indices,np.repeat(np.cross(c-a,d-a),3,0))
    land.normals = mesh.normals.copy()
    land.normals[changed.ravel()] = norm(normals)[indices]


@lasting
def carved(land,offset,turn,size,seed,grade,roads,built_over):
    """The land with a town cut into it. It is called after what shapes it, so whatever grows on it stays when only the town's
    lights or shops become others."""
    mesh,top,faces = refine(land,offset,turn,size)
    matrix = np.array(turn).reshape(3,3)
    out,offset = copy(mesh),np.asarray(offset,float)
    out.positions = mesh.positions.copy()
    plan = (mesh.positions[top]@matrix.T+offset)[:,:2]
    changed = np.isfinite(grade)
    out.positions[top[changed],2] = (grade[changed]-offset[-1])/matrix[2,2]
    ids = top[faces]
    dug = [plan[changed]]
    if changed.any():
        # Cultivated strips follow the easy ground, fading back to native soil.
        from scipy.spatial import cKDTree
        edge = np.hypot(*plan.T)/size
        rng = np.random.default_rng(seed)
        seeds = rng.uniform(-size,size,(round(10+(size/30)**2),2))
        gap,patch = cKDTree(seeds).query(plan+np.sin(plan[:,::-1]*.063)*1.6,2)
        tilled = np.clip(1.6-edge*1.9,0,1)*np.clip(8*mesh.normals[top,2]-6.9,0,1)
        shade = rng.uniform(.58,1.32,len(seeds))[patch[:,0]]-.37*np.exp(-.6*(gap[:,1]-gap[:,0]))
        out.surface = mesh.surface.copy()
        out.surface[top,:3] *= (1+tilled*(shade-1))[:,None]
    if roads:
        mesh,out.positions = bedded(mesh,out.surface,out.positions,offset,matrix,roads)
        for key in ("surface","corners","damp","normals"): setattr(out,key,getattr(mesh,key))
        ids = mesh.corners.reshape(-1,3)
        # No tree or stone stands on a road.
        dug += [p[open_,:2]+u*norm(np.gradient(p[:,:2],axis=0))[open_][:,::-1]*[-1,1] for p,(w,open_,_) in roads for u in np.arange(-w/2,w/2+1,2)]
    if changed.any() or roads: out.bare,out.clear = land,(np.vstack(dug),matrix,offset,plan_of(built_over))
    eased(out,mesh,ids)
    return settle(out)


def journey(rows):
    """Where the lens goes, each place once. The last column is 1 where a take begins or ends."""
    if not len(rows): return rows
    ends = np.r_[True,(np.diff(rows[:,0])<=.005)&(np.linalg.norm(np.diff(rows[:,1:],axis=0),axis=1)>.4)]
    ends |= np.r_[ends[1:],True]
    return np.unique(np.column_stack((np.round(rows[:,1:],1),ends)),axis=0)


def roofed(s):
    """The roof of a house as points of [height, radius], both as shares."""
    roof = s["roof"]
    if not isinstance(roof,str): return roof
    if roof not in ROOFS: raise ValueError("Give roof points [height,radius] or try hip")
    return ROOFS[roof]


def outside(house,way):
    """How far each place is outside the walls and the roof that a house has at that height. Its court is outside as well."""
    s = house["s"]
    p,inside,axes,levels,_ = footprint(s,house["turn"])
    heights = np.r_[0,np.cumsum(levels)]+s.get("lift",0)
    parts = skyline.sections(s,p,axes,heights)
    head,rim = parts[-1][3]@axes.T,[(heights[-1]+s["rise"]*h,np.maximum(.01,[r[0],r[-1]])) for h,*r in roofed(s)]
    parts += [(a,c,head*f@axes,head*g@axes) for (a,f),(c,g) in zip(rim,rim[1:])]
    at,up,far = way[:,:2]-house["xy"],way[:,2]-house["z"],np.full(len(way),np.inf)
    for lo,hi,foot,top in parts:
        level = (up>min(lo,hi)-.5)&(up<max(lo,hi)+.5)
        if level.any(): far[level] = np.minimum(far[level],np.minimum(beyond(at[level],foot),beyond(at[level],top)))
    return np.maximum(far,-beyond(at,inside)) if s.get("court") else far


def out_of_the_way(house,way):
    """A house as it is built when the lens goes through where it would stand: as low as leaves three metres under the lens, or not
    at all. None says it may stay as it is. A house where a take begins or ends is meant, and the lens may be in it."""
    s,up,far = house["s"],way[:,2]-house["z"],outside(house,way)
    if ((way[:,3]>0)&(far<0)).any(): return
    # High up it flies past, and wants more room beside it than somebody who walks along a wall.
    room,levels = np.where(up>6,2,.2),floors(s["storeys"])
    if not (far<room).any(): return
    tops = np.cumsum(levels)+s.get("lift",0)+s["rise"]*max(q[0] for q in roofed(s))
    while (hit:=far<room).any():
        levels = levels[:min(len(levels)-1,int(np.searchsorted(tops,up[hit].min()-3,"right")))]
        if not len(levels): return False
        house = dict(house,s=dict(s,storeys=np.asarray(levels).tolist()))
        far = outside(house,way)
    return house


def dot_at(lens,hour,way,at,radius):
    from .lens import depth
    return dot(depth(np.subtract(at,lens[0]),lens[2] if len(lens)>2 else ())-radius,lens[1]) if lens else .001


def stilts(b,sight,pave,corners,center,along,away,w,d,z,bottom,green):
    """The piers and ledge under a raised floor, when they are near enough to see."""
    if sight>.37: return                  # the footing below it stays
    b.boards((pave,"#baab93"),center[None],z-.11,along[None],-away[None],np.array([w+.46]),d+.56,.22)
    for a,c in zip(corners,np.roll(corners,-1,0)):
        side = norm(c-a)
        out = side[::-1]*[1,-1]
        piers = np.linspace(a,c,2+int(np.linalg.norm(a-c)/3))[:-1]+out*.11
        n = len(piers)
        # A pier carries the ledge, is let into it by a finger's breadth and stands a little deeper than the footing.
        b.boards((pave,"#99836b"),piers,(z+bottom)/2-.125,side[None],out[None],np.full(n,.37),.29 if sight<.29 else 0,z-bottom-.15)
        if sight>.13: continue
        b.boards((TRIM,IRON),piers+out*.16,z-.58,side[None],out[None],np.full(n,.13),.17,.13)
        if green: b.weeds.extend((*pt,z-.54,b.dice*6,.27,0) for pt in piers+out*.15)
    b.kept.append((0,len(b.faces)))


def garland(b,sight,x,y,pitch,colors):
    """At a distance keep each lamp's colour and the area it lights."""
    for e in (1,2):
        line = [(x+u,y+pitch*e/3,5.16+.021*u*u,.022) for u in np.linspace(-8.69,8.69,27)]
        b.tube(TRIM,IRON,line[::2] if sight>.044 else line,4)
        for j,(a,c,z,_) in enumerate(line[1:-1]):
            color = colors[j%len(colors)]
            if sight<.09:
                b.tube(SIGN,color,[(a,c,z-.33,.045),(a,c,z-.23,.13),(a,c,z-.09,.11),(a,c,z,.033)],7)
            else:
                radius,tall = max(.097,.4*sight),max(.33,.8*sight)
                ink = (*np.array(tint(color))*16777216*(.097*.33/(radius*tall)),b.dice)
                b.tube(SIGN,ink,[(a,c,z-.165-tall/2,radius),(a,c,z-.165+tall/2,radius)],4)


def plots(b,s,lines,edits,ground,seed,size):
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    growing = lines is None
    years,wealth = s.get("years",150),s.get("wealth",1)
    field_fn = ground if callable(ground) else None
    if field_fn: ground = None
    grid = lines=={}
    gates,widths,grain = {},{},max(1.38,size/145)
    if not ground:
        # Sample densely under the streets and let the outer ground run to the horizon.
        def floor(q):
            x,y = q[:,:2].T
            if field_fn: return np.array([field_fn(a,b) for a,b in zip(x,y)])
            return q[:,:2]@s.get("incline",[0,0])+s.get("relief",0)*(
                .62*np.sin(.026*x+.018*y)*np.cos(.031*y)+.29*np.sin(.045*y-.017*x)+.09*np.sin(.11*x+.073*y))
        side = size*.5+30
        flat = grid and not (field_fn or s.keys() & {"bank","incline","relief","water","fields"})
        step = side/10 if flat else max(1.42 if field_fn or s.get("relief") or s.get("incline") else 2.4,side/86)
        grain = step
        edge = side*np.geomspace(1.016,16,8 if flat else 21)
        span = np.r_[-edge[::-1],np.linspace(-side,side,1+round(2*side/step)),edge]
        if grid:
            shoulder = size/2+np.arange(-11,5,2.5 if flat else 1.35)
            span = np.unique(np.r_[span,shoulder,-shoulder])
        plan = np.column_stack([a.ravel() for a in np.meshgrid(span,span)])
    from scipy.spatial import cKDTree
    width,step,walk = s.get("width",6),s.get("spacing",11),s.get("kerb",1.35)
    if not growing and "years" in s:
        s["abandoned" if s["years"]<0 else "age"] = min(1,abs(s["years"])/50)
    surveyed = ground and hasattr(ground[0],"at")                # a tile of terrain has a grid as well, but nothing to ask between its points
    if ground:
        mesh,offset,matrix,tile = ground
        if surveyed: mesh,top,faces = refine(mesh,offset,matrix,size)
        from .movement import Footing
        if not surveyed:                                         # streets are cut into a private copy. What was surveyed is cut by carved()
            b.land = copy(mesh)
            b.land.positions = mesh.positions.copy()
        matrix = np.array(matrix).reshape(3,3)
        if matrix[2,2]<=0 or np.linalg.norm(matrix[:2,2])>1e-6: raise ValueError("Keep ground upright and rotate it about Z")
        land = mesh.positions if surveyed else b.land.positions
        world = land@matrix.T+offset
        if surveyed:
            inverse = np.linalg.inv(matrix[:2,:2])
            def floor(q):
                u,v = ((q[:,:2]-offset[:2])@inverse.T).T
                x,y = mesh.axes[::-1]
                i,j = [np.clip(np.searchsorted(axis,t)-1,0,len(axis)-2) for axis,t in ((x,u),(y,v))]
                a,c = (u-x[i])/(x[i+1]-x[i]),(v-y[j])/(y[j+1]-y[j])
                h,l,m,n = world[(j*len(x)+i)[:,None]+[0,1,len(x),len(x)+1],2].T
                return h+a*(l-h)+c*(m-h)+np.maximum(0,a+c-1)*(h+n-l-m)
            floor.at = lambda q: mesh.at(*((q-offset[:2])@inverse.T).T)
        elif tile:
            floor = Footing((mesh,np.array(offset),matrix),[0]*3,np.eye(3),1,np.eye(3),np.zeros(3),1).heights
            top = np.arange(len(mesh.axes[0])*len(mesh.axes[1]))
        else:
            from scipy.interpolate import LinearNDInterpolator
            top = np.flatnonzero(mesh.normals[:,2]>0)
            if len(top)<3: raise ValueError("Give ground an upward surface or use terrain")
            # Collapse shared vertices before triangulation. A regular survey needs no search.
            from scipy.interpolate import RegularGridInterpolator
            xyz = np.unique(world[top],axis=0)
            x,y = (np.unique(q) for q in xyz[:,:2].T)
            if len(x)*len(y)==len(xyz) and np.array_equal(xyz[:,1],np.tile(y,len(x))):
                field = RegularGridInterpolator((x,y),xyz[:,2].reshape(len(x),len(y)),bounds_error=False)
            else: field = LinearNDInterpolator(xyz[:,:2],xyz[:,2])
            def floor(q):
                z = field(q[:,:2])
                if not np.isfinite(z).all(): raise ValueError("Enlarge the ground to hold the streets and plots")
                return z
        if surveyed:
            plan = world[top,:2]
            first = vertex = np.arange(len(plan))
        else: plan,first,vertex = np.unique(world[top,:2],axis=0,return_index=True,return_inverse=True)
    elif s.get("relief") or field_fn:
        # Outside the town a single triangle may span a hill. Route on what
        # was actually meshed, even where the underlying function dips away.
        heights = floor(plan).reshape(len(span),-1)
        def floor(q):
            x,y = q[:,:2].T
            i,j = np.clip(np.searchsorted(span,[x,y])-1,0,len(span)-2)
            a,c = (x-span[i])/(span[i+1]-span[i]),(y-span[j])/(span[j+1]-span[j])
            h,l,m,n = heights[j,i],heights[j,i+1],heights[j+1,i],heights[j+1,i+1]
            return h+a*(l-h)+c*(m-h)+np.minimum(a,c)*(h+n-l-m)
    if growing: lines,widths,gates,rank = grow(size,s,seed,floor)
    if grid:
        cross = b.roads[len(b.roads)//2]
        gates = {k:np.array(p) for k,p in zip(("south","east","north","west"),((cross,-size/2),(size/2,cross),(-cross,size/2),(-size/2,-cross)))}
    if not grid and not gates:
        gates = {k:np.asarray(p[-1][:2] if np.any(p[-1][:2]) else p[0][:2]) for k,p in lines.items()}
    if gates: exits = cKDTree(list(gates.values()))
    approaches,banks,joins,beds,hilly = {},[],{},{},False
    climb = s.get("grade",.14)
    if climb<=0: raise ValueError("Give a positive grade, such as .08 for an eight percent climb")
    if (surveyed or not ground) and gates:
        lines = dict(lines)
        for k,p in gates.items():
            if not np.any(p) or np.linalg.norm(p)<size*.31 and len(gates)>1: continue
            label = str(k)+" road"
            if label in lines: continue
            run = max(1250,4*size)
            hilly = ground or field_fn or s.get("relief") or s.get("incline")
            way = way_out(p,floor,s.get("water",-np.inf),run,climb,grid) if hilly else [p,p+norm(p)*run]
            if hilly: way,joins[label] = met(way,{k:lines[k] for k in approaches})
            lines[label],approaches[label] = way,None

    tree = cKDTree(plan)
    raw = world[top[first],2] if ground else floor(plan)
    grade = np.full(len(plan),np.inf)
    if grid:
        # Earth laps over the outside lane, except where a road runs on into the fields.
        if ground or field_fn or s.get("incline") or s.get("relief"):
            from scipy.interpolate import RegularGridInterpolator
            axis = np.linspace(-size/2,size/2,2*len(b.roads)-1)
            knots = floor(np.array(np.meshgrid(axis,axis)).reshape(2,-1).T).reshape(len(axis),-1)
            # Share a grade between adjoining junctions. Steep blocks step down at their walls.
            for _ in axis:
                for v in (knots,knots.T):
                    slope = np.diff(v,axis=0)
                    excess = slope-np.clip(slope,-.11*np.diff(axis)[:,None],.11*np.diff(axis)[:,None])
                    v += np.diff(excess,axis=0,prepend=0,append=0)*.5
            b.street_z = RegularGridInterpolator((axis,axis),np.maximum(knots.T,s.get("water",-np.inf)+.7),bounds_error=False,fill_value=None)
        if surveyed or len(b.centers)>4 or "extent" in s:
            # Leave the expensive corners of the survey unbuilt. A through street
            # still needs a bank on the way to each gate.
            pitch = b.roads[1]-b.roads[0]
            axis = b.roads[:-1]+pitch/2
            centres = np.array(np.meshgrid(axis,axis)).reshape(2,-1).T
            cost = np.linalg.norm(centres,axis=1)/size
            if surveyed:
                site = floor.at(centres)
                cost += site["slope"]/130+.08*site["dampness"]
            cost += np.random.default_rng(seed).uniform(-.064,.064,len(cost))
            keep = (cost<.5)|(abs(centres).min(1)<pitch*.6)
            if "extent" in s: keep = beyond(centres,boundary(s["extent"]))<0
            if not keep.any(): keep[np.linalg.norm(centres,axis=1).argmin()] = True
            if edits:
                fixed = {key.split("/")[0] for key in edits}
                keep |= [f"{i},{j}" in fixed for j in b.centers for i in b.centers]
            if not keep.all():
                built = cKDTree(centres[keep])
                b.limit = lambda q: built.query(q,p=np.inf)[0]-pitch/2-8
        lanes = np.ravel(np.column_stack((b.roads-8,b.roads+8)))
        if b.street_z: lanes = np.unique(np.r_[lanes,np.linspace(-size/2,size/2,1+int(size/5))])
        b.pave(lanes,ROAD,"#36383d",0)
        # Every quarter of a block goes with the junction at its corner. Those that slope mirror nothing.
        axis = np.linspace(-size/2,size/2,2*len(b.roads)-1)
        q = np.stack(np.meshgrid(axis,axis),2)
        h = b.street_z(q) if b.street_z else np.zeros(q.shape[:2])
        h = np.stack((h[:-1,:-1],h[:-1,1:],h[1:,:-1],h[1:,1:]),2).reshape(-1,4)
        mid,half = ((q[:-1,:-1]+q[1:,1:])/2).reshape(-1,2),(axis[1]-axis[0])/2
        keep = np.ptp(h,axis=1)<.01
        if b.limit: keep &= b.limit(mid)<=0
        b.mirrors += [(*at,z,half,0,0,half) for at,z in zip(mid[keep],h[keep].mean(1))]
        x,y = plan.T
        rim = np.linalg.norm(np.maximum(0,abs(plan)-size/2+15),axis=1)-11
        rim += 1.8*np.sin(x*.078+y*.134)+1.25*np.sin(y*.166-x*.091)
        if b.limit: rim = np.maximum(rim,b.limit(plan)+2.6+2*np.sin(y*.123+x*.081))
        mouth = np.min([np.linalg.norm((plan-p)*np.where(abs(p)>size/2-1,.34,1),axis=1) for p in gates.values()],0)
        verge = np.minimum(rim,mouth-3.2)
        cover = abs(plan).max(1)<size/2+3
        if b.limit: cover &= verge<10
        grade[cover] = np.clip(.12*verge[cover],-.32,.23)
        if b.street_z: grade[cover] += b.street_z(plan[cover])
        if s.get("trees",True):
            r = np.random.default_rng(seed)
            for a,c in zip(rect(size,size),np.roll(rect(size,size),1,0)):
                u = norm(c-a)
                for k in np.arange(8,size,6):
                    pos = a+u*k+u[::-1]*[-1,1]*r.uniform(23,46)
                    if b.limit and b.limit(pos)>48: continue
                    if exits.query(pos)[0]<12 or r.random()<.43: continue
                    h = floor(pos[None])[0]
                    if h>s.get("water",-np.inf): b.trees.append((*pos,h,r.random()*6,r.uniform(.7,1.8),0))
        # The outer lane has a second bank too. Leave space at its mouths.
        for k,(a,c) in enumerate(zip(rect(size,size),np.roll(rect(size,size),-1,0))):
            lines[f"verge{k}"] = [a*(1-4/size),c*(1-4/size)]
    if "extent" in s and not grid: b.limit = partial(beyond,line=boundary(s["extent"]))
    sites,occupied,crossings = {},{},{}
    hall = s.get("hall")
    parallel = not (growing or "streets" in s or s.get("radial") or s.get("winding"))
    if not parallel:
        for name,points in lines.items():
            if name in approaches: continue
            q = np.array(points)[:,:2]
            crossings[name] = np.concatenate([np.linspace(a,c,2+int(np.linalg.norm(a-c))) for a,c in zip(q,q[1:])])
    built_over = []                                       # every stretch of street and every plot, as centre, axes and half sizes
    # A stroke paints the parcels along it. A change by address still wins.
    strokes = []
    for stroke in s.get("through",[]):
        q = np.asarray(stroke["line"],float)
        strokes.append((q[:-1],np.diff(q,axis=0),district(stroke["set"])))
    styles = (s.get("edge") or ["timber","barn",dict(like="adobe",storeys=1),""]) if grid else s.get("style",{})
    if not isinstance(styles,list): styles = [styles]
    for i,(name,points) in enumerate(lines.items()):
        outside = name in approaches
        width,walk = widths.get(name,s.get("width",6)),s.get("kerb",1.35)
        if outside: width = min(width,4.8)
        elif grid: width,walk = 1,0
        if growing: walk = s.get("kerb",min(.94,width*.16))
        p = np.asarray(points,float)
        if p.shape[1]==2: p = np.column_stack((p,np.zeros(len(p))))
        distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
        if np.any(np.diff(distance)<=0): raise ValueError(f"Give {name} distinct XY points along its length")
        length = distance[-1]
        run = 0 if outside else s.get("extend",0)
        if run:
            delta = np.diff(p,axis=0)
            p = np.vstack((p[0]-run*delta[0]/distance[1],p,p[-1]+run*delta[-1]/(length-distance[-2])))
            distance = np.r_[0,distance+run,length+2*run]
        crossing = len(lines)>1 and ("streets" in s or s.get("radial"))
        stride = (16 if len(p)==2 else 3) if outside else .6 if crossing else 1.25 if growing or ground or field_fn else 3
        samples = np.unique(np.round(np.r_[distance,np.linspace(0,distance[-1],1+int(np.ceil(distance[-1]/stride)))],9))
        path = np.column_stack([np.interp(samples,distance,u) for u in p.T])
        left = norm(np.gradient(path[:,:2],samples,axis=0))[:,::-1]*[-1,1]
        half = width/2
        canal = s.get("canal")
        z = floor(path)
        path[:,2] += gaussian_filter1d(z,width/stride*.5,mode="nearest")
        path[[0,-1],2] = z[[0,-1]]+p[[0,-1],2]
        if "water" in s: path[:,2] = np.maximum(path[:,2],s["water"]+.42)
        if grid and not outside:
            path[:,2] = b.street_z(path[:,:2]) if b.street_z else 0
        if outside:
            if b.street_z: path[0,2] = b.street_z(path[0,:2])[0]
            # Balance cuts against fills between the steepest feasible profiles.
            limit = climb*samples
            bed = path[:,2]
            shoulder = np.maximum(*(floor(path[:,:2]+left*d) for d in (-half,half)))
            bed += np.clip((samples-10)/30,0,1)*np.clip(shoulder-bed+.04,0,1.6)
            low = np.minimum.accumulate(bed-limit)+limit
            high = np.maximum.accumulate(bed+limit)-limit
            low = np.minimum.accumulate((low+limit)[::-1])[::-1]-limit
            high = np.maximum.accumulate((high-limit)[::-1])[::-1]+limit
            bed[:] = np.clip((low+high)*.5,bed[0]-limit,bed[0]+limit)
            if joins.get(name):
                # It comes in level with the road it joins.
                other = beds[joins[name][0]][0]
                end,left_ = other[np.linalg.norm(other[:,:2]-joins[name][1],axis=1).argmin(),2],limit[-1]-limit
                bed[:] = np.clip(bed,end-left_,end+left_)
            walk = 0
        others = [q for road,q in crossings.items() if road!=name]
        obstacles = np.vstack(others) if others else np.empty((0,2))
        nearby = cKDTree(obstacles)
        # Neighbours at different levels divide the hillside instead of opening a crossing.
        reach = np.full(len(path),float(half+walk))
        if gates and growing and not outside:
            distance_out = exits.query(path[:,:2])[0]
            reach *= .53+.47*np.minimum(1,distance_out/8)
        if len(obstacles) and growing and not outside:
            gap,index = nearby.query(path[:,:2])
            separate = (abs(floor(obstacles[index])-path[:,2])>1.4)&(gap>3)
            reach[separate] = np.minimum(reach[separate],gap[separate]*.39)
            reach = gaussian_filter1d(reach,1.25)
        for a,c,h in zip(path[:-1,:2],path[1:,:2],np.maximum(reach[:-1],reach[1:])):
            u = (c-a)/np.linalg.norm(c-a)
            built_over.append(((a+c)/2,np.array([u,[-u[1],u[0]]]),(np.linalg.norm(c-a)/2+.3,h+.06)))
        patch = np.asarray(tree.query_ball_point(path[:,:2].mean(0),distance[-1]+half+walk+3),int)
        dist,idx = cKDTree(path[:,:2]).query(plan[patch],distance_upper_bound=half+walk+1)
        idx = np.minimum(idx,len(path)-1)
        touch = (dist<reach[idx]+.52) & (not grid or outside)
        if outside: touch &= abs(raw[patch]-path[idx,2])<2.1
        local = patch[touch]
        level = minimum_filter1d(path[:,2],3)[idx[touch]]-(1.25 if canal else .08)
        grade[local] = np.minimum(grade[local],level)
        b.mark(name)
        def edge(across,up):
            q = path.copy()
            q[:,:2] += left*(across*reach/(half+walk))[:,None]
            q[:,2] += up
            return q
        def band(a,c,color,kind=ROOF):
            b.faces.append((np.stack((a[:-1],a[1:],c[1:],c[:-1]),1),kind,color,b.dice))
        level = .018 if canal else .098
        wear = (round(max(s.get("age",0),s.get("abandoned",0))*15)<<12)+(round(max(s.get("grown",0),s.get("abandoned",0))*15)<<20)
        pave = TRIM+128*2+wear
        road = s.get("paving","#205565" if canal else "#ae9c87")
        a,c = edge(-half,level),edge(half,level)
        if not canal and not outside:
            # Replace a steep run with level treads, closing the vertical face of each.
            runs = np.diff(path[:,2])
            count = np.where(abs(runs)>.31*np.diff(samples),np.ceil(abs(runs)/.17),1).astype(int)
            if max(count)>1:
                def steps(q):
                    t = np.repeat(np.arange(len(count)),count)
                    f = (np.arange(len(t))-np.repeat(np.cumsum(count)-count,count))/count[t]
                    low = q[t]+(q[t+1]-q[t])*f[:,None]
                    high = np.vstack((low[1:],q[-1]))
                    high[:,2] = np.where(count[t]>1,low[:,2],high[:,2])
                    return np.vstack((np.stack((low,high),1).reshape(-1,3),q[-1]))
                a,c = steps(a),steps(c)
        from .matter import recipe
        if not grid or outside:
            still = (canal or s.get("wet")) and not outside and np.ptp(path[:,2])<.01
            if still:
                b.mirrors += [(*(q+t)/2,path[:,2].mean()+level,*(t-q)/2,*norm(t-q)[::-1]*[-half,half]) for q,t in zip(p[:-1,:2],p[1:,:2])]
            if still and not canal:
                # What is painted on asphalt goes with each piece: a dash in the middle, a zebra before a crossing and here and
                # there along a street, and nothing where two streets meet.
                mid = (samples[1:]+samples[:-1])/2
                gap = nearby.query((path[1:,:2]+path[:-1,:2])/2)[0]-half if len(obstacles) else (mid-30)%60+1.2
                paint = np.where(gap<1.2,4,np.where(gap<4.2,2,mid%9<3))
                for k in np.unique(paint):
                    on = paint==k
                    b.faces.append((np.stack((a[:-1],a[1:],c[1:],c[:-1]),1)[on],ROAD+wear+int(k)*2**16,road,-half))
            elif outside and hilly:
                # Out of town it is tarmac with a line where many motors drive, else gravel with two worn tracks.
                tar = s.get("motor",s.get("technology",.5))>.6
                b.faces.append((np.stack((a[:-1],a[1:],c[1:],c[:-1]),1),ROAD+wear+(5-4*tar)*2**16,"#4b4b4c" if tar else "#80705a",-half))
            else: band(a,c,road,WATER if canal else COURSE+128*recipe("granite")+wear)
        for k in (0,-1):
            end = np.array([a[k],c[k]])
            if k and np.array_equal(a[-2,:2],a[-1,:2]): end[:,2] = np.minimum(end[:,2],[a[-2,2],c[-2,2]])     # the last stair has a face of its own
            band(end,end-[0,0,1.5],"#82735f",pave)
        if outside:
            # Where the rock clears a lorry, keep the hill and line the bore.
            deep = z>path[:,2]+5.6
            over = path[:,2]-z>5
            beds[name] = path.copy(),(width,~deep,over)
            approaches[name] = np.vstack((a[~deep],c[~deep]))
            if deep.any():
                for q,t in ((edge(-half,0),edge(-half,4.7)),(edge(-half,4.7),edge(half,4.7)),(edge(half,4.7),edge(half,0))):
                    shell = np.stack((q[:-1],q[1:],t[1:],t[:-1]),1)
                    b.faces.append((shell[deep[:-1]|deep[1:]],pave,"#70685d",b.dice))
            r,last = np.random.default_rng([seed,i]),None
            for k in np.searchsorted(samples,np.arange(8,min(210,length),32)):
                if deep[k]:
                    last = None
                    continue
                pt,h = path[k,:2]+left[k]*(half+.56),path[k,2]
                b.box(TRIM,"#755640",*pt,.16,.16,h-1,h+5)
                if s.get("lamps",grid): b.lamp((*pt,h+4.84),(.31,.31,.36),0,5)
                if last is not None:
                    line = [(*((1-t)*last+t*pt),4.88+(1-t)*base+t*h-2.4*t*(1-t),.024) for t in np.linspace(0,1,8)]
                    b.tube(TRIM,IRON,line,3)
                last,base = pt,h
            if surveyed:
                # Where the ground falls too far away for a bank it is a bridge, with a deck you can see from below and a wall to each side.
                over = (over[:-1]|over[1:])&~(deep[:-1]|deep[1:])
                if over.any():
                    for sign in (-1,1):
                        sides = [edge(sign*u,h) for u,h in ((half-.3,.1),(half-.3,.95),(half,.95),(half,-.7),(-half,-.7))]
                        for q,t in zip(sides,sides[1:]):
                            q,t = (q,t) if sign<0 else (t,q)
                            b.faces.append((np.stack((q[:-1],q[1:],t[1:],t[:-1]),1)[over],pave,"#8a8071",b.dice))
            for sign in (-1,1):
                rim = edge(sign*half,.098)
                fill = np.clip(rim[:,2]-floor(rim),-2,2)
                bank = edge(sign*(half+.8+abs(fill)*1.65),0)
                bank[:,2] = np.clip(floor(bank)-.18,rim[:,2]-2.2,rim[:,2]+2)
                bank[path[:,2]-z>2] = rim[path[:,2]-z>2]-[0,0,.48]
                if not surveyed: band(rim[::sign],bank[::sign],"#77703e",GRASS)
                if not ground: banks.append(b.faces[-1][0])
                # Farms stand along the way, fewer the further out. Where the road goes no further it ends at the last one.
                last = len(path)-1 if hilly and sign>0 and not joins.get(name) else -1
                for k in (*np.searchsorted(samples,np.cumsum(r.uniform(16,43,round(size**.5)))),last):
                    if k<0 or k>=len(path) or k!=last and r.random()>np.exp(-samples[k]/66): continue
                    if abs(z[k]-path[k,2])>1.8: continue
                    pt = path[k,:2]+left[k]*sign*(half+r.uniform(8,26)) if k!=last else path[-1,:2]+left[-1,::-1]*[1,-1]*8
                    pad = floor((pt+rect(9,9)))
                    if pad.min()<s.get("water",-np.inf) or np.ptp(pad)>4: continue
                    yard = s.get("edge") or ["timber","barn","adobe"]
                    style = s.get("back",yard[r.integers(len(yard))])
                    if not style: continue
                    high = pad.mean()+.35
                    b.mark(f"{name}/{sign*k}")
                    b.box(pave,"#948777",*pt,9,9,pad.min()-.5,high)
                    shed = design(style,r)
                    shed.update(width=r.uniform(4,7),depth=6,storeys=[r.uniform(2.7,3.8)]*r.integers(1,3),
                                rise=r.uniform(.8,2.5),cap=r.choice(s.get("caps",[SLATE,"#805445","#71655a"])),
                                color=r.choice(s.get("colors",["#d5bba1","#b99576","#d8d1b7","#9c5740"])))
                    b.house(r,shed,pt,np.arctan2(*left[k,::-1])-sign*np.pi/2+r.uniform(-.22,.22),high)
                    if s.get("trees"): b.trees.append((*(pt+[4,3]),high,r.random()*6,1,0))
            for q,h in zip(path[::5],z[::5]):
                if q[2]-h>2: b.box(pave,"#928375",*q[:2],1.5,1.5,h-2,q[2])
            continue
        if growing and name in s["reasons"]:
            radius = half+walk+1.4
            b.loft(pave,"#a99376",*path[0,:2],ring(12,radius),ring(12,radius),path[0,2]-1,path[0,2]+.115)
        if s.get("trams"):
            for k in (-.74,.74): band(edge(k-.047,.109),edge(k+.047,.109),IRON)
        b.tracks.append((name,samples,edge(0,level+.012),left,half,walk))
        count = int(length/15) if grid else s.get("plots",int(length/step))
        for sign in ((-1,) if grid else (-1,1)):
            previous = None
            near,far = sign*half,sign*(half+walk)
            if walk:
                # End the kerb at the mouth of a crossing.
                lip = edge(near,.21)
                distance_,index = nearby.query(lip[:,:2])
                open_ = distance_<half+walk+.33
                if open_.any(): open_[open_] = abs(floor(obstacles[index[open_]])-path[open_,2])<.62
                def walk_edge(x,z):
                    q = edge(x,z)
                    q[open_,2] = path[open_,2]+.096
                    return q
                # They keep clear of what stands before the houses, which is .6 m deep, and leave the kerb to lamps and trees.
                broad = max(.7,walk-1.3)
                abreast = max(1,int(broad/.81))
                along = max(.33,walk-.94-broad*(1-1/abreast)/2)
                b.walks.append((walk_edge(sign*(half+along),.21)[::sign],along,None,name,broad))
                # Beside a narrow pavement people walk in the road as well, against what drives there.
                if sign>0 and walk<3 and half>=3.5 and not canal: b.walks.append((edge(half-.65,level+.012)[::-1],0,len(b.walks)-1,name,.7))
                band(edge(near,-1.3 if canal else -.24),walk_edge(near,.21),"#75634d",pave)
                inner = sign*max(half,half+walk-.18)               # the paving ends at the coping, which is level with it at a crossing
                band(walk_edge(min(near,inner),.21),walk_edge(max(near,inner),.21),"#93816c" if growing else "#cabb9e",pave)
                drop = path[:,2]-floor(edge(far,0))
                wall = walk_edge(far,.21)
                band(wall[::sign],edge(far,-2-np.maximum(0,drop))[::sign],"#887365",pave)
                lip = np.clip((drop-.34)*1.7,0,1)*~open_
                if s.get("bank") or s.get("trees"):
                    for pt in edge(far-.16*sign,.19)[(abs(drop)>.47)&~open_]:
                        b.weeds.append((*pt,pt[1],.18+.29*np.sin(pt[0])**2,0))
                coping = walk_edge(far+.14*sign,.22+.38*lip)
                band(coping[::sign],edge(far+.14*sign,-.11)[::sign],"#745f51",pave)
                band(walk_edge(inner,.22+.38*lip)[::sign],coping[::sign],"#ac9a7f",pave)
                band(walk_edge(inner,.21)[::sign],walk_edge(inner,.22+.38*lip)[::sign],"#746758",pave)
                if not canal:
                    gutter = np.where(open_,.081,.101)
                    band(edge(near-sign*.16,gutter),edge(near,gutter),"#645647",pave)
            elif not canal and not grid: band(edge(near,.098),edge(near,-2),"#897363",pave)
            if sign not in s.get("sides",[-1,1]): continue
            block = name+("+" if sign>0 else "-")
            fields = district(edits.pop(block,{}))
            sites[block] = (path[len(path)//2].tolist(),length)
            lots = fields.get("plots",count)
            if lots*8>750000: raise ValueError("Use fewer plots or wider spacing to fit 750000 triangles")
            # The land was sold in uneven pieces, some of them halved or joined since.
            pieces = np.exp(np.clip(np.random.default_rng([seed,i,sign+1]).normal(size=lots),-1.6,1.6)*.5*fields.get("variation",s.get("variation",.5)))
            bounds = np.r_[0,np.cumsum(pieces)]*(length/max(1e-9,pieces.sum()))
            for j in range(lots):
                address = f"{block}{j}"
                alone = district(edits.pop(address,{}))
                change = {**fields,**alone}
                plot = bounds[j+1]-bounds[j]
                at = run+(bounds[j]+bounds[j+1])/2
                k = np.searchsorted(samples,at)
                f = (at-samples[k-1])/(samples[k]-samples[k-1])
                mid = (1-f)*path[k-1]+f*path[k]
                if grid and (exits.query(mid[:2])[0]<12 or abs(mid[0])+abs(mid[1])>size-11): continue
                if b.limit and b.limit(mid[:2])>1: continue
                away = sign*norm((1-f)*left[k-1]+f*left[k])
                u = away[::-1]*[1,-1]
                for start,delta,edit in strokes:
                    point = mid[:2]+away*(half+walk+step*.4)-start
                    t = np.clip((point*delta).sum(1)/np.maximum(1e-9,(delta*delta).sum(1)),0,1)
                    if np.linalg.norm(point-delta*t[:,None],axis=1).min()<step*.52: change = {**edit,**change}
                if not change.get("plots",1): continue
                r = np.random.default_rng([change.get("seed",seed),i,sign+1,j])
                style = change.get("style",styles[r.integers(len(styles))])
                if style=="" or grid and r.random()<.22: continue
                fringe = [] if grid else s.get("edge",[])
                if fringe and "style" not in change and r.random()<abs(2*(j+.5)/lots-1)**3:
                    style = fringe[r.integers(len(fringe))]
                    if not style: continue
                shore = s.get("shore",["pier","",""])
                if "water" in s and shore and "style" not in change and mid[2]<s["water"]+(.96 if growing else .51):
                    if floor((mid[:2]+away*(half+walk+(8 if growing else 4)))[None])[0]<s["water"]:
                        style = shore[r.integers(len(shore))]
                        if not style: continue
                height = change.get("height",None if grid else s.get("height"))
                fields_ = {k:v for source in (s,change) for k,v in source.items() if k in LIFE or k in ("age","abandoned","broken","grown","years","sign","stack","trades","only")}
                if change.keys()&{"rooms","trades"}: fields_["only"] = change.get("only",True)
                if growing:
                    value = rank.get(address,0)
                    born = 0 if change else 145*value**1.43
                    if not change and born>(years if years>=0 else 150): continue
                    age = max(0,(150 if years<0 else years)-born)
                    cycle = r.uniform(68,208)/max(.01,wealth)
                    built = born+int(age/cycle)*cycle
                    fields_["years"] = change.get("years",years-built if years>=0 else years)
                    if r.random()<.068/(wealth+.35) and age>70: fields_["abandoned"] = .81
                    corner = j in (0,lots-1) and nearby.query(mid[:2])[0]<step
                    dense = wealth*max(.1,1-value)*min(1,(age+24)/84)
                    if "style" not in change:
                        for then,choice in sorted(s.get("periods",{}).items(),key=lambda a:float(a[0])):
                            if built>=float(then): style = choice
                        if corner and s.get("corner"): style = s["corner"]
                    if height and "height" not in change: height *= (.35+dense)*r.uniform(.69,1.16)
                civic = growing and hall and not change and np.linalg.norm(mid[:2]-s["centre"])<step*2 and style!=""
                if civic: style,height = hall,None
                # Whoever names the style of one house gets that house, and whoever gives its years, money or variation its history.
                share = s.get("towers",0)
                tall = not (change or growing or grid or civic) and share and plot>max(12,np.quantile(np.diff(bounds),1-share))
                if tall: style = "skyline"
                vary = change.get("variation",0 if civic or "style" in alone and not alone.keys()&{"years","wealth"} else s.get("variation",.5))
                fate = np.random.default_rng([change.get("seed",seed),i,sign+1,j,1])
                if tall:
                    height = min(plot,26)*fate.uniform(2.6,5)
                    if fields_.get("rooms"): fields_["rooms"] = [fields_["rooms"][0],"office"]
                elif not (change or growing or grid or civic) and s.get("density",0)>.6 and fate.random()<.14*vary and (gaps:=s.get("gaps",list(GAPS))):
                    style,vary,height = gaps[fate.integers(len(gaps))],0,None
                    if not style: continue
                if row(STYLES,style).get("rooms")==[] and "rooms" not in change: fields_["rooms"] = []     # nobody lives in a car park
                given = {k for q in (change,style,change.get("style")) if isinstance(q,dict) for k in q}|({"years"} if growing else set())
                if height and not change: height *= np.exp(np.clip(fate.normal(),-2,2)*.3*vary)
                rule = design({**row(STYLES,style),**fields_,**({"colors":s["colors"]} if s.get("colors") else {})},r,height,past=partial(history,given=given,r=fate,v=vary,years=s.get("years",0),rich=wealth if "wealth" in s else .54))
                rule["lot"] = seed+i+j+sign
                rule["streets"] = [0,*(k for k,end in ((1,sign),(3,-sign)) if j==(lots-1 if end>0 else 0))]     # the end of a row has a corner
                if growing and not civic: rule.setdefault("density",min(1,dense))
                if s.get("trades") and not (grid or civic or change): rule.setdefault("trade",.18+.52*rule.get("density",.9))
                scale = r.uniform(1-.34*vary,1+.34*vary,3)
                if tall: rule["width"],rule["depth"] = plot*.92,np.clip(rule["depth"],14,22)
                w = rule["width"] = min(plot*.92,rule["width"]*scale[0])
                d = rule["depth"] = rule["depth"]*scale[1]
                yard = r.uniform(4,18) if grid else s.get("yard",0)
                if growing:
                    if not civic and not change and not rule.get("lift") and rule["parts"]:
                        if dense>.42: w = plot-.05
                        if not height and not rule.get("court"):
                            levels = list(floors(rule["storeys"]))
                            rule["storeys"] = levels[:max(1,round(len(levels)*(.56+dense)))]+[levels[-1]]*int(dense+.43*corner)
                        if s.get("caps"): rule["cap"] = r.choice(s["caps"])
                        if s.get("roofs"): rule["roof"] = s["roofs"][r.integers(len(s["roofs"]))]
                    yard = s.get("yard",r.uniform(5,12) if value>.45 and rule["parts"] else 0)
                d += yard
                levels = floors(rule["storeys"])
                rule["storeys"] = np.array(levels) if height else np.maximum(np.array(levels)*scale[2],np.minimum(levels,2.65) if vary else 0)
                if not civic and s.get("colors") and not vary: rule["color"] = r.choice(s["colors"])
                rule["color"] = change.get("color",rule["color"])
                rule["rise"] *= 1 if height else scale[0]
                front = mid[:2]+away*(half+walk+.08)
                axes = np.array([u,away])
                # Clip the frontage against nearby streets and earlier plots in its own axes.
                # Parallel rows meet halfway across their back yards.
                if parallel and not grid and (rows:=len(lines)-len(approaches))>1: d = min(d,(length/rows-width)/2-walk-.15)
                lo,hi,cells = -w/2,w/2,[]
                if not parallel:
                    cells = [(x,y) for x in range(int((front[0]-w-d)//16),int((front[0]+w+d)//16)+1)
                                   for y in range(int((front[1]-w-d)//16),int((front[1]+w+d)//16)+1)]
                    road = obstacles[nearby.query_ball_point(front,w+d+width+2*walk)]
                    neighbours = {key:q for cell in cells for key,q in occupied.get(cell,())}
                    for barrier,pad in [(road,half+walk)]+[(q,.1) for q in neighbours.values()]:
                        X,Y = ((barrier-front)@axes.T).T
                        hit = (X>lo-pad)&(X<hi+pad)&(Y>-pad)&(Y<d+pad)
                        if not hit.any(): continue
                        a,c,t = X[hit].min()-pad,X[hit].max()+pad,Y[hit].min()-pad
                        if t>0 and t*(hi-lo)>d*max(hi-c,a-lo): d = t
                        elif hi-c>a-lo: lo = c
                        else: hi = a
                if hi<=lo or d<=0: continue
                if min(hi-lo,d)<min(rule["bay"]*.55,w,d): continue
                yard = max(0,d-rule["depth"]) if yard else 0
                rule["width"],rule["depth"] = hi-lo,d-yard
                w = hi-lo
                center = front+u*((lo+hi)/2)+away*d/2
                corners = rect(w,d)@axes+center
                if surveyed and not grid and not change and rule["parts"]:
                    depth = floor(corners)-mid[2]
                    if depth.max()>6 or depth.min()<-6: continue
                dry = .1+rule.get("eaves",0)                 # no rain falls there, and a porch stands on it
                built_over.append((center,axes,(w/2+dry,d/2+dry)))
                if cells:
                    border = np.concatenate([np.linspace(a,c,2+int(np.linalg.norm(a-c))) for a,c in zip(corners,np.roll(corners,1,0))])
                    for cell in cells: occupied.setdefault(cell,[]).append((address,border))
                z = mid[2]+(.21 if walk else .098)
                ids = np.asarray(tree.query_ball_point(center,.5*np.hypot(w,d)+2+grain),int)
                gap = (abs((plan[ids]-center)@axes.T)-[w/2,d/2]).max(1)
                # A bank behind the house is cut back by a cell, or its slope would begin inside the room.
                inside = ids[(gap<.27)|(gap<.27+grain)&(raw[ids]>z-.13)&np.isinf(grade[ids])]
                grade[inside] = np.minimum(grade[inside],z-.13)
                b.mark(address)
                bottom = min(z-.36,raw[ids[gap<1]].min(initial=z)-.65,grade[inside].min(initial=z)-.45)
                footing = len(b.faces)
                if not rule["parts"] and "water" in s and z<s["water"]+2:
                    for x,y in corners: b.box(TRIM,"#554336",x,y,.22,.22,bottom,z)
                else:
                    # The footing stops just under the floor. The plinth, the pavement or a ledge on piers lies over it.
                    b.boards((pave,"#806e5e"),center[None],(z+bottom)*.5-.003,u[None],-away[None],np.array([w+.08]),d+.12,z-bottom-.006)
                if rule["parts"] and z-bottom>1.55:
                    b.later(partial(dot_at,at=(*center,z),radius=.5*np.hypot(w,d)),
                            partial(stilts,pave=pave,corners=corners,center=center.copy(),along=u,away=away,w=w,d=d,z=z,bottom=bottom,green=s.get("trees")))
                b.kept.append((footing,len(b.faces)))
                d -= yard
                center -= away*yard/2
                sites[address] = ([*center,z],w)
                if civic:
                    hall = None
                    b.mark(s["draw"]+" hall")
                    sites[b.marks[-1][2]] = sites[address]
                b.dice = r.uniform(.35,.92)
                home = b.house(r,rule,center,np.arctan2(*u[::-1]),z)
                if growing and shore and "water" in s and rule["parts"] and z<s["water"]+3:
                    # A waterside plot can have a landing at its back door.
                    rear = center+away*d/2
                    if floor((rear+away*3)[None])[0]<s["water"] and (jetty:=shore[r.integers(len(shore))]):
                        pier = design(jetty,r)
                        b.house(r,pier,rear+away*pier["depth"]/2,np.arctan2(*u[::-1]),s["water"]+.7)
                if yard:
                    back = center+away*(d+yard)/2
                    def board(ink,x,y,l,m,h,t):
                        b.boards((TRIM,ink),(back+x*u+y*away)[None],z+h-t/2,u[None],-away[None],np.array([l]),m,t)
                    if not s.get("parking"):
                        b.boards((GRASS,"#747339"),back[None],z-.018,u[None],-away[None],np.array([w]),yard,.06)
                        for x in np.arange(-w*.4,w*.42,.55):
                            pt = back+u*x-away*(yard/2-.35)
                            b.weeds.append((*pt,z,x,.18+.26*np.sin(3*x)**2,0))
                    board("#66533f",0,yard/2,w,.11,.91,1)
                    for e in (-1,1):
                        opening = min(yard,4) if s.get("parking") and e>0 else 0
                        board("#67533a",e*w/2,opening/2,.09,yard-opening,.92,1)
                    if s.get("parking"):
                        board("#827c76",w/2+1.8,-(yard+d-4)/2,3.6,d+4,-.03,max(.4,z-bottom))
                        board("#948d80",-w/2-.9,-(yard+d)/2,1.8,d,-.03,max(.4,z-bottom))
                        for x in np.arange(-w/2+1,w/2,2.6): board("#e6d6ba",x,0,.1,5,.01,.05)
                        for x in (-.41,.41):
                            board("#355852",x,-yard/2+.56,.76,.72,.93,1)
                            board("#273134",x,-yard/2+.56,.79,.77,1.03,.12)
                    elif (s.get("back") or not growing or age>56) and yard>5:
                        shed = design(s.get("back",dict(like="barn",storeys=[2.6],rise=1.25,
                            parts=["door","column",dict(like="line",side=0,chance=.65)])),r)
                        shed.update(width=w*.68,depth=yard*.53)
                        b.house(r,shed,back+away*.15*yard,np.arctan2(*u[::-1]),z)
                if walk:
                    doorstep = center-away*d/2
                    road_z = np.interp(at+sign*(hi+lo)*.5,samples,path[:,2])+.21
                    rise = z+rule.get("lift",0)-road_z
                    n = max(1,int(np.ceil(abs(rise)/.18)))
                    for step_ in range(n):
                        h = road_z+rise*(1-step_/n)
                        stride = min(walk/n,.34)
                        b.boards((pave,"#b1a089"),(doorstep-away*((step_+.5)*stride))[None],h-.09,u[None],-away[None],np.array([min(w,1.7)]),stride,.21)
                growth = max(rule["grown"],rule["abandoned"])
                for t in np.arange(.1,growth,.14):
                    pt = center-away*(d/2+.14)+u*w*(.45-((t+b.dice)*3.7)%.9)
                    b.weeds.append((*pt,z,b.dice*7,(.37+.86*t)*growth,0))
                post = mid[:2]+away*(half+min(walk*.46,.35))+u*w*.44
                if s.get("trees",grid) and j%2==0:
                    b.trees.append((*post,z,r.random()*6,r.uniform(.74,1.28),0))
                elif s.get("lamps"):
                    high = 4.75 if rule.get("technology",0)>.6 and width>5 else 4.0
                    if rule.get("technology",0) and previous is not None and np.linalg.norm(post-previous[:2])<2*step:
                        line = np.linspace(previous,[*post,z+high],10)
                        line[:,2] -= np.sin(np.linspace(0,np.pi,len(line)))*.47
                        b.tube(TRIM,IRON,[(*pt,.021) for pt in line],4)
                    previous = [*post,z+high]
                    pole = len(b.faces)
                    lantern(b,post,u,away,z,rule.get("technology",0) if width>5 else 0)
                    lamp = np.concatenate([q for q,*_ in b.faces[pole:]]).reshape(-1,3)
                    across,out = ((lamp[:,:2]-post)@axes.T).T
                    home["posts"] = [(0,(post-center)@u,abs(across).max(),z,lamp[:,2].max(),(front-post)@away-out.min())]
    if surveyed and "water" in s and s.get("shore"):
        # Follow the actual waterline, including stretches with no street at the edge.
        sea = s["water"]
        coast = plan[(abs(raw-sea)<.6)&(np.linalg.norm(plan,axis=1)<size*.45)]
        rng = np.random.default_rng(seed)
        for j in range(round(size/12)):
            if not len(coast): break
            point = coast[rng.integers(len(coast))]
            coast = coast[np.linalg.norm(coast-point,axis=1)>14]
            jetty = s["shore"][rng.integers(len(s["shore"]))]
            if not jetty: continue
            bank = ring(12,7)
            away = norm(bank[floor(point+bank).argmin()])
            pier = design(jetty,rng)
            depth = pier["depth"]
            if floor((point+away*depth)[None])[0]>=sea: continue
            b.mark(f"shore{j}")
            b.house(rng,pier,point+away*(depth/2-1),np.arctan2(-away[0],away[1]),sea+.58)
            for d in np.arange(0,depth,3):
                for e in (-1,1):
                    pt = point+d*away+e*away[::-1]*[-1,1]*pier["width"]*.44
                    b.box(TRIM,"#553822",*pt,.24,.24,sea-1,sea+1.05)
    from .grow import GROUNDS
    bank = row(GROUNDS,s.get("bank","grass" if not ground and not grid and "soil" not in s else {}))
    if ground:
        # A cut can affect the next triangle, even across duplicated vertices.
        ids = getattr(mesh,"corners",np.arange(len(land))).reshape(-1,3)
        if not surveyed:
            corner = np.full(len(land),-1)
            corner[top] = vertex
            faces = corner[ids]
            faces = faces[faces.min(1)>=0]
        if not grid:
            taken = np.isfinite(grade)
            a,c = faces.ravel(),np.roll(faces,1,1).ravel()
            run = np.linalg.norm(plan[c]-plan[a],axis=1)
            for _ in range(2):
                np.minimum.at(grade,a,grade[c]+run)
                np.minimum.at(grade,c,grade[a]+run)
            grade[(grade>=raw)&~taken] = np.inf
        if surveyed: b.land = once(carved,ground[0],ground[1],ground[2],size,seed,grade,list(beds.values()),built_over)
        else:
            changed = np.isfinite(grade[vertex])
            land[top[changed],2] = (grade[vertex[changed]]-offset[-1])/matrix[2,2]
            eased(b.land,mesh,ids)
        if bank.get("pieces"):
            tri = np.column_stack((plan,np.where(np.isfinite(grade),grade,raw)))[faces[~np.isfinite(grade[faces]).all(1)]]
    else:
        from scipy.ndimage import gaussian_filter,minimum_filter
        b.mark("land")
        l = len(span)
        # Carry cut and fill out into the bank, keeping the bed below both adjoining sills.
        taken = np.isfinite(grade)
        change = np.where(taken,grade-raw,0).reshape(l,l)
        weight = gaussian_filter(taken.reshape(l,l).astype(float),1.26)
        bed = raw+(gaussian_filter(change,1.26)/np.maximum(.31,weight)).ravel()
        bed = np.minimum(grade,bed).reshape(l,l)
        # The last survey cells can be hundreds of metres wide. Never spread
        # a one-metre cut by a whole cell into the next hill.
        limit = grade.reshape(l,l)
        for _ in range(3): limit = np.minimum(limit,minimum_filter(limit,3)+.88*(span[l//2+1]-span[l//2]))
        bed = np.minimum(bed,limit)
        bed = np.minimum(limit,np.where(weight>.04,gaussian_filter(bed,.9),bed))
        outside = (abs(plan).max(1)>side-6).reshape(l,l)
        bed = np.where(outside,np.where(taken,grade,raw).reshape(l,l),bed)
        if grid: bed = np.where(taken,grade,bed.ravel())
        if approaches:
            # Far out, a bank may span the entire road. Cut the triangle the lens
            # sees, including its diagonal, instead of sampling the hill again.
            tracks = np.vstack(list(approaches.values()))
            def surface_at(xy):
                cell = np.clip(np.searchsorted(span,xy),1,l-1)-1
                x,y = np.clip((xy-span[cell])/(span[cell+1]-span[cell]),0,1).T
                corners = (cell@[1,l])[:,None]+[0,1,l+1,l]
                weights = np.stack((1-np.maximum(x,y),np.maximum(x-y,0),np.minimum(x,y),np.maximum(y-x,0)),1)
                return corners,(bed.ravel()[corners]*weights).sum(1)
            corners,h = surface_at(tracks[:,:2])
            np.minimum.at(bed.ravel(),corners,bed.ravel()[corners]-np.maximum(0,h-tracks[:,2]+.16)[:,None])
            for bank_ in banks:
                edge = bank_[:,2:]
                z = surface_at(edge[:,:,:2].reshape(-1,2))[1].reshape(-1,2)
                edge[:,:,2] = np.clip(z-.17,edge[:,:,2]-3,edge[:,:,2]+1.5)
        land = np.column_stack((plan,bed.ravel())).reshape(l,l,3)
        surface = np.stack((land[:-1,:-1],land[:-1,1:],land[1:,1:],land[1:,:-1]),2)
        # Fields follow the folds of the land. The worn tracks continue between them.
        surface = surface.reshape(-1,4,3)
        r = np.random.default_rng(seed)
        fields = s.get("fields",[s["soil"]] if "soil" in s else ["#625f36","#83793f","#767340","#536336","#686531","#908451"])
        q = surface[:,0,:2]
        patches = cKDTree(r.uniform(-side*3,side*3,(min(len(q),int(36*(side/51)**2)),2)))
        dist,k = patches.query(q+6*np.sin(q[:,::-1]*.029),2)
        colors = np.array([dye(c) for c in fields])
        line = dist[:,1]-dist[:,0]
        b.field_index,b.field = len(b.faces),colors[k[:,0]%len(fields)]
        if len(fields)>1:
            # Dark headlands separate the crops. Bleach the strip just above the water.
            b.field *= (1-.68*np.exp(-line*.6))[:,None]
            if "water" in s:
                foam = np.clip(1-(surface[:,0,2]-s["water"])*1.6,0,1)
                b.field += (dye("#bfab7d")-b.field)*foam[:,None]
        free = (grade>0 if grid else ~taken).reshape(l,l)[:-1,:-1].ravel()
        b.reserve = plan[taken & (grade<=0 if grid else True)],s.get("water")
        if b.limit and not grid and (paved:=s.get("density",0)):
            # Where people live close together the yards are trodden and paved, and nothing green is left between the houses.
            yards = b.limit(q)
            b.field += (dye("#6b6761")*(.8+.4*np.sin(k[:,:1]*2.4)**2)-b.field)*(paved*np.clip(.6-yards/9,0,1))[:,None]
            if paved>.6: b.reserve = np.vstack((b.reserve[0],q[yards<3])),b.reserve[1]
        b.field *= (1-.23*weight[:-1,:-1].ravel())[:,None]
        if grid:
            b.field += (dye("#967c5c")-b.field)*np.clip(1.2-abs(verge.reshape(l,l)[:-1,:-1].ravel())*.4,0,1)[:,None]
        from .matter import recipe
        code = recipe(bank["made"]) if bank.get("made") else 0
        b.faces.append((surface,GRASS+128*min(29,code),fields[0],code if code>=29 else .5))
        if s.get("trees"):
            margin = (line<4)&(dist[:,0]<60)&(surface[:,0,2]>s.get("water",-np.inf))
            fringe = margin & free & (r.random(len(q))<.032) & (weight[:-1,:-1].ravel()<.04)
            for point in surface[fringe,0]: b.trees.append((*point,r.random()*6,r.uniform(.76,1.7),0))

        if approaches:
            tracks = tracks[:,:2]
            b.reserve = np.vstack((b.reserve[0],tracks)),b.reserve[1]
            trail = cKDTree(tracks).query(q,distance_upper_bound=4)[0]
            b.field += (dye("#a7906d")-b.field)*np.clip(3.2-trail*.95,0,1)[:,None]
        if bank.get("pieces"):
            free |= np.ptp(surface[:,:,2],axis=1)>.57
            if approaches: free &= trail>2
            # Between the last scattered plants the ground carries their share of the colour.
            from .grow import coverage
            for piece in bank["pieces"]:
                plant,_,_,share = coverage(piece)
                lo,hi = piece.get("height",(-np.inf,np.inf))
                if "shore" in piece: lo,hi = np.asarray(piece["shore"])+s.get("water",0)
                mask = free & (surface[:,0,2]>=max(lo,s.get("water",-np.inf))) & (surface[:,0,2]<=hi)
                b.field[mask] += share*(dye(plant.get("color",plant.get("bark","#617636")))-b.field[mask])
            tri = surface[free][:,[0,1,2,0,2,3]]
        if "water" in s: b.box(WATER,"#205565",0,0,side*26,side*26,s["water"]-.1,s["water"])
    if bank.get("pieces") and tri.size: b.banks = bank,tri.reshape(-1,3,3),s.get("water"),seed
    return sites,{k:v for k,v in lines.items() if k not in approaches}


def lantern(b,post,u,away,z,technology):
    """A lamp at the kerb. Where much is machines an arm holds a flat lamp over the road. Elsewhere it is a glass between four bars
    under a cap."""
    def pole(path): b.tube(TRIM,IRON,[(*(post+away*y),z+t,r) for y,t,r in path],6)
    turn = np.arctan2(*u[::-1])
    if technology>.6:
        pole([(0,0,.085),(0,.5,.075),(0,4.7,.05),(-.12,5.15,.045),(-.5,5.38,.04),(-1.25,5.45,.035)])
        b.boards((TRIM,IRON),(post-away*1.5)[None],z+5.47,u[None],-away[None],np.array([.24]),.72,.07)
        b.lamp((*(post-away*1.5),z+5.4),(.17,.6,.035),turn,5,post)
        return
    pole([(0,0,.11),(0,.35,.09),(0,.42,.05),(0,3.2,.04),(0,3.38,.1),(0,3.42,.12)])
    b.lamp((*post,z+3.43),(.2,.2,.34),turn,5)
    for x in (-.115,.115):
        for y in (-.115,.115): b.tube(TRIM,IRON,[(*(post+u*x+away*y),z+3.42,.012),(*(post+u*x*1.25+away*y*1.25),z+3.8,.012)],4)
    pole([(0,3.79,.22),(0,3.9,.13),(0,3.95,.05),(0,4.06,.015)])


def stand(name,model,places,ids=None):
    """Copies of a post, a tree or a tuft where the survey put them."""
    a = np.asarray(places)
    data = np.zeros((len(a),4))
    data[:,0] = abs(np.sin(a[:,3])) if name=="posts" else a[:,5]
    group = Swarm(model,a[:,:3],turns([0,0,1],a[:,3]),1 if name=="posts" else a[:,4],ids=ids,data=data,traced=False)
    group.covered = hasattr(model,"rule")
    if group.covered: group.view = {}
    group.records[:,30] = -22 if group.covered else -20
    return name,group


def clearance_mask(group,way):
    from .lens import CLEAR
    at = group.records[:,3:12:4]
    rel = way[:,None]-at
    keep = ~((np.linalg.norm(rel[...,:2],axis=-1)<CLEAR+.3)&(rel[...,2]>-1)&(rel[...,2]<4)).any(0)
    return keep


def fresh(group):
    """A town cut anew remembers nothing of how the last one was looked at."""
    out = copy(group)
    if out.covered: out.view = {}
    return out


def kept(store,key,value,room):
    store[key] = value
    if len(store)>room: store.pop(next(iter(store)))
    return value


class Survey:
    """A town before anyone looks at it: what stands still, the places that wait for the lens and everyone's business.
    It is also what its walkers go by, which lets them stay as they are while the town is cut."""
    def __init__(self,b,weather,seed,about):
        self.weather,self.seed,self.about,self.models = weather,seed,about,b.models
        self.parts = list(split(b.arrays(weather),[cut for cut,_ in b.waits]))
        self.jobs = [job for _,job in b.waits]
        self.reserve,self.banks = getattr(b,"reserve",()),b.banks
        self.glows,self.windows,self.edges,self.shone = np.reshape(b.glows,(-1,4,4)),b.windows,b.edges,{}
        self.houses,self.lots = b.houses,b.lots
        self.towns,self.cuts,self.empty,self.moved = {},{},None,{}

    def bare(self):
        """The streets without their houses, for whoever only asks where the camera is."""
        if self.empty is None:
            self.empty = join(self.parts,self.reserve)
            self.empty.__dict__.update(self.about,pavement=self.walked,street=[],share=None,glows=(),posts=0,wild=[],cost=0)
        return copy(self.empty)

    def __getstate__(self):
        """How it was looked at so far stays in this process."""
        return {**self.__dict__,"towns":{},"cuts":{},"shone":{},"empty":None,"moved":{}}

    def cut(self,lens,hour,share,passage):
        """The town as this lens sees it. Only what it asks something new of is drawn, so going back costs nothing.
        `passage` is where the lens is in the film, second by second."""
        asked = lens,hour,share,passage.tobytes()
        if asked in self.cuts: return self.cuts[asked]
        if asked[-1] not in self.moved:
            route = journey(passage)
            way = route[:,:3]
            # The survey fixes the trees. Cache only their masks, never a lens's mutable copies.
            masks = {}
            if len(way):
                for name,group in self.street:
                    if name in ("trees","grove"):
                        keep = clearance_mask(group,way)
                        if not keep.all(): masks[name] = keep
            kept(self.moved,asked[-1],(way,masks,self.cleared(route)),4)
        way,masks,cleared = self.moved[asked[-1]]
        jobs,edges,windows,built_,known,placed = cleared
        keys = built_,tuple(look(lens,hour,way) for look,*_ in jobs)
        town = self.towns.get(keys) or kept(self.towns,keys,self.drawn(keys[1],jobs),4)
        mesh = copy(town)
        mesh.geometry = town
        mesh.share = share                       # of those who may drive, as somebody said it
        mesh.passage,mesh.known,mesh.placed = passage,known,placed
        if (hour,built_) not in self.shone:
            # Lamps and lines of light go on at dusk. What shines out of a window comes after them.
            lines,lit = (np.reshape([row for rows in every(partial(beside,hour=hour),what) for row in rows],(-1,4,4)) for what in (edges,windows))
            kept(self.shone,(hour,built_),(np.concatenate((self.glows,lines,lit)),len(self.glows)+len(lines)),8)
        rows,mesh.posts = self.shone[hour,built_]
        mesh.glows = np.concatenate((rows,mesh.spill))
        if self.banks or self.wild:
            if self.banks:
                banks = self.scatter(lens)
                mesh.street = banks+mesh.street
                mesh.cost += sum(triangle_count(group.mesh) for _,group in banks)
            if self.wild:
                routes_,half = self.wild
                mesh.wild = cracks(routes_,lens,self.seed,half)
                if mesh.roots:
                    q = np.asarray(mesh.roots)
                    mesh.wild.append(("ivy",tree(dict(kind="vine",height=3,branching=54)),q[:,:3],turns([0,0,1],q[:,3]*6.28),q[:,4],q[:,3]*24))
        # A tree with its trunk in the way was never planted.
        if masks: mesh.street = [(name,group.subset(masks[name]) if name in masks else group) for name,group in mesh.street]
        return kept(self.cuts,asked,mesh,8)

    def cleared(self,way):
        """The houses of the town with those in the way of this film built lower or left out. The rest keep every dice they threw."""
        jobs,edges,windows,moved = list(self.jobs),list(self.edges),list(self.windows),[]
        known,placed = dict(self.about["known"]),dict(self.about["placed"])
        address = {id(q):k for k,q in placed.items()}
        if len(way) and self.houses:
            from scipy.spatial import cKDTree
            at,size = np.array([q["xy"] for q in self.houses],float),np.array([max(q["s"]["width"],q["s"]["depth"]) for q in self.houses])
            near = cKDTree(way[:,:2]).query(at)[0]<.75*size+3
            for i in np.flatnonzero(near):
                q = out_of_the_way(self.houses[i],way)
                if q is None: continue
                j = self.lots[i]
                moved.append((int(i),len(q["s"]["storeys"]) if q else 0))
                if (k:=address.get(id(self.houses[i]))) is not None:
                    placed[k] = q or dict(self.houses[i],gone=True)
                    known[k] = dict(known[k],storeys=q["s"]["storeys"] if q else [])
                if q:
                    jobs[j] = partial(glance,q=shape(q["s"],q["xy"],q["turn"],q["z"])),partial(house,**q),*jobs[j][2:]
                    edges[i],windows[i] = partial(skyline.outlined,**q),partial(throws,**q)
                else:
                    jobs[j] = nothing,nothing,*jobs[j][2:]
                    edges[i] = windows[i] = None
        return jobs,[q for q in edges if q],[q for q in windows if q],tuple(moved),known,placed

    def drawn(self,keys,jobs):
        parts = [copy(part) for part in every(built,[(draw,key,dice,lot,self.models,self.weather) for key,(_,draw,dice,lot) in zip(keys,jobs)])]
        for i,part in enumerate(parts): part.job = i
        mesh = join([q for pair in zip(self.parts,parts) for q in pair]+self.parts[-1:],self.reserve)
        mesh.__dict__.update(self.about,pavement=self.walked)
        mesh.street = [(name,fresh(group)) for name,group in self.street]
        if mesh.weeds and self.vine: mesh.street.append(stand("weeds",self.vine,mesh.weeds,mesh.tufts))
        # Studio counts a swarm once against its geometry budget. The receipt counts every copy.
        mesh.cost = triangle_count(mesh)+sum(triangle_count(group.mesh) for _,group in mesh.street)
        mesh.cost += sum(triangle_count(model) for pieces,*_ in mesh.tracks for model,*_ in pieces)
        mesh.cost += 5000*len(mesh.lanes)                           # a car some way off
        return mesh

    def scatter(self,lens):
        """Plants along the banks, finest near the eye."""
        from .grow import fading, plant, ranks, scatter
        bank,points,water,seed = self.banks
        eye,pixel = lens[:2] if lens else ((0,0,0),.001)
        # A bank thins to nothing with distance. Sow only the faces that any of its plants can still reach.
        detail = bank.get("detail",.74)*.001/pixel
        pieces,far = [],0
        for j,piece in enumerate(bank["pieces"]):
            opts = dict(density=1,seed=seed+j,slope=(0,89),height=(-np.inf if water is None else water,np.inf)) | piece
            model = plant(opts.pop("plant","grass"))
            far = max(far,2*detail*fading(model.rule[2],opts.get("size",(.8,1.25)),opts["density"]))
            if model.rule[2].get("fill"): opts["stand"] = model.rule[2]
            if "shore" in opts: opts["height"] = np.asarray(opts.pop("shore"))+(water or 0)
            pieces.append((model,opts))
        points = points[np.linalg.norm(points.mean(1)-eye,axis=1)<far].reshape(-1,3)
        ground = SimpleNamespace(position=np.zeros(3),transform=np.eye(3),mesh=SimpleNamespace(positions=points))
        out = []
        for j,(model,opts) in enumerate(pieces):
            try: p,turn,tint,ids = scatter(ground,[],0,eye=eye,detail=detail,**opts)
            except TypeError as exc: raise ValueError(f"{exc}. Use bank for plants or ground for a whole layer") from None
            if len(p):
                group = Swarm(model,p,turn,color=tint,traced=False)
                group.covered,group.view = True,{}
                group.broad = ranks(model.rule[2],opts,np.linalg.norm(p-eye,axis=1)/detail,ids)
                out.append((f"bank{j}",group))
        return out


@lasting
def survey(size,height,seed,traffic,wet,snow,square,changes,settlement,ground,models):
    """Everything about a town that no lens can change."""
    s,edits = json.loads(settlement),json.loads(changes)
    if traffic<0: raise ValueError("Give traffic a nonnegative density")
    r = np.random.default_rng(seed)
    b = Blocks(models={k:q for k,*q in models})
    origin = np.zeros(3)
    if ground and not callable(ground) and hasattr(ground[0],"at"):
        origin = landing(*ground)
        ground = ground[0],tuple(ground[1]-origin),*ground[2:]
    blocks = []
    lines = None if "reasons" in s else paths(size,s,seed) if s and not s.get("grid") else None
    if lines is not None and not lines: raise ValueError("Give a street with two points, or rows=1")
    if lines or "reasons" in s:
        if wet: s.setdefault("wet",True)
        sites,lines = plots(b,s,lines,edits,ground,seed,size)
        pitch,roads,centers = s.get("spacing",11),[],{}
    else:
        if size<76: raise ValueError("Give a block at least 76 m for its roads and pavement or use town='village' for a lane")
        square |= size<136
        n = min(range(1 if square else 2,int((size-16)/60)+1,2),key=lambda k:abs((size-16)/k-72))
        pitch = (size-16)/n
        roads = (np.arange(n+1)-n*.5)*pitch
        b.dice = pitch/128
        b.roads = roads
        numbers = [k for k in range(-(n//2),n//2+1) if k or square]
        centers = b.centers = dict(zip(numbers,roads[:-1]+pitch/2))
        fringe,_ = plots(b,s,{},edits,ground,seed,size)
        b.sites.update(fringe)
        b.edge = len(b.trees)
        if colors:=s.get("garland"):
            from .scene import glow
            for x in roads:
                for y in roads[:-1]:
                    if b.limit and b.limit([x,y+pitch/2])>0: continue
                    b.later(partial(dot_at,at=(x,y+pitch/2,5.9),radius=np.hypot(8.69,pitch/6)),partial(garland,x=x,y=y,pitch=pitch,colors=colors))
                    b.glows.extend(glow((x-8,y+pitch*e/3,5.9),c,1.4,.1,to=(x+8,y+pitch*e/3,5.9)) for e,c in zip((1,2),colors*2))
        sites = b.sites
        for i,x in centers.items():
            for j,y in centers.items():
                radius = np.hypot(x,y)/size
                h = max(12,min(height,height*r.uniform(.24,1.12)*np.exp(-6.1*radius**2)))
                address = f"{i},{j}"
                change = {k:v for k,v in s.items() if (k in LIFE or k in ("style","plots","paving","years","age","grown","abandoned","broken","sign","stack","trades","only")) and v!=TOWNS["city"].get(k)}
                change.update(district(edits.pop(address,{})))
                lots = {k:district(edits.pop(k)) for k in list(edits) if k.startswith(address+"/")}
                local = np.random.default_rng(change.pop("seed",r.integers(2**32)))
                if b.limit and b.limit([x,y])>0: continue
                blocks.append((x,y,0))
                if b.street_z and not change and not lots and radius>.27 and radius>local.uniform(.27,.49):
                    edge = s.get("edge") or ["timber","brick","barn"]
                    change.update(style=edge[local.integers(len(edge))] or "timber",height=local.uniform(5,11),paving="#817765")
                block(b,local,x,y,pitch,h,i==j==0 and n>1,address,lots,**{"variation":s.get("variation",.5),**change},means=(s.get("years",0),s.get("wealth",.54)))
                edits.update(lots)
    if edits: raise ValueError(f"Unknown address {next(iter(edits))}. Try {next(iter(sites),'1,1')} or read plan()")
    weather = int(bool(wet or snow))+2*int(bool(snow))+4*int(square)
    for x,y,_,a in b.posts if s.get("lamps",True) else ():
        for u in (-pitch/6,pitch/6):
            q = [x,y]+np.array([u,pitch/2-6.69])@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
            b.lamp((*q,6.375+(b.street_z(q)[0] if b.street_z else 0)),(.41,.81,.165),a,8)
    street = []
    if b.lights:
        from .scene import _bulb
        lamps = np.array(b.lights)
        w,d,h,a,power = lamps[:,3:].T
        flux = power/(.14*(w*d+d*h+h*w))
        bulbs = Swarm(_bulb("box"),lamps[:,:3],turns([0,0,1],a),lamps[:,3:6],LIGHT,flux)
        bulbs.dimmer,bulbs.covered = dusk,False
        street.append(("lanterns",bulbs))
    for name,places in (("trees",b.trees),("grove",b.grove),("posts",b.posts)):
        if not places or not s.get("lamps" if name=="posts" else "trees",True): continue
        model = posts(pitch,weather) if name=="posts" else tree(s.get("trees",True))
        a = np.asarray(places)
        if b.street_z and name in ("posts","trees"):
            q = a[:,:2]
            if name=="posts": q = q+np.column_stack((-np.sin(a[:,3]),np.cos(a[:,3])))*(pitch/2-8.69)
            keep = np.arange(len(a))>=b.edge if name=="trees" else slice(None)
            a[keep,2] += b.street_z(q[keep])
        street.append(stand(name,model,a))
    cars = lanes(r,roads,pitch,traffic) if traffic and not lines else ()
    if b.limit and not lines:
        # Traffic loops need an unbroken street. Keep short streets for walkers.
        cars = [(car,*(a[keep] for a in group)) for car,*group in cars if (keep:=abs(group[2])<pitch/2+8).any()]
    changes = json.loads(changes)
    b.lines = lines
    b.draws = np.array([row for rows in every(draws,b.houses) for row in rows]).reshape(-1,9)
    names = {k:v["name"] for k,v in changes.items() if isinstance(v,dict) and "name" in v}
    for key in sites:
        parent = key.rstrip("0123456789") if lines else key.split("/")[0]
        if parent in names: names.setdefault(key,names[parent]+key[len(parent):])
    town = Survey(b,weather,seed,dict(land=settle(b.land) if ground and not callable(ground) else None,origin=origin,street_z=b.street_z,
        roads=roads,pitch=pitch,centers=centers,sites=sites,lines=lines,lanes=cars,walks=b.walks,walkers=s.get("walkers",{}),
        tracks=list(routes(b,s,traffic,seed)) if lines and s.get("years",0)>=0 else [],
        addresses=list(changes),names=names,known=b.known,placed=b.placed,size=size,
        mirrors=np.reshape(b.mirrors if lines or wet or snow else [],(-1,7)).astype(float)))
    town.street,town.vine = street,tree(dict(kind="vine",height=2.7,leaf_size=.082,branching=39))
    town.wild = s.get("years",0)<0 and ([q for _,_,q,*_ in b.tracks] if lines else
        [np.array([[x,y,0] if axis else [y,x,0] for y in (-size/2,size/2)]) for x in roads for axis in (0,1)],
        s.get("width",6)/2 if lines else 8)
    town.walks,town.walkers,town.lines,town.draws,town.feet = b.walks,s.get("walkers",{}),lines,b.draws,np.reshape(b.feet,(-1,2))
    town.blocks = np.asarray(blocks,"f4").reshape(-1,3),round(pitch,5)
    town.walked = copy(town)                 # what its walkers go by. It knows none of the towns cut from it, or none would ever go
    return town


class Town:
    def __init__(self,host):
        self.mesh,self.pitch = host.mesh,host.mesh.pitch
        self.origin,self.turn,self.seat = host.position,host.transform,getattr(host,"seat",None)
        self.free = self.pitch-25

    def point(self,x,y,z):
        return tuple(self.turn @ [x,y,z]+self.origin)

    def block(self,address):
        if address in self.mesh.sites:
            p,w = self.mesh.sites[address]
            return self.point(*p),w
        try:
            x,y = (self.mesh.centers[int(k)] for k in address.split(","))
        except (ValueError,KeyError):
            raise ValueError(f"Use x,y from {list(self.mesh.centers)}") from None
        return self.point(x,y,.16+(self.mesh.street_z([x,y])[0] if self.mesh.street_z else 0)),self.free

    def house(self,address):
        """What stands at an address such as "arcade+3" or "1,1/0", in fields that blocks takes: years and wealth beside the
        style, the rest inside it. `at` says where it is in the world, for whatever is to be fixed to it: its outline on the
        ground, the heights of its floor and roof, its depth, and for each side the middle of the wall at the foot, the way out and how wide it is."""
        what = self.about(address)
        q = self.mesh.placed[address]
        p,_,axes,levels,_ = footprint(q["s"],q["turn"])
        foot = q["z"]+q["s"].get("lift",0)
        high = 0 if q.get("gone") else sum(levels)+q["s"]["rise"]*max(x[0] for x in roofed(q["s"]))
        line = [np.array(self.point(*(x+q["xy"]),foot)) for x in p]
        def wall(side):
            i = skyline.towards(side,p,axes)
            a,c = line[i],line[(i+1)%len(line)]
            u = norm((c-a)[:2])
            return dict(middle=np.round((a+c)/2,2).tolist(),out=np.round([u[1],-u[0]],3).tolist(),width=round(float(np.linalg.norm(c-a)),2))
        return dict(what,at=dict(outline=np.round([x[:2] for x in line],2).tolist(),floor=round(float(line[0][2]),2),
                                 roof=round(float(line[0][2]+high),2),depth=round(float(q["s"]["depth"]),2),
                                 sides={k:wall(k) for k in skyline.WAYS}))

    def about(self,address):
        s = self.mesh.known.get(address)
        if s is None: raise ValueError(f"No house at {address}. Try {next(iter(self.mesh.known),'a town with houses')} or read plan()")
        levels = floors(s["storeys"]) if len(np.atleast_1d(s["storeys"])) else []       # nothing stands where the lens goes through
        kind = s.get("balcony") or ""
        return dict(years=round(float(s.get("years",s["age"]*50)),1),wealth=round(float(s.get("wealth",.54)),2),
                    style=dict(wall=s["wall"],color=s["color"],storeys=[round(float(x),2) for x in levels],width=round(float(s["width"]),2),roof=s["roof"],
                               balcony=kind if isinstance(kind,str) else kind.get("like","")))

    def corner(self,address,side="sw"):
        middle,_ = self.block(address)
        if side not in ("sw","se","nw","ne"):
            raise ValueError("Choose sw, se, nw or ne")
        delta = self.pitch/2-10.25
        x,y,z = self.turn.T@(middle-self.origin)
        x += delta if side[1]=="e" else -delta
        y += delta if side[0]=="n" else -delta
        return self.point(x,y,.16+self.mesh.street_z([x,y])[0] if self.mesh.street_z else z)

    def lane(self,way,along=0,street=None,outer=False):
        if street is None:
            street = self.pitch/2 if 0 in self.mesh.centers else 0
        if way not in ("north","east","south","west"):
            raise ValueError("Choose north, east, south or west")
        across = street+(5.7 if outer else 1.9)*(1 if way in ("north","west") else -1)
        x,y = (across,along) if way in ("north","south") else (along,across)
        return self.point(x,y,.015+(self.mesh.street_z([x,y])[0] if self.mesh.street_z else 0))

    def plan(self):
        m = self.mesh
        if m.lines:
            streets = {}
            for k,line in m.lines.items():
                p = np.asarray(line)
                q = p@self.turn[:,:p.shape[1]].T+self.origin
                streets[k] = (q[:,:2] if p.shape[1]==2 and not q[:,2].any() else q).tolist()
            return dict(streets=streets,blocks={k:dict(middle=list(self.point(*p)),size=w,**({"house":self.about(k)} if k in m.known else {})) for k,(p,w) in m.sites.items()})
        # Rotated streets have no single world x or y. Read offsets on the two city axes.
        aligned = np.array_equal(self.turn,np.eye(3))
        streets = {k:np.round(m.roads+(self.origin[i] if aligned else 0),5).tolist() for i,k in enumerate("xy")}
        blocks = {key:dict(middle=np.round(self.block(key)[0],5).tolist(),size=round(self.block(key)[1],5)) for key in m.addresses}
        return dict(pitch=round(self.pitch,5),streets=streets,
                    lanes=dict(north=[1.9,5.7],south=[-1.9,-5.7],east=[-1.9,-5.7],west=[1.9,5.7]),
                    pavement=[-10.25,10.25],blocks=blocks,origin=self.origin.tolist(),
                    **({} if aligned else dict(axes=self.turn[:,:2].T.round(6).tolist())))


def cracks(paths,lens,seed,half):
    """Root along seams in the paving. Scatter from the same points even when only trees will show."""
    r = np.random.default_rng(seed+52)
    rows = []
    for path in paths:
        d = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
        m = np.arange(0,d[-1],.38)
        p = np.array([np.interp(m,d,x) for x in path.T]).T
        if len(p)<2: continue
        side = norm(np.gradient(p[:,[1,0]],axis=0))*[1,-1]
        for e in (-1,0,1):
            q = p.copy()
            knots = np.arange(0,m[-1]+4,4)
            drift = np.interp(m,knots,r.uniform(-.37,.37,len(knots)))
            q[:,:2] += side*(e*(half-.38)+half*drift+r.normal(0,.18,len(p)))[:,None]
            rows.append(q)
    if not rows: return []
    q = np.concatenate(rows)
    v = r.random((len(q),4))
    from .lens import depth
    pixel = depth(q-lens[0],lens[2] if len(lens)>2 else ())*lens[1] if lens else np.zeros(len(q))
    groups = []
    size = v[:,0]*1.15+.36
    for name,kind,height,keep,delay in (
        ("tufts","grass",.78,(pixel<.78*size)&(v[:,2]<.85),3),
        ("scrub","bush",1.4,(pixel<1.4*size)&(v[:,2]<.055),28),
        ("saplings","birch",10,v[:,2]<.018,126)):
        if not keep.any(): continue
        a = v[keep]
        mesh = tree(dict(kind=kind,height=height,seed=31))
        groups.append((name,mesh,q[keep],turns([0,0,1],a[:,1]*6.28),a[:,0]*1.15+.36,a[:,3]*delay))
    return groups


@lru_cache
def wing(side):
    from ashen_core import triangles
    return settle(triangles([[side*x,y,z] for x,y,z in [(0,-.23,0),(0,.11,0),(.31,.09,.07),(.26,-.08,.06),(.68,-.21,-.01)]],
                            [[0,1,3],[3,1,2],[2,4,3]]))


def wild(scene,host,t,name,years,daylight):
    # A flock wheels above the intersection. The two wings beat out of phase with the neighbours.
    a = np.arange(9)
    phase = t*.44+a*.12
    p = np.stack((16*np.cos(phase+1),16*np.sin(phase+1),13+2*np.sin(a*47)+a*.42),1)
    for side in (-1,1):
        turn = turns([0,0,1],phase+1)@turns([0,1,0],side*.58*np.sin(a*17+t*14))
        birds = Swarm(wing(side),p@host.transform.T+host.position,host.transform@turn,color="#201f1b",shadow=False,traced=False)
        birds.owner,birds.known_as = name,f"{name}.birds{side}"
        scene.objects.append(birds)
    for label,model,q,turn,size,born in host.mesh.wild:
        growth = np.clip((years-born)/(11+born),.001,1.36)
        part = Swarm(model,q@host.transform.T+host.position,host.transform@turn,size*growth,traced=daylight)
        part.covered,part.view = True,{}
        part.owner,part.known_as = name,f"{name}.{label}"
        scene.objects.append(part)


@lru_cache(maxsize=64)
def staff(places):
    """Who stands in a shop. They are chosen by where they stand, so they stay when more shops come into sight."""
    from .crowd import Crowd
    return Crowd(dict(places=places,do=["idle","talk"],seed=int(abs(places[0][0]*811+places[0][1]*577))%2**31))


def plan_of(boxes):
    """A town seen from straight above, as a grid that says where something is built, its corner and its step in metres."""
    at,axes,half = (np.array(q) for q in zip(*boxes))
    wide = np.abs(axes*half[:,:,None]).sum(1)
    lo,hi = (at-wide).min(0),(at+wide).max(0)
    step = max(.2,(hi-lo).max()/2400)
    over = np.zeros(np.ceil((hi-lo)/step).astype(int)+1,bool)
    for p,a,h,r in zip(at,axes,half,wide):
        i,j = np.floor((p-r-lo)/step).astype(int),np.ceil((p+r-lo)/step).astype(int)+1
        q = np.stack(np.meshgrid(*(np.arange(*k) for k in zip(i,j)),indexing="ij"),2)*step+lo-p
        over[i[0]:j[0],i[1]:j[1]] |= (np.abs(q@a.T)<=h).all(2)
    return over,lo,step


def dusk(scene):
    sun = scene.sun
    return (1-np.clip((sun.direction[2]-.02)/.18,0,1)*np.clip((sun.power-.18)/.94,0,1))*getattr(scene,"world",{}).get("lights",1)


def shore(scene,at):
    """Where a town by the water stands and where that water begins, in the metres of the shot."""
    told = " Its middle is at ("+", ".join(f"{v:.0f}" for v in at)+")."
    land = next((o for o in scene.objects if hasattr(o.mesh,"at") and hasattr(o.mesh,"positions")),None)
    if land is None: return told
    a,r = np.meshgrid(np.arange(48)*np.pi/24,np.arange(4,400,4.),indexing="ij")
    p = np.stack((at[0]+r*np.sin(a),at[1]-r*np.cos(a)),-1).reshape(-1,2)
    own = (np.column_stack((p,np.full(len(p),at[2])))-land.position)@np.linalg.inv(land.transform).T
    here = land.mesh.at(*own[:,:2].T)
    deep = here["top"]-here["height"]>.5
    if not deep.any(): return told
    k = np.argmin(np.where(deep,r.ravel(),np.inf))
    level = (land.transform@[*own[k,:2],here["top"][k]]+land.position)[2]
    return told+f" The nearest water begins at ({p[k,0]:.0f}, {p[k,1]:.0f}) and lies at {level:.1f} m. For any other place ask the land: s.land(...).mesh.at(x, y)."


def drive(scene,host,t,name,seed,eye,fov,pixels=1080,target=None):
    mesh = host.mesh
    host.position = host.position+host.transform@mesh.origin
    host.passage = getattr(mesh,"passage",None)
    town = Town(host)
    host.block,host.corner,host.lane,host.pitch,host.plan,host.house = town.block,town.corner,town.lane,town.pitch,town.plan,town.house
    scene.towns = {**getattr(scene,"towns",{}),name:town}
    way = host.transform@mesh.origin
    if np.hypot(*way[:2])>1:
        way = " and ".join(f"{abs(v):.0f} m toward {'-+'[int(v>0)]}{axis}" for v,axis in zip(way,"XY") if abs(v)>=.5)
        scene.moved = {**getattr(scene,"moved",{}),name:f"The place given for this town lies in the sea. It stands on the nearest level shore, {way} from there.{shore(scene,host.position)}"}
    daylight = bool(getattr(scene,"daylight",0))
    if not daylight and scene.fog==.009: scene.fog = .00068
    lost = max(0,-getattr(scene,"world",{}).get("years",0))
    if len(rows:=mesh.mirrors):
        flat = host.transform[:2,:2].T
        rows = np.column_stack((rows[:,:3]@host.transform.T+host.position,rows[:,3:5]@flat,rows[:,5:]@flat))
        scene.mirrors = np.vstack((*getattr(scene,"mirrors",()),rows))
    moved = np.any(host.position) or not np.array_equal(host.transform,np.eye(3))
    for label,group in mesh.street:
        part = copy(group)
        if daylight: part.traced = True
        dimmer = getattr(group,"dimmer",None)
        if moved or host.material.tag or not host.casts_shadow or dimmer:
            part.records = group.records.copy()
            if dimmer: part.records[:,19] *= dimmer(scene)
            part.records[:,23] = host.material.tag
            part.records[:,27] = 0 if host.casts_shadow else -1
        if moved:
            rows = part.records[:,:24].reshape(-1,2,3,4)
            rows[:,:,:,:3] = host.transform @ rows[:,:,:,:3]
            at = rows[:,0,:,3]
            at[:] = at @ host.transform.T+host.position
            part.low,part.high = (at-part.reach[:,None]).min(0),(at+part.reach[:,None]).max(0)
        part.owner,part.known_as,part.casts_shadow = name,f"{name}.{label}",host.casts_shadow
        scene.objects.append(part)
    if lost and hasattr(mesh,"wild"): wild(scene,host,t,name,lost,daylight)
    hang(scene,host,t,name)
    town.traffic,foot = [],host
    if hasattr(mesh,"pavement"):
        foot = copy(host)
        foot.mesh = mesh.pavement
    from .crowd import at_once
    # Everybody in the town is asked for at once: those on foot, those in the shops and those who ride.
    folk = [(one,"") for one in pavement(scene,foot,t,name,seed,eye,fov,pixels)]
    if not getattr(scene,"still",False) and getattr(scene,"world",{}).get("people",1):
        for (shop,places),there in shop_staff(host,mesh.folk):
            if not there.any(): continue
            folk.append((staff(places).drawing(t,name,eye,host.transform[None],np.asarray(host.position)[None],None,host.casts_shadow,host.material.tag,True,fov,pixels,there),f".{shop}"))
    aboard = [] if getattr(scene,"still",False) else ride(scene,host,t,name,town,daylight,eye,fov,pixels,target)
    shown = at_once([one for one,_ in folk+aboard])
    for (_,what),parts in zip(folk+aboard,shown):
        for part in parts: part.known_as += what
        scene.objects.extend(parts)
