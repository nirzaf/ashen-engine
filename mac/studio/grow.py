"""Grow one generation at a time, from the roots to the last bud."""
import json
import os
from copy import copy
from functools import lru_cache, partial

import numpy as np

from .crew import every, once
from .once import lasting, whole
from .later import Later
from .nature import footprint, water_level
from .sculpt import Figure, norm, pigment, triangle_count, xyz
from .world import settle, sampler


def tree(height, trunk, spread, branching, color, leaf_size, low, shoot, *, length=(1,.8,.52,.08),
         angle=58, droop=.05, whorl=4, divergence=137.51, sprays=8, forks=14, litter=128, stem=None, limb=None, bough=None, twig=None, **fields):
    return dict(height=height,trunk=trunk,spread=spread,branching=branching,color=color,leaf_size=leaf_size,
                droop=droop,litter=litter,whorl=whorl,divergence=divergence,levels=[
        dict(length=1,taper=[1.16,.83,.66,.5,.32,.17,.01],wander=.019,steps=32,sides=20,flare=1) | (stem or {}),
        dict(reach=True,at=[low,.99],angle=angle,length=list(length),radius=trunk*.61,
             taper=[1.48,.82,.69,.53,.38,.26,.19,.1,.02],bend=.24,wander=.059,loss=.24,steps=12,sides=7) | (limb or {}),
        # A broad crown has boughs between its limbs and its twigs.
        *([dict(at=[.28,.97],angle=52,length=[.36,.3,.2],radius=trunk*.23,taper=[1,.7,.45,.12],vary=.3,bend=.08,
                wander=.07,light=.1,steps=5,sides=4) | bough] if bough else []),
        dict(count=forks,shorten=True,at=[.17,1],angle=63,length=shoot,radius=shoot*.018,turn=148,wander=.085,
             light=.32,steps=4,sides=3,organ="leaf",sprays=sprays) | (twig or {})
    ],**fields)


def solid(height,spread,color,cut=10,**body):
    return dict(height=height,spread=spread,color=color,branching=cut,body=dict(cut=cut,**body))


SPIRE = dict(stem=dict(wander=.005,sides=8),limb=dict(steps=4,sides=4,bend=.04,wander=.034),
             twig=dict(light=.06,blade=.28,angle=51,steps=2,radius=.0012,through=.64,width=.067,veins=0),whorl=8,leaf="needle",evergreen=1)
KINDS = {
    "spruce":tree(21,.014,.19,96,"#314d40",.013,.083,.085,angle=99,**SPIRE),
    "bamboo":tree(7,.009,.16,19,"#789534",.024,.51,.09,angle=37,bark="#97a345",evergreen=1,
        stem=dict(wander=.002,taper=[1,.92,.79,.62,.16]),leaf="blade",forks=4,sprays=5,twig=dict(width=.16)),
    "cactus":dict(height=4,trunk=.079,color="#72934e",bark="#72934e",grain=.35,levels=[
        dict(steps=18,sides=19,wander=.003,taper=[1,1.1,1.2,1.18,1,0]),
        dict(count=5,at=[.22,.61],length=.28,angle=85,light=1.4,radius=.059,sides=14,steps=14,taper=[.93,1,1,1,1,1,.97,0])]),
    "avenue":tree(7,.022,.39,25,"#577538",.024,.41,.17,length=[.59,.92,.96,.68,.08],angle=[78,67,49,34],
                bark="#675348",spacing=.32,grain=.85,forks=17,sprays=12,limb=dict(loss=.045,light=.12,crown=True),twig=dict(light=.24)),
    "oak":tree(10,.031,.62,12,"#506631",.0205,.37,.17,length=[.88,1,.93,.62,.27],angle=[83,74,62,45,22],sprays=13,forks=9,
               bark="#49372b",grain=.84,spacing=.27,leaf="lobed",stem=dict(length=.68,wander=.03,taper=[1.16,.83,.74,.66,.55,.4,.2]),
               limb=dict(at=[.49,.99],light=.2,loss=0,wander=.09),bough=dict(count=13),twig=dict(light=.12,steps=2)),
    "beech":tree(15,.022,.42,18,"#577036",.0165,.23,.16,length=[.7,.98,1,.72,.3],angle=[74,62,48,24],sprays=15,forks=8,bark="#857e72",made="beech",leaf="round",
                 spacing=.22,grain=.88,stem=dict(length=.8,wander=.012,taper=[1.16,.83,.72,.6,.46,.3,.12]),
                 limb=dict(at=[.29,.99],light=.24,loss=0),bough=dict(count=11),twig=dict(light=.16,turn=174,steps=2)),
    "birch":tree(12,.014,.22,24,"#708839",.015,.26,.11,angle=39,droop=.18,sprays=12,
                 bark="#dddbca",made="birch",grain=.95,spacing=.2,stem=dict(wander=.006),limb=dict(wander=.014,bend=.14),twig=dict(wander=.039)),
    "fir":tree(13,.015,.234,85,"#365637",.015,.032,.11,length=[1,.74,.46,.23,.035],angle=91,
               sprays=7,forks=11,spacing=.24,young=.15,bare=.05,**SPIRE),
    "pine":tree(16,.016,.22,47,"#536f39",.015,.48,.088,angle=78,sprays=4,forks=8,spacing=.42,**SPIRE),
    "willow":tree(10,.043,.51,18,"#667638",.022,.33,.19,angle=61,droop=.37,leaf="blade",whorl=3,spacing=.64,twig=dict(hang=.47,width=.18),sprays=26,forks=22),
    "dead":tree(8,.04,.43,12,"#796555",.01,.26,.17,leaf="none",litter=0),
    "bush":tree(1.3,.017,.62,7,"#658030",.04,.12,.2,angle=[66,58,50],sprays=6,forks=11,spacing=.44,litter=0,
                stem=dict(count=8,angle=[4,58],length=[1,.94,.8],vary=.18,scatter=.05,bend=.16,wander=.05,sides=7,steps=12,taper=[1,.8,.55,.3,.04]),
                limb=dict(length=[.4,.55,.45,.2],radius=.009,light=.35,crown=True),twig=dict(light=.5)),
    "coral":tree(1,.088,.63,14,"#f56c50",.04,.11,.24,leaf="none",bark="#f56c50",litter=0,twig=dict(radius=.028)),
    "palm":dict(evergreen=1,height=11,trunk=.0125,spread=.38,branching=24,droop=.32,color="#5f8436",leaf_size=.066,
        leaf="blade",bark="#8d7f6b",spacing=.42,litter=60,levels=[dict(length=.8,bend=.17,taper=[1.9,1.12,1,.95,.9,.86,.8],steps=32,sides=12),
        dict(at=1,length=[.27,.38,.42,.42,.38],angle=[12,38,62,84,112],gravity=.46,vary=.1,radius=.0034,taper=.1,steps=10,sides=4,
             organ="leaf",pairs=62,width=.085)]),
    "fern":dict(footprint=.26,height=.65,trunk=.005,spread=1.1,branching=13,droop=.46,color="#679b35",leaf_size=.148,
        leaf="blade",spacing=.63,bark="#778337",levels=[dict(angle=33,gravity=.58,organ="leaf",pairs=33,width=.108)]),
    "flowers":dict(footprint=.088,height=.51,trunk=.007,spread=.44,branching=13,droop=.12,color="#ffb753",leaf_size=.095,
        bark="#487127",levels=[dict(count=13,angle=18,organ="petal",ring=9),dict(count=2,at=.35,length=.26,
        angle=76,organ="blade",color="#578532",radius=0)]),
    "grass":dict(footprint=.17,height=.74,trunk=.004,spread=.23,branching=60,droop=.29,color="#98a247",leaf_size=.009,
        spacing=.22,fill=True,litter=24,levels=[dict(angle=12,scatter=.25,organ="ribbon",heads=.05,vary=.53,steps=4,wander=.008,bend=.28)]),
    "vine":dict(height=3,trunk=.008,branching=36,color="#648134",leaf_size=.083,bark="#565e32",
        levels=[dict(twist=1080,bend=.05,steps=64),dict(angle=68,length=.07,organ="heart")]),
    "mushroom":dict(height=.25,trunk=.12,spread=.56,bark="#e9d6ac",color="#a44429",
        levels=[dict(length=.68,taper=[1.3,.84,1],bend=.09,sides=16,organ="cap")]),
    "twig":dict(height=.024,trunk=.28,bark="#61412b",levels=[dict(length=7,angle=84,wander=.024,taper=.46),
        dict(count=3,length=2,at=[.42,.95],angle=33,radius=.12)]),
    "coin":solid(.0022,5,"#bd8437",32,profile=[[-.3,0],[-.3,1],[1,1],[1,.91],[.7,.88],[.7,.58],[.93,.53],[.93,.41],[.73,.36],[.73,0]],metal=.42,wear=.002,grain=.4),
    "shell":solid(.014,1.6,"#f0d4af",42,profile=[[-.1,1],[.45,.87],[.85,.56],[1,0]],ribs=14,lean=.74,wear=.013,grain=.39),
    "bone":solid(.026,1,"#ddc9a5",12,profile=[[-.4,.02],[-.1,.87],[.6,.93],[1,.48],[4,.4],[4.6,.91],[5.4,.88],[5.7,0]],lay=90,wear=.028,grain=.39),
    "boulder":solid(1,.78,"#79746b",24,fractures=9,wear=.12,oval=.76),
    "slab":solid(.42,2.4,"#827865",20,layers=5,fractures=5,wear=.04),
    "cliff":solid(9,.65,"#77695a",36,layers=11,fractures=8,wear=.06),
    "crystal":solid(1.4,.22,"#70b7ce",6,profile=[[-.2,1],[.73,1],[1,0]],wear=.03,lean=.24,metal=.41)}

KINDS.update(shrub=KINDS["bush"],flower=KINDS["flowers"])

# Widths at sixths along the midrib. Pack the samples with transmission, veins and branching depth.
OUTLINES = dict(round=([5,6,6,5,3],0),lobed=([3,4,5,5,4],1),heart=([7,7,5,3,2],0),blade=([4,5,5,5,4],0),
                needle=([3,3,3,3,2],0),petal=([2,4,6,7,6],0),thorn=([6,5,4,2,1],0))

# The draw range travels as two floats. Allow space for the working arrays as well as the packed mesh.
SITES = os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")//1024 if hasattr(os,"sysconf") else 1<<24
ROOM = min(1<<24,SITES)


# Lists of the things that stand in a place. What is said of them joins what the row has.
STANDING = ("forms","underfoot","pieces")


def added(kept,more):
    """A row is a start. What is given joins it. [] or False clears it and {"only":[...]} puts its own in its place."""
    if isinstance(more,dict):
        if set(more)!={"only"}: raise ValueError('Give a list to add to the row, [] to clear it or {"only":[...]} to use yours alone')
        return list(more["only"])
    return [*kept,*more] if more else []


def row(kind,table):
    change = dict(kind) if isinstance(kind,dict) else dict(like=kind)
    name = change.pop("like",None)
    if name and name not in table: raise ValueError(f"No {name}. Try "+", ".join(table)+" or give a row")
    result = dict(table.get(name,{}))
    for k,v in change.items():
        if k=="leaf" and isinstance(v,dict) and isinstance(result.get(k),str):
            result[k] = dict(like=result[k])
        if k in STANDING: result[k] = added(result.get(k,[]),v)
        else: result[k] = {**result[k],**v} if isinstance(result.get(k),dict) and isinstance(v,dict) else v
    return result


SEASONS = {
    "spring":dict(bud=.64,turn=0,fall=0,snow=0,wet=.36),
    "summer":dict(bud=1,turn=0,fall=0,snow=0,wet=0),
    "autumn":dict(bud=1,turn=.91,fall=.32,snow=0,wet=.19),
    "winter":dict(bud=0,turn=1,fall=1,snow=.87,wet=.12),
    "rain":dict(bud=1,turn=0,fall=0,snow=0,wet=1)}


def season(value):
    state = SEASONS["summer"] | row(value,SEASONS)
    for k,v in state.items():
        if k not in SEASONS["summer"] or not 0<=v<=1:
            raise ValueError("Give bud, turn, fall, snow and wet from 0 to 1")
    return state


class Planting(dict):
    """The original copy numbers travel with the row but are not part of the shared mesh key."""
    def __init__(self,kind,order):
        super().__init__(kind if isinstance(kind,dict) else dict(like=kind))
        self.order = order


def plant(kind="oak", **fields):
    mesh = planted(kind,**fields)
    if type(mesh) is Later: mesh = mesh.made()
    if isinstance(kind,Planting):
        mesh = copy(mesh)
        key,seed,spec = mesh.rule
        mesh.rule = key,seed,Planting(spec,kind.order)
    return mesh


def planted(kind="oak", *, seed=0, age=1, **fields):
    """The same, only written down as long as nobody grew it."""
    spec = row(kind,KINDS) | {k:v for k,v in fields.items() if v is not None}
    if (body:=spec.get("body")) is not None and "profile" not in body:
        spec["body"] = dict(fractures=8,wear=.12)|body
    return Later((once,grown,(json.dumps(spec),seed)),partial(growing,age=age)).ready()


def foliage(spec,weather):
    get,turn = spec.get,weather["turn"]
    if colors:=get("colors"):
        return np.array([np.interp(get("season",turn),np.linspace(0,1,len(c)),c) for c in np.array(list(map(pigment,colors))).T])
    change = 1-get("evergreen",0)
    tint = pigment(get("color","#617636"))*(1+change*(1-weather["bud"])*np.array([.73,.35,.14]))
    return tint*(1-turn*change)+pigment(get("autumn","#c56116"))*turn*change


@lru_cache(maxsize=32)
def growing(mesh, age):
    if age == 1: return mesh
    if not 0 <= age <= 1: raise ValueError("Use age from 0 to 1")
    # Height comes first, then the limbs open out and the last leaves unfold.
    m,p = copy(mesh),mesh.positions.copy()
    bud,leaves = np.clip((age-.48)/.52,0,1),mesh.surface[:,5]<.19
    buds = p[leaves].reshape(-1,4,3)
    p[leaves] += (np.repeat(buds[:,:2].mean(1),4,0)-p[leaves])*(1-bud*bud*(3-2*bud))
    p *= np.array([max(age,.0001)**1.23]*2+[max(age,.0001)**.75])
    m.positions,m.age = p,age
    return settle(m)


def leaf_size(spec):
    return spec.get("leaf_size",min(.042,.07/max(.001,spec.get("height",3))))


def growth(spec):
    get = spec.get
    h,trunk,spread = get("height",3),get("trunk",.023),get("spread",.56)
    branches,size = get("branching",17),leaf_size(spec)
    if h<=0 or branches<1: raise ValueError("Give positive height and branching")
    levels = get("levels")
    if levels is None: levels = [] if "body" in spec else tree(h,trunk,spread,branches,"",size,.2,.17)["levels"]
    return h,trunk,spread,branches,size,levels


@lasting
def grown(rule):
    """A plant from what kind it is, as text, and its seed."""
    key,seed = rule
    spec = json.loads(key)
    get = spec.get
    h,trunk,spread,branches,size,levels = growth(spec)
    leaf = get("leaf","round")
    rng = np.random.default_rng(seed)
    rand,normal = rng.uniform,rng.normal
    bark,green = pigment(get("bark","#604635")),pigment(get("color","#81776a" if "body" in spec else "#617636"))
    from .matter import recipe
    recipe("rock"),recipe("bark")  # Unpainted pebbles and limbs carry these addresses directly.
    weather = get("weather",SEASONS["summer"])
    bud,fall,snow,wet = (weather[k] for k in ("bud","fall","snow","wet"))
    change = 1-get("evergreen",0)
    up = np.array([0.,0.,1.])
    def radial(a): return xyz(np.cos(a),np.sin(a),0)
    def along_stem(path,j,u):
        v = u[:,0]*(path.shape[1]-1)
        k = np.minimum(v.astype(int),path.shape[1]-2)
        axis = path[j,k+1]-path[j,k]
        return path[j,k]+axis*(v-k)[:,None],norm(axis)
    def curve(value,t):
        return np.interp(t,np.linspace(0,1,len(value)),value) if isinstance(value,list) else value
    distant,far,wood,fine,attachments = [],[],[],[],[]
    def add(p,n,paint,faces,finish=None,to=wood):
        rows,w = p.shape[:2]
        f = np.empty((rows,w,6),"f4")
        f[:,:,:3] = np.asarray(paint).reshape(-1,1,3)
        f[:,:,3:] = finish if finish is not None else [.87,0,max(.25,get("grain",.9))]
        to.append((p.reshape(-1,3),norm(n).reshape(-1,3),f.reshape(-1,6),
                   (np.arange(rows)[:,None]*w+np.ravel(faces)).ravel()))

    def shell(q,paint,finish=None,flat=0,n=None,to=wood,seam=False):
        m,l,w,_ = q.shape
        if n is None and not flat:
            n = norm(np.cross(np.roll(q,-1,2)-np.roll(q,1,2),np.gradient(q,axis=1)))
            for end,axis in ((0,-up),(-1,up)): n[:,end] = np.where(n[:,end].any(2,keepdims=True),n[:,end],axis)
        # A second set of the first corners, for numbers that run once round and must not run back.
        if seam: q,n,w = np.concatenate((q,q[:,:,:1]),2),np.concatenate((n,n[:,:,:1]),2),w+1
        i = np.arange((l-1)*w)
        if seam: i = i[i%w<w-1]
        j = i-i%w+(i+1)%w
        if flat:
            p = q.reshape(m,-1,3)[:,np.stack((i,j,j+w,i+w),1)].reshape(-1,4,3)
            n = norm(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
            add(p,n[:,None]+.12*norm(p-p.mean(1,keepdims=True)),paint*rand(.71,1.37,(len(p),1)),[0,1,2,0,2,3],finish)
        else: add(q.reshape(m,-1,3),n,paint,np.stack((i,j,i+w,j,j+w,i+w),1),finish,to)

    def barked(q,radius,along,n=None):
        """Bark on a tube. Each corner carries the radius, in whole units of 2 mm, and the way round, so the grain closes on itself."""
        m,l,w,_ = q.shape
        shell(q,bark,n=n,seam=True)
        coat = wood[-1][2].reshape(m,l,w+1,6)
        coat[:,:,:,:3] = 1
        coat[:,:,:,3] = 8*np.maximum(1,np.round(500*radius))[:,None,None]+.5+np.arange(w+1)*2*np.pi/w
        coat[:,:,:,4] = along[:,:,None]
        coat[:,:,:,5] = 32+wood_id

    def cards(p,a,b,tint,shape,level,depth=0,to=wood,clumps=False):
        if shape=="none" or not len(p): return
        if isinstance(shape,dict): level,shape = {**level,**shape},shape.get("like","round")
        outline = level.get("outline")
        if shape not in OUTLINES and not outline: raise ValueError("Draw a leaf with outline=[[0,0],[.4,1],[1,0]] or use "+", ".join(OUTLINES))
        widths,lobes = OUTLINES.get(shape,OUTLINES["round"])
        if outline:
            u,w = np.asarray(outline).T
            widths = np.rint(7*np.clip(np.interp(np.arange(1,6)/6,u,w),0,1)).astype(int)
        thin = level.get("through",.55)/(1+level.get("thickness",0))
        code = sum(int(w)<<(3*i) for i,w in enumerate(widths))
        code += (round(3*np.clip(thin,0,1))<<15)+(depth<<17)+(int(level.get("lobes",lobes))<<19)+(int(level.get("veins",1)>0)<<20)
        if change and bud<1 and to is not wood: a,b = a*(1-change*(1-bud)),b*(1-change*(1-bud))
        curl = level.get("curl",.26)*np.cross(norm(a),b)
        q = np.stack((p-b,p+b,p+a-b+curl,p+a+b-curl),1)
        n = norm(np.cross(a,b))
        n *= np.where(n[:,2:]<0,-1,1)
        f = np.array([[-1,0,0],[1,0,0],[-1,1,0],[1,1,0]],float)
        f[:,2] = code/16777216
        if depth==3:
            f = np.tile(f,(len(p),1,1))
            f[:,:,1] += 2*np.arange(len(p))[:,None]
        if clumps and depth==2:
            f = np.tile(f,(len(p),1,1))
            f[:,:,1] += 8*(1+np.arange(len(p))%5)[:,None]
        add(q,n[:,None]+level.get("fold",.38)*norm(q-(p+.39*a)[:,None]),tint,[0,1,2,1,3,2],f,to)

    def feathers(path,size,tint,shape,level):
        """Fronds from afar: two sheets that hang from the stem and follow its arch."""
        q = path[:,np.unique(np.r_[0:path.shape[1]-1:2,path.shape[1]-1])]
        t = np.linspace(0,1,q.shape[1])
        wing = norm(np.cross(np.gradient(q,axis=1),up))*size*1.05
        q = np.stack((q-wing-up*size*.62,q,q+wing-up*size*.62),2)
        n = np.stack((up-.8*norm(wing),np.broadcast_to(up,wing.shape),up+.8*norm(wing)),2)
        widths = OUTLINES.get(shape if isinstance(shape,str) else "blade",OUTLINES["blade"])[0]
        code = sum(int(w)<<(3*i) for i,w in enumerate(widths))+(round(3*np.clip(level.get("through",.55),0,1))<<15)+(1<<17)
        f = np.stack(np.broadcast_arrays(np.array([-1.,0,1]),t[:,None],code/16777216),2).reshape(-1,3)
        i = np.arange((len(t)-1)*3)
        i = i[i%3<2]
        add(q.reshape(len(q),-1,3),n,tint,np.stack((i,i+1,i+3,i+1,i+4,i+3),1),np.tile(f,(len(q),1,1)),far)

    def body(p,b,r,paint,rise=1):
        w = b.get("cut",16)
        if not isinstance(w,int) or w<3: raise ValueError("Give a solid at least three sides, such as cut=6")
        profile = b.get("profile")
        cuts = b.get("fractures",0)
        if not isinstance(cuts,int) or cuts<0: raise ValueError("Give a whole number of fractures, such as 9")
        rows = len(profile) if profile else max(9,w//2+1)
        if w*rows*(2*(len(p)+b.get("chips",0))+cuts)>ROOM:
            raise ValueError(f"Keep the solid within {ROOM} working faces. Reduce cut, fractures, chips or profile points")
        ring = radial(np.arange(w)*2*np.pi/w)
        if profile: z,width = np.array(profile).T
        else:
            a = np.linspace(-np.pi/2,np.pi/2,rows)
            z,width = np.sin(a),np.cos(a)
        q = up*z[:,None,None]+width[:,None,None]*ring
        wear = b.get("wear",.12 if cuts else .079)
        faces = None
        if cuts:
            # Intersect rays with two sets of joints and the bedding. Abrasion softens the closest cut.
            axes = np.vstack((np.eye(3),-np.eye(3),norm(normal(size=(cuts,3)))*rand(.85,1.42,(cuts,1))))
            axes[:5] += normal(0,.16,(5,3))
            plane = q@axes.T
            roundness = np.clip(wear,0,1)
            faces = norm(axes[plane.argmax(2)])*(1-roundness)+q*roundness
            faces = norm(faces/np.maximum(.0001,[r,r*b.get("oval",1),.5]))
            q /= np.maximum(.001,plane.max(2,keepdims=True))*(1-roundness)+roundness
            q[:,:,2] = .5+.5*q[:,:,2]
        q[:,:,:2] *= r
        grain = np.sin(q@radial(1.3)*4+q[:,:,2]*3)+.42*np.cos(q[:,:,1]*7-3*q[:,:,2])
        q *= 1+(min(.055,.14*wear) if cuts else wear)*grain[:,:,None]
        q[:,:,:2] *= 1+.043*np.sin((q[:,:,2:] if cuts else z[:,None,None])*b.get("layers",0)*6.28)
        if not cuts: q[:,:,2] -= wear*(1.2*q[:,:,0]+.7*np.maximum(q[:,:,1],0))
        q[:,:,0] += z[:,None]*b.get("lean",0)
        q[:,:,1] *= b.get("oval",1)
        if ribs:=b.get("ribs"): q *= (1+.086*np.cos(np.arange(w)*ribs*2*np.pi/w))[:,None]
        if lay:=b.get("lay"):
            from .sculpt import rotate
            q = q @ rotate(y=lay).T
            if cuts: faces = faces @ rotate(y=lay).T
        if cuts: q[:,:,2] -= q[:,:,2].min()
        if profile and width[-1]: q = np.concatenate((q,q[-1:].mean(1,keepdims=True)+0*ring))
        if profile and width[0]: q = np.concatenate((q[:1].mean(1,keepdims=True)+0*ring,q))
        q[:,:,2] *= rise
        metal = b.get("metal",0)
        shell(p[:,None,None]+q,paint,[.88-1.45*metal,metal,max(.25,b.get("grain",1 if metal else .74))],b.get("flat",w<9),n=None if faces is None or profile else faces[None])
        if chips:=b.get("chips"):
            d = radial(rand(0,6.28,chips))*r*rand(1,1.7,(chips,1))
            shell(d[:,None,None]+q[np.r_[0:len(q)-1:3,-1],::3]*rand(.047,.24,(chips,1,1,1)),paint,[.87,0,.74])

    if "body" in spec: body(np.zeros((1,3)),get("body"),spread,green)
    wood_id = recipe(get("made") or dict(like="bark",color=get("bark","#604635"))) if levels else 0
    paths,live,room = [],[],ROOM-2*get("litter",0)
    for index,level in enumerate(levels):
        l = level.get
        parent = l("parent",index-1)
        main = index==1 or not index and len(levels)==1 and "branching" in spec
        count = l("count",branches if main else 1)
        if parent>=index or parent< -1: raise ValueError(f"Level {index} needs an earlier parent or -1 for the ground")
        if not isinstance(count,int) or count<1: raise ValueError(f"Give level {index} a positive count, or leave that level out")
        path = paths[parent] if parent>=0 else np.zeros((1,2,3))
        steps,sides = l("steps",7),l("sides",6)
        if steps<1 or sides<3: raise ValueError("Use at least one step and three sides for a stem")
        shoots,pairs,ring = l("sprays",0),l("pairs",0),l("ring",0)
        whorl = l("whorl",get("whorl",4 if shoots else 1))
        if not isinstance(whorl,int) or whorl<1: raise ValueError("Give whorl a positive whole number of leaves per bud")
        if any(type(v)!=int or v<0 for v in (shoots,pairs,ring)): raise ValueError("Use whole numbers for sprays, pairs and ring, or leave them out")
        nodes,number = shoots or pairs or 1,ring or whorl
        copies = nodes*number+3 if shoots or pairs or ring else 1
        room -= 2*len(path)*count*(steps*(sides if l("radius",1) else 1)+copies)
        if room<0: raise ValueError(f"Keep a plant within {ROOM} working triangles. Reduce count, steps or sprays at level {index}, or use cover for copies")
        m,j = len(path)*count,np.repeat(np.arange(len(path)),count)
        at = l("at",[.05,1] if parent>=0 else 0)
        u = (np.tile(np.linspace(*at,count),len(path)) if isinstance(at,list) else np.full(m,at))[:,None]
        if np.any((u<0)|(u>1)): raise ValueError("Give at in 0 to 1, for example [.25,1]")
        p,axis = along_stem(path,j,u)
        if parent<0: axis = np.broadcast_to(up,p.shape)
        x = norm(np.cross(axis,np.eye(3)[abs(axis).argmin(1)]))
        a = np.radians(l("turn",137.51))*np.arange(m)+rand(0,6.28,(len(path),1))[j,0]+rand(-.21,.21,m)
        out = x*np.cos(a[:,None])+np.cross(axis,x)*np.sin(a[:,None])
        side = np.cross(axis,out)
        along = np.tile(np.linspace(0,1,count),len(path))[:,None]
        angle = np.radians(curve(l("angle",55 if parent>=0 else 0),along))
        if l("reach"): angle = angle+normal(0,.16,(m,1))
        direction = np.sin(angle)*out+np.cos(angle)*axis
        length = curve(l("length",1 if parent<0 else .33),u if l("reach") and not l("crown") else along)
        if l("reach"): length = length*spread/np.maximum(.35,np.sin(angle))
        if l("shorten"): length = length*(.34+.66*(1-p[:,2:].clip(0,1))**.52)
        vary = l("vary",.27 if m>1 else 0)
        length = length*rand(1-vary,1+.67*vary,(m,1))
        alive = live[parent][j] if parent>=0 else np.ones(m,bool)
        if l("loss"): alive &= rng.random(m)>l("loss")*(1-u[:,0])
        length[~alive] *= rand(.13,.83,(sum(~alive),1))**2
        live.append(alive)
        t = np.linspace(0,1,steps+1)[None,:,None]
        gravity = l("gravity",get("droop",0) if main else 0)
        twist = np.radians(l("twist",0))*t
        bend = l("bend",.08)
        drift = l("wander",.045)*normal(size=(m,1,3))
        p += out*l("scatter",0)*np.sqrt(rng.random((m,1)))
        d = t*direction[:,None]+up*t*t*(l("light",0)-gravity)
        d += bend*(t*side[:,None]*rand(-1,1,(m,1,1))+(np.cos(twist)-1)*out[:,None]+np.sin(twist)*side[:,None])
        d += drift*(np.sin(5*t)+.12*np.sin(11*t))
        if l("reach"):
            d += t*t*(.11*up+normal(0,.14,(m,1,3)))-up*t*(1-t)*normal(.28,.21,(m,1,1))
        path = p[:,None]+length[:,None]*d
        if hang:=l("hang",0):
            path -= up*t*t*np.minimum(hang*rand(.23,1,(m,1)),np.maximum(0,path[:,-1,2:]-.068))[:,None]
        paths.append(path)
        organ = l("organ")
        r = l("radius",trunk if not index else .008)
        if l("reach"): r = r*(1-u*.97)**.86*rand(.63,1.15,(m,1))
        taper = l("taper",.066)
        radius = r*(curve(taper,t[:,:,0]) if isinstance(taper,list) else taper+(1-t[:,:,0])**1.2*(1-taper))
        tint = foliage(spec|level,weather)
        if organ=="ribbon":
            path += spread*(.42*t*t+.37*t*t*t)*out[:,None]
            path[:,:,2] -= .083
            twirl = t*(1.2*np.sin(a[:,None,None]))+.28
            width = (side[:,None]*np.cos(twirl)+out[:,None]*np.sin(twirl))*size*.59*(1-t**1.6)
            q = np.stack((path-width,path+width),2).reshape(m,-1,3)
            i = 2*np.arange(steps)
            dye = tint*rand(.63,1.4,(m,1))
            facing = norm(np.cross(width+side[:,None]*1e-6,np.gradient(path,axis=1)))
            add(q,facing[:,:,None]+.39*side[:,None,None]*np.array([-1,1])[:,None],dye,
                np.stack((i,i+1,i+2,i+1,i+3,i+2),1),[0,0,.2])
            wood[-1][2][:,:3] *= (.34+.89*np.tile(np.repeat(t.ravel(),2),m))[:,None]
            if heads:=l("heads"):
                i = rng.random(m)<heads
                cards(path[i,-1],.18*up+.044*out[i],side[i]*.017,tint*1.45,"needle",level)
            continue
        if np.any(radius):
            a = np.arange(sides)*2*np.pi/sides
            axis = norm(np.gradient(path,axis=1))
            x = norm(np.cross(axis[:,0],np.eye(3)[abs(axis[:,0]).argmin(1)]))
            y = norm(np.cross(axis,x[:,None]))
            n = np.cross(y,axis)[:,:,None]*np.cos(a)[:,None]+y[:,:,None]*np.sin(a)[:,None]
            q = path[:,:,None]+n*radius[:,:,None,None]*rand(.92,1.08,(m,1,sides,1))
            if flare:=l("flare"):
                foot = flare*np.exp(-t[:,:,None]/max(.001,trunk))
                q += foot*trunk*(n*.42-up*.51)
                # Each root narrows as it turns away from the trunk and dives into the soil.
                if not index and m==1:
                    walk = np.random.default_rng(seed)
                    k = np.arange(max(3,sides//2))
                    u_ = np.linspace(0,1,10)[None,:]
                    heading = k[:,None]*2.4+walk.normal(0,.2,(len(k),10)).cumsum(1)
                    run = np.cumsum(radial(heading)*walk.uniform(.34,.78,(len(k),1,1)),1)
                    # It leaves the trunk thick, thins fast and goes under the ground about halfway along.
                    center = run+up*(.92*np.exp(-u_*4.5)-.42*u_**1.2)[:,:,None]
                    angle = np.arange(8)*np.pi/4
                    rim = np.cross(radial(heading),up)[:,:,None]*np.cos(angle)[:,None]+.75*up*np.sin(angle)[:,None]
                    roots = path[:,:1,None]+trunk*flare*(center[:,:,None]+rim*(.012+.47*(1-u_)**1.8)[:,:,None,None])
                    barked(roots,np.full(len(roots),.3*trunk*flare),
                           np.linalg.norm(np.diff(roots.mean(2),axis=1,prepend=roots.mean(2)[:,:1]),axis=2).cumsum(1))
            # Where each limb starts moves its grain along, so that no two are cut alike.
            along = np.linalg.norm(np.diff(path,axis=1,prepend=path[:,:1]),axis=2).cumsum(1)
            barked(q,radius[:,0],along+path[:,:1,2]+path[:,:1,0],None if l("reach") else n)
            if flare: wood[-1][2][:,:3] *= (1-.72*np.exp(-np.maximum(0,q[...,2])/max(.001,1.5*trunk))).reshape(m,steps+1,sides)[:,:,np.r_[:sides,0]].reshape(-1,1)
        if organ=="leaf": organ = leaf
        if organ is None or organ=="none": continue
        if isinstance(organ,str) and organ not in (*OUTLINES,"cap","fruit"): organ = dict(object=organ)
        tip = path[:,-1]
        if isinstance(organ,str) and organ in ("cap","fruit"):
            b = l("body",dict(profile=[[-.04,0],[-.09,1],[0,.98],[.18,.78],[.29,.39],[.32,0]],wear=.018,grain=.31)
                  if organ=="cap" else dict(wear=.02,grain=1))
            body(tip,b,spread if organ=="cap" else size,tint,1 if organ=="cap" else size)
        elif isinstance(organ,dict) and "object" in organ:
            attachments.append((organ["object"],tip,organ.get("size",size)))
        elif shoots or pairs or ring:
            # A bud below a lot of other wood stays bare. Test the column toward the sky.
            light = np.ones(m)
            if shoots:
                from scipy.spatial import cKDTree
                shade = cKDTree(tip[:,:2]).query_ball_point(tip[:,:2],spread*.14,return_length=True)
                light = np.clip(1.32+.45*tip[:,2]-.26*np.log(shade),.17,1)
                alive &= rng.random(m)<light
                loose = round(m*.14*fall*(1-fall)*change)
                if loose:
                    arm = radial(np.arange(loose)*2.4)*size
                    cards(tip[:loose],arm,np.cross(up,arm)*.5,tint,organ,level,3)
            k = rng.permutation(np.flatnonzero(alive))
            if not k.size: continue
            dye = tint*rand(.72,1.21,(m,1))*(.42+.58*light[:,None])
            if shoots or pairs:
                # Gather a shoot, then a bough, about the same wood as the individual leaves.
                arm = tip-p
                wing = norm(np.cross(arm,up+normal(0,.81,arm.shape)))
                leafy = shoots and l("blade",1)==1
                drawn = 2 if leafy or organ=="needle" else 1
                width = size*(1.45 if leafy else min(2.3,np.sqrt(shoots*whorl)*.33) if shoots else .82)
                # From near, the card of a shoot shows its leaves or needles. Fronds stay a soft edge.
                if pairs: feathers(path[k],size,dye[k],organ,level)
                else: cards(p[k],arm[k]+norm(arm[k])*size,wing[k]*width,dye[k],organ,level,drawn,far)
                if pairs and np.any(radius): fine.append(wood.pop())
                if shoots and organ!="needle":
                    # Clumps all round a rounded crown, each facing out from it, so light and outline are those of the tree.
                    q = tip[k]
                    low,high = np.percentile(q,[6,95],axis=0)
                    mid,wide = (low+high)*.5,(high-low)*.5+.02
                    m_ = np.arange(26)
                    z = 1-(2*m_+1)/26
                    way = np.sqrt(1-z*z)[:,None]*radial(m_*2.39996)+up*z[:,None]
                    away = (q-mid)/wide
                    own = (norm(away)@way.T).argmax(1)
                    w = ((away**2).sum(1)**1.5+.02)*(own==m_[:,None])
                    w = w[w.sum(1)>0]/w.sum(1)[w.sum(1)>0][:,None]
                    centre = w@q
                    face = norm(norm((centre-mid)/wide/wide)*[1,1,.6]+.001*up)
                    across = norm(np.cross(up,face))
                    rise = np.cross(face,across)
                    breadth = (wide[0]+wide[1])*.5
                    arm = rise*1.5*np.hypot(wide[2]*rise[:,2:],breadth*np.hypot(rise[:,:1],rise[:,1:2]))
                    # No two clumps are alike, and those below leave the trunk to be seen.
                    size_ = np.random.default_rng(seed+7).uniform(.62,1.12,(len(centre),1))*np.clip(1+.7*face[:,2:],.5,1)
                    arm = arm*size_
                    cards(centre-(.5+.12*np.minimum(0,face[:,2:]))*arm,arm,across*.76*breadth*size_,w@dye[k]*(.72+.3*face[:,2:]),organ,level,drawn,distant,True)
                elif shoots:
                    # Each fan spans the shoots in one height band, including their overhang.
                    bunches = np.array_split(k[np.argsort(tip[k,2])],max(1,round(len(k)**.34)))
                    centre = np.array([tip[b].mean(0) for b in bunches])
                    reach = np.array([np.ptp(tip[b],axis=0) for b in bunches])+.04
                    ray = radial(np.arange(len(centre))*2.4)
                    arm = (up+.21*ray)*reach[:,2:]*1.81
                    cards(centre-.53*arm,arm,np.cross(up,ray)*reach*.57,
                          np.array([dye[b].mean(0) for b in bunches]),organ,level,drawn,distant)
            i = np.repeat(k,nodes*number)
            node = np.arange(len(i))//number%nodes
            phase = np.radians(l("divergence",get("divergence",180 if pairs else 137.51)))
            a = (phase*node+np.arange(len(i))%number*(2*np.pi/number)+rand(-.22,.22,len(i)))[:,None]
            u = np.ones_like(a) if ring else ((node+rand(.35,1,len(i)//number).repeat(number))/nodes)[:,None]
            if shoots: u = 1-(1-u)*(.38+.56*light[i,None])
            root,axis = along_stem(path,i,u)
            x = norm(np.cross(axis,out[i]))
            direction = x*np.cos(a)+np.cross(axis,x)*np.sin(a)
            direction += axis*(.38+.38*u)+up*rand(-.21,.29,u.shape)
            direction -= up*(.55*u if pairs else get("droop",0))
            d = norm(direction)
            w = norm(np.cross(d,up+normal(0,.34,d.shape)))
            size_ = size*rand(.69,1.34,u.shape)*(1-u*u if pairs else 1)
            if shoots: size_ *= l("blade",1)
            cards(root,d*size_,w*size_*l("width",.41),dye[i]*rand(.62,1.29,u.shape),organ,level,0,wood if ring else fine)
        else:
            scale = l("size",size) if np.any(radius) else length
            cards(tip if np.any(radius) else p,direction*scale,side*scale*l("width",.44),tint,organ,level)
    if change*fall:
        for group in (distant,far,fine):
            group[:] = [(p,n,f,ids[:6*round(len(ids)/6*(1-fall*change))] if f[0,5]<.19 else ids) for p,n,f,ids in group]
    if count:=get("litter",0):
        if count*2>ROOM: raise ValueError(f"Use litter up to {ROOM//2} per plant, or lay pieces with s.ground")
        scale = min(.12/h,.15)
        p = radial(rand(0,6.28,count))*rand(0,spread*1.18,(count,1))+up*scale*.053
        p[::3] = radial(rand(0,6.28,len(p[::3])))*trunk*rand(1.1,3.6,(len(p[::3]),1))+up*scale*.15
        e = radial(rand(0,6.28,count))
        cards(p,(e+up*.09)*scale,np.cross(e,up)*scale*.48,pigment("#87542c")*rand(.41,1.36,(count,1)),leaf,{})
    if distant:
        # Hold a coarse spine through the last bough, while the detailed trunk grows up from its foot.
        ring = radial(np.arange(3)*2*np.pi/3)
        q = paths[0][:,[0,-1],None]+ring*trunk*np.array([1,.09])[None,:,None,None]
        shell(q,bark,n=np.broadcast_to(ring,q.shape),to=distant)
    parts = distant+far+wood+fine
    if not parts: raise ValueError("Give at least one level with a radius or organ")
    p,n,f,indices = zip(*parts)
    order = np.concatenate([q+k for q,k in zip(indices,np.cumsum([0]+list(map(len,p))))])
    p = np.concatenate(p)
    scale = h/max(.001,p[:,2].max())
    mesh = Figure(p*scale,np.concatenate(n),np.concatenate(f),order.astype("u4"))
    rings = mesh.surface[:,5]>=32
    units = np.floor(mesh.surface[rings,3]/8)
    mesh.surface[rings,3] += 8*(np.maximum(1,np.round(units*scale))-units)
    mesh.surface[rings,4] *= scale
    if snow or wet:
        load = snow*np.clip(2*mesh.normals[:,2:3]-.17,0,1)
        mesh.surface[:,:3] = mesh.surface[:,:3]*(1-.36*wet)*(1-load)+load*[.79,.85,.91]
        timber = (mesh.surface[:,5]>=.25)&~rings
        mesh.surface[timber,3] *= 1-.58*wet
    if made:=get("made"):
        mask = (mesh.surface[:,5]>=.25)&~rings
        mesh.surface[mask] = [1,1,1,0,32+recipe(made),.5]
    mesh.cuts = tuple(sum(len(q[3]) for q in group)//3 for group in (distant,far,wood,fine))
    mesh.radius = np.linalg.norm(mesh.positions[:,:2],axis=1).max()
    mesh.rule = key,seed,spec
    mesh.attachments = [(name,p*scale,r*scale) for name,p,r in attachments]
    return settle(mesh)


GRAVEL = solid(.025,1.68,"#796f62",12,profile=[[-.8,.5],[0,1],[.43,.95],[.76,.77],[.94,.45],[1,0]],wear=.064,oval=.73)
LITTER = dict(height=.009,footprint=.028,color="#935024",evergreen=1,levels=[dict(angle=84,steps=1,bend=0,wander=0,radius=0,organ="lobed",width=.46,curl=.09)])
FALLEN = [dict(plant=LITTER,density=86,size=[.55,1.35]),dict(plant="twig",density=6,size=[.34,1.16],patch=1)]
MOSS = dict(made="moss",relief=.126,pieces=[dict(plant=dict(like="grass",height=.091,footprint=.031,branching=9,color="#728336",litter=0,spread=.38),
    density=54,patch=.53),dict(plant=GRAVEL,density=5,patch=.44),*FALLEN,
    dict(plant=dict(like="fern",branching=7),density=.74,patch=1.3,size=[.31,.93])])
FARM = dict(made="earth",drinks=.8,fields=69,furrow=.68,relief=.084,
        crops=["#b89a51","#849346","#a77b42","#74833d","#687932","#8c994b","#71823f"],pieces=[
        dict(plant=dict(like="grass",branching=21,litter=0,color="#c8a550",autumn="#9a652e",leaf_size=.015),plot=[0,.43],density=26,rows=True),
        dict(plant="grass",plot=[.43,1],density=6,size=[.12,.51],patch=3),
        dict(plant=dict(like="bush",height=4.8,spread=.46),plot=[.43,.57],density=.09,rows=6,lean=0),
        dict(plant="bush",edge=[0,1.5],plot=[.24,1],density=.74,lean=0),
        dict(plant=dict(like="slab",height=.68,spread=1),edge=[0,.78],plot=[0,.24],density=2),
        dict(plant=dict(like="oak",height=6.8,branching=12,litter=0),edge=[0,3],density=.027,lean=0,size=[.6,1.34]),
        dict(plant=dict(like="pine",height=8.7,litter=0),wild=[.45,1],density=.025,lean=0,patch=15,size=[.52,1.15]),
        dict(plant="boulder",wild=[.78,1],slope=[30,90],density=.33,patch=4),
        dict(plant=dict(like="grass",height=1.3,branching=16,litter=0),damp=[.8,1],density=8,patch=2)])
GROUNDS = {
    "farmland":FARM, "moss":MOSS,
    "grass":dict(made="grass",relief=.074,pieces=[
        dict(plant=dict(like="grass",height=.07,branching=26,spread=.9,leaf_size=.05,color="#7f9440",litter=0,
            levels=[dict(angle=19,scatter=1.2,organ="ribbon",vary=.6,steps=4,bend=.28)]),density=260,size=[.6,1.3]),
        dict(plant=dict(like="grass",litter=0),density=3,size=[.18,.53],patch=1)]),
    "earth":dict(made="earth",relief=.083,pieces=[dict(plant=GRAVEL,density=12,patch=1),*FALLEN]),
    "rock":dict(made="rock",relief=.095,pieces=[dict(plant=GRAVEL,density=18,size=[.4,2])]),
    "sand":dict(made="sand",relief=.046,wave=.34,pieces=[dict(plant=GRAVEL,density=5,patch=.4)]),
    "shore":dict(made="sand",relief=.052,pieces=[
        dict(plant=dict(like="grass",height=.93,leaf_size=.016,color="#697032",branching=19,litter=0),density=5,patch=.48,shore=[-.08,.15],lean=0),
        dict(plant=dict(like="boulder",height=.28,body=dict(wear=.69)),density=9,size=[.24,2.3],patch=1.2,shore=[-.6,.34]),
        dict(plant=GRAVEL,density=98,size=[.45,4],patch=.48,shore=[-.28,.26]),
        dict(plant=dict(like="twig",bark="#b89d79"),density=8,size=[1,6],shore=[.07,.16])]),
    "forest floor":dict(made="earth",drinks=.95,relief=.129,pieces=[*MOSS["pieces"],
        dict(plant=dict(LITTER,color="#c8833d"),density=114,patch=.68,lift=.012),
        dict(plant=dict(like="twig",height=.17),density=.12,size=[.38,1.7]),
        dict(plant=dict(like="birch",height=1.6,branching=6,litter=0),density=.31,patch=1.2,lean=0),
        dict(plant=dict(height=.4,trunk=.63,levels=[dict(taper=[1.3,.83,.8,.8,0],steps=7,flare=.47)]),density=.04)]),
    "meadow":dict(made="grass",relief=.118,pieces=[
        dict(plant=dict(like="grass",height=.32,branching=19,spread=.53,leaf_size=.034,color="#81963a",litter=0),density=49,size=[.46,1.28]),
        dict(plant=dict(like="grass",height=.52,branching=14,leaf_size=.022,color="#abc153",litter=0),density=15,patch=1.7),
        dict(plant=dict(like="grass",height=.54,branching=6,leaf_size=.014,color="#ccac5e",litter=0),density=6,patch=.74),
        dict(plant=dict(height=.12,trunk=.012,color="#649637",leaf_size=.26,bark="#568134",
             levels=[dict(count=7,scatter=.79,angle=36,organ="heart",ring=3,width=.52,steps=2,sides=3)]),density=18,patch=.52),
        dict(plant=dict(like="flowers",height=.39,leaf_size=.048,color="#ffe4a2"),density=1.6,patch=1.1)]),
    "pebble beach":dict(made="sand",relief=.068,pieces=[dict(plant=GRAVEL,density=275,size=[.32,1.35]),dict(plant="shell",density=4,patch=1)]),
    "cracked clay":dict(made=dict(colors=["#4b3022","#b37347","#d39969"],cracks=.94),relief=.018,cells=.34),
    "desert sand":dict(made="sand",relief=.024,wave=.25),
    "scree":dict(made="rock",drinks=.6,relief=.065,pieces=[dict(plant=GRAVEL,density=23,size=[.5,4]),
        dict(plant=dict(like="boulder",height=.46),density=8,size=[.14,3.6],patch=2)]),
    "snow":dict(made="snow",relief=.068,pieces=[dict(plant="grass",density=1.9,patch=3,size=[.17,.42])]),
    "moss garden":dict(MOSS,pieces=[*MOSS["pieces"],dict(plant="boulder",density=.32,size=[.2,1]),dict(plant="fern",density=1.8,patch=1)]),
    "city dirt":dict(made="earth",relief=.006,pieces=[dict(plant=GRAVEL,density=16,size=[.15,.72],patch=.32)])}


def distance_to(path,p):
    points = np.asarray(path["points"])[:,:2]
    if len(points)<2 or path.get("width",1)<=0: raise ValueError("Give path two or more XY points and a positive width in metres")
    gap = np.full(len(p),np.inf)
    for start,end in zip(points,points[1:]):
        v = end-start
        t = np.clip((p[:,:2]-start)@v/max(1e-10,v@v),0,1)
        gap = np.minimum(gap,np.linalg.norm(p[:,:2]-start-t[:,None]*v,axis=1))
    return gap/(.5*path.get("width",1))


def distance(p,route):
    route = np.atleast_2d(route)     # one eye or every eye of the shot
    if len(route)<64:                # a few eyes are quicker measured one by one than searched
        best = np.inf
        for eye in route:
            gap = p-eye
            best = np.minimum(best,np.einsum("...i,...i->...",gap,gap))
        return np.sqrt(best)
    from scipy.spatial import cKDTree
    return cKDTree(route).query(p)[0]


def bed(q,layer,eye,detail):
    scale = layer.get("wave",layer.get("cells",.47))
    x,y = q[:,:2].T/scale
    # Broad hollows collect water. Small changes of pitch keep ridges from lining up.
    u = x+.37*np.sin(.86*y)+.15*np.cos(2*x+y)
    v = y+.48*np.cos(.51*x-.34*y)
    level = .49+.19*np.sin(1.94*u+.71*v)+.16*np.cos(2.83*v-u)+.096*np.sin(6.4*u+4.1*v)+.052*np.cos(16*v-9*u)
    if "wave" in layer: level = .5+.47*np.sin(6.28*y+.88*np.sin(1.4*x)+.48*np.cos(2*x+y))
    if "cells" in layer:
        y = y/.8660254
        u = abs((x+.5*np.rint(y)+.5)%1-.5)
        v = abs(y-np.rint(y))
        nearest = np.minimum(np.maximum(2*u,u+1.5*v),.5-u+1.5*(1-v))
        level = nearest**8+.16*level
    # When the mesh cannot resolve the ripples, only the broad bank remains.
    if eye is not None: level = .5+(level-.5)*np.clip(1.4-distance(q,eye)*.069/(scale*detail),0,1)
    if path:=layer.get("path"): level *= .1+.9*np.clip(distance_to(path,q)-.54,0,1)
    return level


def habitat(p,patch,seed,trail,path,damp,wet,shade,light,clumps=1,pitch=0):
    chance = 1.
    if patch:
        x,y = p[:,:2].T/patch
        u = x+1.8*np.sin(.43*y+seed)+.54*np.cos(1.2*x+y)
        field = np.sin(u+.71*y+seed)+np.sin(y-.36*u)+np.cos(2.7*x-1.9*y)+1.47*np.cos(.32*y+.18*u+np.sin(.27*x)+seed)
        chance = 1-clumps+clumps*(.47+(np.clip(.44+.44*field,0,1)-.47)*np.clip(2-pitch/patch,0,1))
    if trail: chance *= np.clip(distance_to(trail,p)-.43,0,1)
    if path: chance *= distance_to(path,p)<=1
    if damp: chance *= (wet>=damp[0])&(wet<=damp[1])
    if shade: chance *= (light>=shade[0])&(light<=shade[1])
    return chance


def gaps(q,reserve):
    """How far each point is from the town. Out in the country one neighbour answers for a whole 32 m square."""
    cells = np.floor(q[:,:2]/32).astype(np.int64)
    _,first,back = np.unique(cells[:,0]*1000003+cells[:,1],return_index=True,return_inverse=True)
    near = reserve.query(cells[first]*32+16)[1]
    gap = np.linalg.norm(q[:,:2]-reserve.data[near[back]],axis=1)
    close = gap<96
    gap[close] = reserve.query(q[close,:2],eps=.12)[0]
    return gap


def parcels(q,layer,sun,water,seed,reserve):
    """The crop at each point, its distance to the boundary, how far it is across the rows, and what wilds() goes on from."""
    # The shader finds these same boundaries between neighbouring farmsteads.
    width = layer["fields"]
    x,y = q[:,:2].T/width
    u = x+.23*np.sin(.83*y+.37*x)+.13*np.cos(1.7*y-.4*x)
    v = .75*y+.18*np.sin(1.32*x+.41*y)
    first = second = np.full(len(q),8.)
    lot = np.zeros(len(q))
    for a,b in np.ndindex(3,3):
        i,j = np.floor(u+.5)+a-1,np.floor(v+.5)+b-1
        k = i*7.17+j*13.43
        d = (u-i-.41*np.sin(k))**2+(v-j-.41*np.sin(k*3.8))**2
        lot = np.where(d<first,k,lot)
        second,first = np.minimum(second,np.maximum(first,d)),np.minimum(first,d)
    plot = np.sin(lot*2.6+seed+.6)*19.7%1
    edge = width*.5*(np.sqrt(second)-np.sqrt(first))
    angle = 1.5*np.sin(lot*1.31)
    return plot,edge,width*(u*np.cos(angle)+v*np.sin(angle)),np.stack((x,y,v))


def wilds(q,n,around,layer,sun,water,seed,reserve):
    """How wild it is there, how wet, and how far from the town."""
    x,y,v = around
    soil = .48+.23*np.sin(1.27*x-.89*y)+.16*np.cos(4.1*y+2.3*x)-.17*(n@sun)
    if water is not None: soil = np.maximum(soil,np.clip(1-(q[:,2]-water_level(water,q))*.34,0,1))
    gap = gaps(q,reserve) if reserve is not None else np.zeros(len(q))+12
    wild = np.clip((1-n[:,2])*4.5+.002*q[:,2]+soil*.82+.26*np.sin(v*3+x)+.00061*gap-.39,0,1)
    return wild,np.clip(soil,0,1),gap


def divide(tri,pitch,fields=3):
    chunks = []
    while len(tri):
        # Decide on each edge, so both faces share its midpoint even across a change of detail.
        other = tri[:,[1,2,0]]
        mid = (tri+other)*.5
        split = np.linalg.norm((tri-other)[:,:,:3],axis=2)>pitch(mid[:,:,:fields])
        count = split.sum(1)
        chunks.append(tri[count==0])
        if len(tri)+count.sum()+sum(map(len,chunks))>ROOM:
            raise ValueError(f"Keep each surface within {ROOM} working triangles. Lower detail or use a wider view")
        parts = []
        for n in (1,2,3):
            i = np.flatnonzero(count==n)
            if not len(i): continue
            start = (split[i] if n==1 else ~split[i]).argmax(1)+(n==2)
            j = (start[:,None]+np.arange(3))%3
            a,b,c = tri[i[:,None],j].transpose(1,0,2)
            d,e,f = mid[i[:,None],j].transpose(1,0,2)
            faces = ([[a,d,c],[d,b,c]] if n==1 else [[a,d,c],[d,b,e],[d,e,c]] if n==2 else
                     [[a,d,f],[d,b,e],[f,e,c],[d,e,f]])
            parts.append(np.stack(faces,axis=1).transpose(2,1,0,3).reshape(-1,3,mid.shape[2]))
        tri = np.concatenate(parts) if parts else []
    return np.concatenate(chunks).reshape(-1,mid.shape[2])


def patch(tri,scale,eye,detail,farm,water):
    """One piece of ground, split as finely as the route asks. Every edge decides for itself, so pieces meet."""
    def spacing(mid):
        pitch = np.maximum(scale*.076,distance(mid,eye)*.074)/detail
        if farm: pitch *= .47+.53*np.clip(5/np.maximum(pitch,.01),0,1)
        if water is not None: pitch *= .29+.71*np.clip(abs(mid[:,:,2]-water_level(water,mid))/.16,0,1)
        return pitch
    return divide(tri,spacing)


def shared(q):
    """The points of a soup of triangles, each once, and which of them every corner is."""
    bits = q.view(np.uint64)
    key = ((bits^bits>>np.uint64(33))*np.array([0xff51afd7ed558ccd,0xc4ceb9fe1a85ec53,0x9e3779b97f4a7c15],np.uint64)).sum(1)
    once = np.sort(key)
    once = once[np.r_[True,once[1:]!=once[:-1]]]
    corner = np.searchsorted(once,key)
    points = np.empty((len(once),q.shape[1]))
    points[corner] = q
    return points,corner


def soiled(layer,weather):
    from .scene import Surface
    return Surface(layer.get("color","#ffffff"),made=layer.get("made","earth"),top="snow" if weather["snow"] else None)


def fading(stand,size,density=1):
    """Distance where thinning to nothing begins. Twice this far the last plant is gone."""
    if density<=0: return 0
    if stand and stand.get("fill"): return stand.get("height",3)*np.mean(size)/.017
    return 53/np.sqrt(density)


def broader(stand,size,d):
    """From d metres away: how many times as broad as it grew a blade is drawn, to be about a pixel and a half wide and stand for
    as many of its kind, and how much of the sward is drawn at all. Where it is a few pixels high the ground shows it."""
    tall = stand.get("height",3)*np.mean(size)
    return np.maximum(1,.0014*d/(tall*leaf_size(stand))),np.clip(2-d/fading(stand,size),0,1)


def merged(broad,density):
    """How many tufts one stands for whose blades are so much broader. A few on every square metre stay, or the last ones are bushes."""
    return np.clip(broad**1.5,1,max(1,density/4))


def ranks(plant,opts,d,ids):
    """Which sward() each tuft is, neighbours not all changing at one distance, and how densely they grew. Nothing for other plants."""
    if not plant.get("fill"): return None
    broad = broader(plant,opts.get("size",(.8,1.25)),d)[0]
    return np.where(broad>1,1+np.log2(broad)+ids*.61803399%1,0).astype(int),opts["density"]


def sward(key,k,density):
    """Low growth for the k-th distance, each twice as far with blades twice as broad, the first two as it grew."""
    if not k: return key
    spec,many = json.loads(key),2**(k-1)
    feet = merged(many,density)
    _,_,spread,branches,size,levels = growth(spec)
    levels = [dict(l,steps=1+(k<3),scatter=np.hypot(l.get("scatter",0),(feet**.4-1)*spread)) for l in levels]
    return json.dumps(dict(spec,branching=max(2,round(branches*feet/many)),leaf_size=size*many,litter=0,levels=levels))


def harvest(layer,plot):
    """The colour of what grows in a field, by its lot."""
    crops = np.array([pigment(c) for c in layer.get("crops",FARM["crops"])])
    if not len(crops): raise ValueError("Give crops at least one hex colour, such as #708038")
    return crops[(plot*len(crops)).astype(int)]*(.76+.42*plot[:,None])


def coverage(piece):
    plant = row(piece.get("plant","grass"),KINDS)
    density = piece.get("density",1)
    r = plant.get("footprint",plant.get("height",3)*plant.get("spread",.56))*np.mean(piece.get("size",[.8,1.25]))
    if density<0: raise ValueError("Use density 0 to leave out a piece, or a positive count per square metre")
    # Blades leave gaps, so they cover the ground as far as they are broad.
    broad = plant.get("branching",17)*leaf_size(plant)*(plant.get("height",3)*np.mean(piece.get("size",[.8,1.25])))**2 if plant.get("fill") else np.pi*r*r
    return plant,density,r,1-np.exp(-density*broad)


@lasting
def surface(m,turn,place,layer,eye,detail,weather,water,sun,seed):
    """Split the nearest faces again. Keep the pitch of the relief fixed in world space."""
    farm = "fields" in layer
    if farm and (layer["fields"]<=0 or layer.get("furrow",FARM["furrow"])<=0): raise ValueError("Give positive fields and furrow in metres, such as 60 and .7")
    q = m.positions @ turn.T+place
    tri = (q[m.corners] if hasattr(m,"corners") else q).reshape(-1,3,3)
    a,b,c = tri.transpose(1,0,2)
    top = np.cross(b-a,c-a)[:,2]>0
    tri = tri[top]
    if not len(tri): raise ValueError("Choose a ground with upward faces")
    scale = layer.get("wave",layer.get("cells",.47))
    if scale<=0: raise ValueError("Give positive cells or wave in metres, such as .25")
    q = np.concatenate([patch(piece,scale,eye,detail,farm,water) for piece in np.array_split(tri,1+len(tri)//8192)])
    if len(q)>3*ROOM: raise ValueError(f"Keep each surface within {ROOM} working triangles. Lower detail or use a wider view")
    # Six faces meet at a point. What the ground is like there is worked out once.
    p,corner = shared(q)
    d = distance(p,eye)/detail
    level = bed(p,layer,eye,detail)
    reserve = None
    if farm:
        from scipy.spatial import cKDTree
        if hasattr(m,"reserve"): reserve = cKDTree(m.reserve@turn[:2,:2].T+place[:2])
        # At low sun a faceted slope reads as a quilt of tiny fields across a single crop.
        a,b,c = corner.reshape(-1,3).T
        flat = norm(np.cross(p[b]-p[a],p[c]-p[a])).repeat(3,0)
        n = norm(xyz(*(np.bincount(corner,axis,len(p)) for axis in flat.T)))
        rule = layer,sun,water,seed,reserve
        plot,edge,across,around = parcels(p,*rule)
        wild,soil,gap = wilds(p,n,around,*rule)
        row_width = layer.get("furrow",FARM["furrow"])
        ridge = .5+.5*np.cos(6.283185*across/row_width)
        level = (.36*level+.64*ridge*np.clip(1-d*.077/row_width,0,1))*np.clip(gap-1,0,1)
    p[:,2] += .0006+layer.get("relief",0)*level
    near = d<3
    if near.any() and layer.get("relief",0):
        from .matter import displacement,recipes
        p[near,2] += displacement(recipes[soiled(layer,weather).matter-32][0],p[near,:2])*(1-d[near]/3)**2
    q = p[corner]
    a,b,c = q.reshape(-1,3,3).transpose(1,0,2)
    # Each piece gives back its share of the ground colour as it shrinks below the sampling pitch.
    normal = norm(np.cross(b-a,c-a)).repeat(3,0)
    if farm: normal = norm(normal+(n[corner]-normal)*np.clip(d[corner,None]*.006,0,1))
    wet = np.clip(weather["wet"]+.77-level,0,1)
    if water is not None: wet = np.maximum(wet,np.clip(1.1-3*(p[:,2]-water_level(water,p)),0,1))
    # Fields are painted by the point. Plants on other ground ask which way each face looks, so by the corner.
    if not farm: p,d,wet = q,d[corner],wet[corner]
    tint,cover,width,lies,stands = np.zeros_like(p),np.zeros(len(p)),0.,0.,0.
    for j,piece in enumerate([] if farm else layer.get("pieces",[])):
        if "object" in piece: continue
        plant,density,r,share = coverage(piece)
        # What lies there shows piece by piece for longest. What stands is a sward.
        if not plant.get("fill") and ("body" in plant or plant.get("height",3)<=plant.get("footprint",0)): width,lies = width+share*r,lies+share
        else: stands += share
        # Under drawn blades it is dark.
        deep = broader(plant,piece.get("size",[.8,1.25]),d)[1] if plant.get("fill") else 0
        loss = share*(1-.4*deep if plant.get("fill") else np.clip(1-(20/np.maximum(.01,d*np.sqrt(density)))**2,0,1))
        if not loss.any(): continue
        loss *= habitat(p,piece.get("patch"),piece.get("seed",seed+j),layer.get("path"),piece.get("path"),
                        piece.get("damp"),wet,piece.get("shade"),1-np.clip(normal@sun,0,1),pitch=d*.074)
        lo,hi = piece.get("height",(-1e9,1e9))
        low,high = np.cos(np.radians(piece.get("slope",(0,60))))
        if water is not None: lo = np.maximum(lo,water_level(water,p))
        loss *= (p[:,2]>=lo)&(p[:,2]<=hi)&(normal[:,2]>=high-1e-7)&(normal[:,2]<=low+1e-7)
        dye = pigment(plant.get("color",plant.get("bark","#617636"))) if "body" in plant else foliage(plant,weather)
        tint += (loss*(1-.6*deep**3))[:,None]*dye
        cover += loss
    weight = np.maximum(.00001,cover)
    pitch = np.clip(width/max(lies,.00001),.002,.99)+np.round(8*stands/max(stands+lies,.00001))
    paint = np.column_stack((tint/weight[:,None],wet,np.minimum(.91,cover)*(1-weather["snow"]),np.full(len(p),-32-pitch))).astype("f4")
    if farm:
        crop,crops = harvest(layer,plot),np.array([pigment(c) for c in layer.get("crops",FARM["crops"])])
        crop += (crops.mean(0)-crop)*(.64*np.clip(d[:,None]/1300,0,1))
        crop += (pigment("#81502a")-crop)*(.64*weather["turn"]+.27*(1-weather["bud"]))
        heath = pigment("#445529")+(pigment("#675e4b")-pigment("#445529"))*np.clip((.92-n[:,2:])*4,0,1)
        paint[:,:3] = crop+(heath-crop)*wild[:,None]
        paint[:,:3] *= (.98-.42*np.clip(soil[:,None]-.34,0,1))
        paint[:,:3] += (pigment("#e0e5e6")-paint[:,:3])*weather["snow"]*(.96-.49*wild[:,None])
        paint[:,3:] = np.column_stack((.42*wild,np.full(len(p),-layer["fields"]),np.full(len(p),-32-row_width)))
        paint,wet = paint[corner],wet[corner]
    mesh = Figure(q,normal,paint,np.arange(len(q),dtype="u4"))
    if farm: mesh.parcels = rule
    mesh.damp,mesh.skin_only = wet.reshape(-1,3).mean(1),top.all()
    return mesh


def debris(scale,size):
    # Inverse sampling keeps the tail when either end of the size range moves.
    a,b = size
    if not 0<a<=b: raise ValueError("Give two positive sizes, smaller first, such as size=[.1,2]")
    return (a**-1.45+(b**-1.45-a**-1.45)*(scale-a)/max(1e-9,b-a))**(-1/1.45)


def scatter(ground, barriers, radius, *, soil=None, **opts):
    return whole(partial(sown,**opts),ground.mesh,ground.transform,ground.position,barriers,radius,soil)


def sown(m, transform, position, barriers, radius, soil, *, count=500, slope=(0,60), height=(-1e9,1e9), size=(.8,1.25),
            seed=0, lean=0, clumps=.25, stand=None, density=None, eye=None, detail=1, patch=None,
            damp=None, shade=None, path=None, trail=None, lift=0, sun=None, plot=None, wild=None, edge=None, rows=None, channel=None):
    """Sample in proportion to face area, then leave room round every foot."""
    from scipy.spatial import cKDTree
    from .swarm import turns
    rng = np.random.default_rng(seed)
    # Every piece of a layer shares the same faces, distances and random stream origins.
    if density is not None and hasattr(m,"sites"):
        q,a,b,c,n,area,d,face,under,over = m.sites
        area = area.copy()
    else:
        q = m.positions @ transform.T+position
        a,b,c = (q[m.corners] if hasattr(m,"corners") else q).reshape(-1,3,3).transpose(1,0,2)
        cross = np.cross(b-a,c-a)
        area = np.linalg.norm(cross,axis=1)
        n = cross/np.maximum(1e-12,area[:,None])
        under,over = (f.reduce([a[:,2],b[:,2],c[:,2]]) for f in (np.minimum,np.maximum))
        if density is not None:
            d = distance((a+b+c)/3,eye)
            face = (a+b+c) @ np.array([73.143,31.327,7.961])
            m.sites = q,a,b,c,n,area.copy(),d,face,under,over
    low,high = np.cos(np.radians(slope))
    area[(n[:,2]<high-1e-7)|(n[:,2]>low+1e-7)] = 0
    if getattr(m,"alive",0)==20:
        area[np.rint(m.surface[m.corners[::3],5]*128).astype(int)%16==0] = 0
    area[(over<height[0])|(under>height[1])] = 0
    if count>SITES: raise ValueError(f"Try count={SITES} or fewer sites for this machine")
    shown = crop = None
    if density is not None:
        if density<0: raise ValueError("Use a positive density or zero to leave the piece out")
        # Density is per square metre. Thin the field once several pieces share a footprint.
        reach = detail*(max(1,stand.get("height",1)*.71) if hasattr(m,"parcels") and stand else 1)
        # What can grow on a face is settled by where it is. The lens only says how much of it to draw.
        if stand and stand.get("fill"):
            broad,shown = broader(stand,size,d/detail)
            live = np.flatnonzero((area>0)&(shown>0))
            rate = density*np.sqrt(shown[live])/merged(broad[live],density)
        else:
            fade = reach*fading(stand,size,density)
            live = np.flatnonzero((area>0)&(d<2*fade))
            near = d[live]
            rate = np.minimum(density,(20*reach/np.maximum(.05,near))**2)*np.clip(2-near/fade,0,1)
        # Keep the lottery local to the face. Editing a distant patch cannot move a nearby foot.
        copies = np.floor(area[live]*.5*rate+np.sin(face[live]+seed)*43957%1).astype(int)
        count = copies.sum()
        if count>SITES: raise ValueError(f"Keep visible sites within {SITES} for this machine. Lower detail or density")
        i = np.repeat(live,copies)
        order = np.arange(count)-np.repeat(copies.cumsum()-copies,copies)
        dice = np.sin((face[i]+seed)[:,None]+order[:,None]*19.7+np.arange(7)*8.31)*43758.5453%1
        u,v = dice[:,:1],dice[:,1:2]
        scale = size[0]+(size[1]-size[0])*dice[:,2]
    else:
        total = area.cumsum()
        i = np.searchsorted(total,rng.random(count)*total[-1],side="right") if total[-1] else np.array([],int)
        u,v = rng.random((2,len(i),1))
        scale = rng.uniform(*size,len(i))
    u = np.sqrt(u)
    p = a[i]*(1-u)+(b[i]*(1-v)+c[i]*v)*u
    if lift: p[:,2] += lift*dice[:,3]
    stand = stand or {}
    if stand.get("body",{}).get("fractures"):
        scale,lean = debris(scale,size),lean or .84
    if stand.get("young"): scale *= np.where(rng.random(len(i))<stand["young"],.44,1.)
    mountain = not hasattr(m,"parcels") and stand.get("shelter",bool(stand) and "body" not in stand) and len(i)>1 and np.ptp(q[:,2])>25
    keep = (p[:,2]>=height[0])&(p[:,2]<=height[1])
    if channel is not None: keep &= p[:,2]>=water_level(channel,p)+.001
    if hasattr(m,"parcels") and len(i):
        # Most candidates fall in another crop. Only the rest asks about the soil and the way to the town.
        if rows is not None and rows<=0: raise ValueError("Give rows in metres, such as .68")
        field,margin,across,around = parcels(p,*m.parcels)
        for limits,value in ((plot,field),(edge,margin)):
            if limits: keep &= (value>=limits[0])&(value<=limits[1])
        if not edge: keep &= margin>1.4
        if rows: keep &= abs((across/rows+.5)%1-.5)<.17
        if rows and stand.get("fill"):
            green = foliage(stand,SEASONS["summer"])
            dye = harvest(m.parcels[0],field[keep])
            crop = np.divide(dye,green,out=np.ones_like(dye),where=green!=0)
        i,p,dice,scale,around = i[keep],p[keep],dice[keep],scale[keep],around[:,keep]
        rough,moisture,gap = wilds(p,n[i],around,*m.parcels)
        keep = gap>max(2.4,stand.get("height",1)*.31)
        for limits,value in ((wild,rough),(damp,moisture)):
            if limits: keep &= (value>=limits[0])&(value<=limits[1])
        if not wild: keep &= dice[:,3]>rough
        damp = None
    if mountain:
        # Compare each foot with the neighbouring slope. Hollows hold water and shelter seedlings.
        tree_line = min(height[1],q[:,2].max())
        high = np.clip((p[:,2]-max(height[0],q[:,2].min()))/max(1,tree_line-max(height[0],q[:,2].min())),0,1)
        _,near = cKDTree(p[:,:2]).query(p[:,:2],k=min(13,len(i)))
        hollow = np.clip((p[near,2].mean(1)-p[:,2])*.23,-.45,.45)
        scale *= (1-.64*high**3)
        keep &= rng.random(len(i))<.91+hollow-.81*high**3
    r = radius*scale
    for close,margin,boxes in barriers:
        gap = np.full(len(p),np.inf)
        for lo,hi in boxes:
            d = np.maximum(0,np.maximum(lo[:2]-p[:,:2],p[:,:2]-hi[:2]))
            gap = np.minimum(gap,np.linalg.norm(d,axis=1))
        keep &= gap<=margin if close else gap>margin+r
    if len(i) and (clumps or patch or path or trail or damp or shade):
        pitch = patch or (np.sqrt(1/density if density else total[-1]/count)*1.6 if clumps else None)
        wet = m.damp[i] if hasattr(m,"damp") else np.clip(.5-.12*p[:,2],0,1)
        chance = habitat(p,pitch,seed,trail,path,damp,wet,shade,1-np.clip(n[i]@sun,0,1) if shade else None,1 if patch else clumps)
        keep &= (rng.random(len(i)) if density is None else dice[:,4])<chance
    # At most one candidate per cell bounds the neighbour search even on a tiny surface.
    j = np.flatnonzero(keep)
    if len(j)>1 and radius>0:
        cell = np.floor(p[j,:2]/(radius*size[1])).astype(np.int64)
        j = j[np.unique(cell[:,0]*1000000007+cell[:,1],return_index=True)[1]]
        x,y = cKDTree(p[j,:2]).query_pairs(2*radius*size[1],output_type="ndarray").T
        a,b = j[x],j[y]
        overlap = np.linalg.norm(p[a,:2]-p[b,:2],axis=1)<r[a]+r[b]
        # Keep the first in each neighbourhood. Its losers no longer get to reject their neighbours.
        a,b = np.minimum(a,b)[overlap],np.maximum(a,b)[overlap]
        while len(a):
            first = np.ones(len(i),bool)
            first[b] = False
            keep[b[first[a]]] = False
            live = keep[a]&keep[b]
            a,b = a[live],b[live]
        j = j[keep[j]]
    turn = turns([0,0,1],rng.uniform(0,6.283,len(j)) if density is None else 6.283*dice[j,5])
    if radius and len(j)>1 and stand and stand.get("shelter",True) and "body" not in stand and any(l.get("reach") for l in stand.get("levels",[dict(reach=True)])):
        # Crowded crowns narrow and lean into the nearest gap.
        dist,near = cKDTree(p[j,:2]).query(p[j,:2],k=min(5,len(j)))
        force = np.clip(1-dist[:,1:]/(5*radius),0,1)
        turn[:,:2,2] += .12*(norm(p[j,None,:2]-p[j[near[:,1:]],:2])*force[:,:,None]).sum(1)
        turn[:,:,:2] *= (1-.23*force[:,:1])[:,:,None]
        turn[:,:,2] *= 1+.24*force[:,:1]
    if stand.get("fill") and trail:
        trampled = np.clip(1.34-distance_to(trail,p[j]),0,1)
        turn[:,2,2] -= .89*trampled
        turn[:,1,2] += trampled*.86
    # Where the ground begins to show it, the sward sinks in as much as it thins.
    if shown is not None: turn[:,:,2] *= np.sqrt(shown[i[j],None])
    if stand.get("body",{}).get("fractures"): p[j,2] -= .15*stand.get("height",3)*scale[j]
    if lean:
        axis = n[i[j]]
        turn = turns(np.cross([0,0,1],axis),lean*np.arccos(np.clip(axis[:,2],-1,1))) @ turn
    tint = rng.uniform(.68,1.14,(len(j),1)) if density is None else .68+.46*dice[j,6:7]
    if crop is not None: tint = tint*crop[j]
    roots = p[j]
    # Draw the same lottery on the original faces, then sink each root into the new bed.
    if soil is not None: roots[:,2] += soil.get("relief",0)*bed(roots,soil,eye,detail)*.92
    return roots,turn*scale[j,None,None],tint,j if density is None else (dice[j,0]*2**34).astype(np.int64)


def footprints(land,mesh,places):
    """The outline of each solid that touches the ground, in metres on this land."""
    from scipy.spatial import ConvexHull, QhullError
    plots = []
    points = mesh.positions
    if hasattr(mesh,"foundation"): points = np.column_stack((mesh.foundation,np.zeros(len(mesh.foundation))))
    for m in np.frombuffer(places,float).reshape(-1,3,4):
        p = points@m[:,:3].T+m[:,3]
        if not len(p): continue
        # A table may rest on its feet or a slab on the crown of a hill.
        bottom = p[p[:,2]<=p[:,2].min()+.001]
        feet = np.vstack((bottom.mean(0),p))
        sample,solid = sampler(land.axes,*feet[:,:2].T)
        z = sample(land.positions[:,2])
        if land.bottom is not None: solid &= (z>sample(land.bottom))&(p[:,2].max()>=sample(land.bottom))
        if not (solid&(feet[:,2]<=z+.001)).any(): continue
        try: hull = ConvexHull(p[:,:2])
        except QhullError: continue
        plots.append((tuple(p[:,:2].min(0)),tuple(p[:,:2].max(0)),hull.equations.tobytes()))
    return tuple(plots)


def places(o):
    """Where a thing or each of its copies stands, as rows of turn and position."""
    return np.array(o.records[:,:12].reshape(-1,3,4) if hasattr(o,"records") else np.column_stack((o.transform,o.position))[None],float)


def cast(scene,names,requests,shot,settled):
    """Each solid that stands still on the ground, with its places. Read whole before planting, whichever came first."""
    from .ways import carrier
    from .dynamics import SHAPES
    skip = {key for keys,_ in requests for key in keys}
    if shot:
        skip.update(k for keys,_ in shot.actions.values() for k in keys)
    else:
        skip.update(k for parts,_ in getattr(scene,"actions",{}).values() for k in parts)
    out = []
    for i,(key,o) in enumerate(zip(names,scene.objects)):
        if key in skip or i in skip or hasattr(o.mesh,"grove") or hasattr(o.mesh,"land"): continue
        if shot:
            if key in shot.crowds or carrier(shot,key).moves or key in shot.deeds: continue
            item = shot.data["objects"][key]
            if item["shape"] in SHAPES[1:] or item["shape"]=="sparks": continue
            if key in shot.models and shot.models[key].moving and item.get("clip")!="none": continue
        if getattr(o,"moving",settled is None) or "known" in vars(o) or hasattr(o.mesh,"smoke"): continue
        if "joints" in vars(o) and not getattr(o,"model",False) and not (shot and key in shot.models): continue
        m = places(o)
        if settled is not None: m = m[[(key,row.tobytes()) in settled for row in m]]
        if len(m): out.append((o.mesh,m.tobytes()))
    return out


def plots(land,position,inverse,cast,before=()):
    """What each of them covers. Whoever has not moved since the pose before keeps its answer."""
    out = []
    for i,(mesh,rows) in enumerate(cast):
        old = before[i] if i<len(before) else (None,)*3
        if old[0] is mesh and old[1]==rows and not mesh.positions.flags.writeable:
            out.append(old)
            continue
        m = np.frombuffer(rows).reshape(-1,3,4).copy()
        m[:,:,3] -= position
        out.append((mesh,rows,once(footprints,land,mesh,(inverse@m).tobytes())))
    return out


def automatic(name,o):
    return (name and not hasattr(o,"records") and getattr(o.material,"made",None) is not None and
            (getattr(o,"floor",False) or name in ("land","floor") or getattr(o,"studio_primitive",(None,))[0]=="terrain"))


def route(shot):
    """The active eye on both sides of every cut, the moment of each, and where a new view begins."""
    from .scene import pose
    data = shot.data
    times = set(np.linspace(0,data["duration"],2+int(2*data["duration"])))
    for cut in data.get("cuts",()):
        times.add(cut["at"])
        if cut["at"]: times.add(np.nextafter(cut["at"],0))
    for view in ("camera",*data.get("views",{})):
        key = "camera" if view=="camera" else "views."+view
        keys = data.get("tracks",{}).get(key+".eye",())
        stops = shot.flights[view].line.x if view in shot.flights else (t for t,_ in keys)
        times.update(t for t in stops if shot.interval(t)[0]==view)
    eyes,times = [],sorted(times)
    for t in times:
        view = shot.interval(t)[0]
        if view in shot.flights: eye = shot.flights[view](t)["eye"]
        else:
            p = pose(data,t)
            camera = p["camera"] if view=="camera" else p["views"][view]
            eye = shot.view_at(p,t,view=view)["eye"] if "on" in camera else camera["eye"]
        eyes.append(tuple(eye))
    starts = {cut["at"] for cut in data.get("cuts",())}
    return tuple(eyes),times,tuple(i for i,t in enumerate(times) if i and t in starts)


def rode(path,k):
    """The eyes of a shot as a land saw them that moves meanwhile. `path` has each eye and the places of the land then."""
    out = []
    for eye,rows in path:
        m = rows[min(k,len(rows)-1)]
        out.append(tuple(np.linalg.inv(m[:,:3])@np.subtract(eye,m[:,3])))
    return tuple(out)


def planted_on(group,turn,at,inverse,eyes):
    group.records = group.records.copy()
    place,normal = group.records[:,:24].reshape(-1,2,3,4).transpose(1,0,2,3)
    place[:] = turn@place
    place[:,:,3] += at
    normal[:,:,:3] = inverse.T@normal[:,:,:3]
    group.reach = group.reach*float(np.linalg.norm(turn,2))
    p,r = place[:,:,3],group.reach[:,None]
    group.low,group.high = (p-r).min(0),(p+r).max(0)
    group.nearest = distance(p+place[:,:,2]*group.mesh.rule[2].get("height",3)*.5,eyes)


def tyre_tracks(car,now,cache,shot,sample,out):
    """Keep complete intervals. Only the last one ends at the car seen through this shutter."""
    from .flatten import motion_ids
    key = car.rider
    slot = "tyres",key
    if slot not in cache:
        times = None
        if shot:
            keys = [t for track in shot.near(key).values() for t,_ in track]
            times = np.union1d(np.arange(0,shot.data["duration"],.125),keys)
        cache[slot] = times,[],[]
    times,history,tracks = cache[slot]
    n = int(times.searchsorted(now)) if times is not None else int(np.ceil(now*8))
    if n<=0: return tracks,0

    def join(before,here,out):
        if before is None or here is None: return
        a,i = before
        b,j = here
        if i is not j:
            if i is None or j is None or i.dtype.names!=j.dtype.names: return
            if not np.array_equal(i,j):
                _,left,right = np.intersect1d(i,j,assume_unique=True,return_indices=True)
                a,b = a[left],b[right]
        for p,q in zip(a,b):
            axis = np.subtract(q,p)
            if end:=np.linalg.norm(axis): out.append((p,norm(axis),end))

    while len(history)<n:
        t = times[len(history)] if times is not None else len(history)*.125
        frames = sample(t)
        own = frames.origin(key) if shot or key in frames.roots else None
        here = (own.T,motion_ids(own)) if own is not None else None
        if history: join(history[-1][0],here,tracks)
        history.append((here,len(tracks)))
    last,count = history[n-1]
    join(last,(car.records[:,3:12:4],motion_ids(car)),out)
    return tracks,count


def traces(scene,names,objects,cache,shot,sample):
    """The route up to this shutter. A footprint stays where the foot landed."""
    from .feet import steps
    from .ways import PLACED
    marks,finished,tracks = [],[],[]
    now,seen = scene.surface_time,set()
    for name,o in zip(names,objects):
        if name in seen: continue
        if name: seen.add(name)
        rows = None
        tracked = shot and any(f"objects.{name}.{k}" in shot.data.get("tracks",{}) for k in PLACED)
        if "steps" in vars(o): rows = o.steps(seconds=now)
        elif shot and name in shot.data["objects"] and (name not in shot.deeds or tracked): rows = steps(shot,name,now)
        prints = list(zip(getattr(o.mesh,"print_times",()),getattr(o.mesh,"prints",()))) if rows is None else [(t,p) for t,_,_,p in rows]
        if not prints: continue
        if sample and (name in getattr(scene,"riding",()) or rows and tracked):
            history = cache.setdefault(("foot",name),{})
            for t,p in prints:
                if t not in history: history[t] = sample(t).parent(name) if rows is None else sample(t).origin(name)
                marks.extend(history[t].point(p))
        else: marks.extend(p if rows is None else o.position+o.transform@p for _,p in prints)

    for i,(car,path) in enumerate(getattr(scene,"drivers",())):
        if sample and getattr(car,"rider",None):
            # A stationary car in a moving group leaves a trail too.
            route,count = tyre_tracks(car,scene.surface_time,cache,shot,sample,tracks)
        else:
            left = car.records[0,33]
            if left<=0 or len(path)<2: continue
            slot = "trail",i
            if slot not in cache or cache[slot][0] is not path:
                route = []
                for a,b in zip(path,path[1:]):
                    axis = np.subtract(b,a)
                    if end:=np.linalg.norm(axis): route.append((a,norm(axis),end))
                cache[slot] = path,route
            _,route = cache[slot]
            count = 0
            for a,axis,end in route:
                if left<end:
                    if left>0: tracks.append((a,axis,left))
                    break
                count += 1
                left -= end
        if count: finished.append((route,count))
    return marks,finished,tracks


def tyre_distance(p,track):
    a,axis,end = track
    q = p-a
    q -= np.clip(q@axis,0,end)[:,None]*axis
    side = .79*np.cross(axis,[0,0,1])
    return np.minimum(np.linalg.norm(q+side,axis=1),np.linalg.norm(q-side,axis=1))


def trampled(p,route,count,cache,slot):
    """Keep the nearest tyre per tuft. To go back, undo only the distances a segment shortened."""
    if slot not in cache or cache[slot][0] is not route or not np.array_equal(cache[slot][1],p):
        cache[slot] = route,p.copy(),np.full(len(p),.27),[]
    _,_,near,undo = cache[slot]
    while len(undo)>count:
        rows,old = undo.pop()
        near[rows] = old
    for track in route[len(undo):count]:
        d = tyre_distance(p,track)
        rows = np.flatnonzero(d<near)
        undo.append((rows,near[rows]))
        near[rows] = d[rows]
    return near


def cover(scene, names, requests, cache, eye=None, fov=45, pixels=None, shot=None, sample=None):
    from hashlib import blake2b
    from ashen_core.scene import Instance
    from .scene import Surface, bounds, corners
    from .schema import Problem
    from .swarm import Swarm
    from .ways import carrier
    labeled = [*names, *(getattr(o,"owner",None) for o in scene.objects[len(names):])]
    objects = list(scene.objects)
    extras = []
    stations = "cut_route" if shot and shot.data.get("cuts") else "route"
    def outlook():
        if stations not in cache:
            if not shot: return (tuple(eye),)
            cache[stations],_,cache["legs"] = route(shot)
        return cache[stations]
    def find(name):
        indices = [i for i,k in enumerate(labeled) if k and (k==name or k.startswith(name+"."))]
        if not indices: raise Problem("cover", f"Nothing called {name}. Give the name of an object")
        return indices
    weather = getattr(scene,"season",SEASONS["summer"])
    soil = {}
    work = [(keys,opts) for keys,opts in requests if "ground" in opts]
    explicit = {opts["on"] for _,opts in work}
    for name,o in zip(labeled,objects):
        made = getattr(o.material,"made",None)
        if hasattr(o.mesh,"grove"):
            if o.mesh.stream:
                water = copy(o)
                water.mesh,water.material = o.mesh.stream,Surface("#ffffff",made="rock",reflection=.9 if o.mesh.sea is not None else 0,transmission=.78)
                water.owner,water.part,water.casts_shadow = name,"water" if o.mesh.sea is not None else "river",False
                water._nature_tag = "water"
                water.known_as = f"{name}.{water.part}"  # the shutter matches land and water separately
                extras.append(water)
                scene.runs = getattr(scene,"runs",False) or o.mesh.runs
            if name in explicit or not any(o.mesh.plants): continue
            eyes = o.mesh.route or outlook()
            settled = None if shot else cache.get("settled",frozenset())
            still = cast(scene,names,requests,shot,settled)
            for k,placement in enumerate(places(o)):
                turn,at = placement[:,:3],placement[:,3]
                inverse = np.linalg.inv(turn)
                moved = at.any() or not np.array_equal(turn,np.eye(3))
                local = o.mesh.route or cache.get(("rode",name,k))
                if not local:
                    path = cache.get("paths",{}).get(name)
                    if shot and shot.data.get("tracks") and (where:=carrier(shot,name)).moves:
                        # Copies keep their places round the first.
                        near = np.linalg.inv(np.vstack((places(o)[0],[0,0,0,1])))@np.vstack((placement,[0,0,0,1]))
                        path = [(eye,[(np.column_stack(where(t))@near)]*(k+1)) for eye,t in zip(*route(shot)[:2])]
                    if path: local = cache["rode",name,k] = rode(path,k)
                    else: local = tuple(map(tuple,(eyes-at)@inverse.T)) if moved else eyes
                world = np.asarray(local)@turn.T+at if moved else eyes
                legs = () if o.mesh.route or len(local)!=len(eyes) else cache.get("legs",())
                here = o.mesh,placement.tobytes()
                last = cache.get(("grove",name,k),(None,)*5)
                stood = plots(o.mesh,at,inverse,still,last[2] if last[0] is here[0] and last[1]==here[1] else ())
                taken = tuple(p for *_,some in stood for p in some)
                if last[0] is not here[0] or last[1]!=here[1] or last[3]!=(local,taken): last = *here,stood,(local,taken),o.mesh.grove(local,taken,legs)
                else: last = *here,stood,*last[3:]
                cache["grove",name,k] = last
                for i,groups in enumerate(last[4]):
                    for group in map(copy,groups):
                        group.owner,group.part = name,"forest" if not i else f"underfoot.{i-1}"
                        if moved: planted_on(group,turn,at,inverse,world)
                        extras.append(group)
            continue
        if name not in explicit and automatic(name,o):
            layer = GROUNDS.get(made) if isinstance(made,str) else None
            if layer is None:
                layer = dict(made=made,relief=.004,pieces=[dict(plant=dict(GRAVEL,height=.003),density=13)])
            work.append(([],dict(on=name,ground=layer,auto=True,floor=getattr(o,"floor",False))))
    work.extend((keys,opts) for keys,opts in requests if "ground" not in opts)
    for keys,options in work:
        opts = dict(options)
        on = opts.pop("on")
        for field in ("slope","height","size"):
            if field in opts and opts[field][0]>opts[field][1]:
                raise Problem("cover."+field,"Give the lower limit first")
        base = find(on)[0]
        ground = objects[base]
        if "ground" in opts:
            spec = row(opts["ground"],GROUNDS)
            water = footprint(scene)
            town = getattr(ground.mesh,"country",None)
            if town:
                lo,hi,reserve,sea = town
                water = None if sea is None else sea*ground.transform[2,2]+ground.position[2]
                if cache.get(("town",on)) is not ground.mesh:
                    m = cache["town",on] = ground.mesh
                    land,blocks = copy(m),copy(m)
                    ids = m.corners.reshape(-1,3)
                    field = (ids[:,0]>=lo)&(ids[:,0]<hi)
                    land.positions,land.corners,land.reserve = m.positions[lo:hi],(ids[field]-lo).ravel(),reserve
                    blocks.corners = m.corners.copy()
                    blocks.corners.reshape(-1,3)[field] = 0
                    cache["split",on] = settle(land),settle(blocks)
                ground = copy(ground)
                ground.mesh,scene.objects[base].mesh = cache["split",on]
            from .lens import pitch
            if town:
                detail = spec.get("detail",1)*.001/pitch(fov,getattr(scene,"pixels",pixels or 720))
            else: detail = spec.get("detail",1)*np.sqrt((pixels or 720)/(1750*np.tan(np.radians(fov)/2)))
            if detail<=0: raise ValueError("Use positive ground detail, such as 1")
            anchor = outlook()
            from .matter import resolve
            layers = spec.get("layers",[spec])
            if not layers: raise ValueError("Give a ground layer, such as layers=[dict(made='earth')]")
            sun = norm(np.asarray(scene.sun.direction))
            for k,layer in enumerate(layers):
                name = f"{on}.layer{k}"
                seed = spec.get("seed",0)+31*k
                default = FARM["pieces"] if "fields" in layer else ()
                pieces = [dict(piece) for piece in layer.get("pieces",default)]
                if opts.get("auto"):
                    # A floor's own stones are its stuff's colour under its tint, and of many sizes. Grey and untinted
                    # ones showed as white specks.
                    from .matter import ROWS
                    stuff = ROWS.get(layer["made"],{}) if isinstance(layer["made"],str) else {}
                    pieces = [dict(size=[.35,1.35])|v for v in pieces]
                    for v in pieces:
                        if isinstance(v["plant"],dict) and v["plant"].get("color")==GRAVEL["color"]:
                            v["plant"] = dict(v["plant"],color=stuff.get("color",GRAVEL["color"]))
                if weather["fall"] and not weather["snow"]: pieces.append(dict(plant=LITTER,density=320*weather["fall"]))
                for piece in pieces:
                    if "shore" in piece:
                        piece["water"] = None
                        if water is None: raise ValueError("Add water for shore or give height in world metres")
                        piece["height"] = (np.asarray(piece.pop("shore"))+(water[0] if isinstance(water,tuple) else water)).tolist()
                layer = dict(layer,pieces=pieces,path=spec.get("path",layer.get("path")))
                light = tuple(sun) if "fields" in layer or any("shade" in v for v in pieces) else None
                signature = ground.mesh,ground.transform.tobytes(),ground.position.tobytes(),repr(layer),tuple(weather.items()),tuple(anchor),detail,seed,water,light
                if name not in cache or cache[name][0]!=signature:
                    cache[name] = signature,Instance(once(surface,ground.mesh,ground.transform,ground.position,layer,anchor,detail,weather,water,sun,seed),
                                                     soiled(layer,weather),np.zeros(3),np.eye(3),True)
                ground = copy(cache[name][1])
                ground.holds = 1-layer.get("drinks",spec.get("drinks",resolve(layer.get("made","earth"))["drinks"]))
                # At long range the two skins can share a depth. Keep the original for planting.
                if not k and not town and (opts.get("floor") or ground.mesh.skin_only): scene.objects[base] = Swarm(objects[base].mesh,[])
                if opts.get("auto"):
                    from dataclasses import replace
                    mat = objects[base].material
                    ground.material = replace(mat,top="snow") if weather["snow"] else mat
                soil[on] = layer
                ground.owner,ground.part = on,name[len(on)+1:]
                labeled.append(name)
                objects.append(ground)
                scene.objects.append(ground if k==len(layers)-1 else Swarm(ground.mesh,[]))
                scene.objects[-1].owner = on
                for j,piece in enumerate(pieces):
                    word = f"{name}.{j}"
                    settings = dict(on=name,water=water,density=1,detail=detail,eye=anchor,seed=seed+j,clumps=0,lean=1,trail=layer["path"],sun=light) | piece
                    if settings.get("rows") is True: settings["rows"] = layer.get("furrow",FARM["furrow"])
                    if "object" in settings:
                        o = copy(objects[find(settings.pop("object"))[0]])
                        o.position = np.zeros(3)
                    else:
                        o = copy(ground)
                        o.mesh,o.material = plant(settings.pop("plant","grass")),Surface(objects[base].material.color if opts.get("auto") else "#ffffff")
                    labeled.append(word)
                    objects.append(o)
                    scene.objects.append(o)
                    work.append(([word],settings))
            continue
        ids = [i for i,key in enumerate(labeled) if key in keys]
        if any(hasattr(objects[i],"records") for i in ids):
            raise Problem("cover","Give cover one thing or a group without copies")
        barriers = []
        for close in (False,True):
            near = opts.pop("near" if close else "away",{})
            if isinstance(near,str): near = [near]
            if not isinstance(near,dict): near = dict.fromkeys(near,5 if close else 0)
            if not close:
                near = {**{k:0 for k,o in zip(labeled,objects) if k and k!=on and k.split(".")[-1] in ("road","roads","water")
                           and not (scene.reflection_z is not None and o.material.reflection)},**near}
            for k,margin in near.items():
                boxes = []
                for i in find(k):
                    obj = scene.objects[i]
                    if hasattr(obj,"records"):
                        feet = obj.records[:,3:12:4]
                        boxes.extend(zip(feet,feet))
                    else: boxes.append(bounds(obj))
                barriers.append((close,margin,boxes))
        low,high = opts.get("height",(-1e9,1e9))
        water = opts.pop("water",footprint(scene))
        if isinstance(water,tuple): opts["channel"] = water
        elif water is not None: low = max(low,water+.001)
        opts["height"] = low,high
        radius = 0
        if on in soil: opts["trail"] = soil[on].get("path")
        if len(ids)==1 and hasattr(objects[ids[0]].mesh,"rule"): opts["stand"] = objects[ids[0]].mesh.rule[2]
        for i in ([] if "density" in opts else ids):
            o = objects[i]
            if hasattr(o.mesh,"rule"):
                key_,seed,spec = o.mesh.rule
                meshes = every(grown,[(key_,seed+k) for k in range(8)])
                if not o.transform[:2,2].any() and not opts.get("lean"):
                    width = max(m.radius for m in meshes)
                    # Crowns interlace. Leave elbow room at the trunk, not at the furthest leaf.
                    width *= spec.get("spacing",1 if "body" in spec or "levels" in spec else .4)
                    radius = max(radius,width*np.linalg.norm(o.transform[:2,:2],2)+np.linalg.norm(o.position[:2]))
                    continue
            else: meshes = [o.mesh]
            box = np.vstack([corners(m) for m in meshes]) @ o.transform.T+o.position
            radius = max(radius,np.linalg.norm(box if opts.get("lean") else box[:,:2],axis=1).max())
        key,source = tuple(keys),ground.mesh
        if source.positions.flags.writeable:
            digest = blake2b(digest_size=16)
            for a in (source.positions,getattr(source,"corners",())): digest.update(np.ascontiguousarray(a))
            source = digest.digest()
        signature = source,ground.position.tobytes(),ground.transform.tobytes(),repr((barriers,opts,radius,soil.get(on)))
        if key not in cache or cache[key][0]!=signature:
            sites = scatter(ground,barriers,radius,soil=soil.get(on),**opts)
            cache[key] = signature,sites,{}
        _,(p,turn,tint,j),saved = cache[key]
        for i in ids:
            o = objects[i]
            state = id(o.mesh),o.position.tobytes(),o.transform.tobytes(),o.material,o.casts_shadow,getattr(o,"traced",True)
            if i in saved and state==saved[i][0]: many = copy(saved[i][1])
            elif not len(j): many = Swarm(o.mesh,[])
            else:
                many = Swarm.of(o,turn,p)
                many.records[:,24:27] *= tint
                many.ids,many.view = j,{}
                if stations in cache and hasattr(o.mesh,"rule"):
                    h = o.mesh.rule[2].get("height",3)
                    many.nearest = distance(many.records[:,3:12:4]+many.records[:,2:12:4]*h*.5,cache[stations])
                    if "density" in opts: many.broad = ranks(o.mesh.rule[2],opts,many.nearest/opts["detail"],j)
                saved[i] = state,many
            if hasattr(o,"studio_primitive"): many.studio_primitive = o.studio_primitive
            many.owner,many.covered = labeled[i],True
            if "density" in opts:
                many.owner,_,part = labeled[i].rpartition(".layer")
                many.part = "layer"+part
            scene.objects[i] = many
    scene.objects.extend(extras)
    marks,finished,tracks = traces(scene,labeled,objects,cache,shot,sample)
    if marks or finished or tracks:
        from scipy.spatial import cKDTree
        feet = cKDTree(marks) if marks else None
        for j,o in enumerate(scene.objects):
            if not hasattr(o,"records") or not hasattr(o.mesh,"rule") or not o.mesh.rule[2].get("fill"): continue
            p = o.records[:,3:12:4]
            d = feet.query(p,distance_upper_bound=.27)[0] if feet else np.full(o.count,np.inf)
            for i,(way,count) in enumerate(finished):
                d = np.minimum(d,trampled(p,way,count,cache,("ruts",j,i)))
            for track in tracks: d = np.minimum(d,tyre_distance(p,track))
            if not (d<.27).any(): continue
            part = scene.objects[j] = copy(o)
            part.records,part.view = o.records.copy(),{}
            bend = np.clip((.27-d)*7,0,1)*part.records[:,10]
            part.records[:,10] -= .9*bend
            part.records[:,6] -= .87*bend


@lru_cache(maxsize=16)
def reduced(points, indices, want):
    """Keep a mesh's paint and normals. Only the order of corners changes, shared by all copies."""
    from .lighter import thin
    p = np.frombuffer(points,"f4").reshape(-1,3)
    if indices is None:                         # s.mesh expands faces. Join shared edges again before thinning.
        p,first,f = np.unique(p,axis=0,return_index=True,return_inverse=True)
        face = first[thin(p,f,want)]
    else:
        face = thin(p,np.frombuffer(indices,"u4"),want)
    order = np.asarray(face.ravel(),"u4")
    order.flags.writeable = False
    return order


@lasting
def stand(rule):
    """4**k plants round one foot, each the few triangles it has from afar, for where a plant is only some dots high."""
    from .swarm import turns
    key,seed,k,pitch = rule
    tree = once(grown,(key,seed))
    count,rng = 4**k,np.random.default_rng(seed+k)
    # The further off, the fewer and the broader the fans of a crown. Its stem is the last to come and the first to go.
    if tree.cuts[0]:
        few = 1 if k<3 else 2 if k<4 else 4
        ids = tree.corners[:3*(tree.cuts[0]-6*(k>1))].reshape(-1,6)[::few]
        broad = few**.4
    else:
        # Low growth is seen along the ground, blade behind blade. A few broad ones close the view.
        ids = tree.corners[:3*sum(tree.cuts)].reshape(-1,3)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        size = len(tree.positions)
        blade = connected_components(coo_matrix((np.ones(2*len(ids)),(ids[:,[0,1]].ravel(),ids[:,[1,2]].ravel())),shape=(size,size)))[1]
        ids,whole = ids[np.isin(blade[ids[:,0]],(own:=np.unique(blade[ids[:,0]]))[::1 if k<2 else 2])],k<2
        count = min(count,(4,14,20,24)[min(k,4)-1])
        if not whole:   # From root to tip in one.
            tips = []
            for b in own[::2]:
                v = np.flatnonzero(blade==b)
                foot = v[np.argsort(tree.positions[v,2])[:2]]
                tips.append([*foot,v[np.linalg.norm(tree.positions[v]-tree.positions[foot].mean(0),axis=1).argmax()]])
            ids = np.array(tips)
        broad = 2**(.8*k)
    used,ids = np.unique(ids,return_inverse=True)
    p,n,f = tree.positions[used],tree.normals[used],tree.surface[used]
    if tree.cuts[0]: p = p*[broad,broad,1]
    elif not whole:     # A blade grows broader about its own middle, not further from the tuft.
        a,b = ids.reshape(-1,3)[:,:2].T
        side = norm((p[b]-p[a])*[1,1,0])*np.minimum(.03*2**k,np.linalg.norm(p[b]-p[a],axis=1,keepdims=True)*broad)*.5
        p[a],p[b] = p[a]-side,p[b]+side
    turn = turns([0,0,1],rng.uniform(0,6.283,count))
    size = rng.uniform(.62,1.26,(count,1,1))
    way,out = rng.uniform(0,6.283,count),.95*pitch*2**k*rng.random(count)**.62
    foot = np.stack((out*np.cos(way),out*np.sin(way),0*out),1)[:,None]
    tint = rng.uniform(.72,1.24,(count,1,1))
    # Then the same stand again and again, a quarter of the crowns twice as broad, for where one is no larger than a dot.
    parts,tiers,corners,first,wide = [],[0],[],0,1
    while True:
        dyed = np.repeat(f[None],count,0)
        dyed[:,:,:3] *= tint[:count]
        parts.append(((p*[wide,wide,1]@turn[:count].transpose(0,2,1)*size[:count]+foot[:count]).reshape(-1,3),
                      (n@turn[:count].transpose(0,2,1)).reshape(-1,3),dyed.reshape(-1,6)))
        corners.append((first+ids.ravel()+len(used)*np.arange(count)[:,None]).ravel())
        first,wide = first+len(used)*count,2*wide
        tiers.append(tiers[-1]+len(corners[-1])//3)
        if not tree.cuts[0] or count<64: break
        count //= 4
    mesh = Figure(*(np.concatenate(q).astype("f4") for q in zip(*parts)),np.concatenate(corners).astype("u4"))
    mesh.rule,mesh.cuts,mesh.tiers,mesh.attachments = tree.rule,(tiers[-1],0,0,0),tiers,[]
    return settle(mesh)


@lru_cache(maxsize=4)
def rind(mesh,eye,reach):
    """Keep the extra triangles inside the wood cut, so a gust still moves the whole branch."""
    from .matter import displacement,recipes
    a,b,c,f = mesh.cuts
    ids = mesh.corners.reshape(-1,3)
    wood = ids[a+b:a+b+c]
    stem = mesh.surface[wood[:,0],5]>=32
    if not stem.any(): return mesh
    tri = wood[stem]
    v = np.concatenate([x[tri] for x in (mesh.positions,mesh.normals,mesh.surface)],2)
    def pitch(mid):
        return np.maximum(.005,.058*reach*(distance(mid,eye)/reach)**3)
    q = divide(v,pitch)
    p,n,coat = q[:,:3],norm(q[:,3:6]),q[:,6:]
    fade = np.clip(2-2*distance(p,eye)/reach,0,1)
    near = fade>0
    if not near.any(): return mesh
    d = recipes[round(coat[0,5])-32][0]
    # Cut and wrapped as the shader does it.
    units = np.floor(coat[near,3]/8)
    turn = coat[near,3]-8*units-.5
    at = np.stack((turn*units*.002,coat[near,4]),1)
    seam = np.clip((turn-5.65)/.6332,0,1)
    seam = seam*seam*(3-2*seam)
    h = displacement(d,at)*(1-seam)+displacement(d,at-np.stack((units*.012566,0*units),1))*seam
    p[near] += n[near]*(np.clip(h,-.009,.009)*fade[near])[:,None]
    m = copy(mesh)
    m.positions,m.normals,m.surface = (np.vstack((x,y)) for x,y in zip((mesh.positions,mesh.normals,mesh.surface),(p,n,coat)))
    extra = np.arange(len(q),dtype="u4")+len(mesh.positions)
    m.corners = np.concatenate((ids[:a+b].ravel(),wood[~stem].ravel(),extra,ids[a+b+c:].ravel()))
    m.cuts = a,b,c+len(q)//3-len(tri),f
    return settle(m)


def _visible(p, reach, sides, flat, extra):
    """Release the per-plane distances before grouping the visible copies."""
    edge = p @ sides[:,:3].T+sides[:,3]
    limit = -2*reach[:,None]
    keep = (edge > limit).all(1)
    if flat is not None:
        below = edge+2*(flat-p[:,2:])*sides[:,2]
        keep |= (below > limit).all(1)
        if extra: edge = np.maximum(edge,below)
    if extra:
        keep |= (edge > limit-np.minimum(9,.67*reach[:,None])).all(1)
    return keep


def seen(scene, camera, aspect, height):
    """Keep a margin for shadows. Only trees that can be seen need their finest leaves."""
    from .flatten import mirror
    from .swarm import Swarm
    originals = {getattr(o,"owner",None) or getattr(o,"known_as",None):o for o in scene.objects}
    view = camera.matrix(aspect)
    sides = np.array([view[3]+s*view[k] for k in (0,1) for s in (1,-1)])
    sides /= np.linalg.norm(sides[:,:3],axis=1,keepdims=True)
    from .lens import pitch
    lens = 1/pitch(camera.fov,height/getattr(camera,"box",(0,0,1,1))[3])
    known,flat = {},mirror(scene,camera.eye)
    for i,o in enumerate(list(scene.objects)):
        plant = hasattr(o.mesh,"rule")
        if not plant and not getattr(o,"covered",False): continue
        # Its place in the scene moves when a sign or a car goes out of sight. A name goes by what it belongs to.
        own = getattr(o,"known_as",None) or getattr(o,"owner",None) or ""
        known[own] = nth = known.get(own,-1)+1
        if not hasattr(o,"records"):
            single,o = o,Swarm.of(o,np.eye(3)[None],np.zeros((1,3)))
            o.owner = getattr(single,"owner",None)
            if (route:=getattr(scene,"plant_eyes",None)) and not isinstance(o.mesh.rule[2],Planting):
                o.nearest = distance(o.records[:,3:12:4]+o.records[:,2:12:4]*o.mesh.rule[2].get("height",3)*.5,route)
        if not o.count: continue
        p = o.records[:,3:12:4]
        extra = plant and hasattr(o,"view")  # A little more than is seen, so the table of copies often stays as it is.
        keep = _visible(p,o.reach,sides,flat,extra)
        if extra:
            if o.mesh.cuts[0] and hasattr(o,"nearest"):
                there = getattr(scene,"settled",camera)
                scene.wood = tuple(there.eye),tuple(there.target),there.fov
            old = o.view.get("keep")
            if old is not None and np.array_equal(old,keep): keep = old
            o.view["keep"] = keep
        # Group visible copies once, by growth form or by mesh detail.
        mesh,weather = o.mesh,getattr(scene,"season",None)
        # With fixed sites and lens the vertex stage alone stirs the wood.
        reuse = plant and getattr(o,"covered",False) and hasattr(o,"nearest") and not mesh.attachments
        if reuse:
            stamp = i,own,nth,lens,weather,tuple(getattr(scene,"wind",()))
            if old is keep and o.view.get("stamp")==stamp:
                scene.objects[i],more = o.view["batch"]
                scene.objects.extend(more)
                continue
            start = len(scene.objects)
        if plant:
            key_,seed,spec = mesh.rule
            ids = o.ids if o.ids is not None else np.arange(o.count)
            copies = isinstance(spec,Planting) and not getattr(o,"covered",False)
            if copies and len(spec.order)==o.count: ids = np.asarray(spec.order)
            if weather: key_ = json.dumps(dict(spec,weather=weather))
            many = o.count>1 or copies
            broad,close = getattr(o,"broad",None) or (None,0)
            variants = 1+broad.max() if broad is not None else 8 if (many or o.ids is not None) and not spec.get("fill") else 1
            crowd = getattr(o,"stand",0)
            # Prepare only occupied forms, but keep empty batches in their original draw slots.
            if variants == 1:
                picks = [np.flatnonzero(keep)]
            else:
                form = ids%variants if broad is None else broad
                picks = [np.flatnonzero(keep & (form==j)) for j in range(variants)]
                del form
            visible = [j for j,pick in enumerate(picks) if len(pick)]
            each = [(key_,seed+j) if broad is None else (sward(key_,j,close),seed) for j in range(variants)]
            every(grown,[each[j] for j in visible if j or weather])
            if crowd: every(stand,[(key_,seed+j,crowd,o.pitch) for j in visible])
        else:
            trim = 384<triangle_count(mesh)<=50000 and not any(hasattr(mesh,k) for k in ("seen","skin","bones","smoke","alive"))
            if not trim and not hasattr(mesh,"seen"):
                scene.objects[i] = part = o.subset(keep)
                part.known_as = f"cover.{own}.{nth}.0"
                continue
            variants = 3
            dots = lens*o.reach/np.maximum(.001,np.linalg.norm(p-camera.eye,axis=1))
            form = np.searchsorted([-261,-57],-dots)
        for j in range(variants):
            pick = picks[j] if plant else np.flatnonzero(keep & (form==j))
            part = o.subset(pick)
            part.known_as = f"{'plant' if plant else 'cover'}.{own}.{nth}.{j}"
            if reuse: del part.view
            if j: scene.objects.append(part)
            else: scene.objects[i] = part
            if not plant:
                if trim and j and part.count:
                    indices = np.asarray(mesh.corners,"u4").tobytes() if hasattr(mesh,"corners") else None
                    order = reduced(np.asarray(mesh.positions,"f4").tobytes(),indices,360 if j==1 else 84)
                    if len(order):
                        part.mesh = copy(mesh)
                        part.mesh.corners = order
                continue
            if not part.count: continue
            if crowd: part.mesh = once(stand,(key_,seed+j,crowd,o.pitch))
            elif j or weather: part.mesh = growing(once(grown,each[j]),getattr(o.mesh,"age",1))
            mesh,r,h = part.mesh,part.records,spec.get("height",3)
            d = o.nearest[pick] if hasattr(o,"nearest") else np.linalg.norm(r[:,3:12:4]+r[:,2:12:4]*h*.5-camera.eye,axis=1)
            dots = lens*(h*np.linalg.norm(r[:,2:12:4],axis=1))/np.maximum(.001,d)
            if not many and not getattr(o,"covered",False) and mesh.cuts[2] and not spec.get("fill"):
                turn = r[0,:12].reshape(3,4)
                reach = 2**round(np.log2(.003*lens))
                eye = (camera.eye-turn[:,3])@turn[:,:3]/np.maximum(1e-12,(turn[:,:3]**2).sum(0))
                if np.linalg.norm(eye[:2])<reach+h*spec.get("trunk",.023) and -reach<eye[2]<h+reach:
                    mesh = part.mesh = rind(mesh,tuple(np.round(eye*4/reach)*reach/4),reach)
            distant,far,wood,fine = mesh.cuts
            r[:,28:31] = weather["wet"] if weather else 0,0,-22
            r[:,32:34] = (0,0) if "body" in spec else getattr(scene,"wind",(0,0))
            if crowd:
                tier = np.clip(np.log2(2.6/np.maximum(1e-3,dots)),0,len(mesh.tiers)-2).astype(int)
                r[:,29],r[:,34],r[:,35] = np.take(mesh.tiers,tier),h,np.take(mesh.tiers,tier+1)
                part = part.subset(np.argsort(tier,kind="stable"))
                part.drawn = int((part.records[:,35]-part.records[:,29]).sum())
                scene.objects[-1 if j else i] = part
                continue
            age = max(.0001,getattr(mesh,"age",1))
            r[:,34:36] = h*age**.75,far+wood+fine
            # A whole shoot changes hands together. Neighbours sharing the same cut draw in one batch.
            if broad is not None: pass
            elif spec.get("fill"):
                fraction = np.exp2(np.minimum(0,np.ceil(np.log2(np.maximum(.09,dots/97)))))
                r[:,35] = 2*np.ceil(wood*.5*fraction)
                r[:,:12].reshape(-1,3,4)[:,:,:2] /= np.sqrt(fraction)[:,None,None]
            if far or distant:
                gather = np.clip(np.floor((dots-32)/7)/8,0,1) if distant else 1
                # A lone tree has every leaf of its own from where one is a few dots long. Among many, cards do for longer.
                size = spec.get("leaf_size",.03)
                near = (dots*size-2)/.7 if not many and distant and not spec.get("evergreen") else (dots*max(.015,size)-6.4)/.9 if distant else (dots-6)/5
                unfold = np.clip(np.floor(near)/10,0,1)
                r[:,29] = 2*np.floor((gather*max(0,distant-6)+unfold*(far+min(6,distant)))*.5)
                r[:,35] = distant+2*np.ceil((far*gather**2+wood*(gather==1)+fine*unfold**2)*.5)
                if distant and spec.get("bare") and many:
                    bare = (ids[pick]*.61803399)%1<spec["bare"]
                    r[bare,29],r[bare,35] = distant-6,distant
                    bare &= dots>180
                    r[bare,29],r[bare,35] = distant+far,distant+far+wood
            if hasattr(o,"nearest") and (far or spec.get("fill")):
                part = part.subset(np.argsort(r[:,35],kind="stable"))
                r = part.records
                scene.objects[-1 if j else i] = part
            for name,points,size in mesh.attachments:
                if name not in originals: raise ValueError(f"Place an object called {name} for the organ")
                turn = r[:,:12].reshape(-1,3,4)
                points = points*[age**1.23,age**1.23,age**.75]
                pos = points @ turn[:,:,:3].transpose(0,2,1)+turn[:,None,:,3]
                # An attached object has its own shader. Carry its origin with the stem as in breeze().
                wind,t = r[0,32:34],scene.surface_time
                if wind.any():
                    rise = np.clip(points[:,2]/r[0,34],0,1)
                    sail = .027+.018*np.sin(pos[:,:,:2]@[.28,.17]-1.7*t)+.006*np.sin(pos@[.92,.41,1.4]-3.4*t)
                    sway = r[:,34,None]*np.linalg.norm(turn[:,:,2],axis=1)[:,None]*rise**2*sail
                    pos[:,:,:2] += sway[:,:,None]*wind/(3+np.linalg.norm(wind))
                fruit = copy(originals[name])
                fruit.position = np.zeros(3)
                bunch = Swarm.of(fruit,np.repeat(turn[:,:,:3]*(size*age),len(points),0),pos.reshape(-1,3))
                bunch.owner = name
                scene.objects.append(bunch)
            part.drawn = int(np.sum(r[:,35]-r[:,29],dtype=float))
        if plant: del picks
        if reuse: o.view["stamp"],o.view["batch"] = stamp,(scene.objects[i],scene.objects[start:])
