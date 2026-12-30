"""A small piece, its size in metres and how it lies."""
from pathlib import Path
import numpy as np
import json,re

from .once import Agreed,hangs,once,shelf,stamp

FILE = Path(__file__).with_suffix(".npz")


def learn(rgb,h,r):
    """Store ranks in the colour's own axes. A small pixel needs the inverse curve.
    A large one needs its average over the variance lost to filtering."""
    from scipy.special import ndtri
    from scipy.ndimage import gaussian_filter1d
    c = rgb.reshape(-1,3)**2.2
    mu = c.mean(0)
    axes = np.linalg.eigh(np.cov(c.T))[1]
    values = np.column_stack(((c-mu)@axes,h.ravel(),r.ravel()))
    table = np.zeros((19,64,4),'f2')
    table[18,:3,:3],table[18,3,:3] = axes.T,mu
    fields = []
    for i,v in enumerate(values.T):
        # Ties take the middle rank, even on a piece with just two inks.
        s,back,count = np.unique(v,return_inverse=True,return_counts=True)
        ranks = ndtri((np.cumsum(count)-.5*count)/len(c))
        g = ranks[back].reshape(256,256)
        fields.append(np.clip(np.rint(g*10+31.5),0,63).astype('u1'))
        curve = np.interp(np.linspace(-6,6,241),ranks,s)
        for level in range(9):
            width = np.sqrt(max(0,1-g.var()))*20
            wide = gaussian_filter1d(curve,width) if width>.01 else curve
            table[9*(i//4)+level,:,i%4] = np.interp(np.arange(64)*2+57,np.arange(241),wide)
            if level<8: g = g.reshape(len(g)//2,2,-1,2).mean((1,3))
    return np.stack(fields),table


def photograph(path):
    from PIL import Image,ImageOps
    from scipy.ndimage import gaussian_filter
    with Image.open(path) as im:
        c = np.asarray(ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"),(256,256)),float)/255
    l = c @ [.21,.72,.07]
    c *= ((l.mean()+.4)/(gaussian_filter(l,64)+.4))[:,:,None]
    # Remove the jump across each edge without mirroring the entire picture.
    for a in (c,c.swapaxes(0,1)):
        jump = .5*(a[0]-a[-1])*np.linspace(1,0,15)[:,None,None]**2
        a[:15] -= jump
        a[:-16:-1] += jump
    l = c.mean(2)
    h = .002*(l-l.mean())/max(.05,l.std())
    return learn(np.clip(c[::-1],0,1),h[::-1],.85-.28*l[::-1])


def row(piece="split",across=1,color=None,lay="free",**fields):
    return dict(piece=piece,across=across,lay=lay,**({"color":color} if color else {}),**({"dense":1} if "cells" in fields else {})|fields)


# The first rows have short addresses in building and figure meshes.
ROWS = dict(
    rock=row("bed",4,"#917e68","along",relief=2.8,range=1,cracks=.32),
    stone=row("split",.75,"#aca08a","laid",unit=[.59,.275],joint=.015,contrast=.49,stain=.57),
    earth=row("soil",1.2,"#704b31",relief=2,drinks=.25), sand=row("sand",.65,"#dcb784",relief=.45,drinks=1),
    grass=row("litter",1.4,"#607136",drinks=1), moss=row("litter",.45,"#54602b",relief=2,drinks=1,cells=[.5,2],deep=-.3),
    snow=row("snow",2.5,"#ecf2fb",roughness=.79,drinks=1), ice=row("split",1.2,"#82b4cc",roughness=.16,relief=.25),
    bark=row("furrow",.58,"#694834","along",relief=4,cracks=.46,drinks=.5),
    wood=row("grain",.47,"#b37a4d","laid",unit=[2.7,.15],joint=.003,roughness=.43,mortar="#362418",drinks=.3,cells=[.12,3],dense=.3,deep=.04),
    leaf=row("grain",.12,"#4b7827","along",angle=90,through=.42),
    brick=row("fired",.31,"#ac573c","laid",unit=[.225,.075],joint=.011,relief=.51,mortar="#c7bda7",stain=.64,drinks=.3,cells=[.7,.8],dense=.08,deep=.3),
    concrete=row("cast",.92,"#999589",relief=3,peel=.73,stain=.51,cells=[1.8,1.8],dense=.03,deep=.6), plaster=row("cast",.65,"#e4d5ba",contrast=.64,relief=2.5,peel=.92,stain=.62,cells=[.5,.5],dense=.5,deep=-.08),
    rust=row("oxide",.38,"#91421d",contrast=.42,roughness=.9,relief=1.6), paint=row("oxide",.85,"#39757c",roughness=.31,contrast=.18,metal=.32,rust=.3),
    cloth=row("weave",.16,"#8e3431",drinks=1,cells=[.1,4],deep=-.03,stray=90), leather=row("hide",.3,cells=[.9,1.1],deep=-.045), skin=row("hide",.09,"#c48b72",contrast=.28,cells=[.1,.12],dense=.15,deep=.04),
    scales=row("hide",1.9,"#35675b",cracks=.7), lava=row(color="#302421",colors=["#302421","#190f09","#692913","#ff6b17"],glow=6,cracks=.88),
    beech=row("smooth",.58,"#857e72","along",contrast=.46,relief=.32), birch=row("bed",.53,"#dddbca","along",contrast=.46,cracks=.48,peel=.46,relief=1.6),
    pine=row("furrow",.58,"#775340","along",relief=4,cracks=.5), litter=row("litter",1.4,drinks=1),
    granite=row("sand",.12,"#807974",crystal=.0036,roughness=.62,contrast=.52,relief=.52),
    basalt=row("split",2,"#464342",range=1,cracks=.52,relief=2.5),
    sandstone=row("bed",3,"#be8759","along",range=1,relief=2,drinks=.3),
    limestone=row("bed",1.8,"#c7bca4","along",range=1,relief=2,contrast=.65),
    copper=row("oxide",.36,"#a75930",contrast=.45,roughness=.32,metal=.92,patina=.73,cells=[.05,8],dense=.2,deep=.0008),
    weave=row("weave",.18,"#c5ac8a",through=.18,roughness=.88,drinks=1,cells=[.1,4],deep=-.03,stray=90),
    peach=row("hide",.064,"#e88944",contrast=.35,relief=.15,through=.37,roughness=.87),
    wax=row("smooth",.17,"#ffc275",relief=.08,through=.58,roughness=.32,contrast=.13),
    clay=row("cast",.27,"#a15437",relief=.32,wet=.86),
    frost=row("snow",.09,"#deeffb",crystal=.001,roughness=.42,through=.22),
    oil=row("smooth",.43,"#403622",relief=.014,roughness=.08,contrast=.28),
    # Colour, roughness and the spread of light and dark are measured from photographs where there are any.
    asphalt=row("sand",.3,"#55534f",crystal=.005,roughness=.74,contrast=2.4,relief=.6,stain=.3,also="tarmac asfalt bitumen road pavement blacktop"),
    gravel=row("split",.3,"#8d897e","heap",unit=[.03,.024],joint=.0032,round=.95,roughness=.8,mortar="#4a453c",grout="earth",also="grit rubble ballast chippings"),
    marble=row("smooth",1.2,colors=["#e9e6df","#cbc9c5","#777c84"],veins=.55,contrast=.2,roughness=.14,relief=.03,cells=[.9,1.1],also="alabaster onyx quartz"),
    slate=row("bed",1.2,"#535759","along",roughness=.5,contrast=.6,relief=1.1,cracks=.22,also="shale flagstone schist"),
    mud=row("soil",1.6,"#4f3b2c",roughness=.6,wet=.45,contrast=.6,relief=2.5,drinks=.6,also="clay_soil muck mire swamp"),
    terracotta=row("fired",.2,"#b0603c",roughness=.82,contrast=.24,relief=.25,drinks=.6,cells=[.3,.4],dense=.08,deep=.1,also="earthenware pottery ceramic pot"),
    tile=row("smooth",1,"#dcd8cf","laid",unit=[.2,.2],joint=.004,shift=0,mortar="#9b968c",roughness=.14,contrast=.05,relief=.04,also="porcelain mosaic"),
    chalk=row("cast",.4,"#eeebe2",roughness=.95,contrast=.35,relief=.8,drinks=1,also="gypsum powder"),
    steel=row("grain",.6,"#b4b8bc",metal=1,roughness=.3,contrast=.1,relief=.02,cells=[.2,40],dense=.9,deep=.02,also="metal stainless titanium nickel"),
    iron=row("cast",.4,"#6a645e",metal=.85,roughness=.55,contrast=.6,relief=.4,rust=.12,cells=[.5,.5],dense=.15,deep=.06,also="wrought pewter lead tin"),
    gold=row("smooth",.3,"#ffd36b",metal=1,roughness=.2,contrast=.06,relief=.03,cells=[.05,8],dense=.15,deep=.0006,also="golden gilt"),
    brass=row("smooth",.3,"#d9b465",metal=1,roughness=.3,contrast=.12,relief=.03,cells=[.05,8],dense=.2,deep=.0008,also="bronze"),
    aluminium=row("sand",.3,"#d2d5d8",metal=1,roughness=.45,contrast=.5,relief=.02,cells=[.14,.14],deep=.008,also="aluminum alloy zinc silver"),
    chrome=row("smooth",.3,"#e9edf0",metal=1,roughness=.04,contrast=0,relief=0,also="mirror polished_metal"),
    plastic=row("smooth",.5,"#c8ccd0",roughness=.34,contrast=.02,relief=.01,also="acrylic vinyl resin nylon polymer"),
    rubber=row("cast",.12,"#262626",roughness=.82,contrast=.4,relief=.2,also="tyre tire foam neoprene silicone"),
    paper=row("cast",.06,"#ece8de",roughness=.92,contrast=.2,relief=.1,through=.25,drinks=1,cells=[.08,1],dense=.6,deep=-.02,also="cardboard card parchment book"),
    linen=row("weave",.14,"#c6bca6",roughness=.9,contrast=1.4,through=.08,drinks=1,cells=[.12,5],deep=-.035,stray=90,also="cotton canvas burlap hessian sacking flax"),
    wool=row("weave",.22,"#a39a8c",roughness=1,contrast=2.4,relief=2,drinks=1,cells=[.16,5],deep=-.05,stray=67,also="felt knit fleece tweed carpet rug"),
    velvet=row("sand",.05,"#5a1730",roughness=.97,contrast=1.6,relief=.3,drinks=1,cells=[.06,.1],deep=-.03,also="suede plush"),
    silk=row("weave",.05,"#b8324a",roughness=.28,contrast=.4,relief=.1,through=.12,cells=[.06,8],deep=-.008,stray=90,also="satin chiffon"),
    denim=row("weave",.09,"#4a5e7e",roughness=.85,contrast=3.5,angle=45,drinks=1,cells=[.1,4],deep=-.03,stray=90,also="jeans twill"),
    bamboo=row("grain",.47,"#c8a45c","laid",unit=[1.7,.055],joint=.001,round=1,shift=.37,roughness=.35,contrast=.8,mortar="#4a3719",drinks=.2,cells=[.1,8],dense=.4,deep=.02,also="cane rattan wicker"),
    oak=row("grain",.47,"#a47c52","laid",unit=[2.2,.12],joint=.002,roughness=.45,contrast=1.15,mortar="#3b2a1c",drinks=.3,cells=[.26,6],dense=.25,deep=.14,also="timber planks parquet ash_wood"),
    walnut=row("grain",.47,"#5b3c28","laid",unit=[2.4,.14],joint=.002,roughness=.36,contrast=1.6,mortar="#23160e",drinks=.3,cells=[.2,5],dense=.25,deep=.07,also="mahogany teak ebony rosewood"),
    straw=row("grain",.4,"#c5a257",roughness=.65,cracks=.4,contrast=2.6,relief=5,drinks=.8,cells=[.1,10],dense=.5,deep=.02,also="thatch hay reed"),
    pebbles=row("smooth",.25,"#9b9488","heap",unit=[.06,.05],joint=.001,round=.9,roughness=.42,contrast=.7,mortar="#5b5345",grout="sand",also="shingle riverbed"),
    cobble=row("split",.6,"#86827a","heap",unit=[.15,.13],joint=.008,round=.55,roughness=.62,contrast=.6,mortar="#4d463a",grout="earth",also="cobbles cobblestone setts"),
    logs=row("grain",.9,"#8d6a49","laid",unit=[5,.24],joint=.01,round=.9,shift=.4,contrast=1.7,cracks=.35,mortar="#3a2c1d",drinks=.4,cells=[.3,8],dense=.3,deep=.1,also="palisade log_wall cabin"))
# What people call the older rows.
for name,also in dict(earth="dirt soil ground",grass="turf lawn",snow="powder_snow",cloth="fabric textile",wood="lumber plank",
                      stone="masonry",rock="boulder cliff",rust="corroded",paint="painted enamel lacquer",
                      plaster="stucco render drywall",concrete="cement",leather="hide",skin="flesh",sand="dune beach",
                      leaf="leaves foliage",ice="glacier glass crystal",basalt="coal charcoal obsidian",bark="cork",wax="ivory soap candle",
                      limestone="bone",oil="water liquid").items(): ROWS[name]["also"] = also
# What a blow finds: hard in megapascals, how brittle, the share that springs back and kilos in a cubic metre.
for names,hard,brittle,spring,heavy in (
        ("rock basalt",2500,.85,0,2800),("granite",4000,.85,0,2700),("marble slate limestone",1200,.8,0,2650),("stone sandstone",700,.8,0,2300),
        ("concrete",500,.75,0,2300),("brick terracotta",450,.85,0,1900),("tile",4500,.95,0,2300),("plaster",60,.7,0,1100),("chalk",30,.8,0,1500),
        ("clay",900,.8,0,1900),("ice frost",40,.95,0,920),("gravel pebbles cobble",2000,.7,0,1800),("asphalt",120,.35,.2,2300),
        ("steel chrome",1800,0,0,7850),("iron",1100,.15,0,7200),("copper",500,0,0,8900),("brass",950,0,0,8500),
        ("gold",250,0,0,19300),("aluminium",350,0,0,2700),("rust",250,.6,0,5000),("paint",110,.5,0,7800),
        ("wood oak walnut bamboo",60,.05,.4,700),("logs pine birch beech bark",25,.1,.4,550),("wax",3,.1,0,930),("plastic",110,.05,.5,1200),
        ("leaf grass moss litter straw",.5,0,.8,300),("paper",20,0,.6,800),("rubber",60,0,.97,1200),
        ("cloth weave linen wool velvet silk denim leather skin scales peach",5,0,.97,900),
        ("earth",.4,.3,0,1500),("mud",.06,0,0,1700),("sand",.15,.5,0,1600),("snow",.02,.4,0,250),("lava",900,.9,0,2600)):
    for name in names.split(): ROWS[name].update(hard=hard,brittle=brittle,spring=spring,heavy=heavy)
# And under the skin, so many millimetres down: a colour or another row.
for names,skin,under in (("wood oak",.05,"#dcb482"),("walnut",.05,"#a57c58"),("bamboo",.05,"#e8d5a4"),("paint",.09,"steel"),
                         ("tile",.3,"terracotta"),("rust",.2,"iron"),("plaster",1.5,"#cfc4b0")):
    for name in names.split(): ROWS[name].update(skin=skin,under=under)
DEFAULT = row() | dict(relief=1,contrast=1,metal=0,angle=0,range=0,cracks=0,veins=0,glow=0,
                       moss=0,wet=0,dust=0,rust=0,years=0,through=0,joint=.01,mortar="#847965",grout="concrete",
                       crystal=0,round=0,patina=0,stain=0,peel=0,frost=0,burn=0,rise=0,bleach=0,drinks=0,shift=.5,cells=[1,1],dense=0,deep=0,
                       hard=600,brittle=.5,spring=0,heavy=2000,skin=0,under="")
# Pigment and tool depth are relative to the piece. Coatings are shares of the face.
WISH = {"darker":dict(dye=.28),"redder":dict(dye=[1.18,.31,.18]),"coarser":dict(width=2,depth=1.3),
        "cracked":dict(cracks=.6),"mossy":dict(moss=.76),"polished":dict(depth=.012,roughness=.085),
        "old":dict(years=44),"sun bleached":dict(bleach=.72),"salty":dict(frost=.34),
        "freshly cut":dict(depth=.29,roughness=.39,years=0),"burnt":dict(burn=1),
        "wet":dict(wet=1),"worn by hands":dict(depth=.12,roughness=.23,dye=.73),
        "frozen":dict(frost=.9,roughness=.27),"under the sea":dict(moss=.48,wet=.7,frost=.17),
        "dusty":dict(dust=.64),"rough":dict(roughness=.91)}


def resolve(value):
    from .schema import Problem
    d = dict(like=value) if isinstance(value,str) else dict(value)
    name = d.pop("like",None)
    if name and name not in ROWS: name = nearest(name)
    if "cells" in d and not ROWS.get(name,{}).get("dense"): d.setdefault("dense",1)
    d = DEFAULT | ROWS.get(name,{}) | d
    d.pop("also",None)
    if d["across"]<=0: raise Problem("made.across","Give the width in metres, such as 1.2")
    if "colors" in d:
        d.setdefault("color",d["colors"][0])
        if not name: d.update(veins=value.get("veins",.4),cracks=value.get("cracks",.45))
    if d["lay"] in ("laid","heap"): d.setdefault("unit",[.225,.075] if d["lay"]=="laid" else [.05,.045])
    if "mix" in d:
        b = resolve(d.pop("mix"))
        t = d.pop("share",.5)
        if t==1: return b
        if not t: return d
        # The measured mean is the colour when no dye was given.
        def mean(a):
            curve = source(a["piece"])[1]
            a.setdefault("roughness",float(curve[17,32,0]))
            return rgb(a["color"]) if "color" in a else curve[18,3,:3]
        c = mean(d)*(1-t)+mean(b)*t
        d["color"] = "#"+bytes(np.rint(255*c**(1/2.2)).astype("u1")).hex()
        # The small things of one thin out while those of the other come.
        for one,other in ((d,b),(b,d)):
            if not one["dense"]: one.update(cells=other["cells"],deep=other["deep"])
        d["cells"] = [x+t*(y-x) for x,y in zip(d["cells"],b["cells"])]
        for k,x in b.items():
            if isinstance(x,(int,float)) and k in d: d[k] += t*(x-d[k])
        # Colour and depth change with every frame. The blend itself takes one of sixty-four steps, so a long change stays small.
        t = round(t*64)/64
        d["piece"] = b["piece"] if t==1 else (d["piece"],b["piece"],t) if t else d["piece"]
    return d


def nearest(word):
    """The row that comes nearest in meaning to a word that has none."""
    from difflib import get_close_matches
    known = {w.replace("_"," "):name for name,d in ROWS.items() for w in d.get("also","").split()} | {name:name for name in ROWS}
    said = str(word).lower().replace("_"," ").replace("-"," ").strip()
    # The last word names the stuff: white marble, mossy slate.
    for w in (said,*reversed(said.split())):
        for one in (w,w.removesuffix("s")):
            if one in known: return known[one]
    # A longer word that holds one we know, such as cobblestones.
    if inside := [w for w in known if len(w)>3 and w in said]: return known[max(inside,key=len)]
    for w in (said,*reversed(said.split())):
        if near := get_close_matches(w,known,1,.82): return known[near[0]]
    return "plaster"


def guesses(value):
    """The words in a material that had no row of their own, and the row each was drawn as."""
    if isinstance(value,str): return {value:nearest(value)} if value not in ROWS else {}
    if not isinstance(value,dict): return {}
    return {k:v for key in ("like","mix") if key in value for k,v in guesses(value[key]).items()}


# Filled as shots are built, and told with their answer.
guessed = {}


def rgb(c):
    return (np.array(list(bytes.fromhex(c[1:])))/255)**2.2


def recipe(value,cover=0,wear=0,told=False):
    """The number of a material, the same in all processes of a command. Whatever is made with it hangs on that number.
    One that is told with each thing it covers lies in the table only while that is drawn. Any other stays there."""
    guessed.update(guesses(value))
    # A material that wears all through a film takes 256 steps, each finer than the eye tells apart.
    return hangs(numbered,json.dumps(value,sort_keys=True),cover,round(wear*256)/256,told)


def numbered(key,cover,wear,told):
    i,row = _recipe(key,cover,wear)
    if i>=len(recipes) or recipes[i]!=row or not told and i not in inner:
        with shelf:
            recipes.extend([None]*(i+1-len(recipes)))
            recipes[i] = row
            if not told: inner.add(i)
    return i


def _recipe(key,cover,wear):
    value = json.loads(key)
    if not cover and not wear and isinstance(value,str) and value in ROWS: return (i:=list(ROWS).index(value)+1),recipes[i]
    line = json.dumps([key,cover,wear],default=lambda v: v.item())
    if line not in invents.places:
        source(once(invented,key).get("piece","split"))
    n = invents.place(line)
    # The chip has room for 16384 rows. What changes with every frame goes round in the upper ones, and what a shot
    # begins with keeps its place below.
    if n>=2048: n = 2048+(n-2048)%8192
    return len(ROWS)+1+n,(DEFAULT|once(invented,key),cover,wear)


invents = Agreed("matter")


def invented(key):
    """Everything about a material that somebody describes."""
    from .schema import INVENT,Problem,validate
    value = json.loads(key)
    if isinstance(value,dict): validate(value,INVENT,"made")
    d = resolve(value) if value is not None else dict(color="#ffffff",contrast=0,relief=0,roughness=.55)
    for word in re.split(r"\s*(?:,|\band\b)\s*",d.pop("wish","").lower().strip()):
        if not word: continue
        if word.endswith("at one end"): word,d["rise"] = word[:-10].strip(),1
        if word.endswith("from below"): word,d["rise"] = word[:-10].strip(),-1
        word = word.replace("a thousand","1000")
        if years:=re.match(r"(\d+) years *",word):
            d["years"],word = int(years[1]),word[years.end():]
            if not word: continue
        more = re.match(r"(more|less|very) ",word)
        if more: word = word[more.end():]
        change = WISH.get(word,{word:1} if isinstance(DEFAULT.get(word),(float,int)) or word=="roughness" else {})
        if not change: raise Problem("made.wish","Try more or less with a numeric field, or combine "+", ".join(WISH))
        for k,v in change.items():
            if k=="dye": d[k] = np.multiply(d.get(k,1),v)
            elif k=="depth": d["relief"],d["deep"] = d["relief"]*v,d["deep"]*v
            elif k=="width": d["across"] *= v
            elif more:
                x = d[k] if k in d else float(source(d["piece"])[1][17,32,0])
                limit = INVENT["properties"][k].get("maximum",max(1.5*x,v))
                d[k] = x*.4 if more[1]=="less" else x+.74*(limit-x)
            else: d[k] = v
    return d


# A plain town still needs the paving stone and its grout. The inner ones may be in the points of a mesh, where no draw tells them.
inner = set()
recipes = [(DEFAULT,0,0)]+[(DEFAULT|d,0,0) for d in ROWS.values()]


def seen(k):
    """When a picture was last changed, for a piece that is one or is mixed from some."""
    return tuple(map(seen,k)) if isinstance(k,tuple) else hangs(stamp,k) if isinstance(k,str) and Path(k).suffix else None


def source(key):
    """The patch of a piece, or of a picture as it is now."""
    return once(_source,key,seen(key))


def _source(key,_):
    from .schema import Problem
    try:
        with np.load(FILE) as data: return piece(data,key)
    except (OSError,ValueError) as e:
        raise Problem("made.piece",f"Give a JPEG or PNG, or a piece such as bed: {e}") from e


def piece(data,key):
    if isinstance(key,str):
        if key in data and not key.endswith("_curve"): return data[key],data[key+"_curve"]
        if Path(key).suffix.lower() not in (".png",".jpg",".jpeg"): raise ValueError("Use a JPEG or PNG")
        return photograph(key)
    # Mix once in linear light so the draw still needs just three patches.
    def original(name):
        g,t = piece(data,name)
        a,b,c,h = t[0,g[:4],np.arange(4)[:,None,None]]
        ink = np.stack((a,b,c),2)@t[18,:3,:3]+t[18,3,:3]
        return np.dstack((ink,h,t[9,g[4],0])).astype(float)
    a,b,t = key
    m = original(a)*(1-t)+original(b)*t
    return learn(np.clip(m[:,:,:3],0,1)**(1/2.2),m[:,:,3],m[:,:,4])


def dice(x,y,step,whole=False):
    r = x.astype("i8").astype("u4")[:,None]+y.astype("i8").astype("u4")[:,None]*step+np.array([0,9,47,31] if step==317 else [0,317,113,79],"u4")
    r ^= r>>16; r *= 0x7feb352d; r ^= r>>15; r *= 0x846ca68b; r ^= r>>16
    return r.T if whole else r.T/4294967296-.5


def domed(s):
    """How far a rounded piece has sunk, from 0 at its middle to its rim at 1. The shader has the slope of it."""
    return 1.0583-np.sqrt(1.12-s*s)


def displacement(d,q):
    """How high a material stands at each of many places, in metres."""
    from .threads import batches,together
    source(d["piece"])
    return np.concatenate(together(lambda some: raised(d,q[some]),batches(len(q),80000)) or [np.zeros(0)])


def raised(d,q):
    """The same corners and mirrors as printPiece, on the dominant plane."""
    from scipy.ndimage import map_coordinates
    size = d["across"]*d.get("scale",1)
    a = np.radians(d["angle"])
    u,v = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@q.T/size
    ranks,table = source(d["piece"])
    def sample(x,y):
        return map_coordinates(ranks[3],np.array([y,x])*256-.5,order=1,mode="grid-wrap",output=float)
    depth = 0
    if d["lay"]=="laid":
        w,l = d["unit"]
        x,y = u*size/w+.31,v*size/l+.18
        x += d["shift"]*np.floor(y)
        e,f = (.5-abs(x%1-.5))*w,(.5-abs(y%1-.5))*l
        edge = np.minimum(e,f)
        joint = d["joint"]
        depth = joint*.49*np.clip(1.34-edge/max(joint,1e-8),0,1)
        half = min(w,l)/2
        s = np.minimum(1,(np.maximum(0,1-e/half)**6+np.maximum(0,1-f/half)**6)**(1/6))
        depth += d["round"]*half*domed(s)
        m,n = dice(np.floor(x),np.floor(y),317)[:2]
        if max(d["unit"])<=size: u,v = u*np.sign(m),v*np.sign(n)
        u,v = u+m,v+n
    elif d["lay"]=="heap":
        # The heap of the shader: the nearest of nine pieces, and how far out on it.
        unit = np.array(d["unit"])
        p = np.stack((u,v),1)*size
        at = np.floor(p/unit)
        ways = [np.array([i,j]) for j in (-1,0,1) for i in (-1,0,1)]
        def middle(c):
            h = dice(*c.T,317,whole=True)[0]
            return (c+.1+.8*np.stack((h&65535,h>>16),1)/65536)*unit
        all_ = np.stack([middle(at+k) for k in ways])
        first = ((all_-p)**2).sum(2).argmin(0)
        home,own = at+np.array(ways)[first],all_[first,np.arange(len(p))]
        s = 0
        for k in ways:
            if not k.any(): continue
            r = middle(home+k)-own
            s = s+np.maximum(0,2*((p-own)*r).sum(1)/(r*r).sum(1))**7
        s = np.minimum(1,s**(1/7))
        depth = d["round"]*unit.min()/2*domed(s)
        m,n = dice(*home.T,317)[:2]
        if max(unit)<=size: u,v = u*np.sign(m),v*np.sign(n)
        u,v = u+m,v+n
    if d["lay"] in ("laid","heap") and max(d["unit"])<=size:
        h = sample(u,v)
    elif isinstance(d["piece"],str) and "." in d["piece"]:
        h = sample(u+.5,v+.5)
    else:
        a,b = (u-.57735027*v)*1.6,v*1.84752086
        x,y = np.floor(a),np.floor(b)
        f,g = a-x,b-y
        side = (f+g>1).astype(float)
        w = np.array([abs(1-f-g),np.where(side,1-g,f),np.where(side,1-f,g)])
        w /= np.linalg.norm(w,axis=0)
        h = 31.5
        for i,j,k in ((side,side,0),(1,0,1),(0,1,2)):
            l,m,s,t = dice(x+i,y+j,12582917)
            turn = (d["lay"]=="free") & (l>0)
            h += w[k]*(sample(l+np.sign(s)*np.where(turn,v,u),m+np.sign(t)*np.where(turn,u,v))-31.5)
    return np.interp(h,np.arange(64),table[0,:,3])*size*d["relief"]-depth


def nature(g,t,x,y):
    """What a piece is like at its finest: its slope, how far it runs one way, how much of it stands out, how its colour
    follows its height, and how much of its colour does not."""
    from scipy.ndimage import gaussian_filter
    h = t[0,g[3],3].astype(float)
    ink = np.stack([t[0,g[i],i] for i in range(3)],2).astype(float)@t[18,:3,:3]
    xx,yy = (x*x).mean(),(y*y).mean()
    h -= gaussian_filter(h,3,mode="wrap")
    ink -= gaussian_filter(ink,(3,3,0),mode="wrap")
    ink /= np.maximum(t[18,3,:3],.002)
    size = max(1e-9,h.std())
    follows = (ink*h[:,:,None]).mean((0,1))/size
    r,green,b = t[18,3,:3]
    own = (ink-follows*h[:,:,None]/size).mean(2).std()
    return dict(slope=np.sqrt(xx+yy),grows=green>=.95*r and green>1.6*b and own>.1,      # green, and no two dots alike: moss, grass or leaves
                lay=(yy-xx)/max(1e-12,xx+yy),lean=(h**3).mean()/size**3,
                follows=follows,own=own,
                dark=-2*np.sign(t[18,2,:3].sum())/max(1e-6,abs(t[0,41,2]-t[0,21,2])))


def smalls(d,like,rough):
    """What goes on below the last dot of a piece. The shine says how steep it can be, since from afar it is the shine."""
    if like["grows"] and Path(str(d["piece"])).suffix and not d["dense"]: d = d|{k:ROWS["moss"][k] for k in ("cells","dense","deep")}
    scale = d.get("scale",1)
    dot = d["across"]*scale*(10**min(0,np.ceil(np.log10(.0125/d["across"]/scale))) if d["range"] else 1)/256     # the finest that is drawn of it
    wide,long = np.array(d["cells"])*.00125*scale       # with the gap to the next
    lay = like["lay"]
    stray = np.radians(d["stray"] if "stray" in d else 67*(1-abs(lay))**3)
    slope = min(like["slope"]*d["relief"],.42*rough*rough)
    deep = d["deep"]*.001*scale
    # What covers the face is its finish and no steeper than that. What lies here and there is as deep as it is.
    most = .24*rough*rough*wide/max(.05,d["dense"])**2
    every = "stray" not in d and abs(lay)<.3 and long>2*wide      # where nothing runs one way, long things lie every way
    shows = slope>0 or d["dense"]>0 or d["contrast"]>0      # polished chrome has none, and asks for none
    return [[wide,long,d["dense"],np.clip(deep,-most,most)],
            [slope,min(16,(1+abs(lay))/max(.06,1-abs(lay)))*(1 if lay>=0 else -1),np.clip((dot/6e-5)**(1/3),1.8,5)*shows,stray],
            [*2.5*like["follows"]*d["contrast"],2*np.hypot(like["own"],.5*like["follows"].mean())*d["contrast"]],
            [min(.7,abs(like["lean"])/2),abs(lay)*(1-d["dense"])*like["dark"],max(0,deep)/max(1e-9,deep+.5*wide),-1 if every else "stray" not in d and d["lay"]=="free" and abs(lay)>.7]]


def palette(numbers):
    """Keep the addresses in the draw, including what lies over and between the pieces."""
    rows,todo = {},[2,13,*numbers]
    while todo:
        i = todo.pop()
        if i in rows: continue
        d,cover,_ = recipes[i]
        rows[i] = *recipes[i],seen(d["piece"])                           # a picture changed in its place is another piece
        if cover: todo.append(cover)
        if d["lay"] in ("laid","heap"): todo.append(list(ROWS).index(d["grout"])+1)
    return rows


def reflected(rough):
    """The two mirror bits, given the least roughness where the surface is metal."""
    return int(rough<.85)+2*int(rough<.1)


def mirrors(mat, mixed=False):
    """Whether what a thing is made of shows its surroundings: 1 as metal does, 3 when it is polished too."""
    i,found = getattr(mat,"matter",0)-32,0
    if i<=0: return mixed.mirrors if mixed else 0
    for d,*_ in (recipes[k] for k in (i,recipes[i][1]) if k):             # it and what lies over it, as the shader has them
        if max(d["metal"],mat.metallic)>.3:
            rough = mat.roughness-.55+(d["roughness"] if "roughness" in d else float(source(d["piece"])[1][17,32,0]))
            found |= reflected(rough)
    return found


def measured(key,changed):
    """The two layers and measurements belong to the piece, however many recipes use it."""
    g,t = once(_source,key,changed)
    h = t[0,g[3],3].astype("f4")
    y,x = np.gradient(h*256)
    ranks = np.rint(np.arange(64)*255/63).astype("u1")[g]
    relief = np.clip(128+np.stack((x,y,h*76),2)*127.5,0,255).astype("u1")
    return t.astype("f4"),nature(g,t,x,y),(ranks[:4].transpose(1,2,0),np.dstack((ranks[4],relief)))


def layers(rows):
    """Two layers per piece. Curves count from the foot of the table, recipes from the head."""
    pieces,atlas,curves,likes = {},[],[],[]
    table = np.zeros((max(rows)+1,64,4),"f4")
    for i in sorted(rows):
        d,cover,wear,changed = rows[i]
        key = d["piece"]
        if key not in pieces:
            t,like,images = once(measured,key,changed)
            pieces[key] = len(curves)
            curves.append(t)
            likes.append(like)
            atlas.extend(images)
        j = pieces[key]
        axes = curves[j][18,:4,:3]
        mean = axes[3]
        color = rgb(d["color"]) if "color" in d else mean
        rough = d.get("roughness",curves[j][17,32,0])
        ink = d.get("colors",[])
        unit = d.get("unit",[0,0])
        a = np.radians(d["angle"])
        table[i,:14] = [
            [j,d["across"]*d.get("scale",1),2 if isinstance(key,str) and "." in key else d["lay"]=="free",d["range"]],
            [*color*d.get("dye",1),d["contrast"]],[*mean,d["relief"]],
            [*unit,d["joint"],("laid","heap").index(d["lay"])+1 if d["lay"] in ("laid","heap") else 0],[*rgb(d["mortar"]),rough],
            [d["metal"],d["cracks"],d["moss"],d["years"]/55+wear],
            [d["wet"],d["rust"],d["dust"],cover],[np.cos(a),np.sin(a),d["through"],len(ink)],
            *[[*(rgb(ink[min(k,len(ink)-1)])*d.get("dye",1) if ink else [0,0,0]),v] for k,v in enumerate((d["veins"],d["glow"],0,0))],
            [*axes[0],0],[*axes[1],0]]
        table[i,14,:3] = axes[2]
        table[i,15:18] = [[list(ROWS).index(d["grout"])+1,curves[j][17,32,0],d["crystal"],d["stain"]],
                          [d["peel"],d["patina"],d["frost"],d["bleach"]],[d["burn"],d["rise"],d["round"],d["shift"]]]
        table[i,18:22] = smalls(d,likes[j],rough)
    # A power of two divides evenly, so a curve reads the same however many recipes stand above it.
    high = len(table)+sum(map(len,curves))
    space = np.zeros((2**int(np.ceil(np.log2(high)))-high,64,4),"f4")
    return np.stack(atlas),np.concatenate([table,space,*curves[::-1]])
