from ..hairwords import restyled, sculpted
from ..schema import FRICTION

# Height, age, build, waist, skin, haircut in cm, clothes, things worn or carried.
STREET = [
    (166,27,.94,.95,"614739",31,"jacket","bag"),
    (181,45,1.04,1.03,"a37e64",7,"suit","shades"),
    (158,68,1.05,1.09,"bd9f8b",13,"coat","scarf"),
    (176,22,.95,.97,"87614c",3,"hoodie","pack"),
    (171,36,1,.93,"b78f7a",40,"dress",""),
    (177,53,1.12,1.14,"825d48",0,"shirt","beard"),
    (162,21,.96,.95,"c1a997",25,"tee","phone"),
    (187,30,1,.98,"503c32",2,"work","cap"),
    (169,43,1.09,1.1,"88614c",0,"coat","veil"),
    (170,74,.95,1.03,"c6aa9b",5,"jacket",""),
    (165,30,.93,.93,"a47c64",19,"skirt","tights"),
    (180,38,1.05,1.06,"bca08c",8,"coat","beanie"),
    (173,22,.96,.97,"7b5a44",24,"tank","tail"),
    (174,25,.93,.93,"be9b89",13,"jacket","pockets"),
    (161,55,1.14,1.12,"b28b73",8,"dress","shades"),
    (185,63,1.03,1.07,"604838",2,"suit","beard"),
    (167,32,1,.95,"bea290",17,"hoodie","beanie"),
    (179,21,.96,.96,"ac876d",6,"shorts","cap pack"),
    (172,47,.95,.95,"4e3a31",24,"suit","bag"),
    (172,37,1.1,1.06,"a98269",4,"tee","phone"),
    (159,73,1,1.04,"ba9c88",12,"skirt","scarf"),
    (182,28,.96,.94,"c2a694",13,"shirt","pack"),
    (168,24,1.04,1,"b7957f",36,"work","tail"),
    (178,42,1.04,1.02,"684b3c",0,"coat","beard pockets")]

# Around a joint a row gives height, half width, front, back and optionally centre X, all in cm.
def panel(on,rows,**q): return dict(on=on,rows=rows,**q)


# Thread pitch in mm, thickness in cm, mass per area relative to linen.
CLOTH = {name:dict(weave=u,thickness=t,weight=w,stiff=b,stretch=e,friction=FRICTION,shine=g,rib=r,wear=a) for name,u,t,w,b,e,g,r,a in (
    ("linen",1.1,.10,1,.23,.06,.09,.08,.16), ("cotton",1.3,.14,1.1,.19,.17,.06,.12,.25),
    ("denim",1.5,.23,1.9,.53,.06,.13,.32,.82), ("knit",3.8,.39,1.4,.12,.61,.05,.85,.31),
    ("wool",2.5,.48,1.7,.48,.19,.04,.23,.19), ("silk",.64,.05,.48,.09,.08,.67,.05,.06),
    ("leather",.84,.29,2,.72,.12,.53,.02,.49), ("nylon",.76,.08,.63,.32,.09,.49,.16,.1),
    ("plate",1,1.2,3,1,0,1,0,.1), ("straw",3,.22,.7,.9,.02,.08,.45,.15))}
PATTERN = dict(
    cape=dict(span=42,length=98,flare=19,made="wool",color="#932632"),
    mantle=dict(panels=[dict(path=[[-16,8,136],[0,16,137],[16,8,136]],fall=[0,.11,-1],outline=[[0,0,36],[87,-21,57]])],made="wool",color="accent"),
    jeans=dict(legs=86,ease=1.1,pockets=2,color="trousers",made="denim"),
    shorts=dict(legs=22,color="trousers",made="linen"),
    tee=dict(length=65,sleeve=18,neck=4,made="cotton"), tank=dict(length=63,neck=10,sleeve=0),
    shirt=dict(length=66,opening=.45,collar=3,cuff=6,buttons=7,made="linen"),
    skirt=dict(top=101,length=50,flare=15,color="trousers"),
    dress=dict(length=98,flare=18,ease=1,neck=8,sleeve=0,belt=3,made="silk"),
    coat=dict(length=85,ease=2.3,flare=0,collar=5,opening=1,buttons=5,pockets=2,made="wool"),
    jacket=dict(length=55,ease=2,opening=5,collar=3,pockets=2,made="leather"),
    suit=dict(length=61,ease=1.7,opening=.6,collar=4,buttons=3,pockets=2,made="wool",color="trousers"),
    hoodie=dict(length=60,ease=2.6,cuff=6,pockets=1,made="knit"),
    work=dict(length=62,ease=2.4,collar=3,cuff=6,opening=.4,buttons=6,pockets=2,made="denim"),
    robe=dict(length=123,ease=3.2,flare=22,neck=6,belt=4,sleeve=55,made="wool"),
    raincoat=dict(length=80,made="nylon",color="#d9972d",opening=.5,buttons=6,ease=3,collar=6,flare=0),
    shoes=dict(shoe=10,made="leather",color="#423435",laces=True),
    trainers=dict(shoe=10,sole=2.6,rubber="#ded9c8",color="#3a5069",laces=True),
    heels=dict(shoe=7,heel=5,sole=.7,opening=9,made="leather",color="#722539"),
    sandals=dict(shoe=0,sole=1.3,straps=[-10,-3],color="#855437"),
    bare=dict(shoe=0,sole=0),
    boots=dict(shoe=24,made="leather",color="#332729",laces=True),
    hood=dict(hood=27,made="knit"),
    beanie=panel("head",[[2.5,8.7,-9,11],[2.6,9.6,-10,12],[6,9.5,-10,12],[6.3,9,-9,11],[9,8,-8,10],[11,6,-6,9],[12,3,-3,6],[12.2,.1,1,1.2]],made="knit",color="accent",trim=3),
    hat=panel("head",[[3,15,-16,17],[3.4,15,-16,17],[4,9,-11,11],[6,9,-11,11],[11,8,-9,10],[12,7,-8,9],[11,.1,0,.1]],made="straw",color="#ba9054",trim=3),
    cap=panel("head",[[3,9,-10,11],[5,9,-10,11],[8,8,-9,10],[10,6,-6,9],[11,4,-4,6],[11.5,.2,1,1.4]],brim=7,color="accent",trim=3),
    scarf=dict(on="neck",wound=[[18,-40,11],[20,-12,10],[60,3,9],[120,5,9],[180,6,9],[270,4,9],[360,-2,10],[450,3,9],[540,5,9],[630,3,9],[690,-10,10],[694,-40,11]],width=28,folds=2,
               made=dict(like="knit",thickness=1.4,weight=4,friction=.8,stiff=.35,weave=6),color="accent"),
    veil=panel("head",[[-21,14,-15,14],[-17,11,-12,12],[-12,9,-11,10],[-5,9,-10,11],[3,9,-10,11],[7,8,-10,11],[10,6,-7,9],[11,4,-4,6],[11.5,.2,0,.4]],gap=[0,0,19,49,46,0,0,0,0],trim=0,color="accent",made="linen"),
    turban=panel("head",[[4,9.6,-10,12],[6,9.6,-10,12],[9,8.6,-8.6,10.6],[11,6.8,-6.6,9],[12.4,3.6,-3,6],[12.8,.1,1,1.2]],trim=3,
                 wound=[[180,4,6],[270,6,6],[360,8,6],[450,6,6],[540,5,6],[630,7.5,6],[720,10,6],[810,7.5,6],[900,4.5,6],[990,7,6],[1080,9,6]],width=15,folds=2,pins=[0,.5],
                 made=dict(like="linen",thickness=.5,weight=2,friction=.9),color="accent"),
    shawl=dict(on="neck",wound=[[-18,-42,26],[-24,-20,24],[-70,-4,22],[-120,-3,24],[-180,-4,28],[-240,-3,24],[-290,-4,22],[-336,-20,24],[-342,-42,26]],made="wool",color="accent"),
    sash=dict(on="pelvis",wound=[[100,-38,9],[96,-8,9],[60,4,9],[0,3,9],[-90,5,9],[-180,6,9],[-270,4,9],[-300,3,9]],width=18,folds=1,pins=[.5],made="linen",color="accent"),
    helmet=panel("head",[[-14,10,-10,12],[-9,15,-14,16],[1,16,-16,17],[10,14,-14,15],[16,8,-7,9],[18,.1,0,.1]],made="plate",color="#eae5db",trim=0),
    visor=panel("head",[[-9,7,-15,-9],[-6,12,-18,-6],[2,14,-19,-4],[9,11,-16,-6],[11,7,-14,-7]],made="plate",color="#593c24"),
    pack=panel("chest",[[-20,11,10,20],[-18,15,9,25],[13,15,8,25],[19,12,9,23],[20,.1,16,17]],color="#423e3a",press=.65,
               panels=[dict(path=[[s*x,y,z] for x,y,z in [(8,18,121),(8.5,13,131),(9,6,138),(9.5,-3,138),(9.5,-11,129),(10,-13,118),(13,-9,107),(16,4,103),(14,12,104),(9,18,105)]],
                            length=3.3,fall=[s,0,0],made=dict(stiff=.7,weight=2,thickness=.3)) for s in (-1,1)]),
    bag=panel("left_hand",[[-39,4,-14,14],[-38,5,-16,16],[-19,4,-16,16],[-18,3,-15,15],[-17,.1,-14,14]],grip=.93,turn=[0,0,90],
              cord=[[-2.25,-8,-21],[-2.25,-6,-11],[-2.25,-4,-10],[-2.25,4,-10],[-2.25,6,-11],[-2.25,8,-21]],radius=.72,made="leather",color="#753c2b"),
    phone=dict(on="left_hand",shape="box",scale=[.065,.008,.13],color="#211e1d",reading=True,grip=-.2,turn=[9,0,0],offset=[.55,-1.6,-18.4]),
    cup=panel("left_hand",[[-5,.1,-.1,.1],[-5,2.8,-2.8,2.8],[-4.6,3,-3,3],[5,3.65,-3.65,3.65],
                           [5.24,3.53,-3.53,3.53],[5,3.34,-3.34,3.34],[-4.5,2.7,-2.7,2.7],[-4.5,.1,-.1,.1]],
              color="#e8e2d9",grip=.41,turn=[0,90,0],offset=[0,-5.15,-9.2],hold=[[.22,.15,-1],[-.22,1,.08],[-.21,1,.03]]),
    shades=dict(on="head",lens=[2.7,1.88],radius=.18,color="#352528"),
    hoop=panel("head",[[-6,.4,0,.8,7],[-2,.6,-.5,1,7]],color="#ffbe64",mirror=True,made="plate"))
OUTFIT = {k:["jeans",k,feet] for k,feet in dict(shirt="shoes",tee="trainers",work="boots",suit="shoes",jacket="shoes",coat="boots",raincoat="boots").items()}
OUTFIT.update(tank=["shorts","tank","sandals"], shorts=["shorts","tee","trainers"], skirt=["skirt","tee","shoes"],
              dress=["dress","heels"], hoodie=["jeans","hoodie","hood","trainers"], robe=["robe","boots"])
PEOPLE = [dict(height=h/100,age=a,build=b,waist=w,male=i%2,skin="#"+skin,hair=dict(length=l,beard=4*("beard" in extra),
               braid="tail" in extra,curl=.17+.18*(i%4)),wear=OUTFIT[cut]+[e for e in extra.split() if e in PATTERN])
          for i,(h,a,b,w,skin,l,cut,extra) in enumerate(STREET)]
WHO = dict(street=dict(mix=PEOPLE), summer=dict(mix=["tee","shorts","tank","dress","skirt"]),
           winter=dict(mix=[dict(wear=["jeans","coat","scarf","boots"]),dict(wear=["jeans","coat","beanie","boots"]),
                            dict(wear=["jeans","hoodie","hood","scarf","beanie","boots"])]),
           business=dict(mix=["suit",dict(wear=["skirt","suit","shoes"])]),
           medieval=dict(mix=[dict(wear=["robe","hood","boots"]),dict(wear=[dict(like="robe",length=72,flare=4),"jeans","boots","hat"])]),
           desert=dict(wear=["robe","veil","scarf","shoes"],color=["#dac29f","#934934","#7f886d","#ddd4b8"]),
           beach=dict(age=[6,84],mix=[dict(wear=["shorts","tank","hat","sandals"]), "shorts","dress"]),
           fans=dict(wear=["jeans",dict(like="tee",length=57,stripes=6),"cap","shoes"],color=["#9b2828","#29438b"]),
           astronauts=dict(wear=[dict(like="jeans",ease=3,color="#d9d5cb"),dict(like="work",ease=4,opening=0,buttons=0,belt=5),
                                 "helmet","visor","pack",dict(like="boots",color="#797878",shoe=19),
                                 panel("neck",[[-4,12,-12,12],[2,12,-12,12]],color="#353748"),
                                 panel("chest",[[-7,10,-20,-13],[7,10,-20,-13]],color="#6d737b"),
                                 panel("chest",[[0,6,-21,-17],[3,6,-21,-17]],color="#e66934")],color="#eeeae2",hair=0,load=18,gloves="#b3b2ab"),
           soldiers=dict(wear=["jeans","work","cap","boots"],color="#555940",trousers="#3b4033",accent="#444738",ranks=True),
           monks=dict(wear=["robe","hood","shoes"],hair=0,color=["#8a4020","#c86a28","#69352b"]))
WHO["1920s"] = dict(mix=[dict(male=0,wear=[dict(like="dress",neck=11,belt=6,hem=4,length=86,stripes=2),"hoop","shoes"],hair=13),
                          dict(male=1,wear=["suit","jeans","hat","shoes"],trousers="#282733",hair=3)])
WHO.update({k:dict(wear=v) for k,v in OUTFIT.items()})


def row(value,book):
    from ..schema import Problem
    q = dict(like=value) if isinstance(value,str) else value
    name = q.get("like")
    if name and name not in book: raise Problem("who",f"Unknown {name}. Give fields instead or try "+", ".join(book))
    return {**book.get(name,{}),**{k:v for k,v in q.items() if k!="like"}}


def garment(value):
    if not isinstance(value,str) or value in PATTERN: return row(value,PATTERN)
    words = value.lower().replace(","," ").split()
    q = row(next((x for x in words if x in PATTERN),value),PATTERN)
    for x in words:
        if x in CLOTH: q["made"] = x
        elif x in ("long","short"):
            k = "legs" if "legs" in q else "length"
            q[k] = q.get(k,60)*(1.24 if x=="long" else .74)
        elif x in ("big","loose","oversized","tight"): q["ease"] = .28 if x=="tight" else q.get("ease",1)+2
        elif x in ("soaked","wet","damp"): q["wet"] = 1 if x=="soaked" else .55 if x=="wet" else .25
        elif x not in PATTERN and x not in ("a","an","too","the"): raise ValueError("Unknown cut "+x+". Try a long raincoat, too big, soaked or give measurements")
    return q


def portrait(name):
    """Read the measures and parts of a person straight from the sculpture file."""
    from .. import sculpture
    from ..haircut import FIELDS as HAIRY
    doc = sculpture.PERSON if name=="person" else sculpture.read(name)
    skin = sculpture.person(doc)
    if not skin: return
    if "who" in doc: return dict(doc["who"],shift=doc.get("shift",{}),hair=sculpted(doc))
    parts,m = doc["parts"],doc.get("measures",{})
    hair = next((p for p in parts.values() if p.get("grow")=="hair"),{})
    eyes = next((p for p in parts.values() if "eye" in p),{})
    wear = [dict(like=p["from"],color=p["color"]) for p in parts.values() if p.get("from") in PATTERN and "color" in p]
    return dict(seed=0,height=1.69,build=m.get("build",1),waist=m.get("waist",1),male=m.get("male",0),
                age=20+60*m.get("age",0),measures={k:v for k,v in m.items() if k not in ("male","build","age","waist")},
                shift=doc.get("shift",{}),skin=parts[skin].get("color",sculpture.TONE),wear=wear,
                face=dict(eyes=eyes.get("color","#50331e"),iris=eyes.get("iris",.6)),
                hair={k:v for k,v in hair.items() if k in HAIRY and k!="count"} or 0)


def person(value,i):
    if isinstance(value,int): return {**(PEOPLE[value] if value<len(PEOPLE) else dict(wear=PEOPLE[value%len(PEOPLE)]["wear"])),"seed":value}
    if isinstance(value,list): value = dict(mix=value)
    name = value if isinstance(value,str) else value.get("like")
    q = {} if isinstance(value,str) else {k:v for k,v in value.items() if k!="like"}
    if isinstance(name,int): return changed(person(name,i),q)
    if name and name not in WHO:
        from .. import sculpture
        if name=="person" or name in sculpture.names():
            if base:=portrait(name): return changed(base,q)
    q = row(value,WHO)
    mix = q.pop("mix",None)
    if not mix: return q
    base = person(mix[i%len(mix)],i//len(mix))
    return changed(base,q)


def changed(base,q):
    if "age" in q and "height" not in q: base = {k:v for k,v in base.items() if k!="height"}
    if isinstance(q.get("skin"),dict) and "melanin" in q["skin"]: base = {k:v for k,v in base.items() if k!="skin"}
    if isinstance(base.get("skin"),str) and isinstance(q.get("skin"),dict): q["skin"] = {"color":base["skin"],**q["skin"]}
    if base.get("hair") and q.get("hair") not in (None,0): q["hair"] = restyled(base["hair"],q["hair"])
    for k in ("skin","face","body","shift","measures"):
        if isinstance(base.get(k),dict) and isinstance(q.get(k),dict) and "like" not in q[k]:
            q[k] = {**base[k],**q[k]}
    return {**base,**q}


def part(shape,offset,scale,color="#363438",**q):
    return dict(on="ground",shape=shape,offset=offset,scale=scale,color=color,**q)


WHO.update(
    wheelchair=dict(do="sit",wear=["jeans","tee","shoes",part("box",[0,-6,34],[.45,.44,.04],support="seat"),
        part("box",[0,15,34],[.45,.04,.51]),part("box",[0,-46,1],[.38,.18,.02],support="feet"),
        *[part("ring",[s*26,0,31],.295,turn=[0,90,0],tube=.055) for s in (-1,1)],
        *[part("ring",[s*19,-31,8],.07,turn=[0,90,0],tube=.15) for s in (-1,1)]]),
    cart=dict(do="walk",wear=OUTFIT["work"],pose={s+"_arm":{"at":[x*21,-42,99],"fingers":[0,-1,0]} for s,x in (("left",1),("right",-1))},
        carry=[part("box",[0,-69,50],[.6,.55,.35],"#997053"),part("box",[0,-42,97],[.56,.04,.035]),
        *[part("box",[s*23,-42,12],[.03,.04,.86]) for s in (-1,1)],
        *[part("ring",[s*29,y,14],.125,turn=[0,90,0],tube=.13) for s in (-1,1) for y in (-44,-88)]]))

WHO["dog"] = dict(do="walk",wear=OUTFIT["jacket"],pose={"left_arm":{"at":[32,-19,88],"fingers":[0,-1,0]}},
    carry=[panel("ground",[[25,5,-18,14],[30,9,-24,21],[39,10,-26,22],[45,8,-24,20],[48,.5,-20,15]],offset=[62,-37,0],color="#874825"),
           panel("ground",[[37,4,-6,6],[48,10,-17,8],[54,9,-15,8],[60,6,-6,6],[61,.5,0,1]],offset=[62,-60,0],color="#ab6c3a"),
           panel("ground",[[47,4,-19,-12],[50,4,-19,-12],[51,1,-18,-14]],offset=[62,-60,0],color="#251a17"),
           *[panel("ground",[[51,.1,-14,-13],[53,1.3,-15,-12],[54,.1,-14,-13]],offset=[62+s*5,-60,0],color="#211a16") for s in (-1,1)],
           *[panel("ground",[[38,1,-2,1],[43,3,-5,3],[56,2,-4,1]],offset=[62+s*9,-59,0],color="#4c2817") for s in (-1,1)],
           panel("ground",[[43,.52,-.52,.52],[88,.5,40.5,41.5,-30]],offset=[62,-60,0],color="#302127"),
           panel("ground",[[0,3,-2,2],[9,2,6,10],[19,1,18,20]],offset=[62,-19,42],color="#874825",swing=[0,26,0]),
           *[panel("ground",[[-34,3,-6,2],[-30,2,-4,1],[-16,2,1,4],[0,4,-6,7]],offset=[62+x*6,-37+y*16,34],
                   color="#874825",swing=[34*x*y,0,0]) for x in (-1,1) for y in (-1,1)]])
