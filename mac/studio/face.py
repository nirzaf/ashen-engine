"""A draw in proportions. The eyes are at zero, one unit is a centimetre."""
import numpy as np

# Adult anchors in mm, table 1 and country tables, J Craniofac Surg 16 (2005) 615–646.
# n-gn 111.8±5.2 / 121.3±6.8, zy-zy 129.9±5.3 / 137.1±4.3, go-go 91.1±5.9 / 97.1±5.8,
# al-al 31.4±1.9 / 34.7±2.6, ch-ch 49.8±3.2 / 53.3±3.3. Broadened for the street.
# Head length, breadth, bigonial, face height, bizygomatic, in that order.
# JMCJMS 2021 9(2) table 3, doi:10.3126/jmcjms.v9i2.43258 (pooled, one sample).
R = np.array([[1,.253,.361,.446,.374],[.253,1,.339,.395,.668],[.361,.339,1,.487,.572],
              [.446,.395,.487,1,.570],[.374,.668,.572,.570,1]])
# Mean, change with maturity and sex, spread. Relief and soft tissue are artistic.
FACE = dict(depth=(1,.04,.05),width=(1,.04,.054),jaw=(.988,.072,.087),length=(1,.085,.066),cheeks=(1,.06,.064),
    forehead=(1,.08,.10),slope=(1,.36,.35),ridge=(1,.73,.41),orbit=(1,.25,.38),spacing=(1,.035,.057),
    tilt=(0,-.028,.089),fold=(.54,-.1,.38),open=(1,-.12,.155),bridge=(1,.19,.23),root=(1,.09,.19),
    nose=(1,.105,.132),tip=(1,.18,.24),wings=(1,.08,.14),cheekHeight=(1,0,.21),cheekFront=(1,0,.20),
    bite=(1,.05,.23),angle=(1,.23,.25),chin=(1,.16,.17),chinWidth=(1,.24,.22),chinFront=(1,.2,.22),
    asymmetry=(0,0,.14),full=(.28,-.08,.24),mouth=(1,.07,.115),lips=(1,-.13,.26),smile=(0,0,.17),
    ear=(1,.066,.08),flare=(1,0,.23),point=(0,0,.15),brow=(1,.47,.23),arch=(1,-.34,.29))
BODY = dict(shoulders=(.94,.11,.044),hips=(1,-.035,.05),arms=(1,.02,.036),legs=(1.03,.018,.035),
            muscle=(.38,.2,.14),belly=(.16,.14,.18),bust=(1,-1,.15))
BOOK = FACE | BODY
A = np.eye(len(BOOK))
A[:5,:5] = np.linalg.cholesky(R)
for child,parent,r in (("chinWidth","jaw",.62),("angle","jaw",.44),("chin","length",.52),("forehead","length",.33),
        ("spacing","cheeks",.46),("orbit","ridge",.42),("tip","bridge",.5),("wings","nose",.54),("root","nose",.39),
        ("mouth","jaw",.4),("shoulders","width",.32),("arms","legs",.57)):
    i = list(BOOK).index(child)
    A[i,i] = np.sqrt(1-r*r)
    A[i] += r*A[list(BOOK).index(parent)]
C = A@A.T


def draw(seed,age,male,weight,given):
    # Childhood reaches adult cranial size before nose and lower face (PMC4841054, table 4).
    young,old = np.clip([(18-age)/14,(age-34)/51],0,1)
    man = male*(1-young)
    mean,sex,sd = np.array(list(BOOK.values())).T
    mean += man*sex
    for k,d in dict(length=-.18*young,nose=.09*old-.15*young,tip=.14*old-.28*young,ridge=-.33*young,
            bridge=-.24*young,ear=.16*old,open=.13*young-.17*old,full=.53*young-.31*old+.49*weight,
            lips=-.32*old,smile=-.16*old,shoulders=.065*weight-.10*young,belly=.48*weight+.22*old,
            hips=.084*weight*(1-.68*man)-.1*young,bust=-young,muscle=-.16*old).items(): mean[list(BOOK).index(k)] += d
    z = A@np.random.default_rng([seed,37]).normal(size=len(mean))
    z = 2.45*np.tanh(z/2.45)
    # Keep the residual of the same draw when a measurement is pinned.
    ids = [i for i,k in enumerate(BOOK) if k in given]
    if ids:
        target = [given[list(BOOK)[i]] for i in ids]
        want = [(-1.65 if v in ("low","small","short","narrow","thin") else 1.65) if isinstance(v,str) else (v-mean[i])/sd[i] for i,v in zip(ids,target)]
        z += C[:,ids]@np.linalg.solve(C[np.ix_(ids,ids)],want-z[ids])
    return dict(zip(BOOK,mean+sd*z))


def skull(p,m,eyes=156.8):
    x,y,h = p.T
    z = h-eyes
    dx,dy,dz = q = p.astype(np.result_type(p,np.float32),copy=True).T
    cap = np.clip((z+6)/6,0,1)
    dx *= 1+(m["width"]-1)*cap
    dy *= 1+(m["depth"]-1)*cap*np.clip((y+7)/6,0,1)
    dz += np.maximum(z,0)*(m["forehead"]-1)*.73
    dy += .24*(m["slope"]-1)*np.maximum(z-2,0)*np.clip((-y-1)/4,0,1)
    return q.T


WISH = {"woman":dict(male=0), "man":dict(male=1), "boy":dict(male=1,age=7), "girl":dict(male=0,age=7),
        "heavy":dict(weight=1), "thin":dict(weight=-1), "tired eyes":dict(open=-1.25,arch=.45)}


def condition(name):
    from .schema import Problem
    key,_,age = name.partition(" of ")
    if key not in WISH or age and not age.isdecimal():
        raise Problem("who.wish","Try boy of 7 or give measures such as {jaw:1.5}. See describe wish.")
    return WISH[key]|(dict(age=int(age)) if age else {})


def identity(w):
    """Colour is specified in sRGB. The blood also tints the thin places in complexion."""
    wish = w.get("wish",{})
    if isinstance(wish,str): wish = dict(like=wish)
    if "like" in wish:
        wish = condition(wish["like"])|{k:v for k,v in wish.items() if k!="like"}
    for k in ("age","male","weight"):
        if k in wish: w[k] = wish[k]
    if wish: w["wish"] = {k:v for k,v in wish.items() if k not in ("age","male","weight")}
    seed,age,male = w["seed"],w["age"],w["male"]
    rng = np.random.default_rng([seed,71])
    skin,hair = w["skin"],w["hair"]
    young,old = np.clip([(18-age)/14,(age-34)/51],0,1)
    weight = w.get("weight",(w["build"]-1)*4+(w["waist"]-1)*2)
    if isinstance(weight,str): weight = -1 if weight in ("thin","low","small") else 1
    if "weight" in w: w.update(weight=weight,build=1+.13*weight,waist=1+.18*weight)
    blood = skin.setdefault("blood",round(rng.uniform(.25,.82),3))
    mel = skin.setdefault("melanin",round(rng.uniform(.06,.93),3))
    def dye(rgb): return "#%02x%02x%02x"%tuple(np.clip(rgb,0,255).astype(int))
    if "color" not in skin:
        # Along the measured colours of skin: a little redder and yellower at the middle than at either end.
        skin["color"] = dye(np.array([199,174,160])*np.exp(-mel*np.array([.14,.65,1.16])-mel*mel*np.array([.82,.50,.05])-(blood-.5)*np.array([-.03,.09,.07])))
    dark = rng.uniform(.2,.85)+.57*mel
    hair.setdefault("color",dye(np.array([224,177,120])*np.exp(-dark*np.array([2.76,2.96,2.79]))+12))
    hair.setdefault("grey",round(np.clip((old-.21+rng.normal(0,.08))*1.16,0,1),3))
    hair.setdefault("recession",round(max(0,old*male*rng.uniform(-.5,1.7)),3))
    hair.setdefault("stubble",round(male*(1-young)*rng.uniform(0,.67),3))
    given = {**w.get("measures",{}),**w.get("body",{}),**w.get("face",{})}
    if "mood" in w: given.setdefault("smile",.43*w["mood"])
    m = draw(seed,age,male,weight,given)
    w["face"] = {**{k:round(m[k],4) for k in FACE if k in given or k in ("arch","brow","point","ear","flare")},**{k:v for k,v in given.items() if k in ("eyes","iris")}}
    w["face"].setdefault("eyes",dye(np.array([88,108,112]) if dark<.51 else np.array([96,60,37])*(1.51-.67*dark)))
    w["face"].setdefault("iris",round(rng.uniform(.575,.625),3))
    w.setdefault("lid",round(rng.uniform(.09,.20)+.06*old-.08*young,3))      # how far the upper lid hangs over the iris at rest
    w["body"] = {k:round(m[k],4) for k in BODY}
    w.setdefault("posture",round(rng.normal(1+6*old,2),2))
    return w
