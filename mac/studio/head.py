"""A draw from ICT-FaceKit, in cm. Measures are changes in proportion, independent of skull size."""
from functools import cache
import json
import re
from pathlib import Path
import numpy as np

from . import clay, human, hair as growth
from .crew import once
from .sculpt import DETAIL_EYE, EYE, pigment, rotate

# Multi-PIE 68. The first point on each cornea is its forward pole.
L = [1225,1888,1052,367,1719,1722,2199,1447,966,3661,4390,3927,3924,2608,3272,4088,3443,
     268,493,1914,2044,1401,3615,4240,4114,2734,2509,978,4527,4942,4857,1140,2075,1147,4269,3360,
     1507,1542,1537,1528,1518,1511,3742,3751,3756,3721,3725,3732,5708,5695,2081,0,4275,6200,6213,
     6346,6461,5518,5957,5841,5702,5711,5533,6216,6207,6470,5517,5966]
# Back, forehead, crown, helix, lobe, pinna, mid-cheek and cheekbone.
L += [10294,8315,10527,8441,7036,6865,2270,4346]
MEASURES = dict(jaw=[12,4,0],cheeks=[14,2,0],length=[27,8,2],nose=[35,31,0],noseLength=[27,33,2],
    spacing=[42,39,0],open=[37,41,2],lips=[51,57,2],mouth=[54,48,0],tip=[31,30,1],chin=[57,8,2],
    chinFront=[33,8,1],chinWidth=[9,7,0],ridge=[27,21,1],tilt=[36,39,2],arch=[19,37,2],
    cheekHeight=[75,4,2],cheekFront=[2,75,1],bite=[33,51,1],angle=[2,4,2],bridge=[39,28,1],
    root=[39,27,1],wings=[35,31,0],orbit=[37,19,1],fold=[37,38,2],width=[16,0,0],full=[3,74,1],
    smile=[48,62,2],asymmetry=[48,54,2],forehead=[70,27,2],slope=[69,27,1],depth=[68,27,1],
    ear=[71,72,2],flare=[73,16,0])

FEEL = dict(rest={},joy=dict(smile=.81,cheekSquint=.46,jawOpen=.18,mouthUpperUp=.28),
    tired=dict(blink=.41,browInnerUp=.23,jawOpen=.07,mouthFrown=.22),
    surprise=dict(brows=.92,eyeWide=.82,jawOpen=.47,mouthFunnel=.39),
    anger=dict(brows=-.96,noseSneer=.45,eyeSquint=.62,mouthPress=.55,mouthFrown=.55,mouthShrugLower=.3),
    sad=dict(browInnerUp=.92,mouthFrown=.93,blink=.18,mouthShrugLower=.43),
    fear=dict(browInnerUp=1,eyeWide=.74,mouthStretch=.77,jawOpen=.28),
    disgust=dict(noseSneer=.9,mouthUpperUp_L=.7,brows=-.57,eyeSquint=.65),
    doubt=dict(browOuterUp_L=.96,browDown_R=.68,mouthLeft=.72,eyeSquint_R=.59),
    grin=dict(smile=1,eyeSquint=.58,mouthUpperUp=.5,mouthLowerDown=.25,jawOpen=.22),
    amused=dict(smile=.54,cheekSquint=.31,mouthDimple_L=.24),cry=dict(browInnerUp=1,mouthFrown=.86,mouthShrugLower=.84,eyeSquint=.36),
    pout=dict(mouthPucker=.78,browDown=.29),wink=dict(eyeBlink_R=1,smile=.38,mouthSmile_R=.44,browOuterUp_L=.54))
FEEL.update(happy=FEEL["joy"],angry=FEEL["anger"],scared=FEEL["fear"],sleepy=FEEL["tired"],smile=FEEL["amused"],surprised=FEEL["surprise"])


@cache
def kit(file=Path(__file__).with_suffix(".npz")):
    with np.load(file) as f:
        b,t,I = f["base"],f["tri"].astype("i4"),f["modes"]*f["scale"]
        # The file is sparse. Dense rows avoid a scatter for each active muscle.
        moves = {}
        for k in f.files[6:]:
            if k in ("growth","ages","near","faces","kept"): continue
            row = f[k]
            moves[k] = np.zeros_like(b)
            moves[k][row[:,0]] = row[:,1:]/4000
    # Remove the common magnification and centre each draw at eye height.
    for v in (b[None],I):
        v -= v[:,[21451,23021]].mean(1,keepdims=True)
    area = np.r_[L[:68],10527,10294]
    size = np.einsum("ijk,jk->i",I[:,area],b[area])/(b[area]**2).sum()
    I -= size[:,None,None]*b
    b += np.array([0,-8.55,human.EYES],"f4")
    return b,I,t,moves


@cache
def detail(key):
    with np.load(Path(__file__).with_suffix(".npz")) as f: return f[key]


@cache
def rim():
    b,_,t,_ = kit()
    t = t[:22288]
    e = np.concatenate([t[:,[i,i-2]] for i in range(3)])
    edge,n = np.unique(np.sort(e,axis=1)@[len(b),1],return_counts=True)
    ids = edge[n==1]
    v = np.unique(np.r_[ids//len(b),ids%len(b)])
    return v[b[v,2]<145]


def weights(w):
    from .face import FACE
    from .schema import Problem
    b,I,_,_ = kit()
    z = np.random.default_rng(w["seed"]).normal(size=len(I))*w.get("spread",1.24)
    young = np.clip((18-w["age"])/15,0,1)
    sex = (w["male"]-.5)*(1-young)
    want = dict(jaw=3.2*sex-1.1*young,chinWidth=2.5*sex-young,ridge=2.9*sex-young,
                open=-.8*sex+.65*young,lips=-1.1*sex-.66*np.clip((w["age"]-34)/51,0,1),noseLength=1.4*sex-1.6*young,cheekFront=-young,angle=1.35*sex)
    explicit = {k:(v-FACE[k][0])/FACE[k][2] for k,v in w["face"].items() if k in MEASURES}
    explicit.update(w.get("wish",{}))
    rows,values,errors = [],[],[]
    for k,v in (want|explicit).items():
        if isinstance(v,(list,tuple)): a,c,axis,v = v
        elif k in MEASURES: a,c,axis = MEASURES[k]
        else: raise Problem("who.wish."+k,"Give [landmark,landmark,axis,spreads] or try describe wish")
        if a not in range(len(L)) or c not in range(len(L)) or axis not in range(3):
            raise Problem("who.wish."+k,"Give two landmarks 0–75 and axis 0, 1 or 2, such as [12,4,0,2]")
        row = I[:,L[int(a)],int(axis)]-(I[:,L[int(c)],int(axis)] if a!=c else 0)
        if not np.any(row): raise Problem("who.wish."+k,"Those landmarks move together on this axis. Try [12,4,0,2].")
        rows.append(row/np.linalg.norm(row))
        values.append((-1.8 if v in ("short","narrow","low","thin","small") else 1.8) if isinstance(v,str) else v)
        errors.append(w.get("tolerance",.38) if k in explicit else .94)
    for points in w.get("_photos",[]):
        from .match import seat
        home = marks(b)
        keys = sorted(points.keys() & home.keys())
        if len(keys)<5: continue
        at = np.array([home[k] for k in keys])
        pixels = np.array([points[k] for k in keys])
        view = seat(at,pixels,136,at.mean(0))
        scale = np.exp(view.v[3])
        modes = np.array([[m[k] for k in keys] for m in map(marks,I)])
        rows.extend(np.einsum("nij,knj->nik",view.slope(at)[0],modes).reshape(-1,len(I))/scale)
        values.extend(((pixels-view(at))/scale).ravel())
        errors.extend([.14]*(2*len(keys)))
    M = np.asarray(rows,float)
    # Solve in mode space even for hundreds of picture marks.
    scale = 1/np.maximum(errors,1e-6)
    A = M*scale[:,None]
    z += np.linalg.lstsq(np.vstack((A,np.eye(len(z)))),np.r_[(values-M@z)*scale,np.zeros_like(z)],rcond=None)[0]
    if blend:=w.get("blend"):
        from .cast import resolved
        from .cast.people import person
        other,u = blend
        z += u*(weights(resolved(person(other,0),0))-z)
    return z.astype("f4")


def shape(w,m):
    b,I,_,_ = kit()
    age,sex = w["age"],w["male"]
    young,old = np.clip([(18-age)/15,(age-34)/51],0,1)
    weight = w.get("weight",(w["build"]-1)*4+(w["waist"]-1)*2)
    def blend(v,u):
        i = min(len(v)-2,int(u))
        return v[i]+(u-i)*(v[i+1]-v[i])
    v = blend(detail("ages"),np.interp(age,[1,10,22,80],range(4)))
    v = blend(blend(v,sex+(.5-sex)*young),np.clip(w["body"]["muscle"]*2,0,2))
    gain = blend(v,np.clip(weight*(1-.54*young)+1+.18*young,0,2)).astype("f4")
    p = b+(weights(w)@I.reshape(len(I),-1)).reshape(b.shape)*np.float32(1-.44*young)
    p += (gain@detail("growth").reshape(len(gain),-1)).reshape(b.shape)*np.array([1,1,1+.55*young],"f4")
    x,y,z = (b-[0,0,human.EYES]).T
    front = np.clip((-y-1)/4,0,1)
    ear = np.clip((abs(x)-6.8)/1.42,0,1)*np.exp(-((z+1)/4)**4-((y-.8)/3)**4)
    p[:,0] += np.sign(x)*ear*(.41*m["point"]-.49)
    p[:,2] += ear*(m["point"]*np.clip((z+1)/2,0,1)+.13*old*(z+1))
    # The cords converge above the hollow between the collarbones.
    throat = np.maximum(human.smooth_(-7,-13,z)*human.smooth_(-8,-4,y),human.smooth_(-12,-17,z))
    r = np.hypot(p[:,0],p[:,1]-1.6)
    width = 4.25+.64*sex-.75*young+.56*np.clip(weight,-1,1)+.048*(z+13)**2
    cord = np.exp(-((abs(x)-.37*(z+17))/.64)**2)
    pit = np.exp(-(x/1.6)**2-((z+16)/2)**2)
    width += (.32*cord-.59*pit)*human.smooth_(1,-2,y)
    narrow = throat*(1-width/np.maximum(.1,r))
    p[:,0] *= 1-narrow
    p[:,1] += (1.6-p[:,1])*narrow
    p[:,2] -= throat**2*(3+np.maximum(0,p[:,2]-b[:,2]))
    # The back of the bust ends much higher than the front. Tuck the entire rim under cloth.
    p[rim(),2] = np.minimum(p[rim(),2],132)
    p[rim(),:2] *= .84
    # The lip seam is slightly open on the neutral mesh.
    distance = np.maximum(0,p[L[62],2]-p[L[66],2])
    p[:,2] -= (.035+.5*distance)*np.tanh((z+6.96)*16)*np.exp(-((z+6.96)/.63)**2-(x/2.34)**4)*front
    p[:,1] += old**.78*creases()
    cheek = np.exp(-((abs(x)-4.7)/2)**2-((z+4)/2.4)**2)*front
    p[:,2] -= .81*old*cheek
    p[:,1] += (.43*old-.34*young)*cheek
    p[:,0] += young*.32*np.sign(x)*cheek
    p[:11248] = surface()[0]@p[:11248]
    if w.get("shift"):
        from .match import shifted
        from .schema import Problem
        home = marks(p)
        if set(w["shift"])-home.keys(): raise Problem("who.shift","Choose "+", ".join(home))
        p = shifted(p[:9409:3],home,w["shift"])(p).astype("f4")
    return p


@cache
def surface():
    from scipy.sparse import csr_matrix,eye
    t = kit()[2][:22288]
    a = np.ones(t.size,"f4")
    adj = csr_matrix((a,(t.ravel(),t[:,[1,2,0]].ravel())),shape=(11248,11248))
    smooth = .63*eye(11248)+adj.multiply(.37/np.maximum(1,adj.sum(1)))
    return smooth.astype("f4").tocsr(),csr_matrix((a,(t.ravel(),np.arange(len(t)).repeat(3))),shape=(11248,len(t)))


@cache
def creases():
    x,y,z = (kit()[0]-[0,0,human.EYES]).T
    # The skin shader draws the lines. Only the fold beside the nose is deep enough to be a shape.
    lines = .30*np.exp(-((abs(x)-2.17+.43*(z+5.4))/.31)**2-((z+5.7)/1.94)**2)
    return (lines*np.clip((-y-2)/3,0,1)).astype("f4")


@cache
def lick():
    """Where the tongue lifts, among the points of gums and tongue. The palate and the upper gum are in the same piece, but the jaw does not carry them."""
    b,_,_,moves = kit()
    x,y,_ = b[14062:17039].T
    return np.clip((2.2-abs(x))*.8,0,1)*np.clip((-y-5)/2,0,1)*np.clip((-moves["jawOpen"][14062:17039,2]-.05)*4,0,1)


@cache
def phrase(name):
    """Mix words like tired but amused or about to cry. Give like and any changed muscles, or just the muscles."""
    from .schema import Problem
    words = re.findall("[a-z]+",name.lower())
    rows = [FEEL[k] for k in words if k in FEEL]
    if not rows: raise Problem("who.feel","Give a feeling such as tired but amused, or a row like {smile:0.6}. See describe feel.")
    # Least squares on just the muscles each word asks for. An unmentioned brow stays put.
    strength = .55 if {"about","almost","slightly","little"} & set(words) else 1
    pulls = {}
    for row in rows:
        for k,v in row.items(): pulls.setdefault(k,[]).append(v)
    return {k:round(strength*sum(v)/len(v),6) for k,v in pulls.items()}


def feeling(value):
    q = dict(like=value) if isinstance(value,str) else value.copy()
    return phrase(q.pop("like","rest"))|q


SLUR = np.linspace(-.1,.1,9)
EYE_MOVES = ("blink","wink","glance")


def eye_moves(w):
    period = None
    for row in w.get("moves") or ():
        if isinstance(row,str): row = dict(move=row)
        if row["move"] not in EYE_MOVES: continue
        if "to" not in row and period is None:
            period = max((q.get("to",0) for q in w["moves"] if isinstance(q,dict)),default=0)
        yield row["move"],row.get("from",0),row.get("to",period),row.get("by",24)


def expression(w,t):
    from .portrait import mouth_at
    value,seed = w.get("feel",{}),w["seed"]
    if isinstance(value,(list,tuple)):
        i = np.searchsorted([v[0] for v in value],t)
        a,b = value[max(0,i-1)],value[min(i,len(value)-1)]
        x,y = feeling(a[1]),feeling(b[1])
        u = (t-a[0])/max(1e-6,b[0]-a[0])
        q = {}
        for k in x|y:                          # not a set, whose order and so the last digit of a sum differ in every process
            lag = 0 if k.startswith(("eye","blink","right","up")) else .13 if k.startswith("brow") or k.endswith(" high") else .26
            f = human.smooth_(lag,lag+.74,u)
            q[k] = x.get(k,0)*(1-f)+y.get(k,0)*f
    else: q = feeling(value)
    beat = t+.81*seed
    blink = human.smooth_(.134,.032,abs(beat%(3.18+.31*(seed%6))-.93))
    smile = q.pop("smile",.075+w.get("mood",0)*.48+.022*np.sin(beat*2.1))
    brow = q.pop("brows",.032*np.sin(beat*2.6))
    q.setdefault("cheekSquint",.51*max(0,smile))
    q.setdefault("cheekRaiser",.24*max(0,smile))
    seal = 0
    if "speech" in w or "mouth" in w or w.get("together"):
        a,r,e,l = w.get("mouth") or mouth_at(w.get("speech"),t)
        if w.get("together") and "speech" not in w and "mouth" not in w: a = max(0,np.sin(t*2+seed))*(.21+.19*np.sin(t*23+seed))
        jaw = mouth_at(w["speech"],t-.045)[0] if "speech" in w and "mouth" not in w else a
        seal = human.smooth_(.13,.015,a)*human.smooth_(0,.1,r)
        smile *= (1-.79*r)*(1-.85*seal)
        said = dict(jawOpen=(.24*a+.25*jaw)*(1-seal),mouthPress=.48*seal,mouthFunnel=.68*r,mouthPucker=.39*r,
                    mouthUpperUp=.42*e,mouthLowerDown=.24*e,mouthStretch=.21*e,tongue=l)
        if "sounds" in w:                       # lips run from one sound on into the next and only stop where they close
            if "speech" in w and "mouth" not in w:
                near = np.exp(-(SLUR/.04)**2/2); a,r,e,l = np.array([mouth_at(w["speech"],t+v) for v in SLUR]).T @ near/near.sum()
            said = w["sounds"](a*(1-seal),r*(1-seal),e*(1-seal),l,seal)
        # The mouth is the feeling's again before the first word and after the last.
        busy = 1. if "mouth" in w or not w.get("speech") else max(min(1.,4*max(a,r,e,l)),human.smooth_(w["speech"][0]["at"]-.3,w["speech"][0]["at"],t)*human.smooth_(w["speech"][-1]["at"]+.35,w["speech"][-1]["at"],t))
        for k in q:                             # and while it speaks, only a little of a look stays on the lips
            if k.endswith(" low"): q[k] *= 1-.8*busy
        q.update({k:q.get(k,0)*(1-busy)+v*busy for k,v in said.items()})
    for k,v in dict(mouthSmile=smile,mouthFrown=-smile,browInnerUp=brow,browOuterUp=brow,browDown=-brow).items(): q.setdefault(k,max(0,v))
    if seal:
        for k in q:
            if k.startswith(("mouthFrown","mouthShrugLower")): q[k] *= 1-seal
    lid = w.get("lid",.074)
    q.setdefault("eyeBlink",lid+(1-lid)*max(blink,q.pop("blink",0))-.07*q.get("eyeWide",0))
    for move,a,b,by in eye_moves(w):
        if not a<t<b: continue
        fade = min(.1,(b-a)/3)
        amount = human.smooth_(0,fade,min(t-a,b-t))
        if move=="glance": q["right"] = q.get("right",0)+amount*by
        else:
            for side in ("_R",) if move=="wink" else ("_L","_R"):
                key = "eyeBlink"+side
                q[key] = max(q.get(key,0),(1-q["eyeBlink"])*amount)
    return q


def motion(w,p,t,lead=0,eyes=None):
    from .schema import Problem
    moves = kit()[3]
    q,d = expression(w,t),np.zeros_like(p)
    d[:,1] = creases()*(.54*q.get("mouthSmile",0)+.48*q.get("noseSneer",0))
    if lift:=q.pop("tongue",0):
        d[14062:17039] += (lift*lick())[:,None]*[0,-.27,1.35]
    beat = t*2.43+w["seed"]
    step = np.floor(beat)+human.smooth_(.83,.97,beat%1)
    yaw = q.pop("right",0)+lead+1.03*np.sin(2.39*step)
    up = q.pop("up",0)+.56*np.sin(3.77*step)-1.1
    goal = rotate(-up,0,yaw)@[0,-100,0]+[0,-7,human.EYES]
    for sign,side,i in ((1,"_L",21451),(-1,"_R",23021)):
        eye = slice(i,i+770)
        x,y,z = goal-p[i]-[0,1.59,0]
        yaw,up = np.degrees([np.arctan2(x,-y),np.arctan2(z,np.hypot(x,y))])
        yaw += sign*24*(q.get("eyeLookOut"+side,0)-q.get("eyeLookIn"+side,0))
        up += 20*(q.get("eyeLookUp"+side,0)-q.get("eyeLookDown"+side,0))
        axis = p[eye]-p[i]-[0,1.59,0]
        dilate = q.get("PupilDilate"+side,q.get("PupilDilate",0))
        if dilate:
            radius = np.linalg.norm(axis[:,[0,2]],axis=1)
            d[eye] = axis*[1,0,1]*(dilate*.63*np.clip(2-radius/.32,0,1))[:,None]
        turn = (rotate(-up,0,yaw)-np.eye(3)).T
        d[eye] += axis@turn
        if eyes is not None:
            normals,dn = eyes
            at,n = normals[i]
            dn[at:at+len(n)] = n@turn
        q.setdefault("eyeLookUp"+side,.55*max(0,up/20))
        q.setdefault("eyeLookDown"+side,.55*max(0,-up/20))
    for k,v in q.items():
        for name in ([k] if k in moves else [k+"_L",k+"_R"]):
            if name not in moves: raise Problem("who.feel."+k,"Try smile or a shape from describe feel")
            if not v: continue
            bias = 0 if name.startswith("eye") else .086*np.sin(beat*.83)*(name.endswith("_L")-name.endswith("_R"))
            d += float(v*(1+bias))*moves[name]
    # Only spend the space left by the jaw and speech on raising the lower lip.
    if q.get("mouthShrugLower",0)>0:
        top,bottom = L[62],L[66]
        gap = p[top,2]+d[top,2]-p[bottom,2]-d[bottom,2]
        shrug = moves["mouthShrugLower"]
        if gap<.025:
            d -= min(q["mouthShrugLower"],(.025-gap)/(shrug[bottom,2]-shrug[top,2]))*shrug
    return d


@cache
def cut(j,inside):
    """The points and triangles of a head: all of them, or those that hold its outline, lids and lips from there."""
    b,_,t,_ = kit()
    if j:
        t = detail("near" if j<2 else "faces").astype("i4")
        if j==1:  # The reduced mesh still needs the true poles for the iris axes.
            for pole in (21451,23021):
                eye = t[(t>=pole)&(t<pole+770)]
                t[t==eye[np.argmin(np.linalg.norm(b[eye]-b[pole],axis=1))]] = pole
        if not inside: t = t[((t<14062)|(t>=21451)).all(1)]
        take,t = np.unique(t,return_inverse=True)
        t = t.reshape(-1,3)
        # The reduced kit keeps the lips and lids apart from their linings. Sew each pair on the neutral head.
        from .body import seam
        p = b[take]
        edges = np.concatenate([t[:,[i,i-2]] for i in range(3)])
        _,first,count = np.unique(np.sort(edges,axis=1)@[len(p),1],return_index=True,return_counts=True)
        path = dict(edges[first[count==1]])
        outer,inner = [],[]
        while path:
            ring = [next(iter(path))]
            while (v:=path.pop(ring[-1]))!=ring[0]: ring.append(v)
            if take[ring[0]]>=14062 or p[ring[0],2]<human.EYES-12: continue
            (outer if take[ring[0]]<11248 else inner).append(np.array(ring))
        for a in outer:
            lining = min(inner,key=lambda r:np.linalg.norm(p[a].mean(0)-p[r].mean(0)))
            t = np.vstack((t,seam(p,a,lining)))
        if j==3:
            # Collapse edges, never whole cells across a fold. The neck is cut to each wearer later.
            from .lighter import thin, thinned
            # Give the eyes their own share or both disappear before the jaw loses detail.
            eyes = take[t[:,0]]>=21451
            eye,f = np.unique(t[eyes],return_inverse=True)
            t,_ = thinned((p-[0,0,human.EYES])/10,t[~eyes],800,np.ones(len(p)),.002,p[:,2]<human.EYES-9)
            t = np.vstack((t,eye[thin(p[eye],f,48)]))
        return take,t
    take = np.r_[0:(21451 if inside else 14062),21451:22221,23021:23791,24591:24999]
    slot = np.full(len(b),-1,"i4")
    slot[take] = np.arange(len(take))
    t = slot[t]
    return take,t[t.min(1)>=0]


@cache
def share():
    """What each point of the far head stands for: the mean over the points of the full one that went to it."""
    from scipy.sparse import csr_matrix
    b,_,t,_ = kit()
    to = detail("kept").astype(int)
    rows = np.flatnonzero(to>=0)
    a,c,d = b[t].transpose(1,0,2)
    size = np.bincount(t.ravel(),np.linalg.norm(np.cross(c-a,d-a),axis=1).repeat(3),len(b))[rows]+1e-6
    own,at = np.unique(to[rows],return_inverse=True)
    return rows,csr_matrix((size/np.bincount(at,size)[at],(at,np.arange(len(rows)))),dtype="f4")


@cache
def lashed():
    """Where the lashes of the upper lid darken its rim."""
    from scipy.spatial import cKDTree
    b = kit()[0]
    x,y,z = (b[:11248]-[0,0,human.EYES]).T
    lid = np.concatenate([L[36:40],L[42:46]])
    line = np.vstack([b[ids] for ids in np.split(lid,2)])
    line = np.vstack([np.stack([np.interp(np.linspace(0,3,25),np.arange(4),v) for v in row.T],1) for row in np.split(line,2)])
    return np.exp(-(cKDTree(line).query(b[:11248])[0]/.17)**2)*(y<-5)


class Play:
    """How a face moves. It holds what that takes, so a finished person can go to another process or wait in a store."""
    def __init__(self,w,p,take,hairs=None,roots=None,neutral=None,turns=False,near=False,normals=None,lids=None):
        self.lids = lids
        self.w,self.p,self.take,self.hairs,self.roots,self.neutral,self.turns,self.near = w,p,take,hairs,roots,neutral,turns,near
        self.eyes = {}
        if normals is not None:
            for i in (21451,23021):
                a,b = np.searchsorted(take,[i,i+770])
                self.eyes[i] = int(a),normals[a:b].astype("f4")

    def __call__(self,time,lead,actor=None):
        """How far each of its points goes, in cm, and how much the normals of the skin and eyes change."""
        dn = np.zeros((len(self.take) if self.eyes else 0,3),"f4")
        d = motion(actor or self.w,self.p,time,lead,(self.eyes,dn) if self.eyes else None)
        if self.neutral is None: return d[self.take],dn
        change = np.take(d,self.take,axis=0)
        if self.turns or (self.near and np.max(abs(d[:9409]))>.23):
            a,b,c = np.take(self.p[:11248]+d[:11248],kit()[2][:22288].T,axis=0)
            n = surface()[1]@np.cross(b-a,c-a)
            diff = n/np.maximum(1e-10,np.sqrt(np.einsum("ij,ij->i",n,n)))[:,None]-self.neutral
            outer = self.take<11248
            dn[outer] = np.take(diff,self.take[outer],axis=0)
        hair = (self.hairs@d).repeat(2,0)
        if self.lids is not None:
            from . import lids
            rest,n,lashes = self.lids
            posed = self.p+d
            skin = lids.shape(posed)
            shift,turn = lashes.move(posed,skin)
            dn = np.vstack((dn,lids.normals(skin)-n,np.zeros_like(hair),turn))
            return np.vstack((change,(skin-rest).reshape(-1,3),hair,shift,d[self.roots])),dn
        return np.vstack((change,hair,d[self.roots])),dn


@cache
def crowns():
    """From cutting edge to neck, one centimetre along each tooth's own axis."""
    from .bones import lumps
    b,_,t,_ = kit()
    teeth = (t>=17039)&(t<21451)
    tooth = lumps(t[teeth.all(1)]-17039,21451-17039)
    height = b[17039:21451,2]*np.where(np.arange(17039,21451)<19247,1,-1)
    edge = np.full(tooth.max()+1,np.inf)
    np.minimum.at(edge,tooth,height)
    return np.clip(height-edge[tooth],0,1)


def moving_mouth(s):
    """Two negative coordinates name the lips, on a separate head or a whole figure."""
    return (s[:,3]<0)&(s[:,4]<0)&((abs(s[:,5]+9.43)<.065)|(abs(s[:,5]+2.43)<.065))


def lips(s):
    """Which points are of lips, as moving_mouth says, or None where there are none."""
    inside = moving_mouth(s)
    return inside if inside.any() else None


def held_open(s,p,inside=None,unit=.001):
    """Measure one pose before its points are reordered or flattened into corners."""
    if inside is None: inside = moving_mouth(s)
    a,b = p[-1-s[inside,3:5].astype(int)].transpose(1,0,2)
    gap = np.linalg.norm(a-b,axis=1)
    depth = np.linalg.norm(p[inside]-(a+b)*.5,axis=1)
    s[inside,3],s[inside,4] = -1,gap/np.hypot(gap,np.maximum(2*depth,unit))


def ears(p):
    """Front, back and top of each rim, in the frame of the hair."""
    front,back,a,b = p[np.array([7402,6863,6822,6844])[:,None]+[0,727]]
    return np.stack((front[:,1],back[:,1],np.maximum(a[:,2],b[:,2])-human.EYES),1)


def face(w,m,j,add,portrait=False,fine=True):
    from .schema import Problem
    for k in ("speech","feel"):
        keys = w.get(k)
        if isinstance(keys,(list,tuple)):
            times = [q["at"] if k=="speech" else q[0] for q in keys]
            if not times or times[0]<0 or any(a>=b for a,b in zip(times,times[1:])):
                raise Problem("who."+k,"Give increasing times in seconds starting at zero or later")
    b,_,tris,_ = kit()
    p = shape(w,m)
    acting = any(k in w for k in ("feel","speech","mouth","together")) or any(eye_moves(w))
    # Cut the hat and comb for this vault.
    vault = p[:11248]-[0,0,human.EYES]
    cap = vault[(vault[:,2]>2)&(abs(b[:11248,0])<7.64)]
    m.update(width=np.ptp(cap[:,0])/14.6,depth=np.ptp(cap[:,1])/18.6,forehead=cap[:,2].max()/10.8,slope=1)
    ridge = (vault[:,2]>.3)&(vault[:,2]<2.6)&(abs(vault[:,0])<5)
    m.update(_vault=p[:11248],_bare=p[:11248].copy(),spacing=(p[21451,0]-p[23021,0])/6.7,_brow=vault[ridge,1].min())     # glasses sit in front of these eyes
    if j>1 and not acting:
        # Nobody that far off is asked what the face does, so it keeps one look of its own, with the eyes open.
        # What is worn was measured before, for it is one size from near and far.
        p += motion(w,p,(2-.81*w["seed"])%(3.18+.31*(w["seed"]%6)))
    hair,skin = w["hair"],w["skin"]
    far = j>1
    take,t = cut(j,not far and (acting or portrait))
    j = min(j,2)
    # From afar every point left wears the mean of what went to it, so the whole head is coloured first.
    if far: own,(take,mean) = take,share()
    home = b[take]-[0,0,human.EYES]
    x,y,z = home.T
    a,base = abs(x),pigment(skin["color"])
    rgb = np.tile(base,(len(take),1))
    kind = np.full(len(take),-9.,"f4")
    outer = take<11248
    rgb[outer] *= detail("shade")[take[outer],None]
    ink = hair.get("ink",hair["tone"])
    if hair.get("length",8):
        edge = growth.line(p[take]-[0,0,human.EYES],dict(hair,_ears=ears(p)))
        # As dark as hair is thick there, and without the steps of a skull's few points.
        cover = growth.edged(edge)[0]*(z>-8)
        if far:
            # The comb grows from this same vault. Only colour the roots here.
            shade = cover*min(.96,hair.get("density",1))
            roots = .65*np.array(hair["tone"]) if "ink" in hair else 0.
        else:
            shade = growth.eased(cover[:,None],t,2)[:,0]*min(.96 if j or hair.get("fringe") else .86,hair.get("density",1))
            roots = np.minimum(rgb,np.array(ink)*.65+rgb*.36*hair["grey"])
        rgb += (roots-rgb)*shade[:,None]
        roofed = shade[:,None]
    length,moustache = hair.get("beard",0),hair.get("moustache")
    beard = max(hair["stubble"],.8 if length else 0)
    color = pigment(hair["beardColor"]) if "beardColor" in hair else np.array(ink)
    shadow = np.maximum(beard,(.95 if moustache else 0)*(z>-6.6)*(a<2.7))*growth.edged(growth.cheek(home))[0]
    rgb += (np.minimum(color,rgb)*.42-rgb*[.59,.48,.38])*shadow[:,None]*(1-.42*hair["grey"])
    kind -= .108*shadow
    old,blood = m["age"],skin["blood"]*(1 if portrait else .6)
    dark,deep = 1-np.clip(base[0]/np.array([.85,.45]),0,1)     # blood shows less and less through melanin
    shadow = np.exp(-((z+.77)/1.03)**2-((a-3.19)/1.86)**4)*(y<-5)
    fold = np.exp(-((a-2.21+.46*(z+5.4))/.26)**2-((z+5.7)/1.94)**2)*(y<-5)
    # Light dies away along the nasal passage, behind the rim of the nostril.
    well = np.exp(-((a-.88)/.62)**4-((z+4.03)/.52)**4)*human.smooth_(-10.52,-9.91,y)*(y<-8)
    rgb *= (1-.81*well)[:,None]
    rgb *= np.exp(-np.outer(shadow*(.39+.71*old)+fold*(.2+.97*old),[.21,.32,.26]))
    # The forehead and bridge catch both sun and shine. Lids and ears show the blood beneath.
    oil = np.maximum(np.exp(-(a/4.7)**4-((z-4)/2.65)**2),np.exp(-(a/1.46)**2-((z+2.6)/2.3)**2))*(y<-5)
    bone = np.exp(-((a-4.5)/1.9)**2-((z+2.2)/1.4)**2)*(y<-4)
    flush = .55*bone+.54*shadow+.93*np.exp(-((a-7.68)/1.05)**2-((z+1)/3)**2-((y-1)/2.6)**2)+np.exp(-(a/1.63)**2-((z+3.37)/1.29)**2)*(y<-7)
    rgb *= np.exp(np.outer(flush*blood*(1-.72*deep),[.20+.14*dark,-.29,-.17])-np.outer((bone+oil)*old,[.09,.17,.24]))
    kind += .41*oil
    # Blend across the vermilion border. The lower lip reflects more sky.
    d = (a/2.54)**2+((z+7+.12*np.exp(-((a-.66)/.49)**2))/.96)**2
    lip = human.smooth_(1.38,.52,d)*human.smooth_(-8.74,-9.6,y)
    red = np.array([.99+.21*dark,.74-.22*blood,.78-.12*blood])
    dye = base*(red+(np.array([.92,.70,.77])-red)*min(1,1.5*deep))
    lipcolor = pigment(skin["makeup"]) if "makeup" in skin else dye
    rgb += (lipcolor*(.84+.24*human.smooth_(-6.7,-7.42,z))[:,None]-rgb)*lip[:,None]
    kind += (-9.19-.14*np.exp(-((z+6.98)/.35)**2)-kind)*lip
    shade = np.exp(-((z-growth.brow(a,m))/(.22+.125*m["brow"]+.12*(j==1)))**2-((a-3.22)/2.01)**6)*(y<-4)
    rgb += (np.minimum(hair["tone"],.44*rgb)-rgb)*(.93*shade[:,None])
    def whiskers(n):
        if not (length or moustache): return []
        from scipy.spatial import cKDTree
        f = growth.beard(None,(p[:11248],n,None,tris[:22288]),color,length=length,moustache=moustache,grey=hair["grey"],each=not j,
                         count=max(1,int((16000,3000,280)[j]*max(.48,beard))),seed=w["seed"],
                         width=.015*(.75,5,24)[j])
        if not len(f.positions): return []
        add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
        step = 2*growth.bends(max(length,moustache or 0))
        return np.repeat(cKDTree(p[:11248]).query(f.positions[::step]*100)[1],step)
    if spots:=skin.get("spots",old*.28): rgb *= 1-spots*human.smooth_(.76,.96,human.grain(home/.27,w["seed"]))[:,None]
    if scar:=skin.get("scar"):
        d = ((x-scar[0]+.28*(z-scar[1]))/.13)**2+((z-scar[1])/max(.01,scar[2]))**2
        rgb += np.exp(-d)[:,None]*[.17,.061,.055]*(y<-4)[:,None]
    for mark in skin.get("paint",[]):
        d = np.linalg.norm((p[take]-[0,0,human.EYES]-mark["at"])/mark["size"],axis=1)
        rgb += (pigment(mark["color"])-rgb)*np.clip((1-d)*6,0,1)[:,None]
    rgb[take>=11248] = [.007,.001,.001]
    tissue = (take>=14062)&(take<17039)
    teeth = (take>=17039)&(take<21451)
    rgb[tissue] = [.36,.072,.074]+.22*dye
    rgb[teeth] = [.74,.65,.52]
    rgb[take>=24591] = base*[.76,.63,.62]
    kind[take>=11248] = -9.3
    eye = (take>=21451)&(take<24591)
    kind[eye],rgb[eye] = (EYE-.24 if far else DETAIL_EYE if portrait else DETAIL_EYE-.2),pigment(w["face"]["eyes"])
    uv = np.zeros((len(take),2),"f4")
    if hair.get("length",8): uv[:,:1] = 3.4*roofed     # skin the hair above keeps from shining
    if not far and teeth.any():
        # Negative coordinates name the moving lips. The finish carries the height along the crown.
        lips = b[L[62]],b[L[66]]
        uv[tissue|teeth] = [-1-np.argmin(np.linalg.norm(home-(q-[0,0,human.EYES]),axis=1)) for q in lips]
        kind[tissue],kind[teeth] = -9.38,-9.41-.07*crowns()[take[teeth]-17039]
    pole = np.where(take[eye]<23021,21451,23021)
    uv[eye] = (p[take[eye]]-p[pole])[:,[0,2]]/w["face"]["iris"]
    p[take[eye],1] += .154
    if far:
        rgb[outer] *= (1-.62*lashed()[take[outer]])[:,None]
        normals = clay.normals(p[:11248],tris[:22288])
        n = np.zeros((len(take),3))
        n[outer],n[~outer] = normals[take[outer]],[0,-1,0]
        n[eye] = growth.norm(p[take[eye]]-p[pole]-[0,1.21,0])
        at = np.searchsorted(take,own)
        rgb,n = mean@rgb,growth.norm(mean@n)
        if "ink" not in hair and hair.get("length",8):
            cover = mean@roofed[:,0]
            # Only plain colours can mix with the body below the nape.
            scalp = (own<11248)&(cover>0)&(p[own,2]-.32*p[own,1]>human.EYES-8.5)
            rgb[scalp] = growth.dyed(.65*cover[scalp],rgb[scalp])
        add(p[own],t,rgb,(False,[136,147,151],[1,2,2]),kind[at],uv[at],n)
        if length or moustache: own = np.r_[own,whiskers(normals)].astype(int)
        return Play(w,p,own) if acting else None
    rest = p[take]
    n = clay.normals(rest,t)
    neutral = clay.normals(p[:11248],tris[:22288]).astype("f4") if j else n[:11248].astype("f4")
    # A smooth corneal normal at the pole keeps the pupil round through refraction.
    n[eye] = growth.norm(rest[eye]-p[pole]-[0,1.21,0])
    if j: n[outer] = neutral[take[outer]]
    patch = extra = None
    if fine and not j:
        from . import lids
        take,t = lids.cut(acting or portrait)
        patch = lids.shape(p)
        rest = np.vstack((rest[:len(take)],patch.reshape(-1,3)))
        n = np.vstack((n[:len(take)],lids.normals(patch)))
        rgb,kind,uv = lids.finish(rgb,kind,uv,len(take))
    add(rest,t,rgb,(False,[136,147,151],[1,2,2]),kind,uv,n)
    hairs,lashes = growth.fringe(p,w,m,j,add,patch)
    if patch is not None: extra = patch,n[len(take):].astype("f4"),lashes
    return Play(w,p,take,hairs,whiskers(neutral),neutral,acting or portrait,not j,n,extra)


def parts(text):
    """The same surfaces for a speaking portrait or a sculpture, before the body bends."""
    from .cast import resolved
    from .hair import comb
    from .cast.people import person
    w = resolved(person(json.loads(text),0),0)
    w["wear"] = []
    h = w["hair"]
    ink = pigment(h["color"][0] if isinstance(h["color"],list) else h["color"])
    h.update(ink=ink,tone=ink*(1-h["grey"])+np.array([.38,.36,.33])*h["grey"])
    m = dict(human.MEASURES,age=np.clip((w["age"]-34)/51,0,1),male=w["male"],build=w["build"],waist=w["waist"],
             blood=w["skin"]["blood"])|w["face"]|w["body"]
    out = []
    def add(p,t,c,bone,k,uv,n):
        s = np.column_stack((c,uv,np.broadcast_to(k,len(p)))).astype("f4")
        out.append((p,n,s,t.ravel().astype("u4")))
    play = face(w,m,0,add,True)
    if (hair:=comb(w,m,0)) is not None:
        out.append((hair.positions*100,hair.normals,hair.surface,hair.corners))
    return out,play,m


def speak(s,time,opts,seed,skin,hair,eyes,blink,gaze):
    from .portrait import mouth_at
    from .cast.people import person
    q = person(opts["head"],0)
    q.setdefault("seed",seed)
    q["skin"] = q["skin"]|dict(color=skin) if isinstance(q.get("skin"),dict) else skin
    if isinstance(q.get("wish"),str): q["wish"] = dict(like=q["wish"])
    if "jaw" in opts: q.setdefault("wish",{}).setdefault("jaw",opts["jaw"]*1.8)
    q.setdefault("hair",dict(color=hair,length=0 if opts.get("cut")=="none" else 8))
    q["face"] = dict(eyes=eyes)|q.get("face",{})
    pieces,play,m = once(parts,json.dumps(q))
    mouth = opts.get("mouth") or mouth_at(opts.get("speech"),time)
    feel = dict(smile=opts.get("smile",.08),brows=opts.get("brow",0),blink=blink,right=24*gaze[0],up=24*gaze[1])
    for side,sign in (("L",1),("R",-1)):
        feel["mouthSmile_"+side] = max(0,.49*sign*opts.get("smirk",0))
        feel["browOuterUp_"+side] = opts.get("brow_left" if sign>0 else "brow_right",0)
    d,dn = play(time,0,dict(seed=seed,feel=feel,mouth=mouth))
    for index,(p,n,attr,t) in enumerate(pieces):
        a = attr.copy()
        k = a[:,5].copy()
        a[:,5] = np.select([k<-11,k==-10,k<-9.15],[-3,-4,-2],-1)
        a[k!=-10,3:5] = (p[:,[0,2]]-.37*p[:,1:2])[k!=-10]*10
        if len(d):
            p,d = p+d[:len(p)],d[len(p):]
            if len(dn): n,dn = n+dn[:len(n)],dn[len(n):]
        if not index:
            inside = (k<-9.36)&(k>-9.5)&(attr[:,3]<0)
            a[inside] = attr[inside]
            held_open(a,p)
            a[inside,5] += 7
            low = human.smooth_(146,143,p[:,2])*human.smooth_(-9,-5,p[:,1])
            p = p+(np.array([0,1,144])-p)*low[:,None]
        s.parts.append(((p-[0,0,human.EYES])*10,n,a,t))
    return list(mouth)


def marks(p):
    out = {k:p[L[i]] for i,k in ((27,"nose top"),(30,"nose tip"),(33,"nose base"),(51,"lip top"),
                                  (57,"lip bottom"),(62,"mouth top"),(66,"mouth bottom"),(8,"chin"))}
    out["forehead"] = p[L[69]]
    for side,ids in (("left",[42,45,44,46,22,24,26,35,54]),("right",[39,36,37,41,21,19,17,31,48])):
        names = ("eye inner","eye outer","eye top","eye bottom","brow inner","brow peak","brow outer","nose side","mouth corner")
        out.update({side+" "+name:p[L[i]] for i,name in zip(ids,names)})
        sign = 1 if side=="left" else -1
        for name,z in (("top",1.6),("bottom",-4.2)):
            out[side+" ear "+name] = p[np.argmin(((kit()[0][:9409]-[8*sign,1,human.EYES+z])**2).sum(1))]
    return out


def join(top,bottom,finish=None):
    """Keep the two neck rings in winding order. Walk around both, advancing the nearer end."""
    sides,loops = [],[]
    for (p,n,s,t),sign,z in ((top,1,143.5),(bottom,-1,141)):
        t = t.reshape(-1,3)
        inside = (p[:,2]-z)*sign>0
        keep = inside[t].all(1)
        edge = t[~keep&(inside[t].sum(1)==2)]
        a = np.argmin(inside[edge],1)
        i = np.arange(len(a))
        step = dict(zip(edge[i,(a+1)%3],edge[i,(a+2)%3]))
        ring = [next(iter(step))]
        while step and (v:=step.pop(ring[-1],ring[0]))!=ring[0]: ring.append(v)
        # Keep landmark numbering above the join, including the ears.
        ids = np.union1d(t[keep].ravel(),np.arange(9409) if sign==1 else np.empty(0,int))
        t = np.searchsorted(ids,t[keep])
        loops.append(np.searchsorted(ids,ring))
        sides.append((p[ids],n[ids],s[ids],t.reshape(-1,3)))
    p,n,s = (np.vstack(pair) for pair in list(zip(*sides))[:3])
    # Never interpolate between two packed complexion seeds on a triangle.
    if finish is None:
        skin = s[:,3]>=0                       # a mouth holds how far it is open there
        s[skin,3:5] += 4*(np.floor(s[0,3:5]/4)-np.floor(s[skin,3:5]/4))
    else: s[:len(sides[0][0])] = finish
    offset = len(sides[0][0])
    a,b = loops[0],loops[1][::-1]+offset
    b = np.roll(b,-np.linalg.norm(p[b]-p[a[0]],axis=1).argmin())
    arc = lambda r: np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[np.r_[r,r[0]]],axis=0),axis=1))]
    u,v = arc(a),arc(b)
    i = j = 0
    stitch = []
    while i<len(a) or j<len(b):
        x,y = a[i%len(a)],b[j%len(b)]
        if j==len(b) or i<len(a) and u[i+1]/u[-1]<v[j+1]/v[-1]:
            i += 1
            stitch.append([x,a[i%len(a)],y])
        else:
            j += 1
            stitch.append([x,b[j%len(b)],y])
    t = np.vstack((sides[0][3],sides[1][3]+offset,stitch)).astype("u4")
    neck = np.r_[a,b]
    # The two cuts have different spacing. Smooth the throat across the long thin triangles.
    radial = p[neck]-[0,1.6,0]
    radial[:,2] = .95
    n[neck] = radial/np.linalg.norm(radial,axis=1,keepdims=True)
    return p,n,s,t.ravel()


def sculpt(doc,out,body,finish=None):
    from .hairwords import sculpted
    from .whole import shows
    w = dict(doc["who"],lid=.074)
    w["_photos"] = [q["points"] for k,q in (doc.get("match") or {}).items() if shows(k,q)=="face" and q.get("points")]
    for q in doc["parts"].values():
        if "eye" in q: w["face"] = w["face"]|dict(eyes=q["color"],iris=q["iris"])
    w["hair"] = sculpted(doc)
    pieces,play,m = once(parts,json.dumps(w))
    (p,n,s,t),fur,*extra = pieces
    d,dn = play(0,0)
    p = p+d[:len(p)]
    if len(dn): n = n+dn[:len(p)]
    def put(name,a):
        out[name] = (*(np.asarray(x,dt) for x,dt in zip(a,("f4","f4","f4","u4"))),np.empty((0,3),"f4"))
    eye = s[:,5]==-10
    def subset(mask):
        take = np.flatnonzero(mask)
        return p[take],n[take],s[take],np.searchsorted(take,t[mask[t]]).astype("u4")
    for name,q in doc["parts"].items():
        if "eye" in q: put(name,subset(eye))
        if q.get("grow")=="hair" and extra:
            a,b,c,f = extra[-1]
            # A sculpture swings by its bones, so here its strands count from root to tip like all others, and whoever thins or binds them finds each.
            ends = np.flatnonzero(f[::6]!=2*np.arange(len(f)//6))
            step = ends[0]+1 if len(ends) else len(a)//2
            c = c.copy()
            c[:,3] = np.tile(np.linspace(0,1,step).repeat(2),len(a)//(2*step))
            put(name,(a,b,c,f))
        if q.get("grow") in ("brows","lashes"):
            a,b,c,f = fur
            if len(dn)>len(p): b = b+dn[len(p):len(p)+len(b)]
            k = 410*12
            left = q["grow"]=="brows"
            take = slice(None,k) if left else slice(k,None)
            put(name,((a+d[len(p):len(p)+len(a)])[take],b[take],c[take],f[f<k] if left else f[f>=k]-k))
    a,b,c,f = subset(~eye)
    if finish is None:
        held_open(c,a)
        skin = human.complexion(c,a,b,m)
        inside = c[:,3]<0
        skin[inside] = c[inside]
        c = skin
    put(body,join((a,b,c,f),out[body][:4],finish))
