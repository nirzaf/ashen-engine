"""Run python mac/studio/make_head.py ICT-FaceKit mpfb2 to pack the MIT and CC0 shapes."""
import heapq
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from scipy.spatial import cKDTree


def points(path):
    with path.open() as f:
        return np.asarray([line.split()[1:4] for line in f if line.startswith("v ")],"f4")[:,[0,2,1]]*[1,-1,1]


def shade(p,t):
    # The fraction of the sky hidden by nearby skin stays with folds and cavities.
    a,b,c = t.T
    cross = np.cross(p[b]-p[a],p[c]-p[a])
    n = np.stack([np.bincount(t.ravel(),np.repeat(axis,3),len(p)) for axis in cross.T],1)
    area = np.linalg.norm(n,axis=1)
    n /= np.maximum(area[:,None],1e-8)
    r,i = cKDTree(p).query(p,96)
    d = (p[i]-p[:,None])/np.maximum(r[:,:,None],.001)
    view = np.maximum(0,np.einsum("ijk,ik->ij",d,n))*np.maximum(0,-np.einsum("ijk,ijk->ij",d,n[i]))
    dark = (view*area[i]/(6*np.pi*r*r+area[i]+.001)).sum(1)
    return np.clip(1-1.12*dark,.045,1).astype("f2")


def growth(b,root):
    from scipy.interpolate import RBFInterpolator
    from scipy.sparse import csr_matrix
    import gzip
    base = points(root/"3dobjs/base.obj")
    def target(name):
        with gzip.open(root/"targets"/(name+".target.gz")) as f:
            rows = np.fromstring(f.read().decode(),sep=" ").reshape(-1,4)
        d = np.zeros_like(base)
        d[rows[:,0].astype(int)] = rows[:,[1,3,2]]*[1,-1,1]
        return d
    # The body weight targets stop at the neck. Carry the matching cheek and chin too.
    fat = [target("head/head-fat-"+k)+.55*sum(target(f"cheek/{s}-cheek-volume-{k}") for s in "lr")
           for k in ("decr","incr")]
    fat[1] += .45*target("neck/neck-double-incr")
    age = target("head/head-age-incr")
    rows = []
    for a in ("baby","child","young","old"):
        for s in ("female","male"):
            p = base+sum(target(f"macrodetails/{r}-{s}-{a}") for r in ("african","asian","caucasian"))/3
            # The rig sets stature. Remove the common change of scale about the eyes.
            eye = p[14598:14742].mean(0)
            scale = (2.17/(p[881,2]-p[5171,2]))**.82
            for muscle in ("min","average","max"):
                for i,w in enumerate(("min","average","max")):
                    d = target(f"macrodetails/universal-{s}-{a}-{muscle}muscle-{w}weight")
                    q = (p+d-eye)*scale+(fat[0],0,fat[1])[i]+age*(a=="old")
                    rows.append(q[:13380]*10-[0,6.98,0])
    rows = np.array(rows)
    rest = .28*rows[40]+.72*rows[49]
    # Warp the neutral scans together at the midline, eye corners, lip, ear and cheek.
    p = b-b[[21451,23021]].mean(0)-[0,8.55,0]
    def marks(q,i,j):
        return np.vstack((q[i],q[j],q[j]*[-1,1,1]))
    x = marks(p,[10527,10294,8315,978,4857,1147,0,5518,966],[3742,3721,6213,8441,7036,6865,3360,3924])
    y = marks(rest,[881,955,5243,136,5054,317,362,496,5171],[7821,7754,7167,7570,12359,12103,11710,7613])
    q = p+RBFInterpolator(x,y-x,smoothing=.3)(p)
    # Smooth nearest-surface residuals in the original volume so folded lips,
    # teeth and tongue move together and the cornea stays inside the lids.
    def field(a,b,k,r):
        d,i = cKDTree(a).query(b,k)
        w = np.exp((d[:,:1]**2-d*d)/(r*r))
        return csr_matrix(((w/w.sum(1,keepdims=True)).ravel(),i.ravel(),np.arange(len(b)+1)*k),shape=(len(b),len(a)))
    smooth = field(p[:11248],p,48,1.3)
    for _ in range(3):
        q += .58*(smooth@(field(rest,q[:11248],6,.42)@rest-q[:11248]))
    fit = field(rest,q,84,1.23)
    d = ((rows-rest)*np.clip((rest[:,2:3]+16)/6,0,1)).reshape(len(rows),-1)
    u = np.linalg.eigh(d@d.T)[1][:,-10:]
    v = (fit@(u.T@d).reshape(len(u.T),-1,3).transpose(1,0,2).reshape(len(rest),-1)).reshape(len(p),-1,3)
    v = (smooth@v[:11248].reshape(11248,-1)).reshape(v.shape)
    v *= np.clip((p[:,2:3]+16)/6,0,1)[:,:,None]
    step = abs(v).max((0,2))/127
    return dict(growth=np.rint(v/step[None,:,None]).transpose(1,0,2).astype("i1"),
                ages=(u*step).reshape(4,2,3,3,-1).astype("f4"))


def folds(kit):
    """Where a face creases and which way, for the skin shader. A movement squeezes the skin, a lifetime of them leaves
    lines across the squeeze. Half a face, as the two halves of a doubled angle times how hard it is squeezed."""
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from studio import clay, human
    b,_,tris,moves = kit
    p = b[:9409]-[0,0,human.EYES]
    way = clay.normals(b[:11248],tris[:22288])[:9409]
    seen = (p[:,1]<1)&(way[:,0]*p[:,0]+way[:,1]*p[:,1]>0)
    at = np.column_stack((np.arctan2(p[:,0],-p[:,1])*7.5,p[:,2]))[seen]     # round the head and up, in cm
    r = np.hypot(p[:,0],p[:,1])[:,None]
    side = np.column_stack((-p[:,1],p[:,0]))/r
    step = 19/256
    u,z = np.meshgrid(np.arange(-128,128)*step+step/2,7.5-np.arange(256)*step-step/2)
    total = np.zeros((2,256,256))
    for life in (dict(browInnerUp=1.1,browOuterUp=1.1),dict(browDown=.9,noseSneer=.4),dict(mouthSmile=1,cheekSquint=1,eyeSquint=.9),
                 dict(mouthPucker=.8,mouthPress=.3),dict(mouthFrown=.6)):
        d = sum(m[:9409]*v for k,v in life.items() for name,m in moves.items() if name.split("_")[0]==k)
        U,V = (gaussian_filter(griddata(at,q[seen],(u,z),fill_value=0),3) for q in ((d[:,:2]*side).sum(1),d[:,2]))
        across,up = np.gradient(U,step,axis=1),-np.gradient(V,step,axis=0)
        shear = np.gradient(V,step,axis=1)-np.gradient(U,step,axis=0)
        wide = np.hypot(across-up,shear)
        squeeze = np.clip((wide-across-up)/2-.05,0,.7)/np.maximum(wide,1e-6)
        total += -squeeze*np.array([across-up,shear])
    total[0] = (total[0]+total[0,:,::-1])/2
    total[1] = (total[1]-total[1,:,::-1])/2
    z,u = np.mgrid[:56,:28]
    from scipy.ndimage import map_coordinates
    table = [map_coordinates(gaussian_filter(t,1.6),[(z+.5)*256/56-.5,128+(u+.5)*128/28-.5],order=1) for t in total]
    packed = np.clip(np.rint(np.stack(table,-1)*127),-127,127).astype("i1").view("u2").ravel()
    rows = "\n".join("    "+",".join(map(str,packed[i:i+28]))+"," for i in range(0,len(packed),28))
    if not np.isfinite(table).all(): raise ValueError("Check the expression shapes")
    return (
        "// Which way each place of a face is squeezed by what it does all its life, and how hard. make_head.py writes it.\n"
        "constant ushort FOLDS[56*28] = {\n"+rows+"\n};\n")


def thin(item):
    b,tris,lo,hi,want,care = item
    t = tris[((tris>=lo)&(tris<hi)).all(1)]
    t = t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])]
    faces = {i:tuple(map(int,f)) for i,f in enumerate(t)}
    of = {}
    for i,f in faces.items():
        for v in f: of.setdefault(v,set()).add(i)
    Q = {v:np.zeros((4,4)) for v in of}
    mass = dict.fromkeys(of,0.)
    def cross(f): return np.cross(b[f[1]]-b[f[0]],b[f[2]]-b[f[0]])
    for f in faces.values():
        n = cross(f)
        s = np.linalg.norm(n)
        if s<1e-9: continue
        p = np.r_[n/s,-(n/s)@b[f[0]]]
        for v in f: Q[v] += s*np.outer(p,p); mass[v] += s/6
    edges = {}
    for f in faces.values():
        for i in range(3): edges.setdefault(tuple(sorted((f[i],f[i-2]))),[]).append(f)
    for (u,v),fs in edges.items():
        if len(fs)>1: continue
        n = np.cross(cross(fs[0]),b[u]-b[v])                         # hold a lid and a lip where they are
        n /= max(1e-9,np.linalg.norm(n))
        p = np.r_[n,-n@b[u]]
        for q in (u,v): Q[q] += 6*((b[u]-b[v])**2).sum()*np.outer(p,p)
    to,heap = {v:v for v in of},[]
    def ask(u,v):
        h = np.r_[b[v],1]
        d = ((b[u]-b[v])**2).sum()
        heapq.heappush(heap,((h@Q[u]@h+care[u]*d*mass[u]),u,v,mass[u]))
    def around(u): return {w for i in of[u] for w in faces[i]}-{u}
    for u in of:
        for v in around(u): ask(u,v)
    while len(of)>want and heap:
        cost,u,v,m = heapq.heappop(heap)
        if u not in of or v not in of or mass[u]!=m or v not in around(u): continue
        both = of[u]&of[v]
        if len(around(u)&around(v))!=len(both) or not both: continue
        move = of[u]-both
        bad = False
        for i in move:
            f = faces[i]
            g = tuple(v if w==u else w for w in f)
            c,d = cross(f),cross(g)
            if c@d<=.25*np.linalg.norm(c)*np.linalg.norm(d) or np.linalg.norm(d)<1e-7: bad = True; break
        if bad: continue
        for i in both:
            for w in faces[i]:
                if w!=u: of[w].discard(i)
            del faces[i]
        for i in move:
            faces[i] = tuple(v if w==u else w for w in faces[i])
            of[v].add(i)
        del of[u]
        to[u] = v
        Q[v] += Q[u]
        mass[v] += mass[u]
        for w in around(v): ask(v,w); ask(w,v)
    def end(v):
        while to[v]!=v: v = to[v]
        return v
    return [(v,end(v)) for v in to],list(faces.values())


def details(kit):
    """Collapse edges with the smallest change to the outline, keeping more detail around eyes, nose and mouth."""
    from studio import human
    from studio.crew import each
    b,_,tris,_ = kit
    b = b.astype(float)
    x,y,z = (b-[0,0,human.EYES]).T
    a,front = abs(x),np.clip((-y-4)/2,0,1)
    near = lambda u,v,r,s: front*np.exp(-((a-u)/r)**4-((z-v)/s)**4)
    care = .004+.25*near(3.2,.1,1.7,1.1)+.12*near(0,-3.8,2.0,1.4)+.09*near(0,-7,3.2,1.5)+.012*near(0,-3,7,9)
    flat = np.full(len(b),.002)
    parts = [(0,11248),(11248,14062),(14062,17039),(17039,19247),(19247,21451),(21451,22221),(23021,23791),(24591,24999)]
    out = {}
    for name,want in (("near",(3300,300,170,170,170,90,90,130)),("faces",(1330,90,0,0,0,62,62,0))):
        home,faces = np.full(len(b),-1,"i2"),[]
        jobs = [(b,tris,lo,hi,n,care if not lo else flat+.02*(lo in (21451,23021))) for (lo,hi),n in zip(parts,want) if n]
        for pairs,f in each(thin,jobs):
            for u,v in pairs: home[u] = v
            faces += f
        out[name] = np.array(faces,"i2")
    out["kept"] = home
    return out


def publish(data):
    """Build from the new shapes alone. Keep both old files until all the derived data can be read back."""
    from studio import head
    archive = Path(head.__file__).with_suffix(".npz")
    shader = archive.parents[1]/"metal/Folds.metal"
    with TemporaryDirectory(dir=archive.parent) as work:
        packed, metal = Path(work)/archive.name, Path(work)/shader.name
        np.savez(packed,**data)
        kit = head.kit(packed)
        metal.write_text(folds(kit))
        data.update(details(kit))
        np.savez_compressed(packed,**data)
        with np.load(packed) as check:
            if not all(np.array_equal(check[k],v) and np.isfinite(v).all() for k,v in data.items()):
                raise ValueError("Check the head shapes and try again")
            for k in ("near","faces"):
                t = check[k]
                if t.ndim!=2 or t.shape[1]!=3 or not t.size or t.min()<0 or t.max()>=len(kit[0]):
                    raise ValueError("Check the head mesh and try again")
            if not np.array_equal(check["kept"][check["faces"]],check["faces"]):
                raise ValueError("Check the distant head mesh")
        backup = Path(work)/"previous.metal"
        if shader.exists(): backup.write_bytes(shader.read_bytes())
        metal.replace(shader)
        try:
            packed.replace(archive)
        except BaseException:
            if backup.exists(): backup.replace(shader)
            else: shader.unlink()
            raise


if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from studio.crew import each,several
    from studio.make_head import growth,points,publish,shade
    if len(sys.argv)!=3: sys.exit("Pass the ICT-FaceKit and MPFB data folders")
    folder = Path(sys.argv[1])/"FaceXModel"
    rest = folder/"generic_neutral_mesh.obj"
    if not rest.is_file() or not (Path(sys.argv[2])/"3dobjs/base.obj").is_file():
        sys.exit("Pass the folder containing FaceXModel and the MPFB folder containing 3dobjs")
    b = points(rest)
    with rest.open() as f:
        faces = [[int(v.partition("/")[0])-1 for v in line.split()[1:]] for line in f if line.startswith("f ")]
    triangles = [t for f in faces for t in ([f[:3],[f[0],f[2],f[3]]] if len(f)==4 else [f])]
    # One byte per coordinate, with a separate step for each mode. Drop expression motion below .04 mm.
    identities = sorted(folder.glob("identity*.obj"))[:40]
    if len(identities)<40: sys.exit("Add the identity meshes to FaceXModel")
    modes = np.stack(each(points,identities))-b
    step = abs(modes).max(1,keepdims=True)/127
    data = dict(base=b.astype("f4"),tri=np.asarray(triangles,"u2"),scale=step.astype("f4"),modes=np.rint(modes/step).astype("i1"))
    data["shade"],changes = several([(shade,b[:11248],data["tri"][:22288]),(growth,b,Path(sys.argv[2]))])
    # The lash strips each have six rows. Keep them in order to grow individual hairs.
    q = np.array(faces[25304:]).reshape(12,5,18,4)
    steps = []
    for i,layer in enumerate(q.transpose(1,0,2,3)):
        other = q[:,i+1 if i<4 else 3].reshape(12,-1)
        same = (layer[:,:,:,None]==other[:,None,None,:]).any(3)
        for mask in ([~same,same] if not i else [same if i<4 else ~same]):
            v = np.array([np.unique(a[m]) for a,m in zip(layer,mask)])
            steps.append(np.take_along_axis(v,b[v,0].argsort(1),1))
    data["lashes"] = np.stack(steps,2).astype("u2")
    expressions = [p for p in sorted(folder.glob("*.obj")) if p!=rest and not p.stem.startswith("identity")]
    for p,shape in zip(expressions,each(points,expressions)):
        d = shape-b
        use = np.flatnonzero(abs(d).max(1)>.004)
        data[p.stem] = np.column_stack((use,np.rint(d[use]*4000))).astype("i2")
    data.update(changes)
    publish(data)
