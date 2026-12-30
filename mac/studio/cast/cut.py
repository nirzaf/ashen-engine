"""Wrap flat cloth around the measured rest mesh. Distances on the cutting table are cm."""
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .. import clay, human, body
from ..sculpt import pigment, indices, xyz, rotate, norm
from .people import CLOTH, row
from ..schema import MATTER, Problem
from ..matter import recipe


def cloth(q):
    mat = q.get("made","linen")
    like = mat if isinstance(mat,str) else mat.get("like")
    if like in MATTER and like not in CLOTH or "piece" in mat or "wish" in mat: return dict(surface=mat)
    cloth = row(mat,CLOTH)
    if cloth.get("weight",1)<=0: raise Problem("wear.made.weight","Give a positive weight, such as 1 for linen")
    if cloth.get("weave",1)<=0: raise Problem("wear.made.weave","Give the thread pitch in mm, such as 1.3")
    cloth["weight"] = cloth.get("weight",1)*q.get("layers",1)
    wet = q.get("wet",0)
    if wet: cloth.update(weight=cloth.get("weight",1)*(1+wet),stiff=cloth.get("stiff",.35)*(1-.42*wet),shine=.23+.38*wet)
    return cloth


def colour(c):
    if not isinstance(c,str): return c
    if c.startswith("#"): return pigment(c)
    if c not in ("color","trousers","accent","hair"): raise Problem("wear.color","Write #rrggbb or color, trousers, accent or hair")
    return [-1-("color","trousers","accent","hair").index(c),1,0]


def seen(v,t,panels):
    """The points that are drawn, and the place of each among them. Threads that only carried the folds are not."""
    used = np.ones(len(v),bool)
    pressed = np.zeros(len(v),bool)
    bound = np.zeros(len(v),bool)
    for start,end,q,*_ in panels:
        used[start:end] = False
        if q.get("_yoke") or q.get("_pressed"): pressed[start:end] = True
        if q.get("_strap"): bound[start:end+len(q["_edge"][1])] = True
    used[t] = True
    return np.flatnonzero(used),used.cumsum()-1,np.flatnonzero(pressed[used]),np.flatnonzero(bound[used])


def neck_skin(b,depth):
    # Keep the whole slope out to the shoulder, even when a turn pulls it
    # out from under the edge. The opening is wider than the measured rim.
    scale = b.who["height"]/16900
    bottom = min(b.joints["neck_01"][2]-(depth+3.5)*scale,b.joints["clavicle_l"][2]-2*scale)
    wide = .5*np.ptp(b.points[b.ring,0])+(4+.22*(depth-3))*scale
    return (b.points[:,2]>bottom)&(abs(b.points[:,0])<wide)


def neckline(b,ids,t,seams,height,bound=False):
    """Finish one acted pose or a whole walk together. Keep the neck closed when the head turns."""
    throat,under = seams
    band = blend = mean = tri = np.array([],int)
    x,_,z = b.points[ids].T/(height/1.69)
    top = b.points[b.ring].mean(0)[2]/(height/1.69)
    tuck = .014*height*(np.clip((top-z)/.032,0,1)*np.clip((z-top+.30)/.075,0,1)*np.clip((.21-abs(x))/.08,0,1))[:,None]
    # A bound shoulder already gives back the full shirt allowance in tailor().
    if not throat and not bound:
        from .neck import ease
        tuck *= ease(-.05,-.18,z-top)[:,None]
    tuck += under[:,None]
    if throat:
        # Fair the joined rings in the posed skin.
        local,band = t.reshape(-1,3),np.asarray(throat)
        for _ in range(4):
            strip = local[np.isin(local,band).any(1)]
            band,tri = np.unique(strip,return_inverse=True)
        tri = tri.reshape(-1,3)
        a,c = tri.ravel(),np.roll(tri,1,1).ravel()
        adj = csr_matrix((np.ones(len(a),"f4"),(a,c)),shape=(len(band),)*2)
        adj = adj+adj.T
        mean = adj.multiply(1/adj.sum(1)).tocsr()
        blend = np.isin(band,throat).astype("f4")
        for _ in range(3): blend = np.maximum(blend,.56*(adj@blend>0))
        blend = blend[:,None]
    return partial(closed,tuck,band,blend,mean,tri)


def closed(tuck,band,blend,mean,tri,p,n):
    """Tuck the skin of the poses p with normals n under their clothes and fair the neck, all in place."""
    p[:,:len(tuck)] -= tuck*(n[:,:len(tuck)]+[0,0,.53])
    if not len(band): return
    x = p[:,band].transpose(1,0,2).reshape(len(band),-1)
    for _ in range(7): x += (.57*blend)*(mean@x-x)
    p[:,band] = x = x.reshape(len(band),len(p),3).transpose(1,0,2)
    for i,y in enumerate(x):
        normal = clay.normals(y,tri)
        n[i,band] = norm(n[i,band]+blend*(norm(normal+mean@normal)-n[i,band])+[0,0,1e-6])     # a folded point keeps a side


def ground_of(points,sharp,cell=.4,far=24):
    """How high something lies that comes down on points, at any x and y. A round tip rests on them, the wider the less sharp."""
    low = points[:,:2].min(0)-far*cell
    y,x = ((points[:,:2]-low)/cell).round().astype(int).T
    field = np.full((y.max()+far+1,x.max()+far+1),-1e3)
    np.maximum.at(field,(y,x),points[:,2])
    # A round tip is a parabola each way, one after the other.
    drop = (np.arange(-far,far+1)*cell)**2/sharp
    for _ in range(2):
        field = np.max([np.roll(field,k-far,0)-d for k,d in enumerate(drop)],0).T
    return lambda q:map_coordinates(field,((q-low)/cell).T,order=1,mode="nearest")


def at_neck(b):
    # Keep the whole bend, including the hollow above each collarbone.
    scale = b.who["height"]/169
    x,y,z = (b.points-b.joints["neck_01"]).T
    keep = (z>-.10*scale)&(np.hypot(x,y)<np.ptp(b.points[b.ring,0])*.5+.073*scale)
    keep[b.ring] = True
    return keep


def neckband(b,angles,high,scale):
    """Cut the band once around the resting neck, in the chest frame."""
    ring = b.points[b.ring]
    center = b.joints["neck_01"].copy()
    center[1] += .72*(ring[:,1].mean()-center[1])
    p = b.points-center
    a = np.arctan2(p[:,0],-p[:,1])
    r = np.linalg.norm(p[:,:2],axis=1)
    # The fold rises from the throat to the nape.
    front = min(-.004*scale,ring[:,2].min()-center[2]-.013*scale)
    def height(a): return .031*scale+(front-.031*scale)*(.5+.5*np.cos(a))
    d = p[:,2]-height(a)
    t = b.triangles[at_neck(b)[b.triangles].all(1)]
    i,j = t.ravel(),np.roll(t,1,1).ravel()
    crosses = (d[i]<0)&(d[j]>=0)
    u,v = i[crosses],j[crosses]
    f = d[u]/(d[u]-d[v])
    along = a[u]+f*((a[v]-a[u]+np.pi)%(2*np.pi)-np.pi)
    width = r[u]+f*(r[v]-r[u])
    rim = b.ring[d[b.ring]<0]
    radius = np.interp(angles[:-1],np.r_[along,a[rim]],np.r_[width,r[rim]],period=2*np.pi)
    r = gaussian_filter1d(radius,max(.8,len(angles)/36),mode="wrap")
    way = xyz(np.sin(angles),-np.cos(angles),0)
    top = center+(np.r_[r,r[0]]+.008*scale)[:,None]*way+height(angles)[:,None]*[0,0,1]
    rise = (2.75-.25*np.cos(angles))*scale
    # Short bands keep their slope, with the same space for the neck at the fold.
    spread = (.85+.3*np.sin(angles)**2)*scale
    fraction = min(1,.68*high/(3*scale))
    fold = top-.005*(1-fraction)*rise[:,None]*[0,0,1]
    foot = fold+.01*fraction*(spread[:,None]*way-rise[:,None]*[0,0,1])
    return np.stack((foot,fold))[None]*100


def unrolled(p):
    """Develop the middle thread on the table, then walk across it to both edges."""
    mid = len(p)//2
    along = norm(np.gradient(p,axis=1))
    cross = norm(np.cross(np.cross(along,np.gradient(p,axis=0)),along))
    bend = (np.gradient(along,axis=1)*cross).sum(2).mean(0)
    angle = np.cumsum(bend)-.5*bend
    angle -= angle[len(angle)//2]
    x = np.stack((np.cos(angle),np.sin(angle)),1)
    y = x[:,::-1]*[-1,1]
    step = norm(x[:-1]+x[1:])*np.linalg.norm(np.diff(p[mid],axis=0),axis=1)[:,None]
    line = np.pad(step.cumsum(0),((1,0),(0,0)))
    delta = np.diff(p,axis=0)
    def project(axis): return (delta*norm(axis[1:]+axis[:-1])).sum(2,keepdims=True)
    off = np.pad((project(along)*x+project(cross)*y).cumsum(0),((1,0),(0,0),(0,0)))
    return line+off-off[mid]


def rolled(left,right,back,across,high,scale,m,h,fit=None,rows=None):
    """A pressed collar on the three yoke pieces, at rest or after they settle."""
    # From each stitch of the neckline follow the cloth, down the chest at
    # the points, along the shoulder seam at the sides and down the back.
    u = (np.linspace(0,1,h) if rows is None else rows)[:,None]
    def quarter(g,end,front):
        x = np.arange(end+1)
        angle = np.linspace(0,np.pi/2,end+1)
        point = (1-x/max(1,end))**3*front
        dx = np.sin(angle)+.16*point
        dy = np.cos(angle)
        # Measure the distance along the surface, including the slope.
        t = np.arange(min(g.shape[1],h+1))[:,None]
        i = np.minimum(x+t*dx,g.shape[2]-1)
        j = np.minimum(t*dy,g.shape[1]-1)
        a,b = i.astype(int),j.astype(int)
        g = g[:,::-1]
        def at(row):
            return g[:,row,a]+(i-a)[...,None]*(g[:,row,np.minimum(a+1,g.shape[2]-1)]-g[:,row,a])
        p = at(b)
        p += (j-b)[...,None]*(at(np.minimum(b+1,g.shape[1]-1))-p)
        far = np.pad(np.linalg.norm(np.diff(p,axis=1),axis=3).cumsum(1),((0,0),(1,0),(0,0)))
        length = u*high*(1+.45*point)
        k = np.minimum((far[:,None]<length[None,:,None]).sum(2),len(t)-1).clip(1)
        key = np.arange(len(g))[:,None,None]
        a,b = (key,k-1,x),(key,k,x)
        f = ((length-far[a])/(far[b]-far[a]).clip(1e-8)).clip(0,1)
        return p[a]+(p[b]-p[a])*f[...,None]
    front = left.shape[2]-1-across
    mid = back.shape[2]//2
    rear = mid-across
    a,b = quarter(left,front,True),quarter(right[:,:,::-1],front,True)
    c,d = quarter(back[:,:,mid::-1],rear,False),quarter(back[:,:,mid:],rear,False)
    base = np.concatenate((a,c[:,:,-2::-1],d[:,:,1:-1],b[:,:,::-1]),2)
    line = base[:,:1]
    n = line.shape[2]
    def smooth(p): return gaussian_filter1d(p,max(1.55,n/23),axis=2,mode="nearest")
    along = smooth(base)
    up = norm(sum((g[:,-1]-g[:,0]).mean(1) for g in (left,right,back)))[:,None,None]
    out = norm(smooth(norm(np.cross(np.gradient(along,axis=1),np.gradient(along,axis=2)))))
    scale = min(scale,high/3)
    if fit is not None:
        foot,fold = fit[:,0],fit[:,1]
        v = np.linspace(0,1,m)[:,None,None]
        stand = foot[:,None]+v*(fold-foot)[:,None]
        # Turn the pressed edge over the band, then follow the yoke to the points.
        tangent = norm(np.gradient(fold,axis=1))
        reach = norm(np.cross(tangent,up[:,0]))
        # The hem must clear the unsmoothed shoulder, including its turn-under.
        clearance = ((base[:,-1:]-along[:,-1:])*out[:,-1:]).sum(3,keepdims=True)
        lift = scale+smooth(maximum_filter1d(clearance,3,axis=2))[:,0].clip(0)
        edge = along[:,-1]+lift*out[:,-1]
        side = np.linspace(1,-1,n)[:,None]**5
        edge += scale*side*1.1*tangent
        # Leave the throat button between the ends. Slide the fold along the band.
        toward = np.where(side>0,np.roll(fold,-1,1),np.roll(fold,1,1))-fold
        fold = fold+abs(side)*np.minimum(1,.78*scale/np.linalg.norm(toward,axis=2,keepdims=True).clip(1e-8))*toward
        u = u[...,None]
        fall = fold[:,None]+u*(edge-fold)[:,None]+scale*1.6*u*(1-u)*reach[:,None]
    else:
        front = abs(np.linspace(1,-1,n))[:,None]**4
        rise = min(.55*high,2*scale)*(1-.55*front)
        # The stand leans into the neck. Round the turn before it lies flat.
        inward = norm(np.cross(up,np.gradient(along[:,:1],axis=2)))
        inward *= (out[:,:1]*up).sum(-1,keepdims=True).clip(0,1)**2
        rise = rise*(up+.85*inward)
        u = u[...,None]
        fall = along+(1-u)**2*rise+(.6+.4*u*(2-u))*scale*out
        v = np.linspace(0,1,m)[:,None,None]
        stand = line+v*(fall[:,:1]-line)+1.6*scale*v*(1-v)*inward
    # Measure the fall along each thread, including the turn over the stand.
    length = np.linalg.norm(np.diff(fall,axis=1),axis=3).sum(1)
    wanted = high*(1+.45*abs(np.linspace(1,-1,n))**5)
    fall = fall[:,:1]+(fall-fall[:,:1])*(wanted/length.clip(1e-8))[:,None,:,None]
    return stand,fall


def threads(j,shared): return 10 if shared and j==3 else min(j+1,3)


def socket(height,neck):
    reach = (height-neck[2])/21
    return np.array([0,neck[1]-1.5*reach,height-11*reach]),reach


def features(add,tri,farther,pair,ring,throat,skin,skull,home,reach,size):
    from ..head import cut as traced
    first = len(tri)
    def portrait(p,t,c,bone,k,uv=None,n=None):
        p = (p-[0,0,human.EYES])*reach+home
        if len(tri)!=first: return add(p,t,c,skull,k,uv,n)
        lower = np.array(throat)
        def jaw(p,t,c,start):
            # Cut below the jaw, higher at the nape. Keep face indices for speech.
            h = (p[:,2]-home[2]-.32*(p[:,1]-home[1]))/reach
            keep = h > -11.8
            # Slide the points just below up to the cut, so that a coarse head ends as evenly as a fine one.
            u,v = np.vstack([t[:,[i,k]] for i in range(3) for k in (i-1,i-2)]).T
            over = keep[u]&~keep[v]
            u,v = u[over],v[over]
            part = (-11.8-h[v])/(h[u]-h[v])
            order = np.argsort(-part,kind="stable")
            u,v,part = u[order],v[order],part[order]
            to = p.copy()
            to[v] += (p[u]-p[v])*part[:,None]
            p,last = to,np.zeros(len(p),bool)
            last[v] = True
            t = t[(keep|last)[t].all(1)&keep[t].any(1)]
            # Walk the actual boundary. A concave rim can double back in angle.
            edge = np.vstack([t[:,[i,i-2]] for i in range(3)])
            edge = edge[h[edge].min(1)<-8]
            _,index,num = np.unique(np.sort(edge,axis=1)@[len(p),1],return_index=True,return_counts=True)
            path = dict(edge[index[num==1]])
            bridge = None
            if path and len(lower):
                rim = [min(path,key=h.__getitem__)]
                while (v:=path.pop(rim[-1],rim[0]))!=rim[0]: rim.append(v)
                rim = np.array(rim)
                from ..body import seam
                both = np.r_[lower,start+rim]
                bridge = both[seam(np.vstack((ring,p[rim])),np.arange(len(lower)),len(lower)+np.arange(len(rim)))]
                throat.extend(start+rim)
                c += (pigment(skin["color"])-c)*around(-h,10,3)[:,None]
            add(p,t,c,skull,k,uv,n)
            if bridge is not None: tri[-1] = np.r_[bridge.ravel(),tri[-1]]
        if pair:
            # Each cut slides its own rim, so add keeps a full row of points for each head.
            jaw(p,traced(3,False)[1],c.copy(),size)
            far = tri.pop()
            farther[len(tri)] = far
        jaw(p,t,c,size+len(p) if pair else size)
    return portrait


def finish_skin(v,start,w,m,j,head):
    skin = w["skin"]
    bare = (v[:,12]<-8.5)&(v[:,12]>-9.6)
    inside = bare&(v[:,12]<-9.36)&(v[:,10]<0)     # teeth, gums and tongue
    bare &= ~inside
    if skin.get("made"):
        v[bare,12] = -32-recipe(skin["made"])
        v[inside,12] += 7
    elif not head or not j:
        roofed = v[bare,10]*(np.flatnonzero(bare)>=start)     # the scalp under hair
        v[bare,10:12] = clay.told(age=m["age"],seed=w["seed"],size=skin.get("pores",1),freckles=skin.get("freckles",.18),roofed=True)
        v[bare,10] += roofed
    else:
        v[bare,12] = -1
        v[inside,12] += 7
        v[v[:,12]==-10,12] = -4.22


def finer(play,b):
    """Cut the face alone, down to the same ring of the neck."""
    from ..head import face
    m,skull,home,reach,lower,start,end,first,last = play.cut
    w,m,throat = play.w,m.copy(),lower.copy()
    rows,tri = [],[]
    def add(p,t,c,bone,k,uv,n):
        tri.append(t.ravel()+start+sum(map(len,rows)))
        rows.append(np.column_stack((p*.01,n,c,np.full(len(p),bone),uv,np.broadcast_to(k,len(p)))))
    portrait = features(add,tri,{},False,b.points[b.ring]*100,throat,w["skin"],skull,home,reach,start)
    play = face(w,m,0,portrait,fine=True)
    v = np.vstack(rows).astype("f4")
    finish_skin(v,0,w,m,1,0)
    return play,v,np.concatenate(tri).astype("u4"),throat


def beneath(v,panels,joints):
    """Which points hair may lie on, and which are of a hood over it. A hand may hold something much larger than the wearer."""
    away = [i for i,name in enumerate(joints) if name.startswith(("hand_","head"))]
    wear = (v[:,9]<len(joints))&~np.isin(v[:,9],away)
    hood = np.zeros(len(v),bool)
    for first,end,q,*_ in panels:
        if q.get("hood") and q.get("_over"):
            wear[first:end+len(q["_edge"][1])] = False
            hood[first:end] = True
    return wear,hood


def combed_at(w,m,points,v,panels,skull,joints,home,reach,j):
    from ..hair import comb, grows, loose_length
    from ..tress import Drape
    if not grows(w): return
    if "_drape" not in m and not w["hair"].get("guides"):
        wear,hood = beneath(v,panels,joints)
        worn = (np.vstack((points,v[wear,:3]*100))-home)/reach
        m["_drape"] = Drape(m["_bare"]-[0,0,human.EYES],worn,(v[hood,:3]*100-home)/reach,loose_length(w))
    return comb(w,m,j)


def tailor(w,b,j,head,names,combed=True,shared=False,fine=False,pair=False):
    """Not `combed`, the hair comes as a function of how near it is seen."""
    from ..head import cut as traced, face
    from ..hair import dyed, loose_length
    # Legs first, what hangs open over what is closed, and a scarf at the end. The rest goes on in the order it is listed.
    def when(g): return 0 if "legs" in g else 1+(g.get("opening",0)>=2.5) if "length" in g else 3 if "wound" in g or g.get("folds") else 2
    hoods = [g for g in w["wear"] if "hood" in g and "length" not in g]
    wear,skin = [dict(g,_layer=i) for i,g in enumerate(sorted((g for g in w["wear"] if g not in hoods),key=when))],w["skin"]
    if any(g.get("size",1)<=0 for g in wear): raise Problem("wear.size","Give a positive circumference in cm or omit size to fit the wearer")
    m = dict(human.MEASURES,male=w["male"],build=w["build"],waist=w["waist"],
             blood=skin["blood"]) | w.get("measures",{}) | w["body"] | w["face"]
    m["age"] = np.clip((w["age"]-34)/51,0,1)
    m["point"] += skin.get("ears",0)
    scale = b.who["height"]/169
    weave = threads(j,shared)
    weaves = (*LOOSE,threads(3,True)) if pair or weave>LOOSE[-1] else LOOSE
    farther = {}                           # the pieces whose corners change on the same set of points
    count,pitch = (108,48,18,8)[j],.74/scale
    joints = list(b.joints)
    at = {k:v*100 for k,v in b.joints.items()}
    anchors = {k:(i,at[k]) for i,k in enumerate(joints)}
    anchors.update({k:anchors[v] for k,v in names.items()},ground=(len(joints),np.zeros(3)))
    rows,tri,size,panels = [],[],0,[]
    bind = None
    def add(p,t,c,bone,k=-5,uv=None,n=None,shade=1,out=None):
        nonlocal size
        p,t = p.reshape(-1,3),t.ravel()
        if n is None: n = clay.normals(p,t.reshape(-1,3))
        if (none := ~n.any(1)).any():         # at a corner sewn flat no triangle has a side, so it takes that of the point beside it
            n = n.copy()
            n[none] = (0,0,1) if none.all() else n[~none][cKDTree(p[~none]).query(p[none])[1]]
        if out is not None and (n*out).sum()<0: n = -n
        x,y,z = p.T
        if uv is None: uv = np.column_stack((x+.37*y,z-.57*y))*10
        if bone is None:
            pool,tree = bind
            bone = -1-pool[tree.query(p)[1]]
        rgb = np.broadcast_to(colour(c),p.shape).copy().astype("f4")
        shade = np.broadcast_to(shade,(len(p),))
        dye = rgb[:,0]<0
        rgb[~dye] *= shade[~dye,None]
        rgb[dye,1] *= shade[dye]
        rows.append(np.column_stack((p*.01,n,rgb,np.broadcast_to(bone,x.shape),uv.reshape(-1,2),np.broadcast_to(k,x.shape))))
        tri.append(t.astype("u4",copy=False)+size)
        size += len(p)

    def patch(p,*args,**kw): add(p,indices(*p.shape[:2]),*args,**kw)

    def cord(line,r,c,bone,k=-6):
        line = np.asarray(line)
        along = norm(np.gradient(line,axis=0))
        side = np.cross(along,[.23,.44,1])
        # Keep the same side of the cord as the tangent passes through the reference direction.
        for i in np.flatnonzero(np.linalg.norm(side,axis=1)<1e-8):
            ref = side[i-1] if i else np.eye(3)[np.argmin(abs(along[i]))]
            side[i] = ref-along[i]*(ref@along[i])
        across = norm(side)
        # Compare after turning round the bend, so an ordinary tight corner keeps its winding.
        half = norm(along[1:]+along[:-1])
        carried = across[:-1]-2*half*np.sum(across[:-1]*half,axis=1,keepdims=True)
        flips = np.sum(across[1:]*carried,axis=1)<0
        across[1:] *= np.cumprod(np.where(flips,-1,1))[:,None]
        a = np.linspace(0,2*np.pi,(8,5,4,3)[j])[:,None]
        patch(line[:,None]+r*(np.cos(a)*across[:,None]+np.sin(a)*np.cross(along,across)[:,None]),c,bone,k)

    def fabric(p,bone,q,a,flat=None):
        z = p[:,:,2]
        mat = cloth(q)
        k = -5-.1*round(4*mat.get("shine",.08))-.01*round(mat.get("rib",0)*8)
        c = q.get("color","color")
        r = np.ptp(p[:,:,0],axis=1).mean()*.5
        uv = xyz(a*r,z-z[0],0)[:,:,:2] if flat is None else flat
        uv = uv*10/mat.get("weave",1.6)
        hem = abs(z-z[0])
        ends = 0 in q.get("_hems",(0,))
        shade = 1-.16*ends*(hem<q.get("hem",1.3))-.15*(np.abs(np.cos(a))*r<q.get("seams",.65))
        fade = ends*np.exp(-hem/2)+.45*np.exp(-abs(np.cos(a))*r)
        if "legs" in q:
            fade += np.exp(-((z-at["calf_l"][2])/9)**2)*np.maximum(0,np.cos(a))**2
            fade += np.exp(-((z-hip)/10)**2)*np.maximum(0,-np.cos(a))
        shade += mat.get("wear",.22)*fade
        if q.get("opening"): shade[:,[0,-1]] *= .62
        shade = shade*q.get("_shade",1)
        if stripes:=q.get("stripes"): shade += .33*np.cos(z*np.pi/stripes)
        if "surface" in mat:
            k = -32-recipe(mat["surface"])
            c = q.get("color","#ffffff")
        if "colors" in mat:
            # A print follows the warp. Sample broad bands of dye at the vertices.
            colours = np.array([pigment(v) for v in mat["colors"]])
            u,v = uv.reshape(-1,2).T*.034/mat.get("scale",1)
            phase = .5+.48*np.sin(u+np.sin(v)*3+mat.get("veins",.4)*np.sin(4*v))
            c = np.stack([np.interp(phase,np.linspace(0,1,len(t)),t) for t in colours.T],1)
        patch(p,c,bone,k,uv,shade=np.maximum(.13,shade.ravel())*(1-.41*q.get("wet",0)))

    # A sleeve, a trouser leg and the trunk all take their widths off the same skin.
    points,laid = b.points*100,[]
    main = np.array(joints)[b.weights.argmax(1)]
    arms = np.char.startswith(main,"upperarm")|np.char.startswith(main,"lowerarm")
    leg = np.isin(main,["thigh_l","thigh_r","calf_l","calf_r"])
    core = np.isin(main,["Root","pelvis","spine_01","spine_02","spine_03","neck_01","clavicle_l","clavicle_r"])
    fingers = ~(core|arms|leg|np.isin(main,["foot_l","foot_r","ball_l","ball_r","head"]))
    waist,shoulder,hip = at["spine_01"][2],at["upperarm_l"][2],at["thigh_l"][2]
    neck = points[b.ring].mean(0)
    top = at["neck_01"][2]-1.5*scale
    shoes = next(q for q in reversed(wear) if "shoe" in q)
    pants = [q for q in wear if "legs" in q]
    tops = [q for q in wear if "length" in q and "span" not in q]
    # A hood is sewn to the neck of what is worn last.
    for g in hoods: tops[-1].update(hood=g["hood"],collar=tops[-1].get("collar",0) or 2.5,_hood={k:g[k] for k in ("color","layers") if k in g})
    # What is worn under something else is pressed against the body.
    for q in [q for q in tops if q.get("top",140)>=135][:-1]: q["pressed"] = True
    sides = [(d,"_"+k) for d,k in ((1,"l"),(-1,"r"))]
    z = points[:,2]
    missing = set(b.who.get("missing",[]))
    ends = {}
    for d,suffix in sides:
        if any(bone+suffix in missing for bone in ("thigh","calf","foot")):
            limb = leg&(points[:,0]*d>0)
            ends[suffix] = z[limb].min() if "thigh"+suffix not in missing and limb.any() else None
    sleeve = max([0]+[q.get("sleeve",56) for q in tops if q.get("top",140)>=135])
    depth = max([3]+[q.get("neck",3) for q in tops])
    show = fingers|neck_skin(b,depth)
    # The open side of a sleeveless bodice runs well below the shoulder. Keep the ribs down to the belly.
    if not sleeve: show |= arms|(core&(z>waist-8*scale))
    # An open jacket covers no chest, and a closed top slides up over the belly when the arms go up.
    covered = any(q.get("top",140)>=135 and q.get("opening",0)<2.5 for q in tops)
    belly = core&(z>waist-8*scale)&(z<(max(waist+16*scale,top+(8-min(q["length"] for q in tops))*scale) if covered else np.inf))
    show |= belly
    show[b.ring] = True
    under = belly*covered*.5*scale
    if any(q.get("collar") and not q.get("hood") for q in tops):
        from .neck import ease
        show |= at_neck(b)
        side = abs(points[:,0])/scale
        under += 1.6*scale*ease(5,9,side)*ease(22,17,side)*ease(-12,-5,(z-top)/scale)
    if not sleeve and any(q.get("top",140)>=135 for q in tops):
        # Give back the shirt allowance in neckline() on exposed shoulders. Keep a little under the binding.
        down,across = (neck[2]-z)/scale,abs(points[:,0])/scale
        under -= 2.1*scale*np.clip(down/3.2,0,1)*np.clip((30-down)/7.5,0,1)*np.clip((21-across)/8,0,1)
        under += core*scale*np.clip((across-12)/8,0,1)*np.clip((shoulder-z)/(10*scale),0,1)
    for d,suffix in sides:
        arm,elbow,wrist = (at[k+suffix] for k in ("upperarm","lowerarm","hand"))
        reach = np.linalg.norm(elbow-arm)+np.linalg.norm(wrist-elbow)
        along = np.where(main=="upperarm"+suffix,(points-arm)@norm(elbow-arm),reach-np.linalg.norm(points-wrist,axis=1))
        side = points[:,0]*d>0
        inside = reach*sleeve/56-along
        # A raised arm slides out of its sleeve as far as the elbow holds it.
        if sleeve:
            show |= side&arms&(inside<.45*sleeve*scale)
            under += side*arms*np.clip(.2*inside+.15*scale,0,.6*scale)*around(sleeve,24,-22)
        ankle = at["foot"+suffix][2]
        hem = min([waist]+[waist-(waist-ankle)*q["legs"]/85 for q in pants]+[top+(q.get("top",140)-140-q["length"])*scale for q in tops])
        if suffix in ends:
            if ends[suffix] is None: continue
            hem = max(hem,ends[suffix])
        if pants: under += side*leg*np.clip(.2*(z-hem)+.15*scale,0,.6*scale)*(z<hem+12*scale)
        if suffix in ends:
            show |= side&leg&(z<hem+6*scale)
            continue
        show |= side&(leg|(main=="foot"+suffix)&(points[:,1]>at["foot"+suffix][1]-scale))&(z<hem+6*scale)&(z>max(ankle-2*scale,scale*(shoes["shoe"]-5)))
        if not shoes["shoe"] or shoes.get("opening"): show |= side&(z<ankle+2*scale)
        if shoes.get("opening"): show &= ~(side&(points[:,1]<at["foot"+suffix][1]-(shoes["opening"]*.6+1.5)*scale)&(z<ankle))
        if shoes["shoe"] and not shoes.get("opening"): show &= ~(side&(z<ankle-2.5*scale))
    # Trim the underlayer before baking, leaving a turn-under inside each cuff.
    def exposed(level):
        t = b.triangles
        if shared and level>=2:
            # Cut the skin that will actually be drawn, including one row inside each opening.
            t = b.coarser[level-2][t]
            t = t[(t!=np.roll(t,1,1)).all(1)]
        return t[show[t].any(1)].ravel()
    t = exposed(j)
    if pair:
        far = exposed(3)
        ids = np.union1d(t,far)
        t,farther[0] = np.searchsorted(ids,t),np.searchsorted(ids,far)
    else: ids,t = np.unique(t,return_inverse=True)
    rgb = np.tile(pigment(skin["color"]),(len(ids),1))
    k = np.full(len(ids),-9.)
    for name,c in w.get("prosthesis",{}).items():
        joint = names.get(name,name)
        mask = (np.sign(points[ids,0])==(1 if joint.endswith("_l") else -1)) & ((arms|fingers)[ids] if "arm" in joint else (z[ids]<hip)&~fingers[ids])
        rgb[mask],k[mask] = pigment(c),-6
    if "gloves" in w: rgb[fingers[ids]],k[fingers[ids]] = pigment(w["gloves"]),-6
    add(points[ids],t,rgb,-ids-1,k,n=b.normals[ids])

    def thin(every,*ends,closed=False):
        """One thread in so many, with those at the ends of every stretch, so pieces still meet."""
        least = 4 if closed else 2          # Three points round a tube and the first one again at the seam.
        return np.unique(np.concatenate([np.rint(np.linspace(a,b,max(least,round((b-a)/every)+1))).astype(int) for a,b in zip(ends,ends[1:])]))

    def cut_panel(p,weft,warp,bone,q,a,pin,closed,seams=(),keep=None,origin=(0,0),layers=1):
        """A piece of cloth where it is put on, with the length of its threads along the rows and between them. layers says
        how many times the cloth lies there, with what stiffens it. keep gives the rows and columns of a looser weave."""
        start = size
        if q.get("_pressed"): flat = unrolled(p)
        else: flat = xyz(*np.broadcast_arrays(np.pad(weft.cumsum(1),((0,0),(1,0))),np.pad(warp.mean(1).cumsum(),(1,0))[:,None]),0)[:,:,:2]+origin
        fabric(p,bone,q,a,flat)
        end = size
        out = rows[-1][:,3:6]
        if ((p-q.get("_round",p.mean(1,keepdims=True))).reshape(-1,3)*out).sum()<0: out *= -1
        h,l = p.shape[:2]
        grid = np.arange(start,end).reshape(h,l)
        # A hem is folded double. What is n times as thick bends n*n*n times as hard.
        layers = q.get("layers",1)*np.broadcast_to(layers,(h,l)).astype("f4")
        for edge in q.get("_hems",(0,-1)):
            far = np.pad(warp.mean(1).cumsum(),(1,0))
            layers = layers+(abs(far-far[edge])<q.get("hem",1.3))[:,None]
        keep = keep or (lambda every:(thin(every,0,h-1),thin(every,0,l-1,closed=closed)))
        picks = {every:keep(every) for every in weaves}
        y,x = (np.arange(k) for k in p.shape[:2])
        if j:
            # The lens can lose threads without losing the normal at a retained stitch.
            def corners(y,x): return grid[y[:,None],x].ravel()[indices(len(y),len(x))]
            y,x = picks[weave]
            tri[-1] = corners(y,x)
            if pair: farther[len(tri)-1] = corners(*picks[weaves[-1]])
        edges = [np.zeros((0,2))]
        if j<2:
            dye = q.get("color","color")
            normal = out.reshape(p.shape)
            for across,edge in [(0,k) for k in q.get("_hems",(0,-1))]+[(1,k) for k in q.get("_sides",())]:
                # Its edge is as thick as the cloth that ends there. It goes where that goes, so each point knows its row and column.
                grids = [g.swapaxes(0,across) for g in (p,normal,layers)]
                k = y if across else x
                line,n,many = (g[edge][k] for g in grids)
                if q.get("_pressed"): many = np.minimum(many,1.5)
                lip = line-n*cloth(q).get("thickness",.16)*many[:,None]
                hem = q.get("hem",1.3)
                turn = hem*norm(grids[0][1 if edge==0 else -2][k]-line)
                patch(np.stack((lip+turn*.53,lip,line)),dye,bone,shade=.82)
                before = size
                cord(line+turn+n*.04,.042,dye,bone)
                def on(inside): return np.stack((np.full(len(k),inside*hem/PITCH if edge==0 else len(grids[0])-1-inside*hem/PITCH),k),1)[:,::1-2*across]
                edges += [on(.53),on(0),on(0),np.repeat(on(1),(size-before)//len(k),0)]
            if q.get("seams",.65):
                for col in (0,-1) if not closed else (l//4,3*l//4):
                    cord(p[y,col]+normal[y,col]*.05,.075,dye,bone)
        for name,label in q.get("sew",{}).items():
            # Edges that share a name are sewn together. The one with more threads is gathered into the other.
            turned = grid[::-1] if "around" in q else grid
            way = dict(top=UP if "around" in q else DOWN,bottom=DOWN if "around" in q else UP,left=LEFT,right=RIGHT)[name]
            edge = dict(top=turned[0],bottom=turned[-1],left=turned[:,0],right=turned[:,-1])[name]
            if label not in partner: partner[label] = edge,way
            else:
                (many,wa),(few,wb) = sorted((partner.pop(label),(edge,way)),key=lambda e:-len(e[0]))
                seams = [*seams,(many,wa,few[np.rint(np.linspace(0,len(few)-1,len(many))).astype(int)],wb)]
        if closed: seams = [(grid[:,0],LEFT,grid[:,-1],RIGHT),*seams]
        panels.append((start,end,dict(q,_edge=(end,np.concatenate(edges)),_weft=weft*.01,_warp=warp*.01,_seams=seams,_faced=np.stack(np.broadcast_arrays(layers**3-1,q.get("_pile",0)),2),_threads=picks),np.broadcast_to(pin,(h,l)).copy(),closed,size))
        return grid

    def measured(path,mask,level=False,part=None,near=7):
        """A tape around the body at any distance along a path. Gives the middle and two axes of a section, and how far
        the body reaches from there each way, with what it already wears on that part."""
        path = np.array(path)
        knots = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
        def axes(h):
            center = np.stack([np.interp(h,knots,col) for col in path.T],-1)
            up = [0,0,1] if level else norm(np.stack([np.interp(h,knots,col) for col in np.gradient(path,knots,axis=0).T],-1))
            x = norm(np.cross([0,1,0],up))
            return center,np.broadcast_to(x,center.shape),np.broadcast_to(np.cross(up,x),center.shape)
        cloud = np.concatenate((points[mask],*[x for k,x in laid if k==part]))
        # What lies past the ends of the path stays past them.
        z = cloud[:,2]
        h = np.interp(z,path[:,2],knots)+z-np.clip(z,path[0,2],path[-1,2]) if level else knots[cKDTree(path).query(cloud)[1]]
        for _ in range(0 if level else 2):
            center,x,y = axes(h)
            h = np.clip(h+((cloud-center)*np.cross(x,y)).sum(1),0,knots[-1])
        center,x,y = axes(h)
        dx,dy = (((cloud-center)*v).sum(1) for v in (x,y))
        # What lies within a few millimetres counts as one height.
        order = np.argsort(h)
        step,first = np.unique((h[order]*3).round(),return_index=True)
        reach = np.maximum.reduceat((dx[:,None]*np.sin(TURN)-dy[:,None]*np.cos(TURN))[order],first)
        def tape(l): return *axes(l),np.stack([(reach-(step/3-k)[:,None]**2/(near*scale)).max(0) for k in np.clip(l,0,knots[-1])])
        return knots[-1],tape

    def ring(center,x,y,reach,u,start=0,side=1):
        """Points at even steps u around what the tape found, from an angle off the front."""
        slope = (np.roll(reach,-1,1)-np.roll(reach,1,1))/(2*TURN[1])
        s,c = np.sin(TURN),np.cos(TURN)
        line = np.stack((reach*s+slope*c,slope*s-reach*c),-1)
        line = np.roll(line,-round(start/TURN[1]),1)
        line = np.concatenate((line,line[:,:1]),1)
        far = np.pad(np.linalg.norm(np.diff(line,axis=1),axis=2).cumsum(1),((0,0),(1,0)))
        out = np.stack([np.stack([np.interp(u*f[-1],f,k) for k in l.T],-1) for f,l in zip(far,line)])
        return center[:,None]+side*out[:,:,:1]*x[:,None]+out[:,:,1:]*y[:,None]

    def hanging(p,center,girth,flare):
        """Cloth that is wider than where it hangs does not stand out. It hangs in folds, as deep as takes up its width."""
        way = p-center[:,None]
        r = np.linalg.norm(way,axis=2).mean(1)
        many = max(4,round(2*np.pi*r[flare.argmax()]/(9*scale)))
        deep = 2*r/many*np.sqrt((girth/(2*np.pi*r)-1).clip(0,1.5))*(flare>0)
        return p+norm(way)*deep[:,None,None]*np.cos(np.linspace(0,2*np.pi*many,p.shape[1]))[None,:,None]

    def wrap(q,path,mask,length,opening=0,part=None):
        """A tube of cloth around a path. The width is what the tape says plus the ease, and never much less than above."""
        if length<=0: raise Problem("wear","Give a positive length or legs in cm")
        far,tape = measured(path,mask,part=part)
        l = np.linspace(far-length,far,max(4,round(length/PITCH)+1))
        center,x,y,reach = tape(l)
        center = center+np.minimum(0,l)[:,None]*np.cross(x,y)
        drop = np.linspace(1,0,len(l))
        hang = q.get("hang",.55)-.13*q.get("wet",0)
        reach = np.maximum(reach,hang*np.maximum.accumulate(reach[::-1],axis=0)[::-1])
        ease = (q.get("ease",1.05)*(1-.4*q.get("wet",0))+cloth(q).get("thickness",.14))*scale
        flare = q.get("flare",0)*scale*drop**1.3
        reach = reach+(ease+.4*flare)[:,None]
        girth = (reach.mean(1)+.6*flare)*2*np.pi
        if "size" in q: girth = np.minimum(girth,q["size"])
        columns = 2*round(max(6,girth.max())/(2*PITCH))+1
        if len(l)*columns*48>=2**31: raise Problem("wear","Cloth exceeds a 2 GB buffer. Split at a seam or shorten length")
        u = np.linspace(0,1,columns)
        if opening: u = (u-.5)*(1-min(.9,opening/girth.min()))+.5
        side = np.radians(q.get("side",0))
        return hanging(ring(center,x,y,reach,u,side),center,girth,flare),girth,2*np.pi*u+side,drop

    def shaft(h,suffix):
        """How far a boot reaches from the shin at some heights, each way: past the heel below, a finger off the leg above."""
        d = 1 if suffix=="_l" else -1
        ankle,knee = at["foot"+suffix],at["calf"+suffix]
        foot = points[(points[:,0]*d>0)&(z<ankle[2]+1.4*scale),0]
        limb = measured([ankle,knee],leg&(points[:,0]*d>0),True)[1](h-ankle[2])[3]
        u = around(h,14,8)[:,None]
        heel = (.43*np.ptp(foot)+.52)*(1+.14*np.cos(TURN)**2)
        return heel*(1-u)+(gaussian_filter1d(limb,4,axis=1,mode="wrap")+1.2*scale)*u

    def spanned(reach):
        """Cloth goes straight from one height to the next that carries it."""
        i = np.arange(len(reach))
        a,b,at = np.meshgrid(i,i,i,indexing="ij")
        k = (a<=at)&(at<=b)&(a<b)
        u = ((at-a)[k]/(b-a)[k])[:,None]
        out = reach.copy()
        np.maximum.at(out,at[k],reach[a[k]]*(1-u)+reach[b[k]]*u)
        return out

    def sewn(p,girth=None,span=6):
        """The lengths of the threads of a piece, along its rows and between them."""
        weft = np.linalg.norm(np.diff(p,axis=1),axis=2)
        # The warp is cut flat. It spans the hollows of the body and does not dip into them.
        at,h = np.arange(len(p)-1),len(p)-1
        a,z = np.maximum(0,at-span),np.minimum(h,at+span+1)
        warp = np.linalg.norm(p[z]-p[a],axis=2)/(z-a)[:,None]
        if girth is not None: weft *= (girth/np.maximum(1e-6,weft.sum(1)))[:,None]
        return weft,warp

    def make(q,p,girth,a,drop,closed=True,bone=None,pin=0):
        """A tube on its own, held at the top."""
        weft,warp = sewn(p,girth)
        weft = weft*(1+.6*bool(q.get("pleats",0)))
        for h in q.get("gathers",()): warp = warp*(1+.18*np.exp(-((drop[1:]-h)/.09)**2))[:,None]
        pin = np.zeros(p.shape[:2])
        if "pins" in q: pin[-1,np.rint(np.asarray(q["pins"])*(p.shape[1]-1)).astype(int)] = .3
        else: pin[-4:] = .1
        return cut_panel(p,weft,warp,bone,q,np.broadcast_to(a,p.shape[:2]),pin,closed)

    def surface(mask):
        pool = np.flatnonzero(mask)
        return pool,cKDTree(points[pool])
    trunk = bind = surface(core|leg)
    def bodice(q):
        """Front and back, sewn at the shoulders, with sleeves set into the holes between them."""
        ease = (q.get("ease",1.05)*(1-.3*q.get("wet",0))+.4)*scale
        gap = q.get("opening",0)*scale
        # The seam ends on the bone, a little inside the joint. A lowered arm takes it further out. With no sleeve to hold it
        # there it ends where the shoulder still slopes to the neck, and its edge is cut short so it lies on the skin.
        bare = q.get("sleeve",56)<=0
        joint = abs(at["upperarm_l"][0])
        tip = joint-3.2*scale
        # The holes for the arms end a little below the armpit, where the skin between arm and chest looks down.
        pit = z[(abs(abs(points[:,0])-joint)<6*scale)&(z>shoulder-22*scale)&(z<shoulder)&(b.normals[:,2]<-.6)]
        # On a broad chest the two sides touch and no normal points down. Follow the root of the arm itself.
        if bare or not len(pit):
            border = b.triangles[core[b.triangles].any(1)&arms[b.triangles].any(1)]
            low = z[border].min(initial=shoulder)
        else: low = np.median(pit)
        low -= (3 if bare else 1.6+.5*q.get("ease",1.05))*scale
        # However short it is, a hand's breadth is left below the armpits.
        hem = min(top-q["length"]*scale,low-8*scale)
        torso = core|(leg&(z>hip-20*scale))
        # The line the sleeves are set into dips under the arm.
        rise = .3*(shoulder-low)
        far,tape = measured([[0,0,0],[0,0,low+rise]],torso,True,0)
        heights = np.linspace(hem,low+rise,max(4,round((low+rise-hem)/PITCH)+1))
        center,x,y,reach = tape(heights)
        drop = np.linspace(1,0,len(heights))
        # It falls straight past the waist, and a cut has no bumps.
        reach = np.maximum(reach,q.get("hang",.96)*np.maximum.accumulate(reach[::-1],axis=0)[::-1])
        wider = np.maximum.reduce([np.roll(np.pad(reach,((9,9),(0,0)),mode="edge"),k,0)[9:-9] for k in range(-9,10,3)])
        reach = gaussian_filter1d(wider,4,axis=0,mode="nearest")
        # What a skirt needs to clear the hips.
        flare = q.get("flare",0)*scale*np.clip((waist-heights)/max(1,waist-hem),0,1)**1.3
        reach = reach+ease+.4*flare[:,None]
        if q.get("belt"): reach -= (ease-.4)*np.exp(-((heights-waist)/(3*scale))**2)[:,None]
        girth = (reach.mean(1)+.6*flare)*2*np.pi
        if "size" in q: girth *= q["size"]/girth[-1]
        half = max(16,round(girth.max()/(2*PITCH)))
        columns = 2*half+1
        u = np.linspace(0,1,columns)
        u = (u-.5)*(1-min(.9,gap/girth.min()))+.5
        p = ring(center,x,y,reach,u)
        weft,warp = sewn(p,girth-gap)
        p = hanging(p,center,girth,flare)
        # The holes for the arms start a hand's breadth wide, on the side of the chest however wide the shoulders are.
        edge = p[-1]
        wide = .86*edge[:,0].max() if bare else min(.87*joint,.96*edge[:,0].max())
        f = min(half-10,max(6,int(np.argmax(edge[:,0]>wide))))
        k = min(half-2,max(f+8,int(half-np.argmax(edge[:half][::-1][:,0]>wide))))
        side = f+(k-f+1)//2
        if not bare:
            # A sleeve is only as wide as the arm, however deep the chest is.
            root = points[arms&(abs(abs(points[:,0])-joint)<2*scale),1]
            root = round((np.ptp(root)*.5+.5*ease)/PITCH)
            f,k = max(f,side-root),min(k,side+root)
        column = np.minimum(np.arange(columns),np.arange(columns)[::-1])
        dip = np.clip(1-abs(column-side)/(side-f),0,1)
        # Round like a hole. A corner would stand out over the arm.
        dip = rise*dip*(2-dip)
        binding = bare and not gap and not q.get("collar")
        lower = dip
        if binding:
            # A deep V needs room below its point, all the way to the seam with the tube.
            below = min(.45*(heights[-1]-hem),heights[-1]-top+(q.get("neck",3)+8)*scale)
            lower = dip+max(0,below)*np.maximum(0,1-(column/max(1,f-4))**2)**2
        lower = (hem+(heights-hem)[:,None]*(1-lower/(heights[-1]-hem))-hem)/(heights[1]-heights[0])
        row = np.minimum(lower.astype(int),len(p)-2)
        u_ = (lower-row)[:,:,None]
        cols_ = np.arange(columns)
        p = p[row,cols_]*(1-u_)+p[row+1,cols_]*u_

        def laid_on(g):
            # Lay the binding against the ribs and shoulder, never on the arm.
            pool,tree = trunk
            d,i = tree.query(g,8)
            i = pool[i]
            w = np.exp(-((d-d[...,:1])/(1.8*scale))**2)
            w /= w.sum(-1,keepdims=True)
            out = norm((w[...,None]*b.normals[i]).sum(-2))
            off = ((points[i]*w[...,None]).sum(-2)-g)*out
            return out*(off.sum(-1,keepdims=True)+.36*scale)

        if bare:
            # Take up the ease under the arm and let it out again down the side.
            fit = np.exp((heights-heights[-1])/(12*scale))
            high = fit>.05
            p[high] += laid_on(p[high])*fit[high,None,None]
            p[:,:,0] *= 1-.12*fit[:,None]*(edge[:,0]/edge[:,0].max())**4
        row,u_ = row[:,:-1],u_[:,:-1,0]
        weft = np.hypot(weft[row,cols_[:-1]]*(1-u_)+weft[row+1,cols_[:-1]]*u_,np.diff(p[:,:,2],axis=1))
        snug,warp = sewn(p)
        if bare: weft += fit[:,None]*(.91*snug-weft)
        buttoned = gap<2.5*scale
        # A closed or belted bodice returns to its cut. A loose front must not follow the legs.
        pin = .0002 if not gap or q.get("belt") else 0
        radius = np.ptp(points[b.ring,0])*.5
        nape = radius+(1.2+.22*max(0,q.get("neck",3)-3))*scale
        shade = np.ones(p.shape[:2])
        if bare:
            tip = min(joint-2.8*scale,nape+5.5*scale)
            nape = max(radius,tip-max(4.6,4.9*scale))
            pin = pin+fit[:,None]**2*(.005+.25*dip/rise)
            shade[-1,f:k+1] = shade[-1,columns-1-k:columns-f] = .6
        # Leave a thread for the shoulder and at least three columns round the back of the neck.
        if tip-nape<=PITCH/2:
            tip = min(joint,nape+PITCH)
            nape = min(nape,tip-PITCH)
        across = min(max(1,round((tip-nape)/PITCH)),f-3,(columns-2*k-3)//2)
        if binding:
            # A flared hem carries more threads than the chest. Keep all of them
            # around the armholes and gather the excess between the straps.
            limit = max(3,round(tip/PITCH))
            def gather(n): return np.linspace(0,n,min(n,limit)+1).round().astype(int)
            keep = min(max(across,4),f,half-k)
            take = np.r_[gather(f-keep)[:-1],np.arange(f-keep,k+keep),half-gather(half-k-keep)[::-1]]
            take = np.r_[take,columns-1-take[-2::-1]]
            weft = np.add.reduceat(weft,take[:-1],axis=1)
            p,u,pin,shade,warp = p[:,take],u[take],pin[:,take],shade[:,take],warp[:,take]
            f,k,half = np.searchsorted(take,[f,k,half])
            columns = len(take)
        barrel = size+np.arange(p.size//3).reshape(p.shape[:2])
        seams = [(barrel[:,0],LEFT,barrel[:,-1],RIGHT)] if buttoned else []
        # Front and back keep the same threads where they meet on the shoulder, and the one the sleeve is closed at.
        pit = f+(k-f+1)//2
        def some(every):
            t = partial(thin,every)
            rim = partial(thin,max(1,every-1)) if binding else t
            strap = np.linspace(0,across,max(1,across//every)+1).round().astype(int) if binding else t(0,across)
            cols = np.concatenate((rim(0,f-across),f-strap,t(f,pit),t(pit,k),k+strap,rim(k+across,half)))
            return np.unique(np.concatenate((cols,columns-1-cols)))
        cut_panel(p,weft,warp,None,dict(q,_hems=(0,),_shade=shade,_sides=() if buttoned else (0,-1)),2*np.pi*np.broadcast_to(u,p.shape[:2]),pin,False,seams,lambda every:(thin(every,0,len(p)-1),some(every)),
                  layers=1+4*(abs(heights-waist)<.5*q.get("belt",-9)*scale+PITCH)[:,None])
        # The line of the neck and that of the shoulders.
        cloud = np.concatenate((points[core if bare else core|arms],*[x for k,x in laid if k==0]))
        turned = q.get("collar") and not q.get("hood")
        fit = None
        fitted = turned and buttoned
        set_in = fitted and not bare and not q.get("pressed")
        if fitted:
            angles = np.linspace(0,2*np.pi,2*(f+half-k-2*across)+1)
            fit = neckband(b,angles,q["collar"]*scale,scale)
        # A closed stand holds the yoke in place. Give its shoulder threads
        # the full span to the joint without taking threads from the neck.
        if set_in: tip = joint
        def ridge(x):
            high = cloud[:,2]-((abs(cloud[:,0])-x[:,None])**2)/(3*scale)
            # The neck rises above the shoulder and must not lift the shoulder seam with it.
            if turned: high[:,cloud[:,2]>top+3*scale] = -np.inf
            i = high.argmax(1)
            return high.max(1)+.3*scale,cloud[i,1]
        fronts = {way:ground_of(cloud[:,[0,2,1]]*[1,1,way],5*scale) for way in (-1,1)}
        def face(x,h,way): return way*(fronts[way](np.stack((x,h),-1).reshape(-1,2)).reshape(x.shape)+.4*scale)
        up = max(8,round((shoulder+5*scale-low-rise)/PITCH))
        # The shoulder seam is one clean line from the neck to the bone.
        over = np.linspace(nape,tip,24)
        over = [np.polyfit(over,x,2) for x in ridge(over)]
        t = np.linspace(0,1,up+1)[:,None]
        pieces = {}
        if binding: high = ground_of(cloud,3*scale)
        def bound(g,way):
            """One quarter, from the middle to the armhole. Measure the scoop on the skin."""
            m = g.shape[1]-1-across
            deep = q.get("neck",3) if way<0 else .8
            z0 = top+(1.3-deep)*scale
            y0 = face(np.zeros(1),np.array([z0]),way)[0]
            # Meet each skin tangent halfway round the bend. The pins allow
            # for the tuck under a sleeveless top and the push of the skin.
            def lay(p,lift=0):
                d,i = trunk[1].query(p,20)
                i = trunk[0][i]
                w = np.exp(-((d-d[...,:1])/(1.2*scale))**2)
                w /= w.sum(-1,keepdims=True)
                out = norm((b.normals[i]*w[...,None]).sum(-2))
                off = ((points[i]-p[...,None,:])*(b.normals[i]+out[...,None,:])*.5).sum(-1)
                return p+out*((w*off).sum(-1,keepdims=True)-.28*scale+lift)
            def spaced(line,n):
                along = np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
                return np.stack([np.interp(np.linspace(0,along[-1],n),along,x) for x in line.T],1)
            # Measure the shoulder across the ridge, ending on the existing armhole.
            inner = min(g[-1,-1,0]-.55*PITCH*across,max(nape+.55*scale,radius+1.6*scale))
            x = np.linspace(inner,g[-1,-1,0],across+1)
            y = np.full_like(x,g[-1,-1,1])
            lift = .9*scale*np.sin(.5*np.pi*np.linspace(0,1,across+1))[:,None]
            seam = lay(lay(xyz(x,y,high(np.stack((x,y),1)))),lift)
            seam += np.linspace(0,1,len(seam))[:,None]**3*(g[-1,-1]-seam[-1])
            seam = spaced(seam,len(seam))
            start,end = np.array([0,y0,z0]),seam[0]
            u = np.linspace(0,1,101)[:,None]
            v = 1-u
            # A deeper cut leaves the centre on a slant, but still enters the strap tangentially.
            point = np.clip((deep-10)/6,0,1)
            a = start+(end-start)*[.67,.2*point,.44*point]
            c = end+(start-end)*[0,.79,.08]
            edge = v**3*start+3*v**2*u*a+3*v*u**2*c+u**3*end
            x = edge[:,0].copy()
            for _ in range(4):
                edge = gaussian_filter1d(lay(edge),2,axis=0,mode="nearest")
                edge[:,0] = x
            edge = lay(edge,-.1*scale*v if way>0 else 0)
            edge += u**4*(end-edge[-1])
            edge[:,0] -= v[:,0]**3*edge[0,0]
            edge = spaced(edge,m+1)
            # Carry each successive row outwards around the curve, then down the chest.
            line = np.concatenate((edge,seam[1:]))
            base = g[0].copy()
            u = (1-t)[:,:,None]
            cloth = line+u*(base-line)
            cloth += (g[:,-1:]-cloth[:,-1:])*np.linspace(0,1,len(line))[None,:,None]**4
            normal = norm(b.normals[trunk[0][trunk[1].query(line,10)[1]]].mean(1))
            out = norm(np.cross(np.gradient(line,axis=0),normal))*(-way)
            out = gaussian_filter1d(out,1.25,axis=0,mode="nearest")
            out[0,0] = 0
            step = norm(out)*PITCH
            first = lay(line+step,.2)
            first[0,0] = 0
            near = np.clip((np.arange(len(line))-m)/across,0,1)[:,None]
            for _ in range(4):
                cloth = lay(cloth,.35+.5*scale*near)
                cloth[0],cloth[-1],cloth[:,-1] = base,line,g[:,-1]
                cloth[:,0,0] = 0
                for _ in range(5):
                    cloth[1:-1,1:-1] = .25*(cloth[1:-1,:-2]+cloth[1:-1,2:]+cloth[:-2,1:-1]+cloth[2:,1:-1])
                    cloth[-2,:m+1] += .55*(first[:m+1]-cloth[-2,:m+1])
            # Keep the armhole and let its turn die out across the strap.
            g += (cloth-g)*(1-near**2)*np.minimum(1,t*2.5)[:,:,None]
            for k,row in enumerate(g[1:-1],1):
                ease = min(1,2*k/up)
                row[:m+1] += ease*(spaced(row[:m+1],m+1)-row[:m+1])
                row[m:] += ease*(spaced(row[m:],across+1)-row[m:])
            g[-1] = line
        def yoke(name,cols,way):
            """From the armholes up to the shoulders and the neck. cols are the columns of the tube below."""
            base = p[-1,cols]
            n = len(cols)
            both = name=="back"
            inner = n-(1+both)*across
            def round_(line):
                deep = q.get("neck",3)*scale if way<0 else .8*scale
                zs,ys = (np.polyval(x,[nape]) for x in over)
                bow = np.cos(line*np.pi/2)
                if turned: zs = np.minimum(zs,top+.7*scale)
                power = .4 if bare and way<0 else 1.5
                return np.stack((nape*np.sin(line*np.pi/2),ys[0]+(neck[1]+way*nape-ys[0])*bow,zs[0]-(zs[0]-(top+1.3*scale-deep))*bow**power),1)
            # Its threads go up evenly spaced all along the neck and on to the bone.
            def evenly(way_,line,count):
                long = np.pad(np.linalg.norm(np.diff(way_(line),axis=0),axis=1).cumsum(),(1,0))
                return np.interp(np.linspace(0,long[-1],count),long,line)
            line = np.linspace(-1 if both else 0 if buttoned else np.arcsin(min(.9,gap/2/nape))*2/np.pi,1,400)
            if name=="right": line = line[::-1]*-1
            if fitted:
                m,foot = f-across,fit[0,0]
                curve = foot[m:-m][::-1] if both else foot[:inner] if name=="left" else foot[-inner:]
            else: curve = round_(evenly(round_,line,inner))
            def side_(line): return np.stack((sx:=nape+line*(tip-nape),*(np.polyval(x,sx) for x in over[::-1])),1)
            slope = evenly(side_,np.linspace(0,1,100),across+1)[1:]
            def seam(sign,point):
                slopes = side_(slope)*[sign,1,1]
                if turned:
                    # Ease the shoulder seam into the foot of the stand.
                    before = side_(np.array([0]))[0]*[sign,1,1]
                    slopes += (point-before)*np.linspace(1,0,across+1)[1:,None]**2
                return slopes
            if name=="left": curve = np.concatenate((curve,seam(1,curve[-1])))
            elif name=="right": curve = np.concatenate((seam(-1,curve[0])[::-1],curve))
            else: curve = np.concatenate((seam(1,curve[-1])[::-1],curve[::-1],seam(-1,curve[0])))
            g = base+(curve-base)*t[:,:,None]
            # Narrower between chest and shoulder, where the arm needs room, by as much all the way across.
            g[:,:,0] *= 1-(.65 if bare else 1.7)*scale/wide*np.sin(np.pi*t)
            edge = np.concatenate((slope[::-1]*(both or name=="right"),np.zeros(inner),slope*(both or name=="left")))[-n if name=="left" else 0:][:n]
            skin_y = face(g[:,:,0],g[:,:,2],way)
            if bare:
                strap = np.clip((curve[:,2]-shoulder)/(6*scale),0,1)
                g[:,:,1] += (skin_y-g[:,:,1])*(1-strap*t**6)*np.minimum(1,6*t)
                g += laid_on(g)
                g[:] = gaussian_filter1d(g,1.1,axis=1,mode="nearest")
                g[1:-1] = gaussian_filter1d(g,1.2,axis=0,mode="nearest")[1:-1]
                if not both and buttoned: g[:,0 if name=="left" else -1,0] = 0
                g[0] = base
                if binding:
                    if name!="right": bound(g[:,n//2::-1] if both else g,way)
                    if name!="left":
                        right = g[:,n//2:] if both else g[:,::-1]
                        right[:,:,0] *= -1
                        bound(right,way)
                        right[:,:,0] *= -1
            else:
                # Carry a fitted yoke around the shoulder all the way to the
                # sleeve. Cutting across it shortens the back of the armhole.
                room = 1 if set_in else 1-edge**2
                g[:,:,1] += (way*np.maximum(way*skin_y,way*g[:,:,1])-g[:,:,1])*(1-t**6)*np.minimum(1,8*t)*room
            grid = size+np.arange(g.size//3).reshape(g.shape[:2])
            wf,wp = sewn(g)
            wp *= .91 if bare else .97
            if bare: wf *= .90
            join = [(barrel[-1,cols],UP,grid[0],DOWN)]
            if name=="right":
                g0 = pieces["left"][0]
                if buttoned: join.append((g0[:,0],LEFT,grid[:,-1],RIGHT))
            if both:
                m = across+1
                join += [(grid[-1,:m],UP,pieces["left"][0][-1,::-1][:m],UP),(grid[-1,-m:],UP,pieces["right"][0][-1,:m][::-1],UP)]
            pieces[name] = grid,g
            pin = np.zeros(g.shape[:2])
            # A bound armhole holds on to the shoulder. A shirt hangs from the nape.
            holes = [at for at,here in ((0,name!="left"),(n-1,name!="right")) if here]
            if bare:
                pin[:] = .002
                pin[:,holes] = .055
                pin[-1] = .18
            elif both:
                pin[-3:,n//2-5:n//2+6] = .02
                if not buttoned: pin[-1] = .02
            layers = 1
            piece = dict(q,_hems=(),seams=0,opening=0)
            if binding:
                # The doubled edge holds the first rows together, easing off into the yoke.
                i = np.arange(n)
                edge = np.maximum(0,across-np.min(abs(i[:,None]-holes),axis=1))
                dist = np.hypot(edge,np.arange(up,-1,-1)[:,None])
                taper = 3.5
                if not both:
                    taper += np.clip((q.get("neck",3)-10)*.38,0,4)*np.exp(-(g[-1,:,0]/(6*scale))**2)
                tape = np.exp(-(dist/taper)**2)
                tape[:,holes] = 0
                pin = np.maximum(pin,.93*tape)
                piece["_binding"] = tape>.025
                piece["_strap"] = not sleeve and not q.get("pressed") and q.get("top",140)>=135
                layers = 1+.7*tape
                wf = np.maximum(.5*PITCH,wf*(1+.08*tape[:,:-1]))
                lengths = np.linalg.norm(np.diff(g,axis=0),axis=2)
                wp += tape[1:]*(.94*lengths-wp)
                np.maximum(wp,.5*PITCH,out=wp,where=tape[1:]>0)
            if turned and buttoned and q.get("buttons") and not both:
                # A placket is doubled and stitched to the chest.
                layers = 1+(abs(g[:,:,0])<1.6*scale)
                pin = np.maximum(pin,.08*(layers>1))
            if turned: pin[-1,edge==0] = .08 if fitted else .005
            # The edge of the armhole is folded in and stitched down. It shows where the shoulder ends.
            shade = np.ones(g.shape[:2])
            shade[:,holes] = .6
            sides_ = [k for k,here in ((0,name=="left" and not buttoned or bare and name!="left"),(-1,name=="right" and not buttoned or bare and name!="right")) if here]
            piece.update(_yoke=name if turned else None,_sides=sides_,_shade=shade)
            cut_panel(g,wf,wp,None,piece,np.broadcast_to(np.where(way<0,0,np.pi),g.shape[:2]),pin,False,join,lambda every:(thin(every,0,up),np.flatnonzero(np.isin(cols,some(every)))),(weft[-1,:cols[0]].sum(),warp.mean(1).sum()),layers=layers)
        c = np.arange(columns)
        yoke("left",c[:f+1],-1)
        yoke("right",c[-f-1:],-1)
        yoke("back",c[k:columns-k],1)
        if q.get("sleeve",56)>0:
            for d,suffix in sides:
                if ("left_" if d>0 else "right_")+"arm" in w.get("missing",[]) or "upperarm"+suffix in b.who.get("missing",[]): continue
                (fg,fp),(bg,bp) = pieces["left" if d>0 else "right"],pieces["back"]
                # Around the hole from under the arm: forward, up the front, over the shoulder and down the back.
                rim = np.arange(f,k+1) if d>0 else columns-1-np.arange(f,k+1)
                mid = len(rim)//2
                ways = [(barrel[-1,rim[1:mid+1]][::-1],UP,p[-1,rim[1:mid+1]][::-1]),
                        (fg[:,-1 if d>0 else 0],RIGHT if d>0 else LEFT,fp[:,-1 if d>0 else 0]),
                        (bg[::-1,0 if d>0 else -1][1:],LEFT if d>0 else RIGHT,bp[::-1,0 if d>0 else -1][1:]),
                        (barrel[-1,rim[mid:-1]][::-1],UP,p[-1,rim[mid:-1]][::-1])]
                hole = np.concatenate([part[2] for part in ways])
                n1,n2,n3 = np.cumsum([len(part[0]) for part in ways[:3]])
                def stay(every,rim=rim,mid=mid,ends=(n1,n2,n3)):
                    stays,rows = np.flatnonzero(np.isin(rim,some(every))),thin(every,0,up)
                    return np.unique(np.concatenate((mid-stays[stays<=mid],ends[0]+rows,ends[1]-1+up-rows,ends[2]-1+len(rim)-1-stays[stays>=mid])))
                sleeve_in(q,d,suffix,ways,hole,stay,set_in)
        lefthand,righthand,behind = (pieces[k][1] for k in ("left","right","back"))
        laid.extend((0,x.reshape(-1,3)) for x in (p,lefthand,righthand,behind))
        q["_front"] = [np.concatenate((p[:,c],(righthand if c<0 else lefthand)[1:,c])) for c in (-3,0,2)]
        if q.get("collar"):
            parts = [(pieces["left"],c[:f+1],slice(0,f-across+1)),(pieces["back"],c[k:columns-k],slice(across+1,-across-1)),(pieces["right"],c[-f-1:],slice(across,None))]
            line,cols,ids = (np.concatenate(x) for x in zip(*((g[-1,some_],at_[some_],grid[-1,some_]) for (grid,g),at_,some_ in parts)))
            stand = collar_on(q,line,ids,buttoned,(lefthand,righthand,behind,across,fit),lambda every:np.flatnonzero(np.isin(cols,some(every))))
            if not turned: q["_front"] = [np.concatenate((x,stand[1:,c])) for x,c in zip(q["_front"],(-3,0,2))]
        return p

    def collar_on(q,line,ids,buttoned,yoke,cols):
        """A stand sewn to the line of the neck, closed round it, and the fall that is folded over it, with its two points. A hood
        that is down falls as a bag behind."""
        high = q["collar"]*scale
        n = len(line)
        if q.get("hood"):
            low = line.mean(0)
            axis = norm(neck-low)
            rise = (line-low)@axis
            way = norm(line-low-rise[:,None]*axis)
            rim = points[b.ring]-neck
            round_ = ((rim@way.T)-np.stack([np.linalg.norm(rim-(rim@v)[:,None]*v-(rim@axis)[:,None]*axis,axis=1)**2/6 for v in way],1)).max(0)
            tall = min(high,3.2*scale)
            top_ = low+(rise+tall)[:,None]*axis+(neck-low-((neck-low)@axis)*axis)*.5+way*(round_+.55*scale)[:,None]
            m = max(4,round(tall/PITCH)+1)
            u = np.linspace(0,1,m)[:,None,None]
            stand = line*(1-u)+top_*u
        else:
            left,right,back,across,fit = yoke
            m,h = 5,max(9,round(1.6*high/PITCH)+1)
            stand,fall = (p[0] for p in rolled(left[None],right[None],back[None],across,high,scale,m,h,fit))
        grid = size+np.arange(m*n).reshape(m,n)
        a = np.zeros((m,n))
        plain = dict(q,seams=0,opening=0,hem=.45,_pressed=not q.get("hood"))
        seams = [(ids,UP,grid[0],DOWN)]
        if buttoned: seams.append((grid[:,0],LEFT,grid[:,-1],RIGHT))
        cut_panel(stand,*sewn(stand),None,dict(plain,_over=not q.get("hood"),_hems=(),_sides=() if buttoned else (0,-1)),a,a,False,seams,lambda every:(thin(every,0,m//2,m-1),cols(every)),layers=2)
        if buttoned and not q.get("hood") and q.get("buttons") and j<3:
            # The throat button rides on the stand, not on the chest below.
            at_ = m//2
            y = norm(stand[-1,0]-stand[0,0])
            normal = norm(np.cross(stand[at_,1]-stand[at_,-2],y))
            before = size
            button(stand[at_,0],normal,y,q,.12,min(scale,high/2.65))
            panels[-1][2]["_edge"] = before,np.tile([at_,0],(size-before,1))
            panels[-1] = (*panels[-1][:-1],size)
        if q.get("hood"):
            front = abs(np.linspace(1,-1,n))[:,None]**4
            side = np.where(np.arange(n)<n//2,1,-1)[:,None]
            height = ground_of(np.concatenate([x for part,x in laid if part==0]),1.2*scale)
            out = norm(way*[1,1,.2])
            hood = q.get("hood",0)*scale*np.cos(np.pi/2*np.linspace(-1,1,n))[:,None]**2.5
            depth = np.maximum(2*high,hood)
            h = max(6,round(depth.max()/PITCH)+1)
            step = depth/(h-1)
            rows_ = [top_]
            for i in range(1,h):
                q0 = rows_[-1]+step*norm(out*((.55 if i<3 else .12)+hood/depth*(1.1-1.7*i/h))+[0,0,-1]+side*front*[.42,0,0])
                ground = height(q0[:,:2])+.6*scale
                # One smooth line, as shears cut it.
                lift_ = gaussian_filter1d((ground-q0[:,2]).clip(0),4)[:,None]
                q0 = q0+lift_*[0,0,1]+np.minimum(lift_,step)*out*[1,1,0]*.8
                rows_.append(rows_[-1]+step*norm(q0-rows_[-1]))
            fall = np.stack(rows_)
            # Leave the mouth of the bag open at the nape for hair to fall into.
            opening = around(hood[:,0]/depth[:,0],.5,.8)*around(loose_length(w),14,12)
            pin = opening*around(np.arange(h)[:,None],3,-6)
            room = opening*around(np.linspace(0,1,h)[:,None],.4,-.7)
            fall[:,:,0] *= 1+.22*room
            fall[:,:,1] += 4*scale*room
            sewn_at = opening==0
            plain.update(_pile=1)
            weft,warp = sewn(fall)
        else:
            plain.update(_roll=(across,high,scale,fit is not None))
            weft,warp = sewn(fall,span=0)
            pin = 0
            sewn_at = slice(None) if fit is None else None
        base = size+np.arange(n)
        seams = [] if sewn_at is None else [(grid[-1,sewn_at],UP,base[sewn_at],DOWN)]
        cut_panel(fall,weft,warp,None,dict(plain|q.get("_hood",{}),_over=True,_hems=(-1,),_sides=(0,-1)),np.zeros((h,n)),pin,False,seams,lambda every:(thin(every,0,h//2,h-1),cols(every)),layers=2)
        laid.append((0,fall.reshape(-1,3)))
        return stand

    def sleeve_in(q,d,suffix,ways,hole,stay,set_in):
        nonlocal bind
        bind = surface(arms&(d*points[:,0]>0))
        limb = tuple(joint+suffix for joint in ("hand","lowerarm","upperarm"))
        path = [at[joint] for joint in limb]
        far,tape = measured(path,arms&(points[:,0]*d>0),part=d)
        arm = np.linalg.norm(np.diff(path,axis=0),axis=1)
        axis = norm(np.array(path[2])-path[1])
        ends = arm[0]+(hole-path[1])@axis
        cuff = far*(1-q.get("sleeve",56)/56)
        long = q.get("sleeve",56)>45
        dense = np.linspace(cuff,ends.max()+1,120)
        center,x,y,reach = tape(np.minimum(dense,far-12*scale))
        center += (np.maximum(0,dense-far+12*scale)[:,None]+np.minimum(0,dense)[:,None])*np.cross(x,y)
        flesh = reach.mean(1)*2*np.pi
        biceps = flesh[np.argmin(abs(dense-(far-11*scale)))]+2*np.pi*(q.get("ease",1.05)*.45+.4)*scale
        cut = biceps*np.interp(dense,[0,arm[0],far-10*scale],[.66,.84,1])
        cut = np.maximum(cut,flesh+(4 if cloth(q).get("stretch",0)<.4 and not q.get("pressed") else 2)*scale)
        band = q.get("cuff",0)*scale*long
        if long: cut = np.where(dense<cuff+(band or 5*scale),np.maximum(flesh+(2.5 if band else 4.5)*scale,.6*biceps*(not band)),cut)
        n = len(hole)
        u = np.linspace(0,1,n)
        table = ring(center,x,y,reach+((cut-flesh)/(2*np.pi))[:,None],u,-np.pi/2,d)
        m = max(4,round((ends.max()-cuff)/PITCH)+1)
        run = np.linspace(0,1,m)
        # Rows are square to the arm at the cuff and follow the hole at the top.
        elbow = min(max(cuff+1,arm[0]),ends.min()-2)
        bent = np.clip((elbow-cuff)/(np.median(ends)-cuff),.05,.9)
        h = np.where(run[:,None]<bent,cuff+(elbow-cuff)*run[:,None]/bent,elbow+(ends-elbow)*(run[:,None]-bent)/(1-bent))
        g = np.stack([np.stack([np.interp(h[:,i],dense,table[:,i,axis]) for axis in range(3)],1) for i in range(n)],1)
        last = np.clip((run-bent)/(1-bent),0,1)[:,None,None]**2
        # Start the cap on the fitted armhole. Where the hole cuts inside
        # the shoulder, start around the arm and let the seam draw it in.
        cap = g+last*(hole-g[-1])
        if set_in: g = cap
        across,warp = sewn(cap,span=30)
        # Ease the bell of the cap into the hole. Where the fitted shoulder
        # is wider, each thread must span it as well as clear the arm.
        weft = np.hypot(np.interp(h.mean(1),dense,cut)[:,None]/(n-1),np.diff(h,axis=1))
        weft *= 1+(np.linalg.norm(np.diff(hole,axis=0),axis=1).sum()/weft[-1].sum()-1)*np.clip((run-.8)/.2,0,1)[:,None]**2
        if set_in: weft = np.maximum(weft,across)
        # An arm needs length to bend.
        warp *= 1+.05*long*(run[1:]<bent)[:,None]
        # Leave room either side of the underarm seam to lift the arm. Full ease at the seam itself folds into a flap.
        below = np.cos(2*np.pi*u)
        warp *= 1+(run[1:]>=bent)[:,None]*below*np.where(below>0,.12-.08*below,.04)
        grid = size+np.arange(g.size//3).reshape(m,n)
        join = [(grid[:,0],LEFT,grid[:,-1],RIGHT)]
        done = 0
        for line,facing,_ in ways:
            join.append((grid[-1,done:done+len(line)],UP,line,facing))
            done += len(line)
        cuffed = h.mean(1)<cuff+band
        cut_panel(g,weft,warp,None,dict(q,_limb=(limb,m*n),_hems=(0,),_shade=np.where(np.arange(m)<m-1,1,.6)[:,None],hem=.5 if band else q.get("hem",1.3),opening=0),np.pi*(2*u-.5)[None]*np.ones((m,1)),np.zeros((m,n)),False,join,lambda every:(thin(every,0,m-1),stay(every)),
                  layers=1+2*cuffed[:,None])
        if band and j<3:
            c = q.get("color","color")
            onto(g,np.flatnonzero(cuffed),np.arange(n),.12,c)
            # It closes on the side of the little finger, towards the back.
            at_ = round(.3*n)
            button(g[2,at_],out_of(g)[2,at_]*1.0,norm(g[3,at_]-g[2,at_]),q,.2)
            panels[-1] = (*panels[-1][:-1],size)
        laid.append((d,g.reshape(-1,3)))
        bind = trunk

    def out_of(p):
        """The way out of a piece of cloth at every point."""
        n = norm(np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
        return n if ((p-p.mean(1,keepdims=True))*n).sum()>0 else -n

    def onto(p,r,c,lift,dye,edge=0,out=None,**kw):
        """A second layer sewn on to rows r and columns c of a piece, as thick as lift, with a line of thread inside its edge."""
        if len(r)<2 or len(c)<2: return
        # It is woven as closely as what it is sewn to, and a loose weave cuts deeper into what lies on it.
        lift = lift+.1*j
        r,c = (np.asarray(k)[thin((1,2,3,3)[j],0,len(k)-1)] for k in (r,c))
        out = (out_of(p) if out is None else out)[r][:,c]
        piece = p[r][:,c]+out*lift
        # Down to the cloth below it all around.
        wall = np.ones(piece.shape[:2])
        rim,wall,way = (np.pad(x,((1,1),(1,1))+((0,0),)*(x.ndim-2),mode="edge") for x in (piece,wall,out))
        wall[1:-1,1:-1] = 0
        patch(rim-way*lift*1.3*wall[:,:,None],dye,None,out=way.reshape(-1,3),shade=1-.45*wall.ravel(),**kw)
        if edge and j<2:
            inner = piece*.86+.14*piece[len(r)//2,len(c)//2]
            cord(np.concatenate((inner[:-1,0],inner[-1,:-1],inner[::-1,-1]))+.03*out[0,0],edge,dye,None)
        return piece

    def button(at_,n,y,q,lift,size=1):
        t = np.linspace(0,2*np.pi,13)
        x = np.cross(y,n)
        disc = at_+n*(lift+np.array([0,.15,.15,.09]))[:,None,None]+size*np.array([.56,.56,.42,.01])[:,None,None]*(np.cos(t)[:,None]*x+np.sin(t)[:,None]*y)
        patch(disc,q.get("buttonsColor","#473533"),None,-6)

    def trimmings(q,p,c):
        if j>2: return
        fronts = q["_front"]
        lift = .1+2*cloth(q).get("thickness",.14)
        if q.get("buttons") and q.get("opening",0)<2.5:
            # The strip ends at the neckline.
            strip = np.stack(fronts,1)
            if q.get("collar") and not q.get("hood") and q.get("top",140)>=135:
                n = norm(np.cross(strip[:,2]-strip[:,0],np.gradient(strip[:,1],axis=0)))
                lift = min(.34,lift)
                buttons = np.linspace(.1,1,q["buttons"])[:-1]
            else:
                n = out_of(p)[:,0]
                n = np.concatenate((n,np.repeat(n[-1:],len(strip)-len(n),0)))
                buttons = np.linspace(.1,.985 if q.get("collar") else .9,q["buttons"])
            onto(strip,np.arange(len(strip)),np.arange(strip.shape[1]),lift,c,.045,np.repeat(n[:,None],strip.shape[1],1))
            for i in buttons:
                i = min(round(i*(len(strip)-1)),len(strip)-2)
                button(strip[i,strip.shape[1]//2],n[i],norm(strip[i+1,1]-strip[i,1]),q,lift)
        if belt:=q.get("belt"):
            r = np.flatnonzero(abs(p[:,0,2]-waist)<.5*belt*scale+PITCH*.5)
            onto(p,r,np.arange(p.shape[1]),.3+cloth(q).get("thickness",.14),q.get("buttonsColor","#533428"),k=-6)
        for i in range(q.get("pockets",0)):
            wide = p.shape[1]
            cols = np.arange(wide//20,wide//20+max(3,round(13/PITCH)))
            # Below the waist, but a short jacket has them above its hem.
            middle = max(waist-(9 if not belt else 11)*scale-16*(i//2),p[0,0,2]+(11+16*(i//2))*scale)
            r = np.flatnonzero(abs(p[:,0,2]-middle)<7*scale)
            onto(p,r,cols if i%2==0 else wide-1-cols,lift+.1,c,.09)

    throat,screen,partner = np.searchsorted(ids,b.ring).tolist(),[],{}
    legs = [(d,k) for d,k in sides if ends.get(k,0) is not None]
    for layer,q in enumerate(pants):
        # Cut each half in one piece from the inseam round the outside. Below the fork its two edges meet each other, above
        # it those of the other half.
        fork = z[(abs(points[:,0])<2.5*scale)&(core|leg)].min()-2.3*scale
        ease = q.get("ease",1.05)*scale+layer*.5
        band = waist-4.5*scale
        _,seat_tape = measured([[0,0,0],[0,0,band]],core|leg,True,near=2.5)
        halves = []
        for d,suffix in legs:
            bind = surface((leg|core)&(d*points[:,0]>=-.1))
            bones = tuple(k+suffix for k in ("foot","calf","thigh"))
            ankle,knee,thigh = [at[k] for k in bones]
            path = np.array([ankle,knee,[knee[0]+(thigh-knee)[0]*(fork-knee[2])/(thigh-knee)[2],thigh[1],fork]])
            hem = waist-(waist-ankle[2])*q["legs"]/85
            if suffix in ends: hem = max(hem,ends[suffix])
            _,limb = measured(path,leg&(points[:,0]*d>0),True)
            def length(z): return np.interp(z,path[:,2],np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()])
            low = max(hem,ankle[2]+2.5*scale)
            n = max(4,round((fork-hem)/.7)+1)
            # A leg longer than the way to the shoe starts pushed together below the knee.
            drop = np.linspace(hem,fork,n)
            laps = np.where(drop<knee[2],np.interp(drop,[hem,min(knee[2],fork)],[low,min(knee[2],fork)]),drop) if hem<knee[2] else drop
            found = list(limb(length(laps)))
            if suffix not in ends and shoes["shoe"] and not shoes.get("opening"):
                # Over a shoe or the shaft of a boot, not through it.
                found[3] = np.where((laps<shoes["shoe"]*scale+1)[:,None],np.maximum(found[3],shaft(laps,suffix)+.6),found[3])
            outward = found[3].mean(1)*2*np.pi
            # The seat hangs over the top of the thigh. A leg is cut to the thigh.
            outward = np.minimum(outward,1.04*np.interp(fork-9*scale,drop,outward))
            wide = outward[-1]+2*np.pi*ease
            if "size" in q: wide = max(q["size"]*.6,outward[-1]+1)
            cut = np.interp(drop,[ankle[2],knee[2],fork-12*scale,fork],[.72*wide,.8*wide,.95*wide,wide])+2*np.pi*q.get("flare",0)*scale*np.clip((fork-drop)/max(1,fork-hem),0,1)**2
            cut = np.maximum(cut,outward+(2 if cloth(q).get("stretch",0)<.4 else 0))
            columns = 2*round(cut.max()/1.4)+1
            u = np.linspace(0,1,columns)
            lower = ring(*found[:3],found[3]+((cut-outward)/(2*np.pi))[:,None],u,-np.pi/2,d)
            lower[:,:,0] = d*np.maximum(d*lower[:,:,0],.0)
            rise = np.linspace(fork,band,max(4,round((band-fork)/.7)+1))[1:]
            c,x,y,reach = seat_tape(rise)
            about = reach.mean(1)*np.pi+np.interp(rise,[hip,band],[.8*ease,0])*np.pi
            reach = gaussian_filter1d(gaussian_filter1d(spanned(reach),4,axis=0,mode="nearest"),3,axis=1,mode="wrap")
            upper = ring(c,x,y,reach+np.interp(rise,[hip,band],[.8*ease,0])[:,None],u*.5,0,d)
            upper[:,[0,-1],0] = 0
            turn = np.sin(np.pi/2*np.clip((rise-fork)/(9*scale),0,1))[:,None,None]
            flatly = lower[-1:]+(upper-lower[-1:])*turn
            flatly[:,:,2] = rise[:,None]
            p = np.concatenate((lower,flatly))
            weft,warp = sewn(p)
            warp[:n-1] = np.maximum(warp[:n-1],((fork-hem)/(n-1)))
            wide = np.pad(cut,(0,len(rise)),mode="edge")/np.maximum(1e-6,weft.sum(1))
            weft *= (wide+(1-wide)*np.pad(turn.ravel(),(n,0)))[:,None]
            # Straight does not mean wider.
            weft[n:] *= np.minimum(1,1.03*about/weft[n:].sum(1)*(1+3*(1-turn.ravel())))[:,None]
            # Room to sit in, from the side seam to the middle of the back.
            warp[n-1:] *= 1+.1*np.clip(2*u-1,0,1)**1.5
            pin = np.zeros(p.shape[:2])
            pin[-6:] = .003
            grid = size+np.arange(p.shape[0]*p.shape[1]).reshape(p.shape[:2])
            joins = [(grid[:n,0],LEFT,grid[:n,-1],RIGHT)]
            halves.append(grid[n-1:])
            laid.append((0,p[p[:,:,2]>hip-20*scale]))
            if len(halves)==2: joins += [(halves[0][:,k],facing,halves[1][:,k],facing) for k,facing in ((0,LEFT),(-1,RIGHT))]
            # The band and the facing of the fly.
            layers = np.ones(p.shape[:2])
            layers[-6:] = 3
            layers[n+4:] += np.clip(1-np.arange(columns)*PITCH/(5*scale),0,1)
            cut_panel(p,weft,warp,None,dict(q,_limb=(bones,n*columns),_hems=(0,),_lining=True),np.pi*(2*u-.5)[None]*np.ones((len(p),1)),pin,False,joins,
                      lambda every:(thin(every,0,n-1,len(p)-1),thin(every,0,columns-1,closed=True)),layers=layers)
            if j<3:
                dye = q.get("color","color")
                onto(p,np.arange(len(p)-6,len(p)),np.arange(columns),.14,dye,.05)
                for k in range(q.get("pockets",0)//2):
                    seat = np.flatnonzero(abs(p[:,0,2]-(band-13*scale-k*15*scale))<6.5*scale)
                    broad = round(13*scale/PITCH)      # on narrow trousers it moves in from the seam at the back
                    onto(p,seat,np.arange(broad)+max(0,min(round(.68*columns),columns-broad)),.12,dye,.05)
                panels[-1] = (*panels[-1][:-1],size)
    def cover(q):
        nonlocal bind
        q = dict(q,_lining=True)
        bind = trunk
        gap = q.get("opening",0)
        if q.get("top",140)<135:
            begin = top+(q["top"]-140)*scale
            p,girth,a,drop = wrap(dict(q,hang=q.get("hang",.86)),[[0,0,h] for h in np.linspace(min(hip-5*scale,begin-1),begin,6)],core|(leg&(z>hip-8*scale)),q["length"]*scale,gap,0)
            make(q,p,girth,a,drop,not gap)
            laid.append((0,p[p[:,:,2]>hip-20*scale]))
            q["_front"] = [p[:,k] for k in (-3,0,2)]
        else: p = bodice(q)
        c = q.get("color","color")
        trimmings(q,p,c)
        panels[-1] = (*panels[-1][:-1],size)
    for q in tops:
        if when(q)<2: cover(q)
    for d,suffix in sides:
        if suffix in ends: continue
        bind = surface((leg|core)&(d*points[:,0]>=0))
        ankle,knee = at["foot"+suffix],at["calf"+suffix]
        shoe = anchors["foot"+suffix][0]
        foot = points[(points[:,0]*d>0)&(z<ankle[2]+1.4*scale)]
        low,high = foot.min(0),foot.max(0)
        height = shoes["shoe"]
        sole,heel = shoes.get("sole",1.65 if height else 0),shoes.get("heel",.85 if height else 0)
        dye,rubber = shoes.get("color","#413234"),shoes.get("rubber","#292329")
        # From heel to toe, closest where it is round.
        opening = shoes.get("opening",0)
        def rounded(a,b,n): return a+(b-a)*(.5-.5*np.cos(np.pi*np.linspace(0,1,n)))
        n = (33,25,15,13)[j]
        brink = .05,opening/25+.12
        u = (np.concatenate((rounded(0,brink[0],3)[:-1],rounded(*brink,n//2+2),rounded(brink[1],1,n//2+2)[1:])) if opening else rounded(0,1,n))[:,None]
        def end(u,long,left=0): return np.sqrt(1-(1-left)*np.clip(1-u/long,0,1)**2.2)
        half = .5*np.ptp(foot[:,0])+.6
        y = high[1]+1-u*(np.ptp(foot[:,1])+2.8)
        x = (low[0]+high[0])*.5-d*.1*half*u**3
        r = half*np.interp(u,[0,.2,.4,.7,.9,1],[.8,.84,.89,1,.95,.86])*end(u,.17)*end(1-u,.24)
        spring = 1.1*u**7
        lift = heel*around(u,.37,-.4)+spring
        if sole:
            # One solid piece with a hollow under the arch.
            wide,tall = np.array([[0,0],[.9,0],[.97,.08],[1,.25],[1,.88],[.97,1],[.9,1],[0,1]]).T
            wide,tall = np.r_[wide,-wide[-2::-1]],np.r_[tall,tall[-2::-1]]
            tread = spring+min(heel,1)*.8*around(u,.33,.1)*around(u,.6,-.12)
            patch(xyz(x+r*1.05*wide,y,tread+(lift+sole-tread)*tall),rubber,shoe,-6)
        if height:
            # Trousers go over a boot or into it, never both: a long leg hides the shaft.
            boot = not opening and min([waist]+[waist-(waist-ankle[2])*q["legs"]/85 for q in pants])>.6*height*scale
            high = ankle[2]*np.interp(u,[0,.25,.44,.66,1],[*([.1,.1,.8] if boot else [.55,.55,.85] if opening else [.8]*3),.52,.44])*end(u,.17,.6)*end(1-u,.2,.3)
            # Where the foot goes in, the upper ends in a rim and goes down again inside.
            a = np.linspace(-1,1,(33,25,17,13)[j])[None]
            hole = 0
            if opening:
                hole = .66*np.sqrt(np.clip(1-((2*u-sum(brink))/(brink[1]-brink[0]))**2,0,1))
                a = np.sign(a)*np.where(abs(a)<.5,abs(a)*2*hole,hole+(abs(a)*2-1)*(1-hole))
                # That rim is level all around.
                high = high/np.cos(np.pi/2*hole)**.7
            up = np.cos(np.pi/2*a)**.7*np.where(abs(a)<hole-.02,.1,1)
            # The sole stands out a little all around.
            patch(xyz(x+.95*r*np.sin(np.pi/2*a),y.mean()+.965*(y-y.mean()),lift+.6*sole+high*up),dye,shoe,-6,out=[0,0,1])
            if boot:
                top_ = max(ankle[2]+1,height*scale)
                around_ = np.linspace(0,2*np.pi,(49,41,25,17)[j])
                # Its rim is rolled in.
                h,less = np.array([*[(k,0) for k in np.linspace(.6*sole,top_,8)],(top_+.3,.12),(top_+.25,.45),(top_-1,.6)]).T[:,:,None]
                rad = np.stack([np.interp(around_,TURN,k,period=2*np.pi) for k in shaft(np.minimum(h,top_)[:,0],suffix)])-less
                # Above the ankle the shaft bends with the shin.
                axis = ankle+(h-ankle[2])*(knee-ankle)/(knee[2]-ankle[2])
                p = xyz(axis[:,:1]+rad*np.sin(around_),axis[:,1:2]-rad*np.cos(around_),h)
                # Below it stands around the heel of the shoe.
                close = 1-around(h,.6*ankle[2]+sole,.8*ankle[2])
                p[:,:,1] += (y[0]-.45-p[:,:,1].max(1,keepdims=True))*close
                p[:,:,0] += (axis[:,:1]-p[:,:,0])*(1-.9*r[abs(u[:,0]-.2).argmin()]/rad.max(1,keepdims=True))*close
                bones = -1-bind[0][bind[1].query(p)[1]]
                patch(p,dye,np.where(h>ankle[2]+(1 if top_>ankle[2]+4 else 99),bones,shoe).ravel(),-6,shade=np.repeat(1-.5*(less[:,0]>.3),p.shape[1]))
            if j<2 and shoes.get("laces"):
                for i in range(4):
                    for sign in (-1,1):
                        dx = np.linspace(-2.6,2.6,6)
                        h = ankle[1]-11+i*1.65+sign*.34*dx
                        cord(xyz(np.interp(h,y[::-1,0],x[::-1,0])+dx,h,.9*sole+np.interp(h,y[::-1,0],(lift+high)[::-1,0])-.15*dx*dx),.13,shoes.get("rubber","#937d66"),shoe,-5)
        for strap in shoes.get("straps",[]):
            a = np.linspace(-np.pi/2,np.pi/2,(29,25,17,13)[j])
            some = foot[abs(foot[:,1]-ankle[1]-strap)<1.5]
            left,right = some[:,0].min(),some[:,0].max()
            patch(xyz((left+right)*.5+((right-left)*.5+.3)*np.sin(a),ankle[1]+strap+np.array([[-1],[1]]),.8*sole+(some[:,2].max()+.3-.8*sole)*np.cos(a)**.7),dye,shoe,-6)
    def tube(pos,bone,q,steps=count,angle=0):
        # Height, radius, front and back of each ring in the resting pose.
        z,r,f,h,x = np.array(pos).T[:,:,None]
        if q.get("folds"): steps = max(6,round(2*np.pi*r.max()/pitch))
        a = np.linspace(0,2*np.pi,steps+1)[None,:]+angle
        if gap:=q.get("gap"):
            if len(gap)!=len(pos): raise Problem("wear.gap","Give one angle from the front for each row")
            edge = np.radians(gap)[:,None]
            a = edge+(1-edge/np.pi)*a
        p = xyz(x+r*np.sin(a),(h+f)/2-(h-f)*.5*np.cos(a),z)
        if q.get("on") in ("head","neck"):
            if q["on"]=="head":
                p *= [m["width"],max(1,m["depth"]),1+.58*(m["forehead"]-1)]
            else: p *= [scale,scale,1]
            if brim:=q.get("brim"):
                u = np.linspace(-1,1,steps+1)
                line = xyz(8.6*u,1-11*np.sqrt(1-.89*u*u),4.3-.54*u*u)
                lip = line+xyz(0,-brim*(1-u**4),-1+.45*u*u)
                patch(attach(np.stack((line,lip,lip+[0,0,.36],line+[0,0,.36]))),q.get("color","color"),bone)
        if q.get("folds") or j<2 and "trim" in q:
            from scipy.interpolate import PchipInterpolator
            distance = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=2).mean(1).cumsum()]
            distance += np.arange(len(p))*1e-6
            p = PchipInterpolator(distance,p)(np.linspace(0,distance[-1],max(4,round(distance[-1]/pitch)+1)))
            a = np.arctan2(p[:,:,0],.8-p[:,:,1])%(2*np.pi)
        p = attach(p)
        for panel in ([p,p[:,::-1]*[-1,1,1]] if q.get("mirror") else [p]):
            if folds:=q.get("folds"): make(q|dict(gathers=np.linspace(.8,.2,int(np.ceil(folds)))),panel,None,a,np.linspace(1,0,len(p)),not gap,bone)
            else:
                fabric(panel,bone,q,a)
                if shared and j>=2 and not gap:
                    # The two ends of a ring have different cloth coordinates but one normal.
                    normal = rows[-1][:,3:6].reshape(panel.shape)
                    normal[:,[0,-1]] = norm(normal[:,0]+normal[:,-1])[:,None]

    def wound(q):
        """A strip of cloth laid round the body along a way of angles, heights, the width it takes up there and maybe the
        width it is cut there. It is folded lengthwise, each turn lies over the ones before, and friction holds it."""
        if q.get("on") not in anchors: raise Problem("wear.on","Attach to "+", ".join(anchors))
        way = np.array([(*r,q.get("width",r[2]))[:4] for r in q["wound"]],float)
        if way[:,2:].min()<=0: raise Problem("wear.wound","Give widths above 0")
        middle,legs = anchors[q["on"]][1],int(q.get("folds",0))+1
        from scipy.interpolate import PchipInterpolator
        way = PchipInterpolator(np.arange(len(way)),way*[np.pi/180,*[reach if q["on"]=="head" else scale]*3])(np.linspace(0,len(way)-1,40*len(way)))
        thick = max(1.1,cloth(q).get("thickness",.16)+.1)
        # How far everything reaches from the middle each way at any height, with what is worn there.
        low = way[:,1].min()-way[:,2].max()
        cloud = np.concatenate((points[core|leg|arms&(points[:,2]>shoulder-12*scale)],crown[0]*100,*[x.reshape(-1,3) for k,x in laid if k==0]))-middle
        out = cloud[:,:1]*np.sin(TURN)-cloud[:,1:2]*np.cos(TURN)
        aside = cloud[:,:1]*np.cos(TURN)+cloud[:,1:2]*np.sin(TURN)
        out = np.where(out>0,out-aside**2/(8*scale),0)
        field = np.stack([(out-(cloud[:,2:]-l)**2/(7*scale)).max(0) for l in np.arange(low,way[:,1].max()+way[:,2].max()+1)]).clip(1)
        field = gaussian_filter1d(gaussian_filter1d(field,1.5,axis=0),2,axis=1,mode="wrap")
        field = np.concatenate((field,field[:,:1]),1)
        def far_out(a,h): return map_coordinates(field,[h-low,a%(2*np.pi)/TURN[1]],order=1,mode="nearest")
        def lay(way,over,down,out):
            """The strip at some fractions down from its upper edge, each some way out. On a shoulder it lies, it does not stand."""
            a,h,wide,_ = way.T
            r = far_out(a,h)
            go = norm(np.stack((np.gradient(a)*r,np.gradient(h)),1))*(1 if a[-1]>a[0] else -1)
            a,h = a-.5*wide*go[:,1]/r,h+.5*wide*go[:,0]
            r = far_out(a,h)
            line = [(a,h,r)]
            for _ in range(16):
                step = wide/16
                step = step/np.sqrt(1+((far_out(a+step*go[:,1]/r,h-step*go[:,0])-r)/step)**2)
                a,h = a+step*go[:,1]/r,h-step*go[:,0]
                r = far_out(a,h)
                line.append((a,h,r))
            k = np.minimum((down*16).astype(int),15)
            line = np.array(line)
            a,h,r = np.moveaxis(line[k]+(line[k+1]-line[k])*(down*16-k)[:,None,None],1,0).transpose(0,2,1)
            r = r+over[:,None]+out
            return xyz(r*np.sin(a),-r*np.cos(a),h)+middle
        def section(way,u):
            # Laps that lie on each other. What is wider than its place stands out in the middle.
            wide,cut = way[:,2:].T
            v = u*legs%1
            bulge = 2/np.pi*wide*np.sqrt((cut/legs/wide-1).clip(0,2))
            return abs((u*legs+1)%2-1),u*legs*thick+bulge[:,None]*np.sin(np.pi*v)
        plain = np.linspace(0,1,9)
        rest_ = 0*way[:,0]
        line = lay(way,rest_,plain,0)[:,4]
        far = np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
        wide = way[:,2]
        met = (np.linalg.norm(line[:,None]-line,axis=2)<.45*(wide[:,None]+wide))&(far[:,None]-far>2*wide[:,None])
        # Each turn goes over the ones before.
        turn = (np.diff(met.astype(int),axis=1,prepend=0)>0).sum(1)
        over = turn*(section(way,np.linspace(0,1,40*legs))[1].max(1)+.4)
        over = gaussian_filter1d(maximum_filter1d(over,9).astype(float),6)+.5*thick
        far = np.r_[0,np.linalg.norm(np.diff(lay(way,over+.5*legs*thick,plain,0),axis=0),axis=2).mean(1).cumsum()]
        m,n = (max(6,round(l/PITCH)+1) for l in (far[-1],way[:,3].max()))
        t,u = np.linspace(0,far[-1],m),np.linspace(0,1,n)
        way,over = np.stack([np.interp(t,far,k) for k in way.T],1),np.interp(t,far,over)
        p = lay(way,over,*section(way,u))
        # Where it goes round it may be tucked in or sewn on. Its ends hang free.
        pin = np.zeros((m,n))
        around_ = abs(np.gradient(way[:,1]))<.7*far[-1]/(m-1)
        held = np.rint(np.asarray(q.get("pins",[]))*(n-1)).astype(int)
        pin[np.ix_(around_,held)] = .1
        held = np.unique((0,*held,n-1))
        flat = xyz(*np.broadcast_arrays((u-.5)*way[:,3:],t[:,None],0.))
        weft = np.repeat(way[:,3:]/(n-1),n-1,1)
        # It is pulled snug.
        warp = np.full((m-1,n),.92*far[-1]/(m-1))
        # The right side of the last lap is the one that shows.
        if legs%2<1: p,flat,pin,warp,held = *(x[:,::-1] for x in (p,flat,pin,warp)),n-1-held[::-1]
        cut_panel(p,weft,warp,None,dict(q,_flat=flat.reshape(-1,3),_round=np.where(p==p[:,-1:] if legs%2 else p==p[:,:1],middle+[0,0,1]*(p-middle),p),_sides=(0,-1),seams=0),np.zeros((m,n)),pin,False,keep=lambda every:(thin(every,0,m-1),thin(every,*held)))
        laid.append((0,p.reshape(-1,3)))

    def snug(line,free,lift):
        """A line laid on the body and what is worn there, where it is free, and the way out along it."""
        some = core|arms
        under = cKDTree(points[some])
        worn = np.concatenate((points[some],*[x.reshape(-1,3) for _,x in laid]))
        near = cKDTree(worn)
        for _ in range(3):
            out = norm(gaussian_filter1d(b.normals[some][under.query(line,12)[1]].mean(1),3,axis=0,mode="nearest"))
            off = worn[near.query(line,200)[1]]-line[:,None]
            high = (off*out[:,None]).sum(2)
            beside = np.linalg.norm(off-high[:,:,None]*out[:,None],axis=2)
            high = np.where(beside<2*scale,high,-99).max(1)
            line = line+out*gaussian_filter1d(np.where(high>-99,high+lift,0),2,mode="nearest")[:,None]*free
        return line,out

    skull = anchors["head"][0]
    home,reach = socket(b.who["height"],neck)
    anchors["head"] = skull,home
    anchors["neck"] = anchors["neck"][0],np.array([0,neck[1],top])
    start = size
    if fine is None:
        before = sum(map(len,tri))
        lower = throat.copy()
    portrait = features(add,tri,farther,pair,points[b.ring],throat,skin,skull,home,reach,start)
    play = face(w,m,head if shared else min(head,2),portrait,fine=fine)
    if fine is None:
        play.cut = (m.copy(),skull,home,reach,lower,start,size,before,sum(map(len,tri)))
    # What cloth meets of the head and the neck is the same from near and far.
    take,t = traced(2,False)
    p = m["_bare"][np.minimum(take,len(m["_bare"])-1)]-[0,0,human.EYES]
    some = (take<len(m["_bare"]))&(p[:,2]-.32*p[:,1]>-14)
    crown = ((p*reach+home)[some]*.01,clay.normals(p,t)[some])
    swing = len(joints)
    portrait_end = size
    for q in sorted(wear,key=lambda q:q.get("on")!="head"):
        if any(q is k for k in tops) and when(q)==2: cover(q)
        for part in q.get("panels",[]):
            piece = q|part
            if chain:=part.get("around"):
                if "path" in part or "outline" in part: raise Problem("wear.panels","Use around with length and flare, or path with outline")
                if any(k not in anchors or k=="ground" for k in chain): raise Problem("wear.panels.around","Give joints from "+", ".join(anchors))
                path = [anchors[k][1] for k in chain[::-1]]
                span = np.linalg.norm(np.diff(path,axis=0),axis=1)
                mask = np.isin(main,[joints[anchors[k][0]] for k in chain[:-1]])
                if not mask.any() or not span.all(): raise Problem("wear.panels.around","Choose separate joints on the body, such as upperarm_l and lowerarm_l")
                bind = surface(mask)
                gap = piece.get("opening",0)
                make(piece,*wrap(piece,path,mask,part["length"]*scale if "length" in part else span.sum(),gap),not gap)
                continue
            if "path" not in part: raise Problem("wear.panels","Give path in cm or around with joint names")
            path = np.array(part["path"],float)
            distance = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
            width = distance[-1]
            depth,left,right = np.array(part.get("outline",[[0,0,width],[part.get("length",66),0,width]])).T
            if not width or depth[0]!=0 or np.any(np.diff(depth)<=0) or np.any(right<=left):
                raise Problem("wear.panels","Give a path between distinct points and outline rows [drop,left,right] from 0 down, left before right")
            h,l = [max(4,int(np.ceil(d/(pitch)))+1) for d in (depth[-1],max(width,max(right-left)))]
            if h*l*48>=2**31: raise Problem("wear.panels","Cloth exceeds a 2 GB buffer. Split at a seam or shorten the path")
            u,y = np.linspace(0,1,l),np.linspace(0,depth[-1],h)[:,None]
            x = np.interp(y,depth,left)*(1-u)+np.interp(y,depth,right)*u
            flat = xyz(x*(1+piece.get("ease",0)/width),y,0)[:,:,:2]
            brink = np.stack([np.interp(u*width,distance,k) for k in path.T],1)
            p = brink+(x-width*u)[:,:,None]*(path[-1]-path[0])/width
            p += y[:,:,None]*np.asarray(part.get("fall",[0,0,-1]))
            # Only a plate keeps its place. Cloth hangs from its pins.
            pin = np.full((h,l),.29*cloth(piece).get("stiff",.35)**6)
            pin[0,np.rint(np.asarray(piece.get("pins",[0,1]))*(l-1)).astype(int)] = 1
            if "on" in part and part["on"] not in anchors: raise Problem("wear.panels.on","Attach to "+", ".join(anchors))
            bind = trunk
            joint = anchors[part["on"]][0] if "on" in part else None
            p,sizes = p*scale,[np.linalg.norm(np.diff(flat,axis=k),axis=2)*scale for k in (1,0)]
            if "press" in piece:
                # A strap is pulled snug over whatever is worn there, from one end to the other.
                line,out = snug(gaussian_filter1d(p.mean(0),2,axis=0,mode="nearest"),np.clip(np.minimum(u,1-u)*width/6,0,1)[:,None],max(.2,cloth(piece).get("thickness",.14)+.9-piece["press"]))
                aside = norm(np.cross(out,np.gradient(line,axis=0)))
                aside *= np.sign((aside*(p[-1]-p[0])).sum())
                p = line+(y-y.mean())[:,:,None]*scale*aside
                sizes[0] = np.broadcast_to(.97*np.linalg.norm(np.diff(p,axis=1),axis=2).mean(0),sizes[0].shape)
            cut_panel(p,*sizes,joint,piece,np.broadcast_to(u,(h,l)),pin,False)
        if partner: raise Problem("wear.panels.sew","Give each seam twice. Missing a partner for "+", ".join(partner))
        if "span" in q:
            from .drape import mantle
            p,flat = mantle(q)
            p = (p+np.asarray(q.get("offset",0)))*scale+[0,points[core,1].max(),shoulder]
            pin = np.zeros(p.shape[:2])
            pin[0] = 1
            cut_panel(p,*(np.linalg.norm(np.diff(flat,axis=k),axis=2)*scale for k in (1,0)),anchors["chest"][0],q,np.zeros(p.shape[:2]),pin,False)
        if "wound" in q:
            bind = trunk
            wound(q)
            # The folds were those of the strip. What it is wound round is a cap.
            q = {k:v for k,v in q.items() if k not in ("wound","folds")}
        if not any(k in q for k in ("rows","shape","sculpture","cord","lens")): continue
        if q.get("on") not in anchors:
            raise Problem("who.wear.on","Attach to "+", ".join(anchors))
        bone,anchor = anchors[q["on"]]
        if "swing" in q:
            if bone!=len(joints): raise Problem("who.wear","Use swing on ground, or turn the joint with pose")
            swing += 1
            bone = swing
        R = rotate(*q.get("turn",[0,0,0])).T
        def attach(p):
            p = p@R+np.asarray(q.get("offset",0))
            if "grip" in q:
                if bone>=len(joints) or not joints[bone].startswith("hand_"): raise Problem("wear.grip","Attach a grip to hand_l or hand_r")
                suffix = joints[bone][-2:]
                p = p@body.frame(anchor-at["middle_01"+suffix],at["index_01"+suffix]-at["pinky_01"+suffix]).T
            return p*(reach if bone==skull else 1)+anchor
        c = q.get("color","accent")
        if "cord" in q: cord(attach(np.asarray(q["cord"])),q.get("radius",.45),c,bone)
        if "lens" in q:
            rx,rz = q["lens"]
            r = q.get("radius",.15)
            theta = np.linspace(0,2*np.pi,count+1)
            for sign in (-1,1):
                x = 3.35*m["spacing"]+rx*np.sin(theta)
                rim = xyz(sign*x,m["_brow"]-.55+.042*x*x,rz*np.cos(theta))
                cord(attach(rim),r,c,bone)
                if j<2:
                    glass = rim.mean(0)+np.array([0,-.38,0])
                    patch(attach(np.stack((rim,np.broadcast_to(glass,rim.shape)))),c,bone,-7.35)
                cord(attach(np.array([rim[count//4],[sign*7.4,-6,.3],[sign*7.7,0,.7],[sign*7.6,2,-.3]])),r,c,bone)
                cord(attach(np.array([[0,m["_brow"]-1.1,.6],rim[3*count//4+1]])),r,c,bone)
        if "rows" in q: tube([[*r,0][:5] for r in q["rows"]],bone,q)
        if "shape" in q or "sculpture" in q:
            from ..direct import primitive
            from .. import sculpture
            parts = sculpture.load(q["sculpture"]).meshes.values() if "sculpture" in q else [primitive(q["shape"],0,None,q.get("tube",.06))]
            for part in parts:
                factor = np.asarray(q.get("scale",1))
                if np.any(factor<=0): raise Problem("who.wear.scale","Use a positive scale, such as 0.3")
                p = attach(part.positions*factor*100)
                if q.get("reading"): screen.extend(range(size,size+len(p)))
                add(p,getattr(part,"corners",np.arange(len(p))),q.get("color","accent"),bone,-6,n=None if "grip" in q else norm(part.normals/factor)@R)
        if bone==skull: portrait_end = size
    v = np.vstack(rows).astype("f4")
    # The pressed yoke, collar and its trimmings stay with the chest as the neck turns.
    for a,_,q,_,_,end in panels:
        if q.get("_yoke") or q.get("_pressed"): v[a:end,9] = anchors["chest"][0]
    # Comb last, in the same centimetres as the vault. Include bare skin behind openings.
    comb = partial(combed_at,w,m,points,v,panels,skull,joints,home,reach)
    hair = comb(head) if combed else comb
    if combed and hair is not None and head>=2:
        # Far away the hair is part of the figure. Everybody with this cut shares it and brings a dye.
        c = hair.surface[:,:3]
        showing = .62*hair.bare*pigment(skin["color"])
        c = c*(1-hair.bare)
        c = dyed(c.mean(1),showing) if "ink" not in w["hair"] else c+showing
        portrait(hair.positions*100,hair.corners.reshape(-1,3),c,skull,-3,hair.surface[:,3:5],hair.normals)
        v = np.vstack((v,rows[-1].astype("f4")))

    finish_skin(v,start,w,m,j,head)
    t = np.concatenate(tri).astype("u4")
    if pair: t = t,np.concatenate([farther.get(i,c) for i,c in enumerate(tri)]).astype("u4")
    return v,t,panels,hair,play,np.r_[(home-[0,0,human.EYES*reach])*.01,reach,start,portrait_end],ids,(throat,under[ids]*.01),screen,crown


def sample(p,offset,y,x):
    h,w = p.shape[:2]
    i,j = np.minimum(y.astype(int),h-2),np.minimum(x.astype(int),w-2)
    u,v = y-i,x-j
    return ((offset+i*w+j).reshape(-1,1)+[0,1,w,w+1],
            np.stack(((1-u)*(1-v),(1-u)*v,u*(1-v),u*v),-1).reshape(-1,4))


PITCH = .7                                   # cm from thread to thread, which carries a fold two fingers wide
LOOSE = 2,3                                  # what falls first and what is seen from afar has one thread in so many
TURN = np.linspace(0,2*np.pi,97)[:-1]
LEFT,RIGHT,DOWN,UP = range(4)                # the sides of a grid of cloth


def around(z,h,d): return np.clip(.5+(z-h)/d,0,1)
