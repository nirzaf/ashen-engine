"""Lay out flat gores, stitch their common edges and keep the motion of each cut."""
import ctypes as ct
import math
import mmap
from functools import partial
from hashlib import sha256
from pathlib import Path
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix, kron, block_diag
from scipy.sparse.csgraph import connected_components

from .. import clay
from ..cloth import library
from ..crew import hands
from ..schema import FRICTION
from ..sculpt import indices, norm
from .cut import cloth, rolled, at_neck, neck_skin, LEFT, RIGHT, DOWN, UP, LOOSE

METAL = Path(__file__).parents[2]/"metal"
SOURCE = (METAL/"Fall.h").read_bytes()
KEY = sha256(SOURCE+(METAL/"Fall.mm").read_bytes()).hexdigest()[:16]
RATE = 4800                                  # steps in a second of the closest weave. A looser one needs as many times fewer
KEYS,LONG,OVER = 30,120,12                   # keys in a second, in one stretch of a long move, and while one stretch comes over to the next


def stitches(panels,every):
    """Indices alone, without cutting the pieces or building a matrix to spread them."""
    if every==1: return np.arange(sum(p[1].size+len(p[1]) for p in panels))
    pick,begin = [],0
    for p,*_,threads in panels:
        y,x = threads[every]
        h,w = p.shape[:2]
        pick.append((begin+y[:,None]*w+x).ravel())
        begin += h*w
    return np.concatenate(pick)


def woven(panels,seams,every,spreading=True):
    """A garment with one thread in so many: its pieces, its seams, which points those are of all, and the matrix that
    spreads what they know to all."""
    pick = stitches(panels,every)
    if every==1: return [p[:4] for p in panels],seams,pick,None
    def between(n,some):
        i = np.arange(n)
        k = np.clip(np.searchsorted(some,i,side="right")-1,0,len(some)-2)
        u = (i-some[k])/(some[k+1]-some[k])
        return csr_matrix((np.r_[1-u,u],(np.r_[i,i],np.r_[k,k+1])),shape=(n,len(some)))
    pieces,lines,back,begin = [],[],[],0
    for p,weft,warp,faced,threads in panels:
        y,x = threads[every]
        at = y[:,None],x
        h,w = p.shape[:2]
        pieces.append((p[at],np.add.reduceat(weft,x[:-1],1)[y],np.add.reduceat(warp,y[:-1],0)[:,x],faced[at]))
        if spreading: back.append(kron(between(h,y),between(w,x)))
        begin += h*w
    place = np.full(begin,-1)
    place[pick] = np.arange(len(pick))
    for a,da,b,db in seams:
        # Where the two sides of a seam keep other threads, each joins the nearest.
        i,k = (np.flatnonzero(place[line]>=0) for line in (a,b))
        if len(i) and len(k): lines.append((place[a[i]],da,place[b[k[abs(i[:,None]-k).argmin(1)]]],db))
    return pieces,lines,pick,block_diag(back,format="csr").astype("f4") if spreading else None


def spread(back,film):
    """What some points know, on all of them."""
    keys,_,c = film.shape
    return (back@film.transpose(1,0,2).reshape(back.shape[1],-1)).reshape(-1,keys,c).transpose(1,0,2)


def pages(count,each):
    """An array of count things, one after another. It has pages of its own, and the system has them back as soon as nobody
    needs them. What a body or its clothes do over many keys is too large to leave that to chance."""
    out = None
    for k,x in enumerate(each):
        if out is None: out = np.frombuffer(mmap.mmap(-1,4*count*math.prod(x.shape)),"f4").reshape(count,*x.shape)
        out[k] = x
    return out


def fall(panels,seams,home,mat,skin,every,plan,pace,wind,floor,over,begin=None,onto=None,cuts=None):
    """Take one sheet through a plan of rows, each from key, to key, seconds, where to keep the end from one, whether cloth
    slips, and maybe which kept keys to follow and how much. begin is the two last places of every point, what each touches
    and the pace and rate of that. Gives what was kept and the same for the end."""
    body,ring,near = skin
    starts = np.r_[0,np.cumsum([p.shape[0]*p.shape[1] for p,*_ in panels])]
    n,rate = starts[-1],RATE/every
    beside = np.full((n,4),-1)
    squares = [[] for _ in range(4)]
    spare = 1/rate**2
    weight = .16*mat.get("weight",1)
    pitch = []
    for start,(p,weft,warp,_) in zip(starts,panels):
        h,w = p.shape[:2]
        at = start+np.arange(h*w).reshape(h,w)
        beside[at[:,1:],LEFT],beside[at[:,:-1],RIGHT] = at[:,:-1],at[:,1:]
        beside[at[1:],DOWN],beside[at[:-1],UP] = at[:-1],at[1:]
        pitch += [weft.ravel(),warp.ravel()]
        soft = 18*(1-.6*mat.get("stretch",.08))*spare/(18*spare+weight*np.median(weft)*np.median(warp))
        for some,(i,k) in zip(squares,((0,0),(1,1),(0,1),(1,0))):
            # Every second row and column. At an edge a square may have one row or column.
            y,x = np.arange(-i,h,2)[:,None],np.arange(-k,w,2)[None]
            y,x,down,right = np.broadcast_arrays(y.clip(0),x.clip(0),(y>=0)&(y<h-1),(x>=0)&(x<w-1))
            y,x,down,right = (q[down|right] for q in (y,x,down,right))
            row,col = np.minimum(y,h-2),np.minimum(x,w-2)
            some.append(np.stack((at[y,x],at[y,x+right],w*down,soft*(down&right),weft[y,col],weft[y+down,col],warp[row,x],warp[row,x+right]),1))
    onward = np.tile(np.arange(4),(n,1))
    group = csr_matrix((n,n))
    for a,da,b,db in seams:
        group = group+csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
        for a,da,b,db in ((a,da,b,db),(b,db,a,da)):
            beside[a,da],onward[a,da] = beside[b,db^1],db^1
    _,label = connected_components(group,directed=False)
    order = np.argsort(label,kind="stable")
    first = np.r_[True,np.diff(label[order])>0]
    slot = np.arange(n)-np.maximum.accumulate(np.where(first,np.arange(n),0))
    joined = np.full((label.max()+1,4),-1)
    joined[label[order][slot<4],slot[slot<4]] = order[slot<4]
    # The last pass closes seams and keeps whole threads outside their limb.
    sew = joined[:,1]>=0
    if len(near)>2: sew |= near[2,joined[:,0]]>0
    joined = joined[sew]
    beyond = np.where(beside>=0,beside[beside,onward],-1)
    # What is stiffened was pressed into the shape it was cut for and comes back to that. Cloth alone would rather lie flat.
    cut,firm = (np.concatenate([q[k].reshape(n_,-1) for q,n_ in zip(panels,np.diff(starts))]) for k in (0,3))
    pressed = np.zeros((n,4))
    for k in (0,1):
        a,b = beside[:,2*k:2*k+2].T
        pressed[:,k] = np.where((a>=0)&(b>=0),np.linalg.norm(cut[a]+cut[b]-2*cut,axis=1)*(firm/(1+firm))[:,0],0)*1e6
    pitch = float(np.mean(np.concatenate(pitch)))
    bend = 2.5e-4*mat.get("stiff",.35)**2+2e-6
    if n*48>=2**31 or home.nbytes>=2**31: raise ValueError("Cloth exceeds a 2 GB buffer. Shorten the shot or split the panel at a seam")
    drag = 1-np.exp(-4/mat.get("weight",1)/rate)
    load = np.array([[0]*4,[min(.1,bend*spare/(weight*pitch**4)),.05/every,12/rate,drag],
                     [.0025+.01*mat.get("thickness",.14),mat.get("friction",FRICTION),1.5e-3*every,.04*mat.get("stretch",.08)],
                     [n,body.shape[1],min(max(.01,.01*mat.get("thickness",.14)),1.1*pitch),max(.02,2.5*pitch)**2],[9.81*spare,0,0,0]],"f4")
    def share(x): return 1-(1-np.asarray(x))**every
    rows = np.zeros((len(plan),8),"i4")
    for row,(a,b,long,to,slip,*follow) in zip(rows,plan):
        row[:] = a,b,max(2,np.ceil(long*rate)),to,*((follow[0]*n,follow[1]*n,*share(follow[2:])*1e6) if follow else (-1,slip,0,0))
    # In a place that moves along, air comes towards whoever goes, and a change of pace throws what does not hold on.
    pace = pace[[row[0]*(row[0]!=row[1]) for row in plan]]
    air = np.zeros((len(rows),2,4),"f4")
    air[:,0,:2] = wind[rows[:,0]]/rate
    air[:,0,:3] -= pace/rate
    air[:,1,:3] = -np.diff(pace,axis=0,prepend=begin[2] if begin else pace[:1])/rate
    air[:,0,3],air[:,1,3] = share(.3),floor[rows[:,0]]
    state = np.zeros((5,n,4),"f4")
    if begin: state[[2,0]],touching = begin[:2]
    else: state[:4,:,:3],touching = np.concatenate([p.reshape(-1,3) for p,*_ in panels]),near[:2]
    if len(near)>2: pressed[:,3] = near[2]
    state[...,3],pressed[:,2] = firm.T
    film = np.zeros((rows[:,3].max()+(0 if onto is None else over+1),n,4),"f4")
    film[0] = state[0]
    if onto is not None: film[-over-1:,:,:3] = onto
    squares = [np.concatenate(q) for q in squares]
    data = [np.ascontiguousarray(a,kind) for a,kind in (
        (state,"f4"),(np.stack((beside,beyond,pressed),1),"i4"),(np.concatenate(squares),"f4"),(joined,"i4"),
        (np.stack([(*touching,np.full(n,-1))]*2),"i4"),
        (body,"f4"),(ring,"i4"),(pages(len(home),(np.column_stack((x[:,:3],share(x[:,3]))) for x in home)),"f4"),(film,"f4"))]
    ends = np.r_[0,np.cumsum([len(q) for q in squares])].astype("i4")
    first,side,chip = 0,0,False
    jumps = [i for i,(a,b,*_) in enumerate(plan) if a in cuts and a!=b] if cuts else []
    for end in [*jumps,len(rows)]:
        if first<end:
            chip = library().ashen_fall(SOURCE if sys.platform=="darwin" else None,(ct.c_void_p*9)(*(a.ctypes.data for a in data)),
                              (ct.c_long*9)(*(a.nbytes for a in data)),load.ctypes.data_as(ct.c_void_p),rows[first:].ctypes.data_as(ct.c_void_p),
                              air[first:].ctypes.data_as(ct.c_void_p),end-first,ends.ctypes.data_as(ct.c_void_p),len(joined))
            side = rows[first:end,2].sum()%2
        if end==len(rows): break
        # Carry both ends of the last step, its contact and its push in the new frame.
        R,T = cuts[rows[end,0]]
        state[[0,2],:,:3] = state[[side,side+2],:,:3]@R.T+T
        state[4,:,:3] = state[4,:,:3]@R.T
        data[4][0] = data[4][side]
        film[rows[end,3]-1] = state[0]
        first,side = end+1,0
    film = data[8][...,:3]
    if not np.isfinite(film).all(): raise ValueError("The cloth came apart. Give it a weight and lengths a body can wear")
    if os.getenv("ASHEN_FIT"):
        steps = rows[:,2].sum()-rows[jumps,2].sum()
        long = np.concatenate(squares[:2])
        long = long[long[:,1]>long[:,0]]
        a,b = long[:,:2].astype(int).T
        off = np.linalg.norm(film[:,a]-film[:,b],axis=2)/long[:,4]-1
        print("Metal" if chip else "CPU",n,"points",steps,"steps, threads off by",np.percentile(off*100,[1,50,99,99.9]).round(2),"percent",file=sys.stderr)
    return film,(state[[2+side,side]],data[4][side,:2],pace[-1:])


def cuts_at(points,frames,seconds,going=None,lead=0):
    """A jump in the chest frame, in the coordinates the cloth is falling in."""
    speed = np.diff(points,axis=0)/seconds[:,None]
    # Fast travel in a car or in flight continues on at least one side of a key.
    change = np.linalg.norm(np.diff(speed,axis=0),axis=1)
    jump = np.linalg.norm(speed,axis=1)>15
    jump[1:] &= change>15
    jump[:-1] &= change>15
    turn = frames[1:]@frames[:-1].transpose(0,2,1)
    angle = np.arccos(((turn.trace(axis1=1,axis2=2)-1)*.5).clip(-1,1))
    # At 30 keys/s a quarter turn in one key is already 7.5 turns/s.
    jump |= angle>6*2*np.pi*seconds
    if going is not None: points = points-going
    return {i+lead:(turn[i],points[i+1]-turn[i]@points[i]) for i in np.flatnonzero(jump)}


def settle(panels,seams,home,mat,skin,times,wind,repeat=False,lead=0,floor=0,rest=.4,going=None,start=None,onto=None,weave=1,keep=True,slip=True,met=None,cuts=None):
    """Let a garment fall on a moving body. panels are grids of points at the first key with the lengths of their threads
    along the rows and between them, how many times stiffer each point is than the cloth alone and its place in the pile, and the threads of its looser
    weaves. seams join two lines of points, each with the side it is open to. home holds the
    places of all points, or of those in met, at every key and how firmly they are held there. skin is points and normals at every key, each with an empty place, the
    neighbours of each, and which ones each stitch starts on: one of what it is worn on and one of the head, or
    none. A third row, if present, names the limb inside a closed tube. going is where the place all is measured from stands at every key.
    Gives the points of the weave at every key and the state they were left in, from which another call can start. The last
    keys come over to those of onto. weave is how loose the cloth is, and keep whether what it does is wanted again. The loosest finds its place on the body and its large folds in
    a fraction of the time, so it goes first and the one that is asked for goes on from there."""
    body,ring,near = skin
    near = np.array(near)
    keys = len(home)-lead
    def at(some): return some if met is None else np.searchsorted(met,some)
    # As long as the body takes, but no longer than cloth needs to follow when it hardly moves.
    points = body[:,:len(ring),0]
    far = np.array([np.linalg.norm(points[k]-points[max(lead,(k+1)%len(body))],axis=1).max() for k in range(lead,len(body))])
    seconds = np.clip(np.minimum(np.diff(times),far/.5),.012,None)
    pace = np.zeros((lead+keys,3))
    if going is not None and keys>1: pace[lead:-1] = np.diff(going,axis=0)/seconds[:keys-1,None]
    if cuts:
        # Start in the new moving frame without a change of pace from the cut.
        for i in reversed(cuts): pace[i] = pace[i+1]
    pace[:lead] = pace[lead]
    air = np.pad(np.broadcast_to(wind,(keys,2)),((lead,0),(0,0)),mode="edge")
    floor = np.broadcast_to(np.float32(floor),lead+keys)
    # A loop goes round twice. No two rounds fold alike, so the last part of the second one comes over to how the first came
    # in, which is where the second began.
    loop = repeat and keys>1
    over = max(2,round(.4*keys)) if loop else len(onto)-1 if onto is not None else 0
    # What parts it from where it comes over to goes away evenly over all these keys, however far that is.
    u = np.linspace(0,1,over+1)
    pull = 6*u/((1-u).clip(.02)*(1+2*u))/(RATE*max(1e-9,seconds[keys-1-over:keys-1].sum()))
    def still(k,long,to): return [[k,k,.025,0,slip]]*round(long/.025)+[[k,k,0,to,0]]
    way = []
    for lap in range(1+loop):
        for k in range(keys if loop else keys-1):
            late = k-keys+over+(not loop)
            to = (keys+late+2)*(late>=-1) if loop and not lap else (k+1)%keys+1
            way.append([lead+k,lead+(k+1)%keys,seconds[k],to,0]+([keys+late,keys+late+1,*pull[late:late+2]] if over and lap==loop and late>=0 else []))
    stages = [(weave,way)]
    keep = keep and not start
    if not start:
        # Whoever puts something on tugs it into place, so it slips until then.
        put = [[k,k+1,.2,0,slip] for k in range(lead)]+still(lead,rest,1)
        here = keys-over if loop else 0
        stages = [(LOOSE[-1],put+way[:here]),(weave,still(lead+here,.15,keys+1 if loop else 1)+way[here:])] if weave<LOOSE[-1] and len(panels[0])>4 and slip else [(weave,put+way)]
    if keep:
        # The same cut on the same body and move falls the same way, so it falls once.
        name = sha256(repr((KEY,mat,stages)).encode())
        if cuts: name.update(repr(cuts).encode())
        for a in (*(a for p in panels for a in p[:4]),*(a for a,_,b,_ in seams for a in (a,b)),home,body,ring,near,pace,air,floor): name.update(np.ascontiguousarray(a))
        folder = clay.held(name.hexdigest()[:20])
        flat = home[lead:,at(stitches(panels,weave)),:3]
        def kept():
            film = flat+clay.read(folder/"film.npy")*clay.read(folder/"size.npy")
            return film.astype("f4"),None if loop else [clay.read(folder/f"{k}.npy") for k in ("state","touch","pace")]
        try: return kept()
        except (OSError,ValueError,EOFError): pass
    state,used = start,weave
    for every,plan in stages:
        pieces,lines,pick,back = woven(panels,seams,every,spreading=every!=weave)
        if every!=used and state:
            # The closer weave takes over the place of the looser one, its speed and what it lies on.
            (last,now),touch,speed = state
            wide = wide[pick]
            state = spread(wide,np.stack((now-(now-last)*(every/used),now))),touch[:,wide.argmax(1).A1],speed
        if state:
            # The head is there only when it is close, so what a stretch before touched may be gone, or new.
            last,touch,speed = state
            here = near[:2,pick]
            state = last,np.where((here<0)|(touch<0),here,touch).astype("i4"),speed
        film,state = fall(pieces,lines,home[:,at(pick)],mat,(body,ring,near[:,pick]),every,plan,pace,air,floor,over,state,onto,cuts)
        wide,used = back,every
    film = film[:keys]
    if onto is not None: film[-1] = onto[-1]
    if not keep: return film,state
    off = film-flat
    size = np.abs(off).max()/32767
    try:
        clay.keep(folder,dict(film=np.rint(off/size).astype("i2"),size=size,**{} if loop else dict(zip(("state","touch","pace"),state))))
        return kept()
    except (OSError,ValueError,EOFError):
        return film,state


# Cloth this far off a body is no longer pressed to it by what is worn over it.
OFF = .05
def beneath(rest,up,reach):
    """The neighbours of each point of a surface, on the same side of it: the nearest one each way, so that whatever
    slides over it finds a way on, also where pieces lie double."""
    d,i = cKDTree(rest).query(rest,1+np.arange(min(48,len(rest))),distance_upper_bound=reach,workers=hands())
    d,i = d[:,:(d<reach).sum(1).max()],i[:,:(d<reach).sum(1).max()]%len(rest)
    good = ((up[i]*up[:,None]).sum(2)>.2)&(d>.002)&(d<reach)
    side = norm(np.cross(up,np.where(abs(up[:,2:])<.8,[[0,0,1.]],[[1.,0,0]])))
    away = rest[i]-rest[:,None]
    way = np.arctan2(np.einsum("nkj,nj->nk",away,np.cross(up,side)),np.einsum("nkj,nj->nk",away,side))//(np.pi/4)%8
    each = np.stack([np.where(good&(way==k),d,9).argmin(1) for k in range(8)],1)
    ring = np.take_along_axis(np.where(good,i,-1),each,1)
    ring[np.take_along_axis(way,each,1)!=np.arange(8)] = -1
    return -np.sort(-ring,1)


def finer(rest,t):
    """What halves the long edges of a skin on its own curve, so cloth does not feel the corners of the mesh."""
    e = np.unique(np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),1),axis=0)
    e = e[np.linalg.norm(rest[e[:,0]]-rest[e[:,1]],axis=1)>.018]
    def split(p,n):
        a,b,na,nb = p[...,e[:,0],:],p[...,e[:,1],:],n[...,e[:,0],:],n[...,e[:,1],:]
        mid = (a+b)*.5
        mid = mid+.25*(((a-b)*na).sum(-1,keepdims=True)*na+((b-a)*nb).sum(-1,keepdims=True)*nb)*.75
        return np.concatenate((p,mid),-2),np.concatenate((n,norm(na+nb)*np.minimum(1,np.linalg.norm(na,axis=-1,keepdims=True)*.5+np.linalg.norm(nb,axis=-1,keepdims=True)*.5)),-2)
    return split


def plain(rest,up):
    """The body as cloth feels it: without its smallest forms, and with a hollow bridged that a hand would not go into.
    Gives how far each point of the skin moves out and the matrix that evens out the way it goes."""
    d,i = cKDTree(rest).query(rest,48,distance_upper_bound=.08,workers=hands())
    i,n = np.where(d<.08,i,0),len(rest)
    alike = (d<.08)*np.clip((up[i]*up[:,None]).sum(2)-.2,0,1)
    w = alike*np.exp(-(d/.025)**2)
    w[:,0] += 1e-9                                                # a point always counts itself, also at the tip of a fold
    even = csr_matrix(((w/w.sum(1,keepdims=True)).ravel(),(np.repeat(np.arange(n),48),i.ravel())),shape=(n,n))
    out = norm(even@up)
    away = rest[i]-rest[:,None]
    high = np.einsum("nkj,nj->nk",away,out)
    side = norm(np.cross(out,np.where(abs(out[:,2:])<.8,[[0,0,1.]],[[1.,0,0]])))
    x,y = (np.einsum("nkj,nj->nk",away,s)/.04 for s in (side,np.cross(out,side)))
    # The bowl or dome that fits the skin around a point, but for what is as small as a button.
    w = alike*np.exp(-(d/.04)**2)*(1-np.exp(-(d/.012)**2))
    A = np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),2)
    fit = np.linalg.solve(np.einsum("nki,nk,nkj->nij",A,w,A)+1e-4*np.eye(6),np.einsum("nki,nk,nk->ni",A,w,high)[:,:,None])[:,:,0]
    off = np.sqrt((w*(np.einsum("nki,ni->nk",A,fit)-high)**2).sum(1)/w.sum(1).clip(1e-9))
    lift = fit[:,0].clip(-.012,.012)*np.exp(-(off/.006)**2)
    # A ball that rolls over the skin does not reach the bottom of a narrow hollow.
    ball = .07
    rest_ = np.where(alike>.1,high+np.sqrt((ball**2-(x*x+y*y)*.04**2).clip(0)),0).max(1)-ball
    return np.where(rest_>.002,np.maximum(lift,rest_.clip(0,.03)),lift)[:,None],even


def free(P,N,deep=.01):
    """How far each point of the skin may push, at every key. Deep in a crease, as under an arm that hangs, flesh presses
    from all sides and is folded into itself. It holds cloth there and moves it nowhere."""
    some = np.unique(np.r_[np.arange(0,len(P),4),len(P)-1])
    held = []
    for p,n in zip(P[some],N[some]):
        d,i = cKDTree(p).query(p,24,distance_upper_bound=.045,workers=hands())
        near,i = d<.045,np.where(d<.045,i,0)
        out = ((p[:,None]-p[i])*n[i]).sum(2)
        aside = np.sqrt((d*d-out*out).clip(0),where=near,out=np.ones_like(d))
        held.append(((-out/deep).clip(0,1)*(1-aside/.03).clip(0)*near*((n[i]*n[:,None]).sum(2)<-.3)).max(1))
    u = np.interp(np.arange(len(P)),some,np.arange(len(some)))
    a = np.minimum(u.astype(int),max(0,len(some)-2))
    held,u = 1-np.minimum(1,2*np.array(held,"f4")),(u-a)[:,None].astype("f4")
    return (held[a]*(1-u)+held[np.minimum(a+1,len(some)-1)]*u)[:,:,None]


def dressing(b,f,keys):
    """The way from the pose clothes are cut for to the first pose of a move, turning every joint in its socket. Whoever
    stands elsewhere or looks another way gets dressed there."""
    M = f.frames
    joints = np.array(list(b.joints.values()))
    to = np.array(list(f.joints.values()))
    face = Rotation.from_euler("z",np.arctan2(M[0,1,0]-M[0,0,1],M[0,0,0]+M[0,1,1])).as_matrix()
    shift = to[0]-face@joints[0]
    shift[2] = f.points[:,2].min()-b.points[:,2].min()
    local = Rotation.from_matrix([(M[h] if h>=0 else face).T@R for R,h in zip(M,b.parent)]).as_rotvec()
    way = []
    for u in np.arange(keys)/keys:
        u = u*u*(3-2*u)
        turn = Rotation.from_rotvec(u*local).as_matrix()
        at = joints@face.T+shift
        at += u*(to-at)
        for i,h in enumerate(b.parent):
            if h>=0: turn[i],at[i] = turn[h]@turn[i],at[h]+turn[h]@(joints[i]-joints[h])
            else: turn[i] = face@turn[i]
        way.append(b.flesh(turn,at-(turn@joints[:,:,None])[:,:,0],[]))
    return way


def stretch(b,v,panels,crown,stood,carried,wind,k,last,weave,come=None):
    """What clothes do in one stretch of a move that does not come round again. stood(i) is the body at key i, up to the
    last one. Each stretch starts on its own, a little early, and the one before comes over to it. So any part of a long
    move can be made without the rest, and is the same whoever asks. k of -1-at gives how one starts at key at, which come
    may know already."""
    def run(first,end,lead=0,**more):
        bodies = [stood(i) for i in range(first,end+1)]
        if lead: bodies = dressing(b,bodies[0],lead)+bodies
        return dress(b,v,panels,crown,bodies,partial(carried,bodies),np.arange(first,end+2)/KEYS,wind(np.arange(first,end+1)),weave,lead=lead,**more)
    if k<0: return run(max(0,-1-k-OVER),-1-k,7,target=True)
    come = come or (lambda at:stretch(b,v,panels,crown,stood,carried,wind,-1-at,last,weave))
    first,end = k*LONG,min(last,(k+1)*LONG)
    return run(first,end,start=come(first),onto=come(end) if end<last else None)


def nearby(points,at,count):
    """Keep one column per available neighbour, even for a single point."""
    k = min(count,len(points))
    return cKDTree(points).query(at,[1] if k==1 else k,workers=hands())


def dress(b,v,panels,crown,bodies,carried,times,wind,weave,repeat=False,lead=0,start=None,onto=None,target=False):
    """Let all garments fall, one over the other. carried(ids) says where the skin takes stitches at every key. Gives for each
    layer its pieces, which points of their weave are always deep under another layer, all of them at every key and the state
    they were left in."""
    turn = np.stack([f.frames[list(b.joints).index("head")] for f in bodies]).transpose(0,2,1)
    head = [x.astype("f4") for x in ((crown[0]-b.joints["head"])@turn+np.stack([f.joints["head"] for f in bodies])[:,None],crown[1]@turn)]
    going = np.zeros((len(bodies),1,3),"f4")
    cuts = None
    if not repeat:
        going[:,0] = [f.points.mean(0) for f in bodies]
        going[:lead] = going[lead]
        chest = list(b.joints).index("spine_03")
        cuts = cuts_at(np.array([f.joints["spine_03"] for f in bodies[lead:]]),np.array([f.frames[chest] for f in bodies[lead:]]),
                       np.diff(times)[:-1],going[lead:,0],lead)
    low = np.zeros(len(bodies)) if repeat else min(f.points[:,2].min() for f in bodies[lead:])-going[:,0,2]
    lift,even = plain(b.points,b.normals)
    def felt(p,n):
        n = norm(even@n)
        return (p+lift*n).astype("f4"),n.astype("f4")
    rest,up = felt(b.points,b.normals)
    skin_ = pages(len(bodies),(np.stack(felt(f.points-to,f.normals)) for f,to in zip(bodies,going)))
    P,N = skin_[:,0],skin_[:,1]
    N *= free(P,N)
    split = finer(rest,b.triangles)
    skin_ = pages(len(P),(np.stack(split(*q)) for q in skin_))
    (rest,up),P,N = split(rest,up),skin_[:,0],skin_[:,1]
    knee = b.joints["calf_l"][2]
    hard = (v[:,12]==-6)&(v[:,2]<knee)&(v[:,9]<len(b.joints))
    for first,*_,over in panels: hard[first:over] = False
    if hard.any() and (foot:=rest[:,2]<knee).any():
        # A foot is as large as its shoe.
        d,i = nearby(v[hard,:3],rest[foot],60)
        out = ((v[hard,:3][i]-rest[foot,None])*up[foot,None]).sum(2)
        out = np.where(d*d-out*out<.012**2,out,0).max(1).clip(0,.05)
        lift = np.zeros((len(rest),1),"f4")
        lift[foot,0] = out[nearby(rest[foot],rest[foot],8)[1]].mean(1)
        rest = rest+lift*up
        P += lift*N
    reach,skinned = (.025,.03,.04)[weave-1],(P[lead:],N[lead:])
    bare = rest
    tree = None
    layers,done,sides = layered(panels),[],[]
    targets = []
    for k,parts in enumerate(layers):
        ids,grids = laid_out(parts,v)
        # The threads that meet something. The others are nowhere.
        first,drawn = (stitches(grids,every) for every in (LOOSE[-1],weave))
        met = np.unique(np.concatenate((first,drawn)))
        held,home = v[ids[met]],np.empty((len(P),len(met),4),"f4")
        p,n = carried(ids[met])
        p = (p-going).astype("f4")
        home[:,:,:3],home[:,:,3] = p,np.concatenate([part[3].ravel() for part in parts])[met]
        # A binding follows a patch of skin. Following the single nearest vertex
        # would put a kink in it each time two stitches cross a moving joint.
        if any("_binding" in part[2] for part in parts):
            bound = [np.broadcast_to(q.get("_binding",False),pin.shape).ravel() for _,_,q,pin,*_ in parts]
            take = np.flatnonzero(np.concatenate(bound)[met])
            x = held[take,:3]
            d,i = nearby(b.points,x,24)
            w = np.exp(-((d-d[:,:1])/.014)**2)
            w /= w.sum(1,keepdims=True)
            normals = norm((b.normals[i]*w[...,None]).sum(1))
            offset = b.points[i]-x[:,None]
            tangent = offset-(offset*normals[:,None]).sum(2,keepdims=True)*normals[:,None]
            A = np.concatenate((np.ones((*d.shape,1)),tangent/.014),2)
            fit = np.einsum("nki,nkj,nk->nij",A,A,w)+np.diag([0,.005,.005,.005])
            weight = w*np.einsum("nki,ni->nk",A,np.linalg.inv(fit)[:,0])
            at = csr_matrix((weight.ravel(),i.ravel(),np.arange(len(i)+1)*i.shape[1]),shape=(len(i),len(b.points)))
            high = ((x-at@b.points)*normals).sum(1,keepdims=True)
            # Leave room under the strap, drawing only the tight stitches into the skin's contact margin.
            high = np.maximum(high,.006-.014*home[0,take,3:]**6)
            home[:,take,:3] = np.stack([at@f.points+high*norm(at@f.normals) for f in bodies])-going
        ends = np.cumsum([part[3].size for part in parts])
        laid = np.zeros((len(ids),3),"f4")
        laid[met] = p[0]
        # Two places of one cloth meet when they are far apart on the table, however close it was laid.
        for (*_,q,_,_,_),e in zip(parts,ends):
            if "wound" not in q and "_pile" not in q: continue
            here = slice(*np.searchsorted(met,(e-q["_faced"][:,:,0].size,e)))
            if "wound" in q:
                flat = q["_flat"]*.01
                # Whoever winds it holds it until it lies.
                home[1:lead,here,3] = np.maximum(home[1:lead,here,3],.02)
            else:
                # The hood lies open on the cutting table.
                h,w = q["_faced"].shape[:2]
                flat = (laid[e-h*w:e-h*w+w]+np.pad(q["_warp"].mean(1).cumsum(),(1,0))[:,None,None]*[0,0,1]).reshape(-1,3)
            home[0,here,:3] = flat[met[here]-e]
        def start_on(rest,up):
            # On the side the cloth looks to.
            d,i = nearby(rest,held[:,:3],8)
            off = d+.08*((up[i]*held[:,None,3:6]).sum(2)<0)
            return i[np.arange(len(held)),off.argmin(1)]
        near,skin,m = [],[],0
        close = any(cKDTree(x).query(y[::7],workers=hands())[0].min()<.12 for x,y in zip(head[0]-going,p))
        for there,(r,u,x,y) in ((True,(rest,up,P,N)),(close,(*crown,head[0]-going,head[1]))):
            near.append(np.full(len(ids),-1))
            some = cKDTree(held[:,:3]).query(r,workers=hands())[0]<.14 if r is not crown[0] else np.full(len(r),there)
            # What a hat hardly touches does not hold it.
            if some.sum()<8: continue
            ring = beneath(r[some],u[some],reach)
            near[-1][met] = start_on(r[some],u[some])+m
            skin.append((x,y,some,np.where(ring<0,-1,ring+m)))
            m += some.sum()
        # What hangs far from anybody has nothing to touch, as if a few points of the body were all there is.
        if not skin:
            m = 9
            skin.append((P,N,np.arange(len(rest))<m,np.full((m,8),-1)))
        # A sleeve or a trouser leg keeps its own limb inside even where skin folds into itself.
        # Two extra rows per limb hold the bend and the two ends, with radii inside the skin.
        cores = []
        inside = np.zeros(len(ids),int)
        for (_,_,q,pin,*_),end in zip(parts,ends):
            if "_limb" not in q: continue
            joints,count = q["_limb"]
            if not set(joints).isdisjoint(b.who.get("missing",())): continue
            if tree is None: tree = cKDTree(b.points)
            radius = .8*tree.query([b.joints[j] for j in joints])[0]
            core = np.zeros((len(P),4,4),"f4")
            core[:,:3,:3] = np.array([[f.joints[j] for j in joints] for f in bodies])-going
            core[:,:3,3] = radius
            inside[end-pin.size:end-pin.size+count] = 2*m+4*len(cores)
            cores.append(core.reshape(len(P),2,2,4))
        if cores: near.append(inside)
        def surface(k):
            points = np.concatenate([np.stack((x[k,some],y[k,some]),1) for x,y,some,_ in skin])
            out = np.zeros((m+2*len(cores),2,4),"f4")
            out[:m,:,:3] = points
            for i,c in enumerate(cores): out[m+2*i:m+2*i+2] = c[k]
            return out
        body = pages(len(P),map(surface,range(len(P))))
        skin = body,np.concatenate([q[-1] for q in skin])
        if not start:
            on,out = body[0,:m,0,:3],body[0,:m,1,:3]
            # Tubes are cut around their limb. Pushing them off whatever skin is
            # nearest can send a whole row through to the other side before it falls.
            loose = met[inside[met]==0]
            looks = v[ids[loose],3:6]
            for _ in range(4):
                i = near[0][loose]
                deep = .004-((laid[loose]-on[i])*out[i]).sum(1)
                laid[loose] += (deep.clip(0,.05)*(near[0][loose]>=0))[:,None]*out[i]
                d,i = nearby(on,laid[loose],8)
                i = i[np.arange(len(loose)),(d+.08*((out[i]*looks[:,None]).sum(2)<0)).argmin(1)]
                near[0][loose] = i
            grids = [(q.reshape(g[0].shape),*g[1:]) for q,g in zip(np.split(laid,ends[:-1]),grids)]
        some = np.searchsorted(met,drawn)
        p,n = p[:,some],n[:,some]
        def hang(parts,grids,home,near,met,follow):
            return settle(grids,stitched(parts),home,cloth(parts[0][2]),(*skin,near),times,wind,repeat,lead,low,going=None if repeat else going[lead:,0],
                          start=start and start[k][-1],onto=follow,weave=weave,keep=False,slip=not any("wound" in part[2] for part in parts),met=met,cuts=cuts)
        follow = onto and onto[k][-2]-going[-1-OVER:]
        roll = next((i for i,part in enumerate(parts) if "_roll" in part[2]),None)
        if roll is None: film,state = hang(parts,grids,home,near,met,follow)
        else:
            # Settle the yoke first. The pressed stand and fall ride on it,
            # before a scarf or the next layer goes over them.
            a,z = ends[roll-2],ends[roll]
            def loose(x): return x[:roll-1]+x[roll+1:]
            take = (met<a)|(met>=z)
            film,state = hang(loose(parts),loose(grids),home[:,take],[np.r_[r[:a],r[z:]] for r in near],met[take]-(met[take]>=z)*(z-a),follow)
        # The preceding stretch settles towards the loose stitches. Only press a target to fit the next layer.
        if target:
            targets.append([parts,None,film+going[lead:],state])
            if k==len(layers)-1: return targets
        if roll is not None:
            sizes = [part[3].shape if weave==1 else tuple(map(len,part[2]["_threads"][weave])) for part in parts]
            starts = np.r_[0,np.cumsum([h*w for h,w in sizes])]
            across,high,scale,fitted = parts[roll][2]["_roll"]
            pieces = {q["_yoke"]:i for i,(_,_,q,*_) in enumerate(parts) if q.get("_yoke")}
            left,right,back = (pieces[name] for name in ("left","right","back"))
            if weave>1:
                part = parts[left]
                across = (part[2]["_threads"][weave][1]>=part[3].shape[1]-across).sum()
            # Carry the pressed part of the yoke with the chest. Ease into the loose cloth below it.
            def on_chest(i):
                return p[lead:,starts[i]:starts[i+1]].reshape(len(film),*sizes[i],3)
            fit = on_chest(roll-1)[:,[0,-1]] if fitted else None
            yoke = []
            for i in (left,right,back):
                g = film[:,starts[i]:starts[i+1]].reshape(len(film),*sizes[i],3)
                yoke.append(g)
                # An unfitted collar rides the settled yoke. Pressing it back to
                # the cutting table would take it through the clothes below.
                if not fitted: continue
                lo,hi = (0 if i==left else across),g.shape[2]-(0 if i==right else across)
                pressed = on_chest(i)
                x = np.arange(g.shape[2])
                column = x.clip(lo,hi-1)
                # Leave the seams into the sleeves and the chest where they settled.
                down = np.arange(g.shape[1])[::-1,None]/min(g.shape[1]-1,18/weave)
                weight = np.maximum(0,1-down**2-((x-column)/across)**2)**2
                g += (pressed-g)*weight[...,None]
            rows = None if weave==1 else parts[roll][2]["_threads"][weave][0]/(parts[roll][3].shape[0]-1)
            collar = rolled(*yoke,across,high*.01,scale*.01,sizes[roll-1][0],sizes[roll][0],fit,rows)
            at = starts[roll-1]
            film = np.concatenate((film[:,:at],*(x.reshape(len(film),-1,3) for x in collar),film[:,at:]),1,dtype="f4")
        done.append([parts,np.zeros(len(drawn),bool),film,state])
        own,seams,lie = trimmed(parts,v,weave)
        own,m = v[own],film.shape[1]
        # While it is put on it goes from where it was cut to where it hangs.
        on = p[:lead]+np.linspace(0,1,lead+1)[:-1,None,None]*(film[0]-p[lead])
        p,n = lie(np.concatenate((on,film)).astype("f4"),n)
        sides.append(n[lead:,:m].copy())
        if k==len(layers)-1: break
        # What lies on the skin takes its place, with its collar.
        # Stitches of a seam are in one place and count once.
        some = np.ones(len(own),bool)
        for _,_,line,_ in seams: some[line] = False
        some[m:] = np.arange(len(own)-m)%weave**2==0
        own,p,n = own[some],p[:,some],n[:,some]
        # The side of a collar that faces the neck holds nothing up.
        i = cKDTree(held[:,:3]).query(own[:,:3],workers=hands())[1]
        some = (own[:,12]!=-6)&((own[:,3:6]*held[i,3:6]).sum(1)>0)
        own,p,n = own[some],p[:,some],n[:,some]
        # Cloth that lies on something makes it thicker, and gives way to what comes over it the more the closer it lies.
        # So what is worn over it slides on one whole surface. Cloth that stands off is a surface of its own.
        if not len(own): continue
        d,i = nearby(own[:,:3],rest,8)
        away = own[i,:3]-rest[:,None]
        out = (away*up[:,None]).sum(2)
        w = (1-(d*d-out*out).clip(0)/.02**2).clip(0)*(out>-.004)*(out<OFF)*((own[i,3:6]*up[:,None]).sum(2)>-.2)
        full,w = w.max(1),w/(w.sum(1,keepdims=True)+1e-9)
        # The same patch of skin takes the weight at every key.
        patch = np.flatnonzero(full)
        i,w = i[patch],w[patch]
        def thicker(p,on,up):
            gap = (((p[i]-on[patch,None])*up[patch,None]).sum(2)*w).sum(1).clip(0,OFF)
            lift = np.zeros_like(full)
            lift[patch] = full[patch]*np.maximum(gap*gap/OFF,.006)
            return on+lift[:,None]*up
        j = cKDTree(rest).query(own[:,:3],workers=hands())[1]
        some = ((own[:,:3]-rest[j])*up[j]).sum(1)>OFF
        skin_ = pages(len(P),(np.stack((np.concatenate((thicker(x,on,out),x[some])),np.concatenate((out,y[some])))) for x,y,on,out in zip(p,n,P,N)))
        P,N = skin_[:,0],skin_[:,1]
        rest,up = np.concatenate((thicker(own[:,:3],rest,up),own[some,:3])),np.concatenate((up,own[some,3:6]))
    # From the outside in, so what gives way under a scarf takes along what is under it.
    for k in range(len(sides)-1,0,-1):
        for i,(one,side) in enumerate(zip(done[:k],sides)):
            # Neighbours must agree on either side of a stretch, even if an arm has swung across the chest.
            cut = v[picked(one[0],v,weave),:6] if onto or start and times[0]>0 else None
            one[1] |= press(one[2],side,done[k][2],sides[k],.007*weave,*skinned,.002+.004*i,cut,bare)
    for _,_,film,_ in done: film += going[lead:]
    return done


def dot(a,b):
    return np.einsum("...i,...i->...",a,b)


def lining(p,n,t,panels,body,ids,height,whole=True):
    """Fit the skin to the triangles of this weave. Even when the stitches clear the body, the spans can cut inside."""
    tri = t.reshape(-1,3)
    cloth = np.zeros(p.shape[1],bool)
    sleeve = False
    for a,b,q,*_ in panels:
        if not q.get("_lining"): continue
        cloth[a:b] = True
        if "length" in q and q.get("top",140)>=135 and q.get("sleeve",56)>0: sleeve = True
    cover = tri[cloth[tri].all(1)]
    if not len(cover): return t
    # A hand or a bare arm can rest against a shirt without being inside it.
    bare = body.feet.copy()
    for arm,_,hand in body.arms.values(): bare[hand if sleeve else arm] = True
    skin = np.flatnonzero(~bare[ids])
    deep = np.ones(len(skin),bool)
    reach = .016*height
    for x,out in zip(p,n):
        # Project along the skin normal, only under a triangle facing the same way.
        a,b,c = x[cover].transpose(1,0,2)
        center = (a+b+c)/3
        radius = np.linalg.norm(x[cover]-center[:,None],axis=2).max(1)
        near = cKDTree(x[skin]).query_ball_point(center,radius+reach)
        size = np.fromiter(map(len,near),int,len(near))
        i = np.repeat(np.arange(len(near)),size)
        k = np.concatenate(near[size>0]) if len(i) else np.empty(0,int)
        u,v = b[i]-a[i],c[i]-a[i]
        side = np.cross(u,v)
        normal = out[skin[k]]
        den = dot(side,normal)
        meets = (den*dot(side,out[cover[i]].mean(1))>0)&(abs(den)>.2*np.linalg.norm(side,axis=1))
        den = np.where(meets,den,1)
        off = x[skin[k]]-a[i]
        across = np.cross(off,normal)
        y,z = -dot(across,v)/den,dot(across,u)/den
        d = -dot(off,side)/den
        hit = meets&(y>=0)&(z>=0)&(y+z<=1)&(abs(d)<reach)
        gap = np.full(len(skin),np.inf)
        np.minimum.at(gap,k[hit],d[hit])
        x[skin] -= np.maximum(.001*height-gap,0)[:,None]*out[skin]
        deep &= np.isfinite(gap)
    # A stretch alone cannot tell what stays covered through the whole move.
    if not whole: return t
    # Keep one row inside any opening, including one that shows at only one key.
    hidden = np.zeros(len(cloth),bool)
    hidden[skin] = deep
    depth = max([3]+[q.get("neck",3) for _,_,q,*_ in panels])
    hidden[:len(ids)] &= ~neck_skin(body,depth)[ids]
    hidden[np.searchsorted(ids,body.ring)] = False
    if any("_roll" in q for _,_,q,*_ in panels): hidden[:len(ids)] &= ~at_neck(body)[ids]
    flesh = tri[(tri<len(ids)).all(1)]
    hidden[flesh[~hidden[flesh].all(1)]] = False
    return tri[~hidden[tri].all(1)].ravel()


def press(below,side,film,n,pitch,skin,out_of,room,cut,bare):
    """Lay cloth flat under what is worn over it, at every key. What is next to a covered place goes along with it, but leaves
    room over the skin for what is under it. Gives what is always covered, and so is all around it."""
    x,y,body = (below[0],side[0],skin[0]) if cut is None else (cut[:,:3],cut[:,3:],bare)
    d,near = cKDTree(own := np.hstack((x,.05*y))).query(own,24,distance_upper_bound=.05,workers=hands())
    near,along = np.where(d<.05,near,0),(1-d/.05).clip(0)
    # Cloth slides over the skin, but never to where that faces another way.
    on = cKDTree(body).query(x,workers=hands())[1]
    deep = np.all([lowered(under,*lower,on,near,along,pitch,room) for under,lower in zip(below,zip(side,film,n,skin,out_of))],0)
    # In a crease a few of them look another way. An edge has as many on this side as on that.
    for share in (.7,.7,.85): deep = deep[near].mean(1)>share
    return deep


def lowered(under,back,over,up,body,out,on,near,along,pitch,room):
    """Move the points of what is worn beneath at one moment, for press()."""
    # For one moment a tree is not worth balancing.
    tree_ = partial(cKDTree,compact_nodes=False,balanced_tree=False)
    first = under.copy()
    # It lies under what looks the way the body does there, however it is folded itself. In an armpit a shirt finds the side
    # of the coat and not the sleeve.
    there = out[on]
    back = norm(np.where((there*there).sum(1,keepdims=True)>.01,there,back))
    tree = tree_(np.hstack((over,.03*up)))
    # In a fold one look is not enough.
    for look in range(4):
        if look in (0,3):
            d,i = tree.query(np.hstack((under,.03*back)),6,distance_upper_bound=.055,workers=hands())
            some = np.flatnonzero(d[:,-1]<.055)
            i = i[some]
            facing = up[i]
            same = dot(facing,back[some,None])[...,None]>0
        off = under[some,None]-over[i]
        high = dot(off,facing)[...,None]
        # Only where it is covered, not beside the edge.
        across = off-high*facing
        w = np.exp(-dot(across,across)[...,None]/pitch**2)*same+1e-9
        depth = ((high+.005)*w).sum(1)/w.sum(1)*(w.max(1)>.3)
        under[some] -= depth.clip(0,.04)*norm((facing*w).sum(1))
        if look==3: return np.bincount(some[w.max(1)[:,0]>.3],minlength=len(under))>0
        if look!=2: continue
        step = under-first
        far = np.linalg.norm(step,axis=1)[near]*along
        under[:],far = first,far.max(1)
        moved = np.flatnonzero(far>.001)
        under[moved] += norm((step[near[moved]]*along[moved,:,None]).sum(1))*far[moved,None]
        i = tree_(body).query(under[moved],workers=hands())[1]
        under[moved] += (room-((under[moved]-body[i])*out[i]).sum(1)).clip(0,.04)[:,None]*out[i]


def stitched(parts):
    """The seams of a garment, counted over its pieces laid end to end."""
    starts = np.array([a for a,*_ in parts])
    shift = np.cumsum([0]+[part[3].size for part in parts])[:-1]-starts
    def at(line): return line+shift[np.searchsorted(starts,line,side="right")-1]
    return [(at(a),da,at(b),db) for part in parts for a,da,b,db in part[2]["_seams"]]


def laid_out(parts,v):
    """The stitches of a garment's pieces, end to end, and each piece as woven() takes it."""
    return (np.concatenate([np.arange(a,b) for a,b,*_ in parts]),
            [(v[a:b,:3].reshape(*pin.shape,3),*[q[k] for k in ("_weft","_warp","_faced","_threads")]) for a,b,q,pin,*_ in parts])


def layered(panels):
    """The pieces of clothes from the inside out, those worn as one together."""
    layers = {}
    for panel in panels: layers.setdefault(panel[2]["_layer"],[]).append(panel)
    return [parts for _,parts in sorted(layers.items())]


def picked(parts,v,weave):
    """Which stitches a garment has in a weave."""
    ids,grids = laid_out(parts,v)
    return ids[stitches(grids,weave)]


def taken(parts,v,hung,film,under,p):
    """Lay the folds on the carried stitches once. Each lens takes its own rows and columns."""
    ids,grids = laid_out(parts,v)
    _,_,pick,back = woven(grids,[],hung)
    film += p[:,ids[pick]]
    def take(weave):
        if hung==weave: return film,under
        at = back[stitches(grids,weave)]
        return spread(at,film),at@under.astype("f4")>.99
    return take


def inside(x,n,tri,average,lift,p,out,cover,height):
    """Press the inner weave under the outer one, including the spans between stitches."""
    a,b,c = p[cover].transpose(1,0,2)
    pitch = np.linalg.norm(a-b,axis=1).mean()
    over,up = (a+b+c)/3,norm(out[cover].sum(1))
    # At the waist the nearest cloth may be the inside of a sleeve.
    reach = .016*height
    tree = cKDTree(np.hstack((over,reach*up)),compact_nodes=False,balanced_tree=False)
    d,i = tree.query(np.hstack((x,reach*n)),6,distance_upper_bound=reach+.6*pitch)
    i = i.clip(max=len(over)-1)
    face = dot(n[:,None],up[i])
    off = x[:,None]-over[i]
    high = dot(off,up[i])
    # The longer the chord, the more it cuts inside a curve.
    room = .0025*height+2*pitch**2/height+lift[:,None]
    push = high+room-(dot(off,off)-high*high).clip(0)/(2*pitch+.012*height)
    depth = np.where((face>.5)&np.isfinite(d),push/face.clip(.7),0).max(1).clip(0,.022*height+.15*pitch)
    # Take the whole span along and soften creases only where it gave way.
    np.maximum.at(depth,tri,depth[tri].max(1)[:,None])
    x -= depth[:,None]*n
    x += (average@x-x)*(2*depth/pitch).clip(0,.75)[:,None]


def trimmed(parts,v,weave,above=None):
    """The stitches of a garment in a weave, first those of its pieces and then its collars, hems and buttons, the seams of
    the pieces, and lie(film,n), which gives points and normals of all of them. film is what the pieces settled to and n
    about where they look. Fit under any layers above before carrying the trim."""
    ids,grids = laid_out(parts,v)
    pieces,seams,pick,_ = woven(grids,stitched(parts),weave,spreading=False)
    ids = ids[pick]
    trim = np.concatenate([np.arange(b,over) for _,b,*_,over in parts])
    # A seam is one line, whatever the pieces on its two sides know of it.
    sewn = np.unique(np.concatenate([x for a,_,b,_ in seams for x in (a,b)]+[[]]).astype(int))
    if len(sewn):
        a,b = (np.searchsorted(sewn,np.concatenate([q[k] for q in seams])) for k in (0,2))
        _,label = connected_components(csr_matrix((np.ones(len(a)),(a,b)),shape=(len(sewn),)*2),directed=False)
        one = csr_matrix((1/np.bincount(label)[label],(label,np.arange(len(sewn)))),dtype="f4")
    def close(p):
        if len(sewn): p[:,sewn] = (one@p[:,sewn].transpose(1,0,2).reshape(len(sewn),-1))[label].reshape(len(sewn),len(p),-1).transpose(1,0,2)
        return p
    def frames(p,n):
        """Along the rows, across them and out of the cloth, at every point."""
        x,up = np.empty((2,*n.shape),"f4")
        first = 0
        for piece,*_ in pieces:
            here = slice(first,first:=first+piece.size//3)
            grid = p[:,here].reshape(-1,*piece.shape)
            x[:,here] = (dx:=np.gradient(grid,axis=2)).reshape(len(p),-1,3)
            normal = np.cross(dx,np.gradient(grid,axis=1)).reshape(len(p),-1,3)
            up[:,here] = normal if (normal*n[:,here]).sum()>0 else -normal
        up = norm(close(norm(up)))
        x = norm(x-(x*up).sum(-1,keepdims=True)*up)
        return np.stack((x,np.cross(up,x),up),-2)
    if len(trim):
        # Whatever is sewn on knows the spot between four threads where it is, and keeps its place in the frame of those.
        F = frames(v[None,ids,:3],v[None,ids,3:6])[0]
        flat = [v[a:b,:3].reshape(*part[0].shape[:2],3) for (a,b,*_),part in zip(parts,grids)]
        where,spot = np.zeros(len(trim),int),np.zeros((len(trim),2))
        # What is folded over the rest carries nothing but its own edge.
        here = np.concatenate([np.stack((np.full(g.size//3,k),np.arange(g.size//3)),1) for k,(g,part) in enumerate(zip(flat,parts)) if not part[2].get("_over")])
        looks = np.concatenate([v[a:b,3:6] for a,b,q,*_ in parts if not q.get("_over")])
        cloud = np.concatenate([g.reshape(-1,3) for g,part in zip(flat,parts) if not part[2].get("_over")])
        d,i = nearby(cloud,v[trim,:3],16)
        # The one it lies on counts, not the one that is as near but over or under that.
        best = i[np.arange(len(i)),(d*d+15*((v[trim,None,:3]-cloud[i])*looks[i]).sum(2)**2).argmin(1)]
        for k,((_,_,q,*_),g) in enumerate(zip(parts,flat)):
            own = np.flatnonzero(here[best,0]==k)
            y,x = np.divmod(here[best[own],1],g.shape[1])
            away = v[trim[own],:3]-g[y,x]
            dy,dx = (np.gradient(g,axis=m)[y,x] for m in (0,1))
            yy,xy,xx = ((m*n).sum(1) for m,n in ((dy,dy),(dx,dy),(dx,dx)))
            ay,ax = (away*dy).sum(1),(away*dx).sum(1)
            rest = yy*xx-xy*xy+1e-16
            where[own],spot[own] = k,np.stack((y+(ay*xx-ax*xy)/rest,x+(ax*yy-ay*xy)/rest),1)
        for k,(_,_,q,*_) in enumerate(parts):
            first,at = q["_edge"]
            own = np.searchsorted(trim,first)+np.arange(len(at))
            where[own],spot[own] = k,at
        i,weights = np.zeros((len(trim),4),int),np.zeros((len(trim),4))
        off = v[trim,:3].copy()
        first = 0
        for k,(part,(piece,*_),g) in enumerate(zip(parts,pieces,flat)):
            own = np.flatnonzero(where==k)
            def around(threads,columns):
                k = [np.clip(np.searchsorted(t,x,side="right")-1,0,len(t)-2) for t,x in zip(threads,spot[own].T)]
                y,x = (np.clip((x-t[k])/(t[k+1]-t[k]),0,1) for t,x,k in zip(threads,spot[own].T,k))
                k = k[0]*columns+k[1]
                return np.stack((k,k+1,k+columns,k+columns+1),1),np.stack(((1-y)*(1-x),(1-y)*x,y*(1-x),y*x),1)
            whole = [np.arange(l) for l in g.shape[:2]]
            m,u = around(whole,g.shape[1])
            off[own] -= (g.reshape(-1,3)[m]*u[:,:,None]).sum(1)
            m,weights[own] = around(part[2]["_threads"][weave] if weave>1 else whole,piece.shape[1])
            i[own] = first+m
            first += piece.size//3
        weights = weights[None,:,:,None].astype("f4")
        local = np.einsum("nkij,nj->nki",F[i],off).astype("f4")
        looks = np.einsum("nij,nj->ni",F[i[:,0]],v[trim,3:6]).astype("f4")
    if above:
        p,out,cover,height = above
        starts = np.cumsum([0]+[g.size//3 for g,*_ in pieces])
        tri = np.concatenate([a+indices(*g.shape[:2]) for a,(g,*_) in zip(starts,pieces)]).reshape(-1,3)
        a,b = tri.ravel(),tri[:,[1,2,0]].ravel()
        row,col = np.r_[a,b],np.r_[b,a]
        average = csr_matrix((1/np.bincount(row)[row],(row,col)),shape=(len(ids),)*2,dtype="f4")
        # Leave room for what is sewn on, such as a button under a coat.
        lift = np.zeros(len(ids),"f4")
        if len(trim): np.maximum.at(lift,i,np.linalg.norm(local,axis=-1))
    def lie(film,n,first=0):
        if len(film)>16: return tuple(map(np.concatenate,zip(*(lie(film[k:k+16],n[k:k+16],first+k) for k in range(0,len(film),16)))))
        film = close(np.array(film))
        if above:
            # A crease can turn a stitch inside out. Use the direction it was carried.
            for x,y,a,b in zip(film,norm(close(n.copy())),p[first:],out[first:]):
                inside(x,y,tri,average,lift,a,b,cover,height)
            close(film)
        F = frames(film,n)
        if not len(trim): return film,F[:,:,2]
        return (np.concatenate((film,((film[:,i]+np.einsum("fnkij,nki->fnkj",F[:,i],local))*weights).sum(2)),1),
                np.concatenate((F[:,:,2],np.einsum("fnij,ni->fnj",F[:,i[:,0]],looks)),1))
    return np.concatenate((ids,trim)),seams,lie


def mantle(q):
    """A flared back cut in cm, gathered at the top."""
    from ..sculpt import xyz
    x = np.linspace(-1,1,65)[None,:]
    u = np.linspace(0,1,97)[:,None]
    width = q.get("span",42)+2*q.get("flare",19)*u
    y = q.get("length",98)*u
    return xyz(x*width*.5,.32*y,-.94*y),xyz((x+1)*width*.5*(1+.09*q.get("folds",1)),y,0)[:,:,:2]


def worn(made,wear,do,pose,life,duration,wind,t):
    from ..cloth import Fabric, sheet, between
    from ..schema import validate, GARMENT, Problem
    from .people import row, PATTERN
    validate(wear,GARMENT,"wear")
    q = row(wear,PATTERN)
    if "span" not in q: raise Problem("wear","Give the panel a span in cm or try cape")
    key = repr((q,do,pose,life,duration,wind))
    def standing(s):
        return made.bones.standing(s,do,pose or made.doc.get("pose",{}),made.living if life is None else life)
    if getattr(made,"dressed",None)!=key:
        bones = made.bones
        p,flat = mantle(q)
        h,w = p.shape[:2]
        n = max(1,int(np.ceil(duration*KEYS)))
        pins = np.zeros((h,w))
        pins[0] = 1
        skin = np.zeros((2,n+1,1,3))-9
        if bones:
            name = q.get("on",bones.mover.trunk)
            if name not in bones.named: raise Problem("wear.on","Attach the panel to "+", ".join(bones.named))
            i = bones.named[name]
            limb = bones.limbs[i]
            at = bones.start[i]+max(0,len(limb.joints)-2)
            along = limb.joints[-1]-limb.joints[0]
            flat_back = abs(along[1])>abs(along[2])
            home = limb.joints[-1]+np.array([0,not flat_back,flat_back])*limb.radii[-1]
            if flat_back:
                from ..sculpt import rotate
                p = p@rotate(59).T
            turns = [standing(s) for s in np.linspace(0,duration,n+1)]
            R,T = map(np.array,zip(*turns))
            a = np.linspace(0,2*np.pi,9)[:-1]
            points,normals = [],[]
            bone = [(l,j,bones.start[i]+j) for i,l in enumerate(bones.limbs) if l.kind not in ("finger","lid","eye") for j in range(len(l.joints)-1)]
            # The cloth lies on the figure as it is, with its sleeves, and not on its bones.
            cloud = np.concatenate([np.asarray(m.positions)[::97] for m in made.meshes.values()])
            def beside(l,j):
                line = l.joints[j+1]-l.joints[j]
                u = (cloud-l.joints[j])@line/(line@line)
                return u,cloud-l.joints[j]-u.clip(0,1)[:,None]*line
            whose = np.argmin([np.linalg.norm(beside(l,j)[1],axis=1)-l.radii[j] for l,j,_ in bone],0) if bone else ()
            for one,(l,j,k) in enumerate(bone):
                # A limb as rings of skin, close enough for the cloth to slide along.
                line = l.joints[j+1]-l.joints[j]
                x = norm(np.cross(line,[.31,.87,.42]))
                out = np.cos(a)[:,None]*x+np.sin(a)[:,None]*np.cross(norm(line),x)
                u = np.linspace(0,1,max(2,int(np.linalg.norm(line)/.04)))
                r = (l.flat*(l.radii[j]+(l.radii[j+1]-l.radii[j])*u))[:,None]
                at_,away = (q[whose==one] for q in beside(l,j))
                far = away@out.T
                far *= (far>.8*np.linalg.norm(away,axis=1,keepdims=True))
                near = abs(at_-u[:,None])*np.linalg.norm(line)<.03
                r = np.clip((near[:,:,None]*far).max(1,initial=0),r,r+.06)
                turn = R[:,k].transpose(0,2,1)
                points.append((l.joints[j]+line*u[:,None,None]+r[:,:,None]*out).reshape(-1,3)@turn+T[:,k,None])
                normals.append(np.broadcast_to(out,(len(u),8,3)).reshape(-1,3)@turn)
            if points: skin = np.concatenate(points,1),np.concatenate(normals,1)
            R,T = R[:,at],T[:,at]
        else:
            R,T = np.tile(np.eye(3),(n+1,1,1)),np.zeros((n+1,3))
            home = [0,0,made.height]
            # What has no bones stands still, and the cloth lies on it as it is.
            some = [(np.asarray(m.positions),np.asarray(m.normals)) for m in made.meshes.values()]
            step = 1+sum(len(q) for q,_ in some)//6000
            skin = [np.broadcast_to(np.concatenate(q)[::step],(n+1,-(-sum(map(len,q))//step),3)) for q in zip(*some)]
        fit = ((p+np.asarray(q.get("offset",0)))*.01+home)@R[:,None].transpose(0,1,3,2)+T[:,None,None]
        mat = cloth(q)
        weft,warp = (np.linalg.norm(np.diff(flat,axis=k),axis=2)*.01 for k in (1,0))
        body = pages(n+1,(np.pad(np.stack(q,1),((0,0),(0,0),(0,1))) for q in zip(*skin)))
        home = np.dstack((fit.reshape(n+1,-1,3),np.broadcast_to(pins.ravel(),(n+1,h*w))))
        near = cKDTree(body[0,:,0,:3]).query(home[0,:,:3],workers=hands())[1]
        times = np.arange(n+2)*duration/n
        cuts = cuts_at(fit[:,0,w//2],R,np.diff(times)[:-1]) if bones else {}
        points,_ = settle([(fit[0],weft,warp,np.zeros((h,w,2)))],[],home,mat,(body,beneath(*body[0,:,:,:3].swapaxes(0,1),.1),(near,np.full(h*w,-1))),times,wind,floor=-1.e8,cuts=cuts)
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.cuts = {k:(at,R[k].copy(),T[k].copy()) for k in cuts}
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    panels,i = made.panels,int(at)
    if i in made.cuts:
        # The solver carried the settled piece rigidly across this step. Follow the bone on its own clock.
        bone,turn,shift = made.cuts[i]
        R,T = standing(t)
        points = (panels[i+1]-shift)@turn@R[bone].T+T[bone]
    else:
        if i-1 in made.cuts or i+1 in made.cuts:
            # Neither tangent may reach across a cut.
            panels = panels[i:i+4].copy()
            if i-1 in made.cuts: panels[0] = panels[1]
            if i+1 in made.cuts: panels[3] = panels[2]
            at -= i
        points = between(panels,1+at)
    return made.fabric.mesh(points,q.get("color","#8e242b"))
