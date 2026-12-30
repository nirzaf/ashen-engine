"""The two loops round each eye of the measured head, in cm."""
from functools import cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .sculpt import norm


def spline(count,u):
    """Periodic cubic weights. The last span turns into the first at the outside corner."""
    i = u.astype(int)
    v = u-i
    a = np.stack(((1-v)**3,4-6*v*v+3*v**3,1+3*v+3*v*v-3*v**3,v**3),1)/6
    return csr_matrix((a.astype("f4").ravel(),((i[:,None]+[-1,0,1,2])%count).ravel(),4*np.arange(len(u)+1)),shape=(len(u),count))


# Out along the top from the temple to the nose, back along the bottom.
RIM = [24642,24697,24694,24709,24691,24688,24685,24706,24682,24679,24700,24675,24672,24703,24669,24630,24744,24738,
       24732,24628,24626,24726,24640,24723,24720,24639,24638,24717,24637,24635,24636,24643,24714,24633,24634,24644]
ROOT = [567,568,981,1935,607,606,1022,690,608,1964,682,1044,1928,612,611,619,1621,664,1370,629,630,631,597,2232,
        596,665,599,1378,666,1357,1381,595,594,572,575,662,577,578,583,580,859,588,545,544,1625,2245]
# Across the tear meniscus, the rolled edge and the skin up to the lashes.
STEPS = np.array([0,.25,.5,.75,1,1.15,1.3,1.46,1.62,1.78,1.9],"f4")


@cache
def loops():
    from scipy.sparse.csgraph import connected_components
    from .head import kit
    b,_,t,_ = kit()
    root = np.array([cKDTree(b[:11248]).query(b[ROOT]*[-1,1,1])[1],ROOT])
    rim = np.array(RIM)+np.array([[0],[204]])
    # Cut out the old socket inside the lash roots, including the little folds at the nose.
    e = np.concatenate([t[:22288,[i,i-2]] for i in range(3)])
    e = e[~np.isin(e,root).any(1)]
    _,part = connected_components(csr_matrix((np.ones(len(e)),e.T),shape=(11248,11248)),directed=False)
    inside = np.isin(part,part[[6548,6590]])
    # Spend most of the cuts where the lids turn into one another.
    steps = np.full(46,8)
    steps[np.r_[0:3,43:46,16:19,26:30]] = 16
    steps[np.r_[0:1,45:46,19:26]] = 28
    i = np.repeat(np.arange(46),steps)
    u = i+(np.arange(len(i))-(steps.cumsum()-steps)[i])/steps[i]
    # The loops have different numbers of points, especially around the tear duct.
    skin = spline(46,u)
    k = np.arange(46)
    v = np.interp(k,[0,2,16,22,30,44,46],[0,1,15,18,21,35,36])
    v = u*36/46+skin@(v-k*36/46)
    return root,rim,inside,u,skin,spline(36,v)


@cache
def cut(inside):
    from .head import cut
    root,_,hole,u,_,_ = loops()
    take,t = cut(0,inside)
    keep = take<24591
    # Keep the landmark numbers of the head, also used to fit a sculpture.
    skin = keep.copy()
    skin[:len(hole)] &= ~hole
    t = t[skin[t].all(1)]
    take = take[keep]
    grid = len(take)+np.arange(2*len(STEPS)*len(u)).reshape(2,len(STEPS),-1)
    # The last row shares the existing skin vertices. Each span fans out into the finer cut.
    row = np.concatenate((grid,root[:,np.rint(u).astype(int)%46][:,None]),1)
    a,c = row[:,:-1],row[:,1:]
    b,d = np.roll(a,-1,2),np.roll(c,-1,2)
    faces = np.stack((a,b,c,b,d,c),-1).reshape(2,-1,3)
    faces[0] = faces[0,:,::-1]
    faces = faces.reshape(-1,3)
    return take,np.vstack((t,faces[(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])])).astype("i4")


def globe(ball,edge):
    """Height on the turning white, from a local plane through its nearest samples."""
    front = ball[ball[:,1]<ball[:,1].min()+1.55]
    distance,i = cKDTree(front[:,::2]).query(edge[:,::2],18)
    q = front[i]-edge[:,None]
    a = q[:,:,[0,2,1]]
    a[:,:,2] = 1
    weight = (1-(distance/distance[:,-1:])**2)**2/(distance**2+.006)
    at = a.transpose(0,2,1)*weight[:,None]
    return np.linalg.solve(at@a,at@q[:,:,1:2])[:,2,0].astype("f4")


def shape(p):
    root,rim,_,u,skin,line = loops()
    edge = p[rim]
    # Keep a radius at both ends as the upper lid passes in front of the lower.
    high,low = edge[:,[1,17]],edge[:,[35,19]]
    mid = (high+low)*.5
    spread = np.maximum(high[:,:,2]-low[:,:,2],[.105,.085])
    edge[:,[1,17],2] = mid[:,:,2]+spread*.5
    edge[:,[35,19],2] = mid[:,:,2]-spread*.5
    edge[:,[0,18],0] = mid[:,:,0]+np.array([[1],[-1]])*[.084,-.052]
    # When shut the two edges overlap even at the corners. Ease the contact into the lid.
    shut = np.clip((.12-(edge[:,9,2]-edge[:,27,2]))/.19,0,1)
    shut = shut*shut*(3-2*shut)
    upper,lower = edge[:,1:18],edge[:,:18:-1]
    upper[:,:,2] -= shut[:,None]*np.maximum(upper[:,:,2]-lower[:,:,2]+.08,0)
    edge[:,[0,18],2] = .5*(upper[:,[0,-1],2]+lower[:,[0,-1],2])
    edge = .64*edge+.18*(np.roll(edge,1,1)+np.roll(edge,-1,1))
    # Anchor the back of the roll to the moving globe, leaving the outside on the lid.
    gap = np.stack([globe(p[i:i+770],e) for i,e in zip((21451,23021),edge)])
    def around(m,x): return (m@x.transpose(1,0,2).reshape(m.shape[1],-1)).reshape(len(u),2,-1).transpose(1,0,2)
    origin = np.array([0,0,156.8],"f4")
    lip = around(line,edge-origin)[:,None]
    base = around(skin,p[root]-origin)[:,None]
    deep = around(line,np.maximum(gap,.025)[:,:,None])[:,None,:,0]
    t = STEPS[None,:,None]
    v = np.maximum(t-1,0)
    # Round the pink caruncle out of the same skin between the two rims.
    corner = np.exp(-((u-22)/4.2)**2).astype("f4")
    # Roll from just inside the globe out to the skin. The short concave part holds the film.
    reach = np.array([1,1,.82,.38,.085,0,0,0,0,0,0],"f4")[None,:,None]
    inset = np.array([.035,.04,.032,.027,.018,0,0,0,0,0,0],"f4")[None,:,None]
    surface = lip+(base-lip)*(v*v*(2-v))[...,None]
    outward = base[:,:,:,::2]-lip[:,:,:,::2]
    surface[:,:,:,::2] -= (inset/np.sqrt(.005+(outward*outward).sum(3)))[...,None]*outward
    surface[:,:,:,1] += deep*reach+.055*np.maximum(1-4*t,0)-.075*v*(1-v)**2-.105*corner*np.sin(np.pi*v)**2
    return (surface+origin).astype("f4")


def normals(surface):
    along = np.roll(surface,-1,2)-np.roll(surface,1,2)
    n = norm(np.cross(along,np.gradient(surface,axis=1)))
    n[0] *= -1
    return n.reshape(-1,3)


def finish(rgb,kind,uv,count):
    root,_,_,u,skin,_ = loops()
    base = np.stack([skin@rgb[row] for row in root])[:,None]
    t = STEPS[None,:,None,None]
    pink = np.exp(-((u-22)/4.6)**2)[None,None,:,None]
    flush = np.sin(np.pi*np.maximum(t-1,0))**2*pink
    rim = np.clip((1.84-t)*1.35,0,1)
    color = base*(1-rim*[.08,.29,.26])
    color += (.35*base+[.38,.105,.096]-color)*flush
    wet = np.maximum(np.exp(-((t-.72)/.42)**2),.62*flush)
    return (np.vstack((rgb[:count],color.reshape(-1,3))),np.r_[kind[:count],np.tile((-9-.47*wet).ravel(),2)],
            np.vstack((uv[:count],np.zeros((color.size//3,2),"f4"))))
