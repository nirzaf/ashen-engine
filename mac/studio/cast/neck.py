"""The skin from the ends of the collarbones to the underside of the jaw."""
from math import atan2, hypot, sin

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .. import clay, human
from ..sculpt import norm


def ease(a,b,x):
    u = np.clip((x-a)/(b-a),0,1)
    return u*u*(3-2*u)


class Spine:
    def __init__(self,b):
        names = list(b.joints)
        self.chest,self.head = map(names.index,("spine_03","head"))
        rim = b.points[b.ring]
        self.radius = .5*np.ptp(rim[:,0])
        self.base = b.joints["neck_01"].copy()
        self.base[2] = b.joints["clavicle_l"][2]
        self.top = rim.mean(0)
        self.top[2] = b.joints["head"][2]
        self.axis = self.top-self.base
        self.up = self.axis/(self.axis@self.axis)
        # The coarse body against which cloth settles shares the same arc.
        x,y,z = (b.points-self.base).T
        u = (b.points-self.base)@self.up
        self.contact = np.flatnonzero((u>.16)&(np.hypot(x,y-u*self.axis[1])<1.55*self.radius))
        self.points = b.points[self.contact]
        self.weights = self.stations(self.points,False)
        self.follow = (ease(.16,.39,u[self.contact])*ease(1.55,1.14,np.hypot(x,y-u*self.axis[1])[self.contact]/self.radius))[:,None]

    def bend(self,R):
        # Split off the turn around the spine. The tip of its local upright
        # gives the plane of the bend and how far round that plane it goes.
        x,y = R[:2,2]
        length = max(1e-12,hypot(x,y))
        return (x/length,y/length,atan2(length,R[2,2])),atan2(R[1,0]-R[0,1],R[0,0]+R[1,1])

    def carry(self,M,T):
        c,h = self.chest,self.head
        T[h] = self.shift(M[c],T[c],M[h],self.bend(M[c].T@M[h])[0])

    def skin(self,p,M,T):
        C = M[self.chest]
        q = self.move(self.points,self.weights,*self.bend(C.T@M[self.head]))
        p[self.contact] += self.follow*(q@C.T+T[self.chest]-p[self.contact])

    def bands(self,b,v):
        # On a shared walk the coarse band has no cloth solve. Allow for
        # the chord between stitches and carry it on the same arc as the skin.
        ids = np.flatnonzero(v[:,9]==list(b.joints).index("neck_01"))
        if not len(ids): return
        q = v[ids,:3].copy()
        u = (q-self.base)@self.up
        across = q-self.base-u[:,None]*self.axis
        across[:,2] = 0
        out = norm(across)
        # Leave space for the underside of the chin at the front.
        q += self.radius*(.09+.11*ease(.5,1,-out[:,1:2]))*out
        weights = tuple(np.tile(w,(2,1)) for w in self.stations(q,False))
        both = np.vstack((q,q+v[ids,3:6]))
        def carry(p,n,C,T,H):
            here,out = self.move(both,weights,*self.bend(C.T@H)).reshape(2,-1,3)@C.T
            p[ids],n[ids] = here+T,out-here
        return carry

    def shift(self,C,T,H,bend):
        x,y,angle = bend
        # Integrate the tangent of the spine to put the skull at the end of the arc.
        along = self.axis[0]*x+self.axis[1]*y
        up = self.axis[2]
        a = sin(angle)/angle-1 if angle else 0.
        b = 2*sin(.5*angle)**2/angle if angle else 0.
        d = along*a+up*b
        top = self.top+[x*d,y*d,up*a-along*b]
        return T+C@top-H@self.top

    def stations(self,p,skin=True):
        x,y,z = (p-self.base).T
        u = (p-self.base)@self.up
        ahead = (u*self.axis[1]-y)/self.radius
        jaw = ease(-.65,1.38,ahead)*ease(.085,.56,u)
        # Carry the jaw as far as its corners. Spread its pull down the neck.
        s = u+.045*ease(.2,-1,ahead)+.455*jaw*skin
        tip = ease(0,1,s)
        turn = .53*tip+.47*ease(.38,.94,s)
        return u[:,None],tip[:,None],turn[:,None]

    def move(self,p,stations,bend,yaw):
        _,tip,turn = stations
        i,j,angle = bend
        tip = tip[:,0]
        # Turn a full section, then bend it in the same plane as the axis.
        x,y,z = (p-self.base).T
        u,v,h = self.axis
        a = yaw*turn[:,0]
        c,s = np.cos(a),np.sin(a)
        dx,dy = x-u*tip,y-v*tip
        x,y = c*dx-s*dy,s*dx+c*dy
        a = angle*tip
        c,s = np.cos(a),np.sin(a)
        across = i*x+j*y
        rise = z-h*tip
        step = i*u+j*v
        length = s/angle-tip if angle else 0
        sweep = (1-c)/angle if angle else 0
        d = across*(c-1)+rise*s+step*length+h*sweep
        up = rise*c-across*s+h*(tip+length)-step*sweep
        return self.base+np.column_stack((x+u*tip+i*d,y+v*tip+j*d,up))


def divide(v,t,here,head):
    """Halve edges in a patch, splitting a neighbouring triangle only along its shared edges."""
    edges = np.stack((t,np.roll(t,-1,1)),2)
    code = np.sort(edges,2).astype(np.int64)@[len(v),1]
    pick = np.unique(code[here[:,None]&~head[edges].all(2)])
    a,b = divmod(pick,len(v))
    r = np.searchsorted(pick,code).clip(max=len(pick)-1)
    cut = pick[r]==code
    count = cut.sum(1)
    parts = [t[count==0]]
    for k in (1,2,3):
        i = count==k
        # For two cuts put the uncut side last.
        start = (np.argmax(~cut[i],1)+1)%3 if k==2 else np.argmax(cut[i],1)
        order = (start[:,None]+np.arange(3))%3
        x,y,z = np.take_along_axis(t[i],order,1).T
        l,m,n = np.take_along_axis(r[i],order,1).T+len(v)
        if k==1: parts.extend((np.c_[x,l,z],np.c_[l,y,z]))
        elif k==2: parts.extend((np.c_[x,l,z],np.c_[l,m,z],np.c_[l,y,m]))
        else: parts.extend((np.c_[x,l,n],np.c_[l,y,m],np.c_[m,z,n],np.c_[l,m,n]))
    return np.vstack((v,(v[a]+v[b])*.5)),np.vstack(parts),a,b


def neighbours(t,size):
    i,j = t.ravel(),np.roll(t,1,1).ravel()
    A = csr_matrix((np.ones(len(i),"f4"),(i,j)),shape=(size,size))
    A = A+A.T
    return A.multiply(1/np.maximum(1,A.sum(1))).tocsr()


class Neck:
    """Fit once, keeping every original face index for speech and every stitch for clothing."""
    def __init__(self,b,v,t,ids,throat,place,pressed=(),bound=()):
        self.spine = spine = b.neck
        base,axis,r = spine.base,spine.axis,spine.radius
        scale = b.who["height"]/169
        self.size = len(v)
        self.edges = []
        self.start = int(place[4])
        tri = t.reshape(-1,3)
        # Both rims come from separate measurements. Spread them on a common
        # cylinder before subdividing, so even overlapping lips run in order.
        band = seam = np.array(throat)
        for _ in range(13):
            patch = tri[np.isin(tri,band).any(1)]
            band,local = np.unique(patch,return_inverse=True)
        head = band[band>=self.start]
        # Measure on the unaltered face. A long chin can lie as low as the
        # neck cut, but is still well forward of its rim.
        lip = seam[seam>=self.start]
        distance = cKDTree(v[lip,:3]).query(v[head,:3])[0]/place[3]
        def front(y): return ease(.005,-.041,(y-place[1])/place[3])
        radius = np.linalg.norm(v[head,:2]-place[:2],axis=1)/place[3]
        jaw = front(v[head,1])*ease(0,.036-.029*ease(.038,.058,radius),distance)
        A = neighbours(local.reshape(-1,3),len(band))
        w = np.isin(band,throat).astype("f4")
        for _ in range(5): w = np.maximum(w,.92*np.minimum(1,3*(A@w)))
        anchor = np.zeros(len(band))
        anchor[band>=self.start] = jaw
        home = v[band,:3].copy()
        q = home-base
        q[:,1] -= q[:,2]*axis[1]/axis[2]
        radius = np.linalg.norm(q[:,:2],axis=1)
        source,radii = q.copy(),radius.copy()
        for _ in range(17):
            q += .52*w[:,None]*(A@q-q)
            radius += .52*w*(A@radius-radius)
            q += anchor[:,None]*(source-q)
            radius += anchor*(radii-radius)
            q[:,:2] = norm(q[:,:2])*radius[:,None]
        q[:,1] += q[:,2]*axis[1]/axis[2]
        change = np.zeros_like(v[:,:3])
        change[band] = base+q-home
        v[band,:3] = base+q
        near = (tri<len(ids)).any(1)
        rest,tri = tri[~near],tri[near].astype(int)
        for wide in (.27,.112):
            q = v[tri,:3].mean(1)-base
            here = (abs(q[:,0])<wide*scale)&(q[:,2]>-.05*scale)
            v,tri,a,d = divide(v,tri,here,(np.arange(len(v))>=len(ids))&(np.arange(len(v))<self.size))
            self.edges.append((a,d))
            change = np.vstack((change,(change[a]+change[d])*.5))
        t = np.vstack((rest,tri))
        # Include a margin of the measured head, stopping below the eyes and ears.
        p = v[:,:3]
        u = (p-base)@spine.up
        x,y,z = (p-base).T
        skin = (np.arange(len(v))<len(ids))|(np.arange(len(v))>=self.size)
        under = np.zeros(len(v),bool)
        under[head] = True
        use = (skin&(z>-.085*scale)&(abs(x)<.29*scale))|under
        patch = t[use[t].all(1)]
        band,local = np.unique(patch,return_inverse=True)
        self.band,self.tri = band,local.reshape(-1,3)
        A = self.mean = neighbours(self.tri,len(band))
        q = p[band].copy()
        rim = np.isin(band,throat)
        w = rim.astype("f4")
        for _ in range(6): w = np.maximum(w,.89*np.minimum(1,3*(A@w)))
        w = np.maximum(w,skin[band]*.32*ease(-.08,-.03,z[band]/scale))
        edge = np.isin(band,head)
        free = np.ones(len(q),"f4")
        free[edge] = 1-jaw
        self.rest = p[band]-change[band]
        # Even out the overlapping cuts in the rest skin, before any turn.
        for _ in range(6):
            q += (.48*w[:,None])*(A@q-q)
            q += (1-free[:,None])*(self.rest-q)
        # Let the shoulders drop away from the neck. The measured underlayer
        # includes room for cloth. Take it out along the smooth surface.
        normal = clay.normals(q,self.tri)
        for _ in range(4): normal = A@normal
        normal = norm(normal)
        station = (q-base)@spine.up
        gap = (.012+.01*normal[:,2].clip(0,1))*scale
        gap *= ease(-.29,.07,station)*ease(.72,.27,station)*ease(.22,.09,abs(q[:,0])/scale)
        # The jaw has no allowance for cloth. Fade it in below the sloping cut.
        height = (q[:,2]-place[2]-.32*(q[:,1]-place[1]))/place[3]-.01*human.EYES
        lower = 1-ease(-.155,-.112,height)*front(q[:,1])
        gap *= lower*free
        if len(bound):
            # A binding is cut on the measured shoulder. Only the throat has room for a collar.
            gap *= ease(1.45,1.04,np.hypot(q[:,0],q[:,1]-base[1]-station*axis[1])/r)
        q -= normal*gap[:,None]
        # Sample the throat at a fixed physical scale. The face cut has very
        # short edges beside long ones, so a vertex average leaves ripples.
        u0 = (q-base)@spine.up
        d0 = np.hypot(q[:,0],q[:,1]-base[1]-u0*axis[1])
        throat = ease(.13,.36,u0)*ease(.91,.67,u0)*ease(1.74,1.2,d0/r)
        throat *= free**2
        ii = np.flatnonzero(throat>0)
        d,j = cKDTree(q).query(q[ii],min(96,len(q)))
        weight = np.exp(-(d/(.015*scale))**2)
        weight /= weight.sum(1,keepdims=True)
        for _ in range(5):
            center = np.einsum("ij,ijk->ik",weight,q[j])
            normal = norm(np.einsum("ij,ijk->ik",weight,clay.normals(q,self.tri)[j]))
            q[ii] += throat[ii,None]*normal*((center-q[ii])*normal).sum(1,keepdims=True)
        for _ in range(4): q += .45*throat[:,None]*(A@q-q)
        self.lower = skin[band]
        self.home = q
        self.blend = (ease(-.075,-.03,z[band]/scale)*ease(.28,.23,abs(x[band])/scale))[:,None]
        boundary = np.zeros(len(v),bool)
        boundary[t[~use[t].all(1)]] = True
        far = boundary[band].astype("f4")
        for _ in range(5): far = np.maximum(far,.81*np.minimum(1,4*(A@far)))
        self.blend[edge] = 1-far[edge,None]
        self.relief = self.anatomy(b,q,scale,lower[:,None])
        # Fade the local colour of the face into the same pigment as the body.
        base_color = v[seam[0],6:9]
        v[band[edge],6:9] += (base_color-v[band[edge],6:9])*ease(.85,.59,u0[edge,None])
        self.weights = spine.stations(q)
        self.fixed = ease(-.06,.19,self.weights[0])*ease(1.65,1.04,abs(q[:,0:1])/r)
        self.fixed[~self.lower] = 1
        # Speech moves the underside of the jaw too. Continue that field across
        # the cut, letting it die away towards the larynx.
        self.jaw = band[edge]-self.start
        at = np.flatnonzero((self.weights[0][:,0]>.23)|edge)
        d,j = cKDTree(q[edge]).query(q[at],min(32,len(self.jaw)))
        weight = np.exp(-(d/.013/scale)**2)
        weight /= weight.sum(1,keepdims=True).clip(1e-12)
        draw = ease(.25,.84,self.weights[0][at]+.25*ease(1,1.85,d0[at,None]/r))
        self.speech = csr_matrix(((weight*draw*self.blend[at]).ravel(),(np.repeat(at,j.shape[1]),j.ravel())),shape=(len(q),len(self.jaw)),dtype="f4")
        p[band] = self.rest+self.blend*(self.home-self.rest)
        self.worn = np.flatnonzero(~skin&(v[:,9]==list(b.joints).index("neck_01")))
        self.cloth = p[self.worn].copy()
        self.out = v[self.worn,3:6].copy()
        self.room = .0038*scale
        self.touch = np.flatnonzero((u0>.04)&(u0<1.04)&(d0<1.95*r))
        # Loose collars, scarves and hoods retain the folds the solver gave them.
        # Only the part resting against the neck is carried with it.
        near = (~skin)&(v[:,9]<0)&(u>0)&(u<1.2)&(np.hypot(x,y-u*axis[1])<2.25*r)
        self.loose = np.flatnonzero(near)
        self.laid = p[near].copy()
        u,tip,turn = spine.stations(self.laid,False)
        distance = cKDTree(q).query(self.laid)[0]
        contact = ease(.044,.008,distance[:,None]/scale)*ease(.01,.38,u)
        # Fabric slides around a turning neck more freely than up and down it.
        self.around = u,tip*contact,turn*contact*.38
        self.close = np.r_[self.worn,self.loose[contact[:,0]>.15]]
        self.spans = ()
        if len(bound):
            self.touch = np.flatnonzero(self.lower|(u0<1.04))
            self.close = np.union1d(self.close,bound[z[bound]>-.065*scale])
            # A long stitch crosses the crest even when both ends clear it.
            patch = t[np.isin(t,self.close).all(1)]
            edges = np.stack((patch,np.roll(patch,1,1)),2).reshape(-1,2)
            a,d = np.unique(np.sort(edges,1),axis=0).T
            long = np.linalg.norm(p[a]-p[d],axis=1)>.016*scale
            self.spans = np.searchsorted(self.close,np.c_[a[long],d[long]])
        self.dress = spine.stations(self.cloth,False)
        self.pressed = np.asarray(pressed,int)
        self.inside = np.array([],int)
        if len(pressed):
            self.pressed = self.pressed[z[pressed]>-.05*scale]
            chin = np.arange(self.start,int(place[5]))
            self.inside = np.union1d(band,chin[z[chin]<axis[2]+.04*scale])
            q = p[self.inside]-base
            self.above = ease(.28,.67,q@spine.up)*ease(.65,1.7,-q[:,1]/r)
        self.v,self.t = v,t.ravel().astype("u4")

    def tuck(self,p,C,T):
        # Under the chin the skin can give upwards. Inside the stand it gives inwards.
        ids = self.inside
        d,j = cKDTree(p[self.pressed]).query(p[ids],12)
        close = d[:,0]<9*self.room
        ids = ids[close]
        offset = p[self.pressed[j[close]]]-p[ids,None]
        up = C[:,2]
        inward = T+C@self.spine.base-p[ids]
        inward = norm(inward-(inward@up)[:,None]*up)
        w = self.above[close,None]
        way = norm(inward*(1-w)+w*up)
        depth = (offset*way[:,None]).sum(2)
        across = (d[close]**2-depth**2).clip(0)
        push = (depth+self.room-across/(7*self.room)).max(1).clip(0)
        p[ids] += way*(push*ease(9,5,d[close,0]/self.room))[:,None]

    def clear(self,p,n):
        # Lift a band onto the slope of the shoulder or down from the chin.
        # Project onto a local patch, so that it clears between samples too.
        ids = self.close
        if not len(ids): return
        skin = self.band[self.touch]
        at = p[ids]
        if len(self.spans): at = np.vstack((at,at[self.spans].mean(1)))
        d,j = cKDTree(p[skin],32,compact_nodes=False,balanced_tree=False).query(at,6)
        near = skin[j]
        weight = 1/(self.room**2+d*d)
        weight /= weight.sum(1,keepdims=True)
        def mean(x): return np.einsum("ij,ijk->ik",weight,x.take(near,0,mode="clip"))
        normal = norm(mean(n))
        here = mean(p)-at
        off = (here*normal).sum(1)
        push = ease(8,3,d[:,0]/self.room)*np.maximum(0,self.room+off)
        if len(self.spans):
            np.maximum.at(push,self.spans,push[len(ids):,None])
            # Carry both sides of the seam and the turned edge together.
            a,b = cKDTree(at[:len(ids)]).query_pairs(self.room,output_type="ndarray").T
            np.maximum.at(push,np.r_[a,b],push[np.r_[b,a]])
        p[ids] += normal[:len(ids)]*push[:len(ids),None]

    def dress_at(self,p,n,C,T,bend,yaw,previous=None):
        spine = self.spine
        if len(self.worn):
            here = spine.move(self.cloth,self.dress,bend,yaw)
            p[self.worn] = here@C.T+T
            n[self.worn] = (spine.move(self.cloth+self.out,self.dress,bend,yaw)-here)@C.T
        if len(self.loose):
            now = spine.move(self.laid,self.around,bend,yaw)
            before = self.laid if previous is None else spine.move(self.laid,self.around,*previous)
            p[self.loose] += (now-before)@C.T

    def anatomy(self,b,p,scale,throat):
        spine = self.spine
        r = spine.radius
        u = (p-spine.base)@spine.up
        x,y,z = ((p-spine.base)/scale).T
        a = abs(x)
        front = (u*spine.axis[1]-y*scale)/r
        angle = np.arctan2(a*scale/r,front)
        m = b.who
        adult = ease(4,21,m["age"])
        old = ease(45,85,m["age"])
        soft = ease(20,36,m["bmi"])
        strength = (.28+.72*adult)*(.76+.5*m["muscle"])*(1-.72*soft)*(1-.34*old)
        def hill(x,width): return np.exp(-(x/width)**2)
        # From the sternal notch and medial clavicle to the mastoid.
        path = .24+1.45*u
        muscle = hill(angle-path,.20)+.64*hill(angle-path-.53*(1-ease(.05,.66,u)),.28)
        muscle *= ease(-.1,.22,u)*ease(1.02,.71,u)*strength
        pit = hill(x,.017)*hill(z-.002,.017)*ease(.35,.85,front)
        shoulder = b.joints["upperarm_l"]-spine.base
        f = a*scale/shoulder[0]
        clavicle = hill(z+.003-.017*np.sin(np.pi*f)+.005*f,.010)*ease(.02,.15,f)*ease(1,.74,f)*ease(.1,.7,front)
        slope = hill(z-.062+.7*a,.036)*ease(.1,.4,-front)*ease(.17,.06,a)
        voice = hill(x,.014)*hill(u-.355,.099)*ease(.55,.9,front)
        larynx = (.00065+.0036*m["sex"]*adult)*voice
        hyoid = hill(u-.51+.05*old,.135)*hill(angle,.56)
        relief = strength*(.0038*clavicle-.003*pit+.003*slope+larynx-.003*hyoid)
        normal = clay.normals(p,self.tri)
        for _ in range(4): normal = self.mean@normal
        normal = norm(normal)*throat
        return normal*(scale*relief[:,None]),normal*(scale*.0023*muscle[:,None]),np.sign(x[:,None])

    def extend(self,p,n):
        def split(x):
            out = np.empty((len(x)+sum(len(a) for a,_ in self.edges),3),x.dtype)
            at = len(x)
            out[:at] = x
            for a,d in self.edges:
                out[at:at+len(a)] = (out.take(a,0,mode="clip")+out.take(d,0,mode="clip"))*.5
                at += len(a)
            return out
        return split(p),split(n)

    def high(self,bend,yaw):
        relief,muscle,side = self.relief
        return self.spine.move(self.home+relief+muscle*(1-.72*side*np.sin(yaw)),self.weights,bend,yaw)

    def pose(self,p,n,C,T,H,delta=None,final=True):
        spine = self.spine
        bend,yaw = spine.bend(C.T@H)
        band = self.band
        q = self.home
        relief,muscle,side = self.relief
        high = self.high(bend,yaw)
        before = p.take(band,0,mode="clip")
        offset = (before-T)@C-self.rest
        low = q+relief+muscle+offset
        high = low+self.fixed*(high-low)
        p[band] = before+self.blend*(high@C.T+T-before)
        if delta is not None: p[band] += self.speech@(delta[self.jaw]@H.T)
        self.dress_at(p,n,C,T,bend,yaw)
        if final and len(self.pressed): self.tuck(p,C,T)
        self.shade(p,n)
        self.clear(p,n)

    def shade(self,p,n):
        normal = clay.pose_normals(p.take(self.band,0,mode="clip"),self.tri)
        normal = norm(normal+.68*(self.mean@normal))
        before = n.take(self.band,0,mode="clip")
        n[self.band] = norm(before+self.blend*(normal-before))
