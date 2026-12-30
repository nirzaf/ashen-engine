"""Cars, vans and buses. One law makes them all: a body is a smooth skin, and everything on it is a line drawn on that
skin, cut there and pushed in or out. A window, a door, a lamp, a grille and the holes of a wheel are the same thing."""
import json
import numpy as np
from ashen_core import Mesh
from .once import lasting, once
from .sculpt import Figure, norm
from .world import settle

PAINT, GLASS, METAL, RUBBER, DARK, WHITE, RED, AMBER, PLAIN, GLOW = range(10)       # what a face is, for the shader
PART = 13                                                                            # what a town calls a car

# Metres. `bonnet` and `boot` are heights at the end and at the glass. `screens` are the runs of the glass in front and behind.
CAR = dict(length=4.72,width=1.86,height=1.44,axles=2.86,nose=.87,wheel=.335,low=.17,bonnet=[.76,.99],cowl=.98,screens=[.90,.80],
           boot=[1.0,1.07],deck=.46,belt=[.91,.98],soft=1,lean=.24,posts=[-.02,-.98],doors=2,lamps="slim",spokes=5,taper=.17,bright=.4)
MOTORS = {
    "car": CAR,
    "taxi": dict(CAR,sign="TAXI",checks=True),
    "hatch": dict(CAR,length=4.05,width=1.77,height=1.48,axles=2.56,nose=.80,bonnet=[.80,1.02],cowl=.95,screens=[.82,.30],boot=[.98,1.01],deck=.0,posts=[-.02,-.92],spokes=7),
    "sports": dict(CAR,length=4.52,width=1.92,height=1.27,axles=2.52,nose=.98,bonnet=[.64,.86],cowl=.52,screens=[.98,1.25],boot=[.93,.95],deck=.12,
                   belt=[.86,.87],doors=1,posts=[],wheel=.35,low=.12,spokes=10,lean=.30,taper=.20),
    "suv": dict(CAR,length=4.72,width=1.95,height=1.71,axles=2.82,nose=.90,bonnet=[.97,1.15],cowl=1.0,screens=[.76,.22],boot=[1.12,1.15],deck=.0,belt=[1.08,1.14],
                wheel=.38,low=.24,posts=[.0,-.98],lean=.17,taper=.13),
    "estate": dict(CAR,length=4.8,height=1.46,screens=[.90,.26],boot=[1.0,1.03],deck=.0,posts=[-.02,-1.0]),
    "saloon": dict(CAR,length=4.75,width=1.72,height=1.42,axles=2.70,nose=.86,bonnet=[.84,.95],cowl=.74,screens=[.60,.54],posts=[-.10],boot=[.90,.96],deck=.92,
                   belt=[.90,.93],soft=.45,lean=.13,lamps="round",bright=1,spokes=0,taper=.07,wheel=.32),
    "van": dict(CAR,length=4.95,width=1.94,height=1.93,axles=3.0,nose=.92,bonnet=[.95,1.16],cowl=1.10,screens=[.78,.16],boot=[1.12,1.2],deck=0,belt=[1.1,1.16],
                wheel=.34,low=.2,lean=.10,posts=[.12],panes=1,doors=1,taper=.07,spokes=0,bright=.1,soft=.42),
    "bus": dict(CAR,length=12,width=2.55,height=3.05,axles=5.9,nose=2.72,wheel=.48,low=.32,bonnet=[1.05,1.12],cowl=5.42,screens=[.26,.10],boot=[1.4,1.4],deck=0,
                belt=[1.12,1.12],lean=.04,posts=[*np.arange(-4.75,5,1.52).round(2).tolist()],doors=0,taper=.03,spokes=0,bright=0,soft=.6,sign="route"),
}
FIELDS = ("length width height nose wheel low cowl deck lean taper axles bonnet boot belt screens posts soft bright spokes doors lamps sign checks panes like").split()


def row(kind):
    """The numbers of a car: a name, or a dict that starts from one and changes what it says."""
    said = {"like": kind} if isinstance(kind,str) else dict(kind)
    like = said.pop("like","car")
    if like not in MOTORS: raise ValueError(f"Choose {', '.join(MOTORS)} or give a row such as {{\"like\":\"car\",\"height\":1.3}}")
    if odd := set(said)-set(FIELDS): raise ValueError(f"A car takes {', '.join(FIELDS)}, not {', '.join(sorted(odd))}")
    base = MOTORS[like]
    out = dict(base,**said)
    grown = out["length"]-base["length"]                         # a longer car has its axles further apart
    if grown and "axles" not in said: out["axles"] = base["axles"]+grown*.72
    if grown and "nose" not in said: out["nose"] = base["nose"]+grown*.12
    risen = out["height"]/base["height"]
    if risen!=1:
        for k in ("bonnet","boot","belt"):
            if k not in said: out[k] = [v*(1+.45*(risen-1)) for v in base[k]]
    if min(out[k] for k in ("length","width","height","wheel","axles"))<=0: raise ValueError("Give a car its sizes in metres, above zero")
    return out


def soft(x,knots,r):
    """A line through these places with its corners rounded over r on either side."""
    at,value = np.array(knots,float).T
    o = np.linspace(-1,1,11)
    w = (1-o*o)**2
    return np.interp(np.asarray(x)[...,None]+r*o,at,value)@(w/w.sum())


def both(r,*d):
    """Inside all of these, with corners of radius r. Distances count up into the inside."""
    d = np.stack(np.broadcast_arrays(*d))
    near = np.maximum(r-d,0)
    return np.where(d.min(0)<r,r-np.sqrt((near**2).sum(0)),d.min(0))


class Skin:
    """Triangles with a point, a normal and what each is made of. `cut` is all that ever happens to it."""
    def __init__(self):
        self.p,self.n,self.t,self.ink,self.dye = np.empty((0,3)),np.empty((0,3)),np.empty((0,3),int),np.empty(0,int),np.empty((0,3))

    def add(self,p,n,t,ink,dye=(.5,.5,.5)):
        self.t = np.concatenate((self.t,np.asarray(t)+len(self.p)))
        self.p,self.n = np.concatenate((self.p,p)),np.concatenate((self.n,n))
        self.ink = np.concatenate((self.ink,np.broadcast_to(ink,len(t)).astype(int)))
        self.dye = np.concatenate((self.dye,np.broadcast_to(dye,(len(t),3))))

    def grid(self,p,ink,dye=(.5,.5,.5),loop=False,flip=False):
        """A sheet of points with smooth normals. A loop joins its last column to its first."""
        u = np.gradient(p,axis=1) if not loop else (np.roll(p,-1,1)-np.roll(p,1,1))/2
        n = np.cross(np.gradient(p,axis=0),u)
        n = norm(n+1e-12)*(-1 if flip else 1)
        for i,j in ((0,1),(-1,-2)):                                 # a sheet that ends in one point faces as what is round it
            if np.ptp(p[i],axis=0).max()<1e-6: n[i] = norm(n[j].mean(0))
        h,w = p.shape[:2]
        i = np.arange(h*w).reshape(h,w)
        if loop: i = np.column_stack((i,i[:,0]))
        a,b,c,d = i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]
        t = np.concatenate((np.stack((a,d,c),2).reshape(-1,3),np.stack((a,c,b),2).reshape(-1,3)))
        q = p.reshape(-1,3)
        t = t[np.linalg.norm(np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]),axis=1)>1e-10]
        self.add(q,n.reshape(-1,3),t[:,::-1] if flip else t,ink,dye)

    def cut(self,draw,where=None,*,ink=None,dye=None,rim=RUBBER,shade=(.012,.012,.013),push=0,drop=False,to=None,line=None):
        """Draw a line where draw(points) is zero. What lies inside, above zero, is made of `ink` and stands `push` metres deep
        behind its rim, or goes away with `drop` and leaves a rim that long. `to` is the way in, else each point's own.
        With `line` it is not the inside that counts but the drawn line, this wide on either side."""
        if line:
            self.cut(draw,where)                                    # corners on the line itself, so that it cannot slip between two
            across,draw = draw,lambda p: line-np.abs(across(p))
        t = self.t
        chosen = np.ones(len(t),bool) if where is None else where(self.p[t].mean(1),norm(self.n[t].sum(1)+1e-12),self.ink)
        if not chosen.any(): return
        f = np.zeros(len(self.p))
        used = np.unique(t[chosen])
        f[used] = draw(self.p[used])
        f[np.abs(f)<1e-6] = 1e-6
        s = f[t]>0
        many = s.sum(1)
        cross = chosen & (many>0) & (many<3)
        inside = chosen & (many==3)
        c = np.flatnonzero(cross)
        lone = np.where(many[c]==1,s[c].argmax(1),(~s[c]).argmax(1))
        a,b,d = (t[c,(lone+k)%3] for k in range(3))
        def meet(i,j):
            lo,hi,fl,fh = np.zeros(len(i)),np.ones(len(i)),f[i],f[j]
            x = fl/(fl-fh)
            for _ in range(3):                                     # the line itself, not a straight guess at it
                v = draw(self.p[i]+x[:,None]*(self.p[j]-self.p[i])) if len(i) else x
                same = (v>0)==(fl>0)
                lo,fl,hi,fh = np.where(same,x,lo),np.where(same,v,fl),np.where(same,hi,x),np.where(same,fh,v)
                x = np.clip(np.where(np.abs(fl-fh)>1e-9,lo+(hi-lo)*fl/np.where(np.abs(fl-fh)>1e-9,fl-fh,1),(lo+hi)/2),0,1)
            return self.p[i]+x[:,None]*(self.p[j]-self.p[i]),norm(self.n[i]+x[:,None]*(self.n[j]-self.n[i])+1e-12)
        (p,pn),(q,qn) = meet(a,b),meet(a,d)
        base = len(self.p)
        pi,qi = base+np.arange(len(c)),base+len(c)+np.arange(len(c))
        self.p,self.n = np.concatenate((self.p,p,q)),np.concatenate((self.n,pn,qn))
        alone = many[c]==1                                         # whether the lone corner is the one inside
        new = np.concatenate((np.stack((a,pi,qi),1),np.stack((pi,b,d),1),np.stack((pi,d,qi),1)))
        keep = np.flatnonzero(~cross)
        self.t = np.concatenate((t[keep],new))
        self.ink,self.dye = np.concatenate((self.ink[keep],np.tile(self.ink[c],3))),np.concatenate((self.dye[keep],np.tile(self.dye[c],(3,1))))
        within = np.concatenate((inside[keep],alone,~alone,~alone))
        if ink is not None: self.ink[within] = ink
        if dye is not None: self.dye[within] = dye
        if push or drop:
            way = lambda n: -n if to is None else np.broadcast_to(np.asarray(to,float),n.shape) if not callable(to) else to(n)
            sunk = lambda v,n: v+way(n)*push
            if len(c):
                wall = np.concatenate((p,q,sunk(q,qn),sunk(p,pn)))
                k = len(c)
                e = np.arange(k)
                n = norm(np.cross(q-p,way(pn)*(1 if push>=0 else -1))+1e-12)
                into = np.where(alone[:,None],self.p[a]-(p+q)/2,(self.p[b]+self.p[d])/2-(p+q)/2)*(1 if push>=0 else -1)
                n *= np.sign((n*into).sum(1,keepdims=True)+1e-15)
                faces = np.concatenate((np.stack((e,e+k,e+2*k),1),np.stack((e,e+2*k,e+3*k),1)))
                real = np.cross(wall[faces[:,1]]-wall[faces[:,0]],wall[faces[:,2]]-wall[faces[:,0]])
                turned = (real*np.tile(n,(2,1))).sum(1)<0
                faces[turned] = faces[turned][:,::-1]
            if drop:
                self.t,self.ink,self.dye = self.t[~within],self.ink[~within],self.dye[~within]
            elif within.any():
                old,back = np.unique(self.t[within],return_inverse=True)
                self.t[within] = back.reshape(-1,3)+len(self.p)
                self.p,self.n = np.concatenate((self.p,sunk(self.p[old],self.n[old]))),np.concatenate((self.n,self.n[old]))
            if len(c) and rim is not None: self.add(wall,np.tile(n,(4,1)),faces,rim,shade)

    def blob(self,at,size,ink,dye=(.5,.5,.5),square=3,n=10):
        """A rounded box, as mirrors and handles are."""
        a,b = np.meshgrid(np.linspace(0,2*np.pi,2*n+1),np.linspace(-np.pi/2,np.pi/2,n+1))
        curve = lambda v: np.sign(v)*np.abs(v)**(2/square)
        p = np.stack((curve(np.cos(b))*curve(np.cos(a)),curve(np.cos(b))*curve(np.sin(a)),curve(np.sin(b))),2)
        self.grid(p*np.asarray(size)/2+at,ink,dye,flip=True)

    def meshes(self):
        """What wears the color of the car, and all the rest with colors of its own."""
        out = []
        for mine in (self.ink==PAINT,self.ink!=PAINT):
            t = self.t[mine]
            if not len(t): out.append(None); continue
            if mine is not None and (self.ink[mine]==PAINT).all():
                used,ids = np.unique(t,return_inverse=True)
                p,n = self.p[used],self.n[used]
                pad = -len(p)%3                                     # Mesh takes triples even when the corners set the draw order
                mesh = Mesh(np.concatenate((p,p[:pad])).astype("f4"),np.concatenate((n,n[:pad])).astype("f4"))
                mesh.corners = ids.reshape(-1).astype("u4")
            else:
                key = np.column_stack((t.reshape(-1),np.repeat(np.arange(len(t)),3)))
                look = np.column_stack((self.dye[mine],np.full(len(t),.5),np.zeros(len(t)),(PART+128*self.ink[mine])/128))
                _,kind = np.unique(look,axis=0,return_inverse=True)
                pair = key[:,0]*(kind.max()+1)+np.repeat(kind.reshape(-1),3)
                _,first,ids = np.unique(pair,return_index=True,return_inverse=True)
                mesh = Figure(self.p[key[first,0]],self.n[key[first,0]],look[key[first,1]].astype("f4"),ids.reshape(-1).astype("u4"))
            mesh.alive = 20
            out.append(settle(mesh))
        return out


class Body:
    """The lines of a car from its numbers. y runs to the front, z up from the road."""
    def __init__(self,s):
        self.s = s
        L,self.H,self.half = s["length"],s["height"],s["width"]/2
        k = max(1,L/4.7)**-.5
        self.front = s["axles"]/2+s["nose"]-.30*k                    # the ends bulge out by the rest
        self.back = self.front+.50*k-L
        self.bulge = .20*k,.30*k
        self.axles = -s["axles"]/2,s["axles"]/2
        self.cowl = s["cowl"]                                       # where the windscreen meets the bonnet
        self.head = self.cowl-s["screens"][0]                       # where it meets the roof
        self.tail = self.back+s["deck"]+.02                         # where the rear glass meets the boot
        self.crown = self.tail+s["screens"][1]
        self.crown = min(self.crown,self.head-.3)
        b,d,r = s["bonnet"],s["boot"],s["soft"]
        mid = (self.crown+self.head)/2+.12
        self.over = [(self.back,d[0]),(self.tail,d[1]),(self.crown,self.H-.045),(mid,self.H),(self.head,self.H-.03),(self.cowl,b[1]),(self.front,b[0])]
        self.r = .07+.13*r

    def wing(self,y):
        """No bonnet lies lower than the wheels under it need."""
        y,R = np.asarray(y,float),self.s["wheel"]
        near = np.min([np.abs(y-a) for a in self.axles],axis=0)/(1.9*R)
        return 2.13*R+.07-.55*R*near**2

    def top(self,y):
        line,wing = soft(y,self.over,self.r),self.wing(y)+.045
        return (line+wing+np.hypot(line-wing,.05))/2                 # the higher one, with a soft way over

    def belt(self,y):
        a,b = self.s["belt"]
        line = np.interp(y,(self.back,self.front),(b,a))
        return np.maximum(np.minimum(line,self.top(y)-.05),np.minimum(self.wing(y),self.top(y)-.045))

    def wide(self,y):
        L,m = self.s["length"],(self.front+self.back)/2
        e = np.abs(y-m)/(L/2)
        return self.half*(1-self.s["taper"]*(.25*e**2+.75*e**5))

    def roof(self,y):
        """How high the glass at the side ends and how far out it is there."""
        k = np.clip((self.top(y)-self.belt(y)-.05)/max(.05,self.H-.98*np.mean(self.s["belt"])),0,1)
        rise = self.top(y)-.05-.025*k
        return rise,self.wide(y)*.945-self.s["lean"]*k*(1-.12*k)

    def rings(self,y,v):
        """The outline of the body at every y: from the middle of the floor over the side to the middle of the roof."""
        w,belt,top = self.wide(y),self.belt(y),self.top(y)
        low = self.s["low"]+.05*np.clip((np.abs(y-(self.front+self.back)/2)/(self.s["length"]/2))**6,0,1)
        rise,rim = self.roof(y)
        o = np.ones_like(y)
        waist = low+.52*(belt-low)
        x = np.stack((0*o,.80*w,.925*w,.968*w,w,.992*w,.955*w,rim,.62*rim,0*o),1)
        z = np.stack((low,low,low+.035,low+.16,waist,belt-.10,belt,rise,.25*rise+.75*top-.004,top),1)
        k = np.arange(x.shape[1])
        r = np.interp(v,[0,1.4,2,3,4,5,6,7,8,9],[.3,.3,.35,.7,.75,.42,.22,.30,.7,.5])
        o = np.linspace(-1,1,9)
        g = (1-o*o)**2
        at = np.clip(v[:,None]+r[:,None]*o,0,9)
        j = np.minimum(at.astype(int),8)
        f = at-j
        mix = np.zeros((len(v),x.shape[1]))
        np.add.at(mix,(np.arange(len(v))[:,None],j),(1-f)*g/g.sum())
        np.add.at(mix,(np.arange(len(v))[:,None],j+1),f*g/g.sum())
        side = x@mix.T
        side[:,[0,-1]] = 0
        return np.stack((side,np.broadcast_to(y[:,None],(len(y),len(v))),z@mix.T),2)

    def skin(self,step):
        y = np.linspace(self.back,self.front,2001)                   # close together at the ends and the wheels, wide along a plain flank
        far = np.min([y-self.back,self.front-y,*(np.abs(y-a) for a in self.axles)],axis=0)
        need = np.concatenate(([0],np.cumsum((1/(1+3*np.clip((far-.9)/.5,0,1)))[1:]*(y[1]-y[0]))))
        y = np.interp(np.linspace(0,need[-1],max(12,round(need[-1]/step))+1),need,y)
        per = np.array([.7,.12,.14,.32,.32,.12,.45,.35,.5])*max(1,self.H/1.45)       # metres each piece of the outline is long
        v = np.concatenate([np.linspace(i,i+1,max(1,round(m/step)),endpoint=False) for i,m in enumerate(per)]+[[9]])
        half = self.rings(y,v)
        ring = np.concatenate((half,half[:,-2::-1]*[-1,1,1]),1)
        ends = []
        s = np.cos(np.linspace(0,np.pi/2,max(4,round(.6/step))))[1:]    # close steps where it turns the corner
        s[-1] = 0
        for e,deep in zip((0,-1),self.bulge):
            r = ring[e]
            mid = np.array([0,r[0,1],(r[:,2].min()+r[:,2].max())/2])
            cap = mid+(r-mid)*s[:,None,None]
            cap[:,:,1] += (1 if e else -1)*deep*(1-s**2.8)[:,None]**(1/2.8)
            ends.append(cap)
        p = np.concatenate((ends[0][::-1],ring,ends[1]))
        z,yy = p[:,:,2],p[:,:,1]
        lean = lambda z,mid,h: -.13*np.clip(np.abs(z-mid)/h,0,1.3)**2
        nose,rump = np.clip((yy-self.front+.55)/.65,0,1)**2,np.clip((self.back+.45-yy)/.55,0,1)**2
        p[:,:,1] += nose*lean(z,.47*self.s["bonnet"][0]/.70,.42*max(1,self.s["bonnet"][0]/.8))-rump*lean(z,.55,.7*max(1,self.s["boot"][0]/1.0))*(self.H<2.5)
        wheel = self.s["wheel"]                                      # the wings swell over the wheels
        for a in self.axles:
            d = np.hypot(yy-a,z-wheel)-1.22*wheel
            p[:,:,0] += np.sign(p[:,:,0])*.022*np.exp(-(d/.13)**2)*(np.abs(p[:,:,0])>.8*self.half)
        return p


def oval(y,z,a,b,w,h,r):
    """Inside a rounded rectangle round a, b."""
    return both(r,w/2-np.abs(y-a),h/2-np.abs(z-b))


def wheel(s,step,side):
    """A tyre and its rim. The holes between the spokes are cut like windows."""
    R = s["wheel"]
    out = Skin()
    fine = step<.05
    n = 72 if fine else 36 if step<.1 else 14 if step<.3 else 8
    a = np.linspace(0,2*np.pi,n,endpoint=False)
    def spin(xr,ink,dye,flip=False):
        xr = np.array(xr)
        p = np.stack((np.broadcast_to(xr[:,:1],(len(xr),n)),xr[:,1:]*np.cos(a),xr[:,1:]*np.sin(a)),2)
        out.grid(p,ink,dye,loop=True,flip=flip)
    f = .70 if s["length"]<6 else .56                             # how much of the wheel is rim
    if step>=.3:
        spin([[.012,R*f],[0,R],[-.19,R],[-.215,R*.86]],RUBBER,(.011,.011,.012))
    else:
        k = np.linspace(0,1,9 if fine else 5)
        wall = np.column_stack((.012+.03*np.sin(np.pi*np.minimum(1,k*1.15)),R*(f+(1-f)*k**.92)))
        wall[-1] = [-.012,R]
        spin(np.concatenate((wall,[[-.03,R*1.003],[-.10,R*1.004],[-.17,R*1.003],[-.19,R*.985],[-.215,R*.86]])),RUBBER,(.011,.011,.012))
    grey = (.42,.43,.45)
    if fine:                                                       # the tread
        for x in (-.055,-.10,-.145): out.cut(lambda p,x=x: p[:,0]-x,line=.005,where=lambda c,m,i: np.hypot(c[:,1],c[:,2])>.97*R,push=.007,ink=RUBBER,rim=RUBBER)
    if step>=.3:
        spin([[.012,R*f],[.012,.001]],METAL,(.3,.31,.33))
    elif step>=.1:
        spin([[.0,R*f],[.012,.3*R],[.012,.001]],METAL,(.3,.31,.33))
    else:
        spin([[.012,R*f],[.018,R*(f-.02)],[.006,R*(f-.05)],[-.05,R*(f-.075)],[-.15,R*(f-.085)]],METAL,grey)
        spin([[-.075,R*(f-.10)],[-.075,.001]],DARK,(.02,.02,.022))
        spin([[-.055,R*(f-.17)],[-.05,R*(f-.19)],[-.05,.001]],METAL,(.20,.19,.185))              # the brake disc
        face = Skin()
        r = np.linspace(R*(f-.045),.001,14 if fine else 8)
        x = -.004-.035*np.sin(np.pi*np.clip((r/R-.12)/(f-.12),0,1))*(1 if s["spokes"] else .3)+.012*np.exp(-(r/.035)**2)
        p = np.stack((np.broadcast_to(x[:,None],(len(r),n)),r[:,None]*np.cos(a),r[:,None]*np.sin(a)),2)
        face.grid(p,METAL,grey,loop=True)
        m = s["spokes"] or 12
        def holes(p):
            q,t = np.hypot(p[:,1],p[:,2]),np.arctan2(p[:,2],p[:,1])*m/(2*np.pi)
            t = np.abs(t-np.round(t))*2*np.pi/m                    # to the middle of the nearest spoke
            if not s["spokes"]: return oval(t*q,q,np.pi/m*q,.42*R,.034,.034,.017)      # a steel wheel has a ring of round holes
            return both(.018,q*np.sin(np.minimum(t,np.pi/2))-(.030+.03*(1-q/(f*R)))*min(1,5.5/m)*R/.335,q-.17*R,(f-.085)*R-q)
        face.cut(holes,drop=True,push=.03,to=(-1,0,0),rim=METAL,shade=tuple(.6*c for c in grey))
        if s["spokes"]: face.cut(lambda p: .11*R-np.hypot(p[:,1],p[:,2]),ink=DARK,dye=(.03,.03,.032),push=-.004,to=(-1,0,0),rim=METAL)
        out.add(face.p,face.n,face.t,face.ink,face.dye)
    if side<0:
        out.p,out.n,out.t = out.p*[-1,1,1],out.n*[-1,1,1],out.t[:,::-1]
    return out.meshes()[1]


@lasting
def made(words,step):
    """The body in the color of the car, the rest of it, and its two kinds of wheel, cut as finely as `step` in metres."""
    s = json.loads(words)
    b = Body(s)
    skin = Skin()
    grid = b.skin(step)
    skin.grid(grid,PAINT)
    middle = skin.p[skin.t].mean(1)
    if ((skin.n[skin.t].mean(1)*(middle-[0,middle[:,1].mean(),.6])).sum(1)).mean()<0: skin.n,skin.t = -skin.n,skin.t[:,::-1]
    near,mid = step<.05,step<.1
    R,half,front,back = s["wheel"],b.half,b.front+b.bulge[1],b.back-b.bulge[0]
    big = s["height"]>2.5
    black,seal,chrome = (.016,.016,.017),(.01,.01,.011),(.62,.63,.65)
    painted = lambda c,n,i: i==PAINT
    flank = lambda c,n,i: (i==PAINT)&(np.abs(n[:,0])>.35)
    ahead = lambda c,n,i: (i==PAINT)&(c[:,1]>front-.95)
    behind = lambda c,n,i: (i==PAINT)&(c[:,1]<back+.55)

    # The wheels stand in holes, with a dark lining behind.
    for a in b.axles:
        hole = lambda p,a=a: 1.13*R-np.hypot(p[:,1]-a,np.maximum(p[:,2]-R,0)+np.minimum(p[:,2]-R,0)*.55)
        for e in (-1,1):
            skin.cut(hole,lambda c,n,i,e=e: (c[:,0]*e>.62*half)&(c[:,2]<2.4*R),drop=True,push=.24,to=(-e,0,0),rim=DARK,shade=black)
            t = np.linspace(0,2*np.pi,13 if step>=.3 else 25)
            x = e*(float(b.wide(np.array([a]))[0])-.27)
            skin.grid(np.stack([np.column_stack((t*0+x,a+q*np.cos(t),np.maximum(R+q*np.sin(t),s["low"]+.02))) for q in (1.25*R,.01)]),DARK,black,flip=e<0)
    # Glass. Between belt and roof at the side, a pane between each two posts, and one in front and behind.
    pillar = .055 if not big else .05
    def side(p):
        y,z = p[:,1],p[:,2]
        rise,_ = b.roof(y)
        slope = np.sqrt(1+((b.roof(y+.02)[0]-b.roof(y-.02)[0])/.04)**2)
        d = [z-b.belt(y)-.028,(rise-z)/slope-pillar]
        return y,z,d
    posts = sorted(s["posts"])
    edges = [-99,*posts,99]
    if s.get("panes"): edges = edges[-1-s["panes"]:]
    if mid or not posts:
        for lo,hi in zip(edges,edges[1:]):
            def pane(p,lo=lo,hi=hi):
                y,_,d = side(p)
                ends = [y-lo-.035]+[hi-.035-y]
                return both(.045,*d,*ends)
            skin.cut(pane,flank,ink=GLASS,dye=(.01,.013,.016),push=.012,rim=RUBBER,shade=seal)
    else: skin.cut(lambda p: both(.05,*side(p)[2],p[:,1]-(-99 if not s.get("panes") else edges[0])),flank,ink=GLASS,dye=(.01,.013,.016))
    def screen(p):
        y = p[:,1]
        run = np.hypot(b.cowl-b.head,b.H-b.s["bonnet"][1])/max(.1,b.cowl-b.head)
        return both(.07,(b.cowl-.05-y)*run,(y-b.head-.05)*run,np.minimum(b.roof(y)[1]-.045,.86*half)-np.abs(p[:,0]))
    def shield(p):                                                     # an upright one is drawn as it is seen from the front
        z = p[:,2]
        return both(.09,z-b.s["bonnet"][1]-.10,b.H-.42-z,half*.94-np.abs(p[:,0]))
    fore = lambda c,n,i: (i==PAINT)&(c[:,1]>b.head-.1)&(c[:,2]>b.s["bonnet"][1]-.08)&(n[:,1]>.12)&(np.abs(n[:,0])<.85)
    skin.cut(shield if big else screen,fore,ink=GLASS,dye=(.012,.015,.018),push=.008,rim=RUBBER,shade=seal)
    steep = s["screens"][1]<.25 or s["deck"]<.1
    def pane(p):
        x,y,z = np.abs(p[:,0]),p[:,1],p[:,2]
        if steep: return both(.07,z-b.s["boot"][1]-.05,b.H-(.13 if not big else .5)-z,b.roof(np.full(len(z),b.crown))[1]*(1.05-.12*np.clip(z-b.s["boot"][1],0,1))-.10-x)
        run = np.hypot(b.crown-b.tail,b.H-b.s["boot"][1])/max(.1,b.crown-b.tail)
        return both(.07,(y-b.tail-.05)*run,(b.crown-.05-y)*run,np.minimum(b.roof(y)[1]-.05,.82*half)-x)
    aft = lambda c,n,i: (i==PAINT)&(c[:,1]<b.crown+.1)&(c[:,2]>b.s["boot"][1]-.02)&(n[:,1]<-.08)&(np.abs(n[:,0])<.8)
    skin.cut(pane,aft,ink=GLASS,dye=(.012,.015,.018),push=.008,rim=RUBBER,shade=seal)
    # Below: a dark sill, a mouth, lamps and plates.
    low = s["low"]
    skin.cut(lambda p: low+.075-p[:,2],painted,ink=DARK,dye=black)
    nose,rump = s["bonnet"][0],s["boot"][0]
    lit = .80*nose if not big else .62
    wide = float(b.wide(np.array([front-.1]))[0])
    if s["lamps"]=="round" and not big:
        reach = [(e*(.70*wide),lit,.21,.21,.105) for e in (-1,1)]
        mouth = (0,lit,1.05*wide,.17,.02)
    elif big:
        reach = [(e*(.78*wide),lit,.30,.17,.05) for e in (-1,1)]
        mouth = (0,.62,1.0*wide,.12,.03)
    else:
        reach = [(e*(.80*wide),lit,.46,.115,.045) for e in (-1,1)]
        mouth = (0,.56*nose,1.22*wide,.23*nose,.06)
    def along(p):                                                      # across the end and on round the corner
        gap = np.where(p[:,1]>0,front-p[:,1],p[:,1]-back)
        return np.sign(p[:,0])*(np.abs(p[:,0])+.8*np.maximum(0,gap-.16))
    for x,z,w,h,r in reach:
        tilt = lambda p,x=x,z=z: p[:,2]-z-(.17 if s["lamps"]=="slim" and not big else 0)*(np.abs(p[:,0])-abs(x))
        skin.cut(lambda p,x=x,z=z,w=w,h=h,r=r,tilt=tilt: oval(along(p),tilt(p),x,0,w,h,r),ahead,ink=GLASS if mid else WHITE,dye=(.05,.055,.06) if mid else (.9,.9,.9),push=.014,rim=METAL if s["bright"]>.6 else RUBBER,shade=chrome if s["bright"]>.6 else seal)
        lens = lambda c,n,i: (i==GLASS)&(c[:,1]>front-.95)&(c[:,2]<z+.3)&(c[:,2]>z-.2)
        if mid:
            if r>.09: skin.cut(lambda p,x=x,tilt=tilt: .074-np.hypot(p[:,0]-x,tilt(p)),lens,ink=WHITE,dye=(.9,.9,.9))
            else:
                for q in (-.10,.06) if not big else (0,): skin.cut(lambda p,x=x,q=q,tilt=tilt: .030-np.hypot(p[:,0]-x-q*np.sign(x),tilt(p)+.012),lens,ink=WHITE,dye=(.9,.9,.9),push=.008,rim=METAL,shade=chrome)
                skin.cut(lambda p,x=x,w=w,h=h,r=r,tilt=tilt: oval(along(p),tilt(p),x,0,w,h,r)-.014,line=.005,where=lambda c,n,i,z=z,tilt=tilt: lens(c,n,i)&(tilt(c)>.004),ink=WHITE,dye=(.9,.9,.9))
    x,z,w,h,r = mouth
    skin.cut(lambda p: both(r,w/2-np.abs(p[:,0])-.35*np.abs(p[:,2]-z)*(s["lamps"]=="slim"),h/2-np.abs(p[:,2]-z)),ahead,ink=DARK,dye=black,push=.035,rim=METAL if s["bright"]>.6 else DARK,shade=chrome if s["bright"]>.6 else black)
    if mid: skin.cut(lambda p: .0065-np.abs((p[:,2]-z)/.032-np.round((p[:,2]-z)/.032))*.032,lambda c,n,i: (i==DARK)&(c[:,1]>front-.5)&(np.abs(c[:,2]-z)<h/2)&(np.abs(c[:,0])<w/2)&(n[:,1]>.6),ink=METAL,dye=chrome if s["bright"]>.6 else (.05,.05,.054),push=-.012,rim=METAL,shade=(.05,.05,.054))
    red = .80*rump if not big else .9
    wide = float(b.wide(np.array([back+.1]))[0])
    if big: tails = [(e*.86*wide,red,.13,.44,.03) for e in (-1,1)]
    elif s["deck"]<.1 and s["height"]>1.4: tails = [(e*(wide+.01),red-.02,.24,.34,.05) for e in (-1,1)]
    elif s["lamps"]=="round": tails = [(e*.70*wide,.80*rump,.34,.13,.02) for e in (-1,1)]
    else: tails = [(e*.84*wide,.86*rump,.66*wide,.115,.04) for e in (-1,1)]
    for x,z,w,h,r in tails:
        skin.cut(lambda p,x=x,z=z,w=w,h=h,r=r: oval(along(p),p[:,2],x,z,w,h,r),behind,ink=PLAIN if mid else RED,dye=(.10,.003,.004) if mid else (.5,.01,.008),push=.006,rim=RUBBER,shade=seal)
        if mid: skin.cut(lambda p,x=x,z=z,w=w,h=h,r=r: oval(along(p),p[:,2],x,z,w,h,r)-.022,line=.011,where=lambda c,n,i,x=x,z=z: (i==PLAIN)&(c[:,1]<back+.55)&(np.abs(c[:,2]-z)<.3),ink=RED,dye=(.5,.01,.008))
    if s["lamps"]=="slim" and not big:                                 # what the road sees of the bumpers is black
        skin.cut(lambda p: both(.05,.62*half-np.abs(p[:,0])+.4*(low+.17-p[:,2]),low+.17-p[:,2]),lambda c,n,i: ahead(c,n,i)&(n[:,1]>.2),ink=DARK,dye=black,push=.02,rim=DARK,shade=black)
        skin.cut(lambda p: both(.05,.74*half-np.abs(p[:,0])+.4*(low+.20-p[:,2]),low+.20-p[:,2]),lambda c,n,i: behind(c,n,i)&(n[:,1]<-.2),ink=DARK,dye=black,push=.015,rim=DARK,shade=black)
    if not mid:
        # A small light may lie wholly between samples of the body. Keep its face on the coarse skin.
        for lamps,ink,dye,end in ((reach,WHITE,(.9,.9,.9),front),(tails,RED,(.5,.01,.008),back)):
            lit = skin.p[skin.t[skin.ink==ink],0].mean(1)
            for x,z,w,h,_ in lamps:
                if not (lit*x>0).any():
                    skin.grid(np.array([[(x+i*w,end,z+j*h) for i in (-.5,.5)] for j in (-.5,.5)]),ink,dye,flip=end<0)
        return finish(skin,s,step,b)

    # Doors, lids and bumpers are thin lines pushed in.
    line = .0032 if near else .005
    def groove(draw,where): skin.cut(draw,where,line=line,ink=RUBBER,dye=seal,push=.009,rim=RUBBER,shade=seal)
    belt = lambda y: b.belt(y)
    if s["doors"]:
        low_ = low+.12
        hinge = min(b.cowl+.10,b.axles[1]-1.24*R)
        ends = sorted([hinge,*(sorted(s["posts"],reverse=True)[:s["doors"]] or [max(b.axles[0]+1.0*R,hinge-1.25)])],reverse=True)
        if s["doors"]>1 and len(ends)==2: ends.append(max(b.axles[0]+.45*R,ends[1]-.98))
        for hi,lo in zip(ends,ends[1:]):
            def door(p,hi=hi,lo=lo):
                y,z = p[:,1],p[:,2]
                free = np.hypot(y-b.axles[0],z-R)-1.24*R              # a rear door goes round the wheel
                return both(.07,hi-y,y-lo,z-low_,free)
            groove(door,lambda c,n,i: (i==PAINT)&(np.abs(n[:,0])>.3)&(c[:,2]<belt(c[:,1])+.012))
        for k,(hi,lo) in enumerate(zip(ends,ends[1:])):
            y = lo+.20
            z = float(belt(np.array([y]))[0])-.115
            x = float(b.wide(np.array([y]))[0])
            for e in (-1,1): skin.blob((e*(x+.006),y,z),(.03,.19,.026),PAINT if s["bright"]<.6 else METAL,chrome)
    if s.get("panes") and s["posts"]:
        # Behind the last window the side is blind: a sliding door, the rail it runs on, a strip that takes the knocks, and two doors at the back.
        lead,rear = max(s["posts"])-.06,b.axles[0]+1.32*R
        blind = lambda c,n,i: (i==PAINT)&(np.abs(n[:,0])>.3)
        groove(lambda p: both(.06,lead-p[:,1],p[:,1]-rear,p[:,2]-low-.12,b.H-.24-p[:,2]),blind)
        groove(lambda p: both(.05,rear-.10-p[:,1],p[:,1]-back-.22,p[:,2]-belt(p[:,1])-.05,b.H-.27-p[:,2]),blind)
        skin.cut(lambda p: both(.012,rear-p[:,1],p[:,1]-back-.18,.018-np.abs(p[:,2]-belt(p[:,1])+.02)),blind,ink=DARK,dye=black,push=.012,rim=DARK,shade=black)
        skin.cut(lambda p: both(.03,front-.95-p[:,1],p[:,1]-back-.12,.055-np.abs(p[:,2]-.56),np.min([np.hypot(p[:,1]-a,p[:,2]-R) for a in b.axles],0)-1.28*R),blind,ink=DARK,dye=(.03,.03,.032),push=-.012,rim=DARK,shade=black)
        groove(lambda p: both(.05,.86*half-np.abs(p[:,0]),p[:,2]-low-.24,b.H-.13-p[:,2]),lambda c,n,i: behind(c,n,i)&(n[:,1]<-.3))
        skin.cut(lambda p: .006-np.abs(p[:,0]),lambda c,n,i: (c[:,1]<back+.3)&(n[:,1]<-.3)&(c[:,2]>low+.24)&(c[:,2]<b.H-.13)&((i==PAINT)|(i==GLASS)),ink=RUBBER,dye=seal,push=.009,rim=RUBBER,shade=seal)
    if big:
        for y0 in (b.front-.85,b.axles[0]+2.6):                        # folding doors on the side of the kerb
            for off in (0,.6):
                box = lambda p,y0=y0,off=off: oval(p[:,1],p[:,2],y0-off,1.42,.58,2.0,.05)
                skin.cut(box,lambda c,n,i: (n[:,0]>.5)&(i!=DARK),ink=GLASS,dye=(.012,.014,.016),push=.015,rim=RUBBER,shade=seal)
    else:
        lid = lambda p: both(.10,b.wide(p[:,1])*.86-.10*np.clip((p[:,1]-b.cowl)/(front-b.cowl),0,1)-np.abs(p[:,0]),front-.10-p[:,1])
        groove(lid,lambda c,n,i: (i==PAINT)&(n[:,2]>.35)&(c[:,1]>b.cowl))
        if s["deck"]>.1: groove(lambda p: both(.08,b.roof(np.maximum(p[:,1],b.tail))[1]*.86-np.abs(p[:,0]),p[:,2]-.62*rump),lambda c,n,i: (i==PAINT)&(c[:,1]<b.tail)&(n[:,1]<.5)&(np.abs(n[:,0])<.7))
        else: groove(lambda p: both(.08,b.roof(np.full(len(p),b.crown))[1]*1.02-np.abs(p[:,0]),p[:,2]-.5*rump,b.H-.05-p[:,2]),lambda c,n,i: (i==PAINT)&(c[:,1]<b.crown)&(n[:,1]<-.1)&(np.abs(n[:,0])<.7))
        for end,z in ((ahead,.60*nose if s["lamps"]=="round" else .70*nose),(behind,.60*rump)):
            groove(lambda p,z=z: p[:,2]-z-.03*np.abs(p[:,0]),lambda c,n,i,end=end: end(c,n,i)&(np.abs(n[:,2])<.6)&np.where(c[:,1]>0,c[:,1]>b.axles[1]+1.15*R,c[:,1]<b.axles[0]-1.15*R))
    if s["bright"]>.3 and not big:                                     # a bright line under the glass
        skin.cut(lambda p: p[:,2]-belt(p[:,1])-.012,line=.008,where=lambda c,n,i: (i==PAINT)&(np.abs(n[:,0])>.3)&(c[:,1]<b.cowl-.05)&(c[:,1]>b.tail+.1),ink=METAL,dye=chrome,push=-.004,rim=METAL,shade=chrome)
    if s["bright"]>.6:
        for z,where in ((.52*nose,ahead),(.52*rump,behind)):
            skin.cut(lambda p,z=z: .045-np.abs(p[:,2]-z),lambda c,n,i,where=where: where(c,n,i)&(np.abs(c[:,2]-z)<.12)&np.where(c[:,1]>0,c[:,1]>b.axles[1]+1.2*R,c[:,1]<b.axles[0]-1.2*R),ink=METAL,dye=chrome,push=-.05,rim=METAL,shade=chrome)
    if s.get("checks"):
        z0 = lambda y: b.belt(y)-.20
        band = lambda c,n,i: (i==PAINT)&(np.abs(n[:,0])>.5)&(np.abs(c[:,1])<1.0*b.axles[1]-1.1*R+.3)
        side = 1.0*b.axles[1]-1.1*R+.3
        skin.cut(lambda p: p[:,2]-z0(p[:,1]),line=.055,where=band,ink=PLAIN,dye=(.02,.02,.021))
        strip = lambda c,n,i: (i==PLAIN)&(np.abs(n[:,0])>.5)&(np.abs(c[:,2]-z0(c[:,1]))<.056)&(np.abs(c[:,1])<side+.1)
        skin.cut(lambda p: p[:,2]-z0(p[:,1]),strip)
        for y in np.arange(-round(side/.055)-1,side/.055+1)*.055: skin.cut(lambda p,y=y: p[:,1]-y,strip)
        c,n = skin.p[skin.t].mean(1),norm(skin.n[skin.t].sum(1)+1e-12)
        skin.dye[strip(c,n,skin.ink)&((np.floor(c[:,1]/.055)+np.floor((c[:,2]-z0(c[:,1]))/.055))%2>0)] = (.78,.77,.72)
    # What is put on: mirrors, plates and wipers.
    y = b.cowl-.20 if not big else front-.25
    z = float(belt(np.array([y]))[0])+.10 if not big else 2.1
    x = float(b.roof(np.array([y]))[1][0]) if not big else half
    x = max(x,.90*float(b.wide(np.array([y]))[0])) if not big else float(b.wide(np.array([y]))[0])*.945-.03
    for e in (-1,1):
        size = (.21,.10,.135) if not big else (.12,.16,.42)
        skin.blob((e*(x+.115),y,z),size,PAINT if not big else DARK,black)
        skin.blob((e*(x+.115),y-.036,z),(.17 if not big else .09,.05,.105 if not big else .36),METAL,(.25,.27,.30),6)
        skin.blob((e*(x+.02),y+.01,z-.045),(.13,.05,.04),DARK,black) if not big else skin.blob((e*(x-.02),y-.06,z+.19),(.30,.045,.045),DARK,black)
    probe = lambda z,sign: float((sign*grid[:,:,1])[np.abs(grid[:,:,2]-z)<max(.03,step)].max()) if (np.abs(grid[:,:,2]-z)<max(.03,step)).any() else abs(front if sign>0 else back)
    for sign,z in ((1,mouth[1]-.02 if not big else .42),(-1,.60*rump+.09 if s["deck"]>.1 and s["lamps"]=="slim" else .47*rump if not big else .55)):
        at = sign*(probe(z,sign)+.006)
        skin.blob((0,at,z),(.52,.016,.115),PLAIN,(.72,.72,.68),9)
        if near: skin.blob((0,at-sign*.004,z),(.54,.016,.135),DARK,black,9)
    if near:
        for x0,x1 in (((-.62,.02),(.02,.66)) if not big else ()):
            y0 = b.cowl-.03
            t = np.linspace(0,1,7)[:,None]
            q = np.array([x0*half*1.0,y0,0])*(1-t)+np.array([x1*half*1.0-.06,y0-.09,0])*t
            q[:,2] = b.top(q[:,1])+.012-.03*(np.abs(q[:,0])/half)**2
            for u,v in zip(q,q[1:]): skin.blob((u+v)/2,(abs(v[0]-u[0])+.01,.016,.016),DARK,black,2,4)
    return finish(skin,s,step,b)


def finish(skin,s,step,b):
    if sign := s.get("sign"):
        if sign=="route":                                           # where a bus goes, over its windscreen
            skin.cut(lambda p: oval(p[:,0],p[:,2],0,b.H-.24,1.5,.21,.03),lambda c,n,i: (n[:,1]>.4)&(c[:,1]>b.front-.6),ink=GLOW,dye=(.9,.45,.08),push=.01,rim=RUBBER)
            if not (skin.ink==GLOW).any():
                skin.grid(np.array([[(x,b.front+b.bulge[1],b.H-z) for x in (-.75,.75)] for z in (.345,.135)]),GLOW,(.9,.45,.08))
        else:
            y = (b.crown+b.head)/2+.12
            p = np.array([[(e*w,y+d*k,z) for e,k in ((-1,-1),(1,-1),(1,1),(-1,1),(-1,-1))] for w,d,z in ((.33,.105,b.H-.02),(.33,.105,b.H+.03),(.27,.06,b.H+.16),(.25,.04,b.H+.17),(0,0,b.H+.17))])
            n = 3 if step<.05 else 1
            for i in range(4):
                face = p[:,i:i+2]
                skin.grid(np.stack([face[:,0]+(face[:,1]-face[:,0])*t for t in np.linspace(0,1,n+1)],1),GLOW,(.95,.74,.36),flip=False)
    body,rest = skin.meshes()
    return body,rest,wheel(s,step,1),wheel(s,step,-1)


def motor(kind,step=.03):
    """The parts of a car: its painted body, everything else on it, and a wheel for each side with the four places they turn at."""
    s = row(kind)
    half,R = s["width"]/2,s["wheel"]
    body,rest,right,left = once(made,json.dumps(s,sort_keys=True),step)
    taper = Body(s).wide(np.array([-s["axles"]/2,s["axles"]/2]))
    turns = [(right if e>0 else left,[e*(w-.045),y,R]) for e in (-1,1) for y,w in zip((-s["axles"]/2,s["axles"]/2),taper)]
    return s,body,rest,turns
