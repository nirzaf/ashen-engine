"""Metre-scale shallow water, droplets and wind response at any sample time."""
from math import pi

import numpy as np
from ashen_core import Mesh

from .locomotion import plan_route, PLANT
from .sculpt import rotate, norm

N = 129


def landings(emitter,actor,duration):
    """Derive XY splash centers directly from the planted shoes on a flat route."""
    from .schema import Problem
    opts = actor["person"]
    route = plan_route(opts)
    start = np.asarray(actor.get("position",[0,0,0]))
    offset = np.asarray(emitter.get("position",[0,0,0]))
    scale = np.asarray(emitter.get("scale",[1,1,1]))
    actor_basis = rotate(*actor.get("rotation",())) * np.asarray(actor.get("scale",[1,1,1]))
    actor_basis *= opts.get("height",1.75)/1750
    events = []
    for m in route.moves:
        if m.kind not in ("stairs","walk","turn"):
            continue
        for k in range(m.count):
            at = m.start+(k+1-PLANT)*m.seconds/m.count
            if at>=duration:
                return events
            pose = route.pose(at,opts.get("hips",1))
            side = (-1 if m.angle<0 else 1)*(-1)**k
            pos,yaw,*_ = pose.feet[side]
            foot = pos+rotate(z=yaw)@[0,-62,0]
            hit = start-offset+actor_basis@(pose.origin+rotate(z=pose.heading)@foot)
            if np.any(np.abs(hit[:2])>1.5*scale[:2]) or not -.20<=hit[2]<=.001:
                continue
            events.append(dict(at=at,xy=hit[:2],strength=.55 if m.angle else 1.))
            if len(events)>64:
                raise Problem("splashes","Use at most 64 route contacts in one pool, or author timed splashes")
    return events


class Weather:
    """Per-emitter immutable random sources. Geometry is rebuilt only for this sample."""
    def __init__(self,item):
        self.shape = item["shape"]
        events = item.get("splashes",[])
        self.events = [] if isinstance(events,str) else events
        rng = np.random.default_rng(item.get("seed",0))
        self.count = count = item.get("count",256)
        if self.shape=="pool":
            self.x,self.y = np.meshgrid(*[np.linspace(-1.5,1.5,N)]*2)
            first = (np.arange(N-1)[:,None]*N+np.arange(N-1)).ravel()
            self.indices = (first[:,None]+[0,1,N,1,N+1,N]).ravel()
            triangles = len(self.indices)//3
        elif self.shape=="reeds":
            self.root = rng.uniform(-.5,.5,(count,2))
            self.height = rng.uniform(.24,.72,(count,1))**1.3
            a = rng.uniform(0,2*pi,count)
            self.direction = np.column_stack((np.cos(a),np.sin(a)))
            self.width = rng.uniform(.002,.012,(count,1))
            self.phase = rng.uniform(0,2*pi,(count,1))
            triangles = count*12
        else:
            # Octahedra share a small unit template and smooth outward normals.
            axes = np.vstack((np.eye(3),-np.eye(3)))
            self.poly = axes[[2,0,1,2,1,3,2,3,4,2,4,0,5,1,0,5,3,1,5,4,3,5,0,4]]
            self.random = rng.random((count,7))
            triangles = count*8
        self.normals = np.broadcast_to([0.,0.,1.],(triangles*3,3))

    def at(self,time,wind,scale):
        wind = np.asarray(wind,dtype=float)
        if self.shape=="smoke":
            scale = 1.                                # a plume has no ground to cover, so all of it grows
        scale = np.broadcast_to(np.asarray(scale,dtype=float),(3,))
        if self.shape=="pool":
            return self.pool(time,wind,scale)
        if self.shape=="reeds":
            return self.reeds(time,wind,scale)
        return self.air(time,wind,scale)

    def pool(self,time,wind,scale):
        # Scale changes the footprint, not wave speeds in metres per second.
        x,y = self.x*scale[0],self.y*scale[1]
        speed = np.linalg.norm(wind)
        axis = wind/speed if speed>.001 else np.array([1.,0.])
        along = x*axis[0]+y*axis[1]
        cross = x*axis[1]-y*axis[0]
        z = (.00045+.0002*min(8,speed))*np.sin(24*along-12*time+.8*np.sin(4*cross))
        z += .00045*np.sin(16*along+20*cross-11*time)
        for event in self.events:
            age = time-event["at"]
            if not 0<age<2.8:
                continue
            dx,dy = event["xy"]
            radius = np.hypot(x-dx,y-dy)
            # The expanding front trails into a short packet of capillary waves.
            front = radius-.80*age-.065
            strength = event.get("strength",1.)
            pulse = .017*strength*min(1,age*29)*np.exp(-1.65*age)*min(1,(2.8-age)*3)
            z += pulse*np.cos(42*front)*np.exp(-(front/(.117+.086*age))**2)
        z /= scale[2]
        dy,dx = np.gradient(z,3/(N-1))
        points = np.stack((self.x,self.y,z),axis=-1)
        normals = norm(np.stack((-dx,-dy,np.ones_like(z)),axis=-1))
        return Mesh(points.reshape(-1,3)[self.indices],normals.reshape(-1,3)[self.indices])

    def reeds(self,time,wind,scale):
        # The root never moves. Bend and travelling gust both increase toward the tip.
        root = self.root*scale[:2]
        u = np.linspace(0,1,7)[None,:]
        phase = root@wind/max(.1,np.linalg.norm(wind))
        gust = (.66+.24*np.sin(time*4.2-3*phase[:,None])+.1*np.sin(self.phase+time*7.5))
        slope = self.direction*.24+gust*wind*.16
        slope /= np.maximum(1.,np.linalg.norm(slope,axis=1,keepdims=True)/1.2)
        lateral = (u*u*self.height*scale[2])[...,None]*slope[:,None,:]
        xy = root[:,None,:]+lateral
        width = self.width*(1-.98*u**1.4)
        edge = self.direction[:,None,:]*width[...,None]
        z = self.height*u*scale[2]/np.sqrt(1.+(u*np.linalg.norm(slope,axis=1)[:,None])**2)
        center = np.concatenate((xy,z[...,None]),axis=2)
        edge = np.pad(edge,((0,0),(0,0),(0,1)))
        normal = norm(np.cross(edge,np.gradient(center,axis=1)))*scale
        strip = np.stack((center-edge,center+edge),axis=2).reshape(self.count,14,3)
        ids = (np.arange(0,12,2)[:,None]+[0,1,2,1,3,2]).ravel()
        return Mesh((strip[:,ids]/scale).reshape(-1,3),normal[:,ids//2].reshape(-1,3))

    def air(self,time,wind,scale):
        a,b,c,d,e,f,g = self.random.T
        theta = 2*pi*a
        radial = np.column_stack((np.cos(theta),np.sin(theta)))
        if self.shape=="spray":
            centers = np.zeros((self.count,3))
            sizes = np.zeros((self.count,3))
            # Round-robin from an event's index keeps a drop on the same
            # trajectory when another foot lands while it is still airborne.
            for i,event in enumerate(self.events):
                age = time-event["at"]
                if not 0<=age<.8:
                    continue
                strength = event.get("strength",1.)
                sl = slice(i%3,None,3)
                dt = age-.052*b[sl]
                velocity = (.44+1.52*c[sl]**2)*np.sqrt(strength)
                z = velocity*dt-4.905*dt**2
                radius = .075+.064*d[sl]+dt*(.14+.75*e[sl])*strength
                xy = event["xy"]+radial[sl]*radius[:,None]+.19*wind*(dt**2)[:,None]
                centers[sl,:2] = xy
                centers[sl,2] = np.maximum(z,0.)
                r = np.where(z>0,.0011+.0042*f[sl]**3,0.)
                sizes[sl,:2] = r[:,None]
                sizes[sl,2] = r*(1.+.6*np.abs(velocity-9.81*dt))
        else:
            smoke = self.shape=="smoke"
            life = (1.5 if smoke else 2.8)+.55*b
            age = (time/life+a)%1
            dt = life*age
            gust = np.sin(6*f+dt*4)
            if smoke:
                radius = (.024+.155*age)*np.sqrt(c)
                xy = radial*radius[:,None]
                xy[:,0] += .06*age*gust
                z = (.39+.2*d)*dt
                radius = (.048+.072*e)*(.6+age)
            else:
                xy = (self.random[:,2:4]-.5)*scale[:2]
                z = .06+.82*e*scale[2]+.037*gust
                radius = .00075+.0021*f**3
            xy += (dt*(.45+.19*g))[:,None]*wind
            centers = np.column_stack((xy,z))
            size = radius*np.sin(pi*age)**.45
            sizes = np.repeat(size[:,None],3,axis=1)
        # Inactive droplets collapse at the surface. Keep normals finite.
        points = (centers[:,None,:]+self.poly[None,:,:]*sizes[:,None,:])/scale
        normals = self.poly[None,:,:]*scale/np.maximum(sizes[:,None,:],1e-7)
        mesh = Mesh(points.reshape(-1,3),norm(normals).reshape(-1,3))
        if self.shape=="smoke":
            # Keep the same noise offset on every face of a puff as it moves.
            mesh.smoke = np.repeat(g,len(self.poly))
        return mesh
