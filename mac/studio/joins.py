"""Local axes and origins for one sample. Resolve names before changing any of the objects."""
import numpy as np

from .sculpt import rotate


def fail(name, why):
    from .schema import Problem
    raise Problem(name+".on", why)


def anchored(at,turn,pivot):
    """Put this local point at the given place."""
    return at-turn@pivot


def place(item):
    rot = item.get("rotation", ())
    turn = (np.asarray(rot,float) if np.shape(rot)==(3,3) else rotate(*rot)) * np.asarray(item.get("scale", 1))
    if item.get("shape")=="text": turn *= item.get("size",1)
    at = np.asarray(item.get("position", (0,0,0)), float)
    if "pivot" in item: at = anchored(at,turn,item["pivot"])
    return turn, at


def joint(one, name):
    from .focus import part
    from .person import rides
    joints = getattr(one,"joints",{}) or {}
    keys = part(joints,name)
    if not keys:
        point = getattr(one,"sites",{}).get(name)
        if point is None and one is not None and name in ("seat","opening","hold","hinge","handle","edge"):
            from .act import sites
            point = sites(one.mesh).get(name)
        if np.shape(point)==(3,): return one.transform, one.position+one.transform@point
        raise ValueError(f"No joint or site called {name}")
    key = keys[0]
    axes = getattr(one,"joint_axes",{})
    return axes.get(key,axes.get(rides(key),one.transform)), joints[key]


def compose(R,T,r,t):
    """Every inner frame in each outer one, in draw order."""
    return ((R[:,None]@r).reshape(-1,3,3),
            (T[:,None]+(R[:,None]@t[...,None])[...,0]).reshape(-1,3))


def births(outer,inner):
    """A part starts over when it or any of its carriers starts over."""
    if outer is None: return inner
    if inner is None: return outer
    return np.column_stack((outer,inner))


def nested(outer,inner):
    from .ways import MOST
    if len(outer)*len(inner)>MOST: fail("copies",f"Use at most {MOST} nested copies")
    return (outer[:,None]*MOST+inner).ravel()


class Frame:
    chosen = False
    party = None

    def __init__(self, turn, at, ids=None, born=None):
        self.R = np.asarray(turn).reshape(-1,3,3)
        self.T = np.asarray(at).reshape(-1,3)
        self.ids,self.born = ids,born

    def then(self, other):
        if self is WORLD: return other
        if other is WORLD: return self
        ids = self.ids if other.ids is None else other.ids
        if self.ids is not None and other.ids is not None and not self.chosen:
            # Row numbers in nested copies are local to their outer copy.
            ids = nested(self.ids,other.ids)
        outer,inner = self.born,other.born
        if outer is not None and len(other.R)!=1: outer = np.repeat(outer,len(other.R),axis=0)
        if inner is not None and len(self.R)!=1: inner = np.tile(inner,(len(self.R),)+(1,)*(inner.ndim-1))
        frame = Frame(*compose(self.R,self.T,other.R,other.T),ids,births(outer,inner))
        if self.chosen and other.ids is None: frame.chosen = True
        return frame

    def point(self, p):
        return (self.R@np.asarray(p)[...,None])[...,0]+self.T

    def nearest(self, eye, offset=None):
        """An eye in the coordinates of the nearest copy, and the axes of that copy."""
        if not len(self.R): return WORLD.nearest(eye,offset)
        eyes = np.linalg.solve(self.R,(eye-self.T)[...,None])[...,0]
        if offset is not None: eyes -= offset
        i = np.linalg.norm(eyes,axis=1).argmin()
        return eyes[i],self.R[i]

    def eye(self, eye, offset=None): return self.nearest(eye,offset)[0]

    def select(self, name, i):
        rows = np.flatnonzero(self.ids==i) if self.ids is not None else []
        if len(rows)!=1: fail(name,f"No single copy {i} of {name}")
        frame = Frame(self.R[rows],self.T[rows])
        frame.party = self.party
        if self.born is not None:
            # Keep its identity for motion, but the chosen copy carries any number of local rows.
            frame.ids,frame.born,frame.chosen = self.ids[rows],self.born[rows],True
        return frame

    def camera(self, camera):
        from ashen_core.scene import view_matrix
        if len(self.T)!=1: fail("camera","Choose one copy for the camera, such as birds.3")
        eye,target = camera["eye"],camera["target"]
        across,vertical = view_matrix(eye,target)[:2,:3]
        roll = np.radians(camera.get("roll",0))
        up = self.R[0]@(np.sin(roll)*across+np.cos(roll)*vertical)
        eye,target = tuple(self.point(eye)[0]),tuple(self.point(target)[0])
        right,level = view_matrix(eye,target)[:2,:3]
        camera.update(eye=eye,target=target,roll=float(np.degrees(np.arctan2(right@up,level@up))))

    def lights(self, lamp):
        rows = np.broadcast_to(np.asarray(lamp,float),(len(self.R),4,4)).copy()
        rows[:,:2,:3] = rows[:,:2,:3]@self.R.transpose(0,2,1)+self.T[:,None]
        rows[:,0,3] *= np.cbrt(abs(np.linalg.det(self.R)))
        if lamp[3][3]!=-1:
            way = self.R@np.asarray(lamp[3][:3])
            rows[:,3,:3] = way/np.maximum(1e-9,np.linalg.norm(way,axis=1,keepdims=True))
        return rows if self.ids is None else rows[np.argsort(self.ids)]

    def swarm(self, local):
        if self.chosen or self.ids is None and len(self.R)==1: return self.then(local)
        if len(self.R)!=len(local.R): fail("swarm","Give one local pose per parent copy")
        born = births(self.born,local.born)
        return Frame(self.R@local.R,self.T+(self.R@local.T[...,None])[...,0],self.ids,born)

    def first(self,one):
        from .ways import put
        return put(one,self.R[:1],self.T[:1]) if len(self.T) else one

    def put(self, one):
        from .swarm import Swarm
        if self is WORLD: return one
        if hasattr(one,"records"):
            # A swarm on a swarm gives each parent its own local pose.
            frame = self.swarm(drawn(one))
            one.records[:,3:12:4] = frame.T
            one.placed(frame.R,np.eye(4))
            one.ids,one.born = frame.ids,frame.born
            return one
        if len(self.R)==1 and (self.ids is None or self.born is None and getattr(one,"follows_body",False)): return self.first(one)
        many = Swarm.of(one,self.R,self.T)
        many.ids,many.born = self.ids,self.born
        for k in ("known_as","owner","part","moving","studio_primitive","model","face_key","bulb","_float_party","_float_opts"):
            if k in vars(one): setattr(many,k,getattr(one,k))
        return many


WORLD = Frame(np.eye(3),np.zeros(3))


def drawn(one):
    if not hasattr(one,"records"): return Frame(one.transform,one.position)
    rows = one.records[:,:12].reshape(-1,3,4)
    ids = one.ids if one.ids is not None else getattr(one,"rows",np.arange(one.count))
    return Frame(rows[:,:,:3],rows[:,:,3],ids,getattr(one,"born",None))


def links(p):
    return {k:item["on"] for kind in ("objects","groups") for k,item in p.get(kind,{}).items() if "on" in item}


def check_links(p):
    from .ways import under, names
    known = names(p)+list(p.get("lamps",{}))
    parents = {k:next((q for q in reversed(chain) if isinstance(q,str)),None) for k,chain in p.get("layout",{}).items()}
    for key,name in links(p).items():
        parents[key],_ = under(name,known)
        if not parents[key]: fail(key,f"No object called {name}")
    for kind in ("lamps","views","volumes","camera"):
        for key,row in ({"camera":p["camera"]} if kind=="camera" else p.get(kind,{})).items():
            if "on" not in row: continue
            parent,_ = under(row["on"],known)
            if not parent: fail(key,f"No object called {row['on']}")
            if kind=="lamps" and key not in p["objects"]: parents[key] = parent
    for key in parents:
        chain = []
        while key:
            if key in chain: fail(key,"Attachment cycle: "+" on ".join([*chain[chain.index(key):],key]))
            chain.append(key)
            key = parents.get(key)


class Frames:
    def __init__(self, objects, links, roots=None, posed=None, make=None, time=0., moving=()):
        self.make,self.time = make,time
        self.moving = moving
        self.objects,self.links,self.roots = objects,dict(links),dict(roots or {})
        self.outer,self.active = {},[]
        self.posed,self.parts = posed,{}
        if posed:
            for key,lamp in posed.get("lamps",{}).items():
                if key not in posed["objects"]:
                    self.roots[key] = Frame(np.eye(3),lamp["position"])
                    if "on" in lamp: self.links[key] = lamp["on"]
                if "on" in lamp: self.links["lamp "+key] = lamp["on"]

    def parent(self, key):
        if key not in self.outer:
            if key in self.active:
                fail(key,"Attachment cycle: "+" on ".join([*self.active[self.active.index(key):],key]))
            self.active.append(key)
            try:
                frame = copies = WORLD
                if key in self.parts: frame = self.parent(self.parts[key])
                elif key in self.links: frame = self.find(self.links[key])
                if self.posed:
                    for link in reversed(self.posed.get("layout",{}).get(key,())):
                        if isinstance(link,str):
                            if key not in self.links: frame = self.single(link,"")
                            break
                        r,t = link
                        numbers = self.posed.get("numbers",{}).get(key)
                        ids = None if len(r)==1 and not numbers else np.arange(len(r))
                        if numbers and all(n.isdigit() for n in numbers): ids = np.asarray(numbers,int)
                        copies = Frame(r,t,ids)
                self.outer[key] = frame.then(copies)
            finally:
                self.active.pop()
        return self.outer[key]

    def find(self, name):
        if not isinstance(name,str) or not name: fail("object","Give on a name, such as hero.head")
        name = name.removesuffix(".*")
        if self.posed and "origins" in self.posed:
            from .ways import members,under,names
            root,detail = under(name,names(self.posed))
            many = members(self.posed,root) if root else []
            if detail.partition(".")[0].isdigit() and root in many:
                return self.single(root,detail)
            if len(many)>1 or many and root not in many:
                rows,ids = [],[]
                for k in many:
                    f = self.single(k,detail)
                    rows.append(f)
                    # A split outer copy no longer has a row number in its frame.
                    order = self.posed["origins"][k][1]
                    numbers = np.asarray(order[0])
                    for inner in order[1:]: numbers = nested(numbers,inner)
                    ids.extend(numbers if len(numbers)==len(f.R) else f.ids)
                rank = np.argsort(ids)
                return Frame(np.concatenate([f.R for f in rows])[rank],np.concatenate([f.T for f in rows])[rank],np.asarray(ids)[rank])
        key = name
        while key and key not in self.objects and key not in self.roots and not (self.posed and (key in self.posed["objects"] or key in self.posed.get("groups",{}))):
            key = key.rpartition(".")[0]
        if not key: fail(self.active[-1] if self.active else "object",f"No object called {name}")
        return self.single(key,name[len(key)+1:])

    def object(self,key):
        if key not in self.objects:
            self.objects[key] = self.make(self,key)
        return self.objects[key]

    def base(self,key):
        if key in self.roots: return self.roots[key]
        if key in self.objects: return drawn(self.objects[key])
        if key in self.posed.get("groups",{}): return Frame(*place(self.posed["groups"][key]))
        item = self.posed["objects"][key]
        return Frame(*place(item))

    def origin(self,key):
        """The writing frame, before a walk, a model clip or a deed moves any part."""
        return self.parent(key).then(self.base(key))

    def single(self,key,detail):
        number,_,rest = detail.partition(".")
        index = int(number) if number.lstrip("-").isdigit() else None
        if index is not None or number=="*": detail = rest
        one = self.objects.get(key)
        if self.make and key in self.posed["objects"]:
            item = self.posed["objects"][key]
            if not detail and item["shape"]=="person" and not item.get("person",{}).keys() & {"do","rig"}:
                from .locomotion import travelled
                opts = item.get("person",{})
                offset,turn,unit = travelled(opts,self.time)
                if opts.get("incline"): offset = offset*[1,1,0]
                result = self.origin(key).then(Frame(turn,offset*unit))
                return result if index is None else result.select(key,index)
            if detail or item["shape"]=="person" or key in self.moving: one = self.object(key)
        if detail and key+"."+detail in self.objects:
            result = self.single(key+"."+detail,"")
            return result if index is None else result.select(key,index)
        outer = self.parent(key)
        if detail:
            try: local = Frame(*joint(one,detail))
            except ValueError as e: fail(key,f"{key}.{detail}: {e}")
        elif one is not None and getattr(one,"follows_body",False):
            local = drawn(one).then(Frame(*one.mesh.origin_frame))
        else: local = self.base(key)
        result = outer.swarm(local) if hasattr(one,"records") and key not in self.roots else outer.then(local)
        result.party = getattr(one,"_float_party",outer.party)
        return result if index is None else result.select(key,index)

    def apply(self, scene, keys, camera, lamps):
        # A camera and a lamp may have been written before the things they go with.
        for key in self.links: self.parent(key)
        if getattr(scene,"still",False) and (self.links or "on" in camera or self.posed is not None):
            scene.origins = {k:self.origin(k) for k,o in self.objects.items() if not hasattr(o,"records")}
        view = self.find(camera.pop("on")) if "on" in camera else WORLD
        if view is not WORLD: view.camera(camera)
        lights = {i:self.find(name) for i,name in lamps.items()}
        glows = [(self.parent(name),rows) for name,rows in vars(scene).pop("carried_glows",())]
        sources = [(self.find(name),row) for name,row in getattr(scene,"sources",())]
        frames = [self.parent(key) for key in keys]
        scene.riding = {key for key,frame in zip(keys,frames) if frame is not WORLD}
        for i,frame in enumerate(frames):
            scene.objects[i] = one = frame.put(scene.objects[i])
            if frame.party and not hasattr(one,"_float_party"):
                one._float_party,one._float_opts = frame.party,None
        parties = {view.party,*(f.party for f in lights.values()),*(f.party for f,_ in glows+sources)}
        parties.discard(None)
        moves = {}
        if parties:
            from .nature import aboard
            moves = aboard(scene,parties,camera["eye"])
            if view.party in moves: moves[view.party].camera(camera)
        def carried(frame):
            return moves.get(frame.party,WORLD).then(frame)
        if lamps:
            placed, starts = [], []
            for i,lamp in enumerate(scene.lamps):
                starts.append(len(placed))
                placed.extend(carried(lights[i]).lights(lamp) if i in lights else [lamp])
            scene.lamps = placed
            for one in scene.objects:
                if not hasattr(one,"bulb"): continue
                first = starts[one.bulb]
                if hasattr(one,"records"):
                    # Frame.lights sorts lamps by id. The bulbs stay in draw order.
                    rows = np.arange(first,first+one.count)
                    if one.ids is not None: rows[np.argsort(one.ids)] = rows.copy()
                    one.bulb = rows
                else: one.bulb = first
        for frame,rows in glows:
            frame = carried(frame)
            placed = vars(scene).setdefault("glows",[])
            for lamp in rows: placed.extend(frame.lights(lamp))
        if sources:
            from .nature import add_volume
            for frame,row in sources:
                frame = carried(frame)
                for R,T in zip(frame.R,frame.T):
                    add_volume(scene,scene.surface_time,frame=(R,T),**row)
