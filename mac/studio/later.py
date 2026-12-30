"""Naming a thing in a shot only writes it down. What is written down is made together, on all cores, when the frame has been
read to its end. So whoever writes a shot names one thing after another and never thinks about cores."""
from copy import copy
from functools import partial
from pathlib import Path
import sys

from ashen_core import Mesh
from ashen_core.scene import Instance
from .crew import several
from .once import here, name

HERE = str(Path(__file__).parent)
GROUNDS = ("smoke", "country", "pavement", "grove", "at", "axes", "sea")              # what makes something smoke, a town or land. None of these waits


class Later(Mesh):
    """A mesh that is only written down: call is a function and its arguments, and then() finishes what that gives, if need be.
    Whoever looks at it has it made. What nobody looked at while a frame was read is made at its end, together and on all cores.
    What is known beforehand comes by name. The function belongs to a module and gives the same for the same arguments."""

    def __init__(self, call, then=None, **told):
        line = sys._getframe(1)
        while line and line.f_code.co_filename.startswith(HERE): line = line.f_back
        self.__dict__.update(told, told=told, call=call, then=then, line=line and (line.f_code.co_filename, line.f_lineno))

    def __getattr__(self, k):
        if k in GROUNDS or k.startswith("__"): raise AttributeError(k)
        return getattr(self.made(), k)

    def __setattr__(self, k, v):
        setattr(self.made(), k, v)

    def __copy__(self):
        return copy(self.made())

    def __reduce__(self):
        """As what it is now. Somebody may have changed it since it was made."""
        if "mesh" in self.__dict__: return same, (self.mesh,)
        return partial(Later, **self.told), (self.call, self.then)

    def ready(self):
        """The mesh, if that is made already."""
        return self.made() if here(name(self.call[1], self.call[2:]), self.call[1]) else self

    def failed(self, wrong):
        """Point to the line that asked for this mesh."""
        if not self.line: raise wrong
        exec(compile("\n"*(self.line[1]-1)+"raise wrong", self.line[0], "exec"), {"wrong": wrong})

    def made(self, *value):
        if "mesh" not in self.__dict__:
            try:
                value, = value or several([self.call])
                mesh = self.then(value) if self.then else value
            except Exception as wrong: self.failed(wrong)
            mesh.__dict__.update(self.told)
            self.__dict__["mesh"] = mesh
        return self.__dict__["mesh"]


def same(mesh):
    return mesh


def finish(objects, meshes):
    """Make what is still only written down and put it into its place."""
    things = [m for m in dict.fromkeys([*(o.mesh for o in objects), *meshes.values()]) if type(m) is Later]
    new = [m for m in things if "mesh" not in m.__dict__]
    try:
        for m, value in zip(new, several([m.call for m in new])): m.made(value)
    except MemoryError as wrong:                                 # never repeat the allocation just to locate it
        for m in new:
            if len(new) == 1 or m.call is getattr(wrong, "item", None):
                owner = next((vars(o).get("owner") for o in objects if o.mesh is m), None)
                if owner: wrong.path = f"$.objects.{owner}"
                m.failed(wrong)
        raise
    except Exception:
        for m in new: m.made()                                   # one after another the first that fails says where it was written
        raise
    for o in objects:
        if type(o.mesh) is Later: o.mesh = o.mesh.made()
    for k, m in meshes.items():
        if type(m) is Later: meshes[k] = m.made()


class Posed(Instance):
    """An object that somebody else goes by: where its joints are, and what it holds. `known` tells that when it is first asked for."""

    def __getattr__(self, k):
        if k in ("joints", "frames", "contacts", "gait", "balance", "grasps", "at") and (known := self.__dict__.pop("known", None)):
            known(self)
            return getattr(self, k)
        raise AttributeError(f"{type(self).__name__} has no {k}")
