"""The camera of Ashen Core, which can also lean to a side."""
from dataclasses import dataclass

import numpy as np

import ashen_core


def near_plane(away):
    """Leave room in front of the subject without spending distant depth precision on empty space."""
    return min(ashen_core.Camera.near, max(1e-5, .03*float(away)))


@dataclass(frozen=True)
class Camera(ashen_core.Camera):
    roll: float = 0                                    # degrees. Above zero it leans to the right, as in a right turn

    @classmethod
    def aimed(cls, eye, target, fov=45, near=None, far=250, roll=0):
        if near is None:
            near = near_plane(np.linalg.norm(np.subtract(eye, target)))
        return cls(eye, target, fov, near, far, roll)

    def matrix(self, aspect):
        whole = super().matrix(aspect)
        if not self.roll:
            return whole
        if not np.isfinite(self.roll):
            raise ValueError("Choose a camera roll in degrees")
        c, s = np.cos(np.radians(self.roll)), np.sin(np.radians(self.roll))
        whole[:2] = [c*whole[0]-s/aspect*whole[1], s*aspect*whole[0]+c*whole[1]]
        return whole

