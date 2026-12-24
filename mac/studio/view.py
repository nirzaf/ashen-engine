"""The camera of Ashen Core, which can also lean to a side."""
from dataclasses import dataclass

import numpy as np

import ashen_core


@dataclass(frozen=True)
class Camera(ashen_core.Camera):
    roll: float = 0                                    # degrees. Above zero it leans to the right, as in a right turn

    def matrix(self, aspect):
        whole = super().matrix(aspect)
        if not self.roll:
            return whole
        if not np.isfinite(self.roll):
            raise ValueError("Choose a camera roll in degrees")
        c, s = np.cos(np.radians(self.roll)), np.sin(np.radians(self.roll))
        whole[:2] = [c*whole[0]-s/aspect*whole[1], s*aspect*whole[0]+c*whole[1]]
        return whole

