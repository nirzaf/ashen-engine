"""Morning. The light has done its work."""
import math

import numpy as np
from ashen_core import Mesh
from island import LAMP, rock, tower
from studio.sculpt import rotate

DURATION = 5.5
random = np.random.default_rng(4)
FLOCK = random.normal(size=(26, 3))*(7, 5, 2.2)
BEAT = random.uniform(0, math.tau, 26)
WING = Mesh(np.float32([(0, .16, 0), (0, -.16, 0), (1, -.10, 0)]), np.float32([(0, 0, 1)]*3))


def build(s, t):
    s.camera((-46+2.2*t, -66+1.0*t, 5.5+.5*t), (4, 0, 13.6), 40)
    s.light((.80, .42, .16), power=2.6, color=(1, .60, .36), ambient=.30, fog=.0026, horizon=(.66, .40, .27), zenith=(.10, .18, .36),
            clouds=.24, air=.0012, softness=.5, wind=(2.2, .7))
    s.water(size=1200, color="#0c2a38")
    s.add(rock(), "#5a5350", (0, 0, -.6), roughness=.85, grain=.6, name="rock")
    tower(s, warm=.4)
    s.add("sphere", "#fff2cf", LAMP, .42, emission=1.2, shadow=False)
    for k, (off, beat) in enumerate(zip(FLOCK, BEAT)):
        at = np.array([-26+4.2*t, -34, 15])+off+(0, 0, .5*math.sin(t*1.3+beat))
        for side in (0, 180):
            flap = 34*math.sin(9.5*t+beat)
            one = s.add(WING, "#e9e4da", at, 1.1, (0, -flap, side), roughness=.7, name=f"gull{k}-{side}")
