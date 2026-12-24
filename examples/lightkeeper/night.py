"""The sea at night. The beams come round, and one of them finds the lens."""
from island import beams, night, rock, tower

DURATION = 5


def build(s, t):
    s.camera((-26+1.8*t, -74+3.4*t, 2.2), (2, 0, 14.6), 38)
    night(s, t)
    s.add(rock(), "#3c3b3d", (0, 0, -.6), roughness=.8, grain=.5, name="rock")
    tower(s)
    beams(s, t, -268)
