"""A small boat comes home. The beam passes over it."""
import math

from island import beams, boat, night, rock, tower

DURATION = 4.5


def build(s, t):
    x, y = -30+.9*t, -52+.5*t
    s.camera((-34.2+.75*t, -58.2+.3*t, 1.15), (x+3.4, y+6, 2.7), 40)
    night(s, t)
    s.add(rock(), "#3c3b3d", (0, 0, -.6), roughness=.8, grain=.5, name="rock")
    tower(s)
    boat(s, t, (x, y), heading=48)
    beams(s, t, 172)
