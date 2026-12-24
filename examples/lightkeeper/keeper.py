"""Up on the gallery the keeper looks out, with the lens turning at their back."""
from island import LAMP, beams, night, prisms, rock, tower

DURATION = 4.5


def build(s, t):
    s.camera((-2.75+.13*t, -4.45+.03*t, 24.72), (-.50, -1.35, 24.93), 40, focus=2.95)
    night(s, t)
    s.add(rock(), "#3c3b3d", (0, 0, -.6), roughness=.8, grain=.5, name="rock")
    tower(s)
    prisms(s)
    s.lamp(LAMP, "#ffd69a", 6, .35, air=0)
    s.lamp((-3.9, -4.6, 26.0), "#a9c4ff", 9, .7, air=0)
    s.person((-1.32, -1.62, 23.25), color="#a8461a", heading=-62+5*t, name="keeper", coat=.8, look=14-11*t, nod=-4, blink=float(2.6 < t < 2.72))
    beams(s, t, 150, air=95)
