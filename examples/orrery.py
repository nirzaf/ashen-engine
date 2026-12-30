"""A clock of brass and light. The outer dial comes apart on the second pass."""
from math import cos, sin, tau

DURATION = 2
CUTS = [1]


def build(s, t):
    s.light((.65,.54,.22), 2.5, (1,.76,.53), horizon=(.23,.34,.56), zenith=(.006,.015,.07), stars=.8)
    s.water()
    s.add("sphere", "#8fb7da", (0,0,2), .74, metallic=1, roughness=.09, name="moon")
    s.add("ring", "#ff932c", (0,0,2), .88, (90,0,0), tube=.016, emission=5)
    with s.group(build=.78, breaks=1.26):
        s.add("ring", "#f4b866", (0,0,2), 1.46, (90,0,0), metallic=1, roughness=.21)
        s.swarm("sphere", [(1.3*cos(i*tau/48),0,2+1.3*sin(i*tau/48)) for i in range(48)],
                scale=[.075 if i%4==0 else .028 for i in range(48)], color="#ffbd63", emission=2)
    if t < 1:
        s.fly((-6,-6,1), (-1,-5,2.4), "moon", focus="auto")
    else:
        s.fly((3,-3,3), (1,-6,1.2), "moon", focus="moon")
