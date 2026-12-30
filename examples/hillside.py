"""Climb from the top lane to a kilometre over the spring."""
from math import exp

DURATION = 6

def build(s,t):
    z = 989*(exp(7*s.u)-1)/(exp(7)-1)
    pull = z*z/(z*z+2304)
    s.camera((35-33*pull,6-.37*z*pull,11.1+z),(21-20*pull,8,11.7+.05*z),
             48-27*pull,near=.09+.008*z,far=2500)
    s.world(dict(hour=16.7,haze=.18))
    s.city(town=dict(like="hill",bank="meadow"),seed=3)
