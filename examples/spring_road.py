"""Rise from the bath house to see the roads through the valley."""
from math import exp

DURATION = 8

def build(s,t):
    s.light(time=16.4,haze=.065)
    land = s.land("alps",center=[0,0])
    h = land.at(0,0)["height"]
    z = 998.1*(exp(6*min(1,t/(DURATION-1/24)))-1)/(exp(6)-1)
    tilt = z*z/(z*z+1100)
    s.camera((7.15-z*.34,2.9+z*.19,h+1.9+z),(11,-1,h+1.58+.03*z),
             58-44*tilt,near=.06+.008*z,far=15000)
    s.city(town="spa",seed=4,people=0)
