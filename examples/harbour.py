"""Rise a kilometre from a timber doorway to see where the roads meet the water."""
from math import exp

DURATION = 6
def build(s,t):
    z = 993*(exp(7*s.u)-1)/(exp(7)-1)
    pull = z*z/(z*z+3600)
    x = 26.8-26*pull
    s.camera((x,36.5-.34*z*pull,7+z),(x,40+8*pull,7+z*.08),
             53-33*pull,near=.08+z*.01,far=2100)
    s.light(time=16.5,fog=.00005,haze=.14)
    s.city(town="harbour",seed=8,people=0)
