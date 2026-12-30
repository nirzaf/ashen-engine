"""Follow a brook over a ledge. The water takes its height from the ground before the cut."""
import numpy as np

DURATION = 2

def shelf(x,y):
    lip = y+.13*np.sin(x*3)+.09*np.cos(x*6+y)
    return .054*y+1.15*(1+np.tanh(lip*5))

def build(s,t):
    s.camera((1.7,-4.6+.38*t,1.14),(0,0,1.13),48)
    s.light(time=8.5,wind=(1,.3))
    s.land("brook",fn=shelf,center=[0,0])
