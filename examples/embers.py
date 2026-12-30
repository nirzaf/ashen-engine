"""A flame in a plaster niche."""
from math import sin

DURATION = 3

def build(s,t):
    s.camera((.7-.4*t,-2.4,1.1),(0,.1,.67),34)
    s.light(bodies=[],exposure=0)
    s.box("#a75337",(0,.78,0),(5,.2,3),made="plaster")
    s.box("#dcc89b",(-.88,0,0),(.2,2,3),made="plaster")
    s.box("#635445",(0,0,0),(5,2,.42),made="wood")
    s.add("bottle","#426d69",(-.46,.28,.42),1.8)
    s.add("mug","#dcc89b",(.4,.18,.42),1.6)
    s.add("cylinder","#d5ab7e",(0,-.18,.42),(.08,.08,.15))
    power = .52+.06*sin(17*t)+.03*sin(29*t)
    s.add("sphere","#ffba57",(0,-.18,.61),(.017,.017,.075*power),emission=16,traced=False,shadow=False)
    s.lamp((0,-.18,.62),"#ff9a48",power,.05)
