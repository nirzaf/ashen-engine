"""Leave the lake and climb through the cloud."""
DURATION = 6

def build(s,t):
    z = 5+1180*s.u**2
    s.camera((0,-930+150*t,z),(0,1350,220+.38*z),49,far=20000)
    s.light(time=17.88, haze=.14, clouds=dict(base=240,height=340,cover=.55), wind=(12,3))
    s.water(0,24000)
    s.add("terrain","#707687",(0,1200,-38),(2050,4350,1180),made="rock",seed=6)
