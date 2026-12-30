DURATION = 2

def build(s,t):
    u = min(1,max(0,(t-.35)/1.5))
    u = u*u*(3-2*u)
    h = .12*(10000/.12)**u
    s.camera((0,-.27-h*.31,h),(0,h*(3.7-2.3*u**3),h*(1.7-2.1*u**3)-.268),45,near=max(.015,h*.002))
    s.light(time=15.8,haze=.14)
    land = s.land("alps",trail=dict(points=[[0,-1],[0,.04],[2,4]],width=.31))
    s.plant(dict(like="boulder",spread=1.28,body=dict(oval=.74)),(0,0,land.at(0,0)["height"]-.015),height=.086)
