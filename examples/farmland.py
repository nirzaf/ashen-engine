DURATION = 2

def build(s,t):
    s.camera((-260+14*t,-330,120),(0,0,20),38)
    s.light(time=7.6,haze=.35)
    s.city(town={"like":"hill","years":200})
    s.ground("farmland")
