"""Two centuries along the same street."""
DURATION = 6

def build(s,t):
    s.camera((-4.2,-45+t,1.55),(1,0,5),39)
    s.world({"like":"abandoned","years":lambda t:-200*t/6})
    s.city(seed=5,height=22,traffic=.5)
