"""Late trade under the upper walks."""
DURATION = 6

def build(s,t):
    s.camera((1.5,-39+2.6*t,1.68),(5.8,-28+2.6*t,3.65),49)
    s.world(hour=19.2,wet=1,haze=.23)
    s.city(town="neon",seed=8)
