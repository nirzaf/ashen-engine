"""From the pool to the lip. Describe falls for the two cuts in the rock."""
DURATION = 2

def build(s,t):
    s.camera((5-t,-40+t,6),(0,0,15),49)
    s.light(time=15.4,haze=.21)
    s.land("falls")
