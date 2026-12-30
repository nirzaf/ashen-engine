DURATION = 2

def build(s,t):
    s.camera((18-3*t,-54,7),(0,0,11),44)
    s.light(time=8.3,haze=.15)
    s.land("arch")
