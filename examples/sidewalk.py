"""Walking home in the last patch of sun."""
DURATION = 4

def build(s,t):
    s.camera((5.7,-46+1.3*t,1.4),(10.5,-37+1.1*t,1.8),43)
    s.light(time=16.5,wind=(1.8,.3))
    s.city(seed=8)
    s.plant("oak",(8.9,-39,.16),height=5)
