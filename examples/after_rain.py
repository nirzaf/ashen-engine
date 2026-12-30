DURATION = 2

def build(s, t):
    s.camera((3, -46+1.2*t, 1.7), (-2, 0, 5), 42)
    s.light(time=18.2, clouds=.3)
    s.city(seed=8, wet=True)
