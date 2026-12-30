DURATION = 3

def build(s,t):
    s.camera((2,-7+t,1.4),(0,8,3),44)
    s.light(time=18.4,bodies=[dict(sun=(104,14),color=(1,.65,.36),power=.08,
                                   radius=9,ring=2.2,glow=1.1)])
    s.city(size=180,height=30,seed=5,wet=True,traffic=0,people=0)
