from studio.body import body

DURATION = 3
cast = [body(row,head=True) for row in ("athlete",dict(seed=5,age=70,height=188,weight=95),dict(like="stocky",seed=1),dict(seed=4,age=26,sex=0))]

def build(s,t):
    s.camera((0,-6,1.15),(0,0,.95),21)
    s.light(time=9.3,ambient=.39)
    s.floor("#928979")
    for i,b in enumerate(cast):
        p = b.pose(t/1.04+i*.21,walk=True)
        p.draw(s,("#2d5762","#924a36","#57455a","#435337")[i],((i-1.5)*.95,0,0),skin=("#97603f","#cd9b7e","#79422d","#c28962")[i],name=f"walker{i}",heading=90)
