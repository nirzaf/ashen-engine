DURATION = 2

def build(s,t):
    s.camera((1.5,-1.65+t*.15,1.02),(-.09,.09,.03),46)
    s.light(time=7.1,wind=(-1.3,.4))
    s.water()
    s.box(pos=(0,0,-.98),scale=(23,32,1),rot=(0,7,0),name="bank")
    s.ground("shore",on="bank")
