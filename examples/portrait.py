"""A walker from a sculpture, with a change of clothes and a new parting."""
DURATION = 1

def build(s,t):
    s.camera((.18,-2.15+t*.22,1.48),(0,0,1.49),32)
    s.light(time=15.8)
    s.floor("#82766b",made="concrete")
    s.crowd(places=[[0,0]],do="walk",who=dict(like="person",wear="tee",color="#396266",
            shift={"chin":[0,-.25,-.4]},hair=dict(length=26,wave=1.2,part=2)))
