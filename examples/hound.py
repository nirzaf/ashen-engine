"""A copper hound on the bank."""
DURATION = 1.2

def build(s,t):
    s.camera((1.99,-1.12-.86*t,.43),(0,-.86*t,.39),24)
    s.light((.59,.72,.41),3.6,color=(1,.73,.48),ambient=.57,fog=.08,horizon=(.65,.53,.41))
    s.floor("#665647",made="concrete")
    s.person(rig=dict(like="dog",belly="#edd6ac"),do=[dict(like="trot",travel=1.032,by=DURATION)])
