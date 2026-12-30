"""A glance and a smile, with a longer nose and a wider jaw."""
DURATION = 2

def build(s,t):
    s.camera((.34-.18*t,-1.26,1.575),(0,0,1.545),14)
    s.light(direction=(-.7,-.62,.43),power=3,color=(1,.78,.62),ambient=.46,
            horizon=(.16,.21,.27),zenith=(.095,.13,.18),softness=5)
    s.crowd(places=[[0,0]],who=dict(like=47,height=1.69,age=42,wear="coat",hair=dict(length=8,curl=.28),
        wish=dict(noseLength=1.4,jaw="wide"),pose=dict(head=[1,0,5]),
        feel=[[0,"tired"],[.7,dict(right=8,brows=.28)],[1.7,dict(like="joy",smile=.58)]]))
