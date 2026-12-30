"""A strip of red silk in the updraft."""
DURATION = 1.5


def build(s,t):
    s.camera((1.87,1.02,1.64),(0,.17,.86),36)
    s.light(time=8.3,wind=(4,8),clouds=.46,haze=.04)
    s.sculpt("dragon",do="fly",wear=dict(like="cape",span=16,length=70,flare=17,folds=.55,made="silk",offset=[0,4,3]))
