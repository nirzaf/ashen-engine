"""The amber fault."""
import numpy as np
from ashen_core import triangles
from studio.swarm import turns

DURATION = 2
ore = dict(colors=["#07192a","#126780","#45bcba","#ff711f"], scale=1.4, veins=.33, cracks=.84, glow=6)
a = np.arange(7)*np.pi*2/7
rim = np.column_stack((np.cos(a),np.sin(a),np.zeros(7)))
points = np.vstack((rim, rim*.81+[0,0,.82], [.26,.12,1]))
shard = triangles(points, [face for i,j in zip(range(7),[1,2,3,4,5,6,0])
                           for face in [(i,j,j+7),(i,j+7,i+7),(i+7,j+7,14)]])
rng = np.random.default_rng(19)
x,y = rng.uniform((-19,0),(19,58),(570,2)).T
h = (.35+np.abs(x)*.61)*rng.uniform(.35,1.8,len(x))
r = rng.uniform(.24,.55,len(x))*np.sqrt(h)
spin = turns((0,1,0),-.15*np.sign(x)) @ turns((0,0,1),h*7)

def build(s,t):
    s.camera((.42,-4+t,1.14),(-.65,8,1.96),51)
    s.light((-.8,.48,.25),4,color=(1,.64,.32),ambient=.52,fog=.065,horizon=(.99,.51,.25),zenith=(.058,.15,.23))
    s.water(roughness=.156)
    s.swarm(shard,np.c_[x,y,-r*.24],spin,np.c_[r,r,h],made=ore)
