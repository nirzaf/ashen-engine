"""A drop of sunlight strikes the sea. Try --at .4583,.5,.75 --fps 24 --subframes 32."""
import numpy as np
from ashen_core import lathe
from studio.swarm import turns

DURATION = 1.25
drop = lathe([(.04,-1),(.78,.15),(1,.48),(.8,.8),(.24,1)], 10)
rng = np.random.default_rng(7)
angle = rng.random(460)*2*np.pi
speed = rng.uniform(.4, 2.7, len(angle))
up = rng.uniform(.8, 4.6, len(angle))
size = rng.uniform(.036, .14, len(angle))**2
radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))


def build(s, t):
    d = t-.5
    s.camera((.65-1.3*s.u, -3.9+.6*s.u, .65+.45*s.u), (0,0,.48+max(0,-d)*1.65), 29, focus="tide")
    s.light((-.72,1,.16), power=1.1, color=(.43,.68,1), ambient=.25, stars=.45, air=.24,
            horizon=(.19,.36,.49), zenith=(.015,.03,.08), fog=.09)
    s.add("terrain", "#153147", (0,13,-.28), (19,10,6), seed=14, shadow=False)
    s.water(z=-.015, color="#07192c", roughness=.22)
    s.add("pool", "#07192c", scale=(1.7,1.7,1), name="tide", reflection=.95, roughness=.18,
          splashes=[dict(at=.5, xy=(0,0), strength=2)], shadow=False)
    s.lamp((-.2,-.34,.4+max(0,-d)*3), power=.65+3*np.exp(-8*abs(d)), color="#ff993c", radius=.17)
    if d < 0:
        s.add("sphere", "#ffad47", (0,0,.18-3*d), .18, name="sun", metallic=.78, roughness=.17, emission=.24)
    else:
        p = radial*(.12+speed*d)[:,None]
        p[:,2] = .045+up*d-4.905*d*d
        high = np.flatnonzero(p[:,2]>0)
        turn = turns(np.cross((0,0,1),radial), np.arctan2(speed,up-9.81*d))
        s.swarm(drop, p[high], turn[high], size[high,None]*[1,1,2], "#ffac48",
                name="spray", ids=high, emission=.045+up[high]**3*.015, metallic=.7, roughness=.15, shadow=False)
