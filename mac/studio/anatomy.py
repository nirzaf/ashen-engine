"""A neck that twists between chest and skull."""
import numpy as np
from numpy import sin, cos, pi, exp

from .sculpt import SKIN, xyz, pigment


def neck(s, chest, chest_rot, head, head_rot, yaw, skin):
    """Rings turn gradually from the ribs to the skull. The long muscle runs
    from behind each ear to the collarbone and tightens opposite the turn."""
    v = np.linspace(0,1,40)[:,None]
    a = np.linspace(-pi,pi,97)[None,:]
    base = chest+chest_rot@[0,9,8]
    mid = chest+chest_rot@[0,3,84]
    top = head+head_rot@[0,13,-42]
    path = (1-v)**2*base+2*v*(1-v)*mid+v*v*top
    knots = [0,.18,.36,.6,.82,1]
    w = np.interp(v,knots,[80,66,55,49.5,48.5,51])
    d = np.interp(v,knots,[64,59,54,52,54,58])
    grow = 0*a+0*v
    for side in (-1,1):
        pull = np.clip(-side*yaw/60,0,1)
        line = side*(.24+1.78*v**.92)
        width = .15+.07*v
        mask = sin(pi*np.clip(v*.94+.03,0,1))**.55
        grow = grow+(1.7+3.2*pull)*exp(-((a-line)/width)**2)*mask
        grow = grow-(.7+1.2*pull)*exp(-((a-line+side*.30)/.17)**2)*mask
        grow = grow+9*exp(-((a-side*2.2)/.5)**2)*np.clip(1-v/.42,0,1)**1.5
    x,y = (w+grow)*sin(a),-(d+grow)*cos(a)
    # Half the turn is spread along the neck, half happens under the skull.
    turn = np.radians(yaw)*(.55*v+.45*v**3)
    local = xyz(x*cos(turn)-y*sin(turn),x*sin(turn)+y*cos(turn),np.zeros_like(x))
    points = local@np.asarray(chest_rot).T+path[:,None,:]
    shade = 1-.10*np.clip((v-.55)/.45,0,1)-.018*np.clip(-grow,0,3)
    s.patch(points,pigment(skin)*shade[...,None],SKIN,loop=True,uv=(a*52,v*150))
