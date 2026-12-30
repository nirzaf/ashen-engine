"""Three stones land on their frames. One list times the motion, the shake and the sound."""
import numpy as np

from studio.events import Timeline

DURATION = 5
LANDS = Timeline(60, {
    "left":  {"frame": 72,  "pan": -.5},
    "right": {"frame": 126, "pan": .5},
    "top":   {"frame": 192, "gain": 1.6},
})
SOUNDTRACK = {"cues": LANDS.cues()}
SEATS = {"left": (-1.3, 0, 0), "right": (1.3, 0, 0), "top": (0, 0, 3)}
SIZES = {"left": (.9, .9, 3), "right": (.9, .9, 3), "top": (4.2, 1.1, .8)}


def build(s, t):
    s.light(time=17.2, clouds=.3)
    s.floor("#8d8577")
    shake = sum(np.exp(-9*(t-LANDS.time(n)))*np.sin(70*(t-LANDS.time(n))) for n in SEATS if t >= LANDS.time(n))
    s.camera((3.4-t*.5, -8, 1.5+.03*shake), (0, 0, 1.9), 38)
    for name, seat in SEATS.items():
        left = max(LANDS.time(name)-t, 0)                     # seconds until it lands
        s.box("#b9ad98", pos=np.add(seat, (0, 0, 4.9*left*left+1.5*left)), scale=SIZES[name], made="limestone", name=name)
