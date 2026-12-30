"""Mask Street. Two shops written in a line each, beside one by name. ./run.sh shot examples/masks.py board"""

DURATION = 4


def build(s, t):
    s.camera((1-.5*t, -33+1.2*t, 1.7), (6.2, -24+1.2*t, 2.5), 52)
    s.world(hour=20, wet=1)
    s.city(town={"like": "neon", "rooms": [[
        {"name": "MASKS", "ink": "#ff4a3a", "walls": "#4a3540", "goods": [["mask", "wall"], ["mask", "shelf"]]},
        {"name": "ROBOT ARMS", "ink": "#59e0ff", "light": "#dff0ff", "goods": [["arm", "floor", 2], ["tool", "wall"]]},
        "clocks"], "flat"]}, seed=8)
