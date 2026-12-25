"""A title in polished metal. The letters fly in one by one, then a light passes over them.

Change TITLE, LINE or the fonts and the shot follows. Any font on this Mac works by its name.
Draw it with ./run.sh shot examples/titles.py render --quality film, or cinema for light that bounces.
"""
from studio.sculpt import rotate

DURATION, ASPECT = 7, "wide"
TITLE, LINE = "ASHEN", "made of light and metal"


def ease(x):
    x = min(max(x, 0), 1)
    return 1-(1-x)**4


def build(s, t):
    s.camera((-.5+.07*t, -7.4+.1*t, 1.05), (0, 0, .95), 34)
    s.light((-.3, -.8, .5), power=.7, ambient=.3, horizon=(.16, .2, .28), zenith=(.02, .03, .06))
    s.add("box", "#0b0d11", (0, 0, -.2), (40, 40, .2), roughness=.22, reflection=.5, shadow=False)
    s.lamp((-5+2.6*max(t-2.2, 0), -1.5, 2.6), "#ffdcae", 26, .12)
    # Polished metal shows what is around it, so a wide panel slides in behind the camera, as in a photo studio.
    s.add("box", "#ffe2b8", (-13+14.5*ease((t-1.6)/4), -13, 2.6), (6.5, .05, 2.6), emission=2.4, shadow=False)

    letters = s.text(TITLE, (0, 0, .55), 1.05, font="Futura Bold", depth=.22, bevel=.03, spacing=.1,
                     color="#d8b06a", metallic=1, roughness=.2, letters=True)
    for k, letter in enumerate(letters):
        go = 1-ease((t-.2-.16*k)/1.5)
        letter.position += (go*2.5, -go*6, go*1.2)
        letter.transform = rotate(0, 0, 80*go) @ letter.transform

    glow = ease((t-2.4)/2)
    if glow:
        s.text(LINE, (0, 0, .16), .15, font="Avenir Next Medium", depth=.06, bevel=.01, spacing=.12,
               color="#dfe6f2", roughness=.4, emission=.6*glow)
