"""What every shot of The Lightkeeper shares: a rock in the sea, a lighthouse, a boat."""
from functools import lru_cache
import math

import numpy as np
from ashen_core import Mesh, lathe
from scipy.ndimage import gaussian_filter

LAMP = np.array([0, 0, 25.6])                          # where the light burns, metres above the sea
TURN = 60                                              # degrees the beams turn in a second


def grid(height, half):
    """A smooth sheet over a square, from its heights."""
    n = len(height)
    line = np.linspace(-half, half, n)
    x, y = np.meshgrid(line, line)
    points = np.stack((x, y, height), -1)
    dy, dx = np.gradient(height, line[1]-line[0])
    normals = np.stack((-dx, -dy, np.ones_like(dx)), -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    k = np.arange(n*n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    corners = np.stack((a, b, c, a, c, d), 1).ravel()
    return Mesh(points.reshape(-1, 3)[corners].astype("f4"), normals.reshape(-1, 3)[corners].astype("f4"))


@lru_cache
def rock():
    random, n, half = np.random.default_rng(11), 420, 34
    line = np.linspace(-half, half, n)
    x, y = np.meshgrid(line, line)
    noise = sum(gaussian_filter(random.normal(size=(n, n)), s, mode="wrap")*s*a for s, a in ((38, 3.4), (16, 2.6), (7, 1.7), (3, .9), (1.2, .4)))
    ledges = np.round(noise*1.1)/1.1
    r = np.maximum(0, np.hypot(x/1.25, y)+4.5*gaussian_filter(random.normal(size=(n, n)), 22, mode="wrap")*22)
    land = 7.6*np.clip(1-(r/25)**2.2, -.6, 1)+(.45*noise+.55*ledges)*np.clip(1-r/34, 0, 1)*1.7
    flat = np.clip((np.hypot(x, y)-5)/4, 0, 1)         # level ground under the tower
    return grid(6.4*(1-flat)+land*flat, half)


@lru_cache
def body():
    return lathe([(3.0, 0), (2.95, .5), (2.6, .55), (2.05, 9), (1.72, 16.1), (1.72, 16.5), (2.5, 16.7), (2.5, 16.95)], 72)


@lru_cache
def cap():
    return lathe([(1.75, 0), (1.78, .12), (1.2, .75), (.45, 1.15), (.16, 1.25), (.16, 1.7), (.05, 1.8)], 48)


def wall(z):
    """How far the tower's wall is from its middle at a height."""
    return float(np.interp(z-6.3, (.55, 9, 16.1), (2.6, 2.05, 1.72)))


@lru_cache
def band(z, high):
    return lathe([(wall(z+h)+.012, h) for h in np.linspace(0, high, 9)], 72)


def tower(s, warm=1):
    s.add(body(), "#d9d6cc", (0, 0, 6.3), roughness=.75, grain=.3, name="tower")
    for z in (10.4, 15.9):
        s.add(band(z, 2.4), "#8c2018", (0, 0, z), roughness=.6)
    s.add("ring", "#24272c", (0, 0, 24.3), 2.42, tube=.016, metallic=1, roughness=.4)
    s.add("ring", "#24272c", (0, 0, 23.8), 2.42, tube=.010, metallic=1, roughness=.4)
    for k in range(20):
        a = k*math.tau/20
        s.add("cylinder", "#24272c", (2.42*math.cos(a), 2.42*math.sin(a), 23.2), (.05, .05, 1.1), metallic=1, roughness=.4)
    for k in range(8):
        a = (k+.5)*math.tau/8
        s.add("cylinder", "#2a2d33", (1.62*math.cos(a), 1.62*math.sin(a), 23.25), (.09, .09, 3.6), metallic=1, roughness=.35)
    s.add(cap(), "#7c1c15", (0, 0, 26.8), roughness=.45)
    for z in (9.4, 14.6, 19.2):
        s.add("box", "#ffca7a", (0, -wall(z+.45), z), (.5, .12, .9), emission=2.2*warm, roughness=.5)


def beams(s, t, start, power=1900, air=75, spread=5):
    """Two beams back to back, turning with the lens. The one that finds the camera blinds it for a moment."""
    a = math.radians(start+TURN*t)
    way = np.array([math.cos(a), math.sin(a), -.035])
    eye = np.asarray(s.view.eye, float)-LAMP
    flash = math.exp(-((1-abs(way @ eye)/np.linalg.norm(eye)/np.linalg.norm(way))/.004))
    s.add("sphere", "#fff2cf", LAMP, .42+.5*flash, emission=12+120*flash, shadow=False)
    for side in (1, -1):
        s.lamp(LAMP+side*way*2.6, "#ffe2ae", power, .3, aim=LAMP+side*way*60, spread=spread, air=air)


@lru_cache
def hull(rows=40, ribs=28):
    """A clinker boat, 5 metres from bow to stern along X."""
    u, v = np.linspace(0, 1, rows), np.linspace(-1, 1, ribs)
    U, V = np.meshgrid(u, v, indexing="ij")
    wide = .92*np.sin(np.pi*np.clip(U*.86+.14, 0, 1))**.62*(1-.0*U)
    deep = -.62*(1-np.abs(V)**2.4)*np.sin(np.pi*np.clip(U*.9+.08, 0, 1))**.45
    rim = .34*(2*U-1)**2*1.25
    plank = .018*(np.floor(np.abs(V)*5) % 2)
    P = np.stack((5*(U-.5), wide*V*(1+plank), rim+deep), -1)
    faces = []
    for side in (0, 1):                                # the skin and the same skin a little inside it
        Q = P*(1, 1-.05*side, 1)+(0, 0, .035*side)
        a, b, c, d = Q[:-1, :-1], Q[1:, :-1], Q[1:, 1:], Q[:-1, 1:]
        q = np.stack((a, b, c, a, c, d) if side else (a, c, b, a, d, c), 2)
        faces.append(q.reshape(-1, 3))
    points = np.concatenate(faces)
    across = np.cross(points[1::3]-points[::3], points[2::3]-points[::3])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
    return Mesh(points.astype("f4"), np.repeat(across, 3, 0).astype("f4"))


def night(s, t, fog=.0022):
    """A moon low behind the island."""
    s.light((-.62, .52, .34), power=1.5, color=(.58, .73, 1), ambient=.34, fog=fog, horizon=(.045, .075, .13), zenith=(.005, .010, .026),
            stars=1, air=.008, wind=(2.4, .8))
    s.water(size=1200, color="#04131d")


@lru_cache
def lens():
    """A ring of prism, cut like a fresnel lens."""
    return lathe([(.80, -.055), (.90, -.03), (.93, .02), (.80, .055), (.74, .02)], 64)


def prisms(s):
    for k in range(-6, 7):
        r = 1-.012*k*k
        s.add(lens(), "#f3f3ec", LAMP+(0, 0, .15*k), (r, r, 1.1), transmission=.92, roughness=.04, shadow=False, name=f"prism{k}")


def boat(s, t, at, heading=0, name="boat"):
    """The boat on the swell, with a lantern at the bow. Returns where its middle is and how it leans."""
    from studio.sculpt import rotate
    lean = rotate(5*math.sin(1.25*t+.4), 3.2*math.sin(1.6*t), heading)
    where = np.array([at[0], at[1], .30+.13*math.sin(1.6*t+1.1)])
    def put(shape, color, pos, scale=1, **look):
        one = s.add(shape, color, scale=scale, **look)
        one.transform, one.position = lean @ one.transform, lean @ np.array(pos, float)+where
    put(hull(), "#6b3f22", (0, 0, 0), roughness=.55, grain=.4)
    for x in (-1.1, .5):
        put("box", "#8a5a33", (x, 0, .02), (.26, 1.55, .05), roughness=.6)
    put("cylinder", "#2b2622", (1.9, 0, -.2), (.06, .06, 1.75), roughness=.6)
    put("sphere", "#ffd08a", (1.9, 0, 1.62), .10, emission=14, shadow=False)
    glow = lean @ np.array([1.9, 0, 1.62])+where
    s.lamp(glow, "#ffb765", 8, .10, air=14)
    return where, lean
