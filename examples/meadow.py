"""Poppies in a windy field at sundown.

Python plants sixty thousand still blades and a few hundred flowers once. The MOVE
hook bends them on the GPU, so the wind costs no Python and no new geometry. Flowers
stand on their stems because both take the same push at the same height.
"""
import numpy as np
from ashen_core import Mesh
from studio.swarm import turns

DURATION, ASPECT = 6, "wide"
random = np.random.default_rng(7)


def blade(steps=6, wide=.011):
    """A tapered strip one metre tall."""
    z = np.linspace(0, 1, steps+1)
    half = wide*(1-z**2.2)+.0006
    left, right = (np.column_stack((side*half, 0*z, z)) for side in (-1, 1))
    points = np.concatenate([(left[i], right[i], right[i+1], left[i], right[i+1], left[i+1]) for i in range(steps)])
    return Mesh(points.astype("f4"), np.tile(np.float32([0, -1, 0]), (len(points), 1)))


def petals(sides=36, rings=7):
    """A shallow cup with a folded rim, one unit across."""
    a, r = np.meshgrid(np.linspace(0, 2*np.pi, sides+1), np.linspace(.04, 1, rings+1))
    cup = np.stack((r*np.cos(a), r*np.sin(a), 1.05*r**1.6+.16*r**3*np.sin(4*a+.6)+.05*r**4*np.sin(11*a)), -1)
    quads = [(cup[i, j], cup[i, j+1], cup[i+1, j+1], cup[i, j], cup[i+1, j+1], cup[i+1, j])
             for i in range(rings) for j in range(sides)]
    points = np.concatenate(quads)
    across = np.cross(points[1::3]-points[::3], points[2::3]-points[::3])
    normals = np.repeat(across/np.linalg.norm(across, axis=1, keepdims=True), 3, axis=0)
    return Mesh(points.astype("f4"), normals.astype("f4"))


def scatter(n, near, far):
    """More plants close to the lens, inside a wedge that the camera sees."""
    y = near+(far-near)*random.random(n)**1.7
    return np.column_stack((random.uniform(-1, 1, n)*(1.6+.62*(y-near)), y, np.zeros(n)))


BLADE, PETALS = blade(), petals()
GRASS = scatter(60000, -1.15, 26)
TALL = random.uniform(.38, .78, len(GRASS))
LEAN = turns(np.tile([0, 0, 1.], (len(GRASS), 1)), random.uniform(0, 2*np.pi, len(GRASS)))
SHADE = random.uniform(.35, 1.1, (len(GRASS), 1))*[.16, .20, .05]
FLOWERS = np.concatenate(([[.10, -.75, 0], [-.36, .1, 0], [.62, .7, 0]], scatter(420, .6, 24)))
STEM = np.concatenate(([.80, .74, .86], random.uniform(.62, .92, 420)))
CUP = np.concatenate(([.060, .052, .056], random.uniform(.034, .056, 420)))
NOD = turns(random.normal(size=(len(FLOWERS), 3))*[1, 1, 0]+[.01, 0, 0], random.uniform(.1, .7, len(FLOWERS)))


def build(s, t):
    pull = np.clip((t-1.6)/2.2, 0, 1)
    pull = pull*pull*(3-2*pull)
    s.camera((-.22+.07*t, -2.1, .70), (.10+.05*t, 1, .84), 36, near=.03, focus=1.42+4.6*pull)
    s.light((-.16, .97, .17), power=3.2, color=(1, .62, .30), ambient=.36, fog=.028,
            horizon=(.95, .55, .25), zenith=(.16, .23, .42))
    s.add("box", "#1b1d0c", (0, 20, -.05), (90, 60, .05), tag=3, shadow=False)
    s.swarm(BLADE, GRASS, LEAN, np.column_stack((1.1*TALL, TALL, TALL)), SHADE, name="grass", tag=1, shadow=False)
    s.swarm(BLADE, FLOWERS, None, np.column_stack((.5+0*STEM, STEM, STEM)), "#4d5a22", name="stems", tag=1, shadow=False)
    s.swarm(PETALS, FLOWERS+np.column_stack((0*STEM, 0*STEM, STEM)), NOD, CUP, "#e3220f", name="poppies", tag=2, shadow=False)


MOVE = """
if (tag == 1.f || tag == 2.f) {
    // Long gusts cross the field and a short flutter rides on them.
    // The push grows with height, so roots hold still.
    const float2 way = float2(.93f, .37f);
    float gust = .5f+.5f*sin(dot(at.xy,way)*.85f-t*2.3f+.8f*sin(at.y*.35f));
    float push = (.05f+.40f*gust*gust+.025f*sin(t*8.f+at.x*6.f+at.y*4.f))*at.z*at.z;
    at.xy += way*push;
    at.z -= .5f*push*push;
}
"""

SKY = """
// A low sun, its glow, and thin bands of haze.
float down = saturate(dot(ray,view.directionAndPower.xyz)), high = saturate(ray.z*1.7f);
sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(high,.62f));
sky += float3(1.f,.50f,.16f)*(.42f*pow(down,14.f)+.7f*pow(down,240.f)) + float3(1.f,.86f,.62f)*smoothstep(.9991f,.9995f,down);
sky += float3(.30f,.12f,.05f)*pow(coreGrain(float3(ray.x*3.f/(.12f+ray.z),6.f/(.12f+ray.z),t*.05f)),2.f)*(1.f-high)*smoothstep(0.f,.12f,ray.z);
"""

SURFACE = """
// Thin leaves and petals glow when the sun is behind them.
float behind = pow(saturate(dot(-v,light)),4.f);
float3 haze = view.horizonAndFog.xyz*(.55f+.6f*behind);
float clear = exp(-view.horizonAndFog.w*length(view.eyeAndPlane.xyz-p));
if (tag == 1.f) {
    float rise = saturate(in.local.z);
    rgb = in.albedo*(.12f+1.3f*rise*rise) + float3(1.f,.62f,.17f)*behind*in.albedo.g*rise*rise*3.4f;
    rgb = mix(haze, rgb, clear);
} else if (tag == 2.f) {
    float edge = length(in.local.xy), vein = .88f+.12f*sin(atan2(in.local.y,in.local.x)*46.f);
    rgb = mix(float3(.05f,.004f,.012f), float3(.74f,.045f,.018f)*vein, smoothstep(.10f,.40f,edge))
        * (.40f+.60f*abs(dot(n,light))) + float3(1.f,.20f,.035f)*behind*(.25f+.6f*edge)*vein;
    rgb = mix(haze, rgb, clear);
} else if (tag == 3.f) {
    rgb = mix(haze, float3(.05f,.055f,.02f), clear);
}
"""
