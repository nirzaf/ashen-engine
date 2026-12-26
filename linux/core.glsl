//// prelude
// OpenGL 4.1 port of the Ashen Core Metal shaders in mac/metal/Core.metal,
// themselves a port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
//
// Sections start with "//// name". The prelude goes into every stage and the
// fragment section into every fragment stage. The host keeps the Metal layout:
// three column-major matrices, eleven vec4 values, the six sun maps and the
// lamps, and adds where the lamps drew their shadows. It puts ASHEN_LINEAR,
// ASHEN_FILM, ASHEN_SCREEN, ASHEN_PAINT and ASHEN_MANY defines after the version
// line: linear light for film effects, the film finish, the screen-space lighting
// passes (ambient occlusion, reflections and one diffuse bounce), a surface with
// a picture on it and a depth with several samples a pixel. ASHEN_TINT is the pass
// that draws glass from the sun, to find what the light keeps on its way through.
// ASHEN_RAY traces secondary rays through the triangles, ASHEN_HDR keeps linear light,
// ASHEN_ACES picks that curve, ASHEN_FILTER the wider blur and ASHEN_LEVELS the output steps.
#version 410 core
#ifndef ASHEN_LINEAR
#define ASHEN_LINEAR 0
#endif
#ifndef ASHEN_FILM
#define ASHEN_FILM 0
#endif
#ifndef ASHEN_SCREEN
#define ASHEN_SCREEN 0
#endif
#ifndef ASHEN_PAINT
#define ASHEN_PAINT 0
#endif
#ifndef ASHEN_MANY
#define ASHEN_MANY 0
#endif
#ifndef ASHEN_TINT
#define ASHEN_TINT 0
#endif
#ifndef ASHEN_RAY
#define ASHEN_RAY 0
#endif
#ifndef ASHEN_HDR
#define ASHEN_HDR 0
#endif
#ifndef ASHEN_ACES
#define ASHEN_ACES 0
#endif
#ifndef ASHEN_FILTER
#define ASHEN_FILTER 0
#endif
#ifndef ASHEN_LEVELS
#define ASHEN_LEVELS 255
#endif

// A lamp is a glowing capsule. A point has both ends in one place.
struct CoreLamp {
    vec4 from;   // one end in metres, w = radius
    vec4 to;     // the other end, w = shadow filter scale for lamps taking turns
    vec4 energy; // linear RGB times power, w = how much it shows in the air
    vec4 aim;    // the way it shines, w = cosine of half its spread, or -1 to shine all around
};

layout(std140) uniform CoreView {
    mat4 camera;
    mat4 inverseCamera;
    mat4 sunMatrix;
    vec4 eyeAndPlane;
    vec4 directionAndPower;
    vec4 sunlightAndAmbient;
    vec4 horizonAndFog;
    vec4 zenithAndTime;
    vec4 viewportAndFlags; // width, height, shadows (2 with glass in the sun), mirror (-1 render, 0 off, 1 sample)
    vec4 weather;          // clouds, stars, diffuse rays per pixel, exposure multiplier
    vec4 shutter;          // NDC jitter XY, zero-based sample index, sample count
    vec4 finish;           // highlight diffusion, detail, nominal frame time, lighting mode
    vec4 lamp;             // area light centre and radius in metres, zero radius = sun
    vec4 room;             // number of lamps, dust in the air, which look of the exposure at these lamps this is, air sample rank
    vec4 level[6];         // each sun map's scale XY and offset XY, from the whole scene down to what stands close
    CoreLamp lamps[64];
    vec4 shade[65];        // where a lamp drew its shadows from, w = its first map or -1. The last is the area light
    // For mixed radii, the nearest distance is the lower bound across lights.
    vec4 shades;           // lamp maps in a row, how much of a lamp's width is left to soften, nearest and farthest metre
    vec4 cameraOrigin;
    mat4 localCamera;
    mat4 inverseLocalCamera;
    vec4 localEyeAndPlane;
    vec4 localArea;
    vec4 localLampEnds[128]; // two camera-relative endpoints per lamp
    vec4 localShade[65];
    vec4 localSunOffset;
} view;

//// fragment
#if ASHEN_PAINT
// Each draw restarts gl_PrimitiveID. Seed from the triangle's position
// in the shared vertex buffer so separate translucent layers can overlap.
flat in uint vTriangle;
uint coverageBits(uvec2 pixel, uint group) {
    uint x = pixel.x * 0x9e3779b9u + pixel.y * 0x85ebca6bu
           + vTriangle * 0xc2b2ae35u + group * 0x27d4eb2fu;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}
#endif
// Helpers that Python shots written for Metal may call from their hooks.
#define saturate(x) clamp((x), 0.0, 1.0)
#define rsqrt inversesqrt
#define atan2 atan
#define dfdx dFdx
#define dfdy dFdy
#define fmod(a, b) ((a) - (b) * trunc((a) / (b)))
#define M_PI_F 3.14159265358979
#define discard_fragment() discard

float studioHash(vec3 p) {
    p = fract(p * vec3(.1031, .11369, .13787));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float coreGrain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float result = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec3 offset = vec3(ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1));
        vec3 k = mix(1.0 - f, f, offset);
        vec3 h = fract((cell + offset) * vec3(.1031, .11369, .13787));
        h += dot(h, h.yzx + 19.19);
        result += k.x * k.y * k.z * fract((h.x + h.y) * h.z);
    }
    return result;
}

// Gaussian approximation to the pixel integral of sin(phase). Fade out
// waves above the sampling limit at the horizon and at grazing angles.
float filteredWave(float phase, vec2 gradient, float samples) {
    return sin(phase) * exp(-dot(gradient, gradient) / (24.0 * max(1.0, samples)));
}

// Three unsigned bytes packed as one exactly representable float: how much light
// passes, brushing and wall thickness. Negative where the object casts no shadow.
vec3 coreOptics(float encoded) {
    uint bits = uint(encoded < 0.0 ? -1.0 - encoded : encoded);
    return vec3(float(bits & 255u) / 255.0, float((bits >> 8) & 255u) / 255.0, float(bits >> 16) * .001);
}

struct CoreEmitter {
    vec3 direction;
    vec3 energy;
    float spread;
};

CoreEmitter coreEmitter(vec3 point) {
    vec3 energy = view.directionAndPower.w * view.sunlightAndAmbient.xyz;
    if (view.lamp.w <= 0.0) return CoreEmitter(view.directionAndPower.xyz, energy, 0.0);
    vec3 d = view.localArea.xyz - point;
    float d2 = dot(d, d), radius = view.lamp.w;
    vec3 axis = d2 > 1e-10 ? d * inversesqrt(d2) : view.directionAndPower.xyz;
    return CoreEmitter(axis, energy / max(.01, d2 + radius * radius), radius * inversesqrt(d2 + radius * radius));
}

// A fixed pattern per pixel, moved on by each sample of the exposure.
float coreShuffle(vec2 pixel, float index) {
    return fract(52.982 * fract(dot(floor(pixel), vec2(.06711056, .00583715))) + index * .61803399);
}

// Two numbers that fill a square evenly as the index counts up.
vec2 coreScatter(vec2 pixel, float index) {
    return fract(vec2(coreShuffle(pixel, 0.0), coreShuffle(pixel.yx + 19.0, 0.0)) + index * vec2(.7548777, .5698403));
}

vec3 brushAxis(vec3 n) {
    return normalize(cross(abs(n.z) < .98 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0), n));
}

// Sample a short angular interval along a tube or a viewing ray. The
// endpoints are signed distances from the closest point on the line.
// Below a milliradian subtracting rounded angles can erase the interval.
bool narrowSegment(float start, float end, float span, float off, float u,
                   out float travel, out float far2) {
    float inner = off * off + start * end;
    if (span * off >= .001 * inner) return false;
    // Use tan(x) ~ x in the inverse-square sample and its weight.
    float first2 = off * off + start * start;
    travel = span * (u * first2 / mix(inner, first2, u));
    far2 = inner;
    return true;
}

// One point on a lamp, facing the receiver. U runs along it and V around it. A tube
// is tried most where it is nearest, and `far2` is the squared distance to count with.
vec3 lampPoint(CoreLamp lamp, vec3 p, float u, float v, out float far2) {
    vec3 along = lamp.to.xyz - lamp.from.xyz;
    float size = length(along);
    vec3 at = lamp.from.xyz;
    far2 = 0.0;
    if (size > 1e-5) {
        along /= size;
        float foot = dot(p - at, along), off = max(length(p - at - along * foot), max(1e-3, lamp.from.w));
        float travel;
        if (narrowSegment(-foot, size - foot, size, off, u, travel, far2)) {
            at += along * travel;
        } else {
            float a = atan(-foot / off), b = atan((size - foot) / off);
            at += along * clamp(foot + off * tan(mix(a, b, u)), 0.0, size);
            far2 = size * off / (b - a);
        }
    }
    vec3 axis = normalize(p - at), side = brushAxis(axis);
    float angle = 6.2831853 * v, radius = lamp.from.w * sqrt(fract(v * 7.0 + u));
    at += radius * (cos(angle) * side + sin(angle) * cross(axis, side));
    if (far2 == 0.0) far2 = dot(at - p, at - p);
    return at;
}

// What a lamp gives a place from one of its points. A lamp with an aim fades out at the edge of its cone.
vec3 lampLight(CoreLamp lamp, vec3 way, float far2) {
    float inside = 1.0;
    if (lamp.aim.w > -1.0) {
        float c = -dot(way, lamp.aim.xyz), e = 1.0 - lamp.aim.w;
        inside = smoothstep(lamp.aim.w, lamp.aim.w + .45 * e, c) * (.55 + .45 * smoothstep(lamp.aim.w, 1.0, c));
    }
    return lamp.energy.rgb * (inside / max(.01, far2));
}

// The place on a lamp that a shiny surface shows best, from `p` along the mirrored
// ray. `gain` keeps a wide lamp from shining brighter than it is.
vec3 lampGlint(CoreLamp lamp, vec3 p, vec3 r, float wide, out float gain) {
    vec3 a = lamp.from.xyz - p, u = lamp.to.xyz - lamp.from.xyz;
    float uu = dot(u, u), ur = dot(u, r), k = 0.0;
    if (uu > 1e-6) k = saturate((dot(a, r) * ur - dot(a, u)) / max(1e-6 * uu, uu - ur * ur));
    vec3 at = a + u * k, off = r * max(0.0, dot(at, r)) - at;
    float far = max(1e-3, length(at)), soft = sqrt(wide), s = soft / (soft + .5 * lamp.from.w / far);
    gain = s * s * soft / (soft + .25 * sqrt(uu) / far);
    return at + off * saturate(lamp.from.w / max(1e-6, length(off)));
}

// Nominal RGB is the transmission after travelling 10 cm in the medium.
vec3 glassFilter(vec3 tint, float metres) {
    return pow(clamp(tint, vec3(.001), vec3(1.0)), vec3(10.0 * metres));
}

// Unpolarized Fresnel reflectance from solid glass (1.5) into air.
// The transmitted cosine falls to zero at the critical angle.
float coreExitFresnel(float incident) {
    float transmitted2 = 1.0 - 2.25 * (1.0 - incident * incident);
    if (transmitted2 <= 0.0) return 1.0;
    float transmitted = sqrt(transmitted2);
    float s = (1.5 * incident - transmitted) / (1.5 * incident + transmitted);
    float p = (incident - 1.5 * transmitted) / (incident + 1.5 * transmitted);
    return .5 * (s * s + p * p);
}

// What a colour read from an sRGB picture looks like on screen, from 0 to 1. The finish ends in a 2.2 power, not
// the sRGB curve, so an unlit picture has to be given in its terms to come out as it was: dark tones would come out
// up to 7 of 255 levels lighter otherwise, 20 as 27.
vec3 shownAs(vec3 c) {
    c = max(c, vec3(0.0));
    return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - .055, greaterThan(c, vec3(.0031308)));
}

// The `base` to give an unlit surface so that `y`, linear and up to 1, is the colour
// on screen. It undoes the finishing curve, so the surface can match a picture exactly.
vec3 onScreen(vec3 y) {
    y = clamp(y, 0.0, .97);
#if ASHEN_HDR
    return y / view.weather.w;
#elif ASHEN_FILM && !ASHEN_ACES
    float top = max(y.r, max(y.g, y.b));
    if (top <= .34) return y / view.weather.w;
    float k = (top - .34) / .66, peak = .34 + .66 * k / (1.0 - k), w = .35 * (1.0 - smoothstep(1.5, 6.0, peak)), h = w * top / peak;
    vec3 low = y / (1.0 - w + h);                                              // below the shoulder
    vec3 a = vec3(h), b = .34 * h + .66 * h + (1.0 - w) - y, q = .66 * (.34 * (1.0 - w) + .34 * h - y); // above it, x past .34
    vec3 x = 2.0 * -q / max(b + sqrt(max(b * b - 4.0 * a * q, vec3(0.0))), vec3(1e-6));
    return mix(low, .34 + x, greaterThan(low, vec3(.34))) / view.weather.w;
#elif ASHEN_LINEAR
    vec3 a = 2.51 - 2.43 * y, b = .03 - .59 * y;
    return (sqrt(max(b * b + .56 * a * y, vec3(0.0))) - b) / (2.0 * a) / view.weather.w;
#else
    return -log(1.0 - y);
#endif
}

// Generated characters store local millimetres or iris coordinates in finish.xy.
// Translated from figureSurface in mac/metal/Core.metal. The surface keeps its
// finished base colour in albedo for the light that arrives from all around.
vec3 coreAround(vec3 dir, float rough);
vec3 figureSurface(inout vec3 albedo, vec3 finish, vec3 n, vec3 v, vec3 light,
                   float lit, vec3 sun, float spread) {
    int part = int(round(-finish.z));
    vec2 uv = finish.xy;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    float nl = dot(n, light);
    vec3 h = (v + light) * inversesqrt(max(1e-8, dot(v + light, v + light)));
    float nh = saturate(dot(n, h));
    vec3 base = albedo;
    vec3 diffuse = vec3(saturate(nl));
    vec3 spec = vec3(.02 * pow(nh, 22.0));
    vec3 extra = vec3(0.0);
    float footprint = max(length(dFdx(uv)), length(dFdy(uv)));
    if (part == 1 || part == 2) {
        // Wavelength-dependent wrap and a broader secondary specular lobe.
        vec3 wrap = vec3(.38, .22, .16);
        diffuse = saturate((nl + wrap) / (1.0 + wrap));
        float grain = coreGrain(vec3(uv * 3.8, 5.0)) - .5;
        float pore = grain * (1.0 - smoothstep(.12, .6, footprint));
        float mottling = (coreGrain(vec3(uv * .34, 11.0)) - .5) * (1.0 - smoothstep(1.0, 4.0, footprint));
        float freckles = smoothstep(.82, .94, coreGrain(vec3(uv * .49, 87.0))) * (1.0 - smoothstep(.4, 1.2, footprint));
        base *= 1.0 - freckles * vec3(.11, .18, .2);
        base *= 1.0 + pore * .115 + mottling * vec3(.055, .096, .1);
        float oil = coreGrain(vec3(uv * .074, 21.0));
        float sheen = 1.0 / (1.0 + 9.0 * spread * spread);
        spec = vec3(.026 * pow(nh, 28.0) + (part == 2 ? .094 : .048) * sheen * pow(nh, 145.0 * sheen)) *
               (1.0 + pore) * (.68 + .64 * oil);
        extra = base * (.14 * rim + vec3(.18, .043, .02) * pow(saturate(-nl), 3.0) * rim) * sun;
#if ASHEN_SCREEN
        // Long wavelengths cross the shadow boundary farther than blue.
        extra += base * sun * vec3(.08,.025,.013) * (1.0-lit) * smoothstep(-.5,.45,nl);
#endif
    } else if (part == 3) {
        float strand = .5 + .5 * sin(uv.x * 5.0 + 4.0 * coreGrain(vec3(uv * .5, 1.0))) * (1.0 - smoothstep(.32, 1.4, footprint));
        base *= .75 + .5 * strand;
        spec = (.01 + .06 * strand) * vec3(pow(nh, 38.0));
#if ASHEN_SCREEN
        // A second, coloured lobe from within the fibre, shifted toward the roots.
        float reflected = saturate(nh - .06*dot(h,brushAxis(n)));
        spec += .085 * sqrt(max(base,vec3(0))) * pow(reflected,18.0) * (.6+.4*strand);
#endif
        extra = (.024 + base * .31) * rim * (.3 + .7 * strand);
    } else if (part == 4) {
        float r = length(uv), angle = atan(uv.y, uv.x);
        float w = clamp(footprint, .012, .28);
        float fibre = coreGrain(vec3(uv / max(.04, r) * 46.0, r * 3.0));
        float resolved = 1.0 - smoothstep(.035, .18, w);
        vec3 iris = base * (.92 + resolved * (.82 * (fibre - .5) + .16 * sin(61.0 * angle + 5.0 * r)));
        iris = mix(iris, iris * vec3(1.22, .88, .52), 1.0 - smoothstep(.36, .74, r));
        iris *= 1.0 - .68 * smoothstep(.74, .98, r);
        iris = mix(vec3(.003, .002, .005), iris, smoothstep(.38 - w, .38 + w, r));
        float occlusion = saturate(1.0 + (finish.z + 4.0) / .45);
        vec3 sclera = mix(vec3(.54, .50, .47), vec3(.39, .21, .17), smoothstep(1.23, 2.4, r));
        base = mix(iris, sclera, smoothstep(.93 - w, 1.0 + w, r));
        base *= occlusion * (1.0 - .33 * smoothstep(.06, .86, uv.y));
        // Project the emitter onto a convex cornea in iris space. Widen its
        // reflection with the emitter and attenuate when the eye turns away.
        vec3 horizontal = brushAxis(v);
        vec3 vertical = cross(v, horizontal);
        vec2 catchlight = vec2(dot(h, horizontal), dot(h, vertical)) * .98;
        float glint = length(uv - catchlight);
        float radius = .075 + .41 * spread;
#if ASHEN_SCREEN
        extra += .018 * occlusion * rim * coreAround(reflect(-v,n),.06);
#endif
        float energy = radius * radius / (radius * radius + .48 * w * w);
        float visible = lit * occlusion * smoothstep(-.12, .3, nl) * smoothstep(-.65, -.08, dot(v, light));
        extra += visible * energy * min(sun * .6, vec3(2.0)) *
                (1.0 - smoothstep(max(0.0, radius - .025 - w), radius + .025 + w, glint));
        float gloss = 1.0 / (1.0 + 45.0 * spread * spread);
        spec = occlusion * vec3(.017 * pow(nh, 32.0) + .19 * gloss * pow(nh, 720.0 * gloss));
    } else if (part == 5) {
        float weave = sin(uv.x * 4.0) * sin(uv.y * 4.0);
        base *= 1.0 + .06 * weave * (1.0 - smoothstep(.24, .8, footprint));
        extra = rim * (base * .36 + .017);
#if ASHEN_SCREEN
        extra += .075 * sqrt(max(base,vec3(0))) * rim * saturate(nl+.3) * lit * sun;
#endif
        spec *= .26;
    } else if (part == 7) {
        spec = vec3(0.0);
    }
    albedo = base;
    return lit * sun * (base * diffuse + spec * saturate(3.0 * nl)) + extra;
}

// Keep depth differences and projection offsets close to the camera.
vec3 coreLocalEye() {
    return view.localEyeAndPlane.xyz;
}

vec3 coreLocalAt(vec2 uv, float depth) {
    vec4 p = view.inverseLocalCamera * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}

vec3 coreWorldAt(vec2 uv, float depth) {
    return coreLocalAt(uv, depth) + view.cameraOrigin.xyz;
}

float coreLobe(float nh, float nv, float nl, float a) {
    float a2 = a * a;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float k = a * .5;
    return a2 / max(d * d, 1e-12) * .25 / max((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k), 1e-12);
}

vec3 coreBumped(vec3 n, vec3 p, float height) {
    vec3 px = dFdx(p), py = dFdy(p);
    vec3 r1 = cross(py, n), r2 = cross(n, px);
    float det = dot(px, r1);
    vec3 g = sign(det) * (dFdx(height) * r1 + dFdy(height) * r2);
    vec3 res = abs(det) * n - g;
    float len = length(res);
    return len > 1e-12 ? res / len : n;
}

float coreBellCurve(float b, float x) {
    return exp(-.5 * x * x / (b * b)) / (2.5066 * b);
}

float coreGlance(float c) {
    return .0465 + .9535 * pow(1.0 - c, 5.0);
}

// Living materials ported from mac/metal/Core.metal (finish.z < -8.5):
//  9 (-9.5..-8.5): living skin & lips (-9.3)
// 10 (-10.5..-9.5): living eye (cornea parallax, iris fibres, sclera veins)
// 11 (-11.5..-10.5): living hair strands (Marschner R + TT + TRT lobes)
// 12 (<=-11.5): living woven cloth (cross-thread bump + grazing sheen)
vec3 livingSurface(inout vec3 albedo, vec3 finish, vec3 n, vec3 rawNormal, vec3 v, vec3 p,
                   vec3 light, float lit, vec3 sun, float spread) {
    vec2 uv = finish.xy;
    vec3 base = albedo;
    float nl = saturate(dot(n, light));
    float nv = max(dot(n, v), .02);
    if (finish.z > -9.5) {
        // Living skin & lips.
        float foot = max(length(dFdx(uv)), length(dFdy(uv))) / min(2.0, sqrt(max(1.0, view.shutter.w)));
        float wet = saturate((-finish.z - 9.0) * 2.5);
        float fine = 1.0 - smoothstep(.10, .55, foot);
        float cell = coreGrain(vec3(uv * 2.9, 3.0));
        float small = coreGrain(vec3(uv * 6.5, 9.0));
        float pore = smoothstep(.62, .9, cell);
        float line = abs(coreGrain(vec3(uv.x * 1.7 + .6 * uv.y, uv.y * 2.6, 17.0)) - .5) * 2.0;
        float height = fine * (1.0 - .55 * wet) * (-.030 * pore + .012 * (small - .5) + .014 * line) * .001
                     + (1.0 - smoothstep(.5, 1.6, foot)) * (1.0 - wet) * .030 * (coreGrain(vec3(uv * .75, 23.0)) - .5) * .001
                     + wet * (1.0 - smoothstep(.2, .8, foot)) * .00004 * coreGrain(vec3(uv.x * 2.6, uv.y * .5, 31.0));
        vec3 nd = coreBumped(n, p, height * .6);
        vec3 ns = coreBumped(n, p, height * 1.5);
        float slow = coreGrain(vec3(uv * .16, 41.0)) - .5;
        float blotch = coreGrain(vec3(uv * .55, 47.0)) - .5;
        float spot = smoothstep(.86, .96, coreGrain(vec3(uv * .62, 83.0))) * (1.0 - wet);
        base *= 1.0 + vec3(.05, .13, .14) * slow + vec3(.03, .085, .09) * blotch * (1.0 - smoothstep(1.0, 4.0, foot));
        base *= 1.0 - spot * vec3(.08, .15, .18) * (1.0 - smoothstep(.5, 1.6, foot));
        base *= 1.0 - fine * pore * .10;
        float far = 1.0 - fine;
        vec3 soft = vec3(.36, .20, .14);
        vec3 scattered = lit * sun * saturate((dot(nd, light) + soft) / (1.0 + soft)) / (1.0 + soft);
        float nlS = saturate(dot(ns, light));
        vec3 h = normalize(v + light);
        float nh = saturate(dot(ns, h));
        float f = .028 + .972 * pow(1.0 - saturate(dot(v, h)), 5.0);
        float oil = .52 + .5 * coreGrain(vec3(uv * .05, 61.0));
        float spec = mix(
            oil * (.62 * coreLobe(nh, nv, max(nlS, .02), .27 + .10 * far) + .38 * coreLobe(nh, nv, max(nlS, .02), .10 + .12 * far)),
            coreLobe(nh, nv, max(nlS, .02), .045 + .06 * far) * .62 + .5 * coreLobe(nh, nv, max(nlS, .02), .2),
            wet
        );
        float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
        vec3 shine = lit * sun * nlS * f * spec;
        vec3 back = base * vec3(.22, .055, .025) * pow(saturate(-dot(n, light)), 2.5) * rim * sun;
        albedo = base;
        return base * scattered + shine + back;
    } else if (finish.z > -10.5) {
        // Living eye: cornea refraction parallax, layered iris, scleral veins & catchlight.
        vec2 ux = dFdx(uv), uy = dFdy(uv);
        float foot = max(length(ux), length(uy)) / sqrt(max(1.0, view.shutter.w));
        float outR = length(uv);
        vec3 px = dFdx(p), py = dFdy(p);
        vec3 r1 = cross(py, n), r2 = cross(n, px);
        float det = dot(px, r1);
        det = abs(det) < 1e-18 ? 1e-18 : det;
        vec3 gx = (r1 * ux.x + r2 * uy.x) / det;
        vec3 gz = (r1 * ux.y + r2 * uy.y) / det;
        float P = dot(gx, gz), D = dot(gz, gz) - dot(gx, gx);
        float a2 = .5 * (D + sqrt(D * D + 4.0 * P * P));
        float a = sqrt(max(a2, 0.0)) * (uv.x < 0.0 ? -1.0 : 1.0);
        float b = sqrt(max(a2 - D, 0.0)) * (uv.y < 0.0 ? -1.0 : 1.0);
        float gl2 = dot(gx, gx) + a2;
        bool hasUvFrame = (dot(ux, ux) + dot(uy, uy)) > 1e-10 && gl2 > 1e-12 && abs(det) > 1e-12;
        vec3 X = hasUvFrame ? normalize(gx + n * a) : brushAxis(n);
        vec3 zRaw = gz + n * b - X * dot(gz + n * b, X);
        vec3 Z = (hasUvFrame && dot(zRaw, zRaw) > 1e-12) ? normalize(zRaw) : cross(n, X);
        vec3 F = dot(cross(X, Z), cross(X, Z)) > 1e-12 ? normalize(cross(X, Z)) : n;
        vec2 at = uv;
        vec3 down = refract(-v, n, 1.0 / 1.336);
        if (hasUvFrame && outR < 1.02 && foot < .25) {
            float t = .46 * max(0.0, 1.0 - outR * outR) / max(.25, -dot(down, F));
            at = uv + t * vec2(dot(down, X), dot(down, Z));
        }
        float r = length(at), w = clamp(foot, .012, .3), sharp = 1.0 - smoothstep(.03, .2, foot);
        vec2 dir = at / max(r, 1e-4);
        float pupil = .34, ring = .50 + .05 * (coreGrain(vec3(dir * 3.0, 2.0)) - .5);
        float strands = .5 * coreGrain(vec3(dir * 13.0, r * 1.7))
                      + .3 * coreGrain(vec3(dir * 29.0, r * 2.3 + 5.0))
                      + .2 * coreGrain(vec3(dir * 61.0, r * 3.1 + 9.0));
        vec3 iris = base * (1.0 + sharp * 2.1 * (strands - .5));
        iris *= mix(1.18, .92, smoothstep(ring - .05, ring + .06, r));
        iris = mix(iris, iris * vec3(1.5, 1.02, .55) + vec3(.010, .005, 0.0), .6 * (1.0 - smoothstep(ring - .10, ring + .10, r)));
        iris *= 1.0 + sharp * .35 * smoothstep(.62, .8, coreGrain(vec3(at * 7.0, 19.0))) * (1.0 - smoothstep(.75, .9, r));
        iris *= 1.0 - .86 * smoothstep(.76, 1.0, r);
        iris = mix(vec3(.0015), iris, smoothstep(pupil - .5 * w - .015, pupil + .5 * w + .02, r));
        float veins = smoothstep(.80, 1.0, 1.0 - abs(coreGrain(vec3(uv * vec2(1.1, 3.2) + 2.0 * coreGrain(vec3(uv * 1.3, 3.0)), 7.0)) - .5) * 5.0)
                    * smoothstep(1.25, 2.0, outR) * sharp;
        vec3 white = mix(vec3(.74, .70, .66), vec3(.66, .42, .36), smoothstep(1.45, 2.15, abs(uv.x)) * .75);
        white = mix(white, vec3(.60, .24, .20), .33 * veins);
        white *= mix(vec3(.80, .86, .95), vec3(1.0), smoothstep(.98, 1.25, outR));
        float edge = smoothstep(.93 - w * .5, 1.05 + w * .5, outR);
        base = mix(iris, white, edge);
        vec3 bowlRaw = F - .42 * (X * at.x + Z * at.y);
        vec3 bowl = dot(bowlRaw, bowlRaw) > 1e-12 ? normalize(bowlRaw) : n;
        vec3 soft = vec3(.30, .20, .15);
        vec3 onWhite = saturate((dot(n, light) + soft) / (1.0 + soft)) / (1.0 + soft);
        float onIris = saturate(dot(bowl, light)) * 1.15;
        vec3 h = normalize(v + light);
        vec3 horiz = brushAxis(v), vert = cross(v, horiz);
        vec2 catchlight = vec2(dot(h, horiz), dot(h, vert)) * .98;
        float radius = .075 + .41 * spread;
        float glint = length(uv - catchlight);
        float energy = radius * radius / (radius * radius + .48 * w * w);
        float vis = lit * smoothstep(-.12, .3, dot(n, light)) * smoothstep(-.65, -.08, dot(v, light));
        vec3 catchCol = vis * energy * min(sun * .6, vec3(2.0)) * (1.0 - smoothstep(max(0.0, radius - .025 - w), radius + .025 + w, glint));
        float wetSpec = lit * .03 * coreLobe(saturate(dot(n, h)), nv, max(nl, .02), .05) * nl;
        albedo = base * mix(.85, 1.0, edge);
        return base * lit * sun * mix(vec3(onIris), onWhite, edge) + wetSpec * sun + catchCol;
    } else if (finish.z > -11.5) {
        // Living hair strands: Marschner R + TT + TRT lobes along strand tangent.
        vec3 T = normalize(rawNormal);
        const float rough = .30, shift = .045;
        const vec3 B = vec3(rough * rough, rough * rough * .5, rough * rough * 2.0) + .02;
        vec3 c = clamp(base, vec3(.002), vec3(.96));
        float sv = dot(T, v);
        vec3 facingRaw = v - T * sv;
        vec3 facing = dot(facingRaw, facingRaw) > 1e-12 ? normalize(facingRaw) : n;
        float sl = dot(T, light), vl = dot(v, light);
        float cd = max(cos(.5 * abs(asin(clamp(sv, -1.0, 1.0)) - asin(clamp(sl, -1.0, 1.0)))), .05);
        vec3 lp = light - sl * T, vp = v - sv * T;
        float cp = dot(lp, vp) * inversesqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
        float ch = sqrt(saturate(.5 + .5 * cp)), m = sl + sv;
        vec3 s = vec3(coreBellCurve(B.x * 1.414 * ch + .01, m + 2.0 * shift) * .25 * ch * coreGlance(sqrt(saturate(.5 + .5 * vl))) * (finish.z < -11.2 ? .25 : 1.6));
        float n1 = 1.19 / cd + .36 * cd, ia = 1.0 / n1, hh = ch * (1.0 + ia * (.6 - .8 * cp));
        float f = coreGlance(cd * sqrt(saturate(1.0 - hh * hh)));
        s += coreBellCurve(B.y, m - shift) * exp(-3.65 * cp - 3.98) * (1.0 - f) * (1.0 - f) * pow(c, vec3(.5 * sqrt(saturate(1.0 - hh * hh * ia * ia)) / cd));
        f = coreGlance(cd * .5);
        s += coreBellCurve(B.z, m - 4.0 * shift) * exp(17.0 * cp - 16.78) * (1.0 - f) * (1.0 - f) * f * pow(c, vec3(.8 / cd));
        s += .32 * sqrt(c) * c / max(.05, sqrt(dot(c, vec3(.3, .59, .11)))) * saturate((dot(facing, light) + 1.0) * .25);
        albedo = c * .55;
        return s * mix(.25, 1.0, lit) * sun * 1.4;
    } else {
        // Living woven cloth: cross-thread bump, slub and grazing sheen.
        vec2 cUv = uv * 4.2;
        float foot = max(length(dFdx(cUv)), length(dFdy(cUv)));
        float near = 1.0 - smoothstep(.4, 1.1, foot);
        vec2 wave = vec2(sin(cUv.x), sin(cUv.y));
        float over = sin(cUv.x * .5) * sin(cUv.y * .5) > 0.0 ? abs(wave.x) : abs(wave.y);
        float slub = (coreGrain(vec3(cUv * vec2(.08, .9), 3.0)) - .5) * (1.0 - smoothstep(.4, 1.3, foot));
        vec3 m = coreBumped(n, p, near * .00006 * over + .00004 * slub);
        base *= 1.0 - near * .24 * (1.0 - over) + .10 * slub;
        float edge = pow(1.0 - saturate(dot(n, v)), 3.0);
        float nlM = saturate(dot(m, light));
        float nhM = saturate(dot(m, normalize(v + light)));
        albedo = base;
        return lit * sun * nlM * (base * (1.0 + .9 * edge) + .03 * coreLobe(nhM, nv, max(nlM, .02), .55) + .05 * edge * sqrt(max(base, vec3(0.0))));
    }
}

vec3 coreLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 coreGamma(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }

// The share of everything around that a surface mirrors, over the whole lobe.
vec3 coreMirrored(vec3 face, float rough, float nv) {
    vec4 r = rough * vec4(-1.0, -.0275, -.572, .022) + vec4(1.0, .0425, 1.04, -.04);
    float a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return face * (-1.04 * a + r.z) + (1.04 * a + r.w);
}

// The sky as a rough mirror sees it, over ground of a middling grey in the same light.
vec3 coreAround(vec3 dir, float rough) {
    vec3 sky = coreLinear(mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(dir.z), .58)));
    vec3 fill = view.sunlightAndAmbient.w * mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * dir.z);
    float up = smoothstep(-.06 - .9 * rough, .06 + .9 * rough, dir.z);
    vec3 ground = .4 * (fill + view.sunlightAndAmbient.xyz * view.directionAndPower.w * saturate(view.directionAndPower.z));
    return mix(ground, max(sky, .7 * fill), up);
}

#if ASHEN_RAY
uniform sampler2D skyMap;
vec3 coreSkyReflection(vec3 r, float rough) {
    vec2 uv = vec2(atan(r.y, r.x) / 6.2831853 + .5, asin(clamp(r.z, -1.0, 1.0)) / 3.1415927 + .5);
    // The lobe of the mirror takes in this many of the sky's texels.
    float across = 4.0 * rough * rough * float(textureSize(skyMap, 0).x) / 6.2831853;
    return textureLod(skyMap, uv, log2(max(1.0, across))).rgb;
}
#endif

// What a clear mirror sees where it meets nothing: the sky, and the sun or the area light in it.
vec3 coreOpen(vec3 from, vec3 dir) {
#if ASHEN_RAY
    vec3 sky = coreSkyReflection(dir, 0.0);
#else
    vec3 sky = coreLinear(mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(dir.z), .58)));
#endif
    if (view.lamp.w <= 0.0)
        return sky + pow(saturate(dot(dir, view.directionAndPower.xyz)), 340.0) * view.directionAndPower.w * view.sunlightAndAmbient.xyz;
    vec3 to = view.localArea.xyz - from;
    float along = dot(dir, to), radial = length(to - dir * along) / view.lamp.w;
    return along > 0.0 && radial < 1.0 ? view.sunlightAndAmbient.xyz * (view.directionAndPower.w / max(.02, view.lamp.w * view.lamp.w) *
           (1.0 - smoothstep(.86, 1.0, radial))) : sky;
}

// How a real surface shines: the light one lobe sends to the eye, for light of strength one.
vec3 coreGloss(vec3 n, vec3 v, vec3 l, float wide, vec3 face) {
    vec3 h = normalize(l + v);
    float nl = saturate(dot(n, l)), nv = max(abs(dot(n, v)), .002), nh = saturate(dot(n, h));
    float d = nh * nh * (wide - 1.0) + 1.0;
    float seen = .5 / max(1e-5, nl * sqrt(nv * nv * (1.0 - wide) + wide) + nv * sqrt(nl * nl * (1.0 - wide) + wide));
    return (face + (1.0 - face) * pow(1.0 - saturate(dot(v, h)), 5.0)) * (wide / max(1e-9, d * d) * seen * nl);
}

// ASHEN_COMMON

//// caster.vert
in vec3 point;
uniform vec3 casterOrigin;
uniform bool correctCaster;
in vec3 pointError;
uniform mat4 light; // the sun's or a lamp's view of the scene
uniform vec4 fit;   // scale XY and offset XY of one map in it
#if ASHEN_PAINT
in vec2 wrap;
in vec4 ink;
flat out uint vTriangle;
uniform vec3 paintUV[2];
out vec2 vWrap;
out float vInk;
#endif
#if ASHEN_TINT
in vec3 normal, albedo;
in float optics;
out vec3 vNormal, vAlbedo;
flat out float vOptics;
#endif
void main() {
    vec3 localPoint = point - casterOrigin;
    if (correctCaster) localPoint += pointError;
    gl_Position = light * vec4(localPoint, 1.0);
    gl_Position.xy = gl_Position.xy * fit.xy + fit.zw * gl_Position.w;
#if ASHEN_PAINT
    vTriangle = uint(gl_VertexID) / 3u;
    vec3 uv = vec3(wrap, 1.0);
    vWrap = vec2(dot(paintUV[0], uv), dot(paintUV[1], uv));
    vInk = ink.a;
#endif
#if ASHEN_TINT
    vNormal = normal;
    vAlbedo = albedo;
    vOptics = optics;
#endif
}

//// caster.frag
// Per-texel slope of the caster that won the depth test. OpenGL window rows
// already grow with shadow-map V, so no flip is needed here.
out vec2 slope;
#if ASHEN_PAINT
// Leaves and lace throw shadows with holes in them, and gauze a thin one.
in vec2 vWrap;
in float vInk;
uniform sampler2D paintMap;
uniform vec4 paintColor, paintLight;
uniform float paintCutoff;
const float order[16] = float[16](0., 8., 2., 10., 12., 4., 14., 6., 3., 11., 1., 9., 15., 7., 13., 5.);
#endif
void main() {
    slope = clamp(vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z)), vec2(-1.0), vec2(1.0));
#if ASHEN_PAINT
    ivec2 cell = ivec2(gl_FragCoord.xy) & 3;
    // Keep the ordered thresholds but vary their phase per layer and block.
    if (paintLight.w > 1.5) {
        uint phase = coverageBits(uvec2(gl_FragCoord.xy) >> 1u, 0u);
        cell ^= ivec2(phase & 3u, (phase >> 2u) & 3u);
    }
    float threshold = paintLight.w > 1.5 ? (order[4 * cell.y + cell.x] + .5) / 16.0 : .5;
    if (texture(paintMap, vWrap).a * paintColor.a * vInk < (paintCutoff >= 0.0 ? paintCutoff : threshold)) discard;
#endif
}

//// tint.frag
// What sunlight keeps on its way through glass, down to the first solid thing. The faces add up
// in any order: logarithms, with distances measured from that solid thing and opposite signs
// for the way in and out. Alpha keeps the face nearest to the sun.
in vec3 vNormal, vAlbedo;
flat in float vOptics;
out vec4 tint;
uniform mat4 light;
uniform sampler2D shadowMap;
uniform vec2 tintSize;
void main() {
    // One dot here covers several of the shadow map. Light that gets past an edge lands on the farthest.
    vec4 solid = textureGather(shadowMap, gl_FragCoord.xy / tintSize);
    float ground = max(max(solid.x, solid.y), max(solid.z, solid.w));
    if (gl_FragCoord.z >= ground) discard;
    vec3 optics = coreOptics(vOptics), way = vec3(light[0].z, light[1].z, light[2].z);
    float deep = 2.0 / length(way), slant = -dot(normalize(vNormal), way) * .5 * deep;
    float path = optics.z > 0.0 ? .5 * optics.z / max(.12, abs(slant)) : (ground - gl_FragCoord.z) * deep * (slant > 0.0 ? 1.0 : -1.0);
    tint = vec4(log(optics.x) + 10.0 * path * log(glassFilter(vAlbedo, .1)), gl_FragCoord.z);
}

//// shadows
// The sun maps lie side by side in one picture, up to three in a row and two rows deep, the lamps' in rows in another.
uniform sampler2D shadowMap;
uniform sampler2D slopeMap;
uniform sampler2D lampMap;
uniform sampler2D tintMap;

uniform int sunTileSize;
uniform bool originalCore; // a plain Core scene keeps the rc6 shading and shadow filter
int sunSide() { return sunTileSize; }
ivec2 sunTile(int level) { return ivec2(level % 3, level / 3); }
float sunAcross() { return 2.0 / length(vec3(view.sunMatrix[0].x, view.sunMatrix[1].x, view.sunMatrix[2].x)); } // metres
float sunDeep() { return 2.0 / length(vec3(view.sunMatrix[0].z, view.sunMatrix[1].z, view.sunMatrix[2].z)); }
float sunDepth(ivec2 at, int level) { return texelFetch(shadowMap, at + sunSide() * sunTile(level), 0).r; }

// The sharpest sun map that reaches a place in the light. `coarse` is a dot size in metres to stop at.
int coreLevel(vec2 clip, float border, float coarse) {
    float whole = sunAcross(), side = float(sunSide());
    for (int k = 5; k > 0; --k)
        if (view.level[k].x * coarse * side <= whole &&
            all(lessThan(abs(clip * view.level[k].xy + view.level[k].zw), vec2(1.0 - border)))) return k;
    return 0;
}

float coreVisibility(vec4 lightClip, float dice) {
    vec3 uv = lightClip.xyz / lightClip.w * .5 + .5;
    vec3 plane = cross(dFdx(uv), dFdy(uv));
    int dots = sunSide();
    float side = float(dots);
    // One map hands over to the next across a band, a different share of it in every sample.
    int level = coreLevel(uv.xy * 2.0 - 1.0, 8.0 / side + .10 * dice, 0.0);
    if (originalCore) {
        if (uv.z > 1.0) return 1.0;
        level = 0;
    }
    vec4 fit = view.level[level];
    vec2 at = (uv.xy * 2.0 - 1.0) * fit.xy + fit.zw;
    // The light frustum encloses casters. A receiving floor or lake can
    // lie beyond the far plane and still be in shadow along the same ray.
    if (view.viewportAndFlags.z <= 0.0 || uv.z < 0.0 || any(greaterThan(abs(at), vec2(1.0)))) return 1.0;
    vec2 xy = (at * .5 + .5) * side;
    ivec2 center = ivec2(floor(xy));
    vec2 dz = vec2(0.0);
    if (abs(plane.z) > 1e-6 * length(plane))
        dz = -plane.xy / plane.z / (side * fit.xy);
    float tolerance = .000002 + min(dot(abs(dz), vec2(1.0 / 128.0)), .00008);
    // A separable quadratic B-spline has three nonzero taps per axis.
    // Weights fade to zero at texel boundaries as the receiver moves.
    vec2 f = fract(xy);
    vec2 left = .5 * (1.0 - f) * (1.0 - f);
    vec2 right = .5 * f * f;
    vec2 weights[3] = vec2[3](left, 1.0 - left - right, right);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float weight = originalCore ? 1.0 / 9.0 : weights[i + 1].x * weights[j + 1].y;
            ivec2 pixel = center + ivec2(i, j);
            if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ivec2(dots)))) {
                sum += weight;
                continue;
            }
            vec2 delta = vec2(pixel) + .5 - xy;
            vec2 caster = texelFetch(slopeMap, pixel + dots * sunTile(level), 0).rg;
            // A facet must occlude the receiver at both ends of this tap.
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += weight * step(depth - tolerance, sunDepth(pixel, level));
        }
    }
    return saturate(sum);
}

// The same for a place in the air, where there are no neighbours to lean on.
float corePlainSun(vec3 p) {
    if (view.viewportAndFlags.z <= 0.0) return 1.0;
    vec4 clip = view.sunMatrix * vec4(p, 0.0) + view.localSunOffset;
    float side = float(sunSide());
    int level = coreLevel(clip.xy, 2.0 / side, .004);
    vec2 at = clip.xy * view.level[level].xy + view.level[level].zw;
    float z = clip.z * .5 + .5;
    if (z < 0.0 || any(greaterThanEqual(abs(at), vec2(1.0)))) return 1.0;
    float slack = (.0015 + 1.5 * sunAcross() / (side * view.level[level].x)) / sunDeep();
    return step(min(z, 1.0) - slack, sunDepth(ivec2((at * .5 + .5) * side), level));
}

// Glass is left out of the sun's maps. This is what it lets through, in its own colour.
vec3 sunThrough(vec3 p) {
    if (view.viewportAndFlags.z < 2.0) return vec3(1.0);
    vec4 clip = view.sunMatrix * vec4(p, 0.0) + view.localSunOffset;
    int side = textureSize(tintMap, 0).x / (textureSize(shadowMap, 0).x / sunSide());
    int level = coreLevel(clip.xy, 4.0 / float(side), 0.0);
    vec2 at = clip.xy * view.level[level].xy + view.level[level].zw;
    if (any(greaterThanEqual(abs(at), vec2(1.0)))) return vec3(1.0);
    vec2 xy = (at * .5 + .5) * float(side) - .5, f = fract(xy);
    ivec2 corner = side * sunTile(level);
    vec3 sum = vec3(0.0);
    for (int k = 0; k < 4; ++k) {
        ivec2 d = ivec2(k & 1, k >> 1);
        vec4 tint = texelFetch(tintMap, corner + clamp(ivec2(floor(xy)) + d, ivec2(0), ivec2(side - 1)), 0);
        vec2 w = mix(1.0 - f, f, vec2(d));
        sum += w.x * w.y * (clip.z * .5 + .5 > tint.a ? exp(min(tint.rgb, vec3(0.0))) : vec3(1.0));
    }
    return sum;
}

// How much of a lamp a place sees. The lamp looked at the scene from one of its points, through one
// map along its aim or six all around. `n` is the way the place's facet faces, or zero in the air.
// What stands in between is found first, since its distance sets how soft the edge is.
float lampSeen(int i, vec3 p, vec3 n, vec2 dice, int taps) {
    vec4 from = view.shade[i];
    if (from.w < 0.0) return 1.0;
    vec3 d = p - view.localShade[i].xyz, f = vec3(0.0);
    int map = int(from.w);
    bool area = i == 64;
    vec4 aim = area ? vec4(-1.0) : view.lamps[i].aim;
    float wide = 1.06, size = area ? view.lamp.w : view.lamps[i].from.w + .3 * length(view.localLampEnds[2*i+1].xyz - view.localLampEnds[2*i].xyz);
    if (aim.w >= .5) {
        f = aim.xyz;
        wide = 1.04 * sqrt(1.0 - aim.w * aim.w) / aim.w;
    } else {
        vec3 a = abs(d);
        int k = a.x > a.y && a.x > a.z ? 0 : a.y > a.z ? 1 : 2;
        bool back = d[k] < 0.0;
        f[k] = back ? -1.0 : 1.0;
        map += 2 * k + int(back);
    }
    vec3 r = brushAxis(f), u = cross(f, r);
    int row = int(view.shades.x), dots = textureSize(lampMap, 0).x / row;
    ivec2 corner = dots * ivec2(map % row, map / row);
    // Match the per-light projection in _draw_lamps, including tubes.
    float near = clamp(area ? view.lamp.w : view.lamps[i].from.w, view.shades.z, .02);
    float far = view.shades.w, one = 2.0 / float(dots), z = dot(d, f);
    vec2 at = vec2(dot(d, r), dot(d, u)) / (max(z, 1e-6) * wide);
    if (z <= near || any(greaterThan(abs(at), vec2(1.0)))) return 1.0;
    float scale = area ? view.shades.y : max(view.shades.y, view.lamps[i].to.w);
    float slack = .0012 + .75 * one * wide * z, flat_ = dot(n, d), soft = size * scale / wide;
    float reach = clamp(1.5 * soft / z, 1.5 * one, .2), b = 0.0, sum = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        float hidden = 0.0;
        for (int k = 0; k < taps; ++k) {
            float angle = 6.2831853 * dice.x + float(k) * 2.3999632;
            vec2 q = at + reach * sqrt((float(k) + dice.y) / float(taps)) * vec2(cos(angle), sin(angle));
            ivec2 pixel = clamp(ivec2((q * .5 + .5) * float(dots)), ivec2(0), ivec2(dots - 1));
            float w = texelFetch(lampMap, corner + pixel, 0).r;
            float depth = 2.0 * far * near / (far + near - (2.0 * w - 1.0) * (far - near));
            // Compare the facet at the stored texel center. At grazing angles
            // even half a texel can put the requested tap behind its own face.
            q = (vec2(pixel) + .5) * one - 1.0;
            float slant = dot(n, f + wide * (q.x * r + q.y * u)), own = flat_ * slant > 1e-9 ? clamp(flat_ / slant, .5 * z, 2.0 * z) : z;
            if (w < 1.0 && depth < own - slack) { hidden += 1.0; b += depth; } // 1: nothing there, however far
        }
        if (pass == 1) return 1.0 - hidden / float(taps);
        if (hidden == 0.0) return 1.0;
        b /= hidden;
        reach = clamp(soft * max(z - b, 0.0) / (b * z), 1.5 * one, .3);
    }
    return 1.0;
}

//// screen.vert
out vec2 ndc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
    ndc = p;
    gl_Position = vec4(p, 0.0, 1.0);
#ifdef ASHEN_FAR_SKY
    gl_Position.z = 1.0;
#endif
}

//// sky.frag
in vec2 ndc;
layout(location = 0) out vec4 fragColor;
#if ASHEN_SCREEN
layout(location = 1) out vec4 gAmbient;
layout(location = 2) out vec4 gNormal;
layout(location = 3) out vec4 gMaterial;
layout(location = 4) out vec4 gMirror;
layout(location = 5) out vec4 gHook;
layout(location = 6) out vec4 gLean;
#endif
uniform vec2 targetSize;
uniform int panorama; // 1: draw the whole sky around the eye for reflections

// The fields Metal sky hooks read as in.name. position is top-down like Metal.
struct SkyIn {
    vec4 position;
    vec2 ndc;
};

// World-anchored stars and a moving slab of participating cloud density.
vec3 studioSky(vec3 rgb, vec3 ray) {
    float t = view.zenithAndTime.w;
    if (view.weather.y > 0.0) {
        vec3 p = ray * 184.0;
        vec3 c = floor(p);
        float h = studioHash(c);
        float d = length(fract(p) - .5);
        // Convolve the Gaussian core with the pixel footprint. Compensate
        // for its wider profile so stars don't pulse during a slow pan.
        vec2 span = vec2(length(dFdx(p)), length(dFdy(p)));
        float width = 1.0 + 62.0 * dot(span, span) / (12.0 * max(1.0, view.shutter.w));
        float sparkle = exp(-d * d * (62.0 / width)) * smoothstep(.87, 1.0, h) / width;
        sparkle *= 1.0 - smoothstep(.34, .5, d);
        rgb += view.weather.y * sparkle * mix(vec3(.62, .8, 1.0), vec3(1.0, .82, .54), studioHash(c + 1.0));
    }
    if (view.weather.x <= 0.0 || ray.z < .005) return rgb;
    vec3 light = view.directionAndPower.xyz;
    vec3 p = view.eyeAndPlane.xyz * .018 + vec3(.012 * t, 0.0, 0.0);
    vec3 stepRay = ray / max(ray.z, .08);
    p += stepRay * (1.2 - p.z);
    float trans = 1.0;
    vec3 scatter = vec3(0.0);
    float phase = pow(saturate(dot(ray, light)), 9.0);
    vec3 warm = view.sunlightAndAmbient.xyz * min(1.6, view.directionAndPower.w * .52);
    // A moving camera must not reseed the density integral at every pixel.
    // Stratify the distance through the cloud over the exposure instead.
    float jitter = (view.shutter.z + .5) / max(1.0, view.shutter.w);
    // Long grazing rays span many density cells. Integrate more slices there
    // and suppress noise octaves too fine for the spacing between samples.
    float depth = .52 * 3.1 * length(stepRay);
    float slices = clamp(depth * 5.0, 20.0, 60.0);
    float spacing = depth / slices;
    float middle = .26 * (1.0 - smoothstep(.38, 1.1, spacing * 2.2));
    float fine = .10 * (1.0 - smoothstep(.40, 1.1, spacing * 5.1));
    for (int i = 0; i < 60; ++i) {
        float fraction = saturate(slices - float(i));
        if (fraction <= 0.0) break;
        float z = (float(i) + fraction * jitter) / slices;
        vec3 q = (p + z * .52 * stepRay) * 3.1;
        float a = coreGrain(q);
        float n = .5 + .64 * (a - .5) + middle * (coreGrain(q * 2.2) - .5);
        if (fine > 0.0) n += fine * (coreGrain(q * 5.1) - .5);
        float gas = saturate((n - .77 + .47 * view.weather.x) * 5.0 - 2.4 * (z - .5) * (z - .5));
        float opacity = 1.0 - exp(-gas * 7.4 * fraction / (slices * max(ray.z, .24)));
        float diffuse = saturate(.44 + 2.7 * (a - coreGrain(q + .36 * light)) + z * .36);
        vec3 tint = view.horizonAndFog.xyz * .39 + warm * diffuse * (.57 + .48 * phase);
        scatter += trans * opacity * tint;
        trans *= 1.0 - opacity;
        if (trans < .01) break;
    }
    return mix(rgb, rgb * trans + scatter, smoothstep(.005, .14, ray.z));
}

void main() {
    vec4 farPoint = view.inverseLocalCamera * vec4(ndc, 1.0, 1.0);
    vec3 ray = normalize(farPoint.xyz / farPoint.w - coreLocalEye());
    if (panorama == 1) {
        // Equirectangular: x is the heading, y the elevation.
        vec2 uv = gl_FragCoord.xy / targetSize;
        float heading = (uv.x - .5) * 6.2831853, elevation = (uv.y - .5) * 3.1415927;
        ray = vec3(cos(elevation) * cos(heading), cos(elevation) * sin(heading), sin(elevation));
    }
    vec3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.0, ray.z), .58));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.0);
    // It has the colour of its light and stays as bright, and one that gives little is a moon.
    vec3 shines = view.sunlightAndAmbient.xyz, own = min(shines/vec3(1.0, .86, .67), vec3(1.6));
    own *= max(1.0, max(shines.x, max(shines.y, shines.z))/max(dot(own, vec3(.2126, .7152, .0722)), 1e-4));
    sky += (vec3(.25, .17, .08) * pow(sun, 24.0) + vec3(.6, .51, .32) * smoothstep(.9994, .99983, sun))
         * own * pow(min(1.0, view.directionAndPower.w), .45);
    sky = studioSky(sky, ray);
    // inverseCamera already includes the subframe jitter; hooks get the same sample.
    SkyIn fragIn = SkyIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.zw), ndc + view.shutter.xy);
    // ASHEN_SKY
#if ASHEN_LINEAR
    sky = coreLinear(sky);
#endif
    fragColor = vec4(sky, 1.0);
#if ASHEN_SCREEN
    gAmbient = gNormal = gMaterial = gMirror = gHook = gLean = vec4(0.0);
#endif
}

//// surface.vert
in vec3 point;
in vec3 pointError;
in vec3 normal;
in vec3 albedo;
in vec3 finish;
in float reflection;
in float emission;
in float tag;
in vec3 local;
in float optics;
#if ASHEN_PAINT
in vec2 wrap;
in vec4 ink;
flat out uint vTriangle;
uniform vec3 paintUV[10];
uniform bool separateUV;
in vec2 finishUV, normalUV;
in vec4 glowAndAO;
out vec2 vWrap, vFinishUV, vNormalUV, vGlowUV, vAO;
out vec4 vInk;
out float vClearInk;
#endif
out vec3 vCameraPoint;
out vec3 vNormal;
out vec3 vAlbedo;
out vec3 vFinish;
out float vReflection;
out float vEmission;
// Hooks compare tags with ==. Interpolation can turn 5 into 4.9999995.
flat out float vTag;
flat out float vOptics;
out vec3 vLocal; // the mesh's own coordinates
out float vLies;  // 1 where it lies in the mirror plane, before a MOVE hook raises waves on it
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec4 vLightClip;
void main() {
    vec3 at = point, facing = normal, tint = albedo;
    float glow = emission;
    if (finish.z < -10.5 && finish.z > -11.5) {
        // Billboard thin hair strand ribbons toward the camera with a minimum pixel width.
        vec3 t = normalize(facing);
        vec3 side = normalize(cross(t, abs(t.z) < .95 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0)));
        float halfW = finish.y;
        vec3 baseAt = at - side * halfW;
        float w = (view.camera * vec4(baseAt, 1.0)).w;
        float col1 = length(vec3(view.camera[0][1], view.camera[1][1], view.camera[2][1]));
        float pixel = 2.0 * w / max(col1 * view.viewportAndFlags.y, 1e-6);
        halfW *= clamp(.30 * pixel / max(abs(halfW), 1e-7), 1.0, 2.6);
        vec3 eyeVec = view.eyeAndPlane.xyz - baseAt;
        vec3 billboard = cross(t, eyeVec);
        float bl = length(billboard);
        if (bl > 1e-7) at = baseAt + (billboard / bl) * halfW;
    }
    vLies = normal.z > .9 && abs(point.z - view.eyeAndPlane.w) < .06 ? 1.0 : 0.0;
    {
        // Attributes are read-only. Give a hook copies under the same names.
        vec3 normal = facing, albedo = tint;
        float emission = glow;
        // ASHEN_MOVE
        facing = normal;
        tint = albedo;
        glow = emission;
    }
    vCameraPoint = at - view.cameraOrigin.xyz;
    // Only distant poses bind the low bits. Add them after subtracting the origin.
    if (view.cameraOrigin.w > 0.0) vCameraPoint += pointError;
    vNormal = facing;
    vAlbedo = tint;
    vFinish = finish;
    vReflection = reflection;
    vEmission = glow;
    vTag = tag;
    vOptics = optics;
    vLocal = local;
#if ASHEN_PAINT
    vTriangle = uint(gl_VertexID) / 3u;
    vec3 uv = vec3(wrap, 1.0);
    vWrap = vec2(dot(paintUV[0], uv), dot(paintUV[1], uv));
    if (separateUV) uv.xy = finishUV;
    vFinishUV = vec2(dot(paintUV[2], uv), dot(paintUV[3], uv));
    if (separateUV) uv.xy = normalUV;
    vNormalUV = vec2(dot(paintUV[4], uv), dot(paintUV[5], uv));
    if (separateUV) uv.xy = glowAndAO.xy;
    vGlowUV = vec2(dot(paintUV[6], uv), dot(paintUV[7], uv));
    if (separateUV) uv.xy = glowAndAO.zw;
    vAO = vec2(dot(paintUV[8], uv), dot(paintUV[9], uv));
    vInk = vec4(pow(ink.rgb, vec3(2.2)), ink.a);
    vClearInk = 1.0 - ink.a;
#endif
    vLightClip = view.sunMatrix * vec4(vCameraPoint, 0.0) + view.localSunOffset;
    gl_Position = view.localCamera * vec4(vCameraPoint, 1.0);
}

//// surface.frag
in vec3 vCameraPoint;
in vec3 vNormal;
in vec3 vAlbedo;
in vec3 vFinish;
in float vReflection;
in float vEmission;
flat in float vTag;
flat in float vOptics;
in vec3 vLocal;
in float vLies;
centroid in vec4 vLightClip;
layout(location = 0) out vec4 fragColor; // alpha holds the mask for POST upside down
#if ASHEN_SCREEN
// Direct light goes to fragColor; the rest lets later passes add occlusion,
// reflections and bounce light before fog and the planar water mirror.
layout(location = 1) out vec4 gAmbient;  // sky light reaching the surface, eye distance
layout(location = 2) out vec4 gNormal;   // world normal, roughness (-1: keep as drawn)
layout(location = 3) out vec4 gMaterial; // base colour, metalness
layout(location = 4) out vec4 gMirror;   // planar mirror colour (linear), its weight. Elsewhere the share of the light from all around the surface mirrors, and 0 or below the weight of a mirror
layout(location = 5) out vec4 gHook;     // what a SURFACE hook adds to the finished colour
layout(location = 6) out vec4 gLean;     // and how much of that colour it keeps, crease
#endif
uniform sampler2D mirrorMap;
uniform vec2 targetSize;
#if ASHEN_PAINT
in vec2 vWrap, vFinishUV, vNormalUV, vGlowUV, vAO;
in vec4 vInk;
in float vClearInk;
uniform sampler2D paletteMap;
uniform bool usePalette;
uniform sampler2D paintMap, finishMap, normalMap, glowMap, paintAO;
uniform bool hasNormalMap, paintUnlit;
uniform bool separateAO, hasAOMap;
uniform vec4 paintColor, paintMatter, paintLight;
uniform float paintCutoff;
uniform int coverage_; // samples a pixel
#endif
#if !ASHEN_SCREEN
uniform int seen; // 1: the picture without this surface is there to look at, for mirrors and glass
#endif

// The fields Metal hooks read as in.name. position is top-down like Metal.
struct CoreIn {
    vec4 position;
    vec3 worldPoint;
    vec3 normal;
    vec3 albedo;
    vec3 finish;
    float reflection, emission, tag;
    vec4 lightClip;
    vec3 local;
};

void main() {
    vec3 vWorldPoint = vCameraPoint + view.cameraOrigin.xyz;
    CoreIn fragIn = CoreIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w),
                           vWorldPoint, vNormal, vAlbedo, vFinish, vReflection, vEmission, vTag, vLightClip, vLocal);
    bool figure = vFinish.z < 0.0;
    vec4 lightClip = vLightClip;
    if (figure) {
        // An offset along the sculpted normal reduces self-shadow speckle on
        // features whose thickness is close to a single shadow-map texel.
        lightClip += view.sunMatrix * vec4(normalize(vNormal) * .0013, 0.0);
        lightClip.z -= .0014 * 2.0 / sunDeep();
    }
#if ASHEN_PAINT
    {
        // Look for the shadow from a little above the surface, as far as one dot of the shadow map reaches.
        vec3 up = normalize(cross(dFdx(vCameraPoint), dFdy(vCameraPoint)) + vec3(1e-20));
        float slant = dot(up, view.directionAndPower.xyz), side = float(sunSide());
        if (slant < 0.0) up = -up;
        float dot_ = sunAcross() / (side * view.level[coreLevel(lightClip.xy, 8.0 / side + .1, 0.0)].x);
        lightClip += view.sunMatrix * vec4(up * (1.6 * dot_ * sqrt(max(0.0, 1.0 - slant * slant))), 0.0);
    }
#endif
#if ASHEN_RAY
    float lit = 1.0;
#else
    float lit = coreVisibility(lightClip, coreShuffle(fragIn.position.yx + 5.0, view.shutter.z));
    if (figure && view.viewportAndFlags.z > 0.0) {
        // Smooth the contact transition over the cheek and under the eyebrows.
        float side = float(sunSide()), deep = sunDeep();
        int level = coreLevel(lightClip.xy, 8.0 / side, .002);
        vec2 at = (lightClip.xy * view.level[level].xy + view.level[level].zw) * .5 + .5;
        float reach = clamp(.0035 * side * view.level[level].x / sunAcross(), .85, 1.8), z = lightClip.z * .5 + .5;
        float cover = 0.0;
        for (int i = 0; i < 24; i++) {
            float a = float(i) * 2.399963;
            vec2 d = reach * sqrt(float(i)) * vec2(cos(a), sin(a));
            float depth = sunDepth(clamp(ivec2(at * side + d), ivec2(0), ivec2(int(side) - 1)), level);
            cover += smoothstep(.0009, .017, (z - depth) * deep);
        }
        lit = 1.0 - cover * (1.0 / 24.0);
    }
#endif
    float mirrorMode = view.viewportAndFlags.w;
    bool pool = vReflection > 0.0 && mirrorMode != 0.0 && vLies > .5; // it shows the mirrored view, and has ripples
    vec3 p = vWorldPoint;
    vec3 px = dFdx(vCameraPoint), py = dFdy(vCameraPoint);
    float coverage = max(1.0, view.shutter.w);
    float footprint = sqrt(max(dot(px, px), dot(py, py)) / coverage);
    // Exclude coplanar geometry without clipping a fixed strip above the
    // mirror. Allow for interpolation error at the local plane height.
    float plane = view.localEyeAndPlane.w;
    if (mirrorMode < 0.0 && (vCameraPoint.z <= plane + 1e-6 * abs(plane) || pool))
        discard;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = coreLocalEye() - vCameraPoint;
    vec3 v = normalize(eyeVector);
    bool smoke = vFinish.z > 1.5;
    if (smoke) {
        // Resolve overlapping puffs by stochastic coverage. Stable screen
        // noise avoids reseeding between frames. Film integrates the layers.
        float phase = fract(52.982 * fract(dot(floor(fragIn.position.xy), vec2(.06711056, .00583715)))
                            + vFinish.z + view.shutter.z * .381966);
        float profile = saturate(dot(n, v));
        if (phase > .065 * profile * profile) discard;
    }
    vec3 optics = figure ? vec3(0.0) : coreOptics(vOptics);
    float transmission = optics.x, brush = optics.y;
    float roughness = figure ? .57 : vFinish.x;
    float metalness = figure ? 0.0 : vFinish.y;
    float emission = vEmission;
    float variation = (smoke ? 0.0 : max(0.0, vFinish.z)) * (
        .55 * (coreGrain(p * 2.5) - .5) * (1.0 - smoothstep(.4, 1.4, footprint * 2.5)) +
        .38 * (coreGrain(p * 18.0) - .5) * (1.0 - smoothstep(.4, 1.4, footprint * 18.0)));
    if (originalCore) variation = vFinish.z * (.55 * (coreGrain(p * 2.5) - .5) + .38 * (coreGrain(p * 18.0) - .5));
    vec3 base = vAlbedo * (1.0 + variation);
    float clear = 0.0;  // the share of light from behind that passes
    bool unlit = false; // show the base colour as it is and trace nothing
    float crease = 1.0; // how much of the light from all around gets in
    vec3 aglow = vec3(0.0); // light of its own, whatever its colour
    vec3 facet = normalize(cross(px, py) + vec3(1e-20));
    if (dot(facet, v) < 0.0) facet = -facet;
#if ASHEN_PAINT
    vec4 pigment = paintColor, matter = paintMatter, mapLight = paintLight;
    if (usePalette) {
        // The built-in program uses the flat tag for a material row.
        int row = int(vTag);
        pigment = texelFetch(paletteMap, ivec2(0, row), 0);
        matter = texelFetch(paletteMap, ivec2(1, row), 0);
        mapLight = texelFetch(paletteMap, ivec2(2, row), 0);
    }
    float bias = -.5 * log2(clamp(view.shutter.w, 1.0, 8.0));
    // At an MSAA silhouette the center may lie outside the triangle and
    // sample the opposite edge of a repeating cutout. Keep the original
    // derivatives for mip selection while sampling inside the covered area.
    vec4 look;
    if (paintCutoff >= 0.0 && coverage_ > 1) {
        float scale = exp2(bias);
        // On llvmpipe the perspective weights at a covered sample can sum
        // to slightly more or less than one. Interpolate alpha and its
        // complement to recover that sum without biasing the cutoff.
        vec4 ink = interpolateAtCentroid(vInk);
        float weight = ink.a + interpolateAtCentroid(vClearInk);
        vec2 uv = interpolateAtCentroid(vWrap) / weight;
        look = textureGrad(paintMap, uv, dFdx(vWrap)*scale, dFdy(vWrap)*scale)
               * pigment * (ink / weight);
    } else look = texture(paintMap, vWrap, bias) * pigment * vInk;
    vec3 finish = texture(finishMap, vFinishUV, bias).rgb;
    roughness = clamp(finish.r * matter.x, .03, 1.0);
    metalness = finish.g * matter.y;
    if (hasAOMap) finish.b = texture(paintAO, separateAO ? vAO : vFinishUV, bias).b;
    else if (separateAO) finish.b = texture(finishMap, vAO, bias).b;
    crease = mix(1.0, finish.b, matter.z);
    aglow = texture(glowMap, vGlowUV, bias).rgb * mapLight.rgb;
    if (paintUnlit) {
        // KHR_materials_unlit uses only base color, texture and vertex color.
        // Keep the usual coverage, depth, fog and finishing passes.
        unlit = true;
        base = look.rgb;
        aglow = vec3(0.0);
        emission = 0.0;
        roughness = 1.0;
    } else base *= look.rgb;
    // Thin things have one surface for both sides. Turn it to whoever looks.
    if (dot(n, facet) < 0.0) n = -n;
    if (hasNormalMap) {
        vec3 bump = texture(normalMap, vNormalUV, bias).xyz * 2.0 - 1.0;
        bump.y *= -matter.w;  // image rows point down
        vec2 ux = dFdx(vNormalUV), uy = dFdy(vNormalUV);
        vec3 a = cross(py, n), b = cross(n, px);
        vec3 t = a*ux.x + b*uy.x, s = a*ux.y + b*uy.y;
        float scale = max(dot(t,t), dot(s,s));
        if (scale > 1e-20)
            n = normalize((t*bump.x + s*bump.y)*inversesqrt(scale)*sign(dot(a,px)) + n*max(.05, bump.z));
    }
    if (paintCutoff >= 0.0) {
        // glTF MASK compares the final alpha, including interpolated vertex color.
        if (look.a < paintCutoff) discard;
        gl_SampleMask[0] = -1;
    } else if (mapLight.w > .5) {
        float solid = saturate(look.a);
        // Glass is clearest looked straight through, and turns to a mirror at a slant.
        if (mapLight.w > 1.5 && mapLight.w < 2.5 && solid > .02)
            solid = mix(solid, 1.0, (1.0 - roughness) * (1.0 - roughness) * pow(1.0 - saturate(abs(dot(n, v))), 5.0));
        if (mapLight.w < 1.5) solid = saturate((solid - .5) / max(fwidth(solid), .004) + .5); // a hole has a sharp edge up close
        // Each layer covers samples of its own choice, so what lies behind shows through in proportion.
        float die;
        int first, covered = 0;
        if (mapLight.w > 1.5) {
            // Cycle through four strata. Adjacent triangles use different
            // permutations of the two frame bits so every relative mask
            // offset occurs once per cycle, even at exactly half opacity.
            uint frame = uint(view.shutter.z);
            uint bits = coverageBits(uvec2(fragIn.position.xy), frame >> 2u);
            uint a = frame & 1u, b = (frame >> 1u) & 1u;
            uint order = vTriangle % 3u;
            uint slot = order == 0u ? a + 2u*b :
                        order == 1u ? b + 2u*(a ^ b) : (a ^ b) + 2u*a;
            die = (float(slot ^ (bits & 3u)) + float(bits >> 16u) / 65536.0) * .25;
            first = int(slot ^ ((bits >> 2u) & 7u)) % coverage_;
        } else {
            die = coreShuffle(fragIn.position.xy + vec2(float(gl_PrimitiveID % 61) * 7.0, 0.0), view.shutter.z);
            first = int(fract(die * float(coverage_) * 7.0) * float(coverage_));
        }
        for (int k = 0; k < coverage_; ++k)
            if ((float((k + first) % coverage_) + die) < solid * float(coverage_)) covered |= 1 << k;
        if (covered == 0) discard;
        gl_SampleMask[0] = covered;
    } else gl_SampleMask[0] = -1;
#endif
    // A figure brought from a picture keeps the picture's own light.
    if (vFinish.z < -7.5 && vFinish.z > -8.5 && vFinish.x < .5) {
        unlit = true;
#if !ASHEN_HDR
        base = pow(shownAs(base), vec3(2.2));
#endif
        base = onScreen(base);
    }
    // ASHEN_MATERIAL
    if (clear > 0.0 && coreShuffle(fragIn.position.xy, view.shutter.z) < clear) discard;
    CoreEmitter emitter = coreEmitter(vCameraPoint);
    vec3 light = emitter.direction;
    float nl = max(dot(n, light), 0.0);
    float spread = emitter.spread;
    if (spread > 0.0) {
        // Smooth the terminator over the angular diameter of the source.
        float facingLight = dot(n, light);
        if (facingLight < spread) {
            float edge = max(0.0, facingLight + spread);
            nl = edge * edge / (4.0 * spread);
        }
#if !ASHEN_RAY
        lit = !unlit && facingLight > -max(.4, spread) ?
              lampSeen(64, vCameraPoint, facet, vec2(coreShuffle(fragIn.position.xy + 11.0, view.shutter.z), coreShuffle(fragIn.position.yx + 23.0, view.shutter.z)), 12) : 1.0;
#endif
    }
#if !ASHEN_RAY
    else if (!unlit && lit > 0.0) emitter.energy *= sunThrough(vCameraPoint + n * .003);
#else
    if (!unlit && (figure || nl > 0.0 || smoke)) {
        lit = 0.0;
        for (int k = 0; k < 3; ++k)
            lit += keyVisibility(p, facet, emitter, coreScatter(fragIn.position.xy, view.shutter.z * 3.0 + float(k))) / 3.0;
    }
#endif
#if ASHEN_PAINT
    // A coarse face that turns from the light goes dark by itself, before its rounded normal says so.
    lit *= smoothstep(0.0, .16, dot(facet, light));
#endif
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    // Convolve narrow specular lobes with the local angular footprint.
    // Scale down the peak as the lobe widens to keep its energy bounded.
    vec3 halfDir = (light + v) * inversesqrt(max(1e-8, dot(light + v, light + v)));
    vec3 hx = dFdx(n - halfDir), hy = dFdy(n - halfDir);
    float power = mix(170.0, 5.0, roughness * roughness);
    float variance = min(.04, (dot(hx, hx) + dot(hy, hy)) / (24.0 * coverage)) + spread * spread * .0625;
    float filteredPower = power / (1.0 + power * variance);
    float shine = pow(saturate(dot(n, halfDir)), filteredPower) * (filteredPower + 2.0) / (power + 2.0);
    if (brush > 0.0) {
        // Circular brushing on upright shafts, planar strokes on caps.
        // Broaden the specular lobe across the grooves and narrow it along
        // them. Surface scratches fade before their period falls below a pixel.
        vec3 tangent = brushAxis(n), streak = cross(n, tangent);
        float stretch = 1.0 + 4.0 * brush;
        vec2 lobe = power * vec2(stretch, 1.0 / stretch);
        vec2 cone = lobe / (1.0 + lobe * variance);
        vec2 h = vec2(dot(halfDir, tangent), dot(halfDir, streak));
        shine = exp(-.5 * dot(cone, h * h)) * sqrt(cone.x * cone.y) / power * smoothstep(0.0, .25, dot(n, halfDir));
        vec2 width = vec2(dot(px, streak), dot(py, streak));
        float lines = filteredWave(dot(p, streak) * 2700.0, width * 2700.0, coverage);
        base *= 1.0 + .11 * brush * lines;
    }
    vec3 spec = mix(vec3(.055), base, metalness) * (1.0 - .72 * roughness) * shine;
    // Light from all around, light from the emitter and the sky a metal shows
    // stay apart, so that later passes can shade, bounce and mirror them.
    vec3 surroundings = coreAround(reflect(-v, n), roughness);
    vec3 ambient = view.sunlightAndAmbient.w * sky * base * crease;
    // Metal has no colour of its own but what it mirrors. The rest is lit as paint is.
    vec3 face = mix(vec3(.04), base, metalness);
    float wide = min(1.0, max(roughness * roughness * roughness * roughness, 2e-5) + min(.18, 2.0 * variance));
    vec3 mirrored = coreMirrored(face, roughness, saturate(abs(dot(n, v))));
    vec3 around = surroundings * crease;
#if ASHEN_PAINT
    float share_ = 1.0;
    ambient *= 1.0 - metalness;
    vec3 direct = lit * emitter.energy * (nl * base * (1.0 - metalness) + coreGloss(n, v, light, wide, face));
#else
    float share_ = figure ? 0.0 : metalness;
    ambient *= 1.0 - share_;
    vec3 direct = lit * emitter.energy * nl * (base + 2.8 * .055 * (1.0 - .72 * roughness) * shine);
    if (share_ > 0.0)
        direct = mix(direct, lit * emitter.energy * (brush > 0.0 ? base * (1.0 - .72 * roughness) * shine * nl * 2.8 : coreGloss(n, v, light, wide, face)), share_);
#endif
    vec3 sheen = mirrored * around * share_;
    if (figure) {
        if (vFinish.z < -8.5) {
            vec3 rawT = normalize(vNormal);
            vec3 shadeN = (vFinish.z < -10.5 && vFinish.z > -11.5)
                ? normalize(v - rawT * dot(v, rawT) + vec3(1e-7))
                : n;
            direct = livingSurface(base, vFinish, shadeN, vNormal, v, p, light, lit, emitter.energy, spread);
        } else {
            direct = figureSurface(base, vFinish, n, v, light, lit, emitter.energy, spread);
        }
        ambient = view.sunlightAndAmbient.w * sky * base * crease;
        sheen = vec3(0.0);
    }
    vec3 through = vec3(0.0), dir = -v, facing = dot(n, v) < 0.0 ? -n : n;
    if (transmission > 0.0) {
        // Tint an environment ray, keeping the silhouette and view-dependent rim.
        dir = refract(-v, facing, 1.0 / 1.5);
        vec3 env = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, saturate(dir.z));
        through = pow(max(env, vec3(0.0)), vec3(2.2)) * glassFilter(base, optics.z > 0.0 ? optics.z : .006);
        // The planar mirror has no second glass pass. Its Fresnel rim
        // reflects the local environment, which can be completely dark.
        through = transmission * mix(through, surroundings, .04 + .96 * pow(1.0 - saturate(abs(dot(n, v))), 5.0));
#if !ASHEN_SCREEN
#if ASHEN_RAY
        if (seen == 1) {
            // Start just inside this interface. The exit, internal reflections
            // and the distance travelled are resolved against triangles.
            vec2 rnd = coreScatter(fragIn.position.xy, view.shutter.z);
            vec3 within = transport(p + dir * .0003, dir, false, rnd, vec4(base, optics.z));
            vec3 off = transport(p + facing * .0006, reflect(-v, facing), false, rnd, vec4(-1.0));
            through = transmission * mix(within, off, .04 + .96 * pow(1.0 - saturate(abs(dot(n, v))), 5.0));
        }
#else
        if (seen == 1) {
            // Curvature needs the local derivatives before the world offset rounds them.
            float curve = length(fwidth(n)) / max(1e-9, length(abs(px) + abs(py)));
            through = transmission * coreThrough(vCameraPoint, v, dir, facing, base, optics.z, dot(vNormal, v) < 0.0, roughness, curve);
        }
#endif
#endif
        direct = mix(direct, spec * nl * lit * emitter.energy, transmission);
        ambient *= 1.0 - transmission;
        sheen *= 1.0 - transmission;
    }
    // As with the sun, only the opaque share scatters diffuse lamp light. The reflection
    // at the glass surface still catches highlights. Smoke scatters light every way alike.
    vec3 lampDiffuse = base * (smoke ? .23 : 1.0 - transmission);
    if (smoke) {
        ambient = vec3(.82 * view.sunlightAndAmbient.w) * base;
        direct = .23 * lit * emitter.energy * base;
        sheen = vec3(0.0);
    }
    // Film draws its shadow lookups from all the lamps, each in proportion to the
    // light it would give, so a room full of lamps costs no more than one. A
    // single picture has no other samples to lean on and tests every lamp.
    int draws = view.shutter.w > 8.0 ? 1 : view.shutter.w > 2.0 ? 4 : 0, looks = draws > 0 ? 1 : 8;
    vec3 seen_ = reflect(-v, facing);
    for (int k = 0; k < (unlit ? 0 : max(draws, looks)); ++k) {
        // Each look sees another point of the lamp, which adds up to a soft light.
        float at = view.room.z * float(max(draws, looks)) + float(k), total = 0.0, chance = 0.0;
        float dice = coreShuffle(fragIn.position.xy + vec2(31.0, 17.0), at);
        vec2 two = coreScatter(fragIn.position.xy, at), turn = vec2(coreShuffle(fragIn.position.yx + 41.0, at), two.y);
        vec3 drawn = vec3(0.0);
        int target = 0;
        for (int i = 0; i < int(view.room.x); ++i) {
            CoreLamp lamp = view.lamps[i];
            lamp.from.xyz = view.localLampEnds[2*i].xyz;
            lamp.to.xyz = view.localLampEnds[2*i+1].xyz;
            float far2;
            vec3 d = lampPoint(lamp, vCameraPoint, two.x, two.y, far2) - vCameraPoint;
            float d2 = dot(d, d), facingLamp = smoke ? 1.0 : dot(n, d) * inversesqrt(d2);
            vec3 e = lampLight(lamp, d * inversesqrt(d2), far2);
            if (facingLamp <= 0.0 || max(e.r, max(e.g, e.b)) * facingLamp < .0004) continue;
            float width = lamp.from.w * lamp.from.w / d2, sharp = power / (1.0 + power * (variance + .25 * width));
            float lobe = smoke ? 0.0 : pow(saturate(dot(n, normalize(normalize(d) + v))), sharp) * (sharp + 2.0) / (power + 2.0);
            // A tube leaves one clean streak, however few of its points are tried.
            float gain;
            vec3 g = lampGlint(lamp, vCameraPoint, seen_, wide, gain), way = normalize(g);
            vec3 glint = share_ > 0.0 ? lampLight(lamp, way, dot(g, g)) * gain * coreGloss(n, v, way, wide, face) : vec3(0.0);
#if ASHEN_PAINT
            e = (e * facingLamp * lampDiffuse * (1.0 - metalness) + glint) / float(max(draws, looks));
#else
            e = mix(e * facingLamp * (lampDiffuse + 2.8 * .055 * lobe * (1.0 - .72 * roughness)), glint, share_) / float(max(draws, looks));
#endif
            if (draws > 0) {
                float share = dot(e, vec3(.3, .5, .2));
                total += share;
                if (share <= 0.0) continue;
                if (dice * total <= share) { dice = saturate(dice * total / share); drawn = e; chance = share; target = i; }
                else dice = saturate((dice * total - share) / max(1e-9, total - share));
                continue;
            }
            direct += e * lampSeen(i, vCameraPoint, facet, turn, 4);
        }
        if (chance > 0.0) direct += drawn * (total / chance) * lampSeen(target, vCameraPoint, facet, turn, 6);
    }
    direct += emission * base + aglow;
    bool water = abs(roughness - .55) < 1e-4 || abs(roughness - .7) < 1e-4; // a mirror nobody called rough or smooth
    vec3 radiance = ambient + direct + sheen + through;
    if (unlit) radiance = base + emission * base + aglow;
    // What is on the picture takes the place of the guess, as far as the lobe is narrow enough to look for it:
    // in metal, at a slant, and in mirrors that lie in no mirror plane.
    float sharp_ = share_ * (1.0 - smoothstep(.5, .85, roughness)) * smoothstep(.06, .14, max(mirrored.r, max(mirrored.g, mirrored.b)));
    float slant = 1.0 - saturate(abs(dot(n, v)));
#if ASHEN_SCREEN
    float coat = pool ? 0.0 : vReflection * (.46 + .54 * slant * slant * slant); // as with traced rays
#else
    float coat = pool ? 0.0 : vReflection * (.20 + .79 * slant * slant);
#endif
    if (!unlit && !originalCore && max(sharp_, coat) > .001) {
        vec3 ideal = reflect(-v, facing), found = mix(around / max(crease, 1e-3), coreOpen(vCameraPoint, ideal), smoothstep(-.04, .04, ideal.z));
#if !ASHEN_SCREEN
        if (seen == 1) found = coreMirror(vCameraPoint, v, facing, water && coat > 0.0 ? 0.0 : roughness, false);
#endif
        radiance += mirrored * sharp_ * (found * mix(1.0, crease, .5) - around);
        radiance = mix(radiance, found, coat);
    }
    if (originalCore) {
        // rc6 materials use a normalized Blinn lobe and a painted grazing sheen.
        vec3 shine6 = mix(vec3(.055),base,metalness) * (1.0-.72*roughness) *
                      pow(max(dot(n,halfDir),0.0),power);
        radiance = view.sunlightAndAmbient.w * sky * base + lit * emitter.energy * nl * (base+shine6*2.8)
                   + metalness * (.08+.28*pow(1.0-saturate(dot(n,v)),3.0))*sky*base;
        water = true;
    }
#if ASHEN_LINEAR
    vec3 rgb = coreGamma(radiance);
#else
    vec3 rgb = pow(1.0 - exp(-max(radiance, vec3(0.0))), vec3(1.0 / 2.2));
#endif
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * length(eyeVector)));
    vec3 reflected = vec3(0.0);
    float mirrorWeight = 0.0;
    if (mirrorMode > 0.0 && pool) {
        float t = view.zenithAndTime.w;
        vec2 across = vec2(px.x, py.x), along = vec2(px.y, py.y);
        float w1 = filteredWave(p.y * 4.3 + p.x * .69 + t * 1.4, along * 4.3 + across * .69, coverage);
        float w2 = filteredWave(p.y * 11.7 - p.x * 1.4 - t * 1.85, along * 11.7 - across * 1.4, coverage);
        if (originalCore) {
            w1 = sin(p.y * 4.3 + p.x * .69 + t * 1.4);
            w2 = sin(p.y * 11.7 - p.x * 1.4 - t * 1.85);
        }
        vec2 uv = gl_FragCoord.xy / view.viewportAndFlags.xy;
        // OpenGL targets are bottom-up, so the vertical ripple has the opposite
        // sign to Metal's top-down version. Both move the image the same way.
        vec2 ripple = vec2(.0018 * (w1 + w2 * .44), (originalCore ? -.0052 : .0052) * (w1 + w2 * .62)) / (1.0 + .025 * length(eyeVector));
        // Splashes and rings that the mesh itself has bend what is seen in it.
        vec3 up = normalize(vNormal);
        if (up.z < .99999) {
            vec3 back = reflect(-v, up);
            vec4 there = view.localCamera * vec4(vCameraPoint + vec3(back.xy, -abs(back.z)) * (.5 * length(eyeVector)), 1.0);
            if (there.w > 0.0) uv = there.xy / there.w * .5 + .5;
        }
        if (water) reflected = textureLod(mirrorMap, clamp(uv + ripple, vec2(.002), vec2(.998)), 0.0).rgb;
        else {
            // A wet or polished floor lies still and blurs what it shows, more so along the view.
            int taps = view.shutter.w > 8.0 ? 6 : view.shutter.w > 2.0 ? 12 : 32;
            float blur = .11 * roughness * roughness;
            for (int k = 0; k < taps; ++k) {
                vec2 u = coreScatter(fragIn.position.xy, view.shutter.z * float(taps) + float(k));
                float a = 6.2831853 * u.y;
                vec2 off = vec2(cos(a) * view.viewportAndFlags.y / view.viewportAndFlags.x, 2.2 * sin(a)) * (blur * sqrt(-log(max(1e-3, 1.0 - u.x))));
                reflected += min(textureLod(mirrorMap, clamp(uv + off, vec2(.002), vec2(.998)), 0.0).rgb, vec3(8.0)) / float(taps);
            }
        }
#if ASHEN_LINEAR
        reflected = coreGamma(reflected);
#endif
        float grazing = 1.0 - abs(dot(n, v));
        mirrorWeight = vReflection * (.20 + .79 * grazing * grazing);
        rgb = mix(rgb, reflected, mirrorWeight);
    }
    float mark = 0.0; // a mask the finishing hook can read, with clean edges
#if ASHEN_SCREEN
    // A hook changes the finished colour, and the later passes have yet to finish
    // it. Run it twice to learn how much of the colour it keeps and what it adds:
    // a replacement keeps none, a tint some and a glow all of it.
    vec3 drawn = rgb, probe = rgb + .04;
    {
        vec3 rgb = probe;
        // ASHEN_SURFACE
        probe = rgb;
    }
#endif
    // ASHEN_SURFACE
    if (clear > 0.0 && coreShuffle(fragIn.position.xy, view.shutter.z) < clear) discard;
    float mask = 1.0 - saturate(mark);
#if ASHEN_SCREEN
    if (mirrorMode < 0.0 || unlit || smoke) {
        // Finished already.
        fragColor = vec4(coreLinear(rgb), mask);
        gAmbient = vec4(0.0, 0.0, 0.0, length(eyeVector));
        gNormal = vec4(n, -1.0);
        gMaterial = gMirror = gHook = gLean = vec4(0.0);
    } else {
        // What metal and mirrors show is still a guess here. compose.frag puts the picture in its place.
        // Shells such as bowls and shades have one normal for both sides. Turn it to whoever looks.
        vec3 lean = (probe - rgb) / .04;
        fragColor = vec4(direct + sheen + through, mask);
        gAmbient = vec4(ambient, length(eyeVector));
        gNormal = vec4(dot(n, facet) < 0.0 ? -n : n, figure ? 1.0 : water && coat > 0.0 ? 0.0 : clamp(roughness, 0.0, 1.0));
        gMaterial = vec4(base, metalness);
        gMirror = pool ? vec4(coreLinear(reflected), mirrorWeight) : vec4(share_, 0.0, 0.0, -coat);
        gHook = vec4(rgb - lean * drawn, 0.0);
        gLean = vec4(lean, crease);
    }
#ifdef ASHEN_COMPACT_HOOKS
    // The R16F targets restore these as alpha through texture swizzles.
    gHook.r = gHook.a;
    gLean.r = gLean.a;
#endif
#elif ASHEN_LINEAR
    fragColor = vec4(coreLinear(rgb), mask);
#else
    fragColor = vec4(rgb, mask);
#endif
}

//// smoke.frag
// Smooth alpha-blended smoke, without the stipple grain of a few subframes. The
// key light and every lamp scatter in it, as far as their shadows let them.
in vec3 vCameraPoint;
in vec3 vNormal;
in vec3 vAlbedo;
in vec3 vFinish;
in float vEmission;
out vec4 fragColor;
#if ASHEN_SCREEN
uniform sampler2D depthMap;
#endif

void main() {
    vec3 p = vCameraPoint + view.cameraOrigin.xyz;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = coreLocalEye() - vCameraPoint;
    float dist = length(eyeVector);
    vec3 v = eyeVector / max(dist, 1e-6);
    float profile = saturate(abs(dot(n, v)));
    float density = .85 + .3 * coreGrain(p * 3.5 + vFinish.z);
    float alpha = clamp(.068 * profile * profile * density, 0.0, .35);
#if ASHEN_SCREEN
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(depthMap, 0));
    float sceneDepth = textureLod(depthMap, uv, 0.0).r;
    if (sceneDepth < 1.0) {
        float sceneDist = length(coreLocalEye() - coreLocalAt(uv, sceneDepth));
        alpha *= smoothstep(0.0, .18, sceneDist - dist);
    }
#endif
    if (alpha < .002) discard;
    CoreEmitter emitter = coreEmitter(vCameraPoint);
    float forward = pow(saturate(dot(-v, emitter.direction)), 4.0);
    vec2 dice = vec2(coreShuffle(gl_FragCoord.xy + 11.0, view.shutter.z), coreShuffle(gl_FragCoord.yx + 23.0, view.shutter.z));
    float open = view.lamp.w > 0.0 ? lampSeen(64, vCameraPoint, vec3(0.0), dice, 4) : corePlainSun(vCameraPoint);
    vec3 glow = (.26 + .22 * forward) * emitter.energy * mix(.24, 1.0, open);
    for (int i = 0; i < int(view.room.x); ++i) {
        CoreLamp lamp = view.lamps[i];
        lamp.from.xyz = view.localLampEnds[2*i].xyz;
        lamp.to.xyz = view.localLampEnds[2*i+1].xyz;
        float far2;
        vec3 d = lampPoint(lamp, vCameraPoint, dice.x, dice.y, far2) - vCameraPoint;
        vec3 e = lampLight(lamp, normalize(d), far2);
        if (max(e.r, max(e.g, e.b)) > .0004) glow += .23 * e * lampSeen(i, vCameraPoint, vec3(0.0), dice, 1);
    }
    vec3 lit = vAlbedo * (.82 * view.sunlightAndAmbient.w + glow + vEmission);
    vec3 rgb = coreGamma(lit);
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * dist));
#if ASHEN_LINEAR
    fragColor = vec4(coreLinear(rgb), alpha);
#else
    fragColor = vec4(rgb, alpha);
#endif
}

//// upscale.frag
// Edge-adaptive Lanczos-2 spatial upscaler with neighborhood anti-ringing clamp
// and mild contrast-adaptive sharpening in linear HDR light.
in vec2 ndc;
out vec4 fragColor;
uniform sampler2D coreImage;

float lanczos2(float x) {
    x = abs(x);
    if (x < 1e-5) return 1.0;
    if (x >= 2.0) return 0.0;
    float px = 3.14159265 * x;
    return (sin(px) * sin(px * .5)) / (px * px * .5);
}

void main() {
    vec2 uv = ndc * .5 + .5;
    vec2 size = vec2(textureSize(coreImage, 0));
    ivec2 limit = ivec2(size) - 1;
    vec2 pos = uv * size - .5;
    ivec2 base = ivec2(floor(pos));
    vec2 f = pos - vec2(base);
    vec4 lo = vec4(1e9);
    vec4 hi = vec4(-1e9);
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int j = -1; j <= 2; ++j) {
        float wy = lanczos2(float(j) - f.y);
        for (int i = -1; i <= 2; ++i) {
            float w = lanczos2(float(i) - f.x) * wy;
            ivec2 q = clamp(base + ivec2(i, j), ivec2(0), limit);
            vec4 c = texelFetch(coreImage, q, 0);
            sum += c * w;
            wsum += w;
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                lo = min(lo, c);
                hi = max(hi, c);
            }
        }
    }
    vec4 sharp = clamp(sum / max(wsum, 1e-5), lo, hi);
    // Mild contrast-adaptive sharpening without dark halos.
    vec4 avg = .25 * (lo + hi + 2.0 * sharp);
    vec4 detail = clamp(sharp - avg, -(sharp * .18), sharp * .18);
    fragColor = vec4(max((sharp + detail * .18).rgb, vec3(0.0)), saturate(sharp.a));
}

//// thick.frag
// How much glass lies on the straight way through a pixel. Every face adds its distance, those
// that look at the eye with the opposite sign.
in vec3 vCameraPoint;
in vec3 vNormal;
out vec2 thick;
uniform sampler2D depthMap;
void main() {
    vec3 way = vCameraPoint - coreLocalEye();
    float distanceToFace = length(way);
    float opaque = texelFetch(depthMap, ivec2(gl_FragCoord.xy), 0).r;
    if (gl_FragCoord.z >= opaque) discard;
    if (opaque < 1.0) {
        // Measure from the opaque surface. Paired faces still subtract as
        // usual, and a glass volume cut by that surface ends exactly there.
        vec2 uv = gl_FragCoord.xy / vec2(textureSize(depthMap, 0));
        distanceToFace -= length(coreLocalAt(uv, opaque) - coreLocalEye());
    }
    thick = vec2(dot(way, vNormal) < 0.0 ? -distanceToFace : distanceToFace, 1.0);
}

//// ao.frag
// Ambient occlusion: how much of the sky above each point nearby geometry hides.
// Each subframe turns the sample pattern, so the running mean smooths the noise.
layout(location = 0) out vec4 fragColor;
#if !ASHEN_RAY
layout(location = 1) out vec4 contactShade; // how much of the key light gets past what stands close
#endif
uniform sampler2D depthMap;
uniform sampler2D normalMap;

float coreAoHash(vec2 pixel, float salt) {
    return studioHash(vec3(pixel, salt + 17.0 * view.shutter.z));
}

void main() {
#if !ASHEN_RAY
    contactShade = vec4(1.0);
#endif
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = vec4(1.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    float distance = length(view.eyeAndPlane.xyz - p);
    // Keep the sampling footprint proportional at close range. A fixed
    // minimum reaches across unrelated surfaces in miniature scenes.
    float radius = min(.035 * distance, 1.6);
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    float spin = 6.2831853 * coreAoHash(vec2(g), 0.0);
    float hidden = 0.0;
    const int TAPS = 12;
    for (int i = 0; i < TAPS; ++i) {
        // Cosine-weighted directions on a spiral, scaled toward the centre.
        float u = (float(i) + coreAoHash(vec2(g), float(i) + 1.0)) / float(TAPS);
        float a = spin + float(i) * 2.3999632;
        float r = sqrt(u);
        vec3 d = t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - u));
        float scale = mix(.15, 1.0, fract(u * 7.31 + .5));
        vec3 q = p + n * (.02 * radius) + d * radius * scale;
        vec4 clip = view.localCamera * vec4(q - view.cameraOrigin.xyz, 1.0);
        if (clip.w <= 0.0) continue;
        vec3 ndc = clip.xyz / clip.w;
        vec2 suv = ndc.xy * .5 + .5;
        if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) continue;
        // Nearest depth belongs to the pixel center. Reconstruct there
        // so a tilted floor cannot occlude itself between pixel centers.
        ivec2 pixel = min(ivec2(suv * size), ivec2(size) - 1);
        float scene = texelFetch(depthMap, pixel, 0).r;
        if (scene >= 1.0) continue;
        vec3 s = coreWorldAt((vec2(pixel) + .5) / size, scene);
        if (dot(s - p, n) <= .012 * radius) continue;
        float sampleDistance = length(view.eyeAndPlane.xyz - q);
        float sceneDistance = length(view.eyeAndPlane.xyz - s);
        float gap = sampleDistance - sceneDistance;
        // Count it when something sits in front of the sample, nearby.
        hidden += step(.012 * radius, gap) * (1.0 - smoothstep(radius * .5, radius * 1.6, gap));
    }
    float open = 1.0 - hidden / float(TAPS);
    fragColor = vec4(vec3(pow(open, 1.8)), 1.0);
#if !ASHEN_RAY
    // Screen-space contact shadow ray march toward the key emitter.
    float contact = 1.0;
    if (view.viewportAndFlags.z > 0.0) {
        vec3 o = view.cameraOrigin.xyz;
        CoreEmitter emitter = coreEmitter(p - o);
        float nl = dot(n, emitter.direction);
        if (nl > 0.02) {
            float reach = clamp(.12 * distance, .06, .65);
            float stride = reach / 12.0;
            float jitter = coreShuffle(vec2(g), 57.0 + view.shutter.z * 5.0);
            float blocked = 0.0;
            float thick = max(stride * 2.5, .04 + .12 * reach);
            for (int i = 0; i < 12; ++i) {
                float along = stride * (float(i) + .5 + .5 * jitter);
                vec3 q = p + n * (.004 * distance + .004) + emitter.direction * along;
                vec4 clip = view.localCamera * vec4(q - o, 1.0);
                if (clip.w <= 0.0) break;
                vec2 suv = clip.xy / clip.w * .5 + .5;
                if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) break;
                float scene = textureLod(depthMap, suv, 0.0).r;
                if (scene >= 1.0) continue;
                float gap = length(view.eyeAndPlane.xyz - q) - length(view.eyeAndPlane.xyz - coreWorldAt(suv, scene));
                if (gap > .0008 * distance + .002 && gap < thick) {
                    blocked = 1.0 - along / reach;
                    break;
                }
            }
            contact = 1.0 - .85 * blocked * smoothstep(.02, .18, nl);
        }
    }
    contactShade = vec4(contact);
#endif
}

//// light.frag
// Direct plus sky light, with a mip chain so rough reflections and bounce light
// can read a blurred copy instead of averaging noisy rays.
out vec4 fragColor;
uniform sampler2D directMap;
uniform sampler2D ambientMap;
uniform sampler2D depthMap;
uniform sampler2D normalMap;
uniform sampler2D materialMap;
uniform sampler2D occlusionMap;
uniform sampler2D bounceMap;
uniform int useIndirect; // 1: with what the first bounce brought, for a second one
void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(directMap, g, 0).rgb + texelFetch(ambientMap, g, 0).rgb;
    if (useIndirect == 1 && texelFetch(depthMap, g, 0).r < 1.0 && texelFetch(normalMap, g, 0).w >= 0.0) {
        vec4 material = texelFetch(materialMap, g, 0);
        c += material.rgb * (1.0 - material.a) * texelFetch(bounceMap, g, 0).rgb * texelFetch(occlusionMap, g, 0).r;
    }
    // Keep single bright pixels from dominating the blurred levels.
    float peak = max(c.r, max(c.g, c.b));
    fragColor = vec4(c * min(1.0, 6.0 / max(peak, 1e-4)), 1.0);
}

//// thickness
uniform sampler2D thickMap; // metres of glass on the straight way through a pixel, and the faces on it

//// trace
// Shared screen-space ray march for reflections and bounce light.
uniform sampler2D depthMap;
uniform sampler2D litMap;

float coreTraceHash(vec2 pixel, float salt) {
    return studioHash(vec3(pixel * 1.37, salt + 29.0 * view.shutter.z));
}

// Outgoing reflection and bounce rays stay above their starting plane.
// Test the actual depth pixel center so a tilted floor cannot hit itself.
// The origin is in local coordinates.
bool coreAbovePlane(vec2 uv, vec3 origin, vec3 normal) {
    if (normal == vec3(0.0)) return true;
    ivec2 size = textureSize(depthMap, 0);
    ivec2 pixel = min(ivec2(uv * vec2(size)), size - 1);
    float depth = texelFetch(depthMap, pixel, 0).r;
    if (depth >= 1.0) return false;
    vec2 sampleAt = vec2(pixel) + .5;
    if (gl_NumSamples > 1) {
        // Film resolves depth from a covered sample within the pixel.
        // Require even the lowest corner along the normal to clear the plane.
        vec2 slope = vec2(dot(view.inverseCamera[0].xyz, normal), dot(view.inverseCamera[1].xyz, normal));
        sampleAt -= .5 * sign(slope);
    }
    vec3 point = coreLocalAt(sampleAt / vec2(size), depth);
    return dot(point - origin, normal) > 0.0;
}

float coreGap(vec3 q, out vec2 uv, out bool inside) {
    // Positive when q lies behind the visible surface at its pixel.
    vec4 clip = view.localCamera * vec4(q, 1.0);
    inside = clip.w > 0.0;
    uv = clip.xy / max(clip.w, 1e-6) * .5 + .5;
    inside = inside && all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
    if (!inside) return -1.0;
    float depth = textureLod(depthMap, uv, 0.0).r;
    if (depth >= 1.0) return -1e9;
    return length(coreLocalEye() - q) - length(coreLocalEye() - coreLocalAt(uv, depth));
}

// March from p along d for up to reach metres. Returns the hit uv and a weight.
vec3 coreTrace(vec3 p, vec3 d, float reach, int steps, float jitter, vec3 normal) {
    // March in local coordinates so short steps survive at large offsets.
    p -= view.cameraOrigin.xyz;
    vec3 origin = p;
    float away = length(coreLocalEye() - p);
    // Below four metres, shrink the 5 cm allowance with the scene.
    float tolerance = .05 * min(1.0, .25 * away);
    // A long ray starts with the steps of a short one, three times as long as
    // the view is far, and lengthens them on its way.
    float grow = max(1.0, reach / (3.0 * away));
    float lastAlong = 0.0;
    float lastGap = 0.0;
    for (int i = 0; i < 96; ++i) {
        if (i >= steps) break;
        float part = (float(i) + jitter) * (1.0 + float(i) * .045) / float(steps);
        float along = reach * part * mix(1.0 / grow, 1.0, min(part, 1.0));
        if (along > reach) break;
        vec2 uv;
        bool inside;
        float gap = coreGap(p + d * along, uv, inside);
        if (!inside) break;
        // A positive gap can persist for many steps behind a foreground
        // object. Only a front-to-back crossing can hit its visible face.
        // If depth jumps away, look for a narrow opening before a
        // second wall. Follow the larger gap drop until we find open space.
        if (gap > 0.0 && lastGap > 0.0 && lastGap - gap > along - lastAlong) {
            float lo = lastAlong, hi = along, left = lastGap, right = gap;
            for (int k = 0; k < 3; ++k) {
                float mid = (lo + hi) * .5;
                vec2 unused;
                bool valid;
                float middle = coreGap(p + d * mid, unused, valid);
                if (middle <= 0.0) {
                    lastAlong = mid;
                    lastGap = middle;
                    break;
                }
                if (left - middle > middle - right) { hi = mid; right = middle; }
                else { lo = mid; left = middle; }
            }
        }
        bool crossing = gap > 0.0 && lastGap <= 0.0;
        lastGap = gap;
        if (crossing) {
            // Keep the gap and UV at the positive end as the interval shrinks.
            float a = lastAlong, b = along;
            for (int k = 0; k < 6; ++k) {
                float m = (a + b) * .5;
                vec2 muv;
                bool min_;
                float middle = coreGap(p + d * m, muv, min_);
                if (middle > 0.0) {
                    b = m;
                    gap = middle;
                    uv = muv;
                } else a = m;
            }
            // Reject a crossing far behind the surface: the ray passed behind it.
            if (gap < tolerance + b * .03 + (b - a) * 2.0 && coreAbovePlane(uv, origin, normal)) {
                vec2 edge = min(uv, 1.0 - uv);
                float fade = smoothstep(0.0, .06, min(edge.x, edge.y)) * (1.0 - smoothstep(.7 * reach, reach, b));
                return vec3(uv, fade);
            }
        }
        lastAlong = along;
    }
    return vec3(0.0);
}

vec3 coreTrace(vec3 p, vec3 d, float reach, int steps, float jitter) {
    return coreTrace(p, d, reach, steps, jitter, vec3(0.0));
}

vec3 coreLight(vec2 uv, float lod) {
    // Direct light plus the sky light at the hit, blurred by lod.
    return textureLod(litMap, uv, lod).rgb;
}

//// ground
// What metal, mirrors and glass see in the picture that was drawn before them.
vec3 coreTaken(vec2 uv, float lod) {
    vec3 c = textureLod(litMap, uv, lod).rgb;
#if ASHEN_LINEAR
    return min(c, vec3(8.0));
#else
    return -log(1.0 - pow(clamp(c, 0.0, .998), vec3(2.2)));
#endif
}

// What a ray that leaves the picture downwards meets: ground like the nearest the picture shows.
// Where the picture looks down on nothing, as in space, there is none and the ray sees what is `open`.
vec3 coreGround(vec3 dir, float rough, vec3 open) {
    vec2 low = vec2(gl_FragCoord.x / view.viewportAndFlags.x, .04);
    if (textureLod(depthMap, low, 0.0).r < 1.0) return coreTaken(low, max(0.0, log2(view.viewportAndFlags.y) - 4.0));
    return normalize(coreLocalAt(low, 1.0) - coreLocalEye()).z < -.04 ? open : coreAround(dir, rough);
}

//// looking
// Keep positions relative to cameraOrigin until a ray is traced from them in the world.
vec3 coreMissed(vec3 p, vec3 dir, float rough) {
    vec3 open = coreOpen(p, dir);
    return mix(coreGround(dir, rough, open), open, smoothstep(-.04, .04, dir.z));
}

vec3 coreMirror(vec3 p, vec3 v, vec3 facing, float rough, bool inGlass) {
    int rays = view.shutter.w > 12.0 ? 1 : view.shutter.w > 6.0 ? 2 : view.shutter.w > 1.0 ? 4 : 8;
    vec2 pixel = vec2(gl_FragCoord.x, view.viewportAndFlags.y - gl_FragCoord.y), size = vec2(textureSize(litMap, 0));
    vec3 t = brushAxis(facing), b = cross(facing, t);
    float far = length(coreLocalEye() - p), lobe = max(rough * rough * rough * rough, 2e-5);
    vec3 sum = vec3(0.0);
    // Express the biased mirror point in the same local frame as the depth lookup.
    vec3 origin = coreLocalEye() - v * far + facing * (.004 * far);
    for (int k = 0; k < rays; ++k) {
        float at = view.shutter.z * float(rays) + float(k);
        vec2 two = coreScatter(pixel + 3.0, at);
        float high = sqrt((1.0 - .96 * two.x) / (1.0 + (lobe - 1.0) * .96 * two.x)), low = sqrt(max(0.0, 1.0 - high * high));
        vec3 dir = reflect(-v, facing * high + low * (cos(6.2831853 * two.y) * t + sin(6.2831853 * two.y) * b));
        if (dot(dir, facing) <= 0.0) continue;
        vec3 hit = coreTrace(view.cameraOrigin.xyz + (p + facing * (.004 * far)), dir, 8.0 * far, 64, coreShuffle(pixel + 71.0, at));
        // The few rays of one sample lean on a blurred copy of the picture.
        float lod = log2(max(1.0, .35 * sqrt(lobe) * length(hit.xy * size - gl_FragCoord.xy)));
        if (hit.z > 0.0 && !inGlass && !coreAbovePlane(hit.xy, origin, facing)) hit.z = 0.0;
        // For an internal reflection, the bottom of the opaque picture
        // can be the very wall beyond the exit. Do not sample it as ground.
        vec3 missed = inGlass ? coreAround(dir, rough) : coreMissed(p, dir, rough);
        sum += mix(missed, coreTaken(hit.xy, lod), hit.z);
    }
    return sum / float(rays);
}

// Nearest opaque depth in 8x8 and 64x64 tiles, captured before glass.
uniform sampler2D nearTiles;
uniform sampler2D wideTiles;

bool coreOccluded(sampler2D tiles, ivec2 lo, ivec2 hi, float entry) {
    // Gather adjacent pairs, overlapping the last pair on odd spans.
    vec2 size = vec2(textureSize(tiles, 0));
    for (int y = lo.y; y <= hi.y; y += 2)
        for (int x = lo.x; x <= hi.x; x += 2) {
            vec2 at = vec2(min(ivec2(x,y) + 1, hi)) / size;
            vec4 z = textureGather(tiles, at);
            // A singleton uses only the right column or top row of the gather.
            if (lo.x == hi.x) z = z.yyzz;
            if (lo.y == hi.y) z = z.xxyy;
            if (any(lessThan(z, vec4(entry)))) return true;
        }
    return false;
}

// A nearer opaque surface cannot be seen through glass. Check the four
// bilinear taps and the whole footprint of a blurred mip.
bool coreBlocked(vec2 uv, float entry) {
    return any(lessThan(textureGather(depthMap, uv), vec4(entry)));
}

float coreTransmissionLod(vec2 uv, float entry, float lod) {
    if (coreBlocked(uv, entry)) return -1.0;
    // A mip texel covers 2^level original pixels plus the remainders
    // from odd reductions. The two bilinear neighbours at the coarser
    // level also cover the finer trilinear taps. Narrow the blur only
    // until its entire footprint clears the foreground.
    ivec2 size = textureSize(depthMap, 0);
    while (lod > 0.0) {
        int level = int(ceil(lod));
        int span = 1 << level;
        ivec2 taps = ivec2(floor(uv * vec2(max(size >> level, 1)) - .5));
        ivec2 lo = max(taps * span, 0);
        ivec2 hi = min((taps + 2) * span + (size & (span - 1)), size) - 1;
        bool blocked = level > 4 ? coreOccluded(wideTiles, lo >> 6, hi >> 6, entry)
                                 : coreOccluded(nearTiles, lo >> 3, hi >> 3, entry);
        if (!blocked) break;
        lod = float(level - 1);
    }
    return lod;
}

// The opaque picture can contain an object in front of the glass.
// If it covers the projected ray, use the unobstructed pixel at the entry.
vec3 coreTransmitted(vec2 uv, float lod) {
    lod = coreTransmissionLod(uv, gl_FragCoord.z, lod);
    if (lod < 0.0)
        return coreTaken(gl_FragCoord.xy / view.viewportAndFlags.xy, 0.0);
    return coreTaken(uv, lod);
}

// Look through glass. A solid bends light like a ball as round as the glass is here, or like a
// pane where it is flat. The walls of a vessel hardly bend it and only take their share.
vec3 coreThrough(vec3 p, vec3 v, vec3 dir, vec3 facing, vec3 tint, float wall, bool backFace, float rough, float curve) {
    float slant = saturate(dot(v, facing)), inside = max(.12, abs(dot(dir, facing))), far = length(coreLocalEye() - p);
    vec2 thick = texelFetch(thickMap, ivec2(gl_FragCoord.xy), 0).rg;
    bool hollow = wall > 0.0 || thick.g > 3.5;
    float fresnel = .04 + .96 * pow(1.0 - slant, 5.0), path = wall > 0.0 ? 2.0 * wall / inside : max(thick.r, 0.0), ball = 2.0 * inside / max(curve, 1e-6);
    vec3 at = p, way = -v;
    // A curved exit only exists when both faces are visible. If a wall
    // cuts the solid, keep the measured path to the wall.
    if (!hollow && thick.g == 2.0 && ball < 4.0 * path) {
        path = ball;
        vec3 bent = refract(dir, normalize(facing - dir * path * curve), 1.5); // out on the far side of the ball
        if (dot(bent, bent) > .1) way = bent;
    }
    bool exiting = backFace && !hollow && thick.g == 1.0;
    vec3 reflected = coreMirror(p, v, facing, rough, exiting);
    if (exiting) {
        path = far;
        way = refract(-v, facing, 1.5);
        if (dot(way, way) < .1) return glassFilter(tint, path) * reflected;
    } else if (!hollow) at += dir * path;
    vec3 hit = coreTrace(view.cameraOrigin.xyz + (at + way * (.002 * far)), way, 8.0 * far, 64, coreShuffle(gl_FragCoord.yx + 9.0, view.shutter.z));
    vec3 behind = coreMissed(at, way, rough);
    vec4 clip = view.localCamera * vec4(at + way * 1000.0 * far, 1.0);
    vec2 uv = clip.xy / max(clip.w, 1e-6) * .5 + .5, edge = min(uv, 1.0 - uv);
    float lod = .7 * rough * log2(view.viewportAndFlags.y);
    // Far off along the ray lies what the picture shows there.
    if (clip.w > 0.0) {
        float weight = smoothstep(0.0, .06, min(edge.x, edge.y));
        if (exiting && weight < 1.0 && hit.z < 1.0) {
            // Continue a broad opaque backdrop to the edge where the
            // projected ray leaves the frame. Check just inside as well
            // so a thin object at the border does not fill the missing view.
            vec2 start = gl_FragCoord.xy / view.viewportAndFlags.xy;
            vec2 delta = uv - start;
            vec2 room = mix(start, 1.0 - start, greaterThan(delta, vec2(0.0)));
            vec2 travel = room / max(abs(delta), vec2(1e-6));
            // Sample inside the trace fade band to skip the outermost sliver.
            vec2 sampleUV = clamp(start + delta * min(1.0, min(travel.x, travel.y)), .06, .94);
            float outer = textureLod(depthMap, sampleUV, 0.0).r;
            vec2 inset = clamp(sampleUV, .12, .88);
            float inner = textureLod(depthMap, inset, 0.0).r;
            if (min(inner, outer) > gl_FragCoord.z && max(inner, outer) < 1.0) {
                // A stripe on the wall itself can share its depth.
                vec3 a = coreTaken(sampleUV, 0.0), b = coreTaken(inset, 0.0);
                float contrast = length(a - b) / max(.01, length(a + b));
                float change = abs(inner - outer) / (1.0 - outer);
                float trust = 1.0 - smoothstep(.05, .2, max(change, contrast));
                uv = mix(clamp(uv, 0.0, 1.0), sampleUV, trust);
                weight = mix(weight, 1.0, trust);
            }
        }
        behind = mix(behind, coreTransmitted(clamp(uv, 0.0, 1.0), lod), weight);
    }
    if (hit.z > 0.0) behind = mix(behind, coreTransmitted(hit.xy, lod), hit.z);
    vec3 filterColor = glassFilter(tint, path);
    if (exiting) return filterColor * mix(behind, reflected, coreExitFresnel(slant));
    return mix(behind * filterColor * pow(1.0 - fresnel, hollow ? 3.0 : 1.0), reflected, fresnel);
}

//// ssr.frag
// Reflections of what is on screen. Rough surfaces jitter the mirror direction,
// so the running mean of the subframes blurs them.
out vec4 fragColor;
uniform sampler2D normalMap;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0 || normal.w > .75) { fragColor = vec4(0.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    vec3 v = normalize(view.eyeAndPlane.xyz - p);
    float rough = normal.w;
    // GGX-shaped spread around the mirror direction, long along the view on a floor.
    // The few rays of one frame lean on a wider level of the light mip chain.
    float a = rough * rough;
    float u1 = coreTraceHash(vec2(g), 1.0), u2 = coreTraceHash(vec2(g), 2.0);
#if ASHEN_RAY
    u1 = (view.shutter.z + u1) / view.shutter.w;
    a = .5 * rough * rough;
#endif
    float cosT = sqrt((1.0 - .96 * u1) / (1.0 + (a * a - 1.0) * .96 * u1));
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    vec3 h = normalize(t * (sinT * cos(6.2831853 * u2)) + b * (sinT * sin(6.2831853 * u2)) + n * cosT);
    vec3 r = reflect(-v, h);
#if ASHEN_RAY
    if (dot(r, n) <= 0.0) r = reflect(-v, n);
    fragColor = vec4(transport(p + n * .0006, r, false, vec2(u1, u2), vec4(-1.0)), 1.0);
#else
    if (dot(r, n) <= 0.0) r = reflect(-v, n);
    float distance = length(view.eyeAndPlane.xyz - p);
    // Far enough for the floor before a low camera to meet what stands at the back.
    float reach = min(distance * 24.0, 80.0);
    vec3 hit = coreTrace(p + n * (.004 * distance), r, reach, 64, coreTraceHash(vec2(g), 3.0), n);
    if (hit.z <= 0.0) { fragColor = vec4(0.0); return; }
    float travel = length((hit.xy - uv) * size);
    float lod = log2(max(1.0, rough * rough * travel * .9));
    fragColor = vec4(coreLight(hit.xy, lod) * hit.z, hit.z);
#endif
}

//// gi.frag
// Light from all around: what leaves nearby lit surfaces, and the sky past them.
out vec4 fragColor;
uniform sampler2D normalMap;
uniform sampler2D materialMap;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = vec4(0.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    float distance = length(view.eyeAndPlane.xyz - p);
    // Keep the bounce neighbourhood proportional in close-ups.
    float reach = min(distance * .25, 8.0);
    int rays = int(max(1.0, view.weather.z));
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 64; ++i) {
        if (i >= rays) break;
        float u1 = (float(i) + coreTraceHash(vec2(g), 11.0)) / float(rays);
        float u2 = fract(coreTraceHash(vec2(g), 47.0) + float(i) * .61803399);
        float r = sqrt(u1), a = 6.2831853 * u2;
        vec3 d = t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - u1));
#if ASHEN_RAY
        sum += transport(p + n * .0006, d, true, vec2(u1, u2), vec4(-1.0));
#else
        vec3 hit = coreTrace(p + n * (.006 * distance), d, reach, 20, coreTraceHash(vec2(g), 83.0 + float(i)), n);
        vec3 open = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(d.z), .58));
        // Metal sends light one way, so little of it comes from there.
        vec3 lit = hit.z > 0.0 ? coreLight(hit.xy, 2.0) * (1.0 - .82 * textureLod(materialMap, hit.xy, 0.0).a) : vec3(0.0);
        sum += mix(coreLinear(open) * view.sunlightAndAmbient.w, lit, hit.z);
#endif
    }
    fragColor = vec4(sum / float(rays), 1.0);
}

//// denoise.frag
// Edge-stopping 2-pass a-trous wavelet filter using G-buffer eye distance and normals.
// mode 0 = AO, mode 1 = SSR (roughness-adaptive), mode 2 = diffuse GI.
out vec4 fragColor;
uniform sampler2D sourceMap;
uniform sampler2D depthMap;
uniform sampler2D normalMap;
uniform int stepSize;
uniform int mode;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    ivec2 limit = textureSize(sourceMap, 0) - 1;
    vec4 center = texelFetch(sourceMap, g, 0);
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = center; return; }
    // Keep mirror reflections razor sharp.
    if (mode == 1 && normal.w < .05) { fragColor = center; return; }
    vec3 n = normalize(normal.xyz);
    vec2 size = vec2(limit+1);
    float here = length(view.eyeAndPlane.xyz-coreWorldAt((vec2(g)+.5)/size,depth));
    float distSigma = .02 * here + .02;
    float normalPower = mode == 1 ? 16.0 : 12.0;
    float spread = mode == 1 ? mix(.25, 1.0, smoothstep(.05, .45, normal.w)) : 1.0;
    const float k[3] = float[3](.25, .5, .25);
    vec4 sum = vec4(0.0);
    float weight = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 q = clamp(g + ivec2(i, j) * stepSize, ivec2(0), limit);
            float d = texelFetch(depthMap, q, 0).r;
            if (d >= 1.0) continue;
            vec4 qn = texelFetch(normalMap, q, 0);
            if (qn.w < 0.0) continue;
            float there = length(view.eyeAndPlane.xyz-coreWorldAt((vec2(q)+.5)/size,d));
            float w = k[i + 1] * k[j + 1]
                    * pow(max(dot(normalize(qn.xyz), n), 0.0), normalPower)
                    * exp(-abs(there - here) / distSigma);
            if (mode == 1 && (i != 0 || j != 0)) w *= spread;
            sum += texelFetch(sourceMap, q, 0) * w;
            weight += w;
        }
    }
    fragColor = weight > 0.0 ? sum / weight : center;
    // Preserve contact occlusion in creases narrower than the filter footprint.
    if (mode == 0) fragColor.r = min(fragColor.r, center.r);
}

//// compose.frag
// Puts the screen-space light together, then fog and the planar water mirror.
out vec4 fragColor;
uniform sampler2D directMap;
uniform sampler2D ambientMap;
uniform sampler2D normalMap;
uniform sampler2D materialMap;
uniform sampler2D mirrorMap;
uniform sampler2D occlusionMap;
#if !ASHEN_RAY
uniform sampler2D contactMap;
#endif
uniform sampler2D reflectionMap;
uniform sampler2D bounceMap;
#if !ASHEN_RAY
uniform sampler2D skyMap;
#endif
uniform sampler2D hookMap;
uniform sampler2D leanMap;

#if !ASHEN_RAY
vec3 coreSkyReflection(vec3 r, float rough) {
    vec2 uv = vec2(atan(r.y, r.x) / 6.2831853 + .5, asin(clamp(r.z, -1.0, 1.0)) / 3.1415927 + .5);
    // The lobe of the mirror takes in this many of the sky's texels.
    float across = 4.0 * rough * rough * float(textureSize(skyMap, 0).x) / 6.2831853;
    return textureLod(skyMap, uv, log2(max(1.0, across))).rgb;
}
#endif

// The area light in a mirror, wider and dimmer the rougher it is.
vec3 coreDisc(vec3 p, vec3 r, float rough) {
    vec3 to = view.localArea.xyz - p;
    float along = dot(to, r), radius = view.lamp.w;
    if (radius <= 0.0 || along <= 0.0) return vec3(0.0);
    float wide = radius + along * rough * rough, share = radius / wide;
    return view.sunlightAndAmbient.xyz * (view.directionAndPower.w / max(.02, radius * radius) * share * share *
           (1.0 - smoothstep(.86 * share * share, 1.0, length(to - r * along) / wide)));
}

// A small depth- and normal-aware blur keeps the noisy terms on their own surfaces.
#if ASHEN_FILTER
uniform float denoiseStrength;
const int REACH = 3;
#else
const int REACH = 2;
#endif
// Occlusion, bounce and reflections share the same 5x5 footprint. A clear mirror hardly blurs.
vec2 coreHidden(ivec2 at) {
#if ASHEN_RAY
    return vec2(texelFetch(occlusionMap, at, 0).r, 1.0);
#else
    return vec2(texelFetch(occlusionMap, at, 0).r, texelFetch(contactMap, at, 0).r);
#endif
}

void coreSmooth(ivec2 g, float depth, vec3 n, bool indirect, float rough,
                out vec2 open, out vec3 bounce, out vec4 seen) {
    open = vec2(1.0);
    bounce = vec3(0.0);
    seen = vec4(0.0);
    ivec2 limit = textureSize(depthMap, 0) - 1;
    bool glossy = rough <= .75;
    vec2 occlusion = vec2(0.0);
    float weight = 0.0, shared = 0.0, sharp = 3.0 * (1.0 - smoothstep(0.0, .12, rough));
    float here = length(view.eyeAndPlane.xyz - coreWorldAt((vec2(g) + .5) / vec2(limit + 1), depth));
    float depthWidth = .02 * here + .02 * min(1.0, .25 * here);
    for (int j = -REACH; j <= REACH; ++j) {
        for (int i = -REACH; i <= REACH; ++i) {
            ivec2 q = clamp(g + ivec2(i, j), ivec2(0), limit);
            float d = texelFetch(depthMap, q, 0).r;
            if (d >= 1.0) continue;
            vec3 m = texelFetch(normalMap, q, 0).xyz;
            float there = length(view.eyeAndPlane.xyz - coreWorldAt((vec2(q) + .5) / vec2(limit + 1), d));
            float w = pow(max(dot(m, n), 0.0), 8.0) * exp(-abs(there - here) / depthWidth);
#if ASHEN_FILTER
            // At grazing angles a floor spans several depths in one pixel.
            // Distance to its tangent plane stays small along the surface.
            float apart = abs(dot(n, coreLocalAt((vec2(q) + .5) / vec2(limit + 1), d) - coreLocalAt((vec2(g) + .5) / vec2(limit + 1), depth)));
            float roughDelta = abs(texelFetch(normalMap, q, 0).w - rough);
            float aligned = pow(saturate(dot(m, n)), 16.0) * exp(-apart / (.0015 * here + .001) - .09 * float(i * i + j * j) - 6.0 * roughDelta);
            w = mix(max(abs(i), abs(j)) > 2 ? 0.0 : w, aligned, denoiseStrength);
#endif
            occlusion += coreHidden(q) * w;
            if (indirect) bounce += texelFetch(bounceMap, q, 0).rgb * w;
            weight += w;
            if (glossy) {
                w *= exp(-sharp * float(i * i + j * j));
                seen += texelFetch(reflectionMap, q, 0) * w;
                shared += w;
            }
        }
    }
    open = weight > 0.0 ? occlusion / weight : coreHidden(g);
    if (indirect) bounce = weight > 0.0 ? bounce / weight : texelFetch(bounceMap, g, 0).rgb;
    if (glossy) seen = shared > 0.0 ? seen / shared : texelFetch(reflectionMap, g, 0);
}

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec4 drawn = texelFetch(directMap, g, 0);
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = drawn; return; }
    vec4 ambient = texelFetch(ambientMap, g, 0);
    vec4 material = texelFetch(materialMap, g, 0);
    vec4 mirror = texelFetch(mirrorMap, g, 0);
    vec4 lean = texelFetch(leanMap, g, 0); // what the shot's hook keeps of the colour, crease
    vec3 n = normalize(normal.xyz);
    vec2 size = vec2(textureSize(depthMap, 0));
    vec3 p = coreLocalAt((vec2(g) + .5) / size, depth);
    vec3 v = normalize(coreLocalEye() - p);
    vec3 base = material.rgb;
    float metal = material.a, rough = normal.w;
    vec2 shaded; // from all around, and from the light by what stands close
    vec3 bounce;
    vec4 seen;
    bool indirect = view.finish.w >= 2.0; // 1 reflections, 2 reflections and bounce light
    coreSmooth(g, depth, n, indirect, rough, shaded, bounce, seen);
    float open = shaded.r;
    // Where a ray hits nothing on screen it meets the sky around the scene, or the ground.
    vec3 r = reflect(-v, n), sky = coreSkyReflection(r, rough);
    float level = .04 + .9 * rough * rough, cosine = abs(dot(n, v));
    vec3 missed = mix(coreGround(r, rough, sky), sky, smoothstep(-level, level, r.z));
    vec3 hit = seen.a > 0.0 ? seen.rgb / seen.a : vec3(0.0), found = mix(missed + coreDisc(p, r, rough), hit, seen.a);
    // Metal has no colour of its own but this, and models have a faint coat. It takes the place of the guess the surface was drawn with.
    float share = mirror.a > 0.0 ? metal : mirror.r;
    vec3 mirrored = share * coreMirrored(mix(vec3(.04), base, metal), rough, cosine), guess = mirrored * coreAround(r, rough) * lean.a;
    // A contact shadow takes the light away, not what the surface mirrors.
    vec3 color = min(guess, drawn.rgb) + max(drawn.rgb - guess, vec3(0.0)) * shaded.g + ambient.rgb * open;
    // Replace the constant ambient fill with collected light and a small sky floor.
    if (indirect) color += (base * (1.0 - metal) * bounce - .82 * ambient.rgb) * open;
    if (share > 0.0) color += (1.0 - smoothstep(.5, .85, rough)) * (mirrored * found * mix(1.0, lean.a, .5) - guess);
    // A mirror shows only what it mirrors.
    color = mix(color, found, max(0.0, -mirror.a));
    // Fog and the planar water mirror, as the standard pass applies them.
    vec3 rgb = coreGamma(color);
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * ambient.a));
    rgb = mix(rgb, coreGamma(mirror.rgb), max(0.0, mirror.a));
    fragColor = vec4(coreLinear(lean.rgb * rgb + texelFetch(hookMap, g, 0).rgb), drawn.a);
}

//// air.frag
uniform float tubeStride;
// Dust in the air shows the light on its way: beams under a lamp, shafts of sun past
// a window frame. Each sample looks at one place on the way for every light. The
// places move along through the exposure and add up to the whole beam.
out vec4 fragColor;
#if ASHEN_MANY
uniform sampler2DMS depthMap;
uniform int coverage_; // samples a pixel
#else
uniform sampler2D depthMap;
#endif
uniform sampler2D litMap; // the picture so far
void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = view.viewportAndFlags.xy, at = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
    float thick = .03 * view.room.y;
    int looks = view.shutter.w > 8.0 ? 1 : view.shutter.w > 2.0 ? 4 : 16;
    float reach = sunAcross();
    vec3 sum = vec3(0.0);
    for (int k = 0; k < looks; ++k) {
        float turn = view.shutter.z * float(looks) + float(k);
#if ASHEN_MANY
        float far = texelFetch(depthMap, g, int(turn) % coverage_).r;
#else
        float far = texelFetch(depthMap, g, 0).r;
#endif
        vec3 eye = coreLocalEye(), way = coreLocalAt(gl_FragCoord.xy / size, far) - eye;
        float away = length(way);
        way /= away;
        if (far >= 1.0) away = 1e4;
        // Spread one pose's looks along the whole ray. The shutter still
        // advances in time order, while the air samples use bit-reversed ranks.
        float all_ = max(1.0, view.shutter.w) * float(looks);
        float sample_ = float(k) * view.shutter.w + view.room.w;
        float share = fract((sample_ + coreShuffle(at, 0.0)) / all_ + coreShuffle(at.yx + 11.0, 0.0));
        // The sun. What it gives is spread over the way as the air thins it out. It ends
        // where the scene does, since the colours of the sky already hold the air behind it.
        float full = 1.0 - exp(-thick * min(away, reach)), s = -log(max(1e-6, 1.0 - share * full)) / thick;
        vec3 sun = view.lamp.w > 0.0 ? vec3(0.0) : view.directionAndPower.w * view.sunlightAndAmbient.xyz;
        const float gather = .5;
        float c = dot(way, view.directionAndPower.xyz);
        if (view.viewportAndFlags.z > 0.0 && max(sun.r, max(sun.g, sun.b)) > 0.0)
            sum += sun * (.25 * full * (1.0 - gather * gather) / pow(1.0 + gather * gather - 2.0 * gather * c, 1.5)) * corePlainSun(eye + way * s)
                 * sunThrough(eye + way * s);
        // Lamps. The places gather where a lamp is near, so its light needs no weighing.
        float total = 0.0, chance = 0.0, dice = coreShuffle(at + 53.0, turn);
        int scattering = 0;
        vec3 drawn = vec3(0.0), place = eye;
        int target = 0;
        for (int i = 0; i < int(view.room.x); ++i) {
            CoreLamp lamp = view.lamps[i];
            if (lamp.energy.w <= 0.0) continue;
            // Lamps with air disabled must not shift a tube's sample pattern.
            float tube = fract(share * tubeStride + float(scattering) * .37);
            ++scattering;
            vec3 q = mix(view.localLampEnds[2*i].xyz, view.localLampEnds[2*i+1].xyz, tube);
            vec3 m = q - eye;
            // Measure distance from the closest point on the ray to the lamp.
            // With a distant eye the two terms of the cone discriminant can
            // otherwise round to the same value and erase a narrow beam.
            float along = dot(m, way);
            vec3 o = way * along - m;
            float miss = max(length(o), max(.02, lamp.from.w));
            float near = -along, last = away - along, span = away;
            if (lamp.aim.w > 0.0) {
                // A spotlight held at the camera lights the scene without filling
                // the picture with its own beam.
                if (dot(m, m) < lamp.from.w * lamp.from.w) continue;
                // The part of the way inside the cone.
                float dv = dot(way, lamp.aim.xyz), dm = dot(o, lamp.aim.xyz), c2 = lamp.aim.w * lamp.aim.w;
                float a = dv * dv - c2, b = dv * dm - c2 * dot(o, way), h = dm * dm - c2 * dot(o, o), root = b * b - a * h;
                // A ray through the apex has a double root. For a direction
                // inside the cone it still illuminates one side of the apex.
                if (root <= 0.0 && a <= 0.0) continue;
                if (abs(a) > 1e-6) {
                    root = sqrt(max(root, 0.0));
                    float s0 = (-b - root) / a, s1 = (-b + root) / a;
                    if (s0 > s1) { float z = s0; s0 = s1; s1 = z; }
                    if (a > 0.0) { if (dv > 0.0) near = max(near, s1); else last = min(last, s0); }
                    else { if (dm + .5 * (s0 + s1) * dv < 0.0) continue; near = max(near, s0); last = min(last, s1); }
                }
                // Keep the original length unless the cone clips the path.
                // Subtracting lamp-relative distances can lose millimetres.
                if (near > -along || last < away - along) span = last - near;
                if (span <= 0.0) continue;
            }
            float travel, far2, weight = thick * .25 * lamp.energy.w;
            vec3 d, p;
            if (narrowSegment(near, last, span, miss, share, travel, far2)) {
                vec3 step_ = way * ((near + along) + travel);
                p = eye + step_;
                d = m - step_;
                weight = weight * span / far2;
            } else {
                float t0 = atan(near / miss), t1 = atan(last / miss);
                d = -o - way * (miss * tan(mix(t0, t1, share)));
                p = q - d;
                weight = weight * (t1 - t0) / miss;
            }
            float d2 = max(1e-6, dot(d, d));
            vec3 e = lampLight(lamp, d * inversesqrt(d2), 1.0) * weight;
            float w = dot(e, vec3(.3, .5, .2));
            total += w;
            if (w <= 0.0) continue;
            if (dice * total <= w) { dice = saturate(dice * total / w); drawn = e; chance = w; place = p; target = i; }
            else dice = saturate((dice * total - w) / max(1e-9, total - w));
        }
        if (chance > 0.0) {
            // Keep dust anchored to the world as the camera crosses a grid boundary.
            vec3 world = place + view.cameraOrigin.xyz;
            float t = view.zenithAndTime.w;
            float dust = .45 + 1.1 * coreGrain(world * 1.3 + vec3(t * .10, 0.0, -t * .16)) * (.6 + .8 * coreGrain(world * 4.1 - vec3(0.0, t * .12, 0.0)));
            sum += drawn * (total / chance) * dust * lampSeen(target, place, vec3(0.0), vec2(coreShuffle(at + 29.0, turn), .5), 1);
        }
    }
    vec4 c = texelFetch(litMap, g, 0);
    sum /= float(looks);
#if ASHEN_LINEAR
    c.rgb += sum;
#else
    c.rgb = pow(1.0 - (1.0 - pow(min(c.rgb, .9999), vec3(2.2))) * exp(-sum), vec3(1.0 / 2.2));
#endif
    fragColor = c;
}

//// integrate.frag
// Film: each subframe adds its share of the running mean (additive blending).
out vec4 fragColor;
uniform sampler2D coreImage;
void main() {
    fragColor = clamp(texelFetch(coreImage, ivec2(gl_FragCoord.xy), 0), 0.0, 65504.0) / max(view.shutter.w, 1.0);
}

//// nearest.frag
uniform sampler2D opaqueDepth;
out float nearestDepth;
void main() {
    vec2 size = vec2(textureSize(opaqueDepth, 0));
    vec2 start = 8.0 * floor(gl_FragCoord.xy);
    vec4 z = vec4(1.0);
    for (int y = 1; y < 8; y += 2)
        for (int x = 1; x < 8; x += 2)
            z = min(z, textureGather(opaqueDepth, (start + vec2(x,y)) / size));
    nearestDepth = min(min(z.x, z.y), min(z.z, z.w));
}

//// highlights.frag
// Half-resolution highlights for the film bloom, before the mip chain is built.
out vec4 fragColor;
uniform sampler2D coreImage;
uniform int glowLevel; // zero extracts highlights, later levels reduce them

vec3 glowTap(ivec2 at) {
    vec3 c = texelFetch(coreImage, at, max(glowLevel - 1, 0)).rgb;
    if (glowLevel > 0) return c;
    c = clamp(c, 0.0, 32.0);
    return c * smoothstep(.40, 1.65, max(c.r, max(c.g, c.b)));
}

void main() {
    ivec2 size = textureSize(coreImage, max(glowLevel - 1, 0));
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 odd = size & 1;
    vec3 sum = vec3(0.0);
    if (odd == ivec2(0)) {
        for (int i = 0; i < 4; ++i)
            sum += glowTap(2 * p + ivec2(i & 1, i >> 1));
        fragColor = vec4(sum * .25, 1.0);
        return;
    }
    // Downsampling 2n+1 pixels to n spans parts of three pixels.
    // Cell p covers [2p+p/n, 2p+2+(p+1)/n]. Weight by overlap.
    ivec2 n = size / 2;
    vec2 weight[3] = vec2[3](vec2(n - p * odd), vec2(n), vec2((p + 1) * odd));
    for (int y = 0; y < 2 + odd.y; ++y)
        for (int x = 0; x < 2 + odd.x; ++x)
            sum += glowTap(min(2 * p + ivec2(x, y), size - 1)) * (weight[x].x * weight[y].y);
    fragColor = vec4(sum / float(size.x * size.y), 1.0);
}

//// post.frag
#ifdef ASHEN_TOP_DOWN
// OpenGL reads the bottom row first. Grade the top row there so the
// framebuffer can be read directly into a top-down RGB array.
layout(origin_upper_left) in vec4 gl_FragCoord;
#endif
// One pass per output pixel, like corePack. xy and image reads are top-down.
in vec2 ndc;
#if ASHEN_LEVELS == 65535 && !ASHEN_HDR
out uvec4 fragColor;
#else
out vec4 fragColor;
#endif
uniform sampler2D coreImage;
uniform sampler2D glowMap;

// With one linear sample, apply the integration clamp directly on read.
// The half-float scene converts to float exactly, including for detail taps.
vec4 coreSample(ivec2 at) {
    vec4 c = texelFetch(coreImage, at, 0);
#ifdef ASHEN_SINGLE_LINEAR
    return clamp(c, 0.0, 65504.0);
#else
    return c;
#endif
}

vec4 imageRead(uvec2 at) {
    ivec2 size = textureSize(coreImage, 0);
    return coreSample(ivec2(int(at.x), size.y - 1 - int(at.y)));
}

vec3 coreGrade(ivec2 g) {
    vec3 c = coreSample(g).rgb;
    ivec2 size = textureSize(coreImage, 0);
#if ASHEN_FILM
    c = max(c, vec3(0.0));
    if (view.finish.y > 0.0) {
        // Bounded local contrast protects stars and graphic edges against ringing.
        ivec2 a = max(g - 1, ivec2(0)), b = min(g + 1, size - 1);
        vec3 near = (coreSample(a).rgb + coreSample(b).rgb +
                     coreSample(ivec2(a.x, b.y)).rgb + coreSample(ivec2(b.x, a.y)).rgb) * .25;
        vec3 delta = c - near;
        vec3 limit = c * .28;
        c += view.finish.y * clamp(delta, -limit, limit);
    }
    if (view.finish.x > 0.0) {
        vec2 uv = (vec2(g) + .5) / vec2(size);
        float lod = max(0.0, log2(float(min(size.x, size.y)) / 1080.0));
        vec3 spread = vec3(0.0);
        for (int j = 0; j < 5; j++) {
            float radius = lod + float(j) * 1.29;
            vec2 s = exp2(radius) * .84 / vec2(size);
            vec3 v = textureLod(glowMap, uv + s, radius).rgb + textureLod(glowMap, uv - s, radius).rgb;
            s.x = -s.x;
            v += textureLod(glowMap, uv + s, radius).rgb + textureLod(glowMap, uv - s, radius).rgb;
            spread += v * (.25 * (.30 - .05 * float(j)));
        }
        c += spread * view.finish.x;
    }
    c = clamp(c * view.weather.w, 0.0, 4096.0);
#if ASHEN_HDR
    return c;
#elif ASHEN_ACES
    c = saturate((c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14));
#else
    // Keep shadow levels and compress bright colors toward white gradually.
    float peak = max(c.r, max(c.g, c.b));
    vec3 over = max(c - .34, vec3(0.0));
    vec3 shoulder = min(c, vec3(.34)) + .66 * over / (over + .66);
    float x = max(0.0, peak - .34);
    vec3 hue = c * ((.34 + .66 * x / (x + .66)) / max(peak, .34));
    c = mix(shoulder, hue, .35 * (1.0 - smoothstep(1.5, 6.0, peak)));
#endif
    c = pow(c, vec3(1.0 / 2.2));
#elif ASHEN_LINEAR
    // Soft halation only from pixels above diffuse white.
    vec3 bloom = vec3(0.0);
    for (int i = 0; i < 20; ++i) {
        float a = float(i) * 2.39996323;
        float r = (float(i) + .5) * .05;
        ivec2 delta = ivec2(round(vec2(cos(a), sin(a)) * float(size.y) * .021 * r * r));
        vec3 bright = coreSample(clamp(g + delta, ivec2(0), size - 1)).rgb;
        bloom += min(bright, vec3(8.0)) * smoothstep(1.0, 3.0, max(bright.r, max(bright.g, bright.b)));
    }
    c = clamp((c + bloom * .004) * view.weather.w, vec3(0.0), vec3(4096.0));
    // A shoulder above middle gray retains bright detail on the SDR preview.
    c = (c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14);
    c = pow(c, vec3(1.0 / 2.2));
#endif
    return c;
}

void main() {
    ivec2 size = textureSize(coreImage, 0);
    uvec2 xy = uvec2(uint(gl_FragCoord.x), uint(size.y - 1 - int(gl_FragCoord.y)));
    vec3 color = coreGrade(ivec2(gl_FragCoord.xy));
    float mark = 1.0 - saturate(coreSample(ivec2(gl_FragCoord.xy)).a);
#if ASHEN_HDR
    color = coreGamma(color);
#endif
    // ASHEN_POST
#if ASHEN_HDR
    fragColor = vec4(coreLinear(color), 1.0);
#else
#if ASHEN_FILM
    // Fixed, zero-centred triangular dither keeps smooth skies from banding.
    color += (studioHash(vec3(vec2(xy), .93)) - studioHash(vec3(vec2(xy), 4.37))) / float(ASHEN_LEVELS);
#endif
#if ASHEN_LEVELS == 65535
    fragColor = uvec4(round(saturate(color) * 65535.0), 65535u);
#else
    fragColor = vec4(saturate(color), 1.0);
#endif
#endif
}

//// rays
// World-space secondary transport for GL 4.1. The raster pass still owns
// visibility and the shot hooks. Rays run in the world, lights are kept near the camera. See ashen_core/bvh.py for the escape links.
uniform sampler2D treeMap;
uniform int nodeCount;
uniform int rayDepth;
uniform int diffuseDepth;
uniform float sunRadius;

vec4 tree(int i) {
    int width = textureSize(treeMap, 0).x;
    return texelFetch(treeMap, ivec2(i % width, i / width), 0);
}

// Binary paint masks share the BVH texture. Secondary rays have no UV
// derivatives, so sample level zero with the base map's magnification filter.
float maskAlpha(int base, int pixel) {
    return tree(base + pixel / 4)[pixel % 4];
}

bool cutoutHole(int id, int corners, vec2 bary) {
    vec4 p = tree(corners), q = tree(corners+1), r = tree(corners+2);
    vec3 wrap = p.xyz * (1.0-bary.x-bary.y) + q.xyz * bary.x + r.xyz * bary.y;
    ivec2 size = ivec2(tree(id+2).w, tree(id+3).w);
    int base = int(tree(id+4).w) + 65536 * int(tree(id+5).w);
    vec2 mode = vec2(p.w, q.w);
    bvec2 mirror = equal(mode, vec2(33648.0)); // GL_MIRRORED_REPEAT
    bvec2 edge = equal(mode, vec2(33071.0));   // GL_CLAMP_TO_EDGE
    vec2 uv = mix(fract(wrap.xy), clamp(wrap.xy, 0.0, 1.0), edge);
    uv = mix(uv, 1.0 - abs(mod(wrap.xy, 2.0) - 1.0), mirror);
    vec2 xy = uv * vec2(size);
    if (r.w == 9728.0) { // GL_NEAREST
        ivec2 at = min(ivec2(xy), size-1);
        return maskAlpha(base, at.y*size.x+at.x) * wrap.z < .5;
    }
    // Only repeating axes blend opposite edges at a half-texel boundary.
    xy -= .5;
    xy = mix(xy, clamp(xy, vec2(0.0), vec2(size-1)), bvec2(edge.x || mirror.x, edge.y || mirror.y));
    ivec2 a = (ivec2(floor(xy)) + size) % size;
    ivec2 b = (a + 1) % size;
    vec2 f = fract(xy);
    float lo = mix(maskAlpha(base, a.y*size.x+a.x), maskAlpha(base, a.y*size.x+b.x), f.x);
    float hi = mix(maskAlpha(base, b.y*size.x+a.x), maskAlpha(base, b.y*size.x+b.x), f.x);
    return mix(lo, hi, f.y) * wrap.z < .5;
}

int intersectScene(vec3 p, vec3 d, inout float limit, out vec2 bary, bool shadow) {
    vec3 inv = mix(vec3(1e20), 1.0 / d, greaterThan(abs(d), vec3(1e-20)));
    int found = -1;
    bary = vec2(0);
    int at = 0;
    while (at < nodeCount) {
        vec4 lo = tree(2*at), hi = tree(2*at+1);
        vec3 a = (lo.xyz-p)*inv, b = (hi.xyz-p)*inv;
        vec3 first = min(a, b), last = max(a, b);
        if (hi.w < 0.0 || max(max(first.x,first.y),max(first.z,0.0)) >
                          min(min(last.x,last.y),min(last.z,limit))) {
            at = hi.w > 0.0 ? at+1 : int(lo.w);
            continue;
        }
        for (int i = 0; i < int(hi.w); ++i) {
            int id = nodeCount*2 + (int(lo.w)-1+i)*8;
            vec4 v0 = tree(id), v1 = tree(id+1);
            vec3 o = v0.xyz, e = v1.xyz-o, f = tree(id+2).xyz-o;
            vec3 c = cross(d,f);
            float det = dot(e,c);
            if (abs(det) < 1e-12) continue;
            vec3 q = p-o, r = cross(q,e);
            float u = dot(q,c)/det, v = dot(d,r)/det, t = dot(f,r)/det;
            if (u < 0.0 || v < 0.0 || u+v > 1.0 || t <= .00008 || t >= limit) continue;
            if (shadow && tree(id+7).z < 0.0) continue;
            int corners = int(v0.w) + 65536 * int(v1.w);
            if (corners != 0 && cutoutHole(id, corners, vec2(u,v))) continue;
            found = id;
            bary = vec2(u,v);
            limit = t;
            if (shadow && coreOptics(tree(id+7).z).x == 0.0) return id;
        }
        at++;
    }
    return found;
}

vec3 hitNormal(int id, vec2 uv) {
    return normalize(tree(id+3).xyz*(1.0-uv.x-uv.y)+tree(id+4).xyz*uv.x+tree(id+5).xyz*uv.y);
}

float rayVisibility(vec3 p, vec3 d, float reach) {
    if (view.viewportAndFlags.z == 0.0) return 1.0;
    float visible = 1.0;
    for (int k = 0; k < 6; ++k) {
        float t = reach;
        vec2 uv;
        int hit = intersectScene(p, d, t, uv, true);
        if (hit < 0) break;
        float through = coreOptics(tree(hit+7).z).x;
        if (through == 0.0) return 0.0;
        visible *= .96 * through;
        p += d*(t+.0002);
        reach -= t+.0002;
    }
    return visible;
}

vec3 rayBasis(vec3 axis, vec2 disk) {
    vec3 u = normalize(cross(axis, abs(axis.z) < .9 ? vec3(0,0,1) : vec3(1,0,0)));
    return u*disk.x+cross(axis,u)*disk.y;
}

float keyVisibility(vec3 p, vec3 n, CoreEmitter light, vec2 rnd) {
    float width = view.lamp.w > 0.0 ? light.spread : sunRadius;
    float angle = 6.2831853*rnd.x;
    vec3 d = normalize(light.direction + rayBasis(light.direction, width*sqrt(rnd.y)*vec2(cos(angle),sin(angle))));
    float reach = view.lamp.w > 0.0 ? length(view.localArea.xyz+view.cameraOrigin.xyz-p) : 1e6;
    return rayVisibility(p+n*.00045,d,reach);
}

// Follow either specular or cosine-weighted diffuse paths. Secondary
// surfaces use the underlying triangle material and geometric emitters.
vec3 transport(vec3 p, vec3 d, bool diffuse, vec2 seed, vec4 medium) {
    bool inside = medium.w >= 0.0;
    vec3 throughput = vec3(1), result = vec3(0);
    int remaining = diffuse ? diffuseDepth : rayDepth;
    for (int step_ = 0; step_ < 12; ++step_) {
        vec2 uv;
        float travel = 1e6;
        int id = intersectScene(p, d, travel, uv, false);
        if (id < 0) {
            if (inside) throughput *= glassFilter(medium.rgb, medium.w > 0.0 ? medium.w : .006);
            vec3 env = diffuse ? coreSkyReflection(d,.8) * view.sunlightAndAmbient.w : coreOpen(p-view.cameraOrigin.xyz,d);
            result += throughput * env;
            break;
        }
        p += d*travel;
        vec3 n = hitNormal(id,uv);
        if (dot(n,d) > 0.0) n = -n;
        vec4 paint = tree(id+6), mat = tree(id+7);
        vec3 optical = coreOptics(mat.z);
        if (optical.x > .01) {
            float cosine = saturate(-dot(d,n));
            if (inside) throughput *= glassFilter(medium.rgb, medium.w > 0.0 ?
                min(travel,medium.w/max(.1,cosine)) : travel);
            vec3 bend = refract(d,n,inside ? 1.5 : 1.0/1.5);
            if (dot(bend,bend) < .01) d = reflect(d,n);
            else {
                d = bend;
                // Apply the material share once per solid, Fresnel at both boundaries.
                if (!inside) {
                    medium = vec4(paint.rgb,optical.z);
                    throughput *= optical.x;
                }
                inside = !inside;
                throughput *= .96*(1.0-pow(1.0-cosine,5.0));
            }
            p += d*.0003;
            continue;
        }
        float metal = mat.w < 0.0 ? 0.0 : saturate(mat.y);
        float rough = mat.w < 0.0 ? .57 : clamp(mat.x,.04,1.0);
        vec3 albedo = paint.rgb * (1.0-metal);
        vec2 z = fract(seed+float(step_)*vec2(.7548777,.5698403));
        vec3 near = p-view.cameraOrigin.xyz;
        CoreEmitter key = coreEmitter(near);
        float nl = saturate(dot(n,key.direction));
        vec3 face = mix(vec3(.04),paint.rgb,metal);
        vec3 spec = coreGloss(n,-d,key.direction, max(.0002,pow(rough,4.0)+.1*key.spread*key.spread),face);
        vec3 radiance = paint.rgb*paint.a;
        if (nl > .0) radiance += key.energy*keyVisibility(p,n,key,z)*(albedo*nl + min(spec,vec3(8)));
        for (int k=0; k<int(view.room.x); ++k) {
            float far2;
            CoreLamp lamp = view.lamps[k];
            lamp.from.xyz = view.localLampEnds[2*k].xyz;
            lamp.to.xyz = view.localLampEnds[2*k+1].xyz;
            vec3 delta = lampPoint(lamp,near,z.x,z.y,far2)-near;
            vec3 l = normalize(delta);
            if (dot(n,l) > 0.0)
                radiance += albedo * dot(n,l) * lampLight(lamp,l,far2) * rayVisibility(p+n*.0005,l,length(delta));
        }
        if (remaining == 1 || !diffuse) radiance += albedo * view.sunlightAndAmbient.w * (.6+.3*n.z);
        result += throughput * radiance;
        if (--remaining == 0) break;
        if (diffuse) {
            throughput *= albedo;
            float a = 6.2831853*z.x;
            d = rayBasis(n,sqrt(z.y)*vec2(cos(a),sin(a))) + n*sqrt(1.0-z.y);
        } else {
            throughput *= coreMirrored(face,rough,saturate(-dot(n,d)));
            d = reflect(d,n);
        }
        if (max(throughput.x,max(throughput.y,throughput.z)) < .005) break;
        p += n*.0005;
    }
    return result;
}
