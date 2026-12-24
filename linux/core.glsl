//// prelude
// OpenGL 4.1 port of the Ashen Core Metal shaders in mac/metal/Core.metal,
// themselves a port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
//
// Sections start with "//// name". The prelude goes into every stage and the
// fragment section into every fragment stage. The host keeps the Metal layout:
// three column-major matrices, ten vec4 vectors and 16 capsule lamps per view.
// The host adds ASHEN_LINEAR, ASHEN_FILM, ASHEN_SCREEN, ASHEN_PQ and ASHEN_16BIT
// defines after the version line.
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
#ifndef ASHEN_PQ
#define ASHEN_PQ 0
#endif
#ifndef ASHEN_16BIT
#define ASHEN_16BIT 0
#endif

// A lamp is a glowing capsule. A point lamp has both ends in one place.
struct CoreLamp {
    vec4 from;   // one end in metres, w = radius
    vec4 to;     // the other end
    vec4 energy; // linear RGB times power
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
    vec4 viewportAndFlags; // width, height, shadows, mirror (-1 render, 0 off, 1 sample)
    vec4 weather;          // clouds, stars, diffuse rays per pixel, exposure multiplier
    vec4 shutter;          // NDC jitter XY, zero-based sample index, sample count
    vec4 finish;           // highlight diffusion, detail, nominal frame time, lighting mode
    vec4 lamp;             // area light center and radius in metres, zero radius = sun
    vec4 room;             // lamp count, shadow softness, 0, 0
    CoreLamp lamps[16];
} view;

//// fragment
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

// Interleaved Gradient Noise with golden-ratio subframe rotation.
// Temporally stable across frames so denoised effects never boil.
float coreShuffle(vec2 pixel, float index) {
    return fract(52.982 * fract(dot(floor(pixel), vec2(.06711056, .00583715))) + index * .61803399);
}

vec3 brushAxis(vec3 n) {
    return normalize(cross(abs(n.z) < .98 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0), n));
}

// Gaussian approximation to the pixel integral of sin(phase). Fades out
// ripples/grooves above the sampling limit to eliminate aliasing shimmer.
float filteredWave(float phase, vec2 gradient, float samples) {
    return sin(phase) * exp(-dot(gradient, gradient) / (24.0 * max(1.0, samples)));
}

// Unpack transmission, brush and thickness encoded as one exact float.
vec3 coreOptics(float encoded) {
    uint bits = uint(max(0.0, encoded < 0.0 ? -1.0 - encoded : encoded));
    return vec3(float(bits & 255u) / 255.0, float((bits >> 8) & 255u) / 255.0, float(bits >> 16) * .001);
}

// Beer-Lambert glass filter: nominal RGB is transmission after 10 cm.
vec3 glassFilter(vec3 tint, float metres) {
    return pow(clamp(tint, .001, 1.0), vec3(10.0 * metres));
}

struct CoreEmitter {
    vec3 direction;
    vec3 energy;
    float spread;
};

CoreEmitter coreEmitter(vec3 point) {
    vec3 energy = view.directionAndPower.w * view.sunlightAndAmbient.xyz;
    if (view.lamp.w <= 0.0) return CoreEmitter(view.directionAndPower.xyz, energy, 0.0);
    vec3 d = view.lamp.xyz - point;
    float d2 = dot(d, d);
    float radius = view.lamp.w;
    vec3 axis = d2 > 1e-10 ? d * rsqrt(d2) : view.directionAndPower.xyz;
    return CoreEmitter(axis, energy / max(.01, d2 + radius * radius), radius * rsqrt(d2 + radius * radius));
}

// Representative point on a capsule/point lamp facing the receiver.
vec3 lampPoint(CoreLamp lamp, vec3 p, float u, float v) {
    vec3 at = mix(lamp.from.xyz, lamp.to.xyz, u);
    vec3 axis = normalize(p - at);
    vec3 side = brushAxis(axis);
    float angle = 6.2831853 * v;
    float radius = lamp.from.w * sqrt(fract(v * 7.0 + u));
    return at + radius * (cos(angle) * side + sin(angle) * cross(axis, side));
}

// Closest point on the capsule segment to receiver p for analytic lighting.
vec3 closestLampPoint(CoreLamp lamp, vec3 p) {
    vec3 ab = lamp.to.xyz - lamp.from.xyz;
    float ab2 = dot(ab, ab);
    if (ab2 < 1e-10) return lamp.from.xyz;
    float u = saturate(dot(p - lamp.from.xyz, ab) / ab2);
    return lamp.from.xyz + ab * u;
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

// Undoes the finishing curve so an unlit surface matches linear target colour y.
vec3 onScreen(vec3 y) {
    y = clamp(y, 0.0, .97);
#if ASHEN_FILM && !ASHEN_PQ
    float top = max(y.r, max(y.g, y.b));
    if (top <= .34) return y / view.weather.w;
    float k = (top - .34) / .66;
    float peak = .34 + .66 * k / (1.0 - k);
    float w = .35 * (1.0 - smoothstep(1.5, 6.0, peak));
    float h = w * top / peak;
    vec3 low = y / (1.0 - w + h);
    vec3 a = vec3(h);
    vec3 b = .34 * h + .66 * h + (1.0 - w) - y;
    vec3 q = .66 * (.34 * (1.0 - w) + .34 * h - y);
    vec3 x = 2.0 * -q / max(b + sqrt(max(b * b - 4.0 * a * q, vec3(0.0))), vec3(1e-6));
    return mix(low, .34 + x, vec3(greaterThan(low, vec3(.34)))) / view.weather.w;
#elif ASHEN_LINEAR && !ASHEN_PQ
    vec3 a = 2.51 - 2.43 * y;
    vec3 b = .03 - .59 * y;
    return (sqrt(max(b * b + .56 * a * y, vec3(0.0))) - b) / (2.0 * a) / view.weather.w;
#elif ASHEN_LINEAR
    return y / view.weather.w;
#else
    return -log(1.0 - y);
#endif
}

vec3 coreSkySample(sampler2D map, vec3 r, float rough) {
    vec2 uv = vec2(atan(r.y, r.x) / 6.2831853 + .5, asin(clamp(r.z, -1.0, 1.0)) / 3.1415927 + .5);
    float levels = log2(float(textureSize(map, 0).x));
    return textureLod(map, uv, rough * levels * .85).rgb;
}

// Generated characters store local millimetres or iris coordinates in finish.xy.
// Upgraded to match mac/metal/Core.metal figureSurface with area spread & cornea catchlight.
vec3 figureSurface(vec3 albedo, vec3 finish, vec3 n, vec3 v, vec3 light,
                   float lit, vec3 sun, vec3 fill, float spread) {
    int part = int(round(-finish.z));
    vec2 uv = finish.xy;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    float nl = dot(n, light);
    vec3 h = (v + light) * rsqrt(max(1.e-8, dot(v + light, v + light)));
    float nh = saturate(dot(n, h));
    vec3 base = albedo;
    vec3 diffuse = vec3(saturate(nl));
    vec3 spec = vec3(.02 * pow(nh, 22.0));
    vec3 extra = vec3(0.0);
    float footprint = max(length(dfdx(uv)), length(dfdy(uv)));
    if (part == 1 || part == 2) {
        // Wavelength-dependent wrap and a broader secondary specular lobe.
        vec3 wrap = vec3(.38, .22, .16);
        diffuse = saturate((nl + wrap) / (1.0 + wrap));
        float grain = coreGrain(vec3(uv * 3.8, 5.0)) - .5;
        float pore = grain * (1.0 - smoothstep(.12, .6, footprint));
        float mottling = (coreGrain(vec3(uv * .34, 11.0)) - .5) * (1.0 - smoothstep(1.0, 4.0, footprint));
        float freckles = smoothstep(.82, .94, coreGrain(vec3(uv * .49, 87.0))) *
                         (1.0 - smoothstep(.4, 1.2, footprint));
        base *= 1.0 - freckles * vec3(.11, .18, .2);
        base *= 1.0 + pore * .115 + mottling * vec3(.055, .096, .1);
        float oil = coreGrain(vec3(uv * .074, 21.0));
        float sheen = 1.0 / (1.0 + 9.0 * spread * spread);
        spec = vec3(.026 * pow(nh, 28.0) + (part == 2 ? .094 : .048) * sheen * pow(nh, 145.0 * sheen)) *
               (1.0 + pore) * (.68 + .64 * oil);
        extra = base * (.14 * rim + vec3(.18, .043, .02) * pow(saturate(-nl), 3.0) * rim) * sun;
    } else if (part == 3) {
        float strand = .5 + .5 * sin(uv.x * 5.0 + 4.0 * coreGrain(vec3(uv * .5, 1.0))) *
                       (1.0 - smoothstep(.32, 1.4, footprint));
        base *= .75 + .5 * strand;
        spec = (.01 + .06 * strand) * vec3(pow(nh, 38.0));
        extra = (.024 + base * .31) * rim * (.3 + .7 * strand);
    } else if (part == 4) {
        float r = length(uv), angle = atan2(uv.y, uv.x);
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
        // Project the emitter onto a convex cornea in iris space.
        vec3 horizontal = brushAxis(v);
        vec3 vertical = cross(v, horizontal);
        vec2 catchlight = vec2(dot(h, horizontal), dot(h, vertical)) * .98;
        float glint = length(uv - catchlight);
        float radius = .075 + .41 * spread;
        float energy = radius * radius / (radius * radius + .48 * w * w);
        float visible = lit * occlusion * smoothstep(-.12, .3, nl) * smoothstep(-.65, -.08, dot(v, light));
        extra = visible * energy * min(sun * .6, vec3(2.0)) *
                (1.0 - smoothstep(max(0.0, radius - .025 - w), radius + .025 + w, glint));
        float gloss = 1.0 / (1.0 + 45.0 * spread * spread);
        spec = occlusion * vec3(.017 * pow(nh, 32.0) + .19 * gloss * pow(nh, 720.0 * gloss));
    } else if (part == 5) {
        float weave = sin(uv.x * 4.0) * sin(uv.y * 4.0);
        base *= 1.0 + .06 * weave * (1.0 - smoothstep(.24, .8, footprint));
        extra = rim * (base * .36 + .017);
        spec *= .26;
    } else if (part == 7) {
        spec = vec3(0.0);
    }
    return base * fill + lit * sun * (base * diffuse + spec * saturate(3.0 * nl)) + extra;
}

// Screen-space lighting reads positions back from the depth buffer.
vec3 coreWorldAt(vec2 uv, float depth) {
    vec4 p = view.inverseCamera * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}

float coreLobe(float nh, float nv, float nl, float a) {
    float a2 = a * a;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float k = a * .5;
    return a2 / (d * d) * .25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
}

vec3 coreBumped(vec3 n, vec3 p, float height) {
    vec3 px = dfdx(p), py = dfdy(p);
    vec3 r1 = cross(py, n), r2 = cross(n, px);
    float det = dot(px, r1);
    vec3 g = sign(det) * (dfdx(height) * r1 + dfdy(height) * r2);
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
vec3 livingSurface(vec3 albedo, vec3 finish, vec3 n, vec3 rawNormal, vec3 v, vec3 p,
                   vec3 light, float lit, vec3 sun, vec3 fill, float spread) {
    vec2 uv = finish.xy;
    vec3 base = albedo;
    float nl = saturate(dot(n, light));
    float nv = max(dot(n, v), .02);
    if (finish.z > -9.5) {
        // Living skin & lips.
        float foot = max(length(dfdx(uv)), length(dfdy(uv))) / min(2.0, sqrt(max(1.0, view.shutter.w)));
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
        return base * (fill + scattered) + shine + back;
    } else if (finish.z > -10.5) {
        // Living eye: cornea refraction parallax, layered iris, scleral veins & catchlight.
        vec2 ux = dfdx(uv), uy = dfdy(uv);
        float foot = max(length(ux), length(uy)) / sqrt(max(1.0, view.shutter.w));
        float outR = length(uv);
        vec3 px = dfdx(p), py = dfdy(p);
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
        return base * fill * mix(.85, 1.0, edge) + base * lit * sun * mix(vec3(onIris), onWhite, edge) + wetSpec * sun + catchCol;
    } else if (finish.z > -11.5) {
        // Living hair strands: Marschner R + TT + TRT lobes along strand tangent.
        vec3 T = normalize(rawNormal);
        const float rough = .30, shift = .045;
        const vec3 B = vec3(rough * rough, rough * rough * .5, rough * rough * 2.0) + .02;
        vec3 c = clamp(base, vec3(.002), vec3(.96));
        float sv = dot(T, v);
        vec3 facing = normalize(v - T * sv);
        float sl = dot(T, light), vl = dot(v, light);
        float cd = max(cos(.5 * abs(asin(clamp(sv, -1.0, 1.0)) - asin(clamp(sl, -1.0, 1.0)))), .05);
        vec3 lp = light - sl * T, vp = v - sv * T;
        float cp = dot(lp, vp) * rsqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
        float ch = sqrt(saturate(.5 + .5 * cp)), m = sl + sv;
        vec3 s = vec3(coreBellCurve(B.x * 1.414 * ch + .01, m + 2.0 * shift) * .25 * ch * coreGlance(sqrt(saturate(.5 + .5 * vl))) * (finish.z < -11.2 ? .25 : 1.6));
        float n1 = 1.19 / cd + .36 * cd, ia = 1.0 / n1, hh = ch * (1.0 + ia * (.6 - .8 * cp));
        float f = coreGlance(cd * sqrt(saturate(1.0 - hh * hh)));
        s += coreBellCurve(B.y, m - shift) * exp(-3.65 * cp - 3.98) * (1.0 - f) * (1.0 - f) * pow(c, vec3(.5 * sqrt(saturate(1.0 - hh * hh * ia * ia)) / cd));
        f = coreGlance(cd * .5);
        s += coreBellCurve(B.z, m - 4.0 * shift) * exp(17.0 * cp - 16.78) * (1.0 - f) * (1.0 - f) * f * pow(c, vec3(.8 / cd));
        s += .32 * sqrt(c) * c / max(.05, sqrt(dot(c, vec3(.3, .59, .11)))) * saturate((dot(facing, light) + 1.0) * .25);
        return c * fill * .55 + s * mix(.25, 1.0, lit) * sun * 1.4;
    } else {
        // Living woven cloth: cross-thread bump, slub and grazing sheen.
        vec2 cUv = uv * 4.2;
        float foot = max(length(dfdx(cUv)), length(dfdy(cUv)));
        float near = 1.0 - smoothstep(.4, 1.1, foot);
        vec2 wave = vec2(sin(cUv.x), sin(cUv.y));
        float over = sin(cUv.x * .5) * sin(cUv.y * .5) > 0.0 ? abs(wave.x) : abs(wave.y);
        float slub = (coreGrain(vec3(cUv * vec2(.08, .9), 3.0)) - .5) * (1.0 - smoothstep(.4, 1.3, foot));
        vec3 m = coreBumped(n, p, near * .00006 * over + .00004 * slub);
        base *= 1.0 - near * .24 * (1.0 - over) + .10 * slub;
        float edge = pow(1.0 - saturate(dot(n, v)), 3.0);
        float nlM = saturate(dot(m, light));
        float nhM = saturate(dot(m, normalize(v + light)));
        return base * fill + lit * sun * nlM * (base * (1.0 + .9 * edge) + .03 * coreLobe(nhM, nv, max(nlM, .02), .55) + .05 * edge * sqrt(max(base, vec3(0.0))));
    }
}

vec3 coreLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 coreGamma(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }

// ASHEN_COMMON

//// caster.vert
in vec3 point;
void main() {
    gl_Position = view.sunMatrix * vec4(point, 1.0);
}

//// caster.frag
// Per-texel slope of the caster that won the depth test. OpenGL window rows
// already grow with shadow-map V, so no flip is needed here.
out vec2 slope;
void main() {
    slope = clamp(vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z)), vec2(-1.0), vec2(1.0));
}

//// screen.vert
out vec2 ndc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
    ndc = p;
    gl_Position = vec4(p, 0.0, 1.0);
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
#if ASHEN_LINEAR
        // Convolve the Gaussian core with the pixel footprint so stars never pulse in motion.
        vec2 span = vec2(length(dfdx(p)), length(dfdy(p)));
        float width = 1.0 + 62.0 * dot(span, span) / (12.0 * max(1.0, view.shutter.w));
        float sparkle = exp(-d * d * (62.0 / width)) * smoothstep(.87, 1.0, h) / width;
        sparkle *= 1.0 - smoothstep(.34, .5, d);
#else
        float sparkle = exp(-d * d * 62.0) * smoothstep(.87, 1.0, h);
#endif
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
#if ASHEN_LINEAR
    // Stratify through the exposure instead of reseeding per pixel, with adaptive
    // grazing slices and band-limited octaves to eliminate cloud boil.
    float jitter = (view.shutter.z + .5) / max(1.0, view.shutter.w);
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
#else
    float jitter = studioHash(floor(ray * 8192.0));
    for (int i = 0; i < 20; ++i) {
        float z = (float(i) + jitter) / 20.0;
        vec3 q = (p + z * .52 * stepRay) * 3.1;
        float a = coreGrain(q);
        float n = .64 * a + .26 * coreGrain(q * 2.2) + .10 * coreGrain(q * 5.1);
        float gas = saturate((n - .77 + .47 * view.weather.x) * 5.0 - 2.4 * (z - .5) * (z - .5));
        float opacity = 1.0 - exp(-gas * .37 / max(ray.z, .24));
        float diffuse = saturate(.44 + 2.7 * (a - coreGrain(q + .36 * light)) + z * .36);
        vec3 tint = view.horizonAndFog.xyz * .39 + warm * diffuse * (.57 + .48 * phase);
        scatter += trans * opacity * tint;
        trans *= 1.0 - opacity;
        if (trans < .01) break;
    }
#endif
    return mix(rgb, rgb * trans + scatter, smoothstep(.005, .14, ray.z));
}

void main() {
    vec4 farPoint = view.inverseCamera * vec4(ndc, 1.0, 1.0);
    vec3 ray = normalize(farPoint.xyz / farPoint.w - view.eyeAndPlane.xyz);
    if (panorama == 1) {
        // Equirectangular: x is the heading, y the elevation.
        vec2 uv = gl_FragCoord.xy / targetSize;
        float heading = (uv.x - .5) * 6.2831853, elevation = (uv.y - .5) * 3.1415927;
        ray = vec3(cos(elevation) * cos(heading), cos(elevation) * sin(heading), sin(elevation));
    }
    vec3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.0, ray.z), .58));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.0);
    sky += vec3(.25, .17, .08) * pow(sun, 24.0)
         + vec3(.6, .51, .32) * smoothstep(.9994, .99983, sun);
    sky = studioSky(sky, ray);
    // inverseCamera already includes the subframe jitter; hooks get the same sample.
    SkyIn fragIn = SkyIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.zw), ndc + view.shutter.xy);
    // ASHEN_SKY
#if ASHEN_LINEAR
    sky = coreLinear(sky);
#endif
    fragColor = vec4(sky, 1.0);
#if ASHEN_SCREEN
    gAmbient = gNormal = gMaterial = gMirror = gHook = vec4(0.0);
#endif
}

//// surface.vert
in vec3 point;
in vec3 normal;
in vec3 albedo;
in vec3 finish;
in float reflection;
in float emission;
in float tag;
in float optics;
in vec3 local;
out vec3 vWorldPoint;
out vec3 vNormal;
out vec3 vAlbedo;
out vec3 vFinish;
out float vReflection;
out float vEmission;
// Hooks compare tags with ==. Interpolation can turn 5 into 4.9999995.
flat out float vTag;
flat out float vOptics;
out vec3 vLocal; // the mesh's own coordinates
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
    {
        // Attributes are read-only. Give a hook copies under the same names.
        vec3 normal = facing, albedo = tint;
        float emission = glow;
        // ASHEN_MOVE
        facing = normal;
        tint = albedo;
        glow = emission;
    }
    vec4 p = vec4(at, 1.0);
    vWorldPoint = at;
    vNormal = facing;
    vAlbedo = tint;
    vFinish = finish;
    vReflection = reflection;
    vEmission = glow;
    vTag = tag;
    vOptics = optics;
    vLocal = local;
    vLightClip = view.sunMatrix * p;
    gl_Position = view.camera * p;
}

//// surface.frag
in vec3 vWorldPoint;
in vec3 vNormal;
in vec3 vAlbedo;
in vec3 vFinish;
in float vReflection;
in float vEmission;
flat in float vTag;
flat in float vOptics;
in vec3 vLocal;
centroid in vec4 vLightClip;
layout(location = 0) out vec4 fragColor;
#if ASHEN_SCREEN
// Direct light goes to fragColor; the rest lets later passes add occlusion,
// contact shadows, reflections and bounce light before fog and water mirror.
layout(location = 1) out vec4 gAmbient;  // sky light reaching the surface, eye distance
layout(location = 2) out vec4 gNormal;   // world normal, roughness (-1: keep as drawn)
layout(location = 3) out vec4 gMaterial; // base colour, metalness
layout(location = 4) out vec4 gMirror;   // planar mirror colour (linear), blend weight
layout(location = 5) out vec4 gHook;     // hook delta RGB, transmission weight A
uniform sampler2D opaqueDepthMap;
uniform sampler2D opaqueLitMap;
uniform sampler2D skyMap;
uniform int transmissivePass;
#endif
uniform sampler2D shadowMap;
uniform sampler2D slopeMap;
uniform sampler2D mirrorMap;
uniform vec2 targetSize;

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

float coreVisibility(vec4 lightClip, bool enabled) {
    vec3 uv = lightClip.xyz / lightClip.w * .5 + .5;
    vec3 plane = cross(dFdx(uv), dFdy(uv));
#if ASHEN_LINEAR
    // Receivers beyond the far plane can still be shadowed along the same ray.
    if (!enabled || uv.z < 0.0 || any(lessThan(uv.xy, vec2(0.0))) || any(greaterThan(uv.xy, vec2(1.0)))) return 1.0;
#else
    if (!enabled || any(lessThan(uv, vec3(0.0))) || any(greaterThan(uv, vec3(1.0)))) return 1.0;
#endif
    ivec2 dimensions = textureSize(shadowMap, 0);
    vec2 xy = uv.xy * vec2(dimensions);
    ivec2 center = ivec2(floor(xy));
    vec2 dz = vec2(0.0);
    if (abs(plane.z) > 1e-6 * length(plane))
        dz = -plane.xy / plane.z / vec2(dimensions);
    float tolerance = .000002 + min(dot(abs(dz), vec2(1.0 / 128.0)), .00008);
#if ASHEN_LINEAR
    float softRadius = view.lamp.w > 0.0 ? clamp(view.lamp.w * 28.0, 1.5, 10.0) : view.room.y;
    if (softRadius > 0.0) {
        // 16-tap rotated Vogel disk PCF for smooth area-light and sun penumbras.
        float spin = 6.2831853 * coreShuffle(gl_FragCoord.xy, view.shutter.z);
        float sum = 0.0;
        for (int i = 0; i < 16; ++i) {
            float a = spin + float(i) * 2.39996323;
            float r = softRadius * sqrt((float(i) + .5) / 16.0);
            vec2 off = vec2(cos(a), sin(a)) * r;
            ivec2 pixel = clamp(ivec2(floor(xy + off)), ivec2(0), dimensions - 1);
            vec2 delta = vec2(pixel) + .5 - xy;
            vec2 caster = texelFetch(slopeMap, pixel, 0).rg;
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += step(depth - tolerance, texelFetch(shadowMap, pixel, 0).r);
        }
        return saturate(sum / 16.0);
    }
    // Separable quadratic B-spline 3x3 shadow filter matching Core.metal.
    vec2 f = fract(xy);
    vec2 left = .5 * (1.0 - f) * (1.0 - f);
    vec2 right = .5 * f * f;
    vec2 mid = 1.0 - left - right;
    float wx[3] = float[3](left.x, mid.x, right.x);
    float wy[3] = float[3](left.y, mid.y, right.y);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float weight = wx[i + 1] * wy[j + 1];
            ivec2 pixel = center + ivec2(i, j);
            if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, dimensions))) {
                sum += weight;
                continue;
            }
            vec2 delta = vec2(pixel) + .5 - xy;
            vec2 caster = texelFetch(slopeMap, pixel, 0).rg;
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += weight * step(depth - tolerance, texelFetch(shadowMap, pixel, 0).r);
        }
    }
    return saturate(sum);
#else
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 pixel = center + ivec2(i, j);
            if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, dimensions))) {
                sum += 1.0;
                continue;
            }
            vec2 delta = vec2(pixel) + .5 - xy;
            vec2 caster = texelFetch(slopeMap, pixel, 0).rg;
            // A facet must occlude the receiver at both ends of this tap.
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += step(depth - tolerance, texelFetch(shadowMap, pixel, 0).r);
        }
    }
    return sum / 9.0;
#endif
}

#if ASHEN_SCREEN
// Screen-space refracted ray march against the opaque scene depth and lit mip chain.
vec3 traceScreenRefract(vec3 origin, vec3 dir, float rough, float reach) {
    vec2 size = vec2(textureSize(opaqueDepthMap, 0));
    float stride = reach / 24.0;
    float lastAlong = 0.0;
    float jitter = coreShuffle(gl_FragCoord.xy, 13.0 + view.shutter.z);
    for (int i = 0; i < 24; ++i) {
        float along = stride * (float(i) + .5 + .5 * jitter) * (1.0 + float(i) * .04);
        vec3 q = origin + dir * along;
        vec4 clip = view.camera * vec4(q, 1.0);
        if (clip.w <= 0.0) break;
        vec2 uv = clip.xy / clip.w * .5 + .5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float depth = textureLod(opaqueDepthMap, uv, 0.0).r;
        if (depth >= 1.0) {
            lastAlong = along;
            continue;
        }
        float qDist = length(view.eyeAndPlane.xyz - q);
        float sDist = length(view.eyeAndPlane.xyz - coreWorldAt(uv, depth));
        if (qDist > sDist) {
            // Refine crossing briefly for crisp background distortion through glass.
            float a = lastAlong, b = along;
            vec2 huv = uv;
            for (int k = 0; k < 4; ++k) {
                float m = .5 * (a + b);
                vec3 mq = origin + dir * m;
                vec4 mc = view.camera * vec4(mq, 1.0);
                vec2 muv = mc.xy / max(mc.w, 1e-6) * .5 + .5;
                if (all(greaterThanEqual(muv, vec2(0.0))) && all(lessThanEqual(muv, vec2(1.0)))) {
                    float md = textureLod(opaqueDepthMap, muv, 0.0).r;
                    if (md < 1.0 && length(view.eyeAndPlane.xyz - mq) > length(view.eyeAndPlane.xyz - coreWorldAt(muv, md))) {
                        b = m;
                        huv = muv;
                    } else {
                        a = m;
                    }
                } else {
                    break;
                }
            }
            vec2 edge = min(huv, 1.0 - huv);
            float fade = smoothstep(0.0, .05, min(edge.x, edge.y));
            float lod = clamp(rough * 5.0, 0.0, 5.0);
            vec3 sceneColor = textureLod(opaqueLitMap, huv, lod).rgb;
            vec3 skyColor = coreSkySample(skyMap, dir, rough * .25);
            return mix(skyColor, sceneColor, fade);
        }
        lastAlong = along;
    }
    // Fall back to direct background projection behind the object before sky.
    vec4 farClip = view.camera * vec4(origin + dir * max(reach * .5, 1.0), 1.0);
    if (farClip.w > 0.0) {
        vec2 uv = farClip.xy / farClip.w * .5 + .5;
        if (all(greaterThanEqual(uv, vec2(.01))) && all(lessThanEqual(uv, vec2(.99)))) {
            float lod = clamp(rough * 4.0, 0.0, 4.0);
            vec2 edge = min(uv, 1.0 - uv);
            float fade = smoothstep(.01, .08, min(edge.x, edge.y));
            return mix(coreSkySample(skyMap, dir, rough * .25), textureLod(opaqueLitMap, uv, lod).rgb, fade);
        }
    }
    return coreSkySample(skyMap, dir, rough * .25);
}
#endif

void main() {
    CoreIn fragIn = CoreIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w),
                           vWorldPoint, vNormal, vAlbedo, vFinish, vReflection, vEmission, vTag, vLightClip, vLocal);
    vec4 lightClip = vLightClip;
#if ASHEN_LINEAR
    bool figure = vFinish.z < 0.0;
    bool smoke = vFinish.z > 1.5;
#else
    bool figure = false;
    bool smoke = false;
#endif
    if (figure) {
        // An offset along the sculpted normal reduces self-shadow speckle.
        lightClip += view.sunMatrix * vec4(normalize(vNormal) * .0013, 0.0);
        lightClip.z -= .00022 * lightClip.w;
    }
    float lit = coreVisibility(lightClip, view.viewportAndFlags.z > 0.0);
    if (figure && view.viewportAndFlags.z > 0.0) {
        // Smooth the contact transition over the cheek and under the eyebrows.
        vec3 uvw = lightClip.xyz / lightClip.w * .5 + .5;
        int side = textureSize(shadowMap, 0).x;
        float cover = 0.0;
        for (int i = 0; i < 24; i++) {
            float a = float(i) * 2.399963;
            vec2 d = .85 * sqrt(float(i)) * vec2(cos(a), sin(a));
            ivec2 at = clamp(ivec2(uvw.xy * float(side) + d), ivec2(0), ivec2(side - 1));
            cover += smoothstep(.00015, .0028, uvw.z - texelFetch(shadowMap, at, 0).r);
        }
        lit = 1.0 - cover * (1.0 / 24.0);
    }
    float mirrorMode = view.viewportAndFlags.w;
    vec3 p = vWorldPoint;
    vec3 px = dFdx(p), py = dFdy(p);
    float coverage = max(1.0, view.shutter.w);
    float footprint = sqrt(max(dot(px, px), dot(py, py)) / coverage);
    if (mirrorMode < 0.0 && (p.z < view.eyeAndPlane.w + .002 || vReflection > 0.0))
        discard;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = view.eyeAndPlane.xyz - p;
    vec3 v = normalize(eyeVector);
    if (smoke) {
        // Smooth alpha-blended smoke is rendered in smoke.frag; skip opaque draw.
        discard;
    }
    vec3 optics = (figure || smoke) ? vec3(0.0) : coreOptics(vOptics);
    float transmission = optics.x, brush = optics.y;
    float roughness = figure ? .57 : vFinish.x;
    float metalness = figure ? 0.0 : vFinish.y;
    float emission = vEmission;
#if ASHEN_LINEAR
    float variation = (smoke ? 0.0 : max(0.0, vFinish.z)) * (
        .55 * (coreGrain(p * 2.5) - .5) * (1.0 - smoothstep(.4, 1.4, footprint * 2.5)) +
        .38 * (coreGrain(p * 18.0) - .5) * (1.0 - smoothstep(.4, 1.4, footprint * 18.0)));
#else
    float variation = max(0.0, vFinish.z) * (.55 * (coreGrain(p * 2.5) - .5) + .38 * (coreGrain(p * 18.0) - .5));
#endif
    vec3 base = vAlbedo * (1.0 + variation);
    float clear = 0.0;
    bool unlit = false;
    // A figure brought from a picture keeps the picture's own light.
    if (vFinish.z < -7.5 && vFinish.z > -8.5 && vFinish.x < .5) {
        unlit = true;
        base = onScreen(vAlbedo);
    }
    // ASHEN_MATERIAL
    if (clear > 0.0 && coreShuffle(gl_FragCoord.xy, view.shutter.z) < clear) {
        discard;
    }
#if ASHEN_LINEAR
    CoreEmitter emitter = coreEmitter(p);
    vec3 light = emitter.direction;
    float spread = emitter.spread;
    float nl = max(dot(n, light), 0.0);
    if (spread > 0.0) {
        // Smooth the terminator over the angular diameter of the area source.
        float facingLight = dot(n, light);
        if (facingLight < spread) {
            float edge = max(0.0, facingLight + spread);
            nl = edge * edge / (4.0 * spread);
        }
    }
    vec3 sunEnergy = emitter.energy;
#else
    vec3 light = view.directionAndPower.xyz;
    float spread = 0.0;
    float nl = max(dot(n, light), 0.0);
    vec3 sunEnergy = view.directionAndPower.w * view.sunlightAndAmbient.xyz;
#endif
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    vec3 halfDir = (light + v) * rsqrt(max(1.e-8, dot(light + v, light + v)));
    float power = mix(170.0, 5.0, roughness * roughness);
#if ASHEN_LINEAR
    // Convolve narrow specular lobes with the local angular footprint.
    vec3 hx = dfdx(n - halfDir), hy = dfdy(n - halfDir);
    float variance = min(.04, (dot(hx, hx) + dot(hy, hy)) / (24.0 * coverage)) + spread * spread * .0625;
    float filteredPower = power / (1.0 + power * variance);
    float shine = pow(saturate(dot(n, halfDir)), filteredPower) * (filteredPower + 2.0) / (power + 2.0);
    if (brush > 0.0) {
        // Anisotropic brushed metal strokes with footprint-filtered grooves.
        vec3 tangent = brushAxis(n);
        vec3 streak = cross(n, tangent);
        float stretch = 1.0 + 4.0 * brush;
        vec2 lobe = power * vec2(stretch, 1.0 / stretch);
        vec2 cone = lobe / (1.0 + lobe * variance);
        vec2 hv = vec2(dot(halfDir, tangent), dot(halfDir, streak));
        shine = exp(-.5 * dot(cone, hv * hv)) * sqrt(cone.x * cone.y) / power *
                smoothstep(0.0, .25, dot(n, halfDir));
        vec2 width = vec2(dot(px, streak), dot(py, streak));
        float lines = filteredWave(dot(p, streak) * 2700.0, width * 2700.0, coverage);
        base *= 1.0 + .11 * brush * lines;
    }
#else
    float variance = 0.0;
    float shine = pow(max(dot(n, halfDir), 0.0), power);
#endif
    vec3 spec = mix(vec3(.055), base, metalness) * (1.0 - .72 * roughness) * shine;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    vec3 ambient = view.sunlightAndAmbient.w * sky * base;
    vec3 direct = lit * sunEnergy * (base * nl + spec * nl * 2.8);
    vec3 sheen = metalness * (.08 + .28 * rim) * sky * base;
    if (figure) {
        if (vFinish.z < -8.5) {
            vec3 shadeN = (vFinish.z < -10.5 && vFinish.z > -11.5)
                ? normalize(v - normalize(vNormal) * dot(v, normalize(vNormal)))
                : n;
            direct = livingSurface(base, vFinish, shadeN, vNormal, v, p, light, lit, sunEnergy, vec3(0.0), spread);
        } else {
            direct = figureSurface(base, vFinish, n, v, light, lit, sunEnergy, vec3(0.0), spread);
        }
        sheen = vec3(0.0);
    }
#if ASHEN_LINEAR
    // Analytic capsule and point room lamps (up to 16).
    int lampCount = int(view.room.x);
    if (!unlit && !smoke && lampCount > 0) {
        for (int i = 0; i < 16; ++i) {
            if (i >= lampCount) break;
            CoreLamp lp = view.lamps[i];
            vec3 q = closestLampPoint(lp, p);
            vec3 d = q - p;
            float d2 = dot(d, d);
            vec3 ldir = d * rsqrt(max(d2, 1e-8));
            float facing = max(dot(n, ldir), 0.0);
            vec3 le = lp.energy.rgb / max(.01, d2 + lp.from.w * lp.from.w);
            if (facing <= 0.0 || max(le.r, max(le.g, le.b)) * facing < .0004) continue;
            float lwidth = lp.from.w * lp.from.w / max(d2, .01);
            float sharp = power / (1.0 + power * (variance + .25 * lwidth));
            float lshine = pow(saturate(dot(n, normalize(ldir + v))), sharp) * (sharp + 2.0) / (power + 2.0);
            direct += le * facing * (base + 2.8 * lshine * (1.0 - .72 * roughness) * mix(vec3(.055), base, metalness));
        }
    }
    if (smoke) {
        ambient = base * (.82 * view.sunlightAndAmbient.w);
        direct = base * (.23 * sunEnergy);
        sheen = vec3(0.0);
    }
    float fresnel = .04 + .96 * pow(1.0 - saturate(abs(dot(n, v))), 5.0);
    if (transmission > 0.0) {
        vec3 faceNormal = dot(n, v) < 0.0 ? -n : n;
        vec3 dir = refract(-v, faceNormal, 1.0 / 1.5);
        float wall = optics.z > 0.0 ? optics.z : .008;
#if ASHEN_SCREEN
        vec3 through = vec3(0.0);
        if (transmissivePass == 1) {
            float reach = clamp(length(eyeVector) * 1.5, .5, 8.0);
            if (roughness < .25) {
                // Chromatic dispersion across R/G/B with valid outward faceNormal.
                const vec3 iors = vec3(1.48, 1.50, 1.525);
                for (int c = 0; c < 3; ++c) {
                    vec3 inDir = refract(-v, faceNormal, 1.0 / iors[c]);
                    if (dot(inDir, inDir) < .05) {
                        through[c] = coreSkySample(skyMap, reflect(-v, faceNormal), roughness * .2)[c];
                    } else {
                        vec3 exitOrigin = p + inDir * wall;
                        through[c] = traceScreenRefract(exitOrigin, inDir, roughness, reach)[c];
                    }
                }
            } else if (dot(dir, dir) < .05) {
                through = coreSkySample(skyMap, reflect(-v, faceNormal), roughness * .2);
            } else {
                through = traceScreenRefract(p + dir * wall, dir, roughness, reach);
            }
            through *= glassFilter(base, wall);
        } else {
            vec3 env = coreSkySample(skyMap, dir, roughness * .25);
            through = env * glassFilter(base, wall);
        }
        direct = mix(direct, (1.0 - fresnel) * through + spec * nl * lit * sunEnergy, transmission);
        ambient *= (1.0 - transmission);
        sheen *= (1.0 - transmission);
#else
        vec3 env = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, saturate(dir.z));
        vec3 through = pow(max(env, vec3(0.0)), vec3(2.2)) * glassFilter(base, wall);
        through = mix(through, sky, fresnel);
        direct = mix(direct, through + spec * nl * lit * sunEnergy, transmission);
        ambient *= (1.0 - transmission);
        sheen *= (1.0 - transmission);
#endif
    }
    if (unlit) {
        direct = base;
        ambient = vec3(0.0);
        sheen = vec3(0.0);
    }
#endif
    // Same order of additions as the standard pass always used.
    vec3 radiance = ambient + direct;
    radiance += sheen;
    radiance += emission * base;
    direct += emission * base;
#if ASHEN_LINEAR
    vec3 rgb = coreGamma(radiance);
#else
    vec3 rgb = pow(1.0 - exp(-max(radiance, vec3(0.0))), vec3(1.0 / 2.2));
#endif
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * length(eyeVector)));
    vec3 reflected = vec3(0.0);
    float mirrorWeight = 0.0;
    if (mirrorMode > 0.0 && vReflection > 0.0) {
        float t = view.zenithAndTime.w;
#if ASHEN_LINEAR
        vec2 across = vec2(px.x, py.x), along = vec2(px.y, py.y);
        float w1 = filteredWave(p.y * 4.3 + p.x * .69 + t * 1.4, along * 4.3 + across * .69, coverage);
        float w2 = filteredWave(p.y * 11.7 - p.x * 1.4 - t * 1.85, along * 11.7 - across * 1.4, coverage);
#else
        float w1 = sin(p.y * 4.3 + p.x * .69 + t * 1.4);
        float w2 = sin(p.y * 11.7 - p.x * 1.4 - t * 1.85);
#endif
        vec2 uv = gl_FragCoord.xy / view.viewportAndFlags.xy;
        // OpenGL targets are bottom-up, so the vertical ripple has the opposite
        // sign to Metal's top-down version. Both move the image the same way.
        vec2 ripple = vec2(.0018 * (w1 + w2 * .44), .0052 * (w1 + w2 * .62)) / (1.0 + .025 * length(eyeVector));
        reflected = textureLod(mirrorMap, clamp(uv + ripple, vec2(.002), vec2(.998)), 0.0).rgb;
#if ASHEN_LINEAR
        reflected = coreGamma(reflected);
#endif
        float grazing = 1.0 - abs(dot(n, v));
        mirrorWeight = vReflection * (.20 + .79 * grazing * grazing);
        rgb = mix(rgb, reflected, mirrorWeight);
    }
#if ASHEN_SCREEN
    vec3 drawn = rgb;
#endif
    float mark = 0.0;
    // ASHEN_SURFACE
    if (clear > 0.0 && coreShuffle(gl_FragCoord.xy, view.shutter.z) < clear) {
        discard;
    }
#if ASHEN_SCREEN
    // With reflections drawn, metals take most of their colour from what they
    // reflect, so their diffuse share drops as it would on a real metal.
    float diffuseShare = (1.0 - .6 * metalness) * (1.0 - transmission);
    vec3 sunDiffuse = lit * sunEnergy * base * nl;
    if (!figure && !unlit && !smoke && transmission <= 0.0) direct -= sunDiffuse * (1.0 - diffuseShare);
    ambient *= diffuseShare;
    if (mirrorMode < 0.0) {
        // The mirror view needs finished colour.
        fragColor = vec4(coreLinear(rgb), 1.0 - saturate(mark));
        gAmbient = vec4(0.0, 0.0, 0.0, length(eyeVector));
        gNormal = vec4(n, -1.0);
        gMaterial = vec4(base, 0.0);
        gMirror = gHook = vec4(0.0);
    } else {
        fragColor = vec4(direct, 1.0 - saturate(mark));
        gAmbient = vec4(ambient, length(eyeVector));
        gNormal = vec4(n, (figure || smoke) ? 1.0 : (unlit ? -1.0 : clamp(roughness, 0.0, 1.0)));
        gMaterial = vec4(base, (figure || smoke || transmission > 0.0) ? 0.0 : metalness);
        gMirror = vec4(coreLinear(reflected), mirrorWeight);
        // Hook delta RGB survives screen-space lighting; A carries transmission mask.
        gHook = vec4(coreLinear(rgb) - coreLinear(drawn), transmission);
    }
#elif ASHEN_LINEAR
    fragColor = vec4(coreLinear(rgb), 1.0 - saturate(mark));
#else
    fragColor = vec4(rgb, 1.0 - saturate(mark));
#endif
}

//// smoke.frag
// Smooth alpha-blended volumetric smoke pass (eliminates low-subframe stipple grain).
in vec3 vWorldPoint;
in vec3 vNormal;
in vec3 vAlbedo;
in vec3 vFinish;
in float vEmission;
out vec4 fragColor;
#if ASHEN_SCREEN
uniform sampler2D opaqueDepthMap;
#endif

void main() {
    vec3 p = vWorldPoint;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = view.eyeAndPlane.xyz - p;
    float dist = length(eyeVector);
    vec3 v = eyeVector / max(dist, 1e-6);
    float profile = saturate(abs(dot(n, v)));
    float density = .85 + .3 * coreGrain(p * 3.5 + vFinish.z);
    float alpha = clamp(.068 * profile * profile * density, 0.0, .35);
#if ASHEN_SCREEN
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(opaqueDepthMap, 0));
    float sceneDepth = textureLod(opaqueDepthMap, uv, 0.0).r;
    if (sceneDepth < 1.0) {
        float sceneDist = length(view.eyeAndPlane.xyz - coreWorldAt(uv, sceneDepth));
        alpha *= smoothstep(0.0, .18, sceneDist - dist);
    }
#endif
    if (alpha < .002) discard;
    CoreEmitter emitter = coreEmitter(p);
    float forward = pow(saturate(dot(-v, emitter.direction)), 4.0);
    vec3 lit = vAlbedo * (.82 * view.sunlightAndAmbient.w + (.26 + .22 * forward) * emitter.energy + vEmission);
    vec3 rgb = coreGamma(lit);
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * dist));
    fragColor = vec4(coreLinear(rgb), alpha);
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

//// light.frag
// Direct plus sky light with a mip chain for rough reflections and bounce light,
// plus an exact opaque depth copy for glass refraction and soft smoke depth fade.
layout(location = 0) out vec4 fragColor;
layout(location = 1) out float opaqueDepth;
uniform sampler2D depthMap;
uniform sampler2D directMap;
uniform sampler2D ambientMap;
uniform sampler2D bounceMap;
uniform sampler2D materialMap;
uniform sampler2D reflectionMap;
uniform sampler2D occlusionMap;
uniform int useIndirect;
void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(directMap, g, 0).rgb + texelFetch(ambientMap, g, 0).rgb;
    if (useIndirect == 1) {
        float depth = texelFetch(depthMap, g, 0).r;
        if (depth < 1.0) {
            vec3 base = texelFetch(materialMap, g, 0).rgb;
            float open = texelFetch(occlusionMap, g, 0).r;
            vec3 bounce = texelFetch(bounceMap, g, 0).rgb;
            vec4 refl = texelFetch(reflectionMap, g, 0);
            c += base * bounce * open + refl.rgb * .35;
        }
    }
    float peak = max(c.r, max(c.g, c.b));
    fragColor = vec4(c * min(1.0, 8.0 / max(peak, 1e-4)), 1.0);
    opaqueDepth = texelFetch(depthMap, g, 0).r;
}

//// ao.frag
// Multi-scale hemisphere ambient occlusion (R) and screen-space contact shadows (G).
// Interleaved Gradient Noise keeps patterns temporally stable across video frames.
out vec4 fragColor;
uniform sampler2D depthMap;
uniform sampler2D normalMap;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = vec4(1.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    float dist = length(view.eyeAndPlane.xyz - p);
    float radiusNear = clamp(.018 * dist, .08, .55);
    float radiusFar = clamp(.045 * dist, .25, 2.0);
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    float spin = 6.2831853 * coreShuffle(vec2(g), view.shutter.z * 3.0);
    float hidden = 0.0;
    const int TAPS = 16;
    for (int i = 0; i < TAPS; ++i) {
        float u = (float(i) + coreShuffle(vec2(g), float(i) + 1.0 + view.shutter.z * 11.0)) / float(TAPS);
        float a = spin + float(i) * 2.3999632;
        float r = sqrt(u);
        vec3 d = t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - u));
        // Alternate near crevice and broad architectural radii.
        float radius = (i & 1) == 0 ? radiusNear : radiusFar;
        float scale = mix(.15, 1.0, fract(u * 7.31 + .5));
        vec3 q = p + n * (.02 * radius) + d * radius * scale;
        vec4 clip = view.camera * vec4(q, 1.0);
        if (clip.w <= 0.0) continue;
        vec2 suv = clip.xy / clip.w * .5 + .5;
        if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) continue;
        float scene = textureLod(depthMap, suv, 0.0).r;
        if (scene >= 1.0) continue;
        vec3 s = coreWorldAt(suv, scene);
        float gap = length(view.eyeAndPlane.xyz - q) - length(view.eyeAndPlane.xyz - s);
        hidden += step(.012 * radius, gap) * (1.0 - smoothstep(radius * .5, radius * 1.6, gap));
    }
    float open = pow(saturate(1.0 - hidden / float(TAPS)), 1.75);

    // Screen-space contact shadow ray march toward the key emitter.
    float contact = 1.0;
    if (view.viewportAndFlags.z > 0.0) {
        CoreEmitter emitter = coreEmitter(p);
        float nl = dot(n, emitter.direction);
        if (nl > 0.02) {
            float reach = clamp(.12 * dist, .06, .65);
            float stride = reach / 12.0;
            float jitter = coreShuffle(vec2(g), 57.0 + view.shutter.z * 5.0);
            float blocked = 0.0;
            float thick = max(stride * 2.5, .04 + .12 * reach);
            for (int i = 0; i < 12; ++i) {
                float along = stride * (float(i) + .5 + .5 * jitter);
                vec3 q = p + n * (.004 * dist + .004) + emitter.direction * along;
                vec4 clip = view.camera * vec4(q, 1.0);
                if (clip.w <= 0.0) break;
                vec2 suv = clip.xy / clip.w * .5 + .5;
                if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) break;
                float scene = textureLod(depthMap, suv, 0.0).r;
                if (scene >= 1.0) continue;
                float gap = length(view.eyeAndPlane.xyz - q) - length(view.eyeAndPlane.xyz - coreWorldAt(suv, scene));
                if (gap > .0008 * dist + .002 && gap < thick) {
                    blocked = 1.0 - along / reach;
                    break;
                }
            }
            contact = 1.0 - .85 * blocked * smoothstep(.02, .18, nl);
        }
    }
    fragColor = vec4(open, contact, 1.0, 1.0);
}

//// trace
// Shared screen-space ray march for reflections and bounce light.
uniform sampler2D depthMap;
uniform sampler2D litMap;

float coreTraceHash(vec2 pixel, float salt) {
    return coreShuffle(pixel, view.shutter.z * 7.0 + salt);
}

float coreGap(vec3 q, out vec2 uv, out bool inside) {
    vec4 clip = view.camera * vec4(q, 1.0);
    inside = clip.w > 0.0;
    uv = clip.xy / max(clip.w, 1e-6) * .5 + .5;
    inside = inside && all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
    if (!inside) return -1.0;
    float depth = textureLod(depthMap, uv, 0.0).r;
    if (depth >= 1.0) return -1e9;
    return length(view.eyeAndPlane.xyz - q) - length(view.eyeAndPlane.xyz - coreWorldAt(uv, depth));
}

// March from p along d for up to reach metres. Returns hit uv and fade weight.
vec3 coreTrace(vec3 p, vec3 d, float reach, int steps, float jitter) {
    float stride = reach / float(steps);
    float lastAlong = 0.0;
    for (int i = 0; i < 96; ++i) {
        if (i >= steps) break;
        float along = stride * (float(i) + jitter) * (1.0 + float(i) * .055);
        if (along > reach) break;
        vec2 uv;
        bool inside;
        float gap = coreGap(p + d * along, uv, inside);
        if (!inside) break;
        if (gap > 0.0) {
            float a = lastAlong, b = along;
            for (int k = 0; k < 6; ++k) {
                float m = (a + b) * .5;
                vec2 muv;
                bool min_;
                if (coreGap(p + d * m, muv, min_) > 0.0) b = m; else a = m;
            }
            vec2 huv;
            bool hin;
            float hgap = coreGap(p + d * b, huv, hin);
            // Distance-scaled thickness avoids false hits behind foreground silhouettes.
            float thickness = .035 + b * .025 + (b - a) * 1.8;
            if (hin && hgap < thickness) {
                vec2 edge = min(huv, 1.0 - huv);
                float fade = smoothstep(0.0, .06, min(edge.x, edge.y)) * (1.0 - smoothstep(.7 * reach, reach, b));
                return vec3(huv, fade);
            }
        }
        lastAlong = along;
    }
    return vec3(0.0);
}

vec3 coreLight(vec2 uv, float lod) {
    return textureLod(litMap, uv, lod).rgb;
}

//// ssr.frag
// Screen-space reflections with GGX microfacet jitter and mip-filtered roughness.
out vec4 fragColor;
uniform sampler2D normalMap;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0 || normal.w > .85) { fragColor = vec4(0.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    vec3 v = normalize(view.eyeAndPlane.xyz - p);
    float rough = normal.w;
    float a = .15 * rough * rough;
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    float dist = length(view.eyeAndPlane.xyz - p);
    float reach = clamp(dist * 3.0, 8.0, 80.0);
    int samples = (rough > .06 && view.weather.z >= 8.0) ? 2 : 1;
    vec4 sum = vec4(0.0);
    for (int s = 0; s < 2; ++s) {
        if (s >= samples) break;
        float u1 = coreTraceHash(vec2(g), 1.0 + float(s) * 19.0);
        float u2 = coreTraceHash(vec2(g), 2.0 + float(s) * 23.0);
        float cosT = sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1));
        float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        vec3 h = normalize(t * (sinT * cos(6.2831853 * u2)) + b * (sinT * sin(6.2831853 * u2)) + n * cosT);
        vec3 r = reflect(-v, h);
        if (dot(r, n) <= 0.0) r = reflect(-v, n);
        vec3 hit = coreTrace(p + n * (.004 * dist), r, reach, 64, coreTraceHash(vec2(g), 3.0 + float(s) * 31.0));
        if (hit.z > 0.0) {
            float travel = length((hit.xy - uv) * size);
            float lod = log2(max(1.0, rough * rough * travel * .9));
            sum += vec4(coreLight(hit.xy, lod) * hit.z, hit.z);
        }
    }
    fragColor = sum / float(samples);
}

//// gi.frag
// One diffuse bounce using a cosine-weighted Fibonacci hemisphere.
out vec4 fragColor;
uniform sampler2D normalMap;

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
    float dist = length(view.eyeAndPlane.xyz - p);
    float reach = clamp(dist * .45, 1.5, 12.0);
    int rays = int(max(1.0, view.weather.z));
    float phase = 6.2831853 * coreShuffle(vec2(g), view.shutter.z * 5.0);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 64; ++i) {
        if (i >= rays) break;
        float r2 = (float(i) + .5) / float(rays);
        float a = phase + float(i) * 2.39996323;
        float r = sqrt(r2);
        vec3 d = t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - r2));
        vec3 hit = coreTrace(p + n * (.006 * dist), d, reach, 20, coreTraceHash(vec2(g), 83.0 + float(i)));
        if (hit.z > 0.0) sum += coreLight(hit.xy, 2.0) * hit.z;
    }
    fragColor = vec4(sum / float(rays), 1.0);
}

//// denoise.frag
// Edge-stopping 2-pass a-trous wavelet filter using G-buffer eye distance and normals.
// mode 0 = AO + contact shadow, mode 1 = SSR (roughness-adaptive), mode 2 = diffuse GI.
out vec4 fragColor;
uniform sampler2D sourceMap;
uniform sampler2D depthMap;
uniform sampler2D ambientMap;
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
    float here = texelFetch(ambientMap, g, 0).a;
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
            float there = texelFetch(ambientMap, q, 0).a;
            float w = k[i + 1] * k[j + 1]
                    * pow(max(dot(normalize(qn.xyz), n), 0.0), normalPower)
                    * exp(-abs(there - here) / distSigma);
            if (mode == 1 && (i != 0 || j != 0)) w *= spread;
            sum += texelFetch(sourceMap, q, 0) * w;
            weight += w;
        }
    }
    fragColor = weight > 0.0 ? sum / weight : center;
}

//// compose.frag
// Combines denoised AO, contact shadows, reflections, bounce light, fog and water mirror.
out vec4 fragColor;
uniform sampler2D depthMap;
uniform sampler2D directMap;
uniform sampler2D ambientMap;
uniform sampler2D normalMap;
uniform sampler2D materialMap;
uniform sampler2D mirrorMap;
uniform sampler2D occlusionMap;
uniform sampler2D reflectionMap;
uniform sampler2D bounceMap;
uniform sampler2D skyMap;
uniform sampler2D hookMap;

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec4 directData = texelFetch(directMap, g, 0);
    vec3 direct = directData.rgb;
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = directData; return; }
    vec4 ambient = texelFetch(ambientMap, g, 0);
    vec4 material = texelFetch(materialMap, g, 0);
    vec4 mirror = texelFetch(mirrorMap, g, 0);
    vec4 hookData = texelFetch(hookMap, g, 0);
    float trans = hookData.a;
    vec3 n = normalize(normal.xyz);
    vec2 size = vec2(textureSize(depthMap, 0));
    vec3 p = coreWorldAt((vec2(g) + .5) / size, depth);
    vec3 v = normalize(view.eyeAndPlane.xyz - p);
    vec3 base = material.rgb;
    float metal = material.a, rough = normal.w;
    int mode = int(view.finish.w); // 1 reflections, 2 reflections and bounce light
    vec2 occ = texelFetch(occlusionMap, g, 0).rg;
    float open = occ.r;
    float contact = occ.g;
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    vec3 sheen = metal * (.08 + .28 * rim) * sky * base;
    vec3 color = direct * mix(1.0, contact, 1.0 - trans);
    if (trans <= 0.0) {
        color += ambient.rgb * open;
        if (mode >= 2) {
            color += base * texelFetch(bounceMap, g, 0).rgb * open;
        }
    }
    vec4 seen = rough <= .85 ? texelFetch(reflectionMap, g, 0) : vec4(0.0);
    float cosine = saturate(dot(n, v));
    vec3 f0 = mix(vec3(.04), base, metal);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0) * (1.0 - rough) * (1.0 - rough);
    float gloss = 1.0 - smoothstep(.25, .85, rough);
    vec3 mirrored = seen.a > 0.0 ? seen.rgb / seen.a : vec3(0.0);
    vec3 r = reflect(-v, n);
    vec3 around = coreSkySample(skyMap, r, rough) * mix(1.0, .35, smoothstep(0.0, -.25, r.z));
    float env = 1.0 - smoothstep(.55, 1.0, rough);
    vec3 missed = max(sheen, fresnel * around * env) * mix(open, 1.0, trans);
    color += mix(missed, fresnel * mirrored, seen.a * gloss);
    // Fog and the planar water mirror, as the standard pass applies them.
    vec3 rgb = coreGamma(color);
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * ambient.a));
    rgb = mix(rgb, coreGamma(mirror.rgb), mirror.a);
    fragColor = vec4(max(coreLinear(rgb) + hookData.rgb, vec3(0.0)), directData.a);
}

//// integrate.frag
// Film: each subframe adds its share of the running mean (additive blending).
out vec4 fragColor;
uniform sampler2D coreImage;
void main() {
    vec4 sample_ = texelFetch(coreImage, ivec2(gl_FragCoord.xy), 0);
    vec3 c = clamp(sample_.rgb, 0.0, 65504.0);
    fragColor = vec4(c, saturate(sample_.a)) / max(view.shutter.w, 1.0);
}

//// highlights.frag
// Half-resolution highlights for the film bloom, before the mip chain is built.
out vec4 fragColor;
uniform sampler2D coreImage;
void main() {
    ivec2 limit = textureSize(coreImage, 0) - 1;
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec3 c = clamp(texelFetch(coreImage, min(2 * p + ivec2(i & 1, i >> 1), limit), 0).rgb, 0.0, 32.0);
        float peak = max(c.r, max(c.g, c.b));
        sum += c * smoothstep(.40, 1.65, peak);
    }
    fragColor = vec4(sum * .25, 1.0);
}

//// post.frag
// One pass per output pixel, like corePack. xy and image reads are top-down.
in vec2 ndc;
out vec4 fragColor;
uniform sampler2D coreImage;
uniform sampler2D glowMap;

vec4 imageRead(uvec2 at) {
    ivec2 size = textureSize(coreImage, 0);
    return texelFetch(coreImage, ivec2(int(at.x), size.y - 1 - int(at.y)), 0);
}

#if ASHEN_PQ
// Linear Rec.709 -> Rec.2020 -> 203 nits -> soft 400-1000 nit rolloff -> ST 2084 PQ.
vec3 corePQ(vec3 color) {
    vec3 rgb = pow(max(color, vec3(0.0)), vec3(2.2));
    vec3 wide = vec3(dot(rgb, vec3(.627404, .329283, .043313)),
                     dot(rgb, vec3(.069097, .919540, .011363)),
                     dot(rgb, vec3(.016391, .088013, .895596)));
    vec3 nits = wide * 203.0;
    float peak = max(nits.r, max(nits.g, nits.b));
    if (peak > 400.0) nits *= (1000.0 - 600.0 * exp((400.0 - peak) / 600.0)) / peak;
    vec3 m = pow(max(nits * .0001, vec3(0.0)), vec3(2610.0 / 16384.0));
    return pow((3424.0 / 4096.0 + (2413.0 / 128.0) * m) / (1.0 + (2392.0 / 128.0) * m), vec3(2523.0 / 32.0));
}
#endif

vec3 coreGrade(ivec2 g) {
    vec3 c = texelFetch(coreImage, g, 0).rgb;
    ivec2 size = textureSize(coreImage, 0);
#if ASHEN_FILM
    c = max(c, vec3(0.0));
    if (view.finish.y > 0.0) {
        // Bounded local contrast protects stars and graphic edges against ringing.
        ivec2 a = max(g - 1, ivec2(0)), b = min(g + 1, size - 1);
        vec3 near = (texelFetch(coreImage, a, 0).rgb + texelFetch(coreImage, b, 0).rgb +
                     texelFetch(coreImage, ivec2(a.x, b.y), 0).rgb + texelFetch(coreImage, ivec2(b.x, a.y), 0).rgb) * .25;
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
#if !ASHEN_PQ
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
        vec3 bright = texelFetch(coreImage, clamp(g + delta, ivec2(0), size - 1), 0).rgb;
        bloom += min(bright, vec3(8.0)) * smoothstep(1.0, 3.0, max(bright.r, max(bright.g, bright.b)));
    }
    c = clamp((c + bloom * .004) * view.weather.w, vec3(0.0), vec3(4096.0));
#if !ASHEN_PQ
    // A shoulder above middle gray retains bright detail on the SDR preview.
    c = (c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14);
#endif
    c = pow(c, vec3(1.0 / 2.2));
#endif
    return c;
}

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(coreImage, 0);
    uvec2 xy = uvec2(uint(g.x), uint(size.y - 1 - g.y));
    vec3 color = coreGrade(g);
    float mark = 1.0 - saturate(texelFetch(coreImage, g, 0).a);
    // ASHEN_POST
#if ASHEN_PQ
    color = corePQ(color);
#elif ASHEN_FILM && !ASHEN_16BIT
    // Fixed, zero-centred triangular dither keeps smooth 8-bit skies from banding.
    float noise = studioHash(vec3(vec2(xy), .93)) - studioHash(vec3(vec2(xy), 4.37));
    color += noise / 255.0;
#endif
    fragColor = vec4(saturate(color), 1.0);
}
