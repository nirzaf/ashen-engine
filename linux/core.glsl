//// prelude
// OpenGL 4.1 port of the Ashen Core Metal shaders in mac/metal/Core.metal,
// themselves a port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
//
// Sections start with "//// name". The prelude goes into every stage and the
// fragment section into every fragment stage. The host keeps the Metal layout:
// three column-major matrices then nine vec4 values per view. The host adds
// ASHEN_LINEAR, ASHEN_FILM and ASHEN_SCREEN defines after the version line:
// linear light for film effects, the film finish, and the screen-space
// lighting passes (ambient occlusion, reflections and one diffuse bounce).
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

// Generated characters store local millimetres or iris coordinates in finish.xy.
// Translated from figureSurface in mac/metal/Core.metal.
vec3 figureSurface(vec3 albedo, vec3 finish, vec3 n, vec3 v, vec3 light,
                            float lit, vec3 sun, vec3 fill) {
    int part = int(round(-finish.z));
    vec2 uv = finish.xy;
    float rim = pow(1.f-saturate(dot(n,v)), 3.f);
    float nl = dot(n,light);
    float nh = saturate(dot(n,normalize(v+light)));
    vec3 base = albedo;
    vec3 diffuse = vec3(saturate(nl));
    vec3 spec = vec3(.02f*pow(nh,22.f));
    vec3 extra = vec3(0);
    float footprint = max(length(dfdx(uv)), length(dfdy(uv)));
    if (part==1 || part==2) {
        // Wavelength-dependent wrap and a broader secondary specular lobe.
        vec3 wrap = vec3(.38f,.22f,.16f);
        diffuse = saturate((nl+wrap)/(1.f+wrap));
        float grain = coreGrain(vec3(uv*3.8f,5.f))-.5f;
        float pore = grain*(1.f-smoothstep(.12f,.6f,footprint));
        float mottling = coreGrain(vec3(uv*.34f,11.f))-.5f;
        float freckles = smoothstep(.82f,.94f,coreGrain(vec3(uv*.49f,87.f)))*
                         (1.f-smoothstep(.4f,1.2f,footprint));
        base *= 1.f-freckles*vec3(.14f,.24f,.26f);
        base *= 1.f+pore*.15f+mottling*vec3(.07f,.13f,.13f);
        spec = vec3(.037f*pow(nh,28.f)+(part==2?.13f:.069f)*pow(nh,165.f))*(1.f+pore);
        extra = base*(.14f*rim+vec3(.18f,.043f,.02f)*pow(saturate(-nl),3.f)*rim)*sun;
    } else if (part==3) {
        float strand = .5f+.5f*sin(uv.x*5.f+4.f*coreGrain(vec3(uv*.5f,1)))*
                       (1.f-smoothstep(.32f,1.4f,footprint));
        base *= .75f+.5f*strand;
        spec = (.01f+.06f*strand)*vec3(pow(nh,38.f));
        extra = (.024f+base*.31f)*rim*(.3f+.7f*strand);
    } else if (part==4) {
        float r=length(uv), angle=atan2(uv.y,uv.x);
        float w=clamp(footprint,.012f,.28f);
        float fibre = coreGrain(vec3(uv/max(.04f,r)*46.f,r*3.f));
        vec3 iris = base*(.56f+.82f*fibre+.16f*sin(61.f*angle+5.f*r));
        iris *= 1.f-.68f*smoothstep(.74f,.98f,r);
        iris = mix(vec3(.003f,.002f,.005f),iris,smoothstep(.38f-w,.38f+w,r));
        base = mix(iris,vec3(.63f,.57f,.53f),smoothstep(.98f-w,1.f+w,r));
        base *= (.91f-.54f*smoothstep(.04f,.94f,uv.y))*
                (1.f-.37f*smoothstep(.86f,2.32f,r));
        float glint = length(uv-vec2(-.32f,.34f));
        extra = vec3(1.35f)*(1.f-smoothstep(.08f,.13f+w,glint))
              + vec3(.54f)*(1.f-smoothstep(.02f,.07f+w,length(uv-vec2(.27f,.28f))));
        spec = vec3(.012f*pow(nh,32.f));
    } else if (part==5) {
        float weave=sin(uv.x*4.f)*sin(uv.y*4.f);
        base *= 1.f+.06f*weave*(1.f-smoothstep(.24f,.8f,footprint));
        extra = rim*(base*.36f+.017f);
        spec *= .26f;
    } else if (part==7) {
        spec = vec3(0);
    }
    return base*fill + lit*sun*(base*diffuse+spec*saturate(3.f*nl)) + extra;
}



// Screen-space lighting reads positions back from the depth buffer.
vec3 coreWorldAt(vec2 uv, float depth) {
    vec4 p = view.inverseCamera * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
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
        float sparkle = exp(-d * d * 62.0) * smoothstep(.87, 1.0, h);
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
in vec3 local;
out vec3 vWorldPoint;
out vec3 vNormal;
out vec3 vAlbedo;
out vec3 vFinish;
out float vReflection;
out float vEmission;
// Hooks compare tags with ==. Interpolation can turn 5 into 4.9999995.
flat out float vTag;
out vec3 vLocal; // the mesh's own coordinates
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec4 vLightClip;
void main() {
    vec3 at = point, facing = normal, tint = albedo;
    float glow = emission;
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
in vec3 vLocal;
centroid in vec4 vLightClip;
layout(location = 0) out vec4 fragColor;
#if ASHEN_SCREEN
// Direct light goes to fragColor; the rest lets later passes add occlusion,
// reflections and bounce light before fog and the planar water mirror.
layout(location = 1) out vec4 gAmbient;  // sky light reaching the surface, eye distance
layout(location = 2) out vec4 gNormal;   // world normal, roughness (-1: keep as drawn)
layout(location = 3) out vec4 gMaterial; // base colour, metalness
layout(location = 4) out vec4 gMirror;   // planar mirror colour (linear), blend weight
layout(location = 5) out vec4 gHook;     // what a SURFACE hook added, in linear light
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
    if (!enabled || any(lessThan(uv, vec3(0.0))) || any(greaterThan(uv, vec3(1.0)))) return 1.0;
    ivec2 dimensions = textureSize(shadowMap, 0);
    vec2 xy = uv.xy * vec2(dimensions);
    ivec2 center = ivec2(floor(xy));
    vec2 dz = vec2(0.0);
    if (abs(plane.z) > 1e-6 * length(plane))
        dz = -plane.xy / plane.z / vec2(dimensions);
    float tolerance = .000002 + min(dot(abs(dz), vec2(1.0 / 128.0)), .00008);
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
}

void main() {
    CoreIn fragIn = CoreIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w),
                           vWorldPoint, vNormal, vAlbedo, vFinish, vReflection, vEmission, vTag, vLightClip, vLocal);
    vec4 lightClip = vLightClip;
#if ASHEN_LINEAR
    bool figure = vFinish.z < 0.0;
#else
    bool figure = false;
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
    if (mirrorMode < 0.0 && (p.z < view.eyeAndPlane.w + .002 || vReflection > 0.0))
        discard;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = view.eyeAndPlane.xyz - p;
    vec3 v = normalize(eyeVector);
    vec3 light = view.directionAndPower.xyz;
    float nl = max(dot(n, light), 0.0);
    float roughness = figure ? .57 : vFinish.x;
    float metalness = figure ? 0.0 : vFinish.y;
    float variation = max(0.0, vFinish.z) * (.55 * (coreGrain(p * 2.5) - .5) + .38 * (coreGrain(p * 18.0) - .5));
    vec3 base = vAlbedo * (1.0 + variation);
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    float shine = pow(max(dot(n, normalize(light + v)), 0.0), mix(170.0, 5.0, roughness * roughness));
    vec3 spec = mix(vec3(.055), base, metalness) * (1.0 - .72 * roughness) * shine;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    vec3 ambient = view.sunlightAndAmbient.w * sky * base;
    vec3 direct = lit * view.directionAndPower.w * view.sunlightAndAmbient.xyz * (base * nl + spec * nl * 2.8);
    vec3 sheen = metalness * (.08 + .28 * rim) * sky * base;
    if (figure) {
        direct = figureSurface(base, vFinish, n, v, light, lit,
                               view.directionAndPower.w * view.sunlightAndAmbient.xyz, vec3(0.0));
        sheen = vec3(0.0);
    }
    // Same order of additions as the standard pass always used.
    vec3 radiance = ambient + direct;
    radiance += sheen;
    radiance += vEmission * base;
    direct += vEmission * base;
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
        float w1 = sin(p.y * 4.3 + p.x * .69 + t * 1.4);
        float w2 = sin(p.y * 11.7 - p.x * 1.4 - t * 1.85);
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
    float clear = 0.0, mark = 0.0; // Metal only, declared so the same shot compiles
    // ASHEN_SURFACE
#if ASHEN_SCREEN
    // With reflections drawn, metals take most of their colour from what they
    // reflect, so their diffuse share drops as it would on a real metal.
    float diffuseShare = 1.0 - .6 * metalness;
    vec3 sunDiffuse = lit * view.directionAndPower.w * view.sunlightAndAmbient.xyz * base * nl;
    if (!figure) direct -= sunDiffuse * (1.0 - diffuseShare);
    ambient *= diffuseShare;
    if (mirrorMode < 0.0) {
        // The mirror view needs finished colour.
        fragColor = vec4(coreLinear(rgb), 1.0);
        gAmbient = vec4(0.0, 0.0, 0.0, length(eyeVector));
        gNormal = vec4(n, -1.0);
        gMaterial = vec4(base, 0.0);
        gMirror = gHook = vec4(0.0);
    } else {
        fragColor = vec4(direct, 1.0);
        gAmbient = vec4(ambient, length(eyeVector));
        gNormal = vec4(n, figure ? 1.0 : clamp(roughness, 0.0, 1.0));
        gMaterial = vec4(base, figure ? 0.0 : metalness);
        gMirror = vec4(coreLinear(reflected), mirrorWeight);
        // A shot hook's change is added back after the screen-space passes, so a
        // rim glow or tint survives and the surface still gets occlusion and reflections.
        gHook = vec4(coreLinear(rgb) - coreLinear(drawn), 0.0);
    }
#elif ASHEN_LINEAR
    fragColor = vec4(coreLinear(rgb), 1.0);
#else
    fragColor = vec4(rgb, 1.0);
#endif
}

//// ao.frag
// Ambient occlusion: how much of the sky above each point nearby geometry hides.
// Each subframe turns the sample pattern, so the running mean smooths the noise.
out vec4 fragColor;
uniform sampler2D depthMap;
uniform sampler2D normalMap;

float coreAoHash(vec2 pixel, float salt) {
    return studioHash(vec3(pixel, salt + 17.0 * view.shutter.z + 3.1 * view.finish.z));
}

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(depthMap, 0));
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = vec4(1.0); return; }
    vec2 uv = (vec2(g) + .5) / size;
    vec3 p = coreWorldAt(uv, depth);
    vec3 n = normalize(normal.xyz);
    float distance = length(view.eyeAndPlane.xyz - p);
    float radius = clamp(.035 * distance, .18, 1.6);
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
        vec4 clip = view.camera * vec4(q, 1.0);
        if (clip.w <= 0.0) continue;
        vec3 ndc = clip.xyz / clip.w;
        vec2 suv = ndc.xy * .5 + .5;
        if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) continue;
        float scene = texture(depthMap, suv).r;
        if (scene >= 1.0) continue;
        vec3 s = coreWorldAt(suv, scene);
        float sampleDistance = length(view.eyeAndPlane.xyz - q);
        float sceneDistance = length(view.eyeAndPlane.xyz - s);
        float gap = sampleDistance - sceneDistance;
        // Count it when something sits in front of the sample, nearby.
        hidden += step(.012 * radius, gap) * (1.0 - smoothstep(radius * .5, radius * 1.6, gap));
    }
    float open = 1.0 - hidden / float(TAPS);
    fragColor = vec4(vec3(pow(open, 1.8)), 1.0);
}

//// light.frag
// Direct plus sky light, with a mip chain so rough reflections and bounce light
// can read a blurred copy instead of averaging noisy rays.
out vec4 fragColor;
uniform sampler2D directMap;
uniform sampler2D ambientMap;
void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(directMap, g, 0).rgb + texelFetch(ambientMap, g, 0).rgb;
    // Keep single bright pixels from dominating the blurred levels.
    float peak = max(c.r, max(c.g, c.b));
    fragColor = vec4(c * min(1.0, 6.0 / max(peak, 1e-4)), 1.0);
}

//// trace
// Shared screen-space ray march for reflections and bounce light.
uniform sampler2D depthMap;
uniform sampler2D litMap;

float coreTraceHash(vec2 pixel, float salt) {
    return studioHash(vec3(pixel * 1.37, salt + 29.0 * view.shutter.z + 5.3 * view.finish.z));
}

float coreGap(vec3 q, out vec2 uv, out bool inside) {
    // Positive when q lies behind the visible surface at its pixel.
    vec4 clip = view.camera * vec4(q, 1.0);
    inside = clip.w > 0.0;
    uv = clip.xy / max(clip.w, 1e-6) * .5 + .5;
    inside = inside && all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
    if (!inside) return -1.0;
    float depth = textureLod(depthMap, uv, 0.0).r;
    if (depth >= 1.0) return -1e9;
    return length(view.eyeAndPlane.xyz - q) - length(view.eyeAndPlane.xyz - coreWorldAt(uv, depth));
}

// March from p along d for up to reach metres. Returns the hit uv and a weight.
vec3 coreTrace(vec3 p, vec3 d, float reach, int steps, float jitter) {
    float stride = reach / float(steps);
    float lastAlong = 0.0;
    for (int i = 0; i < 96; ++i) {
        if (i >= steps) break;
        float along = stride * (float(i) + jitter) * (1.0 + float(i) * .045);
        if (along > reach) break;
        vec2 uv;
        bool inside;
        float gap = coreGap(p + d * along, uv, inside);
        if (!inside) break;
        if (gap > 0.0) {
            // The ray crossed a surface between the last two points. Refine it.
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
            // Reject a crossing far behind the surface: the ray passed behind it.
            if (hin && hgap < .05 + b * .03 + (b - a) * 2.0) {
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
    // Direct light plus the sky light at the hit, blurred by lod.
    return textureLod(litMap, uv, lod).rgb;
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
    // GGX-shaped spread around the mirror direction.
    // A narrow random spread breaks up banding. The blur of a rough reflection
    // comes from reading a wider level of the light mip chain.
    float a = .15 * rough * rough;
    float u1 = coreTraceHash(vec2(g), 1.0), u2 = coreTraceHash(vec2(g), 2.0);
    float cosT = sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1));
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    vec3 helper = abs(n.z) < .9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(helper, n));
    vec3 b = cross(n, t);
    vec3 h = normalize(t * (sinT * cos(6.2831853 * u2)) + b * (sinT * sin(6.2831853 * u2)) + n * cosT);
    vec3 r = reflect(-v, h);
    if (dot(r, n) <= 0.0) r = reflect(-v, n);
    float distance = length(view.eyeAndPlane.xyz - p);
    float reach = clamp(distance * 3.0, 8.0, 80.0);
    vec3 hit = coreTrace(p + n * (.004 * distance), r, reach, 64, coreTraceHash(vec2(g), 3.0));
    if (hit.z <= 0.0) { fragColor = vec4(0.0); return; }
    float travel = length((hit.xy - uv) * size);
    float lod = log2(max(1.0, rough * rough * travel * .9));
    fragColor = vec4(coreLight(hit.xy, lod) * hit.z, hit.z);
}

//// gi.frag
// One diffuse bounce: light that leaves nearby lit surfaces and reaches this one.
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
    float distance = length(view.eyeAndPlane.xyz - p);
    float reach = clamp(distance * .25, 1.0, 8.0);
    int rays = int(max(1.0, view.weather.z));
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 64; ++i) {
        if (i >= rays) break;
        float u1 = coreTraceHash(vec2(g), 11.0 + float(i)), u2 = coreTraceHash(vec2(g), 47.0 + float(i));
        float r = sqrt(u1), a = 6.2831853 * u2;
        vec3 d = t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - u1));
        vec3 hit = coreTrace(p + n * (.006 * distance), d, reach, 20, coreTraceHash(vec2(g), 83.0 + float(i)));
        if (hit.z > 0.0) sum += coreLight(hit.xy, 2.0) * hit.z;
    }
    fragColor = vec4(sum / float(rays), 1.0);
}

//// compose.frag
// Puts the screen-space light together, then fog and the planar water mirror.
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

vec3 coreSkyReflection(vec3 r, float rough) {
    vec2 uv = vec2(atan(r.y, r.x) / 6.2831853 + .5, asin(clamp(r.z, -1.0, 1.0)) / 3.1415927 + .5);
    float levels = log2(float(textureSize(skyMap, 0).x));
    return textureLod(skyMap, uv, rough * levels * .85).rgb;
}

// A small depth- and normal-aware blur keeps the noisy terms on their own surfaces.
vec4 coreSmooth(sampler2D map, ivec2 g, float depth, vec3 n, int radius) {
    ivec2 limit = textureSize(map, 0) - 1;
    vec4 sum = vec4(0.0);
    float weight = 0.0;
    float here = length(view.eyeAndPlane.xyz - coreWorldAt((vec2(g) + .5) / vec2(limit + 1), depth));
    for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
            if (max(abs(i), abs(j)) > radius) continue;
            ivec2 q = clamp(g + ivec2(i, j), ivec2(0), limit);
            float d = texelFetch(depthMap, q, 0).r;
            if (d >= 1.0) continue;
            vec3 m = texelFetch(normalMap, q, 0).xyz;
            float there = length(view.eyeAndPlane.xyz - coreWorldAt((vec2(q) + .5) / vec2(limit + 1), d));
            float w = pow(max(dot(m, n), 0.0), 8.0) * exp(-abs(there - here) / (.02 * here + .02));
            sum += texelFetch(map, q, 0) * w;
            weight += w;
        }
    }
    return weight > 0.0 ? sum / weight : texelFetch(map, g, 0);
}

void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    vec3 direct = texelFetch(directMap, g, 0).rgb;
    float depth = texelFetch(depthMap, g, 0).r;
    vec4 normal = texelFetch(normalMap, g, 0);
    if (depth >= 1.0 || normal.w < 0.0) { fragColor = vec4(direct, 1.0); return; }
    vec4 ambient = texelFetch(ambientMap, g, 0);
    vec4 material = texelFetch(materialMap, g, 0);
    vec4 mirror = texelFetch(mirrorMap, g, 0);
    vec3 n = normalize(normal.xyz);
    vec2 size = vec2(textureSize(depthMap, 0));
    vec3 p = coreWorldAt((vec2(g) + .5) / size, depth);
    vec3 v = normalize(view.eyeAndPlane.xyz - p);
    vec3 base = material.rgb;
    float metal = material.a, rough = normal.w;
    int mode = int(view.finish.w); // 1 reflections, 2 reflections and bounce light
    float open = coreSmooth(occlusionMap, g, depth, n, 2).r;
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    vec3 sheen = metal * (.08 + .28 * rim) * sky * base;
    vec3 color = direct + ambient.rgb * open;
    if (mode >= 2) {
        vec3 bounce = coreSmooth(bounceMap, g, depth, n, 2).rgb;
        color += base * bounce * open;
    }
    // Reflections: Schlick Fresnel, weaker as surfaces roughen. Where nothing
    // on screen is hit, metals keep the sky sheen the standard pass draws.
    vec4 seen = rough <= .75 ? coreSmooth(reflectionMap, g, depth, n, 2) : vec4(0.0);
    float cosine = saturate(dot(n, v));
    vec3 f0 = mix(vec3(.04), base, metal);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0) * (1.0 - rough) * (1.0 - rough);
    float gloss = 1.0 - smoothstep(.25, .75, rough);
    vec3 mirrored = seen.a > 0.0 ? seen.rgb / seen.a : vec3(0.0);
    // Where nothing on screen is hit, the reflection shows the sky around the
    // scene. Ground below the horizon reads as the dimmer horizon colour.
    vec3 r = reflect(-v, n);
    vec3 around = coreSkyReflection(r, rough) * mix(1.0, .35, smoothstep(0.0, -.25, r.z));
    float env = 1.0 - smoothstep(.55, 1.0, rough);
    vec3 missed = max(sheen, fresnel * around * env) * open;
    color += mix(missed, fresnel * mirrored, seen.a * gloss);
    // Fog and the planar water mirror, as the standard pass applies them.
    vec3 rgb = coreGamma(color);
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * ambient.a));
    rgb = mix(rgb, coreGamma(mirror.rgb), mirror.a);
    fragColor = vec4(max(coreLinear(rgb) + texelFetch(hookMap, g, 0).rgb, vec3(0.0)), 1.0);
}

//// integrate.frag
// Film: each subframe adds its share of the running mean (additive blending).
out vec4 fragColor;
uniform sampler2D coreImage;
void main() {
    vec3 c = clamp(texelFetch(coreImage, ivec2(gl_FragCoord.xy), 0).rgb, 0.0, 65504.0);
    fragColor = vec4(c / max(view.shutter.w, 1.0), 1.0 / max(view.shutter.w, 1.0));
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
    // Keep shadow levels and compress bright colors toward white gradually.
    float peak = max(c.r, max(c.g, c.b));
    vec3 over = max(c - .34, vec3(0.0));
    vec3 shoulder = min(c, vec3(.34)) + .66 * over / (over + .66);
    float x = max(0.0, peak - .34);
    vec3 hue = c * ((.34 + .66 * x / (x + .66)) / max(peak, .34));
    c = mix(shoulder, hue, .35 * (1.0 - smoothstep(1.5, 6.0, peak)));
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
    float mark = 0.0;
    // ASHEN_POST
    fragColor = vec4(saturate(color), 1.0);
}
