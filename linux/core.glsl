//// prelude
// OpenGL 4.1 port of the Ashen Core Metal shaders in mac/metal/Core.metal,
// themselves a port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
//
// Sections start with "//// name". The prelude goes into every stage and the
// fragment section into every fragment stage. The host keeps the Metal layout:
// three column-major matrices then nine vec4 values per view. The host adds
// ASHEN_LINEAR and ASHEN_FILM defines after the version line.
#version 410 core
#ifndef ASHEN_LINEAR
#define ASHEN_LINEAR 0
#endif
#ifndef ASHEN_FILM
#define ASHEN_FILM 0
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
    vec4 weather;          // clouds, stars, diffuse sample count, exposure multiplier
    vec4 shutter;          // NDC jitter XY, zero-based sample index, sample count
    vec4 finish;           // highlight diffusion, detail, nominal frame time, repeat pose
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
out vec4 fragColor;
struct CoreSkyIn { vec2 ndc; };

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
    vec3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.0, ray.z), .58));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.0);
    sky += vec3(.25, .17, .08) * pow(sun, 24.0)
         + vec3(.6, .51, .32) * smoothstep(.9994, .99983, sun);
    sky = studioSky(sky, ray);
    // inverseCamera already includes the jitter. Screen hooks reading in.ndc
    // need the same subpixel sample position.
    CoreSkyIn fragIn = CoreSkyIn(ndc + view.shutter.xy);
    // ASHEN_SKY
#if ASHEN_LINEAR
    sky = pow(max(sky, vec3(0.0)), vec3(2.2));
#endif
    fragColor = vec4(sky, 1.0);
}

//// surface.vert
in vec3 point;
in vec3 normal;
in vec3 albedo;
in vec3 finish;
in float reflection;
in float emission;
in float tag;
out vec3 vWorldPoint;
out vec3 vNormal;
out vec3 vAlbedo;
out vec3 vFinish;
out float vReflection;
out float vEmission;
out float vTag;
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec4 vLightClip;
void main() {
    vec4 p = vec4(point, 1.0);
    vWorldPoint = point;
    vNormal = normal;
    vAlbedo = albedo;
    vFinish = finish;
    vReflection = reflection;
    vEmission = emission;
    vTag = tag;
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
in float vTag;
centroid in vec4 vLightClip;
out vec4 fragColor;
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
                           vWorldPoint, vNormal, vAlbedo, vFinish, vReflection, vEmission, vTag, vLightClip);
    vec4 lightClip = vLightClip;
    bool figure = vFinish.z < 0.0;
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
    vec3 radiance = view.sunlightAndAmbient.w * sky * base
                  + lit * view.directionAndPower.w * view.sunlightAndAmbient.xyz
                    * (base * nl + spec * nl * 2.8);
    radiance += metalness * (.08 + .28 * rim) * sky * base;
    if (figure) {
        radiance = figureSurface(base, vFinish, n, v, light, lit,
                                 view.directionAndPower.w * view.sunlightAndAmbient.xyz,
                                 view.sunlightAndAmbient.w * sky);
    }
    radiance += vEmission * base;
#if ASHEN_LINEAR
    vec3 rgb = pow(max(radiance, vec3(0.0)), vec3(1.0 / 2.2));
#else
    vec3 rgb = pow(1.0 - exp(-max(radiance, vec3(0.0))), vec3(1.0 / 2.2));
#endif
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * length(eyeVector)));
    if (mirrorMode > 0.0 && vReflection > 0.0) {
        float t = view.zenithAndTime.w;
        float w1 = sin(p.y * 4.3 + p.x * .69 + t * 1.4);
        float w2 = sin(p.y * 11.7 - p.x * 1.4 - t * 1.85);
        vec2 uv = gl_FragCoord.xy / view.viewportAndFlags.xy;
        // OpenGL targets are bottom-up, so the vertical ripple has the opposite
        // sign to Metal's top-down version. Both move the image the same way.
        vec2 ripple = vec2(.0018 * (w1 + w2 * .44), .0052 * (w1 + w2 * .62)) / (1.0 + .025 * length(eyeVector));
        vec3 reflected = textureLod(mirrorMap, clamp(uv + ripple, vec2(.002), vec2(.998)), 0.0).rgb;
#if ASHEN_LINEAR
        reflected = pow(max(reflected, vec3(0.0)), vec3(1.0 / 2.2));
#endif
        float grazing = 1.0 - abs(dot(n, v));
        rgb = mix(rgb, reflected, vReflection * (.20 + .79 * grazing * grazing));
    }
    // ASHEN_SURFACE
#if ASHEN_LINEAR
    rgb = pow(max(rgb, vec3(0.0)), vec3(2.2));
#endif
    fragColor = vec4(rgb, 1.0);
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
    // ASHEN_POST
    fragColor = vec4(saturate(color), 1.0);
}
