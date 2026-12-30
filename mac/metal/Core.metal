// Metal port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#include <metal_stdlib>
using namespace metal;

// A lamp is a glowing capsule. A point has both ends in one place.
struct CoreLamp {
    float4 from;   // one end in metres, w = radius
    float4 to;     // the other end, w positive in a path tree for a drawn bulb
    float4 energy; // linear RGB times power, w = how much it shows in the air
    float4 aim;    // the way it shines, w = cosine of half its spread, or -1 to shine all around
};

// The host packs three column-major matrices, ten float4 vectors and the lamps.
struct CoreView {
    float4x4 camera;
    float4x4 inverseCamera;
    float4x4 sunMatrix;
    float4 eyeAndPlane;
    float4 directionAndPower;
    float4 sunlightAndAmbient;
    float4 horizonAndFog;
    float4 zenithAndTime;
    float4 viewportAndFlags; // width, height, shadows, mirror (-1 render, 0 off, 1 sample)
    float4 weather; // clouds, stars, diffuse sample count, exposure multiplier
    float4 shutter; // NDC jitter XY, zero-based sample index, sample count
    float4 finish;  // highlight diffusion, detail, nominal frame time, place within the shutter
    float4 lamp;    // area light center and radius in metres, zero radius = sun
    float4 room;    // number of lamps, dust in the air, number of things whose glow is sought, daylight (1 + haze)
    float4 level[6]; // each sun map's scale XY and offset XY, from the whole scene down to what stands close
    CoreLamp lamps[64];
    float4 climate; // wind XY, wet, snow
    float4 calendar; // hour, day, Celsius, precipitation
    float4 world; // years, people, latitude, lights
    float4 nature; // rows for fire, smoke, water and weather. They follow those of the towns.
    float4 sky; // bodies, layers, water level, solar radius. Their rows follow the view.
    float4 groundLight, aurora, dome, rimLight, beam, skyUp, airLight;
    float4 bank, drift, adaptation; // adaptation.y = how high the mirrored picture lies
};
// Whether a height is that of still water or of the wet street beside it that the mirrored picture belongs to.
inline bool coreStill(float z, constant CoreView& view) {
    return min(abs(z-view.eyeAndPlane.w),abs(z-view.adaptation.y)) < .06f;
}
typedef depth2d_array<float, access::read> CoreShadow;
typedef texture2d_array<float, access::read> CoreSlopes;

// What covers a model from a file: its pictures and its numbers.
#if ASHEN_PAINT || ASHEN_AMONG
#define CorePicture texture2d<float>
#else
#define CorePicture ulong // no picture in this shot, so its code never mentions one
#endif
struct CorePaint {
    CorePicture base;    // colour, and how solid it is
    CorePicture finish;  // roughness, metal, and how much light creases let in
    CorePicture normal;
    CorePicture glow;
    float4 color;        // rgb, opacity
    float4 matter;       // roughness, metal, strength of the creases, -1 where green points down
    float4 light;        // glow rgb, how light passes: 0 not, 1 through holes, 2 as through gauze, 3 as its opacity says
    float4 flow;         // how much light runs along the streaks of a picture, how far their dots move with it, how fast
    float4 way;          // 1 where it keeps its colours in any light, how solid the edge of a hole is, 1 where only the edge counts
};

// A figure that wears pictures taken all round it. Seen from where a picture was taken it is that picture,
// and in between the nearest two share it.
constant int coreWornMost = 44, coreWornSteps = 12;
constant float coreGlow = 2.4f; // how many centimetres in from an outline its light reaches, in steps that are finest at its edge
struct CoreSeen {            // where a vertex lies on one picture
    packed_ushort2 at;       // -.5 to 1.5 of its width and height
    uchar seen, share;       // how much of the light there is its own, and how much of its coat is this picture
    packed_char4 own;        // -127 where it wears its own colour, how much it lies in a hollow, how solid a thin cloth is, 0 for all that is no such cloth and -1 for the hem of a veil over open lips, whose `at` is the vertex it hangs down to, and how strong the light along an outline is there, 32 for twice as much. On its second picture how its light goes with the side it is seen from: once and twice round, 127 for e times as much
};
#if ASHEN_WORN || ASHEN_RELIGHT
#define CoreWornPicture texture2d<float>
#else
#define CoreWornPicture ulong
#endif
struct CoreWorn {
    CoreWornPicture picture[coreWornMost]; // colour, and the distance to the outline
    float4 from[coreWornMost];             // the side it was taken from in degrees, pixels in a centimetre, width, height
    float4 even[(coreWornMost+3)*coreWornSteps]; // what takes the light along the outline away, every fifth of a centimetre. After those of the last one, what stays of a colour near the outline and the light that comes to it
    int4 count;                            // how many there are, whether they agree on the light along the outline, millionths of a metre in a centimetre of theirs, and in thousandths how much of their detail wearing them loses
};
struct CoreBind;
struct CoreBone;
struct CoreCloth { packed_float4 tone; float up, light; }; // the colour of the cloth where an arm goes over into the trunk, how much a vertex takes on of it, how far up the arm beside it is, and how much lighter a face gets there by what it does
struct CoreWear {            // one mesh in one pose
    const device CoreWorn *set;
    const device CoreSeen *seen;
    const device CoreBind *bind;   // which bones have turned it since the pictures were taken, or null
    const device CoreBone *bones;
    const device CoreCloth *tone;  // or null
    uint stands, sheer;      // rays can meet figures in either light, with or without thin cloth
    float4 middle[2];        // of the head and of the trunk, and in w how much its limbs have moved
    int4 kind;               // first knot of a gown or -1, whether it has the features of a face, pictures in the set, the ones for raised arms last, and how far red, green and blue go along where its light goes with the side, 64 for all the way, eight bits each
};

// One blow and what it left, in metres along the axes of the thing it hit. studio.marks works them out.
struct CoreMark {
    float4 from, way;        // where it began and how far it slid, w half its width and its depth
    float4 face;             // the way out of the surface, w how far its dust reaches
    float4 bare, rub, dust;  // what shows below the skin, what the striker left and what flew off. w: whether bare is a colour, a share of white or, below 0, what the face is multiplied by, and how much of the others
    float4 time;             // when, how long it slid, how thick the skin is or, below 0, how little of the broken stuff shows, how far it cracks
    float4 stuff;            // how brittle, a number of its own, how metallic and how rough it is below the skin
    float4 shape;            // how flat its floor is: 0 is a bowl, 1 a level floor with a wall round it. And how much of the stuff is pores. The rest is free
};
struct CoreMarks {
    float4 size, low;        // metres in one unit of the mesh, and where the grid begins with how many cells go into a metre
    uint4 cells;             // how many each way, and how many marks. After the marks come the first entry of every cell and the entries
};

// A mesh stays on the GPU in its own coordinates. A pose is only a list of
// these records in draw order, so moving an object rewrites 224 bytes.
struct CoreObject {
    float4 place[3];   // rows of the 3x4 local-to-world matrix
    float4 turn[3];    // inverse transpose, w = reflection, emission, tag
    float4 albedo;     // rgb, w = packed optics
    float4 finish;     // roughness, metallic, grain (32 and up is a recipe), share per glowing triangle or -(lamp index+1) for its bulb
    float4 data;       // numbers of a shot's own for each copy,
    const device packed_float3 *points;
    const device packed_float3 *normals;
    const device packed_float3 *surface; // albedo and finish pairs of a figure
#if ASHEN_RT
    texture2d<float, access::read> palette; // the same recipe rows that shade the surface, for secondary hits
#else
    ulong palette;
#endif
    const device uint *corners;          // shared vertices, three per triangle
    const device CoreObject *later;      // the same object as the shutter closes, or null
    const device packed_float3 *wrap;    // where each vertex is on its pictures, and a colour in the third number. Of a figure, where it is at rest
    const device CorePaint *paint;       // those pictures, or null
    const device CoreWear *wear;         // the pictures a figure wears, or null
    const device CoreMarks *marks;       // what blows have left on it, or null
    uint glows;                          // from the first record on: which objects glow,
    float upto;                          // and the share of the light that they and those before them give
    uint name;                           // what a film finds it by in the pictures around
    uint wrapped;                        // number of vertices with a separate float3 after the surface, 1 for combed hair, ~0u for plume seeds in wrap
    float moment, emission;              // for light along real paths
    uint triangles;
    float breeze;
};

// An object has one tag, so the host compiles a shot's hooks once for each tag in
// use. The compiler then drops every branch written for the others. Unused code
// still slows a large shader, and a function constant here costs more than it saves.
#ifdef ASHEN_TAG
#define CORE_TAG(drawn) float(ASHEN_TAG)
#else
#define CORE_TAG(drawn) (drawn)
#endif

#if ASHEN_CITY || ASHEN_PATHS
// BEGIN TOWN
// Every window has one number, however its house is drawn: far off it is painted on the wall, near by it is a pane. What burns
// in it follows from that number alone. studio.urban deals the same ones.
inline uint townMix(uint h) {
    h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
    return h;
}
inline float townBusy(float wall, float late) {
    return (.28f+.4f*float(townMix(12582917u*uint(int(wall)))&1023u)/1023.f)*(late>2.5f ? 0.f : late>1.5f ? .1f : late>.5f ? .6f : 1.f);
}
// How late a window burns, up to 1023 for never, and who lives there. Neighbours in an office go home together. `late` says
// how many are still up: all of them, a good half, a few or nobody.
inline float2 townWindow(float wall, float2 at, bool office, float late) {
    uint key = 12582917u*uint(int(wall)), row = key+317u*uint(int(at.y));
    uint one = townMix(row+uint(int(at.x))), few = townMix(row+uint(int(floor(at.x/(office ? 5.f : 2.f))))+0x9e3779b9u);
    float rank = mix(float(few&65535u),float(one&65535u),office ? .41f : .78f)/65536.f;
    return float2(min(1023.f,floor(400.f*rank/max(.001f,townBusy(wall,late)))),float(one>>22u));
}
inline float townHour(float night, float power) { return 400.f*power*(.55f+.65f*night); }
// How bright a room is, what kind of bulb hangs there and how it is furnished.
inline float3 townHabits(float who) {
    uint h = townMix(uint(int(who))+7919u);
    return float3(h&1023u,(h>>10u)&1023u,(h>>20u)&1023u)/1023.f;
}
inline float3 townLight(float ink) {
    int k = int(ink);
    float3 c = float3((k>>8)&15,(k>>4)&15,k&15)/15.f;
    return c*c;
}
// Among warm lamps somebody has a cold one or watches television, among cold ones somebody works by a warm one.
inline float3 townOther(float3 light) { return .3f*float3(light.z,light.y,light.x)+.7f; }
inline float3 townLamp(float3 light, float3 habit) {
    return mix(light,townOther(light),.8f*habit.y*habit.y)*(.085f+1.82f*habit.x*habit.x*habit.x);
}
// So far off that a dot holds several windows, `many` of them in each direction, it gets what they send together. Fewer windows
// differ more from the next few, so a wall keeps its pattern of lights as far as it can be seen.
inline float townMany(float wall, float2 at, float2 many) {
    float2 level = log2(max(many,1.f)), low = floor(level), part = level-low;
    float sum = 0.f;
    for (int k = 0; k<4; ++k) {
        float2 step_ = low+float2(k&1,k>>1), cell = floor(at/exp2(step_));
        float u = float(townMix(12582917u*uint(int(wall))+uint(int(cell.x))+317u*uint(int(cell.y))+7177u*uint(int(step_.x+17.f*step_.y)))&65535u)/65535.f;
        float2 w = mix(1.f-part,part,float2(k&1,k>>1));
        sum += w.x*w.y*mix(1.f,3.f*u*u,exp2(-.5f*(step_.x+step_.y)));
    }
    return sum;
}
// END TOWN
inline float cityNight(constant CoreView &view) {
    return 1.f-smoothstep(.02f,.20f,view.directionAndPower.z)*smoothstep(.18f,1.12f,view.directionAndPower.w);
}

inline float cityDie(float2 id) {
    float3 a = fract(id.xyx*float3(.1031f,.1030f,.0973f));
    a += dot(a,a.yzx+33.33f);
    return fract((a.x+a.y)*a.z);
}
#endif

// One upload holds both ends of the exposure. Every sample in between is made
// here, so smooth motion costs draws and never another pose.
inline float coreMoment(const device CoreObject &o, constant CoreView &view) {
    return o.later && view.adaptation.z==0.f ? view.finish.w : 0.f;
}

// A crowd loop stores its keys consecutively. Dye lives in data, leaving RGB
// for two vertex offsets and a fraction, including in shadows and shutter motion.
inline float3 coreKey(const device CoreObject &o, const device packed_float3 *v, uint i) {
    if (o.finish.z == -21.f && o.finish.x < 0.f)
        return mix(float3(v[i+uint(o.albedo.x)]),float3(v[i+uint(o.albedo.y)]),o.albedo.z);
    return v[i];
}

inline float3 corePlaced(const device CoreObject &o, float4 p) {
    return float3(dot(o.place[0],p),dot(o.place[1],p),dot(o.place[2],p));
}

inline float3 coreWorld(const device CoreObject &o, float s, float4 p) {
    float3 start = corePlaced(o,p);
    return s > 0.f ? mix(start,corePlaced(*o.later,p),s) : start;
}

inline float3 corePlacedNormal(const device CoreObject &o, float3 n) {
    return normalize(float3(dot(o.turn[0].xyz,n),dot(o.turn[1].xyz,n),dot(o.turn[2].xyz,n)));
}

inline float3 coreWorldNormal(const device CoreObject &o, float s, float3 n) {
    float3 start = corePlacedNormal(o,n);
    return s > 0.f ? normalize(mix(start,corePlacedNormal(*o.later,n),s)) : start;
}

inline float3 corePointAt(const device CoreObject &o, uint i) {
    return corePlaced(o,float4(coreKey(o,o.points,i),1.f));
}

#if ASHEN_PATHS && ASHEN_KERNEL
inline float3 blown(const device CoreObject &o, uint i, float3 p, float time);
#endif
inline float3 corePoint(const device CoreObject &o, uint i) {
#if ASHEN_PATHS && ASHEN_KERNEL
    float3 p = corePointAt(o,i);
    if (o.later) p = mix(p,corePointAt(*o.later,i),o.moment);
    if (o.finish.z==-22.f && any(o.data.xy!=0.f)) p = blown(o,i,p,o.breeze);
    return p;
#else
    return corePointAt(o,i);
#endif
}

inline float3 strandNormal(float3 n) { return n/max(length(n),1.e-14f); }

inline float3 coreNormalAt(const device CoreObject &o, uint i) {
    float3 n = coreKey(o,o.normals,i);
    // At rest keep the normalization coreHair gave the original tangent.
    if (o.finish.z==-11.f && o.wrapped==1 && o.points==o.wrap) n = strandNormal(n);
    // Two keys can face opposite ways halfway through a step.
    if (o.finish.z == -21.f && dot(n,n) < 1e-9f) n = float3(0,0,1);
    return corePlacedNormal(o,n);
}

inline float3 coreNormal(const device CoreObject &o, uint i) {
#if ASHEN_PATHS && ASHEN_KERNEL
    if (o.later) return normalize(mix(coreNormalAt(o,i),coreNormalAt(*o.later,i),o.moment));
#endif
    return coreNormalAt(o,i);
}

inline float3 coreAlbedoAt(const device CoreObject &o, uint i) {
    float3 base = o.surface ? float3(o.surface[2*i]) : o.albedo.xyz;
    if ((o.finish.z == -21.f || o.finish.z == -11.f) && base.x < 0.f) {
        uint rgb = uint(o.data[uint(-base.x-1.f)]);
        float3 dye = float3(rgb >> 16, (rgb >> 8) & 255u, rgb & 255u)/255.f;
        if (base.x == -4.f && base.z < 0.f) { // skin showing through thin hair
            uint bits = uint(-base.z);
            float3 skin = float3(bits >> 16, (bits >> 8) & 255u, bits & 255u)/255.f;
            return dye*dye*base.y + skin*skin;
        }
        return dye*dye*base.y;
    }
    return base;
}

inline float3 coreAlbedo(const device CoreObject &o, uint i) {
#if ASHEN_PATHS && ASHEN_KERNEL
    if (o.later) return mix(coreAlbedoAt(o,i),coreAlbedoAt(*o.later,i),o.moment);
#endif
    return coreAlbedoAt(o,i);
}

inline float3 coreFinish(const device CoreObject &o, uint i) {
    // Grain ends at 1. What lies in [2, 3] is the seed of a plume, and only a mesh that brings one is smoke.
    if (o.wrapped == ~0u) return float3(o.finish.xy,2.f+((const device float *)o.wrap)[i]);
    const float3 own = o.surface ? float3(o.surface[2*i+1]) : o.finish.xyz;
    return float3(own.xy,min(own.z,1.f));
}

struct CoreVaryings {
    float4 position [[position, invariant]]; // its depth is laid down first by other code, and has to match
    float3 worldPoint;
#if ASHEN_DAY
    float4 later;
#endif
#if ASHEN_RT || ASHEN_DAY
    float3 still; // where it was as the shutter opened, which is the moment that rays see
#endif
    float3 normal;
    float3 albedo;
    float3 finish;
    float reflection, emission, tag;
    float optics [[flat]];
#if ASHEN_PATHS
    float bulb [[flat]];
#endif
    float4 lightClip [[centroid_perspective]];
    float3 local; // the mesh's own coordinates
    float lies;   // 1 where it lies in the mirror plane, before a MOVE hook raises waves on it
    float holds;  // what rain finds, 3 for waves and 4 for still or running water
    float4 data [[flat]];
#if ASHEN_CITY
    int masonry [[flat]];
    float3 townX [[flat]], townY [[flat]];
#endif
#if ASHEN_MATTER
    float3 metres;
    float radial;
    float4 deposit;
    float grainRadius;
    int recipe [[flat]];
#endif
#if ASHEN_PAINT
    float2 wrap;
    float4 ink;
    uint own [[flat]];
#endif
#if ASHEN_LIFE == 1 || ASHEN_LIFE == 5
    float3 rest; // where this skin is on the body at rest, so its pores stay on it however it bends. A strand of a coat carries the skin's normal
#elif ASHEN_LIFE == 2
    float3 forward [[flat]], across [[flat]];
    float handed [[flat]];
#endif
#if ASHEN_WORN
    uint wornBy [[flat]];
#endif
#if ASHEN_MARKS
    uint struck [[flat]];
#endif
};

// The source camera convention is Z in [-w,w]. Metal clips at [0,w].
inline float4 coreProject(float4 p) {
    p.z = (p.z + p.w) * 0.5f;
    return p;
}

// Bones bend a body before it is drawn. Every vertex turns about the middle of the
// limb it is on, so an elbow or a shoulder keeps its thickness however far it goes.
struct CoreBind {
    packed_ushort4 weight;
    packed_ushort4 bone;
    packed_float3 middle;
    float loose;       // how freely it hangs, 0 to 1
    half fall;         // how far below what holds it, in metres
    ushort own;        // a number of its own for every lock, so no two swing alike
};

struct CoreBone {
    float4 now[3];     // rows of where it takes a point at rest
    float4 turn;       // the same turn as a quaternion
    float4 late[3][3]; // how far something hanging from it is behind: short, middling and long
    float4 swell;      // x breathes the body out from its middle. For an upper arm y is how broadly it goes over into the trunk and z how far its shoulder has gone up
    float4 air;        // the wind it feels, and the time
    float4 round[2];   // the body around it at rest: both ends and how thick it is there
    float4 shape;      // x how flat that is, or 0 for what has no such body, as an eye or a knot of cloth, y how much the air stirs by itself, z how much thicker a garment under another one makes it, or for a knot how much lighter its folds make it, w for what turns in a socket, as an eye does, the bone that holds it and one
};

inline float3 coreTurn(float4 q, float3 v) { float3 t = 2.f*cross(q.xyz,v); return v+q.w*t+cross(q.xyz,t); }

// The way out of the body around a bone, and how far out a point is. Inside is less than nothing.
inline float4 coreRound(const device CoreBone &o, float3 p) {
    const float3 flat = float3(1,o.shape.x,1), a = o.round[0].xyz*flat, v = o.round[1].xyz*flat-a, q = p*flat-a;
    const float t = saturate(dot(q,v)/max(dot(v,v),1e-12f)), far = length(q-t*v);
    return float4(normalize((q-t*v)*flat+float3(0,1e-7f,0)),(far-mix(o.round[0].w,o.round[1].w,t))/o.shape.x);
}

// The same for a point in the pose the body is in.
inline float4 coreBeside(const device CoreBone &o, float3 p) {
    const float3 d = p-float3(o.now[0].w,o.now[1].w,o.now[2].w);
    const float4 here = coreRound(o,o.now[0].xyz*d.x+o.now[1].xyz*d.y+o.now[2].xyz*d.z);
    return float4(dot(o.now[0].xyz,here.xyz),dot(o.now[1].xyz,here.xyz),dot(o.now[2].xyz,here.xyz),here.w);
}

// The air is never quite still. It moves in soft waves that travel with the wind.
inline float3 coreStir(float3 p, float t, float own) {
    const float3 a = float3(1.7f,2.3f,1.9f)*t+own*float3(6.28f,3.1f,4.7f);
    return float3(sin(a.x+3.1f*p.y+2.f*p.z)+.6f*sin(2.1f*a.y+5.f*p.x),
                  sin(a.y+2.7f*p.z+3.f*p.x)+.6f*sin(1.7f*a.z+5.f*p.y),
                  .5f*sin(a.z+2.9f*p.x+3.f*p.y))/1.6f;
}

// A function that fills in its caller's values gets their addresses, and one that the compiler leaves on its own must not:
// in a large shader that stops it, see SHARED_TRACE. So each that takes a `thread` reference is WHOLE, taken into its caller.
#define WHOLE __attribute__((always_inline))

// How far a place goes from one pixel to the next. A function of its own runs without the helper pixels round the edge of
// a triangle: what it compares there is wrong, and so is what it hands back to them, which drew every triangle as a bright
// line. So whoever calls one measures first, with `apart`, whose `whole` is 0 for the pixels that have such a helper beside
// them, and gives the helpers a value of their own for what comes back.
struct Step { float3 x, y; float whole; };
inline Step stepOf(float3 q) { return {dfdx(q),dfdy(q),1.f}; }
inline Step apart(float3 q) { return {dfdx(q),dfdy(q),quad_all(!simd_is_helper_thread()) ? 1.f : 0.f}; }

// Where something that hangs is. It is a weight on a string. The string leans as far as gravity, what carries it
// and the air have it, and stays as long as it is.
WHOLE inline void coreHang(CoreBind b, const device CoreBone *bones, uint2 rows, float3 p, float4 q, float4 air, float stir, float3 lag, bool faces,
                     thread float3 &place, thread float3 &n) {
    const float own = float(b.own)/65535.f, fall = float(b.fall);
    // The end of a long one answers the air a little later.
    const float3 rest = coreTurn(q,float3(0,0,-1));
    const float t = air.w-.35f*sqrt(fall), speed = length(air.xyz);
    const float3 waves = coreStir(place-.6f*air.xyz*t,t*(1.f+.15f*speed),own);
    float3 wind = air.xyz*(1.f+.4f*waves.y)+(stir+.3f*speed)*waves;
    wind *= length(wind)/10.f*fall/(fall+.07f);  // near what holds it, it is stiff
    const float3 way = normalize(mix(rest,float3(0,0,-1),b.loose)+b.loose*(lag/fall+wind)+float3(0,0,-1e-4f));
    float3 lean = fall*(way-rest), out = 0;
    // Blown against the body it lies down on it, and hardly slides.
    float room = 1e9f;
    const device uint *body = (const device uint *)(bones+rows.x); // after all rows, including the shifts for the eye
    for (uint k = 0; k < rows.y; ++k) {
        const device CoreBone &o = bones[body[k]];
        const float4 here = coreBeside(o,place);
        room = min(room,here.w-o.shape.z);
        out += exp(-max(here.w-o.shape.z,0.f)/.03f)*here.xyz;
    }
    if (dot(out,out) > 1e-20f) {
        out = normalize(out);
        const float into = -dot(lean,out)-.4f*max(room,0.f);
        if (into > 0.f) lean = (lean+into*out)*(1.f-.7f*saturate(into/length(lean)));
    }
    place += lean;
    const float3 axis = cross(rest,way);       // it faces the way it leans
    const float cosine = dot(rest,way);
    if (!faces && cosine > -.99f) n = n*cosine+cross(axis,n)+axis*dot(axis,n)/(1.f+cosine);
    // What was outside the body stays outside it.
    for (uint k = 0; k < rows.y; ++k) {
        const device CoreBone &o = bones[body[k]];
        const float4 here = coreBeside(o,place);
        if (here.w < o.shape.z) place += max(min(coreRound(o,p).w,o.shape.z)-here.w,0.f)*here.xyz;
    }
}

// An arm and the trunk are two closed things that lie inside each other. Raised, the arm takes the top of the
// shoulder along, and the two go over into each other as cloth does: both surfaces move onto the one round both.
struct CoreJoin {
    float4 low[2], joint[2], lift[2], way[2]; // for each side a corner of its two grids and one over their step, the joint and its reach, the way a shoulder goes up, the way the arm goes and whether another kind of thing begins there
    int4 size, bones;                 // bones: the top of the trunk, the two upper arms
};

inline float3 coreHome(const device CoreBone &b, float3 p) {
    p -= float3(b.now[0].w,b.now[1].w,b.now[2].w);
    return p.x*b.now[0].xyz+p.y*b.now[1].xyz+p.z*b.now[2].xyz;
}

// How far outside a shape a point lies, and which way is out.
inline float4 coreFar(const device float *grid, int3 n, float3 at) {
    at = clamp(at,float3(0.f),float3(n)-1.001f);
    const int3 i = int3(at); const float3 f = at-float3(i); const int y = n.z, x = n.y*n.z; const device float *g = grid+i.x*x+i.y*y+i.z;
    const float4 a = float4(g[0],g[1],g[y],g[y+1]), b = float4(g[x],g[x+1],g[x+y],g[x+y+1]), c = mix(a,b,f.x), e = b-a;
    const float2 d = mix(c.xy,c.zw,f.y), s = c.zw-c.xy, u = mix(e.xy,e.zw,f.y);
    return float4(mix(u.x,u.y,f.z),mix(s.x,s.y,f.z),d.y-d.x,mix(d.x,d.y,f.z));
}

// The broad colour of the cloth round a shoulder.
inline float4 coreTone(const device float4 *grid, int n, float3 at) {
    at = clamp(at,0.f,float(n)-1.001f);
    const int3 i = int3(at); const float3 f = at-float3(i); const device float4 *g = grid+(i.x*n+i.y)*n+i.z;
    return mix(mix(mix(g[0],g[1],f.z),mix(g[n],g[n+1],f.z),f.y),mix(mix(g[n*n],g[n*n+1],f.z),mix(g[n*n+n],g[n*n+n+1],f.z),f.y),f.x);
}

// Soft folds that run along `way`, from -1 to 1.
inline float coreFold(float3 p, float3 way) {
    p -= .8f*dot(p,way)*way;
    float sum = 0.f, much = .62f;
    for (int k = 0; k < 3; ++k, p = p.yzx*2.03f+7.3f, much *= .5f) {
        const float3 i = floor(p), f = p-i, u = f*f*(3.f-2.f*f); float v = 0.f;
        for (int c = 0; c < 8; ++c) { const float3 o = float3(c&1,c>>1&1,c>>2), h = fract((i+o)*float3(.1031f,.1030f,.0973f)); const float3 w = mix(1.f-u,u,o); v += w.x*w.y*w.z*fract(dot(h,float3(43.7f,91.3f,67.9f))*(h.x+h.y+2.17f)*7.1f); }
        sum += much*(1.f-2.f*abs(2.f*v-1.f));
    }
    return sum;
}

// how much of an arm's lift a place near its joint takes
inline float coreNearJoint(float3 q, float4 joint) { return 1.f-smoothstep(.2f,1.f,distance(q,joint.xyz)/joint.w); }

WHOLE inline float3 coreJoined(float3 p, float3 rest, uint mark, const device CoreJoin &join, const device float *grids, const device CoreBone *bones, thread float4 &tone) {
    const uint tag = mark&3u; const float hid = float(mark>>2)/63.f; // how surely no picture shows it, for the other one lay on it
    const device CoreBone &trunk = bones[join.bones.x];
    const int3 n = join.size.xyz; const int many = n.x*n.y*n.z, few = join.size.w;
    const device float4 *tones = (const device float4 *)(grids+4*many);
    const float3x3 R = transpose(float3x3(trunk.now[0].xyz,trunk.now[1].xyz,trunk.now[2].xyz));
    float3 up[2];
    for (int a = 0; a < 2; ++a) up[a] = join.lift[a].xyz*bones[join.bones[a+1]].swell.z;
    if (tag == 1) for (int a = 0; a < 2; ++a) p += R*up[a]*coreNearJoint(rest,join.joint[a]);
    for (int a = 0; a < 2; ++a) {
        const device CoreBone &arm = bones[join.bones[a+1]];
        const float k = max(arm.swell.y,1e-5f), raised = arm.swell.w;
        if (tag != 1 && tag != uint(a+2)) continue;
        if (raised <= 0.f && (hid <= 0.f || (tag != 1 && join.way[a].w <= 0.f))) continue;
        const float3x3 A = transpose(float3x3(arm.now[0].xyz,arm.now[1].xyz,arm.now[2].xyz));
        const float step = join.low[a].w; const float3 low = join.low[a].xyz; const float3 from = p;
        float own = 0.f, share = 0.f, inside = 0.f;
        for (int t = 0; t < 7; ++t) {
            const float3 qa = coreHome(arm,p), high = coreHome(trunk,p); float3 qt = high-up[a]*coreNearJoint(high,join.joint[a]); qt = high-up[a]*coreNearJoint(qt,join.joint[a]);
            const float3 ga = (qa-low)*step, gt = (qt-low)*step;
            float4 fa = coreFar(grids+2*a*many,n,ga), ft = coreFar(grids+(2*a+1)*many,n,gt);
            fa.xyz = A*fa.xyz*step; ft.xyz = R*ft.xyz*step;
            if (t == 0) {
                own = tag == 1 ? ft.w : fa.w;
                const float3 e = min(min(ga,float3(n)-1.f-ga),min(gt,float3(n)-1.f-gt));
                inside = smoothstep(0.f,5.f,min(e.x,min(e.y,e.z))); share = raised > 0.f ? inside*smoothstep(-k,-.6f*k,tag == 1 ? fa.w : ft.w) : 0.f;
            }
            const float mine = own*smoothstep(0.f,.6f*k,abs(fa.w-ft.w)); // where they meet, both lie on the very same surface
            if (tag == 1) ft.w -= mine; else fa.w -= mine;
            const float apart = tag == 1 ? fa.w-ft.w : ft.w-fa.w;
            if (t == 6) { // the colour is of the place and not of the surface, so where one takes over from the other there is no line
                const float broad = .5f*k, sewn = join.way[a].w, w = inside*max(raised*(1.f-sewn)*(1.f-smoothstep(.15f*broad,broad,abs(apart))),tag == 1 ? hid*(1.f-tone.w) : max(hid*raised,sewn*smoothstep(.6f,1.f,hid)));
                if (w <= 0.f) break;
                const float small = float(few-1)/float(n.x-1); float4 c = mix(coreTone(tones+2*a*few*few*few,few,ga*small),coreTone(tones+(2*a+1)*few*few*few,few,gt*small),mix(tag == 1 && raised <= 0.f ? 1.f : smoothstep(-broad,broad,fa.w-ft.w),tag == 1 ? 1.f-smoothstep(.8f,1.f,hid) : 0.f,sewn));
                const float3 out = high-join.joint[a].xyz; const float3 way = normalize(transpose(R)*(A*join.lift[a].w*normalize(float3(join.way[a].xyz)))+float3(0,0,.8f));
                c.xyz *= exp(c.w*coreFold(out/(.034f*join.joint[a].w/.14f),way)); // creased as much as the cloth beside it is in the pictures
                if (w > tone.w) tone = float4(c.xyz,w);
                break;
            }
            const float h = saturate(.5f+.5f*(ft.w-fa.w)/k), f = mix(ft.w,fa.w,h)-k*h*(1.f-h)-.6f*min(apart,0.f); // under the other one it stays under
            const float3 g = mix(ft.xyz,fa.xyz,h);
            if (share > 0.f && apart < k) p -= share*clamp(f,-.5f*k,.5f*k)*g/max(dot(g,g),.25f);
        }
    }
    return p;
}

// After the bones may come how far places round the figure at rest shift for the eye that looks at it, a box of them
// three numbers each, and last what the box is: lean.py.
WHOLE inline float3 coreLean(const device CoreBone *bones, uint count, float3 p) {
    const device float *box = (const device float *)(bones+count-1);
    if (count < 2 || box[0] != 7777.f) return p;
    const int3 n = int3(box[1],box[2],box[3]); const uint many = uint(box[8]);
    count -= many+1;
    const device packed_float3 *shift = (const device packed_float3 *)(bones+count);
    const float3 at = clamp((p-float3(box[4],box[5],box[6]))*box[7],float3(0),float3(n)-1.001f);
    const int3 i = int3(at); const float3 f = at-float3(i); float3 sum = 0;
    for (int c = 0; c < 8; ++c) { const int3 o = int3(c&1,c>>1&1,c>>2), j = i+o; const float3 w = mix(1.f-f,f,float3(o)); sum += w.x*w.y*w.z*float3(shift[(j.x*n.y+j.y)*n.z+j.z]); }
    return p+sum;
}

kernel void coreBend(const device packed_float3 *points [[buffer(0)]], const device packed_float3 *normals [[buffer(1)]],
                     const device CoreBind *bind [[buffer(2)]], const device CoreBone *bones [[buffer(3)]],
                     device packed_float3 *bent [[buffer(4)]], device packed_float3 *turned [[buffer(5)]],
                     constant bool &faces [[buffer(7)]],
                     const device CoreJoin &join [[buffer(8)]], const device float *grids [[buffer(9)]],
                     const device uchar *tags [[buffer(10)]], constant uint2 &does [[buffer(11)]], // whether it joins, and whether its face does something
                     device CoreCloth *tones [[buffer(12)]],
                     constant uint2 &rows [[buffer(13)]], uint i [[thread_position_in_grid]]) {
    const CoreBind b = bind[i];
    // What turns in a socket leans as the place it has come to, so it stays in there. All else leans as where it was at rest.
    uint seat = 0;
    for (int k = 0; k < 4; ++k) if (b.weight[k]) seat = max(seat,uint(bones[b.bone[k]].shape.w));
    const float3 p = seat ? float3(points[i]) : coreLean(bones,rows.x,points[i]), middle = b.middle;
    const float own = float(b.own)/65535.f, fall = float(b.fall);
    const bool hangs = b.loose > 0.f && fall > 0.f;
    // A long lock swings slowly and a short one fast. What holds it is that far above it.
    const float beat = clamp(log2(max(fall*(.75f+.6f*own),1e-4f)/.07f)/1.6f,0.f,2.f);
    const uint slow = min(uint(beat),1u);
    const float4 c = float4(middle,1), held = float4(p+float3(0,0,fall),1);
    float4 q = 0, air = 0;
    float3 at = 0, lag = 0;
    float swell = 0, stir = 0;
    for (int k = 0; k < 4; ++k) {
        const float w = float(b.weight[k])/65535.f;
        if (w == 0.f) continue;
        const device CoreBone &o = bones[b.bone[k]];
        q += dot(q,o.turn) < 0.f ? -w*o.turn : w*o.turn;
        at += w*float3(dot(o.now[0],c),dot(o.now[1],c),dot(o.now[2],c));
        swell += w*o.swell.x;
        if (!hangs) continue;
        const device float4 *x = o.late[slow], *y = o.late[slow+1];
        lag += w*mix(float3(dot(x[0],held),dot(x[1],held),dot(x[2],held)),
                     float3(dot(y[0],held),dot(y[1],held),dot(y[2],held)),beat-float(slow));
        air += w*o.air;
        stir += w*o.shape.y;
    }
    q = normalize(q);
    float3 place = at+coreTurn(q,p-middle)*(1.f+swell), n = coreTurn(q,normals[i]);
    if (seat) {
        const device CoreBone &o = bones[seat-1];
        const float3 out = place-float3(o.now[0].w,o.now[1].w,o.now[2].w), rest = o.now[0].xyz*out.x+o.now[1].xyz*out.y+o.now[2].xyz*out.z;
        place += coreTurn(o.turn,coreLean(bones,rows.x,rest)-rest);
    }
    if (hangs) coreHang(b,bones,rows,p,q,air,stir,lag,faces,place,n);
    if (does.x) {
        float4 tone = 0.f;
        if (tags[i]) place = coreJoined(place,p,tags[i],join,grids,bones,tone);
        const uint beside = distance(p,join.joint[0].xyz) < distance(p,join.joint[1].xyz) ? 1 : 2;
        tones[i] = {float4(tone.xyz*tone.w,tone.w),tags[i] ? bones[join.bones[beside]].swell.w : 0.f,does.y ? tones[i].light : 0.f};
    }
    bent[i] = place;
    turned[i] = n;
}

#if ASHEN_KERNEL
// How far back hair at a place in the frame of the chest is moved so that it lies on what is under it. What is close to that goes
// along, what hangs further out stays, and none passes another. The map holds how far out that was, and how much further it is now.
inline float hairRise(const device float *map, float3 p) {
    const float3 q = 100.f*(p-float3(0.f,0.f,1.568f));
    const int2 size = int2(map[4],map[5]);
    const float2 at = (q.xz-float2(map[0],map[1]))*map[2];
    const int2 near = int2(rint(at));
    const float2 f = at-float2(near);
    const float2 w[3] = {.5f*(.5f-f)*(.5f-f),.75f-f*f,.5f*(.5f+f)*(.5f+f)};
    const bool behind = q.y > 1.5f;
    const device float2 *cells = (const device float2 *)(map+8)+(behind ? size.x*size.y : 0);
    float2 ground = 0.f;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        const int2 c = clamp(near+int2(i,j)-1,int2(0),size-1);
        ground += w[i].x*w[j].y*cells[c.x*size.y+c.y];
    }
    const float side = behind ? 1.f : -1.f, over = side*q.y-ground.x;
    const float h = over < .3f ? .3f*exp((over-.3f)/.3f) : over;
    const float to = ground.x+h+ground.y*exp(-h/max(3.f,1.5f*abs(ground.y)));
    return .01f*side*(to-side*q.y)*smoothstep(0.f,3.f,abs(q.y-1.5f));
}

// In the head's frame the chest gives just the difference. Bend once before shadows, rays and the shutter.
kernel void coreHair(const device packed_float3 *points [[buffer(0)]], const device packed_float3 *normals [[buffer(1)]],
                     const device packed_float3 *surface [[buffer(2)]], constant float4 *pose [[buffer(3)]],
                     device packed_float3 *bent [[buffer(4)]], device packed_float3 *turned [[buffer(5)]],
                     const device float *ground [[buffer(6)]], constant bool &lies [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    float3 p = points[i], n = normals[i];
    float3x3 change(pose[0].xyz,pose[1].xyz,pose[2].xyz);
    float u = surface[2*i+1].x;
    float w = smoothstep(0.f,.09f,pose[3].w-p.z)*smoothstep(0.f,.5f,u);
    float3 at = p+w*(p*change+float3(pose[0].w,pose[1].w,pose[2].w));
    float3 gust = pose[3].xyz;
    if (any(pose[4].xyz!=0.f)) gust += pose[4].xyz*sin(dot(pose[5],float4(at,1.f)));
    at += u*u*gust;
    n = strandNormal(n+w*(n*change));
    if (lies && p.z < pose[3].w) {
        const float3x3 back(float3(ground[0],ground[4],ground[8]),float3(ground[1],ground[5],ground[9]),float3(ground[2],ground[6],ground[10]));
        const float3 q = back*at+float3(ground[3],ground[7],ground[11]), out = float3(ground[12],ground[13],ground[14]);
        const float much = smoothstep(0.f,.09f,pose[3].w-p.z), rise = hairRise(ground+16,q);
        at += much*rise*out;
        n = strandNormal(n+much*(hairRise(ground+16,q+.005f*(back*n))-rise)/.005f*out);
    }
    bent[i] = at;
    turned[i] = n;
}
#endif

// A model from a file bends just as its maker saw it. Every bone carries the
// point along with its whole matrix, and the shares of up to eight are added.
kernel void coreSkin(const device packed_float3 *points [[buffer(0)]], const device packed_float3 *normals [[buffer(1)]],
                     const device ushort *skin [[buffer(2)]], const device packed_float4 *bones [[buffer(3)]],
                     device packed_float3 *bent [[buffer(4)]], device packed_float3 *turned [[buffer(5)]],
                     constant uint &ways [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const device ushort *own = skin+2*ways*i;
    float4 x = 0, y = 0, z = 0;
    for (uint k = 0; k < ways; ++k) {
        const float w = float(own[ways+k])/65535.f;
        if (w == 0.f) continue;
        const device packed_float4 *b = bones+3*uint(own[k]);
        x += w*float4(b[0]); y += w*float4(b[1]); z += w*float4(b[2]);
    }
    const float4 p = float4(float3(points[i]),1.f);
    const float3 n = normals[i], a = cross(y.xyz,z.xyz), b = cross(z.xyz,x.xyz), c = cross(x.xyz,y.xyz);
    const float3 m = (dot(x.xyz,a) < 0.f ? -1.f : 1.f)*float3(dot(a,n),dot(b,n),dot(c,n));
    const float size = length(m);
    bent[i] = float3(dot(x,p),dot(y,p),dot(z,p));
    turned[i] = size > 1e-20f ? m/size : n;
}

struct CoreChange { uint at; packed_float3 move; packed_float3 tilt; };

// A smile or a blink: some points move by an amount. Each point is listed once.
kernel void coreShape(const device CoreChange *rows [[buffer(0)]], constant float &amount [[buffer(1)]],
                      device packed_float3 *points [[buffer(2)]], device packed_float3 *normals [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    const CoreChange c = rows[i];
    points[c.at] = float3(points[c.at])+amount*float3(c.move);
    normals[c.at] = float3(normals[c.at])+amount*float3(c.tilt);
}

// The same for a face that wears pictures. The bones turn its normals later, and here it says how much lighter each place gets.
kernel void coreAct(const device CoreChange *rows [[buffer(0)]], constant float &amount [[buffer(1)]],
                    device packed_float3 *points [[buffer(2)]], device CoreCloth *tones [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    const CoreChange c = rows[i];
    points[c.at] = float3(points[c.at])+amount*float3(c.move);
    tones[c.at].light += amount*c.tilt[0];
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
kernel void coreFacing(const device CoreBind *bind [[buffer(0)]], const device CoreBone *bones [[buffer(1)]],
                       const device packed_float3 *before [[buffer(2)]], const device packed_float3 *after [[buffer(3)]],
                       device packed_float3 *normals [[buffer(4)]], const device uint *list [[buffer(5)]],
                       const device packed_uint3 *corners [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float3 a = 0, b = 0;
    for (uint j=list[i];j<list[i+1];++j) {
        uint3 k = corners[list[j]];
        float3 p = before[k.x], q = after[k.x];
        a += 1e6f*cross(float3(before[k.y])-p,float3(before[k.z])-p);
        b += 1e6f*cross(float3(after[k.y])-q,float3(after[k.z])-q);
    }
    const float la = length(a), lb = length(b);
    if (la < 1e-9f || lb < 1e-9f) return;
    float4 q = 0;
    for (int k = 0; k < 4; ++k) {
        const float w = float(bind[i].weight[k])/65535.f;
        if (w > 0.f) { const float4 t = bones[bind[i].bone[k]].turn; q += dot(q,t) < 0.f ? -w*t : w*t; }
    }
    a = coreTurn(normalize(q),a/la);
    b /= lb;
    const float c = dot(a,b);
    if (c > .99999f || c < -.5f) return;
    const float3 v = cross(a,b), n = normals[i];
    normals[i] = normalize(n+cross(v,n)+cross(v,cross(v,n))/(1.f+c));
}

#if ASHEN_GROW || ASHEN_FOLIAGE || (ASHEN_PATHS && ASHEN_KERNEL)
// BEGIN LEAVES
// A card carries five half widths, transmission, branching depth, lobes and veins.
inline int leafCode(float z) { return int(round(z*16777216.f)); }
inline float leafLight(float z) { return z>=.19f ? .38f : float((leafCode(z)>>15)&3)*.24f; }
inline float leafSpan(int code, float t, float x) {
    int i = min(5,int(6.f*t)), widths = (code&32767)<<3;
    float span = mix(float((widths>>(3*i))&7),float((widths>>(3*i+3))&7),6.f*t-float(i))/7.f;
    return (code&524288)!=0 ? span*(.92f+.19f*cos(32.f*t+.6f*x)) : span;
}
// Across a leaf, along it, and how far inside its edge. A card shows the leaves of the shoot it stands for.
inline float3 blade(float3 f) {
    int code = leafCode(f.z), depth = (code>>17)&3;
    float x = f.x, y = f.y;
    if (depth==3) y -= 2.f*floor(y*.5f+.1f);
    if (depth==1) {
        // A frond: leaflets off both sides of its stem, leaning to the tip and parting toward their ends.
        float off = abs(x), row = 27.f*y-5.5f*off+(x<0.f ? .5f : 0.f), pick = fract(floor(row)*.618f);
        float reach = min(1.f,.35f+5.f*y)*(1.f-.93f*y*y*y)*(.8f+.2f*pick);
        return float3((fract(row)-.5f)*2.f,off,max(min(reach-off,.56f-.34f*off-abs(fract(row)-.5f)),.035f-off));
    }
    if (depth==2 && (code&32767)==9947) {
        // A bough of needles, told by their widths. Twigs stand off its wood on both sides, leaning to the tip, and each
        // is a brush of needles. Two sheets lean differently, so no comb shows.
        float side = x<0.f ? -1.f : 1.f, off = abs(x);
        float2 u = float2(12.f,15.f)*y-float2(5.2f,8.4f)*off+.5f*side+float2(0.f,.37f);
        float2 pick = fract(floor(u)*float2(.618f,.755f)+float2(.27f,.41f)*side), mid = abs(fract(u)-.5f);
        float2 reach = (.45f+.55f*pick)*(1.f-.62f*y*y)*smoothstep(0.f,.16f,y+.06f);
        float2 brush = abs(fract(float2(23.f,26.f)*off-1.7f*mid+7.f*pick)-.5f)*2.f;
        float2 here = min(reach-off,(.17f+.33f*brush)*saturate(2.6f-2.4f*off/max(reach,float2(.01f)))-mid);
        int k = here.y>here.x ? 1 : 0;
        float wood = .05f*(1.f-y)-off;
        return float3((fract(u[k])-.5f)*2.6f,here[k]>wood ? off/max(reach[k],.01f) : y,max(here[k],wood));
    }
    if (depth==2) {
        // A shoot is about nine leaves long and three broad. Four sheets of them lie over each other, each leaf turned
        // out from the wood, fewer toward the rim. A whole clump of shoots, from afar, is as broad as it is long, and each
        // draws its lots from a number of its own above 8.
        float lot = floor(y*.125f);
        y -= 8.f*lot;
        float2 many = lot>0.f ? float2(4.5f,9.f) : float2(1.45f,9.f);
        float3 best = float3(0.f,0.f,-1.f);
        for (int k=0; k<4; ++k) {
            float lean = float(k)*1.7f+.4f;
            float2 q = many*float2(x,y)+float2(3.7f*float(k),5.3f*float(k));
            q = float2(cos(lean)*q.x-sin(lean)*q.y,sin(lean)*q.x+cos(lean)*q.y);
            float2 cell = floor(q), at = q-cell-.5f;
            float pick = fract(sin(dot(cell,float2(12.99f,78.23f))+float(k)+5.7f*lot)*437.58f), other = fract(pick*57.31f);
            // Where the leaf is on the shoot decides whether it is there and which way it points.
            float2 mid = cell+.5f;
            mid = float2(cos(lean)*mid.x+sin(lean)*mid.y,cos(lean)*mid.y-sin(lean)*mid.x)-float2(3.7f*float(k),5.3f*float(k));
            mid /= many;
            float rim = mid.x*mid.x*1.156f+(mid.y-.47f)*(mid.y-.47f)*3.9f;
            if (pick>(lot>0.f ? .74f-1.1f*rim*rim : 1.25f-1.2f*rim*rim)) continue;
            float turn = (mid.x>0.f ? -1.f : 1.f)*(.1f+1.9f*other)+lean;
            float2 l = float2(cos(turn)*at.x+sin(turn)*at.y,cos(turn)*at.y-sin(turn)*at.x);
            float t = l.y+.5f, over = l.x/(.36f+.06f*other);
            if (t<=0.f || t>=1.f) continue;
            float inside = leafSpan(code,t,over)-abs(over);
            if (inside>0.f) return float3(over,lot>0.f ? other : t,inside);
        }
        return best;
    }
    float t = saturate((y-.07f)*1.07527f);
    x += .065f*sin(6.283f*t);
    float span = leafSpan(code,t,x)-.027f*abs(2.f*fract(24.f*t+.29f*x)-1.f);
    return float3(x,t,max(.044f*(1.f-y),span)-abs(x));
}

inline float3 breeze(float3 p, float rise, float2 wind, float time, float3 f) {
    if (f.z<.19f && ((leafCode(f.z)>>17)&3)==3) {
        float t = fract(time*.21f+floor(f.y*.5f)*.618f);
        float sway = sin(18.f*t);
        return float3(t*wind*.08f+.024f*float2(sway,sin(25.f*t)),-rise*t*(1.38f-.38f*t));
    }
    float crown = sin(dot(p.xy,float2(.28f,.17f))-1.7f*time);
    float limb = sin(dot(p,float3(.92f,.41f,1.4f))-3.4f*time);
    float sail = rise*rise*(.027f+.018f*crown+.006f*limb);
    if (f.z<.25f) sail += .0014f*rise*min(f.y,1.f)*sin(dot(p,float3(7,9,6))+10.f*time);
    return float3(sail*wind/(3.f+length(wind)),0.f);
}
// END LEAVES
#endif

#if ASHEN_GROW || (ASHEN_PATHS && ASHEN_KERNEL)
inline float3 blown(const device CoreObject &o, uint i, float3 p, float time) {
    float h = max(.001f,o.data.z);
    float scale = length(float3(o.place[0].z,o.place[1].z,o.place[2].z));
    p += h*scale*breeze(p,saturate(o.points[i].z/h),o.data.xy,time,coreFinish(o,i));
    return p;
}
#endif

inline float4 coreCast(const device CoreObject &o, uint i, constant CoreView &view, uint level) {
    float s = coreMoment(o,view);
    float3 at = corePoint(o,i);
    if (s > 0.f) at = mix(at,corePoint(*o.later,i),s);
#if ASHEN_GROW
    at = blown(o,i,at,view.zenithAndTime.w);
#endif
    float4 p = coreProject(view.sunMatrix * float4(at, 1));
    // Shadow UVs grow upward in light space. Keep the corresponding rows in
    // increasing memory order so caster and receiver slopes share one basis.
    p.xy = p.xy*view.level[level].xy+view.level[level].zw*p.w;
    p.y = -p.y;
    return p;
}

// How the depth of a caster's own triangle runs, a texel across and a texel down. It is read off that triangle and
// never off the pixels beside it: in a block of four that two triangles share, a derivative of depth came out
// otherwise on a renderer's first picture than on every later one.
typedef interpolant<float, interpolation::no_perspective> CoreDepth;
inline float2 coreSlant(CoreDepth depth) {
    const float2 there = float2(depth.interpolate_at_offset(float2(.9375f,0.f)),
                                depth.interpolate_at_offset(float2(0.f,.9375f)));
    return clamp((there-depth.interpolate_at_offset(float2(0.f)))/.9375f,float2(-1),float2(1));
}

struct CoreSlant { float4 position [[position]]; float depth [[center_no_perspective]]; };
vertex CoreSlant coreCaster(uint i [[vertex_id]], uint id [[instance_id]],
                            const device CoreObject *objects [[buffer(0)]],
                            constant CoreView &view [[buffer(1)]], constant uint &level [[buffer(5)]]) {
    const float4 p = coreCast(objects[id],i,view,level);
    return {p,p.z};
}

#if ASHEN_GROW
struct Branch { float4 position [[position]]; float3 finish; float depth [[center_no_perspective]]; };
struct Branched { float3 finish; CoreDepth depth; };
vertex Branch branchCaster(uint i [[vertex_id]], uint id [[instance_id]],
                           const device CoreObject *objects [[buffer(0)]],
                           constant CoreView &view [[buffer(1)]], constant uint &level [[buffer(5)]]) {
    const float4 p = coreCast(objects[id],i,view,level);
    return {p,coreFinish(objects[id],i),p.z};
}
fragment float2 branchSlope(Branched b [[stage_in]]) {
    if (b.finish.z < .19f && blade(b.finish).z <= 0.f) discard_fragment();
    return coreSlant(b.depth);
}
#endif

struct CoreSlanted { CoreDepth depth; };
fragment float2 coreSlope(CoreSlanted p [[stage_in]]) {
    return coreSlant(p.depth);
}

// The share of everything around that a surface mirrors, over the whole lobe.
// Light that meets two or more grains of a rough metal takes a little of its colour each time, and is not lost. `lost` is
// what the first meeting does not send out. Whatever is no metal has a body that takes it up already.
inline float3 coreAgain(float3 face, float metal, float lost) { return 1.f+saturate(face)*(metal*lost/(1.f-lost)); }

inline float3 coreMirrored(float3 face, float rough, float nv, float metal=0.f) {
    float4 r = rough*float4(-1.f,-.0275f,-.572f,.022f)+float4(1.f,.0425f,1.04f,-.04f);
    float a = min(r.x*r.x,exp2(-9.28f*nv))*r.x+r.y;
    return (face*(-1.04f*a+r.z)+(1.04f*a+r.w))*coreAgain(face,metal,.55f*rough);
}

inline float4 skyRow(constant CoreView &view, int i) {
    return reinterpret_cast<constant float4 *>(&view+1)[i];
}

// Every lamp, mirror and bounce asks the same two things of the world. Daylight shaders are the
// largest, and with a copy at each call the compiler runs out of room, so there they share one.
// Share only these two. Sharing the small helpers too made a wood ten times slower.
// A light kernel copies the ray in: shared there, it lost colours of the light its caller was holding, in small
// blocks that moved from run to run. A surface shader with that copy at each call does not get through the compiler.
// A shared function hands back a value. Never pass it the address of a local: Apple's compiler then stops with
// "Unable to materialize frameindex", which Metal reports only as an interrupted connection. Where that line lies nobody
// can foresee, and it differs from chip to chip. When it stops, Core.mm asks for others: with less of the two shared, with one
// search for all rays (8) or with the noise of the weather shared the other way round (4).
#if ASHEN_SOLAR && !(ASHEN_WAY & 2)
#define SHARED_TRACE __attribute__((noinline)) static
#else
#define SHARED_TRACE inline
#endif
#if ASHEN_SOLAR && !(ASHEN_WAY & 1) && !ASHEN_KERNEL
#define SHARED_RAY __attribute__((noinline)) static
#else
#define SHARED_RAY inline
#endif

inline float coreGrain(float3 p);

// BEGIN DAYLIGHT
// The orbit is seen at a slant. Its near half passes in front of the limb.
#if ASHEN_PATHS
inline float3 coreOrbits(float3 sky, float3 d, constant CoreView &view, bool first = true) {
#else
inline float3 coreOrbits(float3 sky, float3 d, constant CoreView &view) {
#endif
    if (view.aurora.w>0.f) {
        float x = atan2(d.y,d.x), t = view.zenithAndTime.w*.14f;
        float band = d.z-.24f-.11f*sin(4.f*x+t+1.4f*sin(7.f*x-t));
        float folds = coreGrain(float3(d.xy*68.f,t))+coreGrain(float3(d.xy*190.f,t))*.42f;
        sky += view.aurora.rgb*folds*folds*smoothstep(-.045f,.01f,band)*exp(-max(0.f,band)*6.f);
    }
    for (int i=0;i<int(view.sky.x);++i) {
        float4 star = skyRow(view,3*i), tint = skyRow(view,3*i+1), shape = skyRow(view,3*i+2);
        float3 axis = normalize(star.xyz);
        if (dot(d,axis)<=0.f) continue;
        float3 side = normalize(cross(axis,abs(axis.z)<.99f ? float3(0,0,1) : float3(0,1,0)));
        float2 q = float2(dot(d,side),dot(d,cross(side,axis)))/sin(star.w);
        float r = length(q), edge = min(.25f,.8f/(view.viewportAndFlags.y*star.w));
        float3 ink = tint.rgb*shape.z;
#if ASHEN_PATHS
        if ((first || i!=0) && r<1.f+edge) {
#else
        if (r<1.f+edge) {
#endif
            float limb = sqrt(saturate(1.f-r*r));
            float stripes = coreGrain(float3(2.f*q.x,q.y*23.f+sin(q.x*3.f)*.34f,limb));
            float light = .18f+.82f*saturate(.68f*limb-.71f*q.x+.24f*q.y);
            sky = mix(sky,ink*mix(.82f+.18f*limb,(.72f+.44f*stripes)*light,shape.w),1.f-smoothstep(1.f-edge,1.f+edge,r));
        }
        if (shape.x>1.f) {
            float2 uv = float2(dot(q,float2(cos(shape.y),sin(shape.y))),dot(q,float2(-sin(shape.y),cos(shape.y))));
            float belt = length(uv*float2(1,4.2f));
            if (belt>1.18f && belt<shape.x && (r>=1.f || uv.y<0.f))
                sky = mix(sky,ink*(.55f+.2f*sin(43.f*belt)+.08f*sin(137.f*belt)),.78f);
        }
    }
    return sky;
}

// Sky radiance in units of diffuse white. The wide lobe is molecular scattering,
// the narrow one is forward scatter from haze. Keep the disc out of diffuse rays.
inline float3 coreDaySky(float3 d, constant CoreView &view, bool disc) {
    float z = saturate(d.z), mu = dot(d,view.directionAndPower.xyz), haze = view.room.w-1.f;
    float3 top = view.dome.rgb, rim = view.rimLight.rgb;
    float dusk = view.dome.w, path = exp(-z*view.rimLight.w);
    rim *= mix(float3(.57f,.68f,.82f),float3(1),dusk);
    float3 sky = mix(top,rim,path)*(.86f+.28f*mu*mu);
    // The earth's shadow rises opposite the sun, with a rose band just above it.
    // At twilight the moon can carry the direct beam while the sunset still colours the air.
    bool moon = view.groundLight.w<0.f;
    float belt = z+(moon ? -1.25f : 1.25f)*view.directionAndPower.z;
    float solar = moon ? -mu : mu;
    // Bring in the brightness last. Apple's OpenGL compiler never finishes otherwise.
    const float3 blue = float3(.21f,.28f,.48f), pink = float3(.84f,.41f,.42f);
    float3 east = mix(blue,pink,smoothstep(-.045f,.045f,belt))*exp(-7.f*max(0.f,belt-.045f));
    float away = dusk*(1.f-smoothstep(.1f,.94f,solar));
    sky = mix(sky,top*(1.f-path)+rim.r*mix(blue*1.22f*path,east,smoothstep(-.58f,.89f,-solar)),away);
    float3 beam = view.beam.rgb;
    float forward = 1.f/max(.022f,1.022f-mu);
    sky += beam*((.003f+.012f*haze)*forward*sqrt(forward));
    if (disc && (view.sky.x>0.f || view.aurora.w>0.f)) sky = coreOrbits(sky,d,view);
    if (disc && view.sky.x==0.f && view.lamp.w <= 0.f) {
        float radius = max(.0001f,view.sky.w);
        sky += beam*540.f*(1.f-smoothstep(radius*.7f,radius*1.3f,length(d-view.directionAndPower.xyz)));
    }
    return sky;
}

inline float3 coreDaySky(float3 d, constant CoreView &view) { return coreDaySky(d,view,false); }

inline float3 cloudPoint(float3 p, constant CoreView &view) {
    p.xy -= view.drift.xy*view.zenithAndTime.w;
    p.x /= view.drift.z;
    return p/view.bank.z;
}

// Four corners at once. The two Z planes share the same interpolation.
inline float cloudNoise(float3 p) {
    float3 cell = floor(p), f = fract(p);
    f = f*f*(3.f-2.f*f);
    float4 h = dot(cell,float3(1,157,113))+float4(0,1,157,158);
    float4 v = mix(fract(sin(h)*4375.3f),fract(sin(h+113.f)*4375.3f),f.z);
    return mix(mix(v.x,v.y,f.x),mix(v.z,v.w,f.x),f.y);
}

inline float cloudMass(float3 q) { return .72f*coreGrain(q)+.28f*coreGrain(q*2.3f); }

// The middle of the same bank, projected along the beam.
inline float coreCloudShade(float3 p, constant CoreView &view) {
    float top = view.bank.x+view.bank.y;
    if (view.weather.x<=0.f || p.z>=top) return 1.f;
    float3 sun = view.directionAndPower.xyz;
    float3 q = cloudPoint(p+sun*(max(0.f,top-.66f*view.bank.y-p.z)/max(.08f,sun.z)),view);
    float edge = cloudMass(q)+.49f*view.weather.x;
    return 1.f-(1.f-exp(-.22f*view.bank.w))*smoothstep(.62f,.86f,edge)*saturate((top-p.z)/view.bank.y);
}

inline float3 coreWaterBeam(float3 p, constant CoreView &view) {
    if (view.sky.z<=0.f || p.z>=view.sky.z) return float3(1);
    float depth = view.sky.z-p.z, t = view.zenithAndTime.w;
    float2 q = p.xy+depth*view.directionAndPower.xy+.17f*t;
    float a = sin(4.f*q.x+sin(5.f*q.y-t))+sin(3.7f*q.y+1.7f*sin(q.x*3.f+t));
    return exp(-depth*float3(.21f,.055f,.032f))*(.64f+2.2f*exp(-18.f*a*a));
}

// Higher ground sees less of the column, especially when the sun is low.
inline float3 coreBeam(float3 p, constant CoreView &view) {
    float z = view.directionAndPower.z;
    float3 depth = float3(.062f,.129f,.265f)+.12f*(view.room.w-1.f);
    float above = (1.f-exp(-max(0.f,p.z)/8000.f))*view.beam.w;
    float light = view.groundLight.w>0.f ? smoothstep(-.007f,.006f,z+sqrt(max(0.f,p.z)*3.14e-7f)) : 1.f;
    return view.beam.rgb*light*exp(min(above*depth,1.5f))*coreCloudShade(p,view)*coreWaterBeam(p,view);
}

inline float3 coreOther(float3 n, constant CoreView &view) {
    float3 light = view.groundLight.rgb*(.5f-.5f*n.z);
    for (int i=1;i<int(view.sky.x);++i) {
        float4 c = skyRow(view,3*i+1);
        light += c.rgb*c.w*saturate(dot(n,normalize(skyRow(view,3*i).xyz)));
    }
    return light;
}

// Direct and diffuse light on an open face. The shadow is a share, from zero to one.
inline float3 coreDaylight(float3 p, float3 n, float sun, constant CoreView &view, float sky) {
    if (sky==0.f && sun==0.f) return view.groundLight.rgb*(.5f-.5f*n.z);
    float3 beam = coreBeam(p,view);
    float3 up = view.skyUp.rgb;
    float3 down = .17f*(up+beam*saturate(view.directionAndPower.z));
    float3 fill = mix(down,up,.5f+.5f*n.z);
    return (sky>0.f ? coreOther(n,view) : view.groundLight.rgb*(.5f-.5f*n.z))+fill*(sky*view.sunlightAndAmbient.w/.39f)+beam*(sun*saturate(dot(n,view.directionAndPower.xyz)));
}

inline float3 coreDaylight(float3 p, float3 n, float sun, constant CoreView &view) { return coreDaylight(p,n,sun,view,1.f); }

// Integral of an exponential density between two heights. Return the light
// scattered into the path and pass back the fraction that made it through.
struct CoreAir { float3 light, through; };
inline CoreAir coreAerial(float3 a, float3 b, constant CoreView &view) {
    float3 ray = b-a;
    float distance = max(.0001f,length(ray));
    float haze = view.room.w-1.f, scale = view.airLight.w;
    float h = abs(ray.z)*scale;
    float column = distance*exp(-max(-.5f,min(a.z,b.z)*scale))*(h < .002f ? 1.f-.5f*h : (1.f-exp(-h))/h);
    float3 extinction = mix(float3(.68f,1.f,1.42f),float3(1.f),haze);
    float3 through = exp(-extinction*(view.horizonAndFog.w*column));
    // Nearby air sees the whole dome. Only forward scatter takes the sunset colour.
    float mu = dot(ray/distance,view.directionAndPower.xyz);
    float3 local = view.airLight.rgb, rim = view.rimLight.rgb;
    float forward = smoothstep(.52f,1.f,mu);
    if (view.groundLight.w<0.f) forward = mix(smoothstep(.52f,1.f,-mu),forward,smoothstep(.14f,.22f,view.directionAndPower.z));
    float3 scatter = (1.f-through)*mix(local,rim,forward)*smoothstep(0.f,.003f,1.f-through.g);
    for (int i=0;i<int(view.sky.y);++i) {
        int row = 3*int(view.sky.x)+2*i;
        float4 ink = skyRow(view,row), layer = skyRow(view,row+1);
        float x = (a.z-layer.x)/layer.y, y = (b.z-layer.x)/layer.y;
        float mass = abs(y-x)<.002f ? exp(-abs(x)) :
            (sign(y)*(1.f-exp(-abs(y)))-sign(x)*(1.f-exp(-abs(x))))/(y-x);
        float keep = exp(-distance*ink.w*mass);
        scatter = mix(ink.rgb,scatter,keep);
        through *= keep;
    }
    if (view.sky.z>0.f) {
        float wet = clamp((view.sky.z-min(a.z,b.z))/max(.0001f,abs(ray.z)),0.f,1.f);
        float3 keep = exp(-distance*wet*float3(.135f,.025f,.014f));
        float up = saturate(.42f+.75f*ray.z/distance);
        scatter = mix(float3(.002f,.125f,.195f)*(.16f+1.45f*up*up),scatter,keep);
        through *= keep;
    }
    return CoreAir{scatter,through};
}

// A street seen from far away acts as one broad warm source.
inline float3 townLight(float3 p, constant CoreView &view) {
    float glow = 0.f;
    for (int i=0;i<int(view.adaptation.x);++i) {
        float4 town = skyRow(view,3*int(view.sky.x)+2*int(view.sky.y)+i);
        float3 d = (p-town.xyz)/max(1.f,town.w);
        glow += 1.f/(1.f+dot(d,d)*4.f);
    }
    return float3(.136f,.046f,.014f)*(glow*view.adaptation.w);
}

// Clip the ray to both faces and the first solid. Step in metres, also when looking down.
inline CoreAir coreCloud(float3 eye, float3 ray, float farthest, constant CoreView &view, bool mirror) {
    float base = view.bank.x, depth = view.bank.y;
    float dz = abs(ray.z)<.00001f ? .00001f : ray.z;
    float a = (base-eye.z)/dz, b = (base+depth-eye.z)/dz;
    float start = max(0.f,min(a,b)), stop = min(farthest,max(a,b));
    float scale = view.bank.z, span = min(stop-start,scale*18.f);
    if (span<=0.f || start>80000.f) return CoreAir{float3(0),float3(1)};
    float3 sun = view.directionAndPower.xyz;
    float mu = pow(saturate(dot(ray,sun)),12.f);
    float pixel = max(start,depth)/view.viewportAndFlags.y;
    float count = span/max(pixel,min(depth,scale)*.043f);
    count = clamp(count,3.f,(mirror ? .42f : 2.5f)*sqrt(view.viewportAndFlags.y));
    float stepM = span/count, spacing = max(pixel,stepM)/scale;
    float middle = view.drift.w*.24f*(1.f-smoothstep(.08f,.24f,spacing));
    float fine = view.drift.w*.17f*(1.f-smoothstep(.024f,.12f,spacing));
    float torn = view.drift.w*.085f*(1.f-smoothstep(.009f,.057f,spacing));
    float offset = (view.shutter.z+.5f)/max(1.f,view.shutter.w);
    float3 scatter = 0;
    float trans = 1.f;
    float3 fill = .71f*view.skyUp.rgb+.15f*view.rimLight.rgb;
    // A final fraction keeps adjacent sightlines on the same steps.
    for (int i=0;float(i)<count && trans>.008f;++i) {
        float part = min(1.f,count-float(i));
        float t = start+(float(i)+part*offset)*stepM;
        float3 p = eye+t*ray, q = cloudPoint(p,view);
        float z = (p.z-base)/depth;
        float mass = cloudMass(q);
        float boundary = .697f+.29f*z*z-.49f*view.weather.x, edge = mass-boundary;
        if (edge<-.06f-.5f*(middle+fine+torn)) continue;
        edge += middle*(cloudNoise(q*6.3f)-.5f)+fine*(cloudNoise(q*16.1f)-.5f);
        if (torn>0.f) edge += torn*(cloudNoise(q*38.f)-.5f);
        float gas = smoothstep(-.048f,.065f,edge)*smoothstep(0.f,.12f,z)*(1.f-smoothstep(.86f,1.f,z));
        if (gas==0.f) continue;
        float opacity = 1.f-exp(-gas*view.bank.w*stepM*part/depth);
        float3 ahead = q+.074f*sun;
        float shade = cloudMass(ahead)+middle*(cloudNoise(ahead*6.3f)-.5f)+fine*(cloudNoise(ahead*16.1f)-.5f);
        float side = saturate(.15f+1.05f*z+4.6f*(edge+boundary-shade)-1.55f*edge);
        float silver = mu*(1.f-smoothstep(.01f,.15f,edge));
        float3 light = fill*(.29f+.79f*z)+view.beam.rgb*(.024f+.86f*side*side+.62f*silver)+townLight(p,view)*(1.f-z);
        float clear = exp(-view.horizonAndFog.w*t*.53f);
        scatter += trans*opacity*mix(view.rimLight.rgb*.72f,light,clear);
        trans *= 1.f-opacity;
    }
    // Single clouds melt into the haze at the horizon. Cut off, they would end in a ruled line. A closed deck goes on, see studioSky.
    const float near = mix(1.f-smoothstep(32000.f,78000.f,start),1.f,smoothstep(.42f,.88f,view.weather.x));
    return CoreAir{scatter*near,float3(mix(1.f,trans,near))};
}
// END DAYLIGHT

// The sky as a rough mirror sees it, over ground of a middling grey in the same light.
inline float3 coreAround(float3 dir, float rough, constant CoreView &view) {
    float3 sky = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,pow(saturate(dir.z),.58f));
    sky = pow(max(sky,float3(0)),float3(2.2f));
    float3 fill = view.sunlightAndAmbient.w*mix(float3(.50,.43,.39),float3(.81,.94,1.13),.5f+.5f*dir.z);
    float up = smoothstep(-.06f-.9f*rough,.06f+.9f*rough,dir.z);
    float3 ground = .4f*(fill+view.sunlightAndAmbient.xyz*view.directionAndPower.w*saturate(view.directionAndPower.z));
    if (ASHEN_SOLAR) return mix(.18f*(view.skyUp.rgb+view.beam.rgb*saturate(view.directionAndPower.z)),coreDaySky(dir,view),up);
    return mix(ground,max(sky,.7f*fill),up);
}

#if ASHEN_PAINT || ASHEN_AMONG
constexpr sampler coreWrap(coord::normalized, address::repeat, filter::linear, mip_filter::linear, max_anisotropy(8));

struct CoreLook { float3 color, glow; float opacity, rough, metal, crease; };

// Everything a paint says about one spot, but which way it faces.
template <typename Blur> inline CoreLook coreLook(const device CorePaint &q, float2 uv, float4 ink, Blur blur) {
    float4 base = is_null_texture(q.base) ? float4(1) : q.base.sample(coreWrap,uv,blur);
    float3 finish = is_null_texture(q.finish) ? float3(1) : q.finish.sample(coreWrap,uv,blur).rgb;
    float3 glow = is_null_texture(q.glow) ? float3(1) : q.glow.sample(coreWrap,uv,blur).rgb;
    return {base.rgb*q.color.rgb*ink.rgb, glow*q.light.rgb, base.a*q.color.a*ink.a,
            clamp(finish.r*q.matter.x,.03f,1.f), finish.g*q.matter.y, mix(1.f,finish.b,q.matter.z)};
}

// Light runs along the bright streaks of a picture, and their dots move with it. `finish` holds how much of a
// streak a spot is and how far along it lies, as the sine and cosine of an angle, so the way it runs is the slope.
template <typename Blur> inline float3 coreFlow(const device CorePaint &q, float2 uv, float t, float much, Blur blur) {
    float3 base = q.base.sample(coreWrap,uv,blur).rgb;
    float2 size = float2(q.finish.get_width(),q.finish.get_height());
    float3 here = q.finish.sample(coreWrap,uv,level(0.f)).xyz;
    float2 turn = here.yz*2.f-1.f;
    float streak = here.x*much;
    if (streak < .004f) return base;
    float2 right = q.finish.sample(coreWrap,uv+float2(2.f/size.x,0.f),level(0.f)).yz*2.f-1.f;
    float2 down = q.finish.sample(coreWrap,uv+float2(0.f,2.f/size.y),level(0.f)).yz*2.f-1.f;
    float2 way = float2(turn.y*right.x-turn.x*right.y,turn.y*down.x-turn.x*down.y);
    way *= rsqrt(max(dot(way,way),1e-7f));
    // Two copies slide along and take turns, each unseen while it jumps back.
    float angle = atan2(turn.x,turn.y), pace = t*q.flow.z;
    float2 slide = fract(float2(0.f,.5f)+pace*.55f+.5f*turn.x)-.5f;
    float3 a = q.base.sample(coreWrap,uv-way*(slide.x*q.flow.y)/size,blur).rgb, b = q.base.sample(coreWrap,uv-way*(slide.y*q.flow.y)/size,blur).rgb;
    base = mix(base,mix(b,a,1.f-2.f*abs(slide.x)),saturate(streak*1.6f));
    float first = pow(.5f+.5f*cos(angle-pace*2.4f),6.f), next = pow(.5f+.5f*cos(2.f*angle-pace*3.7f+1.f),8.f);
    return base*(1.f+streak*(1.9f*first+.9f*next-.3f));
}

inline float4 coreInk(const device CoreObject &o, uint i) {
    float4 ink = unpack_unorm4x8_to_float(as_type<uint>(float(o.wrap[i].z)));
    return float4(pow(ink.rgb,float3(2.2f)),ink.a);
}

// The same for a ray that struck a triangle. `cone` is how wide the ray is there.
inline CoreLook coreStruck(const device CoreObject &o, uint triangle, float2 at, float cone) {
    uint3 i = triangle*3u+uint3(0u,1u,2u);
    if (o.corners) i = uint3(o.corners[i.x],o.corners[i.y],o.corners[i.z]);
    float2 a = float3(o.wrap[i.x]).xy, b = float3(o.wrap[i.y]).xy, c = float3(o.wrap[i.z]).xy;
    float3 p = corePoint(o,i.x), q = corePoint(o,i.y)-p, r = corePoint(o,i.z)-p;
    float2 s = b-a, t = c-a;
    // The picture per metre says which of its sizes is as fine as the ray can tell.
    float fine = sqrt(abs(s.x*t.y-s.y*t.x)/max(length(cross(q,r)),1e-12f));
    float wide = is_null_texture(o.paint->base) ? 1024.f : float(o.paint->base.get_width());
    float third = 1.f-at.x-at.y;
    CoreLook look = coreLook(*o.paint,a*third+b*at.x+c*at.y,coreInk(o,i.x)*third+coreInk(o,i.y)*at.x+coreInk(o,i.z)*at.y,
                             level(max(0.f,log2(max(1e-6f,cone*fine*wide)))));
    if (o.paint->way.z > 0.f) look.opacity = step(o.paint->way.y,look.opacity);
    return look;
}
#endif

// How a real surface shines: the light one lobe sends to the eye, for light of strength one.
// How much one meeting of the lobe below loses, by its width and the slant of the eye.
inline float coreLost(float wide, float nv) {
    float a = sqrt(wide), k = .328f*a;
    return wide*(2.68f-a*(3.323f-1.335f*a))*nv*(1.f+k)/(nv+k);
}

inline float3 coreGloss(float3 n, float3 v, float3 l, float wide, float3 face, float metal=0.f) {
    float3 h = normalize(l+v);
    float nl = saturate(dot(n,l)), nv = max(abs(dot(n,v)),.002f), nh = saturate(dot(n,h));
    float d = nh*nh*(wide-1.f)+1.f;
    float seen = .5f/max(1e-5f,nl*sqrt(nv*nv*(1.f-wide)+wide)+nv*sqrt(nl*nl*(1.f-wide)+wide));
    return (face+(1.f-face)*pow(1.f-saturate(dot(v,h)),5.f))*(wide/max(1e-9f,d*d)*seen*nl)
          *coreAgain(face,metal,coreLost(wide,min(nv,1.f)));
}

#if (ASHEN_PAINT && ASHEN_VEIL) || ASHEN_SHEER
inline float coreThreshold(float2 pixel) {
    uint2 cell = uint2(pixel) & 3u;
    const float order[16] = {0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5};
    return (order[4*cell.y+cell.x]+.5f)/16.f;
}
#endif

#if ASHEN_SHEER
// Keep the cloth apart from its fade: even where it disappears it is not the solid figure.
inline float2 coreSheer(const device CoreWear &wear, uint i) {
    const float2 cloth = max(float2(char4(wear.seen[i*uint(wear.kind.z)].own).zy),0.f);
    return float2(cloth.x,127.f-cloth.y)/127.f;
}

struct CoreClothCast { float4 position [[position]]; float2 sheer; float depth [[center_no_perspective]]; };
struct CoreClothCaught { float4 position [[position]]; float2 sheer; CoreDepth depth; };
vertex CoreClothCast coreClothCaster(uint i [[vertex_id]], uint id [[instance_id]],
                                     const device CoreObject *objects [[buffer(0)]], constant CoreView &view [[buffer(1)]],
                                     constant uint &level [[buffer(5)]]) {
    const float4 p = coreCast(objects[id],i,view,level);
    return {p,coreSheer(*objects[id].wear,i),p.z};
}
fragment float2 coreClothSlope(CoreClothCaught in [[stage_in]], bool front [[front_facing]]) {
    const float2 slope = coreSlant(in.depth);
    // coreCast turns Y over, so the side facing the sun winds clockwise.
    if (in.sheer.x > 0.f && (!front || in.sheer.x*in.sheer.y < coreThreshold(in.position.xy))) discard_fragment();
    return slope;
}
#endif

#if ASHEN_PAINT && ASHEN_VEIL
struct CoreCast { float4 position [[position]]; float2 wrap; float4 ink; uint own [[flat]]; float depth [[center_no_perspective]]; };
struct CoreCaught { float4 position [[position]]; float2 wrap; float4 ink; uint own [[flat]]; CoreDepth depth; };

// Leaves and lace throw shadows with holes in them, and gauze a thin one.
vertex CoreCast coreVeilCaster(uint i [[vertex_id]], uint id [[instance_id]],
                               const device CoreObject *objects [[buffer(0)]], constant CoreView &view [[buffer(1)]],
                               constant uint &level [[buffer(5)]]) {
    const float4 p = coreCast(objects[id],i,view,level);
    return {p,float3(objects[id].wrap[i]).xy,coreInk(objects[id],i),id,p.z};
}

fragment float2 coreVeilSlope(CoreCaught in [[stage_in]], const device CoreObject *objects [[buffer(4)]]) {
    const device CorePaint &q = *objects[in.own].paint;
    float solid = coreLook(q,in.wrap,in.ink,bias(0.f)).opacity;
    const float2 slope = coreSlant(in.depth); // before anything is thrown away
    if (solid < (q.light.w > 1.5f ? coreThreshold(in.position.xy) : q.way.y)) discard_fragment();
    return slope;
}
#endif

struct CoreSky {
    float4 position [[position]];
    float2 ndc;
};

// It lies as far as depth goes, so it is worked out only where nothing stands before it.
vertex CoreSky coreBackground(uint i [[vertex_id]], constant CoreView &view [[buffer(1)]]) {
    float2 p = float2(float((i << 1) & 2u), float(i & 2u)) * 2.0f - 1.0f;
    return {float4(p, view.room.w > 0 ? 0 : 1, 1), p};
}


inline float coreShuffle(float2 pixel, float index);

// World-anchored stars and a moving slab of participating cloud density.
inline float studioHash(float3 p) {
    p = fract(p * float3(.1031, .11369, .13787));
    p += dot(p, p.yzx + 19.19f);
    return fract((p.x + p.y)*p.z);
}

// BEGIN SKY
// `span` is how far apart two pixels look on it. A mirror asks many times a pixel, so each of its
// rays walks a few steps of its own through the cloud and together they see all of it.
inline float3 studioSky(float3 rgb, float3 ray, float2 span, constant CoreView &view, bool mirrored = false) {
    float t = view.zenithAndTime.w;
    if (view.weather.y > 0) {
        float3 p = ray * 184.f;
        float3 c = floor(p);
        float h = studioHash(c);
        float d = length(fract(p) - .5f);
        // Convolve the Gaussian core with the pixel footprint. Compensate
        // for its wider profile so stars don't pulse during a slow pan.
        span *= 184.f;
        float width = 1.f+62.f*dot(span,span)/(12.f*max(1.f,view.shutter.w));
        float sparkle = exp(-d*d*(62.f/width)) * smoothstep(.87f, 1.f, h)/width;
        sparkle *= 1.f-smoothstep(.34f,.5f,d);
        rgb += view.weather.y * sparkle * mix(float3(.62,.8,1), float3(1,.82,.54), studioHash(c+1.f));
    }
    if (view.weather.x <= 0) return rgb;
    if (view.room.w>0.f) {
        // A closed deck goes on to the horizon. Its last part is seen everywhere below. That is for the sky alone. Whatever
        // stands before it is looked at along its own ray.
        float low = (view.bank.x-view.eyeAndPlane.z)/74000.f;
        if (view.weather.x>.42f && low>0.f) ray.z = max(ray.z,low);
        CoreAir cloud = coreCloud(view.eyeAndPlane.xyz,ray,80000.f,view,mirrored);
        return pow(cloud.light+cloud.through*pow(rgb,float3(2.2f)),float3(1.f/2.2f));
    }
    if (ray.z < .005f) return rgb;
    float3 light = view.directionAndPower.xyz;
    float3 p = view.eyeAndPlane.xyz * .018f + float3(.012f*t,0,0);
    float3 stepRay = ray / max(ray.z, .08f);
    p += stepRay * (1.2f - p.z);
    float trans = 1;
    float3 scatter = 0;
    float phase = pow(saturate(dot(ray, light)), 9.f);
    float3 warm = view.sunlightAndAmbient.xyz * min(1.6f,view.directionAndPower.w*.52f);
    // A moving camera must not reseed the density integral at every pixel.
    // Stratify the distance through the cloud over the exposure instead.
    float jitter = mirrored ? fract(studioHash(ray*913.f)+view.shutter.z*.61803399f) : (view.shutter.z + .5f) / max(1.f, view.shutter.w);
    // Long grazing rays span many density cells. Integrate more slices there
    // and suppress noise octaves too fine for the spacing between samples.
    float depth = .52f*3.1f*length(stepRay);
    float slices = clamp(depth*5.f,20.f,60.f);
    float spacing = depth/slices;
    if (mirrored) slices = 6.f;
    float middle = .26f*(1.f-smoothstep(.38f,1.1f,spacing*2.2f));
    float fine = mirrored ? 0.f : .10f*(1.f-smoothstep(.40f,1.1f,spacing*5.1f));
    for (int i=0; i<60; ++i) {
        float fraction = saturate(slices-float(i));
        if (fraction <= 0.f) break;
        float z = (float(i)+fraction*jitter)/slices;
        float3 q = (p + z*.52f*stepRay) * 3.1f;
        float a = coreGrain(q);
        float n = .5f + .64f*(a-.5f) + middle*(coreGrain(q*2.2f)-.5f);
        if (fine>0.f) n += fine*(coreGrain(q*5.1f)-.5f);
        float gas = saturate((n-.77f+.47f*view.weather.x)*5.f - 2.4f*(z-.5f)*(z-.5f));
        float opacity = 1.f-exp(-gas*7.4f*fraction/(slices*max(ray.z,.24f)));
        float diffuse = saturate(.44f + 2.7f*(a-coreGrain(q+.36f*light)) + z*.36f);
        float3 tint = view.horizonAndFog.xyz*.39f + warm * diffuse*(.57f+.48f*phase);
        scatter += trans * opacity * tint;
        trans *= 1.f-opacity;
        if (trans < .01f) break;
    }
    return mix(rgb, rgb*trans + scatter, smoothstep(.005f,.14f,ray.z));
}

// END SKY
#if ASHEN_NATURE
inline void natureSky(float3 ray, constant CoreView &view, thread float3 &sky, thread bool &under);
inline float3 natureVertex(const device CoreObject &o, uint i, float3 at, thread float3 &normal, constant CoreView &view, float time);
#endif
// A colour read from an sRGB picture, in the terms of the finish. That ends in a 2.2 power and not in the sRGB curve,
// so dark tones would come out up to 8 of 255 levels lighter than in the picture. HDR ends in a curve of its own.
inline float3 inFinish(float3 c) {
#if ASHEN_PQ
    return c;
#else
    c = max(c,0.f);
    return pow(select(1.055f*pow(c,1.f/2.4f)-.055f,12.92f*c,c <= .0031308f),2.2f);
#endif
}

// The `base` to give an unlit surface so that `y`, linear and up to 1, is the colour
// on screen. It undoes the finishing curve, so the surface can match a picture exactly.
inline float3 onScreen(float3 y, constant CoreView &view) {
    y = clamp(y,0.f,.97f);
#if ASHEN_FILM && !ASHEN_PQ
    float top = max(y.r,max(y.g,y.b));
    if (top <= .34f) return y/view.weather.w;
    float k = (top-.34f)/.66f, peak = .34f+.66f*k/(1.f-k), w = .35f*(1.f-smoothstep(1.5f,6.f,peak)), h = w*top/peak;
    float3 low = y/(1.f-w+h);                                          // below the shoulder
    float3 a = float3(h), b = .34f*h+.66f*h+(1.f-w)-y, q = .66f*(.34f*(1.f-w)+.34f*h-y);  // above it, x past .34
    float3 x = 2.f*-q/max(b+sqrt(max(b*b-4.f*a*q,0.f)),1e-6f);
    return select(low,.34f+x,low > .34f)/view.weather.w;
#elif ASHEN_LINEAR && !ASHEN_PQ
    float3 a = 2.51f-2.43f*y, b = .03f-.59f*y;
    return (sqrt(max(b*b+.56f*a*y,0.f))-b)/(2.f*a)/view.weather.w;
#elif ASHEN_LINEAR
    return y/view.weather.w;
#else
    return -log(1.f-y);
#endif
}

#if ASHEN_PATHS
// The sun occupies a spherical cap. Its integrated radiance is pi times the light on diffuse white.
inline float sunCap(constant CoreView &view) {
    const float r = max(.0001f,view.sky.w);
    return 2.f*pow(sin(.5f*r),2.f);
}
inline float3 sunBeam(float3 p, constant CoreView &view) {
    if (view.lamp.w>0.f) return 0.f;
    return view.room.w>0.f ? coreBeam(p,view) : view.directionAndPower.w*view.sunlightAndAmbient.xyz;
}
inline float3 pathSky(float3 dir, constant CoreView &view, bool seen) {
    float3 sky = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,pow(saturate(dir.z),.58f));
    if (view.room.w>0.f) {
        float3 day = coreDaySky(dir,view);
        if (view.sky.x>0.f || view.aurora.w>0.f) day = coreOrbits(day,dir,view,seen);
        sky = pow(max(day,0.f),1.f/2.2f);
    }
    const float span = 2.f/(length(float3(view.camera[0].y,view.camera[1].y,view.camera[2].y))*view.viewportAndFlags.y);
    return pow(max(studioSky(sky,dir,float2(span),view,true),0.f),2.2f);
}
inline float3 sunDisc(float3 p, float3 dir, float chance, constant CoreView &view, bool seen) {
    if (seen && view.sky.x>0.f) return 0.f;             // the first body's own disc replaces the lighting disc
    const float cap = sunCap(view);
    if (length_squared(dir-view.directionAndPower.xyz)>2.f*cap) return 0.f;
    const float density = 1.f/(2.f*M_PI_F*cap);
    return sunBeam(p,view)*(M_PI_F*density*(chance>0.f ? chance/(chance+density) : 1.f));
}
#endif

// ASHEN_COMMON
fragment float4 coreSky(CoreSky in [[stage_in]], constant CoreView &view [[buffer(1)]]) {
    // Use the far plane. A near point loses its direction when the eye is kilometres from zero.
    float4 farPoint = view.inverseCamera * float4(in.ndc, view.room.w>0 ? 0 : 1, 1);
    float3 ray = normalize(view.room.w>0 ? farPoint.xyz-view.eyeAndPlane.xyz*farPoint.w : farPoint.xyz/farPoint.w-view.eyeAndPlane.xyz);
#if ASHEN_PATHS
    float3 sky = pow(pathSky(ray,view,true)+sunDisc(view.eyeAndPlane.xyz,ray,0.f,view,true),1.f/2.2f);
#else
    float3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.f, ray.z), .58f));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.f);
    // It has the colour of its light and stays as bright, and one that gives little is a moon.
    const float3 shines = view.sunlightAndAmbient.xyz; float3 own = min(shines/float3(1.f,.86f,.67f), 1.6f);
    own *= max(1.f, max3(shines.x,shines.y,shines.z)/max(dot(own,float3(.2126f,.7152f,.0722f)),1e-4f));
    sky += (float3(.25, .17, .08) * pow(sun, 24.f) + float3(.6, .51, .32) * smoothstep(.9994f, .99983f, sun))
         * own * pow(min(1.f,view.directionAndPower.w),.45f);
    if (view.room.w>0) sky = pow(coreDaySky(ray,view,true),1.f/2.2f);
    sky = studioSky(sky, ray, float2(length(dfdx(ray)),length(dfdy(ray))), view);
#endif
#if ASHEN_NATURE
    bool natUnder = false; natureSky(ray, view, sky, natUnder); if (natUnder) return float4(ASHEN_LINEAR ? pow(max(sky,float3(0)),float3(2.2f)) : sky, 1);
#endif
    if (view.sky.z>0.f || view.sky.y>0.f) {
        float3 eye = view.eyeAndPlane.xyz;
        CoreAir air = coreAerial(eye,eye+ray*3000.f,view);
        sky = pow(air.light+air.through*pow(max(sky,0.f),2.2f),1.f/2.2f);
    }
    // inverseCamera already includes the jitter for world-space rays. Screen
    // shaders using in.ndc need the same subpixel sample position.
    in.ndc += view.shutter.xy;
    // ASHEN_SKY
#if ASHEN_LINEAR
    sky = pow(max(sky,float3(0)),float3(2.2f));
#endif
#if ASHEN_PATHS
    sky = min(sky,65504.f);  // the camera target is half precision
#endif
    return float4(sky, 1);
}

#if ASHEN_LIFE == 3 || ASHEN_LIFE == 5
// A strand is a flat ribbon for rays and turns to face the eye when it is drawn.
// Its normals run along it and finish.y is half its width, negative on one edge.
inline float3 strandPoint(const device CoreObject &o, uint i, constant CoreView &view, float3 along) {
    float half_ = float3(o.surface[2*i+1]).y;
    float4 p = float4(float3(o.points[i]),1.f);
    float3 side;
    if (o.wrapped==1 && o.points!=o.wrap) {
        // A shell may precede the ribbons by an odd number of vertices. Width names the mate.
        if (half_==0.f) return corePlaced(o,p);
        float3 other = o.points[half_>0.f ? i+1 : i-1];
        side = strandNormal(p.xyz-other);
        p.xyz = .5f*(p.xyz+other);
    } else {
        float3 t = float3(o.normals[i]);
        if (o.wrapped==1) t = strandNormal(t);
        side = normalize(cross(t,abs(t.z)<.95f ? float3(0,0,1) : float3(0,1,0)));
        p.xyz -= side*half_;
    }
    float3 at = float3(dot(o.place[0],p),dot(o.place[1],p),dot(o.place[2],p));
    float size = length(float3(dot(o.place[0].xyz,side),dot(o.place[1].xyz,side),dot(o.place[2].xyz,side)));
    // From afar a strand is drawn at least most of a pixel wide, so it stays a line and not a row of dots.
    float w = (view.camera*float4(at,1)).w, pixel = 2.f*w/(length(float3(view.camera[0][1],view.camera[1][1],view.camera[2][1]))*view.viewportAndFlags.y);
    half_ *= size*clamp(.30f*pixel/max(abs(half_)*size,1e-7f),1.f,2.6f);
    return at+normalize(cross(along,view.eyeAndPlane.xyz-at))*half_;
}

#endif

#if ASHEN_WORN || ASHEN_RELIGHT
constant float coreWornLit = 1.6f; // LIT in around.py
struct CoreWornAt { float2 at[4]; float4 seen, share; int4 which; float plain, hollow, sheer, glow; bool own; };
inline CoreWornAt coreWornAt(const device CoreObject &o, uint facet, float3 where) {
    const device CoreWear &wear = *o.wear;
    const device CoreWorn &set = *wear.set;
    const uint3 corner = uint3(o.corners[3*facet],o.corners[3*facet+1],o.corners[3*facet+2])*uint(wear.kind.z);
    const device CoreSeen *mine[3] = {wear.seen+corner.x,wear.seen+corner.y,wear.seen+corner.z};
    CoreWornAt out = {};
    out.which = int4(-1);
    float own = 0.f;
    for (int c=0; c<3; ++c) if (char4(mine[c]->own).x == -127) own += where[c]; // where no picture ever saw it, a hand, or a lock of loose hair
    out.own = own > .5f;
    for (int c=0; c<3; ++c) out.hollow += where[c]*max(0.f,float(char4(mine[c]->own).y))/127.f;
    for (int c=0; c<3; ++c) out.sheer += where[c]*max(0.f,float(char4(mine[c]->own).z))/127.f;
    for (int c=0; c<3; ++c) out.glow += where[c]*exp2(float(char4(mine[c]->own).w)/32.f);
    const float raised = wear.middle[1].w, up = floor(raised+1e-3f);
    if (raised > 0.f) for (int c=0; c<3; ++c) { // skin that a raised arm pulls out of the armpit
        const int grade = (mine[c][0].seen&1)|(mine[c][1].seen&1)<<1|(mine[c][2].seen&1)<<2|(mine[c][3].seen&1)<<3;
        out.plain += where[c]*float(grade)/15.f*(ushort2(mine[c][0].at).x&1 ? (raised-up)/.99f : up/100.f);
    }
    // One coat: every spot keeps the same few pictures from wherever it is seen.
    for (int k=0; k<set.count.x; ++k) {
        if (!(mine[0][k].share|mine[1][k].share|mine[2][k].share)) continue;
        float2 spot = 0.f; float much = 0.f, seen = 0.f;
        for (int c=0; c<3; ++c) { seen += where[c]*float(mine[c][k].seen)/255.f*coreWornLit; spot += where[c]*float2(ushort2(mine[c][k].at)); much += where[c]*float(mine[c][k].share)/255.f; }
        int least = 0; for (int j=1; j<4; ++j) if (out.share[j] < out.share[least]) least = j;
        if (much > out.share[least]) { out.which[least] = k; out.share[least] = much; out.seen[least] = seen; out.at[least] = (spot/65535.f*2.f-.5f)*set.from[k].zw; }
    }
    return out;
}

// How much a corner is skin, below 0, or -3 for hair, and how light its pictures have it for the way it faces. told() in daylit.py packs them.
inline float2 coreTold(const device CoreObject &o, uint i) {
    const float both = coreFinish(o,i).y, kind = floor(both*.5f);
    return float2(kind > 31.f ? -3.f : -kind/31.f,both-2.f*kind-.5f);
}

// How much lighter a place is from the side it is seen from now than on the whole: a throat lies in the shadow of the jaw from
// the side and is lit from the front. The eye is taken along with every turn of its bones since the pictures.
WHOLE inline float3 coreSwing(bool stands, const device CoreObject &o, uint facet, float3 where, float3 eye, thread float &fold) {
    const device CoreWear &wear = *o.wear;
    float light = 0.f; if (wear.tone) for (int c=0; c<3; ++c) light += where[c]*wear.tone[o.corners[3*facet+uint(c)]].light;
    if (wear.bind) for (int c=0; c<3; ++c) { // cloth is dark down in a fold and light along its crest, wherever its folds go
        const CoreBind b = wear.bind[o.corners[3*facet+uint(c)]];
        for (int k=0; k<4; ++k) if (b.weight[k] && wear.bones[b.bone[k]].shape.x == 0.f) {
            const float change = where[c]*float(b.weight[k])/65535.f*wear.bones[b.bone[k]].shape.z;
            if (uint(b.bone[k]) >= uint(wear.kind.x)) fold += change;
            else light += change;
        }
    }
    if (stands && !wear.set->count.y) return exp(light); // in the light of a scene that of its pictures does not go round with the eye
    if (!wear.kind.w) return exp(light);
    const float3 each = float3(wear.kind.w&255,wear.kind.w>>8&255,wear.kind.w>>16&255)/64.f, acted = exp(light*each); // in blue light a shadow is a deeper blue: how far each color goes along
    float4 much = 0.f; float3 from = 0.f;
    for (int c=0; c<3; ++c) {
        const uint corner = o.corners[3*facet+uint(c)];
        much += where[c]*float4(char4(wear.seen[corner*uint(wear.kind.z)+1u].own))/127.f;
        if (!wear.bind) { from += where[c]*eye; continue; }
        const CoreBind b = wear.bind[corner];
        for (int k=0; k<4; ++k) if (b.weight[k]) { const float4 q = wear.bones[b.bone[k]].turn; from += where[c]*float(b.weight[k])/65535.f*coreTurn(float4(-q.xyz,q.w),eye); }
    }
    const float flat = length(from.xy)/max(length(from),1e-6f); if (flat < 1e-3f) return acted;
    const float2 a = from.xy/max(length(from.xy),1e-6f); // from far above no picture says anything
    return acted*exp(each*clamp(dot(much,float4(a,a.x*a.x-a.y*a.y,2.f*a.x*a.y)),-.7f,.3f)*smoothstep(.3f,.8f,flat));
}

// What a place wears as an arm goes up: the broad colour of its cloth, and before that what pictures with the arms up show.
inline float4 coreRaised(const device CoreObject &o, uint facet, float3 where, float each) {
    constexpr sampler smooth(filter::linear,mip_filter::linear,address::clamp_to_edge,max_anisotropy(4));
    const device CoreWear &wear = *o.wear; const device CoreWorn &set = *wear.set;
    if (!wear.tone) return 0.f;
    const uint3 corner = uint3(o.corners[3*facet],o.corners[3*facet+1],o.corners[3*facet+2]);
    float4 cloth = 0.f, sum = 0.f; float up = 0.f;
    for (int c=0; c<3; ++c) { const device CoreCloth &q = wear.tone[corner[c]]; cloth += where[c]*float4(q.tone); up += where[c]*q.up; }
    cloth.w = saturate(cloth.w);
    if (up > 0.f) for (int k=set.count.x; k<wear.kind.z; ++k) {
        float2 spot = 0.f; float much = 0.f;
        for (int c=0; c<3; ++c) { const device CoreSeen &q = wear.seen[corner[c]*uint(wear.kind.z)+uint(k)]; much += where[c]*float(q.share)/255.f; spot += where[c]*float2(ushort2(q.at)); }
        if (much > 0.f) sum += much*float4(set.picture[k].sample(smooth,spot/65535.f*2.f-.5f,level(log2(max(1.f,each*set.from[k].y)))).rgb,1.f);
    }
    const float w = up*saturate(sum.w), both = 1.f-(1.f-cloth.w)*(1.f-w);
    return both > 0.f ? float4((cloth.xyz*(1.f-w)+sum.xyz/max(sum.w,1e-4f)*w)/both,both) : float4(0.f);
}

// The colour of a point as its pictures show it.
WHOLE inline float3 coreWorn(bool stands, const CoreWornAt in, const device CoreWear &wear, float3 base, float4 over, float3 swing, float slant, float each, float2 deep_, thread float4 &shining) { // each: how many centimetres of it one dot of the screen covers. `shining` comes with how much it is neither skin nor hair, and leaves with its own light and how much of it that is
    constexpr sampler smooth(filter::linear,mip_filter::linear,address::clamp_to_edge,max_anisotropy(4));
    const device CoreWorn &set = *wear.set;
    // The light along the outline of a picture moves on to the outline that shows from here.
    const float round = clamp(5.f*(1.f-sqrt(max(0.f,slant*(2.f-slant))))*5.f,0.f,float(coreWornSteps-1)); const int near = min(int(round),coreWornSteps-2);
    float3 rim = 0.f; float4 sum = 0.f; float fine = 0.f, broad = 0.f, brink = 0.f;
    float4 wide = 0.f; float3 close_ = 0.f;
    for (int j=0; j<4; ++j) {
        if (in.which[j] < 0) continue;
        const int k = in.which[j]; const float4 from = set.from[k], dot_ = set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,each*from.y)))); // two facets side by side may keep different pictures, so the step between them says nothing
        float edge = dot_.a*2.f-1.f; edge = edge*abs(edge)*2.6f*from.y;
        const float deep = clamp(edge/from.y*5.f-.5f,0.f,float(coreWornSteps-1)); const int low = min(int(deep),coreWornSteps-2);
        const float3 even = mix(set.even[k*coreWornSteps+low].xyz,set.even[k*coreWornSteps+low+1].xyz,deep-float(low));
        float crisp = 1.f;
        if (set.count.w > 0) { // a fold is as dark beside the cloth round it as its picture has it
            const float3 about = set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,2.f*from.y)))).rgb;
            crisp = pow(clamp((dot(dot_.rgb,float3(1.f))+.02f)/(dot(about,float3(1.f))+.02f),.3f,3.f),float(set.count.w)*1e-3f);
        }
        sum += in.share[j]*float4(dot_.rgb*even*in.seen[j]*crisp,1.f);
        if (stands) { // what is round it, as far as a hand and as two fingers
            wide += in.share[j]*float4(set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,16.f*from.y)))).rgb,0.f)+float4(0.f,0.f,0.f,in.share[j]*dot(dot_.rgb,float3(1.f)));
            close_ += in.share[j]*set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,4.f*from.y)))).rgb;
        }
        if (set.count.y) { // whether it is a light strand or the dark between two
            brink += in.share[j]*(1.f-smoothstep(1.f,2.6f,edge/from.y)); // where its own light along the outline was taken off, a picture tells how light a spot is and no longer its color
            const float3 round_ = set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,.35f*from.y)))).rgb;
            fine += in.share[j]*dot(dot_.rgb,float3(1.f)); broad += in.share[j]*dot(round_,float3(1.f));
        }
        rim += in.share[j]/sqrt(clamp(mix(set.even[k*coreWornSteps+near].xyz,set.even[k*coreWornSteps+near+1].xyz,round-float(near)),.38f,1.f));
    }
    rim = (rim+max(0.f,1.f-sum.w))/max(1.f,sum.w); // and fades with the pictures into plain skin
    float dim = 0.f; for (int j=0; j<4; ++j) dim += in.which[j] < 0 ? 0.f : in.share[j]*in.seen[j]; // where one is shown much brighter or darker than it is, all of them tell the colour
    const float3 worn = sum.rgb/max(sum.w,1e-3f), told = base*dot(worn,float3(1.f))/max(dot(base,float3(1.f)),1e-3f);
    const float known = in.own ? 0.f : saturate(sum.w)*(1.f-smoothstep(0.f,1.f,in.plain));
    float3 own = mix(base,mix(worn,told,max(brink/max(sum.w,1e-3f),saturate(5.f*abs(log(max(dim/max(sum.w,1e-3f),1e-2f)))-.5f))),known); own *= min(1.f,.97f/max(max(own.x,max(own.y,own.z)),1e-3f)); // all of it together, or a shine turns green
    own = mix(own*swing,over.xyz,over.w);
    if (set.count.y) {
        const device float4 *dark = set.even+set.count.x*coreWornSteps, *half_ = dark+coreWornSteps, *light = half_+coreWornSteps; const float3 full = float3(dark[0].w,dark[1].w,dark[2].w); float3 best = own;
        const float how = log(max((own.x+own.y+own.z)/3.f,1e-3f)), to_half = saturate((how-log(.03f))/log(.13f/.03f)), to_light = saturate((how-log(.13f))/log(.38f/.13f));
        const float3 bare = -full*log(1.f-min(own/full,.97f)); const float strand = mix(1.f,clamp(pow((fine+.02f)/(broad+.02f),2.f),.25f,1.7f),known*(1.f-over.w));
        for (int k=0; k<2; ++k) { // the outline of all of it, and closer that of one part before another
            const float in_ = deep_[k]*(k ? 1.8f : 1.f), to = float(coreWornSteps-1)*sqrt(in_/coreGlow), on = k ? .8f : 1.f; const int low = min(int(to),coreWornSteps-2);
            const float part = to-float(low); if (in_ >= coreGlow) continue;
            const float3 lit = bare+mix(mix(mix(dark[low].xyz,dark[low+1].xyz,part),mix(half_[low].xyz,half_[low+1].xyz,part),to_half),mix(light[low].xyz,light[low+1].xyz,part),to_light)*strand*in.glow;
            best = max(best,mix(own,full*(1.f-exp(-lit/full)),on)); // it comes near how bright it can get and never passes it
        }
        best *= min(1.f,.97f/max(best.x,max(best.y,best.z)));
        if (!stands) return best;
        shining = float4(best,.75f); return own; // a body of light takes on only a little of the light it stands in
    }
    if (stands) { // a lamp is many times as light as all round it, in a colour of its own
        shining = float4(own,shining.w*known*(1.f-over.w)*smoothstep(.15f,.6f,max3(own.x,own.y,own.z))*smoothstep(2.f,5.f,wide.w/max(dot(wide.rgb,float3(1.f)),.02f))*smoothstep(.2f,.45f,1.f-min3(close_.x,close_.y,close_.z)/max(max3(close_.x,close_.y,close_.z),1e-3f)));
        return own;
    }
    const float3 lit = own*mix(rim,float3(1.f),in.hollow); // beside a nose the light runs along no outline
    const float top = max(lit.x,max(lit.y,lit.z)), full = max(.6f,max(own.x,max(own.y,own.z)));
    return top > full ? lit*min((full+.25f*(top-full))/top,.97f/top) : lit; // what is bright by itself takes less of it and keeps its color
}
#endif

// A cut carries the next projection followed by the route of its lens.
inline int route(constant CoreView &v) { return int(3*v.sky.x+2*v.sky.y+v.adaptation.x+v.nature.x); }
#if ASHEN_DAY
inline float4 motion(const device CoreObject &o, uint corner, constant CoreView &v) {
    if (v.adaptation.z==0.f) return 0;
    int i = route(v);
    const device CoreObject &end = o.later ? *o.later : o;
    float3 p = corePoint(end,corner);
#if ASHEN_GROW || ASHEN_MATTER || ASHEN_NATURE
    float t = skyRow(v,i+4).y;
#endif
#if ASHEN_GROW
    p = blown(end,corner,p,t);
#elif ASHEN_MATTER
    if (end.surface && end.surface[2*corner+1].y>=5.f)
        p.z += .084f*saturate(-33.f-end.surface[2*corner+1].z)*sin(dot(p.xy,float2(3,5))+t*5.f);
#elif ASHEN_LIFE == 3
    p = strandPoint(end,corner,v,coreNormal(end,corner));
#elif ASHEN_LIFE == 5
    if (end.surface && abs(float3(end.surface[2*corner+1]).z+19.f) < .5f) p = strandPoint(end,corner,v,coreNormal(end,corner));
#endif
#if ASHEN_NATURE
    float3 up = coreNormal(end,corner);
    p = natureVertex(end,corner,p,up,v,t);
#endif
    float4 q = float4x4(skyRow(v,i),skyRow(v,i+1),skyRow(v,i+2),skyRow(v,i+3))*float4(p,1);
    return float4(q.xy,q.w,float(as_type<half>(ushort(1024+o.name))));
}
#endif

#if ASHEN_LIFE == 2
// The pole normal and a chord across the iris follow both the glance and the turn of the head.
inline float3 eyeChord(const device CoreObject &o, uint3 k) {
    float3 d = float3(o.points[k.z])-float3(o.points[k.y]);
    return float3(dot(o.place[0].xyz,d),dot(o.place[1].xyz,d),dot(o.place[2].xyz,d));
}
#endif

// The iris plane lies half an iris radius behind the pole of a spherical cap.
// Both directions are in the moving frame of the eye, with +Z looking out.
inline float3 cornea(float2 uv) {
    float2 xy = uv/1.31f;
    return float3(xy,sqrt(max(.01f,1.f-dot(xy,xy))));
}

inline float2 irisPoint(float2 uv, float3 view) {
    float3 dome = cornea(uv);
    float3 ray = refract(-view,dome,1.f/1.376f);
    float depth = max(0.f,.50f-1.31f*(1.f-dome.z));
    return uv+ray.xy*(depth/max(.08f,-ray.z));
}

// Oblique light gathers in an arc opposite the catchlight. Project the bundle
// through the pole and broaden its footprint as the source gets wider.
inline float irisLight(float2 at, float3 source, float blur) {
    float3 ray = refract(-source,float3(0,0,1),1.f/1.376f);
    float2 centre = -.50f*ray.xy/ray.z;
    float2 far = centre*rsqrt(max(.0001f,dot(centre,centre)));
    float2 edge = irisPoint(.62f*far,source);
    float d = length(at-centre)-length(edge-centre);
    float width = .018f+blur*blur;
    return saturate(dot(at,centre)*6.f)*exp(-d*d/width)*(.018f/width);
}

// The projected solid angle of a long slit, seen from inside. Distances share
// the same scale, so a turned or resized head needs no separate dimensions.
inline float opening(float3 p, float3 top, float3 bottom) {
    float3 gap = top-bottom, depth = 2.f*p-top-bottom;
    float a = dot(gap,gap);
    return sqrt(a/max(1e-16f,a+dot(depth,depth)));
}

inline float3 mouthFinish(const device CoreObject &o, float3 finish, float3 p, float s) {
    if (finish.y>=0.f) return finish; // measured on a fixed sculpture
    uint2 lips = uint2(-finish.xy-1.f);
    float3 a = corePoint(o,lips.x), b = corePoint(o,lips.y);
    if (s>0.f) {
        a = mix(a,corePoint(*o.later,lips.x),s);
        b = mix(b,corePoint(*o.later,lips.y),s);
    }
    return float3(-1.f,opening(p,a,b),finish.z);
}

vertex CoreVaryings coreGeometry(uint i [[vertex_id]], uint id [[instance_id]],
                                const device CoreObject *objects [[buffer(0)]],
                                constant CoreView &view [[buffer(1)]]) {
    const device CoreObject &o = objects[id];
    float s = coreMoment(o,view);
    float3 at = corePoint(o,i), normal = coreNormal(o,i), albedo = coreAlbedo(o,i);
#if ASHEN_LIFE == 2
    float3 forward = -normalize(float3(o.turn[0].y,o.turn[1].y,o.turn[2].y));
    float3 across = float3(o.place[0].x,o.place[1].x,o.place[2].x);
    float handed = dot(cross(o.place[0].xyz,o.place[1].xyz),o.place[2].xyz)<0.f ? -1.f : 1.f;
    if (o.wrapped) {
        uint3 k = min(uint3(o.wrap[i]),uint3(o.wrapped-1));
        float3 f = coreNormal(o,k.x), chord = eyeChord(o,k);
        if (s > 0.f) {
            f = normalize(mix(f,coreNormal(*o.later,k.x),s));
            chord = mix(chord,eyeChord(*o.later,k),s);
        }
        float2 uv = coreFinish(o,k.z).xy-coreFinish(o,k.y).xy;
        float3 up = cross(f,chord);
        if (dot(up,up)>1e-20f && dot(uv,uv)>1e-12f) {
            forward = f;
            across = uv.x*cross(up,f)-handed*uv.y*up;
        }
    }
#endif
    float emission = o.turn[1].w;
#if ASHEN_MATTER
    float3 soil = o.surface ? float3(o.surface[2*i+1]) : float3(0);
    float damp = soil.z <= -32.f && soil.y<5.f ? soil.x : 0.f;
    float4 deposit = soil.z <= -32.f ? float4(albedo,soil.y) : float4(0);
    // 32 says that each place of a sculpture brings its own recipe, or none.
    const bool mixed = o.finish.z < 32.5f;
    const int recipe = mixed ? int(max(0.f,soil.z)) : int(o.finish.z);
    if (!mixed) albedo = o.albedo.xyz*(1.f-.59f*damp);
    if (deposit.w>=5.f) {
        albedo.x = soil.x;
        float surge = saturate(-33.f-soil.z);
        at.z += .084f*surge*sin(dot(at.xy,float2(3,5))+view.zenithAndTime.w*5.f);
    }
    float3 scale = sqrt(o.place[0].xyz*o.place[0].xyz+o.place[1].xyz*o.place[1].xyz+o.place[2].xyz*o.place[2].xyz);
    float3 metres = scale*(o.surface ? float3(o.wrap[i]) : float3(o.points[i]));
#endif
#if ASHEN_LIFE == 3
    at = strandPoint(o,i,view,normal);
#elif ASHEN_LIFE == 5
    // A coat is skin and strands in one mesh: finish.z -19 marks a strand, and its finish.x the skin it grows from.
    const bool strand = o.surface && abs(float3(o.surface[2*i+1]).z+19.f) < .5f;
    if (strand) at = strandPoint(o,i,view,normal);
#endif
#if (ASHEN_RT || ASHEN_DAY) && !ASHEN_PATHS
    const float3 still = at;
#endif
    if (s > 0.f) {
        const device CoreObject &end = *o.later;
#if ASHEN_LIFE == 3
        at = mix(at,strandPoint(end,i,view,coreNormal(end,i)),s);
#elif ASHEN_LIFE == 5
        at = mix(at,strand ? strandPoint(end,i,view,coreNormal(end,i)) : corePoint(end,i),s);
#else
        at = mix(at,corePoint(end,i),s);
#endif
        normal = normalize(mix(normal,coreNormal(end,i),s));
#if ASHEN_MATTER
        if (!mixed) albedo = mix(albedo,end.albedo.xyz,s);
#else
        albedo = mix(albedo,coreAlbedo(end,i),s);
#endif
        emission = mix(emission,end.turn[1].w,s);
    }
    const float lies = normal.z > .9f && coreStill(at.z,view) ? 1.f : 0.f;
    // What rain finds, as holds of studio.flatten says it. A glowing thing has another number in that slot, and the
    // earth that lies on land drinks.
    float holds = o.turn[1].w > 0.f ? 0.f : o.finish.w;
#if ASHEN_NATURE && ASHEN_MATTER
    if (soil.z <= -32.f && holds > 1.f && holds<=2.f) holds = 1.f+(holds-1.f)*(1.f-saturate(-33.f-soil.z));
#endif
#if ASHEN_GROW
    at = blown(o,i,at,view.zenithAndTime.w);
    if (coreFinish(o,i).z != .5f) albedo *= o.albedo.xyz;
#endif
    float4 data = s > 0.f ? mix(o.data,o.later->data,s) : o.data;
    const float3 stood = at;
#if ASHEN_NATURE
    at = natureVertex(o, i, at, normal, view, view.zenithAndTime.w);
#endif
#if ASHEN_GROW
    data.w = o.finish.x;
#endif
#if ASHEN_CITY
    int masonry = o.surface ? int(round(abs(o.surface[2*i+1].z)*128.f)) : 13;
    float3 facade = o.surface ? coreFinish(o,i) : float3(.27f,0,0);
    bool kept = facade.z<0.f;
    facade.z = float(masonry&127)/128.f;
    float4 recipeData = data;
    if ((masonry&15)==3) {
        recipeData = float4(float2((masonry>>7)&127,(masonry>>14)&127)/254.f,0.f,float(masonry>>21));
        masonry &= 127;
        // A wall whose windows are painted: storeys and bays from corner to corner, and above them whose wall it is and its light.
        recipeData.z = floor(facade.x/1024.f);
        facade.x -= 1024.f*recipeData.z;
        float light = floor(facade.y);
        facade.y -= light;
        recipeData.w += 8.f*light;
    } else if (((masonry>>7)&31)==29) {
        recipeData.x = floor(facade.x);
        facade.x = facade.x>recipeData.x ? 2.f+max(0.f,facade.x-recipeData.x-.02f)/.9f : .5f;
    }
#endif
#define worldPoint(p) coreWorld(o,s,float4((p),1.f))
#define worldDirection(d) coreWorld(o,s,float4((d),0.f))
#define worldNormal(n) coreWorldNormal(o,s,(n))
    // ASHEN_MOVE
#undef worldNormal
#undef worldDirection
#undef worldPoint
    float3 finish = coreFinish(o,i);
#if ASHEN_LIFE == 1 || ASHEN_FOLK
    if (finish.x<0.f && abs(finish.z+(ASHEN_FOLK ? 2.43f : 9.43f))<.065f)
        finish = mouthFinish(o,finish,at,s);
#endif
    float4 p = float4(at, 1);
    // Shadow maps and rays know a mesh without the hook. What throws a shadow gets its light there too,
    // or a dent would lie inside of it and be black.
    const bool casts = o.albedo.w >= 0.f;
    float4 clip = view.camera*p;
    return {view.room.w>0 ? clip : coreProject(clip), p.xyz,
#if ASHEN_DAY
            motion(o,i,view),
#endif
#if ASHEN_RT || ASHEN_DAY
#if ASHEN_PATHS
            casts ? stood : p.xyz,
#else
            s > 0.f || casts ? still : p.xyz,
#endif
#endif
            normal, albedo,
#if ASHEN_CITY
            facade,
            (masonry&31)==16 || ((masonry>>7)&31)==31 ? .77f : 0.f,
#elif ASHEN_MATTER
            mixed ? (recipe < 32 ? coreFinish(o,i) : float3(soil.xy,0.f)) : float3(o.finish.x-.34f*damp,o.finish.y,0.f), o.turn[0].w,
#else
#if ASHEN_GROW
            // A stem carries its bark's address here. Rays read the short form: with both, Apple's compiler gives up.
            float3(o.surface[2*i+1]),
#else
            finish,
#endif
            o.turn[0].w,
#endif
            emission, o.turn[2].w, o.albedo.w,
#if ASHEN_PATHS
            -o.finish.w,
#endif
            view.sunMatrix * float4(casts ? stood : at, 1), float3(o.points[i]), lies,
            holds,
#if ASHEN_CITY
            recipeData, masonry | (kept ? 1<<24 : 0),
            coreWorldNormal(o,s,float3(1,0,0)), coreWorldNormal(o,s,float3(0,1,0))
#else
            data
#endif
#if ASHEN_MATTER
            , metres, length(cross(float3(o.points[i]),float3(o.normals[i]))), deposit, max(0.f,-32.f-soil.z), recipe
#endif
#if ASHEN_PAINT
            , float3(o.wrap[i]).xy, coreInk(o,i), id
#endif
#if ASHEN_LIFE == 1
            , float3(o.wrap[i])
#elif ASHEN_LIFE == 2
            , forward, normalize(across), handed
#elif ASHEN_LIFE == 5
            , strand ? coreNormal(o,uint(float3(o.surface[2*i+1]).x)) : float3(o.wrap[i])
#endif
#if ASHEN_WORN
            , id
#endif
#if ASHEN_MARKS
            , id
#endif
            };
}

inline float coreGrain(float3 p) {
    float3 cell = floor(p);
    float3 f = fract(p);
    f = f*f*(3.f - 2.f*f);
    float result = 0;
    for (int i = 0; i < 8; ++i) {
        float3 offset = float3(int3(i & 1, (i >> 1) & 1, (i >> 2) & 1));
        float3 k = mix(1.f - f, f, offset);
        float3 h = fract((cell + offset) * float3(.1031, .11369, .13787));
        h += dot(h, h.yzx + 19.19f);
        result += k.x*k.y*k.z*fract((h.x+h.y)*h.z);
    }
    return result;
}

// The sharpest sun map that reaches a place in the light. `coarse` is a dot size in metres to stop at.
inline uint coreLevel(float2 clip, constant CoreView &view, float side, float border, float coarse) {
    const float whole = 2.f/length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x)); // metres across
    for (uint k=5u; k>0u; --k)
        if (view.level[k].x*coarse*side <= whole && all(abs(clip*view.level[k].xy+view.level[k].zw) < 1.f-border)) return k;
    return 0u;
}

inline float coreVisibility(float4 lightClip, float dice, constant CoreView &view, CoreShadow shadow, CoreSlopes slopes) {
    float3 uv = lightClip.xyz / lightClip.w * .5f + .5f;
    float3 plane = cross(dfdx(uv), dfdy(uv));
    const float side = float(shadow.get_width());
    // One map hands over to the next across a band, a different share of it in every sample.
    const uint level = coreLevel(uv.xy*2.f-1.f,view,side,8.f/side+.10f*dice,0.f);
    const float4 fit = view.level[level];
    const float2 at = (uv.xy*2.f-1.f)*fit.xy+fit.zw;
    // The light frustum encloses casters. A receiving floor or lake can
    // lie beyond the far plane and still be in shadow along the same ray.
    if (view.viewportAndFlags.z <= 0.f || uv.z < 0.f || any(abs(at) > 1.f)) return 1.f;
    int2 dimensions = int2(int(side));
    float2 xy = (at*.5f+.5f) * side;
    int2 center = int2(floor(xy));
    float2 dz = float2(0);
    if (abs(plane.z) > (ASHEN_SOLAR ? .025f : 1e-6f) * length(plane))
        dz = -plane.xy / plane.z / (side*fit.xy);
    float tolerance = .000002f + min(dot(abs(dz), float2(1.f / 128.f)), .00008f);
    // A separable quadratic B-spline has three nonzero taps per axis.
    // Weights fade to zero at texel boundaries as the receiver moves.
    float2 f = fract(xy);
    float2 left = .5f*(1.f-f)*(1.f-f);
    float2 right = .5f*f*f;
    float sum = 0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float weight = (i < 0 ? left.x : i > 0 ? right.x : 1.f-left.x-right.x) * (j < 0 ? left.y : j > 0 ? right.y : 1.f-left.y-right.y);
            int2 pixel = center + int2(i, j);
            if (any(pixel < 0) || any(pixel >= dimensions)) {
                sum += weight;
                continue;
            }
            float2 delta = float2(pixel) + .5f - xy;
            float2 caster = slopes.read(uint2(pixel),level).rg;
            // A facet must occlude the receiver at both ends of this tap.
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += weight * step(depth - tolerance, shadow.read(uint2(pixel),level));
        }
    }
    return saturate(sum);
}

// Inside the old near plane, keep ray offsets in proportion to the distance from the eye.
inline float coreScale(float3 p, constant CoreView &view) {
    return clamp(distance(p,view.eyeAndPlane.xyz)/.08f,.01f,1.f);
}

// The same for a place that a ray found, where there are no neighbours to lean on.
inline float corePlainSun(float3 p, constant CoreView &view, CoreShadow shadow) {
    if (view.viewportAndFlags.z <= 0.f) return 1.f;
    const float4 clip = view.sunMatrix*float4(p,1.f);
    const float side = float(shadow.get_width());
    const float scale = coreScale(p,view);
    const uint level = coreLevel(clip.xy,view,side,2.f/side,.004f*scale);
    const float2 at = clip.xy*view.level[level].xy+view.level[level].zw;
    const float z = clip.z*.5f+.5f;
    if (z < 0.f || any(abs(at) >= 1.f)) return 1.f;
    const float3 x = float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x), y = float3(view.sunMatrix[0].z,view.sunMatrix[1].z,view.sunMatrix[2].z);
    const float slack = (.0015f*scale+3.f/(length(x)*side*view.level[level].x))*.5f*length(y);
    return step(min(z,1.f)-slack,shadow.read(uint2((at*.5f+.5f)*side),level));
}

// Gaussian approximation to the pixel integral of sin(phase). Fade out
// waves above the sampling limit at the horizon and at grazing angles.
inline float filteredWave(float phase, float2 gradient, float samples) {
    return sin(phase)*exp(-dot(gradient,gradient)/(24.f*max(1.f,samples)));
}

// Three bytes and, for walls under a millimetre, a fraction. The
// negative encoding lets area shadow rays skip non-casting instances.
inline float3 coreOptics(float encoded) {
    float packed = encoded < 0.f ? -1.f-encoded : encoded;
    uint bits = uint(packed);
    return float3(float(bits & 255u)/255.f, float((bits>>8)&255u)/255.f, (float(bits>>16)+fract(packed))*.001f);
}

struct CoreEmitter {
    float3 direction;
    float3 energy;
    float spread;
};

inline CoreEmitter coreEmitter(float3 point, constant CoreView &view) {
    float3 energy = view.directionAndPower.w*view.sunlightAndAmbient.xyz;
    if (view.lamp.w <= 0.f) return {view.directionAndPower.xyz,ASHEN_SOLAR ? coreBeam(point,view) : energy,0.f};
    float3 d = view.lamp.xyz-point;
    float d2 = dot(d,d);
    float radius = view.lamp.w;
    float3 axis = d2 > 1e-10f ? d*rsqrt(d2) : view.directionAndPower.xyz;
    return {axis,energy/max(.01f,d2+radius*radius),radius*rsqrt(d2+radius*radius)};
}

// A fixed pattern per pixel, moved on by each sample of the exposure.
inline float coreShuffle(float2 pixel, float index) {
    return fract(52.982f*fract(dot(floor(pixel),float2(.06711056f,.00583715f)))+index*.61803399f);
}

// The rays a rough mirror sends in each sample, so that more samples never add up to fewer rays.
inline int mirrorRays(constant CoreView &view) {
    return view.shutter.w <= 1.f ? 16 : view.shutter.w <= 6.f ? 6 : int(ceil(36.f/view.shutter.w));
}

// Which lamp a mirrored ray asks for light. The pattern stays with the pixel, as one that
// follows the ray would flicker whenever the camera moves.
inline float mirrorDice(float2 pixel, float index) {
    return fract(studioHash(float3(floor(pixel),7.31f))+index*.41421356f);
}

// How many lamps a single sharp ray asks where it lands.
inline int lampLooks(constant CoreView &view) { return max(1,int(ceil(16.f/view.shutter.w))); }

// Two numbers that fill a square evenly as the index counts up.
inline float2 coreScatter(float2 pixel, float index) {
    return fract(float2(coreShuffle(pixel,0.f),coreShuffle(pixel.yx+19.f,0.f))+index*float2(.7548777f,.5698403f));
}

inline float3 brushAxis(float3 n) {
    return normalize(cross(abs(n.z)<.98f ? float3(0,0,1) : float3(0,1,0),n));
}

// Air to water, n = 1.333. Coverage and foam change the area, never the index.
constant float waterF0 = .0204f;
inline float waterReturn(float nv) {
    float a = 1.f-saturate(nv);
    return waterF0+(1.f-waterF0)*a*a*a*a*a;
}

// Light laid over light as display colours.
inline float3 coreLaid(float3 under, float3 over, float much) {
    return pow(mix(pow(max(under,float3(0)),float3(1.f/2.2f)),pow(max(over,float3(0)),float3(1.f/2.2f)),much),float3(2.2f));
}

// A mirror that nobody called rough or smooth is as smooth as still water.
inline bool coreStillMirror(float much, float rough) { return much > 0.f && (abs(rough-.55f) < 1e-4f || abs(rough-.7f) < 1e-4f); }

// How much a coat that mirrors hides of what it lies on, more at a slant.
inline float coreCoat(float much, float nv, bool wet) {
    if (wet) return much*waterReturn(nv);
#if ASHEN_TRACE
    return much*(.46f+.54f*pow(1.f-nv,3.f));
#else
    return much*(.20f+.79f*pow(1.f-nv,2.f));
#endif
}

// One point on a lamp, facing the receiver. U runs along it and V around it. A tube
// is tried most where it is nearest, and `far2` is the squared distance to count with.
WHOLE inline float3 lampPoint(CoreLamp lamp, float3 p, float u, float v, thread float &far2) {
    float3 along = lamp.to.xyz-lamp.from.xyz;
    const float size = length(along);
    float3 at = lamp.from.xyz;
    far2 = 0.f;
    if (size > 1e-5f) {
        along /= size;
        const float foot = dot(p-at,along), off = max(length(p-at-along*foot),max(1e-3f,lamp.from.w));
        const float a = atan(-foot/off), b = atan((size-foot)/off);
        at += along*clamp(foot+off*tan(mix(a,b,u)),0.f,size);
        far2 = size*off/max(1e-6f,b-a);
    }
    float3 axis = distance(p,at)>1.e-6f ? normalize(p-at) : float3(0,0,1), side = brushAxis(axis);
    float angle = 6.2831853f*v, radius = lamp.from.w*sqrt(fract(v*7.f+u));
    at += radius*(cos(angle)*side+sin(angle)*cross(axis,side));
    if (far2 == 0.f) far2 = dot(at-p,at-p);
    return at;
}

// What a lamp gives a place from one of its points. A lamp with an aim fades out at the edge of its cone.
inline float3 lampLight(CoreLamp lamp, float3 way, float far2) {
    float in = 1.f;
    if (lamp.aim.w > -1.f) {
        float c = -dot(way,lamp.aim.xyz), e = 1.f-lamp.aim.w;
        in = smoothstep(lamp.aim.w,lamp.aim.w+.45f*e,c)*(.55f+.45f*smoothstep(lamp.aim.w,1.f,c));
    }
    return lamp.energy.rgb*(in/max(.01f,far2));
}

// The place on a lamp that a shiny surface shows best, from `p` along the mirrored
// ray. `gain` keeps a wide lamp from shining brighter than it is.
WHOLE inline float3 lampGlint(CoreLamp lamp, float3 p, float3 r, float wide, thread float &gain) {
    float3 a = lamp.from.xyz-p, u = lamp.to.xyz-lamp.from.xyz;
    float uu = dot(u,u), ur = dot(u,r), k = 0.f;
    if (uu > 1e-6f) k = saturate((dot(a,r)*ur-dot(a,u))/max(1e-6f*uu,uu-ur*ur));
    float3 at = a+u*k, off = r*max(0.f,dot(at,r))-at;
    const float far = max(1e-3f,length(at)), soft = sqrt(wide), s = soft/(soft+.5f*lamp.from.w/far);
    gain = s*s*soft/(soft+.25f*sqrt(uu)/far);
    return at+off*saturate(lamp.from.w/max(1e-6f,length(off)));
}

// Nominal RGB is the transmission after travelling 10 cm in the medium.
inline float3 glassFilter(float3 tint, float metres) {
    return pow(clamp(tint,.001f,1.f),float3(10.f*metres));
}

#if ASHEN_RT
using namespace metal::raytracing;

// One structure holds every placed object, so a query never changes space.
// The geometry index of a hit is the object's place in the draw order. With many copies
// of a mesh the structure lists objects instead, and that place is the instance index.
#if ASHEN_COPIES
typedef instance_acceleration_structure CoreTree;
typedef intersection_query<triangle_data,instancing> CoreQuery;
#else
typedef primitive_acceleration_structure CoreTree;
typedef intersection_query<triangle_data> CoreQuery;
#endif
// A kernel has one search for all its rays. With one for every place that sends some, a kernel with several of them
// lost a few rays now and then, other ones in every run.
#if ASHEN_KERNEL
struct CoreWorld { CoreTree tree; thread CoreQuery *search; };
#else
typedef CoreTree CoreWorld;
#endif
struct CoreMet { intersection_type type; uint geometry_id, primitive_id; float distance; float2 triangle_barycentric_coord; };

// What a ray meets first. It goes through a query: an intersector inside the loops
// below left small blocks of wrong pixels on the GPU, other ones in every run.
// Every place that sends a ray has a search of its own, which is quick and takes room. In the largest shaders they share this one.
#if ASHEN_WAY & 8
__attribute__((noinline)) static CoreMet coreSeek(float3 from, float3 dir, float2 reach, CoreWorld world) {
    ray r; r.origin = from; r.direction = dir; r.min_distance = reach.x; r.max_distance = reach.y;
    intersection_params how;
    how.assume_geometry_type(geometry_type::triangle);
    how.force_opacity(forced_opacity::opaque);
#if ASHEN_KERNEL
    thread CoreQuery &q = *world.search;
    q.reset(r,world.tree,how);
#else
    CoreQuery q;
    q.reset(r,world,how);
#endif
    q.next();
#if ASHEN_COPIES
    const uint object = q.get_committed_instance_id();
#else
    const uint object = q.get_committed_geometry_id();
#endif
    return {q.get_committed_intersection_type(),object,q.get_committed_primitive_id(),
            q.get_committed_distance(),q.get_committed_triangle_barycentric_coord()};
}
inline CoreMet coreMeet(ray r, CoreWorld world) { return coreSeek(r.origin,r.direction,float2(r.min_distance,r.max_distance),world); }
#else
inline CoreMet coreMeet(ray r, CoreWorld world) {
    intersection_params how;
    how.assume_geometry_type(geometry_type::triangle);
    how.force_opacity(forced_opacity::opaque);
#if ASHEN_KERNEL
    thread CoreQuery &q = *world.search;
    q.reset(r,world.tree,how);
#else
    CoreQuery q;
    q.reset(r,world,how);
#endif
    q.next();
#if ASHEN_COPIES
    const uint object = q.get_committed_instance_id();
#else
    const uint object = q.get_committed_geometry_id();
#endif
    return {q.get_committed_intersection_type(),object,q.get_committed_primitive_id(),
            q.get_committed_distance(),q.get_committed_triangle_barycentric_coord()};
}
#endif

struct CoreHit {
    uint3 corner;
    float3 normal, albedo, finish;
};

#if ASHEN_SHEER
inline float coreClothOpen(const device CoreObject &o, CoreMet hit, float3 dir) {
    const device uint *i = o.corners+3*hit.primitive_id;
    const float2 uv = hit.triangle_barycentric_coord;
    const float2 cloth = (1.f-uv.x-uv.y)*coreSheer(*o.wear,i[0])+uv.x*coreSheer(*o.wear,i[1])+uv.y*coreSheer(*o.wear,i[2]);
    if (cloth.x <= 0.f) return 0.f;
    // Only the way in counts. Use the winding after placement, as the camera does.
    const float3 a = corePoint(o,i[0]);
    if (dot(cross(corePoint(o,i[1])-a,corePoint(o,i[2])-a),dir) > 0.f) return 1.f;
    return saturate(1.f-cloth.x*cloth.y);
}
#endif

#if ASHEN_RELIGHT
inline float3 coreRelit(const device CoreObject &o, CoreMet hit, float3 dir, float cone, thread CoreHit &surface, constant CoreView &view);
#endif

inline CoreHit coreHit(const device CoreObject &o, uint triangle, float2 uv) {
    uint3 i = triangle*3u+uint3(0u,1u,2u);
    if (o.corners) i = uint3(o.corners[i.x],o.corners[i.y],o.corners[i.z]);
    float a = 1.f-uv.x-uv.y;
    CoreHit hit = {i,normalize(coreNormal(o,i.x)*a+coreNormal(o,i.y)*uv.x+coreNormal(o,i.z)*uv.y),
            o.surface ? coreAlbedo(o,i.x)*a+coreAlbedo(o,i.y)*uv.x+coreAlbedo(o,i.z)*uv.y :
#if ASHEN_PATHS && ASHEN_KERNEL
            o.later ? mix(o.albedo.xyz,o.later->albedo.xyz,o.moment) :
#endif
            o.albedo.xyz,coreFinish(o,i.x)};
    // Every corner on this side of a cut has the same recipe.
    if (o.finish.z == 32.f && o.surface) {
        const float3 own = o.surface[2*i.x+1];
        if (own.z >= 32.f) {
            const uint row = uint(own.z)-32u;
            hit.albedo *= o.palette.read(uint2(1,row)).xyz;
            hit.finish = float3(clamp(own.x+o.palette.read(uint2(4,row)).w-.55f,.05f,1.f),
                                max(own.y,o.palette.read(uint2(5,row)).x),0.f);
        }
    }
    return hit;
}

#if ASHEN_FOLIAGE
// The acceleration structure holds every detail level. Only the drawn slice can stop light.
inline float3 leafPass(const device CoreObject &o, CoreMet hit, bool glossy) {
    uint face = hit.primitive_id;
    if (face < uint(o.finish.y) || face >= uint(o.data.w)) return float3(1.f);
    uint3 i = uint3(o.corners[3*face],o.corners[3*face+1],o.corners[3*face+2]);
    float3 f = coreFinish(o,i.x);
    if (f.z >= .25f) return float3(0.f);
    float2 uv = hit.triangle_barycentric_coord;
    f += uv.x*(coreFinish(o,i.y)-f)+uv.y*(coreFinish(o,i.z)-f);
    if (f.z < .19f && blade(f).z <= 0.f) return float3(1.f);
    return glossy ? float3(0.f) : leafLight(f.z)*mix(float3(.46f),sqrt(saturate(coreAlbedo(o,i.x))),.65f)*1.55f;
}
#endif

// What light keeps as it goes straight through one wall of glass. `into` is where the ray went into the solid, or -1.
WHOLE inline float3 glassPast(const device CoreObject &o, CoreMet hit, float3 dir, thread float &into) {
    const float wall = coreOptics(o.albedo.w).z;
    const CoreHit s = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord);
    const float slant = dot(s.normal,dir), from = into;
    into = slant < 0.f ? hit.distance : -1.f;
    if (wall > 0.f) return glassFilter(s.albedo,.5f*wall/max(.12f,abs(slant))); // half of it at each of its two faces
    return slant < 0.f ? float3(1.f) : glassFilter(s.albedo,from < 0.f ? .006f : hit.distance-from);
}

// The next representable distance beyond a positive hit. Metal 3.0 has no nextafter.
inline float pastHit(float d) { return as_type<float>(as_type<uint>(d)+1u); }

// The share of light that gets from one point to another. Without `solid` only glass counts, for light that
// has a shadow map for all the rest.
SHARED_RAY float3 emitterRay(float3 origin, float3 point, CoreWorld sceneAS,
                         const device CoreObject *mesh, bool solid = true, float scale = 1.f) {
    float3 delta = point-origin;
    if (dot(delta,delta) < .000004f*scale*scale) return float3(1.f);
    ray r;
    r.origin = origin;
    r.direction = normalize(delta);
    r.min_distance = .00035f*scale;
    r.max_distance = length(delta)-r.min_distance;
    float3 visibility = float3(1.f);
    float into = -1.f;
    for (int i=0; i<16; ++i) {
        auto hit = coreMeet(r,sceneAS);
        if (hit.type == intersection_type::none) return visibility;
        const device CoreObject &o = mesh[hit.geometry_id];
        const float bits = o.albedo.w, clear = coreOptics(bits).x;
        if (bits>=0.f) {
#if ASHEN_FOLIAGE
            if (o.finish.z == -22.f) visibility *= solid ? leafPass(o,hit,false) : float3(1.f);
            else
#endif
#if ASHEN_AMONG
            if (o.paint && o.paint->light.w > 0.f)
                visibility *= solid ? 1.f-coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,.004f*hit.distance).opacity : 1.f;
            else
#endif
#if ASHEN_SHEER
            if (o.wear && o.wear->sheer) visibility *= solid ? coreClothOpen(o,hit,r.direction) : 1.f;
            else
#endif
#if ASHEN_GLASS
            if (clear > 0.f) visibility *= clear*glassPast(o,hit,r.direction,into);
            else
#endif
            return solid ? float3(0.f) : visibility;
            if (max(visibility.r,max(visibility.g,visibility.b)) < .001f) return float3(0.f);
        }
        // The back of a thin pane can be the very next representable hit.
        r.min_distance = clear > 0.f ? pastHit(hit.distance) : hit.distance+.00035f*scale;
        if (r.min_distance>=r.max_distance) return visibility;
    }
    return float3(0.f);
}

// Glass is left out of the sun's shadow maps. This is what it lets through, in its own colour.
inline float3 sunThrough(float3 p, constant CoreView &view, CoreWorld sceneAS, const device CoreObject *mesh) {
#if ASHEN_GLASS
    return emitterRay(p,p+view.directionAndPower.xyz*3000.f,sceneAS,mesh,false,coreScale(p,view));
#else
    return float3(1.f);
#endif
}
#endif
// An empty view has air, but no tree for it to query.
#if ASHEN_EMPTY_AIR
#undef ASHEN_RT
#define ASHEN_RT 0
#endif
// CORE_NATURE
#if ASHEN_EMPTY_AIR
#undef ASHEN_RT
#define ASHEN_RT 1
#endif
#if ASHEN_RT

inline float3 emitterVisibility(float3 p, float3 n, float3 axis, float2 pixel, constant CoreView &view,
                                CoreWorld sceneAS,
                                const device CoreObject *mesh) {
    // Use a stable disk across neighbouring surfaces and a different
    // rotation for each exposure sample. Blocker distance sets penumbra.
    float3 u = brushAxis(axis), v = cross(axis,u);
    const float scale = coreScale(p,view);
    float3 origin = p+n*(.00065f*scale);
    float3 result = float3(0.f);
    // A long exposure spreads its points over all the samples of the frame.
    // Each pixel turns the pattern, or blinds and leaves would leave stripes.
    const bool film = view.shutter.w > 8.f;
    const int looks = film ? 2 : 12;
    const float turn = film ? coreShuffle(pixel,0.f) : 0.f;
    for (int i=0; i<looks; ++i) {
        float at = film ? view.shutter.z*2.f+float(i) : float(i);
        float angle = 2.39996323f*(film ? at : at+view.shutter.z*.5f)+6.2831853f*turn;
        float radius = view.lamp.w*sqrt((at+(film ? turn : .5f))/(film ? view.shutter.w*2.f : 12.f));
        float3 point = view.lamp.xyz+radius*(cos(angle)*u+sin(angle)*v);
        result += emitterRay(origin,point,sceneAS,mesh,true,scale);
    }
    return result/float(looks);
}

// Light that a bounced ray finds where it lands. One lamp is drawn in
// proportion to what each would give, so many lamps still cost one ray.
inline float3 lampBounce(float3 p, float3 n, CoreWorld sceneAS, const device CoreObject *mesh,
                         constant CoreView &view, float dice) {
    float total = 0.f, chance = 0.f;
    float3 light = float3(0), target = p;
    for (int i=0; i<int(view.room.x); ++i) {
        float far2; float3 q = lampPoint(view.lamps[i],p,fract(dice*17.f+float(i)*.37f),fract(dice*5.f),far2), d = q-p;
        float d2 = dot(d,d);
        d *= rsqrt(d2);
        float3 e = lampLight(view.lamps[i],d,far2)*saturate(dot(n,d));
        float w = dot(e,float3(.3f,.5f,.2f));
        total += w;
        if (w > 0.f && dice*total <= w) {
            dice = saturate(dice*total/w);
            light = e; chance = w; target = q;
        } else if (w > 0.f) dice = saturate((dice*total-w)/max(1e-9f,total-w));
    }
    if (chance <= 0.f) return float3(0);
    const float scale = coreScale(p,view);
    return light*(total/chance)*emitterRay(p+n*(.00065f*scale),target,sceneAS,mesh,true,scale);
}

// The same for a ray that looks for light. `near` is where it starts to look, and `share` loses what glass on the way takes.
WHOLE inline CoreMet firstHit(float3 from, float3 dir, CoreWorld sceneAS, const device CoreObject *mesh, bool glossy,
                       float near, thread float3 &share, float most = 3000.f, float scale = 1.f) {
    ray r;
    r.origin = from;
    r.direction = dir;
    r.min_distance = near*scale;
    r.max_distance = most;
    if (most <= r.min_distance) return {intersection_type::none,0,0,0.f,float2(0)};
    auto hit = coreMeet(r,sceneAS);
#if ASHEN_AMONG || ASHEN_GLASS || ASHEN_FOLIAGE || ASHEN_SHEER
    // A ray goes on through a hole in a leaf, and now and then through gauze. One that
    // gathers light from all around goes straight on through glass as well.
    float into = -1.f;
    for (int k=0; k<8 && hit.type != intersection_type::none; ++k) {
        const device CoreObject &o = mesh[hit.geometry_id];
#if ASHEN_FOLIAGE
        if (o.finish.z == -22.f) {
            float3 through = leafPass(o,hit,glossy);
            if (through.g == 0.f) break;
            share *= through;
        } else
#endif
#if ASHEN_AMONG
        if (o.paint && o.paint->light.w > 0.f) {
            float solid = coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,(glossy ? .002f : .05f)*hit.distance).opacity;
            if (solid > (o.paint->light.w > 1.5f ? studioHash(dir*611.f+from*97.f+float(k)) : .5f)) break;
        } else
#endif
#if ASHEN_SHEER
        if (o.wear && o.wear->sheer) {
            if (coreClothOpen(o,hit,dir) <= studioHash(dir*611.f+from*97.f+float(k))) break;
        } else
#endif
        {
            const float clear = glossy ? 0.f : coreOptics(o.albedo.w).x;
            if (clear <= 0.f || studioHash(dir*611.f+from*97.f+float(k)) > clear) break;
            share *= glassPast(o,hit,dir,into);
        }
        r.min_distance = coreOptics(o.albedo.w).x > 0.f ? pastHit(hit.distance) : hit.distance+.00035f*scale;
        if (r.min_distance >= most) { hit.type = intersection_type::none; break; }
        hit = coreMeet(r,sceneAS);
    }
#endif
    return hit;
}

#if ASHEN_DAY
// Pick lights by power softened by distance, even in a street of windows. To weigh what one would bring costs next to
// nothing and to ask whether it is in sight costs a ray, so many are weighed for each that is asked, and the ray goes to
// one of them by what it would bring here. `then` leads to where rays see this place.
inline float3 neighbourhood(float3 p, float3 then, float3 n, float2 dice, const device CoreLamp *tree,
                             CoreWorld world, const device CoreObject *mesh, int many) {
    float3 brings = 0, q = 0;
    float all = 0.f, of = 0.f;
    for (int i=0;i<many;++i) {
        float chance = 1.f, u = (float(i)+fract(dice.x*float(many)+float(i)*.7548777f))/float(many);
        CoreLamp lamp = tree[0];
        while (lamp.to.w<0.f) {
            // How near each half comes, not how far its middle is. Else what glows right here is seldom asked, and then far too bright.
            float3 a = max(abs(lamp.from.xyz-p)-lamp.to.xyz,0.f), b = max(abs(lamp.energy.xyz-p)-lamp.aim.xyz,0.f);
            float x = lamp.from.w/(.04f+dot(a,a)), y = lamp.energy.w/(.04f+dot(b,b));
            float cut = clamp(x/max(1.e-12f,x+y),.01f,.99f);
            bool right = u>=cut;
            float keep = right ? 1.f-cut : cut;
            u = (right ? u-cut : u)/keep;
            chance *= keep;
            lamp = tree[uint(-lamp.to.w)+uint(right)];
        }
        float d2;
        float3 at = lampPoint(lamp,p,u,fract(dice.y+float(i)*.5698403f),d2), d = (at-p)*rsqrt(max(1.e-10f,dot(at-p,at-p)));
        float cosine = saturate(dot(n,d));
        if (cosine<=0.f) continue;
        if (lamp.to.w>0.f) d2 += lamp.from.w*lamp.from.w;
        float3 one = lampLight(lamp,d,d2)*(cosine/chance);
        float weight = dot(one,float3(.3f,.5f,.2f));
        if (!(weight>0.f)) continue;
        all += weight;
        // Each choice needs a number that knows nothing of what is chosen from.
        if (studioHash(float3(dice*877.f,float(i)+3.f))*all<weight) { brings = one/weight; q = at; of = lamp.to.w; }
    }
    if (all<=0.f) return 0;
    float3 share = 1;
    if (of>0.f) {
        const float3 way = q-p-then;                     // the light stays where it is
        const float far = length(way);
        auto hit = firstHit(p+then,way/max(far,1.e-6f),world,mesh,false,.0006f,share,far);
        if (hit.type!=intersection_type::none && hit.distance<far && hit.geometry_id+1!=uint(of)) return 0;
    } else share = emitterRay(p+then,q,world,mesh);
    return share*brings*(all/float(many));
}

// Round the plane much more finely than its two long axes. In particular, a thin
// wall has two addresses. Only these integers choose the origin and the rays.
WHOLE inline float2 site(thread float3 &p, thread float3 &n, float step, uint level) {
    int3 cell = int3(round(p/step)), axis = int3(round(n*12.f));
    n = normalize(float3(axis));
    float3 centre = float3(cell)*step;
    int plane = int(round(dot(p-centre,n)*128.f/step));
    p = centre+n*(float(plane+1)*step/128.f+max(.0007f,length(centre)*.000003f));
    uint4 h = uint4(uint3(cell),as_type<uint>(step));
    h.w ^= uint(plane+128)+256u*(uint(axis.x+12)+25u*(uint(axis.y+12)+25u*uint(axis.z+12)))+level*0x9e3779b9u;
    h = h*1664525u+1013904223u;
    h += h.yzxy*h.wxyz; h ^= h>>16u; h += h.yzxy*h.wxyz; h ^= h>>16u;
    return float2(uint2(h.y^h.w,h.x^h.z^h.y)&4095u);
}

// Never trace from a depth halfway between the foreground and the wall.
#if ASHEN_MANY
using Layers = texture2d_ms<float,access::read>;
inline float4 layer(Layers a, uint2 p, uint k=0) { return a.read(p,k); }
#else
using Layers = texture2d<float,access::read>;
inline float4 layer(Layers a, uint2 p, uint k=0) { return a.read(p); }
#endif

#if ASHEN_KERNEL
kernel void coreIndirect(Layers surface [[texture(0)]],
                         texture2d<float,access::write> incoming [[texture(1)]], CoreShadow shadow [[texture(2)]],
                         Layers face [[texture(3)]], constant uint4 &grid [[buffer(0)]],
                         constant CoreView &view [[buffer(1)]], CoreTree placed [[buffer(2)]],
                         const device CoreObject *mesh [[buffer(3)]], const device CoreLamp *tree [[buffer(5)]],
                         Layers back [[texture(4)]],
                         uint2 cell [[thread_position_in_grid]]) {
    CoreQuery search;
    const CoreWorld world = {placed,&search};
    uint2 p = min(cell*grid.z+grid.xy,uint2(view.viewportAndFlags.xy)-1);
    float4 hit = layer(surface,p);
    float3 sum = 0;
    // A pane sees by itself, at every dot of the picture.
    if (hit.w>0.f && dot(hit.xyz,hit.xyz)>.8f) {
        float2 ndc = (float2(p)+.5f)/view.viewportAndFlags.xy*float2(2,-2)+float2(-1,1);
        float4 at = view.inverseCamera*float4(ndc,0,1);
        float3 eye = view.eyeAndPlane.xyz, n = normalize(hit.xyz);
        float3 from = eye+normalize(at.xyz-eye*at.w)*(abs(hit.w)+layer(face,p).w);
        const float4 gone = view.adaptation.z==0.f ? layer(back,p) : 0.f;
        const float3 then = gone.xyz+gone.w*n;
        float focal = length(float3(view.camera[0].y,view.camera[1].y,view.camera[2].y))*view.viewportAndFlags.y;
        float pixel = hit.w*2.f/focal;
        if (view.adaptation.z>0.f) {
            int start = route(view)+5;
            float4 a = skyRow(view,start);
            pixel = INFINITY;
            for (int j=1;j<int(view.adaptation.z)-5;++j) {
                float4 b = skyRow(view,start+j);
                float3 d = b.xyz-a.xyz;
                float u = saturate(dot(from-a.xyz,d)/max(1.e-9f,dot(d,d)));
                pixel = min(pixel,distance(from,a.xyz+u*d)*min(a.w,b.w));
                a = b;
            }
        }
        float step = exp2(floor(log2(max(max(.00025f,length(from)*1.e-7f),pixel*3.f))));
        float2 seed = site(from,n,step,0);
        float3 sky = 0, lamps = 0;
        int looks = view.weather.z>0 ? int(view.weather.z) : ASHEN_FOLIAGE || step>.03125f ? 1 : view.room.z<0.f ? 3 : max3(abs(n.x),abs(n.y),abs(n.z))>.999f ? 20 : 9;
        const float rank = view.shutter.z;
        const int bulbs = 24;
        if (view.adaptation.z>0.f) looks = min(looks,3);
        if (view.room.z<0) for (int j=0;j<bulbs;++j) {
            float2 u = coreScatter(seed+9.f,float(j)+rank*bulbs);
            lamps += neighbourhood(from,then,n,float2((j+u.x)/bulbs,u.y),tree,world,mesh,12)/bulbs;
        }
        for (int k=0;k<looks;++k) {
            float3 q = from+then, m = n, share = 1, light = 0, glow = 0;
            float2 other = seed;
            for (int j=0;j<2;++j) {
                float2 u = coreScatter(other,j ? 0.f : float(k)+rank*looks);
                if (!j) u.x = (float(k)+u.x)/float(looks);
                float phi = 6.2831853f*u.y;
                float3 x = brushAxis(m), d = m*sqrt(1.f-u.x)+sqrt(u.x)*(cos(phi)*x+sin(phi)*cross(m,x));
                CoreMet met = firstHit(q,d,world,mesh,false,.0005f,share);
                if (met.type==intersection_type::none) {
                    if (view.room.w>0) light += share*coreDaySky(d,view)*(view.sunlightAndAmbient.w/.39f)*smoothstep(-.12f,.04f,d.z);
                    break;
                }
                const device CoreObject &o = mesh[met.geometry_id];
                CoreHit s = coreHit(o,met.primitive_id,met.triangle_barycentric_coord);
                float3 finish = s.finish;
                float metal = finish.z<0.f || o.finish.z<0.f ? 0.f : finish.y;
                m = dot(s.normal,d)>0.f ? -s.normal : s.normal;
                q += d*met.distance;
#if ASHEN_AMONG
                if (o.paint) {
                    CoreLook look = coreStruck(o,met.primitive_id,met.triangle_barycentric_coord,.05f*met.distance);
                    s.albedo *= look.color;
                    metal = look.metal;
                    if (j) light += share*look.glow; else sky += share*look.glow/float(looks);
                }
#endif
#if ASHEN_RELIGHT
                if (o.wear && o.wear->stands) light += share*coreRelit(o,met,d,.05f*met.distance,s,view);
#endif
                share *= saturate(s.albedo)*((.64f+.32f*smoothstep(0.f,.38f,met.distance))*(1.f-metal));
                if (!j) other = site(q,m,step*2.f,1); else q += m*.001f;
                float3 beam = view.room.w>0 ? coreBeam(q,view) : view.directionAndPower.w*view.sunlightAndAmbient.xyz;
                float3 sun = view.directionAndPower.xyz;
                float cosine = dot(m,sun);
                if (cosine>0 && any(beam>0.f)) {
                    light += share*beam*cosine*emitterRay(q,q+sun*20000.f,world,mesh);
                }
                if (view.room.z<0) glow += share*neighbourhood(q,0.f,m,coreScatter(other,float(j)+5.f),tree,world,mesh,4);
            }
            sky += light/float(looks);
            lamps += glow/(float(looks)*(1.f+dot(glow,float3(.3f,.5f,.2f))));
        }
        sum = sky+lamps;
    }
    incoming.write(float4(min(sum,65504.f),hit.w>=0.f),cell);
}
#endif

#if ASHEN_KERNEL
// What a pane of glass shows from one place in a pixel, along the one way it sends the look on.
inline float3 mirrored(float2 p, float index, float4 hit, float4 gone, constant CoreView &view, CoreShadow shadow,
                       CoreWorld world, const device CoreObject *mesh, const device CoreLamp *tree) {
    const float2 ndc = p/view.viewportAndFlags.xy*float2(2,-2)+float2(-1,1);
    const float4 at = view.inverseCamera*float4(ndc,0,1);
    const float3 eye = view.eyeAndPlane.xyz, n = normalize(hit.xyz), seen = normalize(at.xyz-eye*at.w), dir = reflect(seen,n);
    float3 from = eye+seen*hit.w, share = 1;
    const float scale = coreScale(from,view);
    from += gone.xyz+(gone.w+max(.001f*scale,length(from)*.00001f))*n;
    CoreMet met = firstHit(from,dir,world,mesh,true,.0006f,share,3000.f,scale);
    if (met.type==intersection_type::none) return share*coreDaySky(dir,view,true);
    const device CoreObject &o = mesh[met.geometry_id];
    CoreHit wall = coreHit(o,met.primitive_id,met.triangle_barycentric_coord);
    const float3 point = from+dir*met.distance, normal = dot(wall.normal,dir)>0.f ? -wall.normal : wall.normal;
    float3 light = o.turn[1].w+coreDaylight(point,normal,corePlainSun(point+normal*(.003f*coreScale(point,view)),view,shadow),view), glow = 0;
#if ASHEN_AMONG
    if (o.paint) {
        CoreLook look = coreStruck(o,met.primitive_id,met.triangle_barycentric_coord,.002f*met.distance);
        wall.albedo *= look.color;
        if (o.paint->way.x>0.f) return share*look.color;
        glow = look.glow;
    }
#endif
#if ASHEN_RELIGHT
    if (o.wear && o.wear->stands) glow = coreRelit(o,met,dir,.002f*met.distance,wall,view);
#endif
    const int asks = view.adaptation.z>0.f ? 10 : clamp(int(ceil(20.f/view.shutter.w)),1,10);      // the looks of a still add up
    if (view.room.z<0) for (int j=0;j<asks;++j) {
        const float2 u = coreScatter(floor(p),index+float(4*j)+float(4*asks)*view.shutter.z);
        const float3 one = neighbourhood(point+normal*.001f,0.f,normal,float2((float(j)+u.x)/float(asks),u.y),tree,world,mesh,32);
        light += one/(float(asks)*(1.f+dot(one,float3(.3f,.5f,.2f))));           // as what bounces is, or a lamp seldom asked would glitter
    }
    return share*(wall.albedo*light+glow);
}
#endif
#endif

// Small glowing things are sought by drawing a point on one of them, and big ones are found by
// the rays that look all round. Both count, each by how likely it was to get there, so what a
// thing gives is the same however small it is. This is how likely a drawn point lies `dir` away.
inline float glowChance(const device CoreObject &o, uint3 corner, float3 dir, float distance) {
    const float3 a = corePoint(o,corner.x), across = cross(corePoint(o,corner.y)-a,corePoint(o,corner.z)-a);
    return 2.f*o.finish.w*distance*distance/max(1e-12f,abs(dot(across,dir)));
}

inline float3 glowLight(float3 p, float3 n, float4 dice, float seeks, float rays, CoreWorld sceneAS,
                        const device CoreObject *mesh, constant CoreView &view) {
    uint low = 0u, high = uint(view.room.z)-1u;
    while (low < high) { const uint k = (low+high)/2u; if (dice.x < mesh[k].upto) high = k; else low = k+1u; }
    const uint id = mesh[low].glows;
    const device CoreObject &o = mesh[id];
    const float before = low > 0u ? mesh[low-1u].upto : 0.f;
    const uint facet = uint(clamp((dice.x-before)/(mesh[low].upto-before),0.f,.999999f)*rint((mesh[low].upto-before)/o.finish.w));
    const float u = sqrt(dice.y);
    const float2 at = float2(u*(1.f-dice.z),u*dice.z);
    const CoreHit s = coreHit(o,facet,at);
    const float3 way = corePoint(o,s.corner.x)*(1.f-at.x-at.y)+corePoint(o,s.corner.y)*at.x+corePoint(o,s.corner.z)*at.y-p;
    const float far = length(way);
    const float3 dir = way/max(far,1e-6f);
    const float cosine = dot(n,dir)/M_PI_F;
    if (cosine <= 0.f || far < .0006f) return float3(0.f);
    float3 share = float3(1.f);
    const auto hit = firstHit(p,dir,sceneAS,mesh,false,.0006f,share);
    if (hit.type == intersection_type::none || hit.geometry_id != id || hit.primitive_id != facet) return float3(0.f);
    return share*s.albedo*(o.turn[1].w*exp(-view.horizonAndFog.w*far)*cosine/(seeks*glowChance(o,s.corner,dir,far)+rays*cosine));
}

#if ASHEN_COAT
// Which way water sends a ray on, with the same waves it has when it is looked at directly.
inline float3 waterWay(float3 p, float3 dir, float3 n, constant CoreView &view) {
    const float t = view.zenithAndTime.w*(1.f+.18f*length(view.climate.xy)), samples = max(1.f,view.shutter.w);
    const float3 way = p-view.eyeAndPlane.xyz, x = float3(view.camera[0][0],view.camera[1][0],view.camera[2][0]), y = float3(view.camera[0][1],view.camera[1][1],view.camera[2][1]);
    const float far = length(way), dot_ = 2.f*far/(length(y)*view.viewportAndFlags.y);
    // What one dot of the picture covers of it, along the look and across.
    const float2 ahead = normalize(way.xy+float2(1e-6f,0.f)), along = ahead*dot_/max(.02f,abs(way.z)/far), across = float2(-ahead.y,ahead.x)*dot_;
#if ASHEN_TRACE
    const float2 a = float2(along.y,across.y);
    n = normalize(n+float3(.005f*filteredWave(p.y*5.f+t,a*5.f,samples),.012f*filteredWave(p.y*12.f-t,a*12.f,samples),0.f));
    return reflect(dir,n);
#else
    const float2 one = float2(.69f,4.3f), two = float2(-1.4f,11.7f);
    const float w1 = filteredWave(dot(p.xy,one)+t*1.4f,float2(dot(along,one),dot(across,one)),samples);
    const float w2 = filteredWave(dot(p.xy,two)-t*1.85f,float2(dot(along,two),dot(across,two)),samples);
    const float2 ripple = float2(.0036f*(w1+w2*.44f)/length(x),-.0104f*(w1+w2*.62f)/length(y))/(1.f+.025f*far);
    dir = reflect(dir,n);
    return normalize(dir+normalize(x)*ripple.x+float3(0.f,0.f,ripple.y));
#endif
}
#endif

// Where a ray last left glass on its way from the eye: from where and which way, how far it got, what
// it had seen by then and the share of light it still brings.
struct CoreLeft { float3 from, dir; float far; float3 seen, share; };
struct CoreTrace { float3 light; CoreLeft left; };

// The sky where a ray leaves the scene.
inline float3 skyLight(float3 dir, constant CoreView &view, bool glossy) {
    float3 env = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(dir.z),.58f));
    float sun = view.lamp.w>0.f ? 0.f : pow(saturate(dot(dir,view.directionAndPower.xyz)),340.f);
    if (ASHEN_SOLAR) {
        env = pow(coreDaySky(dir,view,glossy),1.f/2.2f);
        sun = 0;
    }
    if (glossy) env = studioSky(env,dir,float2(2.f/(length(float3(view.camera[0][1],view.camera[1][1],view.camera[2][1]))*view.viewportAndFlags.y)),view,true); // a mirror shows its clouds and stars too
    return pow(max(float3(0),env),float3(2.2f)) * (glossy ? 1.f : view.sunlightAndAmbient.w)
         + (glossy ? sun * view.directionAndPower.w * view.sunlightAndAmbient.xyz : float3(0));
}

#if ASHEN_PATHS
inline float3 townBulb(int part, int lens, float3 base, float night) {
    if (part==8 || part==9) return (part==8 ? 7.f : 1.6f)*(.09f*min(base,1.f)+base*night);
    if (part==13) {
        if (lens==5) return float3(1.f,.90f,.72f)*(.5f+night*11.f);
        if (lens==6) return float3(1.f,.018f,.006f)*(.35f+night*3.2f);
        if (lens==7) return float3(1.f,.3f,.02f)*(.3f+night*3.f);
        if (lens==9) return base*(.3f+1.6f*night);
    }
    return 0.f;
}
#endif
#if ASHEN_CITY && ASHEN_TRACE || ASHEN_PATHS
// What shines in a town by itself: lamps, signs, cars and windows with somebody at home. Rays have no screen derivatives.
inline float3 townShine(const device CoreObject &o, CoreMet hit, CoreHit surface, float3 finish, float3 normal, constant CoreView &view) {
    if (o.finish.z != -20.f || !o.surface || view.world.w<=0.f) return 0.f;
#if ASHEN_PATHS
    if (view.world.x<0.f) return 0.f;
#endif
    float3 shine = 0.f;
    int part = int(round(abs(o.surface[2*surface.corner.x+1].z)*128.f))%16;
    float night = cityNight(view);
#if ASHEN_PATHS
    const int lens = (int(round(abs(o.surface[2*surface.corner.x+1].z)*128.f))>>7)&31;
    shine = townBulb(part,lens,surface.albedo,night);
#else
    if (part==13) {
        int is = int(round(abs(o.surface[2*surface.corner.x+1].z)*128.f))>>7;
        if (is==5) shine = float3(1.f,.90f,.72f)*(.2f+4.f*night);
        if (is==6) shine = float3(1.f,.018f,.006f)*(.15f+1.6f*night);
        if (is==9) shine = surface.albedo*(.2f+1.2f*night);
    }
    if (part==8 || part==9) shine = surface.albedo*(part==8 ? 2.5f : 1.2f)*(.09f+night);
#endif
    if (part==9 && finish.x<0.f) shine = surface.albedo*(-finish.x)*(.22f+.78f*night);      // a sign too far off for its letters
    if (part==2) shine = surface.albedo*fmod(finish.x,64.f)*float3(int3(round(finish.y))>>int3(0,5,10)&31)*(view.world.w*(.27f+.73f*night)/31.f);
    if ((part==3 || part==15) && abs(normal.z)<.6f) {
        uint3 i = surface.corner;
        float2 uv = hit.triangle_barycentric_coord;
        float3x2 own = float3x2(finish.xy,coreFinish(o,i.y).xy,coreFinish(o,i.z).xy);
        float2 over = part==3 ? float2(1024.f,1.f) : float2(2.f), first = floor((finish.xy+(part==3 ? 0.f : .5f))/over)*over;
        own[0] -= first;
        own[1] -= first;
        own[2] -= first;
        float2 at = own*float3(1.f-uv.x-uv.y,uv);
        float3 light = surface.albedo;
        float2 tenant = first.xy*.5f, size = .478f;
        if (part==3) {
            int code = int(round(abs(o.surface[2*i.x+1].z)*128.f));
            at.y *= 1024.f;
            light = townLight(first.y);
            tenant = townWindow(first.x/1024.f,floor(at.yx),(code>>21)&2,floor(first.y/4096.f));
            size = float2((code>>14)&127,(code>>7)&127)/254.f;
        }
        if (all(abs(fract(at)-.5f)<size) && tenant.x<townHour(night,view.world.w)) {
            float3 habit = townHabits(tenant.y);
            shine = townLamp(light,habit)*(.08f+.7f*night);
        }
    }
    return shine;
}
#endif

// The light of the place where a ray ends. `lamps` is what they send there.
inline float3 hitLight(CoreMet hit, CoreHit surface, float3 wp, float3 normal, float3 dir, CoreWorld sceneAS, const device CoreObject *mesh,
                       constant CoreView &view, CoreShadow shadow, bool glossy, float3 lamps, float2 sought) {
    const device CoreObject &o = mesh[hit.geometry_id];
    if (glossy && coreOptics(o.albedo.w).x > 0.f) return coreAround(dir,0.f,view); // lost among many walls of glass
    CoreEmitter source = coreEmitter(wp,view);
    float diffuse = saturate(dot(normal,source.direction));
    float3 irradiance = diffuse*source.energy;
    const float scale = coreScale(wp,view);
    if (diffuse > 0.f && source.spread > 0.f) {
        irradiance *= emitterRay(wp+normal*(.00065f*scale),view.lamp.xyz,sceneAS,mesh,true,scale);
    } else if (diffuse > 0.f) {
        float3 above = wp+normal*(.003f*scale);
        float sunVis = corePlainSun(above,view,shadow);
        irradiance *= sunVis > 0.f ? sunVis*sunThrough(above,view,sceneAS,mesh) : float3(0.f);
    }
    float3 finish = surface.finish;
    float metallic = o.finish.z == -22.f || finish.z < 0 ? 0.f : finish.y;
    float glow = o.turn[1].w;
    if (sought.x > 0.f && o.finish.w > 0.f) glow *= sought.y/(sought.y+sought.x*glowChance(o,surface.corner,dir,hit.distance));
    float3 shine = float3(0);
#if ASHEN_CITY && ASHEN_TRACE
    if (glossy) shine = townShine(o,hit,surface,finish,normal,view);      // the wet road sees it
#endif
#if ASHEN_AMONG
    if (o.paint) {
        CoreLook look = coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,(glossy ? .002f : .05f)*hit.distance);
        if (glossy && o.paint->way.x > 0.f) return look.color;
        surface.albedo *= look.color;
        shine = look.glow;
        // Metal seen in metal shows the sky again.
        shine += coreMirrored(mix(float3(.04f),surface.albedo,look.metal),look.rough,saturate(-dot(normal,dir)),look.metal)
                 *coreAround(reflect(dir,normal),look.rough,view)*look.crease;
        surface.albedo *= 1.f-look.metal;
        metallic = 0.f;
    }
#endif
    if (view.room.x > 0.f) {
        // Lamps stand in for the things that glow. A diffuse ray that struck a
        // small bulb by chance would leave a bright speck.
        irradiance += lamps;
        if (!glossy) { glow = 0.f; shine = float3(0); }
    }
#if ASHEN_RELIGHT
    if (o.wear && o.wear->stands) shine = coreRelit(o,hit,dir,(glossy ? .002f : .05f)*hit.distance,surface,view);
#endif
    if (ASHEN_SOLAR) {
        if (o.finish.z == -20.f) metallic = 0.f;
        return surface.albedo*(glow+.96f*(1.f-metallic)*(irradiance+coreDaylight(wp,normal,0.f,view)))+shine;
    }
    return surface.albedo*(glow + (1.f-.82f*metallic)*
                  (irradiance + view.sunlightAndAmbient.w * (.21f+.22f*normal.z)))+shine;
}

// Query the same placed meshes used for rasterization. A hit receives direct sun, diffuse sky and
// its own emission. A `glossy` ray is what a mirror shows, so it goes on from metal and through
// glass, with a bounded number of turns. `glass` is what it starts in: tint, and thickness or -1
// for air, with `n` its face. `dice` picks a lamp and `looks` is how many of them to ask.
// `sought` is how many glowing points were drawn beside this ray and its own chance to go where it goes.
// `blur` is the roughness of the face that sent it. A blurred ray cannot show what metal mirrors
// sharply. There metal mirrors a guess, without the glint of the sun, which would leave bright specks.
SHARED_TRACE CoreTrace traceFull(float3 from, float3 dir, CoreWorld sceneAS,
                         const device CoreObject *mesh, constant CoreView &view,
                         CoreShadow shadow, bool glossy, float dice, int looks = 1, float blur = 0.f,
                         float2 sought = float2(0.f), float4 glass = float4(0.f,0.f,0.f,-1.f), float3 n = float3(0.f)) {
    CoreLeft left = {};
    const float3 air = pow(max(view.horizonAndFog.xyz,float3(0)),float3(2.2f));
    const bool outside = glass.w < 0.f;
    bool inside = !outside, found = false;
    float keen = 1.f-smoothstep(.05f,.10f,blur);
    int mirrors = 0;
    float3 sum = float3(0.f), share = float3(1.f), wp = from, normal = float3(0.f);
    CoreMet hit;
    CoreHit surface;
    bool ends = false; // nothing is left to light
#if ASHEN_COAT
    float laid = 0.f;
    float3 held = float3(0.f), much = float3(0.f), below = float3(0.f);
    // One surface under a coat, of those on the way, which the lamps light as well.
    float3 bed = float3(0.f), up = float3(0.f), takes = float3(0.f);
    float weigh = 0.f;
    bool deep = false;
#endif
    // Follow it first, and light only the place where it ends. On the way only the shadow map is asked.
    for (int turn=0; turn<6; ++turn) {
        hit = firstHit(from,dir,sceneAS,mesh,glossy,turn == 0 && outside ? .0006f : .00016f,share,3000.f,coreScale(from,view));
        found = hit.type != intersection_type::none;
        if (inside) {
            const float path = glass.w > 0.f ? glass.w/max(.12f,abs(dot(n,dir))) : found ? hit.distance : .006f;
            share *= glassFilter(glass.xyz,found ? min(path,hit.distance) : path);
        } else if (!mirrors) left = {from,dir,found ? hit.distance : 3000.f,sum,share};
        if (glossy && view.lamp.w>0.f) {
            float3 toLamp = view.lamp.xyz-from;
            float along = dot(dir,toLamp);
            float radial = length(toLamp-dir*along)/view.lamp.w;
            if (along>0.f && radial<1.f && (!found || along<hit.distance)) {
                float intensity = view.directionAndPower.w/max(.02f,view.lamp.w*view.lamp.w);
                sum += share*view.sunlightAndAmbient.xyz*intensity*(1.f-smoothstep(.86f,1.f,radial));
                ends = true;
            }
        }
        if (ends || !found) break;
        const device CoreObject &o = mesh[hit.geometry_id];
        surface = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord);
        normal = dot(surface.normal,dir) > 0.f ? -surface.normal : surface.normal;
        wp = from + dir*hit.distance;
        if (!inside) {
            if (ASHEN_SOLAR) {
                CoreAir way = coreAerial(from,wp,view);
                sum += share*way.light;
                share *= way.through;
            } else {
                const float fog = exp(-view.horizonAndFog.w*hit.distance);
                sum += share*(1.f-fog)*air;
                share *= fog;
            }
        }
        if (!glossy || turn == 5) break;
        // Walls, people and plants keep their own numbers where other things keep roughness and metal.
        const bool water = o.finish.w>2.5f && o.turn[1].w<=0.f;
        const float3 kept = surface.finish, optics = coreOptics(o.albedo.w);
        const float3 finish = water ? float3(kept.x,0.f,kept.z) : o.finish.z < 0.f ? float3(.8f,0.f,kept.z) : kept;
        const bool clear = ASHEN_GLASS && optics.x > 0.f;
        bool bare = !clear && finish.z >= 0.f && finish.y > .3f && finish.x < .85f;
#if ASHEN_AMONG
        bare = bare && !o.paint;
#endif
#if ASHEN_COAT
        // Water, a wet floor or a painted mirror. A rough one sends some rays into its own face. They end there.
        const bool coated = o.turn[0].w > 0.f && mirrors < 3 && (ASHEN_TRACE || keen > 0.f) && !clear && finish.z >= 0.f && (turn > 0 || dot(from-wp,normal) > max(.002f,length(wp)*.00002f))
#if ASHEN_AMONG
            && !o.paint
#endif
            ;
#else
        constexpr bool coated = false;
#endif
        if (!clear && !bare && !coated) break;
        const CoreEmitter source = coreEmitter(wp,view);
        const float nl = saturate(dot(normal,source.direction)), nv = saturate(-dot(normal,dir)), wide = max(.0004f,finish.x*finish.x*finish.x*finish.x);
        const float scale = coreScale(wp,view);
        const float3 sunny = nl > 0.f && !inside ? source.energy*(source.spread > 0.f ? 1.f : corePlainSun(wp+normal*(.003f*scale),view,shadow)) : float3(0.f);
        const float3 plain = surface.albedo*(nl*sunny+view.sunlightAndAmbient.w*(.21f+.22f*normal.z));
        n = normal;
#if ASHEN_COAT
        if (coated) {
            const bool pool = view.viewportAndFlags.w > 0.f && normal.z > .9f && coreStill(wp.z,view);
            const float rough = water || coreStillMirror(o.turn[0].w,finish.x) ? 0.f : finish.x, sharp = (1.f-smoothstep(.2f,.45f,rough))*(ASHEN_TRACE ? keen : 1.f);
            const float3 around = coreAround(reflect(dir,normal),rough,view);
            const float3 under = plain*(1.f-.82f*finish.y)+surface.albedo*o.turn[1].w;
            const float3 metal = finish.y*coreMirrored(mix(float3(.04f),surface.albedo,finish.y),finish.x,nv,finish.y);
#if ASHEN_TRACE
            const float over = coreCoat(max(o.turn[0].w,finish.y*(.18f+.78f*(1.f-finish.x)*(1.f-finish.x))),nv,water);
            const float3 gain = over*mix(float3(1.f),surface.albedo,finish.y)+(1.f-over)*metal;
            constexpr bool first = false;
#else
            const float over = coreCoat(o.turn[0].w,nv,water)*keen; // rough metal keeps to the plain colour
            float3 gain = over+(1.f-over)*metal;
            const bool first = pool && !water && laid <= 0.f;
#endif
            const float3 body = surface.albedo*(1.f-.82f*finish.y);
            const float w = dot(share*body,float3(.3f,.5f,.2f))*(1.f-over);
            weigh += w;
            if (w > 0.f && fract(dice*53.f+.618f*float(mirrors))*weigh <= w) {
                bed = wp; up = normal; deep = first;
                takes = (first ? body : share*(1.f-over)*body)/w;
            }
#if !ASHEN_TRACE
            if (first) {
                // An authored mirror mixes display colours, so the two wait for each other.
                laid = over; held = sum; much = share; below = under;
                sum = float3(0.f); share = gain = float3(1.f);
            } else
#endif
                sum += share*(1.f-over)*under;
            sum += share*gain*(1.f-sharp)*around;
            share *= gain*sharp;
            if (pool && water) dir = waterWay(wp,dir,normal,view);
            else {
                const float u = .96f*dice, high = sqrt((1.f-u)/(1.f+(rough*rough*rough*rough-1.f)*u)), low = sqrt(max(0.f,1.f-high*high)), a = 6.2831853f*fract(dice*37.f);
                const float3 side = brushAxis(normal);
                dir = reflect(dir,rough > 0.f ? normal*high+low*(cos(a)*side+sin(a)*cross(normal,side)) : normal);
            }
            if (dot(dir,normal) < .002f) dir = normalize(dir+normal*(.002f-dot(dir,normal)));
            from = wp+normal*max(.0009f*scale,length(wp)*.00001f);
            keen *= 1.f-smoothstep(.05f,.10f,rough);
            ++mirrors;
        } else
#endif
        if (clear) {
            const float eta = water ? 1.333f : 1.5f;
            const float rim = water ? waterReturn(nv) : .04f+.96f*pow(1.f-nv,5.f);
            const bool first = outside && !turn;
            if (!inside) { sum += share*(1.f-optics.x)*plain; share *= optics.x; }
            if (first) sum += share*keen*sunny*coreGloss(n,-dir,source.direction,wide,float3(water ? waterF0 : .04f));
            const float3 bent = refract(dir,n,inside ? eta : 1.f/eta);
            if (dot(bent,bent) < .1f) dir = reflect(dir,n);
            else if (first && rim > .5f) { dir = reflect(dir,n); share *= rim; } // glass seen in a mirror has a bright rim too
            else {
                share *= water ? 1.f-waterReturn(inside ? abs(dot(bent,n)) : nv) : .96f*(1.f-pow(1.f-saturate(abs(dot(bent,n))),5.f));
                dir = bent;
                inside = !inside;
                if (inside) glass = float4(surface.albedo,optics.z);
            }
            from = wp;
        } else {
            // Metal has no colour of its own but what it mirrors, in a mirror as well.
            const float metal = finish.y, sharp = mirrors < 2 ? (1.f-smoothstep(.2f,.45f,finish.x))*keen : 0.f;
            const float3 face = mix(float3(.04f),surface.albedo,metal), mirrored = metal*coreMirrored(face,finish.x,nv,metal);
            // One ray, sent somewhere within the blur of the metal. The samples of the exposure add up to the rest.
            const float u = .96f*dice, high = sqrt((1.f-u)/(1.f+(pow(finish.x,4.f)-1.f)*u)), low = sqrt(max(0.f,1.f-high*high)), a = 6.2831853f*fract(dice*37.f+.618f*float(mirrors));
            const float3 side = brushAxis(n), tilted = n*high+low*(cos(a)*side+sin(a)*cross(n,side)), sent = reflect(dir,tilted);
            const float3 away = dot(sent,n) > 0.f ? sent : reflect(dir,n);
            sum += share*((1.f-metal)*plain+surface.albedo*o.turn[1].w+metal*keen*sunny*coreGloss(n,-dir,source.direction,wide,face,metal)
                          +mirrored*(1.f-sharp)*coreAround(reflect(dir,n),finish.x,view));
            share *= mirrored*sharp;
            from = wp+n*max(.0009f*scale,length(wp)*.00001f);
            dir = away;
            keen *= 1.f-smoothstep(.05f,.10f,finish.x);
            ++mirrors;
        }
        if (max(share.r,max(share.g,share.b)) < .004f) { ends = true; break; }
    }
    float3 lamps = float3(0.f);
    if (view.room.x > 0.f) {
        int k = ends || !found || (glossy && coreOptics(mesh[hit.geometry_id].albedo.w).x > 0.f) ? looks : 0, asks = looks;
#if ASHEN_COAT
        if (weigh > 0.f) asks += looks;
#endif
        // A second copy of this call would slow down every ray, also one that never needs it.
        for (; k<asks; ++k) {
            const bool end = k < looks;
            float3 at = wp, face = normal;
#if ASHEN_COAT
            if (!end) { at = bed; face = up; }
#endif
            const float3 got = lampBounce(at,face,sceneAS,mesh,view,fract(dice+float(k)/float(looks)))/float(looks);
            if (end) lamps += got;
#if ASHEN_COAT
            else if (deep) below += got*takes*weigh;
            else sum += got*takes*weigh;
#endif
        }
    }
    if (!ends) { float3 endL = found ? hitLight(hit,surface,wp,normal,dir,sceneAS,mesh,view,shadow,glossy,lamps,sought) : skyLight(dir,view,glossy); NAT_REFLECT sum += share*endL; }
#if ASHEN_COAT
    if (laid > 0.f) sum = held+much*coreLaid(below,sum,laid);
#endif
    return {sum,left};
}
// The light alone, for those who do not ask where the ray left the glass.
inline float3 traceLight(float3 from, float3 dir, CoreWorld sceneAS, const device CoreObject *mesh, constant CoreView &view,
                         CoreShadow shadow, bool glossy, float dice, int looks = 1, float blur = 0.f, float2 sought = float2(0.f)) {
    return traceFull(from,dir,sceneAS,mesh,view,shadow,glossy,dice,looks,blur,sought).light;
}

#if ASHEN_BEYOND
// Things that rays pass by, such as smoke and the bulbs of lamps, are drawn once more on their own when there
// is glass to see them through. This walks along a ray that left the glass and looks whether it meets one.
WHOLE inline bool passedBy(CoreLeft left, constant CoreView &view, texture2d<float,access::read> image,
                     depth2d<float,access::read> depth, thread float3 &color) {
    const float2 size = view.viewportAndFlags.xy;
    float near = 0.f;
    for (float to=.03f; near<left.far && to<1000.f; near=to, to*=1.4f) {
        const float4 clip = view.camera*float4(left.from+left.dir*min(.5f*(near+to),left.far),1.f);
        const float2 at = floor((clip.xy/clip.w*float2(.5f,-.5f)+.5f)*size);
        if (clip.w <= 0.f || any(at < 0.f) || any(at >= size)) continue;
        const float z = depth.read(uint2(at));
        if (view.room.w>0 ? z<=0.f : z>=1.f) continue;
        const float4 there = view.inverseCamera*float4((at+.5f)/size*float2(2.f,-2.f)+float2(-1.f,1.f),view.room.w>0 ? z : z*2.f-1.f,1.f);
        const float along = dot(there.xyz/there.w-left.from,left.dir);
        if (along < near || along >= min(to,left.far)) continue;
        color = image.read(uint2(at)).rgb;
#if !ASHEN_LINEAR
        color = -log(1.f-min(pow(color,2.2f),.9999f));
#endif
        return true;
    }
    return false;
}
#endif
#endif

// Reconstruct irradiance along each axis before putting the surface colour back.
// A dark edge can cross a wall freely. Two walls meeting in a corner stay apart.
#if ASHEN_DAY && ASHEN_RT && ASHEN_KERNEL
kernel void coreGather(constant uint4 &grid [[buffer(0)]],
                       texture2d<float,access::read> direct [[texture(0)]],
                       texture2d<float,access::read> incoming [[texture(1)]],
                       texture2d<float,access::write> output [[texture(2)]],
                       Layers face [[texture(3)]],
                       Layers surface [[texture(4)]],
                       texture2d<float,access::write> soft [[texture(5)]],
                       Layers back [[texture(6)]], CoreShadow shadow [[texture(7)]],
                       constant CoreView &view [[buffer(1)]], CoreTree placed [[buffer(2)]],
                       const device CoreObject *mesh [[buffer(3)]], const device CoreLamp *tree [[buffer(5)]],
                       uint2 p [[thread_position_in_grid]]) {
    CoreQuery search;
    const CoreWorld world = {placed,&search};
    bool last = grid.w>0;
    uint2 end = uint2(direct.get_width(),direct.get_height())-1;
    uint2 stride = last ? uint2(1,grid.z) : grid.zz, offset = last ? uint2(0,grid.y) : grid.xy;
    uint2 centre = last ? p : min(p*uint2(1,grid.z)+uint2(0,grid.y),end);
    float4 out = last ? direct.read(p) : float4(0), previous = 0;
    uint samples = 1;
#if ASHEN_MANY
    if (last) samples = surface.get_num_samples();
#endif
    int2 step = last ? int2(0,1) : int2(1,0);
    float3 shine = 0, seen = 0;
    float4 pane = 0, way = 0, bent[2] = {0,0};
    const float3 sharp = out.rgb;
    float2 at = (float2(centre)-float2(offset))/float2(stride);
    float3 sum = 0;
    for (uint k=0;k<samples;++k) {
        float4 here = layer(surface,centre,k);
        if (here.w==0.f) continue;
        if (here.w<0.f) {
            if (!last) continue;
            const float4 own = layer(face,p,k), gone = view.adaptation.z==0.f ? layer(back,p,k) : 0.f;
            here.w = own.w-here.w;                  // how far off, to the last digit
            // A bent pane squeezes much of the street into one pixel, so look at it from four places. The pixels beside it say
            // how it bends.
            float4 bend[2] = {0,0};
            for (int a=0;a<2;++a) for (int side=1;side>=-1;side-=2) {
                const int2 q = int2(p)+side*(a ? int2(0,1) : int2(1,0));
                if (any(q<0) || any(q>int2(end))) continue;
                float4 next = layer(surface,uint2(q),k);
                if (next.w>=0.f || dot(next.xyz,here.xyz)<=.8f) continue;
                next.w = layer(face,uint2(q),k).w-next.w;
                if (abs(next.w-here.w)<.015f*here.w) { bend[a] = float(side)*(next-here); break; }
            }
            if (any(here!=pane) || any(gone!=way) || any(bend[0]!=bent[0]) || any(bend[1]!=bent[1])) {
                seen = 0;
                for (int i=0;i<4;++i) {
                    const float2 aside = float2(float(i),float((2*i+1)%5))*.25f-.375f;       // no two in one row or column
                    seen += .25f*mirrored(float2(p)+.5f+aside,float(i),here+aside.x*bend[0]+aside.y*bend[1],gone,view,shadow,world,mesh,tree);
                }
            }
            bent[0] = bend[0]; bent[1] = bend[1];
            pane = here; way = gone;
            shine += own.rgb*seen/float(samples);
            continue;
        }
        if (any(here!=previous)) {
            previous = here;
            const int count = 10;
            float width = mix(.053f,.023f,smoothstep(.96f,1.f,max3(abs(here.x),abs(here.y),abs(here.z))));
            float mass = 0;
            sum = 0;
            for (int i=-count;i<=count;++i) {
                int2 q = int2(round(at))+step*i;
                if (any(q<0) || any(uint2(q)>=uint2(incoming.get_width(),incoming.get_height()))) continue;
                float4 b = incoming.read(uint2(q)), other = layer(surface,min(uint2(q)*stride+offset,end));
                float angle = saturate(dot(here.xyz,other.xyz)), separation = abs((other.w-here.w)/here.w);
                if (b.w==0.f || angle<.3f || separation>.18f) continue;
                float2 d = float2(q)-at;
                float w = exp2(-dot(d,d)*width-22.f*separation-8.f*(1.f-angle));
                sum += b.rgb*w;
                mass += w;
            }
            sum /= max(1.e-9f,mass);
            if (!last) out = float4(sum,mass);
        }
        if (last) out.rgb += layer(face,p,k).rgb*sum/float(samples);
    }
    // A film gathers the light from all around over many looks. What glass shows goes another way than the glass.
    if (grid.w>1) soft.write(float4(min(out.rgb-sharp,64000.f),1),p);
    output.write(float4(min(out.rgb+shine,65504.f),out.a),p);
}
#endif

#if ASHEN_GI
struct CoreSurfaceResult {
    float4 direct [[color(0)]];
    float4 bounce [[color(1)]];
#if ASHEN_DAY
    float4 face [[color(2)]];
    float4 travel [[color(3)]];
#endif
};

// Only filter indirect diffuse. Keep mirror detail and sharp silhouettes.
kernel void coreDenoise(texture2d<float,access::read> direct [[texture(0)]],
                        texture2d<float,access::read> indirect [[texture(1)]],
                        texture2d<float,access::write> result [[texture(2)]],
                        uint2 p [[thread_position_in_grid]]) {
    float4 c = direct.read(p);
    float4 sample0 = indirect.read(p);
    if (sample0.w > 0) {
        int2 limit = int2(direct.get_width(),direct.get_height()) - 1;
        float3 total = 0;
        float norm = 0;
        for (int j=-2; j<=2; ++j) for (int i=-2; i<=2; ++i) {
            uint2 q = uint2(clamp(int2(p)+int2(i,j),int2(0),limit));
            float4 b = indirect.read(q);
            float3 delta = direct.read(q).rgb - c.rgb;
            float w = exp2(-.26f*float(i*i+j*j) - 88.f*abs(b.w-sample0.w)/sample0.w
                           - 14.f*dot(delta,delta));
            total += b.rgb*w;
            norm += w;
        }
        c.rgb += total/max(norm,.0001f);
    }
    result.write(c,p);
}
#elif !ASHEN_PATHS
typedef float4 CoreSurfaceResult;
#endif

// BEGIN ORAL
inline float extraPath(float cosine, float index) {
    float c = saturate(cosine);
    return rsqrt(1.f-(1.f-c*c)/(index*index))-1.f;
}

inline bool oralFinish(float3 finish, float skin) {
    return finish.x<0.f && abs(finish.z+(skin+.43f))<.065f;
}

// Roughness and reflectance of enamel or saliva.
inline float2 oralGloss(float crown) {
    return crown>=-.01f ? float2(.19f,.052f) : float2(.24f,waterF0);
}

// Dentine stops short of the cutting edge. Where only the enamel shell
// remains, some of the light passes through into the dark mouth.
inline float3 oralColor(float3 dye, float crown, float gap) {
    if (crown>=-.01f) {
        float3 dentine = dye*exp(-float3(.14f,.23f,.49f)*crown);
        float shell = .42f*(1.f-smoothstep(.0f,.26f,crown));
        dye = mix(dentine,float3(.21f,.25f,.29f),shell);
    }
    return dye*gap;
}

inline float3 oralLight(float3 dye, float crown, float gap, float3 n, float3 v, float3 l, float spread) {
    bool tooth = crown>=-.01f;
    float3 wrap = tooth ? float3(.27f,.22f,.16f) : float3(.45f,.19f,.12f);
    float3 diffuse = saturate((dot(n,l)+wrap)/(1.f+wrap));
    float2 gloss = oralGloss(crown);
    float wide = pow(gloss.x,4.f)+.25f*spread*spread;
    if (tooth) {
        // Short paths in enamel transmit the warm return from the dentine.
        float path = extraPath(dot(n,v),1.59f)+extraPath(dot(n,l),1.59f);
        diffuse *= exp(-float3(.05f,.08f,.14f)*path);
        diffuse += .20f*(1.f-smoothstep(0.f,.26f,crown))*saturate(-dot(n,l));
    }
    return dye*(1.f-gloss.y)*diffuse+gap*coreGloss(n,v,l,wide,float3(gloss.y));
}
// END ORAL

// Authored albedo already includes the two normal traversals of the epidermis.
// Beer absorption applies only to the extra path after refraction into skin.
inline float skinPath(float cosine) { return extraPath(cosine,1.4f); }

inline float3 epidermis(float red) {
    float melanin = -.5f*log(clamp(red/.78f,.04f,1.f));
    return melanin*float3(.64f,.88f,1.18f)+float3(.012f,.024f,.084f);
}

#if ASHEN_WORN || ASHEN_RELIGHT
WHOLE inline float3 coreDressed(bool stands, const device CoreObject &who, uint facet, uint3 corner, float3 on, CoreWornAt at_,
                               float3 dye, thread float3 &finish, float3 n, float3 v, float each, float2 deep,
                               constant CoreView &view, thread float4 &shining) {
    if (stands) {
        finish.xy = coreTold(who,corner.x)*on.x+coreTold(who,corner.y)*on.y+coreTold(who,corner.z)*on.z; shining.w = 1.f-saturate(3.f*abs(finish.x));
    }
    float fold = 0.f;
    float3 base = coreWorn(stands,at_,*who.wear,dye,coreRaised(who,facet,on,each),coreSwing(stands,who,facet,on,who.turn[0].xyz*v.x+who.turn[1].xyz*v.y+who.turn[2].xyz*v.z,fold),1.f-abs(dot(n,v)),each,deep,shining);
    // A fold changes only brightness, even where one channel reaches white first.
    if (fold != 0.f) base *= min(exp(fold),.97f/max(max3(base.r,base.g,base.b),1e-3f));
    // The pictures supply the incident light. Keep it and the colours of the fitted rows.
    if (finish.z< -9.36f) {
        float crown = (-finish.z-9.41f)/.07f;
        float gap = finish.y;
        float3 key = view.directionAndPower.xyz;
        float f = crown>=-.01f ? .052f : waterF0;
        base = oralColor(base,crown,sqrt(gap))+gap*min(float3(.28f),coreGloss(n,v,key,.006f,float3(f)))*max3(base.r,base.g,base.b);
    } else if (abs(finish.z+8.f)<.01f && finish.x>0.f) {
        base *= exp(-epidermis(base.r)*skinPath(abs(dot(n,v)))*saturate(finish.x));
    }
    return base;
}

// What lies under the cloth was painted as it shows through it.
inline float coreClothTint(CoreWornAt at_, bool beyond, thread float3 &base) {
    float part = at_.own ? 1.f : at_.sheer;
    base *= min(1.f,.85f/max(max3(base.x,base.y,base.z),1e-3f));
    if (beyond) { base *= .1f; part *= .3f; }
    return part;
}

// The light its pictures were taken in goes, and what shines by itself stays.
inline float3 coreOwnLight(thread float3 &base, float4 shining, float light, float part, constant CoreView &view) {
    base = min(base*(1.f-shining.w)*exp(-light)/part,1.f);
    return shining.w*onScreen(shining.xyz,view);
}
#endif

#if ASHEN_RELIGHT
inline float3 coreRelit(const device CoreObject &o, CoreMet hit, float3 dir, float cone, thread CoreHit &surface, constant CoreView &view) {
    const uint facet = hit.primitive_id;
    const float2 uv = hit.triangle_barycentric_coord;
    const float3 on = float3(1.f-uv.x-uv.y,uv);
    const float unit = max(1.f,float(o.wear->set->count.z))*1e-6f;
    const float each = cone*length(float3(o.turn[0].x,o.turn[1].x,o.turn[2].x))/unit;
    const CoreWornAt at_ = coreWornAt(o,facet,on);
    float4 shining = 0.f;
    // As in a planar mirror the camera's outline tells nothing about this side.
    surface.albedo = coreDressed(true,o,facet,surface.corner,on,at_,surface.albedo,surface.finish,surface.normal,-dir,each,float2(9.f),view,shining);
    const float part = at_.sheer > 0.f ? coreClothTint(at_,false,surface.albedo) : 1.f;
    return coreOwnLight(surface.albedo,shining,surface.finish.y,part,view);
}
#endif

inline float3 underSkin(float3 depth, float out, float nl) {
    return exp(-depth*(out+skinPath(nl)));
}

// Generated characters store local millimetres or iris coordinates in finish.xy.
// The coordinates move with the surface, even during a blink or a head turn. `base` becomes the colour here.
// What it dresses in is handed back with the light. Taken into its caller it is more than Apple's compiler can build
// for people in weather, and left on its own it may not be handed an address.
struct FigureLook { float3 radiance, base; };
inline FigureLook figureSurface(float3 base, float3 finish, float3 n, float3 v, float3 light,
                            float lit, float3 sun, float3 fill, float spread) {
    int part = int(round(-finish.z));
    float2 uv = finish.xy;
    float rim = pow(1.f-saturate(dot(n,v)), 3.f);
    float nl = dot(n,light);
    float3 h = (v+light)*rsqrt(max(1.e-8f,dot(v+light,v+light)));
    float nh = saturate(dot(n,h));
    float3 diffuse = float3(saturate(nl));
    float3 spec = float3(.02f*pow(nh,22.f));
    float3 extra = float3(0);
    float footprint = max(length(dfdx(uv)), length(dfdy(uv)));
#if ASHEN_FOLK
    // The two coordinates belong to the flat pattern, before any joint bends.
    if (part==5) {
        float dye = -finish.z-5.f;
        float gloss = floor(dye*10.f+.001f)*.25f, rib = fract(dye*10.f+.001f);
        float fuzz = coreGrain(float3(uv*.46f,18.f))-.5f;
        float warp = sin(uv.x*3.14f+rib*sin(uv.y*2.f));
        float weft = sin(uv.y*3.14f+.6f*warp);
        float fine = 1.f-smoothstep(.48f,1.9f,footprint);
        float yarn = mix(warp*weft,warp,rib);
        float seam = (1.f-smoothstep(.3f,1.1f,abs(uv.y-4.f)))*(.65f+.35f*sin(uv.x*2.f));
        base *= 1.f+fine*(.22f*yarn+.39f*fuzz-.4f*seam)+.15f*(coreGrain(float3(uv*.08f,7.f))-.5f);
        // A brushed thread catches light across the warp, even on a broad flat fold.
        float3 across = dfdx(n)*dfdy(uv.y)-dfdy(n)*dfdx(uv.y);
        float tilt = dot(h,across)*rsqrt(max(dot(across,across),1.e-12f));
        spec = (.008f+gloss*(.042f+base*.09f))*pow(nh,9.f+47.f*gloss)*(.5f+.5f*exp(-14.f*tilt*tilt));
        extra = rim*(base*.27f+.011f)*(1.f-gloss*.65f);
    } else if (part==3) {
        // Millimetres across the hair and down it. Locks, strands and fibres, each as fine as a dot allows, no two alike.
        const float3 grown = float3(coreGrain(float3(uv.x*.07f,uv.y*.005f,3.f)),coreGrain(float3(uv.x*.19f,uv.y*.009f,19.f)),coreGrain(float3(uv.x*.7f,uv.y*.02f,47.f)))-.5f;
        const float3 shown = 1.f-smoothstep(float3(7.f,3.f,.8f),float3(18.f,8.f,2.6f),float3(footprint));
        const float w = shown.y, strand = dot(grown*shown,float3(.7f,1.3f,1.3f));
        float3 along = float3(0.f,.3f,-1.f); along -= n*dot(n,along);      // from afar hair falls, and a little to the back
        float tilt = dot(h,along)*rsqrt(max(dot(along,along),1.e-2f));
        base *= max(.3f,1.f+strand);
        spec = (.012f+base*.11f)*exp(-9.f*tilt*tilt)*nh*max(.2f,1.f+1.6f*strand);
        extra = (.024f+base*.42f)*rim;
    } else
#endif
    if (oralFinish(finish,2.f)) {
        float crown = (-finish.z-2.41f)/.07f;
        base = oralColor(base,crown,finish.y);
        return {base*fill+lit*sun*oralLight(base,crown,finish.y,n,v,light,spread),base};
    } else if (part==1 || part==2) {
        // Wavelength-dependent wrap and a broader secondary specular lobe.
        float3 wrap = float3(.24f,.19f,.17f);
        float3 depth = epidermis(base.r);
        float out = skinPath(dot(n,v));
        diffuse = saturate((nl+wrap)/(1.f+wrap))*underSkin(depth,out,nl);
        extra = base*fill*(exp(-depth*out)-1.f);
        float grain = coreGrain(float3(uv*3.8f,5.f))-.5f;
        float pore = grain*(1.f-smoothstep(.12f,.6f,footprint));
        float mottling = (coreGrain(float3(uv*.34f,11.f))-.5f)*(1.f-smoothstep(1.f,4.f,footprint));
        float freckles = smoothstep(.82f,.94f,coreGrain(float3(uv*.49f,87.f)))*
                         (1.f-smoothstep(.4f,1.2f,footprint));
#if ASHEN_FOLK
        freckles += saturate((-finish.z-1.f)*2.5f)*smoothstep(.73f,.85f,coreGrain(float3(uv*.33f,32.f)))*3.f*(1.f-smoothstep(1.f,3.f,footprint));
#endif
        base *= 1.f-freckles*float3(.11f,.18f,.2f);
        base *= 1.f+pore*.115f+mottling*float3(.055f,.096f,.1f);
        float oil = coreGrain(float3(uv*.074f,21.f));
        float sheen = 1.f/(1.f+9.f*spread*spread);
        spec = float3(.026f*pow(nh,28.f)+(part==2?.094f:.048f)*sheen*pow(nh,145.f*sheen))*
               (1.f+pore)*(.68f+.64f*oil);
        // Light creeps a few millimetres into the shadow, red the furthest. The sky lies on the skin as a sheen,
        // which on dark skin is most of what there is to see.
        extra += base*float3(.10f,.028f,.013f)*sun*lit*exp(-40.f*nl*nl)*underSkin(depth,out,0.f)+
                fill*(.034f+.30f*pow(1.f-saturate(dot(n,v)),4.f))*(.7f+.6f*oil);
#if ASHEN_STANDS
    } else if (finish.x<-1.5f) {
        // Hair in a picture: every strand is round and lets light through, so it is brightest before the light.
        diffuse = saturate((nl+.35f)/1.35f);
        extra = ((base*2.f+.08f)*sun*lit*pow(saturate(-dot(v,light)),3.f)+base*.42f*fill)*rim;
    } else if (finish.x<0.f) {
        // Skin in a picture has its own pores and its own shine. What the light does in it is as in any other.
        const float skin = saturate(-finish.x), out = skinPath(dot(n,v));
        const float3 wrap = float3(.24f,.19f,.17f), depth = epidermis(base.r);
        diffuse = mix(diffuse,saturate((nl+wrap)/(1.f+wrap))*underSkin(depth,out,nl),skin);
        spec = mix(spec,float3(.026f*pow(nh,28.f)+.048f*pow(nh,145.f)),skin);
        extra = skin*(base*fill*(exp(-depth*out)-1.f)+base*float3(.10f,.028f,.013f)*sun*lit*exp(-40.f*nl*nl)*underSkin(depth,out,0.f)+
                      fill*(.034f+.30f*pow(1.f-saturate(dot(n,v)),4.f)));
#endif
    } else if (part==3) {
        float strand = .5f+.5f*sin(uv.x*5.f+4.f*coreGrain(float3(uv*.5f,1)))*
                       (1.f-smoothstep(.32f,1.4f,footprint));
        base *= .75f+.5f*strand;
        spec = (.01f+.06f*strand)*float3(pow(nh,38.f));
        extra = (.024f+base*.31f)*rim*(.3f+.7f*strand);
    } else if (part==4) {
        float radius_ = length(uv);
        float2 dx = dfdx(uv), dy = dfdy(uv);
        float3 a = dfdx(n), b = dfdy(n);
        float handed = sign(dx.x*dy.y-dx.y*dy.x);
        float3 x = handed*(a*dy.y-b*dx.y), z = handed*(b*dx.x-a*dy.x);
        x *= rsqrt(max(dot(x,x),1e-14f)); z *= rsqrt(max(dot(z,z),1e-14f));
        float3 f = n-.5f*(uv.x*x+uv.y*z);
        f *= rsqrt(max(dot(f,f),1e-8f));
        x -= f*dot(f,x);
        x *= rsqrt(max(dot(x,x),1e-14f));
        z = cross(f,x)*sign(dot(cross(f,x),z));
        float3 seen = float3(dot(v,x),dot(v,z),dot(v,f));
        float2 at = radius_<1.05f ? irisPoint(uv,seen) : uv;
        float r=length(at), angle=atan2(at.y,at.x);
        float w=clamp(footprint,.012f,.28f);
        float fibre = coreGrain(float3(at/max(.04f,r)*46.f,r*3.f));
        float resolved = 1.f-smoothstep(.035f,.18f,w);
        float3 iris = base*(.92f+resolved*(.82f*(fibre-.5f)+.16f*sin(61.f*angle+5.f*r)));
        iris = mix(iris,iris*float3(1.22f,.88f,.52f),1.f-smoothstep(.36f,.74f,r));
        iris *= 1.f-.68f*smoothstep(.74f,.98f,max(r,radius_));
        iris *= 1.f+resolved*irisLight(at,float3(dot(light,x),dot(light,z),dot(light,f)),w+spread)*lit*saturate(nl);
        iris = mix(float3(.003f,.002f,.005f),iris,smoothstep(.38f-w,.38f+w,r));
        float occlusion = saturate(1.f+(finish.z+4.f)/.45f);
        float3 sclera = mix(float3(.54f,.50f,.47f),float3(.39f,.21f,.17f),smoothstep(1.23f,2.4f,r));
        base = mix(iris,sclera,smoothstep(.93f-w,1.f+w,radius_));
        // The upper lid and its lashes shade the top of an eye, and the whole of one that is only a few pixels wide.
        base *= occlusion*(1.f-.55f*smoothstep(-.1f,.7f,uv.y))*(1.f-.32f*smoothstep(.12f,.28f,w));
        // Project the emitter onto a convex cornea in iris space. Widen its
        // reflection with the emitter and attenuate when the eye turns away.
        float3 horizontal = brushAxis(v);
        float3 vertical = cross(v,horizontal);
        float2 catchlight = float2(dot(h,horizontal),dot(h,vertical))*.98f;
        float glint = length(uv-catchlight);
        float radius = .075f+.41f*spread;
        float energy = radius*radius/(radius*radius+.48f*w*w);
        float visible = lit*occlusion*smoothstep(-.12f,.3f,nl)*smoothstep(-.65f,-.08f,dot(v,light));
        extra = visible*energy*min(sun*.6f,float3(2.f))*
                (1.f-smoothstep(max(0.f,radius-.025f-w),radius+.025f+w,glint));
#if ASHEN_FOLK
        extra += fill*energy*(1.f-smoothstep(.04f,.15f+w,length(uv-float2(.28f,.26f))));
#endif
        float gloss = 1.f/(1.f+45.f*spread*spread);
        spec = occlusion*float3(.017f*pow(nh,32.f)+.19f*gloss*pow(nh,720.f*gloss));
    } else if (part==5) {
        float weave=sin(uv.x*4.f)*sin(uv.y*4.f);
        base *= 1.f+.06f*weave*(1.f-smoothstep(.24f,.8f,footprint));
        extra = rim*(base*.36f+.017f);
        spec *= .26f;
    } else if (part==7) {
        spec = float3(0);
    }
#if ASHEN_FOLK
    if (part==3 || part==5) extra *= fill+.24f*sun*lit*saturate(.4f-nl);
#endif
    return {base*fill + lit*sun*(base*diffuse+spec*saturate(3.f*nl)) + extra, base};
}

#if ASHEN_LIFE
// ---- living things: 1 flesh, 2 an eye, 3 a strand of hair, 4 cloth ------------------------
struct Arrival { float3 direction, light, target; };                     // where light comes from, how much gets here and the place on the lamp

// Light on its way to a point. One lamp is drawn in proportion to what each would give.
// By day and without rays each kind takes one draw a sample: Apple's compiler stops at a loop of them there.
inline Arrival coming(float3 p, float3 n, float wrap, float4 dice, constant CoreView &view) {
    CoreEmitter e = coreEmitter(p,view);
    float3 way = e.direction, target = p+way*20000.f, axis = way;
    if (view.lamp.w > 0.f) {
        float3 u = brushAxis(axis), v = cross(axis,u); float a = 6.2831853f*dice.x;
        target = view.lamp.xyz+view.lamp.w*sqrt(dice.y)*(cos(a)*u+sin(a)*v); way = normalize(target-p);
    }
    // When we have enough samples, visit every light in turn. A red and a blue
    // lamp otherwise leave coloured grain across a face where the two meet.
    if (dice.w<0.f) {
        float count = -dice.w;
        int i = int(dice.z)-1;
        if (i<0) return {way,e.energy*count,target};
        float far2;
        target = lampPoint(view.lamps[i],p,dice.x,dice.y,far2);
        way = normalize(target-p);
        return {way,lampLight(view.lamps[i],way,far2)*count,target};
    }
    float3 light = e.energy;
    float total = dot(light,float3(.3f,.5f,.2f))*saturate(dot(n,way)+wrap), kept = total, d = dice.z;
    for (int i=0; i<int(view.room.x); ++i) {
        float far2; float3 q = lampPoint(view.lamps[i],p,dice.x,dice.y,far2), l = q-p; float d2 = dot(l,l);
        float3 to = l*rsqrt(d2), w = lampLight(view.lamps[i],to,far2);
        float share = dot(w,float3(.3f,.5f,.2f))*saturate(dot(n,to)+wrap);
        if (share <= 0.f) continue; // while nothing shines yet it would use the draw up and leave all to the last lamp
        total += share;
        if (d*total <= share) { d = saturate(d*total/max(share,1e-9f)); way = to; light = w; target = q; kept = share; }
        else d = saturate((d*total-share)/max(1e-9f,total-share));
    }
    return {way,light*(total/max(kept,1e-9f)),target};
}

// The part of it that nothing stops.
inline Arrival arriving(float3 p, float3 n, float wrap, float4 dice, constant CoreView &view
#if ASHEN_RT
                        , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                        ) {
    Arrival a = coming(p,n,wrap,dice,view);
#if ASHEN_RT
    if (dot(n,a.direction)+wrap > 0.f) a.light *= emitterRay(p+n*.00012f,a.target,sceneAS,mesh);
#endif
    return a;
}

inline float4 lifeDice(float2 pixel, float index) {
    uint4 h = uint4(uint(pixel.x),uint(pixel.y),uint(pixel.x)^0x9e37u,uint(pixel.y)+0x7f4au)*1664525u+1013904223u;
    h += h.yzxy*h.wxyz; h ^= h>>16u; h += h.yzxy*h.wxyz; h ^= h>>16u;
    return fract(float4(h&0xffffffu)/16777216.f+index*float4(.9216f,.8494f,.7828f,.7214f));   // evenly spread in all eight choices at once
}

inline float4 lampDice(float2 pixel, int k, int looks, constant CoreView &view) {
    float4 dice = lifeDice(pixel,view.shutter.z*looks+k);
    float count = view.room.x+1.f, total = view.shutter.w*looks;
    if ((ASHEN_SOLAR || ASHEN_DAY) && count<=total) {
        // Whole draws per lamp, including the remainder when the shutter doesn't divide evenly.
        float j = view.shutter.z*looks+k, i = fmod(j,count);
        float visits = ceil((total-i)/count);
        dice.zw = float2(i+(floor(j/count)+.5f)/visits,-total/visits);
    } else if (ASHEN_SOLAR) dice.z = (k+(view.shutter.z+dice.z)/view.shutter.w)/looks;
    return dice;
}

inline float lobe(float nh, float nv, float nl, float a) {                // GGX with its shadowing, times pi
    float a2 = a*a, d = nh*nh*(a2-1.f)+1.f, k = a*.5f;
    return a2/(d*d)*.25f/((nv*(1.f-k)+k)*(nl*(1.f-k)+k));
}

inline float3 bumped(float3 n, float3 p, float height) {                 // a height in metres turns the normal
    float3 px = dfdx(p), py = dfdy(p), r1 = cross(py,n), r2 = cross(n,px); float det = dot(px,r1);
    float3 g = sign(det)*(dfdx(height)*r1+dfdy(height)*r2);
    return normalize(abs(det)*n-g);
}

#if ASHEN_LIFE == 1
// The nearest of the points scattered through space, one to a unit cube, how far the next one is, and two numbers of its own.
struct SkinCell { float near, next, dice, other; };
inline SkinCell skinCell(float3 p) {
    float3 low = floor(p-.5f); SkinCell c = {9.f,9.f,0.f,0.f};
    for (uint i=0u; i<8u; ++i) {
        float3 at = low+float3(i&1u,i>>1u&1u,i>>2u); uint3 k = uint3(int3(at)); uint h = k.x*73856093u^k.y*19349663u^k.z*83492791u;
        h ^= h>>15u; h *= 2246822519u; h ^= h>>13u; h *= 3266489917u; h ^= h>>16u; uint g = h*1664525u+1013904223u; g ^= g>>14u;
        float3 d = at+.5f+(float3(h&1023u,h>>10u&1023u,h>>20u&1023u)/1023.f-.5f)*.82f-p; float far = dot(d,d);
        if (far < c.near) c = {far,c.near,float(g&4095u)/4095.f,float(g>>12u&4095u)/4095.f}; else c.next = min(c.next,far);
    }
    c.near = sqrt(c.near); c.next = sqrt(c.next); return c;
}

// CORE_FOLDS
// Lines across the way a face is squeezed: waves laid at random places, each turned as the skin there is.
inline float2 foldAt(float2 at) {
    float2 c = clamp(float2(abs(at.x)*(28.f/9.5f),(7.5f-at.y)*(56.f/19.f))-.5f,0.f,float2(26.99f,54.99f)); int2 k = int2(c); c -= float2(k);
    float2 q[4]; for (int i=0; i<4; ++i) { ushort v = FOLDS[(k.y+(i>>1))*28+k.x+(i&1)]; q[i] = float2(as_type<char2>(v))/127.f; }
    return mix(mix(q[0],q[1],c.x),mix(q[2],q[3],c.x),c.y)*float2(1.f,at.x<0.f ? -1.f : 1.f);
}
inline float foldLines(float2 at, float2 way, float gap, uint salt) {
    float2 sum = 0.f, low = floor(at/gap-.5f);
    for (int i=0; i<16; ++i) {
        const float2 k = low+float2(i&3,i>>2)-1.f; uint h = uint(int(k.x))*73856093u^uint(int(k.y))*19349663u^salt*83492791u;
        h ^= h>>15u; h *= 2246822519u; h ^= h>>13u; h *= 3266489917u; h ^= h>>16u;
        const float2 c = (k+float2(h&1023u,h>>10u&1023u)/1023.f)*gap, t = foldAt(c), d = at-c;
        const float turn = .5f*atan2(t.y,t.x)+.5f*(float(h>>20u&1023u)/1023.f-.5f);
        float2 q = float2(cos(turn),sin(turn)); q *= dot(q,way)<0.f ? -1.f : 1.f;
        const float a = 6.2831853f/gap*(dot(d,q)+dot(c,way)); sum += exp(-dot(d,d)/(.62f*gap*gap))*float2(cos(a),sin(a));
    }
    return smoothstep(.55f,1.f,sum.x*rsqrt(max(1e-9f,dot(sum,sum))));
}

// Skin. Light enters at one place and leaves at another, red the furthest.
WHOLE inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
#if !ASHEN_PATHS
    if (oralFinish(in.finish,9.f)) {
        float crown = (-in.finish.z-9.41f)/.07f;
        base = oralColor(base,crown,in.finish.y);
        float3 light = base*fill;
        float spread = coreEmitter(p,view).spread;
        const int looks = view.shutter.w>2.f || (view.room.x==0.f && view.lamp.w==0.f) ? 1 : 4;
        for (int k=0;k<looks;++k) {
            float4 dice = lampDice(in.position.xy,k,looks,view);
#if ASHEN_RT
            Arrival a = arriving(p,n,.4f,dice,view,sceneAS,mesh);
#else
            Arrival a = arriving(p,n,.4f,dice,view); a.light *= emitter;
#endif
            light += a.light*oralLight(base,crown,in.finish.y,n,v,a.direction,spread)/float(looks);
        }
        return light;
    }
#endif
    // What this place is like, and the whole numbers that hold for the whole body. told() in clay.py packs them.
    const uint2 whole = uint2(max(in.finish.xy,0.f)*.25f); const float2 place = in.finish.xy-4.f*float2(whole);
    const float tone = -in.finish.z-9.f, wet = smoothstep(.14f,.31f,tone), sun = saturate(-tone*2.4f);
    // A tear has a smooth surface. Only wet skin down at the mouth has lip furrows.
    const bool lid = in.rest.x > 5.f && abs(in.rest.z) < .028f && tone > 0.f;
    const float tear = lid ? smoothstep(.015f,.25f,tone) : 0.f;
    const float beard = lid ? 0.f : smoothstep(0.f,.11f,tone)*(1.f-smoothstep(.11f,.17f,tone));
    const float open = (place.x < 1.95f && whole.x < 4096u ? place.x : .35f)*(.49f+2.35f*sun), lined = place.y+.29f*sun+.48f*wet, oily = float(whole.x&15u)*(2.f/15.f), size = float(whole.x>>4u&15u)*(2.f/15.f), freckled = float(whole.x>>8u&15u)/15.f, old = float(whole.y&15u)/15.f;
    const float3 home = in.rest*1000.f, own = float3(dot(home,float3(.36f,.48f,-.8f)),dot(home,float3(-.8f,.6f,0.f)),dot(home,float3(.48f,.64f,.6f)))+float(whole.y>>4u)*float3(37.7f,91.3f,53.9f);   // millimetres on the body at rest, and nobody has the marks of another
    const float foot = max(length(dfdx(home)),length(dfdy(home)))/min(2.f,sqrt(max(1.f,view.shutter.w)));
    // Pores, the net of furrows between them and the creases that movement leaves. Each goes before it is too small to see.
    const float fine = 1.f-smoothstep(.07f,.34f,foot), mid = 1.f-smoothstep(.22f,.9f,foot), broad = 1.f-smoothstep(.8f,3.f,foot);
    float height = 0.f, pit = 0.f, crease = 0.f, net_ = 0.f; const float dry = 1.f-wet;
    if (mid > 0.f) {
        float3 bend = float3(coreGrain(home*.45f),coreGrain(home*.45f+31.f),coreGrain(home*.45f+67.f))-.5f;
        if (fine > 0.f) {
            SkinCell net = skinCell((home+bend*.5f)*2.3f+bend.zxy*.6f); float furrow = 1.f-smoothstep(.0f,.52f,net.next-net.near); net_ = furrow-.4f;
            SkinCell hole = skinCell(own*1.32f+bend*.35f); float wide = (.10f+.20f*hole.dice)*(.55f+.65f*open)*size*1.32f;
            pit = (1.f-smoothstep(wide*.25f,wide,hole.near))*smoothstep(.02f,.30f,open*(.55f+hole.dice));
            height -= fine*dry*(.017f*(1.f+.9f*old)*furrow+.060f*min(open*size,1.6f)*(.4f+.6f*hole.dice)*pit); height += fine*dry*.007f*(coreGrain(home*7.f)-.5f);
        }
        float3 way = home*float3(.13f,.13f,1.05f)+bend*float3(.7f,.7f,1.5f); float a = 1.f-abs(2.f*coreGrain(way)-1.f), b = 1.f-abs(2.f*coreGrain(way*2.3f+19.f)-1.f); a *= a; a *= a; b *= b; b *= b;
        crease = dry*lined*(a*a*(.35f+1.1f*old)+.45f*b*b*(.5f+old)); height -= mid*.060f*crease;
        if (lined > .8f) { float d = 1.f-abs(2.f*coreGrain(way*.42f+43.f)-1.f); d *= d; d *= d*d; d *= dry*smoothstep(.8f,1.25f,lined); crease = max(crease,d); height -= .16f*d*(1.f+old); }          // folds over a joint
        if (wet > 0.f && !lid) {                                                 // lips crease from the mouth outward
            float3 up = home*float3(1.15f,.25f,.16f)+bend*.55f; float c = 1.f-abs(2.f*coreGrain(up)-1.f), d = 1.f-abs(2.f*coreGrain(up*float3(2.4f,2.f,2.2f)+7.f)-1.f); c *= c*c; d *= d*d;
            crease = max(crease,wet*lined*c); height -= wet*lined*(mid*.085f*c*(1.f+.5f*old)+fine*.030f*d);
        }
    }
    float folded = 0.f;
    if (in.rest.x > 5.f && in.rest.z > -.115f && broad > 0.f) {
        // A face keeps the lines of what it did most, and shows more of them while it does it.
        const float3 skull = home*.1f-float3(1000.f,0.f,0.f); const float2 at = float2(atan2(skull.x,-skull.y)*7.5f,skull.z), t = foldAt(at);
        const float hard = length(t)*smoothstep(-11.5f,-9.5f,skull.z);
        if (hard > .02f && skull.y < 2.f) {
            const float turn = .5f*atan2(t.y,t.x); const float2 way = float2(cos(turn),sin(turn)), flat = normalize(float2(-skull.y,skull.x));
            const float3 to = float3(flat*way.x,way.y), over = float3(-flat*way.y,way.x), rx = dfdx(in.rest), ry = dfdy(in.rest), px = dfdx(p), py = dfdy(p);
            const float xx = dot(rx,rx), xy = dot(rx,ry), yy = dot(ry,ry), whole_ = 1.f/max(1e-20f,xx*yy-xy*xy);
            float2 a = float2(dot(rx,to),dot(ry,to)), b = float2(dot(rx,over),dot(ry,over)); a = float2(yy*a.x-xy*a.y,xx*a.y-xy*a.x)*whole_; b = float2(yy*b.x-xy*b.y,xx*b.y-xy*b.x)*whole_;
            const float now = saturate(1.f-length(px*a.x+py*a.y)/max(1e-6f,length(px*b.x+py*b.y))-.06f);
            const float much = dry*saturate(hard*(1.7f*old*old+.03f)+1.3f*now*hard*(.5f+old));
            const uint own_ = whole.y>>4u;
            const float torn = coreGrain(own*.07f+71.f), thinned = coreGrain(own*.16f+83.f); // no line runs even from end to end
            folded = much*(1.1f*smoothstep(.22f,.62f,torn)*foldLines(at,way,1.05f,own_)+.42f*mid*smoothstep(.34f,.74f,thinned)*foldLines(at,way,.42f,own_+99u));
            height -= broad*.62f*folded;
        }
    }
    // The vertex colour already includes the average beard. Resolve the shafts only in close-up.
    if (beard*mid > 0.f) {
        float3 q = home*float3(1.f,1.f,.22f);
        float stalk = smoothstep(.62f,.93f,coreGrain(q*5.1f+coreGrain(home*.91f)));
        float tuft = coreGrain(q*.86f)-.5f;
        float contrast = beard*(fine*fine*(stalk-.06f)+mid*.27f*tuft);
        height += .085f*contrast;
        base *= exp(-contrast*float3(.92f,.78f,.67f));
    }
    if (broad > 0.f) height += broad*dry*(.04f+.055f*old)*(coreGrain(home*.42f)-.5f);
    height *= .001f;
    const float hue = max(base.r,1e-3f), pale = smoothstep(.06f,.45f,hue), show = 1.f+.5f*pale;   // light that wanders under pale skin softens its relief
    float3 nd = bumped(n,p,height*.8f*show), ns = bumped(n,p,height*1.35f*show);
    nd = mix(nd,n,tear);
    ns = mix(ns,n,tear);
    // Colour comes from blood below and from melanin above it, each in its own patches.
    float slow = coreGrain(own*.13f)-.5f, blotch = coreGrain(own*.42f+11.f)-.5f, dust = coreGrain(own*1.25f+23.f)-.5f;
    float blood = (.16f*slow+.22f*blotch*(1.f-smoothstep(1.f,4.f,foot))+.16f*dust*mid)*(.35f+.65f*pale)*(1.f+.2f*old), ink = .10f*(coreGrain(own*.21f+41.f)-.5f)*(1.f+.4f*old)+.07f*dust*mid;
    ink += .30f*folded; blood += .10f*folded;
    ink += dry*(.19f*pit*fine+.05f*fine*net_+.10f*mid*crease*(.4f+old)); blood += .22f*wet*mid*crease+.10f*pit*fine;
    const float marks = 1.f-smoothstep(.9f,3.2f,foot);
    if (marks*dry > 0.f) {
        float ragged = .55f*(coreGrain(own*1.9f+5.f)-.5f);
        if (freckled > 0.f) for (int k=0; k<2; ++k) {
            const float per = k ? .62f : .33f; SkinCell s = skinCell(own*per+float(k)*17.f); float chance = freckled*(.08f+1.3f*sun*sun)*(.6f+1.1f*coreGrain(own*.09f+3.f)), wide = (.15f+.34f*s.dice*s.dice)*(.8f+.4f*freckled);
            ink += marks*(s.other < chance ? 1.f : 0.f)*(.22f+.62f*fract(s.dice*7.f))*(1.f-smoothstep(.30f,1.f,(s.near+ragged*.30f)/wide))*(.45f+.55f*pale);
        }
        if (old > .3f) { float smear = coreGrain(own*.55f+13.f)-.5f; SkinCell s = skinCell(own*.115f+29.f); ink += marks*(s.other < (old-.3f)*1.0f*sun ? 1.f : 0.f)*(.10f+.24f*fract(s.dice*5.f))*(1.f-smoothstep(.55f,1.f,(s.near+ragged*.14f+smear*.26f)/(.08f+.36f*s.dice*s.dice))); }
        { SkinCell s = skinCell(own*.055f+53.f); ink += marks*(s.other < .05f+.06f*sun ? 1.f : 0.f)*(.5f+.7f*s.dice)*(1.f-smoothstep(.6f,1.f,(s.near+ragged*.02f)/(.035f+.035f*s.dice))); }      // a mole here and there
    }
    base *= exp(-blood*float3(.10f,.74f,.60f)-ink*float3(.46f,.76f,1.f));
#if ASHEN_PATHS
    base *= 1.f-.35f*smoothstep(1.95f,3.75f,place.x);
    {   // The way it faces, as long as it is rough: one of its two shines in each sample, dry skin or the oil and wet on it.
        const float oil = saturate((.055f+.71f*saturate(open*1.1f)+.16f*coreGrain(own*.06f+61.f))*oily*(.35f+1.15f*coreGrain(own*.8f+71.f))*(1.f-.7f*pit*fine));
        const bool slick = coreShuffle(in.position.xy+31.f,view.shutter.z) < mix(oil/(.64f+oil),.4f,wet);
        const float wide = slick ? mix(.145f+.09f*(1.f-fine)+.06f*coreGrain(own*.3f+83.f),.10f,wet) : mix(.38f,.26f,wet);
        return bumped(n,p,height*1.35f*show)*mix(sqrt(wide+.08f*(1.f-fine)),.95f,smoothstep(1.95f,3.75f,place.x));
    }
#endif
    const int looks = ASHEN_SOLAR && !ASHEN_RT ? 1 : view.shutter.w > 8.f ? 2 : view.shutter.w > 2.f ? 5 : 12; const float at = view.shutter.z*float(looks);
    const float3 depth = epidermis(hue);
    const float exitPath = skinPath(dot(nd,v));
    const float3 deep = float3(.00115f,.00047f,.00027f);
    const float far = 1.f-fine;                                          // pores too small to see still spread the shine
    float3 scattered = float3(0), shine = float3(0); const float nv = max(dot(n,v),.02f);
    // Oil gathers where pores are open and lies in patches. The down of a face catches light that grazes it.
    const float film = saturate((.055f+.71f*saturate(open*1.1f)+.16f*coreGrain(own*.06f+61.f))*oily*(.35f+1.15f*coreGrain(own*.8f+71.f))*(1.f-.7f*pit*fine)), gloss = .145f+.09f*far+.06f*coreGrain(own*.3f+83.f);
    const float hairs = coreGrain(home*float3(6.5f,6.5f,.45f)), down = .075f*dry*pow(1.f-nv,2.8f)*mix(.7f,.35f+.8f*smoothstep(.35f,.85f,hairs),fine);
    for (int k=0; k<looks; ++k) {
        float4 dice = lampDice(in.position.xy,k,looks,view), other = fract(lifeDice(in.position.yx+97.f,0.f)+(at+float(k))*float4(.6649f,.6127f,.5647f,.5204f));
#if ASHEN_RT
        int c = min(2,int(other.x*3.f)); float d = deep[c]*(other.y < .25f ? 1.f : 3.f), r = min(-d*log(max(1e-4f,1.f-other.z)),.022f), turn = 6.2831853f*other.w;
        float3 t = brushAxis(n), b = cross(n,t), q = p, m = nd; float up = max(r,.0015f);
        float3 share = .25f*exp(-r/deep)/deep+.75f*exp(-r/(3.f*deep))/(3.f*deep); share /= max(dot(share,float3(1.f/3.f)),1e-9f);
        // Integrate each colour over its ring. A flat, evenly lit cheek keeps exactly its colour.
        if (dice.w<0.f) {
            float width = -dice.w/(view.shutter.w*looks);
            float lo = max(0.f,fract(dice.z)-.5f*width), hi = min(1.f,lo+width);
            float3 rate = .002f/deep;
            share = (.25f*(pow(float3(1.f-lo),rate)-pow(float3(1.f-hi),rate))+
                     .75f*(pow(float3(1.f-lo),rate/3.f)-pow(float3(1.f-hi),rate/3.f)))/width;
            r = -.002f*log(1.f-fract(dice.z));
            up = max(r,.0015f);
        }
        ray probe; probe.origin = p+(cos(turn)*t+sin(turn)*b)*r+n*up; probe.direction = -n; probe.min_distance = 0.f; probe.max_distance = 2.5f*up;
        auto hit = coreMeet(probe,sceneAS);
        if (r > .0004f && hit.type != intersection_type::none) {
            const device CoreObject &o = mesh[hit.geometry_id];
            if (o.surface) { CoreHit s = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord); float kind = s.finish.z; if (kind < -8.5f && kind > -9.5f && s.finish.x >= 0.f) { q = probe.origin-n*hit.distance; m = s.normal; if (dot(m,n) < 0.f) m = -m; } }
        }
        if (!ASHEN_DAY || (dice.w<0.f && dice.z<1.f)) {
            Arrival a = arriving(q,m,.0f,dice,view,sceneAS,mesh);
            float nl = saturate(dot(m,a.direction));
            scattered += share*a.light*nl*underSkin(depth,exitPath,nl);
        }
        // Thin places glow when the light stands behind them.
        Arrival l = coming(p,-n,.3f,dice,view); float behind = -dot(n,l.direction);
        if (behind > 0.f) {
            ray in_; in_.origin = p-n*.0003f; in_.direction = l.direction; in_.min_distance = 0.f; in_.max_distance = .02f; auto out = coreMeet(in_,sceneAS);
            if (out.type != intersection_type::none) {
                float dd = -out.distance*out.distance*1e6f; float3 through = float3(.233f,.455f,.649f)*exp(dd/.0064f)+float3(.1f,.336f,.344f)*exp(dd/.0484f)+float3(.118f,.198f,0)*exp(dd/.187f)+float3(.113f,.007f,.007f)*exp(dd/.567f)+float3(.358f,.004f,0)*exp(dd/1.99f)+float3(.078f,0,0)*exp(dd/7.41f);
                through += float3(.17f,.023f,.006f)*exp(dd/34.f);
                scattered += through*l.light*underSkin(depth,exitPath,behind)*saturate(.3f+behind)*emitterRay(in_.origin+l.direction*(out.distance+.0006f),l.target,sceneAS,mesh);
            }
        }
        Arrival s = arriving(p,ns,.0f,dice.yxzw,view,sceneAS,mesh);
#else
        Arrival s = arriving(p,ns,.4f,dice,view); float3 soft = float3(.36f,.20f,.14f);
        float facing = dot(nd,s.direction);
        scattered += s.light*saturate((facing+soft)/(1.f+soft))/(1.f+soft)*emitter*underSkin(depth,exitPath,facing);
        s.light *= emitter;
#endif
        float nl = saturate(dot(ns,s.direction)); if (nl <= 0.f) continue;
        float3 h = normalize(v+s.direction); float nh = saturate(dot(ns,h)), f0 = mix(.028f,waterF0,wet);
        float f = f0+(1.f-f0)*pow(1.f-saturate(dot(v,h)),5.f);
        shine += s.light*nl*f*mix((.58f+.12f*sun)*lobe(nh,nv,nl,.38f+.08f*far)+film*lobe(nh,nv,nl,gloss+.04f*(1.f-sun)),lobe(nh,nv,nl,.10f+.08f*far)*.34f+.5f*lobe(nh,nv,nl,.26f),wet);
        shine += s.light*nl*down*(.4f+.6f*pow(saturate(1.f-dot(v,-s.direction)*-.5f-.5f),2.f));
    }
    const float covered = smoothstep(1.95f,3.75f,place.x);                            // under hair little light comes in and none shines back
    base *= 1.f-.35f*covered; shine *= 1.f-.9f*covered;
    float3 veil = exp(-depth*exitPath);
    float3 all = base*(fill*veil+scattered/float(looks))+shine/float(looks);
    base *= veil; // diffuse return from the room
    if (tear > 0.f) {
        float3 room = mix(view.horizonAndFog.rgb,view.zenithAndTime.rgb,saturate(reflect(-v,n).z));
        all += tear*waterReturn(nv)*(room+fill);
    }
#if ASHEN_RT
    float4 dice = lifeDice(in.position.xy+7.f,view.shutter.z); float a = 6.2831853f*dice.x, r = (mix(.36f,.15f,wet)+.10f*far)*sqrt(dice.y);
    float3 t = brushAxis(ns), b = cross(ns,t), m = normalize(ns+r*(cos(a)*t+sin(a)*b)), dir = reflect(-v,m);
#if ASHEN_TRACE
    if (dot(dir,n) > 0.f) all += mix(.028f+.60f*pow(1.f-saturate(dot(m,v)),5.f),waterReturn(dot(m,v)),wet)*traceLight(p+n*.0008f,dir,sceneAS,mesh,view,shadow,false,dice.z);
#endif
#endif
    return all;
}
#endif

#if ASHEN_LIFE == 2
// An eye. finish.xy is across and up from its middle, in widths of the iris.
WHOLE inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    float2 uv = in.finish.xy, ux = dfdx(uv), uy = dfdy(uv); float foot = max(length(ux),length(uy))/sqrt(max(1.f,view.shutter.w)), out = length(uv);
    float3 F = in.forward, X = in.across, Z = in.handed*cross(F,X);
    float2 at = uv;
    if (out<1.10f) {
        float3 dome = cornea(uv);
        float3 cap = normalize(X*dome.x+Z*dome.y+F*dome.z);
        n = normalize(mix(cap,n,smoothstep(.90f,1.10f,out)));
        at = irisPoint(uv,float3(dot(v,X),dot(v,Z),dot(v,F)));
    }
    float r = length(at), w = clamp(foot,.012f,.3f), sharp = 1.f-smoothstep(.03f,.2f,foot); float2 dir = at/max(r,1e-4f);
    CoreEmitter key = coreEmitter(p,view);
    float pupil = .48f-.19f*smoothstep(.2f,3.5f,dot(fill+key.energy,float3(.3f,.59f,.11f))), ring = .50f+.05f*(coreGrain(float3(dir*3.f,2.f))-.5f);
    float strands = .5f*coreGrain(float3(dir*13.f,r*1.7f))+.3f*coreGrain(float3(dir*29.f,r*2.3f+5.f))+.2f*coreGrain(float3(dir*61.f,r*3.1f+9.f));
    float3 iris = base*(1.f+sharp*1.45f*(strands-.5f)); iris *= mix(1.18f,.92f,smoothstep(ring-.05f,ring+.06f,r));
    iris = mix(iris,iris*float3(1.4f,.95f,.55f)+float3(.006f,.0025f,0),.5f*(1.f-smoothstep(ring-.10f,ring+.10f,r)));
    iris *= 1.f+sharp*.35f*smoothstep(.62f,.8f,coreGrain(float3(at*7.f,19.f)))*(1.f-smoothstep(.75f,.9f,r)); iris *= 1.f-.86f*smoothstep(.76f,1.0f,max(r,out));
    iris = mix(float3(.0015f),iris,smoothstep(pupil-.5f*w-.015f,pupil+.5f*w+.02f,r));
    float veins = smoothstep(.80f,1.f,1.f-abs(coreGrain(float3(uv*float2(1.1f,3.2f)+2.f*coreGrain(float3(uv*1.3f,3.f)),7.f))-.5f)*5.f)*smoothstep(1.25f,2.f,out)*sharp;
    float3 white = mix(float3(.59f,.54f,.50f),float3(.60f,.37f,.31f),smoothstep(1.45f,2.15f,abs(uv.x))*.75f); white = mix(white,float3(.60f,.24f,.20f),.33f*veins); white *= mix(float3(.80f,.86f,.95f),float3(1),smoothstep(.98f,1.25f,out));
    float edge = smoothstep(.93f-w*.5f,1.05f+w*.5f,out); base = mix(iris,white,edge);
#if ASHEN_PATHS
    return n*.06f;
#endif
    // The lids and lashes keep most of the light off the top of an eye and out of its corners.
    float lidded = 1.f-.74f*smoothstep(-.15f,.62f,uv.y), corner = 1.f-.5f*smoothstep(1.05f,2.2f,abs(uv.x)); base *= mix(mix(1.f,lidded,.75f),.62f*lidded*corner,edge);
    // What light an eye gets without the sun has mostly touched skin on its way.
    fill = mix(fill,dot(fill,float3(.3f,.59f,.11f))*float3(1.10f,.97f,.90f),.62f);
    if (in.finish.z < -10.1f) base *= .89f-.40f*smoothstep(-.6f,.4f,uv.y);
    const int looks = (ASHEN_SOLAR && (!ASHEN_RT || (view.room.x==0.f && view.lamp.w==0.f))) || view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 4 : 12;
    float3 all = base*fill*mix(.85f,1.f,edge); float3 bowl = normalize(F-.42f*(X*at.x+Z*at.y));
    for (int j=0; j<looks; ++j) {
        float4 dice = lampDice(in.position.xy,j,looks,view);
#if ASHEN_RT
        Arrival s = arriving(p,n,.3f,dice,view,sceneAS,mesh);
#else
        Arrival s = arriving(p,n,.3f,dice,view); s.light *= emitter;
#endif
        float3 soft = float3(.30f,.20f,.15f); float3 onWhite = saturate((dot(n,s.direction)+soft)/(1.f+soft))/(1.f+soft); float onIris = saturate(dot(bowl,s.direction))*1.15f;
        if (edge<1.f) {
            float3 source = float3(dot(s.direction,X),dot(s.direction,Z),dot(s.direction,F));
            onIris += sharp*irisLight(at,source,w+key.spread)*smoothstep(-.05f,.28f,source.z);
        }
        all += base*s.light*mix(float3(onIris),onWhite,edge)/float(looks);
    }
#if ASHEN_RT
    // A wet mirror: it shows the lights and the room.
    float3 m = edge > .5f ? bumped(n,p,.00005f*coreGrain(float3(uv*3.f,71.f))) : n, back = reflect(-v,m); float f = .025f+.975f*pow(1.f-saturate(dot(m,v)),5.f);
#if ASHEN_TRACE
    if (dot(back,n) > 0.f) all += f*traceLight(p+n*.0002f,back,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,view.shutter.z),4);
#endif
    for (int i=0; i<int(view.room.x); ++i) {
        CoreLamp lamp = view.lamps[i]; float far2; float3 q = lampPoint(lamp,p,.5f,.5f,far2)-p; float d2 = dot(q,q), along = dot(q,back), off = length(q-back*along);
        if (along > 0.f && off < lamp.from.w) all += f*lamp.energy.rgb/max(1e-4f,lamp.from.w*lamp.from.w)*(1.f-smoothstep(.8f,1.f,off/lamp.from.w))*emitterRay(p+n*.0002f,p+q,sceneAS,mesh);
    }
#else
    all += emitter*key.energy*.025f*lobe(saturate(dot(n,normalize(v+key.direction))),max(dot(n,v),.02f),max(dot(n,key.direction),.02f),.05f)*saturate(dot(n,key.direction));
#endif
    float spot = .048f+.4f*key.spread, blur = spot*spot+.45f*w*w;
    all += .58f*key.energy*(spot*spot/blur)*exp((saturate(dot(n,normalize(.59f*key.direction+v)))-1.f)*3.f/blur)*lidded;
    return in.finish.z < -10.1f ? all/(1.f+all*smoothstep(.025f,.26f,foot)*3.f) : all;
}
#endif

#if ASHEN_LIFE == 3
// Hair: a bright glint off the strand, light through it and a coloured second glint from inside.
inline float bellCurve(float b, float x) { return exp(-.5f*x*x/(b*b))/(2.5066f*b); }
inline float glance(float c) { return .0465f+.9535f*pow(1.f-c,5.f); }
WHOLE inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    const bool body = in.finish.z < -12.2f;                                         // and not a lock that lies on it
    const bool combed = in.finish.z < -11.42f;                                      // on somebody made by numbers, not on a sculpture
    float wet = saturate((-in.finish.z-(body ? 12.45f : 11.45f))/.35f);
    float3 T = normalize(in.normal), start = p, N = float3(0.f);
    // The body of the hair shows overlapping locks along the way it lies, and every piece the fibres in it.
    {
        const float3 px = dfdx(p), py = dfdy(p), rx = dfdx(in.local), ry = dfdy(in.local);
        const float foot = max(length(rx),length(ry))/sqrt(max(1.f,view.shutter.w));
        if (body) {
            const float a = dot(px,px), b = dot(px,py), c = dot(py,py), u = dot(T,px), w = dot(T,py), det = max(a*c-b*b,1e-30f);
            const float3 lie = normalize(rx*((c*u-b*w)/det)+ry*((a*w-b*u)/det)+1e-9f), up = normalize(cross(rx,ry)+1e-20f), side = cross(up,lie);
            // Its own shape is that of a head, which is smoother than its triangles.
            const float3 away = normalize(in.local-float3(0.f,.012f,clamp(in.local.z,1.45f,1.61f)));
            const float ru = dot(away,rx), rw = dot(away,ry), ra = dot(rx,rx), rb = dot(rx,ry), rc = dot(ry,ry), rd = max(ra*rc-rb*rb,1e-30f);
            float3 out = normalize(cross(px,py)+1e-20f); if (dot(out,v) < 0.f) out = -out;
            N = normalize(px*((rc*ru-rb*rw)/rd)+py*((ra*rw-rb*ru)/rd)+out*(abs(dot(away,up))+.35f)); start += out*(.004f+.014f*lifeDice(in.position.xy+3.f,view.shutter.z).z);
            const float size = .016f; const float3 q = in.local/size, low = floor(q-.5f);
            // Streaks run along the lie. Each cell brings its own and they melt into one another.
            const float3 wide = smoothstep(float3(.10f,.25f,.6f),float3(.4f,1.f,2.4f),float3(foot*1000.f));
            float streak = 0.f, turned = 0.f, all_ = 0.f;
            for (uint i=0u; i<8u; ++i) {
                const float3 cell = low+float3(i&1u,i>>1u&1u,i>>2u); uint3 k = uint3(int3(cell)); uint h = k.x*73856093u^k.y*19349663u^k.z*83492791u;
                h ^= h>>15u; h *= 2246822519u; h ^= h>>13u;
                const float3 from = q-cell-.5f, die = float3(h&1023u,h>>10u&1023u,h>>20u&1023u)/1023.f;
                const float3 near_ = saturate(1.f-abs(from)); const float share = near_.x*near_.y*near_.z;
                const float x = dot(from,side)+.12f*(die.x-.5f)*dot(from,lie);
                const float lock = sin(x*7.f+die.y*6.28f);
                streak += share*((1.f-wide.z)*.34f*lock+(1.f-wide.y)*.3f*sin(x*19.f+die.z*6.28f+lock)+(1.f-wide.x)*.3f*sin(x*47.f+die.x*6.28f+2.f*lock));
                turned += share*(.35f*lock+.65f*sin(x*19.f+die.z*6.28f+lock)*(1.f-wide.y)); all_ += share*share;
            }
            const float even = rsqrt(max(all_,.05f));             // melting makes them fainter where many meet
            base *= max(.25f,1.f+streak*even);
            T = normalize(T+.16f*turned*even*normalize(cross(T,v)+1e-6f));
        } else if (combed) {
            const float x = in.finish.y*1000.f, y = dot(in.local,float3(9.f)), fine = 1.f-smoothstep(.05f,.2f,foot*1000.f), broad = 1.f-smoothstep(.4f,1.6f,foot*1000.f);
            base *= 1.f+fine*.9f*(coreGrain(float3(x*4.5f,y,31.f))-.5f)+broad*.8f*(coreGrain(float3(x*.9f,y*.5f,5.f))-.5f);
        }
    }
    float rough = (body ? .5f : combed ? .38f : .34f)-.106f*wet, shift = .045f; const float3 B = float3(rough*rough,rough*rough*.5f,rough*rough*2.f)+.02f;
    float3 c = clamp(base,float3(.002f),float3(.96f)), all = c*fill*.55f; float sv = dot(T,v); float3 facing = normalize(v-T*sv);
    const int looks = (ASHEN_SOLAR && (!ASHEN_RT || (view.room.x==0.f && view.lamp.w==0.f))) || view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 3 : 8;
    for (int k=0; k<looks; ++k) {
        float4 dice = lampDice(in.position.xy,k,looks,view);
#if ASHEN_RT
        Arrival a = arriving(start,facing,2.f,dice,view,sceneAS,mesh);
#else
        Arrival a = arriving(start,facing,2.f,dice,view); a.light *= mix(.25f*smoothstep(-.5f,0.f,dot(v,a.direction)),1.f,emitter); // little of what a lock lets through goes straight on
#endif
        if (body) a.light *= saturate((dot(N,a.direction)+.4f)/1.2f);
        float3 l = a.direction; float sl = dot(T,l), vl = dot(v,l), cd = cos(.5f*abs(asin(clamp(sv,-1.f,1.f))-asin(clamp(sl,-1.f,1.f))));
        float3 lp = l-sl*T, vp = v-sv*T; float cp = dot(lp,vp)*rsqrt(dot(lp,lp)*dot(vp,vp)+1e-4f), ch = sqrt(saturate(.5f+.5f*cp)), m = sl+sv;
        // Reflection at the cuticle is white. Only the paths through the fibre take its dye.
        float3 s = float3(bellCurve(B.x*1.414f*ch+.01f,m+2.f*shift)*(body ? .1f : combed ? .11f : .18f)*ch*glance(sqrt(saturate(.5f+.5f*vl))));
        float n1 = 1.19f/cd+.36f*cd, ia = 1.f/n1, h = ch*(1.f+ia*(.6f-.8f*cp)), f = glance(cd*sqrt(saturate(1.f-h*h)));
        s += bellCurve(B.y,m-shift)*exp(-3.65f*cp-3.98f)*(1.f-f)*(1.f-f)*pow(c,float3(.5f*sqrt(saturate(1.f-h*h*ia*ia))/cd));
        f = glance(cd*.5f); s += bellCurve(B.z,m-4.f*shift)*exp(17.f*cp-16.78f)*(1.f-f)*(1.f-f)*f*pow(c,float3(.8f/cd));
        s += .32f*sqrt(c)*c/max(.05f,sqrt(dot(c,float3(.3f,.59f,.11f))))*saturate((dot(facing,l)+1.f)*.25f);   // what bounces on between strands
        if (in.finish.z < -11.2f) {
            float shine = combed ? .03f+.15f*wet : .012f;
            s /= 1.f+s/(shine+(combed ? .26f : .12f)*sqrt(c));
        }
        all += s*a.light*3.1416f/float(looks);
    }
    return all;
}
#endif

#if ASHEN_LIFE == 5
// A coat read from one field over the body. Skin carries in finish how hair lies at rest times its length in
// metres, z's fraction holding the third part, and the whole of z how broad a piece is: 13 a thread of fur to
// 18 a scale. Near, the skin shows overlapping tufts, feathers or scales along the lie with darker partings
// between, far off their mean, and the sheen follows the lie at every distance. A strand (19) is lit the same way.
// Horn (21) holds in the lie the way it grew and, as its length, how far from the root: layers along the growth
// with rings across it, dull at the root and polished at the tip, and light gets a little way in.
WHOLE inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    const bool strand = abs(in.finish.z+19.f) < .5f;
    const int level = strand ? 0 : int(round(-in.finish.z))-13;
    const bool horn = level == 8;
    float worn = 0.f;
    const float broad = float(level)*.2f;
    float3 T = strand ? normalize(in.rest) : float3(0), m = n;
    float L = strand ? .02f : 0.f;
    const float3 px = dfdx(p), py = dfdy(p), rx = dfdx(in.rest), ry = dfdy(in.rest);
    if (!strand) {
        const float3 lie = float3(in.finish.xy,(in.finish.z+13.f+float(level))*2.5f);
        L = length(lie);
        if (horn) {
            const float3 d = lie/max(L,1e-6f);
            const float fade = 1.f-smoothstep(.0008f,.003f,length(fwidth(in.rest)));
            worn = saturate((L-.002f)/.006f); L = 0.f;
            base *= 1.f+fade*(.5f*(coreGrain((in.rest-d*(dot(in.rest,d)*.95f))*650.f)-.5f)+.3f*(coreGrain(d*(dot(in.rest,d)*380.f))-.5f)+.34f*(coreGrain(d*(dot(in.rest,d)*120.f))-.5f));
        } else if (L > 1e-4f) {
            const float3 d = lie/L;
            // The lie at rest, taken to where the skin is now by how both run over the screen.
            const float a = dot(rx,rx), b = dot(rx,ry), c = dot(ry,ry), u = dot(d,rx), w = dot(d,ry), det = max(a*c-b*b,1e-30f);
            T = px*((c*u-b*w)/det)+py*((a*w-b*u)/det);
            T = T-n*dot(T,n); T = length(T) > 1e-6f ? normalize(T) : brushAxis(n);
            const float size = clamp(L*(.22f+.3f*broad),.0016f,.04f), foot = max(length(rx),length(ry))/sqrt(max(1.f,view.shutter.w));
            const float shown = 1.f-smoothstep(.22f,.75f,foot/size);
            if (shown > 0.f) {
                const float3 q = in.rest/size, low = floor(q-.5f);
                const float3 aside = normalize(cross(d,float3(.34f,.53f,.78f))), other = cross(d,aside);
                float best = -9.f, t = 0.f, off = 0.f, dice = .5f;
                float2 in_ = 0.f;
                for (uint i=0u; i<8u; ++i) {
                    const float3 cell = low+float3(i&1u,i>>1u&1u,i>>2u); uint3 k = uint3(int3(cell)); uint h = k.x*73856093u^k.y*19349663u^k.z*83492791u;
                    h ^= h>>15u; h *= 2246822519u; h ^= h>>13u;
                    const float3 from = q-cell-.5f-(float3(h&1023u,h>>10u&1023u,h>>20u&1023u)/1023.f-.5f)*.8f;
                    const float along = dot(from,d);
                    if (along < -.45f || along > 1.3f || along <= best) continue;
                    const float s = (along+.45f)/1.75f, wide = (.34f+.42f*broad)*sqrt(max(0.f,1.f-(2.f*s-1.f)*(2.f*s-1.f)*.85f));
                    const float2 side = float2(dot(from,aside),dot(from,other));
                    if (dot(side,side) >= wide*wide) continue;
                    best = along; t = s; off = dot(cross(d,from),n)/max(wide,1e-3f); in_ = side; dice = float(h>>7u&1023u)/1023.f;
                }
                const float tip = t*t*(3.f-2.f*t);
                const float tone = best > -9.f ? mix(.68f,1.2f,tip)*(1.f+(dice-.5f)*.34f)*(1.f-.2f*min(off*off,1.f)) : .62f;
                base *= 1.f+shown*(tone-.93f)*(1.f-.3f*broad);
                // Fine hairs inside each tuft, or the ribs of a feather, where a dot is small enough.
                const float fine = (1.f-smoothstep(.0004f,.0011f,foot))*(1.f-smoothstep(.55f,.8f,broad));
                if (fine > 0.f) base *= 1.f+fine*(coreGrain(float3(in_*size/.0009f,best*1.3f)+dice*31.f)-.5f)*.55f;
                m = normalize(n+normalize(cross(n,T)+1e-6f)*off*.3f*shown*(1.f+broad)-T*(t-.6f)*(.22f+.3f*broad)*shown);
            }
            // No coat is one colour: it shades in patches a hand wide, and a short one runs in streaks along the lie.
            const float streak = (1.f-smoothstep(.006f,.04f,L))*(1.f-smoothstep(.001f,.004f,foot));
            base *= 1.f+.2f*(coreGrain(in.rest*21.f)-.5f)+.26f*streak*(coreGrain((in.rest-d*(dot(in.rest,d)*.9f))*330.f)-.5f);
        }
    }
    // Bare wet leather, a nose, is pebbled.
    if (!strand && !horn && L <= 1e-4f && level > 2) {
        // Little plates a few millimetres across. A regular wave would read as weaving.
        const float3 q = in.rest*720.f;
        m = normalize(n+.5f*(float3(coreGrain(q),coreGrain(q+19.f),coreGrain(q+43.f))-.5f)*(1.f-smoothstep(.0008f,.003f,length(fwidth(in.rest)))));
    }
    const float coat = smoothstep(.0001f,.002f,L), sleek = 1.f-smoothstep(.006f,.04f,L), scale = smoothstep(.65f,.95f,broad);
    const float nv = max(dot(m,v),.02f), rim = pow(1.f-saturate(dot(m,v)),3.f);
    // A tuft stands up from the skin, so what shines is tilted from the lie.
    const float3 T1 = normalize(T+m*.25f+1e-6f), T2 = normalize(T-m*.12f+1e-6f);
    const int looks = (ASHEN_SOLAR && (!ASHEN_RT || (view.room.x==0.f && view.lamp.w==0.f))) || view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 3 : 8;
    float3 all = base*fill*(1.f+.25f*rim*coat)*(1.f-.12f*coat); // hairs shade one another
    for (int k=0; k<looks; ++k) {
        float4 dice = lampDice(in.position.xy,k,looks,view);
#if ASHEN_RT
        // A traced shadow starts above the hairs around it, or every one of them speckles the next.
        Arrival a = arriving(p+n*min(L,.015f),n,.45f,dice,view,sceneAS,mesh);
#else
        Arrival a = arriving(p,n,.45f,dice,view); a.light *= emitter;
#endif
        const float3 l = a.direction, h = normalize(v+l);
        const float nl = dot(m,l), soft = saturate((nl+.34f*coat)/(1.f+.34f*coat));
        float3 give = base*soft;
        if (horn) give += base*float3(.34f,.2f,.1f)*saturate(.35f-nl);
        if (strand) give = base*saturate((dot(n,l)+.55f)/1.55f)*(.45f+.55f*sqrt(saturate(1.f-dot(T,l)*dot(T,l))));
        float3 shine = 0.f;
        if (coat > 0.f) {
            const float t1 = dot(T1,h), t2 = dot(T2,h), lit = saturate(dot(n,l)*2.5f+.2f);
            // A sleek coat is satin that follows the muscles. A dark hair shines little.
            shine = lit*(mix(.006f,.022f,sleek)*(.3f+.7f*sqrt(saturate(base.r+base.g)))*pow(saturate(1.f-t1*t1),mix(14.f,20.f,sleek))+
                         mix(.035f,.085f,sleek)*sqrt(saturate(base))*pow(saturate(1.f-t2*t2),mix(6.f,9.f,sleek)));
            shine = mix(shine,.05f*lit*lobe(saturate(dot(m,h)),nv,max(nl,.02f),.24f),scale);
            give += base*rim*.25f*saturate(dot(n,l)+.6f)*coat*(1.f-scale);
        }
        // Bare skin: a nose or a lip, the wetter the broader.
        shine += (1.f-coat)*(.028f+.972f*pow(1.f-saturate(dot(v,h)),5.f))*lobe(saturate(dot(m,h)),nv,max(nl,.02f),horn ? mix(.55f,.28f,worn) : .5f-.07f*float(level))*saturate(nl);
        all += a.light*(give+shine)/float(looks);
    }
    return all;
}
#endif

#if ASHEN_LIFE == 4
// Cloth: threads that cross, and a fuzz that catches light at the edge. finish.xy is millimetres.
WHOLE inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    float2 uv = in.finish.xy*4.2f; float foot = max(length(dfdx(uv)),length(dfdy(uv))), near = 1.f-smoothstep(.4f,1.1f,foot);
    float2 wave = float2(sin(uv.x),sin(uv.y)); float over = sin(uv.x*.5f)*sin(uv.y*.5f) > 0.f ? abs(wave.x) : abs(wave.y), slub = (coreGrain(float3(uv*float2(.08f,.9f),3.f))-.5f)*(1.f-smoothstep(.4f,1.3f,foot));
    float3 m = bumped(n,p,near*.00006f*over+.00004f*slub); base *= 1.f-near*.24f*(1.f-over)+.10f*slub;
#if ASHEN_PATHS
    return m*.85f;
#endif
    const int looks = (ASHEN_SOLAR && (!ASHEN_RT || (view.room.x==0.f && view.lamp.w==0.f))) || view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 3 : 8; float3 all = base*fill; float edge = pow(1.f-saturate(dot(n,v)),3.f);
    for (int k=0; k<looks; ++k) {
        float4 dice = lampDice(in.position.xy,k,looks,view);
#if ASHEN_RT
        Arrival a = arriving(p,m,.0f,dice,view,sceneAS,mesh);
#else
        Arrival a = arriving(p,m,.0f,dice,view); a.light *= emitter;
#endif
        float nl = saturate(dot(m,a.direction)), nh = saturate(dot(m,normalize(v+a.direction)));
        all += a.light*nl*(base*((!ASHEN_DAY || (dice.w<0.f && dice.z<1.f) ? 1.f : 0.f)+.9f*edge)+.03f*lobe(nh,max(dot(n,v),.02f),nl,.55f)+.05f*edge*sqrt(max(base,0.f)))/float(looks);
    }
    return all;
}
#endif
#endif

#if ASHEN_PLACE
// A picture already holds its own light, so what a scene adds only changes it by a ratio: the light that still gets
// here over the light that would without it. Nothing in the way makes that exactly one. `n` is the way the layer
// really lies, since its own normals only face the camera, and `lit` how much of the sun is left. Layers of a place
// throw no shadow and rays pass them by, so none of this can come from the picture itself. `shade` is how bright the
// floor is where the picture shows a shadow on it. There the sun is gone already, and all light left comes from around.
inline float3 placeLight(float3 base, float shade, float3 p, float3 n, float lit, float3 clip, float2 pixel, constant CoreView &view
#if ASHEN_RT
                         ,CoreWorld sceneAS, const device CoreObject *mesh
#endif
                         ) {
    const CoreEmitter emitter = coreEmitter(p,view);
    const float slant = saturate(dot(n,emitter.direction));
    float3 sun = emitter.energy*slant*smoothstep(0.f,.16f,slant); // a wall the light only grazes shows no hard shadow
    const float3 sky = view.sunlightAndAmbient.w*mix(float3(.50,.43,.39),float3(.81,.94,1.13),.5f+.5f*n.z), tone = float3(.2126f,.7152f,.0722f);
    sun *= saturate((1.f-shade/max(dot(base,tone),1e-5f))*dot(sun+sky,tone)/max(dot(sun,tone),1e-5f));
    float shut = 0.f;
    float3 more = float3(0);
#if ASHEN_RT
    if (emitter.spread > 0.f) lit = slant > 0.f ? dot(emitterVisibility(p,n,emitter.direction,pixel,view,sceneAS,mesh),tone) : 1.f;
    else if (lit > 0.f) lit *= dot(sunThrough(p+n*.003f,view,sceneAS,mesh),tone);
    const int looks = view.shutter.w > 8.f ? 2 : view.shutter.w > 2.f ? 8 : 64, glows = min(looks,24);
    const float far = 3.f; // metres. What is further off than this takes away too little light to see
    const float3 reach = far*float3(length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x)),
                                    length(float3(view.sunMatrix[0].y,view.sunMatrix[1].y,view.sunMatrix[2].y)),
                                    length(float3(view.sunMatrix[0].z,view.sunMatrix[1].z,view.sunMatrix[2].z)));
    const bool near = view.viewportAndFlags.z > 0.f && all(abs(clip) < 1.f+reach); // the sun's map ends where the last thing does
    const float3 side = brushAxis(n), other = cross(n,side);
    for (int k=0; k<looks; ++k) {
        const float at = view.shutter.z*float(looks)+float(k);
        if (near) {
            const float2 two = coreScatter(pixel,at);
            const float r = sqrt(two.x), a = 6.2831853f*two.y;
            const float3 way = n*sqrt(1.f-two.x)+r*(cos(a)*side+sin(a)*other);
            // What was pictured stood on a floor already, so another one under it takes nothing away.
            if (way.z > 0.f) shut += 1.f-dot(emitterRay(p+n*.0015f,p+way*(far*sqrt(coreShuffle(pixel+23.f,at))),sceneAS,mesh),tone);
        }
        if (k < glows && view.room.x > 0.f) more += lampBounce(p,n,sceneAS,mesh,view,coreShuffle(pixel.yx+7.f,at));
    }
    shut /= float(looks);
    more /= float(glows);
#endif
    // How much of a lamp the surface gives back follows from how bright it is in the light it has.
    const float3 still = sun*lit+sky, full = max(sun+sky,float3(1e-5f));
    shut *= dot(sky,tone)/max(dot(still,tone),1e-5f);
    return base*(1.f-sun*(1.f-lit)/full)*(1.f-shut)+min(base/full,float3(.9f))*more;
}
#endif

#if ASHEN_CITY
// Look past the reveal to the first wall, ceiling or floor the eye meets.
inline float cityRoom(float2 pane, float3 ray, float dice, float shade) {
    float2 side = (1.f-sign(ray.xy)*pane)/max(abs(ray.xy),.0001f);
    float back = 1.f/ray.z, at = min(back,min(side.x,side.y));
    float3 hit = float3(pane,0)+at*ray;
    float room = .52f+.24f*hit.y;
    if (at==back) room -= .34f*step(hit.y,dice-.42f)*step(abs(hit.x-shade+.5f),.37f);
    else if (at==side.y) room = ray.y>0.f ? .75f+2.f*step(abs(hit.x),.28f)*step(abs(fract(hit.z*2.f)-.5f),.23f) : .12f;
    float blind = max(step(.81f-.3f*shade,abs(pane.x))*step(.42f,dice),step(1.f-1.35f*fract(dice*7.f),pane.y)*step(.62f,shade));
    return mix(room*(1.35f-.67f*hit.z),.46f+.07f*sin(pane.y*39.f),blind);
}

// How far a spot of a road lies below what is round it, in millimetres: the ruts wheels have pressed, the gutter the crown
// drains to, and where it has sunk. Rain fills it from below, so one number says whether a spot is dark, has a film or is a pool.
inline float roadHollow(float3 q, float rut, float gutter, float level, float px) {
    float sunk = 15.f*(coreGrain(q*.19f)-.5f)*(1.f-smoothstep(1.f,4.f,px))+7.f*(coreGrain(q*.83f+7.f)-.5f)*(1.f-smoothstep(.2f,.9f,px));
    float hollow = sunk+3.4f*exp(-9.f*rut*rut)+4.6f*smoothstep(.87f,.99f,gutter);
    return hollow+2.1f*(coreGrain(q*9.f)-.5f)*(1.f-smoothstep(.02f,.09f,px))-90.f*max(0.f,.9995f-level);
}

// Snow that is driven and walked on: how much of it still lies on a spot, and how high in metres.
inline float2 trodden(float3 q, float seed, float across, bool turned, bool road, float px) {
    float lumps = .07f*coreGrain(q*.8f)*(1.f-smoothstep(.3f,1.4f,px))+.03f*coreGrain(q*2.9f)*(1.f-smoothstep(.1f,.4f,px))+.006f*coreGrain(q*13.f)*(1.f-smoothstep(.02f,.09f,px));
    float pitch = max(.01f,seed*128.f);
    float2 grid = abs((fract(q.xy/pitch+(turned ? 0.f : .5f))-.5f)*pitch);
    if (road) {
        // No two cars keep the same line, so each wheel has a few ruts beside each other with a ridge between.
        // At a crossing the ruts run straight over both ways, and those of the cars that turn go round the corner. Measured from
        // the middle of that bend the way across the lane is the same as on either street, so it joins them without a step.
        float a = seed<0.f ? abs(seed*across) : 10.f-length(max(0.f,10.f-grid)), still = 1.f, ridge = 0.f;
        bool over = seed>0.f && max(grid.x,grid.y)<10.f;
        for (int k=0;k<3;++k) {
            float astray = .55f*(coreGrain(q*.045f+17.f*float(k))-.5f)+.06f*(coreGrain(q*.9f+5.f*float(k))-.5f), b = a+astray;
            float d = abs((seed<0.f ? abs(b+.5f*seed) : abs(fract(b/3.8f)-.5f)*3.8f)-.81f);
            if (over && k<2) {
                float2 both = abs(abs(fract((grid+astray)/3.8f)-.5f)*3.8f-.81f)+step(7.6f,grid)*9.f;
                d = min(both.x,both.y);
            } else if (a<0.f) d = 9.f;      // beyond the middle of the crossing nobody turns
            // The first line is driven all night. The others are a car or two, half snowed under again.
            float worn = k ? .75f*smoothstep(.42f,.6f,coreGrain(q*.08f+29.f*float(k))) : .8f+.35f*coreGrain(q*.6f);
            still *= 1.f-min(1.f,worn)*(1.f-smoothstep(.03f,.2f+px,d+.09f*(coreGrain(q*5.f)-.5f)));
            ridge = max(ridge,exp(-90.f*(d-.21f)*(d-.21f)));
        }
        return float2(still,.06f*still+.03f*ridge*still+lumps*(.3f+.7f*still));
    }
    float path = smoothstep(.36f,.62f,coreGrain(q*.23f+3.f)), feet = 0.f;
    for (int k=0;k<3;++k) {
        float2 u = (q.xy+float2(.31f,.17f)*float(k))/.43f, id = floor(u), at = (fract(u)-.5f)*.43f;
        float die = cityDie(id+31.f*float(k)), turn = (seed>0.f && grid.y<grid.x ? 1.5707963f : 0.f)+.7f*(fract(die*7.f)-.5f);
        at += .07f*(float2(fract(die*13.f),fract(die*29.f))-.5f);
        at = float2(cos(turn)*at.x+sin(turn)*at.y,cos(turn)*at.y-sin(turn)*at.x)/float2(.05f+px,.14f+px);
        feet = max(feet,step(fract(die*5.f),.06f+.6f*path)*(1.f-smoothstep(.5f,1.2f,length(at))));
    }
    feet *= 1.f-smoothstep(.05f,.2f,px);
    return float2(1.f-.5f*path-.2f*feet,.03f*(1.f-feet)*(1.f-.4f*path)+lumps);
}

// What the glass before a shop shows of the street: the sky over the roofs across and their fronts below, and how much of it.
// `turn` is the way the window faces, in 64ths of a circle.
WHOLE inline float4 cityGlass(float3 q, float3 v, float3x3 axes, float turn, float px, constant CoreView &view) {
    float a = (turn-1.f)*.0981748f;
    float3 out = float3(cos(a),sin(a),0.f), d = reflect(-v,out);
    float facing = saturate(dot(out,v));
    float3 across = q+d*(13.f/max(.1f,facing));
    float2 at = float2(dot(across.xy,float2(-out.y,out.x)),across.z);
    float house = floor(at.x/11.f), die = cityDie(float2(house,7.f));
    float2 cell = at/float2(2.7f,3.1f), g = abs(fract(cell)-.5f);
    float panes = mix(step(g.x,.26f)*step(g.y,.28f),.29f,smoothstep(.2f,.7f,2.f*px));
    d = axes*d;
    float3 up = float3(d.xy,max(.04f,d.z));
    float3 air = ASHEN_SOLAR ? coreDaySky(up,view) : mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,sqrt(saturate(d.z)));
    float3 wall = air*mix(float3(.42f,.33f,.26f),float3(.34f,.36f,.37f),fract(die*31.f))*mix(1.f,.35f,panes);
    if (at.y<0.f) wall = air*.2f;
    return float4(mix(wall,air,smoothstep(-.3f,.3f,at.y-9.f-12.f*die)),.07f+.85f*pow(1.f-facing,5.f));
}

// What a town reads of a point.
struct CityIn { float3 local, finish, albedo, worldPoint; float4 data; int masonry; float reflection; Step along; float4 bays; float3x3 axes; };

WHOLE inline void citySurface(CityIn in, constant CoreView &view, float3 n, float3 v,
                        thread float3 &base, thread float3 &aglow, thread float &rough, thread float &crease,
                        thread float3 &coat) {
    float3 q = in.local;
    float z = q.z, seed = in.finish.x, night = cityNight(view);
    float px = max(length(in.along.x),length(in.along.y));
    float3 warm = float3(1,.51f,.21f), cool = float3(.71f,.86f,1);
    float3 reflected = reflect(-v,n);
    float3 sky = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,sqrt(saturate(reflected.z)));
    if (ASHEN_SOLAR) sky = coreDaySky(reflected,view);
    float rim = pow(1.f-saturate(dot(n,v)),4.f);
    int code = int(round(in.finish.z*128.f)), part = code%16;
    bool wet = code&16, snow = (code&32) || view.climate.w>0.f;
    float snowfall = snow ? (view.climate.w>0.f ? smoothstep(0.f,.4f,view.climate.w) : 1.f) : 0.f;
    base = in.albedo;
    if (part==2) {
        // A room behind glass brings its own light, worked out where it was built.
        float turn = floor(in.finish.x/64.f);
        aglow = base*(in.finish.x-64.f*turn)*float3(int3(round(in.finish.y))>>int3(0,5,10)&31)*(view.world.w*(.27f+.73f*night)/31.f);   // the eye is used to the street by day
        crease = 0.f; rough = .7f;
#if ASHEN_PATHS
        if (turn>0.f) rough = .15f;
#else
        if (turn>0.f) {
            // Some daylight finds its way in, and the glass in front throws the street back.
            float4 glass = cityGlass(q,v*in.axes,in.axes,turn,px,view);
            if (ASHEN_SOLAR) aglow += base*coreDaySky(float3(0,0,1),view)*(.09f+.04f*n.z);
            aglow = mix(aglow,glass.xyz,glass.w);
        }
#endif
        return;
    }
    if (part==13) {
#if ASHEN_SHINING
        float beyond = abs(q.y)-in.data.x;
        float fall = smoothstep(-.44f,.45f,beyond)*exp(-max(0.f,beyond)*(q.y>0 ? .29f : .85f));
        float across = exp(-q.x*q.x*.93f)*(1.f-smoothstep(1.3f,2.f,abs(q.x)));
        base *= (q.y>0 ? float3(.46f,.38f,.29f) : float3(.36f,.009f,.003f))*night*fall*across;
        return;
#endif
        // A car. Its shape is real, and each face says what it is made of, in the order of studio.motor.
        int is = (in.masonry>>7)&31;
        float3 strip = 0.f;
        if (!ASHEN_DAY) {
            // Where no ray looks around, a strip of sky between the buildings travels across the clear coat and glass.
            float3 ray = reflected+.025f*in.worldPoint;
            float az = atan2(reflected.x,reflected.y)*3.f+dot(ray.xy,float2(.61f,.39f));
            float tower = cityDie(float2(floor(az),4.f));
            float level = reflected.z+.05f*ray.z;
            float panes = step(.79f,fract(az*8.f))*step(.22f,fract(level*13.f));
            strip = mix(float3(.035f,.048f,.065f)+warm*night*.19f*panes,sky,smoothstep(.12f,.18f,level-.65f*tower*tower));
        }
        if (is==5 || is==6 || is==7) {
            aglow = is==5 ? float3(1.f,.90f,.72f)*(.5f+night*11.f) : is==6 ? float3(1.f,.018f,.006f)*(.35f+night*3.2f) : float3(1.f,.3f,.02f)*(.3f+night*3.f);
            // A subpixel headlamp should leave a streak in the wet road without scattered hot pixels.
            if (view.viewportAndFlags.w<0.f) aglow *= .27f+.73f/(1.f+12.f*px);
            rough = .3f;
            return;
        }
        if (is==9) { aglow = base*(.3f+1.6f*night); rough = .4f; return; }
        float shine = is==0 ? .055f : is==1 ? .12f : is==2 ? .5f*max3(base.r,base.g,base.b) : is==8 ? .03f : 0.f;
        rough = is==0 ? .12f : is==1 ? .06f : is==2 ? .22f : is==3 ? .85f : is==8 ? .35f : .6f;
        if (is==2) base *= .45f;
        // The road throws dust and spray at what is low.
        float low = (1.f-smoothstep(.12f,.62f,z+.15f*coreGrain(q*3.1f)))*(is==1 ? .3f : 1.f);
        base = mix(base,float3(.075f,.068f,.06f)*(.7f+.6f*coreGrain(q*9.f)),(is==0 || is==8 ? .24f : .05f)*low);
        shine *= 1.f-.7f*low;
        rough = mix(rough,.8f,.55f*low);
        // A clear coat mirrors little from above and nearly all at a slant.
        if (ASHEN_DAY && shine>.005f) coat.x = (shine+(is==2 ? .3f : .72f)*(1.f-.8f*low)*rim*sqrt(rim))/(1.f+2.3f*rim);
        aglow = strip*shine*(1.2f+6.f*rim);
        if (!ASHEN_SOLAR) aglow += night*base*(.075f+.19f*saturate(n.z))*warm;
        return;
    }
    float grain = coreGrain(q*2.1f), patch = coreGrain(q*.146f);
    float wear = .72f+.36f*patch+.21f*grain;
    rough = .74f;
    if (part==14) {
        base *= .45f+.72f*patch+.23f*grain+.18f*coreGrain(q*17.f);
        if (snow) base = mix(base,float3(.74f,.78f,.86f)*wear,snowfall);
        aglow = base*night*.13f;
        return;
    }
    float level = in.finish.x-2.f*floor((in.finish.x+.5f)*.5f);
    float lost = in.masonry>>24 ? 0.f : max(0.f,-view.world.x);
    float age = max(float((in.masonry>>12)&15)/15.f,saturate(lost*.024f));
    float broken = max(float((in.masonry>>16)&15)/15.f,saturate(lost*.014f));
    float ivy = max(float((in.masonry>>20)&15)/15.f,saturate(lost*.016f));
    if (age+ivy>0.f) {
        float drip = coreGrain(q*float3(5,5,.23f));
        float stain = smoothstep(.42f,.84f,drip*.42f+patch*.51f+grain*.23f);
        if (part==5 || part==6) stain *= in.finish.x>=2.f ? .2f+.8f*(in.finish.x-2.f) : .6f;
        wear *= 1.f-age*(.12f+.6f*stain);
        float green = smoothstep(.91f,1.19f,ivy*.67f+.45f*patch+.28f*drip+.21f*grain);
        base = mix(base,float3(.053f,.14f,.028f)*(.31f+1.4f*coreGrain(q*9.f)),green);
    }
    if (part==12) {
        float2 p = float2(in.finish.y,level)-.5f;
        float2 panel = abs(fract((p+.5f)*float2(2,3))-.5f);
        float bevel = max(panel.x,panel.y);
        float fade = 1.f-smoothstep(.02f,.14f,px);
        float shade = .48f+.52f*smoothstep(.014f,.057f,.5f-max(abs(p.x),abs(p.y)));
        shade *= 1.f-fade*(.55f*(1.f-smoothstep(.012f,.047f,abs(bevel-.35f)))+.28f*step(bevel,.29f));
        shade += fade*.24f*(1.f-smoothstep(.012f,.026f,abs(bevel-.29f)));
        base *= wear*shade;
        aglow = night*base*.19f;
        return;
    }
    float pitch = max(.01f,seed*128.f);
    float2 road = (fract(q.xy/pitch+((code&64) ? 0.f : .5f))-.5f)*pitch;
    float2 grid = abs(road);
    if (part==0) {
        float a = seed<0.f ? abs(seed*in.finish.y) : min(grid.x,grid.y), b = max(grid.x,grid.y);
        float track = seed<0.f ? abs(a+.5f*seed) : abs(fract(a/3.8f)-.5f)*3.8f;
        float w = min(1.f,px*.42f)+.015f;
        float line = 1.f-smoothstep(.06f,.11f+w,min(abs(a-.16f),abs(a-7.57f)));
        float dash = (1.f-smoothstep(.05f,.11f+w,abs(a-3.8f)))*step(.59f,fract(b/7.f));
        float crosswalk = step(abs(b-10.45f),1.62f)*step(.43f,fract(a/.94f))*step(a,7.55f);
        float stop = step(abs(b-13.f),.17f)*step(a,7.64f);
        float mark = max(max(stop,crosswalk),step(13.f,b)*max(line,dash)*.17f/max(.17f,w));
        if (seed<0.f) {
            // A street that bends says piece by piece what is painted on it. A lane too narrow for two cars has no lines.
            int paint = (in.masonry>>16)&15;
            float side = 1.f-smoothstep(.05f,.09f+w,abs(a+seed+.45f)), middle = (paint&1)*(1.f-smoothstep(.05f,.09f+w,a));
            float bars = float((paint>>1)&1)*smoothstep(-w,w,abs(fract(a/1.04f)-.5f)*1.04f-.26f)*step(a,-seed-.7f);
            mark = seed>-2.6f || paint==4 ? 0.f : max(bars,max(side*float(paint!=2),middle)*.14f/max(.14f,w))*(.55f+.6f*grain);
        }
        float tracks = .78f+.22f*smoothstep(0.f,.39f,abs(track-.81f));
        float rain = view.climate.z>0.f ? view.climate.z : wet && !snow ? .9f : 0.f;
        float dampness = max(snowfall,smoothstep(0.f,.16f,rain));
        if (ASHEN_SOLAR && dampness<1.f) {
            // Open aggregate traps light. Keep the white stripes and the grit on top.
            float grit = coreGrain(q*32.f+q.yxz*9.f)-.5f;
            base *= tracks*mix(.53f+.1f*grain+.08f*patch+.28f*grit*(1.f-smoothstep(.01f,.12f,px)),.77f+.5f*grain+.24f*patch,dampness);
            rough = mix(.85f,.74f,dampness);
        } else base *= (.77f+.5f*grain+.24f*patch)*tracks;
        base = mix(base,seed>0.f && a<.52f && b>13.f ? float3(.8f,.45f,.09f) : float3(.63f,.62f,.55f),saturate(mark)*wear*(1.f-smoothstep(.3f,1.8f,px)));
        if (rain>0.f) {
            // Damp asphalt is dark, and as rough as ever. A film rounds its grain off, so lamps and signs draw long streaks,
            // and where water stands over the grain it is still.
            float deep = roadHollow(q,track-.81f,seed<0.f ? abs(in.finish.y) : a/8.f,n.z,px)-11.6f+7.4f*rain;
            float stones = (coreGrain(q*34.f)-.5f)*(1.f-smoothstep(.006f,.03f,px))+.6f*(coreGrain(q*5.3f)-.5f)*(1.f-smoothstep(.05f,.2f,px));
            deep += 1.8f*stones;
            float damp = saturate(rain*2.4f+.09f*deep), film = damp*saturate(rain*1.6f)*mix(.4f*rain,1.f,smoothstep(-9.f,-1.5f,deep)), pool = smoothstep(-.4f,1.6f+2.f*px,deep);
            base *= mix(1.f,mix(1.f,.52f,damp)*mix(1.f,.7f,pool)*(1.f+1.1f*stones),dampness);
            rough = mix(rough,mix(mix(.82f,.27f+.15f*stones,film),.03f,pool),dampness);
            // Water mirrors little from above and nearly all at a slant. Between rough stones much of it is lost.
            coat.y = dampness*saturate(max(pool,film*(.55f+.9f*stones)));
            coat.z = 1.f+coat.y;
        }
        if (snow && view.climate.w<=0.f) base = mix(base,float3(.59f,.62f,.66f),smoothstep(.51f,.89f,.50f*patch+.18f*grain+.38f*smoothstep(.12f,.76f,abs(track-.81f))+.48f*step(7.45f,a)));
        float2 pool = float2(a-6.7f,b-pitch/3.f);
        float lamp = exp(-dot(pool,pool)*.027f);
        // Film lights the street from its lamps and windows. Only the unlit pass paints pools under them.
        aglow = ASHEN_SOLAR ? float3(0) : night*wear*(warm*step(0.f,seed)*(.009f+.46f*lamp+.061f*exp(-.012f*b*b))+base*.23f);
        return;
    }
    base *= wear;
    // Stone underfoot soaks up the rain and goes dark, whether the town was called wet or the weather made it so.
    // Its grain stands through the film, or a lamp would gleam over the whole of it at a slant.
    float water = view.climate.z;
    float film = water>0.f ? smoothstep(0.f,.16f,water) : float(!snow);
    float soaked = smoothstep(.3f,.8f,n.z)*max(water,wet ? .9f*film*(1.f-snowfall) : 0.f);
    if (part==1 || (part>=4 && part<=6)) base *= 1.f-.56f*soaked;
    if (part==1) rough = .97f;
    if (part==4 || part==5 || (part==6 && (in.masonry>>7))) {
        if (snow) base = mix(base,float3(.79f,.86f,.95f),snowfall*smoothstep(.12f,.56f,n.z+.18f*(grain-.5f)));
        aglow = base*night*cool*.042f;
        return;
    }
    int facade = part==3 ? int(round(in.data.w)) : 0;
    bool mirrorGlass = facade&2;
    if (part==1 || dot(n,in.axes[2])>.6f || part==7) {
        if (mirrorGlass) base = mix(base,float3(.045f,.070f,.081f),.73f);
        float2 tile = q.xy/(part==1 ? 1.48f : 3.47f);
        float2 joint = abs(fract(tile)-.5f);
        // Slabs come from many carts and are trodden for years. A roof is one sheet.
        base *= part==1 ? .52f+.27f*patch+.23f*cityDie(floor(tile+.5f))+.2f*grain : .76f+.25f*patch+.11f*cityDie(floor(tile+.5f));
        base *= 1.f-.52f*(1.f-smoothstep(.004f,.019f+px*.24f,min(joint.x,joint.y)))*(1.f-smoothstep(.03f,.35f,px));
        if (snow) base = mix(base,float3(.72f,.76f,.81f)*(.6f+.56f*patch+.12f*grain),snowfall*smoothstep(.33f,.68f,n.z+.21f*(patch-.5f)));
        aglow = base*night*cool*.042f;
        if (part==1 && !ASHEN_SOLAR) {
            float2 pool = float2(min(grid.x,grid.y)-6.7f,max(grid.x,grid.y)-pitch/3.f);
            aglow += warm*night*base*(.12f+1.53f*exp(-dot(pool,pool)*.033f)+.14f*patch);
        }
        return;
    }
    // A face standing for luminous strokes carries their coverage in its colour and their emission in place of the seed.
    if (part==9 && seed<0.f) {
        aglow = base*(-seed)*(ASHEN_SOLAR ? .22f+.78f*night : 1.f);
        crease = 0.f;
        return;
    }
    if (part==8 || part==9) { aglow = (part==8 ? 7.f : 1.6f)*(.09f*min(base,float3(1.f))+base*night); return; }
    if (part==11) {
        bool along = in.data.x>.5f;
        bool go = (fract(view.zenithAndTime.w*10.5f/pitch+.25f)<.5f)==along;
        float2 light = float2(q.y-pitch*.5f-3.4f,z-(go ? 4.56f : 5.55f));
        if (abs(q.x-pitch*.5f+8.88f)<.005f) {
            base *= .36f;
            float lens = 1.f-smoothstep(.14f,.18f+min(.13f,.36f*px),length(light));
            aglow = lens*(go ? float3(.02f,2.f,.74f) : float3(3,.02f,.005f));
        }
        return;
    }
    // Bays, courses and the street across the way turn with the house. The sky stays put.
    n = n*in.axes;
    v = v*in.axes;
    float3 side = normalize(float3(-n.y,n.x,0)+1e-6f);
    float u = dot(q,side);
    bool paneOnly = part==15;
    if (paneOnly) z = level*4.84f;
    // Film already lights the wall from the lanterns. Only the unlit pass needs a street bounce.
#if ASHEN_PATHS
    float3 street = 0.f;
#else
    float3 street = ASHEN_SOLAR ? float3(0) : warm*night*.28f*exp(-max(q.z,0.f)/6.f);
#endif
    crease = .46f+.54f*smoothstep(0.f,83.f,z);
    aglow = street*base;
    if (part==10) { base *= .55f+.45f*step(.5f,fract(u*2.7f)); return; }
    if (part==6 || n.z<-.6f) return;
    float2 size = float2(1.5f,1.8f);
    const float2 wide = abs(in.bays.yx)+abs(in.bays.wz);     // of the numbers of the bay and the storey
    if (part==3) size = max(.01f,float2(abs(dot(in.along.x,side))+abs(dot(in.along.y,side)),abs(in.along.x.z)+abs(in.along.y.z))/max(1e-6f,float2(1024.f,1.f)*wide));
    float who = floor(in.finish.y*.5f+.25f);
    float2 bay = paneOnly ? float2(in.finish.y-2.f*who,level) : float2(in.finish.y*1024.f,in.finish.x);
    float2 id = floor(bay), g = bay-id-.5f, w = max(float2(paneOnly ? 1.f : 1024.f,1.f)*wide,1e-4f);
    float2 opening = paneOnly ? float2(.478f) : max(in.data.xy,.001f);
    float foot = max(w.x,w.y), fine = 1.f-smoothstep(.066f,.23f,foot);
    // Across and up on their own: along a street the bays of a wall run together long before its storeys do.
    float2 blur = paneOnly ? float2(0.f) : smoothstep(.45f,1.1f,w);
    float light = floor(in.data.w*.125f), hour = townHour(night,view.world.w), salt = paneOnly ? who : in.data.z;
    float2 tenant = paneOnly ? float2(floor(in.finish.x*.5f+.25f),who) : townWindow(in.data.z,id,mirrorGlass,floor(light/4096.f));
    float3 habit = townHabits(tenant.y), lamp = townLamp(paneOnly ? in.albedo : townLight(light),habit);
    float shade = habit.x, tone = habit.y, dice = habit.z, on = step(tenant.x,hour-.5f);
    float3 ray = float3(dot(-v,side),-v.z,max(dot(v,n),.035f));
    float2 deep = g+ray.xy*(paneOnly ? .015f : mirrorGlass ? .075f : .31f)*fine/(size*ray.z);
    float2 edge = min(w,.45f)*.57f;
    float2 hole = mix(1.f-smoothstep(opening-edge,opening+edge,abs(g)),2.f*opening,blur);
    float2 inset = mix(1.f-smoothstep(opening-edge,opening+edge,abs(deep)),1.f,blur);
    float pane = hole.x*hole.y*inset.x*inset.y;
    if (broken>0.f) {
        if (paneOnly) base = float3(.014f,.009f,.007f);
        float shards = coreGrain(float3(deep*8.f,salt));
        pane *= smoothstep(broken*.79f,broken*.79f+.08f,dice*.68f+.32f*shards);
        on *= step(broken,dice);
    }
    float room = .42f;                                      // what the rooms below come to on the whole
    if (fine>0.f) {
        room = mix(room,cityRoom(clamp(deep/opening,-1.f,1.f),ray/float3(opening*size,3.f+3.f*dice),dice,shade),fine);
        pane *= mix(1.f,smoothstep(.01f,.03f,abs(deep.x))*(mirrorGlass ? 1.f : smoothstep(.012f,.034f,abs(deep.y-.04f))),fine);
        float2 block = float2(u,z)/((facade&4) ? float2(.58f,.22f) : float2(1.55f,.78f));
        block.x += .5f*step(.5f,fract((block.y+.5f)*.5f));
        float2 seam = abs(fract(block)-.5f);
        base *= 1.f-fine*(.32f*(1.f-smoothstep(.015f,.063f,min(seam.x,seam.y)))+.22f*cityDie(floor(block+.5f)));
    }
    if (facade&1) {
        float2 trim = (abs(g)-opening)*size;
        float border = max(trim.x,trim.y);
        float frame = fine*(1.f-smoothstep(.08f,.13f,border));
        base = mix(base,float3(.33f,.29f,.24f)*wear,frame);
        base *= 1.f-.57f*frame*(1.f-smoothstep(.015f,.06f,border));
        base *= 1.f-.43f*fine*step(trim.x,.19f)*smoothstep(-.24f,0.f,trim.y);
    }
    float3 wall = base*(mirrorGlass ? .46f : 1.f);
    float3 glass = float3(.012f,.023f,.034f);
    if (!mirrorGlass) {
        float2 cloth = deep/opening;
        float blind = step(.65f,shade)*smoothstep(.92f-1.26f*tone,.98f-1.26f*tone,cloth.y);
        float curtain = step(.69f,dice)*smoothstep(.65f,.72f,abs(cloth.x)+.1f*cos(3.f*cloth.y));
        glass += fine*(float3(.26f,.22f,.17f)*blind+float3(.31f,.26f,.2f)*curtain*(.75f+.18f*sin(33.f*cloth.x)));
    }
    float windows = pane;
    base = mix(wall,glass,windows);
    base *= 1.f-.54f*(hole.x*hole.y-pane)*fine;
    rough = mix(.8f,.28f,windows);
#if ASHEN_PATHS
    rough = mix(.8f,.15f,windows);
    coat.x = windows*(mirrorGlass ? .23f : .09f);
    aglow = 0.f;
#else
    float mirror = (.08f+.46f*rim)*(mirrorGlass ? 2.55f : .78f)*(.24f+.76f*smoothstep(-.19f,.35f,reflected.z));
    // Facing buildings cut into the reflection of the sky. A slight bend from pane to pane breaks the edges.
    reflected = reflected*in.axes;
    float3 across = q+reflected*(34.f/max(.14f,dot(reflected,n)));
    float2 other = float2(dot(across,side),across.z)+float2(dice,shade)*.86f;
    float block = cityDie(float2(floor(other.x/27.f),salt));
    float cover = 1.f-smoothstep(-2.f,2.f,other.y-25.f-128.f*block*block);
    float2 rows = other/float2(2.6f,3.85f);
    float2 span = 0.f;                                       // how far apart two pixels see over there
    for (int k=0; k<2; ++k) {
        const float3 go = k ? in.along.y : in.along.x, turned = (v*dot(v,go)-go)/max(.001f,length(view.eyeAndPlane.xyz-in.worldPoint));
        const float reach = 34.f/max(.14f,dot(reflected,n)), more = dot(turned,n);
        const float3 moved = go+(2.f*more*n-turned)*reach-reflected*(dot(reflected,n) > .14f ? reach*reach/34.f*more : 0.f);
        span += abs(float2(dot(moved,side),moved.z));
    }
    float show = 1.f-smoothstep(.21f,.72f,max(span.x/2.6f,span.y/3.85f));
    float lit = step(.74f,cityDie(floor(rows)))*step(abs(fract(rows.x)-.5f),.32f)*step(abs(fract(rows.y)-.5f),.30f);
    float3 opposite = float3(.066f,.095f,.14f)*(.32f+block)+warm*mix(.1f,lit,show)*(.41f+night);
    aglow = base*street+mix(sky,opposite,cover)*mirror*windows*(1.f-.35f*night);
    if (mirrorGlass) aglow += windows*(1.f-night)*in.albedo*(.25f+.67f*rim);
    if (ASHEN_DAY) {
        coat = float3(windows*(mirrorGlass ? .23f : .09f),fine*(float2(dice,shade)-.5f)*.017f);
        aglow = base*street;
        base += windows*room*(paneOnly ? float3(.39f,.65f,.85f) : in.albedo)*.18f;
        rough = mix(.8f,.15f,windows);
    }
#endif
    float3 inside = lamp*room*on;
    float together = max(blur.x,blur.y);
    if (together>0.f) {
        // Nobody can tell one window from the next any more, so a dot gets the light of all it holds.
        float up = min(1.f,townBusy(in.data.z,floor(light/4096.f))*hour/400.f);
        inside = mix(inside,mix(townLight(light),townOther(townLight(light)),.27f)*(.42f*.54f*up)*townMany(in.data.z,bay,w*1.6f),together);
    }
    aglow += inside*pane*(.18f+1.65f*night);

}
#endif

#if ASHEN_KERNEL
#define ALONE                   // it has no neighbours to compare with
#endif
#if ASHEN_PATHS
#define RUNS_OFF                // water stands on what lies flat and runs off the rest
#endif
#if ASHEN_MATTER || ASHEN_GROW || ASHEN_FOLK || ASHEN_CITY
// BEGIN MATTER
// Shared with the OpenGL surface pass. Fade each octave before a pixel spans a cell.
inline float fades(float cells) { return 1.f-smoothstep(.16f,.75f,cells); }

inline float4 stoneHash(uint4 h) {
    h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
    return float4(h)*(1.f/4294967296.f)-.5f;
}

// Keep the slope with the value. Differencing the last visible octave in screen space would show pairs of pixels.
inline float4 bedSlope(float3 p, float span) {
    if (span >= .75f) return float4(0.f);
    uint3 i = uint3(int3(floor(p)));
    uint4 k = i.x+317u*i.y+12582917u*i.z+uint4(0u,1u,317u,318u);
    float3 f = fract(p), a = f*f*(3.f-2.f*f);
    float4 lo = stoneHash(k), hi = stoneHash(k+12582917u), t = mix(lo,hi,a.z);
    float2 row = mix(t.xz,t.yw,a.x), dz = mix(hi.xz-lo.xz,hi.yw-lo.yw,a.x);
    float3 g = float3(mix(t.y-t.x,t.w-t.z,a.y),row.y-row.x,mix(dz.x,dz.y,a.y));
    return float4(mix(row.x,row.y,a.y),g*6.f*f*(1.f-f))*fades(span);
}
inline float bed(float3 p, float span) { return bedSlope(p,span).x; }

// Where the piece of a heap that belongs to a cell has its middle, in cells.
inline float2 heapAt(float2 c) {
    uint h = uint(int(c.x))+317u*uint(int(c.y));
    h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
    return c+.1f+.8f*float2(float(h&65535u),float(h>>16u))*(1.f/65536.f);
}

#ifdef __METAL_VERSION__
#define PIECES texture2d_array<float> pieces, texture2d<float> curves
#define ROW(i,x) curves.read(uint2(x,i))
#define HEIGHT int(curves.get_height())
#define PIECE(uv,j,l) pieces.sample(repeatPiece,uv,uint(j),level(l))
#define CURVE(x,y) curves.sample(curvePixel,float2(x,y)/float2(64,HEIGHT),level(0.f))
constexpr sampler repeatPiece(address::repeat,filter::linear,mip_filter::linear);
constexpr sampler curvePixel(filter::linear);
#else
#define PIECES sampler2D pieces, sampler2D curves
#define ROW(i,x) texelFetch(curves,ivec2(x,i),0)
#define HEIGHT textureSize(curves,0).y
inline float4 tileRead(sampler2D sheet,float2 at,int j,float lod) {
    int w = textureSize(sheet,0).x/320;
    float2 uv = (float2(j%w,j/w)+.1f+.8f*fract(at))/float(w);
    return mix(textureLod(sheet,uv,lod),float4(.5f),smoothstep(5.f,8.f,lod));
}
#define PIECE(uv,j,l) tileRead(pieces,uv,j,l)
#define CURVE(x,y) textureLod(curves,float2(x,y)/float2(64,HEIGHT),0.f)
#endif

struct Matter {
    float3 color, glow;
    float rough, metal, wet;
    float2 slope;
    float depth;
};

#ifdef ALONE
inline float2 slope(float) { return 0.f; }
#else
inline float2 slope(float h) { return float2(dfdx(h),dfdy(h)); }
#endif

// Three corners of the containing triangle. Squared weights must sum to one,
// otherwise the stains vanish halfway between two pieces.
struct Grain { float4 ink, grain; float turned; };
inline Grain printPiece(PIECES, float4 spec, float2 uv, float px, bool whole) {
    float2 a = float2(uv.x-.57735027f*uv.y,1.15470054f*uv.y)*1.6f;
    float2 cell = floor(a), f = fract(a);
    float side = step(1.f,f.x+f.y);
    float3 w = normalize(float3(abs(1.f-f.x-f.y),side>0.f ? 1.f-f.yx : f));
    float lod = clamp(log2(max(.001f,px*256.f)),0.f,8.f);
    int j = int(spec.x);
    float4 ink = float4(0.f), grain = float4(0.f);
    // Mortar hides the join if the face fits in one cut.
    if (whole) w = float3(1,0,0);
    float turned = 0.f;
    for (int i=0;i<3;i++) {
#ifdef __METAL_VERSION__
        if (whole && i>0) break;
#endif
        float2 p = cell+(i==0 ? float2(side) : i==1 ? float2(1,0) : float2(0,1));
        uint key = uint(int(p.x))+12582917u*uint(int(p.y));
        float4 dice = whole ? float4(0,0,1,1) : stoneHash(key+uint4(0,317,113,79));
        float2 flip = sign(dice.zw);
        bool turn = spec.z>.5f && dice.x>0.f;
        float2 at = (turn ? uv.yx : uv)*flip+dice.xy;
        float4 g = PIECE(at,j*2+1,lod)-.5f;
        g.yz *= flip;
        if (turn) { g.yz = g.zy; turned += w[i]*w[i]; }
        ink += w[i]*(PIECE(at,j*2,lod)-.5f);
        grain += w[i]*g;
    }
    return Grain{ink,grain,turned};
}
// What was printed gets its contrast from the curves of its piece, after all that is laid over one another.
inline Grain curved(PIECES, Grain g, float4 spec, float px) {
    float y = float(HEIGHT-19*(int(spec.x)+1))+.5f+clamp(log2(max(.001f,px*256.f)),0.f,8.f);
    float4 x = clamp(g.ink*63.f+32.f,.5f,63.5f);
    Grain made;
    made.ink = float4(CURVE(x.x,y).x,CURVE(x.y,y).y,CURVE(x.z,y).z,CURVE(x.w,y).w);
    made.grain = g.grain; made.turned = g.turned;
    made.grain.x = CURVE(clamp(g.grain.x*63.f+32.f,.5f,63.5f),y+9.f).x;
    return made;
}

// What lies between the dots of a piece: small things, each with a place, a size and a height in real millimetres. They
// lie in rows along the grain, and every row begins somewhere else. Where two meet the nearer one counts, so there is a
// crease. A hole is a bowl. Anything else rises towards one end, as flakes, fibres and leaves do. Gives the height from
// -1 to 1, its slope along and across, and a shade of its own. Below 1, `thin` is how wide a long one is that lies its own way. That of a hole says how little light gets into it.
inline float4 smallThing(float2 at, float2 size, float share, float lean, float thin, bool bowl, uint seed) {
    // None is quite straight. This bend stays with the thing, whatever else of it is seen.
    float2 p = at/size, a = p.yx*4.7f+float(seed)*.01f, b = p.yx*11.3f+float(seed)*.03f, bent = .235f*cos(a)+.226f*cos(b);
    p += .05f*sin(a)+.02f*sin(b);
    float row = floor(p.y-.5f), near = 9.f, full = saturate(10.f*share-9.f);  // where they cover all there is no gap between two
    float4 found = float4(0.f);
    for (int k=0;k<4;++k) {
        float line = row+float(k/2);
        uint key = 12582917u*uint(int(line))+seed*7368787u;
        float x = p.x-stoneHash(uint4(key)).x, cell = floor(x-.5f)+float(k%2);
        float4 dice = stoneHash(uint4(key+uint(int(cell)))+uint4(11u,1319u,7927u,31337u));
        // Where there are fewer, one shrinks to nothing. None reaches past the four that are asked.
        float there = saturate((share-.5f-dice.w)/max(1e-6f,min(.1667f,2.f*share))+.5f);
        float reach = (thin<1.f ? 1.3f : 1.f)*(.4f+.42f*dice.z)*sqrt(max(there,1e-6f)), shear = .6f*fract(dice.x*64.f)-.3f;
        float2 to = (float2(x-cell,p.y-line)-.5f-.6f*dice.xy)/reach;
        to += shear*to.yx;                                                      // one is longer this way, one that way
        float2 own = float2(1.f,0.f);
        if (thin<1.f) {
            float angle = 6.2831853f*fract(dice.x*4096.f);
            own = float2(cos(angle),sin(angle));
            to = float2(dot(own,to),(own.x*to.y-own.y*to.x)/thin);
        }
        float r = dot(to,to);
        if (r<near && there>0.f && share>0.f) {
            near = r;
            float u = saturate(1.f-r), t = saturate(1.2f*u), h = 2.5f*reach*there*(lean+(1.f-abs(lean))*(2.f*fract(dice.w*64.f)-1.f));
            float f = bowl ? (u<.2f ? u*u/.36f : (u-.1f)/.9f) : t*t*(3.f-2.f*t), df = bowl ? min(u/.18f,1.f/.9f) : 7.2f*t*(1.f-t);
            float2 tip = bowl ? float2(0.f) : float2(fract(dice.y*64.f)>.5f ? .7f : -.7f,1.4f*fract(dice.y*4096.f)-.7f);
            float up = 1.f+dot(tip,to);
            float2 g = h*(f*tip-2.f*df*up*to);
            if (thin<1.f) g = float2(own.x*g.x-own.y*g.y/thin,own.y*g.x+own.x*g.y/thin);
            found = float4(h*f*up,(g+shear*g.yx)/reach,bowl ? -there*saturate(3.f*u) : (2.f*fract(dice.z*64.f)-1.f)*there*max(full,t));
        }
    }
    found.yz = (found.yz+found.zy*bent.yx)/size;
    return found;
}
// All of them: what a recipe states in the first two bands, and four that carry on what the piece itself is like. A band
// fades before a dot is as wide as its things, across the grain and along it apart. `shown` is how much slope is seen.
struct Fine { float2 tilt, shown; float lift, own, dark; };
WHOLE Fine finer(float4 said, float4 like, float4 kind, float2 uv, float2 dx, float2 dy, float px, float dot_, float turned, float tone) {
    Fine sum;
    sum.tilt = float2(0.f); sum.lift = 0.f; sum.own = 0.f; sum.dark = 0.f; sum.shown = float2(0.f);
    float per = px/max(1e-12f,sqrt(max(dot(dx,dx),dot(dy,dy)))), blur = 4e-7f*length(uv);
    float rest = 1.f-.8f*said.z;                                                // what is stated takes the place of what is guessed
    for (int i=5;i>=0;--i) {
        bool named = i<2;
        if (named && said.z<=0.f) continue;
        float2 size = named ? said.yx*(i==0 || kind.w>0.f ? 1.f : .57f) : float2(abs(like.y),1.f)*dot_*pow(like.z,float(2-i));
        // Long things on what has no grain lie every way.
        const float thin = kind.w<0.f ? min(size.y/size.x,.99f) : 1.f;
        // Where the piece lies turned, so do they. The stated ones thin out one way as they come the other way.
        bool across = named ? kind.w>0.f && i==1 : turned*kind.w>.2f+.1f*float(i);
        float angle = like.w*(named ? float(i)*(1.f-kind.w) : float(i))+((like.y<0.f)!=across ? 1.570796f : 0.f);
        float2 way = float2(cos(angle),sin(angle)), side = float2(-way.y,way.x);
        float2 wide = float2(max(abs(dot(dx,way)),abs(dot(dy,way))),max(abs(dot(dx,side)),abs(dot(dy,side))))*per+blur;
        float show = fades(1.5f*(thin<1.f ? max(wide.x,wide.y)/size.y : max(wide.x/size.x,wide.y/size.y)));
        if (show<=0.f) continue;
        if (thin<1.f) size = float2(size.x);
        float share = named ? said.z*clamp(1.f+kind.y*tone,.1f,1.9f) : .99f;
        if (named && kind.w>0.f) share *= i==0 ? 1.f-smoothstep(.2f,.8f,turned) : smoothstep(.2f,.8f,turned);
        bool bowl = named && said.w>0.f;
        float lean = named ? -sign(said.w) : kind.x;
        float4 one = smallThing(float2(dot(uv,way),dot(uv,side)),size,share,lean,thin,bowl,uint(i));
        float there = min(1.f,share);
        float high = one.x-lean*there*(bowl ? .28f : thin<1.f ? .79f*thin : .36f), power = rest*pow(.78f,float(5-i));
        float square = lean*lean+(1.f-abs(lean))*(1.f-abs(lean))*.4f, steep = bowl ? 3.2f : thin<1.f ? 5.75f*(thin+1.f/thin) : 6.6f, long_ = 1.f+size.y*size.y/(size.x*size.x);
        float height = named ? abs(said.w)*(i==0 || kind.w>0.f ? 1.f : .57f) : like.x*rest*pow(.85f,float(5-i))*size.y/sqrt(steep*square*long_);
        sum.tilt += show*height*(one.y*way+one.z*side);
        sum.shown += show*show*height*height*steep*square*there*(way*way/(size.x*size.x)+side*side/(size.y*size.y));
        if (bowl) sum.dark += show*kind.z*(one.w+.43f*there);
        else if (named) sum.own += show*one.w;
        else { sum.lift += show*power*high; sum.own += show*power*one.w; }
    }
    return sum;
}

inline float lastDecade(float4 spec) { return spec.w>0.f ? min(0.f,ceil(log2(.0125f/spec.y)*.30103f)) : 0.f; }
inline float closeDetail(float px, float finest) { return 1.f-smoothstep(.15f,.45f,px*256.f/finest); }

inline Matter coreMatter(PIECES, int id, float3 q, float px, float up, float edge, float3 weather, float tile, float water, float3 dyed, Step along) {
    // Water from 0 to 1 says how much of it reaches a wall that sheds its paint by itself. Below zero nobody knows.
    // What is painted another color says by how much. Rust keeps its own under any paint, and dust is never brighter than itself.
    float4 spec = ROW(id,0), dye = ROW(id,1), mean = ROW(id,2), unit = ROW(id,3);
    float4 mortar = ROW(id,4), age = ROW(id,5), coat = ROW(id,6), axis = ROW(id,7);
    float4 finish = ROW(id,15), coat2 = ROW(id,16), local = ROW(id,17);
    float3 qx = along.x, qy = along.y;
    float3 face = abs(cross(qx,qy));
    float3 weight = max(float3(0.f),face-.52f*max(face.x,max(face.y,face.z)));
    weight /= max(1e-22f,weight.x+weight.y+weight.z);
    float gap = 0.f, die = 0.f, rim = 0.f, warm = 0.f, deep = 0.f;
    float2 swell = float2(0.f);
    // A roof or street already has joints. Cut a different face for each tile.
    float2 offset = float2(0.f);
    if (tile>=0.f) { unit.w = 0.f; offset = spec.y*fract(tile*float2(17.f,61.f)); }
    // The most detailed visible decade stays anchored while another comes into focus.
    // The finest is a hand wide or less. What is smaller than its dots are small things of their own.
    float least = lastDecade(spec), finest = spec.y*pow(10.f,least);
    float close = closeDetail(px,finest);
    // Far from the origin the numbers themselves come in steps.
    px = mix(px,max(px,2.4e-7f*max(abs(q.x),max(abs(q.y),abs(q.z)))),close);
    float band = spec.w*log2(max(.000001f,px*275.f/spec.y))*.30103f;
    if (close==1.f) band = max(least,band);
    float size = spec.y*pow(10.f,floor(band));
    float blend = smoothstep(.28f,.72f,fract(band));
    if (band<least) blend = mix(blend,1.f,close);
    if (blend==1.f) { size *= 10.f; blend = 0.f; }
    Grain g, wider, distant;
    distant.ink = distant.grain = float4(0.f); distant.turned = 0.f;
    g.ink = g.grain = wider.ink = wider.grain = float4(0.f);
    g.turned = wider.turned = 0.f;
    // On a slope the piece comes from two or three sides. Like the corners of one side their squares sum to one, or it pales.
    // Where two of them show the same place of it they are one picture, and just add up.
#ifdef __METAL_VERSION__
    float3 apart_ = (q-q.yzx)*(q-q.yzx);
    float3 twin = 2.f*weight*weight.yzx*exp(-min(float3(50.f),float3(apart_.xy,apart_.x+apart_.y)/(.0006f*size*size)));
    float even = 1.f/sqrt(max(1e-22f,dot(weight,weight)+twin.x+twin.y+twin.z));
#else
    float even = 1.f;
#endif
    float2 tilt = float2(0.f);
    float2 bumps = float2(0.f);
    float3 shade = float3(1.f);
    float2 shown = float2(0.f);
    float dull = 0.f;

#ifdef __METAL_VERSION__
    for (int side=0;side<3 && max(weight.x,max(weight.y,weight.z))>0.f;++side)
#endif
    {
        int plane = weight.z>max(weight.x,weight.y) ? 2 : weight.y>weight.x ? 1 : 0;
#ifdef __METAL_VERSION__
        float part = unit.w>0.f ? 1.f : weight[plane];
        weight[plane] = 0.f;
#else
        // A second loop around the three patches drops some GL drivers to software.
        float part = 1.f;
#endif
        float2 uv = plane==2 ? q.xy : plane==1 ? q.xz : q.yz;
        uv = uv*axis.x+float2(-uv.y,uv.x)*axis.y;
        float2 dx = plane==2 ? qx.xy : plane==1 ? qx.xz : qx.yz;
        float2 dy = plane==2 ? qy.xy : plane==1 ? qy.xz : qy.yz;
        float2 lean = float2(0.f);
        if (unit.w>1.f) {
            // A heap of pieces, no two of a shape. Each reaches to halfway to its neighbours and rounds off where three meet.
            float small = min(unit.x,unit.y), aa = px/small, fade = 1.f-smoothstep(.2f,.8f,aa);
            gap = .1f+unit.z/small; deep = .3f;
            float2 home = floor(uv/unit.xy);
            if (fade>0.f) {
                float2 at = home, own = float2(0.f);
                float best = 1e9f, sum = 1e-9f;
                for (int k=0;k<9;++k) {
                    float2 c = at+float2(float(k%3-1),float(k/3-1)), r = heapAt(c)*unit.xy-uv;
                    if (dot(r,r)<best) { best = dot(r,r); own = r; home = c; }
                }
                for (int k=0;k<9;++k) if (k!=4) {
                    float2 r = heapAt(home+float2(float(k%3-1),float(k/3-1)))*unit.xy-uv-own;
                    r *= 2.f/dot(r,r);
                    float x = max(0.f,-dot(own,r)), x3 = x*x*x;
                    sum += x3*x3*x;
                    lean += x3*x3*r;
                }
                float s = pow(sum,1.f/7.f), brink = 1.f-unit.z/small;
                gap = mix(gap,smoothstep(brink-aa-.03f,brink+aa+.03f,s),fade);
                deep = mix(deep,smoothstep(.5f,1.1f,s),fade);
                lean *= -fade*(1.f-gap)*.5f*small*(s/sum)*s/sqrt(1.12f-min(1.f,s*s));
            }
            float4 seed = stoneHash(uint(int(home.x))+317u*uint(int(home.y))+uint4(0,9,47,31));
            die = seed.z*fade; warm = .3f*seed.w*fade;
            offset = seed.xy*spec.y;
            weight = float3(0.f);
        } else if (unit.w>0.f) {
            float fine = bed(q*94.f,px*94.f);
            float2 block = (uv+.42f*unit.z*fine)/unit.xy+float2(.31f,.18f);
            block.x += local.w*floor(block.y);
            float2 d = (.5f-abs(fract(block)-.5f))*unit.xy;
            // Integrate both edges of the joint. When a pixel spans a course it gets its share of lime.
            float aa = max(mix(.16f,.03f,close)*unit.z,.66f*px);
            float2 fade = 1.f-smoothstep(.23f*unit.xy,.91f*unit.xy,float2(px));
            float2 joint = mix(min(float2(1.f),unit.z/unit.xy),
                saturate((.5f*unit.z+aa-d)/(2.f*aa))-saturate((aa-.5f*unit.z-d)/(2.f*aa)),fade);
            gap = 1.f-(1.f-joint.x)*(1.f-joint.y);
            rim = (1.f-smoothstep(.34f*unit.z,1.25f*unit.z+aa,min(d.x,d.y)))*fade.y*min(1.f,unit.z/aa);
            float4 seed = stoneHash(uint(int(floor(block.x)))+317u*uint(int(floor(block.y)))+uint4(0,9,47,31));
            // Keep the unresolved bevel shade and the variance of the bricks sharing the pixel.
            rim += .74f*(1.f-fade.y)+.21f*smoothstep(.08f,.67f,px/max(.0001f,unit.z));
            die = seed.z*sqrt(fade.x*(.76f+.24f*fade.y));
            if (local.z>0.f) {
                // Rounded over the shorter way across, so a long piece is a pole and a square one a cushion.
                float half_ = .5f*min(unit.x,unit.y);
                float2 a = max(float2(0.f),1.f-d/half_), a3 = a*a*a;
                float sum = 1e-9f+dot(a3,a3), s = pow(sum,1.f/6.f), show = fade.x*fade.y;
                deep = mix(.3f,smoothstep(.5f,1.1f,s),show);
                lean = -show*(1.f-gap)*sign(fract(block)-.5f)*a3*a*a*(s/sum)*s/sqrt(1.12f-min(1.f,s*s));
            }
            offset = seed.xy*spec.y;
            weight = float3(0.f);
        }
        if (local.z>0.f) {
            lean = local.z*(lean*axis.x+float2(lean.y,-lean.x)*axis.y);
            swell += float2(dot(lean,dx),dot(lean,dy));
        }
        if (gap>0.f) {
            int fill = int(finish.x);
            float4 lime = ROW(fill,0);
            float width = max(.02f,unit.z*9.f);
            float4 sand = PIECE((uv+offset)/width,int(lime.x)*2+1,clamp(log2(px*256.f/width),0.f,8.f))-.5f;
            mortar.xyz *= max(.1f,1.f+3.f*sand.w-sand.x);
            tilt += gap*ROW(fill,2).w*float2(dot(sand.yz,dx),dot(sand.yz,dy));
        }
        bool whole = unit.w>0.f && spec.w==0.f && max(unit.x,unit.y)<=size;
        float2 flip = whole ? sign(offset) : float2(1.f);
        uv = uv*flip+offset+(spec.z>1.f ? .5f*size : 0.f);
        Grain a = printPiece(pieces,curves,spec,uv/size,px/size,whole || spec.z>1.f);
        Grain b;
        if (blend>0.f) b = printPiece(pieces,curves,spec,uv/(size*10.f),px/(size*10.f),false);
        // At a distance each projection has its own contrast before the sides are put together.
        Grain faceInk = curved(pieces,curves,a,spec,px/size);
        if (close<1.f) {
            Grain farInk = faceInk;
            if (blend>0.f) {
                Grain other = curved(pieces,curves,b,spec,px/(size*10.f));
                farInk.ink = mix(farInk.ink,other.ink,blend);
                farInk.grain = mix(farInk.grain,other.grain,blend);
            }
            distant.ink += part*farInk.ink;
            distant.grain += part*farInk.grain;
        }
        float2 grad = (blend>0.f ? mix(a.grain.yz,b.grain.yz,blend) : a.grain.yz)*flip;
        grad = grad*axis.x+float2(grad.y,-grad.x)*axis.y;
        float nearPart = unit.w>0.f ? part : part*even;
        tilt += mix(part,nearPart,close)*(1.f-gap)*float2(dot(grad,dx),dot(grad,dy));
        part = nearPart;
        if (blend>0.f) {
            wider.ink += part*b.ink;
            wider.grain += part*b.grain;
        }
        // Mortar has small things of its own.
        int of = gap>.5f ? int(finish.x) : id;
        if (close>0.f && ROW(of,19).z>0.f) {
            float much = part*close*abs(1.f-2.f*gap);
            float2 ex = (dx*axis.x+float2(-dx.y,dx.x)*axis.y)*flip, ey = (dy*axis.x+float2(-dy.y,dy.x)*axis.y)*flip;
            Fine f = finer(ROW(of,18),ROW(of,19),ROW(of,21),uv,ex,ey,px,(of==id ? finest : ROW(of,0).y)/256.f,a.turned,faceInk.ink.z);
            bumps += much*float2(dot(f.tilt,ex),dot(f.tilt,ey));
            shade += much*(ROW(of,20).xyz*f.lift+ROW(of,20).w*f.own+f.dark);
            dull += much*max(0.f,-f.dark);
            shown += much*much*f.shown;
        }
        g.ink += part*a.ink;
        g.grain += part*a.grain;
    }
    if (close>0.f) {
        g = curved(pieces,curves,g,spec,px/size);
        if (blend>0.f) {
            wider = curved(pieces,curves,wider,spec,px/(size*10.f));
            g.ink = mix(g.ink,wider.ink,blend);
            g.grain = mix(g.grain,wider.grain,blend);
        }
        g.ink = mix(distant.ink,g.ink,close);
        g.grain = mix(distant.grain,g.grain,close);
    } else g = distant;
    float3 ink = g.ink.x*ROW(id,12).xyz+g.ink.y*ROW(id,13).xyz+g.ink.z*ROW(id,14).xyz;
    float depth = clamp(-g.ink.w*148.f-1.7f*g.grain.w,-1.f,1.f);
    float field = .62f*bed(q*.81f+3.67f,px*.81f)+.73f*bed(q*5.f+4.38f,px*5.f);
    float crack = smoothstep(.08f,.68f,depth+.34f*field)*age.y;
    float3 color = dye.xyz*max(float3(.045f),1.f+dye.w*ink/max(mean.xyz,float3(.002f)));
    Matter m;
    m.glow = float3(0.f);
    if (axis.w>0.f) {
        float4 a = ROW(id,8), b = ROW(id,9);
        float pool = saturate(.47f+field+.45f*depth);
        float vein = 1.f-smoothstep(0.f,.094f,abs(field+.12f*depth));
        color = mix(mix(a.xyz,b.xyz,pool),ROW(id,10).xyz,vein*a.w);
        m.glow = ROW(id,11).xyz*b.w*crack*crack;
    }
    float years = saturate(age.w+abs(weather.x)/55.f);
    if (finish.z>0.f && px<2.f*finish.z) {
        float crystal = bed(q/finish.z,0.f)+.44f*bed(q*2.37f/finish.z,0.f)+.34f*bed(q*.19f/finish.z,0.f);
        float quartz = smoothstep(.09f,.32f,crystal), mica = smoothstep(-.32f,-.12f,crystal);
        float3 mineral = mix(float3(.006f),mix(color,float3(.32f,.28f,.24f),quartz),mica);
        color = mix(color,mineral,1.f-smoothstep(.05f,2.f,px/finish.z));
    }
    float pit = .39f*depth+.77f*gap+field+.18f*edge;
    float reach = mix(1.f,smoothstep(-.08f,.08f,q.z*local.y+.055f*field),abs(local.y));
    float wet = saturate(coat.x*reach+weather.y)*saturate(.78f+.22f*up+pit);
    m.wet = wet;
    float moss = saturate(age.z*2.f+years*.67f);
    float rust = smoothstep(.57f,1.08f,pit+coat.y+years*.44f)*saturate(2.f*coat.y+age.x*years);
    float dust = saturate(coat.z+years*.24f)*saturate(.26f+pit+.67f*up);
    float snow = weather.z*smoothstep(.27f,.75f,up+.42f*pit);
    float salt = saturate(coat2.z*(.8f+pit+.31f*up));
    float patina = max(coat2.y,age.x*age.z);
    float scale = 0.f, tuft = 0.f, stands = 0.f;
    float3 cushion = float3(0.f);
    float2 leaves = float2(0.f);
    color *= max(.08f,1.f+.76f*die*min(1.f,2.5f*dye.w)-.24f*rim-.61f*crack-.24f*max(depth,0.f));
    color *= max(float3(.2f),1.f+warm*float3(1.f,.1f,-.9f));
    color = mix(color,mortar.xyz*(.68f+.47f*field-.23f*depth),gap)*(1.f-.62f*local.z*deep)*max(float3(.12f),shade);
    if (finish.w+patina+coat2.x>0.f) {
        float drip = bed(q*float3(8,8,.64f)+.23f*field,px*6.f);
        float stain = .51f*drip+field+.43f*bed(q*.27f,px*.27f);
        color *= clamp(1.f-finish.w*(.13f+1.26f*stain)*(water<0.f ? 1.f : .3f+.6f*water),.26f,1.36f);
        if (coat2.x>0.f && water<0.f) {
            float grit = bed(q*34.f,px*34.f);
            float2 stone = (float2(q.x+q.y,q.z)+.026f*grit)/float2(.43f,.22f);
            stone.x += .5f*floor(stone.y);
            float2 joint = abs(fract(stone)-.5f);
            float chip = smoothstep(.39f,.49f,max(joint.x,joint.y));
            scale = smoothstep(.72f,.81f,stain+.23f*grit+.51f*years+.22f*coat2.x+.12f*depth);
            color = mix(color,float3(.23f,.16f,.11f)*(.87f+.57f*grit-.51f*chip),scale);
            scale *= 1.f+.63f*chip;
        }
        patina *= smoothstep(.43f,.87f,patina+1.43f*drip+field+.27f*depth+.16f*edge);
    }
    float3 sand = float3(.29f,.22f,.15f);
    if (dyed.x!=1.f) sand = min(sand/max(float3(.02f),dyed),sand*dye.xyz/max(.01f,dot(dye.xyz,float3(.2126f,.7152f,.0722f))));
    color = mix(color,float3(.28f,.061f,.014f)/max(float3(.02f),dyed),rust);
    color = mix(color,sand,dust);
    if (moss>0.f) {
        // Turned off the axes, or its edges run along them in steps.
        float3 turned_ = float3(dot(q,float3(.7071f,.4082f,.5774f)),dot(q,float3(-.7071f,.4082f,.5774f)),dot(q,float3(0.f,-.8165f,.5774f)));
        float by = close*(1.f-smoothstep(.0002f,.0006f,px));
        float4 small = float4(0.f);
        if (by<1.f) {
            tuft = bed(q*53.f,px*53.f)+.59f*bed(q*224.f,px*224.f);
            small = bedSlope(q*197.f,px*197.f);
        }
        if (by>0.f) {
            tuft = mix(tuft,bed(turned_*53.f,px*53.f)+.59f*bed(turned_*224.f,px*224.f),by);
            float4 tips = bedSlope(turned_*197.f,px*197.f);
            tips.yzw = float3(dot(tips.yzw,float3(.7071f,-.7071f,0.f)),.4082f*(tips.y+tips.z)-.8165f*tips.w,.5774f*(tips.y+tips.z+tips.w));
            small = mix(small,tips,by);
        }
        moss *= (1.f-age.x)*smoothstep(.76f,1.07f,field+.19f*depth+.63f*gap+age.z+.48f*up+.22f*wet+.32f*tuft+1.12f*bed(q*9.f,px*9.f));
        // Moss stands on what it covers: cushions a centimetre across, dark between and yellow at their tips.
        float4 broad = bedSlope(q*83.f,px*83.f);
        float clump = broad.x+.5f*small.x;
        float3 green = mix(float3(.052f,.081f,.012f),float3(.115f,.14f,.021f),smoothstep(.05f,.45f,clump));
        // Close up it is leaves as thin as threads. They lie over one another in every direction and rise to their tips.
        if (moss<=.02f) by = 0.f;
        if (by>0.f) {
            int plane = face.z>max(face.x,face.y) ? 2 : face.y>face.x ? 1 : 0;
            float2 dx = plane==2 ? qx.xy : plane==1 ? qx.xz : qx.yz, dy = plane==2 ? qy.xy : plane==1 ? qy.xz : qy.yz;
            Fine f = finer(float4(.0006f,.0019f,1.f,-.0004f),float4(.7f,4.f,2.f,1.1f),float4(.35f,0.f,0.f,-1.f),plane==2 ? q.xy : plane==1 ? q.xz : q.yz,dx,dy,px,.0009f,0.f,0.f);
            green *= max(.15f,1.f+by*(.8f*f.lift+.35f*f.own));
            // Where it ends single leaves reach out over the bare stone.
            moss = saturate(moss+3.f*by*moss*(1.f-moss)*(f.lift+2.f*moss-1.f));
            leaves = by*moss*moss*float2(dot(f.tilt,dx),dot(f.tilt,dy));
        }
        stands = moss*mix(1.f,moss*moss,by);
        cushion = (broad.yzw*(.0065f*83.f)+small.yzw*(.0065f*.5f*197.f))*stands;
        color = mix(color,green*max(.12f,.91f+field+1.12f*tuft+.9f*min(clump,0.f)),moss);
    }
    color = mix(color*(1.f-.52f*wet)*(1.f-.53f*age.x*age.z),float3(.184f,.46f,.398f)*(.89f+field+.27f*depth),patina);
    color = mix(color,float3(.72f,.64f,.48f),coat2.w*saturate(.49f+.51f*up-pit));
    color = mix(color,float3(.015f,.009f,.006f),reach*local.x);
    m.color = mix(color,float3(.81f,.87f,.94f),max(snow,salt));
    float rough = mortar.w+(g.grain.x-finish.y)*min(1.f,2.f*mortar.w);
    // Seen from afar their slopes are part of the shine. What shows as slope is taken out of it again, as far as it goes
    // both ways: the shine is as wide along a scratch as across it.
    if (close>0.f) { float whole = rough*rough*rough*rough; rough = sqrt(sqrt(max(.5f*whole,whole-2.f*min(shown.x,shown.y)))); rough += dull; }
    rough = clamp(rough+.29f*(gap+rust+dust),.055f,1.f);
#ifdef RUNS_OFF
    m.rough = mix(mix(rough,mix(.45f*rough,.09f,smoothstep(.5f,.95f,up)),wet),.88f,max(moss,patina));
#else
    m.rough = mix(mix(rough,.09f,wet),.88f,max(moss,patina));
#endif
    m.metal = age.x*(1.f-rust)*(1.f-gap)*(1.f-patina);
    m.depth = depth+rim;
    m.slope = (tilt*2.f*mean.w+swell)*(1.f-.7f*moss)+bumps*(1.f-moss)+leaves+float2(dot(cushion,qx),dot(cushion,qy))+along.whole*slope(.0045f*stands-.009f*scale-unit.z*(.23f*rim+.07f*gap));
    return m;
}
inline Matter coreMatter(PIECES, int id, float3 q, float px, float up, float edge, float3 weather, float tile, float water, float3 dyed) {
    return coreMatter(pieces,curves,id,q,px,up,edge,weather,tile,water,dyed,stepOf(q));
}

// Two conformal discs meet on the rim. A large mark can cross a pole without a pinch.
inline float3 photograph(float3 q, float radial) {
    if (radial>.0001f) return q;
    return float3(q.x,0.f,q.z)*(1.45f/(1.f+abs(q.y)/max(.00001f,length(q))));
}

inline Matter strata(PIECES, float3 q, float px, int code, float3 tint, float up, float edge, float3 weather, Step along) {
    int id = code-32, cover = int(ROW(id,6).w);
    Matter m, snow;
    // One copy of all there is, gone through again for what lies on it. With two, Apple's compiler stops at the largest daylight shader.
    for (int k=0;k<(cover>0 ? 2 : 1);++k) {
        Matter one = coreMatter(pieces,curves,k!=0 ? cover : id,q,px,up,edge,weather,-1.f,-1.f,float3(1.f),along);
        if (k!=0) snow = one;
        else m = one;
    }
    m.color *= tint; m.glow *= tint;
    if (cover>0) {
        float drift = .46f*bed(q*.37f,px*.37f)+.36f*bed(q*3.7f,px*3.7f)+.31f*bed(q*24.f,px*24.f);
        float amount = smoothstep(.39f,.69f,up+drift+.23f*m.depth);
        m.color = mix(m.color,snow.color,amount); m.glow = mix(m.glow,snow.glow,amount);
        m.wet = mix(m.wet,snow.wet,amount);
        m.rough = mix(m.rough,snow.rough,amount); m.metal = mix(m.metal,snow.metal,amount);
        m.slope = mix(m.slope,snow.slope,amount)+along.whole*slope(amount)*.0017f;
    }
    return m;
}
inline Matter strata(PIECES, float3 q, float px, int code, float3 tint, float up, float edge, float3 weather) {
    return strata(pieces,curves,q,px,code,tint,up,edge,weather,stepOf(q));
}

// A slope that turns from the lens is hidden by what rises before it. It shows no further than edge on.
inline float3 seenFrom(float3 n, float3 v) { return normalize(n+v*max(0.f,.08f-dot(n,v))); }

inline float3 reliefNormal(float3 n, float3 x, float3 y, float2 h) {
    float3 u = cross(y,n), v = cross(n,x);
    float det = dot(x,u);
    float3 g = (u*h.x+v*h.y)*sign(det)/max(abs(det),1e-16f);
    return normalize(n-g*rsqrt(1.f+dot(g,g)*.72f));
}
// Rough at every distance: four octaves that follow the width of a dot, each fading in before the last is gone.
inline float ragged(float3 p, float span) {
    float e = log2(.35f/max(span,1e-5f)), k = floor(e), part = e-k, sum = 0.f;
    for (int i=0; i<5; ++i) sum += (i==0 ? part : i==4 ? 1.f-part : 1.f)*bed(p*exp2(k-float(i))+float(i)*7.3f,0.f);
    return sum;
}
// Rock breaks into blocks of no one shape. How near a point is to where two of them meet. A lattice of boxes, cut by
// flat ground, showed its lines and read as weaving.
inline float joint(float3 p) {
    float3 low = floor(p-.5f);
    float first = 9.f, second = 9.f, third = 9.f;
    for (int k=0; k<8; ++k) {
        float3 at = low+float3(float(k&1),float((k>>1)&1),float(k>>2));
        uint3 i = uint3(int3(at));
        float3 d = at+.5f+.9f*stoneHash(uint4(i.x+317u*i.y+12582917u*i.z)+uint4(0u,2654435769u,1013904242u,3664627755u)).xyz-p;
        float r = dot(d,d);
        third = min(third,max(second,r));
        second = min(second,max(first,r));
        first = min(first,r);
    }
    // Where three or more blocks meet, the joint thins, or the corners gather into dark stars.
    return .5f*(sqrt(second)-sqrt(first)) + .05f*(1.f-smoothstep(0.f,.3f,sqrt(third)-sqrt(first)));
}
inline Matter outcrop(Matter m, float3 p, float span, float3 dye, float area, float radius, float up) {
    // Bare ground has no tufts or hay to mottle it, and keeps an even colour.
    // From 1 to 2 it is how much soil lies on the rock, up to 3 how much of that is the sand of a beach.
    float grows = radius>3.5f ? .15f : 1.f-.85f*saturate(radius-2.f);
    float soil = saturate(radius-(radius>3.5f ? 4.f : 1.f));
    float3 x = dfdx(p), y = dfdy(p);
    float3 strata = float3(p.xy,p.z+.17f*p.x-.07f*p.y);
    float fold = bed(strata*float3(.001f,.001f,.004f),span*.004f);
    float band = bed(strata*float3(.003f,.003f,.041f)+fold,span*.041f);
    // A pair of oblique joint sets split the beds, including their undersides.
    float3 wall = float3(p.x+.32f*p.y+.14f*p.z,p.y-.32f*p.x-.17f*p.z,strata.z);
    float4 crack = bedSlope(wall*.009f,span*.009f);
    float4 chip = bedSlope(wall*.043f+.6f*crack.x,span*.043f);
    float4 grit = bedSlope(wall*.19f+.6f*chip.x,span*.19f);
    float seam = crack.x+.48f*chip.x+.26f*grit.x;
    float3 g = sign(seam)*(.62f*crack.yzw+.46f*chip.yzw+.36f*grit.yzw);
    float flakes = bed(wall*.62f,span*.62f)+bed(wall*2.7f,span*2.7f);
    // Split each bed at a different offset. The same planes continue around corners and under a roof.
    float split = 0.f, shelf = 0.f, relief = 0.f;
    for (float f=.087f; f*span<.75f && f<140.f; f*=3.81f) {
        float3 cell = wall*float3(.47f,.61f,1.f)*f;
        float4 bend = bedSlope(cell*1.3f,f*span);
        float warp = bend.x*.31f+.095f*flakes;
        cell.z += warp;
        cell.xy += .67f*bed(float3(floor(cell.z),f,1),0.f)+warp;
        float cut = joint(cell+.07f*bend.yzw);
        float strength = fades(span*f)*smoothstep(-.21f,.34f,bed(cell*.72f+8.f,span*f)+.34f*flakes);
        float edge = strength*(1.f-smoothstep(0.f,.066f+span*f,cut));
        split += edge;
        float ledge = strength*bed(floor(cell)+smoothstep(.05f,.95f,fract(cell)),span*f);
        shelf += ledge;
        relief += (.14f*ledge-.032f*edge)/f;
    }
    float hold = up+.17f*m.depth+.22f*band-.26f*seam+.17f*grit.x+.13f*fold+.16f*shelf;
    float snow = smoothstep(.43f,.72f,hold+.086f*(area-3.f))*smoothstep(2.52f,3.42f,area+.35f*band-.35f*seam);
    // Snow lies or it does not. What was a haze between the two is how likely it is.
    float torn = ragged(float3(strata.xy,strata.z*1.8f),span);
    snow = smoothstep(.36f,.64f,snow+.62f*torn*smoothstep(0.f,.3f,snow));
    float stain = .86f+(.42f*fold+.35f*band+.27f*seam+.47f*grit.x+.3f*torn*(1.f-soil))*mix(1.f,grows,soil);
    float face = max(.14f,1.f+.51f*flakes+.76f*shelf-.65f*split);
    float turf = bed(p*7.f,span*7.f)+bed(p*39.f,span*39.f);
    float hay = bed(p*.067f,span*.067f)+bed(p*.016f,span*.016f);
    float field = max(.18f,.98f+(.81f*flakes+.71f*turf+.53f*hay)*grows);
    m.rough = mix(m.rough,.86f+.12f*turf,soil);
    m.color = mix(dye*max(.19f,stain)*mix(face,field,soil)*(.32f+2.7f*m.color),
                  float3(.72f,.82f,.99f)*(.85f+.38f*seam+.22f*band+.19f*grit.x),snow);
    m.slope = mix(m.slope+float2(dot(x,g),dot(y,g))*.58f+clamp(slope(relief),-span,span),
                  slope(turf)*.009f+slope(flakes)*.065f,soil)*(1.f-.78f*snow);
    // Wind draws bare sand into ripples.
    if (grows<1.f) m.slope += (1.f-grows)*1.176f*slope(.011f*sin(14.f*dot(p.xy,float2(.9f,.43f))+7.f*bed(p*.8f,span*.8f))*fades(span*3.f))*soil*(1.f-snow);
    return m;
}

// Slide a window over fixed world octaves. A drift becomes a fleck long before it disappears.
inline Matter deposits(Matter m, float3 p, float span, float3 dye, float area, float radius, float tide, float time, float damp, float3 eye, float2 wind) {
    float3 x = dfdx(p), y = dfdy(p);
    if (area<=0.f && radius<=0.f) return m;
    float3 axis = float3(.424264f,.565685f,.707107f);
    float3 q = p-2.f*axis*dot(p,axis);
    if (area<0.f) {
        // Same farmsteads as parcels(). Filter the drill separately from the field.
        float2 a = p.xy/-area;
        float2 uv = float2(a.x+.23f*sin(.83f*a.y+.37f*a.x)+.13f*cos(1.7f*a.y-.4f*a.x),
                           .75f*a.y+.18f*sin(1.32f*a.x+.41f*a.y));
        float first = 8.f, second = 8.f, lot = 0.f;
        for (int i=0; i<9; ++i) {
            float2 c = floor(uv+.5f)+float2(i%3-1,i/3-1);
            float k = dot(c,float2(7.17f,13.43f));
            float2 delta = uv-c-.41f*sin(float2(k,3.8f*k));
            float d = dot(delta,delta);
            if (d<first) lot = k;
            second = min(second,max(first,d));
            first = min(first,d);
        }
        float edge = -.5f*area*(sqrt(second)-sqrt(first));
        float angle = 1.5f*sin(lot*1.31f);
        float across = -area*dot(uv,float2(cos(angle),sin(angle)));
        float field = (1.f-saturate(damp/.42f))*(1.f-smoothstep(.09f,.48f,span/(-area)));
        float ridge = cos(6.283185f*across/radius)*field*fades(span/radius)*smoothstep(.5f,2.f,edge);
        float border = field*(1.f-smoothstep(.25f,1.45f+span,edge))*min(1.f,2.2f/span);
        float grain = bed(q*1.8f,span*1.8f)+bed(q*.27f,span*.27f)+bed(q*.049f,span*.049f)+bed(q*.012f,span*.012f);
        dye *= max(.12f,.87f+.56f*grain+.22f*ridge)*(1.f+field*sin(lot*5.2f)*float3(.16f,.13f,.09f));
        dye = mix(dye,float3(.19f,.128f,.064f)*(1.f+grain),border*.72f*step(.56f,sin(lot)));
        float grain_ = bed(q*.025f,span*.025f)+bed(q*.005f,span*.005f);
        float fallow = smoothstep(.16f,.46f,grain_+.31f*damp);
        dye = mix(dye,float3(.062f,.075f,.029f),.63f*fallow);
        m.color = mix(m.color,dye*(1.f-.52f*border),.86f);
        m.slope += float2(dfdx(ridge),dfdy(ridge))*radius*.038f;
        return m;
    }
    // The whole number says in eighths how much of it stands, like grass, and does not lie there in pieces. What stands hides
    // what is behind it, so seen low its spots are not drawn out sideways.
    const float stands = floor(radius)*.125f;
    radius = fract(radius);
    span = mix(span,.76f*sqrt(length(cross(x,y))),stands);
    float lod = .5f*log2(max(radius*.53f*(1.f-stands),span)), fade = smoothstep(0.f,1.f,fract(lod));
    float freq = .33f*exp2(-2.f*floor(lod));
    float4 field = float4(0.f);
    for (int i=0; i<5; ++i) {
        field += bedSlope(q*freq,0.f)*(i==0 ? 1.f-fade : i==4 ? fade : 1.f);
        freq *= .25f;
    }
    float3 g = field.yzw-2.f*axis*dot(field.yzw,axis);
    float grit = mix(bed(q*freq*1024.f,0.f),bed(q*freq*256.f,0.f),fade)*mix(1.f,.3f+.7f*eye.z,stands);
    float pile = saturate(area*(1.f+field.x));
    // Resolve the nearest piece, then leave its share of light and shade in the bank.
    const float sward = stands*saturate(area*(1.1f+.4f*field.x));
    pile *= 1.f-stands;
    if (span<2.2f*radius && pile>0.f) {
        float2 site = p.xy/(2.15f*radius)+.22f*g.xy, nearest = float2(2.f);
        for (int i=0; i<4; ++i) {
            float2 c = floor(site)+float2(i&1,i>>1);
            uint2 k = uint2(int2(c));
            float2 d = site-c-.92f*stoneHash(k.x+12582917u*k.y+uint4(0,317,0,0)).xy;
            if (dot(d,d)<dot(nearest,nearest)) nearest = d;
        }
        float edge = length(nearest)-.65f*sqrt(pile), blur = .024f+.15f*span/radius;
        float visible = 1.f-smoothstep(.4f,2.2f,span/radius);
        pile = mix(pile,1.f-smoothstep(-blur,blur,edge),visible);
        g.xy -= 6.f*visible*nearest;
    }
    // From above the eye reaches the dark between the blades. Low it meets their sides, and they face it.
    dye *= mix(float3(1.f),.36f+.44f*dye/max(dye.g,.001f),.75f*sward*eye.z)
         * (1.f+sward*(.03f*min(length(wind),4.f)*sin(dot(p.xy,float2(.28f,.17f))-1.7f*time+4.f*field.x)+.9f*grit-.37f));
    dye = mix(dye,float3(dye.g),.08f*sward);
    const float bumps = .08f+.31f*pile;
    pile = max(pile,sward);
    m.color = mix(m.color,dye*(.68f+.88f*grit),pile)*clamp(1.f+.4f*field.x+.32f*grit,.3f,1.65f);
    m.slope += bumps*float2(dot(g,x),dot(g,y))-.35f*sward*eye.xy;
    m.rough = mix(m.rough,.72f+.19f*grit+.5f*stands,pile);
    if (tide<.17f) {
        // Run up the bank quickly. The dark sand behind the retreating lip dries more slowly.
        float phase = time*2.7f+bed(p*1.7f,span*1.7f)*1.8f+.31f*sin(time*4.7f+p.y);
        float wash = .034f+.029f*sin(phase)+.011f*bed(p*6.f,span*6.f);
        float wet = 1.f-smoothstep(wash,.12f+.033f*sin(phase-1.7f),tide);
        float lip = wash-tide+.009f*bed(p*29.f+float3(0,0,time),span*29.f);
        float film = smoothstep(-.003f,.006f,lip);
        m.color = mix(m.color*(1.f-.42f*wet),float3(.046f,.098f,.113f),.72f*film);
        m.wet = max(m.wet,wet);
        m.rough *= 1.f-.4f*wet-.34f*film;
        float lace = bed(p*68.f+float3(0,0,time*2.f),span*68.f)+.65f*grit;
        // The line of froth is a centimetre wide. From far off a pixel holds only its share of it.
        float wide = max(.011f,span);
        float foam = (1.f-smoothstep(.001f,wide,abs(lip-.002f)))*(.012f/(wide+.001f))*smoothstep(-.24f,.21f,lace);
        m.color = mix(m.color,float3(.72f,.78f,.76f)*(.78f+grit),foam);
        m.slope += float2(dfdx(film),dfdy(film))*.0017f;
    }
    return m;
}
// The skin of a stream, a lake or the sea: its waves, how much of its bed one sees and the foam where it rushes.
inline float3 streaming(float3 p, float depth, float rush, float span, float time, float facing) {
    float3 q = p*float3(6.f,5.f,1.3f)+float3(0.f,.69f,3.2f)*time;
    float wave = bed(q,span*6.f)+.51f*bed(q*3.1f,span*18.f)+.34f*bed(q*8.f,span*48.f);
    return float3(wave,exp(-4.f*max(0.f,depth)/max(.36f,facing)),smoothstep(.23f,1.15f,rush*(.85f+.84f*wave)+.38f*wave));
}
inline Matter streamed(Matter m, float3 dye, float3 run, float rush) {
    m.color = mix(mix(float3(.009f,.034f,.038f),dye*(1.f+.42f*run.x),run.y),float3(.62f,.71f,.72f)*(1.f+.39f*run.x),run.z);
    m.rough = .18f+.54f*run.z;
    m.slope = slope(run.x)*(.011f+.024f*min(rush,1.f));
    return m;
}
// END MATTER
#if ASHEN_FOLK
// People's cloth is kept on its own. Taken into the surface it was more than Apple's compiler can build for people among others.
__attribute__((noinline)) static Matter folkCloth(PIECES, float3 q, float px, int code, float3 tint, float up, float3 weather, Step along, bool whole) {
    along.whole = whole ? 1.f : 0.f;                         // on its own, or the compiler stops at some of them
    return strata(pieces,curves,q,px,code,tint,up,0.f,weather,along);
}
#endif
#endif

inline float3 coreLamps(float3 radiance, float3 p, float3 ground, float3 n, float3 v, float2 pixel,
                       float3 base, float3 diffuse, float3 face, float metalness, float wide, float transmission,
                       bool smoke, bool unlit, constant CoreView &view
#if ASHEN_RT
                       , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                       ) {
    // The lens still sees the shape of the source in a glint. Its diffuse
    // light is already on the surface unless this is the mirror or a single draw.
    if (unlit || ASHEN_LIFE) return radiance;
    float3 r = reflect(-v,n);
    // Broad dielectric shine is already in the patch's reflectance.
    float sharp = ASHEN_DAY ? 1.f-smoothstep(.01f,.17f,wide)*(1.f-max3(face.r,face.g,face.b)) : 1.f;
    for (int i=0;i<int(view.room.x);++i) {
        CoreLamp lamp = view.lamps[i];
        float reach = lamp.from.w+length(lamp.to.xyz-lamp.from.xyz)+50.f*sqrt(max3(lamp.energy.x,lamp.energy.y,lamp.energy.z));
        if (distance(p,lamp.from.xyz)>reach) continue;
        float gain;
        float3 g = lampGlint(lamp,p,r,wide,gain), way = g*rsqrt(max(dot(g,g),1.e-10f));
        float3 shine = smoke ? float3(0) : lampLight(lamp,way,dot(g,g))*gain*sharp*coreGloss(n,v,way,wide,face,metalness);
        if (ASHEN_DAY && !smoke && max3(shine.x,shine.y,shine.z)<.0005f) continue;
        int count = ASHEN_DAY ? 1+int(7.f*saturate(30.f*max3(shine.r,shine.g,shine.b))) : max(1,int(ceil(12.f/view.shutter.w)));
        for (int k=0;k<count;++k) {
            float2 u = coreScatter(pixel,view.shutter.z*count+k);
            float far2;
            float3 q = lampPoint(lamp,p,u.x,u.y,far2), d = normalize(q-p);
            float3 light = shine;
            if (!ASHEN_DAY || smoke) light += lampLight(lamp,d,far2)*(smoke ? .23f*base : diffuse*(1.f-transmission)*saturate(dot(n,d)));
#if ASHEN_RT
            const float scale = coreScale(ground,view);
            light *= emitterRay(ground+n*(.00065f*scale),q,sceneAS,mesh,true,scale);
#endif
            radiance += light/float(count);
        }
    }
    return radiance;
}

#if ((ASHEN_PAINT && ASHEN_VEIL) || ASHEN_WORN) && !ASHEN_PATHS
#define ASHEN_PARTLY 1
// Which of the samples of a pixel a see-through surface covers.
struct CoreVeilResult {
    float4 direct [[color(0)]];
#if ASHEN_GI
    float4 bounce [[color(1)]];
#if ASHEN_DAY
    float4 face [[color(2)]];
    float4 travel [[color(3)]];
#endif
#endif
    uint covered [[sample_mask]];
};
#define CoreSurfaceResult CoreVeilResult
#endif
#if ASHEN_HIDDEN
#define CoreSurfaceResult void // only which pixels a see-through surface drops
#endif
#if ASHEN_CITY
// A town's surface is the longest thing its shader does: the walls, what they are made of, age, rain and snow. It is a
// function of its own, which leaves the shader that calls it room to grow. Only values go in and come back.
struct CityLook { float3 base, n, aglow, coat; float rough, metal, crease, reflection, wet; };

// Where a wall lets go of its paint and then of the render under it. Water does most of it, and `water` says how much
// comes here. Years do the rest. Large sheets, hands and crumbs come off, so no two holes are of a size.
struct Shed { float paint, coat, run; float3 brick; float under; };
inline Shed shed(float3 q, float2 face, float water, float years, float px) {
    float broad = bed(q*.57f+11.f,px*.57f), hand = bed(q*2.6f,px*2.6f), crumb = bed(q*9.f,px*9.f), grit = bed(q*41.f,px*41.f);
    float run = bed(q*float3(7.f,7.f,.5f)+.35f*hand,px*7.f);
    float due = years*(.07f+water*(.6f+.55f*run))+.5f*broad+.42f*hand+.28f*crumb+.1f*grit;
    float soft = .012f+.2f*smoothstep(.01f,.1f,px);
    Shed s;
    s.paint = smoothstep(.5f-soft,.5f+soft,due);
    s.coat = smoothstep(.68f-soft,.68f+soft,due+.25f*crumb);
    s.run = .62f*years*smoothstep(-.05f,.42f,water*(.55f+run)-.18f+.2f*hand);
    float2 brick = face/float2(.25f,.081f);
    brick.x += .5f*floor(brick.y);
    float2 gap = abs(fract(brick)-.5f);
    float joint = smoothstep(.41f,.47f,max(gap.x*1.04f,gap.y))*(1.f-smoothstep(.012f,.05f,px));
    s.brick = mix(float3(.25f,.115f,.072f)*(.7f+.55f*cityDie(floor(brick))),float3(.3f,.26f,.21f),joint);
    s.under = .86f+.5f*hand+.5f*crumb+.5f*grit-.35f*s.run;
    return s;
}

__attribute__((noinline)) static CityLook cityLook(CityIn in, constant CoreView &view, float3 n, float3 v, float3 px, float3 py, float footprint,
                                                   float3 climate, PIECES, float3 base, float3 aglow, float roughness, float crease) {
    const float4 data = in.data;
    float metalness = 0.f, moisture = 0.f;
    float3 topcoat = 0;
    citySurface(in,view,n,v,base,aglow,roughness,crease,topcoat);
#if ASHEN_PATHS
    // Keep lit rooms, signs and lenses. Pavement, walls and car paint only return what reaches them.
    const int kind = in.masonry&15, car = (in.masonry>>7)&31;
    if (kind!=2 && kind!=3 && kind!=11 && kind!=15)
        aglow = townBulb(kind,car,in.albedo,cityNight(view));
#endif
    if (topcoat.z>=1.f) { in.reflection = topcoat.z-1.f; topcoat.z = 0.f; }      // a wet road says how much it mirrors
    int recipeID = (in.masonry&15)==13 ? 0 : (in.masonry>>7)&31;     // a car says something else there
    if (recipeID==31) {
        float3 water = in.local*float3(1.2f,6.f,1.f)+view.zenithAndTime.w*.43f;
        n = reliefNormal(n,px,py,in.along.whole*slope(.026f*coreGrain(water)+.009f*coreGrain(water*3.f)));
        roughness = .13f;
        base = in.albedo*(.55f+.63f*coreGrain(water));
    } else if (recipeID<30 && (recipeID>0 || (in.masonry&15)==4 || (in.masonry&15)==5)) {
        int part = in.masonry&15;
        float lost = in.masonry>>24 ? 0.f : max(0.f,-view.world.x);
        float age = max(float((in.masonry>>12)&15)/15.f,saturate(lost*.024f));
        float broken = max(float((in.masonry>>16)&15)/15.f,saturate(lost*.014f));
        float close = 1.f-smoothstep(.054f,.14f,footprint);
        float3 q = in.local;
        float3 wallNormal = n*in.axes;
        float3 side = normalize(float3(-wallNormal.y,wallNormal.x,0)+1e-6f);
        float2 face = float2(dot(q,side),q.z);
        float relief = 0.f, cut = -1.f;
        float2 shift = 0.f;
        // Measure up the pitch, so the laps stay parallel to the eaves on a hip.
        if (part==5 && in.finish.y==0.f && footprint>=.12f) {
            base *= .38f;
        } else if (part==5 && in.finish.y==0.f) {
            // Rounded setts and the dirt between them. Break the row before cutting the joints.
            float grit = coreGrain(q*52.f)-.5f;
            float2 uv = (q.xy+.012f*grit+.025f*coreGrain(q*3.f))/float2(.23f,.142f);
            uv.x += cityDie(float2(floor(uv.y),1));
            float die = cityDie(floor(uv));
            cut = die;
            float2 edge = abs(fract(uv)-.5f);
            float gap = max(edge.x,edge.y)+.17f*min(edge.x,edge.y);
            float fade = 1.f-smoothstep(.01f,.12f,footprint);
            float top = 1.f-smoothstep(.39f,.55f,gap);
            float dirt = coreGrain(q*1.3f);
            base *= mix(.42f,.24f+top*(.18f+.27f*die+.14f*grit),fade)*(.67f+.57f*dirt);
            base *= mix(float3(.84f,.89f,.97f),float3(1.f,.91f,.76f),dirt);
            relief = fade*(.011f*top+.006f*die+.002f*grit);
            roughness = .71f-.28f*top+.19f*grit;
        } else if ((part==4 || part==5) && footprint>=.2f) {
            base *= .89f;
        } else if (part==4 || part==5) {
            int rule = int(round(in.finish.y));
            float2 unit = exp2((float2(rule&4095,rule>>12)-2048.f)/64.f);
            bool sheet = (rule>>12)==0;
            unit.y = sheet ? 8.f : unit.y;
            if (part==4) face.y /= max(.04f,length(wallNormal.xy));
            float detail = 1.f-smoothstep(.13f,.68f,footprint/min(unit.x,unit.y));
            float grit = coreGrain(q*33.f)-.5f;
            float2 uv = (face+.003f*grit+.009f*coreGrain(q*2.f))/unit;
            uv.x += sheet ? 0.f : .5f*floor(uv.y);
            float die = cityDie(floor(uv));
            cut = die;
            float2 tile = fract(uv);
            float2 gap = min(tile,1.f-tile)*unit;
            float joint = 1.f-smoothstep(.002f,.009f+footprint*.38f,sheet ? gap.x : min(gap.x,gap.y));
            float lip = sheet ? 0.f : exp(-tile.y*7.f);
            float wave = cos(tile.x*6.283185f);
            float lost = smoothstep(1.f,1.06f,die+.45f*broken);
            float shade = .71f+.4f*die+.16f*grit-.46f*joint-.36f*lip-.64f*lost;
            base *= mix(.89f,max(.09f,shade),detail);
            relief = detail*(sheet ? .018f*joint : .005f*(die-joint)-.011f*tile.y-.024f*lost+.002f*wave);
            if (part==4) {
                float damp = coreGrain(q*1.7f)+grit*.24f+.28f*lip-.3f*dot(n,view.directionAndPower.xyz);
                base = mix(base,float3(.066f,.089f,.017f)*(.9f+grit),age*smoothstep(.53f,.9f,damp));
            }
        }
        if (recipeID>0 && close>0.f) {
            int address = recipeID==29 ? int(data.x) : recipeID;
            float water = in.finish.x>=2.f ? in.finish.x-2.f : n.z<-.5f ? .5f : .22f;
            float3 own = ROW(address,1).xyz, plain = recipeID==29 ? float3(.46f) : max(float3(.035f),own);
            const bool laid = part==12 || (part==6 && in.finish.y>.5f);
            const Step along = laid ? Step{in.along.x.zxy,in.along.y.zxy,in.along.whole} : in.along;
            const float3 local = laid ? q.zxy : q;
            Matter skin = coreMatter(pieces,curves,address,local,footprint,n.z,0.f,float3(55.f*age,climate.yz),cut,water,base/plain,along);
            base *= mix(float3(1.f),skin.color/plain,close);
            float peel = ROW(address,16).x;
            if (peel>0.f && age>0.f) {
                Shed off = shed(q,face,water,age*(.5f+.6f*peel),footprint);
                base *= 1.f-close*off.run;
                base = mix(base,off.under*mix(own*.62f,off.brick,off.coat),close*off.paint);
                relief -= .0016f*off.paint+.009f*off.coat;
                skin.rough = mix(skin.rough,.93f,off.paint);
            }
            aglow += skin.glow;
            roughness = mix(roughness,skin.rough,close);
            metalness = skin.metal;
            moisture = close*skin.wet;
            shift = skin.slope;
        }
        if (close>0.f) n = seenFrom(reliefNormal(n,px,py,close*(in.along.whole*slope(relief)+shift)),v);
    }
    if (!ASHEN_SHINING && (view.world.x<0.f || view.climate.z>0.f || view.climate.w>0.f)) {
        float3 q = in.local;
        int part = in.masonry&15;
        float years = in.masonry>>24 ? 0.f : max(0.f,-view.world.x);
        float ruin = saturate(years/46.f), rooted = saturate(years/185.f);
        float patch = coreGrain(q*.63f), grit = coreGrain(q*12.f);
        if (view.world.x<0.f) aglow = 0.f;
        if (part==13 || part==11 || part==8 || part==9 || part==10) {
            float scale = smoothstep(.77f,1.21f,patch+.28f*grit+.51f*ruin);
            base = mix(base,float3(.19f,.057f,.019f)*(.25f+grit),scale*ruin);
            roughness = mix(roughness,.87f,scale*ruin);
            topcoat *= 1.f-ruin;
        }
        if (part==0 || part==1 || part==5) {
            float2 seam = abs(fract(q.xy*.24f+.17f*patch+.033f*grit)-.5f);
            float crack = 1.f-smoothstep(.004f,.023f+footprint*.17f,min(seam.x,seam.y));
            float soil = smoothstep(.63f,1.02f,patch+.22f*grit+.43f*rooted+.25f*crack);
            base = mix(base,float3(.088f,.119f,.026f)*(.22f+1.23f*grit),ruin*soil);
            base *= 1.f-ruin*(.22f+.68f*crack);
            float pool = ruin*(1.f-smoothstep(.26f,.32f,patch+.07f*grit));
            roughness = mix(roughness,.058f,pool);
            if (years>0.f) {
                in.reflection *= pool;
                roughness = mix(.82f,.12f,pool);
                topcoat.y = pool;
            }
        } else if (years>0.f && part!=13 && part!=7) {
            float drip = coreGrain(q*float3(1.7f,1.7f,.32f)+1.4f*patch+.28f*grit);
            float vine = smoothstep(.86f,1.06f,drip+.24f*patch+.19f*grit+.28f*rooted);
            base = mix(base*(1.f-.38f*ruin),float3(.057f,.124f,.019f)*(.24f+1.47f*grit),vine*ruin);
            topcoat *= 1.f-ruin;
        }
        const bool ground_ = part<2 || (part==6 && n.z>.7f);
        if (ground_ && view.climate.w>0.f) {
            // What is pressed goes grey and wet and lets the stone through. A slope in it catches the lamp beside it.
            float2 lies = trodden(q,in.finish.x,in.finish.y,in.masonry&64,part==0,footprint);
            float cover = saturate(view.climate.w*1.6f), fresh = smoothstep(.2f,.9f,lies.x);
            float3 slush = mix(base,float3(.33f,.35f,.38f)*(.7f+.5f*grit),.35f+.4f*patch);
            // Between the wheels it is grey with what they throw. What lamps leave out keeps the blue of the night sky.
            float3 white = float3(.66f,.75f,.88f)*(.93f+.1f*grit)*(part==0 ? .72f+.28f*smoothstep(.35f,.7f,patch+.2f*grit) : 1.f);
            base = mix(base,mix(slush,white,fresh),cover);
#if !ASHEN_PATHS
            aglow += base*cityNight(view)*cover*float3(.012f,.026f,.062f);
#endif
            roughness = mix(roughness,mix(.45f,.85f,fresh),cover);
            in.reflection *= 1.f-cover;
            const float e = max(.015f,.6f*footprint);
            float2 rise = float2(trodden(q+float3(e,0,0),in.finish.x,in.finish.y,in.masonry&64,part==0,footprint).y,
                                 trodden(q+float3(0,e,0),in.finish.x,in.finish.y,in.masonry&64,part==0,footprint).y)-lies.y;
            rise *= cover*(1.f-smoothstep(.06f,.3f,footprint))/e;
            rise *= min(1.f,.45f/max(1e-6f,length(rise)));       // snow does not stand steeper
            n = reliefNormal(n,px,py,float2(dot(rise,in.along.x.xy),dot(rise,in.along.y.xy)));
            n = normalize(n+v*max(0.f,.02f-dot(n,v)));      // a slope that faces away is hidden behind its own edge
        }
        if (!ground_ && part!=15) {
            float wet = view.climate.z*saturate(n.z+.15f);
            moisture = max(moisture,wet);
            roughness = mix(roughness,.19f,wet);
            base = mix(base*(1.f-(part>=4 && part<=6 ? 0.f : .28f)*wet),float3(.75f,.81f,.91f),view.climate.w*smoothstep(.29f,.82f,n.z+.26f*patch));
        }
    }
    return {base,n,aglow,topcoat,roughness,metalness,crease,in.reflection,moisture};
}
#endif

// The holes of a surface. Whatever lays down its depth first has to leave out the same pixels as the code that lights it.
#if ASHEN_MATTER
// Over a lip the skin of a stream parts in strands, and the falling sheet takes them on.
inline bool coreParted(CoreVaryings in, float3 n, float span, constant CoreView &view) {
    if (in.deposit.w < 5.f || in.albedo.x <= 0.f) return false;
    const float3 strand = float3(dot(in.local.xy,float2(n.y,-n.x))*7.f,view.zenithAndTime.w*1.7f,in.local.z*.6f);
    return in.albedo.x > .5f+.55f*bed(strand,span*7.f)+.3f*bed(strand*3.7f,span*26.f)+.2f*coreShuffle(in.position.xy,view.shutter.z);
}
#endif
#if !ASHEN_SOLID
// The mirrored picture reaches a little under the water, or the sky shows along every shore in it. Water itself is not in it.
inline bool coreUnder(CoreVaryings in, float3 px, float3 py, constant CoreView &view) {
    return view.viewportAndFlags.w < 0.f && (in.worldPoint.z < view.eyeAndPlane.w + .002f - 2.f*(abs(px.z)+abs(py.z)) || (in.reflection > 0.f && in.lies > .5f));
}
#endif
#if ASHEN_FOLK
inline bool coreThin(CoreVaryings in, constant CoreView &view) { return abs(in.finish.z+7.35f)<.01f && coreShuffle(in.position.xy,view.shutter.z)<.84f; }
#endif
#if ASHEN_GROW || ASHEN_MATTER || ASHEN_FOLK || !ASHEN_SOLID
fragment void coreHoles(CoreVaryings in [[stage_in]], constant CoreView &view [[buffer(1)]]) {
#if ASHEN_GROW
    if (in.finish.z < .19f && blade(in.finish).z <= 0.f) discard_fragment();
#endif
    const float3 px = dfdx(in.worldPoint), py = dfdy(in.worldPoint);
#if !ASHEN_SOLID
    if (coreUnder(in,px,py,view)) discard_fragment();
#endif
#if ASHEN_FOLK
    if (coreThin(in,view)) discard_fragment();
#endif
#if ASHEN_MATTER
    if (coreParted(in,normalize(in.normal),max(length(px),length(py))*.76f,view)) discard_fragment();
#endif
}
#endif
#if ASHEN_MARKS
// What blows left on a surface. The marks lie on the thing itself, so they go where it goes. Each is there from its own second on, and
// a scratch grows behind what draws it. What is narrower than a pixel is widened to one and gets as much weaker. Returns how much of
// what shows here has only just come. `open` is how much of the light from one side gets past the edge of a dent.
inline float coreMarked(const device CoreObject &o, float3 local, float3 side, float3 px, float3 py, float3 v, constant CoreView &view, float3 light,
                        thread float &open, thread float3 &base, thread float3 &n, thread float &rough, thread float &metal, thread float &clear, thread float &crease) {
    const device CoreMarks &all = *o.marks;
    const float3 q = local*all.size.xyz, at = floor((q-all.low.xyz)*all.low.w);
    if (any(at<0.f) || any(at>=float3(all.cells.xyz))) return 0.f;
    const device CoreMark *marks = reinterpret_cast<const device CoreMark *>(&all+1);
    const device uint *first = reinterpret_cast<const device uint *>(marks+all.cells.w);
    const uint cell = uint(at.x)+all.cells.x*(uint(at.y)+all.cells.y*uint(at.z));
    // The axes of the thing in the world at this sample of the exposure, each a metre long.
    const float s = coreMoment(o,view), time = view.zenithAndTime.w;
    const device CoreObject &end = s>0.f ? *o.later : o;
    float3x3 turn;
    for (int k=0;k<3;++k) turn[k] = normalize(mix(float3(o.place[0][k],o.place[1][k],o.place[2][k]),float3(end.place[0][k],end.place[1][k],end.place[2][k]),s));
    side = normalize(side)*turn;
    const float3 across = px*turn, down = py*turn, from = light*turn;
    float3 slope = 0.f;
    float fresh = 0.f;
    for (uint i=first[cell];i<first[cell+1];++i) {
        const device CoreMark &m = marks[first[i]];
        const float age = time-m.time.x;
        if (age<0.f || dot(side,m.face.xyz)<.3f) continue;
        float3 r = q-m.from.xyz;
        const float up = dot(r,m.face.xyz), whole = length(m.way.xyz);
        if (abs(up)>.01f+2.f*m.face.w) continue;
        r -= up*m.face.xyz;
        const float3 dir = whole>0.f ? m.way.xyz/whole : float3(0);
        const float u = m.time.y>0.f ? saturate(age/m.time.y) : 1.f;
        const float gone = whole*(m.time.y<0.f ? 1.f-exp(age/m.time.y) : u*(2.f-u)), along = clamp(dot(r,dir),0.f,gone);
        r -= along*dir;
        const float far = length(r), brittle = m.stuff.x, seed = m.stuff.y;
        const float3 e = far>1e-7f ? r/far : float3(0);
        const float dot_ = .5f*(abs(dot(across,e))+abs(dot(down,e))), length_ = .5f*(abs(dot(across,dir))+abs(dot(down,dir)));
        // The load is never even: a scratch swells, thins and skips, a dent is a little out of round and a chip has corners.
        const float w0 = m.from.w;
        if (far>max(max(3.2f*w0+4.f*dot_,m.face.w),m.time.w)) continue;
        const bool drawn = whole>3.f*w0;
        float w = w0, hold = 1.f;
        if (drawn) {
            const float rolls = coreGrain(float3(along/(9.f*w0)+seed,seed,1.5f)), waves = coreGrain(float3(along/(.13f*whole)+seed,2.5f,seed));
            const float seen = saturate(3.f*w0/max(length_,1e-7f));
            w *= mix(.75f,.35f+.8f*rolls,seen)*(.6f+.8f*waves)*sqrt(saturate((whole-along)/(.2f*whole)+.02f));
            hold = smoothstep(.12f,.34f,waves);
        } else {
            const float3 way = q/(1.6f*w0)+seed;
            w *= 1.f+(.35f*(1.f-m.shape.x)+.75f*brittle)*(coreGrain(way)-.5f)+.8f*brittle*(coreGrain(way*3.1f)-.5f);
        }
        if (w<=0.f) continue;
        const float wide = sqrt(w*w+dot_*dot_), share = hold*(drawn ? w/wide : w*w/(wide*wide)), x = far/wide;
        const float inside = saturate((w-far)/max(2.f*dot_,.12f*w)+.5f)*min(1.f,w/max(dot_,1e-7f))*hold;
        // A bowl with a rim where the stuff flows, broken faces where it chips.
        const float steep = min(m.way.w*(w/w0)/w,1.1f)*share*w/wide, rim = .32f*(1.f-brittle)*(1.f-m.shape.y); // pores close, so what has them hardly rises
        const float level = m.shape.x, wall = clamp(1.2f*level*m.way.w/w0,max(.05f,min(1.f,2.f*dot_/wide)),1.f), up_ = saturate((x-1.f+wall)/wall);
        float rise = x<1.f ? 2.f*x*(1.f-level)+level*6.f*up_*(1.f-up_)/wall : -2.f*rim*max(0.f,1.9f-x)/.81f;
        slope += e*steep*rise;
        if (x<1.f) {
            // Low light stops at the edge it comes over, and what lies deeper than that lets it by stays dark.
            const float under = steep*wide*(1.f-(1.f-level)*x*x-level*up_*up_*(3.f-2.f*up_));
            const float3 flat_ = from-dot(from,m.face.xyz)*m.face.xyz, over = drawn ? flat_-dot(flat_,dir)*dir : flat_;
            const float lies = length(over), at_ = lies>1e-4f ? dot(r,over)/lies : 0.f, way = sqrt(max(0.f,wide*wide-far*far+at_*at_))-at_;
            const float needs = lies>1e-4f ? way*max(0.f,dot(from,m.face.xyz))/lies : 1e3f;
            open = min(open,1.f-saturate((under-needs)/max(.12f*under+dot_*steep,1e-7f)+.5f)*saturate(under/max(.12f*under,1e-7f)));
            // What presses levels the grain it finds. Where pores close, the face turns darker and shinier.
            const float pressed = drawn ? 0.f : (1.f-brittle)*under/(under+.00005f);
            const float3 plain = turn*m.face.xyz;
            n = normalize(mix(n,dot(plain,n)<0.f ? -plain : plain,pressed));
            rough *= 1.f-.7f*m.shape.y*pressed;
            base *= 1.f-.35f*m.shape.y*pressed;
        }
        if (brittle>.3f && x<1.f && far>0.f) {
            const float3 cut = q/(.55f*w0)+seed;
            slope += (float3(coreGrain(cut),coreGrain(cut+7.f),coreGrain(cut+13.f))-.5f)*(2.4f*brittle*steep*saturate(.5f*w0/max(dot_,1e-7f)));
        }
        crease *= 1.f-.55f*inside*saturate(1.4f*steep);
        const float hole = inside*smoothstep(.9f,3.f,m.way.w/w0)*smoothstep(0.f,.35f,1.f-x);
        // Below the skin it shows its own stuff. The edge of a skin is sharp.
        const float deep = m.time.z<=0.f ? 1.f : sqrt(saturate(1.f-m.time.z/max(m.way.w*w/w0,1e-9f)));
        float bare = deep>0.f ? saturate((w*deep-far)/max(2.f*dot_,.1f*w)+.5f)*min(1.f,w*deep/max(dot_,1e-7f))*hold : 0.f;
        // Broken stuff is whitest where it was crushed, and never even.
        if (m.time.z<=0.f) bare *= (1.f+m.time.z)*(1.f-.65f*x*x)*(.55f+.9f*coreGrain(q/(.3f*w0)+seed));
        // Cracks run out from where it was hit.
        const float reach = m.time.w;
        float split = 0.f;
        if (reach>1.5f*w0 && far<reach && gone>=whole) {
            const float3 a = normalize(cross(m.face.xyz,abs(m.face.x)<.7f ? float3(1,0,0) : float3(0,1,0))), b = cross(m.face.xyz,a);
            const float many = 5.f+floor(5.f*fract(seed*3.77f)), bends = .22f*(coreGrain(float3(e*2.f+far/(.21f*reach)))-.5f)+.14f*(coreGrain(q/(.07f*reach)+seed)-.5f);
            const float turnOf = (atan2(dot(e,b),dot(e,a))*.15915494f+.5f)*many+bends, ray = floor(turnOf);
            const float2 own = fract(float2(sin(fmod(ray+many,many)*12.9898f+seed*7.f),cos(fmod(ray+many,many)*7.233f+seed*3.f))*437.58f);
            const float away = abs(turnOf-ray-.25f-.5f*own.x)*6.2831853f/many*far, ends = reach*(.35f+.65f*own.y);
            const float line = min(.035f*w0+.00004f,.001f)*saturate(1.f-far/ends)*smoothstep(.5f,1.f,far/w0);
            split = line>0.f ? saturate((line-away)/max(2.f*dot_,.3f*line)+.5f)*min(1.f,line/max(dot_,1e-7f)) : 0.f;
        }
        const float3 below = m.bare.w<0.f ? min(base*m.bare.rgb,.95f) : mix(base+m.bare.rgb*(.95f-base),m.bare.rgb,m.bare.w);
        base = mix(base,below,bare);
        rough = mix(rough,m.stuff.w,bare);
        metal = mix(metal,m.stuff.z,bare);
        base *= 1.f-.7f*split*(1.f-clear);
        base = mix(base,float3(.85f),split*clear);
        clear *= 1.f-max(bare*brittle,split)*.85f;
        const float rubbed = m.rub.w*inside*mix(1.f,smoothstep(.2f,.6f,coreGrain(r/(.22f*w0)+along/(7.f*w0)+seed)),saturate(.2f*w0/max(dot_,1e-7f)));
        base = mix(base,m.rub.rgb,rubbed);
        rough = mix(rough,.6f,rubbed);
        base *= 1.f-.93f*hole;
        crease *= 1.f-.9f*hole;
        // Dust lies thickest close by, further out on some sides, in clumps and in grains that run together far off.
        const float spread = m.face.w*saturate(.25f+age/.1f)*(.35f+1.1f*coreGrain(e*4.3f+along/(.4f*m.face.w)+seed));
        float dusty = 0.f;
        if (m.dust.w>0.f && far<spread) {
            const float thin = m.dust.w*exp(-3.f*far/spread)*(1.f-far/spread)*(.45f+1.2f*coreGrain(q/(.13f*m.face.w)+seed));
            const float fine = saturate(.00016f/max(dot_,1e-7f)), grain = coreGrain(q*5200.f+seed)*.6f+coreGrain(q*1500.f+seed)*.4f;
            dusty = mix(thin,smoothstep(.74f-.7f*thin,.98f-.6f*thin,grain)*(.45f+.55f*thin),fine*(1.f-.5f*thin));
            base = mix(base,m.dust.rgb,dusty);
            rough = mix(rough,.95f,dusty);
            metal *= 1.f-dusty;
            clear *= 1.f-dusty;
        }
        if (age<.2f || (whole>0.f && age<abs(m.time.y)*3.f && far<3.f*wide)) fresh = max(fresh,max(max(inside,split),dusty));
    }
    if (any(slope!=0.f)) {
        const float3 g = turn*slope;
        n = normalize(n-g+n*dot(n,g));
        n = normalize(n+v*max(0.f,.08f-dot(n,v)));
    }
    return fresh;
}
#endif

// CORE_PATHS
#if !ASHEN_KERNEL                                                // a kernel holds its rays another way and has no use for this
fragment CoreSurfaceResult coreSurface(CoreVaryings in [[stage_in]],
                            constant CoreView &view [[buffer(1)]],
                            CoreShadow shadow [[texture(0)]],
                            CoreSlopes slopes [[texture(1)]],
                            texture2d<float> mirror [[texture(2)]]
#if ASHEN_MATTER || ASHEN_GROW || ASHEN_CITY || ASHEN_FOLK
                            , texture2d_array<float> pieces [[texture(5)]], texture2d<float> curves [[texture(6)]]
#endif
#if ASHEN_RT
                            , CoreWorld sceneAS [[buffer(2)]]
                            , const device CoreObject *mesh [[buffer(3)]]
#endif
#if ASHEN_LEADS
                            , float4 under [[color(0)]], float4 went [[color(3)]]
#endif
#if ASHEN_BEYOND
                            , texture2d<float,access::read> beyond [[texture(3)]]
                            , depth2d<float,access::read> beyondDepth [[texture(4)]]
#endif
#if ASHEN_PAINT || ASHEN_WORN || ASHEN_MARKS
                            , const device CoreObject *painted [[buffer(4)]]
#if ASHEN_VEIL || ASHEN_WORN
                            , uint facet [[primitive_id]]
#endif
#if ASHEN_WORN
                            , float3 where [[barycentric_coord]]
                            , texture2d<float> outline [[texture(7)]]
#endif
#endif
                            ) {
#if ASHEN_LIFE == 5
    // A strand takes the light and the shadow of the skin it grows from, and carries its own way in rest.
    if (abs(in.finish.z+19.f) < .5f) { const float3 way = in.normal; in.normal = in.rest; in.rest = way; }
#endif
    float4 lightClip = in.lightClip;
    const float closeScale = coreScale(in.worldPoint,view);
    const float side = float(shadow.get_width()), whole = 2.f/length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x));
    const float deep = 2.f/length(float3(view.sunMatrix[0].z,view.sunMatrix[1].z,view.sunMatrix[2].z)); // metres from front to back
    if (in.finish.z < 0.f && !ASHEN_PLACE) {
        // An offset along the sculpted normal reduces self-shadow speckle on
        // features whose thickness is close to a single shadow-map texel.
        lightClip += view.sunMatrix * float4(normalize(in.normal)*(.0013f*closeScale),0);
        lightClip.z -= .0014f*closeScale*2.f/deep;
    }
#if ASHEN_PAINT
    {
        // Look for the shadow from a little above the surface, as far as one dot of the shadow map reaches.
        float3 up = normalize(cross(dfdx(in.worldPoint),dfdy(in.worldPoint))+float3(1e-20f)), sun = view.directionAndPower.xyz;
        float slant = dot(up,sun);
        if (slant < 0.f) up = -up;
        float dot_ = whole/(side*view.level[coreLevel(lightClip.xy,view,side,8.f/side+.1f,0.f)].x);
        lightClip += view.sunMatrix*float4(up*(1.6f*dot_*sqrt(max(0.f,1.f-slant*slant))),0);
    }
#endif
    float lit = ASHEN_SOLAR && view.directionAndPower.w==0.f ? 0.f : coreVisibility(lightClip, coreShuffle(in.position.yx+5.f,view.shutter.z), view, shadow, slopes);
    if (in.finish.z < 0.f && !ASHEN_PLACE && view.viewportAndFlags.z > 0.f) {
        // Smooth the contact transition over the cheek and under the eyebrows.
        const uint level = coreLevel(lightClip.xy,view,side,8.f/side,.002f*closeScale);
        const float2 at = (lightClip.xy*view.level[level].xy+view.level[level].zw)*.5f+.5f;
        const float reach = clamp(.0035f*closeScale*side*view.level[level].x/whole,.85f,1.8f), z = lightClip.z*.5f+.5f;
        float cover = 0.f;
        for (int i=0; i<24; i++) {
            float a = float(i)*2.399963f;
            float2 d = reach*sqrt(float(i))*float2(cos(a),sin(a));
            int2 sampleXY = int2(at*side+d);
            float depth = shadow.read(uint2(clamp(sampleXY,int2(0),int2(int(side)-1))),level);
            cover += smoothstep(.0009f*closeScale,.017f*closeScale,(z-depth)*deep);
        }
        lit = 1.f-cover*(1.f/24.f);
    }
    float mirrorMode = view.viewportAndFlags.w;
    bool pool = mirrorMode > 0.f && in.reflection > 0.f && in.lies > .5f; // it shows the mirrored view, and has ripples
    float3 p = in.worldPoint;
#if ASHEN_RT || ASHEN_DAY
    const float3 ground = in.still; // where its rays start
#else
    const float3 ground = p;
#endif
    float3 px = dfdx(p), py = dfdy(p);
    float coverage = max(1.f,view.shutter.w);
    float footprint = sqrt(max(dot(px,px),dot(py,py))/coverage);
#if !ASHEN_SOLID
    if (coreUnder(in,px,py,view)) discard_fragment();
#endif
    float3 n = normalize(in.normal);
    float3 eyeVector = view.eyeAndPlane.xyz - p;
    float3 v = normalize(eyeVector);
#if ASHEN_LIFE == 3
    n = normalize(v-n*dot(v,n)); // round, so it faces whoever looks
#endif
#if ASHEN_SOLID
    // The host draws smoke and mirrored views with other code. A line that can
    // drop a pixel makes the GPU light every layer behind it as well.
    const bool smoke = false;
#else
    bool smoke = !ASHEN_GROW && in.finish.z > 1.5f;
#endif
    // A puff is thin air, mixed over what is behind it, never dotted. Its normal is also how far this point
    // stands from its middle, so it fades out as far from the middle as a ball would, and shows no edge.
    const float off = length_squared(in.normal)-pow(dot(in.normal,v),2.f);
    const float puff = smoke ? .065f*pow(saturate(1.f-2.f*off),2.f) : 0.f;
    if (smoke && !ASHEN_SMOKE) {
        // Behind glass puffs are resolved by stochastic coverage, with stable screen noise.
        float phase = fract(52.982f*fract(dot(floor(in.position.xy),float2(.06711056f,.00583715f)))
                            + in.finish.z + view.shutter.z*.381966f);
        if (phase > puff) discard_fragment();
    }
    bool figure = in.finish.z < 0.f;
    float3 optics = figure ? float3(0) : coreOptics(in.optics);
    float transmission = optics.x, brush = optics.y;
    float roughness = figure ? .57f : in.finish.x;
    float metalness = figure ? 0.f : in.finish.y;
    float emission = in.emission;
    float variation = (smoke || in.finish.z>1.5f ? 0.f : max(0.f,in.finish.z)) * (
        .55f*(coreGrain(p*2.5f)-.5f)*(1.f-smoothstep(.4f,1.4f,footprint*2.5f)) +
        .38f*(coreGrain(p*18.f)-.5f)*(1.f-smoothstep(.4f,1.4f,footprint*18.f)));
    float3 base = in.albedo * (1.f + variation);
    float clear = 0.f; // the share of light from behind that passes
    bool unlit = false; // show the base colour as it is and trace nothing
    float crease = 1.f; // how much of the light from all around gets in
    float3 aglow = float3(0); // light of its own, whatever its colour
#if ASHEN_PAINT
    const device CorePaint &paint = *painted[in.own].paint;
    // Many samples add up to a finer picture than one of them could hold.
    const float finer = -.5f*log2(clamp(view.shutter.w,1.f,8.f));
    CoreLook look = coreLook(paint,in.wrap,in.ink,bias(finer));
    if (paint.flow.x > 0.f) {
        look.color = coreFlow(paint,in.wrap,view.zenithAndTime.w,paint.flow.x*in.finish.y,bias(finer))*paint.color.rgb*in.ink.rgb;
        look.rough = paint.matter.x;
    }
    base *= look.color;
    roughness = look.rough;
    metalness = look.metal;
    crease = look.crease;
    aglow = look.glow;
    if (paint.way.x > 0.f) { unlit = true; base = look.color; roughness = 1.f; aglow = float3(0); emission = 0.f; }
    // Thin things have one surface for both sides. Turn it to whoever looks.
    float3 level_ = normalize(cross(px,py)+float3(1e-20f));
    if (dot(level_,v) < 0.f) level_ = -level_;
    if (dot(n,level_) < 0.f) n = -n;
    if (!is_null_texture(paint.normal)) {
        float3 m = paint.normal.sample(coreWrap,in.wrap,bias(finer)).xyz*2.f-1.f;
        m.y *= -paint.matter.w; // rows of a picture go down
        m.z = max(m.z,.05f);
        float2 ux = dfdx(in.wrap), uy = dfdy(in.wrap);
        float3 a = cross(py,n), b = cross(n,px);
        float3 t = a*ux.x+b*uy.x, s = a*ux.y+b*uy.y;
        float most = max(dot(t,t),dot(s,s));
        if (most > 1e-20f) n = normalize((t*m.x+s*m.y)*rsqrt(most)*(dot(a,px) < 0.f ? -1.f : 1.f)+n*m.z);
    }
#if ASHEN_VEIL
    float solid = saturate(look.opacity);
    // Glass is clearest looked straight through, and turns to a mirror at a slant.
    if (paint.light.w > 1.5f && paint.light.w < 2.5f && solid > .02f)
        solid = mix(solid,1.f,(1.f-roughness)*(1.f-roughness)*pow(1.f-saturate(abs(dot(n,v))),5.f));
    if (paint.light.w < 1.5f) solid = saturate((solid-paint.way.y)/max(fwidth(solid),1e-4f)+.5f); // a hole has a sharp edge up close, and an even surface none
    const uint total = get_num_samples();
    // Each layer covers samples of its own choice, so what lies behind shows through in proportion.
    const float die = coreShuffle(in.position.xy+float2(float(facet%61u)*7.f,float(in.own%53u)*11.f),view.shutter.z);
    const uint first = uint(fract(die*float(total)*7.f)*float(total));
    uint covered = 0u;
    for (uint k=0; k<total; ++k)
        if ((float((k+first)%total)+die) < solid*float(total)) covered |= 1u<<k;
    if (covered == 0u) discard_fragment();
#endif
#endif
    // A figure brought from a picture keeps the picture's own light.
#if ASHEN_WORN
    uint covered = ~0u;
    {
        const device CoreObject &who = painted[in.wornBy];
        const float3 along = dfdx(p), down = dfdy(p);
        const float step = .8f*sqrt(length(who.turn[0].xyz*along.x+who.turn[1].xyz*along.y+who.turn[2].xyz*along.z)*length(who.turn[0].xyz*down.x+who.turn[1].xyz*down.y+who.turn[2].xyz*down.z));
        float3 on = max(where,0.f); on /= on.x+on.y+on.z; // a facet smaller than a dot of the screen is asked about places beside it
        const uint a = who.corners[3*facet], b = who.corners[3*facet+1], c = who.corners[3*facet+2];
        const CoreWornAt at_ = coreWornAt(who,facet,on); const float4 edges = outline.sample(sampler(filter::linear),in.position.xy/view.viewportAndFlags.xy);
        const float unit = max(1.f,float(who.wear->set->count.z))*1e-6f; const float2 deep = mirrorMode < 0.f ? float2(9.f) : (at_.sheer > 0.f ? edges.xy : edges.zw)*length(float3(who.turn[0].x,who.turn[1].x,who.turn[2].x))/unit;
        float3 dye = in.finish.z< -8.1f && in.finish.z> -9.f ? in.albedo : coreAlbedo(who,a)*on.x+coreAlbedo(who,b)*on.y+coreAlbedo(who,c)*on.z;
        float4 shining = 0.f;
        base = coreDressed(ASHEN_STANDS,who,facet,uint3(a,b,c),on,at_,dye,in.finish,n,v,step/unit,deep,view,shining);
        float part = 1.f;
        const bool beyond = edges.z > 0.f && !at_.own; // cloth before nothing, and never a shut lid, which wears its own colour and lies on skin
        if (at_.sheer > 0.f) { // thin cloth covers only some of the samples, and the figure shows in the others
            const uint total = get_num_samples(); const float die = coreShuffle(in.position.xy,view.shutter.z); const uint first = uint(fract(die*float(total)*7.f)*float(total))%total;
            const float solid_ = at_.sheer*(1.f-at_.hollow)*(beyond ? .3f : 1.f);
            part = coreClothTint(at_,beyond,base);
            const uint some = (1u<<uint(clamp(ceil(solid_*float(total)-fract(.5f+.618034f*view.shutter.z)),0.f,float(total))))-1u; // as many everywhere in one drawing, or it is a sieve
            const float3 bx = dfdx(where), by = dfdy(where); // the facet itself says which side of the cloth shows, for along a hem its normals point past both
            covered = dot(cross(along,down),v)*(bx.y*by.z-bx.z*by.y) < 0.f ? 0u : ((some<<first)|(some>>(total-first)))&((1u<<total)-1u);
#if ASHEN_PATHS
            if (covered == 0u) discard_fragment();
#endif
        }
#if ASHEN_STANDS
        aglow = coreOwnLight(base,shining,in.finish.y,part,view);
#elif ASHEN_LINEAR
        // its pictures show thin cloth before nothing, with all the light that comes of it
        unlit = true; base = onScreen(base,view)/part;
#else
        if (part < 1.f) { base = pow(max(base,0.f),float3(1.f/2.2f))/part; base = pow(base*min(1.f,.98f/max(max3(base.x,base.y,base.z),1e-3f)),float3(2.2f)); } // samples meet on screen here, and none is brighter than white
        unlit = true; base = onScreen(base,view);
#endif
    }
#elif !ASHEN_FOLK && !ASHEN_CITY && !ASHEN_GROW // people, houses and plants shine by themselves and never show a plain colour
    if (in.finish.z < -7.5f && in.finish.z > -8.5f && in.finish.x < .5f) {
        unlit = true;
#if ASHEN_PAINT
        base = in.albedo*inFinish(look.color); // a figure carries its colours in its corners, and those are in these terms already
#endif
        base = onScreen(base,view);
    }
#endif
#if ASHEN_PLACE
    // Light that runs along a streak is its own, and so is a layer that glows.
    if (in.finish.x < .2f) {
        const float own = paint.flow.x > 0.f ? saturate(1.6f*paint.flow.x*paint.finish.sample(coreWrap,in.wrap,bias(finer)).x) : 0.f;
        base = mix(placeLight(base,inFinish(float3(in.finish.x*(.5f/.19f))).x/view.weather.w,ground,level_,lit,in.lightClip.xyz,in.position.xy,view
#if ASHEN_RT
                              ,sceneAS,mesh
#endif
                              ),base,own);
    }
#endif
    const float4 data = in.data;
    bool water = in.holds>2.5f;
    float wetness = water ? 1.f : 0.f;
    const float authored = water || ASHEN_CITY ? 0.f : in.reflection;
    float3 climate = float3(view.world.x,view.climate.zw);
#if ASHEN_CITY
    metalness = 0.f;
    float3 topcoat = 0;
    const CityLook town = cityLook({in.local,in.finish,in.albedo,in.worldPoint,in.data,in.masonry,in.reflection,
                                    apart(in.local),float4(dfdx(in.finish.xy),dfdy(in.finish.xy)),
                                    float3x3(in.townX,in.townY,cross(in.townX,in.townY))},view,n,v,px,py,footprint,climate,
                                   pieces,curves,base,aglow,roughness,crease);
    base = town.base; n = simd_is_helper_thread() ? normalize(in.normal) : town.n; aglow = town.aglow; topcoat = town.coat; roughness = town.rough; metalness = town.metal;
    crease = town.crease; in.reflection = town.reflection; wetness = town.wet;
#endif
#if ASHEN_MATTER
    if (in.recipe>=32) {
    float span = max(length(px),length(py))*.76f;
    float edge = saturate(length(fwidth(n))*.019f/max(span,1e-6f))+.84f*(1.f-smoothstep(.01f,.49f,p.z));
    float4 spec = ROW(in.recipe-32,0);
    float3 here = spec.z>1.f ? photograph(in.metres,in.radial) : in.metres;
    // Close detail stays with the thing at rest, however far it is stretched or bent now.
    const Step along = stepOf(here);
    float width = mix(span,.76f*max(length(along.x),length(along.y)),closeDetail(span,spec.y*pow(10.f,lastDecade(spec))));
    Matter rock = strata(pieces,curves,here,width,in.recipe,base,n.z,edge,climate,along);
    if (in.deposit.w>=5.f) {
        const float depth = in.deposit.w-6.f, time = view.zenithAndTime.w;
        const float3 run = streaming(p,depth,in.grainRadius,span,time,abs(dot(n,v)));
        const float through = run.y, foam = run.z;
        rock = streamed(rock,in.deposit.rgb,run,in.grainRadius);
        if (coreParted(in,normalize(in.normal),span,view)) discard_fragment();
        if (pool) rock.rough = .55f;
        transmission *= (1.f-foam)*exp(-1.63f*depth);
        in.reflection *= (1.f-.81f*through)*(1.f-foam);
    } else if (in.deposit.w>1.f) {
        float3 face = normalize(cross(px,py));
        n = normalize(mix(n,face*sign(dot(face,n)),.37f*(1.f-smoothstep(.54f,.88f,n.z))));
        rock = outcrop(rock,in.metres,span,in.deposit.rgb*base,in.deposit.w+2.f*view.climate.w,in.grainRadius,n.z);
        rock.rough = max(rock.rough,1.3f-roughness);      // dry rock is dull. Shinier, each bump glints the sky as a dash
        if (mirrorMode>0.f) {
            float wet = 1.f-smoothstep(.02f,.54f,p.z-view.eyeAndPlane.w+.12f*bed(p*4.f,span*4.f));
            rock.wet = max(rock.wet,wet);
            rock.color *= 1.f-.49f*wet;
            rock.rough -= .27f*wet*smoothstep(-.5f,0.f,p.z-view.eyeAndPlane.w);   // under the water nothing gleams
        }
    } else rock = deposits(rock,in.metres,span,in.deposit.rgb*base,in.deposit.w,in.grainRadius,mirrorMode>0.f ? p.z-view.eyeAndPlane.w : 1.f,view.zenithAndTime.w,saturate((.7f-in.finish.x)/.34f),
                           float3(dot(v,px),dot(v,py),abs(dot(n,v))),view.climate.xy);
    base = rock.color; aglow += rock.glow;
    roughness = clamp(roughness+rock.rough-.55f,.05f,1.f);
    metalness = max(metalness,rock.metal);
    wetness = max(wetness,rock.wet);
    n = seenFrom(reliefNormal(n,px,py,rock.slope),v);
    // No bump of bare rock turns its face from the eye, or far ground is pitted with black.
    if (in.deposit.w>1.f && in.deposit.w<5.f) n = normalize(n+v*max(0.f,.2f-dot(n,v)));
    }
#endif
#if ASHEN_GROW
// BEGIN FOLIAGE
    if (in.finish.z < .25f) {
        metalness = 0.f;
        if (dot(n,v)<0.f) n = -n;
        roughness = (n.z>0.f ? .44f : .71f)*(1.f-.58f*data.w);
        if (in.finish.z < .19f) {
            float3 leaf = blade(in.finish);
            if (leaf.z <= 0.f) discard_fragment();
            if (((leafCode(in.finish.z)>>17)&3)==1) {
                base *= .64f+.29f*in.finish.y+.11f*abs(in.finish.x)+.67f*bed(in.local*18.f,footprint*18.f);
                roughness = .86f;
            } else {
                float x = saturate(abs(leaf.x)), t = saturate(leaf.y);
                float width = max(.004f,fwidth(t));
                float fine = leafCode(in.finish.z)>=1048576 ? 1.f-smoothstep(.018f,.084f,width) : 0.f;
                float vein = abs(fract((t-.15f*x-.042f*x*x)*5.2f+.51f+.058f*leaf.x)-.5f);
                float net = (1.f-smoothstep(0.f,.058f+width,vein))*(1.f-.78f*x);
                float rib = 1.f-smoothstep(0.f,.061f-.033f*t,x);
                float grain = bed(in.local*89.f,footprint*89.f)+.62f*bed(in.local*401.f,footprint*401.f);
                float fleck = bed(in.local*16.f,footprint*16.f);
                base *= (.65f+.32f*t+.15f*x+.11f*clamp(leaf.x,-1.f,1.f)+.37f*grain+.45f*fleck);
                if (in.finish.y>7.9f && ((leafCode(in.finish.z)>>17)&3)==2) base *= .42f+1.1f*t;   // here t is the lot of the leaf
                base += float3(.082f,.075f,.017f)*(rib+.53f*net)*fine;
                float turn = sin(5.f*leaf.y+2.f*leaf.x);
                n = normalize(n+.18f*fine*float3(turn,-turn,.2f));
                float curve = .17f*x+.52f*t*(1.f-t)+.018f*rib+.006f*net+.009f*grain;
                float span = min(.12f,footprint/width)*(1.f-smoothstep(.035f,.35f,width));
                n = reliefNormal(n,px,py,slope(curve)*span*.85f);
                roughness = clamp(roughness+.16f*fleck+.33f*smoothstep(.015f,.2f,width),.31f,.93f);
                if (((leafCode(in.finish.z)>>17)&3)==2) roughness = .86f;     // leaves on a card do not shine as one
            }
        }
    } else if (in.finish.z>=32.f || (in.finish.z>.45f && in.finish.z<.55f) || (in.finish.z>.6f && in.finish.z<.99f)) {
        bool stem = in.finish.z>=32.f, painted = in.finish.z<.55f;
        int id = stem ? int(round(in.finish.z))-32 : painted ? int(round(in.finish.y))-32 : in.finish.z<.8f ? 1 : 9;
        float3 q = in.local;
        float seam = 0.f, girth = 0.f;
        if (stem) {
            // A stem packs its radius, in whole units of 2 mm, and the way round it. Its bark is cut flat and wrapped
            // once round, and over the last tenth passes into the piece the round began with, so that no joint shows.
            float units = floor(in.finish.x/8.f), turn = in.finish.x-8.f*units-.5f;
            q = float3(turn*units*.002f,0.f,in.finish.y);
            girth = units*.012566f;
            seam = smoothstep(5.65f,6.2832f,turn);
        }
        Matter skin = coreMatter(pieces,curves,id,q,footprint,n.z,0.f,climate,-1.f,-1.f,float3(1.f));
        for (int k=0; k<(seam>0.f ? 1 : 0); ++k) {
            Matter first = coreMatter(pieces,curves,id,q-float3(girth,0.f,0.f),footprint,n.z,0.f,climate,-1.f,-1.f,float3(1.f));
            skin.color = mix(skin.color,first.color,seam); skin.glow = mix(skin.glow,first.glow,seam);
            skin.rough = mix(skin.rough,first.rough,seam); skin.metal = mix(skin.metal,first.metal,seam);
            skin.slope = mix(skin.slope,first.slope,seam);
            skin.wet = mix(skin.wet,first.wet,seam);
        }
        base = skin.color*(stem ? in.albedo : painted ? float3(1.f) : base/ROW(id,1).xyz);
        roughness = skin.rough; metalness = skin.metal; aglow += skin.glow;
#if !ASHEN_GL
        wetness = max(wetness,skin.wet);
#endif
        n = seenFrom(reliefNormal(n,px,py,skin.slope),v);
    } else if (in.finish.z < .4f) {
        float fleck = coreGrain(in.local*340.f);
        base = mix(base,float3(.8f,.62f,.39f),smoothstep(.75f,.84f,fleck)*(1.f-smoothstep(.001f,.004f,footprint)));
    }
    if (view.viewportAndFlags.w>0.f) {
        float wet = 1.f-smoothstep(.015f,.24f,p.z-view.eyeAndPlane.w);
#if !ASHEN_GL
        wetness = max(wetness,wet);
#endif
        roughness *= 1.f-.69f*wet;
        base *= 1.f-.46f*wet;
    }
// END FOLIAGE
#endif
#if ASHEN_FOLK
    if (coreThin(in,view)) discard_fragment();
    if (in.finish.z < -32.f) {
        float3 cloth = float3(in.finish.x,0.f,in.finish.y)*.001f;
        Matter made = folkCloth(pieces,curves,cloth,footprint,int(round(-in.finish.z)),base,n.z,climate,stepOf(cloth),quad_all(!simd_is_helper_thread()));
        n = seenFrom(reliefNormal(n,px,py,simd_is_helper_thread() ? float2(0) : made.slope),v);
        base = made.color;
        aglow = made.glow;
        roughness = made.rough;
        metalness = made.metal;
        wetness = max(wetness,made.wet);
        figure = false;
    }
#endif
    const float3 dry = n;
    NAT_SURFACE
    if (simd_is_helper_thread()) n = dry;
#if ASHEN_CITY
    // Pavements, steps and sills drain to the gutter. They shine, but water stands only on roads and roofs.
    const bool road = (in.masonry&15)==0;
    water = (in.masonry&15)!=13 && ((in.masonry>>7)&31)==31;
    if (water || in.reflection>0.f) wetness = 1.f;
    if (!road && (in.masonry&15)!=7) in.reflection = min(in.reflection,.24f);
#endif
    if (authored>0.f) in.reflection = authored;
    const bool wetCoat = authored<=0.f && wetness>0.f;
    if (water) metalness = 0.f;
    // ASHEN_MATERIAL
#if ASHEN_MARKS
    float open = 1.f;
    const float fresh = coreMarked(painted[in.struck],in.local,in.normal,px,py,v,view,coreEmitter(p,view).direction,open,base,n,roughness,metalness,transmission,crease);
#endif
#if ASHEN_SHINING
    // Light adds to the picture, so a share of it is simply less of it. No pixel is dropped.
    const float3 fades = float3(1.f-saturate(clear));
    unlit = true; clear = 0.f;
#elif ASHEN_VEILED
    if (clear > 0.f && coreShuffle(in.position.xy,view.shutter.z) < clear) { discard_fragment(); unlit = true; }
#endif
#if ASHEN_PATHS && !ASHEN_HIDDEN && !ASHEN_SHINING && !ASHEN_SMOKE && ASHEN_LIFE != 3 && ASHEN_LIFE != 5
    // Its light comes along real paths, see Paths.metal. Here it only says what it is.
    float3 flat_ = cross(dfdx(ground),dfdy(ground));
    if (dot(flat_,v) < 0.f) flat_ = -flat_;
    bool scatter = !unlit && !smoke;
#if ASHEN_NATURE
    scatter = scatter && !natOcean;
#endif
    if (scatter) {
        float thin = 0.f, mirror = wetCoat ? waterF0 : max(.04f,.2f*in.reflection);
#if ASHEN_CITY
        mirror = max(mirror,topcoat.x);
        if (road) mirror = .02f;                                 // water, which knows by itself how much more it mirrors at a slant
#endif
        bool flesh = false;
        if (figure && oralFinish(in.finish,ASHEN_LIFE == 1 ? 9.f : 2.f)) {
            float crown = (-in.finish.z-(ASHEN_LIFE == 1 ? 9.41f : 2.41f))/.07f;
            base = oralColor(base,crown,in.finish.y);
            float2 gloss = oralGloss(crown);
            roughness = gloss.x; mirror = gloss.y; flesh = true;      // light goes on inside a tooth and the gums too
        }
#if ASHEN_LIFE
        else {
            const float3 looks = living(in,n,v,ground,base,float3(0.f),0.f,view,sceneAS,mesh,shadow);
            roughness = length(looks); n = looks/roughness; flesh = ASHEN_LIFE == 1;
            if (ASHEN_LIFE < 3) mirror = .027f;                  // skin and eyes are nearer to water than glass is
        }
#else
        else if (figure) {
            base = figureSurface(base,in.finish,n,v,v,0.f,float3(0.f),float3(0.f),0.f).base;
            flesh = figureFinish(in.finish,ASHEN_STANDS,roughness,mirror);
        }
        if (in.reflection > 0.f && water) {
            roughness = 0.f;
            if (pool && !ASHEN_CITY) {
                const float t = view.zenithAndTime.w; const float2 along = float2(px.y,py.y);
                n = normalize(n+float3(.005f*filteredWave(p.y*5.f+t,along*5.f,coverage),.012f*filteredWave(p.y*12.f-t,along*12.f,coverage),0.f));
            }
        }
        if (brush > 0.f) {
            // Grooves tilt the face across them, another way in each sample.
            const float3 across = cross(n,brushAxis(n)); const float2 dice = coreScatter(in.position.xy+7.f,view.shutter.z);
            base *= 1.f+.11f*brush*filteredWave(dot(p,across)*2700.f,float2(dot(px,across),dot(py,across))*2700.f,coverage);
            n = normalize(n+across*(brush*(.055f+.5f*roughness)*sqrt(-log(max(1e-4f,1.f-dice.x)))*cos(6.2831853f*dice.y)));
        }
#endif
#if ASHEN_GROW
        if (in.finish.z < .25f) thin = leafLight(in.finish.z);
#elif ASHEN_PAINT
        if (paint.light.w > 0.f && base.g > max(base.r,base.b)) thin = .38f;
#endif
#if ASHEN_MATTER
        thin = in.recipe<32 ? 0.f : ROW(in.recipe-32,7).z;
#endif
        // Light scattered by the surface comes later. Keep the mask apart from smoke transmission.
        float3 rgb = pow(max(emission*base+aglow,0.f),1.f/2.2f);
        float3 light = coreEmitter(p,view).direction;
        (void)light;
        float mark = 0.f;
        // ASHEN_SURFACE
#if ASHEN_VEILED
        if (clear>0.f && coreShuffle(in.position.xy,view.shutter.z)<clear) discard_fragment();
#endif
        CoreSurfaceResult out = laidOut(pow(max(rgb,0.f),2.2f),ground,n,flat_,in.normal,base,authored>0.f && coreStillMirror(authored,roughness) ? .02f : roughness,float4(metalness,transmission,mirror,thin),optics.z,flesh,water);
        if (in.bulb>0.f) out.where.w = 2.f+in.bulb;
        out.round.w = saturate(mark);
        return out;
    }
#endif
    CoreEmitter emitter = coreEmitter(p,view);
#if ASHEN_MARKS
    emitter.energy *= open;
#endif
    float3 light = emitter.direction;
    float nl = max(dot(n,light), 0.f);
    float spread = emitter.spread;
#if ASHEN_DAY && !ASHEN_GROW && !ASHEN_LIFE
    // A bump can catch light, but never through the wall it stands on.
    if (spread<=0.f && !figure) lit *= smoothstep(-.015f,.035f,dot(normalize(in.normal),light));
#endif
    if (spread>0.f) {
        // Smooth the terminator over the angular diameter of the source.
        float facingLight = dot(n,light);
        if (facingLight < spread) {
            float edge = max(0.f,facingLight+spread);
            nl = edge*edge/(4.f*spread);
        }
#if ASHEN_RT
        if (!unlit && facingLight > -max(.4f,spread) && view.viewportAndFlags.z>0.f)
        {
            const float3 seen = emitterVisibility(ground+((ASHEN_FOLK && !ASHEN_LIFE && in.finish.z > -2.5f && in.finish.z < -.5f) ? .003f : 0.f)*n,n,light,in.position.xy,view,sceneAS,mesh);
            lit = max(seen.r,max(seen.g,seen.b));
            emitter.energy *= seen/max(lit,1e-6f);
        } else
            lit = 1.f;
#endif
    }
#if ASHEN_RT
    else if (!unlit && !ASHEN_LIFE && lit > 0.f) emitter.energy *= sunThrough(ground+n*(.003f*closeScale),view,sceneAS,mesh);
#endif
    NAT_SHADOW
#if ASHEN_PAINT
    // A coarse face that turns from the light goes dark by itself, before its rounded normal says so.
    lit *= smoothstep(0.f,.16f,dot(level_,light));
#endif
    float3 sky = mix(float3(.50,.43,.39), float3(.81,.94,1.13), .5f+.5f*n.z);
    // Convolve narrow specular lobes with the local angular footprint.
    // Scale down the peak as the lobe widens to keep its energy bounded.
    float3 halfDir = (light+v)*rsqrt(max(1.e-8f,dot(light+v,light+v)));
    float3 hx = dfdx(n-halfDir), hy = dfdy(n-halfDir);
    float power = mix(170.f,5.f,roughness*roughness);
    float variance = min(.04f,(dot(hx,hx)+dot(hy,hy))/(24.f*coverage))+spread*spread*.0625f;
    float filteredPower = power/(1.f+power*variance);
    float shine = pow(saturate(dot(n,halfDir)), filteredPower)*(filteredPower+2.f)/(power+2.f);
    float3 streak = float3(0);
    if (brush>0.f) {
        // Circular brushing on upright shafts, planar strokes on caps.
        // Broaden the specular lobe across the grooves and narrow it along
        // them. Surface scratches fade before their period falls below a pixel.
        float3 tangent = brushAxis(n);
        streak = cross(n,tangent);
        float stretch = 1.f+4.f*brush;
        float2 lobe = power*float2(stretch,1.f/stretch);
        float2 cone = lobe/(1.f+lobe*variance);
        float2 h = float2(dot(halfDir,tangent),dot(halfDir,streak));
        shine = exp(-.5f*dot(cone,h*h))*sqrt(cone.x*cone.y)/power*
                smoothstep(0.f,.25f,dot(n,halfDir));
        float2 width = float2(dot(px,streak),dot(py,streak));
        float lines = filteredWave(dot(p,streak)*2700.f,width*2700.f,coverage);
        base *= 1.f+.11f*brush*lines;
    }
    const float dielectric = wetCoat ? waterF0 : .04f;
    const float highlight = wetCoat ? waterReturn(dot(v,halfDir)) : .055f;
    float3 spec = mix(float3(highlight), base, metalness) * (1.f-.72f*roughness) * shine;
    float rim = pow(1.f-saturate(dot(n,v)), 3.f);
#if ASHEN_PAINT
    // A model says what it is made of, so it is lit as that: metal has no colour of its own but what it mirrors.
    const float3 face = mix(float3(dielectric),base,metalness);
    const float wide = min(1.f,max(roughness*roughness*roughness*roughness,2e-5f)+min(.18f,2.f*variance));
    const float3 mirrored = wetCoat ? float3(waterReturn(abs(dot(n,v)))) : coreMirrored(face,roughness,saturate(abs(dot(n,v))),metalness);
    const float3 around = coreAround(reflect(-v,n),roughness,view)*crease;
    const float share_ = 1.f;
    float3 radiance = (view.sunlightAndAmbient.w*sky*crease+lit*emitter.energy*nl)*base*(1.f-metalness)
                    + mirrored*around + lit*emitter.energy*coreGloss(n,v,light,wide,face,metalness);
#else
    // Metal has no colour of its own but what it mirrors. The rest is lit as paint is.
    float3 face = mix(float3(dielectric),base,metalness);
#if ASHEN_CITY && ASHEN_SOLAR
    if (!wetCoat && (int(round(in.finish.z*128.f))&31)==0) face = .009f;
#endif
    float wide = min(1.f,max(roughness*roughness*roughness*roughness,2e-5f)+min(.18f,2.f*variance));
#if ASHEN_CITY
    // The mirrored view shows the lamps and walls already.
    if (pool && road) wide = 1.f;
#endif
    float nv = saturate(abs(dot(n,v)));
    const bool shown = in.reflection>0.f && (pool || ASHEN_RT);
    const float3 mirrored = wetCoat ? float3(shown ? 0.f : waterReturn(nv)) : coreMirrored(face,roughness,nv,metalness);
    const float share_ = figure ? 0.f : metalness;
    float3 around = float3(0);
    float3 radiance = view.sunlightAndAmbient.w*sky*base*crease
                    + lit*emitter.energy*nl*(base + 2.8f*highlight*(1.f-.72f*roughness)*shine);
    if (share_ > 0.f) {
        around = coreAround(reflect(-v,n),roughness,view)*crease;
        radiance = mix(radiance, mirrored*around + lit*emitter.energy*
                       (brush > 0.f ? base*(1.f-.72f*roughness)*shine*nl*2.8f : coreGloss(n,v,light,wide,face,metalness)), share_);
    }
#endif
#if ASHEN_GROW && !ASHEN_SOLAR
    // Thin leaves pass warm light through the face turned away from the sun.
    if (in.finish.z < .25f)
        radiance += 2.f*leafLight(in.finish.z)*base*float3(1.2f,.98f,.71f)*emitter.energy*lit*(.09f+.68f*saturate(-dot(n,light)));
#endif
    float3 diffuse = saturate(base)*(1.f-metalness)*(1.f-saturate(mirrored));
    // In Film the indirect rays decide whether the sky can reach this face.
    float3 fill = ASHEN_SOLAR ? coreDaylight(p,n,0.f,view,ASHEN_DAY ? 0.f : 1.f) : view.sunlightAndAmbient.w*sky;
#if ASHEN_DAY && ASHEN_RT
    for (int i=1;i<int(view.sky.x);++i) {
        float3 d = skyRow(view,3*i).xyz;
        float4 c = skyRow(view,3*i+1);
        float cosine = saturate(dot(n,d));
        if (cosine>0.f && c.w>0.f) fill += c.rgb*(c.w*cosine)*emitterRay(ground+n*(.001f*closeScale),ground+d*20000.f,sceneAS,mesh,true,closeScale);
    }
#endif
    float3 soft = 0;
    if (ASHEN_SOLAR && !figure) {
        float thin = 0.f;
#if ASHEN_GROW
        if (in.finish.z < .25f) {
            thin = leafLight(in.finish.z);
            // A leaf facing down still gathers sky on its upper face. Backlight peaks looking into the sun.
            float forward = saturate(-dot(v,light));
            fill += thin*.6f*coreDaylight(p,float3(0,0,1),0.f,view);
            fill += thin*2.f*emitter.energy*float3(.84f,1.f,.49f)*(.022f+.11f*forward*forward)*(1.f-.63f*lit);
        } else fill += .19f*base*coreDaylight(p,float3(0,0,1),0.f,view);
#elif ASHEN_PAINT
        if (paint.light.w>0 && base.g>max(base.r,base.b)) thin = .38f;
#endif
#if ASHEN_MATTER
        thin = in.recipe<32 ? 0.f : ROW(in.recipe-32,7).z;
#endif
        float wrap = mix(nl,saturate(-dot(n,light)),thin);
        float3 sun = lit*emitter.energy;
        if (thin>0.f) sun *= mix(float3(1),float3(1.28f,1.06f,.61f),saturate(-dot(n,light)));
        radiance = diffuse*(fill*crease+sun*wrap)+sun*coreGloss(n,v,light,wide,face,metalness);
        // Broad dielectric reflections see much the same hemisphere as the diffuse lobe.
        // At grazing angles a rough face masks its own broad reflection.
        if (ASHEN_DAY) soft = saturate(mirrored)*(1.f-metalness)*mix(1.f,saturate(2.f*abs(dot(n,v))),roughness);
        if (!ASHEN_DAY || metalness>0.f) radiance += (mirrored-soft)*coreAround(reflect(-v,n),roughness,view)*crease;
    }
    if (figure && !(ASHEN_LIFE==5 && in.finish.z < -12.5f)) {
        const FigureLook dressed = figureSurface(base,in.finish,n,v,light,lit,emitter.energy,fill,spread);
        radiance = dressed.radiance; base = dressed.base;
    }
#if ASHEN_LIFE == 5
    // An eye among the fur is wet: it shows the sky and the sun on its dome.
    if (!unlit && in.finish.z > -12.5f && int(round(-in.finish.z)) == 4)
        // The dome gathers light, so the iris glows in its socket.
        radiance = radiance*1.1f+ (.04f+.96f*pow(1.f-saturate(dot(n,v)),5.f))*coreAround(reflect(-v,n),.02f,view)+
                    lit*emitter.energy*.6f*smoothstep(.9985f,.9996f,dot(n,normalize(v+light)));
#endif
#if ASHEN_LIFE
    if (!unlit && !(ASHEN_LIFE==5 && in.finish.z > -12.5f)) {
        radiance = living(in,n,v,ground,base,fill,lit,view
#if ASHEN_RT
                          ,sceneAS,mesh,shadow
#endif
                          );
    }
#endif
    float cosine = saturate(abs(dot(n,v)));
    float fresnel = wetCoat ? waterReturn(cosine) : .04f+.96f*pow(1.f-cosine,5.f);
    float eta = water ? 1.333f : 1.5f;
    const bool smooth_ = water || (authored>0.f && coreStillMirror(authored,roughness));
    if (transmission>0.f) {
        float3 faceNormal = dot(n,v)<0.f ? -n : n;
#if ASHEN_GLASS
        CoreTrace traced = traceFull(ground,refract(-v,faceNormal,1.f/eta),sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,view.shutter.z),
                                    lampLooks(view),0.f,float2(0.f),float4(base,optics.z),faceNormal);
        CoreLeft left = traced.left;
        float3 through = traced.light;
#if ASHEN_BEYOND
        float3 passed;
        if (left.far > 0.f && passedBy(left,view,beyond,beyondDepth,passed)) through = left.seen+left.share*passed;
#endif
#else
        // No geometry queries in raster previews. Tint an environment ray
        // instead, retaining the silhouette and view-dependent glass rim.
        float3 dir = refract(-v,faceNormal,1.f/eta);
        float3 env = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,saturate(dir.z));
        float3 through = pow(max(env,float3(0)),float3(2.2f))*
                         glassFilter(base,optics.z>0.f ? optics.z : .006f);
        through = mix(through,sky,fresnel);
#endif
        radiance = mix(radiance,through+spec*nl*lit*emitter.energy,transmission);
    }
    if (unlit) radiance = base;
    // Smoke scatters light every way alike, and only what gets here.
    if (smoke) radiance = base*(ASHEN_SOLAR ? coreDaylight(p,n,0.f,view)+.23f*lit*emitter.energy :
                                 .82f*view.sunlightAndAmbient.w+.23f*lit*emitter.energy);
    if (!ASHEN_SOLAR || (!unlit && !ASHEN_LIFE && view.room.x>0.f))
        radiance = coreLamps(radiance,p,ground,n,v,in.position.xy,base,diffuse,face,metalness,wide,transmission,smoke,unlit,view
#if ASHEN_RT
                             ,sceneAS,mesh
#endif
                             );
#if ASHEN_CITY
    if (ASHEN_SOLAR && crease>0.f) {
        aglow *= mix(.24f,1.f,smoothstep(.17f,.85f,max3(aglow.r,aglow.g,aglow.b)));
    }
#endif
    const float3 lightOfItsOwn = emission * base + aglow;
    radiance += lightOfItsOwn;
    NAT_CREST
#if ASHEN_RT || ASHEN_DAY
    float3 facing = dot(n,v) < 0 ? -n : n;
#endif
#if ASHEN_RT
    float3 origin = ground + facing * max(.0009f*closeScale, length(p)*.00001f);
#endif
#if ASHEN_RT
    // What is really there takes the place of the guess, as far as the lobe is narrow enough to look for it.
    const float most = max(mirrored.r,max(mirrored.g,mirrored.b));
#if ASHEN_TRACE && ASHEN_PAINT
    const float sharp_ = most > .012f ? 1.f-smoothstep(.5f,.85f,roughness) : 0.f, coat = 0.f;
#elif ASHEN_TRACE
    // Brushed metal and mirrors are looked for further down.
    const float sharp_ = brush > 0.f || in.reflection > 0.f ? 0.f : share_*(1.f-smoothstep(.5f,.85f,roughness)), coat = 0.f;
#else
    // Film looks for it in metal, at a slant, in the face of glass and in mirrors that lie in no mirror plane.
    const float sharp_ = share_*(1.f-smoothstep(.5f,.85f,roughness))*smoothstep(.06f,.14f,most);
    const float coat = max(pool ? 0.f : coreCoat(in.reflection,cosine,wetCoat),transmission*fresnel);
#endif
    if (!unlit && (!ASHEN_COPIES || mirrorMode >= 0.f || roughness <= .25f) && max(sharp_,coat) > .001f) {
        const int rays = transmission > 0.f ? min(2,mirrorRays(view)) : mirrorRays(view); // the face of glass is smooth
        float3 axis = abs(facing.z)<.995f ? float3(0,0,1) : float3(0,1,0);
        float3 tangent = normalize(cross(axis,facing)), bitangent = cross(facing,tangent), reflected = 0;
        for (int k=0; k<rays; ++k) {
            float at = view.shutter.z*float(rays)+float(k);
            const float2 two = coreScatter(in.position.xy+3.f,at); const float u = two.x, w = two.y;
            float lobe_ = coat > 0.f && (smooth_ || transmission > 0.f) ? 2e-5f : wide, high = sqrt((1.f-.96f*u)/(1.f+(lobe_-1.f)*.96f*u)), low = sqrt(max(0.f,1.f-high*high));
            float3 h = facing*high+low*(cos(6.2831853f*w)*tangent+sin(6.2831853f*w)*bitangent);
            float3 dir = reflect(-v,h);
#if ASHEN_PAINT
            // A bumpy picture can send a ray into the very face it lies on. Lift it out.
            if (dot(dir,level_) < .02f) dir = normalize(dir+level_*(.03f-dot(dir,level_)));
#endif
            CoreTrace traced = traceFull(origin,dir,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at),1,
                                      transmission > 0.f || smooth_ ? 0.f : roughness,float2(0),float4(0,0,0,-1),float3(0));
            CoreLeft left = traced.left;
            float3 found = traced.light;
#if ASHEN_BEYOND && ASHEN_SOLAR
            if (left.far>0.f) passedBy(left,view,beyond,beyondDepth,found);
#endif
            reflected += found/float(rays);
        }
        radiance += mirrored*sharp_*(reflected*mix(1.f,crease,.5f)-around);
#if ASHEN_DAY
        // The traced fraction replaces its share of the broad lobe too.
        radiance += soft*sharp_*around;
        soft *= 1.f-sharp_;
#endif
        radiance = mix(radiance,reflected,coat);
    }
#endif
#if ASHEN_TRACE
    float gloss = 1.f - roughness;
    float mirrorWeight = max(in.reflection, brush > 0.f || in.reflection > 0.f ? metalness*(.18f+.78f*gloss*gloss) : 0.f);
    mirrorWeight = mix(mirrorWeight,fresnel,transmission);
#if ASHEN_CITY
    // A wet road takes the mirrored view here too: few rays through its grain find a sign, and those that do leave dots.
    const bool straight = mirrorMode >= 0.f;
    if (pool && road) mirrorWeight = 0.f;
#else
    constexpr bool straight = true;
#endif
    float3 ideal = reflect(-v,facing);
    float3 dx = dfdx(ideal), dy = dfdy(ideal);
    const float grooves = brush > 0.f ? sqrt(coverage) : 1.f;
    if (brush>0.f) {
        // Extend the same directional lobe to reflected scene geometry. Samples of the
        // exposure share out a pixel between them, but each sees the grooves whole.
        float3 along = streak-ideal*dot(ideal,streak);
        float amount = grooves*brush*(.055f+.5f*roughness);
        dx += amount*along;
        dy += amount*.15f*cross(ideal,along);
    }
#if !ASHEN_PAINT
    if (straight && !unlit && mirrorWeight > .001f) {
        float3 refNormal = facing;
        if (pool && smooth_ && !ASHEN_CITY
#if ASHEN_NATURE
            && !natOcean
#endif
        ) {
            float t = view.zenithAndTime.w;
            float2 along = float2(px.y,py.y);
            refNormal = normalize(facing+float3(.005f*filteredWave(p.y*5.f+t,along*5.f,coverage),
                                               .012f*filteredWave(p.y*12.f-t,along*12.f,coverage),0));
        }
        float3 dir = reflect(-v,refNormal);
        // Integrate the reflected direction over this subpixel's footprint.
        // Tangent projection avoids widening rays normal to a silhouette.
        dx -= dir*dot(dir,dx);
        dy -= dir*dot(dir,dy);
        float span = max(dot(dx,dx),dot(dy,dy));
        // One loop, for each place that sends rays costs the compiler room. A damp or brushed floor spreads what it mirrors,
        // more the rougher it is. Elsewhere a stable, symmetric pattern avoids a fresh noise field every frame, and thin
        // polished rims get more rays than broad flat faces.
        const bool damp = in.reflection>0.f && !smooth_ && roughness>.03f, sharp = !damp && span < .000004f;
        const int rays = damp ? mirrorRays(view) : sharp ? 1 : span > .0004f ? 8 : (span > .00004f ? 4 : 2);
        const float spread = pow(roughness,4.f), radius = min(.5f, .22f*grooves*rsqrt(span))*rsqrt(max(1.f,view.shutter.w));
        // The rings move through the grooves from sample to sample.
        const float ring = brush > 0.f ? fract(.5f+view.shutter.z*.7548777f) : .5f, angle = view.shutter.z*2.39996323f + .463648f;
        const float3 side = normalize(cross(abs(refNormal.z)<.995f ? float3(0,0,1) : float3(0,1,0),refNormal)), other = cross(refNormal,side);
        float2 axis = float2(cos(angle),sin(angle));
        float3 reflected = 0;
        for (int k=0; k<rays; ++k) {
            const float at = sharp ? view.shutter.z : view.shutter.z*float(rays)+float(k);
            float3 way = dir;
            if (damp) {
                const float2 two = coreScatter(in.position.xy+3.f,at);
                const float high = sqrt((1.f-.96f*two.x)/(1.f+(spread-1.f)*.96f*two.x)), low = sqrt(max(0.f,1.f-high*high));
                way = reflect(-v,refNormal*high+low*(cos(6.2831853f*two.y)*side+sin(6.2831853f*two.y)*other));
            } else if (!sharp) {
                const float2 uv = axis * (radius*sqrt((float(k/2)+ring)/float(rays/2)));
                const float3 delta = dx*uv.x + dy*uv.y;
                way = normalize(k&1 ? dir-delta : dir+delta);
                if (k&1) axis = float2(-.737369f*axis.x-.675490f*axis.y, .675490f*axis.x-.737369f*axis.y);
            }
            reflected += traceLight(origin,way,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at),sharp ? lampLooks(view) : 1,damp ? roughness : 0.f);
        }
        reflected /= float(rays);
        float3 tint = mix(float3(1),base,metalness);
        float weight = wetCoat ? mix(in.reflection,1.f,transmission)*fresnel : mirrorWeight*(in.reflection>0.f ? .46f+.54f*rim : 1.f);
        // In brushed metal it takes the place of the guess, and the light of sun and lamps along the grooves stays.
        if (brush > 0.f && in.reflection <= 0.f && transmission <= 0.f) radiance += mirrored*share_*(1.f-smoothstep(.5f,.85f,roughness))*(reflected*crease-around);
        else radiance = mix(radiance - lightOfItsOwn, reflected*tint, weight*crease) + lightOfItsOwn;
    }
#endif
#if ASHEN_GI && !ASHEN_DAY
    float3 bounce = 0;
    float diffuseWeight = (1.f-metalness)*(1.f-in.reflection)*(1.f-transmission);
    if (straight && !unlit && diffuseWeight > .001f && emission < .01f) {
        // Cosine-weighted Fibonacci hemisphere. Screen-stable phase between frames.
        float3 axis = abs(facing.z)<.995f ? float3(0,0,1) : float3(0,1,0);
        float3 tangent = normalize(cross(axis,facing));
        float3 bitangent = cross(facing,tangent);
        float phase = 6.2831853f*fract(52.982f*fract(dot(floor(in.position.xy),float2(.06711056f,.00583715f)))
                                       + view.shutter.z*.381966f);
        float count = view.weather.z;
        const float seeks = view.room.z > 0.f ? ceil(count*.25f) : 0.f;
        for (int k=0; k<int(count); ++k) {
            float radius = (float(k)+.5f)/count;
            float angle = phase+float(k)*2.39996323f;
            float3 d = facing*sqrt(1.f-radius)+sqrt(radius)*(cos(angle)*tangent+sin(angle)*bitangent);
            bounce += traceLight(origin,d,sceneAS,mesh,view,shadow,false,mirrorDice(in.position.xy,view.shutter.z*count+float(k)),1,0.f,float2(seeks,count*sqrt(1.f-radius)/M_PI_F));
        }
        for (int k=0; k<int(seeks); ++k) {
            const float at = view.shutter.z*seeks+float(k);
            bounce += count*glowLight(origin,facing,float4(coreShuffle(in.position.xy+13.f,at),coreScatter(in.position.xy+7.f,at),0.f),seeks,count,sceneAS,mesh,view);
        }
        // Replace the constant ambient fill with indirect light and a small sky floor.
        radiance -= .82f*view.sunlightAndAmbient.w*(smoke ? float3(1.f) : sky)*base*diffuseWeight*crease;
        bounce *= base * (crease*diffuseWeight/count) * exp(-view.horizonAndFog.w*length(eyeVector));
    }
#endif
#endif
    float3 throughAir = 1;
    float clearSky = 1.f;
    if (ASHEN_SOLAR) {
        CoreAir air = coreAerial(view.eyeAndPlane.xyz,p,view);
        float3 veil = air.light;
        throughAir = air.through;
        // Sample the sun maps along the eye ray. Sky still lights air in shade.
        if (!ASHEN_SHINING && throughAir.g < .999f && view.directionAndPower.w>0.f && view.viewportAndFlags.z>0.f && dot(-v,light)>.5f) {
            float seen = 0;
            float count = throughAir.g>.985f ? 1.f : 3.f;
            for (int i=0;i<int(count);++i)
                seen += corePlainSun(mix(view.eyeAndPlane.xyz,p,(float(i)+(view.shutter.z+.5f)/max(1.f,view.shutter.w))/count),view,shadow);
            veil *= 1.f-.67f*(1.f-seen/count)*smoothstep(.5f,1.f,dot(-v,light))*smoothstep(.001f,.003f,1.f-throughAir.g);
        }
        if (view.adaptation.x>0.f) {
            float3 glow = townLight(p,view);
            // Thick fog lets the lamps of the next street through no more than their own.
            veil += glow*((1.f-throughAir)*(2.f/(1.f+view.horizonAndFog.w*800.f))+.045f*diffuse*throughAir);
        }
        if (view.weather.x>0.f) {
            CoreAir cloud = coreCloud(view.eyeAndPlane.xyz,-v,length(eyeVector),view,false);
            veil = cloud.light+cloud.through*veil;
            throughAir *= cloud.through;
            clearSky = cloud.through.x;
        }
        radiance = radiance*throughAir+(ASHEN_SHINING ? float3(0) : veil);
    }
#if ASHEN_DAY
    float4 receiver = 0, hit = 0;
    if (!unlit && !smoke && transmission<1.f && metalness<1.f) {
        float distance = length(eyeVector);
#if ASHEN_FOLK && !ASHEN_LIFE
        if (in.finish.z > -2.5f && in.finish.z < -.5f) distance -= .004f;     // clear of the few flat faces a cheek is made of from here
#endif
        hit = float4(facing,float(half(min(distance,65504.f))));
        receiver = float4((figure ? saturate(base) : diffuse+soft)*throughAir*(crease*(1.f-transmission)*(1.f-in.reflection)),distance-hit.w);
#if ASHEN_CITY
        // On a pane spend the diffuse ray on the reflection instead. Negative depth keeps the two filters apart.
        if (topcoat.x>.005f) {
            radiance += diffuse*coreDaylight(p,n,0.f,view)*throughAir*(.47f*crease);
            hit.xyz = normalize(facing+topcoat.y*cross(facing,float3(0,0,1))+float3(0,0,topcoat.z));
            hit.w = -hit.w;
            receiver.rgb = throughAir*topcoat.x*(1.f+2.3f*rim);
        }
#endif
    }
    // A bright patch sends light instead of gathering it.
    if (!ASHEN_PAINT && max3(aglow.r,aglow.g,aglow.b)>.25f) {
        hit = receiver = 0;
    }
#endif
#if ASHEN_LINEAR
    float3 rgb = pow(max(radiance,float3(0)),float3(1.f/2.2f));
#else
    float3 rgb = pow(1.f-exp(-max(radiance, float3(0))), float3(1.f/2.2f));
#endif
    if (!ASHEN_SOLAR) rgb = mix(ASHEN_SHINING ? float3(0) : view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * length(eyeVector)));
#if !ASHEN_TRACE || ASHEN_CITY
    if (pool
#if ASHEN_TRACE
        && road
#endif
        ) {
        float t = view.zenithAndTime.w*(1.f+.18f*length(view.climate.xy));
        float2 across = float2(px.x,py.x), along = float2(px.y,py.y);
        float w1 = filteredWave(p.y*4.3f + p.x*.69f + t*1.4f,along*4.3f+across*.69f,coverage);
        float w2 = filteredWave(p.y*11.7f - p.x*1.4f - t*1.85f,along*11.7f-across*1.4f,coverage);
        float2 uv = in.position.xy / view.viewportAndFlags.xy;
        // Metal camera targets are top-down, including the reflected image.
        float2 ripple = float2(.0018f*(w1+w2*.44f), -.0052f*(w1+w2*.62f))/(1.f+.025f*length(eyeVector));
#if ASHEN_NATURE
        if (natOcean) ripple = float2(0.f);
#endif
        // Splashes and rings that the mesh itself has bend what is seen in it.
        const float3 up = normalize(NAT_UP);
        if (up.z < .99999f) {
            const float3 back = reflect(-v,up);
            const float4 there = view.camera*float4(p+float3(back.xy,abs(back.z)*-1.f)*(.5f*length(eyeVector)),1.f);
            if (there.w > 0.f) uv = there.xy/there.w*float2(.5f,-.5f)+.5f;
        }
        constexpr sampler linearClamp(filter::linear, address::clamp_to_edge);
        float3 reflected = float3(0);
        if (smooth_) {
            reflected = mirror.sample(linearClamp, clamp(uv+ripple, float2(.002), float2(.998)), level(0)).rgb;
#if ASHEN_NATURE && !ASHEN_MATTER && !ASHEN_GROW
            if (natOcean) naturePlanarReflect(p, reflect(-v, up), in.position.xy, view.shutter.z, view, reflected);
#endif
        }
        else if (ASHEN_SOLAR
#if ASHEN_CITY
                 || road
#endif
                 ) {
            // Pre-filter across the streak. Integrate along it without rolling dice per pixel.
            constexpr sampler streak(filter::linear, mip_filter::linear, address::clamp_to_edge);
            float width = roughness*roughness*.028f;
            int reach = 6;
#if ASHEN_CITY
            // A wet road smears a light towards whoever looks, over all the slants its grain has, most of it near the middle.
            if (road) { width = roughness*roughness*.16f; reach = 12; }
#endif
            float lod = max(.65f,log2(width*float(mirror.get_height())*1.24f+1.f));
            float weight = 0;
            for (int k=-reach;k<=reach;++k) {
                float w = 7.f-abs(float(k));
#if ASHEN_CITY
                if (road) w = 1.f/(6.f+float(k*k));
                float3 seen = mirror.sample(streak,uv+float2(0,width*float(k)),level(lod)).rgb;
                // A lamp is far brighter than a picture can show it, and only a streak that spreads it thin tells.
                if (road) seen *= 1.f+saturate(roughness*6.f-.4f)*2.2f*clamp(max3(seen.r,seen.g,seen.b)-.6f,0.f,6.f);
                reflected += w*seen;
#else
                reflected += w*mirror.sample(streak,uv+float2(0,width*float(k)),level(lod)).rgb;
#endif
                weight += w;
            }
            reflected /= weight;
        } else {
            // A wet or polished floor lies still and blurs what it shows, more so along the view.
            const int taps = view.shutter.w > 8.f ? 6 : view.shutter.w > 2.f ? 12 : 32;
            const float spread = .11f*roughness*roughness;
            for (int k=0; k<taps; ++k) {
                float2 u = coreScatter(in.position.xy,view.shutter.z*float(taps)+float(k)); float far = u.x, a = 6.2831853f*u.y;
                float2 off = float2(cos(a)*view.viewportAndFlags.y/view.viewportAndFlags.x,2.2f*sin(a))*(spread*sqrt(-log(max(1e-3f,1.f-far))));
                reflected += min(mirror.sample(linearClamp, clamp(uv+off, float2(.002), float2(.998)), level(0)).rgb,float3(8))/float(taps);
            }
        }
#if ASHEN_LINEAR
        reflected = pow(max(reflected,float3(0)),float3(1.f/2.2f));
#endif
        float film = coreCoat(in.reflection,cosine,wetCoat), amount = film;
#if ASHEN_CITY && ASHEN_SOLAR
        if ((in.masonry&16) && !road) amount *= topcoat.y;
#endif
        if (ASHEN_SOLAR && !smooth_) {
            // The foot meets its image. Blur grows with the gap, not with distance to the camera.
            float4 near = mirror.sample(linearClamp,uv,level(0));
            float contact = 1.f-smoothstep(.006f,.11f,near.a);
#if ASHEN_CITY
            contact *= topcoat.y;
#endif
            reflected = mix(reflected,pow(max(near.rgb,0.f),1.f/2.2f),contact);
            if (!wetCoat) amount = max(mix(amount,film,.48f),.52f*contact);
            rgb *= 1.f-.53f*(1.f-smoothstep(.004f,.033f,near.a));
        }
        if (wetCoat) // a fraction of light, before display encoding
            rgb = pow(mix(pow(max(rgb,0.f),2.2f),pow(max(reflected,0.f),2.2f),amount*clearSky),1.f/2.2f);
        else rgb = mix(rgb, reflected, amount*clearSky);
    }
#endif
    float mark = 0.f; // a mask the finishing hook can read, with clean edges
    // ASHEN_SURFACE
    if (ASHEN_SOLAR && mirrorMode < 0.f) mark = 1.f-saturate((p.z-view.eyeAndPlane.w)*.25f);
    // Every layer at a pixel draws the same number, so a veil shows what is
    // behind it and never its own far side. The exposure adds the layers up.
#if ASHEN_VEILED && !ASHEN_SHINING
    if (clear > 0.f && coreShuffle(in.position.xy,view.shutter.z) < clear) discard_fragment();
#endif
#if ASHEN_HIDDEN
    return;
#else
#if ASHEN_LINEAR
    rgb = pow(max(rgb,float3(0)),float3(2.2f));
#endif
#if ASHEN_SHINING
    rgb = max(rgb,float3(0))*fades*(1.f-saturate(clear));
#endif
#if ASHEN_GI
    // Alpha carries the mask upside down, so the sky and older shots stay unmarked.
    return {float4(rgb,ASHEN_SMOKE ? puff : 1.f-saturate(mark)),
#if ASHEN_DAY
            hit,receiver,
#if ASHEN_LEADS
            // In a film light has to be clearly brighter than what is behind it to take the pixel over.
            view.adaptation.z==0.f || dot(rgb,float3(.3f,.5f,.2f)) <= 1.5f*dot(under.rgb,float3(.3f,.5f,.2f)) ? went :
#endif
            // Within one exposure the light asks how far this place has come since the shutter opened, for rays see that moment.
            // The last number is what half the digits lose of it across the surface.
            view.adaptation.z==0.f ? float4(ground-p,dot(ground-p-float3(half3(ground-p)),hit.xyz)) :
            float4(((in.later.xy/max(.0001f,in.later.z)*float2(.5f,-.5f)+.5f)*view.viewportAndFlags.xy-in.position.xy),
                   copysign(in.position.w,hit.w==0.f ? -1.f : 1.f),
#if ASHEN_MARKS
                   fresh>.02f ? in.later.w*1.003f : // the looks before a blow know this place without its mark
#endif
                   in.later.w)
#else
            float4(bounce,length(eyeVector))
#endif
#if ASHEN_PARTLY
            , covered
#endif
            };
#elif ASHEN_PATHS
    return {float4(rgb,ASHEN_SMOKE ? puff : 1.f),0.f,0.f,0.f,float4(0.f,0.f,0.f,saturate(mark)),0.f};
#elif ASHEN_PARTLY
    return {float4(rgb,1.f-saturate(mark)),covered};
#else
    return float4(rgb,ASHEN_SMOKE ? puff : 1.f-saturate(mark));
#endif
#endif
}
#endif

// Dust in the air shows the light on its way: beams under a lamp, shafts of sun past
// a window frame. Each sample looks at one place on the way for every light. The
// places move along through the exposure and add up to the whole beam.
#if ASHEN_KERNEL
kernel void coreAir(
#if ASHEN_PATHS
                    constant uint &overflow [[buffer(0)]], const device CoreLamp *extra [[buffer(5)]],
#endif
#if ASHEN_MANY
                    depth2d_ms<float,access::read> depth [[texture(0)]],
#else
                    depth2d<float,access::read> depth [[texture(0)]],
#endif
                    texture2d<float,access::read_write> image [[texture(1)]],
                    CoreShadow shadow [[texture(2)]],
                    constant CoreView &view [[buffer(1)]],
#if ASHEN_RT && !ASHEN_EMPTY_AIR
                    CoreTree placed [[buffer(2)]], const device CoreObject *mesh [[buffer(3)]],
#endif
                    uint2 at [[thread_position_in_grid]]) {
    if (at.x >= image.get_width() || at.y >= image.get_height()) return;
#if ASHEN_RT && !ASHEN_EMPTY_AIR
    CoreQuery search;
    const CoreWorld sceneAS = {placed,&search};
#endif
    const float thick = .03f*view.room.y;
    const float2 size = view.viewportAndFlags.xy, ndc = (float2(at)+.5f)/size*float2(2.f,-2.f)+float2(-1.f,1.f);
    const int looks = view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 4 : 16;
    const float reach = 2.f/length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x));
    const float3 eye = view.eyeAndPlane.xyz;
    float prevFar = -1.f, away = 1e4f;
    float3 way = float3(0, 1, 0);
    float3 sum = 0.f;
    for (int k=0; thick > 0.f && k<looks; ++k) {
        const float turn = view.shutter.z*float(looks)+float(k);
#if ASHEN_MANY
        const float far = depth.read(at,uint(turn)%depth.get_num_samples());
#else
        const float far = depth.read(at);
#endif
        if (far != prevFar) {
            prevFar = far;
            float4 end = view.inverseCamera*float4(ndc,view.room.w>0 ? far : far*2.f-1.f,1.f);
            way = end.xyz/end.w-eye;
            away = length(way); way /= away;
            if (view.room.w>0 ? far<=0.f : far>=1.f) away = 1e4f;
        }
        // Each pixel starts elsewhere. Its own samples share the way evenly.
        const float all = max(1.f,view.shutter.w)*float(looks);
        const float share = fract((turn+coreShuffle(float2(at),0.f))/all+coreShuffle(float2(at.yx)+11.f,0.f));
        // The sun. What it gives is spread over the way as the air thins it out. It ends
        // where the scene does, since the colours of the sky already hold the air behind it.
        const float full = 1.f-exp(-thick*min(away,reach)), s = -log(max(1e-6f,1.f-share*full))/thick;
        const float3 sun = view.lamp.w > 0.f ? float3(0.f) : view.directionAndPower.w*view.sunlightAndAmbient.xyz;
        const float g = .5f, c = dot(way,view.directionAndPower.xyz);
        if (view.viewportAndFlags.z > 0.f && max(sun.r,max(sun.g,sun.b)) > 0.f) {
            const float sunVis = corePlainSun(eye+way*s,view,shadow);
            if (sunVis > 0.f)
                sum += sun*(.25f*full*(1.f-g*g)/pow(1.f+g*g-2.f*g*c,1.5f))*sunVis
#if ASHEN_RT && !ASHEN_EMPTY_AIR
                    *sunThrough(eye+way*s,view,sceneAS,mesh)
#endif
                    ;
        }
        // Lamps. The places gather where a lamp is near, so its light needs no weighing.
        float total = 0.f, chance = 0.f, dice = coreShuffle(float2(at)+53.f,turn);
        float3 drawn = 0.f, place = eye, lit = eye;
#if ASHEN_PATHS
        for (int i=0; i<int(view.room.x)+int(overflow); ++i) {
            CoreLamp lamp = i<int(view.room.x) ? view.lamps[i] : extra[i-int(view.room.x)];
#else
        for (int i=0; i<int(view.room.x); ++i) {
            CoreLamp lamp = view.lamps[i];
#endif
            if (lamp.energy.w <= 0.f) continue;
            float3 q = mix(lamp.from.xyz,lamp.to.xyz,fract(share*7.f+float(i)*.37f)), m = q-eye;
            float along = dot(m,way), miss = max(length(m-way*along),max(.02f,lamp.from.w));
            float near = 0.f, last = away;
            if (lamp.aim.w > 0.f) {
                // A spotlight held at the camera lights the scene without filling
                // the picture with its own beam.
                if (dot(m,m) < lamp.from.w*lamp.from.w) continue;
                // The part of the way inside the cone.
                float3 o = -m; float dv = dot(way,lamp.aim.xyz), dm = dot(o,lamp.aim.xyz), c2 = lamp.aim.w*lamp.aim.w;
                float a = dv*dv-c2, b = dv*dm-c2*dot(o,way), h = dm*dm-c2*dot(o,o), root = b*b-a*h;
                if (root <= 0.f) { if (a > 0.f || h < 0.f || dm < 0.f) continue; }
                else if (abs(a) > 1e-6f) {
                    root = sqrt(root); float s0 = (-b-root)/a, s1 = (-b+root)/a;
                    if (s0 > s1) { float z = s0; s0 = s1; s1 = z; }
                    if (a > 0.f) { if (dv > 0.f) near = max(near,s1); else last = min(last,s0); }
                    else { if (dm+.5f*(s0+s1)*dv < 0.f) continue; near = max(near,s0); last = min(last,s1); }
                }
                if (last <= near) continue;
            }
            const float t0 = atan((near-along)/miss), t1 = atan((last-along)/miss), t_ = mix(t0,t1,share);
            const float3 p = eye+way*(along+miss*tan(t_)), d = q-p;
            const float d2 = max(1e-6f,dot(d,d));
            const float3 e = lampLight(lamp,d*rsqrt(d2),1.f)*(thick*.25f*lamp.energy.w*(t1-t0)/miss);
            const float w = dot(e,float3(.3f,.5f,.2f));
            total += w;
            if (w <= 0.f) continue;
            if (dice*total <= w) { dice = saturate(dice*total/w); drawn = e; chance = w; place = p; lit = q; }
            else dice = saturate((dice*total-w)/max(1e-9f,total-w));
        }
        if (chance > 0.f) {
            // Dust hangs in slow clouds.
            const float t = view.zenithAndTime.w;
            float dust = .45f+1.1f*coreGrain(place*1.3f+float3(t*.10f,0.f,-t*.16f))*(.6f+.8f*coreGrain(place*4.1f-float3(0.f,t*.12f,0.f)));
#if ASHEN_RT && !ASHEN_EMPTY_AIR
            if (dot(lit-place,lit-place) > .0004f) drawn *= emitterRay(place,lit,sceneAS,mesh);
#endif
            sum += drawn*(total/chance)*dust;
        }
    }
    float4 c = image.read(at);
    sum /= float(looks);
#if ASHEN_PATHS && ASHEN_NATURE
    // The light behind this air is still to come, so it learns how much of it gets through.
    { const float4 was = c; c.rgb = 0.f; NAT_AIR const float3 none = c.rgb; c.rgb = 1.f; NAT_AIR const float3 much = c.rgb-none;
      image.write(float4(was.rgb*much+none+sum,was.a*dot(much,float3(.3f,.59f,.11f))),at); return; }
#endif
#if ASHEN_LINEAR
    c.rgb += sum;
#else
    c.rgb = pow(1.f-(1.f-pow(min(c.rgb,.9999f),2.2f))*exp(-sum),1.f/2.2f);
#endif
    NAT_AIR
    image.write(c,at);
}
#endif

#if ASHEN_LINEAR
// BEGIN SEEN
// A lamp is many times as bright as white, so a sliver of it would fill a whole pixel and its edge would jump from one to the
// next as it moves. The looks at a pixel are averaged as the eye takes them, with little more to gain past white, and only what
// spreads in the lens is averaged as light.
inline float3 seenLight(float3 c, float much) {
    float peak = max(c.r,max(c.g,c.b))*much, over = peak-1.f;
    return over>0.f ? c*((1.f+1.2f*over/(over+1.2f))/peak) : c;
}
inline float3 litAgain(float3 c, float much) {
    float peak = max(c.r,max(c.g,c.b))*much, over = peak-1.f;
    return over>0.f ? c*((1.f+1.2f*over/max(1.2f-over,.012f))/peak) : c;
}
// One sample of a pixel, with all that was added to their mean or taken from it since.
inline float3 sampleNow(float3 one, float3 mean, float3 now) {
    return mix(one*now/max(mean,float3(1.e-9f)),one+now-mean,step(mean,now));
}
// END SEEN

kernel void coreIntegrate(texture2d<float,access::read> image [[texture(0)]],
                          texture2d<float,access::read_write> mean [[texture(1)]],
                          texture2d<float,access::read_write> light [[texture(2)]],
#if ASHEN_MANY
                          texture2d_ms<float,access::read> samples [[texture(3)]],
#endif
                          constant CoreView &view [[buffer(1)]], constant CoreView &metered [[buffer(2)]],
                          uint2 p [[thread_position_in_grid]]) {
    float4 c = clamp(image.read(p),0.f,65504.f);
    const float much = metered.weather.w;
    float4 all = c;
#if ASHEN_MANY
    const uint count = samples.get_num_samples();
    if (max3(c.r,c.g,c.b)*much*float(count)>1.f) {        // otherwise none of them can be past white
        float3 raw = 0, seen = 0;
        for (uint k=0;k<count;++k) raw += samples.read(p,k).rgb/float(count);
        for (uint k=0;k<count;++k) seen += seenLight(sampleNow(samples.read(p,k).rgb,raw,all.rgb),much)/float(count);
        c.rgb = seen;
    }
#else
    c.rgb = seenLight(c.rgb,much);
#endif
    if (view.shutter.z > 0.f) {
        c = mix(mean.read(p),c,1.f/(view.shutter.z+1.f));
        all = mix(light.read(p),all,1.f/(view.shutter.z+1.f));
    }
    if (view.shutter.z+1.f>=view.shutter.w) c.rgb = clamp(litAgain(c.rgb,much),0.f,65504.f);
    mean.write(c,p);
    light.write(all,p);
}
#endif

#if ASHEN_FILM
// A film lights each moment once, with one point in each pixel. Every point knows where its surface goes next, so it
// also tells about the frames around it: carry the points of all looks to where their surfaces are during this exposure,
// and a pixel is the mean of those that land in it. Where two land at once the nearer one hides the other.
struct Seen { float2 way; float near; half name; };
struct Track { Seen start; float2 gone[9], way[9]; };
struct Lens { float open, sharp, shutter; };

inline Seen lookAt(array<texture2d<half>,9> way, int k, float2 at, constant float4 *offset, float2 sky) {
    half4 m = way[k].read(uint2(at-offset[k].xy));
    if (m.w==0.h) return {sky,0.f,0.h};              // it turns with the camera and never comes nearer
    return {float2(m.xy)-offset[k].xy,abs(float(m.z)),m.w};
}

// How far out of focus spreads a point, in pixels to each side.
inline float spreads(float near, constant CoreView &v, Lens l) {
    return l.open>0.f ? l.open*(near-1.f/l.sharp)*.5f*v.viewportAndFlags.y*length(float3(v.camera[0].y,v.camera[1].y,v.camera[2].y)) : 0.f;
}
inline Lens lensOf(constant CoreView &v) {
    float4 r = skyRow(v,route(v)+4);
    return {r.z,r.w,r.x};
}

// The pixel of each tile that goes or spreads the furthest. It can cover pixels that show something else now.
kernel void coreReach(texture2d<half> way [[texture(0)]], texture2d<float,access::write> out [[texture(1)]],
                      constant CoreView &v [[buffer(1)]], uint2 tile [[thread_position_in_grid]]) {
    Lens l = lensOf(v);
    float2 offset = float2(v.shutter.x,-v.shutter.y)*.5f*v.viewportAndFlags.xy;
    uint2 end = uint2(v.viewportAndFlags.xy);
    float most = .5f;
    float4 best = 0;
    for (uint y=0;y<16;++y) for (uint x=0;x<16;++x) {
        uint2 p = 16*tile+uint2(x,y);
        if (any(p>=end)) continue;
        float4 m = float4(way.read(p));
        if (m.w==0.f) continue;
        float2 d = (m.xy-offset)*l.shutter;
        float reach = .5f*length(d)+abs(spreads(abs(m.z),v,l));
        if (reach>most) { most = reach; best = float4(d,reach,float(16*y+x+1)); }
    }
    out.write(best,tile);
}

// For each tile the one, itself or some way off, that covers it the most.
kernel void coreSpread(texture2d<float> reach [[texture(0)]], texture2d<float,access::write> out [[texture(1)]], uint2 tile [[thread_position_in_grid]]) {
    const int2 end = int2(reach.get_width(),reach.get_height());
    float most = 0;
    float4 best = 0;
    for (int y=-8;y<=8;++y) for (int x=-8;x<=8;++x) {
        int2 c = int2(tile)+int2(x,y);
        if (any(c<0) || any(c>=end)) continue;
        float4 f = reach.read(uint2(c));
        float over = f.z-length(float2(max(abs(int2(x,y))-1,0))*16.f);
        if (f.w>0.f && over>most) { most = over; best = float4(float2(c),f.zw); }
    }
    out.write(best,tile);
}

// Where a surface is in each look, seen from now. Its own way at every step follows what turns and swings.
inline Track follow(array<texture2d<half>,9> way, Seen one, float2 from, int now, int looks, constant float4 *offset, float2 sky, float2 size) {
    Track t;
    t.start = one;
    t.gone[now] = 0; t.way[now] = one.way;
    for (int sign=-1;sign<=1;sign+=2) {
        float2 at = from, v = one.way;
        float near = one.near;
        for (int j=1;j<=(sign<0 ? now : looks-1-now);++j) {
            int k = now+sign*j;
            float2 to = at+float(sign)*v;
            if (one.name!=0.h && all(to-offset[k].xy>=0.f) && all(to-offset[k].xy<size)) {
                Seen s = lookAt(way,k,to,offset,sky);
                if (s.name==one.name && abs(s.near-near)<.04f*near) {
                    if (sign<0) to = at-s.way;
                    v = s.way; near = s.near;
                }
            }
            t.gone[k] = to-from; t.way[k] = v;
            at = to;
        }
    }
    return t;
}

// Whether something in a look will be at this pixel at a time of the exposure, for a part of the lens, if it goes like this
// track. What is met there may go its own way: then look once more, where that would have to be.
WHOLE inline bool meets(array<texture2d<half>,9> way, int look, int now, thread const Track &t, float2 here, float time, float2 pupil, float room, float near,
                  constant float4 *offset, float2 sky, float2 size, constant CoreView &v, Lens l, thread Seen &s, thread float2 &source) {
    const float ago = float(look-now);
    source = here-time*t.start.way-pupil*spreads(t.start.near,v,l)+t.gone[look];
    for (int again=0;again<2;++again) {
        const float2 at = source-offset[look].xy;
        if (any(at<0.f) || any(at>=size)) return false;
        s = lookAt(way,look,source,offset,sky);
        if (s.near<=near) return false;
        float2 from = here-time*s.way-pupil*spreads(s.near,v,l)+ago*s.way;
        if (s.name==t.start.name) from += t.gone[look]-ago*t.way[look];
        if (all(abs(floor(at)+.5f+offset[look].xy-from)<=room)) return true;
        source = from;
    }
    return false;
}

// Whether what stands here in a look is finer than a pixel or two: on both sides of it, some way across, something else shows.
inline bool fine(array<texture2d<half>,9> way, int k, float2 at, Seen s, constant float4 *offset, float2 sky, float2 size) {
    for (int j=0;j<4;++j) {
        const float2 aside = float2(j==1 ? 0 : 2,j==0 ? 0 : j==3 ? -2 : 2);
        const float2 a = clamp(at-aside,offset[k].xy,size-.5f+offset[k].xy), b = clamp(at+aside,offset[k].xy,size-.5f+offset[k].xy);
        const Seen u = lookAt(way,k,a,offset,sky), v = lookAt(way,k,b,offset,sky);
        if (u.name!=s.name && v.name!=s.name && max(u.near,v.near)<=s.near*1.002f) return true;
    }
    return false;
}

// How the nearest thing goes that is finer than the points of a look, for each tile of 16 pixels. Any one look may miss it.
// Beside that how much light from all around lies here in each look, to tell a flash from what is only chance.
kernel void coreStrand(array<texture2d<half>,9> way [[texture(9)]], texture2d<float,access::write> out [[texture(1)]],
                       array<texture2d<float>,9> soft [[texture(20)]], texture2d_array<float,access::write> level [[texture(2)]],
                       constant int4 &span [[buffer(0)]], constant CoreView &v [[buffer(1)]], constant float4 *offset [[buffer(2)]],
                       uint2 tile [[thread_position_in_grid]]) {
    const float2 size = v.viewportAndFlags.xy;
    Seen best = {0,0,0};
    for (int l=0;l<span.y;++l) {
        const int k = (span.x+l)%span.y;
        // Only a flagged look and the present one need tile lighting for comparison.
        // Keep the motion search below for every look, including a steady light.
        if (span.z && (k==span.x || offset[k].z>0.f)) {
            float3 sum = 0;
            for (int y=-6;y<10;++y) for (int x=-6;x<10;++x) {
                const float3 c = soft[k].read(uint2(clamp(float2(tile*16)+12.f*float2(x,y)+2.f,0.f,size-1.f))).rgb;
                sum += c/(1.f+c);
            }
            level.write(float4(sum/256.f+.01f,1),tile,k);
        }
        for (int y=0;y<16;++y) for (int x=0;x<16;++x) {
            const float2 at = float2(tile*16)+float2(x,y)+.5f+offset[k].xy;
            if (any(at-offset[k].xy>=size)) continue;
            const Seen s = lookAt(way,k,at,offset,0);
            if (s.name!=0.h && s.near>best.near && s.name!=best.name && fine(way,k,at,s,offset,0,size)) best = s;
        }
    }
    out.write(float4(best.way,best.near,best.name!=0.h),tile);
}

kernel void coreMemory(array<texture2d<half>,9> image [[texture(0)]],
                       array<texture2d<half>,9> way [[texture(9)]],
                       texture2d<float> reach [[texture(18)]],
                       texture2d<float,access::write> out [[texture(19)]],
                       array<texture2d<float>,9> soft [[texture(20)]], texture2d<float> strands [[texture(29)]],
                       texture2d_array<float> level [[texture(30)]], texture2d<float,access::write> light [[texture(31)]],
                       constant int4 &span [[buffer(0)]], constant CoreView &v [[buffer(1)]],
                       constant float4 *offset [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    const float2 size = v.viewportAndFlags.xy, here = float2(p)+.5f;
    const Lens l = lensOf(v);
    const int now = span.x, looks = span.y;
    const float alpha = float(image[now].read(p).a);
    // The sky stands still while the camera turns.
    float2 ndc = here/size*float2(2,-2)+float2(-1,1)-v.shutter.xy;
    float4 far = v.inverseCamera*float4(ndc,v.room.w>0 ? 0 : 1,1);
    float3 ray = v.room.w>0 ? far.xyz-v.eyeAndPlane.xyz*far.w : far.xyz/far.w-v.eyeAndPlane.xyz;
    int r = route(v);
    float4 then = float4x4(skyRow(v,r),skyRow(v,r+1),skyRow(v,r+2),skyRow(v,r+3))*float4(ray,0);
    float2 sky = then.w>0.f ? (then.xy/then.w*float2(.5f,-.5f)+.5f)*size-here : float2(0);

    // What stands here now, the nearest and the furthest thing beside it and what moves most of all that could reach this pixel.
    Track t[4];
    int tracks = 1;
    const Seen own = lookAt(way,now,here,offset,sky);
    t[0] = follow(way,own,here,now,looks,offset,sky,size);
    float longest = .5f*l.shutter*length(own.way)+abs(spreads(own.near,v,l));
    // The same four samples also find the background behind a thin wire.
    Seen front = own, back = own, ground = own;
    float2 before = here, behind = here, beside = here;
    for (int j=0;j<4;++j) {
        float2 q = clamp(here+float2(j&1 ? 1.5f : -1.5f,j&2 ? 1.5f : -1.5f),.5f,size-.5f);
        Seen s = lookAt(way,now,q,offset,sky);
        if (s.near<ground.near) { ground = s; beside = q; }
        if (length(s.way-own.way)*max(l.shutter,float(looks>1))+abs(spreads(s.near,v,l)-spreads(own.near,v,l))<=.1f) continue;
        if (s.near>front.near*1.01f) { front = s; before = q; }
        if (s.near<back.near*.99f) { back = s; behind = q; }
    }
    if (before.x!=here.x) t[tracks++] = follow(way,front,before,now,looks,offset,sky,size);
    if (behind.x!=here.x) t[tracks++] = follow(way,back,behind,now,looks,offset,sky,size);
    const float4 furthest = reach.read(p/16);
    if (furthest.w>0.f) {
        uint n = uint(furthest.w)-1;
        float2 q = float2(16*uint2(furthest.xy)+uint2(n%16,n/16))+.5f+offset[now].xy;
        Seen s = lookAt(way,now,q,offset,sky);
        if (length(s.way-own.way)*l.shutter+abs(spreads(s.near,v,l)-spreads(own.near,v,l))>.5f) {
            t[tracks++] = follow(way,s,q,now,looks,offset,sky,size);
            longest = max(longest,min(furthest.z,36.f));
        }
    }

    // A wire or a far railing falls between the points of one look and shows in the next. Where one passes, every look has its
    // say, so the wire is as strong as the share of them that saw it.
    Seen strand = own;
    bool wire = ground.name!=own.name && fine(way,now,here,own,offset,sky,size);
    float2 passes = here;
    // It may go another way than what is behind it. The tiles round here know how such things go.
    for (int j=0;j<5 && !wire;++j) {
        float2 goes = ground.way;
        if (j) {
            const float4 one = strands.read(uint2(clamp((here+float2(j&1 ? 8 : -8,j&2 ? 8 : -8))/16.f,0.f,float2(strands.get_width(),strands.get_height())-1.f)));
            if (one.w==0.f) continue;
            goes = one.xy;
        }
        for (int i=1;i<2*looks && !wire;++i) {
            const int k = now+(i&1 ? (i+1)/2 : -i/2);
            if (k<0 || k>=looks) continue;
            const float2 at = here+float(k-now)*goes;
            if (any(at-offset[k].xy<0.f) || any(at-offset[k].xy>=size)) continue;
            strand = lookAt(way,k,at,offset,sky);
            passes = at-float(k-now)*strand.way;
            wire = strand.name!=ground.name && strand.near>=own.near && all(abs(passes-here)<.6f) && fine(way,k,at,strand,offset,sky,size);
        }
    }
    Track line, wall;
    if (wire) line = follow(way,strand,passes,now,looks,offset,sky,size), wall = follow(way,ground,beside,now,looks,offset,sky,size);

    // A flash or a lamp that goes out stays in its own frame, wherever it is what lights this place.
    float even[9];
    constexpr sampler across(filter::linear);
    for (int k=0;k<looks;++k) even[k] = 1.f;
    if (span.z) {
        const float2 tile = here/16.f/float2(level.get_width(),level.get_height());
        const float3 lies = level.sample(across,tile,uint(now)).rgb;
        for (int k=0;k<looks;++k) if (offset[k].z>0.f) {
            const float3 g = lies/level.sample(across,tile,uint(k)).rgb, far = max(g,1.f/g);
            even[k] = smoothstep(3.5f,2.5f,max3(far.r,far.g,far.b));
        }
    }

    const int count = looks*clamp(int(ceil(max(9.f,2.f*longest)/float(looks))),1,8);
    const float much = v.weather.w;
    float3 sum = 0, raw = 0;
    for (int i=0;i<count;++i) {
        int k = i%looks;
        const float time = (fract(.5f+float(i)*.7548777f)-.5f)*l.shutter, a = float(i)*2.3999632f;
        const float2 pupil = l.open>0.f ? float2(cos(a),sin(a))*sqrt((float(i)+.5f)/float(count)) : float2(0);
        if (wire) {
            Seen s = {0,0,0};
            float2 at;
            const bool met = meets(way,k,now,line,here,time,pupil,.5f,-1.f,offset,sky,size,v,l,s,at);
            bool valid = met;
            if (!met) {
                at = here-time*ground.way-pupil*spreads(ground.near,v,l)+wall.gone[k];
                valid = all(at-offset[k].xy>=0.f) && all(at-offset[k].xy<size);
                if (valid) {
                    s = lookAt(way,k,at,offset,sky);
                    if (s.name==strand.name && s.near>ground.near) { k = now; at = beside; s = ground; }
                }
            }
            // Both projections can leave the image. In that case use the ordinary reconstruction.
            if (valid && s.near<=strand.near*1.01f) { const float3 c = float3(image[k].read(uint2(at-offset[k].xy)).rgb); sum += seenLight(c,much); raw += c; continue; }
        }
        // First what the present look says of this moment and this part of the lens, then the same from look k. That one knows
        // finer edges, but only of what stands there now: an arm may have been elsewhere, and the wall behind it in sight.
        const float2 rests = here-time*own.way-pupil*spreads(own.near,v,l);
        float2 there = clamp(rests,offset[now].xy,size-.5f+offset[now].xy);
        Seen seen = lookAt(way,now,there,offset,sky);
        float near = -1;
        for (int c=0;c<tracks;++c) {
            Seen s;
            float2 at;
            if (meets(way,now,now,t[c],here,time,pupil,.8f,near,offset,sky,size,v,l,s,at)) { near = s.near; seen = s; there = at; }
        }
        const float edge = .9f*max(seen.near,own.near);
        if (near<0.f && min(seen.near,own.near)<edge) {
            // Between here and there something near ends. What it hides is most like what shows right beside that edge.
            float2 open = seen.near<edge ? there : here, shut = seen.near<edge ? here : there;
            for (int j=0;j<6;++j) {
                const float2 q = .5f*(open+shut);
                if (lookAt(way,now,q,offset,sky).near<edge) open = q; else shut = q;
            }
            const float2 q = clamp(open+1.5f*normalize(open-shut),offset[now].xy,size-.5f+offset[now].xy);      // clear of the edge itself
            there = lookAt(way,now,q,offset,sky).near<edge ? q : open;
            seen = lookAt(way,now,there,offset,sky);
        }
        // Nothing else may know it, so the pixels round it share an edge as the looks would.
        float3 found = float3(image[now].read(uint2(clamp(there-offset[now].xy+(k==now ? float2(0) : offset[k].xy),0.f,size-1.f))).rgb);
        if (k!=now) {
            near = -1;
            for (int c=0;c<tracks;++c) {
                Seen s;
                float2 at;
                if (!meets(way,k,now,t[c],here,time,pupil,.55f,near,offset,sky,size,v,l,s,at)) continue;
                // A shadow that has moved on must not come along either: a surface keeps to what is lit round this point of it now.
                // Light from all around has no such edges and every look sees other rays of it.
                // It still differs little from look to look, unless that one saw another colour: a hand before a skirt is one figure with it.
                float3 low = 1e9f, high = -1, dim = 1e9f, full = -1;
                for (int j=0;j<5;++j) {
                    const float2 q = clamp(there-offset[now].xy+float2(j==1 ? 1 : j==2 ? -1 : 0,j==3 ? 1 : j==4 ? -1 : 0),0.f,size-1.f);
                    const half4 m = way[now].read(uint2(q));
                    if (m.w!=s.name || abs(abs(float(m.z))-s.near)>.12f*s.near) continue;
                    const float3 light = soft[now].read(uint2(q)).rgb;
                    const float3 all = float3(image[now].read(uint2(q)).rgb), round = min(all,light), beside = all-round;
                    low = min(low,beside); high = max(high,beside);
                    if (any(light > 0.f)) { dim = min(dim,round); full = max(full,round); }
                }
                if (high.r<0.f) continue;
                // A thin shadow falls between the points of one look. Those before and after it have seen this place too.
                for (int j=now-1;j<=now+1;j+=2) {
                    if (j<0 || j>=looks) continue;
                    const float2 q = there+t[c].gone[j]-offset[j].xy;
                    if (any(q<0.f) || any(q>=size)) continue;
                    const half4 m = way[j].read(uint2(q));
                    if (m.w!=s.name || abs(abs(float(m.z))-s.near)>.12f*s.near) continue;
                    const float3 all = float3(image[j].read(uint2(q)).rgb), beside = all-min(all,soft[j].read(uint2(q)).rgb);
                    low = min(low,beside);
                }
                near = s.near;
                const uint2 q = uint2(at-offset[k].xy), spot = uint2(clamp(there-offset[now].xy,0.f,size-1.f));
                // A narrow surface can miss the whole grid. Only looks that found it say how bright it is, and the others know no light at all.
                const float3 other = soft[k].read(q).rgb, present = soft[now].read(spot).rgb;
                const float3 all = float3(image[k].read(q).rgb), round = min(all,other);
                const float3 borrowed = full.r < 0.f ? round : clamp(round,dim*.6f,full*1.6f+.002f);
                const float3 local = min(float3(image[now].read(spot).rgb),present);
                found = clamp(all-round,low*.92f,high*1.08f+.002f)
                      + (any(other > 0.f) ? mix(local,borrowed,even[k]) : local);
            }
        }
        sum += seenLight(found,much);
        raw += found;
    }
    out.write(float4(clamp(litAgain(sum/float(count),much),0.f,65504.f),alpha),p);
    light.write(float4(clamp(raw/float(count),0.f,65504.f),alpha),p);
}

// A log-average meter. Limit the lift so night stays night. It asks for so many places, evenly spread, that a lit window or
// two passing under them do not turn the whole picture up and down.
// Read the image and take the logarithm independently at every point. Leave
// the two operands separate to keep the original multiply-add and summation order.
kernel void coreMeterSamples(device const CoreView &view [[buffer(1)]], device float2 *readings [[buffer(2)]],
                             texture2d<float,access::read> image [[texture(0)]], texture2d<float,access::read> faces [[texture(1)]],
                             constant uint &kept [[buffer(0)]], uint p [[thread_position_in_grid]]) {
    const uint i = p%32;
    const int j = int(p/32);
    float2 uv = (float2(i,j/144)+(float2(j%12,j/12%12)+.5f)/12.f)/float2(32,18), d = uv-float2(.5f,.54f);
    float w = exp2(-15.f*dot(d,d));
    float4 face = faces.read(uint2(uv*float2(faces.get_width(),faces.get_height())));
    if (face.w==0.f || (kept && face.z<0.f)) w *= .06f;   // sky, or what shines by itself
    float luma = dot(image.read(uint2(uv*view.viewportAndFlags.xy)).rgb,float3(.2126f,.7152f,.0722f));
    readings[p] = float2(w,log2(clamp(luma,.001f,2.f)));
}

kernel void coreMeter(device CoreView &view [[buffer(1)]], device const float2 *readings [[buffer(2)]],
                      uint i [[thread_index_in_threadgroup]]) {
    float sum = 0, mass = 0;
    for (int j=0;j<18*144;++j) {
        const float2 reading = readings[32*j+i];
        sum += reading.x*reading.y;
        mass += reading.x;
    }
    float mean = simd_sum(sum)/simd_sum(mass);
    if (i==0) {
        float target = clamp(.61f*(log2(.15f)-mean),-1.55f,3.1f);
        view.weather.w *= exp2(target);
    }
}

kernel void coreHighlights(constant CoreView &view [[buffer(1)]], texture2d<float,access::read> image [[texture(0)]],
                           texture2d<float,access::write> output [[texture(1)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint2 limit = uint2(image.get_width(),image.get_height())-1u;
    float3 sum = 0;
    for (uint i=0;i<4;i++) {
        const uint2 at = uint2((float2(2u*p+uint2(i&1u,i>>1u))+.5f)*(float2(limit+1u)/view.viewportAndFlags.xy));
        float3 c = clamp(image.read(min(at,limit)).rgb,0.f,32.f);
        float peak = max(c.r,max(c.g,c.b));
        sum += c*(view.room.w>0 ? smoothstep(1.3f,3.6f,peak*view.weather.w) : smoothstep(.40f,1.65f,peak));
    }
    output.write(float4(sum*.25f,1),p);
}

// Half the size, each place from the sixteen round it. From only the four below, a glow would hop from block to block after a
// lamp that glides.
kernel void coreHalve(texture2d<float> from [[texture(0)]], texture2d<float,access::write> to [[texture(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 at = (float2(p)+.5f)/float2(to.get_width(),to.get_height()), s = .75f/float2(from.get_width(),from.get_height());
    to.write(.25f*(from.sample(smooth,at+s)+from.sample(smooth,at-s)+
                   from.sample(smooth,at+float2(s.x,-s.y))+from.sample(smooth,at+float2(-s.x,s.y))),p);
}

inline float3 filmFinish(float3 c, constant CoreView &view, texture2d<float,access::read> image,
                         texture2d<float> glow, uint2 xy) {
    c = max(c,float3(0));
    uint2 size = uint2(image.get_width(),image.get_height());
    if (view.finish.y > 0.f) {
        // Bounded local contrast protects stars and graphic edges against ringing.
        uint2 a = uint2(max(int2(xy)-1,int2(0))), b = min(xy+1u,size-1u);
        float3 near = (image.read(a).rgb+image.read(b).rgb+
                       image.read(uint2(a.x,b.y)).rgb+image.read(uint2(b.x,a.y)).rgb)*.25f;
        float3 delta = c-near;
        float3 limit = c*.28f;
        c += view.finish.y*clamp(delta,-limit,limit);
    }
    if (view.finish.x > 0.f) {
        constexpr sampler samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float2 uv = (float2(xy)+.5f)/float2(size);
        float lod = max(0.f,log2(float(min(size.x,size.y))/1080.f));
        float3 spread = 0;
        for (int j=0;j<5;j++) {
            float radius = lod+float(j)*1.29f;
            float2 s = exp2(radius)*.84f/float2(size);
            float3 v = glow.sample(samp,uv+s,level(radius)).rgb + glow.sample(samp,uv-s,level(radius)).rgb;
            s.x = -s.x;
            v += glow.sample(samp,uv+s,level(radius)).rgb + glow.sample(samp,uv-s,level(radius)).rgb;
            spread += v*(.25f*(.30f-.05f*float(j)));
        }
        c += spread*view.finish.x;
    }
    c = clamp(c*view.weather.w,0.f,4096.f);
#if !ASHEN_PQ
    if (view.room.w>0) {
        // Wide colour filters share some light, especially in the shoulder.
        float high = max3(c.r,c.g,c.b);
        c = mix(c,float3(high),(.018f+.09f*smoothstep(.65f,6.f,high))*saturate(1.f-3.f*min3(c.r,c.g,c.b)/max(.0001f,high)));
        c += c*(.45f*exp(-c*17.f));
        float peak = max3(c.r,c.g,c.b);
        float3 x = c*(1.75f*c+.11f);
        float3 print = x/(x+.52f*c+.19f);
        float3 hue = c*((1.75f*peak+.11f)/(peak*(1.75f*peak+.63f)+.19f));
        return pow(mix(hue,print,.58f+.42f*smoothstep(.8f,5.f,peak)),1.f/2.2f);
    }
    // Keep shadow levels and compress bright colors toward white gradually.
    float peak = max(c.r,max(c.g,c.b));
    float3 over = max(c-.34f,float3(0));
    float3 shoulder = min(c,float3(.34f)) + .66f*over/(over+.66f);
    float x = max(0.f,peak-.34f);
    float3 hue = c*((.34f+.66f*x/(x+.66f))/max(peak,.34f));
    c = mix(shoulder,hue,.35f*(1.f-smoothstep(1.5f,6.f,peak)));
#endif
    return pow(c,float3(1.f/2.2f));
}
#endif

// A figure for its outline. Open lips are closed by a veil, or light would run along them as if there were nothing behind.
inline float4 coreStanding(const device CoreObject &o, uint i, constant CoreView &view) {
    if (o.wear) {
        const device CoreSeen &seen = o.wear->seen[i*uint(o.wear->kind.z)];
        if (char4(seen.own).z < 0) i = uint(ushort2(seen.at).x)|uint(ushort2(seen.at).y)<<16;
    }
    const float s = coreMoment(o,view); float3 at = corePoint(o,i);
    if (s > 0.f) at = mix(at,corePoint(*o.later,i),s);
    const float4 clip = view.camera*float4(at,1.f); return view.room.w>0 ? clip : coreProject(clip);
}
vertex float4 coreCovered(uint i [[vertex_id]], uint id [[instance_id]], const device CoreObject *objects [[buffer(0)]], constant CoreView &view [[buffer(1)]]) { return coreStanding(objects[id],i,view); }

// The same figure without its thin cloth, which hides nothing.
vertex float4 coreUncovered(uint i [[vertex_id]], uint id [[instance_id]], const device CoreObject *objects [[buffer(0)]], constant CoreView &view [[buffer(1)]]) {
    const device CoreObject &o = objects[id];
    return o.wear && char4(o.wear->seen[i*uint(o.wear->kind.z)].own).z > 0 ? float4(NAN) : coreStanding(o,i,view);
}

// How far every dot of a figure lies from its outline, in metres. First the outline of all of it, then that of a part with more of it well behind.
// Then both once more for what lies under thin cloth.
struct CoreEdges {
    depth2d<float,access::read> depth;
    constant CoreView &view;
    float2 size;
    float away, back;                          // how far the dot is from the eye, and how much farther is well behind
    int2 from;

    bool none(float z) const { return view.room.w>0 ? z <= 0.f : z >= 1.f; }    // by day what is far is nought
    float3 point(float2 at, float z) const {
        const float4 p = view.inverseCamera*float4(at/size*float2(2.f,-2.f)+float2(-1.f,1.f),view.room.w>0 ? z : z*2.f-1.f,1.f);
        return p.xyz/p.w;
    }
    bool over(float2 step, bool part) const {
        const int2 q = int2(floor(float2(from)+.5f+step));
        if (any(q < 0) || any(q >= int2(size))) return false;
        const float z = depth.read(uint2(q));
        if (none(z)) return true;
        return part && distance(point(float2(q)+.5f,z),view.eyeAndPlane.xyz)-away > back;
    }
};

inline float2 coreReached(depth2d<float,access::read> depth, constant CoreView &view, float reach, uint2 at) {
    CoreEdges e = {depth,view,float2(depth.get_width(),depth.get_height()),0.f,.85f*reach,int2(at)};
    const float far = depth.read(at);
    if (e.none(far)) return float2(0.f);
    const float2 mid = float2(at)+.5f; const float3 here = e.point(mid,far);
    e.away = distance(here,view.eyeAndPlane.xyz);
    const float dot_ = max(length(e.point(mid+float2(1.f,0.f),far)-here),1e-7f), wide = reach/dot_; // metres in a dot, and dots to look
    float2 best = reach;
    for (int k=0; k<48; ++k) {
        const float a = 6.2831853f*float(k)/48.f; const float2 way = float2(cos(a),sin(a));
        for (int part=0; part<2; ++part) {
            float in = 0.f; const float most = min(wide,best[part]/dot_);
            for (int j=1; j<=12; ++j) {
                const float r = most*float(j)/12.f;
                if (!e.over(way*r,part)) { in = r; continue; }
                float out = r;
                for (int s=0; s<4; ++s) { const float half_ = .5f*(in+out); if (e.over(way*half_,part)) out = half_; else in = half_; }
                best[part] = min(best[part],.5f*(in+out)*dot_); break;
            }
        }
    }
    return best;
}

kernel void coreOutline(depth2d<float,access::read> depth [[texture(0)]], texture2d<float,access::write> image [[texture(1)]], depth2d<float,access::read> under [[texture(2)]],
                        constant CoreView &view [[buffer(1)]], constant float &reach [[buffer(2)]], constant uint &twice [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const float2 all = coreReached(depth,view,reach,at); image.write(float4(all,twice ? coreReached(under,view,reach,at) : all),at);
}

#if ASHEN_LINEAR
// The mask for the post hook, at the size of the finished picture.
kernel void coreMarks(texture2d<float> small [[texture(0)]], texture2d<float,access::read_write> large [[texture(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(p)+.5f)/float2(large.get_width(),large.get_height());
    large.write(float4(large.read(p).rgb,small.sample(smooth,uv).a),p);
}
#endif

// Pack on the GPU after grading. RGB8 and P010 use three bytes per pixel, RGB16 uses six.
// The post hook runs once per output pixel, after optional MetalFX scaling.
// In film `light` is the glow at every size, otherwise all light as it is.
inline float3 coreGrade(constant CoreView &view, texture2d<float,access::read> image,
                        texture2d<float> light, uint2 xy) {
    float3 color = image.read(xy).rgb;
#if ASHEN_FILM
    color = filmFinish(color,view,image,light,xy);
#elif ASHEN_LINEAR
    // Soft halation only from pixels above diffuse white. Evaluate the
    // highlight layer at output resolution, preserving the sharp core.
    float3 bloom = 0;
    int2 size = int2(image.get_width(), image.get_height());
    const float2 part = float2(light.get_width(),light.get_height())/float2(size);
    for (int i=0; i<20; ++i) {
        float a = float(i)*2.39996323f;
        float r = (float(i)+.5f)*.05f;
        int2 delta = int2(round(float2(cos(a),sin(a))*float(size.y)*.021f*r*r));
        float3 bright = light.read(uint2((float2(clamp(int2(xy)+delta,int2(0),size-1))+.5f)*part)).rgb;
        bloom += min(bright,float3(8))*smoothstep(1.f,3.f,max(bright.r,max(bright.g,bright.b)));
    }
    color = clamp((color + bloom*.004f)*view.weather.w,float3(0),float3(4096.f));
#if !ASHEN_PQ
    // A shoulder above middle gray retains bright detail on the SDR preview.
    color = (color*(2.51f*color+.03f))/(color*(2.43f*color+.59f)+.14f);
#endif
    color = pow(color,float3(1.f/2.2f));
#endif
    float mark = 1.f-saturate(image.read(xy).a);
    // ASHEN_POST
    return color;
}

#if ASHEN_PQ
// Linear Rec.709 -> Rec.2020 -> ST 2084 -> video-range 10-bit 4:2:0.
// One thread owns an entire 2x2 luma block and its interleaved chroma pair.
inline float3 corePQ(float3 color) {
    float3 rgb = pow(max(color,float3(0)),float3(2.2f));
    float3 wide = float3(dot(rgb,float3(.627404f,.329283f,.043313f)),
                         dot(rgb,float3(.069097f,.919540f,.011363f)),
                         dot(rgb,float3(.016391f,.088013f,.895596f)));
    float3 nits = wide*203.f;
    float peak = max(nits.r,max(nits.g,nits.b));
    if (peak>400.f) nits *= (1000.f-600.f*exp((400.f-peak)/600.f))/peak;
    float3 m = pow(nits*.0001f,float3(2610.f/16384.f));
    return pow((3424.f/4096.f+(2413.f/128.f)*m)/(1.f+(2392.f/128.f)*m),float3(2523.f/32.f));
}

kernel void corePack(constant CoreView &view [[buffer(1)]],
                     texture2d<float,access::read> image [[texture(0)]],
                     texture2d<float> glow [[texture(1)]],
                     device ushort *output [[buffer(0)]], uint2 block [[thread_position_in_grid]]) {
    uint w=image.get_width();
    float2 chroma=0;
    for (uint i=0; i<4; ++i) {
        uint2 xy=block*2u+uint2(i&1u,i>>1u);
        float3 c=corePQ(coreGrade(view,image,glow,xy));
        float y=dot(c,float3(.2627f,.6780f,.0593f));
        output[xy.y*w+xy.x]=ushort(round(64.f+876.f*y))<<6;
        chroma+=float2((c.b-y)/1.8814f,(c.r-y)/1.4746f);
    }
    uint idx=w*(image.get_height()+block.y)+2*block.x;
    ushort2 uv=ushort2(round(512.f+224.f*chroma));
    output[idx]=uv.x<<6;
    output[idx+1]=uv.y<<6;
}
#else
#if ASHEN_SDR_BITS > 8
using CoreChannel = ushort;
#else
using CoreChannel = uchar;
#endif
kernel void corePack(constant CoreView &view [[buffer(1)]],
                     texture2d<float, access::read> image [[texture(0)]],
                     texture2d<float> glow [[texture(1)]],
                     device CoreChannel *output [[buffer(0)]], uint2 xy [[thread_position_in_grid]]) {
    uint i = (xy.y * image.get_width() + xy.x) * 3;
    float3 c = coreGrade(view,image,glow,xy);
#if ASHEN_FILM
    // Fixed, zero-centred triangular dither keeps smooth skies from banding.
    float noise = studioHash(float3(float2(xy),.93f))-studioHash(float3(float2(xy),4.37f));
    c += noise/float((1u << ASHEN_SDR_BITS)-1u);
#endif
#if ASHEN_SDR_BITS > 8
    ushort3 rgb = ushort3(round(saturate(c) * 65535.f));
#else
    uchar3 rgb = uchar3(round(saturate(c) * 255.f));
#endif
    output[i] = rgb.r;
    output[i+1] = rgb.g;
    output[i+2] = rgb.b;
}
#endif
