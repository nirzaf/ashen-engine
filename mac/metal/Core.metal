// Metal port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#include <metal_stdlib>
using namespace metal;

// A lamp is a glowing capsule. A point has both ends in one place.
struct CoreLamp {
    float4 from;   // one end in metres, w = radius
    float4 to;     // the other end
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
    float4 room;    // number of lamps, dust in the air, number of things whose glow is sought
    float4 level[6]; // each sun map's scale XY and offset XY, from the whole scene down to what stands close
    CoreLamp lamps[64];
};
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
constant int coreWornMost = 40, coreWornSteps = 12;
struct CoreSeen {            // where a vertex lies on one picture
    packed_ushort2 at;       // -.5 to 1.5 of its width and height
    uchar seen, share;       // how much of the light there is its own, and how much of its coat is this picture
    packed_char4 own;        // -127 where it wears its own colour
};
#if ASHEN_WORN
#define CoreWornPicture texture2d<float>
#else
#define CoreWornPicture ulong
#endif
struct CoreWorn {
    CoreWornPicture picture[coreWornMost]; // colour, and the distance to the outline
    float4 from[coreWornMost];             // the side it was taken from in degrees, pixels in a centimetre, width, height
    float4 even[coreWornMost*coreWornSteps]; // what takes the light along the outline away, every fifth of a centimetre
    int4 count;                            // how many there are
};
struct CoreBind;
struct CoreBone;
struct CoreWear {            // one mesh in one pose
    const device CoreWorn *set;
    const device CoreSeen *seen;
    const device CoreBind *bind;   // which bones have turned it since the pictures were taken, or null
    const device CoreBone *bones;
    const device float4 *tone;     // the colour of the cloth where an arm goes over into the trunk and how much every vertex takes on of it, or null
    uint2 spare;
    float4 middle[2];        // of the head and of the trunk, and in w how much its limbs have moved
    int4 kind;               // nothing, whether it has the features of a face, pictures in the set
};

// A mesh stays on the GPU in its own coordinates. A pose is only a list of
// these records in draw order, so moving an object rewrites 208 bytes.
struct CoreObject {
    float4 place[3];   // rows of the 3x4 local-to-world matrix
    float4 turn[3];    // inverse transpose, w = reflection, emission, tag
    float4 albedo;     // rgb, w = packed optics
    float4 finish;     // roughness, metallic, grain, how often its glow is sought at each of its triangles
    const device packed_float3 *points;
    const device packed_float3 *normals;
    const device packed_float3 *surface; // albedo and finish pairs of a figure
    const device float *smoke;           // or one plume seed per vertex
    const device uint *corners;          // shared vertices, three per triangle
    const device CoreObject *later;      // the same object as the shutter closes, or null
    const device packed_float3 *wrap;    // where each vertex is on its pictures, and a colour in the third number. Of a figure, where it is at rest
    const device CorePaint *paint;       // those pictures, or null
    const device CoreWear *wear;         // the pictures a figure wears, or null
    uint glows;                          // from the first record on: which objects glow,
    float upto;                          // and the share of the light that they and those before them give
};

// An object has one tag, so the host compiles a shot's hooks once for each tag in
// use. The compiler then drops every branch written for the others. Unused code
// still slows a large shader, and a function constant here costs more than it saves.
#ifdef ASHEN_TAG
#define CORE_TAG(drawn) float(ASHEN_TAG)
#else
#define CORE_TAG(drawn) (drawn)
#endif

// One upload holds both ends of the exposure. Every sample in between is made
// here, so smooth motion costs draws and never another pose.
inline float coreMoment(const device CoreObject &o, constant CoreView &view) {
    return o.later ? view.finish.w : 0.f;
}

inline float3 corePoint(const device CoreObject &o, uint i) {
    float4 p = float4(float3(o.points[i]),1.f);
    return float3(dot(o.place[0],p),dot(o.place[1],p),dot(o.place[2],p));
}

inline float3 coreNormal(const device CoreObject &o, uint i) {
    float3 n = o.normals[i];
    return normalize(float3(dot(o.turn[0].xyz,n),dot(o.turn[1].xyz,n),dot(o.turn[2].xyz,n)));
}

inline float3 coreAlbedo(const device CoreObject &o, uint i) {
    return o.surface ? float3(o.surface[2*i]) : o.albedo.xyz;
}

inline float3 coreFinish(const device CoreObject &o, uint i) {
    if (o.surface) return float3(o.surface[2*i+1]);
    // Grain is otherwise in [0, 1]. Reserve [2, 3] for plume seeds.
    return float3(o.finish.xy,o.smoke ? 2.f+o.smoke[i] : o.finish.z);
}

struct CoreVaryings {
#if ASHEN_LIFE
    float4 position [[position, invariant]]; // its depth is laid down first by other code, and has to match
#else
    float4 position [[position]];
#endif
    float3 worldPoint;
#if ASHEN_RT
    float3 still; // where it was as the shutter opened, which is the moment that rays see
#endif
    float3 normal;
    float3 albedo;
    float3 finish;
    float reflection, emission, tag;
    float optics [[flat]];
    float4 lightClip [[centroid_perspective]];
    float3 local; // the mesh's own coordinates
    float lies;   // 1 where it lies in the mirror plane, before a MOVE hook raises waves on it
#if ASHEN_PAINT
    float2 wrap;
    float4 ink;
    uint own [[flat]];
#endif
#if ASHEN_LIFE == 1
    float3 rest; // where this skin is on the body at rest, so its pores stay on it however it bends
#endif
#if ASHEN_WORN
    uint wornBy [[flat]];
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
    packed_uchar4 bone;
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
    float4 shape;      // x how flat that is, y how much the air stirs by itself, z how much thicker a garment under another one makes it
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

// Where something that hangs is. It is a weight on a string. The string leans as far as gravity, what carries it
// and the air have it, and stays as long as it is.
inline void coreHang(CoreBind b, const device CoreBone *bones, uint count, float3 p, float4 q, float4 air, float stir, float3 lag, bool faces,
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
    for (uint k = 0; k < count; ++k) {
        const device CoreBone &o = bones[k];
        if (o.shape.x <= 0.f) continue;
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
    for (uint k = 0; k < count; ++k) {
        const device CoreBone &o = bones[k];
        if (o.shape.x <= 0.f) continue;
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

inline float3 coreJoined(float3 p, float3 rest, uint mark, const device CoreJoin &join, const device float *grids, const device CoreBone *bones, thread float4 &tone) {
    const uint tag = mark&3u; const float hid = float(mark>>2)/63.f; // how surely no picture shows it, for the other one lay on it
    const device CoreBone &trunk = bones[join.bones.x];
    const int3 n = join.size.xyz; const int many = n.x*n.y*n.z, few = join.size.w;
    const device float4 *tones = (const device float4 *)(grids+4*many);
    const float3x3 R = transpose(float3x3(trunk.now[0].xyz,trunk.now[1].xyz,trunk.now[2].xyz));
    float3 up[2];
    for (int a = 0; a < 2; ++a) up[a] = join.lift[a].xyz*bones[join.bones[a+1]].swell.z;
    const auto much = [&](float3 q, int a) { return 1.f-smoothstep(.2f,1.f,distance(q,join.joint[a].xyz)/join.joint[a].w); };
    if (tag == 1) for (int a = 0; a < 2; ++a) p += R*up[a]*much(rest,a);
    for (int a = 0; a < 2; ++a) {
        const device CoreBone &arm = bones[join.bones[a+1]];
        const float k = max(arm.swell.y,1e-5f), raised = arm.swell.w;
        if (tag != 1 && tag != uint(a+2)) continue;
        if (raised <= 0.f && (hid <= 0.f || (tag != 1 && join.way[a].w <= 0.f))) continue;
        const float3x3 A = transpose(float3x3(arm.now[0].xyz,arm.now[1].xyz,arm.now[2].xyz));
        const float step = join.low[a].w; const float3 low = join.low[a].xyz; const float3 from = p;
        float own = 0.f, share = 0.f, inside = 0.f;
        for (int t = 0; t < 7; ++t) {
            const float3 qa = coreHome(arm,p), high = coreHome(trunk,p); float3 qt = high-up[a]*much(high,a); qt = high-up[a]*much(qt,a);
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

kernel void coreBend(const device packed_float3 *points [[buffer(0)]], const device packed_float3 *normals [[buffer(1)]],
                     const device CoreBind *bind [[buffer(2)]], const device CoreBone *bones [[buffer(3)]],
                     device packed_float3 *bent [[buffer(4)]], device packed_float3 *turned [[buffer(5)]],
                     device packed_float3 *facing [[buffer(6)]], constant bool &faces [[buffer(7)]],
                     const device CoreJoin &join [[buffer(8)]], const device float *grids [[buffer(9)]],
                     const device uchar *tags [[buffer(10)]], constant bool &joins [[buffer(11)]],
                     device float4 *tones [[buffer(12)]],
                     constant uint &count [[buffer(13)]], uint i [[thread_position_in_grid]]) {
    const CoreBind b = bind[i];
    const float3 p = points[i], middle = b.middle;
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
    if (hangs) coreHang(b,bones,count,p,q,air,stir,lag,faces,place,n);
    if (joins) {
        float4 tone = 0.f;
        if (tags[i]) place = coreJoined(place,p,tags[i],join,grids,bones,tone);
        tones[i] = float4(tone.xyz*tone.w,tone.w);
    }
    bent[i] = place;
    turned[i] = n;
    if (faces) facing[i] = float3(0);
}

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

// Which way the triangles around every vertex face, added up.
kernel void coreFaces(const device packed_float3 *points [[buffer(0)]], const device packed_uint3 *corners [[buffer(1)]],
                      device atomic_float *facing [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint3 k = corners[i];
    const float3 a = points[k.x], n = 1e6f*cross(float3(points[k.y])-a,float3(points[k.z])-a);
    for (int c = 0; c < 3; ++c) for (int x = 0; x < 3; ++x)
        atomic_fetch_add_explicit(facing+3*k[c]+x,n[x],memory_order_relaxed);
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
kernel void coreFacing(const device CoreBind *bind [[buffer(0)]], const device CoreBone *bones [[buffer(1)]],
                       const device packed_float3 *before [[buffer(2)]], const device packed_float3 *after [[buffer(3)]],
                       device packed_float3 *normals [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float3 a = before[i], b = after[i];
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

inline float4 coreCast(const device CoreObject &o, uint i, constant CoreView &view, uint level) {
    float s = coreMoment(o,view);
    float3 at = corePoint(o,i);
    if (s > 0.f) at = mix(at,corePoint(*o.later,i),s);
    float4 p = coreProject(view.sunMatrix * float4(at, 1));
    // Shadow UVs grow upward in light space. Keep the corresponding rows in
    // increasing memory order so caster and receiver slopes share one basis.
    p.xy = p.xy*view.level[level].xy+view.level[level].zw*p.w;
    p.y = -p.y;
    return p;
}

vertex float4 coreCaster(uint i [[vertex_id]], uint id [[instance_id]],
                         const device CoreObject *objects [[buffer(0)]],
                         constant CoreView &view [[buffer(1)]], constant uint &level [[buffer(5)]]) {
    return coreCast(objects[id],i,view,level);
}

fragment float2 coreSlope(float4 p [[position]]) {
    return clamp(float2(dfdx(p.z), dfdy(p.z)), float2(-1), float2(1));
}

// The share of everything around that a surface mirrors, over the whole lobe.
inline float3 coreMirrored(float3 face, float rough, float nv) {
    float4 r = rough*float4(-1.f,-.0275f,-.572f,.022f)+float4(1.f,.0425f,1.04f,-.04f);
    float a = min(r.x*r.x,exp2(-9.28f*nv))*r.x+r.y;
    return face*(-1.04f*a+r.z)+(1.04f*a+r.w);
}

// The sky as a rough mirror sees it, over ground of a middling grey in the same light.
inline float3 coreAround(float3 dir, float rough, constant CoreView &view) {
    float3 sky = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,pow(saturate(dir.z),.58f));
    sky = pow(max(sky,float3(0)),float3(2.2f));
    float3 fill = view.sunlightAndAmbient.w*mix(float3(.50,.43,.39),float3(.81,.94,1.13),.5f+.5f*dir.z);
    float up = smoothstep(-.06f-.9f*rough,.06f+.9f*rough,dir.z);
    float3 ground = .4f*(fill+view.sunlightAndAmbient.xyz*view.directionAndPower.w*saturate(view.directionAndPower.z));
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
inline float3 coreGloss(float3 n, float3 v, float3 l, float wide, float3 face) {
    float3 h = normalize(l+v);
    float nl = saturate(dot(n,l)), nv = max(abs(dot(n,v)),.002f), nh = saturate(dot(n,h));
    float d = nh*nh*(wide-1.f)+1.f;
    float seen = .5f/max(1e-5f,nl*sqrt(nv*nv*(1.f-wide)+wide)+nv*sqrt(nl*nl*(1.f-wide)+wide));
    return (face+(1.f-face)*pow(1.f-saturate(dot(v,h)),5.f))*(wide/max(1e-9f,d*d)*seen*nl);
}

#if ASHEN_PAINT && ASHEN_VEIL
struct CoreCast { float4 position [[position]]; float2 wrap; float4 ink; uint own [[flat]]; };

// Leaves and lace throw shadows with holes in them, and gauze a thin one.
vertex CoreCast coreVeilCaster(uint i [[vertex_id]], uint id [[instance_id]],
                               const device CoreObject *objects [[buffer(0)]], constant CoreView &view [[buffer(1)]],
                               constant uint &level [[buffer(5)]]) {
    return {coreCast(objects[id],i,view,level),float3(objects[id].wrap[i]).xy,coreInk(objects[id],i),id};
}

fragment float2 coreVeilSlope(CoreCast in [[stage_in]], const device CoreObject *objects [[buffer(4)]]) {
    const device CorePaint &q = *objects[in.own].paint;
    float solid = coreLook(q,in.wrap,in.ink,bias(0.f)).opacity;
    uint2 cell = uint2(in.position.xy) & 3u;
    const float order[16] = {0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5};
    float2 slope = clamp(float2(dfdx(in.position.z),dfdy(in.position.z)),float2(-1),float2(1));
    if (solid < (q.light.w > 1.5f ? (order[4*cell.y+cell.x]+.5f)/16.f : q.way.y)) discard_fragment();
    return slope;
}
#endif

struct CoreSky {
    float4 position [[position]];
    float2 ndc;
};

vertex CoreSky coreBackground(uint i [[vertex_id]]) {
    float2 p = float2(float((i << 1) & 2u), float(i & 2u)) * 2.0f - 1.0f;
    return {float4(p, 0, 1), p};
}

inline float coreGrain(float3 p);
inline float coreShuffle(float2 pixel, float index);

// World-anchored stars and a moving slab of participating cloud density.
inline float studioHash(float3 p) {
    p = fract(p * float3(.1031, .11369, .13787));
    p += dot(p, p.yzx + 19.19f);
    return fract((p.x + p.y)*p.z);
}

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
    if (view.weather.x <= 0 || ray.z < .005f) return rgb;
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

// ASHEN_COMMON
fragment float4 coreSky(CoreSky in [[stage_in]], constant CoreView &view [[buffer(1)]]) {
    float4 farPoint = view.inverseCamera * float4(in.ndc, 1, 1);
    float3 ray = normalize(farPoint.xyz / farPoint.w - view.eyeAndPlane.xyz);
    float3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.f, ray.z), .58f));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.f);
    // It has the colour of its light and stays as bright, and one that gives little is a moon.
    const float3 shines = view.sunlightAndAmbient.xyz; float3 own = min(shines/float3(1.f,.86f,.67f), 1.6f);
    own *= max(1.f, max3(shines.x,shines.y,shines.z)/max(dot(own,float3(.2126f,.7152f,.0722f)),1e-4f));
    sky += (float3(.25, .17, .08) * pow(sun, 24.f) + float3(.6, .51, .32) * smoothstep(.9994f, .99983f, sun))
         * own * pow(min(1.f,view.directionAndPower.w),.45f);
    sky = studioSky(sky, ray, float2(length(dfdx(ray)),length(dfdy(ray))), view);
    // inverseCamera already includes the jitter for world-space rays. Screen
    // shaders using in.ndc need the same subpixel sample position.
    in.ndc += view.shutter.xy;
    // ASHEN_SKY
#if ASHEN_LINEAR
    sky = pow(max(sky,float3(0)),float3(2.2f));
#endif
    return float4(sky, 1);
}

#if ASHEN_LIFE == 3
// A strand is a flat ribbon for rays and turns to face the eye when it is drawn.
// Its normals run along it and finish.y is half its width, negative on one edge.
inline float3 strandPoint(const device CoreObject &o, uint i, constant CoreView &view, float3 along) {
    float3 t = float3(o.normals[i]), side = normalize(cross(t,abs(t.z)<.95f ? float3(0,0,1) : float3(0,1,0)));
    float half_ = float3(o.surface[2*i+1]).y;
    float4 p = float4(float3(o.points[i])-side*half_,1.f);
    float3 at = float3(dot(o.place[0],p),dot(o.place[1],p),dot(o.place[2],p));
    float size = length(float3(dot(o.place[0].xyz,side),dot(o.place[1].xyz,side),dot(o.place[2].xyz,side)));
    // From afar a strand is drawn at least most of a pixel wide, so it stays a line and not a row of dots.
    float w = (view.camera*float4(at,1)).w, pixel = 2.f*w/(length(float3(view.camera[0][1],view.camera[1][1],view.camera[2][1]))*view.viewportAndFlags.y);
    half_ *= size*clamp(.30f*pixel/max(abs(half_)*size,1e-7f),1.f,2.6f);
    return at+normalize(cross(along,view.eyeAndPlane.xyz-at))*half_;
}
#endif

#if ASHEN_WORN
constant float coreWornLit = 1.6f; // LIT in around.py
struct CoreWornAt { float2 at[4]; float4 seen, share; int4 which; float plain, hollow; bool own; };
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

// The colour of a point as its pictures show it.
inline float3 coreWorn(const CoreWornAt in, const device CoreWear &wear, float3 base, float slant, float each) { // each: how many centimetres of it one dot of the screen covers
    constexpr sampler smooth(filter::linear,mip_filter::linear,address::clamp_to_edge,max_anisotropy(4));
    const device CoreWorn &set = *wear.set;
    // The light along the outline of a picture moves on to the outline that shows from here.
    const float round = clamp(5.f*(1.f-sqrt(max(0.f,slant*(2.f-slant))))*5.f,0.f,float(coreWornSteps-1)); const int near = min(int(round),coreWornSteps-2);
    float3 rim = 0.f; float4 sum = 0.f;
    for (int j=0; j<4; ++j) {
        if (in.which[j] < 0) continue;
        const int k = in.which[j]; const float4 from = set.from[k], dot_ = set.picture[k].sample(smooth,in.at[j]/from.zw,level(log2(max(1.f,each*from.y)))); // two facets side by side may keep different pictures, so the step between them says nothing
        float edge = dot_.a*2.f-1.f; edge = edge*abs(edge)*2.6f*from.y;
        const float deep = clamp(edge/from.y*5.f-.5f,0.f,float(coreWornSteps-1)); const int low = min(int(deep),coreWornSteps-2);
        const float3 even = mix(set.even[k*coreWornSteps+low].xyz,set.even[k*coreWornSteps+low+1].xyz,deep-float(low));
        sum += in.share[j]*float4(dot_.rgb*even*in.seen[j],1.f);
        rim += in.share[j]/sqrt(clamp(mix(set.even[k*coreWornSteps+near].xyz,set.even[k*coreWornSteps+near+1].xyz,round-float(near)),.38f,1.f));
    }
    rim = (rim+max(0.f,1.f-sum.w))/max(1.f,sum.w); // and fades with the pictures into plain skin
    float dim = 0.f; for (int j=0; j<4; ++j) dim += in.which[j] < 0 ? 0.f : in.share[j]*in.seen[j]; // where one is shown much brighter or darker than it is, all of them tell the colour
    const float3 worn = sum.rgb/max(sum.w,1e-3f), told = base*dot(worn,float3(1.f))/max(dot(base,float3(1.f)),1e-3f);
    const float known = in.own ? 0.f : saturate(sum.w)*(1.f-smoothstep(0.f,1.f,in.plain));
    float3 own = mix(base,mix(worn,told,saturate(5.f*abs(log(max(dim/max(sum.w,1e-3f),1e-2f)))-.5f)),known); own *= min(1.f,.97f/max(max(own.x,max(own.y,own.z)),1e-3f)); // all of it together, or a shine turns green
    const float3 lit = own*mix(rim,float3(1.f),in.hollow); // beside a nose the light runs along no outline
    const float top = max(lit.x,max(lit.y,lit.z)), full = max(.6f,max(own.x,max(own.y,own.z)));
    return top > full ? lit*min((full+.25f*(top-full))/top,.97f/top) : lit; // what is bright by itself takes less of it and keeps its color
}
#endif

vertex CoreVaryings coreGeometry(uint i [[vertex_id]], uint id [[instance_id]],
                                const device CoreObject *objects [[buffer(0)]],
                                constant CoreView &view [[buffer(1)]]) {
    const device CoreObject &o = objects[id];
    float s = coreMoment(o,view);
    float3 at = corePoint(o,i), normal = coreNormal(o,i), albedo = coreAlbedo(o,i);
    float emission = o.turn[1].w;
#if ASHEN_LIFE == 3
    at = strandPoint(o,i,view,normal);
#endif
#if ASHEN_RT
    const float3 still = at;
#endif
    if (s > 0.f) {
        const device CoreObject &end = *o.later;
#if ASHEN_LIFE == 3
        at = mix(at,strandPoint(end,i,view,coreNormal(end,i)),s);
#else
        at = mix(at,corePoint(end,i),s);
#endif
        normal = normalize(mix(normal,coreNormal(end,i),s));
        albedo = mix(albedo,coreAlbedo(end,i),s);
        emission = mix(emission,end.turn[1].w,s);
    }
    const float lies = normal.z > .9f && abs(at.z-view.eyeAndPlane.w) < .06f ? 1.f : 0.f;
    const float3 stood = at;
    // ASHEN_MOVE
    float4 p = float4(at, 1);
    // Shadow maps and rays know a mesh without the hook. What throws a shadow gets its light there too,
    // or a dent would lie inside of it and be black.
    const bool casts = o.albedo.w >= 0.f;
    return {coreProject(view.camera * p), p.xyz,
#if ASHEN_RT
            s > 0.f || casts ? still : p.xyz,
#endif
            normal, albedo, coreFinish(o,i),
            o.turn[0].w, emission, o.turn[2].w, o.albedo.w, view.sunMatrix * float4(casts ? stood : at, 1), float3(o.points[i]), lies
#if ASHEN_PAINT
            , float3(o.wrap[i]).xy, coreInk(o,i), id
#endif
#if ASHEN_LIFE == 1
            , float3(o.wrap[i])
#endif
#if ASHEN_WORN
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
    if (abs(plane.z) > 1e-6f * length(plane))
        dz = -plane.xy / plane.z / (side*fit.xy);
    float tolerance = .000002f + min(dot(abs(dz), float2(1.f / 128.f)), .00008f);
    // A separable quadratic B-spline has three nonzero taps per axis.
    // Weights fade to zero at texel boundaries as the receiver moves.
    float2 f = fract(xy);
    float2 left = .5f*(1.f-f)*(1.f-f);
    float2 right = .5f*f*f;
    float2 weights[3] = {left, 1.f-left-right, right};
    float sum = 0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float weight = weights[i+1].x * weights[j+1].y;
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

// The same for a place that a ray found, where there are no neighbours to lean on.
inline float corePlainSun(float3 p, constant CoreView &view, CoreShadow shadow) {
    if (view.viewportAndFlags.z <= 0.f) return 1.f;
    const float4 clip = view.sunMatrix*float4(p,1.f);
    const float side = float(shadow.get_width());
    const uint level = coreLevel(clip.xy,view,side,2.f/side,.004f);
    const float2 at = clip.xy*view.level[level].xy+view.level[level].zw;
    const float z = clip.z*.5f+.5f;
    if (z < 0.f || any(abs(at) >= 1.f)) return 1.f;
    const float3 x = float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x), y = float3(view.sunMatrix[0].z,view.sunMatrix[1].z,view.sunMatrix[2].z);
    const float slack = (.0015f+3.f/(length(x)*side*view.level[level].x))*.5f*length(y);
    return step(min(z,1.f)-slack,shadow.read(uint2((at*.5f+.5f)*side),level));
}

// Gaussian approximation to the pixel integral of sin(phase). Fade out
// waves above the sampling limit at the horizon and at grazing angles.
inline float filteredWave(float phase, float2 gradient, float samples) {
    return sin(phase)*exp(-dot(gradient,gradient)/(24.f*max(1.f,samples)));
}

// Three unsigned bytes packed as one exactly representable float. The
// negative encoding lets area shadow rays skip non-casting instances.
inline float3 coreOptics(float encoded) {
    uint bits = uint(encoded < 0.f ? -1.f-encoded : encoded);
    return float3(float(bits & 255u)/255.f, float((bits>>8)&255u)/255.f, float(bits>>16)*.001f);
}

struct CoreEmitter {
    float3 direction;
    float3 energy;
    float spread;
};

inline CoreEmitter coreEmitter(float3 point, constant CoreView &view) {
    float3 energy = view.directionAndPower.w*view.sunlightAndAmbient.xyz;
    if (view.lamp.w <= 0.f) return {view.directionAndPower.xyz,energy,0.f};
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

// Water, and any other mirror that nobody called rough or smooth.
inline bool coreWater(float rough) { return abs(rough-.55f) < 1e-4f || abs(rough-.7f) < 1e-4f; }

// Light laid over light as display colours.
inline float3 coreLaid(float3 under, float3 over, float much) {
    return pow(mix(pow(max(under,float3(0)),float3(1.f/2.2f)),pow(max(over,float3(0)),float3(1.f/2.2f)),much),float3(2.2f));
}

// How much a coat that mirrors hides of what it lies on, more at a slant.
inline float coreCoat(float much, float nv) {
#if ASHEN_TRACE
    return much*(.46f+.54f*pow(1.f-nv,3.f));
#else
    return much*(.20f+.79f*pow(1.f-nv,2.f));
#endif
}

// One point on a lamp, facing the receiver. U runs along it and V around it. A tube
// is tried most where it is nearest, and `far2` is the squared distance to count with.
inline float3 lampPoint(CoreLamp lamp, float3 p, float u, float v, thread float &far2) {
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
    float3 axis = normalize(p-at), side = brushAxis(axis);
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
inline float3 lampGlint(CoreLamp lamp, float3 p, float3 r, float wide, thread float &gain) {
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
typedef instance_acceleration_structure CoreWorld;
typedef intersection_query<triangle_data,instancing> CoreQuery;
#else
typedef primitive_acceleration_structure CoreWorld;
typedef intersection_query<triangle_data> CoreQuery;
#endif
struct CoreMet { intersection_type type; uint geometry_id, primitive_id; float distance; float2 triangle_barycentric_coord; };

// What a ray meets first. It goes through a query: an intersector inside the loops
// below left small blocks of wrong pixels on the GPU, other ones in every run.
inline CoreMet coreMeet(ray r, CoreWorld world) {
    intersection_params how;
    how.assume_geometry_type(geometry_type::triangle);
    how.force_opacity(forced_opacity::opaque);
    CoreQuery q;
    q.reset(r,world,how);
    q.next();
#if ASHEN_COPIES
    const uint object = q.get_committed_instance_id();
#else
    const uint object = q.get_committed_geometry_id();
#endif
    return {q.get_committed_intersection_type(),object,q.get_committed_primitive_id(),
            q.get_committed_distance(),q.get_committed_triangle_barycentric_coord()};
}

struct CoreHit {
    uint3 corner;
    float3 normal, albedo;
};

inline CoreHit coreHit(const device CoreObject &o, uint triangle, float2 uv) {
    uint3 i = triangle*3u+uint3(0u,1u,2u);
    if (o.corners) i = uint3(o.corners[i.x],o.corners[i.y],o.corners[i.z]);
    float a = 1.f-uv.x-uv.y;
    return {i,normalize(coreNormal(o,i.x)*a+coreNormal(o,i.y)*uv.x+coreNormal(o,i.z)*uv.y),
            o.surface ? coreAlbedo(o,i.x)*a+coreAlbedo(o,i.y)*uv.x+coreAlbedo(o,i.z)*uv.y : o.albedo.xyz};
}

// What light keeps as it goes straight through one wall of glass. `into` is where the ray went into the solid, or -1.
inline float3 glassPast(const device CoreObject &o, CoreMet hit, float3 dir, thread float &into) {
    const float wall = coreOptics(o.albedo.w).z;
    const CoreHit s = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord);
    const float slant = dot(s.normal,dir), from = into;
    into = slant < 0.f ? hit.distance : -1.f;
    if (wall > 0.f) return glassFilter(s.albedo,.5f*wall/max(.12f,abs(slant))); // half of it at each of its two faces
    return slant < 0.f ? float3(1.f) : glassFilter(s.albedo,from < 0.f ? .006f : hit.distance-from);
}

// The share of light that gets from one point to another. Without `solid` only glass counts, for light that
// has a shadow map for all the rest.
inline float3 emitterRay(float3 origin, float3 point, CoreWorld sceneAS,
                         const device CoreObject *mesh, bool solid = true) {
    float3 delta = point-origin;
    if (dot(delta,delta) < .000004f) return float3(1.f);
    ray r;
    r.origin = origin;
    r.direction = normalize(delta);
    r.min_distance = .00035f;
    r.max_distance = length(delta)-.00035f;
    float3 visibility = float3(1.f);
    float into = -1.f;
    for (int i=0; i<6; ++i) {
        auto hit = coreMeet(r,sceneAS);
        if (hit.type == intersection_type::none) break;
        const device CoreObject &o = mesh[hit.geometry_id];
        const float bits = o.albedo.w, clear = coreOptics(bits).x;
        if (bits>=0.f) {
#if ASHEN_AMONG
            if (o.paint && o.paint->light.w > 0.f)
                visibility *= solid ? 1.f-coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,.004f*hit.distance).opacity : 1.f;
            else
#endif
#if ASHEN_GLASS
            if (clear > 0.f) visibility *= clear*glassPast(o,hit,r.direction,into);
            else
#endif
            return solid ? float3(0.f) : visibility;
            if (max(visibility.r,max(visibility.g,visibility.b)) < .001f) return float3(0.f);
        }
        r.min_distance = hit.distance+.00035f;
        if (r.min_distance>=r.max_distance) break;
    }
    return visibility;
}

// Glass is left out of the sun's shadow maps. This is what it lets through, in its own colour.
inline float3 sunThrough(float3 p, constant CoreView &view, CoreWorld sceneAS, const device CoreObject *mesh) {
#if ASHEN_GLASS
    return emitterRay(p,p+view.directionAndPower.xyz*3000.f,sceneAS,mesh,false);
#else
    return float3(1.f);
#endif
}

inline float3 emitterVisibility(float3 p, float3 n, float3 axis, float2 pixel, constant CoreView &view,
                                CoreWorld sceneAS,
                                const device CoreObject *mesh) {
    // Use a stable disk across neighbouring surfaces and a different
    // rotation for each exposure sample. Blocker distance sets penumbra.
    float3 u = brushAxis(axis), v = cross(axis,u);
    float3 origin = p+n*.00065f;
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
        result += emitterRay(origin,point,sceneAS,mesh);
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
    return light*(total/chance)*emitterRay(p+n*.00065f,target,sceneAS,mesh);
}

// The same for a ray that looks for light. `near` is where it starts to look, and `share` loses what glass on the way takes.
inline CoreMet firstHit(float3 from, float3 dir, CoreWorld sceneAS, const device CoreObject *mesh, bool glossy,
                       float near, thread float3 &share) {
    ray r;
    r.origin = from;
    r.direction = dir;
    r.min_distance = near;
    r.max_distance = 3000.f;
    auto hit = coreMeet(r,sceneAS);
#if ASHEN_AMONG || ASHEN_GLASS
    // A ray goes on through a hole in a leaf, and now and then through gauze. One that
    // gathers light from all around goes straight on through glass as well.
    float into = -1.f;
    for (int k=0; k<8 && hit.type != intersection_type::none; ++k) {
        const device CoreObject &o = mesh[hit.geometry_id];
#if ASHEN_AMONG
        if (o.paint && o.paint->light.w > 0.f) {
            float solid = coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,(glossy ? .002f : .05f)*hit.distance).opacity;
            if (solid > (o.paint->light.w > 1.5f ? studioHash(dir*611.f+from*97.f+float(k)) : .5f)) break;
        } else
#endif
        {
            const float clear = glossy ? 0.f : coreOptics(o.albedo.w).x;
            if (clear <= 0.f || studioHash(dir*611.f+from*97.f+float(k)) > clear) break;
            share *= glassPast(o,hit,dir,into);
        }
        r.min_distance = hit.distance+.00035f;
        hit = coreMeet(r,sceneAS);
    }
#endif
    return hit;
}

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
    const float t = view.zenithAndTime.w, samples = max(1.f,view.shutter.w);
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

// The sky where a ray leaves the scene.
inline float3 skyLight(float3 dir, constant CoreView &view, bool glossy) {
    float3 env = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(dir.z),.58f));
    float sun = view.lamp.w>0.f ? 0.f : pow(saturate(dot(dir,view.directionAndPower.xyz)),340.f);
    if (glossy) env = studioSky(env,dir,float2(2.f/(length(float3(view.camera[0][1],view.camera[1][1],view.camera[2][1]))*view.viewportAndFlags.y)),view,true); // a mirror shows its clouds and stars too
    return pow(max(float3(0),env),float3(2.2f)) * (glossy ? 1.f : view.sunlightAndAmbient.w)
         + (glossy ? sun * view.directionAndPower.w * view.sunlightAndAmbient.xyz : float3(0));
}

// The light of the place where a ray ends. `lamps` is what they send there.
inline float3 hitLight(CoreMet hit, CoreHit surface, float3 wp, float3 normal, float3 dir, CoreWorld sceneAS, const device CoreObject *mesh,
                       constant CoreView &view, CoreShadow shadow, bool glossy, float3 lamps, float2 sought) {
    const device CoreObject &o = mesh[hit.geometry_id];
    if (glossy && coreOptics(o.albedo.w).x > 0.f) return coreAround(dir,0.f,view); // lost among many walls of glass
    CoreEmitter source = coreEmitter(wp,view);
    float diffuse = saturate(dot(normal,source.direction));
    float3 irradiance = diffuse*source.energy;
    if (diffuse > 0.f && source.spread > 0.f) {
        irradiance *= emitterRay(wp+normal*.00065f,view.lamp.xyz,sceneAS,mesh);
    } else if (diffuse > 0.f) irradiance *= corePlainSun(wp+normal*.003f,view,shadow)*sunThrough(wp+normal*.003f,view,sceneAS,mesh);
    float3 finish = coreFinish(o,surface.corner.x);
    float metallic = finish.z < 0 ? 0.f : finish.y;
    float glow = o.turn[1].w;
    if (sought.x > 0.f && o.finish.w > 0.f) glow *= sought.y/(sought.y+sought.x*glowChance(o,surface.corner,dir,hit.distance));
    float3 shine = float3(0);
#if ASHEN_AMONG
    if (o.paint) {
        CoreLook look = coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,(glossy ? .002f : .05f)*hit.distance);
        if (glossy && o.paint->way.x > 0.f) return look.color;
        surface.albedo *= look.color;
        shine = look.glow;
        // Metal seen in metal shows the sky again.
        shine += coreMirrored(mix(float3(.04f),surface.albedo,look.metal),look.rough,saturate(-dot(normal,dir)))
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
inline float3 traceLight(float3 from, float3 dir, CoreWorld sceneAS,
                         const device CoreObject *mesh, constant CoreView &view,
                         CoreShadow shadow, bool glossy, float dice, int looks = 1, float blur = 0.f,
                         float2 sought = float2(0.f), float4 glass = float4(0.f,0.f,0.f,-1.f), float3 n = float3(0.f), thread CoreLeft *left = nullptr) {
    constexpr float eta = 1.5f;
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
        hit = firstHit(from,dir,sceneAS,mesh,glossy,turn == 0 && outside ? .0006f : .00016f,share);
        found = hit.type != intersection_type::none;
        if (inside) {
            const float path = glass.w > 0.f ? glass.w/max(.12f,abs(dot(n,dir))) : found ? hit.distance : .006f;
            share *= glassFilter(glass.xyz,found ? min(path,hit.distance) : path);
        } else if (left && !mirrors) *left = {from,dir,found ? hit.distance : 3000.f,sum,share};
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
            const float fog = exp(-view.horizonAndFog.w*hit.distance);
            sum += share*(1.f-fog)*air;
            share *= fog;
        }
        if (!glossy || turn == 5) break;
        const float3 finish = coreFinish(o,surface.corner.x), optics = coreOptics(o.albedo.w);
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
        const float3 sunny = nl > 0.f && !inside ? source.energy*(source.spread > 0.f ? 1.f : corePlainSun(wp+normal*.003f,view,shadow)) : float3(0.f);
        const float3 plain = surface.albedo*(nl*sunny+view.sunlightAndAmbient.w*(.21f+.22f*normal.z));
        n = normal;
#if ASHEN_COAT
        if (coated) {
            const bool pool = view.viewportAndFlags.w > 0.f && normal.z > .9f && abs(wp.z-view.eyeAndPlane.w) < .06f;
            const float rough = coreWater(finish.x) ? 0.f : finish.x, sharp = (1.f-smoothstep(.2f,.45f,rough))*(ASHEN_TRACE ? keen : 1.f);
            const float3 around = coreAround(reflect(dir,normal),rough,view);
            const float3 under = plain*(1.f-.82f*finish.y)+surface.albedo*o.turn[1].w;
            const float3 metal = finish.y*coreMirrored(mix(float3(.04f),surface.albedo,finish.y),finish.x,nv);
#if ASHEN_TRACE
            const float over = coreCoat(max(o.turn[0].w,finish.y*(.18f+.78f*(1.f-finish.x)*(1.f-finish.x))),nv);
            const float3 gain = over*mix(float3(1.f),surface.albedo,finish.y)+(1.f-over)*metal;
            constexpr bool first = false;
#else
            const float over = coreCoat(o.turn[0].w,nv)*keen; // rough metal keeps to the plain colour
            float3 gain = over+(1.f-over)*metal;
            const bool first = pool && laid <= 0.f;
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
                // A raster picture lays the mirrored view over water as display colours, so the two wait for each other.
                laid = over; held = sum; much = share; below = under;
                sum = float3(0.f); share = gain = float3(1.f);
            } else
#endif
                sum += share*(1.f-over)*under;
            sum += share*gain*(1.f-sharp)*around;
            share *= gain*sharp;
            if (pool && rough == 0.f) dir = waterWay(wp,dir,normal,view);
            else {
                const float u = .96f*dice, high = sqrt((1.f-u)/(1.f+(rough*rough*rough*rough-1.f)*u)), low = sqrt(max(0.f,1.f-high*high)), a = 6.2831853f*fract(dice*37.f);
                const float3 side = brushAxis(normal);
                dir = reflect(dir,rough > 0.f ? normal*high+low*(cos(a)*side+sin(a)*cross(normal,side)) : normal);
            }
            if (dot(dir,normal) < .002f) dir = normalize(dir+normal*(.002f-dot(dir,normal)));
            from = wp+normal*max(.0009f,length(wp)*.00001f);
            keen *= 1.f-smoothstep(.05f,.10f,rough);
            ++mirrors;
        } else
#endif
        if (clear) {
            const float rim = .04f+.96f*pow(1.f-nv,5.f);
            const bool first = outside && !turn;
            if (!inside) { sum += share*(1.f-optics.x)*plain; share *= optics.x; }
            if (first) sum += share*keen*sunny*coreGloss(n,-dir,source.direction,wide,float3(.04f));
            const float3 bent = refract(dir,n,inside ? eta : 1.f/eta);
            if (dot(bent,bent) < .1f) dir = reflect(dir,n);
            else if (first && rim > .5f) { dir = reflect(dir,n); share *= rim; } // glass seen in a mirror has a bright rim too
            else {
                share *= .96f*(1.f-pow(1.f-saturate(abs(dot(bent,n))),5.f));
                dir = bent;
                inside = !inside;
                if (inside) glass = float4(surface.albedo,optics.z);
            }
            from = wp;
        } else {
            // Metal has no colour of its own but what it mirrors, in a mirror as well.
            const float metal = finish.y, sharp = mirrors < 2 ? (1.f-smoothstep(.2f,.45f,finish.x))*keen : 0.f;
            const float3 face = mix(float3(.04f),surface.albedo,metal), mirrored = metal*coreMirrored(face,finish.x,nv);
            // One ray, sent somewhere within the blur of the metal. The samples of the exposure add up to the rest.
            const float u = .96f*dice, high = sqrt((1.f-u)/(1.f+(pow(finish.x,4.f)-1.f)*u)), low = sqrt(max(0.f,1.f-high*high)), a = 6.2831853f*fract(dice*37.f+.618f*float(mirrors));
            const float3 side = brushAxis(n), tilted = n*high+low*(cos(a)*side+sin(a)*cross(n,side)), sent = reflect(dir,tilted);
            const float3 away = dot(sent,n) > 0.f ? sent : reflect(dir,n);
            sum += share*((1.f-metal)*plain+surface.albedo*o.turn[1].w+metal*keen*sunny*coreGloss(n,-dir,source.direction,wide,face)
                          +mirrored*(1.f-sharp)*coreAround(reflect(dir,n),finish.x,view));
            share *= mirrored*sharp;
            from = wp+n*max(.0009f,length(wp)*.00001f);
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
    if (!ends) sum += share*(found ? hitLight(hit,surface,wp,normal,dir,sceneAS,mesh,view,shadow,glossy,lamps,sought) : skyLight(dir,view,glossy));
#if ASHEN_COAT
    if (laid > 0.f) sum = held+much*coreLaid(below,sum,laid);
#endif
    return sum;
}

#if ASHEN_BEYOND
// Things that rays pass by, such as smoke and the bulbs of lamps, are drawn once more on their own when there
// is glass to see them through. This walks along a ray that left the glass and looks whether it meets one.
inline bool passedBy(CoreLeft left, constant CoreView &view, texture2d<float,access::read> image,
                     depth2d<float,access::read> depth, thread float3 &color) {
    const float2 size = view.viewportAndFlags.xy;
    float near = 0.f;
    for (float to=.03f; near<left.far && to<1000.f; near=to, to*=1.4f) {
        const float4 clip = view.camera*float4(left.from+left.dir*min(.5f*(near+to),left.far),1.f);
        const float2 at = floor((clip.xy/clip.w*float2(.5f,-.5f)+.5f)*size);
        if (clip.w <= 0.f || any(at < 0.f) || any(at >= size)) continue;
        const float z = depth.read(uint2(at));
        if (z >= 1.f) continue;
        const float4 there = view.inverseCamera*float4((at+.5f)/size*float2(2.f,-2.f)+float2(-1.f,1.f),z*2.f-1.f,1.f);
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

#if ASHEN_GI
struct CoreSurfaceResult {
    float4 direct [[color(0)]];
    float4 bounce [[color(1)]];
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
#else
typedef float4 CoreSurfaceResult;
#endif

// Generated characters store local millimetres or iris coordinates in finish.xy.
// The coordinates move with the surface, even during a blink or a head turn. `base` becomes the colour here.
inline float3 figureSurface(thread float3 &base, float3 finish, float3 n, float3 v, float3 light,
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
    if (part==1 || part==2) {
        // Wavelength-dependent wrap and a broader secondary specular lobe.
        float3 wrap = float3(.38f,.22f,.16f);
        diffuse = saturate((nl+wrap)/(1.f+wrap));
        float grain = coreGrain(float3(uv*3.8f,5.f))-.5f;
        float pore = grain*(1.f-smoothstep(.12f,.6f,footprint));
        float mottling = (coreGrain(float3(uv*.34f,11.f))-.5f)*(1.f-smoothstep(1.f,4.f,footprint));
        float freckles = smoothstep(.82f,.94f,coreGrain(float3(uv*.49f,87.f)))*
                         (1.f-smoothstep(.4f,1.2f,footprint));
        base *= 1.f-freckles*float3(.11f,.18f,.2f);
        base *= 1.f+pore*.115f+mottling*float3(.055f,.096f,.1f);
        float oil = coreGrain(float3(uv*.074f,21.f));
        float sheen = 1.f/(1.f+9.f*spread*spread);
        spec = float3(.026f*pow(nh,28.f)+(part==2?.094f:.048f)*sheen*pow(nh,145.f*sheen))*
               (1.f+pore)*(.68f+.64f*oil);
        extra = base*(.14f*rim+float3(.18f,.043f,.02f)*pow(saturate(-nl),3.f)*rim)*sun;
    } else if (part==3) {
        float strand = .5f+.5f*sin(uv.x*5.f+4.f*coreGrain(float3(uv*.5f,1)))*
                       (1.f-smoothstep(.32f,1.4f,footprint));
        base *= .75f+.5f*strand;
        spec = (.01f+.06f*strand)*float3(pow(nh,38.f));
        extra = (.024f+base*.31f)*rim*(.3f+.7f*strand);
    } else if (part==4) {
        float r=length(uv), angle=atan2(uv.y,uv.x);
        float w=clamp(footprint,.012f,.28f);
        float fibre = coreGrain(float3(uv/max(.04f,r)*46.f,r*3.f));
        float resolved = 1.f-smoothstep(.035f,.18f,w);
        float3 iris = base*(.92f+resolved*(.82f*(fibre-.5f)+.16f*sin(61.f*angle+5.f*r)));
        iris = mix(iris,iris*float3(1.22f,.88f,.52f),1.f-smoothstep(.36f,.74f,r));
        iris *= 1.f-.68f*smoothstep(.74f,.98f,r);
        iris = mix(float3(.003f,.002f,.005f),iris,smoothstep(.38f-w,.38f+w,r));
        float occlusion = saturate(1.f+(finish.z+4.f)/.45f);
        float3 sclera = mix(float3(.54f,.50f,.47f),float3(.39f,.21f,.17f),smoothstep(1.23f,2.4f,r));
        base = mix(iris,sclera,smoothstep(.93f-w,1.f+w,r));
        base *= occlusion*(1.f-.33f*smoothstep(.06f,.86f,uv.y));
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
    return base*fill + lit*sun*(base*diffuse+spec*saturate(3.f*nl)) + extra;
}

#if ASHEN_LIFE
// ---- living things: 1 flesh, 2 an eye, 3 a strand of hair, 4 cloth ------------------------
struct Arrival { float3 direction, light, target; };                     // where light comes from, how much gets here and the place on the lamp

// Light on its way to a point. One lamp is drawn in proportion to what each would give.
inline Arrival coming(float3 p, float3 n, float wrap, float4 dice, constant CoreView &view) {
    CoreEmitter e = coreEmitter(p,view);
    float3 way = e.direction, target = p+way*20000.f, axis = way;
    if (view.lamp.w > 0.f) {
        float3 u = brushAxis(axis), v = cross(axis,u); float a = 6.2831853f*dice.x;
        target = view.lamp.xyz+view.lamp.w*sqrt(dice.y)*(cos(a)*u+sin(a)*v); way = normalize(target-p);
    }
    float3 light = e.energy;
    float total = dot(light,float3(.3f,.5f,.2f))*saturate(dot(n,way)+wrap), kept = total, d = dice.z;
    for (int i=0; i<int(view.room.x); ++i) {
        float far2; float3 q = lampPoint(view.lamps[i],p,dice.x,dice.y,far2), l = q-p; float d2 = dot(l,l);
        float3 to = l*rsqrt(d2), w = lampLight(view.lamps[i],to,far2);
        float share = dot(w,float3(.3f,.5f,.2f))*saturate(dot(n,to)+wrap); total += share;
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

// Skin. Light enters at one place and leaves at another, red the furthest.
inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    // What this place is like, and the whole numbers that hold for the whole body. told() in clay.py packs them.
    const uint2 whole = uint2(max(in.finish.xy,0.f)*.25f); const float2 place = in.finish.xy-4.f*float2(whole);
    const float open = place.x, lined = place.y, oily = float(whole.x&15u)*(2.f/15.f), size = float(whole.x>>4u&15u)*(2.f/15.f), freckled = float(whole.x>>8u&15u)/15.f, old = float(whole.y&15u)/15.f;
    const float wet = smoothstep(.22f,.62f,(-in.finish.z-9.f)*2.5f), sun = saturate((in.finish.z+9.f)*2.4f);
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
            height -= fine*dry*(.017f*(1.f+.9f*old)*furrow+.095f*min(open*size,1.6f)*(.4f+.6f*hole.dice)*pit); height += fine*dry*.007f*(coreGrain(home*7.f)-.5f);
        }
        float3 way = home*float3(.13f,.13f,1.05f)+bend*float3(.7f,.7f,1.5f); float a = 1.f-abs(2.f*coreGrain(way)-1.f), b = 1.f-abs(2.f*coreGrain(way*2.3f+19.f)-1.f); a *= a; a *= a; b *= b; b *= b;
        crease = dry*lined*(a*a*(.35f+1.1f*old)+.45f*b*b*(.5f+old)); height -= mid*.060f*crease;
        if (lined > .8f) { float d = 1.f-abs(2.f*coreGrain(way*.42f+43.f)-1.f); d *= d; d *= d*d; d *= dry*smoothstep(.8f,1.25f,lined); crease = max(crease,d); height -= .16f*d*(1.f+old); }          // folds over a joint
        if (wet > 0.f) {                                                 // lips crease from the mouth outward
            float3 up = home*float3(1.15f,.25f,.16f)+bend*.55f; float c = 1.f-abs(2.f*coreGrain(up)-1.f), d = 1.f-abs(2.f*coreGrain(up*float3(2.4f,2.f,2.2f)+7.f)-1.f); c *= c*c; d *= d*d;
            crease = max(crease,wet*lined*c); height -= wet*lined*(mid*.085f*c*(1.f+.5f*old)+fine*.030f*d);
        }
    }
    if (broad > 0.f) height += broad*dry*(.055f+.05f*old)*(coreGrain(home*.42f)-.5f);
    height *= .001f;
    const float hue = max(base.r,1e-3f), pale = smoothstep(.06f,.45f,hue), show = 1.f+.5f*pale;   // light that wanders under pale skin softens its relief
    float3 nd = bumped(n,p,height*.8f*show), ns = bumped(n,p,height*1.35f*show);
    // Colour comes from blood below and from melanin above it, each in its own patches.
    float slow = coreGrain(own*.13f)-.5f, blotch = coreGrain(own*.42f+11.f)-.5f, dust = coreGrain(own*1.25f+23.f)-.5f;
    float blood = (.16f*slow+.22f*blotch*(1.f-smoothstep(1.f,4.f,foot))+.16f*dust*mid)*(.35f+.65f*pale)*(1.f+.2f*old), ink = .10f*(coreGrain(own*.21f+41.f)-.5f)*(1.f+.4f*old)+.07f*dust*mid;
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
    const int looks = view.shutter.w > 8.f ? 2 : view.shutter.w > 2.f ? 5 : 12; const float at = view.shutter.z*float(looks);
    const float3 deep = float3(.0017f,.00080f,.00046f);
    const float far = 1.f-fine;                                          // pores too small to see still spread the shine
    float3 scattered = float3(0), shine = float3(0); const float nv = max(dot(n,v),.02f);
    // Oil gathers where pores are open and lies in patches. The down of a face catches light that grazes it.
    const float film = saturate((.10f+.55f*saturate(open*1.1f)+.16f*coreGrain(own*.06f+61.f))*oily*(.35f+1.15f*coreGrain(own*.8f+71.f))*(1.f-.7f*pit*fine)), gloss = .145f+.09f*far+.06f*coreGrain(own*.3f+83.f);
    const float hairs = coreGrain(home*float3(6.5f,6.5f,.45f)), down = .075f*dry*pow(1.f-nv,2.8f)*mix(.7f,.35f+.8f*smoothstep(.35f,.85f,hairs),fine);
    for (int k=0; k<looks; ++k) {
        float4 dice = lifeDice(in.position.xy,at+float(k)), other = fract(lifeDice(in.position.yx+97.f,0.f)+(at+float(k))*float4(.6649f,.6127f,.5647f,.5204f));
#if ASHEN_RT
        int c = min(2,int(other.x*3.f)); float d = deep[c]*(other.y < .25f ? 1.f : 3.f), r = min(-d*log(max(1e-4f,1.f-other.z)),.022f), turn = 6.2831853f*other.w;
        float3 t = brushAxis(n), b = cross(n,t), q = p, m = nd; float up = max(r,.0015f);
        float3 share = .25f*exp(-r/deep)/deep+.75f*exp(-r/(3.f*deep))/(3.f*deep); share /= max(dot(share,float3(1.f/3.f)),1e-9f);
        ray probe; probe.origin = p+(cos(turn)*t+sin(turn)*b)*r+n*up; probe.direction = -n; probe.min_distance = 0.f; probe.max_distance = 2.5f*up;
        auto hit = coreMeet(probe,sceneAS);
        if (r > .0004f && hit.type != intersection_type::none) {
            const device CoreObject &o = mesh[hit.geometry_id];
            if (o.surface && !o.smoke) { CoreHit s = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord); float kind = coreFinish(o,s.corner.x).z; if (kind < -8.5f && kind > -9.5f) { q = probe.origin-n*hit.distance; m = s.normal; if (dot(m,n) < 0.f) m = -m; } }
        }
        Arrival a = arriving(q,m,.0f,dice,view,sceneAS,mesh); scattered += share*a.light*saturate(dot(m,a.direction));
        // Thin places glow when the light stands behind them.
        Arrival l = coming(p,-n,.3f,dice,view); float behind = -dot(n,l.direction);
        if (behind > 0.f) {
            ray in_; in_.origin = p-n*.0003f; in_.direction = l.direction; in_.min_distance = 0.f; in_.max_distance = .02f; auto out = coreMeet(in_,sceneAS);
            if (out.type != intersection_type::none) {
                float dd = -out.distance*out.distance*1e6f; float3 through = float3(.233f,.455f,.649f)*exp(dd/.0064f)+float3(.1f,.336f,.344f)*exp(dd/.0484f)+float3(.118f,.198f,0)*exp(dd/.187f)+float3(.113f,.007f,.007f)*exp(dd/.567f)+float3(.358f,.004f,0)*exp(dd/1.99f)+float3(.078f,0,0)*exp(dd/7.41f);
                scattered += through*l.light*saturate(.3f+behind)*emitterRay(in_.origin+l.direction*(out.distance+.0006f),l.target,sceneAS,mesh);
            }
        }
        Arrival s = arriving(p,ns,.0f,dice.yxzw,view,sceneAS,mesh);
#else
        Arrival s = arriving(p,ns,.4f,dice,view); float3 soft = float3(.36f,.20f,.14f); scattered += s.light*saturate((dot(nd,s.direction)+soft)/(1.f+soft))/(1.f+soft)*emitter;
        s.light *= emitter;
#endif
        float nl = saturate(dot(ns,s.direction)); if (nl <= 0.f) continue;
        float3 h = normalize(v+s.direction); float nh = saturate(dot(ns,h)), f = .028f+.972f*pow(1.f-saturate(dot(v,h)),5.f);
        shine += s.light*nl*f*mix(.72f*lobe(nh,nv,nl,.33f+.08f*far)+film*lobe(nh,nv,nl,gloss),lobe(nh,nv,nl,.10f+.08f*far)*.34f+.5f*lobe(nh,nv,nl,.26f),wet);
        shine += s.light*nl*down*(.4f+.6f*pow(saturate(1.f-dot(v,-s.direction)*-.5f-.5f),2.f));
    }
    float3 all = base*(fill+scattered/float(looks))+shine/float(looks);
#if ASHEN_RT
    float4 dice = lifeDice(in.position.xy+7.f,view.shutter.z); float a = 6.2831853f*dice.x, r = (mix(.36f,.15f,wet)+.10f*far)*sqrt(dice.y);
    float3 t = brushAxis(ns), b = cross(ns,t), m = normalize(ns+r*(cos(a)*t+sin(a)*b)), dir = reflect(-v,m);
#if ASHEN_TRACE
    if (dot(dir,n) > 0.f) all += (.028f+.60f*pow(1.f-saturate(dot(m,v)),5.f))*traceLight(p+n*.0008f,dir,sceneAS,mesh,view,shadow,false,dice.z);
#endif
#endif
    return all;
}
#endif

#if ASHEN_LIFE == 2
// An eye. finish.xy is across and up from its middle, in widths of the iris.
inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    float2 uv = in.finish.xy, ux = dfdx(uv), uy = dfdy(uv); float foot = max(length(ux),length(uy))/sqrt(max(1.f,view.shutter.w)), out = length(uv);
    // The eye's own axes, read back from how its coordinates run over the surface.
    float3 px = dfdx(p), py = dfdy(p), r1 = cross(py,n), r2 = cross(n,px); float det = dot(px,r1); det = abs(det) < 1e-18f ? 1e-18f : det;
    float3 gx = (r1*ux.x+r2*uy.x)/det, gz = (r1*ux.y+r2*uy.y)/det; float P = dot(gx,gz), D = dot(gz,gz)-dot(gx,gx), a2 = .5f*(D+sqrt(D*D+4.f*P*P));
    float a = sqrt(max(a2,0.f))*(uv.x < 0.f ? -1.f : 1.f), b = sqrt(max(a2-D,0.f))*(uv.y < 0.f ? -1.f : 1.f), k = max(sqrt(dot(gx,gx)+a2),1e-6f);
    float3 X = normalize(gx+n*a), Z = normalize(gz+n*b-X*dot(gz+n*b,X)), F = cross(X,Z);
    // Look through the clear front at the iris lying behind it.
    float2 at = uv; float3 down = refract(-v,n,1.f/1.336f);
    if (out < 1.02f && foot < .25f) { float t = .46f*max(0.f,1.f-out*out)/max(.25f,-dot(down,F)); at = uv+t*float2(dot(down,X),dot(down,Z)); }
    float r = length(at), w = clamp(foot,.012f,.3f), sharp = 1.f-smoothstep(.03f,.2f,foot); float2 dir = at/max(r,1e-4f);
    float pupil = .34f, ring = .50f+.05f*(coreGrain(float3(dir*3.f,2.f))-.5f);
    float strands = .5f*coreGrain(float3(dir*13.f,r*1.7f))+.3f*coreGrain(float3(dir*29.f,r*2.3f+5.f))+.2f*coreGrain(float3(dir*61.f,r*3.1f+9.f));
    float3 iris = base*(1.f+sharp*1.45f*(strands-.5f)); iris *= mix(1.18f,.92f,smoothstep(ring-.05f,ring+.06f,r));
    iris = mix(iris,iris*float3(1.4f,.95f,.55f)+float3(.006f,.0025f,0),.5f*(1.f-smoothstep(ring-.10f,ring+.10f,r)));
    iris *= 1.f+sharp*.35f*smoothstep(.62f,.8f,coreGrain(float3(at*7.f,19.f)))*(1.f-smoothstep(.75f,.9f,r)); iris *= 1.f-.86f*smoothstep(.76f,1.0f,r);
    iris = mix(float3(.0015f),iris,smoothstep(pupil-.5f*w-.015f,pupil+.5f*w+.02f,r));
    float veins = smoothstep(.80f,1.f,1.f-abs(coreGrain(float3(uv*float2(1.1f,3.2f)+2.f*coreGrain(float3(uv*1.3f,3.f)),7.f))-.5f)*5.f)*smoothstep(1.25f,2.f,out)*sharp;
    float3 white = mix(float3(.59f,.54f,.50f),float3(.60f,.37f,.31f),smoothstep(1.45f,2.15f,abs(uv.x))*.75f); white = mix(white,float3(.60f,.24f,.20f),.33f*veins); white *= mix(float3(.80f,.86f,.95f),float3(1),smoothstep(.98f,1.25f,out));
    float edge = smoothstep(.93f-w*.5f,1.05f+w*.5f,out); base = mix(iris,white,edge);
    // The lids and lashes keep most of the light off the top of an eye and out of its corners.
    float lidded = 1.f-.70f*smoothstep(-.25f,.70f,uv.y), corner = 1.f-.5f*smoothstep(1.05f,2.2f,abs(uv.x)); base *= mix(mix(1.f,lidded,.6f),.80f*lidded*corner,edge);
    const int looks = view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 4 : 12; const float at_ = view.shutter.z*float(looks);
    float3 all = base*fill*mix(.85f,1.f,edge); float3 bowl = normalize(F-.42f*(X*at.x+Z*at.y));
    for (int j=0; j<looks; ++j) {
        float4 dice = lifeDice(in.position.xy,at_+float(j));
#if ASHEN_RT
        Arrival s = arriving(p,n,.3f,dice,view,sceneAS,mesh);
#else
        Arrival s = arriving(p,n,.3f,dice,view); s.light *= emitter;
#endif
        float3 soft = float3(.30f,.20f,.15f); float3 onWhite = saturate((dot(n,s.direction)+soft)/(1.f+soft))/(1.f+soft); float onIris = saturate(dot(bowl,s.direction))*1.15f;
        all += base*s.light*mix(float3(onIris),onWhite,edge)/float(looks);
    }
#if ASHEN_RT
    // A wet mirror: it shows the lights and the room.
    float3 m = edge > .5f ? bumped(n,p,.00005f*coreGrain(float3(uv*3.f,71.f))) : n, back = reflect(-v,m); float f = .026f+.974f*pow(1.f-saturate(dot(m,v)),5.f);
#if ASHEN_TRACE
    if (dot(back,n) > 0.f) all += f*traceLight(p+n*.0002f,back,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,view.shutter.z),4);
#endif
    for (int i=0; i<int(view.room.x); ++i) {
        CoreLamp lamp = view.lamps[i]; float far2; float3 q = lampPoint(lamp,p,.5f,.5f,far2)-p; float d2 = dot(q,q), along = dot(q,back), off = length(q-back*along);
        if (along > 0.f && off < lamp.from.w) all += f*lamp.energy.rgb/max(1e-4f,lamp.from.w*lamp.from.w)*(1.f-smoothstep(.8f,1.f,off/lamp.from.w))*emitterRay(p+n*.0002f,p+q,sceneAS,mesh);
    }
#else
    { CoreEmitter e = coreEmitter(p,view); all += emitter*e.energy*.03f*lobe(saturate(dot(n,normalize(v+e.direction))),max(dot(n,v),.02f),max(dot(n,e.direction),.02f),.05f)*saturate(dot(n,e.direction)); }
#endif
    return all;
}
#endif

#if ASHEN_LIFE == 3
// Hair: a bright glint off the strand, light through it and a coloured second glint from inside.
inline float bellCurve(float b, float x) { return exp(-.5f*x*x/(b*b))/(2.5066f*b); }
inline float glance(float c) { return .0465f+.9535f*pow(1.f-c,5.f); }
inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    float3 T = normalize(in.normal); const float rough = .34f, shift = .045f; const float3 B = float3(rough*rough,rough*rough*.5f,rough*rough*2.f)+.02f;
    float3 c = clamp(base,float3(.002f),float3(.96f)), all = c*fill*.55f; float sv = dot(T,v); float3 facing = normalize(v-T*sv);
    const int looks = view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 3 : 8; const float at = view.shutter.z*float(looks);
    for (int k=0; k<looks; ++k) {
        float4 dice = lifeDice(in.position.xy,at+float(k));
#if ASHEN_RT
        Arrival a = arriving(p,facing,2.f,dice,view,sceneAS,mesh);
#else
        Arrival a = arriving(p,facing,2.f,dice,view); a.light *= mix(.25f*smoothstep(-.5f,0.f,dot(v,a.direction)),1.f,emitter); // little of what a lock lets through goes straight on
#endif
        float3 l = a.direction; float sl = dot(T,l), vl = dot(v,l), cd = cos(.5f*abs(asin(clamp(sv,-1.f,1.f))-asin(clamp(sl,-1.f,1.f))));
        float3 lp = l-sl*T, vp = v-sv*T; float cp = dot(lp,vp)*rsqrt(dot(lp,lp)*dot(vp,vp)+1e-4f), ch = sqrt(saturate(.5f+.5f*cp)), m = sl+sv;
        float3 s = float3(bellCurve(B.x*1.414f*ch+.01f,m+2.f*shift)*.25f*ch*glance(sqrt(saturate(.5f+.5f*vl)))*(in.finish.z < -11.2f ? .25f : .80f))*mix(float3(1.f),sqrt(c)/max(.05f,max(sqrt(c.r),max(sqrt(c.g),sqrt(c.b)))),.65f);
        float n1 = 1.19f/cd+.36f*cd, ia = 1.f/n1, h = ch*(1.f+ia*(.6f-.8f*cp)), f = glance(cd*sqrt(saturate(1.f-h*h)));
        s += bellCurve(B.y,m-shift)*exp(-3.65f*cp-3.98f)*(1.f-f)*(1.f-f)*pow(c,float3(.5f*sqrt(saturate(1.f-h*h*ia*ia))/cd));
        f = glance(cd*.5f); s += bellCurve(B.z,m-4.f*shift)*exp(17.f*cp-16.78f)*(1.f-f)*(1.f-f)*f*pow(c,float3(.8f/cd));
        s += .32f*sqrt(c)*c/max(.05f,sqrt(dot(c,float3(.3f,.59f,.11f))))*saturate((dot(facing,l)+1.f)*.25f);   // what bounces on between strands
        all += s*a.light*3.1416f/float(looks);
    }
    return all;
}
#endif

#if ASHEN_LIFE == 4
// Cloth: threads that cross, and a fuzz that catches light at the edge. finish.xy is millimetres.
inline float3 living(CoreVaryings in, float3 n, float3 v, float3 p, thread float3 &base, float3 fill, float emitter, constant CoreView &view
#if ASHEN_RT
                     , CoreWorld sceneAS, const device CoreObject *mesh, CoreShadow shadow
#endif
                     ) {
    float2 uv = in.finish.xy*4.2f; float foot = max(length(dfdx(uv)),length(dfdy(uv))), near = 1.f-smoothstep(.4f,1.1f,foot);
    float2 wave = float2(sin(uv.x),sin(uv.y)); float over = sin(uv.x*.5f)*sin(uv.y*.5f) > 0.f ? abs(wave.x) : abs(wave.y), slub = (coreGrain(float3(uv*float2(.08f,.9f),3.f))-.5f)*(1.f-smoothstep(.4f,1.3f,foot));
    float3 m = bumped(n,p,near*.00006f*over+.00004f*slub); base *= 1.f-near*.24f*(1.f-over)+.10f*slub;
    const int looks = view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 3 : 8; const float at = view.shutter.z*float(looks); float3 all = base*fill; float edge = pow(1.f-saturate(dot(n,v)),3.f);
    for (int k=0; k<looks; ++k) {
        float4 dice = lifeDice(in.position.xy,at+float(k));
#if ASHEN_RT
        Arrival a = arriving(p,m,.0f,dice,view,sceneAS,mesh);
#else
        Arrival a = arriving(p,m,.0f,dice,view); a.light *= emitter;
#endif
        float nl = saturate(dot(m,a.direction)), nh = saturate(dot(m,normalize(v+a.direction)));
        all += a.light*nl*(base*(1.f+.9f*edge)+.03f*lobe(nh,max(dot(n,v),.02f),nl,.55f)+.05f*edge*sqrt(max(base,0.f)))/float(looks);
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
    else lit *= dot(sunThrough(p+n*.003f,view,sceneAS,mesh),tone);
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

#if ASHEN_PAINT && ASHEN_VEIL
#define ASHEN_PARTLY 1
// Which of the samples of a pixel a see-through surface covers.
struct CoreVeilResult {
    float4 direct [[color(0)]];
#if ASHEN_GI
    float4 bounce [[color(1)]];
#endif
    uint covered [[sample_mask]];
};
#define CoreSurfaceResult CoreVeilResult
#endif
#if ASHEN_HIDDEN
#define CoreSurfaceResult void // only which pixels a see-through surface drops
#endif
fragment CoreSurfaceResult coreSurface(CoreVaryings in [[stage_in]],
                            constant CoreView &view [[buffer(1)]],
                            CoreShadow shadow [[texture(0)]],
                            CoreSlopes slopes [[texture(1)]],
                            texture2d<float> mirror [[texture(2)]]
#if ASHEN_RT
                            , CoreWorld sceneAS [[buffer(2)]]
                            , const device CoreObject *mesh [[buffer(3)]]
#endif
#if ASHEN_BEYOND
                            , texture2d<float,access::read> beyond [[texture(3)]]
                            , depth2d<float,access::read> beyondDepth [[texture(4)]]
#endif
#if ASHEN_PAINT || ASHEN_WORN
                            , const device CoreObject *painted [[buffer(4)]]
#if ASHEN_VEIL || ASHEN_WORN
                            , uint facet [[primitive_id]]
#endif
#if ASHEN_WORN
                            , float3 where [[barycentric_coord]]
#endif
#endif
                            ) {
    float4 lightClip = in.lightClip;
    const float side = float(shadow.get_width()), whole = 2.f/length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x));
    const float deep = 2.f/length(float3(view.sunMatrix[0].z,view.sunMatrix[1].z,view.sunMatrix[2].z)); // metres from front to back
    if (in.finish.z < 0.f && !ASHEN_PLACE) {
        // An offset along the sculpted normal reduces self-shadow speckle on
        // features whose thickness is close to a single shadow-map texel.
        lightClip += view.sunMatrix * float4(normalize(in.normal)*.0013f,0);
        lightClip.z -= .0014f*2.f/deep;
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
    float lit = coreVisibility(lightClip, coreShuffle(in.position.yx+5.f,view.shutter.z), view, shadow, slopes);
    if (in.finish.z < 0.f && !ASHEN_PLACE && view.viewportAndFlags.z > 0.f) {
        // Smooth the contact transition over the cheek and under the eyebrows.
        const uint level = coreLevel(lightClip.xy,view,side,8.f/side,.002f);
        const float2 at = (lightClip.xy*view.level[level].xy+view.level[level].zw)*.5f+.5f;
        const float reach = clamp(.0035f*side*view.level[level].x/whole,.85f,1.8f), z = lightClip.z*.5f+.5f;
        float cover = 0.f;
        for (int i=0; i<24; i++) {
            float a = float(i)*2.399963f;
            float2 d = reach*sqrt(float(i))*float2(cos(a),sin(a));
            int2 sampleXY = int2(at*side+d);
            float depth = shadow.read(uint2(clamp(sampleXY,int2(0),int2(int(side)-1))),level);
            cover += smoothstep(.0009f,.017f,(z-depth)*deep);
        }
        lit = 1.f-cover*(1.f/24.f);
    }
    float mirrorMode = view.viewportAndFlags.w;
    const bool pool = mirrorMode > 0.f && in.reflection > 0.f && in.lies > .5f; // it shows the mirrored view, and has ripples
    float3 p = in.worldPoint;
#if ASHEN_RT
    const float3 ground = in.still; // where its rays start
#else
    const float3 ground = p;
#endif
    float3 px = dfdx(p), py = dfdy(p);
    float coverage = max(1.f,view.shutter.w);
    float footprint = sqrt(max(dot(px,px),dot(py,py))/coverage);
#if !ASHEN_SOLID
    if (mirrorMode < 0.f && (p.z < view.eyeAndPlane.w + .002f || (in.reflection > 0.f && in.lies > .5f)))
        discard_fragment();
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
    bool smoke = in.finish.z > 1.5f;
#endif
    if (smoke) {
        // Resolve overlapping puffs by stochastic coverage. Stable screen
        // noise avoids reseeding between frames. Film integrates the layers.
        float phase = fract(52.982f*fract(dot(floor(in.position.xy),float2(.06711056f,.00583715f)))
                            + in.finish.z + view.shutter.z*.381966f);
        float profile = saturate(dot(n,v));
        if (phase > .065f*profile*profile) discard_fragment();
    }
    bool figure = in.finish.z < 0.f;
    float3 optics = figure ? float3(0) : coreOptics(in.optics);
    float transmission = optics.x, brush = optics.y;
    float roughness = figure ? .57f : in.finish.x;
    float metalness = figure ? 0.f : in.finish.y;
    float emission = in.emission;
    float variation = (smoke ? 0.f : max(0.f,in.finish.z)) * (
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
    {
        const device CoreObject &who = painted[in.wornBy];
        const float3 along = dfdx(p), down = dfdy(p);
        const float step = .8f*sqrt(length(who.turn[0].xyz*along.x+who.turn[1].xyz*along.y+who.turn[2].xyz*along.z)*length(who.turn[0].xyz*down.x+who.turn[1].xyz*down.y+who.turn[2].xyz*down.z));
        float3 on = max(where,0.f); on /= on.x+on.y+on.z; // a facet smaller than a dot of the screen is asked about places beside it
        const uint a = who.corners[3*facet], b = who.corners[3*facet+1], c = who.corners[3*facet+2];
        base = coreWorn(coreWornAt(who,facet,on),*who.wear,coreAlbedo(who,a)*on.x+coreAlbedo(who,b)*on.y+coreAlbedo(who,c)*on.z,1.f-abs(dot(n,v)),step);
        if (who.wear->tone) {
            const device float4 *tone = who.wear->tone; const float4 cloth = on.x*tone[a]+on.y*tone[b]+on.z*tone[c];
            base = base*(1.f-saturate(cloth.w))+cloth.xyz;
        }
        unlit = true; base = onScreen(base,view);
    }
#else
    if (in.finish.z < -7.5f && in.finish.z > -8.5f && in.finish.x < .5f) { unlit = true; base = onScreen(base,view); }
#endif
#if ASHEN_PLACE
    // Light that runs along a streak is its own, and so is a layer that glows.
    if (in.finish.x < .2f) {
        const float own = paint.flow.x > 0.f ? saturate(1.6f*paint.flow.x*paint.finish.sample(coreWrap,in.wrap,bias(finer)).x) : 0.f;
        base = mix(placeLight(base,in.finish.x*(.5f/.19f)/view.weather.w,ground,level_,lit,in.lightClip.xyz,in.position.xy,view
#if ASHEN_RT
                              ,sceneAS,mesh
#endif
                              ),base,own);
    }
#endif
    // ASHEN_MATERIAL
    if (clear > 0.f && coreShuffle(in.position.xy,view.shutter.z) < clear) { discard_fragment(); unlit = true; }
    CoreEmitter emitter = coreEmitter(p,view);
    float3 light = emitter.direction;
    float nl = max(dot(n,light), 0.f);
    float spread = emitter.spread;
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
            const float3 seen = emitterVisibility(ground,n,light,in.position.xy,view,sceneAS,mesh);
            lit = max(seen.r,max(seen.g,seen.b));
            emitter.energy *= seen/max(lit,1e-6f);
        } else
            lit = 1.f;
#endif
    }
#if ASHEN_RT
    else if (!unlit && !ASHEN_LIFE && lit > 0.f) emitter.energy *= sunThrough(ground+n*.003f,view,sceneAS,mesh);
#endif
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
    float3 spec = mix(float3(.055), base, metalness) * (1.f-.72f*roughness) * shine;
    float rim = pow(1.f-saturate(dot(n,v)), 3.f);
#if ASHEN_PAINT
    // A model says what it is made of, so it is lit as that: metal has no colour of its own but what it mirrors.
    const float3 face = mix(float3(.04f),base,metalness);
    const float wide = min(1.f,max(roughness*roughness*roughness*roughness,2e-5f)+min(.18f,2.f*variance));
    const float3 mirrored = coreMirrored(face,roughness,saturate(abs(dot(n,v))));
    const float3 around = coreAround(reflect(-v,n),roughness,view)*crease;
    const float share_ = 1.f;
    float3 radiance = (view.sunlightAndAmbient.w*sky*crease+lit*emitter.energy*nl)*base*(1.f-metalness)
                    + mirrored*around + lit*emitter.energy*coreGloss(n,v,light,wide,face);
#else
    // Metal has no colour of its own but what it mirrors. The rest is lit as paint is.
    const float3 face = mix(float3(.04f),base,metalness);
    const float wide = min(1.f,max(roughness*roughness*roughness*roughness,2e-5f)+min(.18f,2.f*variance));
    const float3 mirrored = coreMirrored(face,roughness,saturate(abs(dot(n,v))));
    const float share_ = figure ? 0.f : metalness;
    float3 around = float3(0);
    float3 radiance = view.sunlightAndAmbient.w*sky*base*crease
                    + lit*emitter.energy*nl*(base + 2.8f*.055f*(1.f-.72f*roughness)*shine);
    if (share_ > 0.f) {
        around = coreAround(reflect(-v,n),roughness,view)*crease;
        radiance = mix(radiance, mirrored*around + lit*emitter.energy*
                       (brush > 0.f ? base*(1.f-.72f*roughness)*shine*nl*2.8f : coreGloss(n,v,light,wide,face)), share_);
    }
#endif
    if (figure) {
        radiance = figureSurface(base,in.finish,n,v,light,lit,emitter.energy,
                                 view.sunlightAndAmbient.w*sky,spread);
    }
#if ASHEN_LIFE
    if (!unlit) {
        radiance = living(in,n,v,ground,base,view.sunlightAndAmbient.w*sky,lit,view
#if ASHEN_RT
                          ,sceneAS,mesh,shadow
#endif
                          );
    }
#endif
    float fresnel = .04f+.96f*pow(1.f-saturate(abs(dot(n,v))),5.f);
    if (transmission>0.f) {
        float3 faceNormal = dot(n,v)<0.f ? -n : n;
#if ASHEN_GLASS
        CoreLeft left = {};
        float3 through = traceLight(ground,refract(-v,faceNormal,1.f/1.5f),sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,view.shutter.z),
                                    lampLooks(view),0.f,float2(0.f),float4(base,optics.z),faceNormal,&left);
#if ASHEN_BEYOND
        float3 passed;
        if (left.far > 0.f && passedBy(left,view,beyond,beyondDepth,passed)) through = left.seen+left.share*passed;
#endif
#else
        // No geometry queries in raster previews. Tint an environment ray
        // instead, retaining the silhouette and view-dependent glass rim.
        float3 dir = refract(-v,faceNormal,1.f/1.5f);
        float3 env = mix(view.horizonAndFog.xyz,view.zenithAndTime.xyz,saturate(dir.z));
        float3 through = pow(max(env,float3(0)),float3(2.2f))*
                         glassFilter(base,optics.z>0.f ? optics.z : .006f);
        through = mix(through,sky,fresnel);
#endif
        radiance = mix(radiance,through+spec*nl*lit*emitter.energy,transmission);
    }
    if (unlit) radiance = base;
    // Smoke scatters light every way alike, and only what gets here.
    if (smoke) radiance = base*(.82f*view.sunlightAndAmbient.w+.23f*lit*emitter.energy);
    // Clear glass has no colour for a lamp to light, only a shine.
    const float3 body = base*(smoke ? .23f : 1.f-transmission);
    // Film first adds up what all the lamps would give, and then sends its shadow rays to some of them, each as
    // often as its share of that light. So a room full of lamps costs little more than one. In a picture of few
    // rays the share of them that arrives counts for the lamps that got too few, which keeps a wall as even as
    // under one lamp. It greys coloured shadows a little, and many rays are even without it.
    // A single picture has no other samples to lean on and tests every lamp.
    const float3 seen_ = reflect(-v,dot(n,v) < 0.f ? -n : n);
    const int tries = view.shutter.w > 8.f ? 2 : view.shutter.w > 2.f ? 4 : 0, lamps = int(view.room.x);
    const int draws = ASHEN_RT ? tries : 0, looks = draws ? 1 : tries ? tries : 8;
#if ASHEN_RT
    float part[64], given = 0.f;
    float3 all = float3(0), sent = float3(0), came = float3(0), open_ = float3(0);
#endif
    for (int k=0; k<(unlit || ASHEN_LIFE ? 0 : looks); ++k) {
        // Each look sees another point of the lamp, which adds up to a soft shadow.
        const float2 two = coreScatter(in.position.xy,view.shutter.z*float(looks)+float(k));
        for (int j=0; j<lamps+draws; ++j) {
            int i = j;
#if ASHEN_RT
            if (j < lamps) part[j] = 0.f;
            else {
                float at = given*(float(j-lamps)+(view.shutter.z+coreShuffle(in.position.xy+float2(31.f,17.f),0.f))/view.shutter.w)/float(draws);
                for (i=0; i<lamps-1 && at >= part[i]; ++i) at -= part[i];
                if (part[i] <= 0.f) continue;
            }
#endif
            CoreLamp lamp = view.lamps[i];
            float far2; float3 q = lampPoint(lamp,p,two.x,two.y,far2), d = q-p;
            float d2 = dot(d,d), facing = smoke ? 1.f : dot(n,d)*rsqrt(d2);
            float3 e = lampLight(lamp,d*rsqrt(d2),far2);
            if (facing <= 0.f || max(e.r,max(e.g,e.b))*facing < .0004f) continue;
            float width = lamp.from.w*lamp.from.w/d2, sharp = power/(1.f+power*(variance+.25f*width));
            float lobe = smoke ? 0.f : pow(saturate(dot(n,normalize(normalize(d)+v))),sharp)*(sharp+2.f)/(power+2.f);
            // A tube leaves one clean streak, however few of its points are tried.
            float gain; const float3 g = lampGlint(lamp,p,seen_,wide,gain), way = normalize(g);
            const float3 glint = share_ > 0.f ? lampLight(lamp,way,dot(g,g))*gain*coreGloss(n,v,way,wide,face) : float3(0);
#if ASHEN_PAINT
            e = (e*facing*body*(1.f-metalness)+glint)/float(looks);
#else
            e = mix(e*facing*(body+2.8f*.055f*lobe*(1.f-.72f*roughness)),glint,share_)/float(looks);
#endif
#if ASHEN_RT
            if (draws && j < lamps) {
                all += e;
                given += part[i] = dot(e,float3(.3f,.5f,.2f));
                continue;
            }
            if (draws) {
                const float2 own = coreScatter(in.position.xy,view.shutter.z*float(draws)+float(j-lamps));
                q = lampPoint(lamp,p,own.x,own.y,far2);
                e *= given/(part[i]*float(draws));
            }
            const float3 arrives = emitterRay(ground+n*.00065f,q,sceneAS,mesh);
            if (draws) {
                sent += e;
                open_ += arrives/float(draws);
            }
            e *= arrives;
            if (draws) { came += e; continue; }
#endif
            radiance += e;
        }
    }
#if ASHEN_RT
    radiance = max(float3(0),radiance+came+(float(draws)*view.shutter.w > 24.f ? float3(0) : open_*(all-sent)));
#endif
    const float3 lightOfItsOwn = emission * base + aglow;
    radiance += lightOfItsOwn;
    const bool water = coreWater(roughness);
#if ASHEN_RT
    float3 facing = dot(n,v) < 0 ? -n : n;
    float3 origin = ground + facing * max(.0009f, length(p)*.00001f);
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
    const float coat = max(pool ? 0.f : coreCoat(in.reflection,saturate(abs(dot(n,v)))),transmission*fresnel);
#endif
    if (!unlit && max(sharp_,coat) > .001f) {
        const int rays = transmission > 0.f ? min(2,mirrorRays(view)) : mirrorRays(view); // the face of glass is smooth
        float3 axis = abs(facing.z)<.995f ? float3(0,0,1) : float3(0,1,0);
        float3 tangent = normalize(cross(axis,facing)), bitangent = cross(facing,tangent), reflected = 0;
        for (int k=0; k<rays; ++k) {
            float at = view.shutter.z*float(rays)+float(k);
            const float2 two = coreScatter(in.position.xy+3.f,at); const float u = two.x, w = two.y;
            float lobe_ = coat > 0.f && (water || transmission > 0.f) ? 2e-5f : wide, high = sqrt((1.f-.96f*u)/(1.f+(lobe_-1.f)*.96f*u)), low = sqrt(max(0.f,1.f-high*high));
            float3 h = facing*high+low*(cos(6.2831853f*w)*tangent+sin(6.2831853f*w)*bitangent);
            float3 dir = reflect(-v,h);
#if ASHEN_PAINT
            // A bumpy picture can send a ray into the very face it lies on. Lift it out.
            if (dot(dir,level_) < .02f) dir = normalize(dir+level_*(.03f-dot(dir,level_)));
#endif
            reflected += traceLight(origin,dir,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at),1,transmission > 0.f || water ? 0.f : roughness)/float(rays);
        }
        radiance += mirrored*sharp_*(reflected*mix(1.f,crease,.5f)-around);
        radiance = mix(radiance,reflected,coat);
    }
#endif
#if ASHEN_TRACE
    float gloss = 1.f - roughness;
    float mirrorWeight = max(in.reflection, brush > 0.f || in.reflection > 0.f ? metalness*(.18f+.78f*gloss*gloss) : 0.f);
    mirrorWeight = mix(mirrorWeight,fresnel,transmission);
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
    if (!unlit && mirrorWeight > .001f) {
        float3 refNormal = facing;
        if (pool) {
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
        float3 reflected = 0;
        if (in.reflection>0.f && !water && roughness>.03f) {
            // A damp or brushed floor spreads what it mirrors, more the rougher it is.
            const int rays = mirrorRays(view);
            const float spread = pow(roughness,4.f);
            float3 side = normalize(cross(abs(refNormal.z)<.995f ? float3(0,0,1) : float3(0,1,0),refNormal)), other = cross(refNormal,side);
            for (int k=0; k<rays; ++k) {
                const float at = view.shutter.z*float(rays)+float(k);
                const float2 two = coreScatter(in.position.xy+3.f,at);
                float high = sqrt((1.f-.96f*two.x)/(1.f+(spread-1.f)*.96f*two.x)), low = sqrt(max(0.f,1.f-high*high));
                float3 h = refNormal*high+low*(cos(6.2831853f*two.y)*side+sin(6.2831853f*two.y)*other);
                reflected += traceLight(origin,reflect(-v,h),sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at),1,roughness)/float(rays);
            }
        } else if (span < .000004f) {
            reflected = traceLight(origin,dir,sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,view.shutter.z),lampLooks(view));
        } else {
            // A stable, symmetric pattern avoids a fresh noise field every
            // frame. Thin polished rims get more rays than broad flat faces.
            int pairs = span > .0004f ? 4 : (span > .00004f ? 2 : 1);
            float radius = min(.5f, .22f*grooves*rsqrt(span))*rsqrt(max(1.f,view.shutter.w));
            float angle = view.shutter.z*2.39996323f + .463648f;
            float2 axis = float2(cos(angle),sin(angle));
            for (int j=0; j<pairs; ++j) {
                // The rings move through the grooves from sample to sample.
                const float ring = brush > 0.f ? fract(.5f+view.shutter.z*.7548777f) : .5f, at = view.shutter.z*float(2*pairs)+float(2*j);
                float2 uv = axis * (radius*sqrt((float(j)+ring)/float(pairs)));
                float3 delta = dx*uv.x + dy*uv.y;
                reflected += traceLight(origin,normalize(dir+delta),sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at));
                reflected += traceLight(origin,normalize(dir-delta),sceneAS,mesh,view,shadow,true,mirrorDice(in.position.xy,at+1.f));
                axis = float2(-.737369f*axis.x-.675490f*axis.y,
                               .675490f*axis.x-.737369f*axis.y);
            }
            reflected /= float(2*pairs);
        }
        float3 tint = mix(float3(1),base,metalness);
        float weight = mirrorWeight * (in.reflection>0.f ? .46f+.54f*rim : 1.f);
        // In brushed metal it takes the place of the guess, and the light of sun and lamps along the grooves stays.
        if (brush > 0.f && in.reflection <= 0.f && transmission <= 0.f) radiance += mirrored*share_*(1.f-smoothstep(.5f,.85f,roughness))*(reflected*crease-around);
        else radiance = mix(radiance - lightOfItsOwn, reflected*tint, weight*crease) + lightOfItsOwn;
    }
#endif
#if ASHEN_GI
    float3 bounce = 0;
    float diffuseWeight = (1.f-metalness)*(1.f-in.reflection)*(1.f-transmission);
    if (!unlit && diffuseWeight > .001f && emission < .01f) {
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
#if ASHEN_LINEAR
    float3 rgb = pow(max(radiance,float3(0)),float3(1.f/2.2f));
#else
    float3 rgb = pow(1.f-exp(-max(radiance, float3(0))), float3(1.f/2.2f));
#endif
    rgb = mix(view.horizonAndFog.xyz, rgb, exp(-view.horizonAndFog.w * length(eyeVector)));
#if !ASHEN_TRACE
    if (pool) {
        float t = view.zenithAndTime.w;
        float2 across = float2(px.x,py.x), along = float2(px.y,py.y);
        float w1 = filteredWave(p.y*4.3f + p.x*.69f + t*1.4f,along*4.3f+across*.69f,coverage);
        float w2 = filteredWave(p.y*11.7f - p.x*1.4f - t*1.85f,along*11.7f-across*1.4f,coverage);
        float2 uv = in.position.xy / view.viewportAndFlags.xy;
        // Metal camera targets are top-down, including the reflected image.
        float2 ripple = float2(.0018f*(w1+w2*.44f), -.0052f*(w1+w2*.62f))/(1.f+.025f*length(eyeVector));
        // Splashes and rings that the mesh itself has bend what is seen in it.
        const float3 up = normalize(in.normal);
        if (up.z < .99999f) {
            const float3 back = reflect(-v,up);
            const float4 there = view.camera*float4(p+float3(back.xy,abs(back.z)*-1.f)*(.5f*length(eyeVector)),1.f);
            if (there.w > 0.f) uv = there.xy/there.w*float2(.5f,-.5f)+.5f;
        }
        constexpr sampler linearClamp(filter::linear, address::clamp_to_edge);
        float3 reflected = float3(0);
        if (water) reflected = mirror.sample(linearClamp, clamp(uv+ripple, float2(.002), float2(.998)), level(0)).rgb;
        else {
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
        float grazing = 1.f - abs(dot(n,v));
        rgb = mix(rgb, reflected, in.reflection * (.20f+.79f*grazing*grazing));
    }
#endif
    float mark = 0.f; // a mask the finishing hook can read, with clean edges
    // ASHEN_SURFACE
    // Every layer at a pixel draws the same number, so a veil shows what is
    // behind it and never its own far side. The exposure adds the layers up.
    if (clear > 0.f && coreShuffle(in.position.xy,view.shutter.z) < clear) discard_fragment();
#if ASHEN_HIDDEN
    return;
#else
#if ASHEN_LINEAR
    rgb = pow(max(rgb,float3(0)),float3(2.2f));
#endif
#if ASHEN_GI
    // Alpha carries the mask upside down, so the sky and older shots stay unmarked.
    return {float4(rgb,1.f-saturate(mark)),float4(bounce,length(eyeVector))
#if ASHEN_PARTLY
            , covered
#endif
            };
#elif ASHEN_PARTLY
    return {float4(rgb,1.f-saturate(mark)),covered};
#else
    return float4(rgb,1.f-saturate(mark));
#endif
#endif
}

// Dust in the air shows the light on its way: beams under a lamp, shafts of sun past
// a window frame. Each sample looks at one place on the way for every light. The
// places move along through the exposure and add up to the whole beam.
kernel void coreAir(
#if ASHEN_MANY
                    depth2d_ms<float,access::read> depth [[texture(0)]],
#else
                    depth2d<float,access::read> depth [[texture(0)]],
#endif
                    texture2d<float,access::read_write> image [[texture(1)]],
                    CoreShadow shadow [[texture(2)]],
                    constant CoreView &view [[buffer(1)]],
#if ASHEN_RT
                    CoreWorld sceneAS [[buffer(2)]], const device CoreObject *mesh [[buffer(3)]],
#endif
                    uint2 at [[thread_position_in_grid]]) {
    const float thick = .03f*view.room.y;
    const float2 size = view.viewportAndFlags.xy, ndc = (float2(at)+.5f)/size*float2(2.f,-2.f)+float2(-1.f,1.f);
    const int looks = view.shutter.w > 8.f ? 1 : view.shutter.w > 2.f ? 4 : 16;
    const float reach = 2.f/length(float3(view.sunMatrix[0].x,view.sunMatrix[1].x,view.sunMatrix[2].x));
    float3 sum = 0.f;
    for (int k=0; k<looks; ++k) {
        const float turn = view.shutter.z*float(looks)+float(k);
#if ASHEN_MANY
        const float far = depth.read(at,uint(turn)%depth.get_num_samples());
#else
        const float far = depth.read(at);
#endif
        float4 end = view.inverseCamera*float4(ndc,far*2.f-1.f,1.f);
        float3 eye = view.eyeAndPlane.xyz, way = end.xyz/end.w-eye;
        float away = length(way); way /= away;
        if (far >= 1.f) away = 1e4f;
        // Each pixel starts elsewhere. Its own samples share the way evenly.
        const float all = max(1.f,view.shutter.w)*float(looks);
        const float share = fract((turn+coreShuffle(float2(at),0.f))/all+coreShuffle(float2(at.yx)+11.f,0.f));
        // The sun. What it gives is spread over the way as the air thins it out. It ends
        // where the scene does, since the colours of the sky already hold the air behind it.
        const float full = 1.f-exp(-thick*min(away,reach)), s = -log(max(1e-6f,1.f-share*full))/thick;
        const float3 sun = view.lamp.w > 0.f ? float3(0.f) : view.directionAndPower.w*view.sunlightAndAmbient.xyz;
        const float g = .5f, c = dot(way,view.directionAndPower.xyz);
        if (view.viewportAndFlags.z > 0.f && max(sun.r,max(sun.g,sun.b)) > 0.f)
            sum += sun*(.25f*full*(1.f-g*g)/pow(1.f+g*g-2.f*g*c,1.5f))*corePlainSun(eye+way*s,view,shadow)
#if ASHEN_RT
                *sunThrough(eye+way*s,view,sceneAS,mesh)
#endif
                ;
        // Lamps. The places gather where a lamp is near, so its light needs no weighing.
        float total = 0.f, chance = 0.f, dice = coreShuffle(float2(at)+53.f,turn);
        float3 drawn = 0.f, place = eye, lit = eye;
        for (int i=0; i<int(view.room.x); ++i) {
            CoreLamp lamp = view.lamps[i];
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
#if ASHEN_RT
            if (dot(lit-place,lit-place) > .0004f) drawn *= emitterRay(place,lit,sceneAS,mesh);
#endif
            sum += drawn*(total/chance)*dust;
        }
    }
    float4 c = image.read(at);
    sum /= float(looks);
#if ASHEN_LINEAR
    c.rgb += sum;
#else
    c.rgb = pow(1.f-(1.f-pow(min(c.rgb,.9999f),2.2f))*exp(-sum),1.f/2.2f);
#endif
    image.write(c,at);
}

#if ASHEN_FILM
// Each pixel owns its running mean. No history is shared across frames.
kernel void coreIntegrate(texture2d<float,access::read> image [[texture(0)]],
                          texture2d<float,access::read_write> mean [[texture(1)]],
                          constant CoreView &view [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = clamp(image.read(p),0.f,65504.f);
    if (view.shutter.z > 0.f)
        c = mix(mean.read(p),c,1.f/(view.shutter.z+1.f));
    mean.write(c,p);
}

kernel void coreHighlights(texture2d<float,access::read> image [[texture(0)]],
                           texture2d<float,access::write> output [[texture(1)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint2 limit = uint2(image.get_width(),image.get_height())-1u;
    float3 sum = 0;
    for (uint i=0;i<4;i++) {
        float3 c = clamp(image.read(min(2u*p+uint2(i&1u,i>>1u),limit)).rgb,0.f,32.f);
        float peak = max(c.r,max(c.g,c.b));
        sum += c*smoothstep(.40f,1.65f,peak);
    }
    output.write(float4(sum*.25f,1),p);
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

#if ASHEN_LINEAR
// The mask for the post hook, at the size of the finished picture.
kernel void coreMarks(texture2d<float> small [[texture(0)]], texture2d<float,access::read_write> large [[texture(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    constexpr sampler smooth(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(p)+.5f)/float2(large.get_width(),large.get_height());
    large.write(float4(large.read(p).rgb,small.sample(smooth,uv).a),p);
}
#endif

// Pack on the GPU. Both layouts use three bytes per output pixel on average.
// The post hook runs once per output pixel, after optional MetalFX scaling.
inline float3 coreGrade(constant CoreView &view, texture2d<float,access::read> image,
                        texture2d<float> glow, uint2 xy) {
    float3 color = image.read(xy).rgb;
#if ASHEN_FILM
    color = filmFinish(color,view,image,glow,xy);
#elif ASHEN_LINEAR
    // Soft halation only from pixels above diffuse white. Evaluate the
    // highlight layer at output resolution, preserving the sharp core.
    float3 bloom = 0;
    int2 size = int2(image.get_width(), image.get_height());
    for (int i=0; i<20; ++i) {
        float a = float(i)*2.39996323f;
        float r = (float(i)+.5f)*.05f;
        int2 delta = int2(round(float2(cos(a),sin(a))*float(size.y)*.021f*r*r));
        float3 bright = image.read(uint2(clamp(int2(xy)+delta,int2(0),size-1))).rgb;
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
kernel void corePack(constant CoreView &view [[buffer(1)]],
                     texture2d<float, access::read> image [[texture(0)]],
                     texture2d<float> glow [[texture(1)]],
                     device uchar *output [[buffer(0)]], uint2 xy [[thread_position_in_grid]]) {
    uint i = (xy.y * image.get_width() + xy.x) * 3;
    float3 c = coreGrade(view,image,glow,xy);
#if ASHEN_FILM
    // Fixed, zero-centred triangular dither keeps smooth skies from banding.
    float noise = studioHash(float3(float2(xy),.93f))-studioHash(float3(float2(xy),4.37f));
    c += noise/255.f;
#endif
    uchar3 rgb = uchar3(round(saturate(c) * 255.f));
    output[i] = rgb.r;
    output[i+1] = rgb.g;
    output[i+2] = rgb.b;
}
#endif
