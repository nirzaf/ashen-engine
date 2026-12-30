// Light by one law: a dot shows the light that reaches the eye along real paths. The first pass says what every surface is
// and coreWalk carries the light. At each stop it asks lamps, the sun and what glows, then goes on as the surface sends it,
// and each way of meeting a light counts for the share of it that the other leaves. Nothing here fills a shadow.
#if ASHEN_PATHS
inline bool figureFinish(float3 finish, bool stands, thread float &rough, thread float &mirror) {
    const bool flesh = finish.z > -2.5f || (stands && finish.x < -.5f && finish.x > -1.5f);
    rough = flesh ? .48f : finish.z > -3.5f ? .6f : finish.z > -4.5f ? .08f : .85f;
    if (flesh) mirror = .027f;
    return flesh;
}

// A direction in two numbers.
inline float2 folded(float3 n) {
    n /= abs(n.x)+abs(n.y)+abs(n.z);
    return n.z<0.f ? (1.f-abs(n.yx))*select(float2(-1.f),float2(1.f),n.xy>=0.f) : n.xy;
}
inline float3 unfolded(float2 q) {
    float3 n = float3(q,1.f-abs(q.x)-abs(q.y));
    if (n.z<0.f) n.xy = (1.f-abs(n.yx))*select(float2(-1.f),float2(1.f),n.xy>=0.f);
    return normalize(n);
}
// What is not to be lit here, such as fur, writes its finished colour and leaves the rest at zero. All goes out as plain
// numbers: Apple's compiler loses some of what is packed into bits here, others in each form of the surface shader.
#if !ASHEN_HIDDEN
struct CoreSurfaceResult {
    float4 own [[color(0)]];     // light of its own, and how much of the rest shows through smoke
    float4 where [[color(1)]];   // its place, and .5 for water, 1 for a thing, 2 for flesh, then the bulbs in order
    float4 colour [[color(2)]];  // the root of it, and roughness
    float4 ways [[color(3)]];    // the way it faces with its bumps, and as its triangle does
    float4 round [[color(4)]];   // the way its round surface faces, and how thick it is
    float4 shares [[color(5)]];  // metal, glass, mirror and what comes out on the other side
};
inline CoreSurfaceResult laidOut(float3 own, float3 p, float3 n, float3 face, float3 round, float3 base, float rough, float4 shares, float wall, bool flesh, bool water) {
    face = dot(face,face)>0.f ? normalize(face) : n;            // towards whoever looks
    round = normalize(round);
    if (dot(round,face)<0.f) { if (shares.y>0.f) face = -face; else round = -round; }        // glass has an inside, a leaf another side
    if (dot(round,face)<.25f) round = face;
    if (dot(n,round)<0.f) n = -n;
    base = saturate(base);
    return {float4(own,1.f),float4(p,water ? .5f : flesh ? 2.f : 1.f),float4(sqrt(base),rough),float4(folded(n),folded(face)),float4(folded(round),wall,0.f),shares};
}
#endif

#if ASHEN_KERNEL
// A surface where a path stops. `clear` is the share that is glass, `wall` how thick that is or 0 for solid, `mirror` what
// it throws back that comes straight on, `thin` the share of light that comes out on the other side.
struct Stop { float3 base, n, face, round, own; float rough, metal, clear, mirror, thin, wall; bool flesh, water; };

// Pairs of numbers that fill a square evenly however many are taken, in another order for every pixel and every choice.
struct Dice { uint seed, index, turn; };
inline uint dealt(uint h) { h ^= h>>16u; h *= 0x7feb352du; h ^= h>>15u; h *= 0x846ca68bu; h ^= h>>16u; return h; }
inline uint woven(uint x, uint seed) {
    x = reverse_bits(x)+seed;
    x ^= x*0x5a3c9d6eu; x ^= x*0x91e4b2dcu; x *= seed|1u; x ^= x*0xd2697f14u;
    return reverse_bits(x);
}
WHOLE inline float2 rolled(thread Dice &d) {
    const uint own = dealt(d.seed+0x9e3779b9u*++d.turn), i = woven(d.index,own);
    uint z = i;
    z ^= (z>>1u)&0x55555555u; z ^= (z>>2u)&0x33333333u; z ^= (z>>4u)&0x0f0f0f0fu; z ^= (z>>8u)&0x00ff00ffu; z ^= z>>16u;
    return min(float2(woven(reverse_bits(i),dealt(own+1u)),woven(reverse_bits(z),dealt(own+2u)))*(1.f/4294967296.f),.9999999f);
}

// A bump may not turn from whoever looks at it.
inline float3 faced(float3 n, float3 v) { return normalize(n+v*max(0.f,.08f-dot(n,v))); }
inline float brightness(float3 c) { return dot(c,float3(.3f,.59f,.11f)); }

// The share of light that one bounce off a rough mirror keeps, straight on and what a slant adds, by roughness and the
// root of the cosine. What it loses comes back after further bounces between its grains.
constant float2 KEEPS[64] = {{.0025f,.9621f},{.0980f,.9020f},{.3467f,.6533f},{.6375f,.3625f},{.8615f,.1385f},{.9718f,.0282f},{.9987f,.0013f},{1.f,0.f},
    {.2578f,.7381f},{.2163f,.6756f},{.3725f,.5919f},{.6419f,.3508f},{.8603f,.1375f},{.9705f,.0286f},{.9981f,.0014f},{1.f,0.f},
    {.5538f,.4451f},{.5276f,.4214f},{.5283f,.3580f},{.6620f,.2543f},{.8397f,.1197f},{.9505f,.0297f},{.9866f,.0022f},{.9924f,0.f},
    {.7451f,.2540f},{.7269f,.2396f},{.7029f,.1997f},{.7213f,.1422f},{.7981f,.0774f},{.8844f,.0253f},{.9354f,.0031f},{.9564f,0.f},
    {.8511f,.1479f},{.8275f,.1373f},{.7896f,.1110f},{.7627f,.0768f},{.7623f,.0427f},{.7881f,.0164f},{.8234f,.0030f},{.8547f,0.f},
    {.9064f,.0921f},{.8710f,.0834f},{.8113f,.0644f},{.7539f,.0426f},{.7091f,.0232f},{.6817f,.0093f},{.6721f,.0021f},{.6777f,0.f},
    {.9348f,.0629f},{.8840f,.0549f},{.7966f,.0400f},{.7081f,.0248f},{.6293f,.0129f},{.5639f,.0051f},{.5128f,.0013f},{.4758f,0.f},
    {.9496f,.0473f},{.8808f,.0393f},{.7626f,.0265f},{.6425f,.0153f},{.5349f,.0074f},{.4435f,.0028f},{.3681f,.0007f},{.3068f,0.f}};
inline float2 keeps(float rough, float nv) {
    const float2 at = 7.f*float2(saturate(rough),sqrt(saturate(nv)));
    const int2 k = min(int2(at),6);
    const float2 f = at-float2(k);
    const int i = 8*k.x+k.y;
    return mix(mix(KEEPS[i],KEEPS[i+1],f.y),mix(KEEPS[i+8],KEEPS[i+9],f.y),f.x);
}

// How a surface sends light on. `wide` is 0 where it mirrors sharply, which no lamp can be asked for.
struct Sends { float3 body, face, more; float wide, thin; };
inline float shaded(float c, float a) { return .5f*sqrt(1.f+a*a*(1.f/max(c*c,1e-8f)-1.f))-.5f; }
// To one side: light by its body in `body`, off its face in `face`, and how likely a path goes there.
struct Sent { float3 body, face; float chance; };
inline Sent sends(Sends s, float3 n, float3 v, float3 l, float mirrors) {
    const float nl = dot(n,l), nv = max(dot(n,v),1e-4f), side = nl>0.f ? 1.f-s.thin : s.thin;
    // What comes through a leaf is warmer.
    Sent out = {(nl>0.f ? s.body : min(s.body*float3(1.28f,1.06f,.61f),1.f))*(side*abs(nl)),float3(0.f),(1.f-mirrors)*side*abs(nl)/M_PI_F};
    if (s.wide>0.f && nl>0.f && mirrors>0.f) {
        const float3 h = normalize(v+l);
        const float nh = saturate(dot(n,h)), a2 = s.wide*s.wide, d = nh*nh*(a2-1.f)+1.f, lobe = a2/(d*d);
        const float own = shaded(nv,s.wide);
        out.face = (s.face+(1.f-s.face)*pow(1.f-saturate(dot(v,h)),5.f))*s.more*(lobe/(4.f*nv*(1.f+own+shaded(nl,s.wide))));
        out.chance += mirrors*lobe/(4.f*M_PI_F*nv*(1.f+own));
    }
    return out;
}
// One of the grains of a rough mirror that `v` sees.
inline float3 grain(float3 n, float3 v, float a, float2 u) {
    const float3 x = brushAxis(n), y = cross(n,x), w = normalize(float3(a*dot(v,x),a*dot(v,y),max(dot(v,n),1e-4f)));
    const float z = (1.f-u.y)*(1.f+w.z)-w.z, r = sqrt(saturate(1.f-z*z)), t = 6.2831853f*u.x;
    const float3 h = float3(r*cos(t),r*sin(t),z)+w;
    return normalize(a*h.x*x+a*h.y*y+max(1e-6f,h.z)*n);
}
inline bool pathWater(const device CoreObject &o) { return o.finish.w>2.5f && o.turn[1].w<=0.f; }
inline float pathIndex(bool water) { return water ? 1.333f : 1.5f; }

// What glass or water mirrors at this slant and ratio of indices.
inline float glassMirrors(float c, float eta) {
    const float k = 1.f-eta*eta*(1.f-c*c);
    if (k<=0.f) return 1.f;
    const float t = sqrt(k), a = (eta*c-t)/(eta*c+t), b = (c-eta*t)/(c+eta*t);
    return .5f*(a*a+b*b);
}
// What stays of light that crosses one face of glass, half of a thin wall or the way it came through a solid.
inline float3 glassKeeps(float3 tint, float wall, float c, float inside) { return glassFilter(tint,wall>0.f ? .5f*wall/max(.12f,c) : inside); }

// Whether a ray goes through this place as if nothing were there: beside a leaf on its card, or through a hole or gauze.
inline float opens(const device CoreObject &o, CoreMet hit, float3 dir, float cone) {
#if ASHEN_FOLIAGE
    if (o.finish.z==-22.f) {
        const uint face = hit.primitive_id;
        if (face<uint(o.finish.y) || face>=uint(o.data.w)) return 1.f;
        const uint3 i = uint3(o.corners[3*face],o.corners[3*face+1],o.corners[3*face+2]);
        float3 f = coreFinish(o,i.x);
        const float2 uv = hit.triangle_barycentric_coord;
        f += uv.x*(coreFinish(o,i.y)-f)+uv.y*(coreFinish(o,i.z)-f);
        return f.z<.19f && blade(f).z<=0.f ? 1.f : 0.f;
    }
#endif
#if ASHEN_AMONG
    if (o.paint && o.paint->light.w>0.f) return 1.f-saturate(coreStruck(o,hit.primitive_id,hit.triangle_barycentric_coord,cone).opacity);
#endif
#if ASHEN_SHEER
    if (o.wear && o.wear->sheer) return coreClothOpen(o,hit,dir);
#endif
    return 0.f;
}

// What a path meets first. Whatever throws no shadow shows in mirrors, and light that has rested on a surface passes it.
WHOLE inline CoreMet meets(float3 from, float3 dir, float cone, CoreWorld world, const device CoreObject *mesh, thread Dice &dice, bool rested, bool lens) {
    ray r;
    r.origin = from; r.direction = dir; r.min_distance = 0.f; r.max_distance = 20000.f;
    CoreMet hit = coreMeet(r,world);
    for (int k=0;k<24 && hit.type!=intersection_type::none;++k) {
        const device CoreObject &o = mesh[hit.geometry_id];
        const bool pass = o.finish.w<0.f ? !lens : rested && o.albedo.w<0.f && !(o.emission>0.f);
        const float open = pass ? 1.f : opens(o,hit,dir,cone*hit.distance);
        if (open<=0.f || (open<1.f && rolled(dice).x>=open)) break;
        r.min_distance = hit.distance+max(.00002f,hit.distance*1e-6f);
        hit = coreMeet(r,world);
    }
    return hit;
}

// Only a thin wall lets a straight path through. Solid glass is reached by following the bends.
WHOLE inline float3 reaches(float3 from, float3 dir, float far, CoreWorld world, const device CoreObject *mesh, uint lamp, uint facet) {
    ray r;
    r.origin = from; r.direction = dir; r.min_distance = 0.f; r.max_distance = far;
    float3 share = 1.f;
    for (int k=0;k<16;++k) {
        const CoreMet hit = coreMeet(r,world);
        if (hit.type==intersection_type::none) return share;
        if (hit.geometry_id==lamp && hit.primitive_id==facet) return share;
        const device CoreObject &o = mesh[hit.geometry_id];
        if (o.finish.w>=0.f && (o.albedo.w>=0.f || o.emission>0.f)) {
#if ASHEN_GLASS
            const float3 optics = coreOptics(o.albedo.w);
#endif
            const float open = opens(o,hit,dir,.004f*hit.distance);
            if (open>0.f) share *= open;
#if ASHEN_GLASS
            else if (optics.x>0.f && optics.z>0.f) {
                const CoreHit s = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord);
                const float c = saturate(abs(dot(s.normal,dir)));
                share *= glassKeeps(s.albedo,optics.z,c,0.f)*(optics.x*(1.f-glassMirrors(c,1.f/pathIndex(pathWater(o)))));
            }
#endif
            else return 0.f;
            if (max3(share.r,share.g,share.b)<1e-4f) return 0.f;
        }
        r.min_distance = pastHit(hit.distance);
        if (r.min_distance>=far) return share;
    }
    return 0.f;
}

// What stands where a path arrives, as fine as `cone`, the width of the path there, can tell.
WHOLE inline Stop stopAt(const device CoreObject &o, CoreMet met, float3 dir, float3 p, float cone, constant CoreView &view
#if ASHEN_MATTER
                         , texture2d_array<float> pieces, texture2d<float> curves
#endif
                         ) {
    CoreHit s = coreHit(o,met.primitive_id,met.triangle_barycentric_coord);
    const float3 finish = s.finish, a = corePoint(o,s.corner.x), optics = coreOptics(o.albedo.w);
    const bool plain = finish.z>=0.f && o.finish.z>-1.f;
    Stop at;
    at.base = s.albedo; at.n = at.round = s.normal;
    at.face = normalize(cross(corePoint(o,s.corner.y)-a,corePoint(o,s.corner.z)-a));
    if (!(dot(at.face,at.face)>.5f)) at.face = s.normal;
    if (dot(at.face,s.normal)<0.f) at.face = -at.face;
    at.rough = plain ? finish.x : .57f; at.metal = plain ? finish.y : 0.f;
    at.clear = plain ? optics.x : 0.f; at.wall = optics.z;
    at.mirror = max(.04f,.2f*o.turn[0].w); at.thin = 0.f;
    at.flesh = false;
    if (o.finish.z==-20.f) at.rough = .8f;
    at.water = pathWater(o);
    if (at.water) at.rough = 0.f, at.metal = 0.f, at.mirror = waterF0;
    if (plain && finish.z>0.f && finish.z<1.f)
        at.base *= 1.f+finish.z*(.55f*(coreGrain(p*2.5f)-.5f)*(1.f-smoothstep(.4f,1.4f,cone*2.5f))+.38f*(coreGrain(p*18.f)-.5f)*(1.f-smoothstep(.4f,1.4f,cone*18.f)));
    float3 glow = 0.f;
#if ASHEN_FOLIAGE
    if (o.finish.z==-22.f && finish.z<.25f) { at.thin = leafLight(finish.z); at.rough = .6f; at.metal = 0.f; at.clear = 0.f; }
#endif
#if ASHEN_AMONG
    if (o.paint) {
        const CoreLook look = coreStruck(o,met.primitive_id,met.triangle_barycentric_coord,cone);
        at.base *= look.color; at.rough = look.rough; at.metal = look.metal; glow = look.glow;
        if (o.paint->light.w>0.f && at.base.g>max(at.base.r,at.base.b)) at.thin = .38f;
        if (o.paint->way.x>0.f) { glow = look.color; at.base = 0.f; }      // it keeps its colours in any light
    }
#endif
#if ASHEN_MATTER
    const float3 soil = o.surface ? float3(o.surface[2*s.corner.x+1]) : float3(0.f);
    if (o.finish.z>32.f && soil.z>-32.f) {
        const float3 scale = sqrt(o.place[0].xyz*o.place[0].xyz+o.place[1].xyz*o.place[1].xyz+o.place[2].xyz*o.place[2].xyz);
        const float2 uv = met.triangle_barycentric_coord;
        const float3 third = float3(1.f-uv.x-uv.y,uv);
        const device packed_float3 *of = o.surface ? o.wrap : o.points;
        const float3 metres = scale*(third.x*float3(of[s.corner.x])+third.y*float3(of[s.corner.y])+third.z*float3(of[s.corner.z]));
        // Two steps along the surface stand in for those from dot to dot.
        const float3 x = brushAxis(at.n)*cone, y = cross(at.n,x);
        const float3x3 back = float3x3(o.place[0].xyz/scale,o.place[1].xyz/scale,o.place[2].xyz/scale);
        const Matter m = strata(pieces,curves,metres,cone,int(o.finish.z),o.albedo.xyz,at.n.z,0.f,float3(view.world.x,view.climate.zw),Step{back*x,back*y,0.f});
        at.base = m.color; glow += m.glow;
        at.rough = clamp(o.finish.x+m.rough-.55f,.05f,1.f); at.metal = max(o.finish.y,m.metal);
        at.thin = ROW(int(o.finish.z)-32,7).z;
        at.n = faced(reliefNormal(dot(at.n,dir)>0.f ? -at.n : at.n,x,y,m.slope),-dir);
    } else if (soil.z<=-32.f) at.rough = .9f, at.metal = 0.f;
#endif
#if ASHEN_RELIGHT
    if (o.wear && o.wear->stands) {
        glow = coreRelit(o,met,dir,cone,s,view);
        at.base = s.albedo;
        at.flesh = figureFinish(s.finish,true,at.rough,at.mirror);
    }
#endif
    at.base = saturate(at.base);
    at.own = glow;
    return at;
}

// A capsule is a cylinder and the two halves of a sphere. Draw its skin uniformly.
// A surface density becomes a direction density by distance squared over projected area.
inline float lampArea(CoreLamp l) {
    const float r = max(l.from.w,.001f);
    return 2.f*M_PI_F*r*(distance(l.from.xyz,l.to.xyz)+2.f*r);
}
WHOLE inline float3 lampSkin(CoreLamp l, float2 u, thread float3 &normal) {
    const float3 axis = l.to.xyz-l.from.xyz;
    const float size = length(axis), r = max(l.from.w,.001f), h = u.x*(size+2.f*r)-r;
    const float3 z = size>0.f ? axis/size : float3(0,0,1), x = brushAxis(z);
    const float at = clamp(h,0.f,size), c = (h-at)/r, t = 2.f*M_PI_F*u.y;
    normal = c*z + sqrt(saturate(1.f-c*c))*(cos(t)*x+sin(t)*cross(z,x));
    return l.from.xyz+at*z+r*normal;
}
inline float lampChance(CoreLamp l, float d2, float cosine, float draws) {
    return draws*d2/(lampArea(l)*max(1e-9f,cosine));
}
inline float3 lampRadiance(CoreLamp l, float3 dir) {
    return lampLight(l,dir,1.f)*(4.f*M_PI_F/lampArea(l));
}
// From inside the capsule the visible skin faces inwards. Both ways of finding it use the exit.
inline bool lampInside(CoreLamp l, float3 p) {
    const float3 axis = l.to.xyz-l.from.xyz, q = p-l.from.xyz;
    const float r = max(l.from.w,.001f);
    return length_squared(q-axis*saturate(dot(q,axis)/max(1e-20f,length_squared(axis))))<=r*r;
}
// Measure the miss before squaring, even for distant lights.
WHOLE inline float lampMet(CoreLamp l, float3 p, float3 d, thread float &cosine) {
    const float3 axis = l.to.xyz-l.from.xyz, a = l.from.xyz-p;
    const float size = length(axis), r = max(l.from.w,.001f);
    const float3 z = size>0.f ? axis/size : float3(0,0,1);
    const float3 across = d-z*dot(z,d), off = a-z*dot(z,a);
    const float dd = dot(across,across);
    const float side = lampInside(l,p) ? 1.f : -1.f;
    if (size>0.f && dd>1e-12f) {
        const float mid = dot(off,across)/dd, h = r*r-length_squared(off-mid*across);
        if (h>0.f) {
            const float t = mid+side*sqrt(h/dd), height = dot(t*d-a,z);
            if (t>0.f && height>=0.f && height<=size) { cosine = sqrt(h*dd)/r; return t; }
        }
    }
    for (int k=0;k<2;++k) {
        const float3 centre = a+float(k)*axis;
        const float mid = dot(centre,d), h = r*r-length_squared(centre-mid*d);
        if (h<=0.f) continue;
        const float t = mid+side*sqrt(h);
        if (t>0.f && (size==0.f || (k ? 1.f : -1.f)*dot(t*d-centre,z)>=0.f)) { cosine = sqrt(h)/r; return t; }
    }
    return -1.f;
}

inline float lampCut(CoreLamp fork, float3 p) {
    const float3 a = max(abs(fork.from.xyz-p)-fork.to.xyz,0.f), b = max(abs(fork.energy.xyz-p)-fork.aim.xyz,0.f);
    const float x = fork.from.w/(.04f+dot(a,a)), y = fork.energy.w/(.04f+dot(b,b));
    return clamp(x/max(1e-12f,x+y),.01f,.99f);
}
inline bool crosses(float3 p, float3 inverse, float far, float3 centre, float3 radius) {
    const float3 q = (centre-p)*inverse, span = (radius+1e-5f)*abs(inverse), a = q-span, b = q+span;
    return max(0.f,max3(a.x,a.y,a.z))<=min(far,min(b.x,min(b.y,b.z)));
}
inline CoreAir pathAir(float3 p, float3 dir, float far, constant CoreView &view) {
    if (view.room.w>0.f) return coreAerial(p,p+dir*far,view);
    const float fog = exp(-view.horizonAndFog.w*far);
    return {(1.f-fog)*pow(max(view.horizonAndFog.xyz,0.f),2.2f),float3(fog)};
}
// Follow only the boxes the ray enters. Replay each fork at the point that asked,
// even if the ray has since crossed a clear pane. The host limits the tree to 23 levels.
WHOLE inline float3 lampHits(const device CoreLamp *tree, uint draws, float3 origin, float3 p, float3 dir, float far, float run, float chance,
                             bool lens, bool rested, float bulb, constant CoreView &view) {
    if (!draws) return 0.f;
    const float3 inverse = 1.f/select(dir,float3(1e-20f),abs(dir)<1e-20f);
    uint pending[24], count = 0, node = 0;
    float weights[24], share = float(draws);
    float3 sum = 0.f;
    while (true) {
        const CoreLamp l = tree[node];
        if (l.to.w<0.f) {
            const uint next = uint(-l.to.w);
            const float cut = lampCut(l,origin);
            if (crosses(p,inverse,far,l.energy.xyz,l.aim.xyz)) {
                pending[count] = next+1u; weights[count++] = share*(1.f-cut);
            }
            if (crosses(p,inverse,far,l.from.xyz,l.to.xyz)) { node = next; share *= cut; continue; }
        } else if (l.to.w==0.f || (!lens && l.to.w!=bulb)) {
            float cosine = 0.f;
            const float t = lampMet(l,p,dir,cosine);
            if (t>0.f && t<far) {
                const float asks = lampChance(l,(run+t)*(run+t),cosine,share);
                float3 light = lampRadiance(l,dir)*(chance>0.f ? chance/(chance+asks) : 1.f);
                if (!rested) light *= pathAir(p,dir,t,view).through;
                sum += light;
            }
        }
        if (!count) break;
        node = pending[--count]; share = weights[count];
    }
    return sum;
}

// Triangles stand in for round things. Light leaves and reaches the round surface that their corners tell of, or every
// triangle would show where a shadow begins.
inline float3 rounded(const device CoreObject &o, uint triangle, float2 uv, float3 p, float3 face) {
    const uint3 i = triangle*3u+uint3(0u,1u,2u);
    const float w[3] = {1.f-uv.x-uv.y,uv.x,uv.y};
    float3 out = 0.f;
    for (int k=0;k<3;++k) {
        const uint at = o.corners ? o.corners[i[k]] : i[k];
        float3 n = coreNormal(o,at);
        if (dot(n,face)<0.f) n = -n;
        out -= w[k]*min(0.f,dot(p-corePoint(o,at),n))*n;
    }
    return p+out;
}

// One pass over the picture: a path for every pixel. The sums hold light that a body scatters, light that its face mirrors,
// the colours those two were multiplied with, what the surface is like and what comes to the eye without resting anywhere.
kernel void coreWalk(texture2d<float,access::read> own [[texture(0)]], texture2d<float,access::read> where [[texture(1)]],
                     texture2d<float,access::read> colour [[texture(2)]], texture2d<float,access::read> ways [[texture(3)]],
                     texture2d<float,access::read> rounds [[texture(4)]], texture2d<float,access::read> shares [[texture(5)]],
                     texture2d_array<float,access::read_write> sums [[texture(6)]],
#if ASHEN_MATTER
                     texture2d_array<float> pieces [[texture(7)]], texture2d<float> curves [[texture(8)]],
#endif
                     constant CoreView &view [[buffer(1)]], CoreTree placed [[buffer(2)]], const device CoreObject *mesh [[buffer(3)]],
                     constant uint4 &pass [[buffer(0)]], const device CoreLamp *tree [[buffer(5)]], uint2 spot [[thread_position_in_grid]]) {
    CoreQuery search;
    const CoreWorld world = {placed,&search};
    const uint2 pixel = uint2(spot.x,spot.y+pass.w);
    if (pixel.y>=own.get_height()) return;
    const float4 w = where.read(pixel);
    const float4 shown = own.read(pixel);
    float3 lights = shown.rgb, soft = 0.f, shine = 0.f, tint = 0.f, glint = 0.f;      // what the five sums take
    float4 like = 0.f;
    float coarse = 0.f, seen = 0.f, through = 0.f;        // whether it is seen in glass or a mirror
    if (w.w>0.f) {
        const float4 ink = colour.read(pixel), way2 = ways.read(pixel), last = rounds.read(pixel), share = shares.read(pixel);
        float3 p = w.xyz;
        Stop s;
        s.base = ink.rgb*ink.rgb; s.rough = ink.a; s.n = unfolded(way2.xy); s.face = unfolded(way2.zw); s.round = unfolded(last.xy); s.own = 0.f;
        s.metal = share.x; s.clear = share.y; s.mirror = share.z; s.thin = share.w; s.wall = last.z; s.flesh = w.w==2.f; s.water = w.w==.5f;
        Dice dice = {dealt(pixel.x+dealt(pixel.y+0x4d2bu)),pass.x/2u+(pass.x&1u)*((pass.y+1u)/2u),0u};        // each half is even by itself
        float3 way = p-view.eyeAndPlane.xyz;
        float far = length(way);
        way /= max(far,1e-6f);
        const float fine = 2.f/(length(float3(view.camera[0].y,view.camera[1].y,view.camera[2].y))*view.viewportAndFlags.y);
        float spread = fine, cone = fine*far, run = 0.f, total = 0.f, chance = 0.f, into = -1.f;
        float3 origin = p;             // the last place that drew a light
        float bulb = 0.f;             // its own lamp cannot light the bulb
        // `body` and `face` are what the two ways light left the first rough surface still bring. Before there is one, all is in `face`.
        float3 body = 0.f, face = shown.a;
        CoreMet at = {};
        at.type = intersection_type::none;
        bool rested = false, turned = false, lens = true;
        const int glows = int(view.room.z);
        const CoreAir air = pathAir(view.eyeAndPlane.xyz,way,far,view);
        lights = lights*air.through+shown.a*air.light; face *= air.through;
        like = float4(s.n,far); seen = 1.f;
        for (int turn=0;turn<64;++turn) {
            const float3 v = -way;
            const bool behind = dot(s.face,v)<0.f;
            const float2 pick = rolled(dice);
            const float step = max(.00005f,max3(abs(p.x),abs(p.y),abs(p.z))*4e-7f);
            float3 l;
            if (pick.x<s.clear) {
                // Glass. A thin wall lets light go straight on, and a solid bends it at both of its faces.
                float3 n = behind ? -s.n : s.n;
                n = faced(n,v);
                const bool inside = behind && s.wall<=0.f;
                float wide = s.rough*s.rough;
                if (rested) wide = max(wide,.09f);
                const bool sharp = wide<.003f;
                const float3 h = sharp ? n : grain(n,v,wide,rolled(dice));
                const float index = pathIndex(s.water), eta = inside ? index : 1.f/index;
                const float c = saturate(dot(v,h)), back = glassMirrors(c,eta);
                if (inside) { const float3 lost = glassKeeps(s.base,0.f,c,into<0.f ? .006f : total-into); body *= lost; face *= lost; into = total; }
                if (pick.y<back) {
                    lens = lens && sharp;
                    l = reflect(way,h);
                    if (dot(l,n)<=0.f) l = reflect(way,n);
                    turned = true;
                    chance = 0.f;
                } else if (s.wall>0.f) {
                    const float3 lost = glassKeeps(s.base,s.wall,c,0.f);
                    body *= lost; face *= lost;
                    l = way;
                } else {
                    lens = false;
                    l = refract(way,h,eta);
                    if (dot(l,l)<.5f) l = reflect(way,h);
                    else into = inside ? -1.f : total;
                    turned = true;
                    chance = 0.f;
                }
                p += (dot(l,s.face)>0.f ? 1.f : -1.f)*step*s.face;
            } else {
                if (behind) { s.face = -s.face; s.n = -s.n; }
                // From here on it is the round surface that light leaves.
                if (at.type==intersection_type::none) {
                    ray probe;
                    probe.origin = p+20.f*step*s.face; probe.direction = -s.face; probe.min_distance = 0.f; probe.max_distance = 40.f*step;
                    const CoreMet hit = coreMeet(probe,world);
                    if (hit.type!=intersection_type::none) at = hit;
                }
                float3 lifted = p;
                if (at.type!=intersection_type::none) lifted = rounded(mesh[at.geometry_id],at.primitive_id,at.triangle_barycentric_coord,p,s.face);
                s.face = dot(s.round,s.face)<0.f ? -s.round : s.round;
                s.n = faced(s.n,v);
                const float nv = max(dot(s.n,v),1e-3f);
                Sends to;
                const float smooth = s.rough*s.rough;
                to.wide = rested ? max(smooth,.09f) : smooth<.01f ? 0.f : smooth;
                to.thin = s.thin;
                to.face = mix(float3(s.mirror),s.base,s.metal);
                const float2 kept = keeps(sqrt(max(to.wide,smooth)),nv);
                to.more = 1.f+to.face*(1.f/max(.05f,kept.x+kept.y)-1.f);
                const float3 off = min((to.face*kept.x+kept.y)*to.more,1.f);
                to.body = s.base*(1.f-s.metal)*(1.f-min((s.mirror*kept.x+kept.y)*(1.f+s.mirror*(1.f/max(.05f,kept.x+kept.y)-1.f)),1.f));
                float often = brightness(off)/max(1e-6f,brightness(off)+brightness(to.body));
                if (often>0.f && often<1.f) often = clamp(often,.1f,.9f);
                const float2 which = rolled(dice);
                bool polished = false;
                float3 m = s.n, from = lifted;
                if (to.wide==0.f || (s.flesh && !rested)) {
                    // A sharp mirror over a body, or skin: one of the two at a time.
                    polished = which.x<often;
                    if (polished) { face *= 1.f/often; body *= 1.f/often; to.body = 0.f; often = 1.f; }
                    else { face *= 1.f/(1.f-often); body *= 1.f/(1.f-often); to.face = 0.f; to.more = 0.f; often = 0.f; }
                    if (s.flesh && !polished) {
                        // Light enters skin at one place and leaves at another, red the furthest.
                        const float3 deep = float3(.00115f,.00047f,.00027f);
                        const float2 a = rolled(dice), b = rolled(dice);
                        const float d = deep[min(2,int(a.x*3.f))]*(a.y<.25f ? 1.f : 3.f), r = min(-d*log(max(1e-4f,1.f-b.x)),.022f), t = 6.2831853f*b.y, up = max(r,.0015f);
                        const float3 x = brushAxis(s.n), y = cross(s.n,x);
                        float3 share = .25f*exp(-r/deep)/deep+.75f*exp(-r/(3.f*deep))/(3.f*deep);
                        share /= max(dot(share,float3(1.f/3.f)),1e-9f);
                        ray probe;
                        probe.origin = p+(cos(t)*x+sin(t)*y)*r+s.n*up; probe.direction = -s.n; probe.min_distance = 0.f; probe.max_distance = 2.5f*up;
                        const CoreMet hit = coreMeet(probe,world);
                        if (r>.0004f && hit.type!=intersection_type::none) {
                            const device CoreObject &o = mesh[hit.geometry_id];
                            const CoreHit there = coreHit(o,hit.primitive_id,hit.triangle_barycentric_coord);
                            if (o.albedo.w>=0.f && dot(there.normal,s.n)>.2f) {
                                m = s.face = there.normal;
                                from = rounded(o,hit.primitive_id,hit.triangle_barycentric_coord,probe.origin-s.n*hit.distance,m);
                            }
                        }
                        face *= share; body *= share;
                    }
                }
                if (to.wide==0.f && polished) {
                    face *= off; body *= off;
                    l = reflect(way,smooth<.0005f ? s.n : grain(s.n,v,smooth,rolled(dice)));
                    if (dot(l,s.face)<=0.f) l = reflect(way,s.face);
                    chance = 0.f;
                    p += s.face*step;
                    turned = true;
                    run = 0.f;
                } else {
                    lens = false;
                    bulb = turn ? -mesh[at.geometry_id].finish.w : w.w-2.f;
                    p = from+s.face*step;
                    const bool first = !rested;
                    if (first) {
                        tint = face*to.body; glint = face*(to.wide>0.f ? off*(often>0.f ? 1.f : 0.f) : 0.f);
                        coarse = s.rough;
                        through = turned ? 1.f : 0.f;
                        like = float4(m,like.w+(turned ? run : 0.f));
                        rested = true;
                    }
                    const float2 choose = rolled(dice);
                    // The same balance weight for every emitter. Of the local draws, test visibility
                    // for just one, chosen by brightness, and pay back that choice below.
                    for (int ask=0;ask<2;++ask) {
                        float3 toBody = 0.f, toFace = 0.f, dir = 0.f;
                        float away = 20000.f, all = 0.f, one = 0.f, die = choose.x;
                        uint lamp = ~0u, facet = 0u;
                        const uint bulbs = pass.z, surfaces = glows>0 ? 4u : 0u;
                        for (uint i=0;i<(ask ? bulbs+surfaces : 1u);++i) {
                            const float2 u = rolled(dice);
                            float3 d, radiance;
                            float far = 20000.f, asks;
                            uint id = ~0u, tri = 0u;
                            if (!ask) {
                                const float3 beam = sunBeam(p,view);
                                if (!any(beam>0.f)) continue;
                                const float3 sun = view.directionAndPower.xyz, x = brushAxis(sun);
                                const float cap = sunCap(view), h = cap*u.x, t = 2.f*M_PI_F*u.y;
                                d = (1.f-h)*sun+sqrt(h*(2.f-h))*(cos(t)*x+sin(t)*cross(sun,x));
                                asks = 1.f/(2.f*M_PI_F*cap);
                                radiance = beam*(M_PI_F*asks);
                            } else if (i<bulbs) {
                                float share = float(bulbs), at = (float(i)+choose.y)/share;
                                CoreLamp now = tree[0];
                                while (now.to.w<0.f) {
                                    const float cut = lampCut(now,p);
                                    const bool right = at>=cut;
                                    const float keep = right ? 1.f-cut : cut;
                                    at = (right ? at-cut : at)/keep;
                                    share *= keep;
                                    now = tree[uint(-now.to.w)+uint(right)];
                                }
                                if (bulb>0.f && now.to.w==bulb) continue;
                                float3 normal;
                                const float3 delta = lampSkin(now,u,normal)-p;
                                far = length(delta);
                                if (far<=1e-6f) continue;
                                d = delta/far;
                                const float cosine = lampInside(now,p) ? dot(d,normal) : -dot(d,normal);
                                if (cosine<=0.f) continue;
                                asks = lampChance(now,far*far,cosine,share);
                                radiance = lampRadiance(now,d);
                            } else {
                                const float pick = min(.99999994f,(float(i-bulbs)+choose.y)/float(surfaces));
                                uint low = 0u, high = uint(glows)-1u;
                                while (low<high) { const uint k = (low+high)/2u; if (pick<mesh[k].upto) high = k; else low = k+1u; }
                                id = mesh[low].glows;
                                const device CoreObject &o = mesh[id];
                                const float before = low ? mesh[low-1u].upto : 0.f;
                                tri = min(o.triangles-1u,uint((pick-before)/o.finish.w));
                                const float r = sqrt(u.x);
                                const float2 uv = float2(r*(1.f-u.y),r*u.y);
                                const CoreHit g = coreHit(o,tri,uv);
                                const float3 delta = corePoint(o,g.corner.x)*(1.f-r)+corePoint(o,g.corner.y)*uv.x+corePoint(o,g.corner.z)*uv.y-p;
                                far = length(delta);
                                if (far<1e-4f) continue;
                                d = delta/far;
                                asks = float(surfaces)*glowChance(o,g.corner,d,far);
                                const CoreMet there = {intersection_type::triangle,id,tri,far,uv};
                                const float width = cone+spread*far;
                                radiance = o.emission*(1.f-opens(o,there,d,width))*stopAt(o,there,d,p+delta,width,view
#if ASHEN_MATTER
                                    ,pieces,curves
#endif
                                    ).base;
                            }
                            if (dot(d,m)*dot(d,s.face)<=0.f) continue;
                            const Sent g = sends(to,m,v,d,often);
                            const float3 brings = radiance/(M_PI_F*max(1e-12f,asks+g.chance));
                            const float weight = brightness((g.body+g.face)*brings);
                            if (!(weight>0.f)) continue;
                            all += weight;
                            if (die*all<weight) {
                                die = saturate(die*all/weight);
                                toBody = g.body*brings; toFace = g.face*brings;
                                one = weight; dir = d; away = far; lamp = id; facet = tri;
                            } else die = saturate((die*all-weight)/max(1e-12f,all-weight));
                        }
                        if (one<=0.f) continue;
                        const float3 start = p-(dot(dir,s.face)<0.f ? 2.f*step : 0.f)*s.face;
                        const float3 gets = reaches(start,dir,away,world,mesh,lamp,facet)*(all/one);
                        if (first) { soft += face*toBody*gets; shine += face*toFace*gets; }
                        else { soft += body*(toBody+toFace)*gets; shine += face*(toBody+toFace)*gets; }
                    }
                    // Then on, as the surface sends it.
                    const float2 u = rolled(dice);
                    if (which.y<often) {
                        l = reflect(way,grain(m,v,to.wide,u));
                        if (dot(l,m)<=0.f) break;
                        spread += .25f*to.wide;
                    } else {
                        const float3 x = brushAxis(m);
                        const float t = 6.2831853f*u.y, side = rolled(dice).x<to.thin ? -1.f : 1.f;
                        l = side*(m*sqrt(1.f-u.x)+sqrt(u.x)*(cos(t)*x+sin(t)*cross(m,x)));
                        spread = max(spread,.05f);
                    }
                    const Sent g = sends(to,m,v,l,often);
                    if (!(g.chance>1e-9f)) break;
                    chance = g.chance;
                    const float3 a = g.body/(M_PI_F*chance), b = g.face/(M_PI_F*chance);
                    if (first) { body = face*a; face = face*b; } else { body *= a+b; face *= a+b; }
                    // A bump cannot send light through the face it lies on. Never move a draw
                    // to another direction after computing its probability.
                    if (dot(m,l)*dot(l,s.face)<=0.f) break;
                    if (dot(m,l)<0.f) p -= 2.f*step*s.face;
                    origin = from+s.face*step; run = 0.f; turned = true;
                }
                if (turn>2) {
                    const float3 both = max(body,face);
                    const float stay = min(.95f,max3(both.r,both.g,both.b));
                    if (!(stay>0.f) || rolled(dice).x>=stay) break;
                    body /= stay; face /= stay;
                }
            }
            way = l;
            const CoreMet met = meets(p,way,spread,world,mesh,dice,rested,lens);
            const bool found = met.type!=intersection_type::none;
            at = met;
            const float along = found ? met.distance : 20000.f;
            // Straight through panes only the mesh shows. Mirrors also catch highlights from hidden lamps.
            const float3 bulbs = turned ? lampHits(tree,pass.z,origin,p,way,along,run,chance,lens,rested,bulb,view) : float3(0.f);
            soft += body*bulbs; if (rested) shine += face*bulbs; else lights += face*bulbs;
            // The sky already holds the distant air. Cross the same mist and water as coreSky.
            if (!rested && (found || view.sky.y>0.f || view.sky.z>0.f)) {
                const CoreAir more = pathAir(p,way,found ? along : 3000.f,view);
                lights += face*more.light; face *= more.through;
            }
            if (!found) {
                const float3 sky = pathSky(way,view,!rested)+sunDisc(chance>0.f ? origin : p,way,chance,view,!rested);
                soft += body*sky; if (rested) shine += face*sky; else lights += face*sky;
                break;
            }
            run += met.distance; total += met.distance;
            cone += spread*met.distance;
            p += way*met.distance;
            const device CoreObject &o = mesh[met.geometry_id];
            s = stopAt(o,met,way,p,cone,view
#if ASHEN_MATTER
                       ,pieces,curves
#endif
                       );
            float3 light = s.own;
            const CoreHit here = coreHit(o,met.primitive_id,met.triangle_barycentric_coord);
            light += townShine(o,met,here,coreFinish(o,here.corner.x),s.round,view);
            if (o.emission>0.f) {
                const float asks = glows>0 && o.finish.w>0.f ? 4.f*glowChance(o,here.corner,way,run) : 0.f;
                light += s.base*(o.emission*(chance>0.f ? chance/(chance+asks) : 1.f));
            }
            soft += body*light; if (rested) shine += face*light; else lights += face*light;
        }
    }
    // A number that is none would stay for ever.
    if (!all(isfinite(soft+shine+lights))) { soft = 0.f; shine = 0.f; lights = 0.f; }
    const bool begins = pass.x==0u;
    // One path may light its dot by so much and no more, or it stands out as a spark. The longer the exposure, the more it may bring.
    const float most = 1.2f*sqrt(float(pass.y))/view.weather.w;
    soft *= min(1.f,most/max(brightness(soft),1e-6f)); shine *= min(1.f,most/max(brightness(shine),1e-6f));
    const float a = brightness(soft), b = brightness(shine);
    const float even = pass.x&1u ? 0.f : 1.f;                   // half of the paths once more, for coreSettle
    const float4 adds[8] = {float4(soft,a*a),float4(shine,b*b),float4(tint,seen),float4(glint,coarse),like,float4(lights,1.f-rounds.read(pixel).w),float4(soft*even,through),float4(shine*even,0.f)};
    for (uint k=0;k<8;++k) sums.write(begins ? adds[k] : sums.read(pixel,k)+adds[k],pixel,k);
}

// A sky-only subframe has no ray structure. It still contributes to the same exposure.
kernel void coreEmpty(texture2d<float,access::read> sky [[texture(0)]], texture2d_array<float,access::read_write> sums [[texture(6)]],
                      constant uint4 &pass [[buffer(0)]], uint2 spot [[thread_position_in_grid]]) {
    const uint2 p = spot+uint2(0,pass.w);
    if (!pass.x) for (uint k=0;k<8;++k) if (k!=5u) sums.write(float4(0.f),p,k);
    sums.write((pass.x ? sums.read(p,5) : float4(0.f))+float(pass.z)*float4(sky.read(p).rgb,1.f),p,5);
}

// For a changing mesh the ray tree uses exactly the world points that the vertex shader draws.
kernel void coreStride(const device CoreObject *mesh [[buffer(0)]], constant uint &index [[buffer(1)]],
                       device packed_float3 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = corePoint(mesh[index],i);
}

// What noise is left is taken out of the light alone. The colours come back afterwards, so no texture is lost. The paths are
// kept as two halves, and each tells which places the other may share light with, so that no noise judges itself. First
// light is told apart from its colour, then places ever further off that lie on the same face and are as bright as chance
// allows share theirs, and at last all is put together. The longer the exposure, the less there is to share.
kernel void coreSettle(texture2d_array<float,access::read> from [[texture(0)]], texture2d_array<float,access::write> to [[texture(1)]],
                       texture2d<float,access::write> image [[texture(2)]], texture2d<float,access::write> stands [[texture(3)]],
                       texture2d_array<float,access::read> sums [[texture(4)]], constant uint4 &pass [[buffer(0)]], uint2 spot [[thread_position_in_grid]]) {
    const uint2 p = spot+uint2(0,pass.w);
    const float n = float(pass.x), one = ceil(.5f*n), other = n-one;
    const int2 end = int2(sums.get_width(),sums.get_height())-1;
    const float4 tint = sums.read(p,2)/n, glint = sums.read(p,3)/n;
    const float3 inks[2] = {max(tint.rgb,.02f*brightness(tint.rgb)+1e-6f),max(glint.rgb,.02f*brightness(glint.rgb)+1e-6f)};
    const float much[2] = {brightness(tint.rgb),brightness(glint.rgb)};
    if (pass.y==0u) {
        for (uint k=0;k<2;++k) {
            const float4 all = sums.read(p,k), half_ = sums.read(p,k+6u);
            const float mean = brightness(all.rgb)/n, variance = max(0.f,all.w/n-mean*mean);
            for (uint h=0;h<2;++h) {
                const float count = h ? other : one;
                const float off = sqrt(variance/count)/max(much[k],1e-5f);
                const float3 light = (h ? all.rgb-half_.rgb : half_.rgb)/count;
                // A negative deviation means there was no ink to measure this light by.
                to.write(much[k]>1e-5f ? min(float4(light/inks[k],off),60000.f) : float4(0,0,0,-1),p,k+2u*h);
            }
        }
        return;
    }
    if (pass.y==7u) {
        const float4 light = sums.read(p,5)/n;
        float3 out = light.rgb;
        for (uint k=0;k<2;++k)
            // Where a colour is too dark to divide by, what was measured stays.
            out += much[k]>1e-5f ? ((one*from.read(p,k).rgb+other*from.read(p,k+2u).rgb)/n)*inks[k] : sums.read(p,k).rgb/n;
        image.write(float4(clamp(out,0.f,65000.f),saturate(light.a)),p);
        stands.write(float4(0.f,0.f,0.f,tint.w),p);             // where something stands, for the meter
        return;
    }
    const float4 here = sums.read(p,4)/n;
    float4 now[4];
    for (uint k=0;k<4;++k) now[k] = from.read(p,k);
    if (here.w<=0.f) { for (uint k=0;k<4;++k) to.write(now[k],p,k); return; }
    const float3 facing = normalize(here.xyz+1e-9f);
    const float via = sums.read(p,6).w/n;                            // how much of it is seen in glass or a mirror
    float2 slope = 0.f;
    // A dot that holds two surfaces is like neither. It may share with whatever is right beside it.
    float mixed = smoothstep(.1f,.25f,1.f-length(here.xyz));
    for (int a=0;a<2;++a) {
        const int2 step = a ? int2(0,1) : int2(1,0);
        const float x = sums.read(uint2(min(int2(p)+step,end)),4).w/n-here.w, y = here.w-sums.read(uint2(max(int2(p)-step,0)),4).w/n;
        slope[a] = abs(x)<abs(y) ? x : y;
        mixed = max(mixed,smoothstep(.4f,.8f,abs(x-y)/(abs(x)+abs(y)+1e-9f))*smoothstep(.002f,.008f,abs(slope[a])/here.w));
    }
    mixed *= pass.y<3u ? 1.f : 0.f;
    float4 spread = 0.f, bright;                                 // of the four, how far off by chance and how bright
    float4 mass = 0.f;
    const int stride = 1<<(pass.y-1u);
    for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
        const uint2 q = uint2(clamp(int2(p)+int2(x,y),0,end));
        const float w = (x ? .5f : 1.f)*(y ? .5f : 1.f);
        for (uint k=0;k<4;++k) {
            const float off = from.read(q,k).w;
            if (off>=0.f) { spread[k] += w*off*off; mass[k] += w; }
        }
    }
    spread /= max(mass,1e-6f);
    for (uint k=0;k<4;++k) bright[k] = brightness(now[k].rgb);
    // The smoother it is, the less of its shine it shares, and the less its face may turn.
    const float coarse = glint.w/max(tint.w,1e-3f), wide = mix(.7f,40.f,smoothstep(.08f,.5f,coarse)), strict = clamp(12.f/(coarse*coarse*coarse*coarse+1e-4f),64.f,4000.f);
    float4 sum[4] = {float4(0.f),float4(0.f),float4(0.f),float4(0.f)}, all = 0.f;
    const float tap[3] = {1.f,.6666667f,.1666667f};
    for (int y=-2;y<=2;++y) for (int x=-2;x<=2;++x) {
        const int2 d = int2(x,y)*stride, q = int2(p)+d;
        if (any(q<0) || any(q>end)) continue;
        const float4 there = sums.read(uint2(q),4)/n;
        if (there.w<=0.f) continue;
        const float2 t = float2(there.w,sums.read(uint2(q),6).w/n);
        const float off = abs(t.x-here.w-dot(slope,float2(d)))/((.004f+.1f*via)*here.w+.6f*length(slope*float2(d)))*(1.f-.95f*mixed)+8.f*abs(t.y-via);
        const float same = tap[abs(x)]*tap[abs(y)]*exp(-off), turned = saturate(dot(facing,normalize(there.xyz+1e-9f)));
        const float2 w = same*pow(turned,float2(64.f,strict)*(1.f-.9f*max(via,mixed)))*float2(1.f,exp(-length_squared(float2(d))/(2.f*wide*wide)));
        float4 a[4], far;
        for (uint k=0;k<4;++k) { a[k] = from.read(uint2(q),k); far[k] = brightness(a[k].rgb)-bright[k]; far[k] = far[k]*far[k]/(4.f*(spread[k]+a[k].w*a[k].w)+1e-9f); }
        // What is likely by one half is let in for the other.
        const float4 share = w.xyxy*exp(-far.zwxy)*float2(a[0].w>=0.f,a[1].w>=0.f).xyxy;
        for (uint k=0;k<4;++k) sum[k] += float4(a[k].rgb*share[k],a[k].w*a[k].w*share[k]*share[k]);
        all += share;
    }
    for (uint k=0;k<4;++k)
        to.write(now[k].w>=0.f && all[k]>0.f ? float4(sum[k].rgb/all[k],sqrt(sum[k].w)/all[k]) : now[k],p,k);
}
#endif
#endif
