// The sculptor. A thing is a list of strokes on a distance field, cut into blocks that are as
// fine as the strokes inside them. Every vertex is slid onto the true surface.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <memory>
#include <simd/simd.h>
#include <array>
#include <unordered_map>
#include <vector>
#pragma clang fp contract(fast) reassociate(on)

typedef simd_float3 V;

struct ClayStroke {
    int32_t mode, shape, group, other, start, count, sharp, tint;
    float blend, amount, width, detail;   // softness, how far a swell moves the surface, its falloff, cell size it needs
    float m[12];                          // rows of the way into the stroke's own frame
    float a[8];
    float look[6];                        // colour, finish and kind
    float noise[4];                       // size of the grain along each axis, and its kind
    float reach;                          // no point of the shape is further from its origin
};

namespace {
enum { ADD, CUT, KEEP, SWELL, ROUGH, PAINT };
enum { BALL, LIMB, BLOCK, LOFT, PLATE, WRAP, PLANE, WEB };
struct Use { int i, from, to; };                                        // a stroke, and the stretch of its path that matters here
struct Tape { std::vector<std::vector<Use>> of; bool sure = false; };         // sure: a distance inside never says deeper than it is, so nothing thin is taken for solid
struct Scene {
    const ClayStroke *s; int count; const float *data; int groups;
};

inline float clamp1(float x) { return std::min(1.f, std::max(0.f, x)); }
inline float soft(float x) { x = clamp1(x); return x*x*(3-2*x); }
inline float mixf(float a, float b, float t) { return a+(b-a)*t; }
inline float join(float a, float b, float k) {
    if (k <= 0) return std::min(a, b);
    float h = std::max(k-fabsf(a-b), 0.f)/k;
    return std::min(a, b)-h*h*k*.25f;
}
inline float hash(int x, int y, int z) {
    uint32_t h = uint32_t(x)*374761393u+uint32_t(y)*668265263u+uint32_t(z)*2147483647u;
    h = (h^(h>>13))*1274126177u;
    return ((h^(h>>16))&0xffffff)/8388607.5f-1.f;
}
float grain(V p) {
    int a = floorf(p.x), b = floorf(p.y), c = floorf(p.z);
    V f = p-V{float(a), float(b), float(c)}; f = f*f*f*(f*(f*6-15)+10);
    auto h = [&](int i, int j, int k) { return hash(a+i, b+j, c+k); };
    return mixf(mixf(mixf(h(0,0,0), h(1,0,0), f.x), mixf(h(0,1,0), h(1,1,0), f.x), f.y),
                mixf(mixf(h(0,0,1), h(1,0,1), f.x), mixf(h(0,1,1), h(1,1,1), f.x), f.y), f.z);
}

// Rounded plates with grooves between them, such as scales, cobbles or cracked mud.
float plates(V p) {
    int a = floorf(p.x), b = floorf(p.y), c = floorf(p.z); float one = 9, two = 9;
    for (int k = -1; k < 2; ++k) for (int j = -1; j < 2; ++j) for (int i = -1; i < 2; ++i) {
        int x = a+i, y = b+j, z = c+k; V q = V{x+.5f+.36f*hash(x, y, z), y+.5f+.36f*hash(x+91, y, z), z+.5f+.36f*hash(x, y+57, z)}-p; float d = simd_length(q); if (d < one) { two = one; one = d; } else if (d < two) two = d; }
    float e = std::min(1.f, (two-one)*2.6f); return 2*e*(2-e)-1-.35f*one;
}

float field(const Scene &c, const Tape &t, int group, V p, float *look);

// Distance to a stroke's own shape. gain is how strong the stroke is at this point.
inline float shape(const Scene &c, const Tape &t, const Use &use, V p, float &gain) {
    const ClayStroke &s = c.s[use.i];
    V q = {s.m[0]*p.x+s.m[1]*p.y+s.m[2]*p.z+s.m[3], s.m[4]*p.x+s.m[5]*p.y+s.m[6]*p.z+s.m[7],
           s.m[8]*p.x+s.m[9]*p.y+s.m[10]*p.z+s.m[11]};
    const float *a = s.a, *d = c.data+s.start;
    gain = 1;
    switch (s.shape) {
    case BALL: {
        V r = {a[0], a[1], a[2]}, e = q/r; float k = simd_length(e), g = simd_length(e/r);
        if (t.sure && k < 1) return (k-1)*simd_reduce_min(r);
        return k < 1e-4f ? -simd_reduce_min(r) : k*(k-1)/std::max(g, 1e-6f);
    }
    case LIMB: {                                                         // a path of circles, x y z radius strength
        V z = {a[0], a[1], a[2]}; q /= z;
        float best = 1e18f, u = 0; V way = {0, 0, 1}; int seg = use.from;
        if (s.count == 1) { V e = q-V{d[0], d[1], d[2]}; best = simd_length(e)-d[3]; way = e; gain = d[4]; }
        else {
            for (int i = use.from; i < use.to; ++i) {
                const float *w = d+5*i; V o = {w[0], w[1], w[2]}, l = V{w[5], w[6], w[7]}-o, e = q-o;
                float k = clamp1(simd_dot(e, l)/std::max(simd_dot(l, l), 1e-12f)); e -= l*k;
                float v = simd_dot(e, e);                                // by its middle line, or a path that widens would jump
                if (v < best) { best = v; way = e; seg = i; u = k; }
            }
            const float *w = d+5*seg; best = sqrtf(best)-mixf(w[3], w[8], u); gain = mixf(w[4], w[9], u);
            if (a[4] > 0 && s.count > 2) {                                // the same place on a curve with no corners, so no facet shows
                float t = seg+u, x[4], v[3], z[3];
                for (int turn = 0;; ++turn) {
                    int i = std::min(s.count-2, std::max(0, int(t))); float k = t-i, w1 = 1-k; const float *p1 = d+5*i, *p2 = p1+5;
                    for (int j = 0; j < 4; ++j) {
                        float p0 = i ? p1[j-5] : j == 3 ? p2[j] : 2*p1[j]-p2[j], p3 = i+2 < s.count ? p2[j+5] : j == 3 ? p1[j] : 2*p2[j]-p1[j];   // a radius settles towards its ends
                        x[j] = (w1*w1*w1*p0+(3*k*k*k-6*k*k+4)*p1[j]+(-3*k*k*k+3*k*k+3*k+1)*p2[j]+k*k*k*p3)/6;
                        if (j < 3) v[j] = (-w1*w1*p0+(3*k*k-4*k)*p1[j]+(-3*k*k+2*k+1)*p2[j]+k*k*p3)*.5f, z[j] = w1*p0+(3*k-2)*p1[j]+(1-3*k)*p2[j]+k*p3;
                    }
                    if (turn == 3) break;
                    V e = q-V{x[0], x[1], x[2]}, V1 = {v[0], v[1], v[2]}; float l = simd_dot(V1, V1);
                    t = std::min(float(s.count-1), std::max(0.f, t+std::min(.6f, std::max(-.6f, simd_dot(e, V1)/std::max(l-simd_dot(e, V{z[0], z[1], z[2]}), .35f*l+1e-12f)))));
                }
                way = q-V{x[0], x[1], x[2]}; best = simd_length(way)-x[3];
            }
        }
        if (a[3] > 0) return best;                                       // evenly scaled
        if (t.sure && best < 0) return best*simd_reduce_min(z);
        float n = simd_length(way); return n < 1e-6f ? best*simd_reduce_min(z) : best/simd_length(way/n/z);
    }
    case BLOCK: {
        float r = a[3]; V e = simd_abs(q)-V{a[0], a[1], a[2]}+r, o = simd_max(e, V{0, 0, 0});
        return simd_length(o)+std::min(std::max(e.x, std::max(e.y, e.z)), 0.f)-r;
    }
    case LOFT: {                                                         // rows of half width, front, back, middle, squareness
        const int n = s.count; float lo = a[0], hi = a[1], z = std::min(hi, std::max(lo, q.z));
        float u = (z-lo)/(hi-lo)*(n-1); int i = std::min(n-2, std::max(0, int(u))); u -= i;
        float v[5], w[5], per = (n-1)/(hi-lo);
        const float *p1 = d+5*i, *p2 = p1+5, *p0 = i ? p1-5 : p1, *p3 = i < n-2 ? p2+5 : p2;
        for (int j = 0; j < 5; ++j) {
            const float a0 = i ? p0[j] : 2*p1[j]-p2[j], a3 = i < n-2 ? p3[j] : 2*p2[j]-p1[j], w1 = 1-u;
            v[j] = (w1*w1*w1*a0+(3*u*u*u-6*u*u+4)*p1[j]+(-3*u*u*u+3*u*u+3*u+1)*p2[j]+u*u*u*a3)/6;
            w[j] = (-w1*w1*a0+(3*u*u-4*u)*p1[j]+(-3*u*u+2*u+1)*p2[j]+u*u*a3)*.5f*per;
        }
        float W = std::max(v[0], 1e-3f), D = std::max((v[2]-v[1])*.5f, 1e-3f), mid = (v[1]+v[2])*.5f, e = v[4];
        float x = q.x-v[3], y = q.y-mid, X = fabsf(x)/W, Y = fabsf(y)/D;
        float Xe = powf(X+1e-6f, e), Ye = powf(Y+1e-6f, e), r = powf(Xe+Ye, 1/e), k = r/std::max(Xe+Ye, 1e-9f);
        float gx = k*Xe/(X+1e-6f)/W, gy = k*Ye/(Y+1e-6f)/D;
        float gz = -k*(Xe*w[0]/W+Ye*(w[2]-w[1])*.5f/D)-gx*(x < 0 ? -w[3] : w[3])-gy*(y < 0 ? -1 : 1)*(w[1]+w[2])*.5f;
        float side = (r-1)/std::max(sqrtf(gx*gx+gy*gy+gz*gz), .75f/std::max(W, D));
        side = std::max(side, t.sure ? std::min(r-1, 0.f)*std::min(W, D) : -std::min(W, D));
        return -join(-side, -(fabsf(q.z-(lo+hi)*.5f)-(hi-lo)*.5f), a[2]);
    }
    case PLATE: {                                                        // a closed outline, given a thickness
        if (a[2] != 0) { float R = 1/a[2], r = R-q.z, t = atan2f(q.x, R < 0 ? -r : r); t -= 6.2831853f*rintf((t-a[3])/6.2831853f); q = {t*fabsf(R), q.y, R < 0 ? R+sqrtf(q.x*q.x+r*r) : R-sqrtf(q.x*q.x+r*r)}; }
        float e = 1e18f; bool in = false; const int n = s.count;
        for (int i = 0, j = n-1; i < n; j = i++) {
            float ax = d[2*i], ay = d[2*i+1], ex = d[2*j]-ax, ey = d[2*j+1]-ay, wx = q.x-ax, wy = q.y-ay;
            float u = clamp1((wx*ex+wy*ey)/std::max(ex*ex+ey*ey, 1e-12f)), fx = wx-ex*u, fy = wy-ey*u;
            e = std::min(e, fx*fx+fy*fy);
            if ((ay > q.y) != (d[2*j+1] > q.y) && q.x < ex*(q.y-ay)/ey+ax) in = !in;
        }
        e = in ? -sqrtf(e) : sqrtf(e); float h = fabsf(q.z)-a[0], r = a[1];
        float u = std::max(e+r, 0.f), v = std::max(h+r, 0.f);
        return sqrtf(u*u+v*v)+std::min(std::max(e, h)+r, 0.f)-r;
    }
    case WEB: {                                                          // a skin stretched over a net of points, x y z and how far its cell reaches
        const int w = int(a[1]); float best = 1e18f;
        auto side = [&](V A, V B, V C) {
            V ab = B-A, ac = C-A, n = simd_cross(ab, ac), ap = q-A; float m = simd_dot(n, n), e = 1e18f;
            if (m > 1e-14f) { float u = simd_dot(simd_cross(ap, ac), n)/m, v = simd_dot(simd_cross(ab, ap), n)/m; if (u >= 0 && v >= 0 && u+v <= 1) { float k = simd_dot(ap, n); return k*k/m; } }
            auto edge = [&](V P, V D) { V x = q-P; float l = simd_dot(D, D); x -= D*(l > 1e-14f ? clamp1(simd_dot(x, D)/l) : 0.f); e = std::min(e, simd_dot(x, x)); };
            edge(A, ab); edge(A, ac); edge(B, C-B); return e; };
        for (int j = use.from; j < use.to; ++j) for (int i = 0; i+1 < w; ++i) {
            const float *A = d+4*(j*w+i), *B = A+4, *C = A+4*w, *D = C+4; V o = {A[0], A[1], A[2]}; float near = simd_length(q-o)-A[3]; if (near > 0 && near*near > best) continue;
            V x = {B[0], B[1], B[2]}, y = {C[0], C[1], C[2]}, z = {D[0], D[1], D[2]}; best = std::min(best, std::min(side(o, x, y), side(x, z, y)));
        }
        return sqrtf(best)-a[0];
    }
    case WRAP: return field(c, t, s.other, p, nullptr)-a[0];
    default: return q.z;
    }
}

// A mirrored keep whose two sides lie apart is one stroke: what is inside either of them stays.
inline bool paired(const ClayStroke &s) { return s.mode == KEEP && s.sharp; }
inline float either(const Scene &c, const Tape &t, const Use &use, V p, float &gain) {
    float v = shape(c, t, use, p, gain), other; return paired(c.s[use.i]) ? std::min(v, shape(c, t, use, V{-p.x, p.y, p.z}, other)) : v;
}

float field(const Scene &c, const Tape &t, int group, V p, float *look) {
    float d = 1e3f;
    for (const Use &use : t.of[group]) {
        const ClayStroke &s = c.s[use.i]; float gain; float v = either(c, t, use, p, gain);
        switch (s.mode) {
        case ADD:
            if (look && s.shape == WRAP && s.tint == 2) {                // a group sculpted alone brings its own colours
                float own[6]; memcpy(own, s.look, sizeof own); field(c, t, s.other, p, own); float u = s.blend > 0 ? clamp1(.5f+.5f*(d-v)/s.blend) : d > v;
                for (int k = 0; k < 6; ++k) look[k] = k < 5 ? mixf(look[k], own[k], u) : u > .5f ? own[k] : look[k];
            } else
            if (look && s.tint) { float u = s.blend > 0 ? clamp1(.5f+.5f*(d-v)/s.blend) : d > v; for (int k = 0; k < 6; ++k) look[k] = k < 5 ? mixf(look[k], s.look[k], u) : u > .5f ? s.look[k] : look[k]; }
            d = join(d, v, s.blend); break;
        case CUT:
            if (look && s.tint) { float u = s.blend > 0 ? clamp1(.5f-.5f*(d+v)/s.blend) : -v > d; for (int k = 0; k < 6; ++k) look[k] = k < 5 ? mixf(look[k], s.look[k], u) : u > .5f ? s.look[k] : look[k]; }
            d = -join(-d, v, s.blend); break;
        case KEEP: d = -join(-d, -v, s.blend); break;
        case SWELL: {
            float x = std::max(v, 0.f)/s.width; if (x >= 1) break;
            d -= s.amount*gain*(s.sharp ? (1-x)*(1-x) : (1-x*x)*(1-x*x)); break;
        }
        case ROUGH: {
            float x = std::max(v, 0.f)/s.width; if (x >= 1) break;
            V q = {s.m[0]*p.x+s.m[1]*p.y+s.m[2]*p.z, s.m[4]*p.x+s.m[5]*p.y+s.m[6]*p.z, s.m[8]*p.x+s.m[9]*p.y+s.m[10]*p.z};
            q = q/V{s.noise[0], s.noise[1], s.noise[2]}+s.a[7];
            float n = s.noise[3] > 2.5f ? plates(q) : s.noise[3] > 1.5f ? .6f*grain(q)+.27f*grain(q*2.03f+7.1f)+.13f*grain(q*4.1f+3.3f) : grain(q);
            if (s.noise[3] > .5f && s.noise[3] < 1.5f) { V w = q+V{.5f, .5f, .5f}*grain(q*.6f+11.f); n = 1-fabsf(grain(w))*2.4f; n = .7f*n+.3f*(1-fabsf(grain(w*2.1f+5.f))*2.4f); }
            d -= s.amount*gain*n*(1-x*x)*(1-x*x); break;
        }
        default:
            if (look) { float u = gain*s.amount*soft(.5f-v/s.width); for (int k = 0; k < 6; ++k) look[k] = k < 5 ? mixf(look[k], s.look[k], u) : u > .5f && s.look[5] <= 0 ? s.look[k] : look[k]; }
        }
    }
    return d;
}

const float SLACK = 1.35f;

// How far a point is from one stretch of a path's middle line, in the path's own measure.
inline float middle(const Scene &c, const ClayStroke &s, V p, int i) {
    V q = {s.m[0]*p.x+s.m[1]*p.y+s.m[2]*p.z+s.m[3], s.m[4]*p.x+s.m[5]*p.y+s.m[6]*p.z+s.m[7], s.m[8]*p.x+s.m[9]*p.y+s.m[10]*p.z+s.m[11]};
    q /= V{s.a[0], s.a[1], s.a[2]}; const float *w = c.data+s.start+5*i; V o = {w[0], w[1], w[2]}, l = V{w[5], w[6], w[7]}-o, e = q-o;
    return simd_length(e-l*clamp1(simd_dot(e, l)/std::max(simd_dot(l, l), 1e-12f)));
}

// The strokes that can matter within r of a point, and the finest cell any of them asks for there.
// Only the surface has to come out right. Going back from the last stroke, `out` and `in` are how far
// from it the field still counts: a soft join also feels what lies beyond its own shape.
void prune(const Scene &c, const Tape &from, Tape &to, int group, V p, float r, float out, float in, float &cell, bool top) {
    const float near = r*SLACK; const auto &list = from.of[group]; auto &keep = to.of[group]; keep.clear();
    for (size_t k = list.size(); k--;) {
        Use use = list[k]; const ClayStroke &s = c.s[use.i]; float g; const float v = either(c, from, use, p, g), b = 1.25f*s.blend;
        if (s.mode == ADD) { if (v-near >= out+b) continue; }
        else if (s.mode == CUT) { if (v-near >= in+b) continue; }
        else if (s.mode == KEEP) { if (-v-near >= in+b) continue; }
        else if (v-near >= s.width) continue;
        if (s.shape == WRAP) prune(c, from, to, s.other, p, r, fabsf(s.a[0])+std::max(out, in)+b, fabsf(s.a[0])+std::max(out, in)+b, cell, top);
        if (s.mode == ADD) out = std::max(out, std::min(out+b, v+near+s.blend));
        else if (s.mode == CUT) in = std::max(in, std::min(in+b, v+near+s.blend));
        else if (s.mode == KEEP) in = std::max(in, std::min(in+b, -v+near+s.blend));
        else if (s.mode != PAINT) { float e = fabsf(s.amount)*1.2f; out += e; in += e; }
        if (s.shape == LIMB && use.to-use.from > 2 && !paired(s)) {                    // only the stretch of a path that can be the nearest one
            float far[512]; int n = std::min(512, use.to-use.from), lo = -1, hi = 0; float best = 1e9f;
            for (int j = 0; j < n; ++j) { far[j] = middle(c, s, p, use.from+j); best = std::min(best, far[j]); }
            for (int j = 0; j < n; ++j) if (far[j] <= best+2*near/simd_reduce_min(V{s.a[0], s.a[1], s.a[2]})) { if (lo < 0) lo = j; hi = j+1; }
            if (use.to-use.from <= 512) use = {use.i, use.from+lo, use.from+hi};
        }
        if (s.shape == WEB && use.to-use.from > 1 && !paired(s)) {                     // only the rows of a net that can be the nearest ones
            V q = {s.m[0]*p.x+s.m[1]*p.y+s.m[2]*p.z+s.m[3], s.m[4]*p.x+s.m[5]*p.y+s.m[6]*p.z+s.m[7], s.m[8]*p.x+s.m[9]*p.y+s.m[10]*p.z+s.m[11]}; const int w = int(s.a[1]); int lo = -1, hi = 0; float best = 1e9f, low[512]; const int n = std::min(512, use.to-use.from);
            for (int j = 0; j < n; ++j) { low[j] = 1e9f; for (int i = 0; i+1 < w; ++i) { const float *a = c.data+s.start+4*((use.from+j)*w+i); float e = simd_length(q-V{a[0], a[1], a[2]}); best = std::min(best, e); low[j] = std::min(low[j], e-a[3]); } }
            for (int j = 0; j < n; ++j) if (low[j] <= best+2*near) { if (lo < 0) lo = j; hi = j+1; }
            if (use.to-use.from <= 512) use = {use.i, use.from+lo, use.from+hi};
        }
        keep.push_back(use);
        // Edges that only paint need fine cells along the edge, everything else over its whole skin.
        if (top && (s.mode == PAINT ? fabsf(v) < near+s.width : s.mode == SWELL || s.mode == ROUGH ? true : fabsf(v) < near+s.blend)) cell = std::min(cell, s.detail);
    }
    std::reverse(keep.begin(), keep.end());
}

template <class F> void each(size_t n, const F &fn) { dispatch_apply_f(n, DISPATCH_APPLY_AUTO, (void *)&fn, [](void *c, size_t i) { (*(const F *)c)(i); }); }

Tape whole(const Scene &c) {
    Tape t; t.of.resize(c.groups);
    for (int i = 0; i < c.count; ++i) t.of[c.s[i].group].push_back({i, 0, c.s[i].shape == WEB ? c.s[i].count/std::max(2, int(c.s[i].a[1]))-1 : c.s[i].count-1});
    return t;
}

struct Leaf { int level, x, y, z; Tape tape; std::vector<float> d; };
inline uint64_t key(int l, int x, int y, int z) { return uint64_t(l)<<60|uint64_t(x&0xfffff)<<40|uint64_t(y&0xfffff)<<20|uint64_t(z&0xfffff); }
struct Piece { std::vector<float> p, n, look, d; std::vector<int> of; std::vector<uint32_t> id; };
std::vector<Piece> made;
}

// Whether one sheet is enough for a cell: its corners inside hang together along its edges, and so do those outside.
bool simple(int sign) {
    static const std::array<bool, 256> known = [] { std::array<bool, 256> out; for (int s = 0; s < 256; ++s) { bool ok = true;
        for (int side : {s, ~s&255}) if (side) { int seen = side&-side; for (int r = 0; r < 8; ++r) for (int a = 0; a < 8; ++a) if (seen>>a&1) for (int e = 1; e < 8; e <<= 1) seen |= (1<<(a^e))&side; ok &= seen == side; }
        out[s] = ok; } return out; }();
    return known[sign];
}

extern "C" {
// Mesh one group inside a box. cells[0] is the coarsest cell and cells[1] the finest. Returns vertex and corner counts.
void ashen_clay(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *base,
                const float *box, const float *cells, int64_t *sizes) {
    Scene c = {strokes, count, data, groups}; const Tape all = whole(c);
    const int B = 8; const float big = cells[0]*B; V lo = {box[0], box[1], box[2]};
    int n[3]; for (int k = 0; k < 3; ++k) n[k] = std::max(1, int(ceilf((box[3+k]-box[k])/big)));
    // Down from the coarsest blocks. A block stops when its cells are as fine as its strokes need.
    std::vector<Leaf> now((size_t)n[0]*n[1]*n[2]), done;
    for (size_t i = 0; i < now.size(); ++i) now[i] = {0, int(i%n[0]), int(i/n[0]%n[1]), int(i/n[0]/n[1]), all, {}};
    for (int level = 0; !now.empty() && level < 12; ++level) {
        std::vector<Tape> own(now.size()); std::vector<char> what(now.size());
        const float h = cells[0]/(1<<level), size = h*B;
        each(now.size(), [&](size_t i) {
            Leaf &b = now[i]; V p = lo+(V{float(b.x), float(b.y), float(b.z)}+.5f)*size; float r = size*.8661f, cell = cells[0];
            own[i].of.resize(groups); own[i].sure = b.tape.sure = true; prune(c, b.tape, own[i], group, p, r+h, 0, 0, cell, true);
            float d = field(c, own[i], group, p, nullptr);
            if (fabsf(d) > (r+h*1.8f)*SLACK) return;
            own[i].sure = false; what[i] = std::max(cell, cells[1]) < h*.75f ? 2 : 1;
            if (what[i] == 2) return;
            const int C = B+1, step[3] = {1, C, C*C}; V o = lo+V{float(b.x), float(b.y), float(b.z)}*size;
            auto at = [&](const Tape &t, float x, float y, float z) { return field(c, t, group, o+V{x, y, z}*h, nullptr); };
            auto lattice = [&](const Tape &t) { std::vector<float> d(C*C*C); for (int z = 0, k = 0; z < C; ++z) for (int y = 0; y < C; ++y) for (int x = 0; x < C; ++x, ++k) d[k] = at(t, x, y, z); return d; };
            b.d = lattice(own[i]);
            // What a cut leaves can be thinner than any stroke, so the form without its texture must be simple in every cell:
            // nothing hidden between two corners that agree, and no more than one side of it passing through.
            if (h*.5f >= cells[1]*.75f) {
                Tape form = own[i]; bool rough = false; for (auto &g : form.of) g.erase(std::remove_if(g.begin(), g.end(), [&](const Use &u) { rough |= c.s[u.i].mode == ROUGH; return c.s[u.i].mode == ROUGH; }), g.end());
                const std::vector<float> d = rough ? lattice(form) : b.d;      // paint does not move the surface
                for (int z = 0, k = 0; z < C; ++z) for (int y = 0; y < C; ++y) for (int x = 0; x < C; ++x, ++k) {
                    if (x < B && y < B && z < B) { int sign = 0; for (int e = 0; e < 8; ++e) sign |= (d[k+(e&1)+C*(e>>1&1)+C*C*(e>>2)] < 0)<<e; if (!simple(sign)) { what[i] = 2; b.d.clear(); return; } }
                    for (int a = 0; a < 3; ++a) {
                        float q[3] = {float(x), float(y), float(z)}; if (q[a] == B) continue; float p0 = d[k], p1 = d[k+step[a]], u = fabsf(p0), w = fabsf(p1);
                        if ((p0 < 0) != (p1 < 0) || u+w > h*.98f) continue;
                        q[a] += .5f+.5f*(u-w)/h; if ((at(form, q[0], q[1], q[2]) < 0) != (p0 < 0)) { what[i] = 2; b.d.clear(); return; }
                    }
                }
            }
            bool in = false, over = false; for (float v : b.d) (v < 0 ? in : over) = true;
            if (!in || !over) b.d.clear();
        });
        std::vector<Leaf> next;
        for (size_t i = 0; i < now.size(); ++i) {
            Leaf &b = now[i];
            if (what[i] == 1) done.push_back({level, b.x, b.y, b.z, std::move(own[i]), std::move(b.d)});
            if (what[i] == 2) for (int k = 0; k < 8; ++k) next.push_back({level+1, 2*b.x+(k&1), 2*b.y+(k>>1&1), 2*b.z+(k>>2), own[i], {}});
        }
        now = std::move(next);
    }
    std::unordered_map<uint64_t, int> here; here.reserve(done.size()*2); for (size_t i = 0; i < done.size(); ++i) here[key(done[i].level, done[i].x, done[i].y, done[i].z)] = int(i);
    made.assign(done.size(), {}); const int C = B+1; const float *skin = base;
    auto width = [&](const Leaf &b) { return cells[0]/(1<<b.level); };
    auto corner = [&](const Leaf &b, int x, int y, int z) { return lo+V{float(b.x*B+x), float(b.y*B+y), float(b.z*B+z)}*width(b); };
    // One point for a cell, slid from where its edges are cut onto the surface itself.
    auto place = [&](const Leaf &b, Piece &out, V p) {
        const float h = width(b); V first = p; auto f = [&](V p) { return field(c, b.tape, group, p, nullptr); };
        auto slope = [&](V p, float e) { V g = {0, 0, 0}; static const V T[4] = {{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}}; for (V t : T) g += t*f(p+t*e); return g/(4*e); };
        for (int r = 0; r < 2; ++r) {
            V g = slope(p, h*.25f); float l = std::max(simd_length(g), .2f);
            p -= g/l*std::min(.5f*h, std::max(-.5f*h, f(p)/l));
            V off = p-first; float e = simd_length(off); if (e > .87f*h) p = first+off*(.87f*h/e);
        }
        V g = slope(p, h*.35f); g /= std::max(simd_length(g), 1e-9f);
        float look[6]; memcpy(look, skin, sizeof look); field(c, b.tape, group, p, look);
        for (int k = 0; k < 3; ++k) { out.p.push_back(p[k]); out.n.push_back(g[k]); }
        out.look.insert(out.look.end(), look, look+6); return int(out.p.size()/3)-1;
    };
    each(done.size(), [&](size_t i) {
        Leaf &b = done[i]; Piece &out = made[i]; const float h = width(b); std::vector<float> d = std::move(b.d); if (d.empty()) return;
        out.of.assign(B*B*B, -1);
        for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
            float q[8]; int inside = 0; for (int e = 0; e < 8; ++e) { q[e] = d[x+(e&1)+C*(y+(e>>1&1)+C*(z+(e>>2)))]; inside += q[e] < 0; }
            if (inside == 0 || inside == 8) continue;
            V m = {0, 0, 0}; int cuts = 0;
            for (int a = 0; a < 8; ++a) for (int e = 0; e < 3; ++e) { int w = a|1<<e; if (w == a || (q[a] < 0) == (q[w] < 0)) continue;
                V v = {float(a&1), float(a>>1&1), float(a>>2)}; v[e] += q[a]/(q[a]-q[w]); m += v; ++cuts; }
            out.of[x+B*(y+B*z)] = place(b, out, corner(b, x, y, z)+m/cuts*h);
        }
        out.d = std::move(d);
    });
    // Every cut edge joins the four cells round it, whatever their sizes, so blocks share their points and the skin is whole.
    // The finest cell at an edge speaks for it. Where a coarser cell saw no cut of its own it is given a point.
    struct Spot { int leaf, cell; };
    auto cell = [&](const Leaf &b, int x, int y, int z) {               // the cell that fills a place on b's own lattice, or leaf -1 for a finer one
        int X = b.x*B+x, Y = b.y*B+y, Z = b.z*B+z; if (X < 0 || Y < 0 || Z < 0) return Spot{-1, 0};
        for (int l = b.level; l >= 0; --l, X >>= 1, Y >>= 1, Z >>= 1) { auto w = here.find(key(l, X/B, Y/B, Z/B)); if (w != here.end()) return Spot{w->second, X%B+B*(Y%B+B*(Z%B))}; }
        return Spot{-1, 0};
    };
    auto edges = [&](size_t i, auto &&tell) {
        const Leaf &b = done[i]; const std::vector<float> &d = made[i].d; if (d.empty()) return;
        for (int z = 0; z < C; ++z) for (int y = 0; y < C; ++y) for (int x = 0; x < C; ++x) for (int a = 0; a < 3; ++a) {
            int e[3] = {x, y, z}; if (e[a] == B) continue; float d0 = d[x+C*(y+C*z)]; ++e[a]; float d1 = d[e[0]+C*(e[1]+C*e[2])]; if ((d0 < 0) == (d1 < 0)) continue;
            int u[3] = {0, 0, 0}, v[3] = {0, 0, 0}; u[(a+1)%3] = 1; v[(a+2)%3] = 1; Spot q[4]; bool mine = true, speaks = false;
            for (int k = 0; k < 4 && mine; ++k) { int U = k == 0 || k == 3, W = k < 2; q[k] = cell(b, x-u[0]*U-v[0]*W, y-u[1]*U-v[1]*W, z-u[2]*U-v[2]*W);
                if (q[k].leaf < 0) mine = false; else if (!speaks && done[q[k].leaf].level == b.level) { speaks = true; mine = q[k].leaf == int(i); } }
            if (!mine) continue;
            V at = corner(b, x, y, z); at[a] += width(b)*d0/(d0-d1); tell(q, at, d0 >= 0);
        }
    };
    std::vector<std::vector<std::pair<Spot, V>>> bare(done.size());
    each(done.size(), [&](size_t i) { edges(i, [&](Spot *q, V at, bool) { for (int k = 0; k < 4; ++k) { const Piece &m = made[q[k].leaf]; if (m.of.empty() || m.of[q[k].cell] < 0) bare[i].push_back({q[k], at}); } }); });
    for (auto &w : bare) for (auto &r : w) { Piece &m = made[r.first.leaf]; if (m.of.empty()) m.of.assign(B*B*B, -1); if (m.of[r.first.cell] < 0) m.of[r.first.cell] = place(done[r.first.leaf], m, r.second); }
    std::vector<uint32_t> start(done.size()+1); for (size_t i = 0; i < done.size(); ++i) start[i+1] = start[i]+uint32_t(made[i].p.size()/3);
    each(done.size(), [&](size_t i) { Piece &out = made[i]; edges(i, [&](Spot *q, V, bool turn) {
        uint32_t v[4]; V P[4]; for (int k = 0; k < 4; ++k) { const Spot s = q[turn && k&1 ? 4-k : k]; const Piece &m = made[s.leaf]; int j = m.of[s.cell]; v[k] = start[s.leaf]+j; P[k] = {m.p[3*j], m.p[3*j+1], m.p[3*j+2]}; }
        bool other = simd_distance_squared(P[0], P[2]) > simd_distance_squared(P[1], P[3]);            // the shorter diagonal
        static const int T[2][6] = {{0,1,2,0,2,3}, {1,2,3,1,3,0}};
        for (int t = 0; t < 6; t += 3) { uint32_t a = v[T[other][t]], b = v[T[other][t+1]], c = v[T[other][t+2]]; if (a != b && b != c && a != c) { out.id.push_back(a); out.id.push_back(b); out.id.push_back(c); } }
    }); });
    sizes[0] = sizes[1] = 0; for (auto &m : made) { sizes[0] += m.p.size()/3; sizes[1] += m.id.size(); }
}

void ashen_clay_take(float *p, float *n, float *look, uint32_t *id) {
    std::vector<size_t> v(made.size()+1), e(made.size()+1);
    for (size_t i = 0; i < made.size(); ++i) v[i+1] = v[i]+made[i].p.size()/3, e[i+1] = e[i]+made[i].id.size();
    each(made.size(), [&](size_t i) { const Piece &m = made[i];
        if (!m.p.empty()) memcpy(p+3*v[i], m.p.data(), m.p.size()*4); memcpy(n+3*v[i], m.n.data(), m.n.size()*4); memcpy(look+6*v[i], m.look.data(), m.look.size()*4);
        if (!m.id.empty()) memcpy(id+e[i], m.id.data(), m.id.size()*4); });
    made.clear(); made.shrink_to_fit();
}

// Distance from points to a group, less than nothing inside. With a reach, points that lie together share
// the few strokes near them: right up to that far from the surface, and no less than that beyond it.
void ashen_clay_field(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *p, int64_t n, float reach, float *d) {
    Scene c = {strokes, count, data, groups}; const Tape all = whole(c); Tape sure = all; sure.sure = true; const int64_t K = 512;
    auto at = [&](int64_t i) { return V{p[3*i], p[3*i+1], p[3*i+2]}; };
    if (reach <= 0 || n < 64) { each((n+K-1)/K, [&](size_t j) { for (int64_t i = j*K; i < std::min(n, int64_t(j+1)*K); ++i) d[i] = field(c, all, group, at(i), nullptr); }); return; }
    std::vector<std::pair<uint64_t, uint32_t>> order(n); const float cell = std::max(reach, 1e-3f);
    each((n+K-1)/K, [&](size_t j) { for (int64_t i = j*K; i < std::min(n, int64_t(j+1)*K); ++i) { V q = at(i)/cell; order[i] = {key(0, int(floorf(q.x))+(1<<19), int(floorf(q.y))+(1<<19), int(floorf(q.z))+(1<<19)), uint32_t(i)}; } });
    std::sort(order.begin(), order.end());
    std::vector<int64_t> start; for (int64_t i = 0; i < n; ++i) if (!i || order[i].first != order[i-1].first) start.push_back(i); start.push_back(n);
    each(start.size()-1, [&](size_t j) {
        V lo = at(order[start[j]].second), hi = lo; for (int64_t i = start[j]; i < start[j+1]; ++i) { V q = at(order[i].second); lo = simd_min(lo, q); hi = simd_max(hi, q); }
        Tape own; own.of.resize(groups); float none = 1; const bool few = start[j+1]-start[j] < 4;
        if (!few) prune(c, sure, own, group, (lo+hi)*.5f, simd_length(hi-lo)*.5f, reach, reach, none, false);
        for (int64_t i = start[j]; i < start[j+1]; ++i) d[order[i].second] = field(c, few ? all : own, group, at(order[i].second), nullptr); });
}

// Let a sheet hang on a body. The body is a grid of distances. Links hold lengths, softly where they give,
// and points that are held stay where they were cut.
void ashen_clay_wear(float *xyz, int64_t n, const uint32_t *link, const float *rest, const float *give, int64_t m, const float *hold,
                     const float *grid, const int *dims, const float *corner, float cell, float gap, float grip, float seconds, int steps) {
    std::vector<uint64_t> used(n, 0); std::vector<std::vector<uint32_t>> color(64);
    for (int64_t i = 0; i < m; ++i) { uint64_t &a = used[link[2*i]], &b = used[link[2*i+1]]; int c = std::min(63, __builtin_ctzll(~(a|b)|(1ull<<63))); a |= 1ull<<c; b |= 1ull<<c; color[c].push_back(uint32_t(i)); }
    std::vector<V> p(n), v(n, V{}), old(n); for (int64_t i = 0; i < n; ++i) p[i] = {xyz[3*i], xyz[3*i+1], xyz[3*i+2]};
    const V lo = {corner[0], corner[1], corner[2]}; const float h = seconds/steps, soft = 1/(h*h); const int64_t K = 1024;
    auto far = [&](V q, V &g) {
        V u = (q-lo)/cell; int i[3]; float t[3]; for (int k = 0; k < 3; ++k) { float w = std::clamp(u[k], 0.f, dims[k]-1.001f); i[k] = int(w); t[k] = w-i[k]; }
        const float *a = grid+(int64_t(i[2])*dims[1]+i[1])*dims[0]+i[0]; const int64_t X = 1, Y = dims[0], Z = int64_t(dims[0])*dims[1];
        auto L = [](float a, float b, float t) { return a+(b-a)*t; };
        float c00 = L(a[0], a[X], t[0]), c10 = L(a[Y], a[Y+X], t[0]), c01 = L(a[Z], a[Z+X], t[0]), c11 = L(a[Z+Y], a[Z+Y+X], t[0]);
        g = {L(L(a[X]-a[0], a[Y+X]-a[Y], t[1]), L(a[Z+X]-a[Z], a[Z+Y+X]-a[Z+Y], t[1]), t[2]), L(c10-c00, c11-c01, t[2]), L(c01, c11, t[1])-L(c00, c10, t[1])};
        return L(L(c00, c10, t[1]), L(c01, c11, t[1]), t[2]); };
    for (int s = 0; s < steps; ++s) {
        each((n+K-1)/K, [&](size_t j) { for (int64_t i = j*K; i < std::min(n, int64_t(j+1)*K); ++i) { old[i] = p[i]; if (hold[i] > 0) { v[i] = v[i]*.997f+V{0, 0, -330.f*h}; float q = simd_length(v[i]); if (q > 160) v[i] *= 160/q; p[i] += v[i]*h*hold[i]; } } });
        for (auto &c : color) if (c.size()) each((c.size()+K-1)/K, [&](size_t j) { for (size_t e = j*K; e < std::min(size_t(c.size()), size_t((j+1)*K)); ++e) {
            const uint32_t i = c[e], a = link[2*i], b = link[2*i+1]; const float w = hold[a]+hold[b]; if (w <= 0) continue;
            V d = p[b]-p[a]; float l = simd_length(d); if (l < 1e-6f) continue; d *= (l-rest[i])/l/(w+give[i]*soft); p[a] += d*hold[a]; p[b] -= d*hold[b]; } });
        each((n+K-1)/K, [&](size_t j) { for (int64_t i = j*K; i < std::min(n, int64_t(j+1)*K); ++i) if (hold[i] > 0) {
            V g; float d = far(p[i], g); if (d < gap) { float l = simd_length(g); if (l > 1e-5f) { g /= l; float up = std::min(float(gap-d), .5f*cell); p[i] += g*up; V slip = p[i]-old[i]; slip -= g*simd_dot(slip, g); float q = simd_length(slip); if (q > 1e-7f) p[i] -= slip*std::min(1.f, float(grip*up/q+.02f)); } }
            v[i] = (p[i]-old[i])/h; } });
    }
    for (int64_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) xyz[3*i+k] = p[i][k];
}
}
