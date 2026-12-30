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
    float noise[4];                       // size of the grain along each axis, and its kind. Of an add, cut or keep the first says how it meets what is there
    float reach;                          // no point of the shape is further from its origin
};

namespace {
enum { ADD, CUT, KEEP, SWELL, ROUGH, PAINT, HOLLOW };
enum { BALL, LIMB, BLOCK, LOFT, PLATE, WRAP, PLANE, WEB, TURNED, RAIL };
enum { MELT, BEVEL, ROUND, SEAM, BEAD };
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
// Two surfaces cross in a line, and how far a point is from both says how far it is from that line. So whatever runs along an
// edge, a flat, a round, a gap or a weld, needs nobody to find the edge first and cannot come apart where three of them meet.
inline float meet(float a, float b, float k, int how) {
    if (how == MELT || k <= 0) return join(a, b, k);
    const float d = std::min(a, b);
    if (how == BEVEL) return std::min(d, (a+b-k)*.67f);                   // a little less than the true distance, so it never says more
    if (how == ROUND) { float u = std::max(k-a, 0.f), v = std::max(k-b, 0.f); return std::max(k, d)-sqrtf(u*u+v*v); }
    const float off = (sqrtf(a*a+b*b)-k)*.7f; return how == SEAM ? std::max(d, -off) : std::min(d, off);
}
inline int how(const ClayStroke &s) { return s.mode <= KEEP ? int(s.noise[0]) : MELT; }
inline int turned(int how) { return how == SEAM ? BEAD : how == BEAD ? SEAM : how; }       // what is taken away meets the air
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

// How far a point of a drawing is from an outline, less than nothing inside. With half a thickness it is an open line that thick.
// What lies on an axis is no edge of a thing turned round it.
inline float drawn(const float *d, int n, float half, float x, float y, bool axis) {
    float e = 1e18f; bool in = false; const bool open = half > 0;
    for (int i = open ? 1 : 0, j = open ? 0 : n-1; i < n; j = i++) {
        const float ax = d[2*i], ay = d[2*i+1], ex = d[2*j]-ax, ey = d[2*j+1]-ay, wx = x-ax, wy = y-ay;
        if (!open && (ay > y) != (d[2*j+1] > y) && x < ex*(y-ay)/ey+ax) in = !in;
        if (axis && !open && ax < 1e-5f && d[2*j] < 1e-5f) continue;
        const float u = clamp1((wx*ex+wy*ey)/std::max(ex*ex+ey*ey, 1e-12f)), fx = wx-ex*u, fy = wy-ey*u; e = std::min(e, fx*fx+fy*fy);
    }
    e = sqrtf(e); return open ? e-half : in ? -e : e;
}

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
    case TURNED: return drawn(d, s.count, a[0], sqrtf(q.x*q.x+q.y*q.y), q.z, true);
    case RAIL: {                                                         // stretches of 20: where one begins, its way, what is across at either end, the planes it is cut by, and whether it ends there
        const float *o = d+20*s.count; const int n = int(a[1]); float best = 1e18f;
        for (int i = use.from; i < use.to; ++i) {
            const float *w = d+20*i; V e = q-V{w[0], w[1], w[2]}, l = {w[3], w[4], w[5]};
            const V way = simd_normalize(l), cut = {w[12], w[13], w[14]}, next = {w[15], w[16], w[17]}; const float from = -simd_dot(e, cut), to = simd_dot(e-l, next), past = std::max(from, to), beside = simd_length(e-way*simd_dot(e, way))-a[2];
            if (beside > best || (past > 0 && past > best)) continue;                // it cannot be nearer than either
            const float a0 = -from/simd_dot(way, cut), a1 = -to/simd_dot(way, next);
            const V s0 = {w[6], w[7], w[8]}, s1 = {w[9], w[10], w[11]}, side = simd_normalize(s0+(s1-s0)*(a0 <= 0 ? 0.f : a1 <= 0 ? 1.f : a0/(a0+a1))); const float x = simd_dot(e, side), y = simd_dot(e, simd_cross(side, way));
            float v = drawn(o, n, a[0], x, y, false);
            if (past > 0) v = sqrtf(past*past+std::max(v, 0.f)*std::max(v, 0.f)); else { if (w[18] > 0) v = std::max(v, from); if (w[19] > 0) v = std::max(v, to); }
            best = std::min(best, v);
        }
        return best;
    }
    default: return q.z;
    }
}

// A mirrored keep whose two sides lie apart is one stroke: what is inside either of them stays.
inline bool paired(const ClayStroke &s) { return s.mode == KEEP && s.sharp; }
inline float either(const Scene &c, const Tape &t, const Use &use, V p, float &gain) {
    float v = shape(c, t, use, p, gain), other; return paired(c.s[use.i]) ? std::min(v, shape(c, t, use, V{-p.x, p.y, p.z}, other)) : v;
}

// A material from 32 on brings its own colour, so where one ends the tint does not melt into what lies beside it.
inline void tinge(float *look, const float *to, float u) { if (look[5] != to[5] && std::max(look[5], to[5]) >= 32) u = u > .5f; for (int k = 0; k < 6; ++k) look[k] = k < 5 ? mixf(look[k], to[k], u) : u > .5f ? to[k] : look[k]; }

float field(const Scene &c, const Tape &t, int group, V p, float *look) {
    float d = 1e3f, plain[6]; bool tinted = false; if (look) memcpy(plain, look, sizeof plain);      // plain: the look without any stroke's own
    for (const Use &use : t.of[group]) {
        const ClayStroke &s = c.s[use.i]; float gain; float v = either(c, t, use, p, gain); const int by = how(s); const float melt = by ? 0 : s.blend;
        switch (s.mode) {
        case ADD:
            if (look && s.shape == WRAP && s.tint == 2) {                // a group sculpted alone brings its own colours
                float own[6]; memcpy(own, s.look, sizeof own); field(c, t, s.other, p, own); tinge(look, own, melt > 0 ? clamp1(.5f+.5f*(d-v)/melt) : d > v); tinted = true;
            } else
            if (look && (s.tint || tinted)) { tinge(look, s.tint ? s.look : plain, melt > 0 ? clamp1(.5f+.5f*(d-v)/melt) : d > v); tinted = true; }
            d = meet(d, v, s.blend, by); break;
        case CUT:
            if (look && s.tint) { tinge(look, s.look, melt > 0 ? clamp1(.5f-.5f*(d+v)/melt) : -v > d); tinted = true; }
            d = -meet(-d, v, s.blend, turned(by)); break;
        case KEEP:
            if (look && s.tint) { tinge(look, s.look, melt > 0 ? clamp1(.5f-.5f*(d-v)/melt) : v > d); tinted = true; }
            d = -meet(-d, -v, s.blend, turned(by)); break;
        case HOLLOW:                                                     // all there is so far keeps only a wall
            if (look && s.tint && d < -.5f*s.amount) { tinge(look, s.look, 1); tinted = true; }
            if (t.sure && d < 0) {                                       // how far the inside of the wall is at least, from what is really there and how much that overstates
                Tape plain = t; plain.sure = false; auto &g = plain.of[group]; g.resize(size_t(&use-t.of[group].data())); const float deep = field(c, plain, group, p, nullptr);
                d = -deep > s.amount ? std::max(0.f, -d-s.amount) : std::max(d, (-deep-s.amount)/std::max(1.f, deep/d)); break;
            }
            d = std::max(d, -d-s.amount); break;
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
            if (look) for (float *w : {look, plain}) { float u = gain*s.amount*soft(.5f-v/s.width);
                if (s.tint == 3 && std::max(s.look[5], w[5]) >= 32) { for (int k = 0; k < 3; ++k) w[k] = mixf(w[k], s.look[k], clamp1(u)); continue; }      // a colour alone lies on any material and leaves it what it is
                if (s.look[5] >= 32 || (w[5] >= 32 && s.look[5] != w[5])) u = u > .5f; for (int k = 0; k < 6; ++k) w[k] = k < 5 ? mixf(w[k], s.look[k], u) : u > .5f && (s.look[5] <= 0 || s.look[5] >= 32 || w[5] >= 32) ? s.look[k] : w[k]; }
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
        if (s.mode == HOLLOW) { in += s.amount; if (top) cell = std::min(cell, s.detail); keep.push_back(use); continue; }
        if (how(s)) { if ((s.mode == KEEP ? -v : v)-near >= std::max(out, in)+b) continue; out += b; in += b; }      // what runs along an edge needs both sides of it
        else if (s.mode == ADD) { if (v-near >= out+b) continue; }
        else if (s.mode == CUT) { if (v-near >= in+b) continue; }
        else if (s.mode == KEEP) { if (-v-near >= in+b) continue; }
        else if (v-near >= s.width) continue;
        if (s.shape == WRAP) prune(c, from, to, s.other, p, r, fabsf(s.a[0])+std::max(out, in)+b, fabsf(s.a[0])+std::max(out, in)+b, cell, top);
        if (how(s)) {}
        else if (s.mode == ADD) out = std::max(out, std::min(out+b, v+near+s.blend));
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
        if (s.shape == RAIL && use.to-use.from > 1 && !paired(s)) {                    // only the stretches of a rail that can be the nearest ones
            V q = {s.m[0]*p.x+s.m[1]*p.y+s.m[2]*p.z+s.m[3], s.m[4]*p.x+s.m[5]*p.y+s.m[6]*p.z+s.m[7], s.m[8]*p.x+s.m[9]*p.y+s.m[10]*p.z+s.m[11]}; int lo = use.to, hi = use.from;
            for (int i = use.from; i < use.to; ++i) {
                const float *w = c.data+s.start+20*i; const V e = q-V{w[0], w[1], w[2]}, l = {w[3], w[4], w[5]}, way = simd_normalize(l); const float past = std::max(-simd_dot(e, V{w[12], w[13], w[14]}), simd_dot(e-l, V{w[15], w[16], w[17]}));
                if (std::max(past > 0 ? past : -1e9f, simd_length(e-way*simd_dot(e, way))-s.a[2]) <= v+2*near) { lo = std::min(lo, i); hi = i+1; }
            }
            if (lo < hi) use = {use.i, lo, hi};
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
    for (int i = 0; i < c.count; ++i) t.of[c.s[i].group].push_back({i, 0, c.s[i].shape == WEB ? c.s[i].count/std::max(2, int(c.s[i].a[1]))-1 : c.s[i].count-(c.s[i].shape != RAIL)});
    return t;
}

struct Leaf { int level, x, y, z; Tape tape; std::vector<float> d; };
// Whether what is made here has edges to keep: something turned, a rail, a wall or a stroke that says how it meets the rest.
bool edged(const Scene &c, const Tape &t) { for (auto &g : t.of) for (const Use &u : g) { const ClayStroke &s = c.s[u.i]; if (how(s) || s.shape == TURNED || s.shape == RAIL || s.mode == HOLLOW) return true; } return false; }
inline uint64_t key(int l, int x, int y, int z) { return uint64_t(l)<<60|uint64_t(x&0xfffff)<<40|uint64_t(y&0xfffff)<<20|uint64_t(z&0xfffff); }
struct Piece { std::vector<float> p, n, look, d; std::vector<char> edge; std::vector<int> of; std::vector<uint32_t> id; };
thread_local std::vector<Piece> mesh;        // of whoever asked, until ashen_clay_take fetches it. The loops of a call run elsewhere, so they go by `made`
}

// Whether one sheet is enough for a cell: its corners inside hang together along its edges, and so do those outside.
bool simple(int sign) {
    static const std::array<bool, 256> known = [] { std::array<bool, 256> out; for (int s = 0; s < 256; ++s) { bool ok = true;
        for (int side : {s, ~s&255}) if (side) { int seen = side&-side; for (int r = 0; r < 8; ++r) for (int a = 0; a < 8; ++a) if (seen>>a&1) for (int e = 1; e < 8; e <<= 1) seen |= (1<<(a^e))&side; ok &= seen == side; }
        out[s] = ok; } return out; }();
    return known[sign];
}

extern "C" {
// All stitches on one joint or patch of skin read the same frame.
void ashen_stitches(int count, const int *take, const int *bone, const float *offset, const float *out,
                    const float *spin, const double *at, double *p, float *n) {
    #pragma clang fp contract(off) reassociate(off)
    for (int i = 0; i < count; ++i) {
        int k = take[i], b = bone[k];
        const float *x = offset+3*k, *y = out+3*k;
        for (int j = 0; j < 3; ++j) {
            const float *r = spin+9*b+3*j;
            p[3*i+j] = (r[0]*x[0]+r[1]*x[1]+r[2]*x[2])+at[3*b+j];
            n[3*i+j] = r[0]*y[0]+r[1]*y[1]+r[2]*y[2];
        }
    }
}

// Accumulate the area normals in face order without expanding the vertices.
void ashen_pose_normals(int count, const double *p, int triangles, const int *t, double *n) {
    #pragma clang fp contract(off) reassociate(off)
    for (int i = 0; i < triangles; ++i, t += 3) {
        const double *a = p+3*t[0], *b = p+3*t[1], *c = p+3*t[2];
        double x = b[0]-a[0], y = b[1]-a[1], z = b[2]-a[2], u = c[0]-a[0], v = c[1]-a[1], w = c[2]-a[2];
        for (int j = 0; j < 3; ++j) {
            double *r = n+3*t[j];
            r[0] += y*w-z*v; r[1] += z*u-x*w; r[2] += x*v-y*u;
        }
    }
    for (int i = 0; i < count; ++i, n += 3) {
        double length = std::max(1e-12, std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]));
        for (int j = 0; j < 3; ++j) n[j] /= length;
    }
}

// Mesh one group inside a box. cells[0] is the coarsest cell and cells[1] the finest. sizes[0] says how many blocks there is room for.
// Returns vertex and corner counts, or -1 for more blocks than that.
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
            // A small rounding on a large thing gets fine cells where it bends, and the rest stays coarse.
            float bends = 1e9f; for (auto &g : own[i].of) for (const Use &u : g) if (const ClayStroke &s = c.s[u.i]; s.mode <= KEEP && (s.shape == BLOCK || s.shape == TURNED || s.shape == RAIL)) bends = std::min(bends, s.a[6]);
            if (std::max(bends, cells[1]) < h*.75f) for (int z = 0; z < B; ++z) for (int y = 0; y < B; ++y) for (int x = 0; x < B; ++x) {
                const int k = x+C*(y+C*z); int in = 0; float sum = 0; for (int e = 0; e < 8; ++e) { const float v = b.d[k+(e&1)+C*(e>>1&1)+C*C*(e>>2)]; in += v < 0; sum += v; }
                if (in && in < 8 && fabsf(sum/8-at(own[i], x+.5f, y+.5f, z+.5f)) > .03f*h) { what[i] = 2; b.d.clear(); return; }
            }
            bool in = false, over = false; for (float v : b.d) (v < 0 ? in : over) = true;
            if (!in || !over) b.d.clear();
        });
        size_t full = 0, leaves = done.size(), children = 0;
        for (const Leaf &b : done) full += !b.d.empty();
        for (size_t i = 0; i < now.size(); ++i) {
            if (what[i] == 1) { ++leaves; full += !now[i].d.empty(); }
            if (what[i] == 2) children += 8;
        }
        if (int64_t(full+(leaves+children)/8) > sizes[0]) { sizes[0] = -1; return; }      // empty blocks weigh little
        std::vector<Leaf> next; next.reserve(children);
        for (size_t i = 0; i < now.size(); ++i) {
            Leaf &b = now[i];
            if (what[i] == 1) done.push_back({level, b.x, b.y, b.z, std::move(own[i]), std::move(b.d)});
            if (what[i] == 2) for (int k = 0; k < 8; ++k) next.push_back({level+1, 2*b.x+(k&1), 2*b.y+(k>>1&1), 2*b.z+(k>>2), own[i], {}});
        }
        now = std::move(next);
    }
    std::unordered_map<uint64_t, int> here; here.reserve(done.size()*2); for (size_t i = 0; i < done.size(); ++i) here[key(done[i].level, done[i].x, done[i].y, done[i].z)] = int(i);
    auto &made = mesh; made.assign(done.size(), {}); const int C = B+1; const float *skin = base;
    auto width = [&](const Leaf &b) { return cells[0]/(1<<b.level); };
    auto corner = [&](const Leaf &b, int x, int y, int z) { return lo+V{float(b.x*B+x), float(b.y*B+y), float(b.z*B+z)}*width(b); };
    // One point for a cell, slid from where its edges are cut onto the surface itself.
    auto place = [&](const Leaf &b, Piece &out, V p, V at) {                  // at: the low corner of the cell
        const float h = width(b); V first = p; auto f = [&](V p) { return field(c, b.tape, group, p, nullptr); };
        auto slope = [&](V p, float e) { V g = {0, 0, 0}; static const V T[4] = {{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}}; for (V t : T) g += t*f(p+t*e); return g/(4*e); };
        for (int r = 0; r < 2; ++r) {
            V g = slope(p, h*.25f); float l = std::max(simd_length(g), .2f);
            p -= g/l*std::min(.5f*h, std::max(-.5f*h, f(p)/l));
            V off = p-first; float e = simd_length(off); if (e > .87f*h) p = first+off*(.87f*h/e);
        }
        bool on = false; const bool keen = edged(c, b.tape);
        if (keen) {                                          // a point beside a sharp edge goes onto it, where the sheets on its sides meet, or the edge would be a saw
            const V mid = at+.5f*h; float bend = -8*f(mid); for (int k = 0; k < 8; ++k) bend += f(at+V{float(k&1), float(k>>1&1), float(k>>2)}*h);
            if (fabsf(bend) > .03f*h) {
                float A[3][3] = {}, B[3] = {}; V sum = {0, 0, 0}, ways[27], spots[27]; float apart = 1; int n = 0;
                for (int k = 0; k < 27; ++k) {
                    V q = at+V{k%3*.5f, k/3%3*.5f, k/9*.5f}*h, g;
                    for (int r = 0; r < 3; ++r) { g = slope(q, h*.04f); const float l = std::max(simd_length(g), .2f); q -= g/l*std::min(h, std::max(-h, f(q)/l)); }
                    if (simd_reduce_max(simd_abs(q-mid)) > .52f*h || fabsf(f(q)) > .02f*h) continue;         // only what runs through this cell
                    g = slope(q, h*.04f); const float l = simd_length(g); if (l < .5f) continue;
                    ways[n] = g/l; spots[n] = q; sum += q; for (int i = 0; i < n; ++i) apart = std::min(apart, simd_dot(ways[i], ways[n])); ++n;
                }
                if (n > 2 && apart < .97f) {
                    const V m = sum/float(n);
                    for (int k = 0; k < n; ++k) { const V g = ways[k]; const float e = simd_dot(g, spots[k]-m); for (int i = 0; i < 3; ++i) { B[i] += g[i]*e; for (int j = 0; j < 3; ++j) A[i][j] += g[i]*g[j]; } }
                    for (int i = 0; i < 3; ++i) A[i][i] += .01f*n;
                    const V a = {A[0][0], A[1][0], A[2][0]}, b_ = {A[0][1], A[1][1], A[2][1]}, d = {A[0][2], A[1][2], A[2][2]}, w = {B[0], B[1], B[2]}; const float det = simd_dot(a, simd_cross(b_, d));
                    if (fabsf(det) > 1e-9f) { const V to = m+V{simd_dot(w, simd_cross(b_, d)), simd_dot(a, simd_cross(w, d)), simd_dot(a, simd_cross(b_, w))}/det; if (simd_reduce_max(simd_abs(to-mid)) < .6f*h && fabsf(f(to)) < .1f*h) { p = to; on = apart < .95f; } }
                }
            }
        }
        V g = slope(p, h*(keen ? .04f : .35f)); g /= std::max(simd_length(g), 1e-9f);
        float look[6]; memcpy(look, skin, sizeof look); field(c, b.tape, group, p, look);
        for (int k = 0; k < 3; ++k) { out.p.push_back(p[k]); out.n.push_back(g[k]); }
        out.look.insert(out.look.end(), look, look+6); out.edge.push_back(on); return int(out.p.size()/3)-1;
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
            out.of[x+B*(y+B*z)] = place(b, out, corner(b, x, y, z)+m/cuts*h, corner(b, x, y, z));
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
    for (auto &w : bare) for (auto &r : w) { Piece &m = made[r.first.leaf]; if (m.of.empty()) m.of.assign(B*B*B, -1); if (m.of[r.first.cell] < 0) { const int k = r.first.cell; const Leaf &b = done[r.first.leaf]; m.of[k] = place(b, m, r.second, corner(b, k%B, k/B%B, k/B/B)); } }
    std::vector<uint32_t> start(done.size()+1); for (size_t i = 0; i < done.size(); ++i) start[i+1] = start[i]+uint32_t(made[i].p.size()/3);
    each(done.size(), [&](size_t i) { Piece &out = made[i]; edges(i, [&](Spot *q, V, bool turn) {
        uint32_t v[4]; V P[4]; bool on[4]; for (int k = 0; k < 4; ++k) { const Spot s = q[turn && k&1 ? 4-k : k]; const Piece &m = made[s.leaf]; int j = m.of[s.cell]; v[k] = start[s.leaf]+j; on[k] = m.edge[j]; P[k] = {m.p[3*j], m.p[3*j+1], m.p[3*j+2]}; }
        bool other = simd_distance_squared(P[0], P[2]) > simd_distance_squared(P[1], P[3]);            // the shorter diagonal, or the one that runs along an edge
        if ((on[0] && on[2]) != (on[1] && on[3])) other = on[1] && on[3];
        static const int T[2][6] = {{0,1,2,0,2,3}, {1,2,3,1,3,0}};
        for (int t = 0; t < 6; t += 3) { uint32_t a = v[T[other][t]], b = v[T[other][t+1]], c = v[T[other][t+2]]; if (a != b && b != c && a != c) { out.id.push_back(a); out.id.push_back(b); out.id.push_back(c); } }
    }); });
    sizes[0] = sizes[1] = 0; for (auto &m : made) { sizes[0] += m.p.size()/3; sizes[1] += m.id.size(); }
}

void ashen_clay_take(float *p, float *n, float *look, uint32_t *id) {
    auto &made = mesh; std::vector<size_t> v(made.size()+1), e(made.size()+1);
    for (size_t i = 0; i < made.size(); ++i) v[i+1] = v[i]+made[i].p.size()/3, e[i+1] = e[i]+made[i].id.size();
    each(made.size(), [&](size_t i) { const Piece &m = made[i];
        if (!m.p.empty()) memcpy(p+3*v[i], m.p.data(), m.p.size()*4); memcpy(n+3*v[i], m.n.data(), m.n.size()*4); memcpy(look+6*v[i], m.look.data(), m.look.size()*4);
        if (!m.id.empty()) memcpy(id+e[i], m.id.data(), m.id.size()*4); });
    made.clear(); made.shrink_to_fit();
}

// Distance from points to a group, less than nothing inside. One point of a figure takes as long as starting on it, so a dozen are spread too. With a reach, points that lie together share
// the few strokes near them: right up to that far from the surface, and no less than that beyond it.
void ashen_clay_field(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *p, int64_t n, float reach, float *d) {
    Scene c = {strokes, count, data, groups}; const Tape all = whole(c); Tape sure = all; sure.sure = true; const int64_t K = 512;
    auto at = [&](int64_t i) { return V{p[3*i], p[3*i+1], p[3*i+2]}; };
    if (reach <= 0 || n < 64) { const int64_t few = std::clamp(n/256, int64_t(1), K); each((n+few-1)/few, [&](size_t j) { for (int64_t i = j*few; i < std::min(n, int64_t(j+1)*few); ++i) d[i] = field(c, all, group, at(i), nullptr); }); return; }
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
    const V lo = {corner[0], corner[1], corner[2]}; const float h = seconds/steps, soft = 1/(h*h); const int64_t K = 4096;      // a handful of nanoseconds each, and all wait for all after every colour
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

// How far the hold of a bone runs through flesh. What crosses from a cell to the next is what both let through of the
// difference between them, and nothing crosses at the end of a row. numpy's order of adding, so its very numbers.
void ashen_clay_spread(float *w, const float *flow, const int64_t *dims, int rounds) {
    const int64_t n = dims[0]*dims[1]*dims[2], step[3] = {dims[1]*dims[2], dims[2], 1}; std::vector<float> gate[3], add(n), run(n);
    for (int k = 0; k < 3; ++k) { gate[k].assign(n, 0); for (int64_t i = 0; i < n; ++i) if (i/step[k]%dims[k] < dims[k]-1) gate[k][i] = std::min(flow[i], flow[i+step[k]]); }
    for (int r = 0; r < rounds; ++r) {
        std::fill(add.begin(), add.end(), 0.f);
        for (int k = 0; k < 3; ++k) {
            const int64_t d = step[k], m = n-d; const float *g = gate[k].data(); float *q = run.data(), *a = add.data();
            for (int64_t i = 0; i < m; ++i) { const float v = w[i+d]-w[i]; q[i] = g[i]*v; }
            for (int64_t i = 0; i < m; ++i) a[i] += q[i];
            for (int64_t i = 0; i < m; ++i) a[i+d] -= q[i];
        }
        for (int64_t i = 0; i < n; ++i) w[i] += add[i];
    }
}

// How far points are from a line of circles and how far along it, in joints. A row of `line` is where a stretch begins, how it
// goes on, its radius there, what that changes by, and one over its length squared. Every step is rounded as numpy does it.
void ashen_limb_near(const float *line, int stretches, float span, const float *p, int64_t n, const float *stretch, float *far, float *along) {
    each((n+4095)/4096, [&](size_t part) {
        #pragma clang fp contract(off)
        float x[256], y[256], z[256];
        for (int64_t at = part*4096, end = std::min<int64_t>(n, at+4096); at < end; at += 256) {
            const int m = int(std::min<int64_t>(256, end-at)); const float *q = p+3*at; float *d = far+at, *a = along+at;
            for (int i = 0; i < m; ++i) { x[i] = q[3*i]*stretch[0]; y[i] = q[3*i+1]*stretch[1]; z[i] = q[3*i+2]*stretch[2]; d[i] = 1e9f; a[i] = 0; }
            for (int k = 0; k < stretches; ++k) {
                const float *s = line+9*k; const float K = float(k);
                for (int i = 0; i < m; ++i) {
                    float u = x[i]-s[0], v = y[i]-s[1], w = z[i]-s[2]; const float ux = u*s[3], vy = v*s[4], wz = w*s[5]; float t = ux+vy; t += wz; t *= s[8]; t = t > 0 ? t : 0; t = t < 1 ? t : 1;
                    const float tx = t*s[3], ty = t*s[4], tz = t*s[5]; u -= tx; v -= ty; w -= tz; const float uu = u*u, vv = v*v, ww = w*w; float e = uu+vv; e += ww; e = std::sqrt(e); const float g = s[7]*t, r = s[6]+g; e -= r;
                    float l = K+t; l /= span; const bool less = e < d[i]; d[i] = less ? e : d[i]; a[i] = less ? l : a[i];
                }
            }
        }
    });
}

// How far along a line of joints points are and how far from it, in a picture or in space. A row of `line` is where a stretch begins, how it
// goes on, its length, how far along it begins and how far along it one can go. Every step is rounded as numpy does it.
void ashen_path_near(const double *line, int stretches, const double *p, int64_t n, int dims, double *along, double *far) {
    each((n+4095)/4096, [&](size_t part) {
        #pragma clang fp contract(off)
        for (int64_t i = part*4096, end = std::min<int64_t>(n, i+4096); i < end; ++i) {
            double best = 1e9, arc = 0;
            for (int k = 0; k < stretches; ++k) {
                const double *a = line+k*(2*dims+3), *v = a+dims, *s = v+dims; double u[3], t = 0, e = 0;
                for (int c = 0; c < dims; ++c) { u[c] = p[i*dims+c]-a[c]; const double uv = u[c]*v[c]; t = c ? t+uv : uv; }
                t /= s[0]; t = t > 0 ? t : 0; t = t < s[2] ? t : s[2];
                for (int c = 0; c < dims; ++c) { double w = t*v[c]; w /= s[0]; w = u[c]-w; const double ww = w*w; e = c ? e+ww : ww; }
                e = std::sqrt(e); if (e < best) { best = e; arc = s[1]+t; }
            }
            along[i] = arc; far[i] = best;
        }
    });
}

// In how many of some directions each place can look out of a box of cells without meeting a full one, up to three.
// Every sum stands alone, so none is rounded otherwise than numpy does it.
void ashen_clay_seen(const uint8_t *full, const int64_t *dims, const double *lo, double size, const double *p, const double *n, int64_t count, const double *ways, int many, const double *far, int steps, uint8_t *clear) {
    each((count+1023)/1024, [&](size_t part) {
        #pragma clang fp contract(off)
        for (int64_t i = part*1024, end = std::min<int64_t>(count, i+1024); i < end; ++i) for (int w = 0; w < many && clear[i] < 3; ++w) {
            const double *way = ways+3*w, *a = p+3*i, *b = n+3*i, x = b[0]*way[0], y = b[1]*way[1], z = b[2]*way[2]; double lean = x+y; lean += z;
            if (!(lean > .15)) continue;
            bool open = true;
            for (int s = 0; s < steps; ++s) {
                int64_t c[3]; bool out = false;
                for (int k = 0; k < 3; ++k) { double d = way[k]*far[s]; d *= size; d += a[k]; d -= lo[k]; d /= size; c[k] = int64_t(d)+1; out |= c[k] < 0 || c[k] >= dims[k]; }
                if (out) break;
                if (full[(c[0]*dims[1]+c[1])*dims[2]+c[2]]) { open = false; break; }
            }
            clear[i] += open;
        }
    });
}
}
