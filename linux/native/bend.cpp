// Multi-threaded skeletal bone deformation for Linux.
// Port of coreBend, coreHang, coreFaces and coreFacing from mac/metal/Core.metal.
// Shoulder joins belong to figures textured from photographs, which need Metal.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <dispatch/dispatch.h>
#include <simd/simd.h>

struct CoreBind {
    uint16_t weight[4];
    uint8_t bone[4];
    float middle[3];
    float loose;    // how freely it hangs, 0 to 1
    uint16_t fall;  // how far below what holds it, in metres, as a half float
    uint16_t own;   // a number of its own for every lock
};
static_assert(sizeof(CoreBind) == 32, "CoreBind must match mac/studio/bones.py BIND dtype");

struct CoreBone {
    float now[3][4];
    float turn[4];
    float late[3][3][4];  // how far something hanging is behind: short, middling and long
    float swell[4];
    float air[4];         // the wind it feels, and the time
    float round[2][4];    // the body around it at rest: both ends and how thick it is there
    float shape[4];       // how flat that is, how much the air stirs, how much thicker a garment makes it
};
static_assert(sizeof(CoreBone) == 288, "CoreBone must match mac/studio/bones.py told() output");

namespace {
inline simd_float3 load3(const float *p) { return {p[0], p[1], p[2]}; }
inline void store3(float *p, simd_float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

inline simd_float3 core_turn(const float *q, simd_float3 v) {
    simd_float3 qxyz = {q[0], q[1], q[2]};
    simd_float3 t = 2.f * simd_cross(qxyz, v);
    return v + q[3] * t + simd_cross(qxyz, t);
}

inline void normalize_quat(float *q) {
    float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    float inv = len > 1e-12f ? 1.f / len : 1.f;
    q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
}

inline float half(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exponent = (h >> 10) & 31u, part = h & 1023u, bits;
    if (exponent == 0) {
        float small = float(part) * 5.9604644775390625e-8f;
        return sign ? -small : small;
    }
    bits = sign | (exponent == 31 ? 0x7f800000u : (exponent + 112u) << 23) | (part << 13);
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

inline float saturate(float x) { return simd_clamp(x, 0.f, 1.f); }
inline simd_float3 unit(simd_float3 v) { return v / std::max(simd_length(v), 1e-12f); }
inline float row(const float *r, simd_float3 p) { return r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3]; }

struct Around { simd_float3 out; float far; };

// The way out of the body around a bone, and how far out a point is.
inline Around core_round(const CoreBone &o, simd_float3 p) {
    const simd_float3 flat = {1.f, o.shape[0], 1.f};
    const simd_float3 a = load3(o.round[0]) * flat, v = load3(o.round[1]) * flat - a, q = p * flat - a;
    const float t = saturate(simd_dot(q, v) / std::max(simd_dot(v, v), 1e-12f));
    const simd_float3 d = q - t * v;
    return {unit(d * flat + simd_float3{0.f, 1e-7f, 0.f}),
            (simd_length(d) - (o.round[0][3] * (1.f - t) + o.round[1][3] * t)) / o.shape[0]};
}

// The same for a point in the pose the body is in.
inline Around core_beside(const CoreBone &o, simd_float3 p) {
    const simd_float3 d = p - simd_float3{o.now[0][3], o.now[1][3], o.now[2][3]};
    const Around here = core_round(o, load3(o.now[0]) * d.x + load3(o.now[1]) * d.y + load3(o.now[2]) * d.z);
    return {{simd_dot(load3(o.now[0]), here.out), simd_dot(load3(o.now[1]), here.out),
             simd_dot(load3(o.now[2]), here.out)}, here.far};
}

inline simd_float3 core_stir(simd_float3 p, float t, float own) {
    const simd_float3 a = simd_float3{1.7f, 2.3f, 1.9f} * t + own * simd_float3{6.28f, 3.1f, 4.7f};
    return simd_float3{std::sin(a.x + 3.1f * p.y + 2.f * p.z) + .6f * std::sin(2.1f * a.y + 5.f * p.x),
                       std::sin(a.y + 2.7f * p.z + 3.f * p.x) + .6f * std::sin(1.7f * a.z + 5.f * p.y),
                       .5f * std::sin(a.z + 2.9f * p.x + 3.f * p.y)} / 1.6f;
}

// A weight on a string that leans as gravity, what carries it and the air have it, and lies on the body.
void core_hang(float loose, float fall, float own, const CoreBone *bones, size_t count, simd_float3 p, const float *q,
               simd_float3 blow, float time, float stir, simd_float3 lag, bool faces, simd_float3 &place, simd_float3 &n) {
    const simd_float3 down = {0.f, 0.f, -1.f}, rest = core_turn(q, down);
    const float t = time - .35f * std::sqrt(fall), speed = simd_length(blow);
    const simd_float3 waves = core_stir(place - .6f * blow * t, t * (1.f + .15f * speed), own);
    simd_float3 wind = blow * (1.f + .4f * waves.y) + (stir + .3f * speed) * waves;
    wind *= simd_length(wind) / 10.f * fall / (fall + .07f);  // near what holds it, it is stiff
    const simd_float3 way = unit(rest * (1.f - loose) + down * loose + loose * (lag / fall + wind) + 1e-4f * down);
    simd_float3 lean = fall * (way - rest), out = {0.f, 0.f, 0.f};
    float room = 1e9f;
    for (size_t k = 0; k < count; ++k) {
        const CoreBone &o = bones[k];
        if (o.shape[0] <= 0.f) continue;
        const Around here = core_beside(o, place);
        room = std::min(room, here.far - o.shape[2]);
        out += std::exp(-std::max(here.far - o.shape[2], 0.f) / .03f) * here.out;
    }
    if (simd_dot(out, out) > 1e-20f) {
        out = unit(out);
        const float into = -simd_dot(lean, out) - .4f * std::max(room, 0.f);
        if (into > 0.f) lean = (lean + into * out) * (1.f - .7f * saturate(into / simd_length(lean)));
    }
    place += lean;
    const simd_float3 axis = simd_cross(rest, way);  // it faces the way it leans
    const float cosine = simd_dot(rest, way);
    if (!faces && cosine > -.99f) n = n * cosine + simd_cross(axis, n) + axis * (simd_dot(axis, n) / (1.f + cosine));
    // What was outside the body stays outside it.
    for (size_t k = 0; k < count; ++k) {
        const CoreBone &o = bones[k];
        if (o.shape[0] <= 0.f) continue;
        const Around here = core_beside(o, place);
        if (here.far < o.shape[2])
            place += std::max(std::min(core_round(o, p).far, o.shape[2]) - here.far, 0.f) * here.out;
    }
}

template <class F>
void parallel_for(size_t n, const F &fn) {
    constexpr size_t CHUNK = 2048;
    size_t chunks = (n + CHUNK - 1) / CHUNK;
    auto run = [&](size_t c) {
        size_t start = c * CHUNK;
        size_t end = std::min(n, start + CHUNK);
        for (size_t i = start; i < end; ++i) fn(i);
    };
    dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, &run, [](void *ctx, size_t c) {
        (*static_cast<decltype(run) *>(ctx))(c);
    });
}
} // namespace

extern "C" void ashen_bend(
    const float *points,
    const float *normals,
    const CoreBind *bind,
    const CoreBone *bones,
    size_t bone_count,
    size_t count,
    const uint32_t *corners,
    size_t corner_count,
    int do_faces,
    float *out_points,
    float *out_normals
) {
    if (!count) return;
    parallel_for(count, [&](size_t i) {
        const CoreBind &b = bind[i];
        simd_float3 p = load3(points + 3 * i);
        simd_float3 middle = load3(b.middle);
        float q[4] = {0.f, 0.f, 0.f, 0.f};
        simd_float3 at = {0.f, 0.f, 0.f};
        simd_float3 lag = {0.f, 0.f, 0.f};
        const float own = float(b.own) / 65535.f, fall = half(b.fall);
        const bool hangs = b.loose > 0.f && fall > 0.f;
        // A long lock swings slowly and a short one fast. What holds it is that far above it.
        const float beat = simd_clamp(std::log2(std::max(fall * (.75f + .6f * own), 1e-4f) / .07f) / 1.6f, 0.f, 2.f);
        const int slow = std::min(int(beat), 1);
        const simd_float3 held = p + simd_float3{0.f, 0.f, fall};
        simd_float3 air = {0.f, 0.f, 0.f};
        float swell = 0.f, stir = 0.f, time = 0.f;
        for (int k = 0; k < 4; ++k) {
            float w = float(b.weight[k]) / 65535.f;
            if (w == 0.f) continue;
            const CoreBone &o = bones[b.bone[k]];
            float dot_q = q[0] * o.turn[0] + q[1] * o.turn[1] + q[2] * o.turn[2] + q[3] * o.turn[3];
            float sign = dot_q < 0.f ? -w : w;
            for (int c = 0; c < 4; ++c) q[c] += sign * o.turn[c];
            at.x += w * (o.now[0][0] * middle.x + o.now[0][1] * middle.y + o.now[0][2] * middle.z + o.now[0][3]);
            at.y += w * (o.now[1][0] * middle.x + o.now[1][1] * middle.y + o.now[1][2] * middle.z + o.now[1][3]);
            at.z += w * (o.now[2][0] * middle.x + o.now[2][1] * middle.y + o.now[2][2] * middle.z + o.now[2][3]);
            swell += w * o.swell[0];
            if (!hangs) continue;
            const auto &x = o.late[slow], &y = o.late[slow + 1];
            const float much = beat - float(slow);
            lag += w * ((1.f - much) * simd_float3{row(x[0], held), row(x[1], held), row(x[2], held)}
                        + much * simd_float3{row(y[0], held), row(y[1], held), row(y[2], held)});
            air += w * load3(o.air);
            time += w * o.air[3];
            stir += w * o.shape[1];
        }
        normalize_quat(q);
        simd_float3 place = at + core_turn(q, p - middle) * (1.f + swell);
        simd_float3 n = core_turn(q, load3(normals + 3 * i));
        if (hangs) core_hang(b.loose, fall, own, bones, bone_count, p, q, air, time, stir, lag, do_faces, place, n);
        store3(out_points + 3 * i, place);
        store3(out_normals + 3 * i, n);
    });

    if (!do_faces || !corners || corner_count < 3) return;
    size_t tris = corner_count / 3;
    std::vector<float> before(count * 3, 0.f);
    std::vector<float> after(count * 3, 0.f);
    for (size_t i = 0; i < tris; ++i) {
        uint32_t k0 = corners[3 * i], k1 = corners[3 * i + 1], k2 = corners[3 * i + 2];
        simd_float3 a0 = load3(points + 3 * k0);
        simd_float3 n0 = 1e6f * simd_cross(load3(points + 3 * k1) - a0, load3(points + 3 * k2) - a0);
        simd_float3 a1 = load3(out_points + 3 * k0);
        simd_float3 n1 = 1e6f * simd_cross(load3(out_points + 3 * k1) - a1, load3(out_points + 3 * k2) - a1);
        for (uint32_t k : {k0, k1, k2}) {
            before[3 * k] += n0.x; before[3 * k + 1] += n0.y; before[3 * k + 2] += n0.z;
            after[3 * k] += n1.x; after[3 * k + 1] += n1.y; after[3 * k + 2] += n1.z;
        }
    }
    parallel_for(count, [&](size_t i) {
        simd_float3 a = load3(before.data() + 3 * i);
        simd_float3 b = load3(after.data() + 3 * i);
        float la = simd_length(a), lb = simd_length(b);
        if (la < 1e-9f || lb < 1e-9f) return;
        float q[4] = {0.f, 0.f, 0.f, 0.f};
        const CoreBind &bd = bind[i];
        for (int k = 0; k < 4; ++k) {
            float w = float(bd.weight[k]) / 65535.f;
            if (w <= 0.f) continue;
            const float *t = bones[bd.bone[k]].turn;
            float dot_q = q[0] * t[0] + q[1] * t[1] + q[2] * t[2] + q[3] * t[3];
            float sign = dot_q < 0.f ? -w : w;
            for (int c = 0; c < 4; ++c) q[c] += sign * t[c];
        }
        normalize_quat(q);
        a = core_turn(q, a / la);
        b = b / lb;
        float c = simd_dot(a, b);
        if (c > .99999f || c < -.5f) return;
        simd_float3 v = simd_cross(a, b);
        simd_float3 n = load3(out_normals + 3 * i);
        simd_float3 r = n + simd_cross(v, n) + simd_cross(v, simd_cross(v, n)) / (1.f + c);
        float lr = simd_length(r);
        if (lr > 1e-9f) store3(out_normals + 3 * i, r / lr);
    });
}

