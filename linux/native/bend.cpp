// Multi-threaded skeletal bone deformation for Linux.
// Exact port of coreBend, coreFaces and coreFacing from mac/metal/Core.metal.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <dispatch/dispatch.h>
#include <simd/simd.h>

struct CoreBind {
    uint16_t weight[4];
    uint8_t bone[4];
    float middle[3];
    float loose;
};
static_assert(sizeof(CoreBind) == 28, "CoreBind must match mac/studio/bones.py BIND dtype");

struct CoreBone {
    float now[3][4];
    float turn[4];
    float late[3][4];
    float swell[4];
};
static_assert(sizeof(CoreBone) == 128, "CoreBone must match mac/studio/bones.py told() output");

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
        float swell = 0.f;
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
            lag.x += w * (o.late[0][0] * p.x + o.late[0][1] * p.y + o.late[0][2] * p.z + o.late[0][3]);
            lag.y += w * (o.late[1][0] * p.x + o.late[1][1] * p.y + o.late[1][2] * p.z + o.late[1][3]);
            lag.z += w * (o.late[2][0] * p.x + o.late[2][1] * p.y + o.late[2][2] * p.z + o.late[2][3]);
            swell += w * o.swell[0];
        }
        normalize_quat(q);
        simd_float3 out = core_turn(q, p - middle);
        if (b.loose > 0.f) {
            float d2 = std::max(simd_length_squared(out), 1e-12f);
            lag -= out * std::min(0.f, simd_dot(lag, out) / d2);
        }
        store3(out_points + 3 * i, at + out * (1.f + swell) + b.loose * lag);
        store3(out_normals + 3 * i, core_turn(q, load3(normals + 3 * i)));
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

