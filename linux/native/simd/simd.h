#pragma once
// Lightweight Apple <simd/simd.h> compatibility header for Linux C++17 builds.
// Keeps simd_float3 as a pure aggregate so brace initializers like V{} and
// static const V T[4] = {{1,1,1}, ...} compile identically under GCC/Clang.
#include <algorithm>
#include <cmath>

struct simd_bool3 {
    bool x, y, z;
};

struct simd_float3 {
    float x, y, z;

    float &operator[](int i) { return (&x)[i]; }
    const float &operator[](int i) const { return (&x)[i]; }

    simd_float3 &operator+=(simd_float3 b) { x += b.x; y += b.y; z += b.z; return *this; }
    simd_float3 &operator-=(simd_float3 b) { x -= b.x; y -= b.y; z -= b.z; return *this; }
    simd_float3 &operator*=(simd_float3 b) { x *= b.x; y *= b.y; z *= b.z; return *this; }
    simd_float3 &operator/=(simd_float3 b) { x /= b.x; y /= b.y; z /= b.z; return *this; }
    simd_float3 &operator+=(float s) { x += s; y += s; z += s; return *this; }
    simd_float3 &operator-=(float s) { x -= s; y -= s; z -= s; return *this; }
    simd_float3 &operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
    simd_float3 &operator/=(float s) { float inv = 1.f / s; x *= inv; y *= inv; z *= inv; return *this; }
};

inline simd_float3 operator-(simd_float3 a) { return {-a.x, -a.y, -a.z}; }

inline simd_float3 operator+(simd_float3 a, simd_float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline simd_float3 operator-(simd_float3 a, simd_float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline simd_float3 operator*(simd_float3 a, simd_float3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline simd_float3 operator/(simd_float3 a, simd_float3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }

inline simd_float3 operator+(simd_float3 a, float s) { return {a.x + s, a.y + s, a.z + s}; }
inline simd_float3 operator+(float s, simd_float3 a) { return {s + a.x, s + a.y, s + a.z}; }
inline simd_float3 operator-(simd_float3 a, float s) { return {a.x - s, a.y - s, a.z - s}; }
inline simd_float3 operator-(float s, simd_float3 a) { return {s - a.x, s - a.y, s - a.z}; }
inline simd_float3 operator*(simd_float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline simd_float3 operator*(float s, simd_float3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline simd_float3 operator/(simd_float3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
inline simd_float3 operator/(float s, simd_float3 a) { return {s / a.x, s / a.y, s / a.z}; }

inline simd_bool3 operator<(simd_float3 a, simd_float3 b) { return {a.x < b.x, a.y < b.y, a.z < b.z}; }
inline simd_bool3 operator>(simd_float3 a, simd_float3 b) { return {a.x > b.x, a.y > b.y, a.z > b.z}; }

inline bool simd_any(simd_bool3 b) { return b.x || b.y || b.z; }
inline float simd_dot(simd_float3 a, simd_float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline simd_float3 simd_cross(simd_float3 a, simd_float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float simd_length_squared(simd_float3 a) { return simd_dot(a, a); }
inline float simd_length(simd_float3 a) { return std::sqrt(simd_length_squared(a)); }
inline float simd_distance_squared(simd_float3 a, simd_float3 b) { return simd_length_squared(a - b); }
inline simd_float3 simd_min(simd_float3 a, simd_float3 b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline simd_float3 simd_max(simd_float3 a, simd_float3 b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline simd_float3 simd_abs(simd_float3 a) {
    return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)};
}
inline float simd_reduce_min(simd_float3 a) { return std::min(a.x, std::min(a.y, a.z)); }
inline float simd_clamp(float x, float lo, float hi) { return std::min(hi, std::max(lo, x)); }
inline simd_float3 simd_clamp(simd_float3 x, simd_float3 lo, simd_float3 hi) {
    return simd_min(hi, simd_max(lo, x));
}

