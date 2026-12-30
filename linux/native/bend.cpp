// Bones bend a sculpture and its corners are laid out before OpenGL draws it. Translated from coreBend, coreHang and
// coreFacing in mac/metal/Core.metal, which do the same on the GPU. Figures from pictures also join their arms to the
// trunk there. A sculpture never does.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mutex>
#include <simd/simd.h>
#include <vector>

typedef simd_float3 V;

struct Bind {
    uint16_t weight[4];
    uint16_t bone[4];
    float middle[3], loose;
    uint16_t fall, own;                                                 // half precision, and a number for each lock
};
struct Q { float x, y, z, w; };
struct Bone {
    float now[3][4];
    Q turn;
    float late[3][3][4];
    float swell[4], air[4], round[2][4], shape[4];
};
static_assert(sizeof(Bind) == 36 && sizeof(Bone) == 288, "BIND and the bones of bones.py");

namespace {
inline float clamp1(float x) { return std::min(1.f, std::max(0.f, x)); }
inline float mixf(float a, float b, float t) { return a+(b-a)*t; }
inline V mixv(V a, V b, float t) { return a+(b-a)*t; }
inline V unit(V v) { return v/simd_length(v); }
inline V at(const float *p) { return {p[0], p[1], p[2]}; }
inline void put(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
inline float half(uint16_t h) {
    const int e = h>>10&31, m = h&1023;
    return std::ldexp(float(e ? m+1024 : m), std::max(e, 1)-25)*(h>>15 ? -1.f : 1.f);
}
inline Q unit(Q q) { const float l = std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w); return {q.x/l, q.y/l, q.z/l, q.w/l}; }
inline void add(Q &q, Q t, float w) {
    if (q.x*t.x+q.y*t.y+q.z*t.z+q.w*t.w < 0.f) w = -w;
    q = {q.x+w*t.x, q.y+w*t.y, q.z+w*t.z, q.w+w*t.w};
}
inline V turned(Q q, V v) { const V a = {q.x, q.y, q.z}, t = simd_cross(a, v)*2.f; return v+t*q.w+simd_cross(a, t); }
inline V placed(const float (&m)[3][4], V p) {
    return {simd_dot(at(m[0]), p)+m[0][3], simd_dot(at(m[1]), p)+m[1][3], simd_dot(at(m[2]), p)+m[2][3]};
}

struct Out { V way; float far; };

// The way out of the body around a bone, and how far out a point is. Inside is less than nothing.
inline Out around(const Bone &o, V p) {
    const V flat = {1, o.shape[0], 1}, a = at(o.round[0])*flat, v = at(o.round[1])*flat-a, q = p*flat-a;
    const float t = clamp1(simd_dot(q, v)/std::max(simd_dot(v, v), 1e-12f));
    const V d = q-v*t;
    return {unit(d*flat+V{0, 1e-7f, 0}), (simd_length(d)-mixf(o.round[0][3], o.round[1][3], t))/o.shape[0]};
}

// The same for a point in the pose the body is in.
inline Out beside(const Bone &o, V p) {
    const V d = p-V{o.now[0][3], o.now[1][3], o.now[2][3]};
    const Out here = around(o, at(o.now[0])*d.x+at(o.now[1])*d.y+at(o.now[2])*d.z);
    return {{simd_dot(at(o.now[0]), here.way), simd_dot(at(o.now[1]), here.way), simd_dot(at(o.now[2]), here.way)}, here.far};
}

// The air is never quite still. It moves in soft waves that travel with the wind.
inline V stirred(V p, float t, float own) {
    const V a = V{1.7f, 2.3f, 1.9f}*t+V{6.28f, 3.1f, 4.7f}*own;
    return V{std::sin(a.x+3.1f*p.y+2.f*p.z)+.6f*std::sin(2.1f*a.y+5.f*p.x),
             std::sin(a.y+2.7f*p.z+3.f*p.x)+.6f*std::sin(1.7f*a.z+5.f*p.y),
             .5f*std::sin(a.z+2.9f*p.x+3.f*p.y)}/1.6f;
}

// Where something that hangs is. It is a weight on a string. The string leans as far as gravity, what carries it
// and the air have it, and stays as long as it is.
void hang(const Bind &b, const std::vector<Bone> &bodies, V p, Q q, const float *air, float stir, V lag, bool faces, V &place, V &n) {
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    // The end of a long one answers the air a little later.
    const V rest = turned(q, {0, 0, -1}), blown = {air[0], air[1], air[2]};
    const float t = air[3]-.35f*std::sqrt(fall), speed = simd_length(blown);
    const V waves = stirred(place-blown*(.6f*t), t*(1.f+.15f*speed), own);
    V wind = blown*(1.f+.4f*waves.y)+waves*(stir+.3f*speed);
    wind *= simd_length(wind)/10.f*fall/(fall+.07f);                    // near what holds it, it is stiff
    const V way = unit(mixv(rest, {0, 0, -1}, b.loose)+(lag/fall+wind)*b.loose+V{0, 0, -1e-4f});
    V lean = (way-rest)*fall, out = {0, 0, 0};
    // Blown against the body it lies down on it, and hardly slides.
    float room = 1e9f;
    for (const Bone &o : bodies) {
        const Out here = beside(o, place);
        room = std::min(room, here.far-o.shape[2]);
        out += here.way*std::exp(-std::max(here.far-o.shape[2], 0.f)/.03f);
    }
    if (simd_dot(out, out) > 1e-20f) {
        out = unit(out);
        const float into = -simd_dot(lean, out)-.4f*std::max(room, 0.f);
        if (into > 0.f) lean = (lean+out*into)*(1.f-.7f*clamp1(into/simd_length(lean)));
    }
    place += lean;
    const V axis = simd_cross(rest, way);                               // it faces the way it leans
    const float cosine = simd_dot(rest, way);
    if (!faces && cosine > -.99f) n = n*cosine+simd_cross(axis, n)+axis*(simd_dot(axis, n)/(1.f+cosine));
    // What was outside the body stays outside it.
    for (const Bone &o : bodies) {
        const Out here = beside(o, place);
        if (here.far < o.shape[2]) place += here.way*std::max(std::min(around(o, p).far, o.shape[2])-here.far, 0.f);
    }
}

void bend(const Bind &b, const Bone *bones, const std::vector<Bone> &bodies, V p, bool faces, V &place, V &n) {
    const V middle = at(b.middle);
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    const bool hangs = b.loose > 0.f && fall > 0.f;
    // A long lock swings slowly and a short one fast. What holds it is that far above it.
    const float beat = hangs ? std::clamp(std::log2(std::max(fall*(.75f+.6f*own), 1e-4f)/.07f)/1.6f, 0.f, 2.f) : 0.f;
    const int slow = std::min(int(beat), 1);
    const V held = p+V{0, 0, fall};
    Q q = {0, 0, 0, 0};
    V to = {0, 0, 0}, lag = {0, 0, 0};
    float swell = 0, stir = 0, air[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        const float w = float(b.weight[k])/65535.f;
        if (w == 0.f) continue;
        const Bone &o = bones[b.bone[k]];
        add(q, o.turn, w);
        to += placed(o.now, middle)*w;
        swell += w*o.swell[0];
        if (!hangs) continue;
        lag += mixv(placed(o.late[slow], held), placed(o.late[slow+1], held), beat-float(slow))*w;
        for (int c = 0; c < 4; ++c) air[c] += w*o.air[c];
        stir += w*o.shape[1];
    }
    q = unit(q);
    place = to+turned(q, p-middle)*(1.f+swell);
    n = turned(q, n);
    if (hangs) hang(b, bodies, p, q, air, stir, lag, faces, place, n);
}

// Which way the triangles around each point face, added up in their order so every run gives the same.
std::vector<float> facing(const float *points, int64_t n, const uint32_t *corners, int64_t triangles) {
    std::vector<float> sum(size_t(3*n), 0.f);
    for (int64_t i = 0; i < triangles; ++i) {
        const uint32_t *k = corners+3*i;
        const V a = at(points+3*size_t(k[0])), face = simd_cross(at(points+3*size_t(k[1]))-a, at(points+3*size_t(k[2]))-a)*1e6f;
        for (int c = 0; c < 3; ++c) for (int x = 0; x < 3; ++x) sum[3*size_t(k[c])+size_t(x)] += face[x];
    }
    return sum;
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
void restretch(const Bind &b, const Bone *bones, V before, V after, float *normal) {
    const float la = simd_length(before), lb = simd_length(after);
    if (la < 1e-9f || lb < 1e-9f) return;
    Q q = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) if (b.weight[k]) add(q, bones[b.bone[k]].turn, float(b.weight[k])/65535.f);
    const V a = turned(unit(q), before/la), to = after/lb;
    const float c = simd_dot(a, to);
    if (c > .99999f || c < -.5f) return;
    const V v = simd_cross(a, to), n = at(normal);
    put(normal, unit(n+simd_cross(v, n)+simd_cross(v, simd_cross(v, n))/(1.f+c)));
}

template <class F> void each(int64_t n, F f) {
    dispatch_apply_f(size_t(n), DISPATCH_APPLY_AUTO, &f, [](void *c, size_t i) { (*static_cast<F *>(c))(int64_t(i)); });
}
template <class F> void blocks(int64_t n, F f) {
    const int64_t K = 4096;
    each((n+K-1)/K, [&](int64_t j) { for (int64_t i = j*K; i < std::min(n, (j+1)*K); ++i) f(i); });
}
}

namespace {
struct P { double x, y, z; };
struct Room {
    std::vector<P> near, sorted;
    std::vector<int64_t> of;
    int64_t bytes() const { return int64_t((near.capacity()+sorted.capacity())*sizeof(P)+of.capacity()*sizeof(int64_t)); }
};
Room &kept = *new Room;             // there until the process ends, whoever still searches then
std::mutex door;

// Where a search lays out its points. Taking millions of them as new memory costs more than filling them, so one room is
// kept from call to call, for all threads together. Who finds it taken takes new memory, and gives it back when done. So
// does the kept one, where it has grown past `most` bytes.
struct Bench {
    std::unique_lock<std::mutex> mine{door, std::try_to_lock};
    Room own, &at = mine ? kept : own;
    int64_t most;
    explicit Bench(int64_t most) : most(most) {}
    ~Bench() { if (mine && kept.bytes() > most) kept = Room(); }
};
}

// The bytes that wait for the next search.
extern "C" int64_t ashen_kept() {
    const std::lock_guard<std::mutex> hold(door);
    return kept.bytes();
}

// How far each of some points is from the faces of some meshes, at most `reach`. Faces with a corner inside the box
// (its low corner, then its high one) count, each as the points that `share` of its three corners give, `shares` of them.
// Says whether there are any such points and leaves `away` alone when there are none, or gives -1 when one of them or
// of the eyes is not finite. The nearest one is found in the cells of a grid, the nearest cells first and only as far as
// one can still be nearer, which gives what a tree over all of them would. `most` is how many bytes may wait for the next call.
extern "C" int ashen_near(const float *eye, int64_t eyes, const double *box, const float *const *points, const int64_t *count,
                          const uint32_t *const *corners, const int64_t *triangles, int64_t meshes, const double *share, int64_t shares,
                          double reach, float *away, int64_t most) {
    const Bench bench(most);
    std::vector<P> &near = bench.at.near, &sorted = bench.at.sorted;
    std::vector<int64_t> &of = bench.at.of;
    near.clear();
    for (int64_t m = 0; m < meshes; ++m) {
        const float *p = points[m];
        const uint32_t *c = corners[m];
        std::vector<uint8_t> close(static_cast<size_t>(count[m]));
        blocks(count[m], [&](int64_t i) {
            bool in = true;
            for (int k = 0; k < 3; ++k) in &= p[3*i+k] > box[k] && p[3*i+k] < box[3+k];
            close[size_t(i)] = in;
        });
        const int64_t K = 4096;
        std::vector<std::vector<uint32_t>> some(size_t((triangles[m]+K-1)/K));
        each(int64_t(some.size()), [&](int64_t j) {
            for (int64_t t = j*K; t < std::min(triangles[m], (j+1)*K); ++t)
                if (close[c[3*t]] | close[c[3*t+1]] | close[c[3*t+2]]) some[size_t(j)].push_back(uint32_t(t));
        });
        std::vector<size_t> from(some.size()+1, near.size());
        for (size_t j = 0; j < some.size(); ++j) from[j+1] = from[j]+some[j].size()*size_t(shares);
        near.resize(from.back());
        each(int64_t(some.size()), [&](int64_t j) {
            size_t to = from[size_t(j)];
            for (const uint32_t t : some[size_t(j)])
                for (int64_t s = 0; s < shares; ++s) {
                    double q[3];
                    for (int x = 0; x < 3; ++x)
                        q[x] = share[3*s]*p[3*size_t(c[3*size_t(t)])+x]+share[3*s+1]*p[3*size_t(c[3*size_t(t)+1])+x]+share[3*s+2]*p[3*size_t(c[3*size_t(t)+2])+x];
                    near[to++] = {q[0], q[1], q[2]};
                }
        });
    }
    if (near.empty()) return 0;
    // The search for the size of a cell would never end.
    for (const P &q : near) if (!std::isfinite(q.x+q.y+q.z)) return -1;
    for (int64_t i = 0; i < 3*eyes; ++i) if (!std::isfinite(eye[i])) return -1;
    // Cells a quarter of the reach wide, over the box and one reach round it. Nothing farther out can be near enough.
    double low[3], wide = reach/4;
    int64_t dims[3];
    for (;;) {
        double cells = 1;
        for (int k = 0; k < 3; ++k) {
            low[k] = box[k]-reach;
            const double long_ = std::max(0., box[3+k]+reach-low[k]);
            cells *= std::floor(long_/wide)+1;
        }
        if (cells <= double(1 << 21)) break;
        wide *= 2;
    }
    for (int k = 0; k < 3; ++k) dims[k] = int64_t(std::floor(std::max(0., box[3+k]+reach-low[k])/wide))+1;
    const auto cell = [&](const P &q, int64_t *at) {
        const double v[3] = {q.x, q.y, q.z};
        bool in = true;
        for (int k = 0; k < 3; ++k) {
            const double f = std::floor((v[k]-low[k])/wide);
            in &= f >= -1 && f <= double(dims[k]);
            at[k] = in ? int64_t(f) : 0;
        }
        return in;
    };
    of.resize(near.size());
    std::vector<int64_t> first(size_t(dims[0]*dims[1]*dims[2])+1, 0);
    blocks(int64_t(near.size()), [&](int64_t i) {
        int64_t at[3];
        of[size_t(i)] = !cell(near[size_t(i)], at) || at[0] < 0 || at[1] < 0 || at[2] < 0 || at[0] >= dims[0] || at[1] >= dims[1] || at[2] >= dims[2]
            ? -1 : (at[0]*dims[1]+at[1])*dims[2]+at[2];
    });
    for (const int64_t c : of) if (c >= 0) ++first[size_t(c)+1];
    for (size_t k = 1; k < first.size(); ++k) first[k] += first[k-1];
    sorted.resize(size_t(first.back()));
    std::vector<int64_t> next(first.begin(), first.end()-1);
    for (size_t i = 0; i < near.size(); ++i) if (of[i] >= 0) sorted[size_t(next[size_t(of[i])]++)] = near[i];
    // The cells around one, from the nearest, with how near anything in them can be to a point of the middle one.
    struct Step { int64_t x, y, z; double least; };
    std::vector<Step> steps;
    const int64_t R = int64_t(std::ceil(reach/wide));
    for (int64_t x = -R; x <= R; ++x)
        for (int64_t y = -R; y <= R; ++y)
            for (int64_t z = -R; z <= R; ++z) {
                double least = 0;
                for (const int64_t d : {x, y, z}) { const double gap = double(std::max<int64_t>(0, std::abs(d)-1))*wide; least += gap*gap; }
                if (least < reach*reach) steps.push_back({x, y, z, least});
            }
    std::stable_sort(steps.begin(), steps.end(), [](const Step &a, const Step &b) { return a.least < b.least; });
    const double slack = 1e-9;      // a point on the side of a cell may land in either
    blocks(eyes, [&](int64_t i) {
        const P e = {eye[3*i], eye[3*i+1], eye[3*i+2]};
        const double v[3] = {e.x, e.y, e.z};
        double best = HUGE_VAL;
        int64_t at[3];
        if (cell(e, at))
            for (const Step &step : steps) {
                const double still = std::min(best, reach*reach);
                if (step.least*(1-1e-9) >= still) break;
                const int64_t here[3] = {at[0]+step.x, at[1]+step.y, at[2]+step.z};
                bool in = true;
                double least = 0;
                for (int k = 0; k < 3; ++k) {
                    in &= here[k] >= 0 && here[k] < dims[k];
                    const double side = low[k]+double(here[k])*wide, gap = std::max(0., std::max(side-v[k], v[k]-side-wide)-slack);
                    least += gap*gap;
                }
                if (!in || least >= still) continue;
                const size_t c = size_t((here[0]*dims[1]+here[1])*dims[2]+here[2]);
                for (int64_t j = first[c]; j < first[c+1]; ++j) {
                    const P &q = sorted[size_t(j)];
                    const double dx = e.x-q.x, dy = e.y-q.y, dz = e.z-q.z;
                    best = std::min(best, dx*dx+dy*dy+dz*dz);
                }
            }
        away[i] = float(std::min(std::sqrt(best), reach));
    });
    return 1;
}

// Without corners, as for hair, only the bones turn the normals.
extern "C" void ashen_bend(const float *points, const float *normals, const Bind *bind, int64_t n, const Bone *bones, int64_t count,
                           const uint32_t *corners, int64_t triangles, float *bent, float *directions) {
    std::vector<Bone> bodies;
    for (int64_t k = 0; k < count; ++k) if (bones[k].shape[0] > 0.f) bodies.push_back(bones[k]);
    blocks(n, [&](int64_t i) {
        V place, way = at(normals+3*i);
        bend(bind[i], bones, bodies, at(points+3*i), corners != nullptr, place, way);
        put(bent+3*i, place);
        put(directions+3*i, way);
    });
    if (!corners) return;
    std::vector<float> sums[2];
    each(2, [&](int64_t k) { sums[k] = facing(k ? bent : points, n, corners, triangles); });
    blocks(n, [&](int64_t i) { restretch(bind[i], bones, at(&sums[0][size_t(3*i)]), at(&sums[1][size_t(3*i)]), directions+3*i); });
}

inline uint64_t mixed(uint64_t h, uint64_t w) {
    h = (h^w)*0x9E3779B97F4A7C15ull;
    return h^(h>>29);
}

// A print of some bytes, the same on any number of threads. It tells whether they are still what they were.
extern "C" uint64_t ashen_print(const uint8_t *data, int64_t bytes) {
    const int64_t K = 1 << 18;
    std::vector<uint64_t> some(size_t((bytes+K-1)/K));
    each(int64_t(some.size()), [&](int64_t j) {
        uint64_t h = mixed(0x243F6A8885A308D3ull, uint64_t(j));
        int64_t i = j*K;
        const int64_t end = std::min(bytes, i+K);
        for (uint64_t w; i+8 <= end; i += 8) { std::memcpy(&w, data+i, 8); h = mixed(h, w); }
        for (; i < end; ++i) h = mixed(h, data[i]);
        some[size_t(j)] = h;
    });
    uint64_t h = uint64_t(bytes);
    for (const uint64_t one : some) h = mixed(h, one);
    return h;
}

// A print of which points have no side, for these get a row for each corner below.
extern "C" uint64_t ashen_sideless(const float *normals, int64_t points) {
    const int64_t K = 1 << 14;
    std::vector<uint64_t> some(size_t((points+K-1)/K));
    each(int64_t(some.size()), [&](int64_t j) {
        uint64_t h = 0;
        for (int64_t i = j*K; i < std::min(points, (j+1)*K); ++i)
            if (!(simd_length_squared(at(normals+3*i)) > 1e-12f)) h = mixed(h, uint64_t(i)+1);
        some[size_t(j)] = h;
    });
    uint64_t h = uint64_t(points);
    for (const uint64_t one : some) h = mixed(h, one);
    return h;
}

// Give every point of a sculpture one row, however many corners share it. `from` gets the first corner of each row and
// `index` the row of each corner, counted on from `base`. A point without a side gets a row for each corner, for it takes
// its side from the triangle. Says whether anything in `index` is new.
extern "C" void ashen_share(const float *normals, int64_t points, const uint32_t *corners, int64_t n, int kind, uint32_t base,
                            uint32_t *from, uint32_t *index, int64_t *rows, int *fresh) {
    const uint32_t none = ~0u;
    std::vector<uint32_t> row(size_t(points), none);
    uint32_t used = 0, other = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t &mine = row[corners[i]];
        if (mine == none || (kind != 11 && !(simd_length_squared(at(normals+3*size_t(corners[i]))) > 1e-12f))) {
            from[used] = uint32_t(i);
            mine = used++;
        }
        other |= index[i]^(base+mine);
        index[i] = base+mine;
    }
    *rows = used;
    *fresh = other != 0;
}

// Lay a sculpture out as flatten.py does, one row for each corner: point, normal, colour and finish, then what its
// material and its copy give all of it, and last the point at rest where the row has room for it. `place` and `turn`
// hold the rows that take points and normals into the scene. With `from` there is a row only for each corner in it. `still` gets what the look of skin and hair needs on top,
// as said in deform.py, and `share` then says how open each point is.
extern "C" void ashen_spread(const float *points, const float *normals, const float *surface, const float *rest, const uint32_t *corners, const uint32_t *from, int64_t n,
                             const float (*place)[4], const float (*turn)[4], const float *row, int64_t wide, float *out, float *still, int kind,
                             const float *share) {
    blocks(n, [&](int64_t i) {
        const int64_t corner = from ? from[i] : i;
        const size_t k = 3*size_t(corners[corner]);
        const V p = at(points+k);
        V way = at(normals+k);
        if (kind != 11 && !(simd_length_squared(way) > 1e-12f)) {       // fewer points can leave one without a side
            const uint32_t *t = corners+corner/3*3;
            const V a = at(points+3*size_t(t[0]));
            way = simd_cross(at(points+3*size_t(t[1]))-a, at(points+3*size_t(t[2]))-a)*1e6f;
            if (!(simd_length_squared(way) > 1e-12f)) way = {0, 0, 1};
        }
        const V facing = {simd_dot(at(turn[0]), way), simd_dot(at(turn[1]), way), simd_dot(at(turn[2]), way)};
        float *o = out+i*wide;
        put(o, {simd_dot(at(place[0]), p)+place[0][3], simd_dot(at(place[1]), p)+place[1][3], simd_dot(at(place[2]), p)+place[2][3]});
        put(o+3, facing);
        std::copy(surface+2*k, surface+2*k+6, o+6);
        std::copy(row+12, row+wide, o+12);
        if (wide%4 == 3) put(o+wide-3, at(rest+k));
        if (!still) return;
        float *s = still+4*i;
        s[0] = s[1] = s[2] = s[3] = 0.f;
        // How open the point is. Hair has a free slot in its finish. The others have one beside their place at rest.
        if (share) (kind == 11 ? o[9] : s[3]) = share[corners[corner]];
        if (kind == 9) put(s, at(rest+k));
        if (kind != 11) return;
        // The normals of hair run along it and finish.y is half its width, as in strandPoint in Core.metal.
        const float half_ = surface[2*k+4];
        const V side = unit(simd_cross(way, std::fabs(way.z) < .95f ? V{0, 0, 1} : V{0, 1, 0})), middle = p-side*half_;
        put(s, {simd_dot(at(place[0]), middle)+place[0][3], simd_dot(at(place[1]), middle)+place[1][3], simd_dot(at(place[2]), middle)+place[2][3]});
        s[3] = half_*simd_length({simd_dot(at(place[0]), side), simd_dot(at(place[1]), side), simd_dot(at(place[2]), side)});
    });
}
