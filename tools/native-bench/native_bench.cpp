// Native benchmark harness for the Linux engine library.
//
// It links the very sources that linux/run.sh puts into .build/libashen_linux.so (mac/metal/Cloth.cpp,
// mac/metal/Clay.cpp, linux/native/bend.cpp, linux/native/picture.cpp) into one standalone executable, so that the
// same code can be built by GCC, Clang and FTLC (which writes executables only, no shared libraries) and compared.
//
// Inputs are synthetic but sized like real shots, and seeded so every build sees the same bytes. Each workload
// prints one JSON line with its timings and a checksum of its output; --dump DIR writes the raw outputs so two
// builds can be compared value by value (tools/native-bench/compare_outputs.py).
//
//   native_bench [--iterations N] [--warmup N] [--only NAME] [--dump DIR] [--scale S]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---- the library's C entry points and structures, as Python declares them -------------------------------------
struct ClothStep {
    size_t particles, links, faces, bodies;
    float *position, *velocity;
    const float *freedom;
    const float *pinFrom, *pinTo;
    const uint32_t *link;
    const float *rest, *give;
    const uint32_t *face;
    const float *bodyFrom, *bodyTo;
    float wind[3];
    float gust, time, seconds, weight, lift, damping, grip, floor;
    int steps;
};
struct CoreBind {
    uint16_t weight[4];
    uint8_t bone[4];
    float middle[3];
    float loose;
    uint16_t fall;
    uint16_t own;
};
struct CoreBone {
    float now[3][4];
    float turn[4];
    float late[3][3][4];
    float swell[4];
    float air[4];
    float round[2][4];
    float shape[4];
};
struct ClayStroke {
    int32_t mode, shape, group, other, start, count, sharp, tint;
    float blend, amount, width, detail;
    float m[12];
    float a[8];
    float look[6];
    float noise[4];
    float reach;
};
static_assert(sizeof(CoreBind) == 32, "CoreBind layout");
static_assert(sizeof(CoreBone) == 288, "CoreBone layout");

extern "C" {
void ashen_cloth(const ClothStep *input);
void ashen_bend(const float *points, const float *normals, const CoreBind *bind, const CoreBone *bones, size_t bone_count,
                size_t count, const uint32_t *corners, size_t corner_count, int do_faces, float *out_points,
                float *out_normals);
int ashen_picture_fill(float *rgb, const uint8_t *hole, const uint8_t *known, int w, int h);
void ashen_picture_sharpen(float *light, int w, int h, int rounds, float width, float strength);
void ashen_clay(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *base,
                const float *box, const float *cells, int64_t *sizes);
void ashen_clay_take(float *p, float *n, float *look, uint32_t *id);
void ashen_clay_field(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *p,
                      int64_t n, float reach, float *d);
}

namespace {
struct Rng {  // xorshift64*, the same sequence on every compiler and library
    uint64_t s;
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ull; }
    float unit() { return float(next() >> 40) / float(1u << 24); }       // [0, 1)
    float range(float lo, float hi) { return lo + (hi - lo) * unit(); }
};

uint64_t fnv(const void *data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct Options {
    int iterations = 7, warmup = 2;
    std::string only, dump;
    float scale = 1.f;
};

void dump_bytes(const Options &o, const char *name, const void *data, size_t bytes) {
    if (o.dump.empty()) return;
    std::string path = o.dump + "/" + name + ".bin";
    if (FILE *f = std::fopen(path.c_str(), "wb")) { std::fwrite(data, 1, bytes, f); std::fclose(f); }
}

template <class Setup, class Run, class Sum>
void measure(const Options &o, const char *name, Setup setup, Run run, Sum sum) {
    if (!o.only.empty() && o.only != name) return;
    std::vector<double> ms;
    uint64_t check = 0;
    for (int i = 0; i < o.warmup + o.iterations; ++i) {
        setup();
        auto t0 = std::chrono::steady_clock::now();
        run();
        auto t1 = std::chrono::steady_clock::now();
        uint64_t c = sum(i == o.warmup + o.iterations - 1);
        if (i == 0) check = c;
        else if (c != check) { std::fprintf(stderr, "%s: output changed between runs\n", name); std::exit(3); }
        if (i >= o.warmup) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) { return s[std::min(s.size() - 1, size_t(std::ceil(p * s.size())) - 1)]; };
    double mean = 0; for (double v : ms) mean += v; mean /= ms.size();
    double var = 0; for (double v : ms) var += (v - mean) * (v - mean); var /= std::max<size_t>(1, ms.size() - 1);
    std::printf("{\"workload\": \"%s\", \"iterations\": %zu, \"median_ms\": %.4f, \"p95_ms\": %.4f, \"min_ms\": %.4f, "
                "\"mean_ms\": %.4f, \"stdev_ms\": %.4f, \"checksum\": \"%016llx\", \"samples_ms\": [",
                name, ms.size(), pct(.5), pct(.95), s.front(), mean, std::sqrt(var), (unsigned long long)check);
    for (size_t i = 0; i < ms.size(); ++i) std::printf("%s%.4f", i ? ", " : "", ms[i]);
    std::printf("]}\n");
    std::fflush(stdout);
}

// ---- cloth: a hanging sheet in a gust, two limbs in the way ------------------------------------------------------
void bench_cloth(const Options &o) {
    const int side = std::max(8, int(64 * std::sqrt(o.scale)));
    const size_t n = size_t(side) * side;
    std::vector<float> p0(3 * n), freedom(n, 1.f), pin(3 * n);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            size_t i = size_t(y) * side + x;
            p0[3 * i] = (x - side * .5f) * .02f; p0[3 * i + 1] = 0.f; p0[3 * i + 2] = 1.8f - y * .02f;
            if (y == 0) freedom[i] = 0.f;
        }
    pin = p0;
    std::vector<uint32_t> link, face;
    std::vector<float> rest, give;
    auto join = [&](size_t a, size_t b, float g) {
        link.push_back(uint32_t(a)); link.push_back(uint32_t(b));
        float dx = p0[3 * a] - p0[3 * b], dy = p0[3 * a + 1] - p0[3 * b + 1], dz = p0[3 * a + 2] - p0[3 * b + 2];
        rest.push_back(std::sqrt(dx * dx + dy * dy + dz * dz)); give.push_back(g);
    };
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            size_t i = size_t(y) * side + x;
            if (x + 1 < side) join(i, i + 1, 0.f);
            if (y + 1 < side) join(i, i + side, 0.f);
            if (x + 1 < side && y + 1 < side) {
                join(i, i + side + 1, 1e-6f); join(i + 1, i + side, 1e-6f);
                for (uint32_t v : {uint32_t(i), uint32_t(i + 1), uint32_t(i + side)}) face.push_back(v);
                for (uint32_t v : {uint32_t(i + 1), uint32_t(i + side + 1), uint32_t(i + side)}) face.push_back(v);
            }
        }
    const float body[2][8] = {{-.2f, .15f, 1.3f, .08f, -.15f, .15f, .7f, .06f}, {.25f, .1f, 1.2f, .07f, .3f, .1f, .6f, .05f}};
    std::vector<float> bodyFrom(body[0], body[0] + 16), bodyTo = bodyFrom;
    for (size_t k = 0; k < bodyTo.size(); k += 4) bodyTo[k + 1] -= .05f;
    std::vector<float> p, v;
    const int frames = 12;
    measure(o, "cloth", [&] { p = p0; v.assign(3 * n, 0.f); },
        [&] {
            for (int f = 0; f < frames; ++f) {
                ClothStep s{n, rest.size(), face.size() / 3, 2, p.data(), v.data(), freedom.data(), pin.data(), pin.data(),
                            link.data(), rest.data(), give.data(), face.data(), bodyFrom.data(), bodyTo.data(),
                            {2.5f, 1.f, 0.f}, .6f, f / 60.f, 1 / 60.f, 1.f, 1.f, .02f, .5f, 0.f, 24};
                ashen_cloth(&s);
            }
        },
        [&](bool last) { if (last) dump_bytes(o, "cloth", p.data(), p.size() * 4); return fnv(p.data(), p.size() * 4); });
}

// ---- bend: a skinned figure with hanging locks ------------------------------------------------------------------
void bench_bend(const Options &o) {
    const size_t n = size_t(160000 * o.scale), bones = 48;
    Rng r{0x9e3779b97f4a7c15ull};
    std::vector<float> pts(3 * n), nrm(3 * n), outp(3 * n), outn(3 * n);
    std::vector<CoreBind> bind(n);
    std::vector<CoreBone> bone(bones);
    for (size_t b = 0; b < bones; ++b) {
        CoreBone &o2 = bone[b];
        std::memset(&o2, 0, sizeof o2);
        float a = r.range(-.4f, .4f), c = std::cos(a), s = std::sin(a);
        float m[3][4] = {{c, -s, 0, r.range(-.05f, .05f)}, {s, c, 0, r.range(-.05f, .05f)}, {0, 0, 1, r.range(-.05f, .05f)}};
        std::memcpy(o2.now, m, sizeof m);
        o2.turn[2] = std::sin(a / 2); o2.turn[3] = std::cos(a / 2);
        for (int k = 0; k < 3; ++k) std::memcpy(o2.late[k], m, sizeof m);
        o2.swell[0] = r.range(0, .02f);
        o2.air[0] = r.range(-1, 1); o2.air[1] = r.range(-1, 1); o2.air[3] = r.range(0, 4);
        float z = b * .035f;
        float ends[2][4] = {{0, 0, z, .06f}, {0, 0, z + .035f, .05f}};
        std::memcpy(o2.round, ends, sizeof ends);
        o2.shape[0] = 1.f; o2.shape[1] = .3f; o2.shape[2] = .004f;
    }
    for (size_t i = 0; i < n; ++i) {
        float t = r.range(0, 6.2831853f), z = r.range(0, bones * .035f), rad = .07f;
        pts[3 * i] = rad * std::cos(t); pts[3 * i + 1] = rad * std::sin(t); pts[3 * i + 2] = z;
        nrm[3 * i] = std::cos(t); nrm[3 * i + 1] = std::sin(t); nrm[3 * i + 2] = 0;
        CoreBind &b = bind[i];
        size_t k0 = std::min<size_t>(bones - 1, size_t(z / .035f));
        size_t k1 = std::min<size_t>(bones - 1, k0 + 1);
        float w = r.unit();
        b.weight[0] = uint16_t(w * 65535); b.weight[1] = uint16_t((1 - w) * 65535); b.weight[2] = b.weight[3] = 0;
        b.bone[0] = uint8_t(k0); b.bone[1] = uint8_t(k1); b.bone[2] = b.bone[3] = 0;
        b.middle[0] = 0; b.middle[1] = 0; b.middle[2] = z;
        const bool lock = (i % 10) == 0;     // one point in ten hangs, as hair and fringes do
        b.loose = lock ? r.range(.2f, 1.f) : 0.f;
        b.fall = lock ? uint16_t(0x2E66) : 0; // 0.1 m as a half float
        b.own = uint16_t(r.next() >> 48);
    }
    std::vector<uint32_t> corners;
    for (size_t i = 0; i + 2 < n; i += 3) { corners.push_back(uint32_t(i)); corners.push_back(uint32_t(i + 1)); corners.push_back(uint32_t(i + 2)); }
    measure(o, "bend", [] {},
        [&] { ashen_bend(pts.data(), nrm.data(), bind.data(), bone.data(), bones, n, corners.data(), corners.size(), 1, outp.data(), outn.data()); },
        [&](bool last) {
            if (last) { dump_bytes(o, "bend_points", outp.data(), outp.size() * 4); dump_bytes(o, "bend_normals", outn.data(), outn.size() * 4); }
            return fnv(outn.data(), outn.size() * 4, fnv(outp.data(), outp.size() * 4));
        });
}

// ---- pictures: painting a hidden patch, and pulling soft edges tight ---------------------------------------------
std::vector<float> landscape(int w, int h, int channels) {
    std::vector<float> img(size_t(w) * h * channels);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < channels; ++c) {
                float u = x / float(w), v = y / float(h);
                img[(size_t(y) * w + x) * channels + c] = .5f + .25f * std::sin(9 * u + 3 * c) * std::cos(7 * v - c)
                                                          + .15f * std::sin(41 * u * v + c) + (v > .55f ? .1f : 0.f);
            }
    return img;
}

void bench_picture(const Options &o) {
    const int w = std::max(64, int(512 * std::sqrt(o.scale))), h = w * 3 / 4;
    std::vector<float> base = landscape(w, h, 4);                       // four floats a dot, as the library reads
    for (size_t i = 3; i < base.size(); i += 4) base[i] = 0.f;
    std::vector<uint8_t> hole(size_t(w) * h), known(size_t(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float dx = (x - w * .42f) / (w * .12f), dy = (y - h * .5f) / (h * .2f);
            bool in = dx * dx + dy * dy < 1.f;
            hole[size_t(y) * w + x] = in; known[size_t(y) * w + x] = !in;
        }
    std::vector<float> rgb;
    measure(o, "picture_fill", [&] { rgb = base; },
        [&] { ashen_picture_fill(rgb.data(), hole.data(), known.data(), w, h); },
        [&](bool last) { if (last) dump_bytes(o, "picture_fill", rgb.data(), rgb.size() * 4); return fnv(rgb.data(), rgb.size() * 4); });

    const int sw = std::max(64, int(1024 * std::sqrt(o.scale))), sh = sw;
    const std::vector<float> tone0 = landscape(sw, sh, 1);
    std::vector<float> tone;
    measure(o, "picture_sharpen", [&] { tone = tone0; },
        [&] { ashen_picture_sharpen(tone.data(), sw, sh, 7, .4f, 900.f); },
        [&](bool last) { if (last) dump_bytes(o, "picture_sharpen", tone.data(), tone.size() * 4); return fnv(tone.data(), tone.size() * 4); });
}

// ---- clay: a small sculpture meshed, then its distance field sampled ---------------------------------------------
std::vector<ClayStroke> sculpture() {
    std::vector<ClayStroke> s;
    auto stroke = [&](int mode, int shape, float x, float y, float z, float a0, float a1, float a2, float a3, float blend) {
        ClayStroke k;
        std::memset(&k, 0, sizeof k);
        k.mode = mode; k.shape = shape; k.group = 0; k.other = -1; k.blend = blend; k.amount = 1; k.width = .05f;
        k.detail = .01f;
        float m[12] = {1, 0, 0, -x, 0, 1, 0, -y, 0, 0, 1, -z};
        std::memcpy(k.m, m, sizeof m);
        k.a[0] = a0; k.a[1] = a1; k.a[2] = a2; k.a[3] = a3;
        k.look[0] = .7f; k.look[1] = .68f; k.look[2] = .64f; k.look[3] = .5f;
        k.reach = std::max({a0, a1, a2}) * 1.8f;
        s.push_back(k);
    };
    stroke(0, 0, 0, 0, .5f, .30f, .25f, .40f, 0, 0);       // body (ADD, BALL)
    stroke(0, 0, 0, 0, 1.0f, .16f, .16f, .18f, 0, .08f);   // head
    stroke(0, 2, .22f, 0, .55f, .06f, .06f, .25f, .03f, .06f);  // arm (BLOCK)
    stroke(0, 2, -.22f, 0, .55f, .06f, .06f, .25f, .03f, .06f);
    stroke(1, 0, 0, -.2f, .55f, .12f, .12f, .12f, 0, .03f);  // a hollow cut in front (CUT)
    stroke(0, 0, .1f, .0f, 1.05f, .04f, .04f, .04f, 0, .02f);
    return s;
}

void bench_clay(const Options &o) {
    const std::vector<ClayStroke> s = sculpture();
    const float data[4] = {0, 0, 0, 0};
    const float base[6] = {.7f, .68f, .64f, .5f, 0, 0};
    const float box[6] = {-.5f, -.5f, -.1f, .5f, .5f, 1.3f};
    const float cells[2] = {.08f, .006f / std::cbrt(std::max(o.scale, .05f))};
    std::vector<float> mp, mn, ml;
    std::vector<uint32_t> mi;
    measure(o, "clay_mesh", [] {},
        [&] {
            int64_t sizes[2] = {0, 0};
            ashen_clay(s.data(), int(s.size()), data, 1, 0, base, box, cells, sizes);
            mp.resize(3 * sizes[0]); mn.resize(3 * sizes[0]); ml.resize(6 * sizes[0]); mi.resize(sizes[1]);
            ashen_clay_take(mp.data(), mn.data(), ml.data(), mi.data());
        },
        [&](bool last) {
            if (last) { dump_bytes(o, "clay_mesh_points", mp.data(), mp.size() * 4); dump_bytes(o, "clay_mesh_ids", mi.data(), mi.size() * 4); }
            return fnv(mi.data(), mi.size() * 4, fnv(mp.data(), mp.size() * 4));
        });

    const size_t n = size_t(400000 * o.scale);
    Rng r{12345};
    std::vector<float> pts(3 * n), d(n);
    for (size_t i = 0; i < n; ++i) { pts[3 * i] = r.range(-.5f, .5f); pts[3 * i + 1] = r.range(-.5f, .5f); pts[3 * i + 2] = r.range(-.1f, 1.3f); }
    measure(o, "clay_field", [] {},
        [&] { ashen_clay_field(s.data(), int(s.size()), data, 1, 0, pts.data(), int64_t(n), .05f, d.data()); },
        [&](bool last) { if (last) dump_bytes(o, "clay_field", d.data(), d.size() * 4); return fnv(d.data(), d.size() * 4); });
}
} // namespace

int main(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--iterations") o.iterations = std::max(1, std::atoi(value().c_str()));
        else if (a == "--warmup") o.warmup = std::max(0, std::atoi(value().c_str()));
        else if (a == "--only") o.only = value();
        else if (a == "--dump") o.dump = value();
        else if (a == "--scale") o.scale = std::max(.01f, float(std::atof(value().c_str())));
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    bench_cloth(o);
    bench_bend(o);
    bench_picture(o);
    bench_clay(o);
    return 0;
}
