// Cloth and hair for Studio figures. Particles joined by lengths that refuse to
// stretch, stepped many times a frame, pushed by the air and stopped by bodies.
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "Contact.h"

using V = simd_float3;

static inline V load(const float *p) { return {p[0], p[1], p[2]}; }
static inline void store(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

struct ClothStep {
    size_t particles, links, faces, bodies;
    float *position, *velocity;             // xyz per particle, updated in place
    const float *freedom;                   // inverse mass, 0 follows the pins
    const float *pinFrom, *pinTo;           // xyz per particle at either end of the step
    const uint32_t *link;                   // two particles per link
    const float *rest, *give;               // length in metres and compliance
    const uint32_t *face;                   // three particles per triangle, for the air
    const float *bodyFrom, *bodyTo;         // tapered capsules: a, radius, b, radius
    float wind[3];
    float gust, time, seconds, weight, lift, damping, grip, floor;
    int steps;
    ClothTouch *touch;                      // null for a sheet that passes through itself and only knows capsules
    const float *seatFrom, *seatTo;         // the way out of the body under each pin, and how far past the pin there is room. Null without a body
    float rub;                              // how much of what a particle does unlike those beside it is lost in the threads, each small step
};

// Eddies that drift with the air. Two scales are enough to break up a sheet.
static inline V eddy(V p, V wind, float t) {
    const V q = p - wind*t*.55f;
    const V a = {std::sin(q.y*3.1f + t*2.3f) + .5f*std::sin(q.z*7.9f - t*5.1f),
                 std::sin(q.z*3.7f - t*1.9f) + .5f*std::sin(q.x*8.3f + t*4.3f),
                 std::sin(q.x*2.9f + t*2.7f) + .5f*std::sin(q.y*9.1f - t*5.7f)};
    return a;
}

// A capsule can reach a triangle between three clear corners. Find where its
// ends meet the face or its side meets an edge, then share that push.
static void part(V *p, const uint32_t *id, const float *freedom, V a, V b, float ra, float rb) {
    const V x = p[id[0]], y = p[id[1]], z = p[id[2]];
    const V cross = simd_cross(y-x, z-x);
    const float area = simd_length(cross);
    if (area < 1e-9f) return;
    const V normal = cross/area;
    const float da = simd_dot(a-x, normal), db = simd_dot(b-x, normal);
    if ((da >= ra && db >= rb) || (da <= -ra && db <= -rb)) return;
    V share{}, push{};
    float deep = 0;
    auto tryAt = [&](V w, float t) {
        const V out = (x-a)+(y-x)*w.y+(z-x)*w.z-(b-a)*t;
        const float r = ra+(rb-ra)*t, d = simd_length(out);
        if (r-d <= deep) return;
        deep = r-d;
        share = w;
        push = d > 1e-7f ? out*(deep/d) : normal*deep;
    };
    if (da*db < 0) {
        const float t = da/(da-db);
        tryAt(contact::nearest(a+(b-a)*t, x, y, z), t);
    }
    tryAt(contact::nearest(a, x, y, z), 0);
    tryAt(contact::nearest(b, x, y, z), 1);
    for (int i = 0; i < 3; ++i) {
        const int j = (i+1)%3;
        const auto [s, t] = contact::crossing(p[id[i]], p[id[j]], a, b);
        V w{};
        w[i] = 1-s; w[j] = s;
        tryAt(w, t);
    }
    if (deep <= 0) return;
    const V move = share*V{freedom[id[0]], freedom[id[1]], freedom[id[2]]};
    const float sum = simd_dot(move, share);
    if (sum > 0) for (int i = 0; i < 3; ++i) p[id[i]] += push*(move[i]/std::max(sum, .25f));
}

extern "C" void ashen_cloth(const ClothStep *input) {
    const ClothStep &c = *input;
    const float h = c.seconds/c.steps, stiff = 1.f/(h*h);
    const V wind = {c.wind[0], c.wind[1], c.wind[2]};
    const float speed = simd_length(wind);
    std::vector<V> p(c.particles), v(c.particles), old(c.particles), push(c.particles);
    constexpr size_t batch = 16;
    std::vector<contact::Box> knots(c.bodies ? (c.particles+batch-1)/batch : 0);
    struct Capsule { contact::Box box; V a, b; float ra, rb; };
    std::vector<Capsule> bodies(c.faces ? c.bodies : 0);
    for (size_t i = 0; i < c.particles; ++i) { p[i] = load(c.position+3*i); v[i] = load(c.velocity+3*i); }
    std::unique_ptr<contact::Touching> touching;
    int due = 0;
    if (c.touch) touching = std::make_unique<contact::Touching>(*c.touch, c.particles, c.freedom, c.faces, c.face);
    // Each particle against the middle of its neighbours, and that once more: a buzz from knot to knot goes, a fold and a swing stay.
    std::vector<V> odd(c.rub > 0 ? c.particles : 0), sum(odd.size());
    std::vector<float> beside(odd.size());
    if (c.rub > 0) for (size_t f = 0; f < 3*c.faces; ++f) beside[c.face[f]] += 2;
    const auto unlike = [&](const std::vector<V> &from) {
        std::fill(sum.begin(), sum.end(), V{0, 0, 0});
        for (size_t f = 0; f < c.faces; ++f) {
            const uint32_t *id = c.face+3*f;
            const V all = from[id[0]]+from[id[1]]+from[id[2]];
            for (int j = 0; j < 3; ++j) sum[id[j]] += from[id[j]]*3.f-all;
        }
        for (size_t i = 0; i < c.particles; ++i) odd[i] = beside[i] > 0 ? sum[i]/beside[i] : V{0, 0, 0};
    };
    for (int step = 0; step < c.steps; ++step) {
        const float k = float(step+1)/c.steps, t = c.time + k*c.seconds;
        std::fill(push.begin(), push.end(), V{0, 0, 0});
        if (step % 4 == 0 || c.steps < 8) {
            for (size_t f = 0; f < c.faces; ++f) {
                const uint32_t *id = c.face + 3*f;
                const V cross = simd_cross(p[id[1]]-p[id[0]], p[id[2]]-p[id[0]]);
                const float twice = simd_length(cross);
                if (twice < 1e-9f) continue;
                const V n = cross/twice, centre = (p[id[0]]+p[id[1]]+p[id[2]])/3.f;
                const V air = wind + eddy(centre, wind, t)*(speed*c.gust) - (v[id[0]]+v[id[1]]+v[id[2]])/3.f;
                // Pressure across the sheet, and a little drag along it.
                const float across = simd_dot(air, n);
                const V force = (n*(across*std::fabs(across)*.62f) + air*(simd_length(air)*.02f))*(twice*.5f*c.lift);
                for (int j = 0; j < 3; ++j) push[id[j]] += force/3.f;
            }
        }
        if (touching) {
            if (!due || touching->astray()) { touching->search(p, v, h*c.touch->every, c.seconds); due = c.touch->every; }
            --due;
            touching->move(k);
        }
        const float kick = (c.steps < 8 ? 1.f : 4.f)*h, keep = std::exp(-c.damping*h);
        for (size_t i = 0; i < c.particles; ++i) {
            old[i] = p[i];
            if (c.freedom[i] <= 0) {
                p[i] = load(c.pinFrom+3*i)*(1-k) + load(c.pinTo+3*i)*k;
                continue;
            }
            v[i] = v[i]*keep + push[i]*(kick*c.freedom[i]/c.weight) + V{0, 0, -9.81f*h};
            // Nothing in a coat should outrun the gust that moved it.
            const float fast = simd_length(v[i]);
            if (fast > 30.f) v[i] *= 30.f/fast;
            p[i] += v[i]*h;
        }
        for (size_t j = 0; j < c.links; ++j) {
            const uint32_t a = c.link[2*j], b = c.link[2*j+1];
            const float wa = c.freedom[a], wb = c.freedom[b];
            const V d = p[b]-p[a];
            const float length = simd_length(d), sum = wa + wb + c.give[j]*stiff;
            if (length < 1e-9f || wa + wb <= 0) continue;
            const V move = d*((length-c.rest[j])/(length*sum));
            p[a] += move*wa;
            p[b] -= move*wb;
        }
        // Held in every small step, so what lies on the body rests there and does not tremble. A leg can push it back in, so it comes out once more after the legs.
        const auto sit = [&](bool rub) { if (c.seatFrom) for (size_t i = 0; i < c.particles; ++i) {
            if (c.freedom[i] <= 0) continue;
            const float *s = c.seatFrom+4*i, *e = c.seatTo+4*i;
            const V from = load(c.pinFrom+3*i), to = load(c.pinTo+3*i), way = load(s)*(1-k)+load(e)*k;
            const float long_ = simd_length(way);
            if (long_ < 1e-6f) continue;
            const V n = way/long_;
            const float room = s[3]*(1-k)+e[3]*k, deep = -room-simd_dot(p[i]-(from*(1-k)+to*k), n);
            if (deep <= 0) continue;
            p[i] += n*deep;
            if (!rub) continue;
            const V slip = (p[i]-old[i])-(to-from)/float(c.steps);
            p[i] -= (slip-n*simd_dot(slip, n))*std::max(c.grip, 1-room/.06f);      // what fits tight turns with the body
        } };
        sit(true);
        if (c.bodies) {
            std::fill(knots.begin(), knots.end(), contact::Box{});
            for (size_t i = 0; i < c.particles; ++i) if (c.freedom[i] > 0) knots[i/batch].take(p[i]);
        }
        const bool between = !bodies.empty() && (step%4 == 3 || step+1 == c.steps);
        for (size_t j = 0; j < c.bodies; ++j) {
            const float *s = c.bodyFrom+8*j, *e = c.bodyTo+8*j;
            const V a = load(s)*(1-k)+load(e)*k, b = load(s+4)*(1-k)+load(e+4)*k, axis = b-a;
            const V was = load(e)-load(s), ends = load(e+4)-load(s+4);
            const float ra = s[3]*(1-k)+e[3]*k, rb = s[7]*(1-k)+e[7]*k, length = std::max(1e-9f, simd_length_squared(axis));
            const V low = simd_min(a-ra, b-rb), high = simd_max(a+ra, b+rb);
            const contact::Box box{low, high};
            if (between) bodies[j] = {box, a, b, ra, rb};
            for (size_t i = 0; i < c.particles; ++i) {
                if (i%batch == 0 && !knots[i/batch].meets(box)) { i += batch-1; continue; }
                if (c.freedom[i] <= 0 || simd_any(p[i] < low) || simd_any(p[i] > high)) continue;
                const float u = simd_clamp(simd_dot(p[i]-a, axis)/length, 0.f, 1.f);
                const V out = p[i]-(a+axis*u);
                const float r = ra+(rb-ra)*u, d = simd_length(out);
                if (d >= r || d < 1e-7f) continue;
                const V n = out/d;
                p[i] += n*(r-d);
                // Wool holds on to what it lies against.
                const V body = (was*(1-u)+ends*u)/float(c.steps), slip = (p[i]-old[i])-body;
                p[i] -= (slip-n*simd_dot(slip, n))*c.grip;
                knots[i/batch].take(p[i]);
            }
        }
        // Neighbours in the net usually share a row. Skip whole stretches away from the legs.
        if (between) for (size_t first = 0; first < c.faces; first += batch) {
            const size_t end = std::min(first+batch, c.faces);
            contact::Box row;
            for (size_t i = 3*first; i < 3*end; ++i) row.take(p[c.face[i]]);
            for (const auto &body : bodies) if (row.meets(body.box)) {
                for (size_t i = first; i < end; ++i) {
                    const uint32_t *id = c.face+3*i;
                    contact::Box bounds;
                    for (int m = 0; m < 3; ++m) bounds.take(p[id[m]]);
                    if (!bounds.meets(body.box)) continue;
                    part(p.data(), id, c.freedom, body.a, body.b, body.ra, body.rb);
                    for (int m = 0; m < 3; ++m) row.take(p[id[m]]);
                }
            }
        }
        if (c.bodies) sit(false);
        if (touching) touching->solve(p, old, h);
        for (size_t i = 0; i < c.particles; ++i) {
            if (c.freedom[i] > 0 && p[i].z < c.floor) {
                p[i].z = c.floor;
                p[i].x += (old[i].x-p[i].x)*.5f;
                p[i].y += (old[i].y-p[i].y)*.5f;
            }
        }
        if (touching) { touching->stay(p); touching->part(p, old); }
        for (size_t i = 0; i < c.particles; ++i) v[i] = (p[i]-old[i])/h;
        if (c.rub > 0) {
            unlike(v); unlike(odd);
            for (size_t i = 0; i < c.particles; ++i) if (c.freedom[i] > 0) v[i] -= odd[i]*c.rub;
        }
    }
    if (touching) c.touch->left = touching->left;
    for (size_t i = 0; i < c.particles; ++i) { store(c.position+3*i, p[i]); store(c.velocity+3*i, v[i]); }
}
