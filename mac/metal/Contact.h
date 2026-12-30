// Cloth that touches: itself, and a closed skin instead of capsules. Cloth.cpp steps it, and only for a sheet that asks.
//
// Every few steps a tree of boxes finds the corners near triangles and the edges near edges. Each pair keeps the direction
// that parts it until the next search. While all of one side stays ahead of all of the other along that direction, the two
// cannot have passed through each other, however they moved in between. That is checked last in every step.
#pragma once
#include <dispatch/dispatch.h>
#include <simd/simd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

struct ClothTouch {
    size_t skinPoints, skinFaces;
    const float *skinFrom, *skinTo;         // xyz per corner of the skin at either end of the step
    const uint32_t *skin;                   // three corners per triangle, counterclockwise from outside
    const float *flat;                      // xyz per particle as the sheet was made: what lay closer than apart may stay so
    float apart, away, slide;               // metres between layers, metres off the skin, friction between them
    int every;                              // steps between searches
    uint32_t left;                          // out: pairs that could not be kept apart
};

namespace contact {
using V = simd_float3;
template <class F> void each(size_t n, const F &fn) {
    dispatch_apply_f(n, DISPATCH_APPLY_AUTO, (void *)&fn, [](void *c, size_t i) { (*(const F *)c)(i); });
}
constexpr size_t PIECE = 512;

struct Box {
    V low{1e9f, 1e9f, 1e9f}, high{-1e9f, -1e9f, -1e9f};
    void take(V p) { low = simd_min(low, p); high = simd_max(high, p); }
    void take(const Box &b) { low = simd_min(low, b.low); high = simd_max(high, b.high); }
    void grow(float r) { low = low-r; high = high+r; }
    bool meets(const Box &b) const {
        return low.x <= b.high.x && low.y <= b.high.y && low.z <= b.high.z && b.low.x <= high.x && b.low.y <= high.y && b.low.z <= high.z;
    }
};

// The split stays as it was first made. Neighbours on a sheet stay neighbours, so later only the boxes change.
class Tree {
    struct Node { Box box; uint32_t first, count, right; };    // count is 0 above the leaves, and the left child comes next
    std::vector<Node> nodes;
    std::vector<uint32_t> order;
    void split(const std::vector<V> &at, uint32_t first, uint32_t count) {
        const size_t me = nodes.size();
        nodes.push_back({{}, first, count <= 4 ? count : 0, 0});
        if (count <= 4) return;
        Box b;
        for (uint32_t i = first; i < first+count; ++i) b.take(at[order[i]]);
        const V wide = b.high-b.low;
        const int axis = wide.x >= wide.y && wide.x >= wide.z ? 0 : wide.y >= wide.z ? 1 : 2;
        const uint32_t half = count/2;
        std::nth_element(order.begin()+first, order.begin()+first+half, order.begin()+first+count, [&](uint32_t i, uint32_t j) {
            const float a = at[i][axis], b = at[j][axis];
            return a < b || (a == b && i < j);
        });
        split(at, first, half);
        nodes[me].right = uint32_t(nodes.size());
        split(at, first+half, count-half);
    }
public:
    void plant(const std::vector<V> &at) {
        order.resize(at.size());
        std::iota(order.begin(), order.end(), 0u);
        nodes.clear();
        if (!at.empty()) split(at, 0, uint32_t(at.size()));
    }
    void fit(const std::vector<Box> &boxes) {
        for (size_t i = nodes.size(); i-- > 0;) {
            Node &n = nodes[i];
            n.box = {};
            if (n.count) for (uint32_t j = n.first; j < n.first+n.count; ++j) n.box.take(boxes[order[j]]);
            else { n.box.take(nodes[i+1].box); n.box.take(nodes[n.right].box); }
        }
    }
    template <class F> void find(const Box &b, const std::vector<Box> &boxes, const F &found) const {
        if (nodes.empty()) return;
        uint32_t stack[64], top = 0;
        stack[top++] = 0;
        while (top) {
            const uint32_t i = stack[--top];
            const Node &n = nodes[i];
            if (!n.box.meets(b)) continue;
            if (n.count) { for (uint32_t j = n.first; j < n.first+n.count; ++j) if (boxes[order[j]].meets(b)) found(order[j]); }
            else { stack[top++] = n.right; stack[top++] = i+1; }
        }
    }
};

// Where on a triangle p is nearest, as shares of its corners.
inline V nearest(V p, V a, V b, V c) {
    const V ab = b-a, ac = c-a, ap = p-a;
    const float d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return {1, 0, 0};
    const V bp = p-b;
    const float d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return {0, 1, 0};
    const float vc = d1*d4-d3*d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const float t = d1/std::max(d1-d3, 1e-20f); return {1-t, t, 0}; }
    const V cp = p-c;
    const float d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return {0, 0, 1};
    const float vb = d5*d2-d1*d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const float t = d2/std::max(d2-d6, 1e-20f); return {1-t, 0, t}; }
    const float va = d3*d6-d5*d4;
    if (va <= 0 && d4-d3 >= 0 && d5-d6 >= 0) { const float t = (d4-d3)/std::max(d4-d3+(d5-d6), 1e-20f); return {0, 1-t, t}; }
    const float all = std::max(va+vb+vc, 1e-20f);
    return {va/all, vb/all, vc/all};
}

// Where two edges are nearest, as the way along each.
inline std::array<float, 2> crossing(V a, V b, V c, V d) {
    const V u = b-a, v = d-c, w = a-c;
    const float uu = simd_dot(u, u), vv = simd_dot(v, v), uv = simd_dot(u, v), uw = simd_dot(u, w), vw = simd_dot(v, w);
    const float even = uu*vv-uv*uv;
    float s = even > 1e-6f*uu*vv ? simd_clamp((uv*vw-uw*vv)/even, 0.f, 1.f) : .5f;
    float t = vv > 1e-16f ? (uv*s+vw)/vv : 0.f;
    if (t < 0 || t > 1) { t = simd_clamp(t, 0.f, 1.f); s = uu > 1e-16f ? simd_clamp((uv*t-uw)/uu, 0.f, 1.f) : 0.f; }
    return {s, t};
}

struct Pair {
    uint32_t id[4];
    float share[4];                         // how much each corner counts, positive on the side n points to
    V n;
    float gap, now, pull;                   // wanted distance, distance when found, 1 over what moves
    int ahead;                              // corners on the side n points to: 1 of a corner and triangle, 2 of two edges
};
struct Rest {
    uint32_t particle, face;
    V share, n;
    float now;                              // height over the skin when found, less than nothing inside
};

class Touching {
    const ClothTouch &c;
    const size_t particles, faces;
    const float wide;                                           // pairs closer than this are listed
    const float *freedom;
    const uint32_t *face;
    std::vector<uint32_t> edge;
    std::vector<V> flat, skinNow, skinWas;
    std::vector<Box> triangles, edges, skins;
    Tree triangleTree, edgeTree, skinTree;
    std::vector<V> cornerNormal, edgeNormal, faceNormal;        // of the skin, to tell inside from outside
    std::vector<uint32_t> skinEdge;                             // the edge opposite each corner of a skin triangle
    struct Way { V sum; float count; bool held; };
    std::vector<Pair> pairs, tight;
    std::vector<uint32_t> lump, caught;
    std::vector<Way> ways;
    std::vector<Rest> rests;
    std::vector<float> deep;                                    // how far under the skin a particle was last found
    std::vector<uint32_t> used;                                 // corners that belong to some triangle
    float since = 0;                                            // seconds from the last search
    std::vector<V> from, going;                                 // where all were then, and how fast
    bool again = false;

    V flatPoint(size_t i) const { return {c.flat[3*i], c.flat[3*i+1], c.flat[3*i+2]}; }

    template <class T, class F> static void gather(size_t n, std::vector<T> &all, const F &look) {
        std::vector<std::vector<T>> some((n+PIECE-1)/PIECE);
        each(some.size(), [&](size_t k) { for (size_t i = k*PIECE; i < std::min(n, (k+1)*PIECE); ++i) look(i, some[k]); });
        all.clear();
        for (auto &s : some) all.insert(all.end(), s.begin(), s.end());
    }

    void keep(std::vector<Pair> &out, Pair q, const std::vector<V> &p, const std::vector<V> &v, float ahead, V flatApart) const {
        V d{0, 0, 0}, moving{0, 0, 0};
        for (int k = 0; k < 4; ++k) { d += p[q.id[k]]*q.share[k]; moving += v[q.id[k]]*q.share[k]; }
        const float far = simd_length(d);
        if (far > wide+simd_length(moving)*ahead*1.5f || far < 1e-7f) return;
        q.n = d/far;
        q.now = far;
        q.gap = std::min(c.apart, .7f*simd_length(flatApart));
        float sum = 0;
        for (int k = 0; k < 4; ++k) sum += freedom[q.id[k]]*q.share[k]*q.share[k];
        if (sum <= 1e-9f) return;
        q.pull = 1/sum;
        out.push_back(q);
    }

    void normals(const std::vector<V> &s) {
        std::fill(cornerNormal.begin(), cornerNormal.end(), V{0, 0, 0});
        std::fill(edgeNormal.begin(), edgeNormal.end(), V{0, 0, 0});
        for (size_t f = 0; f < c.skinFaces; ++f) {
            const uint32_t *id = c.skin+3*f;
            const V cross = simd_cross(s[id[1]]-s[id[0]], s[id[2]]-s[id[0]]);
            const V n = cross/std::max(simd_length(cross), 1e-20f);
            faceNormal[f] = n;
            for (int k = 0; k < 3; ++k) {
                const V a = s[id[(k+1)%3]]-s[id[k]], b = s[id[(k+2)%3]]-s[id[k]];
                const float cosine = simd_dot(a, b)/std::max(simd_length(a)*simd_length(b), 1e-20f);
                cornerNormal[id[k]] += n*std::acos(simd_clamp(cosine, -1.f, 1.f));
                edgeNormal[skinEdge[3*f+k]] += n;
            }
        }
    }

public:
    Touching(const ClothTouch &touch, size_t count, const float *free, size_t faceCount, const uint32_t *ids)
        : c(touch), particles(count), faces(faceCount), wide(std::max(touch.apart+.001f, .007f)), freedom(free), face(ids) {
        const auto pairsOf = [](const uint32_t *id, size_t n, std::vector<uint32_t> *which) {
            std::vector<std::array<uint32_t, 3>> all;
            for (size_t f = 0; f < n; ++f) for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t a = id[3*f+(k+1)%3], b = id[3*f+(k+2)%3];
                all.push_back({std::min(a, b), std::max(a, b), uint32_t(3*f+k)});
            }
            std::sort(all.begin(), all.end());
            std::vector<uint32_t> out;
            if (which) which->resize(3*n);
            for (size_t i = 0; i < all.size(); ++i) {
                if (!i || all[i][0] != all[i-1][0] || all[i][1] != all[i-1][1]) { out.push_back(all[i][0]); out.push_back(all[i][1]); }
                if (which) (*which)[all[i][2]] = uint32_t(out.size()/2-1);
            }
            return out;
        };
        if (c.apart > 0) {
            edge = pairsOf(face, faces, nullptr);
            for (size_t i = 0; i < particles; ++i) flat.push_back(flatPoint(i));
            std::vector<V> middle;
            for (size_t f = 0; f < faces; ++f) middle.push_back((flat[face[3*f]]+flat[face[3*f+1]]+flat[face[3*f+2]])/3.f);
            triangleTree.plant(middle);
            middle.clear();
            for (size_t e = 0; e < edge.size(); e += 2) middle.push_back((flat[edge[e]]+flat[edge[e+1]])/2.f);
            edgeTree.plant(middle);
            triangles.resize(faces);
            edges.resize(edge.size()/2);
            std::vector<char> in(particles);
            for (size_t i = 0; i < 3*faces; ++i) in[face[i]] = 1;
            for (size_t i = 0; i < particles; ++i) if (in[i]) used.push_back(uint32_t(i));
        }
        if (c.skinFaces) {
            edgeNormal.resize(pairsOf(c.skin, c.skinFaces, &skinEdge).size()/2);
            cornerNormal.resize(c.skinPoints);
            faceNormal.resize(c.skinFaces);
            skins.resize(c.skinFaces);
            skinNow.resize(c.skinPoints);
            deep.assign(particles, -DEPTH);
            move(0);
            std::vector<V> middle;
            for (size_t f = 0; f < c.skinFaces; ++f) middle.push_back((skinNow[c.skin[3*f]]+skinNow[c.skin[3*f+1]]+skinNow[c.skin[3*f+2]])/3.f);
            skinTree.plant(middle);
        }
    }

    // The skin at a share k of the step.
    void move(float k) {
        skinWas = skinNow;
        for (size_t i = 0; i < c.skinPoints; ++i)
            skinNow[i] = V{c.skinFrom[3*i], c.skinFrom[3*i+1], c.skinFrom[3*i+2]}*(1-k)+V{c.skinTo[3*i], c.skinTo[3*i+1], c.skinTo[3*i+2]}*k;
    }

    // What may touch within the next `ahead` seconds.
    void search(const std::vector<V> &p, const std::vector<V> &v, float ahead, float seconds) {
        since = 0;
        from = p;
        going = v;
        again = false;
        // What all of it does together brings nothing closer.
        V drift{0, 0, 0};
        for (const V &q : v) drift += q/float(particles);
        if (c.apart > 0) {
            const float reach = wide/2;
            const auto swept = [&](const uint32_t *id, int n) {
                Box b;
                for (int k = 0; k < n; ++k) { b.take(p[id[k]]); b.take(p[id[k]]+(v[id[k]]-drift)*(ahead*1.5f)); }
                b.grow(reach);
                return b;
            };
            each((faces+PIECE-1)/PIECE, [&](size_t j) { for (size_t f = j*PIECE; f < std::min(faces, (j+1)*PIECE); ++f) triangles[f] = swept(face+3*f, 3); });
            each((edges.size()+PIECE-1)/PIECE, [&](size_t j) { for (size_t e = j*PIECE; e < std::min(edges.size(), (j+1)*PIECE); ++e) edges[e] = swept(&edge[2*e], 2); });
            triangleTree.fit(triangles);
            edgeTree.fit(edges);
            std::vector<Pair> more;
            gather(used.size(), pairs, [&](size_t u, std::vector<Pair> &out) {
                const uint32_t i = used[u];
                triangleTree.find(swept(&i, 1), triangles, [&](uint32_t f) {
                    const uint32_t *id = face+3*f;
                    if (id[0] == i || id[1] == i || id[2] == i) return;
                    const V s = nearest(p[i], p[id[0]], p[id[1]], p[id[2]]), r = nearest(flat[i], flat[id[0]], flat[id[1]], flat[id[2]]);
                    keep(out, {{i, id[0], id[1], id[2]}, {1, -s.x, -s.y, -s.z}, {}, 0, 0, 0, 1}, p, v, ahead,
                         flat[i]-(flat[id[0]]*r.x+flat[id[1]]*r.y+flat[id[2]]*r.z));
                });
            });
            gather(edges.size(), more, [&](size_t e, std::vector<Pair> &out) {
                const uint32_t a = edge[2*e], b = edge[2*e+1];
                edgeTree.find(edges[e], edges, [&](uint32_t o) {
                    const uint32_t g = edge[2*o], h = edge[2*o+1];
                    if (o <= e || a == g || a == h || b == g || b == h) return;
                    const auto [s, t] = crossing(p[a], p[b], p[g], p[h]);
                    const auto [q, r] = crossing(flat[a], flat[b], flat[g], flat[h]);
                    keep(out, {{a, b, g, h}, {1-s, s, t-1, -t}, {}, 0, 0, 0, 2}, p, v, ahead,
                         flat[a]*(1-q)+flat[b]*q-flat[g]*(1-r)-flat[h]*r);
                });
            });
            pairs.insert(pairs.end(), more.begin(), more.end());
        }
        if (c.skinFaces) {
            normals(skinNow);
            for (size_t f = 0; f < c.skinFaces; ++f) {
                skins[f] = {};
                for (int k = 0; k < 3; ++k) skins[f].take(skinNow[c.skin[3*f+k]]);
            }
            skinTree.fit(skins);
            // How fast the skin itself moves, corner by corner.
            const auto speed = [&](size_t i) { return V{c.skinTo[3*i]-c.skinFrom[3*i], c.skinTo[3*i+1]-c.skinFrom[3*i+1], c.skinTo[3*i+2]-c.skinFrom[3*i+2]}/seconds; };
            // The skin may come to a particle that hangs still.
            float quick = 0;
            for (size_t i = 0; i < c.skinPoints; ++i) quick = std::max(quick, simd_length(speed(i)-drift));
            gather(particles, rests, [&](size_t i, std::vector<Rest> &out) {
                if (freedom[i] <= 0) return;
                struct Near { float d; uint32_t f; V s, off; };
                Near best{1e9f, 0, {}, {}};
                std::vector<Near> close;
                const auto look = [&](float r) {
                    Box b;
                    b.take(p[i]);
                    b.grow(r);
                    close.clear();
                    best.d = 1e9f;
                    skinTree.find(b, skins, [&](uint32_t f) {
                        const uint32_t *id = c.skin+3*f;
                        const V s = nearest(p[i], skinNow[id[0]], skinNow[id[1]], skinNow[id[2]]);
                        const V off = p[i]-(skinNow[id[0]]*s.x+skinNow[id[1]]*s.y+skinNow[id[2]]*s.z);
                        const Near q{simd_length(off), f, s, off};
                        close.push_back(q);
                        if (q.d < best.d || (q.d == best.d && f < best.f)) best = q;
                    });
                };
                // Once it is known how deep a particle lies, only what it can reach by the next search matters.
                const float reach = std::min(DEPTH, std::max(0.f, -deep[i]))+c.away+(simd_length(v[i]-drift)+quick)*ahead*1.5f+.003f;
                deep[i] = 0;
                look(reach);
                if (best.d > reach) return;
                const auto height = [&](const Near &q, V &n) {
                    const uint32_t *id = c.skin+3*q.f;
                    const float s[3] = {q.s.x, q.s.y, q.s.z};
                    int none = 0, last = 0, full = 0;
                    for (int k = 0; k < 3; ++k) { if (s[k] < 1e-5f) { ++none; last = k; } else full = k; }
                    const V up = none == 0 ? faceNormal[q.f] : none == 1 ? edgeNormal[skinEdge[3*q.f+last]] : cornerNormal[id[full]];
                    const float side = simd_dot(q.off, up) < 0 ? -1.f : 1.f;
                    n = q.d > 1e-5f ? q.off*(side/q.d) : faceNormal[q.f];
                    return side*q.d;
                };
                const auto rest = [&](const Near &q, V n, float h) {
                    const uint32_t *id = c.skin+3*q.f;
                    const V moving = v[i]-(speed(id[0])*q.s.x+speed(id[1])*q.s.y+speed(id[2])*q.s.z);
                    if (h < c.away+simd_length(moving)*ahead*1.5f+.001f) out.push_back({uint32_t(i), q.f, q.s, n, h});
                };
                V sides[4];
                const float h = height(best, sides[0]);
                deep[i] = std::min(0.f, h);
                rest(best, sides[0], h);
                if (h <= 0) return;
                // Its nearest point tells the side of the skin only where nothing else is nearer, so the others count from outside.
                // In a crease, or between an arm and the trunk, there are more sides to stay off.
                std::sort(close.begin(), close.end(), [](const Near &a, const Near &b) { return a.d < b.d || (a.d == b.d && a.f < b.f); });
                int count = 1;
                for (const Near &q : close) {
                    if (count == 4) break;
                    if (q.d < 1e-6f || simd_dot(q.off, faceNormal[q.f]) <= 0) continue;
                    const V n = q.off/q.d;
                    bool same = false;
                    for (int k = 0; k < count; ++k) same |= simd_dot(n, sides[k]) > .7f;
                    if (same) continue;
                    sides[count++] = n;
                    rest(q, n, q.d);
                }
            });
        }
    }

    // Pairs that were too far to list stay clear while every particle keeps near the way it was going. Who leaves it is
    // stopped for one step, and then all look around again.
    bool astray() const { return again; }
    void stay(std::vector<V> &p) {
        if (c.apart <= 0) return;
        const float most = .45f*wide;
        for (size_t i = 0; i < particles; ++i) if (freedom[i] > 0) {
            const V way = from[i]+going[i]*since, off = p[i]-way;
            const float far = simd_length(off);
            if (far > .75f*most) again = true;
            if (far > most) p[i] = way+off*(most/far);
        }
    }

    // Push apart what came too close, and let it drag on what it lies against.
    void solve(std::vector<V> &p, const std::vector<V> &old, float h) {
        since += h;
        for (int pass = 0; pass < 3; ++pass) for (const Pair &q : pairs) {
            float far = 0;
            for (int k = 0; k < 4; ++k) far += simd_dot(p[q.id[k]], q.n)*q.share[k];
            // Layers found too close move apart slowly. Pushed out at once they would fly.
            const float want = std::min(q.gap, q.now+PART*since);
            if (far >= want) continue;
            const float push = want-far;
            V slip{0, 0, 0};
            for (int k = 0; k < 4; ++k) slip += (p[q.id[k]]-old[q.id[k]])*q.share[k];
            slip -= q.n*simd_dot(slip, q.n);
            const float along = simd_length(slip);
            V move = q.n*push;
            if (along > 1e-9f) move -= slip*std::min(1.f, c.slide*push/along);
            for (int k = 0; k < 4; ++k) p[q.id[k]] += move*(freedom[q.id[k]]*q.share[k]*q.pull);
        }
        for (const Rest &r : rests) {
            const uint32_t *id = c.skin+3*r.face;
            const V on = skinNow[id[0]]*r.share.x+skinNow[id[1]]*r.share.y+skinNow[id[2]]*r.share.z;
            const float far = simd_dot(p[r.particle]-on, r.n), want = std::min(c.away, r.now+PART*since);
            if (far >= want) continue;
            const float push = want-far;
            const V was = skinWas[id[0]]*r.share.x+skinWas[id[1]]*r.share.y+skinWas[id[2]]*r.share.z;
            V slip = (p[r.particle]-old[r.particle])-(on-was);
            slip -= r.n*simd_dot(slip, r.n);
            const float along = simd_length(slip);
            p[r.particle] += r.n*push;
            if (along > 1e-9f) p[r.particle] -= slip*std::min(1.f, c.slide*push/along);
        }
    }

    // Nothing leaves a step on the wrong side of what it was near.
    void part(std::vector<V> &p, const std::vector<V> &old) {
        // Only pairs that are close now can be parted wrongly by moving others a little.
        tight.clear();
        for (const Pair &q : pairs) {
            float low = 1e9f, high = -1e9f;
            for (int k = 0; k < 4; ++k) {
                const float s = simd_dot(p[q.id[k]], q.n);
                if (k < q.ahead) low = std::min(low, s); else high = std::max(high, s);
            }
            if (low-high < .5f*c.apart) tight.push_back(q);
        }
        const auto apart = [&](const Pair &q, int &a, int &b) {
            float low = 1e9f, high = -1e9f;
            for (int k = 0; k < 4; ++k) {
                const float s = simd_dot(p[q.id[k]], q.n);
                if (k < q.ahead ? s < low : s > high) { (k < q.ahead ? low : high) = s; (k < q.ahead ? a : b) = k; }
            }
            return low-high;
        };
        const auto least = [](const Pair &q) { return std::min(.25f*q.gap, q.now*.98f); };
        int a = 0, b = 0;
        for (int round = 0; round < 12; ++round) {
            bool bad = false;
            for (const Pair &q : tight) for (int pass = 0; pass < 4; ++pass) {
                const float far = apart(q, a, b), want = least(q), wa = freedom[q.id[a]], wb = freedom[q.id[b]];
                if (far >= want || wa+wb <= 0) break;
                bad = true;
                const V move = q.n*((want*1.05f-far)/(wa+wb));
                p[q.id[a]] += move*wa;
                p[q.id[b]] -= move*wb;
            }
            if (!bad) return;
        }
        // Still caught: all that hold each other go on as one, which keeps them as far apart as they were.
        lump.resize(particles);
        std::iota(lump.begin(), lump.end(), 0u);
        const auto top = [&](uint32_t i) { while (lump[i] != i) i = lump[i] = lump[lump[i]]; return i; };
        caught.clear();
        for (int round = 0; round < 40; ++round) {
            uint32_t bad = 0;
            for (const Pair &q : round ? pairs : tight) {
                if (apart(q, a, b) > .3f*least(q)) continue;
                ++bad;
                for (int k = 0; k < 4; ++k) {
                    caught.push_back(q.id[k]);
                    const uint32_t i = top(q.id[0]), j = top(q.id[k]);
                    lump[std::max(i, j)] = std::min(i, j);
                }
            }
            if (!bad) return;
            std::sort(caught.begin(), caught.end());
            caught.erase(std::unique(caught.begin(), caught.end()), caught.end());
            ways.assign(caught.size(), {V{0, 0, 0}, 0.f, false});
            const auto way = [&](uint32_t i) -> Way & { return ways[std::lower_bound(caught.begin(), caught.end(), top(i))-caught.begin()]; };
            for (const uint32_t i : caught) {
                Way &w = way(i);
                const bool held = freedom[i] <= 0;
                if (held && !w.held) w = {V{0, 0, 0}, 0.f, true};
                if (held == w.held) { w.sum += p[i]-old[i]; ++w.count; }
            }
            for (const uint32_t i : caught) if (freedom[i] > 0) { const Way &w = way(i); p[i] = old[i]+w.sum/w.count; }
            if (round == 39) left += bad;
        }
    }
    uint32_t left = 0;

private:
    static constexpr float PART = .3f, DEPTH = .03f;            // metres a second, metres under the skin still found
};
} // namespace contact
