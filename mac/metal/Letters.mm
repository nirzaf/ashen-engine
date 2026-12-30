// Letters as closed solids. CoreText chooses and places the glyphs of a line and CoreGraphics joins
// their outlines. Here the outlines are moved in for the rounded edge, and all of it is cut into triangles.
// Lengths are thousandths of the height of a capital letter. x runs right and y up, as on paper.
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr double Cap = 1000;          // the height of a capital letter
constexpr double Fine = .1;           // how far a chord may leave its curve
constexpr double Pi = 3.14159265358979;

struct V { double x, y; };
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y}; }
V operator*(V a, double k) { return {a.x*k, a.y*k}; }
double dot(V a, V b) { return a.x*b.x + a.y*b.y; }
double cross(V a, V b) { return a.x*b.y - a.y*b.x; }
double length(V a) { return std::hypot(a.x, a.y); }
V unit(V a) { double l = length(a); return l > 1e-12 ? a*(1/l) : V{0, 0}; }
V right(V a) { return {a.y, -a.x}; }  // the way out of a letter that lies left of its outline

// ---- fonts --------------------------------------------------------------------------------------
struct Path {
    CGPathRef path;
    explicit Path(CGPathRef p = nullptr) : path(p) {}
    Path(Path &&o) : path(o.path) { o.path = nullptr; }
    Path &operator=(Path &&o) { std::swap(path, o.path); return *this; }
    ~Path() { CGPathRelease(path); }
};

std::mutex door;                       // the two lists below only grow
NSMutableArray *listed, *opened;       // the fonts of this Mac, and the ones in use at their size

NSArray *listFonts() {
    if (listed) return listed;
    listed = [NSMutableArray new], opened = [NSMutableArray new];
    CTFontCollectionRef every = CTFontCollectionCreateFromAvailableFonts(nullptr);
    if (NSArray *found = CFBridgingRelease(CTFontCollectionCreateMatchingFontDescriptors(every)))
        for (id one in found) [listed addObject:@[one, @""]];
    CFRelease(every);
    // The Mac hides its own typeface from the list. Call it what people call it.
    for (NSArray *own in @[@[@"SFNS", @"SF Pro"], @[@"SFNSItalic", @"SF Pro"], @[@"SFNSRounded", @"SF Pro Rounded"], @[@"SFNSMono", @"SF Mono"],
                           @[@"SFNSMonoItalic", @"SF Mono"], @[@"SFCompact", @"SF Compact"], @[@"NewYork", @"New York"], @[@"NewYorkItalic", @"New York"]]) {
        NSURL *file = [NSURL fileURLWithPath:[NSString stringWithFormat:@"/System/Library/Fonts/%@.ttf", own[0]]];
        if (NSArray *found = CFBridgingRelease(CTFontManagerCreateFontDescriptorsFromURL((__bridge CFURLRef)file)))
            for (id one in found) [listed addObject:@[one, own[1]]];
    }
    return listed;
}

int keep(CTFontRef font) {
    id one = (__bridge id)font;
    NSUInteger at = [opened indexOfObject:one];
    if (at == NSNotFound) { at = opened.count; [opened addObject:one]; }
    return int(at);
}

CTFontRef held(int k) {
    std::lock_guard<std::mutex> lock(door);
    return (__bridge CTFontRef)opened[k];
}

// ---- outlines -----------------------------------------------------------------------------------
// A corner of an outline, and which way the line runs as it comes and as it goes.
struct Corner { V p, in, out; bool straightIn, straightOut; };
typedef std::vector<Corner> Loop;

// Join corners that all but touch, and where a corner's direction is not that of its sides, take theirs.
bool tidy(Loop &l) {
    Loop kept;
    double area = 0;
    for (const Corner &c : l)
        if (!kept.empty() && length(c.p - kept.back().p) < .05) kept.back().out = c.out, kept.back().straightOut = c.straightOut;
        else kept.push_back(c);
    if (kept.size() > 1 && length(kept[0].p - kept.back().p) < .05) kept[0].in = kept.back().in, kept[0].straightIn = kept.back().straightIn, kept.pop_back();
    const size_t n = kept.size();
    for (size_t i = 0; i < n; ++i) {
        Corner &c = kept[i];
        const V a = unit(c.p - kept[(i + n - 1)%n].p), b = unit(kept[(i + 1)%n].p - c.p);
        if (dot(a, c.in) < .97) c.in = a, c.straightIn = true;
        if (dot(b, c.out) < .97) c.out = b, c.straightOut = true;
        area += cross(c.p - kept[0].p, kept[(i + 1)%n].p - kept[0].p)/2;
    }
    l = std::move(kept);
    return n > 2 && std::fabs(area) > 1;
}

struct Tracer {
    std::vector<Loop> loops;
    V pen{}, start{};

    void line(V to) {
        if (length(to - pen) < .02) return;              // a scrap left where two outlines met
        V d = unit(to - pen);
        loops.back().back().out = d, loops.back().back().straightOut = true;
        loops.back().push_back({to, d, d, true, true});
        pen = to;
    }

    void curve(V a, V b, V to) {
        V p = pen;
        const V d[3] = {a - p, b - a, to - b};
        if (length(d[0]) + length(d[1]) + length(d[2]) < .02) return;
        double turn = 0;
        V last{};
        for (V k : d) if (length(k) > 1e-9) { if (length(last) > 0) turn += std::fabs(std::atan2(cross(last, k), dot(last, k))); last = k; }
        const double bend = 6*std::max(length(d[1] - d[0]), length(d[2] - d[1]));
        const int n = std::max({1, int(std::ceil(std::sqrt(bend/(8*Fine)))), int(std::ceil(turn/(Pi/18)))});
        auto along = [&](double t) {
            double s = 1 - t;
            V g = unit(d[0]*(s*s) + d[1]*(2*s*t) + d[2]*(t*t));
            return g.x || g.y ? g : unit(t < .5 ? b - p : to - a);
        };
        loops.back().back().out = along(0), loops.back().back().straightOut = false;
        for (int i = 1; i <= n; ++i) {
            double t = double(i)/n, s = 1 - t;
            V q = i == n ? to : p*(s*s*s) + a*(3*s*s*t) + b*(3*s*t*t) + to*(t*t*t), g = along(t);
            if (i < n && length(q - pen) < .02) continue;
            loops.back().push_back({q, g, g, false, false});
            pen = q;
        }
    }

    void close() {
        if (loops.empty()) return;
        line(start);
        Loop &l = loops.back();
        if (l.size() > 1) {                               // the last corner is the first one again
            l[0].in = l.back().in, l[0].straightIn = l.back().straightIn;
            l.pop_back();
        }
        if (!tidy(l)) loops.pop_back();
    }
};

std::vector<Loop> trace(CGPathRef path) {
    __block Tracer t;
    __block bool open = false;
    CGPathApplyWithBlock(path, ^(const CGPathElement *e) {
        auto at = [&](int k) { return V{e->points[k].x, e->points[k].y}; };
        switch (e->type) {
            case kCGPathElementMoveToPoint:
                if (open) t.close();
                t.loops.push_back({{at(0), {}, {}, true, true}});
                t.pen = t.start = at(0), open = true;
                break;
            case kCGPathElementAddLineToPoint: t.line(at(0)); break;
            case kCGPathElementAddQuadCurveToPoint: t.curve(t.pen + (at(0) - t.pen)*(2/3.), at(1) + (at(0) - at(1))*(2/3.), at(1)); break;
            case kCGPathElementAddCurveToPoint: t.curve(at(0), at(1), at(2)); break;
            case kCGPathElementCloseSubpath: if (open) t.close(); open = false; break;
        }
    });
    if (open) t.close();
    double area = 0;
    for (const Loop &l : t.loops) for (size_t i = 0; i < l.size(); ++i) area += cross(l[i].p, l[(i + 1)%l.size()].p);
    if (area < 0)                                         // keep the letter on the left of its outline
        for (Loop &l : t.loops) {
            std::reverse(l.begin(), l.end());
            for (Corner &c : l) { V in = c.in; c.in = c.out*-1, c.out = in*-1; std::swap(c.straightIn, c.straightOut); }
        }
    return t.loops;
}

// ---- triangles ----------------------------------------------------------------------------------
// Delaunay triangles that keep the lines they are given. All tests are on whole numbers, so none can be wrong.
struct Net {
    struct P { int64_t x, y; };
    // Side k is across from corner k. It may be a line that has to stay, and `out` says how the count of
    // outlines around you changes when you step over it.
    struct Side { bool held; int8_t out; };
    struct Tri { int v[3], n[3]; Side line[3]; };
    std::vector<P> p;
    std::vector<Tri> t;
    std::vector<int> at;                                  // a triangle at every point
    std::unordered_map<uint64_t, int> known;

    static uint64_t key(P q) { return uint64_t(uint32_t(q.x)) << 32 | uint32_t(q.y); }
    static int64_t side(P a, P b, P c) { return (b.x - a.x)*(c.y - a.y) - (b.y - a.y)*(c.x - a.x); }
    int64_t side(int a, int b, int c) const { return side(p[a], p[b], p[c]); }

    bool within(int a, int b, int c, int d) const {       // is d inside the circle through a, b and c
        const int64_t ax = p[a].x - p[d].x, ay = p[a].y - p[d].y, bx = p[b].x - p[d].x, by = p[b].y - p[d].y, cx = p[c].x - p[d].x, cy = p[c].y - p[d].y;
        return __int128(ax*ax + ay*ay)*(bx*cy - by*cx) - __int128(bx*bx + by*by)*(ax*cy - ay*cx) + __int128(cx*cx + cy*cy)*(ax*by - ay*bx) > 0;
    }

    explicit Net(int64_t reach) {
        const int64_t far = 4*reach + 4096;
        p = {{-far, -far}, {far, -far}, {0, far}};
        t = {{{0, 1, 2}, {-1, -1, -1}, {}}};
        at = {0, 0, 0};
    }

    int across(int from, int to) const { for (int k = 0; k < 3; ++k) if (t[to].n[k] == from) return k; return -1; }
    void set(int i, int a, int b, int c, int na, int nb, int nc, Side la, Side lb, Side lc) {
        t[i] = {{a, b, c}, {na, nb, nc}, {la, lb, lc}};
        at[a] = at[b] = at[c] = i;
    }
    void point(int i, int from, int to) { if (i >= 0) t[i].n[across(from, i)] = to; }

    // Turn the side two triangles share.
    void flip(int i, int k) {
        const Tri a = t[i]; const int j = a.n[k], m = across(i, j); const Tri b = t[j];
        const int P_ = a.v[k], A = a.v[(k + 1)%3], B = a.v[(k + 2)%3], Q = b.v[m];
        const int nA = a.n[(k + 1)%3], nB = a.n[(k + 2)%3], mA = b.n[(m + 2)%3], mB = b.n[(m + 1)%3];
        const Side lA = a.line[(k + 1)%3], lB = a.line[(k + 2)%3], kA = b.line[(m + 2)%3], kB = b.line[(m + 1)%3];
        set(i, P_, A, Q, mB, j, nB, kB, {}, lB);
        set(j, P_, Q, B, mA, nA, i, kA, lA, {});
        point(mB, j, i), point(nA, i, j);
    }

    void settle(std::vector<std::pair<int, int>> sides) { // pairs of triangle and corner
        while (!sides.empty()) {
            auto [i, v] = sides.back(); sides.pop_back();
            int k = 0; while (k < 3 && t[i].v[k] != v) ++k;
            if (k == 3 || t[i].line[k].held || t[i].n[k] < 0) continue;
            const int j = t[i].n[k];
            if (!within(t[i].v[0], t[i].v[1], t[i].v[2], t[j].v[across(i, j)])) continue;
            flip(i, k);
            sides.push_back({i, v}), sides.push_back({j, v});
        }
    }

    int add(P q, int near = -1) {
        auto [spot, fresh] = known.try_emplace(key(q), int(p.size()));
        if (!fresh) return spot->second;
        const int v = int(p.size());
        p.push_back(q), at.push_back(0);
        int i = at[near < 0 ? v - 1 : near], k;
        for (int turn = 0, out = 0; out < 3; ++turn) {    // walk to where it falls
            k = turn%3;
            if (side(t[i].v[(k + 1)%3], t[i].v[(k + 2)%3], v) < 0) i = t[i].n[k], out = 0; else ++out;
        }
        for (k = 0; k < 3 && side(t[i].v[(k + 1)%3], t[i].v[(k + 2)%3], v) != 0; ++k) {}
        split(v, i, k);
        return v;
    }

    void split(int v, int i, int k) {                     // k is the side it lies on, or 3
        const Tri a = t[i]; const int n = int(t.size());
        if (k == 3) {
            t.resize(n + 2);
            set(i, v, a.v[1], a.v[2], a.n[0], n, n + 1, a.line[0], {}, {});
            set(n, v, a.v[2], a.v[0], a.n[1], n + 1, i, a.line[1], {}, {});
            set(n + 1, v, a.v[0], a.v[1], a.n[2], i, n, a.line[2], {}, {});
            point(a.n[1], i, n), point(a.n[2], i, n + 1);
            settle({{i, v}, {n, v}, {n + 1, v}});
            return;
        }
        const int j = a.n[k], m = across(i, j); const Tri b = t[j]; const Side line = a.line[k], other = b.line[m];
        const int top = a.v[k], A = a.v[(k + 1)%3], B = a.v[(k + 2)%3], Q = b.v[m];
        const int nA = a.n[(k + 1)%3], nB = a.n[(k + 2)%3], mA = b.n[(m + 2)%3], mB = b.n[(m + 1)%3];
        const Side lA = a.line[(k + 1)%3], lB = a.line[(k + 2)%3], kA = b.line[(m + 2)%3], kB = b.line[(m + 1)%3];
        t.resize(n + 2);                                  // i and n on this side of the line, j and n+1 beyond it
        set(i, v, top, A, nB, j, n, lB, line, {});
        set(n, v, B, top, nA, i, n + 1, lA, {}, line);
        set(j, v, A, Q, mB, n + 1, i, kB, {}, other);
        set(n + 1, v, Q, B, mA, n, j, kA, other, {});
        point(nA, i, n), point(mA, j, n + 1);
        settle({{i, v}, {n, v}, {j, v}, {n + 1, v}});
    }

    // Make the triangles keep the line from a to b, with `turn` more letters on its left than on its right.
    // A line with nothing to tell apart gives way to those that are there already.
    void line(int a, int b, int turn) {
        if (a == b) return;
        int i = at[a], k;
        std::vector<std::pair<int, int>> crossed;
        for (;;) {                                        // around a, to the side the line leaves by
            k = 0; while (t[i].v[k] != a) ++k;
            const int c = t[i].v[(k + 1)%3], d = t[i].v[(k + 2)%3];
            if (c == b || d == b) { mark(i, c == b ? (k + 2)%3 : (k + 1)%3, c == b ? turn : -turn); return; }
            const int64_t sc = side(a, b, c), sd = side(a, b, d);
            if (sc == 0 && ahead(a, b, c)) { mark(i, (k + 2)%3, turn); line(c, b, turn); return; }
            if (sc < 0 && sd > 0) break;
            i = t[i].n[(k + 1)%3];
        }
        for (;;) {
            const int c = t[i].v[(k + 1)%3], d = t[i].v[(k + 2)%3];
            if (t[i].line[k].held) {
                if (!turn) return;
                const double f = double(side(a, b, c)), g = double(side(a, b, d)), s = f/(f - g);
                const P q = {p[c].x + llround(s*double(p[d].x - p[c].x)), p[c].y + llround(s*double(p[d].y - p[c].y))};
                const int j = t[i].n[k], own = -t[i].line[k].out;
                t[i].line[k] = t[j].line[across(i, j)] = {};
                const int v = add(q, c < 3 ? d : c);
                line(c, v, own), line(v, d, own);
                line(a, v, turn), line(v, b, turn);
                return;
            }
            crossed.push_back({c, d});
            const int j = t[i].n[k], m = across(i, j), e = t[j].v[m];
            if (e == b) break;
            const int64_t s = side(a, b, e);
            if (s == 0) { line(a, e, turn), line(e, b, turn); return; }
            i = j, k = 0; while (t[i].v[k] != (s < 0 ? c : d)) ++k;
        }
        std::vector<std::pair<int, int>> made;
        for (size_t q = 0; q < crossed.size(); ++q) {
            auto [c, d] = crossed[q];
            const auto [i, k] = find(c, d);
            const int j = t[i].n[k], m = across(i, j), u = t[i].v[k], w = t[j].v[m];
            if (side(u, t[i].v[(k + 1)%3], w) <= 0 || side(u, w, t[i].v[(k + 2)%3]) <= 0) { crossed.push_back({c, d}); continue; }
            flip(i, k);
            const int64_t su = side(a, b, u), sw = side(a, b, w);
            if (u != a && u != b && w != a && w != b && ((su < 0) != (sw < 0))) crossed.push_back({u, w});
            else made.push_back({u, w});
        }
        const auto [x, y] = find(a, b);
        mark(x, y, t[x].v[(y + 1)%3] == a ? turn : -turn);
        for (auto [c, d] : made) if (!((c == a && d == b) || (c == b && d == a))) {
            const auto [i, k] = find(c, d);
            if (i >= 0 && !t[i].line[k].held) { const int j = t[i].n[k]; settle({{i, t[i].v[k]}, {j, t[j].v[across(i, j)]}}); }
        }
    }

    bool ahead(int a, int b, int c) const { return (p[b].x - p[a].x)*(p[c].x - p[a].x) + (p[b].y - p[a].y)*(p[c].y - p[a].y) > 0; }

    void mark(int i, int k, int turn) {                   // a line along side k, with the triangle on its left
        const int j = t[i].n[k], m = across(i, j);
        t[i].line[k].held = t[j].line[m].held = true;
        t[i].line[k].out -= turn, t[j].line[m].out += turn;
    }

    std::pair<int, int> find(int a, int b) const {        // the triangle with the side from a to b, and the corner across
        if (a < 3) std::swap(a, b);                       // turn around a point that has triangles on all sides
        const int first = at[a];
        int i = first;
        do {
            int k = 0; while (t[i].v[k] != a) ++k;
            if (t[i].v[(k + 1)%3] == b) return {i, (k + 2)%3};
            if (t[i].v[(k + 2)%3] == b) return {i, (k + 1)%3};
            i = t[i].n[(k + 1)%3];
        } while (i != first);
        return {-1, 0};
    }

    std::vector<char> inside() const {                    // which triangles have a letter around them
        std::vector<char> in(t.size());
        std::vector<int> count(t.size(), INT32_MIN), next = {at[0]};
        count[at[0]] = 0;
        while (!next.empty()) {
            const int i = next.back(); next.pop_back();
            in[i] = count[i] > 0;
            for (int k = 0; k < 3; ++k) {
                const int j = t[i].n[k];
                if (j >= 0 && count[j] == INT32_MIN) count[j] = count[i] + t[i].line[k].out, next.push_back(j);
            }
        }
        return in;
    }
};

// Where a net's whole numbers lie on paper.
struct Sheet {
    V middle;
    double reach, grid;
    Sheet(CGRect box, double room) : middle{CGRectGetMidX(box), CGRectGetMidY(box)}, reach(std::max(box.size.width, box.size.height) + room), grid(std::min(1024., double(1 << 26)/reach)) {}
    Net net() const { return Net(llround(reach*grid)); }
    Net::P down(V q) const { return {llround((q.x - middle.x)*grid), llround((q.y - middle.y)*grid)}; }
    V up(Net::P q) const { return {q.x/grid + middle.x, q.y/grid + middle.y}; }
};

// The outline moved in by d. Every side lays a strip that wide on the letter, and what no strip covers is left.
// The path below runs around each spot once, less once for every strip on it, so only what is left counts one.
// Moved by nothing, an outline loses the seams where a font lays two pieces of a letter side by side.
std::vector<Loop> inset(const std::vector<Loop> &loops, double d, const Sheet &sheet) {
    Net net = sheet.net();
    struct Ways { V in, out; bool straightIn, straightOut; };
    std::vector<Ways> about(3);
    for (const Loop &l : loops) {
        const size_t n = l.size();
        std::vector<V> way(n);                            // side i runs from corner i to the next
        for (size_t i = 0; i < n; ++i) way[i] = unit(l[(i + 1)%n].p - l[i].p);
        std::vector<double> trim(n);
        for (size_t i = 0; i < n; ++i) { V a = way[(i + n - 1)%n], b = way[i]; trim[i] = d*cross(a, b)/std::max(1e-6, 1 + dot(a, b)); }
        std::vector<int> ids;
        auto put = [&](V p, V in, V out, const Corner &c) {
            const int v = net.add(sheet.down(p));
            if (v == int(about.size())) about.push_back({in, out, c.straightIn, c.straightOut});
            if (ids.empty() || ids.back() != v) ids.push_back(v);
        };
        for (size_t i = 0; i < n; ++i) {
            const size_t e = (i + n - 1)%n;
            const V a = way[e], b = way[i], left = right(a)*-1, right_ = right(b)*-1;
            const Corner &c = l[i];
            if (!d) { put(c.p, c.in, c.out, c); continue; }
            const bool gone = trim[i] > 0 && (length(l[i].p - l[e].p) < trim[e] + trim[i] || length(l[(i + 1)%n].p - l[i].p) < trim[i] + trim[(i + 1)%n]);
            if (!gone && 1 + dot(a, b) > .125) { put(c.p + (left + right_)*(d/(1 + dot(a, b))), c.in, c.out, c); continue; }
            const V cut = unit((c.p + right_*d) - (c.p + left*d));
            put(c.p + left*d, c.in, cut, c);
            if (trim[i] > 0) put(c.p, a, b, c);
            put(c.p + right_*d, cut, c.out, c);
        }
        for (size_t i = 0; i < ids.size(); ++i) net.line(ids[i], ids[(i + 1)%ids.size()], 1);
    }
    about.resize(net.p.size());
    std::vector<char> in = net.inside();
    if (!d) {                                             // a gap too thin to see is a seam as well
        const std::vector<char> was = in;
        for (size_t i = 0; i < net.t.size(); ++i) for (int k = 0; k < 3; ++k) {
            const Net::Tri &t = net.t[i];
            const int a = t.v[(k + 1)%3], b = t.v[(k + 2)%3];
            if (!was[i] && t.n[k] >= 0 && was[t.n[k]] && double(net.side(a, b, t.v[k])) < .02*sheet.grid*length(sheet.up(net.p[a]) - sheet.up(net.p[b]))*sheet.grid) in[i] = true;
        }
    }
    std::unordered_multimap<int, int> next;
    for (size_t i = 0; i < net.t.size(); ++i) for (int k = 0; k < 3; ++k)
        if (in[i] && !in[net.t[i].n[k]]) next.insert({net.t[i].v[(k + 1)%3], net.t[i].v[(k + 2)%3]});
    std::vector<Loop> out;
    while (!next.empty()) {
        std::vector<int> ids = {next.begin()->first};
        for (auto go = next.find(ids[0]); go != next.end(); go = next.find(ids.back())) ids.push_back(go->second), next.erase(go);
        ids.pop_back();
        Loop l;
        for (int v : ids) l.push_back({sheet.up(net.p[v]), about[v].in, about[v].out, about[v].straightIn, about[v].straightOut});
        if (tidy(l)) out.push_back(std::move(l));
    }
    return out;
}

// ---- solids -------------------------------------------------------------------------------------
struct Solid { std::vector<float> p, n; std::vector<uint32_t> corners; };
thread_local Solid made;

// A letter cut from a plate: a flat front, an edge rounded over by `bevel`, straight sides and a flat back.
// The rounding is a stack of insets, and all of them go into one net. Where a stroke is too thin for an
// inset that inset is simply not there, so the edges of a hairline meet in a ridge and never cross.
void carve(CGPathRef path, double depth, double bevel, Solid &out) {
    const int steps = bevel > 0 ? std::max(4, int(std::ceil(4*std::sqrt(bevel/12)))) : 0;
    const Sheet sheet(CGPathGetPathBoundingBox(path), 8*bevel + 1);
    std::vector<std::vector<Loop>> rings = {inset(trace(path), 0, sheet)};
    for (int k = 1; k <= steps; ++k) rings.push_back(inset(rings[0], bevel*(1 - std::cos(Pi/2*k/steps)), sheet));
    struct Ring { int level; V a, b; bool shared; };      // the ways out of the letter on both sides of a corner
    std::unordered_map<uint64_t, std::pair<V, V>> outline; // and at both ends of every piece of the outline
    auto piece = [](int a, int b) { return uint64_t(a) << 32 | uint32_t(b); };
    auto weave = [&](Net &net, std::vector<Ring> &about, int from, int to) {
        std::vector<std::vector<std::vector<int>>> ids(to + 1);
        about.assign(3, {});
        for (int k = from; k <= to; ++k) for (const Loop &l : rings[k]) {
            ids[k].emplace_back();
            std::vector<Ring> ways;
            for (const Corner &c : l) {
                V a = right(c.in), b = right(c.out);
                // A bend this slight is one curve. A straight line that runs into it stays straight.
                if (dot(a, b) > .99) a = b = c.straightIn == c.straightOut ? unit(a + b) : c.straightIn ? a : b;
                const int v = net.add(sheet.down(c.p));
                if (v == int(about.size())) about.push_back({k, a, b, false}); else about[v].shared = true;
                ids[k].back().push_back(v), ways.push_back({k, a, b, false});
            }
            const auto &own = ids[k].back();
            for (size_t i = 0, j = 1; !k && i < own.size(); ++i, j = (i + 1)%own.size()) outline[piece(own[i], own[j])] = {ways[i].b, ways[j].a};
        }
        for (int k = from; k <= to; ++k) for (auto &l : ids[k]) for (size_t i = 0; i < l.size(); ++i)
            net.line(l[i], l[(i + 1)%l.size()], !k);
        about.resize(net.p.size(), {0, {}, {}, true});           // where two outlines cross
    };
    std::unordered_map<uint64_t, uint32_t> have;          // corners with one place and one normal are the same corner
    auto corner = [&](const Net &net, int v, bool far, double y, V flat, double front) {
        if (!length(flat) && !front) front = 1;
        const double l = std::hypot(flat.x, flat.y, front);
        const V n = flat*(1/l);
        const uint64_t look = uint64_t(llround((n.x + 1)*16383)) << 15 | uint64_t(llround((n.y + 1)*16383));
        auto [at, fresh] = have.try_emplace(uint64_t(v) << 32 | uint64_t(far) << 31 | look, uint32_t(out.p.size()/3));
        if (fresh) {
            const V q = sheet.up(net.p[v]);
            for (double c : {q.x, y, q.y}) out.p.push_back(float(c/Cap));
            for (double c : {n.x, -front/l, n.y}) out.n.push_back(float(c));
        }
        out.corners.push_back(at->second);
    };
    Net net = sheet.net();
    std::vector<Ring> about;
    weave(net, about, 0, steps);
    const std::vector<char> in = net.inside();
    auto high = [&](int v) { return -depth/2 + (steps ? bevel*(1 - std::sin(Pi/2*about[v].level/steps)) : 0); };
    std::vector<std::pair<int, int>> rim;
    for (size_t i = 0; i < net.t.size(); ++i) {
        if (!in[i]) continue;
        const Net::Tri &t = net.t[i];
        V slope{};                                        // which way this triangle leans
        const V q[3] = {{double(net.p[t.v[0]].x), double(net.p[t.v[0]].y)}, {double(net.p[t.v[1]].x), double(net.p[t.v[1]].y)}, {double(net.p[t.v[2]].x), double(net.p[t.v[2]].y)}};
        for (int k = 0; k < 3; ++k) slope = slope + right(q[(k + 2)%3] - q[(k + 1)%3])*-high(t.v[k]);
        for (int k = 0; k < 3; ++k) {
            const Ring &r = about[t.v[k]];
            const double lean = Pi/2*(steps ? double(r.level)/steps : 1);
            const double a = dot(slope, r.a), b = dot(slope, r.b);
            V way = std::fabs(a - b) < 1e-9*length(slope) || !length(slope) ? unit(r.a + r.b) : a > b ? r.a : r.b;
            if (r.shared && dot(slope, way) < 0) way = unit(slope);   // two strokes touch here, and this is the other one
            corner(net, t.v[k], false, high(t.v[k]), way*(r.level == steps ? 0 : std::cos(lean)), std::sin(lean));
        }
        for (int k = 0; k < 3; ++k) if (t.n[k] >= 0 && !in[t.n[k]]) rim.push_back({t.v[(k + 1)%3], t.v[(k + 2)%3]});
    }
    // The sides, and the back over the same rim.
    Net back = sheet.net();
    for (auto [a, b] : rim) for (int v : {a, b}) back.add(net.p[v]);
    for (auto [a, b] : rim) {
        const V way = unit(right({double(net.p[b].x - net.p[a].x), double(net.p[b].y - net.p[a].y)}));
        const auto known = outline.find(piece(a, b));
        const auto [u, w] = known == outline.end() ? std::pair{way, way} : known->second;
        corner(net, a, false, high(a), u, 0), corner(net, a, true, depth/2, u, 0), corner(net, b, true, depth/2, w, 0);
        corner(net, a, false, high(a), u, 0), corner(net, b, true, depth/2, w, 0), corner(net, b, false, high(b), w, 0);
        back.line(back.known[Net::key(net.p[a])], back.known[Net::key(net.p[b])], 1);
    }
    have.clear();
    const std::vector<char> filled = back.inside();
    for (size_t i = 0; i < back.t.size(); ++i) if (filled[i]) for (int k : {0, 2, 1}) corner(back, back.t[i].v[k], true, depth/2, {}, -1);
}
}

extern "C" {
// Every font on this Mac, one to a line: family, style, full name, PostScript name, weight, slant and width.
const char *ashen_fonts() {
    @autoreleasepool {
        static std::string all;
        std::lock_guard<std::mutex> lock(door);
        if (!all.empty()) return all.c_str();
        NSArray *every = listFonts();
        std::vector<std::string> rows(every.count);
        std::string *row = rows.data();
        dispatch_apply(every.count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { @autoreleasepool {
            NSArray *one = every[i];
            auto d = (__bridge CTFontDescriptorRef)one[0];
            auto word = [&](CFStringRef key) { NSString *s = CFBridgingRelease(CTFontDescriptorCopyAttribute(d, key)); return s ?: @""; };
            NSDictionary *traits = CFBridgingRelease(CTFontDescriptorCopyAttribute(d, kCTFontTraitsAttribute));
            NSString *family = [one[1] length] ? one[1] : word(kCTFontFamilyNameAttribute), *style = word(kCTFontStyleNameAttribute);
            NSString *full = [one[1] length] ? [NSString stringWithFormat:@"%@ %@", family, style] : word(kCTFontDisplayNameAttribute);
            row[i] = [NSString stringWithFormat:@"%@\t%@\t%@\t%@\t%g\t%g\t%g\n", family, style, full, word(kCTFontNameAttribute),
                    [traits[(id)kCTFontWeightTrait] doubleValue], [traits[(id)kCTFontSlantTrait] doubleValue], [traits[(id)kCTFontWidthTrait] doubleValue]].UTF8String;
        }});
        for (const auto &one : rows) all += one;
        return all.c_str();
    }
}

// Open the k-th font of that list with capitals one unit high. Returns its number and its own size in that unit.
int ashen_font(int k, double *em) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(door);
        auto d = (__bridge CTFontDescriptorRef)listFonts()[k][0];
        CTFontRef font = CTFontCreateWithFontDescriptor(d, Cap, nullptr);
        double tall = CTFontGetCapHeight(font)/Cap;
        if (!(tall > .5 && tall < 1.2)) tall = .7;       // fonts without capitals say anything here
        CTFontRef sized = CTFontCreateWithFontDescriptor(d, Cap/tall, nullptr);
        *em = 1/tall;
        const int at = keep(sized);
        CFRelease(font), CFRelease(sized);
        return at;
    }
}

// The file a font lies in, for whoever has to know when it changes. Nothing for one without a file.
void ashen_font_file(int k, char *path, int most) {
    @autoreleasepool {
        NSURL *file = CFBridgingRelease(CTFontCopyAttribute(held(k), kCTFontURLAttribute));
        if (![file getFileSystemRepresentation:path maxLength:most]) *path = 0;
    }
}

// Lay out one line. For every glyph `who` gets its font, its number, the first letter it stands for, how many letters,
// and 1 if it should show something but has no outline. `where` gets its place and the box of its ink.
int ashen_line(const char *text, int font, double spacing, int most, int32_t *who, double *where, double *wide) {
    @autoreleasepool {
        NSString *words = @(text);
        if (!words.length) return *wide = 0, 0;
        NSDictionary *look = @{(id)kCTFontAttributeName: (__bridge id)held(font), (id)kCTTrackingAttributeName: @(spacing*Cap)};
        CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)[[NSAttributedString alloc] initWithString:words attributes:look]);
        *wide = (CTLineGetTypographicBounds(line, nullptr, nullptr, nullptr) - CTLineGetTrailingWhitespaceWidth(line))/Cap - spacing;
        int n = 0;
        for (id one in (__bridge NSArray *)CTLineGetGlyphRuns(line)) {
            auto run = (__bridge CTRunRef)one;
            auto own = (CTFontRef)CFDictionaryGetValue(CTRunGetAttributes(run), kCTFontAttributeName);
            int number; { std::lock_guard<std::mutex> lock(door); number = keep(own); }
            NSString *name = CFBridgingRelease(CTFontCopyPostScriptName(own));
            const bool lost = [name containsString:@"LastResort"];   // the Mac has no font for this
            const CFIndex count = CTRunGetGlyphCount(run);
            std::vector<CGGlyph> g(count); std::vector<CGPoint> at(count); std::vector<CFIndex> from(count);
            CTRunGetGlyphs(run, {0, 0}, g.data()), CTRunGetPositions(run, {0, 0}, at.data()), CTRunGetStringIndices(run, {0, 0}, from.data());
            for (CFIndex i = 0; i < count && n < most; ++i, ++n) {
                const NSRange whole = [words rangeOfComposedCharacterSequenceAtIndex:from[i]];
                Path path(lost ? nullptr : CTFontCreatePathForGlyph(own, g[i], nullptr));
                const CGRect box = path.path ? CGPathGetPathBoundingBox(path.path) : CGRectNull;
                const bool ink = !CGRectIsNull(box) && box.size.width > 0 && box.size.height > 0;
                NSMutableCharacterSet *blank = [NSMutableCharacterSet whitespaceAndNewlineCharacterSet];
                [blank formUnionWithCharacterSet:NSCharacterSet.controlCharacterSet];
                const bool due = !ink && g[i] != 0xffff && [[words substringWithRange:whole] stringByTrimmingCharactersInSet:blank].length && whole.location == NSUInteger(from[i]);
                const int32_t a[] = {number, g[i], int32_t(whole.location), int32_t(whole.length), due};
                const double b[] = {at[i].x, at[i].y, ink ? CGRectGetMinX(box) + at[i].x : 0, ink ? CGRectGetMinY(box) + at[i].y : 0, ink ? CGRectGetMaxX(box) + at[i].x : 0, ink ? CGRectGetMaxY(box) + at[i].y : 0};
                std::copy(a, a + 5, who + 5*n);
                for (int k = 0; k < 6; ++k) where[6*n + k] = b[k]/Cap;
            }
        }
        CFRelease(line);
        return n;
    }
}

// Some glyphs as one closed solid. `who` and `where` are font and glyph, and x and y. Returns vertex and corner counts.
void ashen_letters(int count, const int32_t *who, const double *where, double depth, double bevel, int64_t *sizes) {
    @autoreleasepool {
        made = {};
        Path all;
        for (int i = 0; i < count; ++i) {
            const CGAffineTransform move = CGAffineTransformMakeTranslation(where[2*i]*Cap, where[2*i + 1]*Cap);
            Path one(CTFontCreatePathForGlyph(held(who[2*i]), CGGlyph(who[2*i + 1]), &move));
            if (!one.path) continue;
            Path clean(CGPathCreateCopyByNormalizing(one.path, false));     // variable fonts draw a letter as pieces that overlap
            all = all.path ? Path(CGPathCreateCopyByUnioningPath(all.path, clean.path, false)) : std::move(clean);
        }
        if (all.path && !CGPathIsEmpty(all.path)) carve(all.path, depth*Cap, bevel*Cap, made);
        sizes[0] = int64_t(made.p.size()/3), sizes[1] = int64_t(made.corners.size());
    }
}

void ashen_letters_take(float *p, float *n, uint32_t *corners) {
    std::copy(made.p.begin(), made.p.end(), p), std::copy(made.n.begin(), made.n.end(), n), std::copy(made.corners.begin(), made.corners.end(), corners);
    made = {};
}
}
