// What a picture needs before a camera can move through it: the parts of it that stand in front,
// the ground that was hidden behind them, and edges fine enough to come close to.
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mutex>
#include <vector>

namespace {
struct Dice {                                                            // small, fast and the same every time
    uint32_t s;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    int below(int n) { return int((uint64_t(next())*uint64_t(n)) >> 32); }
};

void bands(int n, void (^work)(int, int)) {
    const int k = std::max(1, std::min(n/8, 48));
    dispatch_apply(k, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { work(int(n*i/k), int(n*(i+1)/k)); });
}

// ---- painting what was hidden -------------------------------------------------------------------
// Every small patch round a gap looks for the known patch it resembles most. The gap takes the average of what
// those say. From coarse to fine, so that large shapes settle before their texture does.
constexpr int R = 3, SIDE = 2*R+1;

struct Level {
    int w, h;
    std::vector<float> rgb;                                              // four floats a dot
    std::vector<uint8_t> hole, known;
};

Level half(const Level &a) {
    Level b{(a.w+1)/2, (a.h+1)/2, {}, {}, {}};
    b.rgb.assign(size_t(b.w)*b.h*4, 0); b.hole.assign(size_t(b.w)*b.h, 0); b.known.assign(size_t(b.w)*b.h, 1);
    for (int y=0; y<b.h; ++y) for (int x=0; x<b.w; ++x) {
        float sum[3] = {}, all[3] = {}; int n = 0, m = 0; const size_t o = size_t(y)*b.w+x;
        for (int j=0; j<2; ++j) for (int i=0; i<2; ++i) {
            const int u = std::min(a.w-1, 2*x+i), v = std::min(a.h-1, 2*y+j); const size_t q = size_t(v)*a.w+u;
            for (int c=0; c<3; ++c) all[c] += a.rgb[q*4+c];
            ++m;
            if (a.hole[q]) b.hole[o] = 1; else { for (int c=0; c<3; ++c) sum[c] += a.rgb[q*4+c]; ++n; }
            if (!a.known[q]) b.known[o] = 0;
        }
        for (int c=0; c<3; ++c) b.rgb[o*4+c] = n ? sum[c]/n : all[c]/m;
    }
    return b;
}

struct Search {
    Level &l;
    std::vector<int32_t> to;                                             // the known patch each patch likes best
    std::vector<float> cost;
    std::vector<uint8_t> wants, good;
    std::vector<int32_t> pool;
    float level;                                                         // what it costs to look far away, above all higher or lower: a room changes less from side to side

    explicit Search(Level &l_) : l(l_), level(.0001f*9216.f/float(l_.h*l_.h)*float(SIDE*SIDE)) {
        const size_t n = size_t(l.w)*l.h;
        to.assign(n, -1); cost.assign(n, 1e30f);
        std::vector<int> a((size_t(l.w)+1)*(l.h+1), 0), b(a);
        for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
            const size_t o = size_t(y)*l.w+x, q = size_t(y+1)*(l.w+1)+x+1, up = q-(l.w+1);
            a[q] = a[q-1]+a[up]-a[up-1]+l.hole[o]; b[q] = b[q-1]+b[up]-b[up-1]+(l.known[o] ? 0 : 1);
        }
        auto within = [&](const std::vector<int> &s, int x, int y) {
            const int x0 = std::max(0, x-R), y0 = std::max(0, y-R), x1 = std::min(l.w, x+R+1), y1 = std::min(l.h, y+R+1); const size_t k = l.w+1;
            return s[y1*k+x1]-s[y0*k+x1]-s[y1*k+x0]+s[y0*k+x0];
        };
        wants.assign(n, 0); good.assign(n, 0);
        for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
            const size_t o = size_t(y)*l.w+x;
            wants[o] = within(a, x, y) > 0;
            if (x >= R && y >= R && x < l.w-R && y < l.h-R && !within(b, x, y)) { good[o] = 1; pool.push_back(int32_t(o)); }
        }
    }

    float apart(int x, int y, int32_t p, float best) const {
        const int px = p%l.w, py = p/l.w; const float dy = float(py-y), dx = float(px-x); float d = level*(dy*dy+.4f*dx*dx); int n = 0;
        const int x0 = std::max(-R, -x), x1 = std::min(R, l.w-1-x), y0 = std::max(-R, -y), y1 = std::min(R, l.h-1-y);
        const float whole = float(SIDE*SIDE)/float((x1-x0+1)*(y1-y0+1));
        for (int j=y0; j<=y1; ++j) {
            const float *a = &l.rgb[(size_t(y+j)*l.w+x+x0)*4], *b = &l.rgb[(size_t(py+j)*l.w+px+x0)*4]; float s = 0;
            for (int i=0; i<(x1-x0+1)*4; ++i) { const float e = a[i]-b[i]; s += e*e; }
            d += s*whole; if (d >= best) return 1e30f; ++n;
        }
        return d;
    }

    void look(int round) {
        Search *me = this; const bool back = round & 1;
        bands(l.h, ^(int y0, int y1) {
            Search &s = *me; Level &l = s.l; Dice dice{uint32_t(2654435761u*(y0+1)+977u*(round+1)) | 1u}; const int step = back ? -1 : 1;
            for (int yy=0; yy<y1-y0; ++yy) for (int xx=0; xx<l.w; ++xx) {
                const int y = back ? y1-1-yy : y0+yy, x = back ? l.w-1-xx : xx; const size_t o = size_t(y)*l.w+x;
                if (!s.wants[o]) continue;
                int32_t at = s.to[o]; if (at < 0) at = s.pool[dice.below(int(s.pool.size()))];
                float d = s.apart(x, y, at, 1e30f);
                auto ask = [&](int32_t p) { if (p == at || !s.good[p]) return; const float e = s.apart(x, y, p, d); if (e < d) { d = e; at = p; } };
                if (x-step >= 0 && x-step < l.w) { const int32_t q = s.to[o-step]; if (q >= 0) { const int u = q%l.w+step; if (u >= 0 && u < l.w) ask(q+step); } }
                if (y-step >= y0 && y-step < y1) { const int32_t q = s.to[o-step*l.w]; if (q >= 0) { const int v = q/l.w+step; if (v >= 0 && v < l.h) ask(q+step*l.w); } }
                for (int r=std::max(l.w, l.h); r>=1; r/=2) {
                    const int u = at%l.w+dice.below(2*r+1)-r, v = at/l.w+dice.below(2*r+1)-r;
                    if (u >= 0 && v >= 0 && u < l.w && v < l.h) ask(int32_t(size_t(v)*l.w+u));
                }
                s.to[o] = at; s.cost[o] = d;
            }
        });
    }

    void settle(bool last) {
        std::vector<float> some; for (size_t o=0; o<cost.size(); o+=7) if (wants[o]) some.push_back(cost[o]);
        float usual = 1e-3f; if (!some.empty()) { auto m = some.begin()+some.size()*3/4; std::nth_element(some.begin(), m, some.end()); usual = std::max(1e-4f, *m); }
        std::vector<float> out = l.rgb; float *to_ = out.data(); Search *me = this;
        bands(l.h, ^(int y0, int y1) {
            Search &s = *me; Level &l = s.l;
            for (int y=y0; y<y1; ++y) for (int x=0; x<l.w; ++x) {
                const size_t o = size_t(y)*l.w+x; if (!l.hole[o]) continue;
                float sum[3] = {}, all = 0;
                for (int j=-R; j<=R; ++j) for (int i=-R; i<=R; ++i) {
                    const int u = x+i, v = y+j; if (u < 0 || v < 0 || u >= l.w || v >= l.h) continue;
                    const size_t q = size_t(v)*l.w+u; const int32_t p = s.to[q]; if (p < 0) continue;
                    const int px = p%l.w-i, py = p/l.w-j; float w = std::exp(-s.cost[q]/(2.f*usual))+1e-6f;
                    if (last) w *= std::exp(-float(i*i+j*j)/1.4f);
                    const float *c = &l.rgb[(size_t(py)*l.w+px)*4]; for (int k=0; k<3; ++k) sum[k] += w*c[k];
                    all += w;
                }
                if (all > 0) for (int k=0; k<3; ++k) to_[o*4+k] = sum[k]/all;
            }
        });
        l.rgb.swap(out);
    }
};

void spread(Level &l) {                                                  // a smooth first guess, from the rim inwards
    std::vector<uint8_t> todo = l.hole; const int w = l.w, h = l.h;
    for (bool more = true; more;) {
        more = false; std::vector<uint8_t> next = todo;
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            const size_t o = size_t(y)*w+x; if (!todo[o]) continue;
            float sum[3] = {}; int n = 0;
            for (int j=-1; j<=1; ++j) for (int i=-1; i<=1; ++i) {
                const int u = x+i, v = y+j; if (u < 0 || v < 0 || u >= w || v >= h) continue;
                const size_t q = size_t(v)*w+u; if (todo[q]) continue;
                for (int c=0; c<3; ++c) sum[c] += l.rgb[q*4+c]; ++n;
            }
            if (n) { for (int c=0; c<3; ++c) l.rgb[o*4+c] = sum[c]/n; next[o] = 0; more = true; }
        }
        todo.swap(next);
    }
}
}

// `rgb` holds four floats a dot, 0 to 1. Dots of `hole` are painted. Dots of `known` may be copied from.
extern "C" int ashen_picture_fill(float *rgb, const uint8_t *hole, const uint8_t *known, int w, int h) {
    std::vector<Level> levels; levels.push_back({w, h, std::vector<float>(rgb, rgb+size_t(w)*h*4), std::vector<uint8_t>(hole, hole+size_t(w)*h), std::vector<uint8_t>(known, known+size_t(w)*h)});
    for (size_t i=0; i<size_t(w)*h; ++i) levels[0].rgb[i*4+3] = 0;
    while (std::min(levels.back().w, levels.back().h) > 48) {
        Level next = half(levels.back()); Search s(next); if (s.pool.size() < 60) break;
        levels.push_back(std::move(next));
    }
    spread(levels.back()); std::vector<int32_t> old; int ow = 0, oh = 0;
    for (int k=int(levels.size())-1; k>=0; --k) {
        Level &l = levels[k]; Search s(l);
        if (s.pool.empty()) { if (k == int(levels.size())-1 && !k) { std::memcpy(rgb, l.rgb.data(), l.rgb.size()*4); return 0; } }
        if (!s.pool.empty()) {
            if (!old.empty()) for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
                const size_t o = size_t(y)*l.w+x; if (!s.wants[o]) continue;
                const int32_t p = old[size_t(std::min(oh-1, y/2))*ow+std::min(ow-1, x/2)]; if (p < 0) continue;
                const int u = p%ow*2+(x&1), v = p/ow*2+(y&1); if (u < l.w && v < l.h) { const size_t q = size_t(v)*l.w+u; if (s.good[q]) s.to[o] = int32_t(q); }
            }
            if (!old.empty()) s.settle(false);                           // the finer picture, from what the coarser one chose
            const int rounds = std::min(12, 3+2*k);
            for (int r=0; r<rounds; ++r) { s.look(2*r); s.look(2*r+1); s.settle(k == 0 && r == rounds-1); }
            old = s.to; ow = l.w; oh = l.h;
        }
        if (k) {                                                         // hand the colours down
            Level &f = levels[k-1];
            for (int y=0; y<f.h; ++y) for (int x=0; x<f.w; ++x) { const size_t o = size_t(y)*f.w+x; if (f.hole[o]) std::memcpy(&f.rgb[o*4], &l.rgb[(size_t(std::min(l.h-1, y/2))*l.w+std::min(l.w-1, x/2))*4], 12); }
        }
    }
    std::memcpy(rgb, levels[0].rgb.data(), levels[0].rgb.size()*4);
    return 0;
}

// ---- edges ----------------------------------------------------------------------------------------
namespace {
void blurred(const std::vector<float> &a, std::vector<float> &b, int w, int h, float width) {
    const int n = std::max(1, int(std::ceil(3*width))); std::vector<float> k(2*n+1); float sum = 0;
    for (int i=-n; i<=n; ++i) sum += k[i+n] = std::exp(-.5f*i*i/(width*width));
    for (float &v : k) v /= sum;
    std::vector<float> m(a.size()); const float *A = a.data(), *K = k.data(); float *M = m.data(), *B; b.resize(a.size()); B = b.data();
    bands(h, ^(int y0, int y1) { for (int y=y0; y<y1; ++y) for (int x=0; x<w; ++x) { float s = 0; for (int i=-n; i<=n; ++i) s += K[i+n]*A[size_t(y)*w+std::min(w-1, std::max(0, x+i))]; M[size_t(y)*w+x] = s; } });
    bands(h, ^(int y0, int y1) {
        for (int y=y0; y<y1; ++y) { float *o = B+size_t(y)*w; std::fill(o, o+w, 0.f); for (int i=-n; i<=n; ++i) { const float *r = M+size_t(std::min(h-1, std::max(0, y+i)))*w; const float c = K[i+n]; for (int x=0; x<w; ++x) o[x] += c*r[x]; } }
    });
}
}

// Pull soft edges tight, the way a drawing has them. `light` is brightness, one float a dot, and is changed in place.
extern "C" void ashen_picture_sharpen(float *light, int w, int h, int rounds, float width, float strength) {
    std::vector<float> g(light, light+size_t(w)*h), s;
    for (int r=0; r<rounds; ++r) {
        blurred(g, s, w, h, width); std::vector<float> out = g; const float *G = g.data(), *S = s.data(); float *O = out.data();
        bands(h, ^(int y0, int y1) {
            for (int y=std::max(1, y0); y<std::min(h-1, y1); ++y) for (int x=1; x<w-1; ++x) {
                const size_t o = size_t(y)*w+x; const float gx = .5f*(S[o+1]-S[o-1]), gy = .5f*(S[o+w]-S[o-w]), xx = S[o+1]-2*S[o]+S[o-1], yy = S[o+w]-2*S[o]+S[o-w], xy = .25f*(S[o+w+1]-S[o+w-1]-S[o-w+1]+S[o-w-1]);
                const float a = std::tanh((yy*gy*gy+2*xy*gx*gy+xx*gx*gx)*strength), hi = std::max({G[o], G[o-1], G[o+1], G[o-w], G[o+w]}), lo = std::min({G[o], G[o-1], G[o+1], G[o-w], G[o+w]});
                O[o] = G[o]+.22f*(a > 0 ? (lo-G[o])*a : (hi-G[o])*-a);
            }
        });
        g.swap(out);
    }
    std::memcpy(light, g.data(), g.size()*4);
}

// Left to itself Vision looks on whichever chip is free, and each of them sees the same picture a little differently: an outline
// some dots off, a mouth a dot lower. The same pictures have to make the same figure, so it is always the same chip.
static VNRequest *on_one_chip(VNRequest *ask) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
        NSDictionary<VNComputeStage, NSArray<id<MLComputeDeviceProtocol>> *> *able = [ask supportedComputeStageDevicesAndReturnError:nil];
        for (VNComputeStage stage in able) {
            id<MLComputeDeviceProtocol> best = nil; int rank = 0;
            for (id<MLComputeDeviceProtocol> one in able[stage]) {
                const int k = [(id)one isKindOfClass:MLNeuralEngineComputeDevice.class] ? 3 : [(id)one isKindOfClass:MLGPUComputeDevice.class] ? 2 : 1;
                if (k > rank) { rank = k; best = one; }
            }
            if (best) [ask setComputeDevice:best forComputeStage:stage];
        }
    }
#endif
    return ask;
}

// ---- a first look -----------------------------------------------------------------------------------
// What this Mac notices by itself: the things that stand out, each as a mask, and where people have joints and eyes.
// It only saves pointing. Everything it says can be corrected, and nothing needs it.
extern "C" int ashen_picture_notice(const uint8_t *rgba, int w, int h, float *masks, int most, char *words, size_t size) {
    @autoreleasepool {
        words[0] = 0;
        // One picture at a time. Vision loads what it needs while it works, and pictures it is given together at the start sometimes have their joints a little elsewhere.
        static std::mutex one; std::lock_guard<std::mutex> alone(one);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef data = CGDataProviderCreateWithData(nullptr, rgba, size_t(w)*h*4, nullptr);
        CGImageRef image = CGImageCreate(w, h, 8, 32, size_t(w)*4, space, CGBitmapInfo(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big, data, nullptr, false, kCGRenderingIntentDefault);
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
        CGImageRelease(image); CGDataProviderRelease(data); CGColorSpaceRelease(space);
        int count = 0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            VNGenerateForegroundInstanceMaskRequest *things = [VNGenerateForegroundInstanceMaskRequest new]; on_one_chip(things);
            if ([handler performRequests:@[things] error:nil] && things.results.count) {
                VNInstanceMaskObservation *seen = things.results.firstObject;
                NSUInteger i = seen.allInstances.firstIndex;
                for (; i != NSNotFound && count < most; i = [seen.allInstances indexGreaterThanIndex:i]) {
                    CVPixelBufferRef m = [seen generateScaledMaskForImageForInstances:[NSIndexSet indexSetWithIndex:i] fromRequestHandler:handler error:nil];
                    if (!m) continue;
                    CVPixelBufferLockBaseAddress(m, kCVPixelBufferLock_ReadOnly);
                    if (int(CVPixelBufferGetWidth(m)) == w && int(CVPixelBufferGetHeight(m)) == h && CVPixelBufferGetPixelFormatType(m) == kCVPixelFormatType_OneComponent32Float) {
                        const char *p = (const char *)CVPixelBufferGetBaseAddress(m);
                        for (int y=0; y<h; ++y) std::memcpy(masks+(size_t(count)*h+y)*w, p+y*CVPixelBufferGetBytesPerRow(m), size_t(w)*4);
                        ++count;
                    }
                    CVPixelBufferUnlockBaseAddress(m, kCVPixelBufferLock_ReadOnly); CVPixelBufferRelease(m);
                }
            }
        }
#endif
        NSMutableArray *people = [NSMutableArray array], *faces = [NSMutableArray array];
        VNDetectHumanBodyPoseRequest *bodies = [VNDetectHumanBodyPoseRequest new]; VNDetectFaceLandmarksRequest *looks = [VNDetectFaceLandmarksRequest new]; on_one_chip(bodies); on_one_chip(looks);
        [handler performRequests:@[bodies] error:nil];
        [handler performRequests:@[looks] error:nil];
        for (VNHumanBodyPoseObservation *body in bodies.results) {
            NSMutableDictionary *one = [NSMutableDictionary dictionary]; NSDictionary *all = [body recognizedPointsForJointsGroupName:VNHumanBodyPoseObservationJointsGroupNameAll error:nil];
            for (NSString *name in all) { VNRecognizedPoint *p = all[name]; if (p.confidence > .2) one[name] = @[@(p.location.x*w), @((1-p.location.y)*h), @(p.confidence)]; }
            if (one.count > 3) [people addObject:one];
        }
        for (VNFaceObservation *face in looks.results) {
            NSMutableArray *eyes = [NSMutableArray array];
            for (VNFaceLandmarkRegion2D *eye in @[face.landmarks.leftEye ?: (id)NSNull.null, face.landmarks.rightEye ?: (id)NSNull.null]) {
                if ((id)eye == NSNull.null) continue;
                const CGPoint *p = [eye pointsInImageOfSize:CGSizeMake(w, h)]; NSMutableArray *rim = [NSMutableArray array];
                for (NSUInteger i=0; i<eye.pointCount; ++i) [rim addObject:@[@(p[i].x), @(h-p[i].y)]];
                [eyes addObject:rim];
            }
            NSMutableDictionary *marks = [NSMutableDictionary dictionary]; VNFaceLandmarks2D *l = face.landmarks;
            NSDictionary *named = @{@"contour": l.faceContour ?: (id)NSNull.null, @"left_brow": l.leftEyebrow ?: (id)NSNull.null, @"right_brow": l.rightEyebrow ?: (id)NSNull.null, @"left_eye": l.leftEye ?: (id)NSNull.null,
                @"right_eye": l.rightEye ?: (id)NSNull.null, @"left_pupil": l.leftPupil ?: (id)NSNull.null, @"right_pupil": l.rightPupil ?: (id)NSNull.null, @"nose": l.nose ?: (id)NSNull.null, @"crest": l.noseCrest ?: (id)NSNull.null,
                @"middle": l.medianLine ?: (id)NSNull.null, @"lips": l.outerLips ?: (id)NSNull.null, @"mouth": l.innerLips ?: (id)NSNull.null};
            for (NSString *name in named) {
                VNFaceLandmarkRegion2D *part = named[name]; if ((id)part == NSNull.null) continue;
                const CGPoint *p = [part pointsInImageOfSize:CGSizeMake(w, h)]; NSMutableArray *line = [NSMutableArray array];
                for (NSUInteger i=0; i<part.pointCount; ++i) [line addObject:@[@(p[i].x), @(h-p[i].y)]];
                marks[name] = line;
            }
            CGRect b = face.boundingBox; [faces addObject:@{@"marks": marks, @"turn": @[face.yaw ?: @0, face.pitch ?: @0, face.roll ?: @0],@"box": @[@(b.origin.x*w), @((1-b.origin.y-b.size.height)*h), @(b.size.width*w), @(b.size.height*h)], @"eyes": eyes, @"sure": @(face.confidence)}];
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:@{@"people": people, @"faces": faces} options:0 error:nil];
        if (json && json.length+1 < size) { std::memcpy(words, json.bytes, json.length); words[json.length] = 0; }
        return count;
    }
}

// Where every dot of one picture went in another of the same size: two numbers a dot, across and down.
extern "C" int ashen_picture_moved(const uint8_t *from, const uint8_t *to, int w, int h, float *out) {
    @autoreleasepool {
        auto image = [&](const uint8_t *rgba) {
            CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB); CGDataProviderRef data = CGDataProviderCreateWithData(nullptr, rgba, size_t(w)*h*4, nullptr);
            CGImageRef made = CGImageCreate(w, h, 8, 32, size_t(w)*4, space, CGBitmapInfo(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big, data, nullptr, false, kCGRenderingIntentDefault);
            CGDataProviderRelease(data); CGColorSpaceRelease(space); return made;
        };
        CGImageRef a = image(from), b = image(to); int ok = 0;
        VNGenerateOpticalFlowRequest *ask = [[VNGenerateOpticalFlowRequest alloc] initWithTargetedCGImage:b options:@{}];
        ask.computationAccuracy = VNGenerateOpticalFlowRequestComputationAccuracyVeryHigh; ask.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float;
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:a options:@{}];
        if ([handler performRequests:@[ask] error:nil] && ask.results.count) {
            CVPixelBufferRef m = [(VNPixelBufferObservation *)ask.results.firstObject pixelBuffer]; CVPixelBufferLockBaseAddress(m, kCVPixelBufferLock_ReadOnly);
            if (int(CVPixelBufferGetWidth(m)) == w && int(CVPixelBufferGetHeight(m)) == h) {
                const char *p = (const char *)CVPixelBufferGetBaseAddress(m);
                for (int y=0; y<h; ++y) std::memcpy(out+size_t(y)*w*2, p+y*CVPixelBufferGetBytesPerRow(m), size_t(w)*8);
                ok = 1;
            }
            CVPixelBufferUnlockBaseAddress(m, kCVPixelBufferLock_ReadOnly);
        }
        CGImageRelease(a); CGImageRelease(b); return ok;
    }
}
