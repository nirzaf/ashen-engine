// Apple Metal backend for Ashen Core. Draw passes adapted from renderer.py,
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <VideoToolbox/VideoToolbox.h>
#include <simd/simd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include "Turns.h"

namespace {

// When the chip had work of this process, in seconds of the clock every process shares.
struct Worked {
    std::mutex gate;
    std::vector<std::pair<double, double>> spans;
    static Worked &shared() { static auto *one = new Worked; return *one; }
    void add(double from, double to) {
        std::lock_guard<std::mutex> hold(gate);
        if (!spans.empty() && from >= spans.back().first && from <= spans.back().second) spans.back().second = std::max(to, spans.back().second);
        else spans.emplace_back(from, to);
        if (spans.size() > 65536) spans.clear();       // nobody asks
    }
};

constexpr NSUInteger sunLevels = 6, viewBytes = (3 * 16 + 15 * 4 + sunLevels * 4 + 64 * 16) * sizeof(float);
constexpr NSUInteger natureCount = viewBytes / sizeof(float) - 4; // rows for fire, smoke, water and weather, after those of the towns
enum Features : unsigned { Trace = 1, Bounce = 2, Linear = 4, PQ = 8, Film = 16, Accumulate = 32, SDR10 = 64, SDR12 = 128, Paths = 256 };
constexpr MTLPixelFormat depthFormat = MTLPixelFormatDepth32Float;
constexpr MTLPixelFormat slopeFormat = MTLPixelFormatRG16Float;
using Texture = id<MTLTexture>;
using Pipeline = id<MTLRenderPipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLRenderCommandEncoder>;
using Buffer = id<MTLBuffer>;

// What went wrong, without the warnings a shader compiler puts in front of it.
std::string plainly(NSString *words) {
    NSMutableArray *kept = [NSMutableArray array];
    BOOL found = NO, keep = YES;
    for (NSString *line in [words componentsSeparatedByString:@"\n"]) {
        if ([line containsString:@": warning: "]) keep = NO;
        else if ([line containsString:@" error: "]) keep = found = YES;
        else if ([line containsString:@": note: "]) keep = found;
        if (keep) [kept addObject:line];
    }
    return (found ? [kept componentsJoinedByString:@"\n"] : words).UTF8String;
}

void check(id object, const char *what, NSError *error = nil) {
    if (!object) throw std::runtime_error(error ? plainly(error.localizedDescription) : what);
}

// Layout shared with CoreObject in Core.metal. The host writes the first 36
// floats, its record, and the renderer fills in the mesh addresses.
struct Object {
    float place[12], turn[12], albedo[4], finish[4], data[4];
    uint64_t points, normals, surface;
    MTLResourceID palette;
    uint64_t corners, later, wrap, paint, wear, marks;
    bool smoke() const { return wrapped == UINT32_MAX; }
    uint32_t glows; float upto;
    uint32_t name, wrapped; float moment, emission; uint32_t triangles; float breeze;
};
static_assert(sizeof(Object) == 256);
constexpr NSUInteger recordFloats = 36;
// What a surface says about itself before its light comes along paths, see laidOut.
constexpr MTLPixelFormat factFormats[] = {MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA16Unorm, MTLPixelFormatRGBA16Snorm, MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA8Unorm};
// Someone in a crowd whose steps are all in one mesh, one after another.
inline bool walks(const Object &o) { return o.finish[2] == -21.f && o.finish[0] < 0; }
inline bool sways(const Object &o) { return o.finish[2] == -22.f && (o.data[0] != 0 || o.data[1] != 0); }
constexpr NSUInteger rowBytes = 3 * sizeof(float);
constexpr NSUInteger bindBytes = 36, boneBytes = 72 * sizeof(float), joinBytes = 160; // CoreBind, CoreBone and CoreJoin in Core.metal

// Buffers outlive the mesh that filled them. A mesh rebuilt for each pose
// takes back the memory of an earlier pose once the GPU has finished with it.
struct Storage {
    Buffer data;
    id<MTLAccelerationStructure> tree;
    uint64_t lastUse = 0;
};

// The pictures and numbers that cover a model from a file. CorePaint in Core.metal.
struct Paint {
    Texture pictures[4];
    Buffer record;
    int veil;                 // 0 solid, 1 with holes, 2 like gauze, 3 as its opacity says
};
struct PaintRecord { MTLResourceID pictures[4]; float numbers[20]; };
static_assert(sizeof(PaintRecord) == 112);

// Pictures taken all round a figure. CoreWorn, CoreSeen and CoreWear in Core.metal.
constexpr int wornMost = 44, wornSteps = 12;
struct Worn { std::vector<Texture> pictures; Buffer record; float reach = 0; bool glows = false; }; // reach: how wide the light along its outline is, in metres of its own
struct WornRecord { MTLResourceID pictures[wornMost]; float from[wornMost][4], even[(wornMost+3)*wornSteps][4]; int rings[4]; };
struct Wear { uint64_t set, seen, bind, bones, tone; uint32_t stands, sheer; float middle[2][4]; int kind[4]; };
static_assert(sizeof(WornRecord) == 8*wornMost + 16*wornMost*(1+wornSteps) + 48*wornSteps + 16 && sizeof(Wear) == 96);

// One stretch of what glows in a mesh: the box round it with its whole sides, and how much of that box is surface.
struct Glow { simd_float3 middle; simd_float3 side[3]; float share; };

struct Mesh {
    Storage memory;
    id<MTLAccelerationStructure> tree, partition; // poses share the partition of their first draw
    mutable simd_float3 low = INFINITY, high = -INFINITY;
    float area = -1;          // of all its triangles, once something asks
    NSUInteger count, detail; // vertices, floats of surface detail per vertex
    NSUInteger corners;       // three indices per triangle, or 0 for plain triangles
    NSUInteger cornerOffset;
    uint64_t name;            // never reused, unlike a buffer address
    uint64_t seen = 0;
    // A body bent by its bones keeps only points and normals of its own. The
    // rest it shares with the mesh at rest, and the GPU bends it before it is drawn.
    Mesh *rest = nullptr;
    Buffer bind;              // at rest: which bones move each vertex
    Buffer facing;            // triangles around each vertex in mesh order
    Buffer join;              // at rest: how its arms go over into its trunk. CoreJoin in Core.metal, the grids and what every vertex is of
    NSUInteger tagOffset = 0;
    NSUInteger boneOffset = 0, toneOffset = 0;
    bool hair = false, ground = false; // ground: what the hair hangs over comes after its pose
    bool fresh = false;       // still to be bent
    // A model from a file has bones of another kind, and shapes that move some of its points.
    Buffer skin, looks;       // at rest: bones and shares of each vertex, and every shape in one table
    unsigned ways = 0;
    NSUInteger bones = 0, bodies = 0;
    struct Change { uint32_t first, count; float amount; };
    std::vector<Change> changes;
    const Paint *paint = nullptr;
    const Worn *worn = nullptr;
    bool sheer = false, stands = false; // stands: in the light of the scene, and not in that of its pictures
    Buffer spots, wear;        // where every vertex is on the pictures it wears, and how the figure has turned since
    Buffer marks;              // what blows have left on it, see CoreMarks in Core.metal
    const Mesh &shared() const { return rest ? *rest : *this; }
    // Distant plants draw the first few faces. Give their rays the same indices,
    // rounding up so all the trees on a hillside share a handful of builds.
    std::unordered_map<NSUInteger,std::unique_ptr<Mesh>> prefixes;
    Mesh *prefix(NSUInteger faces) {
        NSUInteger n = 3;
        while (n<corners && n<3*faces) n *= 2;
        if (n>=corners) return this;
        auto &part = prefixes[n];
        if (!part) {
            part = std::make_unique<Mesh>();
            part->memory.data = memory.data;
            part->cornerOffset = cornerOffset;
            part->corners = n;
        }
        return part.get();
    }
    void fell() {                  // a tree that may be half made, and what was to follow from it
        tree = partition = nil;
        for (auto &part : prefixes) part.second->fell();
    }
    void bounds() const {
        if (low.x<=high.x) return;
        auto p = static_cast<const float *>(memory.data.contents);
        for (NSUInteger j=0;j<count;++j,p+=3) {
            simd_float3 at = {p[0],p[1],p[2]};
            low = simd_min(low,at); high = simd_max(high,at);
        }
    }
    float surface() {
        if (rest) return rest->surface();
        if (area >= 0) return area;
        const float *p = static_cast<const float *>(memory.data.contents);
        const uint32_t *c = corners ? reinterpret_cast<const uint32_t *>(static_cast<const char *>(memory.data.contents) + cornerOffset) : nullptr;
        double sum = 0;
        for (NSUInteger i = 0; i + 2 < (corners ?: count); i += 3) {
            const float *q[3];
            for (int k = 0; k < 3; ++k) q[k] = p + 3*(c ? c[i+k] : i+k);
            float a[3], b[3];
            for (int k = 0; k < 3; ++k) a[k] = q[1][k]-q[0][k], b[k] = q[2][k]-q[0][k];
            sum += .5*std::hypot(a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]);
        }
        return area = float(sum);
    }
    // Where it is, if it glows. A cube, a ball or a straight tube fills its box and is one piece. What bends, branches or
    // stands apart leaves its box empty, so it is halved until every piece fills its own. The emptiest large one goes first.
    std::vector<Glow> glowing;
    const std::vector<Glow> &glows() {
        if (rest) return rest->glows();
        if (!glowing.empty()) return glowing;
        const float *p = static_cast<const float *>(memory.data.contents);
        const uint32_t *c = corners ? reinterpret_cast<const uint32_t *>(static_cast<const char *>(memory.data.contents) + cornerOffset) : nullptr;
        auto point = [&](size_t i) { const float *q = p + 3*(c ? c[i] : i); return simd_make_float3(q[0], q[1], q[2]); };
        struct Piece { std::vector<uint32_t> faces; Glow glow; double empty; simd_double3 centre; };
        auto fit = [&](Piece &piece) {
            auto boxed = [&](const simd_float3 *way) {
                simd_float3 lo = INFINITY, hi = -INFINITY;
                for (uint32_t f : piece.faces) for (int k = 0; k < 3; ++k) {
                    const simd_float3 q = point(3*size_t(f)+k), at = {simd_dot(q,way[0]), simd_dot(q,way[1]), simd_dot(q,way[2])};
                    lo = simd_min(lo,at); hi = simd_max(hi,at);
                }
                const simd_float3 m = .5f*(lo+hi), d = hi-lo;
                piece.glow.middle = way[0]*m.x+way[1]*m.y+way[2]*m.z;
                for (int k = 0; k < 3; ++k) piece.glow.side[k] = way[k]*d[k];
                return 2.*(double(d.x)*d.y+double(d.y)*d.z+double(d.z)*d.x);
            };
            double all = 0, spread[6] = {};
            simd_double3 sum = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t f : piece.faces) {
                    const simd_float3 q[3] = {point(3*size_t(f)), point(3*size_t(f)+1), point(3*size_t(f)+2)};
                    const double size = .5*simd_length(simd_cross(q[1]-q[0],q[2]-q[0]));
                    if (!pass) { all += size; sum += simd_double((q[0]+q[1]+q[2])/3.f)*size; continue; }
                    for (const simd_float3 &one : q) {
                        const simd_double3 d = simd_double(one)-piece.centre;
                        const double way[6] = {d.x*d.x, d.y*d.y, d.z*d.z, d.x*d.y, d.y*d.z, d.z*d.x};
                        for (int k = 0; k < 6; ++k) spread[k] += size*way[k];
                    }
                }
                if (!pass) piece.centre = all > 0 ? sum/all : simd_double3{};
            }
            const simd_float3 plain[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
            double box = boxed(plain);
            if (all < .24*box && piece.faces.size() > 1) {
                // The ways it spreads, by turning one pair of axes after the other until none lean.
                double m[3][3] = {{spread[0],spread[3],spread[5]}, {spread[3],spread[1],spread[4]}, {spread[5],spread[4],spread[2]}};
                simd_double3 way[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
                for (int turn = 0; turn < 24; ++turn) {
                    const int i = turn%3 == 2 ? 1 : 0, j = turn%3 == 0 ? 1 : 2;
                    if (std::abs(m[i][j]) < 1e-14*(m[0][0]+m[1][1]+m[2][2])) continue;
                    const double a = .5*std::atan2(2*m[i][j],m[j][j]-m[i][i]), co = std::cos(a), si = std::sin(a);
                    for (int k = 0; k < 3; ++k) { const double x = m[k][i], y = m[k][j]; m[k][i] = co*x-si*y; m[k][j] = si*x+co*y; }
                    for (int k = 0; k < 3; ++k) { const double x = m[i][k], y = m[j][k]; m[i][k] = co*x-si*y; m[j][k] = si*x+co*y; }
                    const simd_double3 x = way[i], y = way[j];
                    way[i] = co*x-si*y; way[j] = si*x+co*y;
                }
                const Glow was = piece.glow;
                const simd_float3 leaning[3] = {simd_float(way[0]), simd_float(way[1]), simd_float(way[2])};
                const double tight = boxed(leaning);
                if (tight < box) box = tight; else piece.glow = was;
            }
            piece.glow.share = box > 0 ? float(all/box) : 0;
            piece.empty = all < .24*box && piece.faces.size() > 1 ? box-all : 0;
        };
        std::vector<Piece> pieces(1);
        for (uint32_t f = 0; f < (corners ?: count)/3; ++f) pieces[0].faces.push_back(f);
        fit(pieces[0]);
        while (pieces.size() < 64) {
            auto worst = std::max_element(pieces.begin(),pieces.end(),[](const Piece &a, const Piece &b) { return a.empty < b.empty; });
            if (!(worst->empty > 0)) break;
            int longest = 0;
            for (int k = 1; k < 3; ++k) if (simd_length(worst->glow.side[k]) > simd_length(worst->glow.side[longest])) longest = k;
            const simd_float3 way = worst->glow.side[longest], centre = simd_float(worst->centre);
            Piece left, right;
            for (uint32_t f : worst->faces) (simd_dot((point(3*size_t(f))+point(3*size_t(f)+1)+point(3*size_t(f)+2))/3.f-centre,way) < 0 ? left : right).faces.push_back(f);
            if (left.faces.empty() || right.faces.empty()) { worst->empty = 0; continue; }
            fit(left); fit(right);
            *worst = std::move(left);
            pieces.push_back(std::move(right));
        }
        for (Piece &piece : pieces) glowing.push_back(piece.glow);
        return glowing;
    }
};

// Give Dispatch independent ranges. It sizes the pool for the machine and current load.
template <class Body> void spread(size_t count, size_t grain, const Body &body) {
    const size_t parts = (count + grain - 1) / grain;
    if (parts < 2) { body(size_t(0), size_t(0), count); return; }
    const Body *work = &body;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        (*work)(i, count * i / parts, count * (i + 1) / parts);
    });
}

struct CoreRenderer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSString *shaders;
    id<MTLDepthStencilState> depthWrite[2], depthMatch[2], depthRead[2], depthOver[2], depthFound;
    using Kind = long long;
    std::unordered_map<Kind, id<MTLComputePipelineState>> air; // light that shows in the air, for each kind of pose
    id<MTLComputePipelineState> pack, bend, facing, skinned, shaped, acted, combed;
    float lastWind = -1;
    Pipeline caster, branchCaster, veilCaster, clothCaster, sky, mirrorSky;
    // Surface pipelines by kind, for the camera and for its reflection.
    std::unordered_map<Kind, Pipeline> surfaces[2];
    std::unordered_map<Kind, Pipeline> hidden[2]; // only the depth of living surfaces, for the same two
    bool tagged; // the shot's hooks can read the tag
    bool veiled; // the shot's hooks can let light through
    Texture pieces, curves;
    std::map<std::array<NSUInteger, 3>, Texture> taken; // where a view already shows something, by its size and samples. Only the chip holds it
    Texture shadow, slopes, color, depth, msaa, mirror, mirrorDepth, mirrorBounce, dummy, passed, passedDepth;
    Buffer scratch;
    // Finished frames wait here while the host prepares the next ones.
    static constexpr unsigned outputs = 3;
    Buffer readback[outputs];
    Command pending[outputs];
    uint64_t until[outputs];   // the last draw that went into each
    // Every buffer not yet seen to have ended well, in order. An upload remembers what to send again.
    inline static std::atomic<bool> refused{false};    // macOS refuses the whole process
    static bool failed(Command cmd) {
        if (cmd.status != MTLCommandBufferStatusError) return false;
        NSError *error = cmd.error;
        if (([error.domain isEqualToString:MTLCommandBufferErrorDomain] && error.code == MTLCommandBufferErrorAccessRevoked)
            || [error.localizedDescription containsString:@"SubmissionsIgnored"]) refused = true;
        return true;
    }
    struct Sent {
        uint64_t serial;
        Command cmd;
        void (^upload)(id<MTLBlitCommandEncoder>);
    };
    std::deque<Sent> sent;
    NSUInteger pathBand = 512*1024, cleanBand = 2*1024*1024;
    bool split = false;        // send each stretch of a sample by itself, for a frame that was cut off twice
    NSUInteger width, height, samples, outWidth, outHeight;
    const unsigned flags;
    NSUInteger frameBytes() const { return outWidth * outHeight * (flags & (SDR10 | SDR12) ? 6 : 3); }
    MTLPixelFormat colorFormat;
    id<MTLFXSpatialScaler> scaler;
    Texture scaled, indirect, indirectMS, combined;
    id<MTLComputePipelineState> filter, integrate, highlights, halve, marks;
    Texture average, spill, glow, reflectance, incoming, across;
    std::vector<Texture> glows;     // the same glow at every size
    Buffer metered;     // the first look of a picture, which says how bright white is
    std::vector<float> weather;
    unsigned spacing = 1;
    Pipeline daySky, natSky[4];
    id<MTLComputePipelineState> meterSamples, meter;
    Buffer readings;    // one float pair per metering point, reused on this renderer's command queue
    Texture travel, travelMS;
    struct Look {
        Texture image, way, soft;                      // what a moment looks like, where each point of it goes next, and how much light came from all around
        Buffer view;
        bool lit = false;
    };
    Look ring[9];
    id<MTLComputePipelineState> memory, reaching, spreading, stranding;
    Texture reach, reached, strands, level, direct;
    std::map<Kind, id<MTLComputePipelineState>> walk;   // what carries light along paths, and what it goes by
    id<MTLComputePipelineState> settle, strider, empty;
    std::vector<std::unique_ptr<Mesh>> strides;        // who walks, as he stands now
    Texture facts[5], sums, even[2], filled;
    bool recipes = false;
    bool daylight = false;
    unsigned builds = 0, tracedFrames = 0;
    std::unordered_map<Mesh *, std::unique_ptr<Mesh>> meshes;
    std::unordered_map<Paint *, std::unique_ptr<Paint>> paints;
    std::unordered_map<Worn *, std::unique_ptr<Worn>> coats;
    std::vector<Storage> spare;
    // The pose on the GPU. Its shadow map and ray structure stay valid until
    // an object, a mesh or the light moves.
    struct Run { NSUInteger first, count; const Mesh *mesh; int kind; };
    std::vector<Object> pose;
    std::vector<Mesh *> live;   // every mesh this pose reads, both ends of the shutter
    std::vector<uint64_t> cast; // mesh names in draw order, with the shadow and ray flags
    std::vector<float> traced;  // where everything stood that rays can meet
    std::vector<Run> drawn, casting, passing; // passing: what rays pass by, for the glass it is seen through
    std::vector<id<MTLResource>> vertexMemory, paintMemory;
    Storage objects, world;
    NSMutableArray<id<MTLAccelerationStructure>> *trees; // of every mesh that rays can meet in this pose
    float sunMatrix[16], sunFit[4 * sunLevels];
    NSUInteger sunSize = 0;
    bool copies = false;      // whether rays meet a list of objects, and not all of them in one tree
    bool posed = false, pictures = false, built = false, plants = false, metal = false, coated = false, glass = false, sharp = false; // built: rays can meet this pose
    bool layout = false, aged = true, shaded = false; // the world has moved since it was built, and holds only what throws a shadow
    NSUInteger wet = 0;       // things with a coat that mirrors, for rays
    Texture outline, outlineDepth, underDepth;           // how far the dots of a figure lie from its outline
    id<MTLComputePipelineState> outlining;
    Pipeline standing, uncovered;
    bool outlined = false;
    NSUInteger worldCount = 0, glowing = 0; // glowing: how many things a shader can look for
    // Command buffers complete in order, so one counter covers every resource.
    uint64_t serial = 0, names = 0;
    std::shared_ptr<std::atomic<uint64_t>> finished = std::make_shared<std::atomic<uint64_t>>(0);
    bool broken = false;
    bool begun = false;       // the chip has been through the first maps of the sun
    // Trees of rays built while the frame before is still under way make films differ from run to run. Metal tracks
    // everything here and no memory of ours is written by the one and read by the other. So a build waits for that frame.
    id<MTLSharedEvent> ended;
    uint64_t lastEnded = 0;   // the serial the last whole frame will leave in it
    dispatch_semaphore_t slots = dispatch_semaphore_create(inFlight);
    static constexpr long inFlight = 8;

    Texture texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count = 1,
                    bool transient = false, MTLTextureUsage extra = MTLTextureUsageUnknown, bool mips = false) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                    width:w height:h mipmapped:mips];
        if (count > 1) {
            desc.textureType = MTLTextureType2DMultisample;
            desc.sampleCount = count;
        }
        desc.storageMode = transient && [device supportsFamily:MTLGPUFamilyApple1]
                         ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        desc.usage = transient ? MTLTextureUsageRenderTarget :
                     (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        desc.usage |= extra;
        Texture tex = [device newTextureWithDescriptor:desc];
        check(tex, "Metal texture allocation failed. Reduce target size or sample count.");
        return tex;
    }

    // The tag a surface is compiled for. Whole tags from 0 to 63 get their own code.
    // The rest share code that reads the tag of each object as it draws.
    // Smoke is a kind of its own, and so is anything seen in a mirror plane. Both
    // drop pixels, and the GPU lights every hidden layer of code that might. Solid
    // code has no such line, so it lights only what the camera sees.
    static constexpr int anyTag = 64, struck = 65, porous = 128, living = 256; // living kinds count from 1 to 4 above the rest
    static constexpr int smoky = 2048; // smoke mixes itself over what is behind it, late, and hides nothing from depth
    static constexpr Kind nature = 1LL<<31; // the air holds fire, smoke or weather, or there is open water
    // Pictures are read by code of their own as well. A shot without any keeps the code it always had.
    static constexpr int painted = 4096, among = 8192, veil = 16384; // it has pictures, another thing has, light passes it
    // Lamps throw shadows, for which rays are needed. A shot without lamps keeps its lighter code.
    static constexpr int lamplit = 32768, many = 65536, dressed = 131072; // many: the picture has several samples a pixel, dressed: it wears pictures
    static constexpr int relit = dressed | veil; // it wears pictures and stands in the light of the scene
    static constexpr int scenery = 262144; // a layer of a place, which what stands in it can shade
    static constexpr int glazed = 524288, beyond = 1048576; // there is glass, and behind it may be things that rays pass by
    static constexpr int listed = 2097152; // rays meet a list of objects
    static constexpr int glossed = 4194304; // rays that mirror can meet a coat that does too
    static constexpr int shining = 8388608; // light itself, which adds to what is behind it and hides nothing
    // Where light outshines what is behind it, a film follows the light from frame to frame and not what is behind.
    bool leads(Kind kind) const { return kind & shining && kind & day && !(kind & porous) && samples == 1; }
    static constexpr int city = 16777216, matter = 33554432, growth = 67108864, folk = 536870912;
    static constexpr int holed = growth | matter | folk;     // their code can drop pixels, see coreHoles
    static constexpr int foliage = 1073741824; // rays can meet leaves
    static constexpr int day = 134217728, solar = 268435456; // day stores faces for the bounce pass, solar also lights mirrors
    static constexpr int alive(Kind kind) { return (kind & (smoky - 1))/living; }
    static constexpr Kind cloth = 1LL<<32, portraits = 1LL<<33; // rays can meet thin cloth or a figure in scene light
    Kind wornRays = 0;
    Kind added = 0;            // what this frame adds to every kind
    Kind grounded = 0;         // and to the layers of a place, once something is there to throw a shadow or a light on them
    Kind adds(int kind, bool reflected) const { return (added | (kind & scenery ? grounded : 0)) & (reflected ? ~(beyond | day) : ~0); }
    int special(const Object &o, const Paint *paint, const Worn *worn = nullptr, bool stands = false) const {
        const float tag = o.turn[11];
        return (o.marks ? struck : tagged && tag >= 0 && tag < 64 && tag == std::floor(tag) ? int(tag) : anyTag)
             + (o.finish[2] >= 32.f ? matter : 0) + (o.smoke() ? porous | smoky : 0) + (o.finish[2] == -20.f ? city : o.finish[2] == -22.f ? growth : o.finish[2] == -21.f ? folk : 0)
             + (o.finish[2] < -8.5f && o.finish[2] > -13.5f ? living*int(-o.finish[2]-7.5f) : 0)
             + (paint ? painted + (paint->veil ? veil : 0) : 0) + (worn ? stands ? relit : dressed : 0)
             + (paint && o.finish[2] < -7.5f && o.finish[2] > -8.5f ? scenery : 0);
    }

    // What goes into the code of a kind.
    MTLCompileOptions *recipe(Kind kind, bool depthOnly, bool compute = false) const {
        auto options = [MTLCompileOptions new];
        NSMutableDictionary *macros = [@{
            @"ASHEN_RT": @(flags & Trace || kind & lamplit ? 1 : 0), @"ASHEN_TRACE": @((flags & Trace) != 0 ? 1 : 0), @"ASHEN_GI": @(flags & Bounce || kind & day ? 1 : 0),
            @"ASHEN_DAY": @(kind & day ? 1 : 0), @"ASHEN_SOLAR": @(kind & solar ? 1 : 0),
            @"ASHEN_LINEAR": @((flags & Linear) != 0 ? 1 : 0), @"ASHEN_PQ": @((flags & PQ) != 0 ? 1 : 0),
            @"ASHEN_SDR_BITS": @(flags & SDR12 ? 12 : flags & SDR10 ? 10 : 8),
            @"ASHEN_FILM": @((flags & Film) != 0 ? 1 : 0), @"ASHEN_PATHS": @((flags & Paths) != 0 ? 1 : 0)
        } mutableCopy];
        if ((kind & 127) < anyTag) macros[@"ASHEN_TAG"] = @(kind & 127);
        macros[@"ASHEN_MARKS"] = @((kind & 127) == struck ? 1 : 0); // it reads its tag as it is drawn
        macros[@"ASHEN_SOLID"] = @(kind & porous ? 0 : 1);
        macros[@"ASHEN_MATTER"] = @(kind & matter ? 1 : 0);
        macros[@"ASHEN_FOLIAGE"] = @(kind & foliage ? 1 : 0);
        macros[@"ASHEN_GROW"] = @(kind & growth ? 1 : 0);
        macros[@"ASHEN_FOLK"] = @(kind & folk ? 1 : 0);
        macros[@"ASHEN_CITY"] = @(kind & city ? 1 : 0);
        macros[@"ASHEN_LIFE"] = @(alive(kind));
        macros[@"ASHEN_PAINT"] = @(kind & painted ? 1 : 0);
        macros[@"ASHEN_WORN"] = @(kind & dressed ? 1 : 0);
        if (kind & cloth) macros[@"ASHEN_SHEER"] = @1;
        if (kind & portraits) macros[@"ASHEN_RELIGHT"] = @1;
        macros[@"ASHEN_PLACE"] = @(kind & scenery ? 1 : 0);
        macros[@"ASHEN_VEIL"] = @((kind & relit) == veil ? 1 : 0);
        macros[@"ASHEN_STANDS"] = @((kind & relit) == relit ? 1 : 0);
        macros[@"ASHEN_VEILED"] = @(veiled ? 1 : 0);
        macros[@"ASHEN_AMONG"] = @(kind & among ? 1 : 0);
        macros[@"ASHEN_GLASS"] = @(kind & glazed ? 1 : 0);
        macros[@"ASHEN_COPIES"] = @(kind & listed ? 1 : 0);
        macros[@"ASHEN_COAT"] = @(kind & glossed ? 1 : 0);
        macros[@"ASHEN_BEYOND"] = @(kind & beyond ? 1 : 0);
        macros[@"ASHEN_SHINING"] = @(kind & shining ? 1 : 0);
        macros[@"ASHEN_LEADS"] = @(leads(kind) ? 1 : 0);
        macros[@"ASHEN_SMOKE"] = @(kind & smoky ? 1 : 0);
        macros[@"ASHEN_MANY"] = @(kind & many ? 1 : 0);
        macros[@"ASHEN_NATURE"] = @(kind & nature ? 1 : 0);
        if (depthOnly) macros[@"ASHEN_HIDDEN"] = @1;
        if (compute) macros[@"ASHEN_KERNEL"] = @1;
        if (flags & Paths && compute && !(kind & lamplit)) macros[@"ASHEN_EMPTY_AIR"] = @1;
        options.preprocessorMacros = macros;
        // What macOS 13 speaks. Unasked, the newest one is used, whose built-in picture types take a second to read for every variant.
        options.languageVersion = MTLLanguageVersion3_0;
        options.preserveInvariance = true;
        return options;
    }

    // Built from the source once, however many ask for it at the same moment.
    struct Once { std::once_flag done; id<MTLLibrary> library; std::string failed; };
    std::mutex making;
    std::map<std::string, std::shared_ptr<Once>> libraries;
    id<MTLLibrary> compile(const std::string &key, MTLCompileOptions *options) {
        std::shared_ptr<Once> one;
        {
            std::lock_guard<std::mutex> hold(making);
            auto &found = libraries[key];
            if (!found) found = std::make_shared<Once>();
            one = found;
        }
        std::call_once(one->done, [&] {
            NSError *error = nil;
            id<MTLDevice> gpu = device;
            NSString *words = shaders;
            one->library = asked(^id(NSError **wrong) { return [gpu newLibraryWithSource:words options:options error:wrong]; }, &error);
            if (!one->library) one->failed = error ? plainly(error.localizedDescription) : "Could not compile Core.metal";
        });
        if (!one->library) throw std::runtime_error(one->failed);
        return one->library;
    }

    // Shaders are built by a service of macOS, and now and then an answer from it never comes. Then the same is asked again,
    // and the first answer counts. Long ones on a small Mac are not lost, since nobody stops waiting for them.
    static id asked(id (^make)(NSError **), NSError **error = nullptr) {
        struct Reply { std::mutex gate; std::condition_variable news; id made; NSError *wrong; bool there = false; };
        auto reply = std::make_shared<Reply>();
        std::unique_lock<std::mutex> hold(reply->gate);
        for (int again = 0; again < 4 && !reply->there; ++again) {
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                @autoreleasepool {
                    NSError *wrong = nil;
                    id made = make(&wrong);
                    std::lock_guard<std::mutex> own(reply->gate);
                    if (!reply->there) reply->made = made, reply->wrong = wrong, reply->there = true;
                    reply->news.notify_all();
                }
            });
            reply->news.wait_for(hold, std::chrono::seconds(60), [&] { return reply->there; });
        }
        if (error) *error = reply->there ? reply->wrong : [NSError errorWithDomain:@"Ashen" code:1 userInfo:
            @{NSLocalizedDescriptionKey: @"The shader compiler of macOS did not answer. Run the same command again"}];
        return reply->made;
    }

    // What has been built is kept on disk under everything that went into it, and serves every later start and every copy of
    // Ashen with the same shader. A file holds the library and the code for this chip, so loading it needs no compiler.
    NSString *cache;
    struct Kept { id<MTLLibrary> library; id<MTLBinaryArchive> code; NSURL *file; id<MTLBinaryArchive> fresh; };
    // `way` is how much of the code its parts share, see SHARED_TRACE. Whichever could be built is kept under the same name,
    // and the first that is asked for looks there. People get through with one search for all rays.
    static int firstWay(Kind kind, bool compute) { return kind & solar && kind & folk && !compute ? 8 : 0; }
    Kept kept(NSString *functions, Kind kind, bool depthOnly, int way = 0, bool compute = false) {
        auto options = recipe(kind, depthOnly, compute);
        NSMutableString *words = [NSMutableString stringWithFormat:@"%lu %d", (unsigned long)options.languageVersion, options.preserveInvariance];
        for (NSString *name in [options.preprocessorMacros.allKeys sortedArrayUsingSelector:@selector(compare:)])
            [words appendFormat:@" %@=%@", name, options.preprocessorMacros[name]];
        uint64_t hash = 1469598103934665603ull;
        for (const char *c = words.UTF8String; *c; ++c) hash = (hash ^ uint8_t(*c)) * 1099511628211ull;
        Kept result;
        result.file = [NSURL fileURLWithPath:[cache stringByAppendingFormat:@"-%@-%016llx.metallib", functions, hash]];
        auto d = [MTLBinaryArchiveDescriptor new];
        d.url = result.file;
        result.code = [device newBinaryArchiveWithDescriptor:d error:nullptr];
        if (result.code && way == firstWay(kind, compute)) result.library = [device newLibraryWithURL:result.file error:nullptr];
        if (result.library) utimes(result.file.fileSystemRepresentation, nullptr); // what was used longest ago goes first
        else {
            if (way) {
                [words appendFormat:@" way %d", way];
                auto macros = [options.preprocessorMacros mutableCopy];
                macros[@"ASHEN_WAY"] = @(way);
                options.preprocessorMacros = macros;
            }
            result.library = compile(words.UTF8String, options);
            result.code = nil;
        }
        return result;
    }

    // Metal checks the full pipeline descriptor on a hit. A miss or a read-only cache still draws. False when the compiler
    // stopped, which it would do again.
    bool keep(Kept &from, MTLRenderPipelineDescriptor *draw, MTLComputePipelineDescriptor *work, NSError **error) {
        auto saved = from.code;
        if (!saved) {
            id<MTLDevice> gpu = device;
            saved = asked(^id(NSError **wrong) {
                auto fresh = [gpu newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:wrong];
                const bool in = draw ? [fresh addRenderPipelineFunctionsWithDescriptor:draw error:wrong] : [fresh addComputePipelineFunctionsWithDescriptor:work error:wrong];
                return in ? fresh : nil;
            }, error);
            if (!saved) return ![(*error).localizedDescription containsString:@"interrupted"];
            from.fresh = saved;
        }
        if (draw) draw.binaryArchives = @[saved];
        else work.binaryArchives = @[saved];
        return true;
    }

    // The largest shaders are close to what Apple's compiler can take, and which form of one is too much for it differs from
    // chip to chip. The first gets through for nearly all. If it does not, three others are asked for at once. The first in
    // the list that was built counts and is kept, whichever came first, so every process draws with the same.
    template <class Make> auto formed(Kind kind, bool compute, const char *trouble, Make make) -> decltype(make(0).first) {
        const std::vector<std::vector<int>> asks = !(kind & solar) ? std::vector<std::vector<int>>{{0}}
            : firstWay(kind, compute) ? std::vector<std::vector<int>>{{firstWay(kind, compute)}, {0, 4, 12}, {1, 9, 13}, {2, 3, 5}}
            : compute ? std::vector<std::vector<int>>{{0}, {8, 2, 10}}
            : kind & nature ? std::vector<std::vector<int>>{{0}, {8, 4, 12}, {1, 9, 13}, {2, 3, 5}}
            : std::vector<std::vector<int>>{{0}, {8, 1, 9}, {2, 3, 10}};
        NSError *error = nil;
        for (const auto &ways : asks) {
            std::vector<decltype(make(0))> made(ways.size());
            std::vector<NSError *> wrong(ways.size());
            std::vector<std::string> broken(ways.size());
            auto *out = made.data();
            auto *why = wrong.data();
            auto *what = broken.data();
            const int *way = ways.data();
            dispatch_apply(ways.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                @autoreleasepool {
                    NSError *no = nil;
                    try { out[i] = make(way[i], &no); why[i] = no; }
                    catch (const std::exception &e) { what[i] = e.what(); }
                }
            });
            for (size_t i = 0; i < ways.size(); ++i) {
                if (made[i].first) {
                    const Kept &from = made[i].second;
                    if (from.fresh) {
                        NSURL *temp = [from.file URLByAppendingPathExtension:NSUUID.UUID.UUIDString];
                        if ([from.fresh serializeToURL:temp error:nullptr]) std::rename(temp.fileSystemRepresentation, from.file.fileSystemRepresentation);
                    }
                    return made[i].first;
                }
                error = wrong[i] ?: error;
            }
            for (const auto &one : broken) if (!one.empty()) throw std::runtime_error(one); // the source is wrong, and in any other form as well
        }
        check(nil, trouble, error);
        return nil;
    }

    Pipeline pipeline(NSString *vertex, NSString *fragment, MTLPixelFormat format, NSUInteger count,
                      Kind kind = anyTag, bool depthOnly = false) {
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.label = kind == anyTag || !fragment ? fragment ?: vertex : [fragment stringByAppendingFormat:@" kind %lld", kind];
        desc.colorAttachments[0].pixelFormat = format;
        if (depthOnly) desc.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        if (kind & shining) {
            auto light = desc.colorAttachments[0];
            light.blendingEnabled = YES;
            light.sourceRGBBlendFactor = light.destinationRGBBlendFactor = MTLBlendFactorOne;
            light.writeMask = MTLColorWriteMaskAll & ~MTLColorWriteMaskAlpha; // the mask of what lies behind it stays
        } else if (kind & smoky) {
            auto air = desc.colorAttachments[0];
            air.blendingEnabled = YES;
            air.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            air.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            air.writeMask = MTLColorWriteMaskAll & ~MTLColorWriteMaskAlpha;
            if (flags & Paths) {                       // alpha says how much of the light to come shows through
                air.sourceAlphaBlendFactor = MTLBlendFactorZero;
                air.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                air.writeMask = MTLColorWriteMaskAll;
            }
        }
        if ((flags & Bounce || kind & day) && format == colorFormat) {
            desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            if (depthOnly || kind & (shining | smoky) || [fragment isEqualToString:@"coreSky"])
                desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        }
        if (kind & day) {
            desc.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA16Float;
            desc.colorAttachments[2].writeMask = desc.colorAttachments[1].writeMask;
            desc.colorAttachments[3].pixelFormat = MTLPixelFormatRGBA16Float;
            desc.colorAttachments[3].writeMask = !depthOnly && leads(kind) ? MTLColorWriteMaskAll : desc.colorAttachments[1].writeMask;
        }
        if (flags & Paths && format == colorFormat) for (int i = 1; i < 6; ++i) {
            desc.colorAttachments[i].pixelFormat = factFormats[i-1];
            if (depthOnly || kind & (shining | smoky) || !fragment || [fragment isEqualToString:@"coreSky"])
                desc.colorAttachments[i].writeMask = MTLColorWriteMaskNone;
        }
        desc.depthAttachmentPixelFormat = depthFormat;
        if (format == colorFormat) desc.stencilAttachmentPixelFormat = MTLPixelFormatStencil8; // see drawRuns
        desc.rasterSampleCount = count;
        return formed(kind, false, "Could not create Core render pipeline", [&](int way, NSError **error = nullptr) {
            Kept from = kept([NSString stringWithFormat:@"%@-%@-%lu", vertex, fragment, count], kind, depthOnly, way);
            MTLRenderPipelineDescriptor *one = [desc copy];
            one.vertexFunction = [from.library newFunctionWithName:vertex];
            one.fragmentFunction = fragment ? [from.library newFunctionWithName:fragment] : nil;
            Pipeline result = nil;
            id<MTLDevice> gpu = device;
            NSError *wrong = nil;
            if (keep(from, one, nil, &wrong)) result = asked(^id(NSError **e) { return [gpu newRenderPipelineStateWithDescriptor:one error:e]; }, &wrong);
            if (error) *error = wrong;
            return std::make_pair(result, from);
        });
    }

    // Whether the depth of a surface goes first, which it does for all that is solid. If the shot can let light through
    // anything, its whole code says which pixels are dropped, and only living surfaces are worth running that twice.
    // What wears pictures may be thin cloth, which covers only some of the samples.
    bool depthFirst(int kind) const { return !(kind & (dressed | shining | smoky)) && (alive(kind) || (!veiled && !(kind & (porous | veil)))); }
    // Snow and waves move a surface, so its depth has to know of the weather too.
    Kind depthKind(const Run &run, int add) const { return (added & nature) | (veiled ? run.kind | (add & porous) : anyTag + alive(run.kind)*living + (run.kind & (add & porous ? holed | city : holed)) + (add & porous)) | (daylight && !(add & porous) ? day : 0); }

    // Whatever is about to be drawn with and has not been built is asked for at once, so the wait is that of the slowest.
    using Jobs = std::map<const void *, std::function<void()>>; // by where it goes, so nothing is asked for twice
    template <class Slot, class Make> static void want(Jobs &jobs, Slot &slot, Make make) {
        if (!slot) jobs.emplace(&slot, [&slot, make] { slot = make(); });
    }
    static void build(const Jobs &jobs) {
        std::vector<const std::function<void()> *> all;
        for (const auto &job : jobs) all.push_back(&job.second);
        std::mutex gate;
        std::string failed;
        std::mutex *one = &gate;
        std::string *what = &failed;
        const auto *list = all.data();
        if (all.size())
            dispatch_apply(all.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                try {
                    (*list[i])();
                } catch (const std::exception &e) {
                    std::lock_guard<std::mutex> hold(*one);
                    *what = e.what();
                }
            });
        if (!failed.empty()) throw std::runtime_error(failed);
    }

    void wantSurfaces(Jobs &jobs, bool reflected, const std::vector<Run> &runs) {
        const NSUInteger count = reflected ? 1 : samples;
        for (const auto &run : runs) {
            const Kind kind = run.kind | adds(run.kind, reflected) | (reflected ? porous : 0);
            want(jobs, surfaces[reflected][kind], [=] { return pipeline(@"coreGeometry", @"coreSurface", colorFormat, count, kind); });
            if (!depthFirst(run.kind)) continue;
            const Kind under = depthKind(run, reflected ? porous : 0);
            want(jobs, hidden[reflected][under], [=] { return pipeline(@"coreGeometry", veiled ? @"coreSurface" : under & (holed | porous) ? @"coreHoles" : nil, colorFormat, count, under, true); });
        }
    }

    int natural(bool mirrored) const { return mirrored ? 1 : daylight ? 2 : 0; }
    Kind lightKind(bool lit) const { return anyTag | (lit ? day | solar : added & nature ? added & (nature | solar) : 0) | (samples > 1 ? many : 0) | (built ? lamplit | (grounded & (among | glazed | listed | foliage | cloth | (lit ? portraits : 0))) : 0); }

    // What a path can meet decides the code that carries the light.
    Kind pathKind() const { return anyTag | (added & (solar | lamplit | among | glazed | listed | foliage | cloth | portraits)) | (recipes ? matter : 0); }

    // Everything one frame draws with, once it is known what is in it and how it is lit.
    void prepare(const float *view, bool reflected) {
        started();
        Jobs jobs;
        if (daylight) {
            want(jobs, daySky, [=] { return pipeline(@"coreBackground", @"coreSky", colorFormat, samples, anyTag | day); });
            if (integrate && !(flags & Trace)) want(jobs, memory, [=] { return kernel(@"coreMemory"); }), want(jobs, reaching, [=] { return kernel(@"coreReach"); }), want(jobs, spreading, [=] { return kernel(@"coreSpread"); }), want(jobs, stranding, [=] { return kernel(@"coreStrand"); });
            const Kind kind = lightKind(true);
            if (built) want(jobs, air[kind], [=] { return kernel(@"coreIndirect", kind); });        // nothing stands in an empty view
            if (built) want(jobs, air[~kind], [=] { return kernel(@"coreGather", kind); });
        }
        if (added & nature) for (bool mirrored : {false, true}) if (!mirrored || reflected)
            want(jobs, natSky[natural(mirrored)], [=] { return pipeline(@"coreBackground", @"coreSky", colorFormat, mirrored ? 1 : samples, anyTag | nature | (daylight && !mirrored ? day : 0)); });
        if (flags & Paths) {
            if (!built) want(jobs, empty, [=] { return kernel(@"coreEmpty"); });
            else want(jobs, walk[pathKind()], [=] { return kernel(@"coreWalk", pathKind()); });
            want(jobs, settle, [=] { return kernel(@"coreSettle"); });
        }
        if (view[22*4+1] > 0 || added & nature) {
            const Kind kind = lightKind(false);
            want(jobs, air[kind], [=] { return kernel(@"coreAir", kind); });
        }
        for (const Run &run : casting) {
            if (run.kind & growth) want(jobs, branchCaster, [=] { return pipeline(@"branchCaster", @"branchSlope", slopeFormat, 1, anyTag | growth); });
            const int kind = run.kind;
            if (kind & dressed) want(jobs, clothCaster, [=] { return pipeline(@"coreClothCaster", @"coreClothSlope", slopeFormat, 1, anyTag | cloth); });
            if ((kind & relit) == veil) want(jobs, veilCaster, [=] { return pipeline(@"coreVeilCaster", @"coreVeilSlope", slopeFormat, 1, kind); });
        }
        if (autoExposure(view)) {
            want(jobs, meterSamples, [=] { return kernel(@"coreMeterSamples"); });
            want(jobs, meter, [=] { return kernel(@"coreMeter"); });
        }
        wantSurfaces(jobs, false, drawn);
        if (added & beyond) wantSurfaces(jobs, true, passing);
        if (reflected) {
            wantSurfaces(jobs, true, drawn);
            if (samples > 1) want(jobs, mirrorSky, [=] { return pipeline(@"coreBackground", @"coreSky", colorFormat, 1); });
        }
        build(jobs);
        if (reflected && samples == 1) mirrorSky = sky;
    }

    // What every shot draws with is built while the first pose is still being made.
    dispatch_group_t starting = dispatch_group_create();
    std::string startFailed;
    void start() {
        dispatch_group_async(starting, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            try {
                Jobs jobs;
                want(jobs, caster, [=] { return pipeline(@"coreCaster", @"coreSlope", slopeFormat, 1); });
                want(jobs, sky, [=] { return pipeline(@"coreBackground", @"coreSky", colorFormat, samples); });
                if (!tagged) want(jobs, surfaces[0][anyTag], [=] { return pipeline(@"coreGeometry", @"coreSurface", colorFormat, samples); });
                want(jobs, pack, [=] { return kernel(@"corePack"); });
                if (scaler) want(jobs, marks, [=] { return kernel(@"coreMarks"); });
                if (averages()) want(jobs, integrate, [=] { return kernel(@"coreIntegrate", anyTag | (samples > 1 ? many : 0)); });
                if (flags & Film) want(jobs, highlights, [=] { return kernel(@"coreHighlights"); }), want(jobs, halve, [=] { return kernel(@"coreHalve"); });
                if (flags & Bounce) want(jobs, filter, [=] { return kernel(@"coreDenoise"); });
                build(jobs);
            } catch (const std::exception &e) {
                startFailed = e.what();
            }
        });
    }
    void started() {
        waitFor([&](dispatch_time_t until) { return dispatch_group_wait(starting, until); });
        ready();
        if (!startFailed.empty()) throw std::runtime_error(startFailed);
    }

    CoreRenderer(unsigned w, unsigned h, unsigned size, unsigned count, const char *source,
                 unsigned ow, unsigned oh, unsigned options, const char *folder)
    : width(w), height(h), samples(count), outWidth(ow), outHeight(oh), flags(options),
      colorFormat(flags & (Linear | SDR10 | SDR12) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm) {
        device = MTLCreateSystemDefaultDevice();
        check(device, "Metal device unavailable");
        // Count the full picture before allocating any of it. Leave room for meshes and their trees.
        static std::mutex allocating;
        std::unique_lock<std::mutex> hold(allocating, std::defer_lock);
        if (flags & Paths) {
            hold.lock();
            const NSUInteger whole = NSProcessInfo.processInfo.physicalMemory;
            NSUInteger room = std::min<NSUInteger>(device.recommendedMaxWorkingSetSize,whole/2);
            room -= std::min(room,device.currentAllocatedSize);
            vm_statistics64_data_t pages{};
            mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
            auto host = mach_host_self();
            if (host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&pages),&n)==KERN_SUCCESS) {
                NSUInteger free = pages.free_count + pages.purgeable_count + pages.external_page_count - pages.speculative_count;
                room = std::min(room,free*vm_page_size);
            }
            mach_port_deallocate(mach_task_self(),host);
            // Surface, sums, two cleaning buffers, colour and depth. Output includes bloom and three readbacks.
            const NSUInteger need = (44+128+64+8+4)*width*height + (12+(w!=ow || h!=oh ? 8 : 0))*outWidth*outHeight + 8ul*sunLevels*size*size;
            if (need+std::min<NSUInteger>(whole/12,1ul<<30)>room)
                throw std::runtime_error("Not enough free memory for photo. Use a smaller size or close another renderer.");
        }
        if (![device supportsTextureSampleCount:samples])
            throw std::runtime_error("Requested MSAA sample count is unavailable on this GPU");
        if ((flags & Trace) && !device.supportsRaytracingFromRender)
            throw std::runtime_error("Ray tracing in render passes unavailable. Choose lighting=raster.");
        if (frameBytes() > device.maxBufferLength)
            throw std::runtime_error("Output exceeds this GPU's buffer limit");
        // Uploads, stretches and whole draws share eight slots. Leave room for their callbacks to return.
        queue = [device newCommandQueueWithMaxCommandBufferCount:2*inFlight];
        check(queue, "Could not create Metal queue");
        ended = [device newSharedEvent];
        check(ended, "Could not create a Metal event");
        char system[32] = "";                          // code made before an update of macOS no longer fits after it
        size_t length = sizeof(system);
        sysctlbyname("kern.osversion", system, &length, nullptr, 0);
        cache = [NSString stringWithFormat:@"%s-%@-%s-%u", folder, [device.name stringByReplacingOccurrencesOfString:@" " withString:@"-"], system, flags];
        shaders = [NSString stringWithUTF8String:source];
        tagged = std::strstr(source, "tag = CORE_TAG(");
        veiled = std::strstr(source, "// ASHEN_VEILED");
        auto ds = [MTLDepthStencilDescriptor new];
        auto mark = [MTLStencilDescriptor new];
        mark.depthStencilPassOperation = MTLStencilOperationIncrementClamp;
        for (int i=0;i<2;++i) {
            ds.depthCompareFunction = i ? MTLCompareFunctionGreater : MTLCompareFunctionLess;
            ds.depthWriteEnabled = NO;
            depthRead[i] = [device newDepthStencilStateWithDescriptor:ds];
            ds.depthWriteEnabled = YES;
            depthWrite[i] = [device newDepthStencilStateWithDescriptor:ds];
            ds.frontFaceStencil = ds.backFaceStencil = mark;
            depthOver[i] = [device newDepthStencilStateWithDescriptor:ds];
            ds.frontFaceStencil = ds.backFaceStencil = nil;
            ds.depthCompareFunction = i ? MTLCompareFunctionGreaterEqual : MTLCompareFunctionLessEqual;
            depthMatch[i] = [device newDepthStencilStateWithDescriptor:ds];
            check(depthRead[i] && depthWrite[i] && depthOver[i] ? depthMatch[i] : nil, "Could not create depth state");
        }
        ds.depthCompareFunction = MTLCompareFunctionEqual;
        ds.depthWriteEnabled = NO;
        mark.stencilCompareFunction = MTLCompareFunctionEqual; // to 0, where nothing is shown yet
        ds.frontFaceStencil = ds.backFaceStencil = mark;
        depthFound = [device newDepthStencilStateWithDescriptor:ds];
        check(depthFound, "Could not create depth state");
        sunSize = size;
        sunMaps(1);
        if (w != ow || h != oh) {
            if (![MTLFXSpatialScalerDescriptor supportsDevice:device])
                throw std::runtime_error("MetalFX spatial scaling unavailable. Choose scale=native.");
            auto desc = [MTLFXSpatialScalerDescriptor new];
            desc.colorTextureFormat = desc.outputTextureFormat = colorFormat;
            desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
            desc.inputWidth = w; desc.inputHeight = h;
            desc.outputWidth = ow; desc.outputHeight = oh;
            scaler = [desc newSpatialScalerWithDevice:device];
            check(scaler, "MetalFX could not create an HDR spatial scaler. Choose scale=native.");
            scaled = texture(colorFormat, ow, oh, 1, false, scaler.outputTextureUsage | MTLTextureUsageShaderWrite);
            scaler.inputContentWidth = w; scaler.inputContentHeight = h;
            scaler.outputTexture = scaled;
        }
        color = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
        if (averages()) {
            average = texture(colorFormat,w,h,1,false,scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
            spill = texture(colorFormat,w,h,1,false,MTLTextureUsageShaderWrite);
        }
        if (flags & Film) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                         width:(ow+1)/2 height:(oh+1)/2 mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            desc.usage |= MTLTextureUsagePixelFormatView;
            glow = [device newTextureWithDescriptor:desc];
            check(glow, "Could not allocate highlight pyramid");
            for (NSUInteger k=0;k<glow.mipmapLevelCount;++k)
                glows.push_back([glow newTextureViewWithPixelFormat:glow.pixelFormat textureType:MTLTextureType2D levels:NSMakeRange(k,1) slices:NSMakeRange(0,1)]);
        }
        if (flags & Bounce) {
            bounceTargets();
        }
        if (flags & Paths) {
            for (int i = 0; i < 5; ++i) facts[i] = texture(factFormats[i], w, h, 1, false, i==3 ? MTLTextureUsageShaderWrite : MTLTextureUsageUnknown);
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
            desc.textureType = MTLTextureType2DArray;
            desc.arrayLength = 8;
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            sums = [device newTextureWithDescriptor:desc];
            check(sums, "No room for the paths of light. Choose a smaller size.");
            desc.pixelFormat = MTLPixelFormatRGBA16Float;
            desc.arrayLength = 4;
            for (Texture __strong &one : even) one = [device newTextureWithDescriptor:desc], check(one, "No room for the paths of light. Choose a smaller size.");
            // Once the paths are summed, neither the surface nor its own light is read again.
            filled = facts[3];
            combined = color;
        }
        depth = texture(depthFormat, w, h, samples, true);
        if (samples > 1) msaa = texture(colorFormat, w, h, samples, !(flags & Linear));
        dummy = texture(colorFormat, 1, 1);
        start();
    }

    // Whether several looks or samples of a pixel are averaged as the eye takes them.
    bool averages() const { return flags & Accumulate || (flags & Linear && samples > 1); }

    void bounceTargets() {
        indirect = texture(MTLPixelFormatRGBA16Float, width, height);
        if (samples > 1) indirectMS = texture(MTLPixelFormatRGBA16Float, width, height, samples, !daylight);
        combined = texture(colorFormat, width, height, 1, false, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
    }

    // Ray structures circulate among themselves, never under a mesh.
    Storage reserve(NSUInteger bytes, bool tree = false) {
        if (bytes > device.maxBufferLength) throw std::runtime_error("Geometry exceeds GPU buffer size");
        const uint64_t done = finished->load();
        Storage result;
        size_t best = spare.size();
        for (size_t i = 0; i < spare.size(); ++i) {
            const auto &s = spare[i];
            if (s.lastUse > done || (s.tree != nil) != tree || s.data.length < bytes || s.data.length > 2*bytes + 65536) continue;
            if (best == spare.size() || s.data.length < spare[best].data.length) best = i;
        }
        if (best < spare.size()) {
            result = spare[best];
            spare.erase(spare.begin() + best);
        } else {
            // Leave a little room so a mesh that breathes keeps its buffer.
            result.data = [device newBufferWithLength:bytes + bytes/16 options:MTLResourceStorageModeShared];
            check(result.data, "Geometry upload failed");
        }
        return result;
    }

    void recycle(Storage &s) {
        if (s.data) spare.push_back(s);
        s = {};
        const uint64_t done = finished->load();
        size_t total = 0;
        for (const auto &old : spare) total += old.data.length + old.tree.size;
        for (size_t i = 0; (spare.size() > 24 || total > (64ul << 20)) && i < spare.size();) {
            if (spare[i].lastUse > done) { ++i; continue; }
            total -= spare[i].data.length + spare[i].tree.size;
            spare.erase(spare.begin() + i);
        }
    }

    static void copy(char *dst, const void *src, size_t bytes) {
        spread(bytes, 2 << 20, [&](size_t, size_t a, size_t b) {
            std::memcpy(dst + a, static_cast<const char *>(src) + a, b - a);
        });
    }

    Mesh *addMesh(const float *points, const float *normals, const float *extra, const uint32_t *corners,
                  NSUInteger detail, NSUInteger count, NSUInteger indices) {
        auto mesh = std::make_unique<Mesh>();
        mesh->count = count;
        mesh->detail = detail;
        mesh->name = ++names;
        const NSUInteger block = count * rowBytes;
        mesh->corners = indices;
        mesh->cornerOffset = 2*block + count*detail*sizeof(float);
        mesh->memory = reserve(mesh->cornerOffset + indices*sizeof(uint32_t));
        auto dst = static_cast<char *>(mesh->memory.data.contents);
        copy(dst, points, block);
        copy(dst + block, normals, block);
        if (detail) copy(dst + 2*block, extra, count*detail*sizeof(float));
        if (indices) copy(dst + mesh->cornerOffset, corners, indices*sizeof(uint32_t));
        Mesh *key = mesh.get();
        meshes.emplace(key, std::move(mesh));
        return key;
    }

    // What the bones of a mesh at rest hold, 32 bytes for every vertex.
    void bindMesh(Mesh *rest, const void *bind, bool surface) {
        const NSUInteger bytes = rest->count * bindBytes;
        rest->bind = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(rest->bind, "Geometry upload failed");
        copy(static_cast<char *>(rest->bind.contents), bind, bytes);
        if (!bend) bend = kernel(@"coreBend"), facing = kernel(@"coreFacing"), acted = kernel(@"coreAct");
        if (!surface || !rest->corners) return;
        // Each vertex sums its faces in the same order on every draw.
        NSUInteger n = rest->count, m = rest->corners;
        rest->facing = [device newBufferWithLength:(n+1+m)*sizeof(uint32_t) options:MTLResourceStorageModeShared];
        check(rest->facing, "Cannot store skin triangles. Reduce mesh detail.");
        auto index = static_cast<const uint32_t *>(rest->memory.data.contents)+rest->cornerOffset/4;
        auto list = static_cast<uint32_t *>(rest->facing.contents);
        std::fill_n(list,n+1,0u);
        for (NSUInteger i=0;i<m;++i) {
            if (index[i]>=n) throw std::runtime_error("Skin triangle outside the mesh. Check the vertex indices.");
            ++list[index[i]];
        }
        list[0] += n+1;
        for (NSUInteger i=1;i<=n;++i) list[i] += list[i-1];
        for (NSUInteger i=m;i--;) list[--list[index[i]]] = i/3;
    }

    void joinMesh(Mesh *rest, const void *join, size_t bytes, const uint8_t *tags) {
        rest->join = [device newBufferWithLength:bytes+rest->count options:MTLResourceStorageModeShared];
        check(rest->join, "Geometry upload failed");
        std::memcpy(rest->join.contents, join, bytes);
        std::memcpy(static_cast<char *>(rest->join.contents)+bytes, tags, rest->count);
        rest->tagOffset = bytes;
    }

    static void ranged(const Mesh *rest, const std::vector<Mesh::Change> &changes) {
        for (const auto &c : changes)
            if (!rest->looks || (uint64_t(c.first) + c.count)*28 > rest->looks.length) throw std::runtime_error("A shape is out of range");
    }

    // The same mesh in another pose. Only its bones cross to the GPU, and how much its face takes of each of its shapes.
    Mesh *poseMesh(Mesh *rest, const float *bones, NSUInteger count, const uint32_t *body, size_t bodies, const Mesh::Change *changes, size_t changed) {
        if (!rest->bind) throw std::runtime_error("This mesh has no bones");
        auto mesh = std::make_unique<Mesh>();
        mesh->count = rest->count;
        mesh->detail = rest->detail;
        mesh->corners = rest->corners;
        mesh->cornerOffset = rest->cornerOffset;
        mesh->name = ++names;
        mesh->rest = rest;
        mesh->fresh = true;
        mesh->bones = count;
        mesh->bodies = bodies;
        mesh->changes.assign(changes, changes + changed);
        ranged(rest, mesh->changes);
        mesh->boneOffset = (2*rest->count*rowBytes + 255) / 256 * 256;
        const NSUInteger bytes = count*boneBytes + bodies*sizeof(uint32_t);
        mesh->toneOffset = mesh->boneOffset + (bytes + 255) / 256 * 256;
        mesh->memory = reserve(rest->join || changed ? mesh->toneOffset + rest->count*6*sizeof(float) : mesh->boneOffset + bytes);
        char *rows = static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset;
        std::memcpy(rows, bones, count*boneBytes);
        if (bodies) std::memcpy(rows + count*boneBytes, body, bodies*sizeof(uint32_t));
        Mesh *key = mesh.get();
        meshes.emplace(key, std::move(mesh));
        return key;
    }

    id<MTLComputePipelineState> kernel(NSString *name, Kind kind=anyTag) {
        return formed(kind, true, "Could not create compute pipeline", [&](int way, NSError **error = nullptr) {
            auto d = [MTLComputePipelineDescriptor new];
            Kept from = kept(name, kind, false, way, true);
            d.computeFunction = [from.library newFunctionWithName:name];
            id<MTLComputePipelineState> made = nil;
            id<MTLDevice> gpu = device;
            NSError *wrong = nil;
            if (keep(from, nil, d, &wrong)) made = asked(^id(NSError **e) {
                return [gpu newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nullptr error:e];
            }, &wrong);
            if (error) *error = wrong;
            return std::make_pair(made, from);
        });
    }

    bool late = false;

    // A refusal on any queue ends the wait on this one too.
    template<class Try> bool waitFor(Try attempt) {
        if (!attempt(DISPATCH_TIME_NOW)) return true;
        auto end = dispatch_time(DISPATCH_TIME_NOW, 600 * NSEC_PER_SEC);
        while (!refused && !late) {
            if (!attempt(dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC))) return true;
            late = dispatch_time(DISPATCH_TIME_NOW, 0) >= end;
        }
        return false;
    }

    void ready() {
        if (refused) throw std::runtime_error("SubmissionsIgnored");
        if (late) throw std::runtime_error("The graphics chip did not answer for ten minutes");
    }

    // Hold spare slots until this command ends, or all of them before closing.
    bool drain(Command cmd = nil) {
        long held = 0;
        bool done = waitFor([&](dispatch_time_t until) {
            if (!cmd && dispatch_group_wait(starting, until)) return 1;
            while (held < inFlight && (!cmd || cmd.status < MTLCommandBufferStatusCompleted)) {
                if (dispatch_semaphore_wait(slots, until)) return 1;
                ++held;
            }
            return 0;
        });
        while (held--) dispatch_semaphore_signal(slots);
        return done;
    }

    bool completed(Command cmd) {
        if (cmd.status == MTLCommandBufferStatusCompleted && !refused) return true;
        drain(cmd);
        bool error = failed(cmd);                      // status may arrive before the callback
        ready();
        return !error;
    }

    // Return the slot if encoding throws before a commit.
    struct Slot {
        dispatch_semaphore_t gate;
        bool held = true;
        Slot(CoreRenderer &r) : gate(r.slots) {
            r.ready();
            held = r.waitFor([&](dispatch_time_t until) { return dispatch_semaphore_wait(gate, until); });
            if (!held || refused) {
                if (held) dispatch_semaphore_signal(gate);
                r.ready();
            }
        }
        ~Slot() { if (held) dispatch_semaphore_signal(gate); }
    };

    // Copies and smaller sizes of pictures. Later work on this queue waits for them by itself.
    using Filled = std::vector<std::pair<Buffer, Texture>>;
    void fill(Filled pictures) {                       // its own, for upload() may do this again later
        upload(^(id<MTLBlitCommandEncoder> e) {
            for (const auto &[from, t] : pictures) {
                [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:4*t.width sourceBytesPerImage:from.length sourceSize:MTLSizeMake(t.width,t.height,1)
                        toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
                if (t.mipmapLevelCount > 1) [e generateMipmapsForTexture:t];
            }
        });
    }
    void upload(void (^encode)(id<MTLBlitCommandEncoder>)) {
        Slot slot(*this);
        Command cmd = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cmd blitCommandEncoder];
        check(e, "Could not encode pictures");
        encode(e);
        [e endEncoding];
        sent.push_back({serial+1, cmd, encode});
        auto gate = slots;
        [cmd addCompletedHandler:^(Command result) {
            failed(result);
            dispatch_semaphore_signal(gate);
        }];
        [cmd commit];
        slot.held = false;
    }

    // Up to four pictures of 8-bit RGBA, with every smaller size of each made here.
    Paint *addPaint(const uint8_t *const *pixels, const unsigned *sizes, const float *numbers) {
        auto paint = std::make_unique<Paint>();
        PaintRecord record = {};
        std::memcpy(record.numbers, numbers, sizeof(record.numbers));
        paint->veil = int(numbers[11]);
        Filled filled;
        for (int k = 0; k < 4; ++k) {
            if (!pixels[k]) continue;
            const NSUInteger w = sizes[2*k], h = sizes[2*k+1];
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:k == 0 || k == 3 ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm
                                                                          width:w height:h mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead;
            Texture t = paint->pictures[k] = [device newTextureWithDescriptor:desc];
            check(t, "Not enough memory for the pictures of this model");
            Buffer from = [device newBufferWithBytes:pixels[k] length:4*w*h options:MTLResourceStorageModeShared];
            check(from, "Not enough memory for the pictures of this model");
            filled.emplace_back(from, t);
            record.pictures[k] = t.gpuResourceID;
        }
        fill(filled);
        paint->record = [device newBufferWithBytes:&record length:sizeof(record) options:MTLResourceStorageModeShared];
        check(paint->record, "Not enough memory for the pictures of this model");
        Paint *key = paint.get();
        paints.emplace(key, std::move(paint));
        return key;
    }

    // Pictures taken all round a figure, 8-bit RGBA with the distance to the outline in the last.
    Worn *addWorn(const uint8_t *const *pixels, const unsigned *sizes, int count, const float *from, const float *even, const int *rings) {
        if (count < 1 || count > wornMost) throw std::runtime_error("A figure can wear 1 to 44 pictures");
        auto worn = std::make_unique<Worn>();
        WornRecord record = {};
        std::memcpy(record.from, from, count*sizeof(record.from[0]));
        std::memcpy(record.even, even, (count+(rings[1] ? 3 : 0))*wornSteps*sizeof(record.even[0]));
        std::memcpy(record.rings, rings, sizeof(record.rings));
        worn->reach = 2.4f*1e-6f*std::max(1, rings[2]);
        worn->glows = rings[1];
        Filled filled;
        for (int k = 0; k < count; ++k) {
            const NSUInteger w = sizes[2*k], h = sizes[2*k+1];
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:w height:h mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead;
            Texture t = [device newTextureWithDescriptor:desc];
            Buffer bytes = [device newBufferWithBytes:pixels[k] length:4*w*h options:MTLResourceStorageModeShared];
            check(t && bytes ? t : nil, "Not enough memory for the pictures of this figure");
            filled.emplace_back(bytes, t);
            worn->pictures.push_back(t);
            record.pictures[k] = t.gpuResourceID;
        }
        fill(filled);
        worn->record = [device newBufferWithBytes:&record length:sizeof(record) options:MTLResourceStorageModeShared];
        check(worn->record, "Not enough memory for the pictures of this figure");
        Worn *key = worn.get();
        coats.emplace(key, std::move(worn));
        return key;
    }

    // `seen` is given for a mesh at rest. A pose of it brings only where head and trunk are.
    void wearMesh(Mesh *mesh, const Worn *worn, const void *seen, const float *turned, const int *kind) {
        const Mesh &rest = mesh->shared();
        if (seen) {
            mesh->worn = worn;
            const NSUInteger bytes = mesh->count*kind[2]*10;
            mesh->spots = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(mesh->spots, "Not enough memory for what this figure wears");
            copy(static_cast<char *>(mesh->spots.contents), seen, bytes);
            for (NSUInteger at = 8; at < bytes && !mesh->sheer; at += 10*kind[2]) mesh->sheer = static_cast<const int8_t *>(seen)[at] > 0; // thin cloth that shows what is under it
        }
        if (!rest.worn) throw std::runtime_error("This mesh wears no pictures");
        const bool bends = mesh->rest && rest.bind;
        Wear wear = {rest.worn->record.gpuAddress, rest.spots.gpuAddress, bends ? rest.bind.gpuAddress : 0,
                     bends ? mesh->memory.data.gpuAddress + mesh->boneOffset : 0,
                     bends && (rest.join || !mesh->changes.empty()) ? mesh->memory.data.gpuAddress + mesh->toneOffset : 0, uint32_t(kind[4]), rest.sheer, {}, {}};
        std::memcpy(wear.middle, turned, sizeof(wear.middle));
        std::memcpy(wear.kind, kind, sizeof(wear.kind));
        mesh->stands = kind[4];
        mesh->wear = [device newBufferWithBytes:&wear length:sizeof(wear) options:MTLResourceStorageModeShared];
        check(mesh->wear, "Not enough memory for what this figure wears");
    }

    // Bones and shapes of a model from a file.
    void skinMesh(Mesh *rest, const uint16_t *skin, unsigned ways, const void *looks, size_t rows) {
        if (skin) {
            const NSUInteger bytes = rest->count*2*ways*sizeof(uint16_t);
            rest->skin = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(rest->skin, "Geometry upload failed");
            copy(static_cast<char *>(rest->skin.contents), skin, bytes);
        }
        rest->ways = ways;
        if (rows) {
            rest->looks = [device newBufferWithBytes:looks length:rows*28 options:MTLResourceStorageModeShared];
            check(rest->looks, "Geometry upload failed");
        }
        if (!skinned) skinned = kernel(@"coreSkin"), shaped = kernel(@"coreShape");
    }

    Mesh *moveMesh(Mesh *rest, const float *bones, NSUInteger count, const Mesh::Change *changes, size_t changed, bool hair = false, const float *ground = nullptr, NSUInteger wide = 0) {
        if (hair && rest->detail != 6) throw std::runtime_error("A strand needs its surface");
        if (hair && !combed) combed = kernel(@"coreHair");
        if (!hair && !rest->skin && !rest->looks) throw std::runtime_error("This mesh has no bones");
        auto mesh = std::make_unique<Mesh>();
        mesh->count = rest->count;
        mesh->detail = rest->detail;
        mesh->corners = rest->corners;
        mesh->cornerOffset = rest->cornerOffset;
        mesh->name = ++names;
        mesh->rest = rest;
        mesh->fresh = true;
        mesh->bones = count;
        if (changed) mesh->changes.assign(changes, changes + changed);
        ranged(rest, mesh->changes);
        mesh->boneOffset = (2*rest->count*rowBytes + 255) / 256 * 256;
        mesh->hair = hair;
        const NSUInteger bytes = hair ? 24*sizeof(float) : count*48;
        mesh->ground = wide > 0;
        mesh->memory = reserve(mesh->boneOffset + std::max<NSUInteger>(bytes, 16) + wide*sizeof(float));
        if (wide) std::memcpy(static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset + bytes, ground, wide*sizeof(float));
        if (bytes) std::memcpy(static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset, bones, bytes);
        Mesh *key = mesh.get();
        meshes.emplace(key, std::move(mesh));
        return key;
    }

    // First the shapes on a copy, then the bones over that or straight from rest.
    void moveMeshes(Command cmd) {
        std::vector<Mesh *> todo;
        for (Mesh *m : live) if (m->fresh && !m->rest->bind) todo.push_back(m);
        if (todo.empty()) return;
        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
        check(b, "Could not encode shapes");
        for (Mesh *m : todo)
            if (!m->hair && (!m->changes.empty() || !m->rest->skin))
                [b copyFromBuffer:m->rest->memory.data sourceOffset:0 toBuffer:m->memory.data destinationOffset:0 size:2*m->count*rowBytes];
        [b endEncoding];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        check(e, "Could not encode bones");
        for (Mesh *m : todo) {
            const NSUInteger block = m->count*rowBytes;
            for (const auto &c : m->changes) {
                if (!c.count) continue;
                [e setComputePipelineState:shaped];
                [e setBuffer:m->rest->looks offset:NSUInteger(c.first)*28 atIndex:0];
                [e setBytes:&c.amount length:sizeof(float) atIndex:1];
                [e setBuffer:m->memory.data offset:0 atIndex:2];
                [e setBuffer:m->memory.data offset:block atIndex:3];
                [e dispatchThreads:MTLSizeMake(c.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(shaped.maxTotalThreadsPerThreadgroup, 1, 1)];
            }
            if (m->hair || m->rest->skin) {
                Buffer from = m->changes.empty() ? m->rest->memory.data : m->memory.data;
                auto pipeline = m->hair ? combed : skinned;
                [e setComputePipelineState:pipeline];
                [e setBuffer:from offset:0 atIndex:0];
                [e setBuffer:from offset:block atIndex:1];
                if (m->hair) [e setBuffer:from offset:2*block atIndex:2];
                else [e setBuffer:m->rest->skin offset:0 atIndex:2];
                [e setBuffer:m->memory.data offset:m->boneOffset atIndex:3];
                [e setBuffer:m->memory.data offset:0 atIndex:4];
                [e setBuffer:m->memory.data offset:block atIndex:5];
                if (!m->hair) [e setBytes:&m->rest->ways length:sizeof(unsigned) atIndex:6];
                else {
                    [e setBuffer:m->memory.data offset:m->boneOffset + (m->ground ? 24*sizeof(float) : 0) atIndex:6];
                    [e setBytes:&m->ground length:sizeof(bool) atIndex:7];
                }
                [e dispatchThreads:MTLSizeMake(m->count, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup, 1, 1)];
            }
            m->fresh = false;
        }
        [e endEncoding];
    }

    void bendMeshes(Command cmd) {
        moveMeshes(cmd);
        if (std::none_of(live.begin(),live.end(),[](Mesh *m){ return m->fresh; })) return;
        if (std::any_of(live.begin(),live.end(),[](Mesh *m){ return m->fresh && !m->changes.empty(); })) {
            id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
            check(b, "Could not encode shapes");
            for (Mesh *m : live) if (m->fresh && !m->changes.empty()) {
                [b copyFromBuffer:m->rest->memory.data sourceOffset:0 toBuffer:m->memory.data destinationOffset:0 size:2*m->count*rowBytes];
                [b fillBuffer:m->memory.data range:NSMakeRange(m->toneOffset, m->count*6*sizeof(float)) value:0];
            }
            [b endEncoding];
        }
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        check(e, "Could not encode bones");
        auto run = [&](id<MTLComputePipelineState> with, NSUInteger count) {
            [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(with.maxTotalThreadsPerThreadgroup, 1, 1)];
        };
        for (Mesh *m : live) {
            if (!m->fresh) continue;
            const NSUInteger block = m->count*rowBytes;
            const bool surface = m->rest->facing != nil;
            const bool acts = !m->changes.empty();
            for (const auto &c : m->changes) {
                if (!c.count) continue;
                [e setComputePipelineState:acted];
                [e setBuffer:m->rest->looks offset:NSUInteger(c.first)*28 atIndex:0];
                [e setBytes:&c.amount length:sizeof(float) atIndex:1];
                [e setBuffer:m->memory.data offset:0 atIndex:2];
                [e setBuffer:m->memory.data offset:m->toneOffset atIndex:3];
                run(acted, c.count);
            }
            Buffer from = acts ? m->memory.data : m->rest->memory.data;
            [e setComputePipelineState:bend];
            [e setBuffer:from offset:0 atIndex:0];
            [e setBuffer:from offset:block atIndex:1];
            [e setBuffer:m->rest->bind offset:0 atIndex:2];
            [e setBuffer:m->memory.data offset:m->boneOffset atIndex:3];
            [e setBuffer:m->memory.data offset:0 atIndex:4];
            [e setBuffer:m->memory.data offset:block atIndex:5];
            [e setBytes:&surface length:sizeof(surface) atIndex:7];
            const bool joins = m->rest->join != nil;
            Buffer join = joins ? m->rest->join : m->rest->bind;
            [e setBuffer:join offset:0 atIndex:8];
            [e setBuffer:join offset:joins ? joinBytes : 0 atIndex:9];
            [e setBuffer:join offset:m->rest->tagOffset atIndex:10];
            const uint32_t does[] = {joins, acts};
            [e setBytes:does length:sizeof(does) atIndex:11];
            [e setBuffer:m->memory.data offset:joins || acts ? m->toneOffset : 0 atIndex:12];
            const uint32_t bones[] = {uint32_t(m->bones), uint32_t(m->bodies)};
            [e setBytes:bones length:sizeof(bones) atIndex:13];
            run(bend, m->count);
            if (surface) {
                [e setComputePipelineState:facing];
                [e setBuffer:m->rest->bind offset:0 atIndex:0];
                [e setBuffer:m->memory.data offset:m->boneOffset atIndex:1];
                [e setBuffer:m->rest->memory.data offset:0 atIndex:2];
                [e setBuffer:m->memory.data offset:0 atIndex:3];
                [e setBuffer:m->memory.data offset:block atIndex:4];
                [e setBuffer:m->rest->facing offset:0 atIndex:5];
                [e setBuffer:m->rest->memory.data offset:m->rest->cornerOffset atIndex:6];
                run(facing, m->count);
            }
            m->fresh = false;
        }
        [e endEncoding];
    }

    void dropMesh(Mesh *key) {
        auto it = meshes.find(key);
        if (it == meshes.end()) return;
        recycle(it->second->memory);
        meshes.erase(it);
    }

    enum Flags : uint8_t { Casts = 1, Untraced = 2, Unseen = 4, Shines = 8, Metal = 16, Polished = 32 };

    // As many shadow maps of the sun as the scene has asked for so far.
    void sunMaps(NSUInteger levels) {
        for (Texture __strong *map : {&shadow, &slopes}) {
            auto layers = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:map == &shadow ? depthFormat : slopeFormat
                                                                             width:sunSize height:sunSize mipmapped:NO];
            layers.textureType = MTLTextureType2DArray;
            layers.arrayLength = levels;
            layers.storageMode = MTLStorageModePrivate;
            layers.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            *map = [device newTextureWithDescriptor:layers];
            check(*map, "Metal texture allocation failed. Reduce the shadow size.");
        }
    }

    void room(NSUInteger bytes) {
        if (!scratch || scratch.length < bytes)
            scratch = [device newBufferWithLength:MAX(bytes, 256ul) options:MTLResourceStorageModePrivate];
        check(scratch, "Cannot allocate ray tracing scratch memory");
    }

    // One tree for every mesh, built the first time rays can meet it. Builds in one encoder may run side by
    // side, so each has scratch memory of its own. The next encoder waits and takes the same memory again.
    void growTrees(Command cmd, const std::vector<Mesh *> &fresh) {
        constexpr NSUInteger most = 128ul << 20;
        for (size_t start = 0; start < fresh.size();) {
            NSMutableArray *shapes = [NSMutableArray array];
            std::vector<NSUInteger> from;
            NSUInteger all = 0;
            size_t end = start;
            for (; end < fresh.size(); ++end) {
                Mesh &mesh = *fresh[end];
                auto shape = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                shape.vertexBuffer = mesh.memory.data;
                shape.vertexStride = rowBytes;
                shape.triangleCount = (mesh.corners ?: mesh.count) / 3;
                if (mesh.corners) {
                    shape.indexBuffer = mesh.shared().memory.data;
                    shape.indexBufferOffset = mesh.cornerOffset;
                    shape.indexType = MTLIndexTypeUInt32;
                }
                shape.opaque = YES;
                auto desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                desc.geometryDescriptors = @[shape];
                if (daylight && mesh.rest) desc.usage = MTLAccelerationStructureUsageRefit;
                const auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
                const NSUInteger bytes = std::max(sizes.buildScratchBufferSize,sizes.refitScratchBufferSize);
                if (end > start && all + bytes > most) break;
                mesh.tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                check(mesh.tree, "Cannot allocate ray tracing structure");
                [shapes addObject:desc];
                from.push_back(all);
                all += (bytes + 255) / 256 * 256;
            }
            room(all);
            auto e = [cmd accelerationStructureCommandEncoder];
            check(e, "Cannot start ray tracing structure build");
            for (size_t k = start; k < end; ++k) {
                auto m = fresh[k], rest = daylight ? m->rest : nullptr;
                if (rest && rest->partition) [e refitAccelerationStructure:rest->partition descriptor:shapes[k-start] destination:m->tree scratchBuffer:scratch scratchBufferOffset:from[k-start]];
                else [e buildAccelerationStructure:m->tree descriptor:shapes[k-start] scratchBuffer:scratch scratchBufferOffset:from[k-start]];
            }
            [e endEncoding];
            start = end;
        }
        if (daylight) for (auto m : fresh) if (m->rest && !m->rest->partition) m->rest->partition = m->tree;
    }

    // The raster pass mixes world points. For a rigid mesh that is a mix of matrices.
    // Otherwise coreStride has already put each vertex in world space.
    float placement(NSUInteger i, int row, int column) const {
        const Object &o = pose[i];
        int k = 4*row+column;
        if (!(flags & Paths)) return o.place[k];
        if (stridesHere(i)) return float(row == column);
        if (!o.later) return o.place[k];
        const Object &end = pose[cast.size()+i];
        return o.place[k] + o.moment*(end.place[k]-o.place[k]);
    }

    // Every object as one entry that points to the tree of its mesh.
    template <class Absent> void listWorld(Command cmd, Mesh *const *order, NSUInteger count, const Absent &absent, bool refit) {
        auto previous = trees;
        trees = [NSMutableArray array];
        auto source = world.tree;
        recycle(world);
        world = reserve(count * sizeof(MTLAccelerationStructureInstanceDescriptor), true);
        auto entries = static_cast<MTLAccelerationStructureInstanceDescriptor *>(world.data.contents);
        std::unordered_map<Mesh *, uint32_t> known;
        std::vector<Mesh *> met, fresh;
        for (NSUInteger i = 0; i < count; ++i) {
            auto &e = entries[i];
            e = {};
            e.options = MTLAccelerationStructureInstanceOptionOpaque;
            // It keeps its place in the order, shrunk to a point. At its size it would stand there as a copy of the first
            // mesh of all, often the ground, and every ray would look into each of them.
            if (absent(i)) continue;
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 4; ++column)
                    e.transformationMatrix.columns[column].elements[row] = placement(i,row,column);
            e.mask = 0xFF;
            Mesh *mesh = order[i];
            if (daylight && pose[i].finish[2]==-22.f) mesh = mesh->prefix(pose[i].data[3]);
            const auto [at, added] = known.try_emplace(mesh, uint32_t(met.size()));
            e.accelerationStructureIndex = at->second;
            if (!added) continue;
            met.push_back(mesh);
            if (!mesh->tree) fresh.push_back(mesh);
        }
        growTrees(cmd, fresh);
        for (Mesh *mesh : met) [trees addObject:mesh->tree];
        auto desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        desc.usage = MTLAccelerationStructureUsageRefit;
        desc.instancedAccelerationStructures = trees;
        desc.instanceCount = count;
        desc.instanceDescriptorBuffer = world.data;
        const auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
        if (!world.tree || world.tree.size < sizes.accelerationStructureSize)
            world.tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        check(world.tree, "Cannot allocate ray tracing structure");
        // Only placement changed. Keep the partition and move its bounds.
        refit = refit && [previous isEqualToArray:trees];
        room(refit ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize);
        auto e = [cmd accelerationStructureCommandEncoder];
        check(e, "Cannot start ray tracing structure build");
        if (refit) [e refitAccelerationStructure:source descriptor:desc destination:world.tree scratchBuffer:scratch scratchBufferOffset:0];
        else [e buildAccelerationStructure:world.tree descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [e endEncoding];
    }

    // Every object in one tree. The build places each mesh itself.
    template <class Absent> void joinWorld(Command cmd, Mesh *const *order, NSUInteger count, const Absent &absent) {
        auto list = [NSMutableArray arrayWithCapacity:count];
        world = reserve(count * sizeof(MTLPackedFloat4x3), true);
        auto matrix = static_cast<MTLPackedFloat4x3 *>(world.data.contents);
        for (NSUInteger i = 0; i < count; ++i) {
            const Mesh &mesh = *order[i];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 4; ++column)
                    matrix[i].columns[column].elements[row] = placement(i,row,column);
            auto shape = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            shape.vertexBuffer = mesh.memory.data;
            shape.vertexStride = rowBytes;
            shape.triangleCount = (mesh.corners ?: mesh.count) / 3;
            if (mesh.corners) {
                shape.indexBuffer = mesh.shared().memory.data;
                shape.indexBufferOffset = mesh.cornerOffset;
                shape.indexType = MTLIndexTypeUInt32;
            }
            shape.transformationMatrixBuffer = world.data;
            shape.transformationMatrixBufferOffset = i * sizeof(MTLPackedFloat4x3);
            shape.opaque = YES;
            if (absent(i)) {
                // Keep its place in the order, with one triangle shrunk to a point.
                shape.triangleCount = 1;
                for (auto &column : matrix[i].columns) column = MTLPackedFloat3Make(0, 0, 0);
            }
            [list addObject:shape];
        }
        auto desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = list;
        if (daylight) desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
        auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
        if (!world.tree || world.tree.size < sizes.accelerationStructureSize)
            world.tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        check(world.tree, "Cannot allocate ray tracing structure");
        room(sizes.buildScratchBufferSize);
        auto e = [cmd accelerationStructureCommandEncoder];
        check(e, "Cannot start ray tracing structure build");
        [e buildAccelerationStructure:world.tree descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [e endEncoding];
    }

    // A rigid transform alone cannot follow a step, the wind or a changing mesh.
    bool stridesHere(NSUInteger i) const {
        const Object &o = pose[i];
        return walks(o) || sways(o) || (o.later && o.points!=pose[i+cast.size()].points);
    }

    template <class Absent> void stride(Command cmd, std::vector<Mesh *> &order, const Absent &absent) {
        for (auto &one : strides) recycle(one->memory);
        strides.clear();
        id<MTLComputeCommandEncoder> e = nil;
        for (NSUInteger i = 0; i < order.size(); ++i) {
            if (absent(i) || !stridesHere(i)) continue;
            Mesh *all = order[i];
            auto one = std::make_unique<Mesh>();
            NSUInteger points = all->count;
            if (walks(pose[i]) && all->corners) {
                const auto index = reinterpret_cast<const uint32_t *>(static_cast<const char *>(all->shared().memory.data.contents) + all->cornerOffset);
                points = *std::max_element(index, index + all->corners) + 1;
            }
            one->memory = reserve(points*rowBytes);
            one->memory.lastUse = serial;
            one->rest = all->rest ?: all;
            one->count = points;
            one->corners = all->corners;
            one->cornerOffset = all->cornerOffset;
            one->name = ++names;
            if (!e) {
                if (!strider) strider = kernel(@"coreStride");
                e = [cmd computeCommandEncoder];
                check(e, "Could not encode steps");
                [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead];
                [e setComputePipelineState:strider];
            }
            [e setBuffer:objects.data offset:0 atIndex:0];
            const unsigned index = i;
            [e setBytes:&index length:sizeof(index) atIndex:1];
            [e setBuffer:one->memory.data offset:0 atIndex:2];
            [e dispatchThreads:MTLSizeMake(points, 1, 1) threadsPerThreadgroup:MTLSizeMake(strider.maxTotalThreadsPerThreadgroup, 1, 1)];
            order[i] = one.get();
            strides.push_back(std::move(one));
        }
        [e endEncoding];
    }

    // What rays can meet. It stands until some of that has moved.
    // `shades` leaves out what throws no shadow, for when nothing but shadows is asked of it.
    void buildWorld(Command cmd, Mesh *const *order, const uint8_t *casts, NSUInteger count, bool shades) {
        const auto absent = [&](NSUInteger i) { return casts[i] & Untraced || (shades && !(casts[i] & Casts)); };
        std::vector<float> now;
        now.reserve(count * (daylight ? 18 : 14));
        for (NSUInteger i = 0; i < count; ++i) {
            if (absent(i)) continue;
            float key[2]; const uint32_t name[2] = {uint32_t(order[i]->name), uint32_t(i)};
            std::memcpy(key, name, sizeof(key));
            now.insert(now.end(), key, key + 2);
            now.insert(now.end(), pose[i].place, pose[i].place + 12);
            if (daylight || (flags & Paths && walks(pose[i]))) now.insert(now.end(),pose[i].albedo,pose[i].albedo+4);
            if (flags & Paths && sways(pose[i])) {
                now.push_back(pose[i].breeze);
                now.insert(now.end(),pose[i].data,pose[i].data+3);
            }
            // A prefix tree can stay while a different slice of leaves catches the light.
            if (daylight && pose[i].finish[2]==-22.f) {
                now.push_back(pose[i].finish[1]);
                now.push_back(pose[i].data[3]);
            }
        }
        // An interpolated tree must never be reused as the opening pose after a cut.
        const bool moving = flags & Paths && pose.size()>count;
        const bool same = !moving && world.tree && worldCount == count && now.size() == traced.size() &&
                          !std::memcmp(now.data(), traced.data(), now.size()*sizeof(float));
        if (same) return;
        [cmd encodeWaitForEvent:ended value:lastEnded];
        const bool refit = copies && world.tree && layout && worldCount==count && now.size()==traced.size();
        if (moving) now.clear();
        traced = std::move(now);
        worldCount = count;
        // Rays cross one tree in world space faster than they enter every object they pass. But it builds each
        // copy of a mesh again. Limit that extra geometry by the device budget as well as picture size.
        size_t again = 0, repeats = 0;
        std::unordered_set<const Mesh *> met;
        for (NSUInteger i = 0; i < count; ++i)
            if (!absent(i) && !met.insert(order[i]).second) {
                ++repeats;
                again += (order[i]->corners ?: order[i]->count) / 3;
            }
        copies = flags & Paths ? repeats && again > std::min<NSUInteger>(width*height,device.recommendedMaxWorkingSetSize/1024) : !(flags & Trace) && (daylight || repeats >= 128 || again > (metal || coated ? 4 : 1) * width * height);
        for (const auto &one : meshes)                 // only what rays can meet now keeps a tree
            if (!copies || !met.count(one.first)) one.second->tree = nil;
        std::vector<Mesh *> stand(order, order+count);
        if (flags & Paths) stride(cmd, stand, absent);
        if (copies) listWorld(cmd, stand.data(), count, absent, refit);
        else { trees = nil; recycle(world); joinWorld(cmd, stand.data(), count, absent); }
        ++builds;
    }

    // List what glows in the first records of a pose, each with its share of the light, so a
    // shader can draw one of them. Pictures and smoke bring light of another kind.
    static NSUInteger seek(std::vector<Object> &next, Mesh *const *order, const uint8_t *casts, NSUInteger count, bool pictures) {
        std::vector<std::pair<uint32_t, double>> found;
        double all = 0;
        for (NSUInteger i = 0; i < count; ++i) {
            const Object &o = next[i];
            const float *p = o.place;
            const float emission = pictures ? o.emission : o.turn[7];
            if (pictures && o.finish[3]<0) continue;    // drawn bulb, already in the lamp tree
            if (pictures && emission>0) next[i].finish[3] = 0;
            if (!(emission > 0) || casts[i] & Untraced || o.smoke() || (o.paint && !pictures)) continue;
            const double size = std::cbrt(std::abs(p[0]*(p[5]*p[10]-p[6]*p[9]) - p[1]*(p[4]*p[10]-p[6]*p[8]) + p[2]*(p[4]*p[9]-p[5]*p[8])));
            const double gives = emission*(.3*o.albedo[0]+.5*o.albedo[1]+.2*o.albedo[2])*order[i]->surface()*size*size;
            if (gives > 0) found.push_back({uint32_t(i), gives}), all += gives;
        }
        double sum = 0;
        for (size_t k = 0; k < found.size(); ++k) {
            const auto [i, gives] = found[k];
            next[k].glows = i;
            const float before = float(sum/all);
            next[k].upto = k + 1 == found.size() ? 1.f : float((sum += gives)/all);
            next[i].finish[3] = (next[k].upto - before)*3/(order[i]->corners ?: order[i]->count);
        }
        return found.size();
    }

    // Keep both endpoints alive. Each subframe gets its own record while the previous one is in flight.
    void expose(float moment, float time, Mesh *const *order, const uint8_t *casts, NSUInteger count) {
        recycle(objects);
        objects = reserve(pose.size()*sizeof(Object));
        for (NSUInteger i=0;i<count;++i) {
            auto &o = pose[i];
            if (sways(o)) o.breeze = time;
            if (!o.later) continue;
            o.later = objects.data.gpuAddress + (count+i)*sizeof(Object);
            o.moment = moment;
            o.emission = o.turn[7]+moment*(pose[count+i].turn[7]-o.turn[7]);
        }
        glowing = seek(pose,order,casts,count,true);
        std::memcpy(objects.data.contents,pose.data(),pose.size()*sizeof(Object));
    }

    // Returns false when this pose is already on the GPU. No records means the
    // caller knows that it is. A second set of records and meshes describes the
    // same objects as the shutter closes.
    bool place(const float *records, Mesh *const *order, const uint8_t *casts, const uint32_t *names, NSUInteger count, bool known,
               const float *closing, Mesh *const *closingOrder, float moment, float time) {
        if (!records && count) {
            if (!known || cast.size() != count) throw std::runtime_error("This pose is no longer on the GPU");
            if (flags & Paths && (pose.size()>count || (plants && std::any_of(pose.begin(),pose.end(),[&](const Object &o) {
                return sways(o) && o.breeze!=time;
            })))) {
                expose(moment,time,order,casts,count);
                return true;
            }
            return false;
        }
        layout = known && cast.size()==count;
        if (flags & Paths && closing && count && !std::memcmp(records,closing,count*recordFloats*sizeof(float)) &&
            std::equal(order,order+count,closingOrder)) closing = nullptr;
        const NSUInteger total = closing ? 2*count : count;
        std::vector<Object> next(total);
        std::vector<uint64_t> members(count);
        // Each range owns its pose records. Combine the flags and report errors on the calling thread.
        std::atomic<bool> changed{false}, invalid{false};
        spread(total, 1024, [&](size_t, size_t a, size_t b) {
            bool same = layout;
            for (NSUInteger i = a; i < b; ++i) {
                const bool end = i >= count;
                auto &o = next[i];
                std::memcpy(&o, end ? closing + recordFloats*(i-count) : records + recordFloats*i, recordFloats*sizeof(float));
                const Mesh &m = end ? *closingOrder[i-count] : *order[i];
                if (end && (m.count != order[i-count]->count || m.detail != order[i-count]->detail)) {
                    invalid.store(true, std::memory_order_relaxed);
                    return;
                }
                if (!end) {
                    members[i] = 64*m.name + casts[i];
                    same = same && (cast[i]==members[i] || (m.rest && pose[i].corners && pose[i].corners==m.shared().memory.data.gpuAddress+m.cornerOffset && casts[i]==(cast[i]&63)));
                }
                const uint64_t base = m.memory.data.gpuAddress, block = m.count*rowBytes;
                o.points = base;
                o.normals = base + block;
                const uint64_t shared = m.shared().memory.data.gpuAddress;
                o.surface = m.detail >= 6 ? shared + 2*block : 0;
                o.palette = o.finish[2] == 32.f && o.surface ? curves.gpuResourceID : MTLResourceID{};
                o.corners = m.corners ? shared + m.cornerOffset : 0;
                o.later = 0;
                // A stone figure uses its points at rest, even when the living one carries iris indices.
                o.wrapped = m.detail == 1 ? UINT32_MAX : m.detail == 9 && o.finish[2] < 32.f ? uint32_t(m.count) : 0;
                o.wrap = m.detail == 1 || m.detail == 3 ? shared + 2*block : o.wrapped ? shared + 4*block : o.surface ? shared : 0;
                if (m.hair) o.wrapped = 1; // combed ribbons, with their original points at wrap
                o.paint = m.shared().paint ? m.shared().paint->record.gpuAddress : 0;
                o.wear = m.wear ? m.wear.gpuAddress : 0;
                o.marks = m.marks ? m.marks.gpuAddress : 0;
                o.glows = 0; o.upto = 0;
                o.name = names[i % count];
                if (flags & Paths) {
                    if (sways(o)) o.breeze = time;
                    o.emission = o.turn[7];
                    o.triangles = (m.corners ?: m.count)/3;
                }
                if (flags & Paths && walks(o) && casts[i % count] & Casts) o.albedo[3] = 0;      // rays know every step here
            }
            if (!same) changed.store(true, std::memory_order_relaxed);
        });
        if (invalid) throw std::runtime_error("A mesh changed its layout during the exposure");
        layout = layout && !changed;
        const NSUInteger sought = (flags & (Bounce | Paths)) && !(flags & Paths && closing) ? seek(next, order, casts, count, flags & Paths) : 0;
        if (!closing && known && members == cast && pose.size() == count &&
            (!count || !std::memcmp(next.data(), pose.data(), count*sizeof(Object)))) return false;
        pose = std::move(next);
        glowing = sought;
        cast = std::move(members);
        drawn.clear(); casting.clear(); passing.clear(); vertexMemory.clear(); paintMemory.clear(); live.clear();
        if (!count) return true;
        if (flags & Paths && closing) {
            for (NSUInteger i=0;i<count;++i)
                pose[i].later = closingOrder[i]!=order[i] || std::memcmp(&pose[i],&pose[count+i],recordFloats*sizeof(float));
            expose(moment,time,order,casts,count);
        } else {
            recycle(objects);
            objects = reserve(total*sizeof(Object));
            auto *destination = static_cast<Object *>(objects.data.contents);
            const uint64_t address = objects.data.gpuAddress;
            spread(total, 2048, [&](size_t, size_t a, size_t b) {
                if (closing) for (size_t i = a; i < b && i < count; ++i)
                    if (closingOrder[i] != order[i] || std::memcmp(&pose[i], &pose[count + i], recordFloats*sizeof(float)))
                        pose[i].later = address + (count + i)*sizeof(Object);
                std::memcpy(destination + a, pose.data() + a, (b - a)*sizeof(Object));
            });
        }
        // Keep the draw order. It settles ties between coplanar surfaces.
        auto extend = [&](std::vector<Run> &runs, NSUInteger i, int kind) {
            if (!runs.empty() && runs.back().first + runs.back().count == i && order[i-1] == order[i]
                && runs.back().kind == kind)
                ++runs.back().count;
            else
                runs.push_back({i, 1, order[i], kind});
        };
        wornRays = 0;
        pictures = false;
        for (NSUInteger i = 0; i < count && !pictures; ++i) pictures = order[i]->shared().paint;
        for (NSUInteger i = 0; i < count; ++i) {
            const Paint *paint = order[i]->shared().paint;
            const bool sheer = order[i]->wear && order[i]->shared().sheer;
            if (order[i]->wear && !(casts[i] & Untraced)) wornRays |= (sheer ? cloth : 0) | (order[i]->stands ? portraits : 0);
            const bool shines = casts[i] & Shines;
            // Traffic without daylight lays additive headlight pools on the road.
            const bool seen = !(casts[i] & Unseen) && !(flags & Paths && shines && pose[i].finish[2]==-20.f);
            if (seen) extend(drawn, i, special(pose[i], paint, order[i]->wear ? order[i]->shared().worn : nullptr, order[i]->stands) + (shines ? shining : 0));
            if (seen && !shines && (glass || (daylight && pose[i].smoke())) && casts[i] & Untraced) extend(passing, i, drawn.back().kind & ~smoky);
            const bool clear = glass && !(casts[i] & Untraced) && clears(pose[i].albedo[3]); // rays find its shadow, and what colour it is
            if (casts[i] & Casts && !clear) extend(casting, i, pose[i].finish[2] == -22.f ? anyTag | growth : paint && paint->veil ? anyTag | painted | veil : sheer ? anyTag | dressed : anyTag);
        }
        bool palette = false;
        for (NSUInteger i = 0; i < total; ++i) {
            if (!palette && pose[i].finish[2] == 32.f && curves) { paintMemory.push_back(curves); palette = true; }
            for (Mesh *m = i < count ? order[i] : closingOrder[i-count]; m; m = m->rest) {
                if (m->seen == serial) continue;
                m->seen = serial;
                live.push_back(m);
                vertexMemory.push_back(m->memory.data);
                if (m->wear) vertexMemory.push_back(m->wear), paintMemory.push_back(m->wear);
                if (m->marks) paintMemory.push_back(m->marks);
                if (m->worn) {
                    paintMemory.push_back(m->spots); paintMemory.push_back(m->memory.data);
                    if (m->bind) vertexMemory.push_back(m->bind);
                    paintMemory.push_back(m->worn->record);
                    for (Texture t : m->worn->pictures) paintMemory.push_back(t);
                }
                if (!m->paint) continue;
                paintMemory.push_back(m->paint->record);
                for (Texture t : m->paint->pictures) if (t) paintMemory.push_back(t);
            }
        }
        return true;
    }

    void drawRuns(Encoder e, const std::vector<Run> &runs, MTLRenderStages stages,
                  const std::unordered_map<Kind, Pipeline> *byKind = nullptr, int add = 0,
                  const uint8_t *within = nullptr, uint8_t bit = 0,
                  Pipeline behind = nil) {
        [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead stages:stages];
        if (!paintMemory.empty()) {
            [e useResources:paintMemory.data() count:paintMemory.size() usage:MTLResourceUsageRead
                     stages:MTLRenderStageVertex | MTLRenderStageFragment];
            [e setFragmentBuffer:objects.data offset:0 atIndex:4];
        }
        [e setVertexBuffer:objects.data offset:0 atIndex:0];
        Pipeline current = nil;
        const auto send = [&](const Run &run, Pipeline with) {
            const Mesh &m = *run.mesh;
            if (with && with != current) [e setRenderPipelineState:current = with];
            const Object &o = pose[run.first];
            // Plants share a mesh from the trunk out. Draw neighbours with the same number of leaves together.
            if (m.corners && o.finish[2] == -22.f) {
                for (NSUInteger i = run.first, end = i+run.count; i < end;) {
                    NSUInteger last = i+1;
                    const NSUInteger stop = std::min(m.corners, 3*NSUInteger(pose[i].data[3]));
                    const NSUInteger skip = std::min(stop, 3*NSUInteger(pose[i].finish[1]));
                    while (last < end && pose[last].data[3] == pose[i].data[3] && pose[last].finish[1] == pose[i].finish[1]) ++last;
                    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:stop-skip
                        indexType:MTLIndexTypeUInt32 indexBuffer:m.memory.data indexBufferOffset:m.cornerOffset+skip*sizeof(uint32_t)
                        instanceCount:last-i baseVertex:0 baseInstance:i];
                    i = last;
                }
                return;
            }
            if (m.corners)
                [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m.corners indexType:MTLIndexTypeUInt32
                    indexBuffer:m.shared().memory.data indexBufferOffset:m.cornerOffset
                    instanceCount:run.count baseVertex:0 baseInstance:run.first];
            else
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:m.count
                    instanceCount:run.count baseInstance:run.first];
        };
        // A town or a person is so many small triangles, and hair so many layers, that the
        // GPU runs out of room to sort them and lights what nobody sees. So their
        // depth goes first, and only what matches it is lit.
        bool laid = false;
        if (byKind == &surfaces[(add & porous) != 0])
            for (const auto &run : runs)
                if (depthFirst(run.kind)) send(run, hidden[(add & porous) != 0].at(depthKind(run, add))), laid = true;
        // Light comes last, once everything that can stand in its way has.
        bool light = false;
        for (int late = 0; late < 2; ++late) {
        if (late && behind) backdrop(e, behind), current = behind;
        for (const auto &run : runs) {
            if (!!(run.kind & (shining | smoky)) != late) continue;
            if (late && !light) [e setDepthStencilState:depthRead[bool(added & solar)]], light = true;
            Pipeline with = byKind ? byKind->at(run.kind | adds(run.kind, add & porous) | add) : run.kind & growth ? branchCaster : run.kind & veil ? veilCaster : run.kind & dressed ? clothCaster : caster;
            if (laid && !late) {
                // Where several surfaces share a depth the first one is seen. It marks its place, and the others leave that
                // alone. What laid no depth looks for places it shares as well, and then goes before all that is farther.
                const bool known = depthFirst(run.kind);
                if (known || !veiled) [e setDepthStencilState:depthFound], send(run, with);
                if (known) continue;
                [e setDepthStencilState:depthOver[bool(added & solar)]];
            }
            if (!within) { send(run, with); continue; }
            // Leave out what this map of the sun cannot see.
            for (NSUInteger i = run.first, end = i + run.count; i < end; ++i) {
                if (!(within[i] & bit)) continue;
                NSUInteger last = i + 1;
                while (last < end && within[last] & bit) ++last;
                Run part = run;
                part.first = i; part.count = last - i;
                send(part, with);
                i = last;
            }
        }
        }
    }

    // The sky comes after all that is solid, which hides most of it.
    void backdrop(Encoder e, Pipeline with) {
        [e setRenderPipelineState:with];
        [e setDepthStencilState:depthMatch[bool(added & solar)]];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }

    // Nothing is shown yet in a view that begins.
    void untaken(MTLRenderPassDescriptor *pass) {
        const Texture z = pass.depthAttachment.texture;
        auto &one = taken[{z.width, z.height, z.sampleCount}];
        if (!one) one = texture(MTLPixelFormatStencil8, z.width, z.height, z.sampleCount, true);
        pass.stencilAttachment.texture = one;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
    }

    Encoder begin(Command cmd, Texture target, Texture z, Texture resolve, bool storeDepth, NSUInteger slice = 0) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto attachment = pass.colorAttachments[0];
        attachment.texture = target;
        attachment.slice = pass.depthAttachment.slice = slice;
        attachment.loadAction = storeDepth ? MTLLoadActionClear : MTLLoadActionDontCare;
        attachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
        attachment.storeAction = !resolve ? MTLStoreActionStore : flags & Linear ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
        if (resolve) attachment.resolveTexture = resolve;
        if ((flags & Bounce || (daylight && target != mirror)) && target != slopes) {
            auto gi = pass.colorAttachments[1];
            gi.texture = indirectMS ? indirectMS : indirect;
            gi.loadAction = MTLLoadActionClear;
            gi.clearColor = MTLClearColorMake(0, 0, 0, 0);
            gi.storeAction = indirectMS ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (indirectMS) gi.resolveTexture = indirect;
            // What bounces in a mirrored view is kept nowhere, but the code of a surface has to write it somewhere.
            if (target == mirror) gi.texture = mirrorBounce, gi.resolveTexture = nil, gi.storeAction = MTLStoreActionDontCare;
            else if (daylight) {
                auto surface = pass.colorAttachments[2];
                surface.texture = reflectance;
                surface.loadAction = gi.loadAction;
                surface.storeAction = MTLStoreActionStore;
                auto way = pass.colorAttachments[3];
                way.texture = travelMS ?: travel;
                way.loadAction = gi.loadAction;
                way.clearColor = gi.clearColor;            // no name: the sky
                if (travelMS) way.resolveTexture = travel;
                if (indirectMS) gi.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                way.storeAction = gi.storeAction;
            }
        }
        if (flags & Paths && target != slopes) for (int i = 0; i < 5; ++i) {
            auto fact = pass.colorAttachments[i+1];
            fact.texture = facts[i];
            fact.loadAction = MTLLoadActionClear;
            fact.clearColor = MTLClearColorMake(0, 0, 0, 0);
            fact.storeAction = MTLStoreActionStore;
        }
        pass.depthAttachment.texture = z;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = target != slopes && (added & solar) ? 0 : 1;
        pass.depthAttachment.storeAction = storeDepth ? MTLStoreActionStore : MTLStoreActionDontCare;
        if (target != slopes) untaken(pass);
        Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
        check(e, "Could not encode Core render pass");
        return e;
    }

    // Split the lights along their longest axis. Each fork gives the middle, half size
    // and total power of its two boxes, so a point can favour its nearest lights.
    struct Lamp { simd_float4 from, to, energy, aim; };
    static NSUInteger skyRows(const float *sky) { return 11+3*NSUInteger(sky[0])+2*NSUInteger(sky[1])+NSUInteger(sky[40]); }
    // What stands in the air and the way of the camera follow them. Neither changes the light that is remembered.
    static NSUInteger allRows(const float *sky) { return skyRows(sky)+NSUInteger(sky[-4])+NSUInteger(sky[42]); }
    Buffer lights;
    unsigned lampDraws = 0;
    void sources(const float *view, Mesh *const *order, NSUInteger count) {
        const float *sky = view+viewBytes/4;
        const size_t lamps = view[88];
        const size_t glows = view[90];
        std::vector<Lamp> bulbs(lamps+glows);
        if (lamps) std::memcpy(bulbs.data(),view+116,lamps*sizeof(Lamp));
        if (glows) std::memcpy(bulbs.data()+lamps,sky+4*allRows(sky),glows*sizeof(Lamp));
        if (flags & Paths && view[87]>0) {
            const simd_float3 p = {view[84],view[85],view[86]}, tint = {view[56],view[57],view[58]};
            bulbs.push_back({simd_make_float4(p,view[87]),simd_make_float4(p,0),simd_make_float4(tint*view[55],1),{0,0,-1,-1}});
        }
        for (NSUInteger i=0;i<count;++i) {
            auto &o = pose[i];
            if (flags & Paths) {
                // A negative triangle share names the lamp whose bulb this mesh shows.
                const float bulb = -o.finish[3];
                if (bulb>=1 && bulb<=lamps+glows) bulbs[size_t(bulb)-1].to.w = bulb;
                continue;
            }
            if (o.turn[7]<=0 || (cast[i]&Untraced) || o.smoke()) continue;
            const simd_float4 ink = {o.albedo[0],o.albedo[1],o.albedo[2],0};
            auto turned = [&](simd_float3 v) { simd_float3 q; for (int k=0;k<3;++k) q[k] = o.place[4*k]*v.x+o.place[4*k+1]*v.y+o.place[4*k+2]*v.z; return q; };
            for (const Glow &one : order[i]->glows()) {
                const simd_float3 centre = turned(one.middle)+simd_make_float3(o.place[3],o.place[7],o.place[11]);
                simd_float3 side[3];
                float span[3];
                int a = 0;
                for (int k=0;k<3;++k) { side[k] = turned(one.side[k]); span[k] = simd_length(side[k]); if (span[k]>span[a]) a = k; }
                const float area = .14f*(span[0]*span[1]+span[1]*span[2]+span[2]*span[0])*std::min(1.f,2*one.share);
                if (!(area>0)) continue;
                // What is far longer than it is wide shines along all of its length, anything else from its middle.
                const float wide = std::max(span[(a+1)%3],span[(a+2)%3]);
                const bool tube = span[a]>3*wide;
                const simd_float3 end = tube ? side[a]*(.5f*(1-wide/span[a])) : simd_float3{};
                bulbs.push_back({simd_make_float4(centre-end,tube ? std::min(std::sqrt(area),.65f*wide) : std::sqrt(area)),simd_make_float4(centre+end,float(i+1)),
                                 ink*(o.turn[7]*area),{0,0,0,-1}});
            }
        }
        std::vector<float> now(view+52,view+67);
        now.insert(now.end(),view+84,view+92);
        now.insert(now.end(),sky,sky+4*skyRows(sky));
        now.push_back(view[72]);
        if (view[72] || sky[2]) now.push_back(view[67]);
        const size_t at = now.size();
        now.resize(at+16*bulbs.size());
        if (!bulbs.empty()) std::memcpy(now.data()+at,bulbs.data(),bulbs.size()*sizeof(Lamp));
        if (weather==now && (!(flags & Paths) || bulbs.empty() || lights)) return;
        if (flags & Paths) lampDraws = std::min<size_t>(16,bulbs.size());
        weather.swap(now);
        lights = nil;
        if (bulbs.empty()) return;
        if (flags & Paths && bulbs.size() > (1u<<23)) throw std::runtime_error("Too many lamps for the light tree");
        std::vector<Lamp> tree(1);
        auto divide = [&](auto &self, size_t at, auto a, auto b) -> std::pair<simd_float4, simd_float3> {
            simd_float3 lo = INFINITY, hi = -INFINITY;
            float power = 0;
            for (auto i=a;i!=b;++i) {
                lo = simd_min(lo,simd_min(i->from.xyz,i->to.xyz)); hi = simd_max(hi,simd_max(i->from.xyz,i->to.xyz));
                if (flags & Paths) {
                    const float r = std::max(.001f,i->from.w);
                    lo = simd_min(lo,simd_min(i->from.xyz,i->to.xyz)-r);
                    hi = simd_max(hi,simd_max(i->from.xyz,i->to.xyz)+r);
                }
                power += simd_reduce_add(i->energy.xyz);
            }
            if (b-a==1) tree[at] = *a;
            else {
                auto mid = a+(b-a)/2;
                simd_float3 d = hi-lo;
                int k = d.x>d.y ? 0 : 1;
                if (d.z>d[k]) k = 2;
                std::nth_element(a,mid,b,[k](const Lamp &l,const Lamp &r){return l.from[k]+l.to[k]<r.from[k]+r.to[k];});
                size_t child = tree.size();
                tree.resize(child+2);
                auto left = self(self,child,a,mid), right = self(self,child+1,mid,b);
                tree[at] = {left.first,simd_make_float4(left.second,-float(child)),right.first,simd_make_float4(right.second,0)};
            }
            return {simd_make_float4(.5f*(lo+hi),power),.5f*(hi-lo)};
        };
        divide(divide,0,bulbs.begin(),bulbs.end());
        lights = [device newBufferWithBytes:tree.data() length:tree.size()*sizeof(Lamp) options:MTLResourceStorageModeShared];
        check(lights,"Could not upload the lights. Use fewer glowing objects.");
    }

    // Lamps make a view too long to pass along as loose bytes.
    Buffer viewed(const float *view) {
        const float *sky = view + viewBytes/sizeof(float);
        NSUInteger bytes = viewBytes + allRows(sky)*16;
        Buffer made = [device newBufferWithBytes:view length:bytes options:MTLResourceStorageModeShared];
        check(made, "Could not upload the camera");
        static_cast<float *>(made.contents)[90] = flags & Paths ? glowing : daylight ? -float(lights!=nil) : view[88] ? 0 : glowing; // lamps stand in for what glows
        return made;
    }

    void drawLight(Command cmd, const float *view, Texture image, const unsigned *grid = nullptr, bool join = false, Texture soft = nil) {
        const Kind kind = lightKind(grid);
        auto &with = air[join ? ~kind : kind];
        auto e = [cmd computeCommandEncoder];
        check(e, "Could not encode light transport");
        [e setComputePipelineState:with];
        if (grid) {
            [e setBytes:grid length:4*sizeof(unsigned) atIndex:0];
            [e setTexture:reflectance atIndex:3];
            if (!join) [e setTexture:travelMS ?: travel atIndex:4];
            [e setBuffer:lights ?: objects.data offset:0 atIndex:5];
        }
        [e setTexture:grid ? (indirectMS ?: indirect) : depth atIndex:0];
        [e setTexture:image atIndex:1];
        [e setTexture:shadow atIndex:2];
        if (join) {
            [e setTexture:color atIndex:0];
            [e setTexture:grid[3] ? across : incoming atIndex:1];
            [e setTexture:image atIndex:2];
            [e setTexture:indirectMS ?: indirect atIndex:4];
            [e setTexture:soft ?: image atIndex:5];
            [e setTexture:travelMS ?: travel atIndex:6];
            [e setTexture:shadow atIndex:7];
        }
        Buffer from = viewed(view);
        [e setBuffer:from offset:0 atIndex:1];
        if (flags & Paths && !grid) {
            const unsigned overflow = view[90];
            Buffer extra = from;
            if (overflow && view[89]>0) {
                const float *sky = view+viewBytes/4;
                extra = [device newBufferWithBytes:sky+4*allRows(sky) length:overflow*sizeof(Lamp) options:MTLResourceStorageModeShared];
                check(extra,"Could not upload the lamps in the air");
            }
            [e setBuffer:extra offset:0 atIndex:5];
            [e setBytes:&overflow length:sizeof(overflow) atIndex:0];
        }
        if (built) {
            [e setAccelerationStructure:world.tree atBufferIndex:2];
            [e setBuffer:objects.data offset:0 atIndex:3];
            [e useResource:world.tree usage:MTLResourceUsageRead];
            for (id<MTLAccelerationStructure> tree in trees) [e useResource:tree usage:MTLResourceUsageRead];
            [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead];
            if (!paintMemory.empty()) [e useResources:paintMemory.data() count:paintMemory.size() usage:MTLResourceUsageRead];
        }
        [e dispatchThreads:MTLSizeMake(image.width, image.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    }

    // One path for every pixel of a band, and at the end what all of them say together.
    void carry(Command cmd, Buffer from, unsigned number, unsigned all, unsigned looks, unsigned top, unsigned high) {
        auto e = [cmd computeCommandEncoder];
        check(e, "Could not encode light transport");
        const unsigned pass[] = {number, all, built ? lampDraws : looks, top};
        if (!built) {
            [e setComputePipelineState:empty];
            [e setBytes:pass length:sizeof(pass) atIndex:0];
            [e setTexture:color atIndex:0];
            [e setTexture:sums atIndex:6];
            [e dispatchThreads:MTLSizeMake(width, high, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            return;
        }
        [e setComputePipelineState:walk[pathKind()]];
        [e setBytes:pass length:sizeof(pass) atIndex:0];
        [e setBuffer:from offset:0 atIndex:1];
        [e setTexture:color atIndex:0];
        for (int i = 0; i < 5; ++i) [e setTexture:facts[i] atIndex:i+1];
        [e setTexture:sums atIndex:6];
        if (recipes) [e setTexture:pieces atIndex:7], [e setTexture:curves atIndex:8];
        [e setAccelerationStructure:world.tree atBufferIndex:2];
        [e setBuffer:objects.data offset:0 atIndex:3];
        [e setBuffer:lights ?: objects.data offset:0 atIndex:5];
        [e useResource:world.tree usage:MTLResourceUsageRead];
        for (id<MTLAccelerationStructure> tree in trees) [e useResource:tree usage:MTLResourceUsageRead];
        [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead];
        if (!paintMemory.empty()) [e useResources:paintMemory.data() count:paintMemory.size() usage:MTLResourceUsageRead];
        [e dispatchThreads:MTLSizeMake(width, high, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    }
    void share(Command cmd, unsigned all, unsigned step, unsigned top, unsigned high) {
        auto e = [cmd computeCommandEncoder];
        check(e, "Could not encode the picture of all paths");
        [e setComputePipelineState:settle];
        [e setTexture:sums atIndex:4];
        [e setTexture:combined atIndex:2];
        [e setTexture:filled atIndex:3];
        const unsigned pass[] = {all, step, 0, top};
        [e setBytes:pass length:sizeof(pass) atIndex:0];
        for (int i = 0; i < 2; ++i) [e setTexture:even[(step+i+1)%2] atIndex:i];
        [e dispatchThreads:MTLSizeMake(width, high, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    }

    // Smoke and the bulbs of lamps by themselves, to be seen through glass. One sample a pixel will do.
    void drawPassing(Command cmd, const float *view) {
        if (!passed) {
            passed = texture(colorFormat, width, height);
            passedDepth = texture(depthFormat, width, height);
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = passed;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        if (flags & Bounce) {
            pass.colorAttachments[1].texture = indirect;
            pass.colorAttachments[1].loadAction = MTLLoadActionDontCare;
            pass.colorAttachments[1].storeAction = MTLStoreActionDontCare;
        }
        pass.depthAttachment.texture = passedDepth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = added & solar ? 0 : 1;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        untaken(pass);
        Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
        check(e, "Could not encode what is seen through glass");
        e.label = @"Core seen through glass";
        surround(e, viewed(view), dummy);
        drawRuns(e, passing, MTLRenderStageVertex | MTLRenderStageFragment, &surfaces[1], porous);
        [e endEncoding];
    }

    // How far the figures that wear pictures reach from their outline, for the light along it.
    void drawOutline(Command cmd, const float *view) {
        float reach = 0;
        bool sheer = false;
        std::vector<Run> figures;
        for (const Run &run : drawn) if (const auto &one = run.mesh->shared(); one.worn && (one.worn->glows || one.sheer)) { // thin cloth asks what stands under it, also where no light runs along
            const float *row = &pose[run.first].place[0]; // a scaled figure has a wider one
            reach = std::max(reach, one.worn->reach*std::sqrt(row[0]*row[0] + row[4]*row[4] + row[8]*row[8]));
            sheer = sheer || one.sheer;
            figures.push_back(run);
        }
        outlined = reach > 0;
        if (!outlined) return;
        if (!outline) {
            outline = texture(MTLPixelFormatRGBA16Float, width, height, 1, false, MTLTextureUsageShaderWrite);
            outlineDepth = texture(depthFormat, width, height);
            outlining = kernel(@"coreOutline");
            standing = pipeline(@"coreCovered", nil, MTLPixelFormatInvalid, 1);
            uncovered = pipeline(@"coreUncovered", nil, MTLPixelFormatInvalid, 1);
        }
        if (sheer && !underDepth) underDepth = texture(depthFormat, width, height);
        Buffer from = viewed(view);
        for (int under = 0; under < (sheer ? 2 : 1); ++under) { // once more without thin cloth
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.depthAttachment.texture = under ? underDepth : outlineDepth;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = added & solar ? 0 : 1;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
            std::unordered_map<Kind, Pipeline> with;
            for (const Run &run : figures) with[run.kind | adds(run.kind, false)] = under ? uncovered : standing;
            Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
            check(e, "Could not encode the outline of a figure");
            e.label = @"Core outline of figures";
            [e setDepthStencilState:depthWrite[bool(added & solar)]];
            [e setVertexBuffer:from offset:0 atIndex:1];
            drawRuns(e, figures, MTLRenderStageVertex, &with);
            [e endEncoding];
        }
        auto k = [cmd computeCommandEncoder];
        check(k, "Could not encode the outline of a figure");
        [k setComputePipelineState:outlining];
        [k setTexture:outlineDepth atIndex:0];
        [k setTexture:outline atIndex:1];
        [k setTexture:sheer ? underDepth : outlineDepth atIndex:2];
        const uint32_t twice = sheer;
        [k setBytes:&twice length:sizeof(twice) atIndex:3];
        [k setBuffer:from offset:0 atIndex:1];
        [k setBytes:&reach length:sizeof(reach) atIndex:2];
        [k dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [k endEncoding];
    }

    // What the code of every surface reads.
    void surround(Encoder e, Buffer from, Texture plane) {
        [e setDepthStencilState:depthWrite[bool(added & solar)]];
        if (built) {
            [e useResource:world.tree usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            for (id<MTLAccelerationStructure> tree in trees) [e useResource:tree usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            [e setFragmentAccelerationStructure:world.tree atBufferIndex:2];
            [e setFragmentBuffer:objects.data offset:0 atIndex:3];
        }
        [e setVertexBuffer:from offset:0 atIndex:1];
        [e setFragmentBuffer:from offset:0 atIndex:1];
        [e setFragmentTexture:shadow atIndex:0];
        [e setFragmentTexture:slopes atIndex:1];
        [e setFragmentTexture:plane atIndex:2];
        if (pieces) {
            [e setFragmentTexture:pieces atIndex:5];
            [e setFragmentTexture:curves atIndex:6];
        }
        [e setFragmentTexture:outlined ? outline : dummy atIndex:7];
    }

    void drawView(Command cmd, const float *view, bool reflected) {
        Buffer from = viewed(view);
        const bool dusty = !reflected && (view[22*4+1] > 0 || (added & nature));
        if (dusty && !(depth.usage & MTLTextureUsageShaderRead)) depth = texture(depthFormat, width, height, samples);
        const bool through = !reflected && added & beyond;
        if (!reflected) drawOutline(cmd, view);
        if (through) drawPassing(cmd, view);
        Encoder e = reflected ? begin(cmd, mirror, mirrorDepth, nil, false) :
                    begin(cmd, samples > 1 ? msaa : color, depth, msaa ? color : nil, dusty);
        e.label = reflected ? @"Core reflected view" : @"Core camera";
        Pipeline behind = added & nature ? natSky[natural(reflected)] : reflected ? mirrorSky : daylight ? daySky : sky;
        [e setVertexBuffer:from offset:0 atIndex:1];
        [e setFragmentBuffer:from offset:0 atIndex:1];
        if (drawn.empty()) backdrop(e, behind);
        else {
            surround(e, from, (!reflected && mirror) ? mirror : dummy);
            if (built) ++tracedFrames;
            if (through) [e setFragmentTexture:passed atIndex:3], [e setFragmentTexture:passedDepth atIndex:4];
            drawRuns(e, drawn, built ? MTLRenderStageVertex | MTLRenderStageFragment : MTLRenderStageVertex,
                     &surfaces[reflected], reflected ? porous : 0, nullptr, 0, behind);
        }
        [e endEncoding];
    }

    struct Stopped { int status; std::string why; };

    // Retire in queue order. Leave a failure and any uploads after it for forget().
    void retire(uint64_t through, bool wait) {
        while (!sent.empty() && sent.front().serial<=through) {
            Command one = sent.front().cmd;
            if (!wait && one.status<MTLCommandBufferStatusCompleted) return;
            if (!completed(one)) {
                NSString *why = one.error.localizedDescription;
                std::string said = why.UTF8String ?: "Core Metal command failed";
                if ([why containsString:@"ImpactingInteractivity"] || [why containsString:@"InnocentVictim"]) throw Stopped{1,said};
                if (one.error.code == MTLCommandBufferErrorTimeout) throw Stopped{2,said};
                broken = true;
                throw std::runtime_error(said);
            }
            sent.pop_front();
        }
    }

    // `whole`: nothing more of this draw is to come, so what it used may be taken for the next once this has ended.
    void submit(Command cmd, Slot &slot, bool whole = true) {
        if (flags & Paths) retire(serial,false);
        auto done = finished;
        auto gate = slots;
        const uint64_t mine = serial;
        auto held = trees;                             // a mesh may leave while the GPU still reads its tree
        auto event = ended;
        if (whole) [cmd encodeSignalEvent:event value:lastEnded = mine];
        const int turn = ashen::Turns::shared().take(&refused);
        if (refused) {
            ashen::Turns::shared().give(turn);
            throw std::runtime_error("SubmissionsIgnored");
        }
        [cmd addCompletedHandler:^(Command result) {
            ashen::Turns::shared().give(turn);
            (void)held;
            Worked::shared().add(result.GPUStartTime, result.GPUEndTime);
            if (whole) done->store(mine);
            // A stopped buffer may never reach its signal, and whoever waits for it must not wait for ever.
            if (failed(result) && whole && event.signaledValue < mine) event.signaledValue = mine;
            dispatch_semaphore_signal(gate);
        }];
        [cmd commit];
        slot.held = false;
        sent.push_back({mine, cmd, nil});
    }

    // Wait for one finished frame and copy it out. 0: here it is. It, or something it was drawn on top of, was stopped by
    // macOS and nothing is wrong with it: 1 to keep the screen moving, with whatever else was under way, 2 for taking too long.
    int read(unsigned output, unsigned char *rgb, std::string &said) {
        Command cmd = output < outputs ? pending[output] : nil;
        check(cmd, "No frame was drawn for this output");
        if (broken) throw std::runtime_error("An earlier sample of this film failed on the GPU");
        try { retire(until[output],true); }
        catch (const Stopped &stop) { said = stop.why; return stop.status; }
        pending[output] = nil;
        copy(reinterpret_cast<char *>(rgb), readback[output].contents, frameBytes());
        return 0;
    }

    // Drop whatever lost work may have left half made, so that the frames under way can be drawn again. A frame that was
    // stopped twice, or took too long, goes to the chip in shorter stretches.
    void forget(bool shorter) {
        for (const Sent &one : sent) completed(one.cmd);
        std::deque<Sent> lost;
        lost.swap(sent);
        for (const Sent &one : lost) {
            if (one.upload && one.cmd.status != MTLCommandBufferStatusCompleted) upload(one.upload);
        }
        for (auto &frame : pending) frame = nil;
        for (const auto &one : meshes) if (one.second->rest) one.second->fresh = true; // bent again
        posed = false;                                 // every tree of rays is built again
        aged = true;
        std::memset(sunMatrix, 0, sizeof(sunMatrix));  // the sun's shadows are drawn again
        if (shorter && flags & Paths) {
            for (auto band : {&pathBand,&cleanBand}) *band = std::max(width,std::min(*band,width*height)/2);
        }
        split = shorter;
    }

    // Whether light goes through a thing, from its packed optics.
    static bool clears(float optics) { return unsigned(optics < 0 ? -1 - optics : optics) & 255; }

    // Whether some of a shiny thing stands above the mirror plane, where only rays know what it shows.
    static bool rises(const Mesh &mesh, const float *place, float plane) {
        const float *p = static_cast<const float *>(mesh.shared().memory.data.contents), *row = place + 8;
        for (NSUInteger i = 0; i < mesh.count; ++i, p += 3)
            if (row[0]*p[0] + row[1]*p[1] + row[2]*p[2] + row[3] > plane + .06f) return true;
        return false;
    }

    void draw(const float *records, Mesh *const *order, const uint8_t *casts, const uint32_t *names, NSUInteger count,
              const float *view, const float *reflected, int output,
              const float *closing, Mesh *const *closingOrder, const uint8_t *within) {
        // Lamps need rays for their shadows, and metal to see what is around it.
        // A pose that is drawn again comes without its records.
        if (records || !count) {
            plants = metal = coated = glass = sharp = false;
            wet = 0;
            const bool rain = view[natureCount] > 0 && view[natureCount-10] > .05f; // wet, in the climate
            for (NSUInteger i = 0; i < count; ++i) {
                const float *o = records + recordFloats*i;
                plants |= o[30] == -22.f;
                glass |= clears(o[27]) && device.supportsRaytracingFromRender;
                metal |= casts[i] & Metal || (o[29] > .3f && o[28] < .85f && o[30] > -.5f) || clears(o[27]); // or glass
                sharp |= casts[i] & Polished || (o[29] > .3f && o[28] < .1f && o[30] > -.5f) || clears(o[27]); // shows in film what mirrors show
                wet += o[15] > 0 && !(casts[i] & Untraced);
                // Rain leaves pools on ground that holds them, and a pool mirrors as a coat does.
                const bool pools = rain && o[31] > 1.02f && o[19] <= 0;
                coated |= (o[15] > 0 || pools) && (!reflected || rises(*order[i], o, view[12*4+3]));
                if (const Paint *paint = order[i]->shared().paint) { // a model or a picture brings its own finish
                    const float *of = static_cast<const PaintRecord *>(paint->record.contents)->numbers;
                    metal |= of[5] > .3f && of[4] < .85f;
                    sharp |= of[5] > .3f && of[4] < .1f;
                }
            }
        }
        const bool keep = view[viewBytes/4+42]>0;
        daylight = !(flags & Paths) && (keep || ((view[91] > 0 || view[88] > 0 || view[90] > 0) && (flags & (Film | Bounce)) && device.supportsRaytracingFromRender && count));
        if (daylight && !across) {
            if (!indirect) bounceTargets();
            reflectance = texture(MTLPixelFormatRGBA16Float,width,height,samples);
            if (indirectMS.storageMode == MTLStorageModeMemoryless) indirectMS = texture(MTLPixelFormatRGBA16Float,width,height,samples);
            travel = texture(colorFormat,width,height);
            if (samples>1) travelMS = texture(colorFormat,width,height,samples);
            // Gather a quarter of a million places per frame.
            spacing = std::max<unsigned>(flags & Bounce ? 1 : 2, (height+359)/360);
            incoming = texture(colorFormat,(width+spacing-1)/spacing,(height+spacing-1)/spacing,1,false,MTLTextureUsageShaderWrite);
            across = texture(colorFormat,width,incoming.height,1,false,MTLTextureUsageShaderWrite);
        }
        const bool rays = (daylight && view[viewBytes/4]>1.f) || view[22*4] > 0 || view[21*4+3] > 0 || metal || coated;
        Slot slot(*this);
        ++serial;
        const bool known = std::exchange(posed, false); // until this pose is safely encoded
        if (!known) {                                  // the one before may have failed with its trees half made
            worldCount = 0;
            for (const auto &one : meshes) one.second->fell();
        }
        const bool moved = place(records, order, casts, names, count, known, closing, closingOrder, view[83], view[67]);
        if (daylight || (flags & Paths)) sources(view, order, count);
        if (keep) {
            auto &a = ring[int(view[78])];
            if (!a.image) {
                a.image = texture(colorFormat,width,height,1,false,MTLTextureUsageShaderWrite);
                a.way = texture(colorFormat,width,height);
                a.soft = texture(MTLPixelFormatRG11B10Float,width,height,1,false,MTLTextureUsageShaderWrite);
            }
            direct = direct ?: color;
            combined = a.image; color = count ? direct : a.image; travel = a.way;
            a.view = viewed(view); a.lit = count;
        } else if (direct) color = direct;            // the last look kept may have been empty and drawn straight into its picture
        // What stands in a place darkens the picture round its feet, which only rays can tell. Nothing else asks for them then.
        const bool stands = !casting.empty() && std::any_of(drawn.begin(), drawn.end(), [](const Run &r) { return r.kind & scenery; });
        const bool trace = (flags & Trace || ((daylight || rays || stands) && device.supportsRaytracingFromRender)) && count;
        const float *fit = view + 23*4;
        // One shadow per exposure, including a locked camera in moving air.
        bool wind = false;
        for (const Run &run : casting) if (run.kind & growth) {
            const auto &data = pose[run.first].data;
            wind |= data[0] != 0 || data[1] != 0;
        }
        const bool relit = (wind && std::exchange(lastWind,view[82]) != view[82]) || moved || std::memcmp(sunMatrix, view + 32, sizeof(sunMatrix)) || std::memcmp(sunFit, fit, sizeof(sunFit));
        if (count) for (Mesh *m : live) m->memory.lastUse = serial;
        Command cmd = [queue commandBuffer];
        check(cmd, "No Metal command buffer");
        // A stretch ends here and the next begins, when the frame has to go to the chip in short ones.
        auto nextCommand = [&] {
            Slot next(*this);
            submit(cmd, next, false);
            cmd = [queue commandBuffer];
            check(cmd, "No Metal command buffer");
        };
        auto stretch = [&] { if (split || flags & Paths) nextCommand(); };
        if (moved && count) bendMeshes(cmd);
        if (moved || !(flags & Paths)) stretch();
        const bool shades = !(flags & Trace) && !daylight && !rays;
        const bool other = trace && std::exchange(shaded, shades) != shades;
        aged |= moved || other;
        // The dark under a foot is soft, so where things stood as the shutter opened will do for the whole frame.
        if (trace && aged && (keep || !shades || other || !world.tree || worldCount != count || view[19*4+2] < .5f)) {
            buildWorld(cmd, order, casts, count, shades);
            aged = false;
            stretch();
        }
        built = trace;
        grounded = (trace && !(flags & Trace) ? lamplit : 0) | (trace && pictures ? among : 0) | (trace && plants ? foliage : 0) | (trace && glass ? glazed : 0) | (trace && !passing.empty() && !(flags & Paths) && (glass || (daylight && (metal || coated))) ? beyond : 0) | (trace && copies ? listed : 0) | (trace && wet && (flags & Trace || sharp || (coated && wet > 1)) ? glossed : 0);
        if (trace) grounded |= wornRays;
        added = flags & Trace || rays ? grounded : 0;
        if (view[91]>0) added |= solar;
        if (daylight) added |= day;
        if (view[natureCount]>0) added |= nature;
        recipes = flags & Paths && pieces && std::any_of(drawn.begin(), drawn.end(), [](const Run &r) { return r.kind & matter; });
        objects.lastUse = world.lastUse = serial;
        prepare(view, reflected);
        if (relit) {
            std::memcpy(sunMatrix, view + 32, sizeof(sunMatrix));
            std::memcpy(sunFit, fit, sizeof(sunFit));
            Buffer from = viewed(view);
            NSUInteger needed = 1;
            while (needed < sunLevels && fit[4*needed] > 0) ++needed;
            if (needed > shadow.arrayLength) sunMaps(needed);
            for (uint32_t level = 0; level < needed; ++level) {
                Encoder e = begin(cmd, slopes, shadow, nil, true, level);
                e.label = @"Core shadow and caster slope";
                if (!casting.empty()) {
                    [e setDepthStencilState:depthWrite[0]];
                    [e setVertexBuffer:from offset:0 atIndex:1];
                    [e setVertexBytes:&level length:sizeof(level) atIndex:5];
                    drawRuns(e, casting, MTLRenderStageVertex, nullptr, 0, within, uint8_t(1u << level));
                }
                [e endEncoding];
                stretch();
            }
            // What a new renderer saw first differed from every later picture of the same moment, unless its first maps of
            // the sun had left the chip before the camera's passes were written down. No order among passes did that.
            if (!std::exchange(begun, true)) {
                Slot next(*this);
                submit(cmd, next, false);
                completed(cmd);
                cmd = [queue commandBuffer];
                check(cmd, "No Metal command buffer");
            }
        }
        if (reflected) {
            if (!mirror) {
                // Film settles the jagged edges of a reflection over its samples,
                // so it can afford every pixel. Single frames stay at half size.
                const NSUInteger shrink = flags & Accumulate ? 1 : 2;
                NSUInteger mw = MAX(1ul, width / shrink), mh = MAX(1ul, height / shrink);
                mirrorDepth = texture(depthFormat, mw, mh, 1, true);
                if (flags & Bounce) mirrorBounce = texture(MTLPixelFormatRGBA16Float, mw, mh, 1, true);
                mirror = texture(colorFormat,mw,mh,1,false,MTLTextureUsageUnknown,true);     // a wet road smears it under any light
            }
            drawView(cmd, reflected, true);
            if (mirror.mipmapLevelCount>1) {
                auto blur = [cmd blitCommandEncoder];
                [blur generateMipmapsForTexture:mirror];
                [blur endEncoding];
            }
        }
        if (reflected || !(flags & Paths)) stretch();
        drawView(cmd, view, false);
        if (!(flags & Paths) || view[89]>0 || added & nature) stretch();

        Texture result = color;
        if (daylight && count) {
            unsigned rank = unsigned(view[19*4+2]);
            unsigned row = (spacing/2+rank*(spacing>2 && spacing%2 ? 2 : spacing-1))%spacing;
            unsigned grid[] = {rank%spacing, row, spacing, 0};
            drawLight(cmd,view,incoming,grid);
            stretch();
            drawLight(cmd,view,across,grid,true);
            stretch();
            grid[3] = keep ? 2 : 1;
            drawLight(cmd,view,combined,grid,true,keep ? ring[int(view[78])].soft : nil);
            result = combined;
        } else if (filter) {
            auto denoise = [cmd computeCommandEncoder];
            check(denoise, "Could not encode indirect lighting filter");
            [denoise setComputePipelineState:filter];
            [denoise setTexture:color atIndex:0];
            [denoise setTexture:indirect atIndex:1];
            [denoise setTexture:combined atIndex:2];
            [denoise dispatchThreads:MTLSizeMake(width, height, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [denoise endEncoding];
            result = combined;
        }
        if (view[22*4+1] > 0 || added & nature) drawLight(cmd, view, result);
        if (flags & Paths) {
            const unsigned looks = std::max(1.f,view[74]);
            // Older views have the same number of paths in each subframe.
            const unsigned first = view[natureCount+2]>0 ? unsigned(view[natureCount+1]) : unsigned(view[78])*looks;
            const unsigned all = view[natureCount+2]>0 ? unsigned(view[natureCount+2]) : unsigned(view[79])*looks;
            Buffer from = viewed(view);
            const NSUInteger high = std::max<NSUInteger>(1,pathBand/width);
            for (unsigned i=0;i<(built ? looks : 1u);++i) for (NSUInteger top=0;top<height;top+=high) @autoreleasepool {
                nextCommand();
                carry(cmd,from,first+i,all,looks,top,std::min(high,height-top));
            }
            if (output < 0) {
                submit(cmd, slot);
                posed = true;
                return;
            }
            // A pass reads neighbours in the previous pass, so finish all its bands first.
            const NSUInteger rows = std::max<NSUInteger>(1,cleanBand/width);
            for (unsigned step=0;step<8;++step) for (NSUInteger top=0;top<height;top+=rows) @autoreleasepool {
                nextCommand();
                share(cmd,all,step,top,std::min(rows,height-top));
            }
            nextCommand();
            finish(cmd, slot, view, combined, combined, filled, output);
            return;
        }
        if (keep) {
            submit(cmd, slot);
            posed = true;
            return;
        } else if (integrate) {
            if (view[19*4+2] == 0) metered = measured(cmd,view,result,daylight ? indirect : result);
            auto acc = [cmd computeCommandEncoder];
            check(acc, "Could not encode shutter integration");
            [acc setComputePipelineState:integrate];
            [acc setTexture:result atIndex:0];
            [acc setTexture:average atIndex:1];
            [acc setTexture:spill atIndex:2];
            if (msaa) [acc setTexture:msaa atIndex:3];
            [acc setBuffer:viewed(view) offset:0 atIndex:1];
            [acc setBuffer:metered offset:0 atIndex:2];
            [acc dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [acc endEncoding];
            result = average;
            // Do not run scaling, grading or readback until the last sample.
            if (output < 0) {
                submit(cmd, slot);
                posed = true;
                return;
            }
        }
        finish(cmd,slot,view,result,integrate ? spill : result,daylight ? indirect : result,output);
    }

    // One picture of a film from the looks around it.
    void develop(int output, int centre, int before, int looks, unsigned flashes) {
        Slot slot(*this);
        ++serial;
        Command cmd = [queue commandBuffer];
        auto &now = ring[centre];
        const float *view = static_cast<const float *>(now.view.contents);
        if (!memory) memory = kernel(@"coreMemory");
        if (!reaching) reaching = kernel(@"coreReach");
        if (!spreading) spreading = kernel(@"coreSpread");
        if (!stranding) stranding = kernel(@"coreStrand");
        if (!reach) for (__strong Texture *t : {&reach,&reached,&strands}) *t = texture(MTLPixelFormatRGBA16Float,(width+15)/16,(height+15)/16,1,false,MTLTextureUsageShaderWrite);
        if (!level) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:reach.width height:reach.height mipmapped:NO];
            desc.textureType = MTLTextureType2DArray;
            desc.arrayLength = 9;
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            level = [device newTextureWithDescriptor:desc];
            check(level, "Could not keep the light of the frames around");
        }
        Buffer seen = measured(cmd,view,now.image,now.way);
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:reaching];
        [e setBuffer:now.view offset:0 atIndex:1];
        [e setTexture:now.way atIndex:0];
        [e setTexture:reach atIndex:1];
        [e dispatchThreads:MTLSizeMake(reach.width,reach.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        [e setComputePipelineState:spreading];
        [e setTexture:reach atIndex:0];
        [e setTexture:reached atIndex:1];
        [e dispatchThreads:MTLSizeMake(reach.width,reach.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        const int count = int(view[79]), span[] = {before,looks,flashes != 0,0};
        [e setBytes:span length:sizeof(span) atIndex:0];
        simd_float4 offsets[9];
        for (int k=0;k<9;++k) {
            auto &a = k < looks ? ring[(centre-before+count+k)%count] : now;
            const float *v = static_cast<const float *>(a.view.contents);
            offsets[k] = {v[76]*width*.5f,-v[77]*height*.5f,float(flashes >> k & 1),0};
            [e setTexture:a.way atIndex:9+k];
            [e setTexture:a.lit ? a.soft : dummy atIndex:20+k];
        }
        [e setBytes:offsets length:sizeof(offsets) atIndex:2];
        [e setComputePipelineState:stranding];
        [e setTexture:strands atIndex:1];
        [e setTexture:level atIndex:2];
        [e dispatchThreads:MTLSizeMake(reach.width,reach.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        [e setComputePipelineState:memory];
        for (int k=0;k<9;++k) [e setTexture:(k < looks ? ring[(centre-before+count+k)%count] : now).image atIndex:k];
        [e setTexture:strands atIndex:29];
        [e setTexture:level atIndex:30];
        [e setTexture:reached atIndex:18];
        [e setTexture:average atIndex:19];
        [e setTexture:spill atIndex:31];
        [e setBuffer:seen offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [e endEncoding];
        finish(cmd,slot,view,average,spill,now.way,output);
    }

    bool autoExposure(const float *view) const {
        // skyUp.w is negative for a locked exposure.
        return (flags & Film) && view[22*4+3] > 0 && view[viewBytes/sizeof(float)+6*4+3] >= 0;
    }

    void measure(Command cmd, const float *view, Buffer grade, Texture image, Texture faces) {
        if (!autoExposure(view)) return;
        constexpr NSUInteger points = 32*18*144;
        if (!readings) {
            readings = [device newBufferWithLength:points*sizeof(simd_float2) options:MTLResourceStorageModePrivate];
            check(readings, "Could not keep the exposure readings");
        }
        auto e = [cmd computeCommandEncoder];
        check(e, "Could not measure the light");
        [e setComputePipelineState:meterSamples];
        [e setBuffer:grade offset:0 atIndex:1];
        [e setBuffer:readings offset:0 atIndex:2];
        [e setTexture:image atIndex:0];
        [e setTexture:faces atIndex:1];
        const unsigned kept = faces != indirect;
        [e setBytes:&kept length:sizeof(kept) atIndex:0];
        [e dispatchThreads:MTLSizeMake(points,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e setComputePipelineState:meter];
        [e dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding];
    }

    Buffer measured(Command cmd, const float *view, Texture image, Texture faces) {
        Buffer grade = viewed(view);
        measure(cmd,view,grade,image,faces);
        return grade;
    }

    void finish(Command cmd, Slot &slot, const float *view, Texture result, Texture shines, Texture faces, int output) {
        if (scaler) {
            scaler.colorTexture = result;
            [scaler encodeToCommandBuffer:cmd];
            auto mask = [cmd computeCommandEncoder]; // MetalFX leaves the alpha behind, where the mask of a shot is
            check(mask, "Could not encode the mask of the finishing hook");
            [mask setComputePipelineState:marks];
            [mask setTexture:result atIndex:0];
            [mask setTexture:scaled atIndex:1];
            [mask dispatchThreads:MTLSizeMake(outWidth, outHeight, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [mask endEncoding];
            result = scaled;
        }
        Buffer grade = viewed(view);
        float *finalView = static_cast<float *>(grade.contents);
        if (view[viewBytes/4+42]>0) finalView[90] = view[90];      // a look that was kept knows its own lamps
        finalView[17*4] = float(outWidth);
        finalView[17*4+1] = float(outHeight);
        finalView[16*4+3] = view[20*4+2]; // POST runs once at the nominal timestamp.
        measure(cmd,view,grade,result,faces);
        if (highlights && view[20*4]>0.f) {
            auto bright = [cmd computeCommandEncoder];
            check(bright, "Could not encode highlight separation");
            [bright setComputePipelineState:highlights];
            [bright setBuffer:grade offset:0 atIndex:1];
            [bright setTexture:shines atIndex:0];
            [bright setTexture:glow atIndex:1];
            [bright dispatchThreads:MTLSizeMake(glow.width,glow.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [bright setComputePipelineState:halve];
            for (size_t k=1;k<glows.size();++k) {
                [bright setTexture:glows[k-1] atIndex:0];
                [bright setTexture:glows[k] atIndex:1];
                [bright dispatchThreads:MTLSizeMake(glows[k].width,glows[k].height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
            }
            [bright endEncoding];
        }
        auto compute = [cmd computeCommandEncoder];
        check(compute, "Could not encode RGB output");
        [compute setComputePipelineState:pack];
        [compute setTexture:result atIndex:0];
        [compute setTexture:glow ?: shines atIndex:1];
        [compute setBuffer:grade offset:0 atIndex:1];
        auto &target = readback[output];
        if (!target) target = [device newBufferWithLength:frameBytes() options:MTLResourceStorageModeShared];
        check(target, "Could not allocate RGB readback buffer");
        [compute setBuffer:target offset:0 atIndex:0];
        const NSUInteger block = flags & PQ ? 2 : 1;
        [compute dispatchThreads:MTLSizeMake(outWidth/block, outHeight/block, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [compute endEncoding];
        submit(cmd, slot);
        pending[output] = cmd;
        until[output] = serial;
        posed = true;
    }
};

} // namespace

extern "C" void *ashen_core_create(unsigned w, unsigned h, unsigned shadow, unsigned samples,
                                   const char *source, char *name, size_t length,
                                   unsigned ow, unsigned oh, unsigned options, const char *folder) {
    @autoreleasepool {
        try {
            auto renderer = std::make_unique<CoreRenderer>(w, h, shadow, samples, source, ow, oh, options, folder);
            std::snprintf(name, length, "%s", renderer->device.name.UTF8String);
            return renderer.release();
        } catch (const std::exception &e) {
            std::snprintf(name, length, "%s", e.what());
            return nullptr;
        }
    }
}

// Keep a mesh on the GPU. Points and normals are packed float3 in its own
// coordinates, detail holds 0, 1, 3 or 6 extra floats per vertex, or 9 with rest points or iris indices last. With indices,
// three corners name the vertices of each triangle.
extern "C" void *ashen_mesh_create(void *handle, const float *points, const float *normals,
                                   const float *extra, const uint32_t *corners, unsigned detail,
                                   size_t count, size_t indices, char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->addMesh(points, normals, extra, corners, detail, count, indices);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

extern "C" int ashen_mesh_bind(void *handle, void *rest, const void *bind, int surface, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->bindMesh(static_cast<Mesh *>(rest), bind, surface);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" int ashen_mesh_join(void *handle, void *rest, const void *join, size_t bytes, const uint8_t *tags, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->joinMesh(static_cast<Mesh *>(rest), join, bytes, tags);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void *ashen_mesh_pose(void *handle, void *rest, const float *bones, size_t count, const uint32_t *body, size_t bodies, const void *changes, size_t changed, char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->poseMesh(static_cast<Mesh *>(rest), bones, count, body, bodies, static_cast<const Mesh::Change *>(changes), changed);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

// Pictures for models: colour, finish, normals and glow, each 8-bit RGBA or null, and 20 numbers.
extern "C" void *ashen_paint_create(void *handle, const uint8_t *const *pixels, const unsigned *sizes, const float *numbers,
                                    char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->addPaint(pixels, sizes, numbers);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

extern "C" void ashen_paint_release(void *handle, void *paint) {
    @autoreleasepool { static_cast<CoreRenderer *>(handle)->paints.erase(static_cast<Paint *>(paint)); }
}

extern "C" void *ashen_worn_create(void *handle, const uint8_t *const *pixels, const unsigned *sizes, int count, const float *from,
                                   const float *even, const int *rings, char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->addWorn(pixels, sizes, count, from, even, rings);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

extern "C" void ashen_worn_release(void *handle, void *worn) {
    @autoreleasepool { static_cast<CoreRenderer *>(handle)->coats.erase(static_cast<Worn *>(worn)); }
}

extern "C" int ashen_mesh_wear(void *handle, void *mesh, const void *worn, const void *seen, const float *turned, const int *kind,
                               char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->wearMesh(static_cast<Mesh *>(mesh), static_cast<const Worn *>(worn), seen, turned, kind);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void ashen_mesh_paint(void *mesh, const void *paint) {
    static_cast<Mesh *>(mesh)->paint = static_cast<const Paint *>(paint);
}

extern "C" int ashen_mesh_mark(void *handle, void *mesh, const void *marks, size_t bytes) {
    @autoreleasepool {
        return (static_cast<Mesh *>(mesh)->marks = [static_cast<CoreRenderer *>(handle)->device newBufferWithBytes:marks length:bytes options:MTLResourceStorageModeShared]) ? 0 : -1;
    }
}

// Bones as rows of `ways` numbers and as many shares, and shapes as rows of 28 bytes.
extern "C" int ashen_mesh_skin(void *handle, void *rest, const uint16_t *skin, unsigned ways, const void *looks, size_t rows,
                               char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->skinMesh(static_cast<Mesh *>(rest), skin, ways, looks, rows);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void *ashen_mesh_move(void *handle, void *rest, const float *bones, size_t count, const void *changes, size_t changed,
                                 char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->moveMesh(static_cast<Mesh *>(rest), bones, count, static_cast<const Mesh::Change *>(changes), changed);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

extern "C" void *ashen_mesh_hair(void *handle, void *rest, const float *pose, const float *ground, size_t wide, char *error, size_t length) {
    if (!pose) {
        static_cast<Mesh *>(rest)->hair = true;
        return rest;
    }
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->moveMesh(static_cast<Mesh *>(rest), pose, 0, nullptr, 0, true, ground, wide);
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return nullptr;
        }
    }
}

// Points and normals of a mesh as the last picture had them, bent by its bones.
extern "C" void ashen_mesh_read(void *mesh, float *out) {
    const auto &m = *static_cast<Mesh *>(mesh);
    std::memcpy(out, m.memory.data.contents, 2*m.count*rowBytes);
}

extern "C" void ashen_mesh_release(void *handle, void *mesh) {
    @autoreleasepool { static_cast<CoreRenderer *>(handle)->dropMesh(static_cast<Mesh *>(mesh)); }
}

// Compare an array the caller may have edited in place with its upload.
extern "C" int ashen_mesh_matches(void *mesh, const float *points, const float *normals, const float *extra,
                                  const uint32_t *corners) {
    const auto &m = *static_cast<Mesh *>(mesh);
    const size_t block = m.count * rowBytes;
    auto old = static_cast<const char *>(m.memory.data.contents);
    return !std::memcmp(old, points, block) && !std::memcmp(old + block, normals, block) &&
           (!m.detail || !std::memcmp(old + 2*block, extra, m.count*m.detail*sizeof(float))) &&
           (!m.corners || !std::memcmp(old + m.cornerOffset, corners, m.corners*sizeof(uint32_t)));
}

// Bounds of each turned mesh around its own origin, for fitting the light.
extern "C" void ashen_mesh_bounds(const float *const *points, const size_t *counts, const float *turns,
                                  size_t objects, float *result) {
    // Scan small meshes together and split large ones across the same queue.
    constexpr size_t grain = 32768;
    struct Part { size_t mesh, first; simd_float3 low, high; };
    auto scan = [&](size_t k, size_t a, size_t b, simd_float3 &lo, simd_float3 &hi) {
        const float *source = points[k], *m = turns + 9*k;
        const simd_float3 x = {m[0], m[3], m[6]}, y = {m[1], m[4], m[7]}, z = {m[2], m[5], m[8]};
        lo = INFINITY;
        hi = -INFINITY;
        for (size_t i = a; i < b; ++i) {
            const simd_float3 p = x*source[3*i] + y*source[3*i+1] + z*source[3*i+2];
            lo = simd_min(lo, p);
            hi = simd_max(hi, p);
        }
    };
    auto save = [&](size_t k, simd_float3 lo, simd_float3 hi) {
        for (int j = 0; j < 3; ++j) { result[6*k+j] = lo[j]; result[6*k+j+3] = hi[j]; }
    };
    size_t total = 0;
    for (size_t k = 0; k < objects; ++k) total += counts[k];
    if (total <= grain) {
        for (size_t k = 0; k < objects; ++k) {
            simd_float3 lo, hi;
            scan(k, 0, counts[k], lo, hi);
            save(k, lo, hi);
        }
        return;
    }
    std::vector<Part> parts;
    parts.reserve(objects + total/grain);
    for (size_t k = 0; k < objects; ++k)
        for (size_t i = 0; i < counts[k]; i += grain) parts.push_back({k, i, {}, {}});
    spread(parts.size(), 1, [&](size_t, size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) {
            Part &p = parts[i];
            scan(p.mesh, p.first, std::min(counts[p.mesh], p.first + grain), p.low, p.high);
        }
    });
    size_t i = 0;
    for (size_t k = 0; k < objects; ++k) {
        simd_float3 lo = INFINITY, hi = -INFINITY;
        for (; i < parts.size() && parts[i].mesh == k; ++i) {
            lo = simd_min(lo, parts[i].low);
            hi = simd_max(hi, parts[i].high);
        }
        save(k, lo, hi);
    }
}

// Draw one sample without waiting. The last sample of a frame names an output
// from 0 to 2, which stays reserved until ashen_core_read collects it.
extern "C" int ashen_matter(void *handle, const uint8_t *pixels, unsigned count, const float *table, unsigned rows, char *error, size_t length) {
    @autoreleasepool {
        auto r = static_cast<CoreRenderer *>(handle);
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:YES];
        d.textureType = MTLTextureType2DArray;
        d.arrayLength = count;
        d.storageMode = MTLStorageModeShared;
        r->pieces = [r->device newTextureWithDescriptor:d];
        d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:64 height:rows mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        r->curves = [r->device newTextureWithDescriptor:d];
        if (!r->pieces || !r->curves) return -1;
        for (unsigned i=0; i<count; ++i)
            [r->pieces replaceRegion:MTLRegionMake2D(0,0,256,256) mipmapLevel:0 slice:i withBytes:pixels+i*262144 bytesPerRow:1024 bytesPerImage:262144];
        [r->curves replaceRegion:MTLRegionMake2D(0,0,64,rows) mipmapLevel:0 withBytes:table bytesPerRow:1024];
        Texture pieces = r->pieces;
        try {
            r->upload(^(id<MTLBlitCommandEncoder> e) { [e generateMipmapsForTexture:pieces]; });
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
        return 0;
    }
}

extern "C" int ashen_core_draw(void *handle, const float *records, void *const *meshes, const uint8_t *casts,
                              const uint32_t *names, size_t count, const float *view, const float *reflected,
                              int output, const float *closing, void *const *closingMeshes, const uint8_t *within,
                              char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->draw(records, reinterpret_cast<Mesh *const *>(meshes), casts, names,
                                                      count, view, reflected, output, closing,
                                                      reinterpret_cast<Mesh *const *>(closingMeshes), within);
            return 0;
        } catch (const CoreRenderer::Stopped &stop) {
            std::snprintf(error, length, "%s", stop.why.c_str());
            return stop.status;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" int ashen_core_gather(void *handle, unsigned output, unsigned centre, unsigned before, unsigned looks, unsigned flashes, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->develop(output,centre,before,looks,flashes);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" int ashen_core_forget(void *handle, int shorter, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->forget(shorter);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

// 1 or 2: macOS stopped the frame and `error` says what it said. Forget, and draw it again.
extern "C" int ashen_core_read(void *handle, unsigned output, unsigned char *rgb, char *error, size_t length) {
    @autoreleasepool {
        try {
            std::string said;
            const int status = static_cast<CoreRenderer *>(handle)->read(output, rgb, said);
            if (status) std::snprintf(error, length, "%s", said.c_str());
            return status;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

// Wait until what every shot draws with is built.
extern "C" int ashen_core_started(void *handle, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->started();
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void ashen_core_close(void *handle) {
    @autoreleasepool {
        auto r = static_cast<CoreRenderer *>(handle);
        if (r && r->drain()) delete r;                 // otherwise keep it until the process ends
    }
}

extern "C" unsigned ashen_core_features(char *name, size_t capacity) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 0;
        std::snprintf(name, capacity, "%s", device.name.UTF8String);
        return (device.supportsRaytracingFromRender ? 1u : 0u) |
               ([MTLFXSpatialScalerDescriptor supportsDevice:device] ? 2u : 0u);
    }
}

// Asked apart from the rest, as the answer takes longer than a small picture.
extern "C" unsigned ashen_core_hevc() {
    @autoreleasepool {
        NSDictionary *spec = @{
            (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
        };
        CFDictionaryRef props = nullptr;
        OSStatus status = VTCopySupportedPropertyDictionaryForEncoder(
            1920, 1080, kCMVideoCodecType_HEVC, (__bridge CFDictionaryRef)spec, nullptr, &props);
        if (props) CFRelease(props);
        return status == noErr;
    }
}

extern "C" size_t ashen_core_worked(double *into, size_t most) {
    auto &all = Worked::shared();
    std::lock_guard<std::mutex> hold(all.gate);
    const size_t n = std::min(most, all.spans.size());
    for (size_t i = 0; i < n; ++i) into[2*i] = all.spans[i].first, into[2*i+1] = all.spans[i].second;
    all.spans.erase(all.spans.begin(), all.spans.begin() + n);
    return n;
}

extern "C" void ashen_core_stats(void *handle, unsigned *stats) {
    auto core = static_cast<CoreRenderer *>(handle);
    stats[0] = core->builds;
    stats[1] = core->tracedFrames;
}
