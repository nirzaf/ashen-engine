// Apple Metal backend for Ashen Core. Draw passes adapted from renderer.py,
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <VideoToolbox/VideoToolbox.h>
#include <simd/simd.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "Turns.h"

namespace {

constexpr NSUInteger sunLevels = 6, viewBytes = (3 * 16 + 11 * 4 + sunLevels * 4 + 64 * 16) * sizeof(float);
enum Features : unsigned { Trace = 1, Bounce = 2, Linear = 4, PQ = 8, Film = 16, Accumulate = 32 };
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

// Layout shared with CoreObject in Core.metal. The host writes the first 32
// floats and the renderer fills in the mesh addresses.
struct Object {
    float place[12], turn[12], albedo[4], finish[4];
    uint64_t points, normals, surface, smoke, corners, later, wrap, paint, wear;
    uint32_t glows; float upto;
};
static_assert(sizeof(Object) == 208);
constexpr NSUInteger rowBytes = 3 * sizeof(float);
constexpr NSUInteger bindBytes = 32, boneBytes = 72 * sizeof(float), joinBytes = 160; // CoreBind, CoreBone and CoreJoin in Core.metal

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
constexpr int wornMost = 40, wornSteps = 12;
struct Worn { std::vector<Texture> pictures; Buffer record; };
struct WornRecord { MTLResourceID pictures[wornMost]; float from[wornMost][4], even[wornMost*wornSteps][4]; int rings[4]; };
struct Wear { uint64_t set, seen, bind, bones, tone, spare; float middle[2][4]; int kind[4]; };
static_assert(sizeof(WornRecord) == 8*wornMost + 16*wornMost*(1+wornSteps) + 16 && sizeof(Wear) == 96);

struct Mesh {
    Storage memory;
    id<MTLAccelerationStructure> tree; // its triangles for rays. Nothing writes to a mesh once it is bent, so it stays right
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
    Buffer facing;            // at rest: which way the triangles around it face, unless it is made of strands
    bool faced = false;
    Buffer join;              // at rest: how its arms go over into its trunk. CoreJoin in Core.metal, the grids and what every vertex is of
    NSUInteger tagOffset = 0;
    NSUInteger boneOffset = 0, toneOffset = 0;
    bool fresh = false;       // still to be bent
    // A model from a file has bones of another kind, and shapes that move some of its points.
    Buffer skin, looks;       // at rest: bones and shares of each vertex, and every shape in one table
    unsigned ways = 0;
    NSUInteger bones = 0;
    struct Change { uint32_t first, count; float amount; };
    std::vector<Change> changes;
    const Paint *paint = nullptr;
    const Worn *worn = nullptr;
    Buffer spots, wear;        // where every vertex is on the pictures it wears, and how the figure has turned since
    const Mesh &shared() const { return rest ? *rest : *this; }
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
};

// Split a large copy or scan over the performance cores.
template <class Body> void spread(size_t count, size_t grain, const Body &body) {
    const size_t parts = std::min<size_t>(8, (count + grain - 1) / grain);
    if (parts < 2) { body(size_t(0), size_t(0), count); return; }
    const Body *work = &body;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        (*work)(i, count * i / parts, count * (i + 1) / parts);
    });
}

struct CoreRenderer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSString *shaders;
    id<MTLDepthStencilState> depthWrite, depthMatch;
    std::unordered_map<int, id<MTLComputePipelineState>> air; // light that shows in the air, for each kind of pose
    id<MTLComputePipelineState> pack, bend, faces, facing, skinned, shaped;
    Buffer around;            // room for the same of a bent mesh
    Pipeline caster, veilCaster, sky, mirrorSky;
    // Surface pipelines by kind, for the camera and for its reflection.
    std::unordered_map<int, Pipeline> surfaces[2];
    std::unordered_map<int, Pipeline> hidden[2]; // only the depth of living surfaces, for the same two
    bool tagged; // the shot's hooks can read the tag
    bool veiled; // the shot's hooks can let light through
    Texture shadow, slopes, color, depth, msaa, mirror, mirrorDepth, dummy, passed, passedDepth;
    Buffer scratch;
    // Finished frames wait here while the host prepares the next ones.
    static constexpr unsigned outputs = 3;
    Buffer readback[outputs];
    Command pending[outputs];
    NSUInteger width, height, samples, outWidth, outHeight;
    const unsigned flags;
    MTLPixelFormat colorFormat;
    id<MTLFXSpatialScaler> scaler;
    Texture scaled, indirect, indirectMS, combined;
    id<MTLComputePipelineState> filter, integrate, highlights, marks;
    Texture average, glow;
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
    size_t spent = 0;         // triangles of copies that were built again so far
    bool copies = false;      // whether rays meet a list of objects, and not all of them in one tree
    bool posed = false, pictures = false, built = false, metal = false, coated = false, glass = false, sharp = false; // built: rays can meet this pose
    bool aged = true, shaded = false; // the world has moved since it was built, and holds only what throws a shadow
    NSUInteger wet = 0;       // things with a coat that mirrors, for rays
    NSUInteger worldCount = 0, glowing = 0; // glowing: how many things a shader can look for
    // Command buffers complete in order, so one counter covers every resource.
    uint64_t serial = 0, names = 0;
    std::shared_ptr<std::atomic<uint64_t>> finished = std::make_shared<std::atomic<uint64_t>>(0);
    std::shared_ptr<std::atomic<bool>> broken = std::make_shared<std::atomic<bool>>(false);
    dispatch_semaphore_t slots = dispatch_semaphore_create(inFlight);
    static constexpr long inFlight = 8;

    Texture texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count = 1,
                    bool transient = false, MTLTextureUsage extra = MTLTextureUsageUnknown) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                    width:w height:h mipmapped:NO];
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
    static constexpr int anyTag = 64, porous = 128, living = 256; // living kinds count from 1 to 4 above the rest
    // Pictures are read by code of their own as well. A shot without any keeps the code it always had.
    static constexpr int painted = 4096, among = 8192, veil = 16384; // it has pictures, another thing has, light passes it
    // Lamps throw shadows, for which rays are needed. A shot without lamps keeps its lighter code.
    static constexpr int lamplit = 32768, many = 65536, dressed = 131072; // many: the picture has several samples a pixel, dressed: it wears pictures
    static constexpr int scenery = 262144; // a layer of a place, which what stands in it can shade
    static constexpr int glazed = 524288, beyond = 1048576; // there is glass, and behind it may be things that rays pass by
    static constexpr int listed = 2097152; // rays meet a list of objects
    static constexpr int glossed = 4194304; // rays that mirror can meet a coat that does too
    static constexpr int alive(int kind) { return (kind & (painted - 1))/living; }
    int added = 0;            // what this frame adds to every kind
    int grounded = 0;         // and to the layers of a place, once something is there to throw a shadow or a light on them
    int adds(int kind, bool reflected) const { return (added | (kind & scenery ? grounded : 0)) & (reflected ? ~beyond : ~0); }
    int special(const Object &o, const Paint *paint, const Worn *worn = nullptr) const {
        const float tag = o.turn[11];
        return (tagged && tag >= 0 && tag < 64 && tag == std::floor(tag) ? int(tag) : anyTag)
             + (o.smoke || o.finish[2] > 1.5f ? porous : 0)
             + (o.finish[2] < -8.5f && o.finish[2] > -12.5f ? living*int(-o.finish[2]-7.5f) : 0)
             + (paint ? painted + (paint->veil ? veil : 0) : 0) + (worn ? dressed : 0)
             + (paint && o.finish[2] < -7.5f && o.finish[2] > -8.5f ? scenery : 0);
    }

    id<MTLLibrary> compile(int kind = anyTag, bool depthOnly = false) {
        auto options = [MTLCompileOptions new];
        NSMutableDictionary *macros = [@{
            @"ASHEN_RT": @(flags & Trace || kind & lamplit ? 1 : 0), @"ASHEN_TRACE": @((flags & Trace) != 0 ? 1 : 0), @"ASHEN_GI": @((flags & Bounce) != 0 ? 1 : 0),
            @"ASHEN_LINEAR": @((flags & Linear) != 0 ? 1 : 0), @"ASHEN_PQ": @((flags & PQ) != 0 ? 1 : 0),
            @"ASHEN_FILM": @((flags & Film) != 0 ? 1 : 0)
        } mutableCopy];
        if ((kind & 127) != anyTag) macros[@"ASHEN_TAG"] = @(kind & 127);
        macros[@"ASHEN_SOLID"] = @(kind & porous ? 0 : 1);
        macros[@"ASHEN_LIFE"] = @(alive(kind));
        macros[@"ASHEN_PAINT"] = @(kind & painted ? 1 : 0);
        macros[@"ASHEN_WORN"] = @(kind & dressed ? 1 : 0);
        macros[@"ASHEN_PLACE"] = @(kind & scenery ? 1 : 0);
        macros[@"ASHEN_VEIL"] = @(kind & veil ? 1 : 0);
        macros[@"ASHEN_AMONG"] = @(kind & among ? 1 : 0);
        macros[@"ASHEN_GLASS"] = @(kind & glazed ? 1 : 0);
        macros[@"ASHEN_COPIES"] = @(kind & listed ? 1 : 0);
        macros[@"ASHEN_COAT"] = @(kind & glossed ? 1 : 0);
        macros[@"ASHEN_BEYOND"] = @(kind & beyond ? 1 : 0);
        macros[@"ASHEN_MANY"] = @(kind & many ? 1 : 0);
        if (depthOnly) macros[@"ASHEN_HIDDEN"] = @1;
        options.preprocessorMacros = macros;
        options.preserveInvariance = alive(kind) > 0;
        NSError *error = nil;
        id<MTLLibrary> result = [device newLibraryWithSource:shaders options:options error:&error];
        check(result, "Could not compile Core.metal", error);
        return result;
    }

    Pipeline pipeline(NSString *vertex, NSString *fragment, MTLPixelFormat format, NSUInteger count,
                      int kind = anyTag, bool depthOnly = false) {
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.label = kind == anyTag || !fragment ? fragment ?: vertex : [fragment stringByAppendingFormat:@" kind %d", kind];
        id<MTLLibrary> from = kind == anyTag ? library : compile(kind, depthOnly);
        desc.vertexFunction = [from newFunctionWithName:vertex];
        desc.fragmentFunction = fragment ? [from newFunctionWithName:fragment] : nil;
        desc.colorAttachments[0].pixelFormat = format;
        if (depthOnly) desc.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        if ((flags & Bounce) && format == colorFormat) {
            desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            if (depthOnly || [fragment isEqualToString:@"coreSky"])
                desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        }
        desc.depthAttachmentPixelFormat = depthFormat;
        desc.rasterSampleCount = count;
        NSError *error = nil;
        Pipeline result = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        check(result, "Could not create Core render pipeline", error);
        return result;
    }

    // Which code draws the depth of a living surface. If the shot can let light
    // through, that code has to drop the same pixels as the one that lights it.
    int depthKind(const Run &run, int add) const { return veiled ? run.kind | (add & porous) : anyTag + alive(run.kind)*living; }

    // Build what this pose needs and has not been drawn before, all at once.
    void buildSurfaces(bool reflected, const std::vector<Run> &drawn) {
        auto &built = surfaces[reflected];
        std::vector<int> missing, unseen;
        for (const auto &run : drawn) {
            const int kind = run.kind | adds(run.kind, reflected) | (reflected ? porous : 0);
            if (built.try_emplace(kind).second) missing.push_back(kind);
        }
        for (const auto &run : drawn)
            if (alive(run.kind))
                if (const int kind = depthKind(run, reflected ? porous : 0); hidden[reflected].try_emplace(kind).second) unseen.push_back(kind);
        const size_t lit = missing.size(), all = lit + unseen.size();
        missing.insert(missing.end(), unseen.begin(), unseen.end());
        std::vector<Pipeline> made(missing.size());
        std::vector<std::string> errors(missing.size());
        const NSUInteger count = reflected ? 1 : samples;
        Pipeline __strong *into = made.data();
        std::string *failed = errors.data();
        const int *kinds = missing.data();
        const bool see = veiled;
        if (missing.size())
            dispatch_apply(missing.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                try {
                    into[i] = pipeline(@"coreGeometry", i < lit || see ? @"coreSurface" : nil, colorFormat, count, kinds[i], i >= lit);
                } catch (const std::exception &e) {
                    failed[i] = e.what();
                }
            });
        for (size_t i = 0; i < all; ++i) {
            auto &into_ = i < lit ? built : hidden[reflected];
            if (made[i]) into_[missing[i]] = made[i];
            else into_.erase(missing[i]);
        }
        for (const auto &e : errors)
            if (!e.empty()) throw std::runtime_error(e);
    }

    CoreRenderer(unsigned w, unsigned h, unsigned size, unsigned count, const char *source,
                 unsigned ow, unsigned oh, unsigned options)
    : width(w), height(h), samples(count), outWidth(ow), outHeight(oh), flags(options),
      colorFormat(flags & Linear ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm) {
        device = MTLCreateSystemDefaultDevice();
        check(device, "Metal device unavailable");
        if (![device supportsTextureSampleCount:samples])
            throw std::runtime_error("Requested MSAA sample count is unavailable on this GPU");
        if ((flags & Trace) && !device.supportsRaytracingFromRender)
            throw std::runtime_error("Ray tracing in render passes unavailable. Choose lighting=raster.");
        if (outWidth * outHeight * 3 > device.maxBufferLength)
            throw std::runtime_error("Output exceeds this GPU's buffer limit");
        queue = [device newCommandQueue];
        check(queue, "Could not create Metal queue");
        NSError *error = nil;
        shaders = [NSString stringWithUTF8String:source];
        library = compile();
        caster = pipeline(@"coreCaster", @"coreSlope", slopeFormat, 1);
        sky = pipeline(@"coreBackground", @"coreSky", colorFormat, samples);
        tagged = std::strstr(source, "tag = CORE_TAG(");
        veiled = std::strstr(source, "// ASHEN_VEILED");
        if (!tagged) surfaces[0][anyTag] = pipeline(@"coreGeometry", @"coreSurface", colorFormat, samples);
        pack = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"corePack"]
                                                     error:&error];
        check(pack, "Could not create RGB packing pipeline", error);
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        depthWrite = [device newDepthStencilStateWithDescriptor:ds];
        check(depthWrite, "Could not create depth state");
        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        depthMatch = [device newDepthStencilStateWithDescriptor:ds];
        check(depthMatch, "Could not create depth state");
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
            marks = kernel(@"coreMarks");
            scaler.inputContentWidth = w; scaler.inputContentHeight = h;
            scaler.outputTexture = scaled;
        }
        color = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
        if (flags & Accumulate) {
            average = texture(colorFormat,w,h,1,false,scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
            integrate = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreIntegrate"]
                                                              error:&error];
            check(integrate, "Could not create shutter integration pipeline", error);
        }
        if (flags & Film) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                         width:(ow+1)/2 height:(oh+1)/2 mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            glow = [device newTextureWithDescriptor:desc];
            check(glow, "Could not allocate highlight pyramid");
            highlights = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreHighlights"]
                                                               error:&error];
            check(highlights, "Could not create highlight pipeline", error);
        }
        if (flags & Bounce) {
            indirect = texture(MTLPixelFormatRGBA16Float, w, h);
            if (samples > 1) indirectMS = texture(MTLPixelFormatRGBA16Float, w, h, samples, true);
            combined = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
            filter = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreDenoise"]
                                                           error:&error];
            check(filter, "Could not create indirect lighting filter", error);
        }
        depth = texture(depthFormat, w, h, samples, true);
        if (samples > 1) msaa = texture(colorFormat, w, h, samples, true);
        dummy = texture(colorFormat, 1, 1);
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
        for (size_t i = 0; (spare.size() > 96 || total > (1ul << 30)) && i < spare.size();) {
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
        rest->facing = surface && rest->corners ? [device newBufferWithLength:rest->count*rowBytes options:MTLResourceStorageModePrivate] : nil;
        rest->faced = false;
        if (!bend) {
            bend = kernel(@"coreBend"), faces = kernel(@"coreFaces"), facing = kernel(@"coreFacing");
        }
    }

    void joinMesh(Mesh *rest, const void *join, size_t bytes, const uint8_t *tags) {
        rest->join = [device newBufferWithLength:bytes+rest->count options:MTLResourceStorageModeShared];
        check(rest->join, "Geometry upload failed");
        std::memcpy(rest->join.contents, join, bytes);
        std::memcpy(static_cast<char *>(rest->join.contents)+bytes, tags, rest->count);
        rest->tagOffset = bytes;
    }

    // The same mesh in another pose. Only its bones cross to the GPU.
    Mesh *poseMesh(Mesh *rest, const float *bones, NSUInteger count) {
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
        mesh->boneOffset = (2*rest->count*rowBytes + 255) / 256 * 256;
        mesh->toneOffset = mesh->boneOffset + (count*boneBytes + 255) / 256 * 256;
        mesh->memory = reserve(rest->join ? mesh->toneOffset + rest->count*4*sizeof(float) : mesh->boneOffset + count*boneBytes);
        std::memcpy(static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset, bones, count*boneBytes);
        Mesh *key = mesh.get();
        meshes.emplace(key, std::move(mesh));
        return key;
    }

    id<MTLComputePipelineState> kernel(NSString *name) {
        NSError *error = nil;
        id<MTLComputePipelineState> made = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        check(made, "Could not create the bone pipeline", error);
        return made;
    }

    // Up to four pictures of 8-bit RGBA, with every smaller size of each made here.
    Paint *addPaint(const uint8_t *const *pixels, const unsigned *sizes, const float *numbers) {
        auto paint = std::make_unique<Paint>();
        PaintRecord record = {};
        std::memcpy(record.numbers, numbers, sizeof(record.numbers));
        paint->veil = int(numbers[11]);
        Command cmd = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cmd blitCommandEncoder];
        check(e, "Could not encode pictures");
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
            [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:4*w sourceBytesPerImage:4*w*h sourceSize:MTLSizeMake(w,h,1)
                    toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
            if (t.mipmapLevelCount > 1) [e generateMipmapsForTexture:t];
            record.pictures[k] = t.gpuResourceID;
        }
        [e endEncoding];
        [cmd commit];                                  // later work on this queue waits for it by itself
        paint->record = [device newBufferWithBytes:&record length:sizeof(record) options:MTLResourceStorageModeShared];
        check(paint->record, "Not enough memory for the pictures of this model");
        Paint *key = paint.get();
        paints.emplace(key, std::move(paint));
        return key;
    }

    // Pictures taken all round a figure, 8-bit RGBA with the distance to the outline in the last.
    Worn *addWorn(const uint8_t *const *pixels, const unsigned *sizes, int count, const float *from, const float *even, const int *rings) {
        if (count < 1 || count > wornMost) throw std::runtime_error("A figure can wear 1 to 40 pictures");
        auto worn = std::make_unique<Worn>();
        WornRecord record = {};
        std::memcpy(record.from, from, count*sizeof(record.from[0]));
        std::memcpy(record.even, even, count*wornSteps*sizeof(record.even[0]));
        std::memcpy(record.rings, rings, sizeof(record.rings));
        Command cmd = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cmd blitCommandEncoder];
        check(e, "Could not encode pictures");
        for (int k = 0; k < count; ++k) {
            const NSUInteger w = sizes[2*k], h = sizes[2*k+1];
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:w height:h mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead;
            Texture t = [device newTextureWithDescriptor:desc];
            Buffer bytes = [device newBufferWithBytes:pixels[k] length:4*w*h options:MTLResourceStorageModeShared];
            check(t && bytes ? t : nil, "Not enough memory for the pictures of this figure");
            [e copyFromBuffer:bytes sourceOffset:0 sourceBytesPerRow:4*w sourceBytesPerImage:4*w*h sourceSize:MTLSizeMake(w,h,1)
                    toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
            if (t.mipmapLevelCount > 1) [e generateMipmapsForTexture:t];
            worn->pictures.push_back(t);
            record.pictures[k] = t.gpuResourceID;
        }
        [e endEncoding];
        [cmd commit];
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
        }
        if (!rest.worn) throw std::runtime_error("This mesh wears no pictures");
        const bool bends = mesh->rest && rest.bind;
        Wear wear = {rest.worn->record.gpuAddress, rest.spots.gpuAddress, bends ? rest.bind.gpuAddress : 0,
                     bends ? mesh->memory.data.gpuAddress + mesh->boneOffset : 0,
                     bends && rest.join ? mesh->memory.data.gpuAddress + mesh->toneOffset : 0, 0, {}, {}};
        std::memcpy(wear.middle, turned, sizeof(wear.middle));
        std::memcpy(wear.kind, kind, sizeof(wear.kind));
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

    Mesh *moveMesh(Mesh *rest, const float *bones, NSUInteger count, const Mesh::Change *changes, size_t changed) {
        if (!rest->skin && !rest->looks) throw std::runtime_error("This mesh has no bones");
        auto mesh = std::make_unique<Mesh>();
        mesh->count = rest->count;
        mesh->detail = rest->detail;
        mesh->corners = rest->corners;
        mesh->cornerOffset = rest->cornerOffset;
        mesh->name = ++names;
        mesh->rest = rest;
        mesh->fresh = true;
        mesh->bones = count;
        mesh->changes.assign(changes, changes + changed);
        for (const auto &c : mesh->changes)
            if (!rest->looks || (uint64_t(c.first) + c.count)*28 > rest->looks.length) throw std::runtime_error("A shape is out of range");
        mesh->boneOffset = (2*rest->count*rowBytes + 255) / 256 * 256;
        mesh->memory = reserve(mesh->boneOffset + std::max<NSUInteger>(count*48, 16));
        if (count) std::memcpy(static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset, bones, count*48);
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
            if (!m->changes.empty() || !m->rest->skin)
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
            if (m->rest->skin) {
                Buffer from = m->changes.empty() ? m->rest->memory.data : m->memory.data;
                [e setComputePipelineState:skinned];
                [e setBuffer:from offset:0 atIndex:0];
                [e setBuffer:from offset:block atIndex:1];
                [e setBuffer:m->rest->skin offset:0 atIndex:2];
                [e setBuffer:m->memory.data offset:m->boneOffset atIndex:3];
                [e setBuffer:m->memory.data offset:0 atIndex:4];
                [e setBuffer:m->memory.data offset:block atIndex:5];
                [e setBytes:&m->rest->ways length:sizeof(unsigned) atIndex:6];
                [e dispatchThreads:MTLSizeMake(m->count, 1, 1) threadsPerThreadgroup:MTLSizeMake(skinned.maxTotalThreadsPerThreadgroup, 1, 1)];
            }
            m->fresh = false;
        }
        [e endEncoding];
    }

    void bendMeshes(Command cmd) {
        moveMeshes(cmd);
        NSUInteger most = 0;
        for (Mesh *m : live) if (m->fresh) most = std::max<NSUInteger>(most, m->rest->facing ? m->count*rowBytes : 16);
        if (!most) return;
        if (!around || around.length < most) around = [device newBufferWithLength:most options:MTLResourceStorageModePrivate];
        check(around, "Could not allocate room for bones");
        for (Mesh *m : live) {                    // once for every mesh at rest
            Mesh *r = m->rest;
            if (!m->fresh || !r->facing || r->faced) continue;
            id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
            [b fillBuffer:r->facing range:NSMakeRange(0, r->facing.length) value:0];
            [b endEncoding];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            addFaces(e, r, r->memory.data, r->facing);
            [e endEncoding];
            r->faced = true;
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
            [e setComputePipelineState:bend];
            [e setBuffer:m->rest->memory.data offset:0 atIndex:0];
            [e setBuffer:m->rest->memory.data offset:block atIndex:1];
            [e setBuffer:m->rest->bind offset:0 atIndex:2];
            [e setBuffer:m->memory.data offset:m->boneOffset atIndex:3];
            [e setBuffer:m->memory.data offset:0 atIndex:4];
            [e setBuffer:m->memory.data offset:block atIndex:5];
            [e setBuffer:around offset:0 atIndex:6];
            [e setBytes:&surface length:sizeof(surface) atIndex:7];
            const bool joins = m->rest->join != nil;
            Buffer join = joins ? m->rest->join : m->rest->bind;
            [e setBuffer:join offset:0 atIndex:8];
            [e setBuffer:join offset:joins ? joinBytes : 0 atIndex:9];
            [e setBuffer:join offset:m->rest->tagOffset atIndex:10];
            [e setBytes:&joins length:sizeof(joins) atIndex:11];
            [e setBuffer:m->memory.data offset:joins ? m->toneOffset : 0 atIndex:12];
            const uint32_t bones = uint32_t(m->bones);
            [e setBytes:&bones length:sizeof(bones) atIndex:13];
            run(bend, m->count);
            if (surface) {
                addFaces(e, m->rest, m->memory.data, around);
                [e setComputePipelineState:facing];
                [e setBuffer:m->rest->bind offset:0 atIndex:0];
                [e setBuffer:m->memory.data offset:m->boneOffset atIndex:1];
                [e setBuffer:m->rest->facing offset:0 atIndex:2];
                [e setBuffer:around offset:0 atIndex:3];
                [e setBuffer:m->memory.data offset:block atIndex:4];
                run(facing, m->count);
            }
            m->fresh = false;
        }
        [e endEncoding];
    }

    void addFaces(id<MTLComputeCommandEncoder> e, Mesh *rest, Buffer points, Buffer sum) {
        [e setComputePipelineState:faces];
        [e setBuffer:points offset:0 atIndex:0];
        [e setBuffer:rest->memory.data offset:rest->cornerOffset atIndex:1];
        [e setBuffer:sum offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(rest->corners/3, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(faces.maxTotalThreadsPerThreadgroup, 1, 1)];
    }

    void dropMesh(Mesh *key) {
        auto it = meshes.find(key);
        if (it == meshes.end()) return;
        recycle(it->second->memory);
        meshes.erase(it);
    }

    enum Flags : uint8_t { Casts = 1, Untraced = 2, Unseen = 4 };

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
                const auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
                if (end > start && all + sizes.buildScratchBufferSize > most) break;
                mesh.tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                check(mesh.tree, "Cannot allocate ray tracing structure");
                [shapes addObject:desc];
                from.push_back(all);
                all += (sizes.buildScratchBufferSize + 255) / 256 * 256;
            }
            room(all);
            auto e = [cmd accelerationStructureCommandEncoder];
            check(e, "Cannot start ray tracing structure build");
            for (size_t k = start; k < end; ++k)
                [e buildAccelerationStructure:fresh[k]->tree descriptor:shapes[k-start] scratchBuffer:scratch scratchBufferOffset:from[k-start]];
            [e endEncoding];
            start = end;
        }
    }

    // Every object as one entry that points to the tree of its mesh.
    template <class Absent> void listWorld(Command cmd, Mesh *const *order, NSUInteger count, const Absent &absent) {
        trees = [NSMutableArray array];
        world = reserve(count * sizeof(MTLAccelerationStructureInstanceDescriptor), true);
        auto entries = static_cast<MTLAccelerationStructureInstanceDescriptor *>(world.data.contents);
        std::unordered_map<Mesh *, uint32_t> known;
        std::vector<Mesh *> met, fresh;
        for (NSUInteger i = 0; i < count; ++i) {
            auto &e = entries[i];
            e = {};
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 4; ++column)
                    e.transformationMatrix.columns[column].elements[row] = pose[i].place[row*4+column];
            e.options = MTLAccelerationStructureInstanceOptionOpaque;
            if (absent(i)) continue;                   // it keeps its place in the order, and with a mask of 0 no ray meets it
            e.mask = 0xFF;
            const auto [at, added] = known.try_emplace(order[i], uint32_t(met.size()));
            e.accelerationStructureIndex = at->second;
            if (!added) continue;
            met.push_back(order[i]);
            if (!order[i]->tree) fresh.push_back(order[i]);
        }
        growTrees(cmd, fresh);
        for (Mesh *mesh : met) [trees addObject:mesh->tree];
        auto desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        desc.instancedAccelerationStructures = trees;
        desc.instanceCount = count;
        desc.instanceDescriptorBuffer = world.data;
        const auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
        if (!world.tree || world.tree.size < sizes.accelerationStructureSize)
            world.tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        check(world.tree, "Cannot allocate ray tracing structure");
        room(sizes.buildScratchBufferSize);
        auto e = [cmd accelerationStructureCommandEncoder];
        check(e, "Cannot start ray tracing structure build");
        [e buildAccelerationStructure:world.tree descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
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
                    matrix[i].columns[column].elements[row] = pose[i].place[row*4+column];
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

    // What rays can meet. It stands until some of that has moved.
    // `shades` leaves out what throws no shadow, for when nothing but shadows is asked of it.
    void buildWorld(Command cmd, Mesh *const *order, const uint8_t *casts, NSUInteger count, bool shades) {
        const auto absent = [&](NSUInteger i) { return casts[i] & Untraced || (shades && !(casts[i] & Casts)); };
        std::vector<float> now;
        now.reserve(count * 14);
        for (NSUInteger i = 0; i < count; ++i) {
            if (absent(i)) continue;
            float key[2]; const uint32_t name[2] = {uint32_t(order[i]->name), uint32_t(i)};
            std::memcpy(key, name, sizeof(key));
            now.insert(now.end(), key, key + 2);
            now.insert(now.end(), pose[i].place, pose[i].place + 12);
        }
        const bool same = world.tree && worldCount == count && now.size() == traced.size() &&
                          !std::memcmp(now.data(), traced.data(), now.size()*sizeof(float));
        if (same) return;
        traced = std::move(now);
        worldCount = count;
        // Rays cross one tree in world space faster than they enter every object they pass. But it builds each
        // copy of a mesh again. When things move and that is more triangles than the picture has pixels, a
        // list of objects is quicker. Mirrors send more rays, so they take more, and with rays for all light
        // the one tree always wins. A list needs shaders of its own, so a still picture is done before it pays.
        size_t again = 0;
        std::unordered_set<const Mesh *> met;
        for (NSUInteger i = 0; i < count; ++i)
            if (!absent(i) && !met.insert(order[i]).second) again += (order[i]->corners ?: order[i]->count) / 3;
        const bool heavy = !(flags & Trace) && again > (metal || coated ? 4 : 1) * width * height;
        if (heavy) spent += again;
        copies = heavy && spent > 100000000;
        trees = nil;
        recycle(world);
        for (const auto &one : meshes)                 // only what rays can meet now keeps a tree
            if (!copies || !met.count(one.first)) one.second->tree = nil;
        copies ? listWorld(cmd, order, count, absent) : joinWorld(cmd, order, count, absent);
        ++builds;
    }

    // List what glows in the first records of a pose, each with its share of the light, so a
    // shader can draw one of them. Pictures and smoke bring light of another kind.
    static NSUInteger seek(std::vector<Object> &next, Mesh *const *order, const uint8_t *casts, NSUInteger count) {
        std::vector<std::pair<uint32_t, double>> found;
        double all = 0;
        for (NSUInteger i = 0; i < count; ++i) {
            const Object &o = next[i];
            const float *p = o.place;
            if (!(o.turn[7] > 0) || casts[i] & Untraced || o.smoke || o.paint) continue;
            const double size = std::cbrt(std::abs(p[0]*(p[5]*p[10]-p[6]*p[9]) - p[1]*(p[4]*p[10]-p[6]*p[8]) + p[2]*(p[4]*p[9]-p[5]*p[8])));
            const double gives = o.turn[7]*(.3*o.albedo[0]+.5*o.albedo[1]+.2*o.albedo[2])*order[i]->surface()*size*size;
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

    // Returns false when this pose is already on the GPU. No records means the
    // caller knows that it is. A second set of records and meshes describes the
    // same objects as the shutter closes.
    bool place(const float *records, Mesh *const *order, const uint8_t *casts, NSUInteger count, bool known,
               const float *closing, Mesh *const *closingOrder) {
        if (!records && count) {
            if (!known || cast.size() != count) throw std::runtime_error("This pose is no longer on the GPU");
            return false;
        }
        const NSUInteger total = closing ? 2*count : count;
        std::vector<Object> next(total);
        std::vector<uint64_t> members(count);
        for (NSUInteger i = 0; i < total; ++i) {
            const bool end = i >= count;
            auto &o = next[i];
            std::memcpy(&o, end ? closing + 32*(i-count) : records + 32*i, 32*sizeof(float));
            const Mesh &m = end ? *closingOrder[i-count] : *order[i];
            if (end && (m.count != order[i-count]->count || m.detail != order[i-count]->detail))
                throw std::runtime_error("A mesh changed its layout during the exposure");
            if (!end) members[i] = 8*m.name + casts[i];
            const uint64_t base = m.memory.data.gpuAddress, block = m.count*rowBytes;
            o.points = base;
            o.normals = base + block;
            const uint64_t shared = m.shared().memory.data.gpuAddress;
            o.surface = m.detail == 6 ? shared + 2*block : 0;
            o.smoke = m.detail == 1 ? shared + 2*block : 0;
            o.corners = m.corners ? shared + m.cornerOffset : 0;
            o.later = 0;
            o.wrap = m.detail == 3 ? shared + 2*block : m.detail == 6 ? shared : 0; // or a figure's points at rest
            o.paint = m.shared().paint ? m.shared().paint->record.gpuAddress : 0;
            o.wear = m.wear ? m.wear.gpuAddress : 0;
            o.glows = 0; o.upto = 0;
        }
        const NSUInteger sought = flags & Bounce ? seek(next, order, casts, count) : 0;
        if (!closing && known && members == cast && pose.size() == count &&
            (!count || !std::memcmp(next.data(), pose.data(), count*sizeof(Object)))) return false;
        pose = std::move(next);
        glowing = sought;
        cast = std::move(members);
        drawn.clear(); casting.clear(); passing.clear(); vertexMemory.clear(); paintMemory.clear(); live.clear();
        if (!count) return true;
        recycle(objects);
        objects = reserve(total*sizeof(Object));
        if (closing)
            for (NSUInteger i = 0; i < count; ++i)
                pose[i].later = objects.data.gpuAddress + (count + i)*sizeof(Object);
        std::memcpy(objects.data.contents, pose.data(), total*sizeof(Object));
        // Keep the draw order. It settles ties between coplanar surfaces.
        auto extend = [&](std::vector<Run> &runs, NSUInteger i, int kind) {
            if (!runs.empty() && runs.back().first + runs.back().count == i && order[i-1] == order[i]
                && runs.back().kind == kind)
                ++runs.back().count;
            else
                runs.push_back({i, 1, order[i], kind});
        };
        pictures = false;
        for (NSUInteger i = 0; i < count && !pictures; ++i) pictures = order[i]->shared().paint;
        for (NSUInteger i = 0; i < count; ++i) {
            const Paint *paint = order[i]->shared().paint;
            const bool seen = !(casts[i] & Unseen);
            if (seen) extend(drawn, i, special(pose[i], paint, order[i]->wear ? order[i]->shared().worn : nullptr));
            if (seen && glass && casts[i] & Untraced) extend(passing, i, drawn.back().kind);
            const bool clear = glass && !(casts[i] & Untraced) && clears(pose[i].albedo[3]); // rays find its shadow, and what colour it is
            if (casts[i] & Casts && !clear) extend(casting, i, paint && paint->veil ? anyTag | painted | veil : anyTag);
        }
        for (NSUInteger i = 0; i < total; ++i) {
            for (Mesh *m = i < count ? order[i] : closingOrder[i-count]; m; m = m->rest) {
                if (m->seen == serial) continue;
                m->seen = serial;
                live.push_back(m);
                vertexMemory.push_back(m->memory.data);
                if (m->wear) vertexMemory.push_back(m->wear), paintMemory.push_back(m->wear);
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
                  const std::unordered_map<int, Pipeline> *byKind = nullptr, int add = 0,
                  const uint8_t *within = nullptr, uint8_t bit = 0) {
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
            if (m.corners)
                [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:m.corners indexType:MTLIndexTypeUInt32
                    indexBuffer:m.shared().memory.data indexBufferOffset:m.cornerOffset
                    instanceCount:run.count baseVertex:0 baseInstance:run.first];
            else
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:m.count
                    instanceCount:run.count baseInstance:run.first];
        };
        // A person is so many small triangles, and hair so many layers, that the
        // GPU runs out of room to sort them and lights what nobody sees. So their
        // depth goes first, and only what matches it is lit.
        bool people = false;
        if (byKind)
            for (const auto &run : runs)
                if (alive(run.kind)) send(run, hidden[(add & porous) != 0].at(depthKind(run, add))), people = true;
        for (const auto &run : runs) {
            if (people) [e setDepthStencilState:CoreRenderer::alive(run.kind) ? depthMatch : depthWrite];
            Pipeline with = byKind ? byKind->at(run.kind | adds(run.kind, add & porous) | add) : run.kind & veil ? veilCaster : caster;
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

    Encoder begin(Command cmd, Texture target, Texture z, Texture resolve, bool storeDepth, NSUInteger slice = 0) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto attachment = pass.colorAttachments[0];
        attachment.texture = target;
        attachment.slice = pass.depthAttachment.slice = slice;
        attachment.loadAction = storeDepth ? MTLLoadActionClear : MTLLoadActionDontCare;
        attachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
        attachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (resolve) attachment.resolveTexture = resolve;
        if ((flags & Bounce) && target != slopes) {
            auto gi = pass.colorAttachments[1];
            gi.texture = indirectMS ? indirectMS : indirect;
            gi.loadAction = MTLLoadActionClear;
            gi.clearColor = MTLClearColorMake(0, 0, 0, 0);
            gi.storeAction = indirectMS ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (indirectMS) gi.resolveTexture = indirect;
        }
        pass.depthAttachment.texture = z;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = storeDepth ? MTLStoreActionStore : MTLStoreActionDontCare;
        Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
        check(e, "Could not encode Core render pass");
        return e;
    }

    // Lamps make a view too long to pass along as loose bytes.
    Buffer viewed(const float *view) {
        Buffer made = [device newBufferWithBytes:view length:viewBytes options:MTLResourceStorageModeShared];
        check(made, "Could not upload the camera");
        if (view[22*4] == 0) static_cast<float *>(made.contents)[22*4+2] = glowing; // lamps stand in for what glows
        return made;
    }

    void drawAir(Command cmd, const float *view, Texture image) {
        const int kind = anyTag | (samples > 1 ? many : 0) | (built ? lamplit | (grounded & (among | glazed | listed)) : 0);
        auto &with = air[kind];
        if (!with) {
            NSError *error = nil;
            auto code = compile(kind);
            with = [device newComputePipelineStateWithFunction:[code newFunctionWithName:@"coreAir"] error:&error];
            check(with, "Could not create the pipeline for light in the air", error);
        }
        auto e = [cmd computeCommandEncoder];
        check(e, "Could not encode light in the air");
        [e setComputePipelineState:with];
        [e setTexture:depth atIndex:0];
        [e setTexture:image atIndex:1];
        [e setTexture:shadow atIndex:2];
        [e setBuffer:viewed(view) offset:0 atIndex:1];
        if (built) {
            [e setAccelerationStructure:world.tree atBufferIndex:2];
            [e setBuffer:objects.data offset:0 atIndex:3];
            [e useResource:world.tree usage:MTLResourceUsageRead];
            for (id<MTLAccelerationStructure> tree in trees) [e useResource:tree usage:MTLResourceUsageRead];
            [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead];
            if (!paintMemory.empty()) [e useResources:paintMemory.data() count:paintMemory.size() usage:MTLResourceUsageRead];
        }
        [e dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    }

    // Smoke and the bulbs of lamps by themselves, to be seen through glass. One sample a pixel will do.
    void drawPassing(Command cmd, const float *view) {
        if (!passed) {
            passed = texture(colorFormat, width, height);
            passedDepth = texture(depthFormat, width, height);
        }
        buildSurfaces(true, passing);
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
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
        check(e, "Could not encode what is seen through glass");
        e.label = @"Core seen through glass";
        surround(e, viewed(view), dummy);
        drawRuns(e, passing, MTLRenderStageVertex | MTLRenderStageFragment, &surfaces[1], porous);
        [e endEncoding];
    }

    // What the code of every surface reads.
    void surround(Encoder e, Buffer from, Texture plane) {
        [e setDepthStencilState:depthWrite];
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
    }

    void drawView(Command cmd, const float *view, bool reflected) {
        Buffer from = viewed(view);
        const bool dusty = !reflected && view[22*4+1] > 0;
        if (dusty && !(depth.usage & MTLTextureUsageShaderRead)) depth = texture(depthFormat, width, height, samples);
        buildSurfaces(reflected, drawn);
        const bool through = !reflected && added & beyond;
        if (through) drawPassing(cmd, view);
        Encoder e = reflected ? begin(cmd, mirror, mirrorDepth, nil, false) :
                    begin(cmd, samples > 1 ? msaa : color, depth, msaa ? color : nil, dusty);
        e.label = reflected ? @"Core reflected view" : @"Core camera";
        [e setRenderPipelineState:reflected ? mirrorSky : sky];
        [e setFragmentBuffer:from offset:0 atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (!drawn.empty()) {
            surround(e, from, (!reflected && mirror) ? mirror : dummy);
            if (built) ++tracedFrames;
            if (through) [e setFragmentTexture:passed atIndex:3], [e setFragmentTexture:passedDepth atIndex:4];
            drawRuns(e, drawn, built ? MTLRenderStageVertex | MTLRenderStageFragment : MTLRenderStageVertex,
                     &surfaces[reflected], reflected ? porous : 0);
        }
        [e endEncoding];
    }

    void submit(Command cmd) {
        auto done = finished;
        auto bad = broken;
        auto gate = slots;
        const uint64_t mine = serial;
        auto held = trees;                             // a mesh may leave while the GPU still reads its tree
        const int turn = ashen::Turns::shared().take();
        [cmd addCompletedHandler:^(Command result) {
            ashen::Turns::shared().give(turn);
            (void)held;
            if (result.status != MTLCommandBufferStatusCompleted) bad->store(true);
            done->store(mine);
            dispatch_semaphore_signal(gate);
        }];
        [cmd commit];
    }

    // Wait for one finished frame and copy it out.
    void read(unsigned output, unsigned char *rgb) {
        Command cmd = output < outputs ? pending[output] : nil;
        check(cmd, "No frame was drawn for this output");
        pending[output] = nil;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            check(nil, "Core Metal command failed", cmd.error);
        if (broken->load())
            throw std::runtime_error("An earlier sample of this film failed on the GPU");
        copy(reinterpret_cast<char *>(rgb), readback[output].contents, outWidth * outHeight * 3);
    }

    // Wait for a free slot, and return it if encoding throws before a commit.
    struct Slot {
        dispatch_semaphore_t gate;
        bool held = true;
        Slot(dispatch_semaphore_t s) : gate(s) { dispatch_semaphore_wait(gate, DISPATCH_TIME_FOREVER); }
        ~Slot() { if (held) dispatch_semaphore_signal(gate); }
    };

    ~CoreRenderer() {
        // Drain work that still reads our memory.
        for (long i = 0; i < inFlight; ++i) dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
        for (long i = 0; i < inFlight; ++i) dispatch_semaphore_signal(slots);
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

    void draw(const float *records, Mesh *const *order, const uint8_t *casts, NSUInteger count,
              const float *view, const float *reflected, int output,
              const float *closing, Mesh *const *closingOrder, const uint8_t *within) {
        // Lamps need rays for their shadows, and metal to see what is around it.
        // A pose that is drawn again comes without its records.
        if (records || !count) {
            metal = coated = glass = sharp = false;
            wet = 0;
            for (NSUInteger i = 0; i < count; ++i) {
                const float *o = records + 32*i;
                glass |= clears(o[27]) && device.supportsRaytracingFromRender;
                metal |= (o[29] > .3f && o[28] < .85f && o[30] > -.5f) || clears(o[27]); // or glass
                sharp |= (o[29] > .3f && o[28] < .1f && o[30] > -.5f) || clears(o[27]); // shows in film what mirrors show
                wet += o[15] > 0 && !(casts[i] & Untraced);
                coated |= o[15] > 0 && (!reflected || rises(*order[i], o, view[12*4+3]));
                if (const Paint *paint = order[i]->shared().paint) { // a model or a picture brings its own finish
                    const float *of = static_cast<const PaintRecord *>(paint->record.contents)->numbers;
                    metal |= of[5] > .3f && of[4] < .85f;
                    sharp |= of[5] > .3f && of[4] < .1f;
                }
            }
        }
        const bool rays = view[22*4] > 0 || view[21*4+3] > 0 || metal || coated;
        Slot slot(slots);
        ++serial;
        const bool known = std::exchange(posed, false); // until this pose is safely encoded
        if (!known) {                                  // the one before may have failed with its trees half made
            worldCount = 0;
            for (const auto &one : meshes) one.second->tree = nil;
        }
        const bool moved = place(records, order, casts, count, known, closing, closingOrder);
        // What stands in a place darkens the picture round its feet, which only rays can tell. Nothing else asks for them then.
        const bool stands = !casting.empty() && std::any_of(drawn.begin(), drawn.end(), [](const Run &r) { return r.kind & scenery; });
        const bool trace = (flags & Trace || ((rays || stands) && device.supportsRaytracingFromRender)) && count;
        const float *fit = view + 23*4;
        const bool relit = moved || std::memcmp(sunMatrix, view + 32, sizeof(sunMatrix)) || std::memcmp(sunFit, fit, sizeof(sunFit));
        if (count) for (Mesh *m : live) m->memory.lastUse = serial;
        for (const Run &run : casting)
            if (run.kind & veil && !veilCaster) veilCaster = pipeline(@"coreVeilCaster", @"coreVeilSlope", slopeFormat, 1, run.kind);
        Command cmd = [queue commandBuffer];
        check(cmd, "No Metal command buffer");
        if (moved && count) bendMeshes(cmd);
        const bool shades = !(flags & Trace) && !rays;
        const bool other = trace && std::exchange(shaded, shades) != shades;
        aged |= moved || other;
        // The dark under a foot is soft, so where things stood as the shutter opened will do for the whole frame.
        if (trace && aged && (!shades || other || !world.tree || worldCount != count || view[19*4+2] < .5f)) {
            buildWorld(cmd, order, casts, count, shades);
            aged = false;
        }
        built = trace;
        grounded = (trace && !(flags & Trace) ? lamplit : 0) | (trace && pictures ? among : 0) | (trace && glass ? glazed | (passing.empty() ? 0 : beyond) : 0) | (trace && copies ? listed : 0) | (trace && wet && (flags & Trace || sharp || (coated && wet > 1)) ? glossed : 0);
        added = flags & Trace || rays ? grounded : 0;
        objects.lastUse = world.lastUse = serial;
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
                    [e setDepthStencilState:depthWrite];
                    [e setVertexBuffer:from offset:0 atIndex:1];
                    [e setVertexBytes:&level length:sizeof(level) atIndex:5];
                    drawRuns(e, casting, MTLRenderStageVertex, nullptr, 0, within, uint8_t(1u << level));
                }
                [e endEncoding];
            }
        }
        if (reflected) {
            if (!mirror) {
                // Film settles the jagged edges of a reflection over its samples,
                // so it can afford every pixel. Single frames stay at half size.
                const NSUInteger shrink = flags & Accumulate ? 1 : 2;
                NSUInteger mw = MAX(1ul, width / shrink), mh = MAX(1ul, height / shrink);
                mirrorSky = samples == 1 ? sky : pipeline(@"coreBackground", @"coreSky", colorFormat, 1);
                mirrorDepth = texture(depthFormat, mw, mh, 1, true);
                mirror = texture(colorFormat, mw, mh);
            }
            drawView(cmd, reflected, true);
        }
        drawView(cmd, view, false);

        Texture result = color;
        if (filter) {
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
        if (view[22*4+1] > 0) drawAir(cmd, view, result);
        if (integrate) {
            auto acc = [cmd computeCommandEncoder];
            check(acc, "Could not encode shutter integration");
            [acc setComputePipelineState:integrate];
            [acc setTexture:result atIndex:0];
            [acc setTexture:average atIndex:1];
            [acc setBuffer:viewed(view) offset:0 atIndex:1];
            [acc dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [acc endEncoding];
            result = average;
            // Do not run scaling, grading or readback until the last sample.
            if (output < 0) {
                slot.held = false;
                submit(cmd);
                posed = true;
                return;
            }
        }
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
        if (highlights && view[20*4]>0.f) {
            auto bright = [cmd computeCommandEncoder];
            check(bright, "Could not encode highlight separation");
            [bright setComputePipelineState:highlights];
            [bright setTexture:result atIndex:0];
            [bright setTexture:glow atIndex:1];
            [bright dispatchThreads:MTLSizeMake(glow.width,glow.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [bright endEncoding];
            auto blur = [cmd blitCommandEncoder];
            check(blur, "Could not encode highlight pyramid");
            [blur generateMipmapsForTexture:glow];
            [blur endEncoding];
        }
        auto compute = [cmd computeCommandEncoder];
        check(compute, "Could not encode RGB output");
        [compute setComputePipelineState:pack];
        [compute setTexture:result atIndex:0];
        [compute setTexture:glow ?: dummy atIndex:1];
        float finalView[viewBytes / sizeof(float)];
        std::memcpy(finalView, view, viewBytes);
        finalView[17*4] = float(outWidth);
        finalView[17*4+1] = float(outHeight);
        finalView[16*4+3] = view[20*4+2]; // POST runs once at the nominal timestamp.
        [compute setBuffer:viewed(finalView) offset:0 atIndex:1];
        auto &target = readback[output];
        if (!target) target = [device newBufferWithLength:outWidth * outHeight * 3 options:MTLResourceStorageModeShared];
        check(target, "Could not allocate RGB readback buffer");
        [compute setBuffer:target offset:0 atIndex:0];
        const NSUInteger block = flags & PQ ? 2 : 1;
        [compute dispatchThreads:MTLSizeMake(outWidth/block, outHeight/block, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [compute endEncoding];
        slot.held = false;
        submit(cmd);
        pending[output] = cmd;
        posed = true;
    }
};

} // namespace

extern "C" void *ashen_core_create(unsigned w, unsigned h, unsigned shadow, unsigned samples,
                                   const char *source, char *name, size_t length,
                                   unsigned ow, unsigned oh, unsigned options) {
    @autoreleasepool {
        try {
            auto renderer = std::make_unique<CoreRenderer>(w, h, shadow, samples, source, ow, oh, options);
            std::snprintf(name, length, "%s", renderer->device.name.UTF8String);
            return renderer.release();
        } catch (const std::exception &e) {
            std::snprintf(name, length, "%s", e.what());
            return nullptr;
        }
    }
}

// Keep a mesh on the GPU. Points and normals are packed float3 in its own
// coordinates, detail holds 0, 1, 3 or 6 extra floats per vertex. With indices,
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

extern "C" void *ashen_mesh_pose(void *handle, void *rest, const float *bones, size_t count, char *error, size_t length) {
    @autoreleasepool {
        try {
            return static_cast<CoreRenderer *>(handle)->poseMesh(static_cast<Mesh *>(rest), bones, count);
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
    for (size_t k = 0; k < objects; ++k, turns += 9, result += 6) {
        const float *source = points[k], *m = turns;
        const simd_float3 x = {m[0], m[3], m[6]}, y = {m[1], m[4], m[7]}, z = {m[2], m[5], m[8]};
        simd_float3 low[8], high[8];
        for (int j = 0; j < 8; ++j) { low[j] = INFINITY; high[j] = -INFINITY; }
        spread(counts[k], 65536, [&](size_t part, size_t a, size_t b) {
            simd_float3 lo = INFINITY, hi = -INFINITY;
            for (size_t i = a; i < b; ++i) {
                const simd_float3 p = x*source[3*i] + y*source[3*i+1] + z*source[3*i+2];
                lo = simd_min(lo, p);
                hi = simd_max(hi, p);
            }
            low[part] = lo;
            high[part] = hi;
        });
        for (int j = 1; j < 8; ++j) {
            low[0] = simd_min(low[0], low[j]);
            high[0] = simd_max(high[0], high[j]);
        }
        for (int j = 0; j < 3; ++j) { result[j] = low[0][j]; result[j+3] = high[0][j]; }
    }
}

// Draw one sample without waiting. The last sample of a frame names an output
// from 0 to 2, which stays reserved until ashen_core_read collects it.
extern "C" int ashen_core_draw(void *handle, const float *records, void *const *meshes, const uint8_t *casts,
                              size_t count, const float *view, const float *reflected,
                              int output, const float *closing, void *const *closingMeshes, const uint8_t *within,
                              char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->draw(records, reinterpret_cast<Mesh *const *>(meshes), casts,
                                                      count, view, reflected, output, closing,
                                                      reinterpret_cast<Mesh *const *>(closingMeshes), within);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" int ashen_core_read(void *handle, unsigned output, unsigned char *rgb, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->read(output, rgb);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void ashen_core_close(void *handle) {
    @autoreleasepool { delete static_cast<CoreRenderer *>(handle); }
}

extern "C" unsigned ashen_core_features(char *name, size_t capacity) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 0;
        std::snprintf(name, capacity, "%s", device.name.UTF8String);
        NSDictionary *spec = @{
            (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
        };
        CFDictionaryRef props = nullptr;
        OSStatus status = VTCopySupportedPropertyDictionaryForEncoder(
            1920, 1080, kCMVideoCodecType_HEVC, (__bridge CFDictionaryRef)spec, nullptr, &props);
        if (props) CFRelease(props);
        return (device.supportsRaytracingFromRender ? 1u : 0u) |
               ([MTLFXSpatialScalerDescriptor supportsDevice:device] ? 2u : 0u) |
               (status == noErr ? 4u : 0u);
    }
}

extern "C" void ashen_core_stats(void *handle, unsigned *stats) {
    auto core = static_cast<CoreRenderer *>(handle);
    stats[0] = core->builds;
    stats[1] = core->tracedFrames;
}
