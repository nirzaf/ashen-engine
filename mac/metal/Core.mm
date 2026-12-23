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
#include <utility>
#include <vector>

namespace {

constexpr NSUInteger viewBytes = (3 * 16 + 11 * 4 + 16 * 12) * sizeof(float);
enum Features : unsigned { Trace = 1, Bounce = 2, Linear = 4, PQ = 8, Film = 16, Accumulate = 32 };
constexpr MTLPixelFormat depthFormat = MTLPixelFormatDepth32Float;
constexpr MTLPixelFormat slopeFormat = MTLPixelFormatRG16Float;
using Texture = id<MTLTexture>;
using Pipeline = id<MTLRenderPipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLRenderCommandEncoder>;
using Buffer = id<MTLBuffer>;

void check(id object, const char *what, NSError *error = nil) {
    if (!object) throw std::runtime_error(error ? error.localizedDescription.UTF8String : what);
}

// Layout shared with CoreObject in Core.metal. The host writes the first 32
// floats and the renderer fills in the mesh addresses.
struct Object {
    float place[12], turn[12], albedo[4], finish[4];
    uint64_t points, normals, surface, smoke, corners, later;
};
static_assert(sizeof(Object) == 176);
constexpr NSUInteger rowBytes = 3 * sizeof(float);
constexpr NSUInteger bindBytes = 28, boneBytes = 32 * sizeof(float); // CoreBind and CoreBone in Core.metal

// Buffers outlive the mesh that filled them. A mesh rebuilt for each pose
// takes back the memory of an earlier pose once the GPU has finished with it.
struct Storage {
    Buffer data;
    id<MTLAccelerationStructure> tree;
    uint64_t lastUse = 0;
};

struct Mesh {
    Storage memory;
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
    NSUInteger boneOffset = 0;
    bool fresh = false;       // still to be bent
    const Mesh &shared() const { return rest ? *rest : *this; }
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
    id<MTLComputePipelineState> pack, bend, faces, facing;
    Buffer around;            // room for the same of a bent mesh
    Pipeline caster, sky, mirrorSky;
    // Surface pipelines by kind, for the camera and for its reflection.
    std::unordered_map<int, Pipeline> surfaces[2];
    std::unordered_map<int, Pipeline> hidden[2]; // only the depth of living surfaces, for the same two
    bool tagged; // the shot's hooks can read the tag
    Texture shadow, slopes, color, depth, msaa, mirror, mirrorDepth, dummy;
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
    id<MTLComputePipelineState> filter, integrate, highlights;
    Texture average, glow;
    unsigned builds = 0, tracedFrames = 0;
    std::unordered_map<Mesh *, std::unique_ptr<Mesh>> meshes;
    std::vector<Storage> spare;
    // The pose on the GPU. Its shadow map and ray structure stay valid until
    // an object, a mesh or the light moves.
    struct Run { NSUInteger first, count; const Mesh *mesh; int kind; };
    std::vector<Object> pose;
    std::vector<Mesh *> live;   // every mesh this pose reads, both ends of the shutter
    std::vector<uint64_t> cast; // mesh names in draw order, with the shadow and ray flags
    std::vector<float> traced;  // where everything stood that rays can meet
    std::vector<Run> drawn, casting;
    std::vector<id<MTLResource>> vertexMemory;
    Storage objects, world;
    float sunMatrix[16];
    bool posed = false;
    NSUInteger worldCount = 0;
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
    int special(const Object &o) const {
        const float tag = o.turn[11];
        return (tagged && tag >= 0 && tag < 64 && tag == std::floor(tag) ? int(tag) : anyTag)
             + (o.smoke || o.finish[2] > 1.5f ? porous : 0)
             + (o.finish[2] < -8.5f && o.finish[2] > -12.5f ? living*int(-o.finish[2]-7.5f) : 0);
    }

    id<MTLLibrary> compile(int kind = anyTag) {
        auto options = [MTLCompileOptions new];
        NSMutableDictionary *macros = [@{
            @"ASHEN_RT": @((flags & Trace) != 0 ? 1 : 0), @"ASHEN_GI": @((flags & Bounce) != 0 ? 1 : 0),
            @"ASHEN_LINEAR": @((flags & Linear) != 0 ? 1 : 0), @"ASHEN_PQ": @((flags & PQ) != 0 ? 1 : 0),
            @"ASHEN_FILM": @((flags & Film) != 0 ? 1 : 0)
        } mutableCopy];
        if ((kind & 127) != anyTag) macros[@"ASHEN_TAG"] = @(kind & 127);
        macros[@"ASHEN_SOLID"] = @(kind & porous ? 0 : 1);
        macros[@"ASHEN_LIFE"] = @(kind/living);
        options.preprocessorMacros = macros;
        options.preserveInvariance = kind/living > 0;
        NSError *error = nil;
        id<MTLLibrary> result = [device newLibraryWithSource:shaders options:options error:&error];
        check(result, "Could not compile Core.metal", error);
        return result;
    }

    Pipeline pipeline(NSString *vertex, NSString *fragment, MTLPixelFormat format, NSUInteger count,
                      int kind = anyTag) {
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.label = kind == anyTag || !fragment ? fragment ?: vertex : [fragment stringByAppendingFormat:@" kind %d", kind];
        id<MTLLibrary> from = kind == anyTag ? library : compile(kind);
        desc.vertexFunction = [from newFunctionWithName:vertex];
        desc.fragmentFunction = fragment ? [from newFunctionWithName:fragment] : nil;
        desc.colorAttachments[0].pixelFormat = format;
        if ((flags & Bounce) && format == colorFormat) {
            desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            if ([fragment isEqualToString:@"coreSky"])
                desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        }
        desc.depthAttachmentPixelFormat = depthFormat;
        desc.rasterSampleCount = count;
        NSError *error = nil;
        Pipeline result = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        check(result, "Could not create Core render pipeline", error);
        return result;
    }

    // Build what this pose needs and has not been drawn before, all at once.
    void buildSurfaces(bool reflected) {
        auto &built = surfaces[reflected];
        std::vector<int> missing;
        for (const auto &run : drawn) {
            const int kind = run.kind | (reflected ? porous : 0);
            if (built.try_emplace(kind).second) missing.push_back(kind);
        }
        std::vector<Pipeline> made(missing.size());
        std::vector<std::string> errors(missing.size());
        const NSUInteger count = reflected ? 1 : samples;
        Pipeline __strong *into = made.data();
        std::string *failed = errors.data();
        const int *kinds = missing.data();
        if (missing.size())
            dispatch_apply(missing.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                try {
                    into[i] = pipeline(@"coreGeometry", @"coreSurface", colorFormat, count, kinds[i]);
                } catch (const std::exception &e) {
                    failed[i] = e.what();
                }
            });
        for (const auto &run : drawn)
            if (const int life = run.kind/living; life && !hidden[reflected][life])
                hidden[reflected][life] = pipeline(@"coreGeometry", nil, colorFormat, count, anyTag + life*living);
        for (size_t i = 0; i < missing.size(); ++i)
            if (made[i]) built[missing[i]] = made[i];
            else built.erase(missing[i]);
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
        shadow = texture(depthFormat, size, size);
        slopes = texture(slopeFormat, size, size);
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
            scaled = texture(colorFormat, ow, oh, 1, false, scaler.outputTextureUsage);
            scaler.inputContentWidth = w; scaler.inputContentHeight = h;
            scaler.outputTexture = scaled;
        }
        color = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage);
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

    // What the bones of a mesh at rest hold, 28 bytes for every vertex.
    void bindMesh(Mesh *rest, const void *bind, bool surface) {
        const NSUInteger bytes = rest->count * bindBytes;
        rest->bind = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(rest->bind, "Geometry upload failed");
        copy(static_cast<char *>(rest->bind.contents), bind, bytes);
        rest->facing = surface && rest->corners ? [device newBufferWithLength:rest->count*rowBytes options:MTLResourceStorageModePrivate] : nil;
        rest->faced = false;
        if (!bend) {
            NSError *error = nil;
            auto kernel = [&](NSString *name) {
                id<MTLComputePipelineState> made = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
                check(made, "Could not create the bone pipeline", error);
                return made;
            };
            bend = kernel(@"coreBend"), faces = kernel(@"coreFaces"), facing = kernel(@"coreFacing");
        }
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
        mesh->boneOffset = (2*rest->count*rowBytes + 255) / 256 * 256;
        mesh->memory = reserve(mesh->boneOffset + count*boneBytes);
        std::memcpy(static_cast<char *>(mesh->memory.data.contents) + mesh->boneOffset, bones, count*boneBytes);
        Mesh *key = mesh.get();
        meshes.emplace(key, std::move(mesh));
        return key;
    }

    void bendMeshes(Command cmd) {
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

    enum Flags : uint8_t { Casts = 1, Untraced = 2 };

    // The build places each mesh itself. Rays then cross one structure in
    // world space, which is faster than entering every object they pass.
    // It stands until something that rays can meet has moved.
    void buildWorld(Command cmd, Mesh *const *order, const uint8_t *casts, NSUInteger count) {
        std::vector<float> now;
        now.reserve(count * 14);
        for (NSUInteger i = 0; i < count; ++i) {
            if (casts[i] & Untraced) continue;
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
        auto list = [NSMutableArray arrayWithCapacity:count];
        recycle(world);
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
            if (casts[i] & Untraced) {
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
        if (!scratch || scratch.length < sizes.buildScratchBufferSize)
            scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 256ul)
                                          options:MTLResourceStorageModePrivate];
        check(world.tree, "Cannot allocate ray tracing structure");
        check(scratch, "Cannot allocate ray tracing scratch memory");
        auto e = [cmd accelerationStructureCommandEncoder];
        check(e, "Cannot start ray tracing structure build");
        [e buildAccelerationStructure:world.tree descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [e endEncoding];
        ++builds;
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
            if (!end) members[i] = 4*m.name + casts[i];
            const uint64_t base = m.memory.data.gpuAddress, block = m.count*rowBytes;
            o.points = base;
            o.normals = base + block;
            const uint64_t shared = m.shared().memory.data.gpuAddress;
            o.surface = m.detail == 6 ? shared + 2*block : 0;
            o.smoke = m.detail == 1 ? shared + 2*block : 0;
            o.corners = m.corners ? shared + m.cornerOffset : 0;
            o.later = 0;
        }
        if (!closing && known && members == cast && pose.size() == count &&
            (!count || !std::memcmp(next.data(), pose.data(), count*sizeof(Object)))) return false;
        pose = std::move(next);
        cast = std::move(members);
        drawn.clear(); casting.clear(); vertexMemory.clear(); live.clear();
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
        for (NSUInteger i = 0; i < count; ++i) {
            extend(drawn, i, special(pose[i]));
            if (casts[i] & Casts) extend(casting, i, anyTag);
        }
        for (NSUInteger i = 0; i < total; ++i) {
            for (Mesh *m = i < count ? order[i] : closingOrder[i-count]; m; m = m->rest) {
                if (m->seen == serial) continue;
                m->seen = serial;
                live.push_back(m);
                vertexMemory.push_back(m->memory.data);
            }
        }
        return true;
    }

    void drawRuns(Encoder e, const std::vector<Run> &runs, MTLRenderStages stages,
                  const std::unordered_map<int, Pipeline> *byKind = nullptr, int add = 0) {
        [e useResources:vertexMemory.data() count:vertexMemory.size() usage:MTLResourceUsageRead stages:stages];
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
        bool alive = false;
        if (byKind)
            for (const auto &run : runs)
                if (const int life = run.kind/living) send(run, hidden[add != 0].at(life)), alive = true;
        for (const auto &run : runs) {
            if (alive) [e setDepthStencilState:run.kind/living ? depthMatch : depthWrite];
            send(run, byKind ? byKind->at(run.kind | add) : nil);
        }
    }

    Encoder begin(Command cmd, Texture target, Texture z, Texture resolve, bool storeDepth) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto attachment = pass.colorAttachments[0];
        attachment.texture = target;
        attachment.loadAction = storeDepth ? MTLLoadActionClear : MTLLoadActionDontCare;
        attachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
        attachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (resolve) attachment.resolveTexture = resolve;
        if ((flags & Bounce) && !storeDepth) {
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

    void drawView(Command cmd, const float *view, bool reflected) {
        buildSurfaces(reflected);
        Encoder e = reflected ? begin(cmd, mirror, mirrorDepth, nil, false) :
                    begin(cmd, samples > 1 ? msaa : color, depth, msaa ? color : nil, false);
        e.label = reflected ? @"Core reflected view" : @"Core camera";
        [e setRenderPipelineState:reflected ? mirrorSky : sky];
        [e setFragmentBytes:view length:viewBytes atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (!drawn.empty()) {
            [e setDepthStencilState:depthWrite];
            if (flags & Trace) {
                [e setFragmentAccelerationStructure:world.tree atBufferIndex:2];
                [e setFragmentBuffer:objects.data offset:0 atIndex:3];
                ++tracedFrames;
            }
            [e setVertexBytes:view length:viewBytes atIndex:1];
            [e setFragmentTexture:shadow atIndex:0];
            [e setFragmentTexture:slopes atIndex:1];
            [e setFragmentTexture:(!reflected && mirror) ? mirror : dummy atIndex:2];
            drawRuns(e, drawn, flags & Trace ? MTLRenderStageVertex | MTLRenderStageFragment : MTLRenderStageVertex,
                     &surfaces[reflected], reflected ? porous : 0);
        }
        [e endEncoding];
    }

    void submit(Command cmd) {
        auto done = finished;
        auto bad = broken;
        auto gate = slots;
        const uint64_t mine = serial;
        [cmd addCompletedHandler:^(Command result) {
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

    void draw(const float *records, Mesh *const *order, const uint8_t *casts, NSUInteger count,
              const float *view, const float *reflected, int output,
              const float *closing, Mesh *const *closingOrder) {
        const bool trace = (flags & Trace) && count;
        Slot slot(slots);
        ++serial;
        const bool known = std::exchange(posed, false); // until this pose is safely encoded
        const bool moved = place(records, order, casts, count, known, closing, closingOrder);
        const bool relit = moved || std::memcmp(sunMatrix, view + 32, sizeof(sunMatrix));
        if (count) for (Mesh *m : live) m->memory.lastUse = serial;
        Command cmd = [queue commandBuffer];
        check(cmd, "No Metal command buffer");
        if (moved && count) bendMeshes(cmd);
        if (trace && moved) buildWorld(cmd, order, casts, count);
        objects.lastUse = world.lastUse = serial;
        if (relit) {
            std::memcpy(sunMatrix, view + 32, sizeof(sunMatrix));
            Encoder e = begin(cmd, slopes, shadow, nil, true);
            e.label = @"Core shadow and caster slope";
            if (!casting.empty()) {
                [e setRenderPipelineState:caster];
                [e setDepthStencilState:depthWrite];
                [e setVertexBytes:view length:viewBytes atIndex:1];
                drawRuns(e, casting, MTLRenderStageVertex);
            }
            [e endEncoding];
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
        if (integrate) {
            auto acc = [cmd computeCommandEncoder];
            check(acc, "Could not encode shutter integration");
            [acc setComputePipelineState:integrate];
            [acc setTexture:result atIndex:0];
            [acc setTexture:average atIndex:1];
            [acc setBytes:view length:viewBytes atIndex:1];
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
        [compute setBytes:finalView length:viewBytes atIndex:1];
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
// coordinates, detail holds 0, 1 or 6 extra floats per vertex. With indices,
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
                              int output, const float *closing, void *const *closingMeshes,
                              char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->draw(records, reinterpret_cast<Mesh *const *>(meshes), casts,
                                                      count, view, reflected, output, closing,
                                                      reinterpret_cast<Mesh *const *>(closingMeshes));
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
