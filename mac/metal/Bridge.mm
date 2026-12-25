// Apple Metal backend for Ashen Reach 0.1.0rc6.
// Adapted from passes.py and ambient.py, Copyright 2026 Nick (Apache-2.0).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Turns.h"
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Tex = id<MTLTexture>;
using Buf = id<MTLBuffer>;
using Draw = id<MTLRenderCommandEncoder>;
using Cmd = id<MTLCommandBuffer>;
using Pipeline = id<MTLRenderPipelineState>;
using Compute = id<MTLComputePipelineState>;
using Depth = id<MTLDepthStencilState>;
constexpr auto Z = MTLPixelFormatDepth32Float;
constexpr auto HDR = MTLPixelFormatRGBA16Float;
constexpr auto RGB = MTLPixelFormatRGBA8Unorm;
constexpr auto None = MTLPixelFormatInvalid;
enum Blend { Opaque, Alpha, Premultiplied };

void require(bool ok, const char *message, NSError *e=nil) {
    if (!ok) throw std::runtime_error(std::string(message) + (e ? ": " + std::string(e.localizedDescription.UTF8String) : ""));
}
thread_local char errorText[4096];
template<class F> bool guarded(F f) {
    @autoreleasepool {
        @try {
            try { f(); return true; }
            catch (const std::exception &e) { snprintf(errorText, sizeof(errorText), "%s", e.what()); }
        } @catch(NSException *e) {
            snprintf(errorText, sizeof(errorText), "%s", e.description.UTF8String);
        }
        return false;
    }
}

struct ShadowCamera { simd_float4x4 light; simd_float4 direction; };
struct Uniforms {
    simd_float4x4 vp, invVP;
    simd_float4 eyeTime;
    simd_float4x4 lightFar, lightNear;
    simd_float4 sunCount, fires[24], screen;
};
struct Plume { simd_float4 source, extra; };
static_assert(sizeof(Uniforms)==172*sizeof(float) && sizeof(ShadowCamera)==20*sizeof(float));

struct Bridge {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    Depth off, write, equalWrite, equalRead, read;
    Pipeline shadow, leaf, world, falls, sky, mist, air, embers, post;
    Compute bake, combine;
    Buf solid, ribbons, ao, sparks, pixels;
    Tex maps[12] = {};
    Tex samples;
    unsigned width, height, count;
    std::string device;
    double lastGPU = 0;

    Bridge(const char *source, unsigned w, unsigned h, unsigned n) : width(w),height(h),count(n) {
        require(w && h && w<=16384 && h<=16384 && (n==1 || n==8), "Unsupported render size");
        gpu = MTLCreateSystemDefaultDevice();
        require(gpu!=nil, "No Metal device");
        device = gpu.name.UTF8String;
        queue = [gpu newCommandQueue];
        require(queue!=nil,"Cannot open Metal queue");
        NSError *err=nil;
        library = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&err];
        require(library!=nil,"Bridge shader compilation",err);
        off = depthState(MTLCompareFunctionAlways,false);
        write = depthState(MTLCompareFunctionLess,true);
        equalWrite = depthState(MTLCompareFunctionLessEqual,true);
        equalRead = depthState(MTLCompareFunctionLessEqual,false);
        read = depthState(MTLCompareFunctionLess,false);
        shadow = pipeline(@"depthVS",nil,None,Z);
        leaf = pipeline(@"leafVS",@"leafFS",None,Z);
        sky = pipeline(@"screenVS",@"skyFS",HDR,Z);
        world = pipeline(@"worldVS",@"worldFS",HDR,Z);
        falls = pipeline(@"worldVS",@"worldFS",HDR,Z,Alpha);
        mist = pipeline(@"screenVS",@"volumeFS",HDR,None,Premultiplied);
        air = pipeline(@"screenVS",@"airFS",HDR,None,Premultiplied);
        embers = pipeline(@"emberVS",@"emberFS",HDR,Z,Premultiplied);
        post = pipeline(@"screenVS",@"postFS",RGB,None);
        bake = compute(@"bakeAO");
        combine = compute(@"resolveRGB");
        maps[4] = target(Z,4096,4096);
        maps[5] = target(Z,3072,3072);
        maps[7] = target(Z,w,h);
        maps[11] = target(HDR,w,h,true);
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:RGB width:w height:h mipmapped:NO];
        desc.textureType=MTLTextureType2DArray;
        desc.arrayLength=n;
        samples=allocate(desc,MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        pixels=buffer(nullptr,size_t(w)*h*3);
    }
    Depth depthState(MTLCompareFunction fn,bool writes) {
        auto d=[MTLDepthStencilDescriptor new];
        d.depthCompareFunction=fn;
        d.depthWriteEnabled=writes;
        return [gpu newDepthStencilStateWithDescriptor:d];
    }
    Pipeline pipeline(NSString *v,NSString *f,MTLPixelFormat color,MTLPixelFormat depth,Blend blend=Opaque) {
        auto d=[MTLRenderPipelineDescriptor new];
        d.vertexFunction=[library newFunctionWithName:v];
        if(f) d.fragmentFunction=[library newFunctionWithName:f];
        d.depthAttachmentPixelFormat=depth;
        auto a=d.colorAttachments[0];
        a.pixelFormat=color;
        if(blend!=Opaque) {
            a.blendingEnabled=YES;
            a.sourceRGBBlendFactor = a.sourceAlphaBlendFactor =
                blend==Alpha ? MTLBlendFactorSourceAlpha : MTLBlendFactorOne;
            a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        NSError *err=nil;
        auto p=[gpu newRenderPipelineStateWithDescriptor:d error:&err];
        require(p!=nil,"Cannot create graphics pipeline",err);
        return p;
    }
    Compute compute(NSString *name) {
        NSError *err=nil;
        auto p=[gpu newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&err];
        require(p!=nil,"Cannot create compute pipeline",err);
        return p;
    }
    Buf buffer(const void *data,size_t length) {
        require(length && length<=gpu.maxBufferLength,"Unsupported Metal buffer length");
        auto b=data ? [gpu newBufferWithBytes:data length:length options:MTLResourceStorageModeShared] :
                      [gpu newBufferWithLength:length options:MTLResourceStorageModeShared];
        require(b!=nil,"Cannot allocate unified memory buffer");
        return b;
    }
    Tex allocate(MTLTextureDescriptor *desc,MTLTextureUsage usage) {
        desc.storageMode=MTLStorageModePrivate;
        desc.usage=usage;
        auto t=[gpu newTextureWithDescriptor:desc];
        require(t!=nil,"Cannot allocate GPU texture");
        return t;
    }
    Tex target(MTLPixelFormat fmt,unsigned w,unsigned h,bool mip=false) {
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:mip];
        return allocate(d,MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    }
    Cmd begin() {
        auto cmd=[queue commandBuffer];
        require(cmd!=nil,"Command queue unavailable");
        return cmd;
    }
    void finish(Cmd cmd) {
        const int turn = ashen::Turns::shared().take();
        [cmd commit];
        [cmd waitUntilCompleted];
        ashen::Turns::shared().give(turn);
        require(cmd.status==MTLCommandBufferStatusCompleted,"Metal command failed",cmd.error);
        lastGPU=cmd.GPUEndTime-cmd.GPUStartTime;
    }
    void upload(unsigned slot,const void *bytes,unsigned w,unsigned h,unsigned layers) {
        require(slot<11 && slot!=4 && slot!=5 && slot!=7 && w && h && layers && bytes,"Invalid texture");
        bool noise=slot==6;
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:noise?MTLPixelFormatR8Unorm:RGB
                                    width:w height:h mipmapped:!noise];
        if (noise) { desc.textureType=MTLTextureType3D; desc.depth=layers; }
        maps[slot]=allocate(desc,MTLTextureUsageShaderRead);
        size_t pitch=w*(noise?1:4);
        Buf src=buffer(bytes,pitch*h*layers);
        Cmd cmd=begin();
        auto copy=[cmd blitCommandEncoder];
        [copy copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:pitch sourceBytesPerImage:pitch*h
                  sourceSize:MTLSizeMake(w,h,layers) toTexture:maps[slot] destinationSlice:0
            destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        if (!noise) [copy generateMipmapsForTexture:maps[slot]];
        [copy endEncoding];
        finish(cmd);
    }
    Draw pass(Cmd cmd,Tex color,Tex depth,bool load=false,unsigned slice=0) {
        auto d=[MTLRenderPassDescriptor renderPassDescriptor];
        if (color) {
            auto a=d.colorAttachments[0];
            a.texture=color;
            a.slice=slice;
            a.loadAction=load ? MTLLoadActionLoad : MTLLoadActionDontCare;
            a.storeAction=MTLStoreActionStore;
        }
        if (depth) {
            d.depthAttachment.texture=depth;
            d.depthAttachment.loadAction=load ? MTLLoadActionLoad : MTLLoadActionClear;
            d.depthAttachment.clearDepth=1.0;
            d.depthAttachment.storeAction=MTLStoreActionStore;
        }
        auto e=[cmd renderCommandEncoderWithDescriptor:d];
        require(e!=nil,"Render pass unavailable");
        return e;
    }
    void triangles(Draw e,Pipeline p,Buf b,unsigned stride) {
        [e setRenderPipelineState:p];
        [e setVertexBuffer:b offset:0 atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:b.length/stride];
    }
    void screen(Draw e,Pipeline p) {
        [e setRenderPipelineState:p];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    void shadowMap(Cmd cmd, Tex dst, Buf casters, Buf leaves, const simd_float4x4 &light) {
        Draw e=pass(cmd,nil,dst);
        [e setDepthStencilState:write];
        [e setVertexBytes:&light length:sizeof(light) atIndex:1];
        triangles(e,shadow,casters,12);
        if(leaves) {
            [e setFragmentTexture:maps[10] atIndex:10];
            triangles(e,leaf,leaves,24);
        }
        [e endEncoding];
    }
    // Twenty orthographic visibility maps, then two directional shadow maps.
    // Bake once, retaining per-vertex visibility on device throughout the flight.
    void prepare(const float *vertices,unsigned nv,const float *water,unsigned nw,
                 const float *depth,unsigned nd,const float *foliage,unsigned nf,
                 const float *points,unsigned np,const ShadowCamera *views) {
        solid=buffer(vertices,size_t(nv)*48);
        ribbons=buffer(water,size_t(nw)*48);
        sparks=buffer(points,size_t(np)*32);
        Buf casters=buffer(depth,size_t(nd)*12), leaves=buffer(foliage,size_t(nf)*24);
        ao=buffer(nullptr,size_t(nv)*8);
        Cmd cmd=begin();
        for(unsigned i=0;i<20;i++){
            shadowMap(cmd,maps[5],casters,nil,views[i].light);
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:bake];
            [e setBuffer:solid offset:0 atIndex:0];
            [e setBytes:views+i length:sizeof(ShadowCamera) atIndex:1];
            [e setBuffer:ao offset:0 atIndex:2];
            [e setTexture:maps[5] atIndex:0];
            [e dispatchThreads:MTLSizeMake(nv,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
        }
        for(unsigned j=0;j<2;j++) shadowMap(cmd,maps[4+j],casters,leaves,views[20+j].light);
        finish(cmd);
    }
    // Bound the ray-march work to the projected support of each plume.
    bool bounds(const Uniforms &u, simd_float4 source, MTLScissorRect &rect) {
        bool mist=source.w<0;
        simd_float3 low=mist ? simd_make_float3(-13,-8,-2) : simd_make_float3(-6,-7,-2);
        simd_float3 high=mist ? simd_make_float3(17,8,12) : simd_make_float3(29,12,49);
        float x0=width,y0=height,x1=0,y1=0;
        int behind=0;
        for (int i=0;i<8;i++) {
            auto p=simd_make_float3(i&1?high.x:low.x,i&2?high.y:low.y,i&4?high.z:low.z);
            auto q=simd_mul(u.vp,simd_make_float4(source.xyz+p*std::abs(source.w),1));
            if (q.w<.14f) { ++behind; continue; }
            float x=(q.x/q.w*.5f+.5f)*width,y=(q.y/q.w*.5f+.5f)*height;
            x0=std::min(x0,x); y0=std::min(y0,y);
            x1=std::max(x1,x); y1=std::max(y1,y);
        }
        if(behind==8) return false;
        if(behind){rect={0,0,width,height};return true;}
        int l=std::max(0,int(floor(x0))-1), b=std::max(0,int(floor(y0))-1);
        int r=std::min(int(width),int(ceil(x1))+1),t=std::min(int(height),int(ceil(y1))+1);
        if(r<=l || t<=b) return false;
        rect={NSUInteger(l),NSUInteger(b),NSUInteger(r-l),NSUInteger(t-b)};
        return true;
    }
    void draw(Cmd cmd,unsigned slice,const Uniforms &u,const Plume *sources,unsigned n) {
        Draw e=pass(cmd,maps[11],maps[7]);
        for(unsigned i=0;i<7;i++) [e setFragmentTexture:maps[i] atIndex:i];
        for(unsigned i=8;i<11;i++) [e setFragmentTexture:maps[i] atIndex:i];
        [e setVertexBytes:&u length:sizeof(u) atIndex:1];
        [e setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [e setDepthStencilState:off];
        screen(e,sky);
        [e setDepthStencilState:equalWrite];
        [e setVertexBuffer:ao offset:0 atIndex:2];
        triangles(e,world,solid,48);
        [e setDepthStencilState:equalRead];
        triangles(e,falls,ribbons,48);
        [e endEncoding];

        e=pass(cmd,maps[11],nil,true);
        [e setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [e setFragmentTexture:maps[6] atIndex:6];
        [e setFragmentTexture:maps[7] atIndex:7];
        [e setRenderPipelineState:mist];
        for(unsigned i=0;i<n;i++){
            MTLScissorRect rect;
            if (!bounds(u,sources[i].source,rect)) continue;
            [e setScissorRect:rect];
            [e setFragmentBytes:sources+i length:sizeof(Plume) atIndex:2];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e setScissorRect:MTLScissorRect{0,0,width,height}];
        screen(e,air);
        [e endEncoding];

        e=pass(cmd,maps[11],maps[7],true);
        [e setDepthStencilState:equalRead];
        [e setRenderPipelineState:embers];
        [e setVertexBuffer:sparks offset:0 atIndex:0];
        [e setVertexBytes:&u length:sizeof(u) atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:sparks.length/32];
        [e endEncoding];

        auto mips=[cmd blitCommandEncoder];
        [mips generateMipmapsForTexture:maps[11]];
        [mips endEncoding];
        e=pass(cmd,samples,nil,false,slice);
        [e setFragmentBytes:&u length:sizeof(u) atIndex:1];
        [e setFragmentTexture:maps[7] atIndex:7];
        [e setFragmentTexture:maps[11] atIndex:11];
        screen(e,post);
        [e endEncoding];
    }
    void frame(const Uniforms *uniforms,const Plume *sources,unsigned n,void *dest) {
        Cmd cmd=begin();
        for(unsigned i=0;i<count;i++) draw(cmd,i,uniforms[i],sources+i*n,n);
        auto e=[cmd computeCommandEncoder];
        [e setComputePipelineState:combine];
        [e setTexture:samples atIndex:0];
        [e setBuffer:pixels offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [e endEncoding];
        finish(cmd);
        memcpy(dest,pixels.contents,pixels.length);
    }
};
} // anonymous namespace

extern "C" {
const char *reachError(){return errorText;}
Bridge *reachCreate(const char *source,unsigned w,unsigned h,unsigned n){
    Bridge *b=nullptr;
    guarded([&]{b=new Bridge(source,w,h,n);});
    return b;
}
const char *reachName(Bridge *b){return b->device.c_str();}
double reachSeconds(Bridge *b){return b->lastGPU;}
void reachDestroy(Bridge *b){@autoreleasepool { delete b; }}
bool reachTexture(Bridge *b,unsigned slot,const void *bytes,unsigned w,unsigned h,unsigned layers) {
    return guarded([&]{b->upload(slot,bytes,w,h,layers);});
}
bool reachPrepare(Bridge *b,const float *v,unsigned nv,const float *w,unsigned nw,const float *d,unsigned nd,
                  const float *l,unsigned nl,const float *p,unsigned np,const ShadowCamera *views){
    return guarded([&]{b->prepare(v,nv,w,nw,d,nd,l,nl,p,np,views);});
}
bool reachFrame(Bridge *b,const Uniforms *uniforms,const Plume *sources,unsigned n,void *out) {
    return guarded([&]{b->frame(uniforms,sources,n,out);});
}
}
