#include "Fall.h"
#include <cstdio>
#include <cstring>
#include <unistd.h>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif
typedef void (*Step)(float4*,const int4*,const float4*,const int4*,int*,const float4*,const int*,const float4*,float4*,const float4*,const int4*,int);

// plan has two rows for each stretch of time: from key, to key, steps, where to keep the end from one, and the last row of tick.
// air has the first and the last row of load for each stretch. squares are the ends of four lists of squares of the weave. No
// two in one list share a point. The first two lists have every thread once.
// The chip gets one stretch at a time and has room for others in between.
extern "C" int ashen_fall(const char *source, void **p, const long *bytes, const float4 *load, const int4 *plan, const float4 *air, int stretches,
                          const int *squares, int seams) {
    int n=load[3][0];
    float4 now[]={air[0],load[1],load[2],load[3],air[1],load[4]};
    const char *names[]={"fall","pull","sew","keep"};
#ifdef __OBJC__
    @autoreleasepool {
    static id<MTLDevice> gpu=source ? MTLCreateSystemDefaultDevice() : nil;
    static id<MTLCommandQueue> queue=[gpu newCommandQueue];
    static id<MTLComputePipelineState> pipes[4];
    if (queue && !pipes[3]) {
        NSError *error=nil;
        auto lib=[gpu newLibraryWithSource:@(source) options:nil error:&error];
        for (int k=0;k<4 && lib;++k) pipes[k]=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@(names[k])] error:&error];
        if (!pipes[3]) fprintf(stderr,"Cloth on CPU. %s\n",error.localizedDescription.UTF8String);
    }
    id<MTLBuffer> buffer[9];
    bool chip=pipes[3]!=nil;
    for (int k=0;k<9 && chip;++k) {
        // The body and the places are large and only read, and have pages of their own. The chip reads them where they lie.
        long page=getpagesize();
        if (k==5 || k==7) buffer[k]=[gpu newBufferWithBytesNoCopy:p[k] length:(bytes[k]+page-1)/page*page options:MTLResourceStorageModeShared deallocator:nil];
        else if ((buffer[k]=[gpu newBufferWithLength:max(16l,bytes[k]) options:MTLResourceStorageModeShared])) memcpy(buffer[k].contents,p[k],bytes[k]);
        chip=chip && buffer[k];
    }
#else
    bool chip=false;
#endif
    Step works[]={fall,pull,sew,keep};
    // macOS may stop work on the chip, whoever was at fault. What comes after it is worth nothing then, so all is done again.
    for (int tries=3;;) {
    int step=0;
#ifdef __OBJC__
    // Some stretches wait ahead, so the chip never does, and no more, for each takes memory.
    id<MTLCommandBuffer> sent[2]={};
    NSError *stopped=nil;
    auto done=[&](int k) { [sent[k] waitUntilCompleted]; if (sent[k].error && !stopped) stopped=sent[k].error; sent[k]=nil; };
#endif
    for (int s=0;s<stretches;++s) {
#ifdef __OBJC__
        @autoreleasepool {
        done(s%2);
        if (stopped) break;
#endif
        now[0]=air[2*s]; now[4]=air[2*s+1];
#ifdef __OBJC__
        id<MTLCommandBuffer> cmd=chip ? [queue commandBuffer] : nil;
        auto enc=[cmd computeCommandEncoder];
        for (int k=0;k<9;++k) [enc setBuffer:buffer[k] offset:0 atIndex:k];
        [enc setBytes:now length:sizeof now atIndex:9];
#endif
        const int4 &go=plan[2*s];
        for (int j=1;j<=go[2];++j,++step) {
            int4 tick[]={{n*(step%2),n*((step+1)%2),0,step},{go[0],go[1],j,go[2]},plan[2*s+1]};
            auto run=[&](int k,int count,int first,int what) {
                if (!count) return;
                tick[0][2]=first; tick[0][3]=what;
#ifdef __OBJC__
                if (chip) {
                    [enc setComputePipelineState:pipes[k]];
                    [enc setBytes:tick length:sizeof tick atIndex:10];
                    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    return;
                }
#endif
                for (int i=0;i<count;++i) works[k]((float4*)p[0],(int4*)p[1],(float4*)p[2],(int4*)p[3],(int*)p[4],(float4*)p[5],
                                                    (int*)p[6],(float4*)p[7],(float4*)p[8],now,tick,i);
            };
            run(0,n,0,step);
            // Threads pull after the skin has pushed, for in the crook of a knee it pushes from both sides. They always pull in the
            // same order, or cloth never comes to rest. The slants of one half of the squares take turns with the others.
            auto pull=[&](int k,int what) { run(1,squares[k+1]-squares[k],squares[k],what); };
            if (step%2) pull(2,1), pull(3,1);
            for (int k : {1,0}) pull(k,step%2 ? 2 : 3);
            // A seam has the last word, so its two sides have one place and one speed.
            run(2,seams,0,0);
            if (j==go[2] && go[3]) run(3,n,go[3]-1,0);
        }
#ifdef __OBJC__
        if (chip) {
            [enc endEncoding]; [cmd commit]; sent[s%2]=cmd;
        }
        }
#endif
    }
#ifdef __OBJC__
    done(0), done(1);
    if (stopped) {
        chip=--tries>0;
        fprintf(stderr,"Cloth again%s. %s\n",chip ? "" : " on CPU",stopped.localizedDescription.UTF8String);
        for (int k : {0,4,8}) if (chip) memcpy(buffer[k].contents,p[k],bytes[k]);
        continue;
    }
    if (chip) for (int k : {0,4,8}) memcpy(p[k],buffer[k].contents,bytes[k]);
#endif
    return chip;
    }
#ifdef __OBJC__
    }
#endif
}
