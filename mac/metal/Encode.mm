// Hardware video export from PNGs, RGB8, RGB16 or native 10-bit bi-planar frames.
#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

using RenderFrame = const unsigned char *(*)(int);
namespace {
// Keep a small working set even when exporting a long take. PNG decoding is
// independent, but only the caller thread submits frames to the video writer.
constexpr int batchSize = 4;
struct Batch {
    CVPixelBufferRef pixels[batchSize] = {};
    bool decoded[batchSize] = {};
    ~Batch() {
        for (auto p : pixels) if (p) CVPixelBufferRelease(p);
    }
};

// The encoder takes frames in order. Within a frame each band owns separate rows.
// Keep small conversions local and leave the concurrency of larger ones to Dispatch.
template<class Body> bool bands(size_t rows, size_t bytesPerRow, const Body &body) {
    constexpr size_t grain = 1 << 20;
    const size_t parts = std::min(rows, (rows*bytesPerRow+grain-1)/grain);
    if (parts < 2) return body(0, rows);
    std::atomic<bool> ok{true};
    auto result = &ok;
    const Body *work = &body;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t first = rows*i/parts;
        if (!(*work)(first, rows*(i+1)/parts-first)) result->store(false);
    });
    return ok.load();
}

NSURL *fileURL(const char *path) {
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
}

bool drawPNG(const char *path, CVPixelBufferRef pixel) {
    // Provide a complete immutable buffer and force decoding before the
    // image source is released. A URL-backed source may defer PNG reads.
    NSData *data = [NSData dataWithContentsOfURL:fileURL(path) options:NSDataReadingMappedIfSafe error:nil];
    if (!data) return false;
    auto src = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    if (!src) return false;
    const auto type = CGImageSourceGetType(src);
    const bool png = type && CFEqual(type, CFSTR("public.png")) && CGImageSourceGetCount(src) == 1;
    NSDictionary *options = @{(__bridge NSString *)kCGImageSourceShouldCacheImmediately: @YES};
    auto image = png ? CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)options) : nullptr;
    const size_t width = CVPixelBufferGetWidth(pixel), height = CVPixelBufferGetHeight(pixel);
    bool ok = false;
    if (image && CGImageGetWidth(image) == width && CGImageGetHeight(image) == height &&
        CVPixelBufferLockBaseAddress(pixel, 0) == kCVReturnSuccess) {
        auto rgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        const auto format = CGBitmapInfo(uint32_t(kCGImageByteOrder32Little) |
                                         uint32_t(kCGImageAlphaNoneSkipFirst));
        auto ctx = CGBitmapContextCreate(CVPixelBufferGetBaseAddress(pixel), width, height, 8,
                                         CVPixelBufferGetBytesPerRow(pixel), rgb, format);
        CGColorSpaceRelease(rgb);
        if (ctx) {
            CGContextSetBlendMode(ctx, kCGBlendModeCopy);
            CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
            CGContextRelease(ctx);
            ok = CGImageSourceGetStatus(src) == kCGImageStatusComplete &&
                 CGImageSourceGetStatusAtIndex(src, 0) == kCGImageStatusComplete;
        }
        CVPixelBufferUnlockBaseAddress(pixel, 0);
    }
    if (!ok) std::fprintf(stderr, "PNG %s: type=%d, dimensions=%zu x %zu, status=%d, image=%d\n",
                           path, png, image ? CGImageGetWidth(image) : 0, image ? CGImageGetHeight(image) : 0,
                           int(CGImageSourceGetStatus(src)),int(CGImageSourceGetStatusAtIndex(src,0)));
    if (image) CGImageRelease(image);
    CFRelease(src);
    return ok;
}

NSString *encode(AVAssetWriter *writer, const char *const *paths, int count, int fps,
                 int width, int height, AVVideoCodecType proRes, bool hdr, bool hevc, RenderFrame render) {
    // About 26 Mbps at 1080p30 and 52 Mbps at 1080p60. Preserve fine, fast-moving detail.
    const auto rate = std::clamp(14LL * width * height * fps / 33, 2000000LL, 150000000LL);
    NSDictionary *settings = @{
        AVVideoCodecKey: AVVideoCodecTypeH264,
        AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
        AVVideoEncoderSpecificationKey: @{
            (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
        },
        AVVideoColorPropertiesKey: @{
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
        },
        AVVideoCompressionPropertiesKey: @{
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            AVVideoAverageBitRateKey: @(rate),
            AVVideoExpectedSourceFrameRateKey: @(fps),
            AVVideoMaxKeyFrameIntervalKey: @(fps * 2),
            AVVideoAllowFrameReorderingKey: @NO
        }
    };
    if (proRes) {
        settings = @{
            AVVideoCodecKey: proRes,
            AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
            // High-depth ProRes takes its colour tags from the buffer, without writer colour matching.
            // Not every chip has an engine for ProRes. Without one the system encodes it on the processor cores.
            AVVideoEncoderSpecificationKey: @{(__bridge NSString *)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES}
        };
    }
    if (hevc) {
        // The same picture as H.264 in about 60% of the space.
        NSMutableDictionary *smaller = [settings[AVVideoCompressionPropertiesKey] mutableCopy];
        smaller[AVVideoProfileLevelKey] = (__bridge NSString *)kVTProfileLevel_HEVC_Main_AutoLevel;
        smaller[AVVideoAverageBitRateKey] = @(rate * 3 / 5);
        NSMutableDictionary *changed = [settings mutableCopy];
        changed[AVVideoCodecKey] = AVVideoCodecTypeHEVC;
        changed[AVVideoCompressionPropertiesKey] = smaller;
        settings = changed;
    }
    if (hdr) {
        settings = @{
            AVVideoCodecKey: AVVideoCodecTypeHEVC,
            AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
            AVVideoEncoderSpecificationKey: settings[AVVideoEncoderSpecificationKey],
            AVVideoColorPropertiesKey: @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_SMPTE_ST_2084_PQ,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020
            },
            AVVideoCompressionPropertiesKey: @{
                AVVideoProfileLevelKey: (__bridge NSString *)kVTProfileLevel_HEVC_Main10_AutoLevel,
                AVVideoAverageBitRateKey: @(rate),
                AVVideoExpectedSourceFrameRateKey: @(fps),
                AVVideoMaxKeyFrameIntervalKey: @(fps*2),
                AVVideoAllowFrameReorderingKey: @NO
            }
        };
    }
    if (![writer canApplyOutputSettings:settings forMediaType:AVMediaTypeVideo])
        return @"The requested hardware encoder does not support this output format.";
    auto input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                 outputSettings:settings];
    input.expectsMediaDataInRealTime = NO;
    input.mediaTimeScale = 90000;
    const OSType format = hdr ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange :
                          proRes ? kCVPixelFormatType_64ARGB : kCVPixelFormatType_32BGRA;
    NSDictionary *attributes = @{
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(format),
        (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
        (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (__bridge NSString *)kCVPixelBufferCGBitmapContextCompatibilityKey: @(!hdr && !proRes)
    };
    auto adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:attributes];
    if (![writer canAddInput:input]) return @"Cannot attach video track.";
    [writer addInput:input];
    writer.shouldOptimizeForNetworkUse = YES;
    if (![writer startWriting]) return writer.error.description ?: @"Could not start the video writer.";
    [writer startSessionAtSourceTime:kCMTimeZero];
    // Keep a stable input pool. AVFoundation may renegotiate its own pool
    // as the hardware encoder starts accepting compressed frames.
    struct Pool {
        CVPixelBufferPoolRef value = nullptr;
        ~Pool() { if (value) CVPixelBufferPoolRelease(value); }
    } pool;
    if (CVPixelBufferPoolCreate(nullptr, nullptr, (__bridge CFDictionaryRef)attributes,
                                &pool.value) != kCVReturnSuccess)
        return @"Could not create a video input pool.";

    // Only PNGs decode in parallel. A stream fills one buffer at a time and
    // the writer retains submitted buffers for as long as it needs them.
    const int batchCount = render ? 1 : batchSize;
    for (int first = 0; first < count; first += batchCount) {
        @autoreleasepool {
            Batch batch;
            const int n = std::min(batchCount, count - first);
            for (int j = 0; j < n; ++j) {
                if (CVPixelBufferPoolCreatePixelBuffer(nullptr, pool.value, &batch.pixels[j]) != kCVReturnSuccess)
                    return @"Could not allocate a video pixel buffer.";
            }
            if (!render) {
                Batch *b = &batch;
                dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
                    @autoreleasepool {
                        b->decoded[j] = drawPNG(paths[first+j], b->pixels[j]);
                    }
                });
            }
            for (int j = 0; j < n; ++j) {
                if (render) {
                    const auto *rgb = render(first+j);
                    if (!rgb) return @"The scene did not produce a frame.";
                    auto pixel = batch.pixels[j];
                    if (CVPixelBufferLockBaseAddress(pixel, 0) != kCVReturnSuccess)
                        return @"Could not lock a video buffer.";
                    bool converted = true;
                    if (hdr) {
                        converted = CVPixelBufferGetPlaneCount(pixel) == 2 &&
                            CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
                        const size_t row = size_t(width)*2;
                        for (size_t plane=0; converted && plane<2; ++plane) {
                            const size_t stride = CVPixelBufferGetBytesPerRowOfPlane(pixel, plane);
                            const size_t rows = size_t(height) >> plane;
                            auto dst = static_cast<unsigned char *>(CVPixelBufferGetBaseAddressOfPlane(pixel, plane));
                            converted = dst && stride>=row && CVPixelBufferGetHeightOfPlane(pixel,plane)==rows;
                            if (!converted) break;
                            const auto src = rgb;
                            converted = bands(rows, row, [=](size_t first, size_t count) {
                                if (stride == row) std::memcpy(dst+first*row, src+first*row, count*row);
                                else for (size_t y=first; y<first+count; ++y)
                                    std::memcpy(dst+y*stride, src+y*row, row);
                                return true;
                            });
                            rgb += row*rows;
                        }
                        CVBufferSetAttachment(pixel,kCVImageBufferColorPrimariesKey,
                            kCVImageBufferColorPrimaries_ITU_R_2020,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferTransferFunctionKey,
                            kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferYCbCrMatrixKey,
                            kCVImageBufferYCbCrMatrix_ITU_R_2020,kCVAttachmentMode_ShouldPropagate);
                    } else if (proRes) {
                        // b64a stores full-range ARGB in big-endian words.
                        const size_t stride = CVPixelBufferGetBytesPerRow(pixel);
                        auto base = static_cast<unsigned char *>(CVPixelBufferGetBaseAddress(pixel));
                        converted = base && stride >= size_t(width)*8 && CVPixelBufferGetPixelFormatType(pixel) == format &&
                            bands(height, stride, [=](size_t first, size_t count) {
                                for (size_t y=first; y<first+count; ++y) {
                                    auto src = reinterpret_cast<const uint16_t *>(rgb) + y*width*3;
                                    auto dst = reinterpret_cast<uint16_t *>(base+y*stride);
                                    for (int x=0; x<width; ++x) {
                                        *dst++ = 65535;
                                        *dst++ = CFSwapInt16HostToBig(*src++);
                                        *dst++ = CFSwapInt16HostToBig(*src++);
                                        *dst++ = CFSwapInt16HostToBig(*src++);
                                    }
                                }
                                return true;
                            });
                        CVBufferSetAttachment(pixel,kCVImageBufferColorPrimariesKey,
                            kCVImageBufferColorPrimaries_ITU_R_709_2,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferTransferFunctionKey,
                            kCVImageBufferTransferFunction_ITU_R_709_2,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferYCbCrMatrixKey,
                            kCVImageBufferYCbCrMatrix_ITU_R_709_2,kCVAttachmentMode_ShouldPropagate);
                    } else {
                        const size_t row = size_t(width)*3, stride = CVPixelBufferGetBytesPerRow(pixel);
                        auto base = static_cast<unsigned char *>(CVPixelBufferGetBaseAddress(pixel));
                        converted = base && stride >= size_t(width)*4 && bands(height, stride, [=](size_t first, size_t count) {
                            vImage_Buffer src = {const_cast<unsigned char *>(rgb+first*row), count, vImagePixelCount(width), row};
                            vImage_Buffer dst = {base+first*stride, count, vImagePixelCount(width), stride};
                            return vImageConvert_RGB888toBGRA8888(&src, nullptr, 255, &dst, false, kvImageDoNotTile) == kvImageNoError;
                        });
                    }
                    CVPixelBufferUnlockBaseAddress(pixel, 0);
                    if (!converted) return @"Unexpected video buffer format or conversion failure.";
                } else if (!batch.decoded[j]) {
                    return [NSString stringWithFormat:@"Cannot decode %s at %d×%d.", paths[first+j], width, height];
                }
                // Every program on the Mac shares one encoder. Another export can hold it for minutes, and that
                // must not cost anyone a long render. A real failure shows in the writer's status at once.
                const auto deadline = NSProcessInfo.processInfo.systemUptime + 900;
                while (!input.readyForMoreMediaData) {
                    if (writer.status != AVAssetWriterStatusWriting)
                        return writer.error.description ?: @"video writer stopped receiving frames.";
                    if (NSProcessInfo.processInfo.systemUptime > deadline)
                        return @"The hardware encoder took no frame for 15 minutes. Another export may be holding it. Let that finish, then render again.";
                    [NSThread sleepForTimeInterval:0.001];
                }
                // Exact rational times, including the final frame's end time.
                if (![adaptor appendPixelBuffer:batch.pixels[j] withPresentationTime:CMTimeMake(first+j, fps)])
                    return writer.error.description ?: @"Could not submit a video frame.";
            }
        }
    }
    [writer endSessionAtSourceTime:CMTimeMake(count, fps)];
    [input markAsFinished];
    return nil;
}
} // namespace

int writeMovie(const char *, char *, size_t, NSString *(^)(AVAssetWriter *), dispatch_time_t = 0);

static int frames(const char *output, const char *const *paths, int count, int fps,
                  int width, int height, char *error, size_t capacity, RenderFrame render, bool hdr, bool hevc = false,
                  AVVideoCodecType proRes = nil) {
    return writeMovie(output, error, capacity, ^(AVAssetWriter *writer) {
        return encode(writer, paths, count, fps, width, height, proRes, hdr, hevc, render);
    });
}

extern "C" int ashen_video_prores(const char *output, const char *const *paths, int count, int fps,
                                  int width, int height, char *error, size_t capacity, RenderFrame render, int full) {
    return frames(output, paths, count, fps, width, height, error, capacity, render, false, false,
                  full ? AVVideoCodecTypeAppleProRes4444 : AVVideoCodecTypeAppleProRes422);
}

extern "C" int ashen_video_hdr(const char *output, const char *const *paths, int count, int fps,
                               int width, int height, char *error, size_t capacity, RenderFrame render) {
    return frames(output, paths, count, fps, width, height, error, capacity, render, true);
}

extern "C" int ashen_video_hevc(const char *output, const char *const *paths, int count, int fps,
                                int width, int height, char *error, size_t capacity, RenderFrame render) {
    return frames(output, paths, count, fps, width, height, error, capacity, render, false, true);
}

extern "C" int ashen_video_stream(const char *output, const char *const *paths, int count, int fps,
                                  int width, int height, char *error, size_t capacity, RenderFrame render) {
    return frames(output, paths, count, fps, width, height, error, capacity, render, false);
}

extern "C" int ashen_video_movie(const char *output, const char *const *paths, int count, int fps,
                                 int width, int height, char *error, size_t capacity) {
    return ashen_video_stream(output, paths, count, fps, width, height, error, capacity, nullptr);
}
