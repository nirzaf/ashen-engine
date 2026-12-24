// Hardware video export from PNGs, RGB8 or native 10-bit bi-planar frames.
#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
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
                 int width, int height, bool proRes, bool hdr, bool hevc, RenderFrame render) {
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
            AVVideoCodecKey: AVVideoCodecTypeAppleProRes422,
            AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
            AVVideoColorPropertiesKey: settings[AVVideoColorPropertiesKey],
            AVVideoEncoderSpecificationKey: settings[AVVideoEncoderSpecificationKey]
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
    NSDictionary *attributes = @{
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(hdr ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange : kCVPixelFormatType_32BGRA),
        (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
        (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (__bridge NSString *)kCVPixelBufferCGBitmapContextCompatibilityKey: @(!hdr)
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

    for (int first = 0; first < count; first += batchSize) {
        @autoreleasepool {
            Batch batch;
            const int n = std::min(batchSize, count - first);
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
                            for (size_t y=0; converted && y<rows; ++y) {
                                std::memcpy(dst + y*stride, rgb, row);
                                rgb += row;
                            }
                        }
                        CVBufferSetAttachment(pixel,kCVImageBufferColorPrimariesKey,
                            kCVImageBufferColorPrimaries_ITU_R_2020,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferTransferFunctionKey,
                            kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,kCVAttachmentMode_ShouldPropagate);
                        CVBufferSetAttachment(pixel,kCVImageBufferYCbCrMatrixKey,
                            kCVImageBufferYCbCrMatrix_ITU_R_2020,kCVAttachmentMode_ShouldPropagate);
                    } else {
                        vImage_Buffer src = {const_cast<unsigned char *>(rgb), vImagePixelCount(height),
                                             vImagePixelCount(width), size_t(width)*3};
                        vImage_Buffer dst = {CVPixelBufferGetBaseAddress(pixel), vImagePixelCount(height),
                                             vImagePixelCount(width), CVPixelBufferGetBytesPerRow(pixel)};
                        auto status = vImageConvert_RGB888toBGRA8888(&src, nullptr, 255, &dst,
                                                                     false, kvImageNoFlags);
                        converted = status == kvImageNoError;
                    }
                    CVPixelBufferUnlockBaseAddress(pixel, 0);
                    if (!converted) return @"Unexpected video buffer format or conversion failure.";
                } else if (!batch.decoded[j]) {
                    return [NSString stringWithFormat:@"Cannot decode %s at %d×%d.", paths[first+j], width, height];
                }
                const auto deadline = NSProcessInfo.processInfo.systemUptime + 30;
                while (!input.readyForMoreMediaData) {
                    if (writer.status != AVAssetWriterStatusWriting)
                        return writer.error.description ?: @"video writer stopped receiving frames.";
                    if (NSProcessInfo.processInfo.systemUptime > deadline)
                        return @"Timed out waiting for the hardware encoder.";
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
    auto finished = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(finished); }];
    if (dispatch_semaphore_wait(finished, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)))
        return @"Timed out finishing the MP4.";
    if (writer.status != AVAssetWriterStatusCompleted)
        return writer.error.description ?: @"The encoder did not complete the MP4.";
    return nil;
}
} // namespace

static int writeMovie(const char *output, const char *const *paths, int count, int fps,
                                 int width, int height, char *error, size_t capacity, RenderFrame render, bool hdr, bool hevc = false) {
    @autoreleasepool {
        const bool proRes = [fileURL(output).pathExtension isEqualToString:@"mov"];
        AVAssetWriter *writer = nil;
        NSString *failure = nil;
        @try {
            NSError *err = nil;
            writer = [[AVAssetWriter alloc] initWithURL:fileURL(output) fileType:(proRes ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4) error:&err];
            failure = writer ? encode(writer, paths, count, fps, width, height, proRes, hdr, hevc, render)
                             : (err.description ?: @"Cannot create the movie file.");
        } @catch (NSException *e) {
            failure = e.description;
        }
        if (!failure) return 0;
        if (writer.status == AVAssetWriterStatusWriting) [writer cancelWriting];
        std::snprintf(error, capacity, "%s", failure.UTF8String);
        return 1;
    }
}

extern "C" int ashen_video_hdr(const char *output, const char *const *paths, int count, int fps,
                               int width, int height, char *error, size_t capacity, RenderFrame render) {
    return writeMovie(output, paths, count, fps, width, height, error, capacity, render, true);
}

extern "C" int ashen_video_hevc(const char *output, const char *const *paths, int count, int fps,
                                int width, int height, char *error, size_t capacity, RenderFrame render) {
    return writeMovie(output, paths, count, fps, width, height, error, capacity, render, false, true);
}

extern "C" int ashen_video_stream(const char *output, const char *const *paths, int count, int fps,
                                  int width, int height, char *error, size_t capacity, RenderFrame render) {
    return writeMovie(output, paths, count, fps, width, height, error, capacity, render, false);
}

extern "C" int ashen_video_movie(const char *output, const char *const *paths, int count, int fps,
                                 int width, int height, char *error, size_t capacity) {
    return ashen_video_stream(output, paths, count, fps, width, height, error, capacity, nullptr);
}
