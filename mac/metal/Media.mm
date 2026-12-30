// Read, join and shrink movies and sound with Apple's own decoders and encoders.
#import <AVFoundation/AVFoundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>
#include <vector>

#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Hands over the next block of interleaved stereo floats at 48 kHz, or null at the end.
using NextSound = const float *(*)(int *);
struct MovieInfo {
    double seconds, fps;
    long long frames;
    int width, height, turn, sound;
    char codec[32];
};

namespace {
int fail(char *error, size_t capacity, NSString *reason) {
    std::snprintf(error, capacity, "%s", (reason ?: @"The file could not be read.").UTF8String);
    return 1;
}

NSString *reason(NSError *error, NSString *otherwise) {
    if (!error) return otherwise;
    return [@[error.localizedDescription, error.localizedFailureReason ?: @""] componentsJoinedByString:@" "];
}

AVURLAsset *open(const char *path) {
    // A movie may name other files as its media. Read only the one we were given.
    return [AVURLAsset URLAssetWithURL:[NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil]
                               options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
                                         AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll)}];
}

AVAssetTrack *track(AVAsset *asset, AVMediaType type) { return [asset tracksWithMediaType:type].firstObject; }

CMFormatDescriptionRef format(AVAssetTrack *t) {
    return (__bridge CMFormatDescriptionRef)t.formatDescriptions.firstObject;
}

// The index of a movie knows its frames. Nothing is decoded to count them.
long long count(AVAssetTrack *video) {
    return 1 + [[video makeSampleCursorAtFirstSampleInDecodeOrder] stepInDecodeOrderByCount:INT32_MAX];
}

// How many of them are on screen during a part of the file.
long long shown(AVAssetTrack *video, CMTimeRange part, long long all) {
    auto left = [&](CMTime from) {
        return [[video makeSampleCursorWithPresentationTimeStamp:from] stepInPresentationOrderByCount:INT32_MAX];
    };
    const auto end = CMTimeSubtract(CMTimeRangeGetEnd(part), CMTimeMake(1, 90000));
    return all < 2 ? all : left(part.start) - left(end) + 1;
}

// How long one frame stays. A movie of a single frame says so only in its length.
CMTime step(AVAssetTrack *video) { return count(video) == 1 ? video.timeRange.duration : video.minFrameDuration; }

// The part of a track that plays: from where in the file, and when it starts. A trimmed movie still holds frames
// from before its first one, and a movie can start late.
CMTimeMapping played(AVAssetTrack *t) {
    CMTimeMapping all{t.timeRange, t.timeRange};
    bool found = false;
    for (AVAssetTrackSegment *s in t.segments) {
        if (s.empty) continue;
        const auto m = s.timeMapping;
        all.source = found ? CMTimeRangeGetUnion(all.source, m.source) : m.source;
        all.target = found ? CMTimeRangeGetUnion(all.target, m.target) : m.target;
        found = true;
    }
    return all;
}

// A gap before both the picture and the sound is not part of the movie. Its time counts from the first of them.
CMTime gap(AVAsset *asset) {
    auto video = track(asset, AVMediaTypeVideo), sound = track(asset, AVMediaTypeAudio);
    if (!video) return kCMTimeZero;
    const auto start = played(video).target.start;
    return sound ? CMTimeMinimum(start, played(sound).target.start) : start;
}

AVAssetReader *reader(AVAsset *asset, AVAssetReaderTrackOutput *output, CMTime start, NSString *__strong *why,
                      CMTime until = kCMTimeInvalid) {
    NSError *error = nil;
    auto r = [AVAssetReader assetReaderWithAsset:asset error:&error];
    if (r && [r canAddOutput:output]) {
        output.alwaysCopiesSampleData = NO;
        [r addOutput:output];
        // An open-ended range now and then loses the last few milliseconds of compressed sound.
        auto end = CMTimeRangeGetEnd(output.track.timeRange);
        if (CMTIME_IS_NUMERIC(until)) end = CMTimeMinimum(end, until);
        r.timeRange = CMTimeRangeFromTimeToTime(start, end);
        if ([r startReading]) return r;
        error = r.error;
    }
    *why = reason(error, @"This file cannot be decoded.");
    return nil;
}

// How much each source pixel covers each output pixel. Growing blends neighbours.
struct Cover {
    std::vector<int> first;
    std::vector<std::vector<float>> weight;
    Cover(int from, int to, int start, int count) {
        const double step = double(from) / to, half = std::max(step, 1.) / 2;
        for (int i = start; i < start + count; ++i) {
            const double middle = (i + .5) * step, a = middle - half, b = middle + half;
            const int lo = std::max(0, int(std::floor(a + 1e-9))), hi = std::min(from, int(std::ceil(b - 1e-9)));
            std::vector<float> w;
            double sum = 0;
            for (int k = lo; k < hi; ++k) sum += std::min<double>(b, k + 1) - std::max<double>(a, k);
            for (int k = lo; k < hi; ++k) w.push_back((std::min<double>(b, k + 1) - std::max<double>(a, k)) / sum);
            first.push_back(lo);
            weight.push_back(w);
        }
    }
};

struct Frames {
    AVURLAsset *asset;
    AVAssetTrack *video;
    AVAssetReader *reader;
    AVAssetReaderTrackOutput *output;
    CMSampleBufferRef frame = nullptr, later = nullptr;
    double gap;
    bool gray, deep;
    CMSampleBufferRef decode() {
        while (auto sample = [output copyNextSampleBuffer]) {
            if (CMSampleBufferGetImageBuffer(sample)) return sample;
            CFRelease(sample);
        }
        return nullptr;
    }
    void clear() {
        [reader cancelReading];
        if (frame) CFRelease(frame);
        if (later) CFRelease(later);
        frame = later = nullptr;
    }
    ~Frames() { clear(); }
};
} // namespace

extern "C" int ashen_media_info(const char *path, MovieInfo *info, char *error, size_t capacity) {
    @autoreleasepool {
        auto asset = open(path);
        auto video = track(asset, AVMediaTypeVideo), sound = track(asset, AVMediaTypeAudio);
        auto main = video ?: sound;
        if (!main || !format(main)) return fail(error, capacity, nil);
        *info = {};
        info->sound = sound != nil;
        const double before = CMTimeGetSeconds(gap(asset));
        info->seconds = CMTimeGetSeconds(CMTimeRangeGetEnd(main.timeRange)) - before;
        const auto code = CMFormatDescriptionGetMediaSubType(format(main));
        const char letters[5] = {char(code >> 24), char(code >> 16), char(code >> 8), char(code), 0};
        std::snprintf(info->codec, sizeof info->codec, "%s", letters);
        if (!video) return 0;
        info->width = std::lround(video.naturalSize.width);
        info->height = std::lround(video.naturalSize.height);
        const auto t = video.preferredTransform;
        info->turn = (int(std::lround(std::atan2(t.b, t.a) / M_PI_2)) + 4) % 4;
        const auto part = played(video);
        const long long all = count(video);
        info->frames = shown(video, part.source, all);
        const double lasts = CMTimeGetSeconds(part.target.duration), steady = 1 / CMTimeGetSeconds(step(video));
        info->fps = info->frames / lasts;
        if (info->frames < all) {
            // The first and the last frame of a trimmed movie may show for a part of their time.
            if (std::abs(info->frames - lasts * steady) < 2) info->fps = steady;
        } else if (std::abs(steady / info->fps - 1) < .002) {
            info->fps = steady;
            info->seconds = CMTimeGetSeconds(part.target.start) - before + info->frames / steady;
        }
        return 0;
    }
}

extern "C" Frames *ashen_media_open(const char *path, int mode, char *error, size_t capacity) {
    @autoreleasepool {
        auto f = new Frames;
        f->asset = open(path);
        f->video = track(f->asset, AVMediaTypeVideo);
        f->gap = CMTimeGetSeconds(gap(f->asset));
        f->gray = mode == 1;
        f->deep = mode == 2;
        if (f->video) return f;
        delete f;
        fail(error, capacity, @"This file has no picture.");
        return nullptr;
    }
}

extern "C" void ashen_media_close(Frames *f) { @autoreleasepool { delete f; } }

// Start again so that the next frame is the one on screen at `seconds`.
extern "C" int ashen_media_seek(Frames *f, double seconds, char *error, size_t capacity) {
    @autoreleasepool {
        f->clear();
        // HDR and wide colour come out as an ordinary screen shows them. The curve of Rec.709 is a camera's: it lifts
        // the shadows of a PQ film, which already says how bright each pixel looks.
        auto shade = AVVideoTransferFunction_ITU_R_709_2;
        auto curve = (__bridge NSString *)CMFormatDescriptionGetExtension(format(f->video), kCVImageBufferTransferFunctionKey);
        if (@available(macOS 15, *))
            if ([curve isEqual:AVVideoTransferFunction_SMPTE_ST_2084_PQ]) shade = (__bridge NSString *)kCVImageBufferTransferFunction_sRGB;
        f->output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:f->video outputSettings:@{
            (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey:
                @(f->gray ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : f->deep ? kCVPixelFormatType_64ARGB : kCVPixelFormatType_32BGRA),
            AVVideoColorPropertiesKey: @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: shade,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2}}];
        NSString *why = nil;
        f->reader = reader(f->asset, f->output, CMTimeMakeWithSeconds(seconds + f->gap, 90000), &why);
        if (!f->reader) return fail(error, capacity, why);
        f->later = f->decode();
        return 0;
    }
}

// Step to the next frame, on screen from `start` to `end`. Returns 1, or 0 when the last one stays.
extern "C" int ashen_media_next(Frames *f, double *start, double *end, char *error, size_t capacity) {
    @autoreleasepool {
        if (!f->later) {
            if (f->reader.status != AVAssetReaderStatusFailed) return 0;
            fail(error, capacity, reason(f->reader.error, nil));
            return -1;
        }
        if (f->frame) CFRelease(f->frame);
        f->frame = f->later;
        f->later = f->decode();
        *start = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(f->frame)) - f->gap;
        *end = f->later ? CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(f->later)) - f->gap : INFINITY;
        return 1;
    }
}

template<class Channel> static void resize(Frames *f, int fullWidth, int fullHeight, int left, int top, int width, int height, Channel *out) {
    auto pixels = CMSampleBufferGetImageBuffer(f->frame);
    CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    const int in = f->gray ? 1 : 4, to = f->gray ? 1 : 3, w = int(CVPixelBufferGetWidth(pixels));
    const auto *base = static_cast<const unsigned char *>(f->gray ? CVPixelBufferGetBaseAddressOfPlane(pixels, 0)
                                                                 : CVPixelBufferGetBaseAddress(pixels));
    const size_t stride = f->gray ? CVPixelBufferGetBytesPerRowOfPlane(pixels, 0) : CVPixelBufferGetBytesPerRow(pixels);
    const Cover across(w, fullWidth, left, width), down(int(CVPixelBufferGetHeight(pixels)), fullHeight, top, height);
    const int first = across.first.front();
    const size_t span = across.first.back() - first + across.weight.back().size();
    const Cover *cx = &across, *cy = &down;
    dispatch_apply(height, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
        std::vector<float> row(span * in);
        for (size_t k = 0; k < cy->weight[y].size(); ++k) {
            const auto *src = reinterpret_cast<const Channel *>(base + (cy->first[y] + k) * stride) + first * in;
            const float weight = cy->weight[y][k];
            for (size_t x = 0; x < row.size(); ++x)
                row[x] += weight * (sizeof(Channel) == 2 ? CFSwapInt16BigToHost(src[x]) : src[x]);
        }
        auto *dst = out + y * width * to;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < to; ++c) {
                const float *src = &row[size_t(cx->first[x] - first) * in + (sizeof(Channel) == 2 ? 1 + c : to == 3 ? 2 - c : 0)];
                float sum = .5f;
                for (float weight : cx->weight[x]) { sum += weight * *src; src += in; }
                *dst++ = Channel(std::min(sum, sizeof(Channel) == 2 ? 65535.f : 255.f));
            }
        }
    });
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
}

extern "C" void ashen_media_draw(Frames *f, int fullWidth, int fullHeight, int left, int top, int width, int height, unsigned char *out) {
    if (f->deep) resize(f, fullWidth, fullHeight, left, top, width, height, reinterpret_cast<uint16_t *>(out));
    else resize(f, fullWidth, fullHeight, left, top, width, height, out);
}

// The same frame of a movie opened in grey, small and in colour.
extern "C" void ashen_media_colour(Frames *f, int width, int height, unsigned char *out) {
    auto pixels = CMSampleBufferGetImageBuffer(f->frame);
    CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    std::vector<float> small[2];
    for (int plane = 0; plane < 2; ++plane) {
        const int parts = plane + 1;
        const auto *base = static_cast<const unsigned char *>(CVPixelBufferGetBaseAddressOfPlane(pixels, plane));
        const size_t stride = CVPixelBufferGetBytesPerRowOfPlane(pixels, plane);
        const Cover across(int(CVPixelBufferGetWidthOfPlane(pixels, plane)), width, 0, width);
        const Cover down(int(CVPixelBufferGetHeightOfPlane(pixels, plane)), height, 0, height);
        small[plane].resize(size_t(width) * height * parts);
        float *to = small[plane].data();
        const Cover *cx = &across, *cy = &down;
        dispatch_apply(height, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < parts; ++c) {
                    float sum = 0;
                    for (size_t j = 0; j < cy->weight[y].size(); ++j) {
                        const auto *src = base + (cy->first[y] + j) * stride + size_t(cx->first[x]) * parts + c;
                        float row = 0;
                        for (float weight : cx->weight[x]) { row += weight * *src; src += parts; }
                        sum += cy->weight[y][j] * row;
                    }
                    to[(y * width + x) * parts + c] = sum;
                }
        });
    }
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    for (size_t i = 0; i < small[0].size(); ++i) {
        const float y = small[0][i], b = small[1][2 * i] - 128, r = small[1][2 * i + 1] - 128;
        const float rgb[3] = {y + 1.5748f * r, y - .1873f * b - .4681f * r, y + 1.8556f * b};
        for (float v : rgb) *out++ = (unsigned char)std::clamp(v + .5f, 0.f, 255.f);
    }
}

namespace {
// The packet may straddle two requests. Keep it and the decoder on the same clock.
struct Sound {
    AVAssetReader *reader;
    AVAssetReaderTrackOutput *output;
    double rate;
    float level;
    long long cursor, last, start = 0, end = 0;
    CMSampleBufferRef packet = nullptr;

    ~Sound() {
        if (packet) CFRelease(packet);
        [reader cancelReading];
    }

    bool next() {
        if (packet) CFRelease(packet);
        while ((packet = [output copyNextSampleBuffer])) {
            if (auto block = CMSampleBufferGetDataBuffer(packet)) {
                const auto due = std::llround(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(packet)) * rate);
                start = due > end + rate / 1000 ? due : end;
                end = start + CMBlockBufferGetDataLength(block) / 8;
                if (end > cursor && end > start) return true;
            }
            CFRelease(packet);
        }
        return false;
    }
};
}

extern "C" Sound *ashen_media_sound(const char *path, double start, double seconds, double *rated,
                                    char *error, size_t capacity) {
    @autoreleasepool {
        auto asset = open(path);
        auto sound = track(asset, AVMediaTypeAudio);
        if (!sound) { fail(error, capacity, @"This file has no sound."); return nullptr; }
        const auto *kind = CMAudioFormatDescriptionGetStreamBasicDescription(format(sound));
        const double rate = *rated = kind->mSampleRate;
        // A single channel played from both sides keeps its loudness, not its level.
        const float level = kind->mChannelsPerFrame == 1 ? float(M_SQRT1_2) : 1;
        auto output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:sound outputSettings:@{
            AVFormatIDKey: @(kAudioFormatLinearPCM), AVSampleRateKey: @(rate), AVNumberOfChannelsKey: @2,
            AVLinearPCMBitDepthKey: @32, AVLinearPCMIsFloatKey: @YES,
            AVLinearPCMIsBigEndianKey: @NO, AVLinearPCMIsNonInterleaved: @NO}];
        NSString *why = nil;
        auto r = reader(asset, output, kCMTimeZero, &why);
        if (!r) { fail(error, capacity, why); return nullptr; }
        // Read from the beginning even for a late start: compressed sound is only exact that way.
        const long long first = std::llround((start + CMTimeGetSeconds(gap(asset))) * rate), last = first + std::llround(std::min(seconds, 1e6) * rate);
        return new Sound{r, output, rate, level, first, last};
    }
}

// Read into the caller's stereo buffer. A short block marks the end.
extern "C" int ashen_media_read_sound(Sound *s, float *out, int count, char *error, size_t capacity) {
    @autoreleasepool {
        const auto stop = std::min(s->last, s->cursor + count);
        int used = 0;
        while (s->cursor < stop) {
            @autoreleasepool {
                if ((!s->packet || s->cursor >= s->end) && !s->next()) break;
                if (s->start >= s->last) break;
                const auto until = std::min(stop, s->end);
                const auto from = std::clamp(s->start, s->cursor, until);
                auto dst = out + 2 * used;
                std::fill_n(dst, 2 * (from - s->cursor), 0.f);  // silent gap
                if (until > from) {
                    auto data = CMSampleBufferGetDataBuffer(s->packet);
                    if (CMBlockBufferCopyDataBytes(data, (from - s->start) * 8, (until - from) * 8,
                                                   dst + 2 * (from - s->cursor)))
                        return -fail(error, capacity, @"The audio packet could not be read.");
                }
                used += int(until - s->cursor);
                s->cursor = until;
            }
        }
        if (s->reader.status == AVAssetReaderStatusFailed) return -fail(error, capacity, reason(s->reader.error, nil));
        if (s->level != 1) for (int i = 0; i < 2 * used; ++i) out[i] *= s->level;
        return used;
    }
}

extern "C" void ashen_media_close_sound(Sound *s) {
    @autoreleasepool { delete s; }
}

namespace {
AVAssetWriterInput *aac(int channels, int bitrate) {
    auto input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:@{
        AVFormatIDKey: @(kAudioFormatMPEG4AAC), AVSampleRateKey: @48000, AVNumberOfChannelsKey: @(channels),
        AVEncoderBitRateKey: @(bitrate)}];
    input.expectsMediaDataInRealTime = NO;
    return input;
}

CMSampleBufferRef block(const float *samples, int count, long long at) {
    static CMFormatDescriptionRef pcm = [] {
        AudioStreamBasicDescription d = {48000, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked, 8, 1, 8, 2, 32, 0};
        CMFormatDescriptionRef f = nullptr;
        CMAudioFormatDescriptionCreate(nullptr, &d, 0, nullptr, 0, nullptr, nullptr, &f);
        return f;
    }();
    CMBlockBufferRef data = nullptr;
    CMSampleBufferRef buffer = nullptr;
    const size_t bytes = size_t(count) * 8;
    if (!CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, bytes, nullptr, nullptr, 0, bytes,
                                            kCMBlockBufferAssureMemoryNowFlag, &data)) {
        CMBlockBufferReplaceDataBytes(samples, data, 0, bytes);
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(nullptr, data, pcm, count, CMTimeMake(at, 48000), nullptr, &buffer);
        CFRelease(data);
    }
    return buffer;
}

NSString *const differ = @"The movies differ. Make them all with the same size, frame rate, codec and colour.";

// The compressed frames of several movies, one after another on one clock.
struct Reel {
    const char *const *paths;
    int count, piece = 0;
    AVAssetReader *reader = nil;
    AVAssetReaderTrackOutput *output = nil;
    CMFormatDescriptionRef kind = nullptr;
    CMTime rate, start = kCMTimeZero, end = kCMTimeZero, first = kCMTimeInvalid, last, decoded = kCMTimeNegativeInfinity;
    bool alone = false;
    NSString *why = nil;

    CMSampleBufferRef next() {
        while (!why) {
            if (!reader) {
                if (piece == count) return nullptr;
                auto asset = open(paths[piece]);
                auto video = track(asset, AVMediaTypeVideo);
                if (!video) { why = @"One of the movies has no picture."; return nullptr; }
                auto mine = format(video);
                if (!kind) {
                    kind = (CMFormatDescriptionRef)CFRetain(mine);
                    rate = step(video);
                }
                const auto a = CMVideoFormatDescriptionGetDimensions(kind), b = CMVideoFormatDescriptionGetDimensions(mine);
                bool same = CMFormatDescriptionGetMediaSubType(kind) == CMFormatDescriptionGetMediaSubType(mine) &&
                    a.width == b.width && a.height == b.height && CMTimeCompare(rate, step(video)) == 0;
                for (auto key : {kCVImageBufferColorPrimariesKey, kCVImageBufferTransferFunctionKey, kCVImageBufferYCbCrMatrixKey}) {
                    auto x = CMFormatDescriptionGetExtension(kind, key), y = CMFormatDescriptionGetExtension(mine, key);
                    same = same && (x == y || (x && y && CFEqual(x, y)));
                }
                if (!same) { why = differ; return nullptr; }
                output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:video outputSettings:nil];
                reader = ::reader(asset, output, kCMTimeZero, &why);
                if (!reader) return nullptr;
                const auto part = played(video);
                const auto late = CMTimeSubtract(part.target.start, gap(asset));
                const auto all = ::count(video);
                const bool trimmed = shown(video, part.source, all) < all;
                alone = all == 1;
                ++piece;
                start = CMTimeCompare(late, kCMTimeZero) > 0 ? CMTimeAdd(end, late) : end;
                // What was trimmed away comes along, since later frames build on it, and lies before the start.
                first = trimmed ? part.source.start : kCMTimeInvalid;
                last = trimmed ? CMTimeAdd(start, part.source.duration) : kCMTimePositiveInfinity;
            }
            auto sample = [output copyNextSampleBuffer];
            if (!sample) {
                if (reader.status == AVAssetReaderStatusFailed) why = reason(reader.error, @"A movie could not be read to its end.");
                reader = nil;
                continue;
            }
            CMItemCount n = 0;
            CMSampleBufferGetSampleTimingInfoArray(sample, 0, nullptr, &n);
            if (!CMSampleBufferGetNumSamples(sample) || !n) { CFRelease(sample); continue; }
            std::vector<CMSampleTimingInfo> times(n);
            CMSampleBufferGetSampleTimingInfoArray(sample, n, times.data(), &n);
            for (auto &t : times) {
                if (alone) t.duration = rate;
                if (!CMTIME_IS_VALID(first)) first = t.presentationTimeStamp;
                const auto shift = CMTimeSubtract(start, first);
                t.presentationTimeStamp = CMTimeAdd(t.presentationTimeStamp, shift);
                if (CMTIME_IS_VALID(t.decodeTimeStamp)) {
                    t.decodeTimeStamp = CMTimeAdd(t.decodeTimeStamp, shift);
                    if (CMTimeCompare(t.decodeTimeStamp, decoded) <= 0) why = differ;
                    decoded = t.decodeTimeStamp;
                }
                end = CMTimeMaximum(end, CMTimeMinimum(last, CMTimeAdd(t.presentationTimeStamp, t.duration)));
            }
            CMSampleBufferRef moved = nullptr;
            CMSampleBufferCreateCopyWithNewTiming(nullptr, sample, n, times.data(), &moved);
            CFRelease(sample);
            if (!moved) why = @"A frame could not be copied.";
            if (moved && why) { CFRelease(moved); return nullptr; }
            return moved;
        }
        return nullptr;
    }
    // The next frame to write, or null after the last one.
    CMSampleBufferRef frame = nullptr;
    CMSampleBufferRef advance() {
        if (frame) CFRelease(frame);
        return frame = next();
    }
    ~Reel() {
        if (frame) CFRelease(frame);
        [reader cancelReading];
        if (kind) CFRelease(kind);
    }
};

NSString *join(AVAssetWriter *writer, Reel &reel, NextSound next) {
    if (!reel.advance()) return reel.why ?: @"There are no frames to join.";
    auto asset = open(reel.paths[0]);
    auto video = track(asset, AVMediaTypeVideo);
    auto picture = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:nil sourceFormatHint:reel.kind];
    picture.expectsMediaDataInRealTime = NO;
    picture.mediaTimeScale = writer.movieTimeScale = video.naturalTimeScale;
    picture.transform = video.preferredTransform;
    [writer addInput:picture];
    auto sound = next ? aac(2, 320000) : nil;
    if (sound) [writer addInput:sound];
    writer.shouldOptimizeForNetworkUse = YES;
    if (![writer startWriting]) return reason(writer.error, @"The movie could not be started.");
    [writer startSessionAtSourceTime:kCMTimeZero];
    const float *samples = nullptr;
    int count = 0;
    long long at = 0;
    if (sound) samples = next(&count);
    double shown = 0, waiting = NSProcessInfo.processInfo.systemUptime;
    while (reel.frame || samples) {
        @autoreleasepool {
            // Feed whichever is behind, so the two lie close together in the file.
            const bool v = reel.frame && picture.readyForMoreMediaData, a = samples && sound.readyForMoreMediaData;
            const double now = NSProcessInfo.processInfo.systemUptime;
            if (v && (!a || shown <= at / 48000.)) {
                if (![picture appendSampleBuffer:reel.frame]) return reason(writer.error, @"A frame could not be written.");
                shown = CMTimeGetSeconds(reel.end);
                reel.advance();
                if (reel.why) return reel.why;
                if (!reel.frame) [picture markAsFinished];
            } else if (a) {
                // Sound stops with the picture.
                if (!reel.frame) count = std::min<long long>(count, std::llround(CMTimeGetSeconds(reel.end) * 48000) - at);
                if (count > 0) {
                    auto buffer = block(samples, count, at);
                    const bool ok = buffer && [sound appendSampleBuffer:buffer];
                    if (buffer) CFRelease(buffer);
                    if (!ok) return reason(writer.error, @"The sound could not be written.");
                    at += count;
                    samples = next(&count);
                } else samples = nullptr;
                if (!samples) [sound markAsFinished];
            } else {
                if (writer.status != AVAssetWriterStatusWriting) return reason(writer.error, @"The movie writer stopped.");
                if (now - waiting > 60) return @"The movie writer stopped responding.";
                [NSThread sleepForTimeInterval:.001];
                continue;
            }
            waiting = now;
        }
    }
    [writer endSessionAtSourceTime:reel.end];
    return nil;
}

dispatch_time_t deadline() { return dispatch_time(DISPATCH_TIME_NOW, 900LL * NSEC_PER_SEC); }

bool wait(AVAssetWriter *writer, AVAssetWriterInput *input, dispatch_time_t end) {
    while (dispatch_time(DISPATCH_TIME_NOW, 0) < end) {
        if (input.readyForMoreMediaData) return true;
        if (writer.status != AVAssetWriterStatusWriting) return false;
        [NSThread sleepForTimeInterval:.001];
    }
    return false;
}

// Shrink one movie. The encoder looks at it twice, so quiet moments leave room for busy ones.
NSString *shrink(AVAssetWriter *writer, const char *path, int width, int height, double video, int audio, dispatch_time_t limit) {
    auto asset = open(path);
    auto shown = track(asset, AVMediaTypeVideo), heard = audio ? track(asset, AVMediaTypeAudio) : nil;
    auto curve = (__bridge NSString *)CMFormatDescriptionGetExtension(format(shown), kCVImageBufferTransferFunctionKey);
    const bool hdr = [curve isEqual:AVVideoTransferFunction_SMPTE_ST_2084_PQ] || [curve isEqual:AVVideoTransferFunction_ITU_R_2100_HLG];
    NSDictionary *colour = @{
        AVVideoColorPrimariesKey: hdr ? AVVideoColorPrimaries_ITU_R_2020 : AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey: hdr ? curve : AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey: hdr ? AVVideoYCbCrMatrix_ITU_R_2020 : AVVideoYCbCrMatrix_ITU_R_709_2};
    // Ten bits keep skies and shadows smooth at small sizes, in ordinary colour too.
    NSDictionary *decoded = @{
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
        (__bridge NSString *)kCVPixelBufferWidthKey: @(width), (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{}, AVVideoColorPropertiesKey: colour};
    auto picture = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:@{
        AVVideoCodecKey: AVVideoCodecTypeHEVC, AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
        AVVideoColorPropertiesKey: colour,
        AVVideoEncoderSpecificationKey: @{
            (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES},
        AVVideoCompressionPropertiesKey: @{
            AVVideoProfileLevelKey: (__bridge NSString *)kVTProfileLevel_HEVC_Main10_AutoLevel,
            AVVideoAverageBitRateKey: @(video), AVVideoExpectedSourceFrameRateKey: @(shown.nominalFrameRate),
            AVVideoMaxKeyFrameIntervalDurationKey: @2, AVVideoAllowFrameReorderingKey: @YES}}];
    picture.expectsMediaDataInRealTime = NO;
    picture.performsMultiPassEncodingIfSupported = YES;
    picture.mediaTimeScale = writer.movieTimeScale = shown.naturalTimeScale;
    picture.transform = shown.preferredTransform;
    [writer addInput:picture];
    const int channels = !heard ? 0 : std::min(2u, CMAudioFormatDescriptionGetStreamBasicDescription(format(heard))->mChannelsPerFrame);
    auto sound = heard ? aac(channels, audio * channels / 2) : nil;
    if (sound) [writer addInput:sound];
    writer.shouldOptimizeForNetworkUse = YES;
    if (![writer startWriting]) return reason(writer.error, @"The movie could not be started.");
    [writer startSessionAtSourceTime:kCMTimeZero];

    __block NSString *failure = nil, *silence = nil;
    auto work = dispatch_group_create();
    dispatch_group_enter(work);
    [picture respondToEachPassDescriptionOnQueue:dispatch_queue_create("picture", nullptr) usingBlock:^{
        auto pass = picture.currentPassDescription;
        for (NSValue *part in failure ? nil : pass.sourceTimeRanges) {
            const auto range = part.CMTimeRangeValue;
            auto output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:shown outputSettings:decoded];
            NSString *why = nil;
            // A later HEVC pass can ask for only a short section of the film.
            // End its reader there instead of decoding the entire remaining track.
            const auto end = CMTimeRangeGetEnd(range);
            auto r = reader(asset, output, range.start, &why, end);
            while (auto frame = why ? nullptr : [output copyNextSampleBuffer]) {
                @autoreleasepool {
                    if (CMSampleBufferGetImageBuffer(frame) &&
                        CMTimeCompare(CMSampleBufferGetPresentationTimeStamp(frame), end) < 0 &&
                        !(wait(writer, picture, limit) && [picture appendSampleBuffer:frame]))
                        why = reason(writer.error, @"A frame could not be written.");
                    CFRelease(frame);
                }
            }
            if (r.status == AVAssetReaderStatusFailed) why = reason(r.error, nil);
            [r cancelReading];
            if (why) { failure = why; break; }
        }
        if (pass && !failure) return [picture markCurrentPassAsFinished];
        [picture markAsFinished];
        dispatch_group_leave(work);
    }];
    if (sound) dispatch_group_async(work, dispatch_queue_create("sound", nullptr), ^{
        auto output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:heard outputSettings:@{
            AVFormatIDKey: @(kAudioFormatLinearPCM), AVSampleRateKey: @48000, AVNumberOfChannelsKey: @(channels),
            AVLinearPCMBitDepthKey: @32, AVLinearPCMIsFloatKey: @YES,
            AVLinearPCMIsBigEndianKey: @NO, AVLinearPCMIsNonInterleaved: @NO}];
        NSString *why = nil;
        auto r = reader(asset, output, kCMTimeZero, &why);
        while (auto samples = why ? nullptr : [output copyNextSampleBuffer]) {
            @autoreleasepool {
                if (CMSampleBufferGetDataBuffer(samples) && !(wait(writer, sound, limit) && [sound appendSampleBuffer:samples]))
                    why = reason(writer.error, @"The sound could not be written.");
                CFRelease(samples);
            }
        }
        if (r.status == AVAssetReaderStatusFailed) why = reason(r.error, nil);
        silence = why;
        [sound markAsFinished];
    });
    if (dispatch_group_wait(work, limit)) return @"The copy timed out.";
    if (failure || silence) return failure ?: silence;
    [writer endSessionAtSourceTime:CMTimeRangeGetEnd(shown.timeRange)];
    return nil;
}
} // namespace

// Cancellation can block. On timeout the writer keeps its private directory until it stops.
int writeMovie(const char *dest, char *error, size_t capacity, NSString *(^job)(AVAssetWriter *), dispatch_time_t limit = 0) {
    @autoreleasepool {
        AVAssetWriter *writer = nil;
        NSString *failure = nil;
        @try {
            NSError *why = nil;
            auto url = [NSURL fileURLWithFileSystemRepresentation:dest isDirectory:NO relativeToURL:nil];
            writer = [[AVAssetWriter alloc] initWithURL:url
                fileType:[url.pathExtension.lowercaseString isEqualToString:@"mov"] ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4
                error:&why];
            failure = writer ? job(writer) : reason(why, @"The movie could not be created.");
            auto timedOut = ^{
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                    [writer cancelWriting];
                    unlink(url.fileSystemRepresentation);
                    rmdir(url.URLByDeletingLastPathComponent.fileSystemRepresentation);
                });
                return 2;
            };
            if (limit && dispatch_time(DISPATCH_TIME_NOW, 0) >= limit) return timedOut();
            if (!failure) {
                auto done = dispatch_semaphore_create(0);
                [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(done); }];
                if (dispatch_semaphore_wait(done, limit ?: deadline())) return timedOut();
                if (writer.status == AVAssetWriterStatusCompleted) return 0;
                failure = reason(writer.error, @"The movie could not be finished.");
            }
        } @catch (NSException *e) {
            failure = e.reason;
        }
        if (writer.status == AVAssetWriterStatusWriting) [writer cancelWriting];
        return fail(error, capacity, failure);
    }
}

// Put movies end to end without touching a frame, with new sound or none.
extern "C" int ashen_media_join(const char *const *paths, int count, const char *dest, NextSound next,
                                char *error, size_t capacity) {
    return writeMovie(dest, error, capacity, ^(AVAssetWriter *writer) {
        Reel reel{paths, count};
        return join(writer, reel, next);
    });
}

// `video` and `audio` are bits a second. No `audio` leaves the copy silent.
extern "C" int ashen_media_copy(const char *path, const char *dest, int width, int height, double video, int audio,
                                char *error, size_t capacity) {
    auto limit = deadline();
    return writeMovie(dest, error, capacity, ^(AVAssetWriter *writer) {
        return shrink(writer, path, width, height, video, audio, limit);
    }, limit);
}

// The picture of one movie and the sound of another, both as they are in the file.
extern "C" int ashen_media_carry(const char *path, const char *heard, const char *dest, char *error, size_t capacity) {
    @autoreleasepool {
        NSError *why = nil;
        AVURLAsset *movie = open(path), *other = open(heard);
        auto video = track(movie, AVMediaTypeVideo), sound = track(other, AVMediaTypeAudio);
        if (!video || !sound) return fail(error, capacity, video ? @"The earlier movie has no sound." : @"The new movie has no picture.");
        auto both = [AVMutableComposition composition];
        auto picture = [both addMutableTrackWithMediaType:AVMediaTypeVideo preferredTrackID:kCMPersistentTrackID_Invalid];
        auto audio = [both addMutableTrackWithMediaType:AVMediaTypeAudio preferredTrackID:kCMPersistentTrackID_Invalid];
        picture.preferredTransform = video.preferredTransform;
        // Each begins where its movie begins to play, and the sound ends with the picture.
        const auto all = played(video).target, sung = played(sound).target;
        const auto late = CMTimeMaximum(CMTimeSubtract(all.start, gap(movie)), kCMTimeZero), from = CMTimeMaximum(CMTimeSubtract(sung.start, gap(other)), kCMTimeZero);
        const auto length = CMTimeMinimum(sung.duration, CMTimeSubtract(CMTimeAdd(late, all.duration), from));
        if (![picture insertTimeRange:all ofTrack:video atTime:late error:&why] || CMTimeCompare(length, kCMTimeZero) <= 0 ||
            ![audio insertTimeRange:CMTimeRangeMake(sung.start, length) ofTrack:sound atTime:from error:&why])
            return fail(error, capacity, reason(why, @"The two could not be put together."));
        auto session = [[AVAssetExportSession alloc] initWithAsset:both presetName:AVAssetExportPresetPassthrough];
        if (!session) return fail(error, capacity, @"The two could not be put together.");
        auto url = [NSURL fileURLWithFileSystemRepresentation:dest isDirectory:NO relativeToURL:nil];
        session.outputURL = url;
        session.outputFileType = [url.pathExtension.lowercaseString isEqualToString:@"mov"] ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
        session.shouldOptimizeForNetworkUse = YES;
        auto done = dispatch_semaphore_create(0);
        [session exportAsynchronouslyWithCompletionHandler:^{ dispatch_semaphore_signal(done); }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        return session.status == AVAssetExportSessionStatusCompleted ? 0 : fail(error, capacity, reason(session.error, @"The movie could not be written."));
    }
}
