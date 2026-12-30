import AppKit
import AVFoundation
import CoreImage
import ImageIO

/// Pictures at the size they are shown, made away from the main thread and kept small.
enum Pixels {
    static let context = CIContext(options: [.cacheIntermediates: false])
    static let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!

    static func about(_ path: String, film: Bool) -> (Int, Int, Double) {
        if film {
            let asset = AVURLAsset(url: URL(fileURLWithPath: path))
            guard let track = asset.tracks(withMediaType: .video).first else { return (0, 0, 0) }
            let size = track.naturalSize.applying(track.preferredTransform)
            return (Int(abs(size.width)), Int(abs(size.height)), max(0, Running.seconds(asset.duration.seconds) ?? 0))
        }
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let p = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else { return (0, 0, 0) }
        let wide = p[kCGImagePropertyPixelWidth] as? Int ?? 0, high = p[kCGImagePropertyPixelHeight] as? Int ?? 0
        return p[kCGImagePropertyOrientation] as? Int ?? 1 > 4 ? (high, wide, 0) : (wide, high, 0)          // it lies on its side in the file
    }

    /// A picture no larger than `side` dots on its longer side, decoded and ready to show.
    static func picture(_ path: String, side: Int) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(source, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: side,
            kCGImageSourceShouldCacheImmediately: true, kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary)
    }

    static func frames(of path: String, side: Int, loose: Double = 0.2) -> AVAssetImageGenerator {
        let g = AVAssetImageGenerator(asset: AVURLAsset(url: URL(fileURLWithPath: path)))
        g.appliesPreferredTrackTransform = true
        g.maximumSize = CGSize(width: side, height: side)
        g.requestedTimeToleranceBefore = CMTime(seconds: loose, preferredTimescale: 600)
        g.requestedTimeToleranceAfter = g.requestedTimeToleranceBefore
        return g
    }

    static func frame(_ path: String, at time: Double, side: Int, exact: Bool = false) -> CGImage? {
        try? frames(of: path, side: side, loose: exact ? 0 : 0.2).copyCGImage(at: CMTime(seconds: time, preferredTimescale: 600), actualTime: nil)
    }

    /// What a take looks like when it stands still. A film is shown a little way in, past its fade from black.
    static func still(_ take: Take, side: Int) -> CGImage? {
        take.isFilm ? frame(take.media, at: take.seconds*0.4, side: side) : picture(take.media, side: side)
    }

    static func jpeg(_ image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let to = CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(to, image, [kCGImageDestinationLossyCompressionQuality: 0.88] as CFDictionary)
        return CGImageDestinationFinalize(to) ? data as Data : nil
    }

    /// How bright a picture is, in 48 by 27 places.
    static func grey(_ image: CGImage) -> [Double] {
        var out = [UInt8](repeating: 0, count: 48*27)
        guard let to = CGContext(data: &out, width: 48, height: 27, bitsPerComponent: 8, bytesPerRow: 48, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0) else { return [] }
        to.interpolationQuality = .medium
        to.draw(image, in: CGRect(x: 0, y: 0, width: 48, height: 27))
        return out.map(Double.init)
    }

    /// The light a picture throws: its colours without its shapes. `glow` keeps only what is bright.
    static func light(_ image: CGImage) -> (room: CGImage, glow: CGImage)? {
        let small = CIImage(cgImage: image).transformed(by: CGAffineTransform(scaleX: 96/CGFloat(image.width), y: 96/CGFloat(image.height)))
        let box = CGRect(x: 0, y: 0, width: 96, height: 96)
        let soft = small.clampedToExtent().applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 9]).cropped(to: box)
        let halo = box.insetBy(dx: -48, dy: -48)       // it dies away in the dark around the picture, so it has no edge
        let bright = small.applyingFilter("CIColorMatrix", parameters: ["inputAVector": CIVector(x: 0.7, y: 1.2, z: 0.7, w: -0.35)])
            .applyingFilter("CIColorClamp").applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 1.5])
            .cropped(to: box).composited(over: CIImage(color: .clear).cropped(to: halo))
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 15]).cropped(to: halo)
        guard let room = context.createCGImage(soft, from: box, format: .RGBA8, colorSpace: sRGB),
              let glow = context.createCGImage(bright, from: halo, format: .RGBA8, colorSpace: sRGB) else { return nil }
        return (room, glow)
    }
}

/// Small pictures for the strip, made once, kept on disk, and in memory while they are near.
final class Thumbs {
    static let height = 128                           // dots, twice the height of the strip
    private let height: Int
    private let memory = NSCache<NSString, CGImage>()
    private let queue = OperationQueue()
    private var waiting: [String: (work: Operation, who: Int, then: [(CGImage) -> Void])] = [:]          // and how many still want it
    private let folder = Library.cache.appendingPathComponent("thumbs", isDirectory: true)

    init(_ height: Int = Thumbs.height) {
        self.height = height
        memory.totalCostLimit = 48 << 20
        queue.maxConcurrentOperationCount = 4
        queue.qualityOfService = .userInitiated
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    func key(_ take: Take) -> String { "\(height == Thumbs.height ? "" : "\(height)-")\(String(take.media.hashValueStable, radix: 36))-\(Int(exactly: (take.date.timeIntervalSince1970*10).rounded(.towardZero)) ?? 0)" }

    func ready(_ take: Take) -> CGImage? { memory.object(forKey: key(take) as NSString) }

    func want(_ take: Take, then: @escaping (CGImage) -> Void) {
        let key = key(take)
        if let one = waiting[key] { waiting[key] = (one.work, one.who+1, one.then+[then]); return }
        let file = folder.appendingPathComponent(key+".jpg")
        let work = BlockOperation()
        work.addExecutionBlock { [weak work, weak self, height] in
            guard work?.isCancelled == false else { return }
            let image = autoreleasepool { () -> CGImage? in
                if let kept = Pixels.picture(file.path, side: height*3) { return kept }
                let side = Int(Double(height)*max(1, min(3, take.aspect)))
                guard let made = Pixels.still(take, side: side) else { return nil }
                if let to = CGImageDestinationCreateWithURL(file as CFURL, "public.jpeg" as CFString, 1, nil) {
                    CGImageDestinationAddImage(to, made, [kCGImageDestinationLossyCompressionQuality: 0.82] as CFDictionary)
                    CGImageDestinationFinalize(to)
                }
                return made
            }
            DispatchQueue.main.async {
                let all = self?.waiting.removeValue(forKey: key)?.then ?? []
                guard let image else { return }
                self?.memory.setObject(image, forKey: key as NSString, cost: image.bytesPerRow*image.height)
                all.forEach { $0(image) }
            }
        }
        waiting[key] = (work, 1, [then])
        queue.addOperation(work)
    }

    /// It went by before it was made.
    func drop(_ take: Take) {
        let key = key(take)
        guard let one = waiting[key] else { return }
        if one.who < 2, !one.work.isExecuting { one.work.cancel(); waiting[key] = nil } else { waiting[key]!.who -= 1 }
    }
}
