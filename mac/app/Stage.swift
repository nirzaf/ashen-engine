import AppKit
import AVFoundation

/// A take in place on the stage: its picture, and its film while that plays.
final class Pane {
    let layer = CALayer(), picture = CALayer(), screen = AVPlayerLayer()
    private let tile = CALayer(), near = CALayer()       // a part of it, drawn again closer
    private var part = CGRect(x: 0, y: 0, width: 1, height: 1), box = CGRect.zero
    var size = CGSize(width: 16, height: 9)
    var take: Take?
    var live: (folder: String, second: Double?)?
    private(set) var player: AVPlayer?
    private var ready: NSKeyValueObservation?, ended: NSObjectProtocol?, cover: CALayer?

    init() {
        for l in [picture, screen] {
            l.contentsGravity = .resize
            l.minificationFilter = .trilinear
            l.actions = Pane.still
            layer.addSublayer(l)
        }
        tile.masksToBounds = true
        near.contentsGravity = .resize
        near.minificationFilter = .trilinear
        for l in [tile, near] { l.actions = Pane.still }
        tile.addSublayer(near)
        layer.addSublayer(tile)
        tile.isHidden = true
        screen.videoGravity = .resize
        screen.isHidden = true
        layer.actions = Pane.still
        layer.masksToBounds = true
    }
    deinit { stop() }

    static let still: [String: CAAction] = ["bounds": NSNull(), "position": NSNull(), "contents": NSNull(), "opacity": NSNull(), "hidden": NSNull(), "transform": NSNull(), "sublayers": NSNull()]

    func place(_ rect: CGRect) {
        layer.frame = rect
        picture.frame = layer.bounds
        screen.frame = layer.bounds
        let b = layer.bounds
        tile.frame = CGRect(x: part.minX*b.width, y: part.minY*b.height, width: part.width*b.width, height: part.height*b.height)
        near.frame = CGRect(x: box.minX*tile.bounds.width, y: box.minY*tile.bounds.height, width: box.width*tile.bounds.width, height: box.height*tile.bounds.height)
    }

    var closerFrame: (tile: CGRect, near: CGRect) { (tile.frame, near.frame) }
    var closer: CGImage? { tile.isHidden ? nil : near.contents.map { $0 as! CGImage } }

    func closer(_ image: CGImage?, _ ask: Closer.Ask? = nil, softly: Bool = true) {
        guard let image, let ask else { tile.isHidden = true; near.contents = nil; return }
        let a = CATransition()
        a.type = .fade; a.duration = 0.18
        if tile.isHidden { tile.add(CAAnimation.fade(0, 1, 0.25), forKey: "in") } else if box == ask.box, softly { near.add(a, forKey: "new") }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        part = ask.tile; box = ask.box
        near.contents = image
        tile.isHidden = false
        place(layer.frame)
        CATransaction.commit()
    }

    /// The second that is on screen. A film at rest shows its poster.
    var second: Double { screen.isHidden ? (take?.seconds ?? 0)*0.4 : player?.currentTime().seconds ?? 0 }

    /// The same as the film counts it: when the frame on screen begins.
    var frame: Double {
        let rate = Double(player?.currentItem?.asset.tracks(withMediaType: .video).first?.nominalFrameRate ?? 60)
        guard rate > 0 else { return second }
        let index = ((second+1e-4)*rate).rounded(.down)
        guard let seconds = take?.seconds, seconds > 0 else { return index/rate }
        return max(0, min(index, (seconds*rate).rounded()-1))/rate
    }

    func load(_ take: Take, muted: Bool, over: @escaping () -> Void) {
        stop()
        let player = AVPlayer(url: take.url)
        player.isMuted = muted
        player.actionAtItemEnd = .pause
        player.preventsDisplaySleepDuringVideoPlayback = false
        self.player = player
        screen.player = player
        ready = screen.observe(\.isReadyForDisplay) { [weak self] screen, _ in
            if screen.isReadyForDisplay { DispatchQueue.main.async { self?.screen.isHidden = false } }
        }
        ended = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: player.currentItem, queue: .main) { _ in over() }
    }

    /// Back to the still picture, over the last frame of the film.
    func rest() {
        guard let image = picture.contents, !screen.isHidden else { return }
        let cover = CALayer()
        cover.contents = image
        cover.contentsGravity = .resize
        cover.minificationFilter = .trilinear
        cover.frame = layer.bounds
        layer.addSublayer(cover)
        self.cover = cover
        CATransaction.begin()
        CATransaction.setCompletionBlock { [weak self] in if self?.cover === cover { self?.screen.isHidden = true; self?.uncover() } }          // unless it plays again
        cover.add(.fade(0, 1, 0.9), forKey: nil)
        CATransaction.commit()
    }

    private func uncover() { cover?.removeFromSuperlayer(); cover = nil }

    func wake() { uncover(); screen.isHidden = !screen.isReadyForDisplay }

    func stop() {
        ready = nil
        if let ended { NotificationCenter.default.removeObserver(ended) }
        ended = nil
        player?.pause()
        player?.replaceCurrentItem(with: nil)
        player = nil
        screen.player = nil
        screen.isHidden = true
    }
}

extension CAAnimation {
    static let calm = CAMediaTimingFunction(controlPoints: 0.3, 0, 0.15, 1)

    static func fade(_ from: Double, _ to: Double, _ seconds: Double, after: Double = 0) -> CABasicAnimation {
        let a = CABasicAnimation(keyPath: "opacity")
        a.fromValue = from; a.toValue = to; a.duration = seconds
        a.beginTime = after > 0 ? CACurrentMediaTime()+after : 0
        a.fillMode = .both
        a.timingFunction = calm
        return a
    }
}

/// The picture, edge to edge, in a dark room that it lights itself.
final class Stage: NSView {
    enum Way { case arrive, swap, step }                 // a new take, the end of what was drawn live, and leafing through

    var pointed: ((CGPoint, CGPoint) -> Void)?           // the spot in the picture from 0 to 1, and where that is in the view
    var moved: (() -> Void)?
    var finished: (() -> Void)?
    var framed: (() -> Void)?                            // the picture moved inside the view

    private(set) var pane = Pane(), other: Pane?
    private let ground = CALayer(), shade = CAGradientLayer(), panes = CALayer(), glow = CALayer()
    private let mask = CALayer(), line = CALayer(), knob = CALayer(), arrows = CALayer()
    private let loader = DispatchQueue(label: "ashen.stage", qos: .userInteractive)
    private var turn: DispatchWorkItem?, split = 0.5, lit: CGImage?
    private(set) var zoom = 1.0
    var reaches = false                                  // the engine can draw this take closer, so there is no end to its dots
    var turned: ((CGFloat, CGFloat) -> Void)?            // on the bench: dragged with Option
    var neared: ((Double) -> Void)?                      // and closer or farther
    private(set) var bench: NSEdgeInsets?                // the room the controls round the picture take
    private var margins = NSEdgeInsetsZero, slide: Timer?, before = (zoom: 1.0, pan: CGPoint.zero)
    private let under = CAShapeLayer(), ring = CAShapeLayer()
    private var traced: CGRect?
    private var pan = CGPoint.zero, dragging = false, down: CGPoint?, hand = CGPoint.zero, tap: DispatchWorkItem?

    override init(frame: NSRect) {
        super.init(frame: frame)
        let root = CALayer()
        root.backgroundColor = CGColor(srgbRed: 0.035, green: 0.035, blue: 0.04, alpha: 1)
        root.masksToBounds = true
        layer = root
        wantsLayer = true
        ground.contentsGravity = .resize
        ground.opacity = 0.42
        shade.type = .radial
        shade.startPoint = CGPoint(x: 0.5, y: 0.5)
        shade.endPoint = CGPoint(x: 1.15, y: 1.25)
        shade.colors = [CGColor(gray: 0, alpha: 0.1), CGColor(gray: 0, alpha: 0.42), CGColor(gray: 0, alpha: 0.82)]
        shade.locations = [0, 0.5, 1]
        glow.contentsGravity = .resize
        glow.opacity = 0
        mask.backgroundColor = .white
        line.backgroundColor = CGColor(gray: 1, alpha: 0.9)
        line.shadowOpacity = 0.5; line.shadowRadius = 6; line.shadowOffset = .zero
        knob.backgroundColor = CGColor(gray: 1, alpha: 0.95)
        knob.shadowOpacity = 0.35; knob.shadowRadius = 8; knob.shadowOffset = .zero
        arrows.contentsGravity = .center
        for l in [ground, shade, panes, glow, mask, line, knob, arrows] { l.actions = Pane.still }
        for l in [ground, shade, panes, glow, line, knob] { root.addSublayer(l) }
        knob.addSublayer(arrows)
        for (l, wide, colour) in [(under, 5.0, CGColor(gray: 0, alpha: 0.45)), (ring, 2.0, CGColor(srgbRed: 1, green: 0.7, blue: 0.38, alpha: 1))] {
            l.fillColor = nil; l.lineWidth = wide; l.strokeColor = colour; l.lineJoin = .round
            l.actions = Pane.still.merging(["path": NSNull()]) { a, _ in a }
            root.addSublayer(l)
        }
        panes.addSublayer(pane.layer)
        line.isHidden = true; knob.isHidden = true
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
    }
    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    private var scale: CGFloat { window?.backingScaleFactor ?? 2 }

    // Where things stand.

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        ground.frame = bounds.insetBy(dx: -bounds.width*0.06, dy: -bounds.height*0.06)
        shade.frame = bounds
        panes.frame = bounds
        arrange()
        CATransaction.commit()
    }

    /// The whole picture as large as it goes. One that is nearly the shape of the window fills it.
    func fit(_ size: CGSize) -> CGRect {
        let bounds = CGRect(x: margins.left, y: margins.top, width: self.bounds.width-margins.left-margins.right, height: self.bounds.height-margins.top-margins.bottom)
        guard bounds.width > 0, size.width > 0 else { return bounds }
        let w = bounds.width/size.width, h = bounds.height/size.height
        let s = (isLong(size) ? min(w*0.62, 1.2) : max(w, h)/min(w, h) < 1.035 ? max(w, h) : min(w, h))*zoom
        let full = CGSize(width: size.width*s, height: size.height*s)
        return CGRect(x: bounds.midX-full.width/2+pan.x, y: bounds.midY-full.height/2+pan.y, width: full.width, height: full.height)
    }

    /// A sheet far taller than any film is read from the top, like a page.
    private func isLong(_ size: CGSize) -> Bool { other == nil && size.height > size.width*1.9 && bounds.width/size.width*0.62 > bounds.height/size.height }

    private func arrange() {
        if zoom == 1, isLong(pane.size) { hold() }
        if zoom == 1, !isLong(pane.size) { pan = .zero }
        pane.place(fit(pane.size))
        if let other {
            other.place(fit(other.size))
            let x = bounds.width*split
            mask.frame = CGRect(x: x-other.layer.frame.minX, y: -other.layer.frame.minY, width: bounds.width-x, height: bounds.height)
            line.frame = CGRect(x: x-0.75, y: 0, width: 1.5, height: bounds.height)
            knob.frame = CGRect(x: x-15, y: bounds.height/2-15, width: 30, height: 30)
            knob.cornerRadius = 15
            arrows.frame = knob.bounds
        }
        outline()
        framed?()
    }

    // On the bench.

    /// Make room round the picture, or give it back. The picture then stands as it stood before.
    func bench(_ room: NSEdgeInsets?) {
        if bench == nil, room != nil { before = (zoom, pan); zoom = 1; pan = .zero }
        if bench != nil, room == nil { (zoom, pan) = before; trace(nil) }
        let moving = (bench == nil) != (room == nil) && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        bench = room
        slide?.invalidate(); slide = nil
        let from = margins, to = room ?? NSEdgeInsetsZero
        guard moving, window?.occlusionState.contains(.visible) == true else { margins = to; needsLayout = true; return }
        let began = CACurrentMediaTime()
        slide = .scheduledTimer(withTimeInterval: 1/120, repeats: true) { [weak self] timer in
            guard let self else { return timer.invalidate() }
            let u = min(1, (CACurrentMediaTime()-began)/0.35), k = 1-pow(1-u, 3)
            func mid(_ a: CGFloat, _ b: CGFloat) -> CGFloat { a+(b-a)*k }
            self.margins = NSEdgeInsets(top: mid(from.top, to.top), left: mid(from.left, to.left), bottom: mid(from.bottom, to.bottom), right: mid(from.right, to.right))
            self.needsLayout = true
            if u == 1 { timer.invalidate() }
        }
    }

    /// Draw a line round something in the picture.
    func trace(_ what: CGRect?) {
        traced = what
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        outline()
        CATransaction.commit()
        if what != nil { for l in [under, ring] { l.add(CAAnimation.fade(0, 1, 0.18), forKey: "in") } }
    }

    private func outline() {
        guard let traced, pane.layer.frame.width > 0 else { under.path = nil; ring.path = nil; return }
        let r = pane.layer.frame
        let b = CGRect(x: r.minX+traced.minX*r.width, y: r.minY+traced.minY*r.height, width: traced.width*r.width, height: traced.height*r.height)
            .insetBy(dx: -4, dy: -4).intersection(r.insetBy(dx: 2, dy: 2))
        guard !b.isNull else { under.path = nil; ring.path = nil; return }
        let k = min(6, b.width/2, b.height/2), path = CGPath(roundedRect: b, cornerWidth: k, cornerHeight: k, transform: nil)
        ring.lineWidth = NSWorkspace.shared.accessibilityDisplayShouldIncreaseContrast ? 3 : 2
        under.path = path; ring.path = path
    }

    /// Where a spot of the picture is in the view.
    func place(of spot: CGPoint, in take: Take) -> CGPoint {
        let r = (other?.take?.path == take.path ? other! : pane).layer.frame
        return CGPoint(x: r.minX+spot.x*r.width, y: r.minY+spot.y*r.height)
    }

    /// Which of the two pictures a point of the view is in.
    func pane(at p: CGPoint) -> Pane? { other != nil && p.x > bounds.width*split ? other : pane }

    // What is on.

    /// Read something away from the main thread and put it on. Only what was asked for last comes on.
    private func load<T>(_ read: @escaping () -> T, _ put: @escaping (T) -> Void) {
        turn?.cancel()
        let mine = DispatchWorkItem {}                   // only a mark that both threads may read
        turn = mine
        loader.async {
            if mine.isCancelled { return }
            let made = read()
            DispatchQueue.main.async { if !mine.isCancelled { put(made) } }
        }
    }

    /// `then` hears whether the take could be opened. When it could not, the stage is empty.
    func show(_ take: Take, _ way: Way, muted: Bool, plays: Bool, then: ((Bool) -> Void)? = nil) {
        let side = Int(max(bounds.width, bounds.height, 640)*scale)
        load({ () -> (CGImage, (room: CGImage, glow: CGImage), CGImage?)? in
            guard let image = Pixels.still(take, side: side), let light = Pixels.light(image) else { return nil }
            return (image, light, take.isFilm && plays ? Pixels.frame(take.media, at: 0, side: side) : nil)
        }) { [self] made in
            guard let (image, light, first) = made else { clear(); then?(false); return }
            let fresh = Pane()
            fresh.take = take
            fresh.size = CGSize(width: max(1, take.width), height: max(1, take.height))
            fresh.picture.contents = image
            if take.isFilm {
                fresh.load(take, muted: muted) { [weak self, weak fresh] in fresh?.rest(); if let self, self.pane === fresh { self.finished?() } }
                if let first {                                       // the film begins where it begins, and its poster waits below
                    let cover = CALayer()
                    cover.contents = first
                    cover.contentsGravity = .resize
                    cover.actions = Pane.still
                    fresh.picture.addSublayer(cover)
                    cover.frame = CGRect(origin: .zero, size: fit(fresh.size).size)
                    cover.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
                    DispatchQueue.main.asyncAfter(deadline: .now()+2) { cover.removeFromSuperlayer() }
                }
            }
            if way != .swap { zoom = 1; pan = CGPoint(x: 0, y: 1e6); before = (zoom, pan) }          // the top of a long one
            bring(fresh, light, way)
            then?(true)
        }
    }

    /// The frame of what is being drawn that is there now. No other one comes until somebody asks for it.
    func pause(_ folder: String) -> (CGImage?, Double?) {
        guard let live = pane.live, live.folder == folder, let now = pane.picture.contents, CFGetTypeID(now as CFTypeRef) == CGImage.typeID else { return (nil, nil) }
        turn?.cancel()
        pane.picture.removeAnimation(forKey: "frame")
        return (now as! CGImage, live.second)
    }

    /// One of its frames that was kept, back in its place.
    func pause(on frame: String) { load({ Pixels.picture(frame, side: 1600) }) { [self] in if let image = $0 { pane.picture.contents = image } } }

    /// The newest frame of what is being drawn. The first one arrives like any take.
    func show(frame path: String, folder: String, second: Double?, size: CGSize, first: Bool) {
        load({ Pixels.picture(path, side: 1600).flatMap { image in Pixels.light(image).map { (image, $0) } } }) { [self] made in
            guard let (image, light) = made else { return }
            if first || pane.live?.folder != folder {
                let fresh = Pane()
                fresh.size = size
                fresh.picture.contents = image
                zoom = 1; pan = CGPoint(x: 0, y: 1e6)
                bring(fresh, light, .arrive)
            } else {
                let a = CATransition()
                a.type = .fade; a.duration = 0.5; a.timingFunction = CAMediaTimingFunction(name: .linear)
                pane.picture.add(a, forKey: "frame")
                pane.picture.contents = image
                light_(light.room, 1.2)
            }
            pane.live = (folder, second)
        }
    }

    func clear() {
        turn?.cancel()
        pane.stop()
        pane.layer.removeFromSuperlayer()
        pane = Pane()
        panes.addSublayer(pane.layer)
        ground.contents = nil
    }

    /// Light comes first and the picture after it, the way a room looks when a lamp goes on.
    private func bring(_ fresh: Pane, _ light: (room: CGImage, glow: CGImage), _ way: Way) {
        let old = pane
        pane = fresh
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        CATransaction.setCompletionBlock { old.stop(); old.layer.removeFromSuperlayer() }
        panes.insertSublayer(fresh.layer, above: old.layer)
        arrange()
        let calm = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        old.layer.opacity = 0
        switch way {
        case .arrive:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.9, after: 0.34), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.5), forKey: "out")
            if calm {
                let grow = CABasicAnimation(keyPath: "transform.scale")
                grow.fromValue = 1.018; grow.toValue = 1; grow.duration = 1.5
                grow.timingFunction = CAMediaTimingFunction(controlPoints: 0.1, 0.7, 0.1, 1)
                fresh.layer.add(grow, forKey: "grow")
                glow.contents = light.glow
                let r = fit(fresh.size)
                glow.frame = r.insetBy(dx: -r.width/2, dy: -r.height/2)
                let shine = CAKeyframeAnimation(keyPath: "opacity")
                shine.values = [0, 1, 0]; shine.keyTimes = [0, 0.32, 1]; shine.duration = 1.5
                shine.timingFunctions = [CAMediaTimingFunction(name: .easeOut), CAMediaTimingFunction(name: .easeInEaseOut)]
                glow.add(shine, forKey: "shine")
            }
            light_(light.room, 1.5)
        case .swap:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.5), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.2, after: 0.45), forKey: "out")
            light_(light.room, 0.8)
        case .step:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.13), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.13, after: old.size == fresh.size ? 0.1 : 0), forKey: "out")
            light_(light.room, 0.4)
        }
        CATransaction.commit()
    }

    private func light_(_ image: CGImage, _ seconds: Double) {
        let a = CATransition()
        a.type = .fade; a.duration = seconds; a.timingFunction = CAAnimation.calm
        ground.add(a, forKey: "light")
        ground.contents = image
    }

    // Two takes side by side.

    func compare(_ take: Take?) {
        other?.stop()
        other?.layer.removeFromSuperlayer()
        other = nil
        line.isHidden = take == nil
        knob.isHidden = take == nil
        guard let take else { return }
        let side = Int(max(bounds.width, bounds.height)*scale), fresh = Pane()
        fresh.take = take
        fresh.size = CGSize(width: max(1, take.width), height: max(1, take.height))
        fresh.layer.backgroundColor = nil
        fresh.layer.mask = mask
        fresh.layer.masksToBounds = false
        other = fresh
        panes.addSublayer(fresh.layer)
        if take.isFilm { fresh.load(take, muted: true) { [weak fresh] in fresh?.rest() } }
        arrows.contents = NSImage(systemSymbolName: "chevron.left.chevron.right", accessibilityDescription: nil)?
            .withSymbolConfiguration(.init(pointSize: 10, weight: .bold).applying(.init(paletteColors: [NSColor(white: 0.1, alpha: 1)])))
        needsLayout = true
        loader.async {
            let image = Pixels.still(take, side: side)
            DispatchQueue.main.async { fresh.picture.contents = image }
        }
    }

    func divide(at x: Double) { split = min(0.985, max(0.015, x)); needsLayout = true }

    // Films.

    var players: [AVPlayer] { [pane.player, other?.player].compactMap { $0 } }

    func play(_ on: Bool) {
        guard on else { players.forEach { $0.pause() }; framed?(); return }
        pane.closer(nil)
        if let p = pane.player, let length = p.currentItem?.duration.seconds, length.isFinite, p.currentTime().seconds >= length-0.05 { seek(0) }
        pane.wake(); other?.wake()
        players.forEach { $0.play() }
    }

    func seek(_ time: Double) {
        pane.wake(); other?.wake()
        if bench == nil { pane.closer(nil) }              // on the bench it stays until the next one is drawn
        for p in players {
            p.seek(to: CMTime(seconds: time, preferredTimescale: 6000), toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] done in
                if done { DispatchQueue.main.async { self?.framed?() } }
            }
        }
    }

    /// What the window shows round a spot, with a ring on it. How it stands is noted now, and it can be drawn elsewhere.
    func snapshot(_ spot: CGPoint, _ at: Double?, _ take: Take) -> () -> CGImage? {
        let r = (other?.take?.path == take.path ? other! : pane).layer.frame, v = bounds.intersection(r), wide = min(1600, v.width*scale)
        let near = pane.take?.path == take.path ? pane.closer : nil, f = pane.closerFrame
        return { Stage.snapshot(spot, at, take, r, v, wide, near, f.tile, f.near) }
    }
    private static func snapshot(_ spot: CGPoint, _ at: Double?, _ take: Take, _ r: CGRect, _ v: CGRect, _ wide: CGFloat, _ near: CGImage?, _ t: CGRect, _ part: CGRect) -> CGImage? {
        guard v.width > 8, v.height > 8 else { return nil }
        let k = wide/v.width
        guard let to = CGContext(data: nil, width: Int(wide), height: Int(v.height*k), bitsPerComponent: 8, bytesPerRow: 0, space: Pixels.sRGB, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        to.interpolationQuality = .high
        func put(_ image: CGImage, _ f: CGRect) { to.draw(image, in: CGRect(x: (f.minX-v.minX)*k, y: Double(to.height)-(f.maxY-v.minY)*k, width: f.width*k, height: f.height*k)) }
        guard let whole = at.map({ Pixels.frame(take.media, at: $0, side: 4096, exact: true) }) ?? Pixels.picture(take.media, side: 4096) else { return nil }
        put(whole, r)
        if let near {
            to.saveGState()
            to.clip(to: CGRect(x: (r.minX+t.minX-v.minX)*k, y: Double(to.height)-(r.minY+t.maxY-v.minY)*k, width: t.width*k, height: t.height*k))
            put(near, part.offsetBy(dx: r.minX+t.minX, dy: r.minY+t.minY))
            to.restoreGState()
        }
        let p = CGPoint(x: (r.minX+spot.x*r.width-v.minX)*k, y: Double(to.height)-(r.minY+spot.y*r.height-v.minY)*k)
        to.setStrokeColor(CGColor(srgbRed: 1, green: 0.55, blue: 0.15, alpha: 1)); to.setLineWidth(4)
        to.strokeEllipse(in: CGRect(x: p.x-16, y: p.y-16, width: 32, height: 32))
        return to.makeImage()
    }

    // Hands.

    func zoom(to new: Double, around p: CGPoint? = nil) {
        if bench != nil { neared?(new/zoom); return }
        let p = p ?? CGPoint(x: bounds.midX, y: bounds.midY), was = zoom
        zoom = min(most, max(1, new))
        let k = zoom/was, c = CGPoint(x: bounds.midX, y: bounds.midY)
        pan = CGPoint(x: (p.x-c.x)*(1-k)+pan.x*k, y: (p.y-c.y)*(1-k)+pan.y*k)
        hold()
        needsLayout = true
        sharpen()
    }

    /// How close it goes. Past the last dot there is nothing more to see, unless the engine draws it.
    private var most: Double {
        if reaches { return 40 }
        guard let take = pane.take, take.width > 0 else { return 4 }
        return max(2, 3*Double(take.width)/Double(max(1, fit(pane.size).width/zoom)*scale))
    }

    /// The part of the picture in the window and a little round it, when that is closer than the dots of the picture.
    func close() -> (box: CGRect, size: CGSize)? {
        let r = pane.layer.frame, v = bounds.insetBy(dx: -bounds.width*0.07, dy: -bounds.height*0.07)
        guard let take = pane.take, other == nil, zoom > 1.02, r.width*scale > Double(take.width)*1.1 else { return nil }
        let k = min(1, 3400/(max(v.width, v.height)*scale))*scale
        return (CGRect(x: (v.minX-r.minX)/r.width, y: (v.minY-r.minY)/r.height, width: v.width/r.width, height: v.height/r.height), CGSize(width: v.width*k, height: v.height*k))
    }

    /// The picture does not leave its window.
    private func hold() {
        if zoom <= 1.001 { zoom = 1; if !isLong(pane.size) { pan = .zero; return } }
        let here = pan
        pan = .zero
        let r = fit(pane.size), x = max(0, (r.width-bounds.width)/2), y = max(0, (r.height-bounds.height)/2)
        pan = CGPoint(x: min(x, max(-x, here.x)), y: min(y, max(-y, here.y)))
    }

    /// Close up, the picture is read again with all its dots.
    private func sharpen() {
        for p in [pane, other].compactMap({ $0 }) {
            guard let take = p.take, !take.isFilm, let have = p.picture.contents else { continue }
            let want = min(Double(max(take.width, take.height)), max(p.layer.frame.width, p.layer.frame.height)*scale)
            if Double(max((have as! CGImage).width, (have as! CGImage).height)) < want*0.8 {
                loader.async {
                    let image = Pixels.picture(take.media, side: Int(want))
                    DispatchQueue.main.async { p.picture.contents = image }
                }
            }
        }
    }

    override func magnify(with event: NSEvent) { zoom(to: zoom*(1+event.magnification), around: convert(event.locationInWindow, from: nil)) }

    override func scrollWheel(with event: NSEvent) {
        if bench != nil { neared?(exp(Double(event.scrollingDeltaY)*(event.hasPreciseScrollingDeltas ? 0.004 : 0.08))); return }
        guard zoom > 1 || isLong(pane.size) else { return }
        pan.x += event.scrollingDeltaX; pan.y += event.scrollingDeltaY
        hold(); needsLayout = true
    }

    private func onLine(_ p: CGPoint) -> Bool { other != nil && abs(p.x-bounds.width*split) < 18 }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        tap?.cancel()
        if p.y < 44, other == nil || !onLine(p) {
            if event.clickCount == 2 { window?.performZoom(nil) } else { window?.performDrag(with: event) }
            return
        }
        down = p; hand = p
        dragging = onLine(p)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let from = down else { return }
        let p = convert(event.locationInWindow, from: nil)
        if bench != nil {
            if event.modifierFlags.contains(.option) { turned?(p.x-hand.x, p.y-hand.y); hand = p; down = CGPoint(x: -99, y: -99) }
            else if from.x > -90, hypot(p.x-from.x, p.y-from.y) > 4 { down = CGPoint(x: -99, y: -99) }
            return
        }
        if dragging { divide(at: p.x/bounds.width) }
        else if zoom > 1 { pan.x += event.deltaX; pan.y += event.deltaY; hold(); needsLayout = true; if hypot(p.x-from.x, p.y-from.y) > 4 { down = CGPoint(x: -99, y: -99) } }
        else if hypot(p.x-from.x, p.y-from.y) > 4 { down = nil; window?.performDrag(with: event) }
        moved?()
    }

    override func mouseUp(with event: NSEvent) {
        defer { down = nil; dragging = false }
        guard let down, down.x > -90, !dragging else { return }
        let p = convert(event.locationInWindow, from: nil)
        if bench != nil {                                 // the first click counts at once
            let r = pane.layer.frame
            if event.clickCount == 1 { pointed?(r.contains(p) ? CGPoint(x: (p.x-r.minX)/r.width, y: (p.y-r.minY)/r.height) : CGPoint(x: -1, y: -1), p) }
            return
        }
        if event.clickCount == 2 {
            let full = Double(pane.size.width)/Double(max(1, fit(pane.size).width/zoom))/scale
            zoom(to: zoom > 1.01 ? 1 : max(2, full), around: p)
            return
        }
        guard event.clickCount == 1 else { return }
        let work = DispatchWorkItem { [self] in
            let r = (pane(at: p) ?? pane).layer.frame
            guard r.contains(p) else { pointed?(CGPoint(x: -1, y: -1), p); return }
            pointed?(CGPoint(x: (p.x-r.minX)/r.width, y: (p.y-r.minY)/r.height), p)
        }
        tap = work
        DispatchQueue.main.asyncAfter(deadline: .now()+NSEvent.doubleClickInterval*0.6, execute: work)
    }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .activeAlways, .inVisibleRect, .cursorUpdate], owner: self))
        super.updateTrackingAreas()
    }
    override func mouseMoved(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        (onLine(p) ? NSCursor.resizeLeftRight : p.y > 44 && pane.picture.contents != nil && pane.layer.frame.contains(p) && hitTest(superview!.convert(event.locationInWindow, from: nil)) === self ? .crosshair : .arrow).set()
        super.mouseMoved(with: event)
    }
    override func cursorUpdate(with event: NSEvent) {}
}
