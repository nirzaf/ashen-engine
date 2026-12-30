import AppKit
import AVFoundation

/// Something being drawn, as the strip shows it: a take that is not finished yet.
struct Growing: Equatable {
    var id: String, title: String
    var width: Int, height: Int
    var frames: Int                                   // how many the whole has
    var done: [ClosedRange<Double>]                   // the parts that are drawn, from 0 to 1
    var film: Bool
}

/// All the work, newest first. The piece of work that is on stage lies open, the rest are stacks.
/// A film on stage opens into its own frames, and that is its timeline.
final class Strip: NSView {
    static let high: CGFloat = 60

    var picked: ((Take, Bool) -> Void)?                // and whether to lay it beside the one on stage
    var growing: ((Growing) -> Void)?
    var scrub: ((Double, NSEvent.EventType) -> Void)?
    var hovered: ((String, String)?) -> Void = { _ in }
    var toggled: (() -> Void)?

    private enum Kind { case take(Take), stack(Take, Int, String), growing(Growing), others }
    private struct Cell { var id: String; var x: CGFloat; var wide: CGFloat; var kind: Kind; var title: String; var group: Int }

    private final class Face {
        let root = CALayer(), under = [CALayer(), CALayer()], face = CALayer(), ring = CALayer(), length = CATextLayer()
        var key = "", frames: [CALayer] = [], id = ""
        init(_ scale: CGFloat) {
            for u in under { u.backgroundColor = CGColor(gray: 1, alpha: 0.2); u.cornerRadius = 6; u.cornerCurve = .continuous; root.addSublayer(u) }
            under[0].opacity = 0.5
            face.cornerRadius = 7; face.cornerCurve = .continuous; face.masksToBounds = true
            face.contentsGravity = .resizeAspectFill
            face.minificationFilter = .trilinear
            face.backgroundColor = CGColor(gray: 1, alpha: 0.07)
            ring.cornerRadius = 9; ring.cornerCurve = .continuous
            ring.borderColor = CGColor(gray: 1, alpha: 0.95); ring.borderWidth = 0
            length.font = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .semibold); length.fontSize = 10
            length.foregroundColor = CGColor(gray: 1, alpha: 0.95); length.contentsScale = scale; length.alignmentMode = .right
            length.shadowOpacity = 0.9; length.shadowRadius = 2.5; length.shadowOffset = .zero
            root.addSublayer(face); root.addSublayer(ring); face.addSublayer(length)
            for l in [root, face, ring, length]+under { l.actions = Pane.still }
        }
    }

    private let thumbs = Thumbs(), scroller = NSScrollView(), paper = Paper(), playhead = CALayer(), pins = CALayer()
    private var works: [Work] = [], aside: [Work] = [], others = false, far = 0, live: [Growing] = []
    private var cells: [Cell] = [], faces: [String: Face] = [:]
    private var on: String?, beside: String?, open: Int?
    private var reel: (path: String, count: Int, frames: [Int: CGImage]) = ("", 0, [:]), generator: AVAssetImageGenerator?
    private var grown: [String: [Int: CGImage]] = [:]  // frames of what is being drawn, by their place in it
    private(set) var found: [Found] = []
    private var time = 0.0, drag = false, last: CGFloat = 0

    private final class Paper: NSView {
        override var isFlipped: Bool { true }
        override var wantsUpdateLayer: Bool { true }
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
    private final class Wheel: NSClipView {}

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.masksToBounds = true
        layer?.cornerRadius = 18; layer?.cornerCurve = .continuous
        scroller.drawsBackground = false
        scroller.hasHorizontalScroller = false
        scroller.horizontalScrollElasticity = .allowed
        scroller.verticalScrollElasticity = .none
        scroller.contentView = Wheel()
        scroller.contentView.drawsBackground = false
        scroller.documentView = paper
        scroller.automaticallyAdjustsContentInsets = false
        paper.wantsLayer = true
        addSubview(scroller)
        scroller.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(forName: NSView.boundsDidChangeNotification, object: scroller.contentView, queue: nil) { [weak self] _ in self?.fill() }
        playhead.backgroundColor = .white; playhead.cornerRadius = 1.25
        playhead.shadowOpacity = 0.6; playhead.shadowRadius = 3; playhead.shadowOffset = .zero
        playhead.zPosition = 20; pins.zPosition = 21
        for l in [playhead, pins] { l.actions = Pane.still; paper.layer?.addSublayer(l) }
        playhead.isHidden = true
        setAccessibilityElement(true)
        setAccessibilityRole(.list)
        setAccessibilityLabel("Takes")
    }
    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    private var scale: CGFloat { window?.backingScaleFactor ?? 2 }
    private let top: CGFloat = 7                      // room above the pictures for the ring and the pins

    override func layout() {
        super.layout()
        let other = scroller.frame.width != bounds.width
        scroller.frame = bounds
        lay(false)
        if other { reveal(false) }
    }

    // What is in it.

    func set(works: [Work], aside: [Work], others: Bool, far: Int, live: [Growing], on: String?, beside: String?, found: [Found], calm: Bool) {
        let moved = on != self.on
        self.works = works; self.aside = aside; self.others = others; self.far = far; self.live = live; self.on = on; self.beside = beside; self.found = found
        open = works.first { w in w.takes.contains { $0.path == on } }?.id
        for id in grown.keys where !live.contains(where: { $0.id == id }) { grown[id] = nil }
        lay(!calm)
        if moved { reveal(!calm) }
    }

    /// A fresh frame of what is being drawn, at its place from 0 to 1.
    func grow(_ id: String, at: Double, path: String) {
        guard let g = live.first(where: { $0.id == id }) else { return }
        let n = slots(g), i = min(n-1, max(0, Int(at*Double(n))))
        guard grown[id]?[i] == nil else { return }
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let image = Pixels.picture(path, side: Thumbs.height*2) else { return }
            DispatchQueue.main.async {
                guard let self, self.live.contains(where: { $0.id == id }) else { return }
                self.grown[id, default: [:]][i] = image
                self.fill()
            }
        }
    }

    func set(time: Double) {
        self.time = time
        guard let cell = cells.first(where: { $0.id == on }), case .take(let take) = cell.kind, take.isFilm, take.seconds > 0 else { playhead.isHidden = true; return }
        playhead.isHidden = false
        playhead.frame = CGRect(x: cell.x+CGFloat(min(1, time/take.seconds))*cell.wide-1.25, y: top-4, width: 2.5, height: Strip.high+8)
    }

    // Where it all goes.

    private func wide(_ aspect: Double) -> CGFloat { (Strip.high*CGFloat(min(2.4, max(0.56, aspect)))).rounded() }
    private var reelWide: CGFloat { min(620, max(240, bounds.width*0.44)).rounded() }
    private func slots(_ g: Growing) -> Int { max(1, Int((reelWide/wide(Double(g.width)/Double(max(1, g.height)))).rounded(.up))) }

    private func lay(_ moving: Bool) {
        guard bounds.width > 0 else { return }
        let old = Dictionary(cells.map { ($0.id, $0.x) }, uniquingKeysWith: { a, _ in a }), was = scroller.contentView.bounds.minX
        var x: CGFloat = 14, out: [Cell] = []
        out.reserveCapacity(works.count+(others ? aside.count : 0)+(works.first { $0.id == open }?.takes.count ?? 0))
        // The other worktrees have one entry, and what they made comes out beside it when somebody opens it.
        if !aside.isEmpty { out.append(Cell(id: "others", x: x, wide: 40, kind: .others, title: "Other work", group: -2)); x += 40+16 }
        if others {
            for work in aside { x += stack(work, x, &out) }
            x += 24
        }
        for g in live {
            let w = g.film ? reelWide : wide(Double(g.width)/Double(max(1, g.height)))
            out.append(Cell(id: g.id, x: x, wide: w, kind: .growing(g), title: g.title, group: -1))
            x += w+18
        }
        for work in works {
            if work.id == open {
                for take in work.takes {
                    let mine = take.path == on || take.path == beside
                    let w = take.path == on && take.isFilm ? reelWide : wide(take.aspect)
                    if mine, out.last?.group == work.id { x += 5 }
                    out.append(Cell(id: take.path, x: x, wide: w, kind: .take(take), title: work.title, group: work.id))
                    x += w+3+(mine ? 5 : 0)
                }
                x += 15
            } else {
                x += stack(work, x, &out)
            }
        }
        cells = out
        paper.setFrameSize(NSSize(width: max(bounds.width, x+4), height: bounds.height))
        // What is on stage stays under the eye while everything round it makes room.
        var shift: CGFloat = 0
        if let id = on, let from = old[id], let cell = cells.first(where: { $0.id == id }), was > 1 || cell.x < from {
            let to = min(max(0, was+cell.x-from), max(0, paper.frame.width-bounds.width))
            shift = to-was
            if shift != 0 { scroller.contentView.setBoundsOrigin(NSPoint(x: to, y: 0)); scroller.reflectScrolledClipView(scroller.contentView) }
        }
        fill()
        if moving {
            for (id, face) in faces {
                guard let cell = cells.first(where: { $0.id == id }) else { continue }
                if let from = old[id] {
                    let d = from-cell.x+shift
                    guard abs(d) > 0.5 else { continue }
                    let a = CASpringAnimation(keyPath: "position.x")
                    a.stiffness = 220; a.damping = 27; a.duration = a.settlingDuration
                    a.fromValue = d; a.toValue = 0; a.isAdditive = true
                    face.root.add(a, forKey: "slide")
                } else {
                    face.root.add(CAAnimation.fade(0, 1, 0.4), forKey: "in")
                }
            }
        }
        set(time: time)
        pin()
    }

    /// A piece of work that is closed, and how much room it takes.
    private func stack(_ work: Work, _ x: CGFloat, _ out: inout [Cell]) -> CGFloat {
        let take = work.front, w = wide(take.aspect)
        out.append(Cell(id: take.path, x: x, wide: w, kind: work.takes.count > 1 ? .stack(take, work.takes.count, work.title) : .take(take), title: work.title, group: work.id))
        return w+(work.takes.count > 2 ? 18 : work.takes.count > 1 ? 15 : 12)
    }

    /// Bring what is on stage into sight.
    func reveal(_ moving: Bool) {
        guard let cell = cells.first(where: { $0.id == on }) else { return }
        let seen = scroller.contentView.bounds, margin: CGFloat = 90
        if cell.x-margin >= seen.minX && cell.x+cell.wide+margin <= seen.maxX { return }
        let to = min(max(0, cell.x+cell.wide/2-seen.width/2), max(0, paper.frame.width-seen.width))
        if moving {
            NSAnimationContext.runAnimationGroup { c in
                c.duration = 0.4
                c.timingFunction = CAAnimation.calm
                scroller.contentView.animator().setBoundsOrigin(NSPoint(x: to, y: 0))
            }
        } else { scroller.contentView.setBoundsOrigin(NSPoint(x: to, y: 0)) }
    }

    /// Only what can be seen has a layer.
    private func fill() {
        let seen = scroller.contentView.bounds.insetBy(dx: -160, dy: 0)
        var lo = 0, hi = cells.count
        while lo < hi { let mid = (lo+hi)/2; if cells[mid].x+cells[mid].wide < seen.minX { lo = mid+1 } else { hi = mid } }
        var keep = Set<String>()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        var i = lo
        while i < cells.count, cells[i].x < seen.maxX { keep.insert(cells[i].id); dress(cells[i]); i += 1 }
        for (id, face) in faces where !keep.contains(id) {
            face.root.removeFromSuperlayer()
            faces[id] = nil
        }
        CATransaction.commit()
    }

    private func dress(_ cell: Cell) {
        let face = faces[cell.id] ?? {
            let f = Face(scale)
            f.id = cell.id
            faces[cell.id] = f
            paper.layer?.addSublayer(f.root)
            return f
        }()
        face.root.frame = CGRect(x: cell.x, y: top, width: cell.wide, height: Strip.high)
        face.face.frame = face.root.bounds
        let mine = cell.id == on, near = cell.id == beside
        face.ring.frame = face.root.bounds.insetBy(dx: -3, dy: -3)
        face.ring.borderWidth = mine || near ? 2 : 0
        face.ring.borderColor = near ? CGColor(srgbRed: 1, green: 0.76, blue: 0.47, alpha: 1) : CGColor(gray: 1, alpha: 0.95)
        var take: Take?, stack = 0, length = ""
        switch cell.kind {
        case .take(let t): take = t
        case .stack(let t, let n, _): take = t; stack = min(2, n-1)
        case .growing(let g): grow(face, g)
        case .others: entry(face)
        }
        for (k, u) in face.under.enumerated() {
            let d = CGFloat(2-k)
            u.isHidden = stack < 2-k
            u.frame = CGRect(x: d*3.5, y: d*4, width: cell.wide, height: Strip.high-d*8)
        }
        guard let take else { return }
        let reeled = mine && take.isFilm
        if take.isFilm, !reeled { length = Strip.clock(take.seconds) }
        face.length.isHidden = length.isEmpty
        if !length.isEmpty { face.length.string = length; face.length.frame = CGRect(x: 0, y: Strip.high-16, width: cell.wide-6, height: 13) }
        if reeled { unroll(take, face, cell.wide) } else if !face.frames.isEmpty { face.frames.forEach { $0.removeFromSuperlayer() }; face.frames = [] }
        let key = thumbs.key(take)
        if face.key != key {
            face.key = key
            face.face.contents = nil
            if let ready = thumbs.ready(take) { face.face.contents = ready } else {
                thumbs.want(take) { [weak self, weak face] image in
                    guard let face, face.key == key else { return }
                    face.face.contents = image
                    face.face.add(CAAnimation.fade(0.2, 1, 0.22), forKey: "in")
                    _ = self
                }
            }
        }
    }

    /// The door to what others make: how many pieces of work there are, and a light while something is drawn there.
    private func entry(_ face: Face) {
        face.length.isHidden = true
        let key = "\(aside.count) \(others) \(far > 0)"
        guard face.key != key else { return }
        face.key = key
        let (count, open, busy) = (aside.count, others, far > 0)
        let image = NSImage(size: NSSize(width: 40, height: Strip.high), flipped: false) { _ in
            let symbol = NSImage(systemSymbolName: open ? "chevron.left" : "square.stack", accessibilityDescription: nil)?
                .withSymbolConfiguration(.init(pointSize: 15, weight: .medium).applying(.init(paletteColors: [.white])))
            if let symbol { symbol.draw(at: NSPoint(x: 20-symbol.size.width/2, y: 36-symbol.size.height/2), from: .zero, operation: .sourceOver, fraction: 0.85) }
            let words = NSAttributedString(string: count > 999 ? "999+" : "\(count)", attributes: [.font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .medium), .foregroundColor: NSColor(white: 1, alpha: 0.85)])
            words.draw(at: NSPoint(x: 20-words.size().width/2, y: 9))
            if busy { NSColor(srgbRed: 1, green: 0.7, blue: 0.38, alpha: 1).setFill(); NSBezierPath(ovalIn: NSRect(x: 29, y: 48, width: 6, height: 6)).fill() }
            return true
        }
        face.face.contentsGravity = .resize
        face.face.contents = image.layerContents(forContentsScale: scale)
    }

    private func layers(_ n: Int, _ face: Face, _ wide: CGFloat, _ each: CGFloat) {
        while face.frames.count < n {
            let l = CALayer()
            l.contentsGravity = .resizeAspectFill; l.masksToBounds = true; l.minificationFilter = .trilinear
            l.actions = Pane.still
            face.face.insertSublayer(l, below: face.length)
            face.frames.append(l)
        }
        while face.frames.count > n { face.frames.removeLast().removeFromSuperlayer() }
        for (i, l) in face.frames.enumerated() { l.frame = CGRect(x: CGFloat(i)*each, y: 0, width: each+0.5, height: Strip.high) }
    }

    /// A film lies open as its own frames.
    private func unroll(_ take: Take, _ face: Face, _ wide: CGFloat) {
        let n = max(1, Int((wide/self.wide(take.aspect)).rounded(.up))), each = wide/CGFloat(n), key = thumbs.key(take)
        layers(n, face, wide, each)
        if reel.path != key || reel.count != n {
            generator?.cancelAllCGImageGeneration()
            let same = reel.path == key
            reel = (key, n, [:])
            _ = same
            let g = Pixels.frames(of: take.media, side: Int(Double(Thumbs.height)*max(1, take.aspect)), loose: take.seconds/Double(n)/3)
            generator = g
            guard take.seconds > 0 else { return }           // nobody knows how long it is
            let times = (0..<n).map { CMTime(seconds: take.seconds*(Double($0)+0.5)/Double(n), preferredTimescale: 600) }
            g.generateCGImagesAsynchronously(forTimes: times.map { NSValue(time: $0) }) { [weak self] asked, image, _, _, _ in
                guard let image else { return }
                let i = Int((asked.seconds/take.seconds*Double(n)).rounded(.down))
                DispatchQueue.main.async {
                    guard let self, self.reel.path == key, self.reel.count == n else { return }
                    self.reel.frames[i] = image
                    guard let face = self.faces[take.path], i < face.frames.count else { return }
                    face.frames[i].contents = image
                    face.frames[i].add(CAAnimation.fade(0, 1, 0.25), forKey: "in")
                }
            }
        }
        for (i, l) in face.frames.enumerated() { l.contents = reel.frames[i] }
    }

    /// What is being drawn fills in from where it is drawn.
    private func grow(_ face: Face, _ g: Growing) {
        face.length.isHidden = true
        face.key = ""
        let n = g.film ? slots(g) : 1, wide = face.root.bounds.width, each = wide/CGFloat(n)
        layers(n, face, wide, each)
        let have = grown[g.id] ?? [:]
        for (i, l) in face.frames.enumerated() {
            let mid = (Double(i)+0.5)/Double(n), drawn = g.done.contains { $0.contains(mid) } || !g.film
            l.contents = have[i] ?? (drawn ? have.min { abs($0.key-i) < abs($1.key-i) }?.value : nil)
            l.opacity = have[i] != nil || drawn ? 1 : 0
        }
    }

    // What Ashen found in a film stands on its frames.

    private func pin() {
        pins.sublayers?.forEach { $0.removeFromSuperlayer() }
        guard let cell = cells.first(where: { $0.id == on }), case .take(let take) = cell.kind, take.isFilm, take.seconds > 0 else { return }
        for f in found {
            let x = cell.x+CGFloat(min(1, f.at/take.seconds))*cell.wide, color = f.wrong ? CGColor(srgbRed: 1, green: 0.66, blue: 0.3, alpha: 1) : CGColor(gray: 1, alpha: 0.9)
            let stem = CALayer(), head = CALayer()
            stem.frame = CGRect(x: x-0.75, y: top, width: 1.5, height: Strip.high)
            stem.backgroundColor = color.copy(alpha: 0.75)
            head.frame = CGRect(x: x-4.5, y: top-4.5, width: 9, height: 9)
            head.cornerRadius = 4.5; head.backgroundColor = color
            head.shadowOpacity = 0.5; head.shadowRadius = 2; head.shadowOffset = .zero
            pins.addSublayer(stem); pins.addSublayer(head)
        }
    }

    /// Where a second of the open film is in the strip.
    func x(of t: Double) -> CGFloat? {
        guard let cell = cells.first(where: { $0.id == on }), case .take(let take) = cell.kind, take.seconds > 0 else { return nil }
        return cell.x+CGFloat(min(1, t/take.seconds))*cell.wide-scroller.contentView.bounds.minX
    }

    static func clock(_ s: Double) -> String { Drawer.length(s) }

    // Hands.

    private func cell(at p: NSPoint) -> Cell? {
        let x = p.x+scroller.contentView.bounds.minX
        return cells.first { x >= $0.x-2 && x <= $0.x+$0.wide+2 }
    }

    /// Every click is the strip's own, also the one that brings the window forward.
    override func hitTest(_ point: NSPoint) -> NSView? { super.hitTest(point) == nil ? nil : self }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        guard let cell = cell(at: p) else { return }
        drag = false
        if cell.id == on, case .take(let take) = cell.kind, take.isFilm {
            drag = true
            send(event, cell, take)
            return
        }
        switch cell.kind {
        case .take(let t), .stack(let t, _, _): picked?(t, event.modifierFlags.contains(.option))
        case .growing(let g): growing?(g)
        case .others: toggled?()
        }
    }

    private func send(_ event: NSEvent, _ cell: Cell, _ take: Take) {
        let x = convert(event.locationInWindow, from: nil).x+scroller.contentView.bounds.minX
        var t = Double(min(1, max(0, (x-cell.x)/cell.wide)))*take.seconds
        if let near = found.min(by: { abs($0.at-t) < abs($1.at-t) }), abs(near.at-t)/take.seconds*Double(cell.wide) < 7 { t = near.at }
        scrub?(t, event.type)
    }

    override func mouseDragged(with event: NSEvent) {
        if drag, let cell = cells.first(where: { $0.id == on }), case .take(let take) = cell.kind { send(event, cell, take) }
    }
    override func mouseUp(with event: NSEvent) {
        if drag, let cell = cells.first(where: { $0.id == on }), case .take(let take) = cell.kind { send(event, cell, take) }
        drag = false
    }

    override func scrollWheel(with event: NSEvent) {
        // A wheel that only turns up and down leafs sideways here.
        if event.scrollingDeltaX == 0, event.scrollingDeltaY != 0, !event.hasPreciseScrollingDeltas || event.phase == [] && event.momentumPhase == [] {
            let b = scroller.contentView.bounds
            scroller.contentView.setBoundsOrigin(NSPoint(x: min(max(0, b.minX-event.scrollingDeltaY*(event.hasPreciseScrollingDeltas ? 1 : 24)), max(0, paper.frame.width-b.width)), y: 0))
        } else { scroller.scrollWheel(with: event) }
        hover(event)
    }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self))
        super.updateTrackingAreas()
    }
    override func mouseMoved(with event: NSEvent) { hover(event); super.mouseMoved(with: event) }
    override func mouseExited(with event: NSEvent) { hovered(nil) }

    private func hover(_ event: NSEvent) {
        guard let cell = cell(at: convert(event.locationInWindow, from: nil)) else { hovered(nil); return }
        switch cell.kind {
        case .take(let t): hovered((cell.title, Words.ago(t.date)))
        case .stack(let t, let n, _): hovered((cell.title, "\(n) takes, \(Words.ago(t.date))"))
        case .growing(let g): hovered((g.title, "Being drawn"))
        case .others: hovered(("Other work", door))
        }
    }
    private var door: String { "\(aside.count) \(aside.count == 1 ? "piece" : "pieces") from other worktrees"+(far > 0 ? ", \(far) being drawn" : "") }

    // For who does not see it: every piece of work is a button.

    private final class Said: NSAccessibilityElement {
        var act: () -> Void = {}
        override func accessibilityPerformPress() -> Bool { act(); return true }
    }
    private var spoken: [Said] = []          // held here, because who reads it only borrows it
    override func accessibilityChildren() -> [Any]? {
        spoken = cells.prefix(200).map { cell in
            let one = Said()
            one.setAccessibilityRole(.button)
            one.setAccessibilityParent(self)
            one.setAccessibilityEnabled(true)
            one.setAccessibilityFrameInParentSpace(CGRect(x: cell.x-scroller.contentView.bounds.minX, y: bounds.height-top-Strip.high, width: cell.wide, height: Strip.high))
            switch cell.kind {
            case .take(let t): one.setAccessibilityLabel("\(cell.title), \(Words.ago(t.date))\(cell.id == on ? ", on stage" : "")"); one.act = { [weak self] in self?.picked?(t, false) }
            case .stack(let t, let n, _): one.setAccessibilityLabel("\(cell.title), \(n) takes, \(Words.ago(t.date))"); one.act = { [weak self] in self?.picked?(t, false) }
            case .growing(let g): one.setAccessibilityLabel("\(g.title), being drawn"); one.act = { [weak self] in self?.growing?(g) }
            case .others: one.setAccessibilityLabel("Other work, \(door)"); one.act = { [weak self] in self?.toggled?() }
            }
            return one
        }
        return spoken
    }
}
