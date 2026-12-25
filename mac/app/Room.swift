import AppKit
import AVFoundation
import SwiftUI

/// A piece of SwiftUI that floats over the picture and is only as large as it looks.
final class Float<Content: View>: NSHostingView<Content> {
    var touch = true, solid = false                                  // solid: nothing behind it can be reached
    override func hitTest(_ point: NSPoint) -> NSView? { touch && alphaValue > 0.1 ? super.hitTest(point) ?? (solid ? self : nil) : nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var safeAreaInsets: NSEdgeInsets { .init() }            // it says itself where it stands
    override var mouseDownCanMoveWindow: Bool { false }
}

/// The foot of the room grows darker while words stand on it.
final class Dusk: NSView {
    override init(frame: NSRect) {
        super.init(frame: frame)
        let fall = CAGradientLayer()
        fall.colors = [0, 0.05, 0.2, 0.42, 0.62].map { CGColor(gray: 0, alpha: $0) }
        fall.locations = [0, 0.25, 0.5, 0.75, 1]
        layer = fall
        wantsLayer = true
    }
    required init?(coder: NSCoder) { fatalError() }
    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

/// The window: the picture, what floats over it, and what follows from what the engine makes.
final class Room: NSView {
    private let library = Library(), stage = Stage(), strip = Strip(), looks = Looks()
    private var plate: NSView!, name: Float<Name>!, status: Float<Status>!, actions: Float<Actions>!, bubble: Float<Bubble>!
    private var pointed: Float<Pointed>?, welcome: Float<Welcome>?
    private let spot = CALayer(), dusk = Dusk()
    private var bubbleX: NSLayoutConstraint!, statusUp: NSLayoutConstraint!, statusDown: NSLayoutConstraint!

    private var works: [Work] = [], runs: [Running] = [], films: [Drawing] = []
    private enum On: Equatable { case nothing, take(String), live(String) }
    private var on = On.nothing, take: Take?, beside: Take?
    private var news: Float<News>?, fresh: URL?, stop: () -> Void = {}                                          // the update and what it brought
    private var renews = UserDefaults.standard.bool(forKey: "renew"), changing = false, held = false, unasked = false, spared: String?
    private var adopts: String?                        // the Ashen that was here before the app and is to be brought up to date
    private var copiedFor: String?                     // the folder whose line was copied
    private var following = true { didSet { if looks.live != following { looks.live = following }; if following { looks.waiting = false } } }
    private let finer = Closer()
    private var look: DispatchWorkItem?, asked: Closer.Ask?, quiet: DispatchWorkItem?
    private var piece: String?, pictured = 0.0
    private var arrived = Date.distantPast, next: Timer?, until = Date.distantPast
    private var clock: Timer?, hide: Timer?, minute: Timer?, ticks: (AVPlayer, Any)?
    private var bright = false, pointer = false, resume = false
    private var mark: (spot: CGPoint, at: Double?, take: Take)?

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        addSubview(stage)
        addSubview(dusk)
        plate = Room.plate(strip)
        name = Float(rootView: Name(face: looks)); status = Float(rootView: Status(face: looks))
        actions = Float(rootView: Actions(face: looks)); bubble = Float(rootView: Bubble(face: looks))
        name.touch = false; bubble.touch = false
        for v in [plate!, name!, status!, actions!, bubble!] { v.translatesAutoresizingMaskIntoConstraints = false; addSubview(v) }
        statusUp = status.bottomAnchor.constraint(equalTo: plate.topAnchor, constant: -10)
        statusDown = status.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12)
        bubbleX = bubble.centerXAnchor.constraint(equalTo: leadingAnchor, constant: 200)
        bubbleX.priority = .defaultHigh
        NSLayoutConstraint.activate([
            plate.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12), plate.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            plate.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12), plate.heightAnchor.constraint(equalToConstant: Strip.high+14),
            name.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 26), name.bottomAnchor.constraint(equalTo: plate.topAnchor, constant: -10),
            name.trailingAnchor.constraint(lessThanOrEqualTo: status.leadingAnchor, constant: -12),
            actions.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12), actions.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            status.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12), statusDown,
            bubble.bottomAnchor.constraint(equalTo: name.topAnchor, constant: -4), bubbleX,
            bubble.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 12), bubble.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -12),
        ])
        name.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        for v in [plate!, name!, actions!, bubble!, dusk] { v.alphaValue = 0 }
        spot.frame = CGRect(x: 0, y: 0, width: 16, height: 16)
        spot.cornerRadius = 8; spot.borderWidth = 2; spot.borderColor = .white
        spot.backgroundColor = CGColor(srgbRed: 1, green: 0.66, blue: 0.3, alpha: 0.9)
        spot.shadowOpacity = 0.6; spot.shadowRadius = 5; spot.shadowOffset = .zero
        spot.isHidden = true
        spot.actions = Pane.still
        stage.layer?.addSublayer(spot)
        wire()
    }
    required init?(coder: NSCoder) { fatalError() }
    override var isFlipped: Bool { true }

    private static func plate(_ strip: NSView) -> NSView {
        #if compiler(>=6.2)
        if #available(macOS 26, *) {
            let glass = NSGlassEffectView()
            glass.cornerRadius = 18
            glass.contentView = strip
            return glass
        }
        #endif
        let old = NSVisualEffectView()
        old.material = .hudWindow; old.blendingMode = .withinWindow; old.state = .active
        old.wantsLayer = true
        old.layer?.cornerRadius = 18; old.layer?.cornerCurve = .continuous; old.layer?.masksToBounds = true
        strip.autoresizingMask = [.width, .height]
        strip.frame = old.bounds
        old.addSubview(strip)
        return old
    }

    override func layout() { super.layout(); stage.frame = bounds; dusk.frame = CGRect(x: 0, y: max(0, bounds.height-300), width: bounds.width, height: min(300, bounds.height)) }

    private func wire() {
        library.changed = { [weak self] works, new in self?.changed(works, new) }
        library.live = { [weak self] runs, films in self?.live(runs, films) }
        stage.pointed = { [weak self] spot, p in self?.point(spot, p) }
        stage.framed = { [weak self] in self?.settle(); self?.nearer() }
        library.edited = { [weak self] name in self?.edited(name) }
        stage.finished = { [weak self] in self?.looks.playing = false; self?.strip.set(time: 0) }
        strip.picked = { [weak self] take, both in
            guard let self else { return }
            if both || (self.beside != nil && take.path != self.take?.path) { self.lay(beside: take) } else { self.choose(take) }
        }
        strip.growing = { [weak self] g in self?.following = true; self?.watch(g.id) }
        strip.scrub = { [weak self] t, kind in self?.scrub(t, kind) }
        strip.hovered = { [weak self] h in
            guard let self, self.looks.hover?.0 != h?.0 || self.looks.hover?.1 != h?.1 else { return }
            self.looks.hover = h
        }
        looks.play = { [weak self] in self?.playPause() }
        looks.mute = { [weak self] in self?.mute() }
        looks.compare = { [weak self] in self?.compare() }
        looks.newest = { [weak self] in self?.newest() }
        looks.choose = { [weak self] in self?.chooseFolder() }
        looks.copy = { [weak self] in Room.copy(Words.invite(self?.looks.folder)) }
        looks.settle = { [weak self] in self?.setUp() }
        looks.adopt = { [weak self] in if let one = self?.looks.here.first { self?.adopt(one.folder) } }
        looks.accept = { [weak self] in self?.accept() }
        looks.send = { [weak self] in self?.send() }
        looks.drop = { [weak self] in self?.unpoint() }
    }

    // The folder.

    func open(_ folder: String?) {
        guard let folder else { empty(true); search(); return }
        let home = Folder.main(of: folder)
        Folder.last = home
        looks.folder = home
        on = .nothing; take = nil; following = true
        library.open(home)
    }

    @objc func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.prompt = "Watch"
        panel.message = "Choose the folder where Ashen lives. It is the one with run.sh in it."
        panel.beginSheetModal(for: window!) { [weak self] answer in
            guard answer == .OK, let path = panel.url?.path else { return }
            guard let self, Folder.isEngine(path) else { self?.say("That folder has no Ashen in it"); return }
            if self.looks.folder == nil, Engine.packed != nil, let one = Engine.there(path) { self.found([one]+self.looks.here.filter { $0.folder != one.folder }) } else { self.stage.clear(); self.open(path) }
        }
    }

    /// Before anything is put down: this Mac may have an Ashen already.
    private func search() {
        guard Engine.packed != nil else { return }
        looks.looking = true
        DispatchQueue.global(qos: .userInitiated).async {
            let here = Engine.here()
            DispatchQueue.main.async { [self] in
                looks.looking = false
                guard looks.folder == nil, !looks.settling else { return }
                found(here)
            }
        }
    }

    /// The first one is used at once when there is nothing to bring. Otherwise the person decides.
    private func found(_ here: [Engine.Here]) {
        if let one = here.first, Engine.isOurs(one.folder), !Engine.isBehind(one.folder) { open(one.folder) } else { looks.here = here }
    }

    /// Use an Ashen that is here already, and first bring it up to date.
    private func adopt(_ folder: String) {
        looks.step = .engine
        card()
        adopts = Folder.main(of: folder); renews = true
        open(folder)
    }

    /// Put down the engine the app carries and draw the first film with it. `why` says why an Ashen that is here was left as it is.
    private func setUp(_ why: String? = nil) {
        guard !looks.settling else { return }
        looks.settling = true; looks.trouble = nil
        DispatchQueue.global(qos: .userInitiated).async {
            let made = Result { try Engine.install() }
            DispatchQueue.main.async { [self] in
                switch made {
                case .success(let folder):
                    if let why { done("\(why) a new one is in \((folder as NSString).abbreviatingWithTildeInPath).", title: "A new Ashen is ready") }
                    open(folder)
                    Engine.first(in: folder) { [weak self] well in
                        self?.looks.settling = false
                        if !well { self?.say("The first film did not finish. Ask your agent for one") }
                    }
                case .failure(let error):
                    looks.settling = false
                    if why != nil { failed("A new Ashen could not be set up", error.localizedDescription) { [weak self] in self?.setUp(why) } }
                    looks.trouble = "That did not work. \(error.localizedDescription)"
                }
            }
        }
    }

    /// The next thing worth doing: the line for the agent while there is only the first film.
    private func suggest() {
        let folder = looks.folder
        let next: Offer? = held ? .wait : folder.map { Engine.isBehind($0) && !Engine.isOurs($0) } == true ? .renew : Engine.packed != nil && works.count == 1 && works[0].takes.count == 1 && folder != copiedFor ? .ask : nil
        if looks.offer != next { looks.offer = next }
        proceed()
    }

    private func accept() {
        guard let folder = looks.folder else { return }
        switch looks.offer {
        case .ask: copyInvite(); copiedFor = folder; suggest()
        case .wait: looks.step = .waiting; card()
        case .renew: adopts = folder; spared = nil; proceed()
        case nil: break
        }
    }

    // A newer Ashen: first the app, then the engine. Nothing that is being drawn is disturbed.

    /// Every hour, when the Mac wakes and when somebody comes back to the app. `Update` knows when a day is over.
    func keepLooking() {
        looks.update = { [weak self] in self?.update() }
        looks.later = { [weak self] in self?.later() }
        looks.hush = { [weak self] in self?.hush() }
        let hourly = Timer.scheduledTimer(withTimeInterval: 3600, repeats: true) { [weak self] _ in self?.lookForUpdate() }
        hourly.tolerance = 300
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now()+15) { self?.lookForUpdate() }          // the network needs a moment too
        }
        if renews { looks.step = .engine; card(); if looks.folder == nil { proceed() } }
        lookForUpdate()
    }

    func lookForUpdate() {
        guard looks.step == nil, fresh == nil, !unasked, !looks.settling, pointed == nil else { return }
        Update.look { [weak self] found in
            guard let self, self.looks.step == nil, self.pointed == nil, case .newer(let newest) = found else { return }
            self.looks.release = newest
            if Update.isSilent { self.updateQuietly() } else { self.looks.step = .news; self.card() }
        }
    }
    @objc func lookNow() {
        if held { looks.step = .waiting; card(); return }
        if unasked { stop(); stop = {}; unasked = false }
        guard looks.step == nil else { return }
        Update.look(now: true) { [weak self] found in
            guard let self else { return }
            switch found {
            case .newer(let newest): self.looks.release = newest; self.looks.step = .news
            case .same: self.looks.release = Engine.newest; self.looks.step = .done(nil)
            case .nobody:
                self.looks.again = { [weak self] in self?.looks.step = nil; self?.lookNow() }
                self.looks.step = .failed("The download page is out of reach", "Check your internet connection. The Ashen you have keeps working.")
            }
            self.card()
        }
    }
    @objc func lookDaily(_ item: NSMenuItem) { Update.isDaily.toggle(); item.state = Update.isDaily ? .on : .off }
    @objc func updateSilently(_ item: NSMenuItem) { Update.isSilent.toggle(); item.state = Update.isSilent ? .on : .off }

    /// Without a card until the new app is there. What fails is tried again later.
    private func updateQuietly() {
        unasked = true
        stop = Update.fetch({ _ in }, { [weak self] made in
            guard let self else { return }
            guard self.unasked else { if case .success(let app) = made { Update.forget(app) }; return }
            if case .success(let app) = made { self.fresh = app; self.proceed() } else { self.unasked = false; Update.again() }
        })
    }

    private func update() {
        looks.step = .getting(0)
        card()
        stop = Update.fetch({ [weak self] part in
            guard let self, case .getting(let now) = self.looks.step, part-now >= 0.01 || part == 1 else { return }
            self.looks.step = .getting(part)
        }, { [weak self] made in
            guard let self else { return }
            guard case .getting = self.looks.step else { if case .success(let app) = made { Update.forget(app) }; return }          // Later was quicker
            switch made {
            case .success(let app): self.fresh = app; self.proceed()
            case .failure(let error): self.failed("The update did not come through", "\(error.localizedDescription) The Ashen you have is as it was and keeps working.") { [weak self] in self?.update() }
            }
        })
    }

    private func failed(_ title: String, _ why: String, _ again: @escaping () -> Void) {
        looks.again = again
        looks.step = .failed(title, why)
        card()
    }

    /// Whether the engine in a folder is to be exchanged. One without a version, or in git, only when the person said so.
    private func isDue(_ folder: String) -> Bool { adopts == folder ? Engine.isBehind(folder) || Engine.isGit(folder) : Engine.isOurs(folder) && Engine.isBehind(folder) }

    /// Go on with whatever is next, or wait until nothing is drawn and nobody types.
    private func proceed() {
        guard !changing, !looks.settling, fresh != nil || renews || looks.folder.map(isDue) == true && looks.folder != spared else { return }
        if fresh == nil, let step = looks.step, step != .engine, step != .waiting { return }          // one thing at a time
        guard let folder = looks.folder else { if fresh != nil { renews = false; change() } else { done(nil) }; return }
        changing = true
        library.drawing { [weak self] busy in
            guard let self else { return }
            self.changing = false
            guard folder == self.looks.folder else { return self.proceed() }
            if busy || self.pointed != nil {
                if self.fresh == nil { self.looks.release = Engine.newest }
                if !self.held { self.held = true; self.looks.offer = .wait; if !self.unasked { self.looks.step = .waiting; self.card() } }
                return
            }
            if self.held { self.held = false; self.suggest(); return }
            if self.fresh != nil { self.change() } else if self.isDue(folder) { self.renew(folder) } else if Engine.isOurs(folder) { self.done(nil) } else {
                self.done(Engine.isBehind(folder) ? "The engine in this folder is an older one. Choose Update and Use It to bring it up to date." : "This folder has an engine of its own. Your agent updates it with ./run.sh update.", title: "The app is up to date")
            }
        }
    }

    private func done(_ words: String?, _ kept: Engine.Kept? = nil, title: String = "You are up to date") {
        renews = false; adopts = nil
        Update.looked()
        looks.release = Engine.newest
        looks.step = .done(words, kept, title: title)
        card()
        suggest()
    }

    private func change() {
        guard let app = fresh else { return }
        fresh = nil
        changing = true
        looks.step = .getting(1)
        card()
        Update.change(to: app) { [weak self] error in
            self?.changing = false
            self?.failed("The update did not come through", error.localizedDescription) { [weak self] in self?.update() }
        }
    }

    private func renew(_ folder: String) {
        changing = true
        looks.step = .engine
        card()
        var given = false                                // up, by the person, while it waited
        DispatchQueue.global(qos: .userInitiated).async {
            let made = Result { try Engine.renew(folder) { end in
                DispatchQueue.main.async { [self] in
                    if let end {
                        stop = { given = true; end() }
                        looks.release = Engine.newest; looks.step = .waiting
                        card()
                    } else { stop = {}; if looks.step == .waiting { looks.step = .engine } }
                }
            } }
            DispatchQueue.main.async { [self] in
                changing = false; renews = false; adopts = nil
                switch made {
                case .success(let kept): done(nil, kept)
                case .failure where given: break
                case .failure(let error) where Engine.isGit(folder):
                    let place = (folder as NSString).abbreviatingWithTildeInPath
                    setUp(error is Engine.Unset ? "Your Ashen in \(place) has the new version, but its setup did not finish. The next command there tries again, and" : "\(Room.reason(error)), so your Ashen in \(place) stays as it is and")
                case .failure(let error):
                    spared = folder
                    failed("The engine could not be updated", "\(Room.reason(error)). The one you have is as it was and keeps working.") { [weak self] in self?.spared = nil; self?.adopts = folder; self?.looks.step = .engine; self?.proceed() }
                }
            }
        }
    }

    private func later() {
        stop(); stop = {}
        if let app = fresh { Update.forget(app); fresh = nil }
        if looks.folder.map(Engine.isBehind) == true { spared = looks.folder }
        renews = false; adopts = nil; held = false; unasked = false
        Update.later()
        hush()
        suggest()
    }

    private func hush() {
        looks.step = nil
        news?.touch = false
        window?.makeFirstResponder(stage)
    }

    private static func reason(_ error: Error) -> String { error.localizedDescription.trimmingCharacters(in: CharacterSet(charactersIn: ".")) }

    /// The card stands over everything else.
    private func card() {
        if news == nil {
            let n = Float(rootView: News(face: looks))
            n.sizingOptions = []
            n.solid = true
            n.frame = bounds; n.autoresizingMask = [.width, .height]
            news = n
        }
        unpoint()
        news!.touch = true
        addSubview(news!, positioned: .above, relativeTo: nil)
        window?.makeFirstResponder(news)
    }

    private func empty(_ yes: Bool) {
        if yes, welcome == nil {
            let w = Float(rootView: Welcome(face: looks))
            w.sizingOptions = []
            w.frame = bounds; w.autoresizingMask = [.width, .height]
            addSubview(w, positioned: .above, relativeTo: stage)
            welcome = w
            chrome(false)
        } else if !yes, let w = welcome {
            welcome = nil
            NSAnimationContext.runAnimationGroup({ $0.duration = 0.8; w.animator().alphaValue = 0 }, completionHandler: { w.removeFromSuperview() })
        }
    }

    // What the engine made.

    private func changed(_ works: [Work], _ new: Set<String>) {
        self.works = works
        suggest()
        let newest = works.first?.front
        empty(newest == nil && growing().isEmpty)
        if let now = take, let fresh = find(now.path), fresh.date != now.date, case .take = on { show(fresh, .swap) }      // drawn again in the same place
        else if case .nothing = on, let newest { show(newest, .arrive) }
        else if let now = take, find(now.path) == nil, let newest {                                // someone took it away
            if following { self.newest() } else { show(newest, .arrive) }
        }
        else if new.isEmpty, following, case .take = on, let now = take, let newest, newest.path != now.path, newest.date > now.date { show(newest, .arrive) }   // made while the app was closed
        else if !new.isEmpty, let fresh = works.flatMap({ $0.takes.prefix(new.count) }).filter({ new.contains($0.path) && !$0.isCheck }).max(by: { $0.date < $1.date }) {
            if following || on == .live(fresh.path) { arrive(fresh) } else { looks.waiting = true }
        }
        refresh(calm: false)
    }

    private func find(_ path: String) -> Take? {
        for w in works { if let t = w.takes.first(where: { $0.path == path }) { return t } }
        return nil
    }

    /// New takes come one at a time. When many come at once the last one is the one to see, and one that is thrown away at once is not seen.
    private func arrive(_ take: Take, settled: Bool = false) {
        next?.invalidate(); next = nil
        // With several agents at work the stage stays with one piece of work until that rests.
        let same = self.take == nil || works.first { w in w.takes.contains { $0.path == take.path } }?.takes.contains { $0.path == self.take?.path } == true
        let mine = on == .live(take.path), wait = mine ? 0 : max(settled || take.isLook ? 0 : 0.5, (take.isLook ? 0.4 : same ? 1.5 : 7)-Date().timeIntervalSince(arrived))
        if wait > 0 {
            next = .scheduledTimer(withTimeInterval: wait, repeats: false) { [weak self] _ in
                guard let self, self.following else { return }
                self.next = nil
                if let take = self.find(take.path) { self.arrive(take, settled: true) }
            }
            return
        }
        arrived = Date()
        until = Date().addingTimeInterval(growing().isEmpty ? 0 : 6)
        show(take, mine ? .swap : take.isLook ? .step : .arrive)
    }

    private func show(_ take: Take, _ way: Stage.Way, muted: Bool = true) {
        unpoint()
        let quiet = muted || UserDefaults.standard.bool(forKey: "muted")
        self.take = take
        on = .take(take.path)
        lay(beside: nil)
        looks.title = works.first { $0.takes.contains { $0.path == take.path } }?.title ?? take.name.map(Reader.plain) ?? ""
        looks.film = take.isFilm
        forget()
        stage.reaches = Closer.engine(of: take) != nil
        looks.muted = quiet
        looks.playing = false
        looks.found = nil
        tell()
        listen(nil)
        let plays = take.isFilm && window?.occlusionState.contains(.visible) == true
        stage.setAccessibilityLabel("\(looks.title), \(Words.ago(take.date))")
        stage.show(take, way, muted: quiet, plays: plays) { [weak self] there in
            guard let self else { return }
            if !there { self.looks.film = false; self.say("This take cannot be opened"); return }
            guard take.isFilm else { return }
            self.listen(self.stage.pane.player)
            if plays { self.looks.playing = true; self.stage.play(true) }
        }
        refresh(calm: false)
    }

    private func refresh(calm: Bool) {
        let path: String? = switch on { case .take(let p): p; case .live(let p): "live:"+p; case .nothing: nil }
        strip.set(works: works, live: growing(), on: path, beside: beside?.path, found: take.map(Reader.found) ?? [], calm: calm)
        looks.canCompare = beside != nil || (take.map { t in (works.first { $0.takes.contains { $0.path == t.path } }?.takes.count ?? 0) > 1 } ?? false)
    }

    private func choose(_ take: Take) {
        following = false
        guard take.path != self.take?.path || beside != nil else { return }
        show(take, .step, muted: false)
    }

    @objc func newest() {
        unpoint()
        following = true
        until = .distantPast
        if stage.zoom > 1 { stage.zoom(to: 1) }
        if let g = growing().last { watch(g.id) } else if let t = works.first?.front, on != .take(t.path) || beside != nil { show(t, .arrive) }
        strip.reveal(true)
    }

    func step(_ by: Int) {
        guard let take, let w = works.firstIndex(where: { $0.takes.contains { $0.path == take.path } }), let i = works[w].takes.firstIndex(where: { $0.path == take.path }) else { newest(); return }
        if works[w].takes.indices.contains(i+by) { choose(works[w].takes[i+by]) }
        else if works.indices.contains(w+by), let t = by > 0 ? works[w+by].front : works[w+by].takes.last { choose(t) }
        chrome(true)
    }

    func leap(_ by: Int) {
        guard let take, let w = works.firstIndex(where: { $0.takes.contains { $0.path == take.path } }), works.indices.contains(w+by) else { return }
        choose(works[w+by].front)
        chrome(true)
    }

    // What is being drawn.

    private func growing() -> [Growing] {
        films.map { f in
            let all = Double(max(1, f.frames)), at = Dictionary(runs.compactMap { r in r.folder == f.folder ? r.piece.map { ($0, r) } : nil }, uniquingKeysWith: { a, _ in a })
            let done = f.parts.compactMap { p -> ClosedRange<Double>? in
                let a = Double(p.start)/all, n = p.done ? Double(p.frames) : Double(at[p.key]?.frame ?? 0)
                return n > 0 ? a...(a+n/all) : nil
            }
            return Growing(id: "live:"+f.folder, title: f.title, width: f.width, height: f.height, frames: f.frames, done: done, film: true)
        } + runs.filter { $0.doing == "render" || $0.doing == "sound" }.map {
            Growing(id: "live:"+$0.folder, title: $0.name.map(Reader.plain) ?? "New film", width: $0.width, height: $0.height, frames: $0.frames, done: [0...$0.progress], film: true)
        }
    }

    private func live(_ runs: [Running], _ films: [Drawing]) {
        self.runs = runs; self.films = films
        let all = growing()
        if all.isEmpty && works.isEmpty == false { empty(false) }
        if following, Date() > until || { if case .live = on { return true }; return false }() {
            if case .live(let path) = on, all.contains(where: { $0.id == "live:"+path }) { picture("live:"+path) }
            else if let g = all.last { picture(g.id) }
            else if case .live(let path) = on {                          // it ended. Its take comes in a moment, unless it was stopped
                DispatchQueue.main.asyncAfter(deadline: .now()+2) { [weak self] in
                    guard let self, self.on == .live(path), !self.growing().contains(where: { $0.id == "live:"+path }) else { return }
                    if let t = self.find(path) ?? self.works.first?.front { self.show(t, .arrive) }
                }
            }
        }
        say()
        refresh(calm: true)
        for f in films {                                                 // every piece leaves its frames where they belong in the film
            for r in runs where r.folder == f.folder { if let p = f.parts.first(where: { $0.key == r.piece }), r.pictured > 0 {
                strip.grow("live:"+f.folder, at: (Double(p.start)+Double(r.frame))/Double(max(1, f.frames)), path: r.picture)
            } }
        }
        for r in runs where r.piece == nil && r.pictured > 0 { strip.grow("live:"+r.folder, at: r.progress*0.999, path: r.picture) }
        if runs.isEmpty, films.isEmpty { proceed() }
    }

    private func watch(_ id: String) {
        until = .distantPast
        pictured = 0
        picture(id)
        refresh(calm: false)
    }

    /// Put the newest frame of a render on stage. A film stays with one piece until that is done, so it does not flicker between shots.
    private func picture(_ id: String) {
        let path = String(id.dropFirst(5))
        var run = runs.first { $0.folder == path && $0.piece == nil }
        if let film = films.first(where: { $0.folder == path }) {
            let own = runs.filter { $0.folder == path && $0.pictured > 0 && $0.piece != nil }
            run = own.first { $0.piece == piece } ?? own.min { a, b in
                (film.parts.first { $0.key == a.piece }?.start ?? 0) < (film.parts.first { $0.key == b.piece }?.start ?? 0)
            }
        }
        guard let run, run.pictured > 0, on != .live(path) || run.pictured != pictured else { return }
        let first = on != .live(path)
        piece = run.piece; pictured = run.pictured
        if first {
            unpoint(); lay(beside: nil); listen(nil)
            take = nil
            on = .live(path)
            looks.title = growing().first { $0.id == id }?.title ?? ""
            looks.film = false; looks.playing = false; looks.found = nil
            tell()
            empty(false)
        }
        stage.show(frame: run.picture, size: CGSize(width: run.width, height: run.height), first: first)
    }

    private func say() {
        let words = Words.status(runs, films, piece)
        if looks.status != words { looks.status = words }
        let counts = runs.contains { $0.left != nil } || films.contains { $0.left != nil }
        if counts, clock == nil { clock = .scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.say() }; clock?.tolerance = 0.3 }
        if !counts { clock?.invalidate(); clock = nil }
    }

    /// A word that is gone again after a moment.
    private func say(_ word: String) {
        looks.said = word
        DispatchQueue.main.asyncAfter(deadline: .now()+2.6) { [weak self] in if self?.looks.said == word { self?.looks.said = nil } }
    }

    private func tell() {
        switch on {
        case .take: looks.when = beside.map(against) ?? take.map { Words.ago($0.date) } ?? ""
        case .live: looks.when = "being drawn"
        case .nothing: looks.when = ""
        }
    }

    /// How the two that are compared stand to each other.
    private func against(_ other: Take) -> String {
        let all = works.first { $0.takes.contains { $0.path == take?.path } }?.takes.map(\.path) ?? []
        guard let a = all.firstIndex(of: take?.path ?? ""), let b = all.firstIndex(of: other.path) else { return "with the one from \(Words.ago(other.date)) on the right" }
        switch b-a {
        case 1: return "with the take before it on the right"
        case 2...: return "with the one \(b-a) takes before it on the right"
        case -1: return "with the take after it on the right"
        default: return "with the one \(a-b) takes after it on the right"
        }
    }

    // Films.

    private func listen(_ player: AVPlayer?) {
        if let (p, token) = ticks { p.removeTimeObserver(token) }
        ticks = nil
        guard let player else { return }
        strip.set(time: 0)
        ticks = (player, player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 30), queue: .main) { [weak self, weak player] t in
            guard let self, self.bright, player?.rate != 0 else { return }
            self.strip.set(time: t.seconds)
        })
    }

    @objc func playPause() {
        guard take?.isFilm == true else { return }
        unpoint()
        looks.playing.toggle()
        if !looks.playing { following = false }
        looks.found = nil
        stage.play(looks.playing)
        if !looks.playing { strip.set(time: stage.pane.player?.currentTime().seconds ?? 0) }
    }

    @objc func mute() {
        looks.muted.toggle()
        UserDefaults.standard.set(looks.muted, forKey: "muted")
        stage.pane.player?.isMuted = looks.muted
    }

    private func scrub(_ t: Double, _ kind: NSEvent.EventType) {
        if kind == .leftMouseDown { following = false; resume = looks.playing; stage.play(false); looks.playing = false; unpoint() }
        forget()
        stage.seek(t)
        strip.set(time: t)
        let found = strip.found.first { abs($0.at-t) < 0.001 }
        looks.hover = nil
        looks.found = found
        if let r = playheadX(t) { bubbleX.constant = r }
        if kind == .leftMouseUp, resume, found == nil { looks.playing = true; stage.play(true) }
    }

    private func playheadX(_ t: Double) -> CGFloat? { strip.x(of: t).map { $0+12 } }

    // Closer than the dots of a take.

    private func forget() {
        look?.cancel(); look = nil; asked = nil
        finer.forget()
        looks.sharpening = false
    }

    /// When the picture rests under a close look, the engine draws that part again.
    private func nearer() {
        look?.cancel(); look = nil
        guard case .take = on, let take, stage.pane.take?.path == take.path else { return }
        if stage.zoom > 1.02, following { following = false }
        guard stage.reaches, !looks.playing, let close = stage.close() else { if asked != nil { forget() }; return }
        let work = DispatchWorkItem { [weak self] in
            guard let self, let ask = self.question(take, close.box, close.size), ask != self.asked else { return }
            self.asked = ask
            let slow = DispatchWorkItem { [weak self] in if self?.asked == ask { self?.looks.sharpening = true } }
            DispatchQueue.main.asyncAfter(deadline: .now()+0.5, execute: slow)
            self.finer.ask(ask) { [weak self] answer in
                slow.cancel()
                guard let self, self.asked == ask, !self.looks.playing, self.stage.pane.take?.path == take.path else { return }
                self.looks.sharpening = false
                switch answer {
                case .picture(let image): self.stage.pane.closer(image, ask)
                case .notHere: self.stage.pane.closer(nil)                // a fade or a title. The film's own picture stays
                case .no:
                    self.stage.reaches = false
                    self.say("This is as close as this take goes")
                }
            }
        }
        look = work
        DispatchQueue.main.asyncAfter(deadline: .now()+0.12, execute: work)
    }

    private func question(_ take: Take, _ box: CGRect, _ size: CGSize) -> Closer.Ask? {
        let all = CGRect(x: 0, y: 0, width: 1, height: 1)
        if take.isFilm { return Closer.Ask(take: take, at: stage.pane.frame, tile: all, box: box, size: size) }
        guard let receipt = Reader.json(take.path+"/receipt.json") else { return nil }
        guard let times = receipt["times"] as? [Double], times.count == 6 else { return Closer.Ask(take: take, at: receipt["at"] as? Double ?? 0, tile: all, box: box, size: size) }
        // A storyboard is six pictures. The one in the middle of the window is drawn closer.
        let i = min(2, max(0, Int(box.midX*3))), j = min(1, max(0, Int(box.midY*2)))
        let tile = CGRect(x: Double(i)/3, y: Double(j)/2, width: 1.0/3, height: 0.5)
        return Closer.Ask(take: take, at: times[j*3+i], tile: tile, box: CGRect(x: (box.minX-tile.minX)*3, y: (box.minY-tile.minY)*2, width: box.width*3, height: box.height*2), size: size)
    }

    private func edited(_ name: String) {
        guard !changing else { return }                  // the update does that
        looks.edited = name
        quiet?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.looks.edited = nil }
        quiet = work
        DispatchQueue.main.asyncAfter(deadline: .now()+90, execute: work)
    }

    // Two takes side by side.

    @objc func compare() {
        if beside != nil { lay(beside: nil); refresh(calm: false); return }
        guard let take, let w = works.first(where: { $0.takes.contains { $0.path == take.path } }), let i = w.takes.firstIndex(where: { $0.path == take.path }) else { return }
        // The one before it, or for the oldest the one after.
        if let other = w.takes.indices.contains(i+1) ? w.takes[i+1] : i > 0 ? w.takes[i-1] : nil { lay(beside: other) }
    }

    private func lay(beside other: Take?) {
        guard other?.path != beside?.path else { return }
        beside = other
        looks.comparing = other != nil
        if other != nil { following = false; stage.divide(at: 0.5); if take?.isFilm == true { looks.playing = false; stage.play(false) } }
        stage.compare(other)
        tell()
        if other != nil { refresh(calm: false) }
    }

    // Pointing at something.

    private func point(_ at: CGPoint, _ p: CGPoint) {
        if pointed != nil || at.x < 0 { let busy = pointed != nil; unpoint(); if busy || at.x < 0 { return } }
        guard looks.step == nil, let pane = stage.pane(at: p), let take = pane.take else { return }
        var second: Double?
        if take.isFilm {
            if looks.playing { looks.playing = false; stage.play(false) }
            second = pane.frame
            if pane === stage.pane { strip.set(time: pane.frame) }
        }
        following = false
        mark = (at, second, take)
        looks.note = ""
        let field = Float(rootView: Pointed(face: looks))
        addSubview(field)
        field.setFrameSize(field.fittingSize)
        pointed = field
        spot.isHidden = false
        settle()
        spot.add(CAAnimation.fade(0, 1, 0.2), forKey: "in")
        window?.makeFirstResponder(field)
        window?.makeKey()
    }

    /// The dot stays on its spot while the picture moves, and the words beside it.
    private func settle() {
        guard let mark, let pointed else { return }
        let p = stage.place(of: mark.spot, in: mark.take), s = pointed.frame.size
        spot.position = p
        let right = p.x+20+s.width < bounds.width-12
        pointed.setFrameOrigin(NSPoint(x: right ? p.x+20 : max(12, p.x-20-s.width), y: min(bounds.height-s.height-12, max(52, p.y-s.height/2))))
    }

    private func unpoint() {
        mark = nil
        spot.isHidden = true
        if let pointed { pointed.removeFromSuperview(); self.pointed = nil; window?.makeFirstResponder(stage); if held { proceed() } else { lookForUpdate() } }
    }

    private func send() {
        let says = looks.note.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let mark, !says.isEmpty else { return }
        let take = mark.take
        Room.copy(Words.note(says, take, mark.spot, at: mark.at))
        var note: [String: Any] = ["says": says, "spot": [(mark.spot.x*1e4).rounded()/1e4, (mark.spot.y*1e4).rounded()/1e4], "file": (take.media as NSString).lastPathComponent,
                                   "when": ISO8601DateFormatter().string(from: Date())]
        if let at = mark.at { note["at"] = (at*1000).rounded()/1000 }
        let kept = Reader.keep(note, take)
        let told = tell(agent: note, take)
        unpoint()
        refresh(calm: false)
        say(told ? "Your agent gets this with its next picture" : kept ? "Copied. Paste it to your agent" : "Copied, but the note could not be kept beside the take")
    }

    /// Leave a note where the engine picks it up for the agent that calls next, with a picture of what the person saw.
    private func tell(agent note: [String: Any], _ take: Take) -> Bool {
        guard let r = take.path.range(of: "/takes/"), Closer.able(String(take.path[..<r.lowerBound])) else { return false }
        let said = String(take.path[..<r.upperBound])+".live/said", name = "\(Int(Date().timeIntervalSince1970*1000))"
        var note = note
        note["file"] = take.media
        note["pixel"] = [Int((mark!.spot.x*Double(take.width)).rounded()), Int((mark!.spot.y*Double(take.height)).rounded())]
        try? FileManager.default.createDirectory(atPath: said, withIntermediateDirectories: true)
        if let image = stage.snapshot(mark!.spot, mark!.at, take), let data = Pixels.jpeg(image), (try? data.write(to: URL(fileURLWithPath: said+"/\(name).jpg"))) != nil {
            note["seen"] = said+"/\(name).jpg"          // the dot is where the person pointed
        }
        guard let data = try? JSONSerialization.data(withJSONObject: note, options: [.withoutEscapingSlashes]) else { return false }
        return (try? data.write(to: URL(fileURLWithPath: said+"/\(name).json"), options: .atomic)) != nil
    }

    static func copy(_ words: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(words, forType: .string)
    }

    @objc func copyPicture() {
        guard let take else { return }
        NSPasteboard.general.clearContents()
        if take.isFilm { NSPasteboard.general.writeObjects([take.url as NSURL]) }
        else if let image = NSImage(contentsOf: take.url) { NSPasteboard.general.writeObjects([image]) }
        say("Copied")
    }
    @objc func copyInvite() { Room.copy(Words.invite(looks.folder)); say("Copied. Paste it to your agent") }
    @objc func finder() { if let take { NSWorkspace.shared.activateFileViewerSelecting([take.url]) } }
    @objc func closer() { stage.zoom(to: stage.zoom*1.5) }
    @objc func farther() { stage.zoom(to: stage.zoom/1.5) }
    @objc func whole() { stage.zoom(to: 1) }

    // The controls come with the pointer and go with it.

    func chrome(_ yes: Bool, for seconds: Double = 2.4) {
        hide?.invalidate()
        if yes, welcome == nil, looks.step == nil, !works.isEmpty || !growing().isEmpty {
            hide = .scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in self?.rest() }
            if bright { return }
            bright = true; looks.bright = true
            tell()
            minute = .scheduledTimer(withTimeInterval: 30, repeats: true) { [weak self] _ in self?.tell() }
            if let t = stage.pane.player?.currentTime().seconds, looks.playing { strip.set(time: t) }
        } else {
            guard bright else { return }
            bright = false; looks.bright = false
            minute?.invalidate(); minute = nil
            looks.hover = nil; looks.found = nil
        }
        let lights = window?.standardWindowButton(.closeButton)?.superview
        statusDown.isActive = false; statusUp.isActive = false
        (bright ? statusUp : statusDown)?.isActive = true
        NSAnimationContext.runAnimationGroup { c in
            c.duration = bright ? 0.22 : 0.5
            c.timingFunction = CAAnimation.calm
            c.allowsImplicitAnimation = true
            for v in [plate!, name!, actions!, bubble!, dusk] { v.animator().alphaValue = bright ? 1 : 0 }
            lights?.animator().alphaValue = bright || welcome != nil ? 1 : 0
            layoutSubtreeIfNeeded()
        }
    }

    /// Stay while the pointer rests on a control, someone types, or two takes are compared.
    private func rest() {
        guard let window else { return }
        let p = convert(window.mouseLocationOutsideOfEventStream, from: nil)
        let over = pointer && [plate!, actions!].contains { $0.frame.insetBy(dx: -6, dy: -6).contains(p) }
        if over || pointed != nil || looks.found != nil { chrome(true) } else {
            chrome(false)
            if window.styleMask.contains(.fullScreen), pointer { NSCursor.setHiddenUntilMouseMoves(true) }
        }
    }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self))
        super.updateTrackingAreas()
    }
    override func mouseEntered(with event: NSEvent) { pointer = true; chrome(true) }
    override func mouseMoved(with event: NSEvent) { pointer = true; chrome(true) }
    override func mouseExited(with event: NSEvent) { pointer = false; chrome(true, for: 0.5) }

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case 49: playPause()
        case 123: step(-1)
        case 124: step(1)
        case 126: leap(-1)
        case 125: leap(1)
        case 53:
            if pointed != nil { unpoint() } else if beside != nil { compare() } else if stage.zoom > 1 { whole() } else { super.keyDown(with: event) }
        case 115: newest()
        default:
            switch event.charactersIgnoringModifiers {
            case "c": compare()
            case "m": mute()
            default: super.keyDown(with: event)
            }
        }
    }

    /// Nobody looks, so nothing plays.
    func seen(_ yes: Bool) {
        if !yes, looks.playing { looks.playing = false; stage.play(false) }
    }

    // A folder dropped on the window is the one to watch.
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { dropped(sender) == nil ? [] : .link }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let path = dropped(sender) else { return false }
        stage.clear(); open(path); return true
    }
    private func dropped(_ sender: NSDraggingInfo) -> String? {
        (sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL])?.first.map(\.path).flatMap { Folder.isEngine($0) ? $0 : nil }
    }
}
