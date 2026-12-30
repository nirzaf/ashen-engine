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
final class Room: NSView, NSMenuItemValidation {
    private let library = Library(), stage = Stage(), strip = Strip(), looks = Looks()
    private var plate: NSView!, name: Float<Name>!, status: Float<Status>!, actions: Float<Actions>!, bar: Float<Bar>!, bubble: Float<Bubble>!, start: Float<Play>!
    private var pointed: Float<Pointed>? { didSet { if looks.asking != (pointed != nil) { looks.asking = pointed != nil } } }
    private var welcome: Float<Welcome>?
    private let drawer = Drawer()
    private var opening: Float<DrawerView>?, keys: Any?          // what can be opened, while somebody chooses
    private let spot = CALayer(), dusk = Dusk()
    private var bubbleX: NSLayoutConstraint!, nameLeft: NSLayoutConstraint!, statusRight: NSLayoutConstraint!, statusUp: NSLayoutConstraint!, statusDown: NSLayoutConstraint!

    private var works: [Work] = [], aside: [Work] = [], far = 0, others = false          // aside: what other worktrees made, and whether it lies open
    private var bench: Bench?, sides: [NSView] = [], before: (path: String, following: Bool, playing: Bool, beside: Take?)?
    private var runs: [Running] = [], films: [Drawing] = []
    private enum On: Equatable { case nothing, take(String), live(String) }
    private var on = On.nothing, take: Take?, beside: Take?
    private var news: Float<News>?, fresh: URL?, stop: () -> Void = {}                                          // the update and what it brought
    private var renews = UserDefaults.standard.bool(forKey: "renew"), changing = false, held = false, unasked = false, spared: String?
    private var adopts: String?                        // the Ashen that was here before the app and is to be brought up to date
    private var had = false                            // it was the one the app works with already
    private var copiedFor: String?                     // the folder whose line was copied
    private var following = true { didSet {
        if looks.live != following { looks.live = following }
        if following { looks.waiting = false }
        if oldValue != following { library.follow(following && opening == nil) }
    } }
    private let finer = Closer()
    private var maker: Engine.Maker?, opened = 0             // who draws the first picture of a scene, and how many things were opened
    private let notes = DispatchQueue(label: "ashen.notes", qos: .userInitiated)
    private let plain = UndoManager()
    var undo: UndoManager { bench?.draft?.undo ?? plain }          // each shot has its own way back
    private var look: DispatchWorkItem?, asked: Closer.Ask?, quiet: DispatchWorkItem?
    private var piece: String?, pictured = 0.0, found: [Found] = []          // what is known about the film on stage
    private var arrived = Date.distantPast, next: Timer?, until = Date.distantPast
    private var clock: Timer?, hide: Timer?, minute: Timer?, ticks: (AVPlayer, Any)?
    private var bright = false, pointer = false, resume = false, unseen = false          // unseen: it played until nobody could see it
    private var wanted: String?                        // what an agent wants to show while somebody writes
    private var sent: [(file: String, line: String, at: Date)] = []                          // notes no agent has taken yet

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        addSubview(stage)
        stage.menu = NSMenu()                                                    // on a right-click
        stage.menu?.addItem(withTitle: "Show in Finder", action: #selector(finder), keyEquivalent: "").target = self
        addSubview(dusk)
        plate = Room.plate(strip)
        name = Float(rootView: Name(face: looks)); status = Float(rootView: Status(face: looks))
        actions = Float(rootView: Actions(face: looks)); bar = Float(rootView: Bar(face: looks)); bubble = Float(rootView: Bubble(face: looks)); start = Float(rootView: Play(face: looks))
        name.touch = false; bubble.touch = false
        for v in [plate!, name!, status!, actions!, bar!, start!, bubble!] { v.translatesAutoresizingMaskIntoConstraints = false; addSubview(v) }
        statusUp = status.bottomAnchor.constraint(equalTo: plate.topAnchor, constant: -10)
        statusDown = status.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12)
        bubbleX = bubble.centerXAnchor.constraint(equalTo: leadingAnchor, constant: 200)
        bubbleX.priority = .defaultHigh
        nameLeft = name.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 26)
        statusRight = status.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12)
        NSLayoutConstraint.activate([
            plate.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12), plate.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            plate.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12), plate.heightAnchor.constraint(equalToConstant: Strip.high+14),
            nameLeft, name.bottomAnchor.constraint(equalTo: plate.topAnchor, constant: -10),
            name.trailingAnchor.constraint(lessThanOrEqualTo: status.leadingAnchor, constant: -12),
            actions.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12), actions.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            bar.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 84), bar.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            bar.trailingAnchor.constraint(lessThanOrEqualTo: actions.leadingAnchor, constant: -10),
            statusRight, statusDown,
            start.centerXAnchor.constraint(equalTo: centerXAnchor), start.bottomAnchor.constraint(equalTo: name.topAnchor, constant: -2),
            bubble.bottomAnchor.constraint(equalTo: name.topAnchor, constant: -4), bubbleX,
            bubble.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 12), bubble.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -12),
        ])
        name.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        bar.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)          // the first to go without words
        actions.setContentCompressionResistancePriority(.defaultLow+1, for: .horizontal)
        for v in [plate!, name!, actions!, bar!, bubble!, dusk] { v.alphaValue = 0 }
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

    override func layout() {
        fitBench(); super.layout(); stage.frame = bounds; dusk.frame = CGRect(x: 0, y: max(0, bounds.height-300), width: bounds.width, height: min(300, bounds.height))
    }

    private func wire() {
        library.changed = { [weak self] works, aside, new in self?.changed(works, aside, new) }
        library.live = { [weak self] runs, films, far in self?.live(runs, films, far) }
        stage.pointed = { [weak self] spot, p in self?.point(spot, p) }
        stage.framed = { [weak self] in self?.settle(); self?.nearer(); self?.moment() }
        stage.turned = { [weak self] x, y in self?.bench?.turn(x*0.35, y*0.3) }
        stage.neared = { [weak self] by in self?.bench?.closer(by) }
        library.taken = { [weak self] in self?.taken() }
        library.found = { [weak self] take, all in
            guard let self, take.path == self.take?.path, all != self.found else { return }
            self.found = all
            self.refresh(calm: true)
        }
        library.edited = { [weak self] name in self?.edited(name) }
        stage.finished = { [weak self] in self?.looks.playing = false; self?.strip.set(time: 0) }
        strip.picked = { [weak self] take, both in
            guard let self else { return }
            if self.bench == nil, both || (self.beside != nil && take.path != self.take?.path) { self.lay(beside: take) } else { self.choose(take) }
        }
        strip.growing = { [weak self] g in self?.fold(); self?.following = true; self?.watch(g.id) }
        strip.toggled = { [weak self] in self?.showOthers() }
        strip.scrub = { [weak self] t, kind in self?.scrub(t, kind) }
        strip.hovered = { [weak self] h in
            guard let self, self.looks.hover?.0 != h?.0 || self.looks.hover?.1 != h?.1 else { return }
            self.looks.hover = h
        }
        looks.play = { [weak self] in self?.playPause() }
        looks.mute = { [weak self] in self?.mute() }
        looks.compare = { [weak self] in self?.compare() }
        looks.newest = { [weak self] in self?.newest() }
        looks.change = { [weak self] in self?.adjust() }
        looks.keep = { [weak self] in self?.keep() }
        looks.undo = { [weak self] in self?.undo.undo() }
        looks.redo = { [weak self] in self?.undo.redo() }
        looks.choose = { [weak self] in self?.chooseFolder() }
        looks.copy = { [weak self] in Room.copy(Words.invite(self?.looks.folder)) }
        looks.settle = { [weak self] in self?.setUp() }
        looks.adopt = { [weak self] in if let one = self?.looks.here.first { self?.adopt(one.folder) } }
        looks.accept = { [weak self] in self?.accept() }
        looks.send = { [weak self] in self?.send() }
        looks.drop = { [weak self] in self?.drop() }
        looks.write = { [weak self] in self?.write($0) }
        looks.typing = { [weak self] in (self?.window?.firstResponder as? NSTextView)?.moveToEndOfDocument(nil) }          // words that were there already are not all marked
        looks.open = { [weak self] in self?.chooseFile() }
        looks.browse = { [weak self] in self?.showDrawer() }
        drawer.choose = { [weak self] in self?.chooseFile() }
        drawer.close = { [weak self] in self?.closeDrawer(); self?.back() }
        drawer.open = { [weak self] item in
            guard let self else { return }
            if item.kind == .folder { self.drawer.enter(item.id); return }
            self.closeDrawer()
            self.open(file: item.id)
        }
    }

    // The folder.

    /// Begin with the Ashen the person chose and with the folder that is watched, when that is another one.
    func open(watching folder: String?) {
        looks.folder = Folder.engine
        if looks.folder == nil { empty(true); search() }
        if let folder = folder ?? looks.folder { follow(folder) } else { Folder.watched = nil }
        stay(false)
    }

    /// The person says that this is their Ashen. Its engine is the one that runs from now on.
    private func use(_ folder: String) {
        _ = ask()
        let home = Folder.main(of: folder)
        Folder.chosen = home
        looks.folder = home
        follow(folder)
    }

    /// Show what is made in an Ashen folder.
    private func follow(_ folder: String) {
        Folder.watched = Folder.main(of: folder)
        leaveBench()
        on = .nothing; take = nil; following = true
        nothing()
        library.open(folder)
    }

    @objc func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.prompt = "Watch"
        panel.message = "Choose the folder where Ashen lives. It is the one with run.sh in it. The app works with the engine in it from then on."
        panel.beginSheetModal(for: window!) { [weak self] answer in
            guard answer == .OK, let path = panel.url?.path else { return }
            guard let self, Folder.isEngine(path) else { self?.say("That folder has no Ashen in it"); return }
            guard self.looks.folder == nil, Engine.packed != nil else { self.stage.clear(); self.use(path); return }
            let mine = self.ask()
            self.looks.looking = true
            DispatchQueue.global(qos: .userInitiated).async {
                let one = Engine.there(path).flatMap { Engine.isCurrent($0.folder) ? nil : $0 }
                DispatchQueue.main.async {
                    self.looks.looking = false
                    guard mine == self.opened, self.looks.folder == nil else { return }
                    if let one { self.looks.here = [one]+self.looks.here.filter { $0.folder != one.folder } } else { self.stage.clear(); self.use(path) }
                }
            }
        }
    }

    @objc func chooseFile() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.allowedContentTypes = Reader.types
        panel.prompt = "Open"
        panel.message = "Choose a movie, a picture or a scene, or a folder to see everything in it."
        panel.directoryURL = Folder.work.map { URL(fileURLWithPath: $0) }
        panel.beginSheetModal(for: window!) { [weak self] answer in
            guard answer == .OK, let path = panel.url?.path else { return }
            panel.orderOut(nil); self?.open(file: path)
        }
    }

    // What can be opened lies over the room until somebody takes something or goes back.

    /// What was made here and what lies in the folders somebody opened.
    @objc func showDrawer() {
        guard looks.step == nil, opening == nil else { return }
        fold()
        if looks.playing { playPause() }
        drawer.set(works, aside)
        drawer.refresh()
        let view = Float(rootView: DrawerView(drawer: drawer))
        view.solid = true; view.sizingOptions = []
        view.frame = bounds; view.autoresizingMask = [.width, .height]
        opening = view
        library.follow(false)                              // nothing moves under the hand of somebody who chooses
        addSubview(view)
        view.alphaValue = 0
        NSAnimationContext.runAnimationGroup { $0.duration = 0.2; view.animator().alphaValue = 1 }
        stay(true)
        keys = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self, self.looks.step == nil, event.window === self.window, self.window?.attachedSheet == nil, event.modifierFlags.isDisjoint(with: [.command, .control, .option]) else { return event }
            return self.drawer.press(event.keyCode) ? nil : event
        }
    }
    private func closeDrawer() {
        guard let view = opening else { return }
        opening = nil
        library.follow(following)
        drawer.forget()
        if let keys { NSEvent.removeMonitor(keys) }
        keys = nil
        NSAnimationContext.runAnimationGroup({ $0.duration = 0.18; view.animator().alphaValue = 0 }, completionHandler: { view.removeFromSuperview() })
        focus()
        chrome(true)
    }

    /// Somebody asks for something else. What was asked for before that does not come any more, however late it is ready.
    private func ask() -> Int {
        maker?.stop(); maker = nil
        looks.making = nil
        opened += 1
        return opened
    }

    /// Something from outside is to be opened. The person at the Mac gets it at once. An agent does not take the field away from
    /// under the hands of somebody who writes: it comes when they are done, or when they go live.
    func open(file path: String, from agent: Bool) {
        if agent, pointed != nil || bench != nil && (looks.note != nil || bench?.typed != nil) { wanted = path; looks.waiting = true } else { open(file: path) }
    }

    func open(wanted path: String) { if path == wanted { wanted = nil; looks.waiting = false; open(file: path) } }

    /// Whatever somebody names: an Ashen folder is watched, a take, a film or a movie is shown, any other folder shows what is
    /// in it, and a scene gets its first picture. When more than one is named, the last one counts.
    func open(file path: String) {
        let mine = ask()
        library.find(path) { [weak self] path, what in
            guard let self, mine == self.opened else { return }
            switch what {
            case .gone: self.say("That is not there any more")
            case .engine: self.stage.clear(); self.follow(path)
            case .undrawn: self.say("This film has not been drawn yet. Ask your agent for it")
            case .nothing: self.say("Ashen cannot open that")
            case .scene: self.closeDrawer(); self.draw(scene: path)
            case .folder:
                if self.opening == nil { self.showDrawer() }
                self.drawer.show(path)
            case .take(let take) where take.isLook && self.following: self.empty(false); self.arrive(take)          // one more picture on the way
            case .take(let take):
                self.closeDrawer()
                self.empty(false)
                self.choose(take)
            }
        }
    }

    private func draw(scene path: String) {
        guard let folder = Folder.engine(for: path) else { say("Set up Ashen first. Then it can draw this scene"); return }
        guard Engine.leavesNotes(folder) else {
            if looks.step == nil, folder == looks.folder, Engine.packed != nil, Engine.isBehind(folder) || Engine.isGit(folder) { question(folder) } else { say("The engine here is an older one. Update it, then it can draw this scene") }
            return
        }
        let name = (path as NSString).lastPathComponent
        looks.making = "Drawing \(name)… Press Escape to stop"
        maker = Engine.Maker(path, in: folder) { [weak self] made in
            guard let self else { return }
            self.maker = nil
            self.looks.making = nil
            switch made {
            case .success(let take): self.open(file: take, from: true)
            case .failure(let ask as Engine.Asks): self.allow(ask.files, in: folder) { [weak self] yes in if yes { self?.draw(scene: path) } }
            case .failure(let error): self.sorry("“\(name)” could not be drawn", error.localizedDescription)
            }
        }
    }
    private func sorry(_ title: String, _ why: String) {
        guard let window else { return }
        let sorry = NSAlert()
        sorry.messageText = title
        sorry.informativeText = why
        sorry.beginSheetModal(for: window)
    }

    /// Python runs only when the person said yes to this very program. Each is read once, and that is what the question, the
    /// yes and the engine are about.
    private func allow(_ files: [String], in folder: String, _ then: @escaping (Bool) -> Void) {
        let mine = opened
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let read = files.map(Engine.script), scripts = read.compactMap { $0 }, strange = scripts.filter { !Engine.isAllowed($0, in: folder) }
            DispatchQueue.main.async {
                guard let self, let window = self.window, mine == self.opened else { return then(false) }
                guard scripts.count == files.count else { self.say("A program of this scene cannot be read"); return then(false) }
                guard !strange.isEmpty else { return then(true) }
                let ask = NSAlert()
                ask.messageText = strange.count == 1 ? "Run “\((strange[0].path as NSString).lastPathComponent)”?" : "Run \(strange.count) Python files?"
                ask.informativeText = "This scene needs Python that has not run on this Mac yet, or that was changed or moved since. A program can read and change your files. Run it only when you know who wrote it.\n\n"+strange.prefix(6).map { ($0.path as NSString).abbreviatingWithTildeInPath }.joined(separator: "\n")+(strange.count > 6 ? "\nand \(strange.count-6) more" : "")
                ask.addButton(withTitle: "Run It").keyEquivalent = ""
                ask.addButton(withTitle: "Don’t Run").keyEquivalent = "\u{1b}"
                ask.beginSheetModal(for: window) { then($0 == .alertFirstButtonReturn && mine == self.opened && Engine.allow(strange, in: folder)) }
            }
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
                looks.here = here
            }
        }
    }

    /// Use an Ashen that is here already, and first bring it up to date.
    private func adopt(_ folder: String) {
        if Engine.isCurrent(folder) || Engine.isNewest(folder) { use(folder); if looks.step != nil { done(nil) }; return }
        looks.step = .engine
        card()
        adopts = Folder.main(of: folder); renews = true; had = Folder.chosen == adopts
        use(folder)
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
                    guard why != nil || looks.folder == nil else { looks.settling = false; return }          // another one was chosen meanwhile
                    use(folder)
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
        let next: Offer? = held ? .wait : folder == nil && Folder.watched != nil ? .use : folder.map { Engine.isBehind($0) && !Engine.isOurs($0) } == true ? .renew : Engine.packed != nil && works.count == 1 && works[0].takes.count == 1 && folder != copiedFor ? .ask : nil
        if looks.offer != next { looks.offer = next }
        proceed()
    }

    private func accept() {
        if looks.sent == .waits, let line = sent.last?.line { Room.copy(line); say("Copied. Paste it to your agent"); return }
        if looks.sent != nil { return }
        if looks.offer == .use, let one = Folder.watched { use(one); return }
        guard let folder = looks.folder else { return }
        switch looks.offer {
        case .ask: copyInvite(); copiedFor = folder; suggest()
        case .wait: looks.step = .waiting; card()
        case .renew: adopts = folder; spared = nil; proceed()
        case .use, nil: break
        }
    }

    // A newer Ashen: first the app, then the engine. Nothing that is being drawn is disturbed.

    /// When the app opens, and from then on every hour, when the Mac wakes and when somebody comes back to it. `Update` knows when a day is over.
    func keepLooking() {
        looks.update = { [weak self] in self?.update() }
        looks.later = { [weak self] in self?.later() }
        Writing.rests = { [weak self] in if self?.held == true { self?.proceed() } }
        looks.hush = { [weak self] in self?.hush() }
        let hourly = Timer.scheduledTimer(withTimeInterval: 3600, repeats: true) { [weak self] _ in self?.lookForUpdate() }
        hourly.tolerance = 300
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now()+15) { self?.lookForUpdate() }          // the network needs a moment too
        }
        if renews { looks.step = .engine; card(); if looks.folder == nil { proceed() } }
        else if Folder.before != nil, !Update.isLater, let one = Folder.unanswered { question(one) }          // it was not answered the last time, or its disk was away
        lookForUpdate(opened: true)
    }

    func lookForUpdate(opened: Bool = false) {
        guard looks.step == nil, fresh == nil, !unasked, !looks.settling, pointed == nil, bench == nil else { return }
        Update.look(opened: opened) { [weak self] found in
            guard let self, self.looks.step == nil, self.pointed == nil, self.bench == nil else { return }
            if case .same = found, let one = Folder.unanswered { self.question(one); return }
            guard case .newer(let newest) = found else { return }
            self.looks.release = newest
            if Update.isSilent { self.updateQuietly() } else { self.looks.step = .news; self.card() }
        }
    }
    @objc func lookNow() {
        if held { looks.step = .waiting; card(); return }
        if unasked { stop(); stop = {}; unasked = false }
        guard looks.step == nil else { return }
        Update.look(now: true) { [weak self] found in
            guard let self, self.looks.step == nil else { return }
            switch found {
            case .newer(let newest): self.looks.release = newest; self.looks.step = .news
            case .same:
                self.spared = nil; Update.isLater = false
                if self.isWanted { self.proceed() } else { self.conclude() }
                return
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

    /// Whether the engine in a folder is to be exchanged. One without a version only when the person said so. One in git
    /// goes along with an update of the app once the person has said yes to that very checkout, and it only moves forward.
    private func isDue(_ folder: String) -> Bool {
        adopts == folder ? Engine.isBehind(folder) || Engine.isGit(folder) : Engine.isGit(folder) ? renews && Folder.agreed.contains(folder) : Engine.isOurs(folder) && Engine.isBehind(folder)
    }

    /// Whether there is anything to go on with. Later says no to all of it.
    private var isWanted: Bool { fresh != nil || renews || looks.folder.map(isDue) == true && looks.folder != spared && (adopts != nil || !Update.isLater) }

    /// Go on with whatever is next, or wait until nothing is drawn and nobody types.
    private func proceed() {
        guard !changing, !looks.settling else { return }
        guard isWanted else { return giveUp() }
        if fresh == nil, let step = looks.step, step != .engine, step != .waiting { return }          // one thing at a time
        if fresh == nil, renews, adopts == nil, let one = Folder.unanswered { question(one); return }
        guard let folder = looks.folder else { if fresh != nil { renews = false; change() } else { conclude() }; return }
        changing = true
        library.drawing { [weak self] busy in
            guard let self else { return }
            self.changing = false
            guard self.isWanted else { return self.giveUp() }
            guard folder == self.looks.folder else { return self.proceed() }
            if busy || self.pointed != nil || self.bench != nil || Writing.isGoing {
                if self.fresh == nil { self.looks.release = Engine.newest }
                if !self.held { self.held = true; self.looks.offer = .wait; if !self.unasked { self.looks.step = .waiting; self.card() } }
                return
            }
            if self.held { self.held = false; self.suggest(); return }
            if self.fresh != nil { self.change() } else if self.isDue(folder) { self.renew(folder) } else { self.conclude() }
        }
    }

    /// Nothing can be done now. The card that says it is being done has no way out of its own.
    private func giveUp() { if looks.step == .engine { conclude() } }

    /// Nothing is left to do. All of it is up to date only when the engine that runs is, too.
    private func conclude() {
        if let one = Folder.unanswered { question(one); return }
        guard let folder = looks.folder, Folder.isEngine(folder) else {
            done((looks.folder ?? Folder.chosen ?? Folder.before).map { "The Ashen in \(($0 as NSString).abbreviatingWithTildeInPath) is out of reach. Connect its disk and open Ashen again, or set up a new one." } ?? "It has no engine yet. Set one up to make your first film.", title: "The app is up to date")
            return
        }
        guard !Engine.isNewest(folder) else { done(nil); return }
        if Engine.isGit(folder), Engine.packed != nil {          // it is somebody's work, so they say it first, once
            if Folder.agreed.contains(folder) { renews = true; proceed() } else { question(folder) }
            return
        }
        done(Engine.isBehind(folder) ? "The engine in this folder is an older one. Choose Update and Use It to bring it up to date."
             : "The engine in \((folder as NSString).abbreviatingWithTildeInPath) is an older one, and Ashen may not change it there.", title: "The app is up to date")
    }

    /// Nothing in a folder runs before the person says so, also when an earlier app worked with it.
    private func question(_ folder: String) {
        renews = false
        looks.again = { [weak self] in self?.adopt(folder) }
        looks.step = .adopt(folder)
        card()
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
                let adopting = adopts == folder && !had
                if case .failure(let error) = made, given, !(error is Engine.Unset) {} else if Engine.isGit(folder), !Folder.agreed.contains(folder) { Folder.agreed.append(folder) }
                changing = false; renews = false; adopts = nil
                switch made {
                case .success(let kept): done(nil, kept)
                case .failure(let error) where given && !(error is Engine.Unset): break
                case .failure(let error) where Engine.isGit(folder):
                    let place = (folder as NSString).abbreviatingWithTildeInPath
                    guard adopting else {
                        done(error is Engine.Unset ? "Your Ashen in \(place) has the new version, but its setup did not finish. The next command there tries again." : "\(Room.reason(error)), so your Ashen in \(place) stays as it is. Ask your agent to bring it up to date.", title: "The app is up to date")
                        break
                    }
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
        renews = false; adopts = nil; held = false; unasked = false
        Update.later()
        hush()
        suggest()
    }

    private func hush() {
        looks.step = nil
        news?.touch = false
        focus()
        back()
    }

    /// The keyboard is for what lies in front.
    private func focus() {
        window?.makeFirstResponder(looks.step != nil ? news : opening ?? pointed ?? stage)
        drawer.typing = looks.step == nil && opening != nil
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
        fold()
        drawer.forget()
        news!.touch = true
        addSubview(news!, positioned: .above, relativeTo: nil)
        focus()
    }

    /// No take is on stage, so there is nothing to play or to change.
    private func nothing() { looks.film = false; looks.still = false; looks.playing = false; looks.stands = false; looks.found = nil; unseen = false }

    private func empty(_ yes: Bool) {
        if yes { nothing() }
        if yes, welcome == nil {
            let w = Float(rootView: Welcome(face: looks))
            w.sizingOptions = []
            w.frame = bounds; w.autoresizingMask = [.width, .height]
            addSubview(w, positioned: .above, relativeTo: stage)
            welcome = w
            chrome(false)
        } else if !yes, let w = welcome {
            welcome = nil
            chrome(true)
            NSAnimationContext.runAnimationGroup({ $0.duration = 0.8; w.animator().alphaValue = 0 }, completionHandler: { w.removeFromSuperview() })
        }
    }

    // What the engine made.

    private func changed(_ works: [Work], _ aside: [Work], _ new: Set<String>) {
        self.works = works; self.aside = aside
        if opening != nil { drawer.set(works, aside) }
        if aside.isEmpty { others = false }
        suggest()
        if pointed != nil || bench != nil {
            if bench?.keeping != true, !new.subtracting([bench?.made ?? ""]).isEmpty { looks.waiting = true }
            age()
            refresh(calm: false)
            return
        }
        let newest = works.first?.front
        empty(newest == nil && growing().isEmpty)
        if let now = take, let fresh = find(now.path), fresh.date != now.date || fresh.media != now.media, case .take = on { show(fresh, .swap) }      // drawn again in the same place
        else if case .nothing = on, let newest { show(newest, .arrive, back: true) }
        else if let now = take, find(now.path) == nil, let newest {                                // someone took it away
            if following { self.newest() } else { show(newest, .arrive) }
        }
        else if new.isEmpty, following, case .take = on, let now = take, let newest, newest.path != now.path, newest.date > now.date { show(newest, .arrive, back: true) }   // made while the app was closed
        else if !new.isEmpty, let fresh = works.flatMap({ $0.takes.prefix(new.count) }).filter({ new.contains($0.path) && !$0.isCheck }).max(by: { $0.date < $1.date }) {
            if following || on == .live(fresh.path) { arrive(fresh) } else { looks.waiting = true }
        }
        refresh(calm: false)
    }

    private func find(_ path: String) -> Take? {
        for w in works+aside { if let t = w.takes.first(where: { $0.path == path }) { return t } }
        return nil
    }

    // The menu: what can be done now.

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(adjust):
            item.title = bench == nil ? "Change Things in the Picture" : "Done Changing Things"
            return looks.still || bench != nil
        case #selector(keep): return bench?.canKeep == true
        case #selector(finder): return take != nil
        case #selector(showOthers): item.state = others ? .on : .off; return !aside.isEmpty
        case #selector(compare): return bench == nil && looks.canCompare
        case #selector(whole): item.title = bench == nil ? "Whole Picture" : "The Film’s Own Camera"
        default: break
        }
        return true
    }

    // What the other worktrees made lies behind one entry in the strip.

    @objc func showOthers() {
        guard !aside.isEmpty else { return }
        others.toggle()
        refresh(calm: false)
        chrome(true)
    }
    private var shown: [Work] { others ? aside+works : works }

    /// New takes come one at a time. When many come at once the last one is the one to see, and one that is thrown away at once is not seen.
    private func arrive(_ take: Take, settled: Bool = false) {
        next?.invalidate(); next = nil
        if on == .take(take.path), self.take == take { return }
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

    /// `back`: somebody comes to it by themselves, so what they were writing about it is there again.
    private func show(_ take: Take, _ way: Stage.Way, muted: Bool = true, back: Bool = false) {
        fold()
        bench?.close()
        let quiet = muted || UserDefaults.standard.bool(forKey: "muted")
        if take.path != self.take?.path { found = [] }
        self.take = take
        library.look(at: take)
        on = .take(take.path)
        lay(beside: nil)
        looks.title = (works+aside).first { $0.takes.contains { $0.path == take.path } }?.title ?? take.name.map(Reader.plain) ?? ""
        looks.film = take.isFilm
        looks.still = true
        forget()
        stage.reaches = false
        DispatchQueue.global(qos: .userInitiated).async {
            let can = Closer.engine(of: take) != nil
            DispatchQueue.main.async { [weak self] in if self?.take == take { self?.stage.reaches = can; self?.nearer() } }
        }
        looks.muted = quiet
        looks.playing = false
        looks.found = nil
        tell()
        listen(nil)
        if bench != nil { put(take) }
        let goes = take.isFilm && bench == nil && !(back && Note.of(take.path) != nil)
        unseen = false; looks.stands = false
        stage.setAccessibilityLabel("\(looks.title), \(Words.ago(take.date))")
        stage.show(take, way, muted: quiet, plays: goes && isSeen) { [weak self] there in
            guard let self else { return }
            if !there { self.looks.film = false; self.looks.still = false; self.leaveBench(); self.say("This take cannot be opened"); return }
            if take.isFilm { self.listen(self.stage.pane.player) }
            self.begin()
            if goes, self.bench == nil { if self.isSeen { self.looks.playing = true; self.stage.play(true) } else { self.unseen = true } }
            self.looks.stands = true
            if back { self.back(true) }
        }
        refresh(calm: false)
    }

    private func refresh(calm: Bool) {
        let path: String? = switch on { case .take(let p): p; case .live(let p): "live:"+p; case .nothing: nil }
        strip.set(works: works, aside: aside, others: others, far: far, live: growing(), on: path, beside: beside?.path, found: take == nil ? [] : found, calm: calm)
        looks.canCompare = beside != nil || (take.map { t in (works.first { $0.takes.contains { $0.path == t.path } }?.takes.count ?? 0) > 1 } ?? false)
    }

    private func choose(_ take: Take) {
        following = false
        library.watch(take)
        if others, aside.contains(where: { $0.takes.contains { $0.path == take.path } }) { others = false }
        guard take.path != self.take?.path || take.date != self.take?.date || beside != nil else { refresh(calm: false); back(); return }
        show(take, .step, muted: false, back: true)
    }

    @objc func newest() {
        fold()
        if let wanted { open(wanted: wanted); return }
        before = nil
        leaveBench()
        following = true
        library.follow(true, now: true)
        until = .distantPast
        if stage.zoom > 1 { stage.zoom(to: 1) }
        if Folder.watched == nil, looks.folder == nil { stage.clear(); take = nil; on = .nothing; refresh(calm: false); empty(true); return }          // there is no agent yet, and here is how to get one
        if let g = growing().last { watch(g.id) } else if let t = works.first?.front, on != .take(t.path) || beside != nil { show(t, .arrive) }
        strip.reveal(true)
    }

    func step(_ by: Int) {
        let works = shown
        guard let take, let w = works.firstIndex(where: { $0.takes.contains { $0.path == take.path } }), let i = works[w].takes.firstIndex(where: { $0.path == take.path }) else { newest(); return }
        if works[w].takes.indices.contains(i+by) { choose(works[w].takes[i+by]) }
        else if works.indices.contains(w+by), let t = by > 0 ? works[w+by].front : works[w+by].takes.last { choose(t) }
        chrome(true)
    }

    func leap(_ by: Int) {
        let works = shown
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

    private func live(_ runs: [Running], _ films: [Drawing], _ far: Int) {
        self.runs = runs; self.films = films; self.far = far
        let all = growing()
        if all.isEmpty && works.isEmpty == false { empty(false) }
        if following, Date() > until || { if case .live = on { return true }; return false }() {
            if case .live(let path) = on, all.contains(where: { $0.id == "live:"+path }) { picture("live:"+path) }
            else if let g = all.last { picture(g.id) }
            else if case .live(let path) = on {                          // it ended. Its take comes in a moment, unless it was stopped
                DispatchQueue.main.asyncAfter(deadline: .now()+2) { [weak self] in
                    guard let self, self.pointed == nil, self.on == .live(path), !self.growing().contains(where: { $0.id == "live:"+path }) else { return }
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
            before = nil; leaveBench()                    // what is on it is not what comes on stage now
            fold(); lay(beside: nil); listen(nil)
            take = nil
            on = .live(path)
            looks.title = growing().first { $0.id == id }?.title ?? ""
            nothing()
            tell()
            empty(false)
        }
        let start = films.first { $0.folder == path }?.parts.first { $0.key == run.piece }?.start ?? 0
        let second = run.index.flatMap { run.fps > 0 ? Double(start+$0)/run.fps : nil }
        stage.show(frame: run.picture, folder: path, second: second, size: CGSize(width: run.width, height: run.height), first: first)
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
        fold()
        unseen = false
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
        if kind == .leftMouseDown { following = false; unseen = false; resume = looks.playing; stage.play(false); looks.playing = false; fold() }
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
        guard bench == nil, stage.reaches, !looks.playing, let close = stage.close() else { if asked != nil { forget() }; return }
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
        guard let receipt = Reader.receipt(take) else { return nil }
        let times: [Double], columns: Int, rows: Int
        if let stills = receipt["stills"] as? [[String: Any]] {
            guard let grid = receipt["sheet"] as? [Int], grid.count == 2, grid.allSatisfy({ $0 > 0 && $0 <= stills.count }) else { return nil }
            (columns, rows) = (grid[0], grid[1])
            times = stills.compactMap { $0["at"] as? Double }
            guard times.count == stills.count else { return nil }
        } else if let board = receipt["times"] as? [Double], board.count == 6 {
            (columns, rows, times) = (3, 2, board)
        } else {
            return Closer.Ask(take: take, at: receipt["at"] as? Double ?? 0, tile: all, box: box, size: size)
        }
        let w = 1.0/Double(columns), h = 1.0/Double(rows)
        let i = min(columns-1, max(0, Int(box.midX/w))), j = min(rows-1, max(0, Int(box.midY/h)))
        guard times.indices.contains(j*columns+i) else { return nil }
        let tile = CGRect(x: Double(i)*w, y: Double(j)*h, width: w, height: h)
        return Closer.Ask(take: take, at: times[j*columns+i], tile: tile, box: CGRect(x: (box.minX-tile.minX)/w, y: (box.minY-tile.minY)/h, width: box.width/w, height: box.height/h), size: size)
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
        guard bench == nil else { return }
        if beside != nil { lay(beside: nil); refresh(calm: false); return }
        guard let take, let w = works.first(where: { $0.takes.contains { $0.path == take.path } }), let i = w.takes.firstIndex(where: { $0.path == take.path }) else { return }
        // The one before it, or for the oldest the one after.
        if let other = w.takes.indices.contains(i+1) ? w.takes[i+1] : i > 0 ? w.takes[i-1] : nil { lay(beside: other) }
    }

    private func lay(beside other: Take?) {
        guard other?.path != beside?.path else { return }
        beside = other
        looks.comparing = other != nil
        if other != nil { following = false; unseen = false; stage.divide(at: 0.5); if take?.isFilm == true { looks.playing = false; stage.play(false) } }
        stage.compare(other)
        tell()
        if other != nil { refresh(calm: false) }
    }

    // Pointing at something. What somebody writes about it stays until it is sent or taken back, see Note.

    private func point(_ at: CGPoint, _ p: CGPoint) {
        if at.x < 0 { bench?.leave() }                   // beside the picture there is nothing
        if pointed != nil || at.x < 0 { leave(); return }
        if let bench {
            window?.makeFirstResponder(stage)
            bench.pick(at)
            if !narrow { return }                        // without room for the controls there are still words
        }
        guard looks.step == nil, let pane = stage.pane(at: p) else { return }
        var second: Double?, drawn: CGImage?
        if pane.take == nil { (drawn, second) = hold() }
        guard let take = pane.take ?? drawn.flatMap(running) else { return }
        if take.isFilm { pause(); second = pane.frame }
        unfold(Note.of(take.path) ?? Note(take, at, at: second), on: take)
        spot.add(CAAnimation.fade(0, 1, 0.2), forKey: "in")
        if !App.quiet { window?.makeKey() }
    }

    /// Open the field for a note, at its spot and at its second.
    private func unfold(_ note: Note, on take: Take) {
        if take.media.isEmpty, !note.isEmpty { stage.pause(on: note.frame) }
        if take.isFilm {
            let at = note.at ?? stage.pane.frame
            pause()
            if abs(stage.pane.frame-at) > 1e-4 { stage.seek(at) }
            strip.set(time: at)
        }
        following = false
        looks.note = note
        age()
        let field = Float(rootView: Pointed(face: looks))
        addSubview(field)
        field.setFrameSize(field.fittingSize)
        pointed = field
        spot.isHidden = false
        settle()
        focus()
    }

    /// Back at something somebody was writing about: the words are where they were left.
    private func back(_ first: Bool = false) {
        guard first || !following, pointed == nil, opening == nil, looks.step == nil, bench == nil || narrow else { return }
        switch on {
        case .take: if let take, let note = Note.of(take.path) { unfold(note, on: take) }
        case .live(let path): if let note = Note.of(path), note.isDrawn { unfold(note, on: note.take) }
        case .nothing: break
        }
    }

    /// Put the field away. The words stay with what they are about.
    private func fold() {
        spot.isHidden = true
        guard let pointed else { return }
        pointed.removeFromSuperview(); self.pointed = nil
        if bench == nil || looks.note?.isEmpty == true { looks.note = nil; looks.why = nil }
        focus()
        if held { proceed() } else { lookForUpdate() }
    }

    /// What a note is about, as it lies there now.
    private func now(_ note: Note) -> Take {
        if case .live = on { return note.take }
        return [find(note.take.path), take].compactMap { $0 }.first { $0.path == note.take.path } ?? note.take
    }

    /// Say so when the words are about another film or picture than the one that lies there by now.
    private func age() {
        looks.why = looks.note.flatMap { note in
            !note.isDrawn && now(note).media != note.take.media || note.isOld ? "The \(note.take.isFilm ? "film" : "picture") has changed since. Your words are about how it was." : nil
        }
        DispatchQueue.main.async { [weak self] in self?.settle() }          // the field is another size with it
    }

    /// Done with pointing. What was being drawn goes on, and what an agent wanted to show meanwhile comes.
    private func leave() {
        guard pointed != nil else { return }
        fold()
        if case .live(let path) = on { if growing().contains(where: { $0.id == "live:"+path }) { following = true; watch("live:"+path) } else { newest() } } else { changed(works, aside, []) }
        show()
    }
    private func show() { if let wanted { open(wanted: wanted) } }

    /// Escape in the field takes the note back.
    private func drop() {
        bench?.callOff()
        if let note = looks.note { note.forget(); toss(note) }
        finish()
    }
    /// The note is on its way, or taken back.
    private func finish() {
        looks.note = nil; looks.why = nil
        if pointed != nil { leave() } else { focus(); show() }
    }
    private func toss(_ note: Note) { notes.async { for file in [note.frame, note.seen] { try? FileManager.default.removeItem(atPath: file) } } }

    private func write(_ words: String) {
        guard var note = looks.note ?? take.map({ Note($0) }) else { return }
        let first = note.isEmpty
        note.says = words
        looks.note = words.isEmpty && pointed == nil ? nil : note
        if !note.isEmpty { if first { begun() }; return }
        guard !first else { return }
        toss(note)
        guard pointed != nil else { return }
        let take = now(note)                             // the next word begins another note, about what is there now
        looks.note = Note(take, note.spot, at: note.at ?? (take.isFilm ? stage.pane.frame : nil))
        age()
    }
    /// The first word settles what a note is about. What the engine has not said yet is added when it has.
    private func begun() {
        guard let bench, var note = looks.note, note.take.path == bench.take.path else { see(); return }
        let id = note.id, click = bench.click
        bench.commit()
        pause()
        if note.take.isFilm { note.at = stage.pane.frame }
        if let click { if pointed == nil { note.spot = click.spot } } else { (note.thing, note.title) = (bench.row, bench.row == nil ? nil : bench.heading) }
        note.keep()
        looks.note = note
        still(seen: true) { [weak self] bench in
            guard let self, let now = self.looks.note, now.id == id else { return }
            note = now
            if let click { (note.thing, note.title) = (click.row, click.title) } else if self.pointed == nil, let spot = bench.spot(of: note.thing) { note.spot = spot }
            note.view = bench.view
            note.hand = bench.hand.isEmpty ? nil : try? JSONSerialization.data(withJSONObject: bench.hand)
            note.keep()
            self.looks.note = note
            self.see()
        }
    }
    /// Keep what the window shows now, because it may show something else when the note is sent.
    private func see() {
        guard let note = looks.note else { return }
        var take = note.take
        let drawn = note.isDrawn ? hold().0 : nil
        if note.isDrawn { take.media = note.frame }
        let seen = note.isOld ? { nil } : stage.snapshot(note.spot, take.isFilm ? note.at : nil, take)
        Writing.begin()
        notes.async {
            func put(_ image: CGImage?, _ file: String) { try? image.flatMap(Pixels.jpeg)?.write(to: URL(fileURLWithPath: file), options: .atomic) }
            put(drawn, note.frame)
            put(seen(), note.seen)                       // the ring is where the person pointed
            DispatchQueue.main.async { Writing.end() }
        }
    }

    /// Keep the frame that is being drawn now where it is, and say at which second of the film it stands.
    private func hold() -> (CGImage?, Double?) {
        guard case .live(let path) = on else { return (nil, nil) }
        return stage.pause(path)
    }

    /// That frame as a take.
    private func running(_ frame: CGImage) -> Take? {
        guard case .live(let path) = on else { return nil }
        return Take(path: path, media: "", kind: .still, date: Date(), width: frame.width, height: frame.height)
    }

    /// The dot stays on its spot while the picture moves, and the words beside it.
    private func settle() {
        guard let note = looks.note, let pointed else { return }
        if pointed.frame.size != pointed.fittingSize { pointed.setFrameSize(pointed.fittingSize) }
        let p = stage.place(of: note.spot, in: note.take), s = pointed.frame.size
        spot.position = p
        let right = p.x+20+s.width < bounds.width-12, beside = right || p.x-20-s.width >= 12          // without room on either side it stands under the dot
        pointed.setFrameOrigin(NSPoint(x: right ? p.x+20 : max(12, p.x-20-s.width), y: min(bounds.height-s.height-12, max(52, beside ? p.y-s.height/2 : p.y+18))))
    }

    /// Send what was written. On the bench it may still have to be settled what that is about.
    private func send() {
        guard let note = looks.note, !note.isEmpty else { return }
        guard let bench else { post(); return }
        bench.ready(seen: true) { [weak self] in if self?.looks.note?.id == note.id { self?.post() } }
    }

    /// Leave the note, away from the main thread. The words are kept until they lie on the disk.
    private func post() {
        guard let note = looks.note, !note.isEmpty else { return }
        let says = note.says.trimmingCharacters(in: .whitespacesAndNewlines), name = "\(Int(Date().timeIntervalSince1970*1000))", old = note.isOld
        var take = note.take
        if note.isDrawn { take.media = note.frame }
        let line = Words.note(says, take, note.spot, at: note.at, drawn: note.isDrawn, old: old, thing: note.thing.map { (note.title ?? "")+($0.contains(", ") ? "" : " (\($0))") })
        Room.copy(line)
        var own: [String: Any] = ["says": says, "spot": [(note.spot.x*1e4).rounded()/1e4, (note.spot.y*1e4).rounded()/1e4], "when": ISO8601DateFormatter().string(from: Date())]          // the one that stays beside the take
        own["at"] = note.at.map { ($0*1000).rounded()/1000 }
        own["thing"] = note.thing; own["view"] = note.view?.said
        own["hand"] = note.hand.flatMap { try? JSONSerialization.jsonObject(with: $0) }
        if old { own["changed"] = "It was drawn again after these words were written. They are about how it was before" }
        var out = own
        if note.isDrawn { out["drawing"] = take.path } else { own["file"] = (take.media as NSString).lastPathComponent }
        out["pixel"] = [Int((note.spot.x*Double(take.width)).rounded()), Int((note.spot.y*Double(take.height)).rounded())]
        Note.going.insert(note.id)
        Writing.begin()
        notes.async { [weak self] in
            let home = Folder.desk(for: take.path, in: note.home)
            out["file"] = take.media
            if !take.path.hasPrefix(home+"/takes/"), let scene = Reader.source(take) {          // it lies somewhere else, so say where it was made
                out["scene"] = scene; out["take"] = take.from; out["receipt"] = take.scene == nil ? nil : take.receipt
            }
            let file = Folder.isEngine(home) ? Room.leave(out, home+"/takes/.live/said/"+name, note) : nil
            let well = file != nil || home.isEmpty && Reader.keep(own, take)          // without an Ashen it only lies beside the take
            DispatchQueue.main.async { self?.left(note, file, line, well) }
            if file != nil { _ = Reader.keep(own, take) }
            DispatchQueue.main.async {
                Writing.end()
                guard let self else { return }
                if let take = self.take { self.library.look(at: take) }
            }
        }
        finish()
    }

    /// Put a note where the engine finds it, with a picture of what the person saw, or leave nothing at all.
    private static func leave(_ said: [String: Any], _ name: String, _ note: Note) -> String? {
        var said = said
        try? FileManager.default.createDirectory(atPath: (name as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        func copy(_ file: String, _ end: String) -> Bool { (try? FileManager.default.copyItem(atPath: file, toPath: name+end)) != nil }
        let whole = !note.isDrawn || copy(note.frame, "-frame.jpg")
        if note.isDrawn { said["file"] = name+"-frame.jpg" }
        if copy(note.seen, ".jpg") { said["seen"] = name+".jpg" }
        if whole, let data = try? JSONSerialization.data(withJSONObject: said, options: [.withoutEscapingSlashes]),
           (try? data.write(to: URL(fileURLWithPath: name+".json"), options: .atomic)) != nil { return name+".json" }
        for end in [".jpg", "-frame.jpg"] { try? FileManager.default.removeItem(atPath: name+end) }
        return nil
    }

    /// What became of a note. The words that could not be saved come back where they were written.
    private func left(_ note: Note, _ file: String?, _ line: String, _ well: Bool) {
        Note.going.remove(note.id)
        if well { note.forget(); toss(note) }
        guard well else {
            if on == .take(note.take.path) || on == .live(note.take.path) { if bench != nil, !narrow, looks.note == nil { looks.note = note } else { back(true) } }
            if looks.note?.id == note.id { looks.why = "This could not be saved for your agent. It is copied, so you can paste it."; DispatchQueue.main.async { [weak self] in self?.settle() } }
            else { say("Your note could not be saved. Its words wait where you wrote them") }
            return
        }
        guard let file else { say("Copied. Paste it to your agent"); return }
        sent.append((file, line, Date()))
        looks.said = nil; looks.sent = .off
        DispatchQueue.main.asyncAfter(deadline: .now()+1.8) { [weak self] in self?.taken() }          // whoever listens has it by then
    }

    /// The app would end, but something is still being written.
    func wait() { looks.said = "Still saving. Ashen quits when that is done" }

    /// The app ends. What was changed and not kept is written down.
    func end() {
        bench?.commit()
        Draft.write()
        maker?.stop(); maker = nil
        finer.stop()
    }

    /// The engine gives a note its own number while it hands it to an agent, and takes it away when the agent has it. When that
    /// fails the note is back under its name.
    private func taken() {
        guard !sent.isEmpty else { return }
        let all = sent.map(\.file)
        notes.async {
            var waits = Set<String>(), gone = Set<String>()
            for file in all {
                let folder = (file as NSString).deletingLastPathComponent, stem = ((file as NSString).lastPathComponent as NSString).deletingPathExtension+"."
                guard let names = Reader.names(folder) else { waits.insert(file); continue }          // its disk may be away
                let ends = names.filter { $0.hasPrefix(stem) }.map { $0.dropFirst(stem.count) }
                if ends.contains("json") { waits.insert(file) } else if !ends.contains(where: { Int($0) != nil }) { gone.insert(file) }
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                let had = self.sent.contains { gone.contains($0.file) }
                self.sent.removeAll { gone.contains($0.file) }
                if had {
                    self.looks.sent = .here
                    DispatchQueue.main.asyncAfter(deadline: .now()+3) { [weak self] in
                        guard let self, self.looks.sent == .here else { return }
                        self.looks.sent = nil
                        self.taken()
                    }
                } else if self.looks.sent != .here, let one = self.sent.last(where: { waits.contains($0.file) }), one.at.timeIntervalSinceNow < -1.7 {
                    if self.looks.sent != .waits { self.looks.sent = .waits; self.chrome(true, for: 7) }
                } else if self.looks.sent == .waits { self.looks.sent = .off }          // somebody has it in hand
            }
        }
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
    @objc func whole() { if let bench { bench.ownCamera() } else { stage.zoom(to: 1) } }

    // The bench: the same window with what is in the scene on its left and what can be changed on its right.

    @objc func adjust() {
        if bench != nil { leaveBench(); return }
        guard let take, case .take = on, looks.step == nil, welcome == nil else { say("There is nothing to change yet"); return }
        fold()
        before = (take.path, following, looks.playing, beside)
        following = false
        lay(beside: nil)
        forget()
        pause()
        looks.found = nil
        put(take)
        begin()
        chrome(true)
        window?.makeFirstResponder(stage)
    }

    /// Lay a take on the bench, with a panel on either side.
    private func put(_ take: Take) {
        let new = bench == nil, one = Bench(take, at: 0, engine: finer, in: Closer.engine(of: take, bench: true))
        bench = one; looks.bench = one
        one.traced = { [weak self] p in self?.stage.trace(p?.box.flatMap { $0.width*$0.height > 0.9 ? nil : $0 }) }
        one.show = { [weak self] image, quick in
            guard let self, !self.looks.playing, let ask = self.all(of: take, quick) else { return }
            self.stage.pane.closer(image, ask, softly: !quick)
        }
        one.size = { [weak self] quick in self?.all(of: take, quick)?.size ?? CGSize(width: 640, height: 360) }
        one.again = { [weak self] in self?.bench?.trouble = nil; self?.begin() }
        one.allow = { [weak self] scripts, done in
            guard let self, let folder = Closer.engine(of: take, bench: true) else { return done(false) }
            self.allow(scripts, in: folder, done)
        }
        looks.note = Note.of(take.path)
        age()
        let old = sides
        sides = [Room.plate(side(Outline(bench: one))), Room.plate(side(Controls(bench: one, face: looks)))]
        for (i, v) in sides.enumerated() {
            v.translatesAutoresizingMaskIntoConstraints = false
            addSubview(v, positioned: .above, relativeTo: status)
            NSLayoutConstraint.activate([
                v.topAnchor.constraint(equalTo: topAnchor, constant: 52), v.bottomAnchor.constraint(equalTo: plate.topAnchor, constant: -10),
                v.widthAnchor.constraint(equalToConstant: i == 0 ? Outline.wide : Controls.wide),
                i == 0 ? v.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12) : v.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            ])
            if new { v.alphaValue = 0; NSAnimationContext.runAnimationGroup { $0.duration = 0.3; $0.timingFunction = CAAnimation.calm; v.animator().alphaValue = 1 } }
        }
        old.forEach { $0.removeFromSuperview() }
        room = nil
        fitBench()
        window?.recalculateKeyViewLoop()
    }
    private func side(_ view: some View) -> NSView { let f = Float(rootView: view); f.sizingOptions = []; f.solid = true; return f }

    /// Ask the engine what is in the scene, when there is one and it may run.
    private func begin() {
        guard let bench, let take, bench.take.path == take.path else { return }
        guard Reader.source(take) != nil else { bench.trouble = "This \(take.isFilm ? "film" : "picture") came without the scene it was made from. You can still say what you want changed."; return }
        if take.kind == .still, Reader.receipt(take) == nil { bench.trouble = "Nobody noted which second of the film this picture shows. You can still say what you want changed, or open the film itself."; return }
        guard let at = second(of: take) else { bench.trouble = "This is a sheet of several pictures. Open one picture or a film to change things in it."; return }
        guard looks.folder != nil else { bench.trouble = "Set up Ashen first. Then you can change things here."; return }
        guard Closer.engine(of: take, bench: true) != nil else { bench.trouble = "The Ashen this was made with is an older one. Update it, then try again."; return }
        bench.start(at: at)
    }

    /// The second a take shows. A sheet has several.
    private func second(of take: Take) -> Double? {
        if take.isFilm { return stage.pane.frame }
        guard take.kind == .still, let receipt = Reader.receipt(take), receipt["times"] == nil, receipt["stills"] == nil else { return nil }
        return receipt["at"] as? Double ?? 0
    }
    private func pause() {
        unseen = false
        guard looks.playing else { return }
        looks.playing = false
        stage.play(false)
        strip.set(time: stage.pane.frame)
    }
    /// What is seen counts: what was typed is taken in, a film rests, and `then` comes when the bench stands at the frame on screen.
    private func still(seen: Bool = false, _ then: @escaping (Bench) -> Void) {
        guard let bench else { return }
        bench.commit()
        pause()
        moment()
        bench.ready(seen: seen) { [weak bench] in bench.map(then) }
    }
    private func moment() {
        guard let bench, !looks.playing, let take, take.isFilm, stage.pane.take?.path == take.path, bench.take.path == take.path else { return }
        bench.move(to: stage.pane.frame)
    }

    /// The whole picture, as large as it stands in the window or small while something moves.
    private func all(of take: Take, _ quick: Bool) -> Closer.Ask? {
        guard stage.pane.take?.path == take.path else { return nil }
        let all = CGRect(x: 0, y: 0, width: 1, height: 1), r = stage.fit(stage.pane.size).size, dots = window?.backingScaleFactor ?? 2
        let k = min(dots, (quick ? 640 : 3400)/max(1, max(r.width, r.height)))
        return Closer.Ask(take: take, at: bench?.at ?? 0, tile: all, box: all, size: CGSize(width: r.width*k, height: r.height*k))
    }

    private var room: NSEdgeInsets?, narrow = false

    /// The panels need room. In a small window the picture keeps it.
    private func fitBench() {
        guard bench != nil else { return }
        let tall = bounds.height >= 420, right = tall && bounds.width >= 660, left = tall && bounds.width >= 920
        let next = NSEdgeInsets(top: right ? 52 : 0, left: left ? Outline.wide+26 : right ? 14 : 0, bottom: right ? 138 : 0, right: right ? Controls.wide+26 : 0)
        guard room == nil || !NSEdgeInsetsEqual(room!, next) else { return }
        room = next; narrow = !right
        if right { fold() } else if pointed == nil { DispatchQueue.main.async { self.back() } }          // the words are where there is a place for them
        sides[0].isHidden = !left; sides[1].isHidden = !right
        nameLeft.constant = left ? Outline.wide+28 : 26
        statusRight.constant = right ? -(Controls.wide+24) : -12
        stage.bench(next)
    }

    /// Everything is as it was before, except when a new take was kept. Then that one is on stage.
    private func leaveBench() {
        guard let bench else { return }
        bench.commit()
        let kept = bench.isKept ? bench.made : nil, waits = bench.canKeep, keeping = bench.keeping
        bench.close()
        self.bench = nil; looks.bench = nil
        fold(); looks.note = nil; looks.why = nil
        room = nil; narrow = false
        nameLeft.constant = 26; statusRight.constant = -12
        stage.pane.closer(nil)
        stage.bench(nil)
        for v in sides { NSAnimationContext.runAnimationGroup({ $0.duration = 0.22; v.animator().alphaValue = 0 }, completionHandler: { v.removeFromSuperview() }) }
        sides = []
        focus()
        guard let was = before else { return }
        before = nil
        if let kept { open(file: kept); return }
        if keeping { say("The new take comes as soon as it is drawn") } else if waits { say("What you changed waits here until you come back") }
        if was.path == take?.path {
            if let other = was.beside { lay(beside: other) }
            if Note.of(was.path) != nil { back(); return }
            following = was.following
            if was.playing { looks.playing = true; stage.play(true) }
        }
        changed(works, aside, [])
        if held { proceed() }
    }

    @objc func keep() {
        guard bench?.commit(stays: true) != false else { say(bench?.problem ?? ""); return }
        still { [weak self] bench in
            guard let self, !bench.over, bench.trouble == nil, !bench.keeping else { return }
            guard bench.canKeep else { self.say("Nothing is changed at this moment"); return }
            bench.keep(as: self.looks.title.hasPrefix("Study, ") ? nil : self.looks.title) { [weak self] bench, made, why in
                guard let self else { return }
                if let made { bench?.made = made; self.say("Kept as a new take. The old one stays") }
                else if let bench { bench.problem = why } else { self.sorry("The new take could not be made", "\(why ?? "")\n\nWhat you changed waits where you made it.") }
            }
        }
    }

    // The controls come with the pointer and go with it.

    /// The bar at the top and the window's own buttons go only when the picture has the whole screen to itself.
    private func stay(_ yes: Bool) {
        let whole = window?.styleMask.contains(.fullScreen) == true, on: CGFloat = yes || !whole ? 1 : 0
        NSAnimationContext.runAnimationGroup { c in
            c.duration = yes ? 0.22 : 0.5
            bar.animator().alphaValue = on
            window?.standardWindowButton(.closeButton)?.superview?.animator().alphaValue = welcome != nil || opening != nil ? 1 : on
        }
    }

    func chrome(_ yes: Bool, for seconds: Double = 2.4) {
        hide?.invalidate()
        stay(yes)
        if yes { hide = .scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in self?.rest() } }
        if yes, welcome == nil, looks.step == nil, !works.isEmpty || !growing().isEmpty {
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
        statusDown.isActive = false; statusUp.isActive = false
        (bright ? statusUp : statusDown)?.isActive = true
        NSAnimationContext.runAnimationGroup { c in
            c.duration = bright ? 0.22 : 0.5
            c.timingFunction = CAAnimation.calm
            c.allowsImplicitAnimation = true
            for v in [plate!, name!, actions!, bubble!, dusk] { v.animator().alphaValue = bright ? 1 : 0 }
            layoutSubtreeIfNeeded()
        }
    }

    /// Stay while the pointer rests on a control, someone types, or two takes are compared.
    private func rest() {
        guard let window else { return }
        let p = convert(window.mouseLocationOutsideOfEventStream, from: nil)
        let over = pointer && [plate!, actions!, bar!].contains { $0.frame.insetBy(dx: -6, dy: -6).contains(p) }
        if over || pointed != nil || looks.found != nil || bench != nil { chrome(true) } else {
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
        case 123...126 where bench != nil && event.modifierFlags.contains(.option):
            bench?.turn(event.keyCode == 123 ? -6 : event.keyCode == 124 ? 6 : 0, event.keyCode == 126 ? 5 : event.keyCode == 125 ? -5 : 0)
        case 123: step(-1)
        case 124: step(1)
        case 126: leap(-1)
        case 125: leap(1)
        case 53:
            bench?.callOff()
            if maker != nil { _ = ask() } else if pointed != nil { leave() } else if beside != nil { compare() } else if bench?.picked != nil { bench?.leave() } else if bench != nil { adjust() } else if stage.zoom > 1 { whole() } else { super.keyDown(with: event) }
        case 115: newest()
        default:
            switch event.charactersIgnoringModifiers {
            case "c": compare()
            case "m": mute()
            default: super.keyDown(with: event)
            }
        }
    }

    private var isSeen: Bool { window?.occlusionState.contains(.visible) == true }
    /// Nobody looks, so nothing plays. It goes on when somebody looks again.
    func seen(_ yes: Bool) {
        if !yes, looks.playing { looks.playing = false; stage.play(false); unseen = true }
        else if yes, unseen { unseen = false; if looks.film, !looks.playing, pointed == nil, bench == nil { looks.playing = true; stage.play(true) } }
    }

    // What is dropped on the window is opened.
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { dropped(sender) == nil ? [] : .link }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let path = dropped(sender) else { return false }
        DispatchQueue.main.async { self.open(file: path) }          // a question may follow, and whoever dropped it is waiting
        return true
    }
    private func dropped(_ sender: NSDraggingInfo) -> String? {
        guard looks.step == nil, let url = (sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL])?.first else { return nil }
        return url.hasDirectoryPath || Reader.opens(url.path) ? url.path : nil
    }
}
