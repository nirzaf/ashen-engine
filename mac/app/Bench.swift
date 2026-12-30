import SwiftUI

/// Something in the scene that can be picked, and what is inside it.
struct Thing: Identifiable, Equatable {
    var name: String, title: String, count: Int, inside: [Thing], box: CGRect?
    var more: Bool                                         // there is something inside that has to be asked for
    var id: String { name }

    init?(_ said: [String: Any]) {
        guard let name = said["name"] as? String else { return nil }
        self.name = name
        title = said["title"] as? String ?? Reader.plain(name)
        count = said["count"] as? Int ?? 1
        more = said["more"] as? Bool ?? false
        inside = (said["inside"] as? [[String: Any]] ?? []).compactMap(Thing.init)
        box = Thing.box(said["box"])
    }
    var isScene: Bool { ["camera", "light", "world"].contains(name) }          // an object with such a name is called objects.light

    /// Left, top, right and bottom, from 0 to 1.
    static func box(_ said: Any?) -> CGRect? {
        guard let b = said as? [Double], b.count == 4 else { return nil }
        return CGRect(x: b[0], y: b[1], width: b[2]-b[0], height: b[3]-b[1])
    }
}

/// What a control holds, in the form the engine gave it.
enum Value: Equatable {
    case number(Double), words(String), yes(Bool), many([Double]), none

    init(_ said: Any?) {
        switch said {
        case let n as NSNumber where CFGetTypeID(n) == CFBooleanGetTypeID(): self = .yes(n.boolValue)
        case let n as NSNumber: self = .number(n.doubleValue)
        case let s as String: self = .words(s)
        case let a as [Double]: self = .many(a)
        default: self = .none
        }
    }
    var said: Any {
        switch self {
        case .number(let n): n == n.rounded() && abs(n) < 1e9 ? Int(n) : n
        case .words(let s): s
        case .yes(let b): b
        case .many(let a): a
        case .none: NSNull()
        }
    }
    var number: Double? { if case .number(let n) = self { n } else { nil } }
    var many: [Double]? { if case .many(let a) = self { a } else { nil } }
    var text: String {
        switch self {
        case .number(let n): n.formatted(.number.precision(.fractionLength(0...3)).grouping(.never))
        case .words(let s): s
        case .yes(let b): b ? "On" : "Off"
        case .many(let a): a.map { Value.number($0).text }.joined(separator: ", ")
        case .none: ""
        }
    }

    var colour: NSColor? {
        if case .words(let s) = self, s.hasPrefix("#"), let n = Int(s.dropFirst().prefix(6), radix: 16), s.count >= 7 {
            return NSColor(srgbRed: Double(n >> 16)/255, green: Double(n >> 8 & 255)/255, blue: Double(n & 255)/255, alpha: 1)
        }
        return many.flatMap { $0.count >= 3 ? NSColor(srgbRed: $0[0], green: $0[1], blue: $0[2], alpha: 1) : nil }
    }
    func with(_ colour: NSColor) -> Value {
        guard let c = colour.usingColorSpace(.sRGB) else { return self }
        let rgb = [c.redComponent, c.greenComponent, c.blueComponent].map { min(1, max(0, Double($0))) }
        if let many { return .many(rgb.map { ($0*1e4).rounded()/1e4 }+many.dropFirst(3)) }
        return .words("#"+rgb.map { String(format: "%02x", Int(($0*255).rounded())) }.joined())
    }
}

/// One thing about a thing that a hand can change.
struct Field: Identifiable, Equatable {
    enum Kind: String { case number, color, choice, `switch`, text, place }
    var path: String, title: String, about: String, kind: Kind, value: Value
    var range: ClosedRange<Double>, step: Double?, choices: [Value], unit: String
    var id: String { path }

    init?(_ said: [String: Any]) {
        guard let path = said["path"] as? String, let kind = (said["type"] as? String).flatMap(Kind.init) else { return nil }
        self.path = path; self.kind = kind
        title = said["title"] as? String ?? Reader.plain(path)
        about = said["about"] as? String ?? ""
        value = Value(said["value"])
        let now = value.number ?? 0, low = said["low"] as? Double ?? min(0, 2*now), high = said["high"] as? Double ?? (now > 0 ? 2*now : low+1)
        range = low...max(low+1e-6, high)
        step = (said["step"] as? Double).flatMap { $0 > 0 ? $0 : nil }
        choices = (said["choices"] as? [Any] ?? []).map(Value.init)
        unit = said["unit"] as? String ?? ""
    }
}

/// Where somebody stands who looks around in a scene. The film keeps its own camera.
struct Viewpoint: Codable, Equatable {
    var eye: SIMD3<Double>, target: SIMD3<Double>, fov: Double

    init?(_ said: Any?) {
        guard let d = said as? [String: Any], let e = d["eye"] as? [Double], let t = d["target"] as? [Double], e.count == 3, t.count == 3 else { return nil }
        eye = SIMD3(e[0], e[1], e[2]); target = SIMD3(t[0], t[1], t[2]); fov = d["fov"] as? Double ?? 40
    }
    var said: [String: Any] { ["eye": [eye.x, eye.y, eye.z], "target": [target.x, target.y, target.z], "fov": fov] }

    /// Round what the camera looks at, in degrees. Up is z.
    mutating func turn(_ across: Double, _ up: Double) {
        let d = eye-target, r = max(1e-6, (d*d).sum().squareRoot())
        let a = atan2(d.y, d.x)-across * .pi/180, h = min(1.5, max(-1.5, asin(min(1, max(-1, d.z/r)))+up * .pi/180))
        eye = target+r*SIMD3(cos(h)*cos(a), cos(h)*sin(a), sin(h))
    }
    mutating func closer(_ by: Double) { eye = target+(eye-target)/by }
}

/// What a hand changed in one shot, and the way back. It belongs to that shot of that source and to nothing else, and it
/// lives as long as the app, so a new take can still be made of it when the bench is gone.
final class Draft {
    typealias Hand = [String: Any]
    let key: String, undo = UndoManager()
    var hand: Hand { didSet { pending = nil } }
    private(set) var kept: Hand?, keeping = false
    private var pending: String?                           // the name of a take that was asked for and has not come
    var changed: ((String?) -> Void)?                      // whoever has it open hears of a step back or forward

    private static var all: [String: Draft] = [:]
    static func of(_ key: String) -> Draft {
        if let one = all[key] { return one }
        let one = Draft(key)
        all[key] = one
        return one
    }
    private init(_ key: String) {
        self.key = key
        let old = Draft.stored.first { $0["key"] as? String == key }
        pending = old?["id"] as? String
        hand = (old?["hand"] as? Data).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? Hand ?? [:]
    }

    static func same(_ a: Hand, _ b: Hand?) -> Bool { b.map { (a as NSDictionary).isEqual($0) } ?? false }
    var isKept: Bool { Draft.same(hand, kept) }            // as it is now there is a take of it
    var canKeep: Bool { !hand.isEmpty && !isKept }

    /// One step, which can be taken back.
    func step(to new: Hand, _ title: String, _ name: String?) {
        let was = hand
        undo.registerUndo(withTarget: self) { draft in
            draft.step(to: was, title, name)
            draft.save()
            draft.changed?(name)
        }
        undo.setActionName(title)
        hand = new
    }

    // What was changed and not kept waits for the next time, also when the app has ended meanwhile.

    private static var stored: [[String: Any]] {
        get { UserDefaults.standard.array(forKey: "drafts") as? [[String: Any]] ?? [] }
        set { UserDefaults.standard.set(newValue, forKey: "drafts") }
    }
    func save() {
        Draft.stored = [line].compactMap { $0 }+Draft.stored.filter { $0["key"] as? String != key }
    }
    private var line: [String: Any]? {
        guard canKeep, let data = try? JSONSerialization.data(withJSONObject: hand) else { return nil }
        return ["key": key, "hand": data].merging(pending.map { ["id": $0] } ?? [:]) { a, _ in a }
    }
    static func write() { stored = all.values.compactMap(\.line)+stored.filter { all[$0["key"] as? String ?? ""] == nil } }

    /// Nobody has it open. What there is a take of begins anew the next time, and what holds nothing is let go.
    func close() {
        changed = nil
        if isKept { hand = [:]; kept = nil; undo.removeAllActions() }
        save()
        if !canKeep, !keeping { Draft.all[key] = nil }
    }

    /// Make a take of it. That goes on when the bench is gone. Asking again for one that never came, also after the app has
    /// ended, is asking for the same one.
    func keep(_ take: Take, at: Double, as name: String?, with engine: Closer, in root: String, _ done: @escaping (_ made: String?, _ why: String?) -> Void) {
        guard canKeep, !keeping else { return }
        keeping = true
        let now = hand, id = pending ?? UUID().uuidString
        pending = id
        save()
        Writing.begin()
        engine.ask(["do": "keep", "id": id, "name": name ?? NSNull(), "at": at, "hand": now, "shot": key], about: take, in: root) { answer, _ in
            self.keeping = false
            if !answer.isEmpty, self.pending == id { self.pending = nil }
            let made = answer["take"] as? String
            if made != nil {
                self.kept = now
                if self.changed == nil { self.close() } else { self.save() }
            }
            Writing.end()
            done(made, made == nil ? Bench.why(answer) : nil)
        }
    }
}

/// A scene somebody has open to change things in it. It has the engine draw what the hand changed. The take itself is
/// never touched.
final class Bench: ObservableObject {
    struct Picked: Equatable { var name: String, title: String, box: CGRect?, only: String?, spot: CGPoint? }
    /// A click the engine has not answered yet. The answer belongs to it, also when something else is picked by then.
    final class Click { let spot: CGPoint; var row: String?, title: String?; init(_ spot: CGPoint) { self.spot = spot } }
    /// The controls, for the row they were made for, and the name the engine gives the row a change is written under.
    struct Panel: Equatable { var row: String, name: String, fields: [Field] }
    typealias Hand = Draft.Hand

    @Published private(set) var things: [Thing] = []
    @Published private(set) var picked: Picked?
    @Published private(set) var panel: Panel?
    @Published private(set) var draft: Draft?              // of the shot that is on. Nothing can be changed before it is known
    @Published private(set) var opening = true
    @Published private(set) var reading = false
    @Published private(set) var slow = false               // whoever waits is told that something happens
    @Published var trouble: String? { didSet { settled() } }          // why nothing can be changed
    @Published var problem: String?                        // what the last change ran into
    @Published private(set) var view: Viewpoint?           // nil while it is the film's own camera
    @Published private(set) var alone = false              // only this copy, or all like it
    @Published var open: Set<String> = [] { didSet { for name in open.subtracting(oldValue) where way(to: name)?.last.map(inside)?.isEmpty == true { load(name) } } }
    @Published var more = false
    @Published var words = "" { didSet { if oldValue.isEmpty { seek() } } }
    @Published var typed: (() -> Bool)?                    // what stands in a field and does not count yet, and whether it can be taken in

    let take: Take
    private(set) var at: Double
    var show: (CGImage?, Bool) -> Void = { _, _ in }, traced: (Picked?) -> Void = { _ in }, size: (Bool) -> CGSize = { _ in .zero }
    var again: () -> Void = {}
    var allow: ([String], @escaping (Bool) -> Void) -> Void = { _, done in done(false) }          // whether a program may run
    var made: String?                                      // the newest take that was kept here
    private let engine: Closer, root: String?
    private var own: Viewpoint?
    private(set) var over = false
    private var deeper: [String: (inside: [Thing], more: Bool)] = [:]          // what is inside those that did not say all of it
    private var known = false { didSet { settled() } }     // the engine has said what there is at this second
    private var looked = -1 { didSet { settled() } }       // for which picture it has said where everything is
    private(set) var click: Click? { didSet { settled() } }          // what somebody clicked is not known yet
    private var after: [(seen: Bool, then: () -> Void)] = []
    private var asking = false                             // the person was asked whether a program may run, and has not said yes

    init(_ take: Take, at: Double, engine: Closer, in root: String?) { self.take = take; self.at = at; self.engine = engine; self.root = root }

    var hand: Hand { draft?.hand ?? [:] }
    var canUndo: Bool { draft?.undo.canUndo == true }
    var canRedo: Bool { draft?.undo.canRedo == true }
    var canKeep: Bool { typed != nil || draft?.canKeep == true }
    var keeping: Bool { draft?.keeping == true }

    func close() {
        commit()
        over = true
        callOff()
        stop(); settle?.cancel()
        draft?.close()
    }

    /// Take in what was typed, also when the cursor is still there. What is no number is let go, or `stays` in the field.
    @discardableResult func commit(stays: Bool = false) -> Bool {
        guard let now = typed else { return true }
        typed = nil
        if now() { return true }
        if stays { typed = now }
        return false
    }

    /// `then` comes when the engine has said which shot this is, what is in it and what was clicked, or that it cannot. It is
    /// about this moment, so it does not come when the film moves on, the bench closes or somebody calls it off. With `seen`
    /// it also waits until the engine has looked at the last change.
    func ready(seen: Bool = false, _ then: @escaping () -> Void) { after.append((seen, then)); settled() }
    func callOff() { after = [] }
    private func settled() {
        let none = trouble != nil || draft == nil
        guard known && click == nil || none else { return }
        let now = after.filter { !$0.seen || looked == number || none }
        after.removeAll { !$0.seen || looked == number || none }
        now.forEach { $0.then() }
    }

    // What the person asked to see has a number that grows with everything that changes it: the hand, the camera, the second.
    // An answer to an older one is not shown. Only the small pictures of one movement of the hand may follow it on its way.

    private var number = 0, began = 0, gesture: String?, held = false, rest: DispatchWorkItem?
    private var choice = 0                                 // and what is picked has one of its own

    /// `what` is the same for all that belongs to one movement.
    private func moved(_ what: String) {
        number += 1
        if gesture != what { stop(); gesture = what; began = number }
        rest?.cancel()
        guard !held else { return }
        let work = DispatchWorkItem { [weak self] in self?.stop() }
        rest = work
        DispatchQueue.main.asyncAfter(deadline: .now()+0.6, execute: work)
    }
    private func stop() {
        rest?.cancel()
        guard gesture != nil else { return }
        gesture = nil; held = false
        draft?.save()
    }

    // Asking.

    private func ask(_ what: [String: Any], _ done: @escaping ([String: Any], CGImage?) -> Void) {
        guard let root else { return }
        var what = what
        what["at"] = at; what["hand"] = hand; what["shot"] = draft?.key
        if let view { what["view"] = view.said }
        engine.ask(what, about: take, in: root) { [weak self] answer, image in
            guard let self, !self.over else { return }
            done(answer, image)
        }
    }
    static func why(_ answer: [String: Any]) -> String { answer["no"] as? String ?? "The engine did not answer." }

    func start(at time: Double) { at = time; opening = draft == nil; asking = false; look() }

    /// What there is, where it is in the picture, and which shot of which source that is.
    private func look() {
        guard !asking else { return }
        let mine = number
        ask(["do": "things"]) { [weak self] answer, _ in
            guard let self else { return }
            guard mine == self.number, !self.asking else { return }          // the newer picture brings its own look
            self.reading = false
            if let scripts = answer["asks"] as? [String], !scripts.isEmpty {
                self.asking = true
                self.allow(scripts) { [weak self] yes in
                    guard let self, !self.over else { return }
                    if yes { self.asking = false; self.look() } else { self.opening = false; self.trouble = "This scene is a Python program that may not run on this Mac, so it stays closed." }
                }
                return
            }
            self.opening = false
            if let shot = answer["shot"] as? String, shot != self.draft?.key {          // another shot, or its source was changed
                self.stop()
                let stood = self.view != nil
                if self.draft != nil { self.draft?.close(); self.view = nil; self.deeper = [:]; self.panel = nil }
                let draft = Draft.of(shot)
                draft.changed = { [weak self] in self?.stepped($0) }
                self.draft = draft
                if answer["other"] as? Bool == true || !draft.hand.isEmpty || stood { self.draw(); return }          // with its own hand, and then the next look
            }
            guard self.draft != nil, let said = answer["things"] as? [[String: Any]], answer["changes"] as? Bool != false else {
                self.things = []; self.leave()
                self.trouble = answer["why"] as? String ?? (answer["things"] == nil ? Bench.why(answer) : "Nothing in this scene can be changed by hand.")
                return
            }
            self.trouble = nil
            let things = said.compactMap(Thing.init), was = self.picked.flatMap { self.way(to: $0.name)?.last?.box }
            if things != self.things { self.things = things }
            if let own = Viewpoint(answer["view"]) { self.own = own }
            self.deeper = self.deeper.filter { self.open.contains($0.key) || !self.words.isEmpty }
            for one in self.deeper.keys { self.load(one, again: true) }
            self.seek()
            // What is picked may have moved, and what it holds may be something else at this second.
            if var p = self.picked { p.box = self.way(to: p.name)?.last?.box; if p.box != was { p.spot = nil }; self.picked = p; self.read() }
            self.traced(self.picked)
            self.known = true
            self.looked = mine
        }
    }

    // The outline. A long list inside a thing is asked for when somebody opens it or looks for a word.

    func inside(_ thing: Thing) -> [Thing] { deeper[thing.name]?.inside ?? thing.inside }
    func hasMore(_ thing: Thing) -> Bool { deeper[thing.name]?.more ?? thing.more }
    func like(_ words: String, in some: [Thing]? = nil) -> [Thing] {
        (some ?? things).flatMap { one in ([one.title, one.name].contains { $0.localizedCaseInsensitiveContains(words) } ? [one] : [])+like(words, in: inside(one)) }
    }
    private func way(to name: String, in some: [Thing]? = nil) -> [Thing]? {     // down to it
        for one in some ?? things { if one.name == name { return [one] }; if let way = way(to: name, in: inside(one)) { return [one]+way } }
        return nil
    }
    /// What else is inside, a piece at a time, or the same as before once more because it may have moved.
    func load(_ name: String, again: Bool = false) {
        guard let one = way(to: name)?.last, again || hasMore(one) else { return }
        let mine = number, had = again ? [] : inside(one), most = again ? inside(one).count : 0
        var what: [String: Any] = ["do": "things", "name": name]
        if !had.isEmpty { what["from"] = had.count }
        ask(what) { [weak self] answer, _ in
            guard let self, mine == self.number, let said = (answer["things"] as? [[String: Any]])?.first.flatMap(Thing.init) else { return }
            self.objectWillChange.send()
            let rest = most > said.inside.count ? Array(self.deeper[name]?.inside.dropFirst(said.inside.count) ?? []) : []
            self.deeper[name] = (had+said.inside+rest, rest.isEmpty ? said.more && !said.inside.isEmpty : self.deeper[name]?.more ?? said.more)
            if !again { self.seek() }
        }
    }
    /// While somebody looks for a word, all that is inside is fetched, one piece after the other.
    private func seek() {
        func next(_ some: [Thing]) -> Thing? { for one in some { if hasMore(one) { return one }; if let deep = next(inside(one)) { return deep } }; return nil }
        if !words.isEmpty, let one = next(things) { load(one.name) }
    }

    // Picking.

    /// What the panel is about: the one that was clicked, or all that are like it.
    var heading: String { picked.map { heading($0, alone) } ?? "" }
    private func heading(_ p: Picked, _ alone: Bool) -> String { alone || p.only == nil ? p.title : way(to: p.name)?.last?.title ?? p.title }
    /// The row that is meant: this one copy, or the thing.
    var row: String? { picked.map { alone ? $0.only ?? $0.name : $0.name } }
    /// Where a row is in the picture.
    func spot(of row: String?) -> CGPoint? {
        guard let row else { return nil }
        if row == self.row, let spot = picked?.spot { return spot }
        return (row == self.row ? picked?.box : way(to: row)?.last?.box).map { CGPoint(x: $0.midX, y: $0.midY) }
    }
    var isReady: Bool { known && panel != nil && panel?.row == row }              // the controls are for what is picked and seen

    /// Whatever is under the pointer.
    func pick(_ spot: CGPoint) {
        guard draft != nil else { return }
        commit()
        stop()
        let click = Click(spot), alone = alone
        choice += 1; reading = true; self.click = click
        let mine = number, this = choice
        ask(["do": "pick", "spot": [spot.x, spot.y]]) { [weak self] answer, _ in
            guard let self else { return }
            defer { if self.click === click { self.click = nil } }
            let found = (answer["name"] as? String).map { Picked(name: $0, title: answer["title"] as? String ?? Reader.plain($0), box: Thing.box(answer["box"]), only: answer["only"] as? String, spot: spot) }
            if let found { click.row = alone ? found.only ?? found.name : found.name; click.title = self.heading(found, alone) }
            guard this == self.choice else { return }
            self.reading = false
            guard mine == self.number else { return }                            // the picture is another one by now
            if let found { self.take(found) } else { self.leave() }
        }
    }
    func choose(_ name: String?) {
        guard let name, let one = way(to: name)?.last else { return }
        commit()
        choice += 1; reading = false
        guard name != picked?.name || !isReady else { return }
        stop()
        take(Picked(name: name, title: one.title, box: one.box, only: nil, spot: nil))
    }
    func only(_ this: Bool) {
        guard this != alone else { return }
        commit()
        stop()
        choice += 1; alone = this
        read()
    }
    private func take(_ one: Picked) {
        problem = nil
        if one.name != picked?.name { panel = nil; more = false }
        picked = one
        alone = alone && one.only != nil
        open.formUnion(way(to: one.name)?.dropLast().map(\.name) ?? [])
        traced(one)
        NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested, userInfo: [.announcement: "\(one.title) picked", .priority: NSAccessibilityPriorityLevel.high.rawValue])
        read()
    }
    func leave() { stop(); choice += 1; picked = nil; panel = nil; reading = false; problem = nil; traced(nil) }

    private func read() {
        guard let row, draft != nil else { return }
        reading = true
        let mine = number, this = choice
        ask(["do": "fields", "name": row]) { [weak self] answer, _ in
            guard let self, this == self.choice, mine == self.number else { return }          // the next look reads them again
            self.reading = false
            guard let said = answer["fields"] as? [[String: Any]], let name = answer["name"] as? String else { self.panel = nil; self.problem = Bench.why(answer); return }
            var new = Panel(row: row, name: name, fields: said.compactMap(Field.init))
            if let now = self.panel, now.row == row {          // the controls stay where they are while somebody works with them
                let place = Dictionary(now.fields.enumerated().map { ($1.path, $0) }, uniquingKeysWith: { a, _ in a })
                new.fields = new.fields.enumerated().sorted { (place[$0.element.path] ?? .max, $0.offset) < (place[$1.element.path] ?? .max, $1.offset) }.map(\.element)
            }
            if new != self.panel { self.panel = new }
        }
    }

    // The hand.

    private static func put(_ value: Any?, _ way: ArraySlice<String>, in row: Hand) -> Hand {
        guard let key = way.first else { return row }
        var row = row
        if way.count == 1 { row[key] = value; return row }
        let deep = put(value, way.dropFirst(), in: row[key] as? Hand ?? [:])
        row[key] = deep.isEmpty ? nil : deep
        return row
    }
    private func way(_ field: Field) -> [String] { [panel?.name ?? ""]+field.path.split(separator: ".").map(String.init) }

    func isChanged(_ field: Field) -> Bool {
        var at: Any? = hand
        for key in way(field) { at = (at as? Hand)?[key] }
        return at != nil
    }

    /// `going`: more of the same may follow at once, as it does while somebody looks for a color.
    func set(_ field: Field, _ value: Value, going: Bool = false) {
        guard isReady, let i = panel?.fields.firstIndex(where: { $0.path == field.path }), panel?.fields[i].value != value else { return }
        panel?.fields[i].value = value
        change(field, value.said)
        if !going, !held { stop() }
    }
    /// A slider that is held is one step to undo, however long it takes.
    func hold(_ yes: Bool) { stop(); held = yes }
    /// Back to what the scene itself says.
    func clear(_ field: Field) {
        guard isReady else { return }
        stop()
        change(field, nil)
        stop()
        read()
    }

    private func change(_ field: Field, _ value: Any?) {
        guard let draft, let panel else { return }
        let new = Bench.put(value, way(field)[...], in: draft.hand), what = panel.row+"\n"+field.path, first = gesture != what
        moved(what)
        objectWillChange.send()
        if first { draft.step(to: new, field.title, picked?.name) } else { draft.hand = new }
        problem = nil
        draw(quick: true)
    }
    /// Somebody went a step back or forward. Show what it was about.
    private func stepped(_ name: String?) {
        stop()
        moved("step"); stop()
        objectWillChange.send()
        draw(quick: true)
        if let name, name != picked?.name { choose(name) } else { read() }
    }

    // The picture. While something moves it is a small one, and when it rests the full one follows, and then what is in it.

    private var wanted: Bool?, busy = false, drawn = 0, settle: DispatchWorkItem?

    private func draw(quick: Bool = false) {
        settle?.cancel()
        wanted = quick
        next()
    }

    private func next() {
        guard !busy, let quick = wanted else { return }
        wanted = nil
        guard draft != nil, !hand.isEmpty || view != nil else { show(nil, false); if quick { calm() } else { look() }; return }          // the film's own frame says it best
        busy = true
        drawn += 1
        let mine = number, this = drawn
        DispatchQueue.main.asyncAfter(deadline: .now()+0.8) { [weak self] in if let self, self.busy, self.drawn == this { self.slow = true } }
        let size = size(quick)
        var what: [String: Any] = ["box": [0, 0, 1, 1], "size": [Int(size.width), Int(size.height)]]
        if quick { what["quick"] = true }
        ask(what) { [weak self] answer, image in
            guard let self else { return }
            self.busy = false
            let other = answer["other"] as? Bool == true          // the film is in another shot by now, so see what is there
            if self.slow { self.slow = false }
            if mine == self.number || quick && mine >= self.began {
                if let image { self.show(image, quick); self.problem = nil } else if !other { self.problem = Bench.why(answer) }
            }
            if self.wanted != nil { self.next() } else if quick, !other { self.calm() } else { self.look() }
        }
    }
    private func calm() {
        settle?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.look(); self?.draw() }          // where things are is known sooner than the full picture
        settle = work
        DispatchQueue.main.asyncAfter(deadline: .now()+0.25, execute: work)
    }

    /// The film stands at another second. Until the engine has looked there, nothing can be changed.
    func move(to time: Double) {
        guard abs(time-at) > 1e-4 else { return }
        commit()
        objectWillChange.send()
        at = time
        moved("second")
        known = false
        callOff()
        lose()
        draw(quick: true)
    }

    // Looking around.

    func turn(_ across: Double, _ up: Double) { stand { $0.turn(across, up) } }
    func closer(_ by: Double) { stand { $0.closer(by) } }
    private func stand(_ way: (inout Viewpoint) -> Void) {
        guard draft != nil, var now = view ?? own else { return }
        way(&now)
        moved("camera")
        view = now
        lose()
        draw(quick: true)
    }
    func ownCamera() { guard view != nil else { return }; moved("own camera"); view = nil; lose(); draw(quick: true) }
    /// The picture moves under the line, so it goes until the engine says where the thing is now.
    private func lose() { picked?.spot = nil; traced(nil) }

    /// A new take of what is changed. `done` hears why there is none, also when the bench is gone by then.
    func keep(as name: String?, _ done: @escaping (Bench?, String?, String?) -> Void) {
        guard let draft, let root else { return }
        stop()
        draft.keep(take, at: at, as: name, with: engine, in: root) { [weak self] made, why in
            let here = self.flatMap { $0.over || $0.draft !== draft ? nil : $0 }
            here?.objectWillChange.send()
            done(here, made, why)
        }
        objectWillChange.send()
    }
    /// Whether what is on the bench is the take that was kept here.
    var isKept: Bool { made != nil && draft?.isKept == true }

    /// Whether what is picked and seen is what a note is about.
    func shows(_ note: Note) -> Bool { click != nil || note.thing == row && !isLater(note) }
    private func isLater(_ note: Note) -> Bool { note.at.map { abs($0-at) > 1e-3 } ?? false }
    func about(_ note: Note) -> String { "Your words are about \(note.title.map { "“\($0)”" } ?? "the whole picture")"+(isLater(note) ? ", at \(Strip.clock(note.at!))" : "") }
}
