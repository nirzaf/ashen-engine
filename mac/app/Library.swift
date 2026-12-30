import Foundation

/// A render that is running now, from takes/.live.
struct Running: Equatable {
    var root: String, pid: Int32, began: Double, doing: String, folder: String, name: String?, piece: String?
    var frame: Int, frames: Int, fps: Double, width: Int, height: Int, left: Double?
    var picture: String, pictured: Double, index: Int?          // its newest frame, and when that was drawn
    var progress: Double { frames > 0 ? min(1, Double(frame)/Double(frames)) : 0 }

    /// A number as the engine writes them. Anybody can write into such a file, and what no count can be is none.
    static func count(_ said: Any?) -> Int? { (said as? Int).flatMap { 0...Int(Int32.max) ~= $0 ? $0 : nil } }
    static func seconds(_ said: Any?) -> Double? { (said as? Double).flatMap { abs($0) < 1e9 ? $0 : nil } }
}

/// A film that is being drawn now, from its pieces/now.json.
struct Drawing: Equatable {
    struct Part: Equatable { var key: String, shot: String, start: Int, frames: Int, done: Bool }
    var root: String, folder: String, title: String, doing: String, left: Double?, noted: Double
    var parts: [Part], shots: [String], frames: Int, width: Int, height: Int
}

/// Everything under one Ashen folder and the worktrees that belong to it. Lives on its own queue
/// and tells the main thread what changed. It only ever reads.
///
/// Many may work in worktrees at once. What is made there is near only in the one somebody watches: the one they last
/// picked a take from, or, while they are live, the one where work goes on. That stays with one until it rests.
final class Library {
    var changed: (([Work], [Work], Set<String>) -> Void)?  // the works, those of the other worktrees, and the near takes that are new since the last time
    var live: (([Running], [Drawing], Int) -> Void)?       // and how many are drawn in the other worktrees
    var taken: (() -> Void)?                               // something moved where the notes for the agent wait
    var edited: ((String) -> Void)?                        // the name of a file somebody just changed
    var found: ((Take, [Found]) -> Void)?                  // what is known about the film that is looked at

    private let queue = DispatchQueue(label: "ashen.library", qos: .userInitiated)
    private var home = "", roots: [String] = [], watched: String?, stream: FSEventStreamRef?
    private var takes: [String: [Take]] = [:]              // by the folder they were read from
    private var known = false, saving = false
    private var follows = true, later = false
    private var made: [String: Double] = [:], moved = 0.0          // when each checkout last made something, and when anything last moved near
    private var runs: [Running] = [], films: [Drawing] = []
    private var watchedFilms: Set<String> = []             // films outside takes/ that are being drawn
    private var guests: Set<String> = []                   // what somebody opened from elsewhere. It stays until another Ashen is watched
    private var seen: Take?
    private var exits: [Int32: DispatchSourceProcess] = [:]

    static let cache: URL = {
        let url = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("Ashen", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    func open(_ path: String) {
        queue.async { [self] in
            home = Folder.main(of: path)
            let own = Folder.real(path)
            watched = own == home ? nil : own
            roots = [home]+Folder.worktrees(of: home)          // so that what is far is told apart from the start
            takes = [:]; known = false
            runs = []; films = []; watchedFilms = []; guests = []; seen = nil
            made = watched.map { [$0: Date().timeIntervalSince1970] } ?? [:]          // a worktree somebody asked for stays until there is something newer
            tellLive()
            let file = index
            if let data = try? Data(contentsOf: file), let old = try? PropertyListDecoder().decode([String: [Take]].self, from: data) { takes = old }
            if !takes.isEmpty { publish([]) }              // what was here last time, at once
            find()
        }
    }

    /// Go along with the worktree a take is from, when it is from one.
    func watch(_ take: Take) {
        queue.async { [self] in
            let root = String(Shelf.root(take))
            guard root != watched, roots.dropFirst().contains(root) else { return }
            watched = root
            publish([])
            tellLive()
        }
    }

    /// Live or not. `now`: somebody asks for what is newest, wherever it is.
    func follow(_ on: Bool, now: Bool = false) { queue.async { [self] in follows = on; if on { go(now: now) } } }

    /// While somebody is live, go where work goes on. Whether it went, and told so.
    @discardableResult private func go(_ new: Set<String> = [], now: Bool = false) -> Bool {
        let busy = busy
        guard follows, known, !busy.contains(where: isNear),
              let to = busy.last(where: roots.contains) ?? roots.max(by: { made[$0] ?? 0 < made[$1] ?? 0 }), !isNear(to) else { return false }
        let rests = Date().timeIntervalSince1970-moved
        guard now || rests >= 7 else {
            if !later { later = true; queue.asyncAfter(deadline: .now()+max(0.1, 7-rests)) { [self] in later = false; go() } }
            return false
        }
        watched = to
        publish(new)
        tellLive()
        return true
    }
    /// Where something is drawn now, the latest last. What only waits for its turn draws nothing.
    private var busy: [String] { films.filter { $0.doing != "waiting" }.map(\.root)+runs.filter { $0.doing != "waiting" }.map(\.root) }
    private func note(_ take: Take) {
        let root = String(Shelf.root(take)), now = Date().timeIntervalSince1970
        if !take.isCheck { made[root] = max(made[root] ?? 0, min(take.date.timeIntervalSince1970, now)) }
    }

    /// What it is that somebody opened.
    enum Opened { case gone, engine, undrawn, folder, scene, take(Take), nothing }

    /// Find out about something, wherever it lies, and keep it near when it can be shown. A part of a take stands for the take.
    func find(_ path: String, _ done: @escaping (String, Opened) -> Void) {
        queue.async { [self] in
            var path = Folder.real(path)
            let what = opened(&path)
            DispatchQueue.main.async { done(path, what) }
        }
    }
    private func opened(_ path: inout String) -> Opened {
        let there = FileManager.default.fileExists(atPath:)
        var isFolder: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isFolder) else { return .gone }
        if Folder.isEngine(path) { return .engine }
        if !isFolder.boolValue {
            let up = (path as NSString).deletingLastPathComponent, name = (path as NSString).lastPathComponent, file = path
            if there(up+"/receipt.json") || there(up+"/film.json"),
               ["receipt.json", "film.json", "scene.json", "shot.py", "notes.json"].contains(name) || Library.read(up).contains(where: { $0.path == up && $0.media == file }) { path = up; return opened(&path) }
            if Reader.scenes.contains((name as NSString).pathExtension.lowercased()) { return .scene }
        }
        let asked = path
        func have() -> [Take] { takes.values.joined().filter { $0.path == asked || $0.media == asked } }
        var found = have()
        let past = (path as NSString).deletingLastPathComponent
        if found.isEmpty, roots.contains(where: { past == $0+"/takes/.live/past" }) { read([past]); found = have() }          // an agent shows it this moment
        if found.isEmpty || guests.contains(asked) {       // nobody but the person says that what lies elsewhere is still the same
            found = guest(path)
            if isFolder.boolValue, !found.contains(where: { $0.path == asked }) { return there(path+"/film.json") ? .undrawn : .folder }
            guard !found.isEmpty else { return .nothing }
            takes[path] = found
            if !roots.contains(where: { asked.hasPrefix($0+"/takes/") }), guests.insert(path).inserted {
                watchedFilms.insert(path)
                listen()
            }
            publish([]); save()
        }
        return (found.first { $0.isFilm } ?? found.max { $0.date < $1.date }).map { .take($0) } ?? .nothing
    }

    /// What lies elsewhere. Without a receipt of its own it may be a copy of something that was made here.
    private func guest(_ path: String) -> [Take] {
        Library.read(path).map { own in
            guard own.from == nil, own.receipt == nil, own.path == own.media, let twin = takes.values.joined().first(where: {
                $0.path != own.path && $0.isFilm == own.isFilm && $0.width == own.width && $0.height == own.height && Reader.same($0.media, own.media) && Reader.source($0) != nil
            }) else { return own }
            var take = own
            take.from = twin.from ?? twin.path; take.movie = twin.movie ?? twin.media; take.scene = nil
            return take
        }
    }

    /// Read what is known about a film, now and whenever something moves in its folder.
    func look(at take: Take) { queue.async { [self] in seen = take; tell() } }
    private func tell() {
        guard let take = seen else { return }
        let all = Reader.found(take)
        DispatchQueue.main.async { self.found?(take, all) }
    }

    private func isNear(_ root: String) -> Bool { root == watched || root == home || !roots.contains(root) }

    private var index: URL { Library.cache.appendingPathComponent("takes-\(home.hashValueStable).plist") }

    /// The folder and its worktrees, as git itself keeps them.
    private func find() {
        roots = [home] + Folder.worktrees(of: home)
        listen()
        scan()
        look()
    }

    private func listen() {
        if let stream { FSEventStreamStop(stream); FSEventStreamInvalidate(stream); FSEventStreamRelease(stream) }
        // The system does not watch what is not there yet, so before the first take it is the folder around it.
        let there = FileManager.default.fileExists(atPath:)
        let paths = roots.flatMap { r in there(r+"/takes") ? ["/takes", "/mac", "/films"].map { r+$0 }.filter(there) : [r] } + [Folder.trees(of: home)] + watchedFilms
        var context = FSEventStreamContext(version: 0, info: Unmanaged.passUnretained(self).toOpaque(), retain: nil, release: nil, copyDescription: nil)
        stream = FSEventStreamCreate(nil, { _, info, count, paths, _, _ in
            let library = Unmanaged<Library>.fromOpaque(info!).takeUnretainedValue()
            library.heard(Array((unsafeBitCast(paths, to: NSArray.self) as! [String]).prefix(count)))
        }, &context, paths as CFArray, FSEventStreamEventId(kFSEventStreamEventIdSinceNow), 0.12,
           FSEventStreamCreateFlags(kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagUseCFTypes))
        FSEventStreamSetDispatchQueue(stream!, queue)
        FSEventStreamStart(stream!)
    }

    private func heard(_ paths: [String]) {
        var dirty = Set<String>(), running = false, trees = false, notes = false
        for path in paths {
            if path.hasPrefix(Folder.trees(of: home)) { trees = trees || path.hasSuffix("/gitdir"); continue }
            if let film = watchedFilms.first(where: { path == $0 || path.hasPrefix($0+"/") }) {
                running = true
                if !path.contains("/pieces/") { dirty.insert(film) }
                continue
            }
            touch(path)
            guard let root = roots.filter({ path.hasPrefix($0+"/takes/") }).max(by: { $0.count < $1.count }) else { continue }
            let parts = path.dropFirst(root.count+7).split(separator: "/", maxSplits: 3).map(String.init)
            guard let first = parts.first else { continue }
            if first == ".live" {
                if parts.count > 1, parts[1] == "past" { dirty.insert(root+"/takes/.live/past") } else if parts.count > 1, parts[1] == "said" { notes = true } else { running = true }
                continue
            }
            if first.hasPrefix(".") || first == "scenes" { continue }
            if first == "films" {
                if parts.count > 3, parts[2] == "pieces" {
                    if parts[3] == "now.json" { running = true }
                    if parts[3] != "draft.json" && parts[3] != "final.json" { continue }
                }
                if parts.count > 1 { dirty.insert(root+"/takes/films/"+parts[1]) }
            } else if Library.shelves.contains(first) {
                if parts.count > 2, parts[2].hasPrefix("sheet") { dirty.insert(root+"/takes/"+first+"/"+parts[1]) }
            } else {
                dirty.insert(root+"/takes/"+first)
            }
        }
        if notes { DispatchQueue.main.async { self.taken?() } }
        if trees { find(); return }
        if running { look() }
        if !dirty.isEmpty { read(dirty) }
        if let seen, dirty.contains(where: { seen.path == $0 || seen.path.hasPrefix($0+"/") }) { tell() }
    }

    private var touched = ("", 0.0)

    /// Work between two pictures: a file of a scene or of the engine was written just now.
    private func touch(_ path: String) {
        let name = (path as NSString).lastPathComponent
        guard ["py", "json", "metal", "mm", "md"].contains((name as NSString).pathExtension), !name.hasPrefix("."), !["receipt.json", "notes.json", "now.json"].contains(name),
              !(path.contains("/takes/") && name.hasSuffix(".json") && name != "film.json"),          // the engine keeps its own books there
              !path.contains("/takes/shot-"), !path.contains("/takes/.live"), !path.contains("/takes/scenes/"), !path.contains("/pieces/"),
              follows || isNear(roots.filter({ path.hasPrefix($0+"/") }).max { $0.count < $1.count } ?? ""),
              let at = Reader.stamp(path), Date().timeIntervalSince1970-at < 5, touched.0 != path || at > touched.1 else { return }
        touched = (path, at)
        DispatchQueue.main.async { self.edited?(name) }
    }

    private static let shelves: Set = ["sculptures", "models", "figures", "places"]

    private func read(_ folders: Set<String>) {
        var new = Set<String>(), any = false
        for folder in folders {
            let stays = guests.contains(folder), before = takes[folder] ?? [], now = stays ? guest(folder) : Library.read(folder)
            if before == now || stays && now.isEmpty && FileManager.default.fileExists(atPath: folder) { continue }          // it may be half written
            any = true
            takes[folder] = now.isEmpty ? nil : now
            for take in now where before.first(where: { $0.path == take.path })?.date != take.date {
                new.insert(take.path)
                note(take)
                if isNear(String(Shelf.root(take))) { moved = Date().timeIntervalSince1970 }
            }
        }
        if any { if !go(new) { publish(new) }; save() }
    }

    static func read(_ folder: String) -> [Take] {
        var isFolder: ObjCBool = false
        guard FileManager.default.fileExists(atPath: folder, isDirectory: &isFolder) else { return [] }
        if folder.contains("/takes/.live/past/"), let look = Reader.look(folder) { return [look] }
        if !isFolder.boolValue { return Reader.alone(folder).map { [Reader.traced($0)] } ?? [] }
        let name = (folder as NSString).lastPathComponent, shelf = ((folder as NSString).deletingLastPathComponent as NSString).lastPathComponent
        if name == "past", shelf == ".live" { return Reader.past(folder) }
        if shelf == "films" || FileManager.default.fileExists(atPath: folder+"/film.json") { return Reader.film(folder).map { [$0] } ?? [] }
        if shelves.contains(shelf) {
            guard let at = Reader.stamp(folder+"/sheet.png") else { return [] }
            return [Reader.sized(Take(path: folder, media: folder+"/sheet.png", kind: .sheet, date: Date(timeIntervalSince1970: at), name: name, stamp: at))]
        }
        return Reader.read(folder, name: name)
    }

    /// Look through every folder once. Only what moved since the last time is opened.
    private func scan() {
        var here: [(String, Double)] = []
        for root in roots {
            let base = root+"/takes"
            if FileManager.default.fileExists(atPath: base+"/.live/past") { here.append((base+"/.live/past", 0)) }
            for name in Reader.list(base) where name != "scenes" && name != "release" && name != "gallery" {
                if name == "films" || Library.shelves.contains(name) {
                    for one in Reader.list(base+"/"+name) {
                        let folder = "\(base)/\(name)/\(one)"
                        here.append((folder, 0))
                    }
                } else if name.hasPrefix("score-") || name.hasPrefix("watch-") && takes[base+"/"+name]?.first?.watched == nil {
                    here.append((base+"/"+name, 0))
                } else if let at = Reader.stamp(base+"/"+name) { here.append((base+"/"+name, at)) }
            }
        }
        here.sort { $0.1 > $1.1 }
        let names = Set(here.map(\.0))
        var gone = false
        for key in takes.keys where !names.contains(key) && !Folder.films.contains(key) && !guests.contains(key) { takes[key] = nil; gone = true }
        for film in Folder.films where !names.contains(film) { here.append((film, 0)) }
        let stale = here.filter { folder, at in at == 0 || takes[folder]?.first?.stamp != at }
        // The newest few first, so that there is something to see, then all the rest side by side.
        var from = 0
        for size in [24, 400, .max] where from < stale.count {
            let part = Array(stale[from..<(size == .max ? stale.count : min(stale.count, from+size))])
            from += part.count
            var out = [[Take]](repeating: [], count: part.count)
            out.withUnsafeMutableBufferPointer { room in
                #if compiler(>=5.10)
                nonisolated(unsafe) let room = room
                #endif
                DispatchQueue.concurrentPerform(iterations: part.count) { i in autoreleasepool { room[i] = Library.read(part[i].0) } }
            }
            var moved = false
            for (i, found) in out.enumerated() where takes[part[i].0] ?? [] != found { takes[part[i].0] = found.isEmpty ? nil : found; moved = true }
            if moved || gone { publish([]); gone = false }
        }
        if !known || gone { publish([]) }
        known = true
        takes.values.joined().forEach(note)
        go()
        save()
    }

    private func publish(_ new: Set<String>) {
        let other = Set(roots.filter { !isNear($0) })
        var near: [Take] = [], far: [Take] = []
        for take in takes.values.joined() { if other.contains(String(Shelf.root(take))) { far.append(take) } else { near.append(take) } }
        if near.isEmpty, watched == nil, let newest = far.max(by: { $0.date < $1.date }) {          // all there is was made in worktrees
            watched = String(Shelf.root(newest))
            return publish(new)
        }
        let works = Shelf.works(near), others = Shelf.works(far), fresh = new.intersection(near.map(\.path)), at = home.isEmpty ? nil : watched ?? home
        DispatchQueue.main.async { Folder.at = at; self.changed?(works, others, fresh) }
    }

    private func save() {
        guard !saving else { return }
        saving = true
        queue.asyncAfter(deadline: .now()+20) { [self] in
            saving = false
            let coder = PropertyListEncoder()
            coder.outputFormat = .binary
            try? coder.encode(takes.filter { !guests.contains($0.key) }).write(to: index, options: .atomic)
        }
    }

    // What runs now.

    /// Read what the running renders say. One whose process is gone does not count.
    private func look() {
        var now: [Running] = [], drawing: [Drawing] = []
        var folders = Set<String>()
        for root in roots {
            let base = root+"/takes/.live"
            for file in Reader.list(base) where file.hasSuffix(".json") {
                guard let d = Reader.json(base+"/"+file), let pid = Running.count(d["pid"]), let began = d["began"] as? Double,
                      Library.lives(Int32(pid), since: began) else { continue }
                let suffix = (d["picture"] as? Int).map { ".\($0)" } ?? ""
                let picture = "\(base)/\(pid)\(suffix).jpg"
                let run = Running(root: root, pid: Int32(pid), began: began, doing: d["doing"] as? String ?? "", folder: d["folder"] as? String ?? "", name: d["name"] as? String,
                                  piece: d["piece"] as? String, frame: Running.count(d["frame"]) ?? 0, frames: Running.count(d["frames"]) ?? 0, fps: d["fps"] as? Double ?? 0, width: Running.count(d["width"]) ?? 0,
                                  height: Running.count(d["height"]) ?? 0, left: Running.seconds(d["left"]), picture: picture, pictured: Reader.stamp(picture) ?? 0, index: Running.count(d["index"]))
                now.append(run)
                if run.doing == "piece" { folders.insert(run.folder) }
            }
            for name in Reader.list(root+"/takes/films") { folders.insert(root+"/takes/films/"+name) }
        }
        for folder in folders.union(watchedFilms) {
            guard let d = Reader.json(folder+"/pieces/now.json"), let pid = Running.count(d["pid"]), let began = d["began"] as? Double,
                  Library.lives(Int32(pid), since: began) else { continue }
            let doc = Reader.json(folder+"/film.json")
            let parts = (d["parts"] as? [[String: Any]] ?? []).compactMap { p -> Drawing.Part? in
                guard let key = p["key"] as? String, let start = Running.count(p["start"]), let frames = Running.count(p["frames"]) else { return nil }
                return .init(key: key, shot: p["shot"] as? String ?? "", start: start, frames: frames, done: p["done"] as? Bool ?? false)
            }
            var shots: [String] = []
            for p in parts where !shots.contains(p.shot) { shots.append(p.shot) }
            let size = (d["size"] as? [Any])?.compactMap(Running.count) ?? [1280, 720]
            guard size.count == 2, size.allSatisfy({ $0 > 0 }) else { continue }
            let root = roots.first { folder.hasPrefix($0+"/takes/") } ?? now.first { $0.folder == folder }?.root ?? ""
            drawing.append(Drawing(root: root, folder: folder, title: doc?["title"] as? String ?? Reader.plain((folder as NSString).lastPathComponent), doing: d["doing"] as? String ?? "",
                                   left: Running.seconds(d["left"]), noted: Reader.stamp(folder+"/pieces/now.json") ?? 0, parts: parts, shots: shots,
                                   frames: parts.map { $0.start+$0.frames }.max() ?? 0, width: size[0], height: size[1]))
            heed(Int32(pid))
        }
        now.sort { $0.began < $1.began }
        now.forEach { heed($0.pid) }
        let outside = Set(drawing.filter { d in isNear(d.root) && !roots.contains { d.folder.hasPrefix($0+"/takes/") } }.map(\.folder))
        if !outside.isSubset(of: watchedFilms) {
            watchedFilms.formUnion(outside)
            Folder.films = Array(Set(Folder.films).union(outside))
            listen()
        }
        if now != runs || drawing != films {
            let ended = Set(films.map(\.folder)).subtracting(drawing.map(\.folder))
            runs = now; films = drawing
            tellLive()
            if !ended.isEmpty { read(ended) }
        }
        if busy.contains(where: isNear) { moved = Date().timeIntervalSince1970 }
        go()
    }

    private func tellLive() {
        let near = runs.filter { isNear($0.root) }, drawn = films.filter { isNear($0.root) }
        let far = runs.filter { !isNear($0.root) && $0.piece == nil }.count+films.count-drawn.count
        DispatchQueue.main.async { self.live?(near, drawn, far) }
    }

    /// Whether anything is being drawn at this moment.
    func drawing(_ done: @escaping (Bool) -> Void) {
        queue.async { [self] in look(); let busy = !runs.isEmpty || !films.isEmpty; DispatchQueue.main.async { done(busy) } }
    }

    /// Whether the process that wrote this is still the one that runs.
    private static func lives(_ pid: Int32, since: Double) -> Bool {
        var info = kinfo_proc(), size = MemoryLayout<kinfo_proc>.stride
        var ask = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        guard sysctl(&ask, 4, &info, &size, nil, 0) == 0, size > 0, info.kp_proc.p_stat != SZOMB else { return false }
        let t = info.kp_proc.p_starttime
        return Double(t.tv_sec)+Double(t.tv_usec)/1e6 <= since+1
    }

    /// Hear at once when a render goes, even one that was killed and says nothing.
    private func heed(_ pid: Int32) {
        guard exits[pid] == nil else { return }
        let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: queue)
        source.setEventHandler { [weak self] in
            self?.exits.removeValue(forKey: pid)?.cancel()
            self?.look()
        }
        exits[pid] = source
        source.resume()
    }
}
