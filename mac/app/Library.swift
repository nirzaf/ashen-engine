import Foundation

/// A render that is running now, from takes/.live.
struct Running: Equatable {
    var pid: Int32, began: Double, doing: String, folder: String, name: String?, piece: String?
    var frame: Int, frames: Int, width: Int, height: Int, left: Double?
    var picture: String, pictured: Double          // its newest frame, and when that was drawn
    var progress: Double { frames > 0 ? min(1, Double(frame)/Double(frames)) : 0 }
}

/// A film that is being drawn now, from its pieces/now.json.
struct Drawing: Equatable {
    struct Part: Equatable { var key: String, shot: String, start: Int, frames: Int, done: Bool }
    var folder: String, title: String, doing: String, left: Double?, noted: Double
    var parts: [Part], shots: [String], frames: Int, width: Int, height: Int
}

/// Everything under one Ashen folder and the worktrees that belong to it. Lives on its own queue
/// and tells the main thread what changed. It only ever reads.
final class Library {
    var changed: (([Work], Set<String>) -> Void)?          // the works, and the takes that are new since the last time
    var live: (([Running], [Drawing]) -> Void)?
    var edited: ((String) -> Void)?                        // the name of a file somebody just changed

    private let queue = DispatchQueue(label: "ashen.library", qos: .userInitiated)
    private var home = "", roots: [String] = [], stream: FSEventStreamRef?
    private var takes: [String: [Take]] = [:]              // by the folder they were read from
    private var known = false, saving = false
    private var runs: [Running] = [], films: [Drawing] = []
    private var watchedFilms: Set<String> = []             // films outside takes/ that are being drawn
    private var exits: [Int32: DispatchSourceProcess] = [:]

    static let cache: URL = {
        let url = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("Ashen", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    func open(_ path: String) {
        queue.async { [self] in
            home = Folder.main(of: path)
            takes = [:]; known = false
            let file = index
            if let data = try? Data(contentsOf: file), let old = try? PropertyListDecoder().decode([String: [Take]].self, from: data) { takes = old }
            if !takes.isEmpty { publish([]) }              // what was here last time, at once
            find()
        }
    }

    private var index: URL { Library.cache.appendingPathComponent("index-\(home.hashValueStable).plist") }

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
        var dirty = Set<String>(), running = false, trees = false
        for path in paths {
            if path.hasPrefix(Folder.trees(of: home)) { trees = trees || path.hasSuffix("/gitdir"); continue }
            if let film = watchedFilms.first(where: { path.hasPrefix($0+"/") }) {
                running = true
                if !path.contains("/pieces/") { dirty.insert(film) }
                continue
            }
            touch(path)
            guard let root = roots.filter({ path.hasPrefix($0+"/takes/") }).max(by: { $0.count < $1.count }) else { continue }
            let parts = path.dropFirst(root.count+7).split(separator: "/", maxSplits: 3).map(String.init)
            guard let first = parts.first else { continue }
            if first == ".live" {
                if parts.count > 1, parts[1] == "past" { dirty.insert(root+"/takes/.live/past") } else { running = true }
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
        if trees { find(); return }
        if running { look() }
        if !dirty.isEmpty { read(dirty) }
    }

    private var touched = ("", 0.0)

    /// Work between two pictures: a file of a scene or of the engine was written just now.
    private func touch(_ path: String) {
        let name = (path as NSString).lastPathComponent
        guard ["py", "json", "metal", "mm", "md"].contains((name as NSString).pathExtension), !name.hasPrefix("."), !["receipt.json", "notes.json", "now.json"].contains(name),
              !(path.contains("/takes/") && name.hasSuffix(".json") && name != "film.json"),          // the engine keeps its own books there
              !path.contains("/takes/shot-"), !path.contains("/takes/.live"), !path.contains("/takes/scenes/"), !path.contains("/pieces/"),
              let at = Reader.stamp(path), Date().timeIntervalSince1970-at < 5, touched.0 != path || at > touched.1 else { return }
        touched = (path, at)
        DispatchQueue.main.async { self.edited?(name) }
    }

    private static let shelves: Set = ["sculptures", "models", "figures", "places"]

    private func read(_ folders: Set<String>) {
        var new = Set<String>(), any = false
        for folder in folders {
            let before = takes[folder] ?? [], now = Library.read(folder)
            if before == now { continue }
            any = true
            takes[folder] = now.isEmpty ? nil : now
            for take in now where before.first(where: { $0.path == take.path })?.date != take.date { new.insert(take.path) }
        }
        if any { publish(new); save() }
    }

    private static func read(_ folder: String) -> [Take] {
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
                } else if let at = Reader.stamp(base+"/"+name) { here.append((base+"/"+name, at)) }
            }
        }
        here.sort { $0.1 > $1.1 }
        let names = Set(here.map(\.0))
        var gone = false
        for key in takes.keys where !names.contains(key) && !Folder.films.contains(key) { takes[key] = nil; gone = true }
        for film in Folder.films where !names.contains(film) { here.append((film, 0)) }
        let stale = here.filter { folder, at in at == 0 || takes[folder]?.first?.stamp != at }
        // The newest few first, so that there is something to see, then all the rest side by side.
        var from = 0
        for size in [24, 400, .max] where from < stale.count {
            let part = Array(stale[from..<(size == .max ? stale.count : min(stale.count, from+size))])
            from += part.count
            var out = [[Take]](repeating: [], count: part.count)
            out.withUnsafeMutableBufferPointer { room in
                nonisolated(unsafe) let room = room
                DispatchQueue.concurrentPerform(iterations: part.count) { i in autoreleasepool { room[i] = Library.read(part[i].0) } }
            }
            var moved = false
            for (i, found) in out.enumerated() where takes[part[i].0] ?? [] != found { takes[part[i].0] = found.isEmpty ? nil : found; moved = true }
            if moved || gone { publish([]); gone = false }
        }
        if !known || gone { publish([]) }
        known = true
        save()
    }

    private func publish(_ new: Set<String>) {
        let works = Shelf.works(takes.values.flatMap { $0 })
        DispatchQueue.main.async { self.changed?(works, new) }
    }

    private func save() {
        guard !saving else { return }
        saving = true
        queue.asyncAfter(deadline: .now()+20) { [self] in
            saving = false
            let coder = PropertyListEncoder()
            coder.outputFormat = .binary
            try? coder.encode(takes).write(to: index, options: .atomic)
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
                guard let d = Reader.json(base+"/"+file), let pid = d["pid"] as? Int, let began = d["began"] as? Double,
                      Library.lives(Int32(pid), since: began) else { continue }
                let picture = "\(base)/\(pid).jpg"
                let run = Running(pid: Int32(pid), began: began, doing: d["doing"] as? String ?? "", folder: d["folder"] as? String ?? "", name: d["name"] as? String,
                                  piece: d["piece"] as? String, frame: d["frame"] as? Int ?? 0, frames: d["frames"] as? Int ?? 0, width: d["width"] as? Int ?? 0,
                                  height: d["height"] as? Int ?? 0, left: d["left"] as? Double, picture: picture, pictured: Reader.stamp(picture) ?? 0)
                now.append(run)
                if run.doing == "piece" { folders.insert(run.folder) }
            }
            for name in Reader.list(root+"/takes/films") { folders.insert(root+"/takes/films/"+name) }
        }
        for folder in folders.union(watchedFilms) {
            guard let d = Reader.json(folder+"/pieces/now.json"), let pid = d["pid"] as? Int, let began = d["began"] as? Double,
                  Library.lives(Int32(pid), since: began) else { continue }
            let doc = Reader.json(folder+"/film.json")
            let parts = (d["parts"] as? [[String: Any]] ?? []).compactMap { p -> Drawing.Part? in
                guard let key = p["key"] as? String, let start = p["start"] as? Int, let frames = p["frames"] as? Int else { return nil }
                return .init(key: key, shot: p["shot"] as? String ?? "", start: start, frames: frames, done: p["done"] as? Bool ?? false)
            }
            var shots: [String] = []
            for p in parts where !shots.contains(p.shot) { shots.append(p.shot) }
            let size = d["size"] as? [Int] ?? [1280, 720]
            drawing.append(Drawing(folder: folder, title: doc?["title"] as? String ?? Reader.plain((folder as NSString).lastPathComponent), doing: d["doing"] as? String ?? "",
                                   left: d["left"] as? Double, noted: Reader.stamp(folder+"/pieces/now.json") ?? 0, parts: parts, shots: shots,
                                   frames: parts.map { $0.start+$0.frames }.max() ?? 0, width: size[0], height: size.count > 1 ? size[1] : 720))
            heed(Int32(pid))
        }
        now.sort { $0.began < $1.began }
        now.forEach { heed($0.pid) }
        let outside = Set(drawing.map(\.folder)).filter { f in !roots.contains { f.hasPrefix($0+"/takes/") } }
        if !outside.isSubset(of: watchedFilms) {
            watchedFilms.formUnion(outside)
            Folder.films = Array(Set(Folder.films).union(outside))
            listen()
        }
        if now != runs || drawing != films {
            let ended = Set(films.map(\.folder)).subtracting(drawing.map(\.folder))
            runs = now; films = drawing
            DispatchQueue.main.async { self.live?(now, drawing) }
            if !ended.isEmpty { read(ended) }
        }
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
