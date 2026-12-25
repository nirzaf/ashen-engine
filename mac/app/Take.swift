import Foundation

/// One thing the engine made: a still, a storyboard, a sheet or a film.
struct Take: Codable, Equatable {
    enum Kind: String, Codable { case still, sheet, film }
    var path: String            // its folder, or the file itself when it stands alone
    var media: String           // what to look at
    var kind: Kind
    var date: Date
    var width = 0, height = 0
    var seconds = 0.0
    var name: String?           // what the engine or the file system calls it
    var called: String?         // what its own source says it is
    var source: String?         // the same for two takes of the very same source
    var says: [Int] = []        // the source in small, to tell which takes belong together
    var stamp = 0.0             // when its folder last changed, so it is read once

    var url: URL { URL(fileURLWithPath: media) }
    var aspect: Double { width > 0 && height > 0 ? Double(width)/Double(height) : 1 }
    var isFilm: Bool { kind == .film }
    var isLook: Bool { path.contains("/takes/.live/past/") }                       // drawn to be looked at once, or shown by an agent
    var isCheck: Bool { name == "Watched" && kind == .sheet }                    // small pictures of a film, made to find what is wrong with it
}

/// Takes of the same scene or the same film, newest first.
struct Work: Equatable {
    var id: Int
    var title: String
    var takes: [Take]
    var date: Date { takes[0].date }
    var front: Take { takes.first { !$0.isCheck } ?? takes[0] }                  // the one to show
}

/// What a finished film says about itself.
struct Found: Equatable {
    var at: Double, what: String, fix: String, wrong: Bool
}

enum Reader {
    static let movies: Set = ["mp4", "mov", "m4v"], pictures: Set = ["png", "jpg", "jpeg", "webp"]
    static let files = FileManager.default

    static func stamp(_ path: String) -> Double? {
        var s = stat()
        guard lstat(path, &s) == 0 else { return nil }
        return Double(s.st_mtimespec.tv_sec) + Double(s.st_mtimespec.tv_nsec)/1e9
    }

    static func list(_ path: String) -> [String] {
        guard let dir = opendir(path) else { return [] }
        defer { closedir(dir) }
        var out: [String] = []
        while let entry = readdir(dir) {
            let name = withUnsafePointer(to: &entry.pointee.d_name) { $0.withMemoryRebound(to: CChar.self, capacity: 1024) { String(cString: $0) } }
            if !name.hasPrefix(".") { out.append(name) }
        }
        return out
    }

    static func json(_ path: String) -> [String: Any]? {
        guard let data = files.contents(atPath: path) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    /// The takes in one folder under takes/. Nothing while it is still being made.
    static func read(_ folder: String, name: String) -> [Take] {
        guard let stamp = stamp(folder) else { return [] }
        if name.hasPrefix("shot-") || name.hasPrefix("score-") {
            return shot(folder, stamp).map { [$0] } ?? []
        }
        let inside = Set(list(folder))
        if name.hasPrefix("watch-") {
            guard let look = ["look.jpg", "near.jpg"].first(where: inside.contains) else { return [] }
            return [Take(path: folder, media: folder+"/"+look, kind: .sheet, date: Date(timeIntervalSince1970: stamp), name: "Watched", stamp: stamp)].map(sized)
        }
        let media = inside.filter { movies.union(pictures).contains(($0 as NSString).pathExtension.lowercased()) }.sorted()
        let chosen = media.count > 40 ? [media.first { movies.contains(($0 as NSString).pathExtension.lowercased()) } ?? media[media.count/2]] : media
        return chosen.compactMap { file in
            let path = folder+"/"+file
            guard let at = Reader.stamp(path) else { return nil }
            let film = movies.contains((file as NSString).pathExtension.lowercased())
            return sized(Take(path: path, media: path, kind: film ? .film : .still, date: Date(timeIntervalSince1970: at), name: name, stamp: stamp))
        }
    }

    /// The pictures that were only looked at. Each is called WHEN-NAME.jpg.
    static func past(_ folder: String) -> [Take] {
        list(folder).filter { $0.hasSuffix(".jpg") }.compactMap { file in
            guard let dash = file.firstIndex(of: "-"), let ms = Double(file[..<dash]) else { return nil }
            let name = String(file[file.index(after: dash)...].dropLast(4))
            return sized(Take(path: folder+"/"+file, media: folder+"/"+file, kind: .still, date: Date(timeIntervalSince1970: ms/1000), name: name == "look" ? "Looks" : name, stamp: ms/1000))
        }
    }

    private static func shot(_ folder: String, _ stamp: Double) -> Take? {
        let inside = Set(list(folder))
        guard let receipt = json(folder+"/receipt.json"),
              let media = ["scored.mp4", "scored.mov", "film.mp4", "film.mov", "preview.png", "board.jpg"].first(where: inside.contains),
              let at = Reader.stamp(folder+"/"+media) else { return nil }
        let film = movies.contains((media as NSString).pathExtension)
        var take = Take(path: folder, media: folder+"/"+media, kind: film ? .film : media == "board.jpg" ? .sheet : .still,
                        date: Date(timeIntervalSince1970: at), stamp: stamp)
        take.width = receipt["width"] as? Int ?? 0
        take.height = receipt["height"] as? Int ?? 0
        if take.kind == .sheet { take.width *= 3; take.height *= 2 }
        take.seconds = receipt["seconds"] as? Double ?? 0
        take.name = receipt["name"] as? String
        if inside.contains("shot.py"), let text = files.contents(atPath: folder+"/shot.py").map({ String(decoding: $0, as: UTF8.self) }) {
            take.source = String(text.hashValueStable)
            take.called = opening(text)
            take.says = lines(text)
        } else if let scene = json(folder+"/scene.json") {
            (take.called, take.says) = cast(scene)
            take.source = String(take.says.map(String.init).joined(separator: ",").hashValueStable)
        }
        return take.width > 0 ? take : sized(take)
    }

    /// A film with a folder of its own: takes/films/NAME.
    static func film(_ folder: String) -> Take? {
        let name = (folder as NSString).lastPathComponent
        guard let doc = json(folder+"/film.json") else { return nil }
        let notes = ["final", "draft"].compactMap { json(folder+"/pieces/\($0).json") }
        let made = (["draft.mp4", "\(name).mp4", "\(name).mov"]).map { folder+"/"+$0 } + notes.compactMap { $0["movie"] as? String }
        guard let (movie, at) = made.compactMap({ p in stamp(p).map { (p, $0) } }).max(by: { $0.1 < $1.1 }) else { return nil }
        var take = Take(path: folder, media: movie, kind: .film, date: Date(timeIntervalSince1970: at), name: (doc["title"] as? String) ?? name, stamp: at)
        for shot in doc["shots"] as? [[String: Any]] ?? [] {
            if let file = shot["scene"] as? String, file.hasSuffix(".py"), let text = files.contents(atPath: file.hasPrefix("/") ? file : folder+"/"+file) {
                take.says += lines(String(decoding: text, as: UTF8.self))
            }
        }
        return sized(take)
    }

    static func found(_ take: Take) -> [Found] {
        guard take.isFilm else { return [] }
        let own = (notes(take) ?? []).compactMap { n -> Found? in
            guard let at = n["at"] as? Double, let says = n["says"] as? String else { return nil }
            return Found(at: at, what: says, fix: "You said this", wrong: false)
        }
        let note = ["final", "draft"].compactMap { json(take.path+"/pieces/\($0).json") }.first { ($0["movie"] as? NSString)?.lastPathComponent == (take.media as NSString).lastPathComponent }
        let fine = Set(json(take.path+"/film.json")?["fine"] as? [String] ?? [])
        return own+(note?["found"] as? [[String: Any]] ?? []).compactMap { f in
            guard let at = f["at"] as? Double, let what = f["what"] as? String, !fine.contains(f["id"] as? String ?? "") else { return nil }
            return Found(at: at, what: what, fix: f["fix"] as? String ?? "", wrong: f["wrong"] as? Bool ?? true)
        }
    }

    /// What a person said about a take. `nil` when a file of that name holds something else.
    static func notes(_ take: Take) -> [[String: Any]]? {
        let file = notesFile(take)
        guard let data = files.contents(atPath: file) else { return stamp(file) == nil ? [] : nil }
        guard let all = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]], all.allSatisfy({ $0["says"] is String && $0["when"] is String }) else { return nil }
        return all
    }

    /// Put a note with the others, one app at a time. Somebody's own notes.json stays as it is.
    static func keep(_ note: [String: Any], _ take: Take) -> Bool {
        let file = notesFile(take), turn = Darwin.open((file as NSString).deletingLastPathComponent, O_RDONLY)
        guard turn >= 0 else { return false }
        defer { close(turn) }
        guard flock(turn, LOCK_EX) == 0, let all = notes(take),
              let data = try? JSONSerialization.data(withJSONObject: all+[note], options: [.prettyPrinted, .withoutEscapingSlashes, .sortedKeys]) else { return false }
        return (try? data.write(to: URL(fileURLWithPath: file), options: .atomic)) != nil
    }

    private static func notesFile(_ take: Take) -> String {
        var folder: ObjCBool = false
        files.fileExists(atPath: take.path, isDirectory: &folder)
        return take.path+(folder.boolValue ? "/notes.json" : ".notes.json")
    }

    static func sized(_ take: Take) -> Take {
        var take = take
        (take.width, take.height, take.seconds) = Pixels.about(take.media, film: take.isFilm)
        return take
    }

    // What a source says about itself.

    /// The first sentence of a Python shot, up to where it starts to explain.
    static func opening(_ text: String) -> String? {
        let body = text.drop { $0.isWhitespace }
        guard body.hasPrefix("\"\"\"") else { return nil }
        let words = body.dropFirst(3).prefix(160)
        var end = words.endIndex
        for stop in [". ", ".\n", ": ", ".\"", "\"\"\"", "\n", " - ", ", "] {
            if let r = words.range(of: stop), words.distance(from: words.startIndex, to: r.lowerBound) >= 4 { end = min(end, r.lowerBound) }
        }
        let said = words[..<end].trimmingCharacters(in: CharacterSet(charactersIn: " .\"\n"))
        guard said.count >= 3, said.count <= 44, said.first?.isLetter == true else { return nil }
        return said
    }

    static func lines(_ text: String) -> [Int] {
        var seen = Set<Int>()
        for line in text.split(separator: "\n") {
            let line = line.trimmingCharacters(in: .whitespaces)
            if line.count > 14, !line.hasPrefix("import "), !line.hasPrefix("from ") { seen.insert(line.hashValueStable) }
            if seen.count >= 240 { break }
        }
        return seen.sorted()
    }

    /// Who is in a JSON scene, and what the scene is called after them.
    static func cast(_ scene: [String: Any]) -> (String?, [Int]) {
        let objects = scene["objects"] as? [String: [String: Any]] ?? [:]
        var stars: [String] = [], all: [Int] = []
        for (id, item) in objects.sorted(by: { $0.key < $1.key }) {
            let made = ["sculpture", "model", "figure", "place"].compactMap { item[$0] as? String }.first
            all.append((made ?? id).hashValueStable)
            if let made { stars.append(made) }
        }
        let dull: Set = ["ground", "floor", "box", "wall", "backdrop", "return", "return_wall", "sky", "lake", "table", "x", "own"]
        let star = stars.first ?? objects.keys.sorted().map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "0123456789_")) }.first { !dull.contains($0) && $0.count > 2 }
        return (star.map(plain).flatMap { dull.contains($0.lowercased()) ? nil : $0 }, stars.isEmpty ? all : Array(Set(stars.map(\.hashValueStable))).sorted())
    }

    /// chk-traveler_2 as a person would write it.
    static func plain(_ name: String) -> String {
        let words = name.replacingOccurrences(of: "[-_]+", with: " ", options: .regularExpression).trimmingCharacters(in: .whitespaces)
        return words == words.lowercased() ? words.prefix(1).uppercased()+words.dropFirst() : words
    }
}

extension StringProtocol {
    /// The same number for the same words on every launch.
    var hashValueStable: Int {
        var h: UInt64 = 0xcbf29ce484222325
        for b in utf8 { h = (h ^ UInt64(b)) &* 0x100000001b3 }
        return Int(truncatingIfNeeded: h >> 8)
    }
}

/// Which takes belong together: those whose sources mostly say the same.
struct Shelf {
    private struct Kept { var id: Int; var says: Set<Int>; var titles: [String: Int] = [:]; var takes: [Take] = []; var film: String? }
    private var kept: [Kept] = [], films: [(date: Date, at: Int, root: Substring)] = [], bySource: [String: Int] = [:], byName: [String: Int] = [:]
    private var who: [Int: Set<Int>] = [:]                   // which of them say a line

    static func works(_ takes: [Take]) -> [Work] {
        var shelf = Shelf()
        // Films first, so that the looks taken on the way to one find it.
        for take in takes where take.isFilm && !take.says.isEmpty && take.source == nil { shelf.place(take) }
        for take in takes.sorted(by: { $0.date < $1.date }) where !(take.isFilm && !take.says.isEmpty && take.source == nil) { shelf.place(take) }
        return shelf.kept.map { k in
            let takes = k.takes.sorted { $0.date > $1.date }
            let title = k.film ?? k.titles.max { ($0.value, $1.key) < ($1.value, $0.key) }?.key ?? Shelf.when(takes.last!.date)
            return Work(id: k.id, title: title, takes: takes)
        }.sorted { $0.date > $1.date }
    }

    private static func root(_ take: Take) -> Substring { take.path.range(of: "/takes/").map { take.path[..<$0.lowerBound] } ?? "" }

    private mutating func place(_ take: Take) {
        // The small pictures of a film lie behind that film.
        if take.isCheck, let film = films.filter({ $0.root == Shelf.root(take) && $0.date <= take.date && $0.date > take.date-1800 }).max(by: { $0.date < $1.date }) {
            var take = take
            take.date = film.date-0.001
            kept[film.at].takes.append(take)
            return
        }
        let own = take.source == nil
        let title = (own ? take.name : take.name ?? take.called).map(Reader.plain)
        var at = take.source.flatMap { bySource[$0] }
        if at == nil, !take.says.isEmpty { at = nearest(take.says) }
        if at == nil, let title { at = byName[title.lowercased()] }
        if at == nil {
            at = kept.count
            kept.append(Kept(id: (take.path).hashValueStable, says: []))
        }
        let i = at!
        kept[i].takes.append(take)
        if take.isFilm { films.append((take.date, i, Shelf.root(take))) }
        if !take.says.isEmpty, take.source.map({ bySource[$0] == nil }) ?? true {
            let had = kept[i].says
            if own || kept[i].film != nil { kept[i].says.formUnion(take.says) } else { kept[i].says = Set(take.says) }
            for line in had.subtracting(kept[i].says) { who[line]?.remove(i) }
            for line in kept[i].says.subtracting(had) { who[line, default: []].insert(i) }
        }
        if let s = take.source { bySource[s] = i }
        if let title {
            kept[i].titles[title, default: 0] += 1
            if byName[title.lowercased()] == nil { byName[title.lowercased()] = i }
            if own && take.isFilm && !take.says.isEmpty { kept[i].film = title }
        }
    }

    private func nearest(_ says: [Int]) -> Int? {
        var best = (0.55, -1), shared: [Int: Int] = [:]
        for line in says { for i in who[line] ?? [] { shared[i, default: 0] += 1 } }
        for (i, n) in shared {
            let k = kept[i], part = Double(n)/Double(k.film == nil ? min(says.count, k.says.count) : says.count)
            if part > best.0 || part == best.0 && i < best.1 { best = (part, i) }
        }
        return best.1 < 0 ? nil : best.1
    }

    /// A name for work that has none: when it was begun.
    static func when(_ date: Date) -> String {
        let hour = Calendar.current.component(.hour, from: date)
        let part = hour < 5 ? "night" : hour < 12 ? "morning" : hour < 18 ? "afternoon" : hour < 22 ? "evening" : "night"
        let day = DateFormatter()
        day.setLocalizedDateFormatFromTemplate(Calendar.current.isDate(date, equalTo: Date(), toGranularity: .weekOfYear) ? "EEEE" : "d MMMM")
        return "Study, \(day.string(from: date)) \(part)"
    }
}
