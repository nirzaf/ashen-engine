import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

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
    var from: String?           // for a copy, or a movie with new sound: the take it was drawn as
    var movie: String?          // and the file it is there. Without `from` that is gone, or another one by now
    var scene: String?          // or, when that is gone, the scene that lies beside it
    var receipt: String?        // with what says how it was drawn
    var watched: String?        // a watch folder's movie, empty for an old watch without a source
    var watchedStamp: [Int64]?

    var url: URL { URL(fileURLWithPath: media) }
    var aspect: Double { width > 0 && height > 0 ? Double(width)/Double(height) : 1 }
    var isFilm: Bool { kind == .film }
    var isLook: Bool { path.contains("/takes/.live/past/") }                       // drawn to be looked at once, or shown by an agent
    var isCheck: Bool { watched != nil }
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
    // What can be opened. Finder reads the same list from Info.plist.
    private static let films = [UTType.mpeg4Movie, .quickTimeMovie, UTType("com.apple.m4v-video")].compactMap { $0 }, images = (CGImageSourceCopyTypeIdentifiers() as! [String]).compactMap { UTType($0) }.filter { $0.conforms(to: .image) }
    static let types = films+images+[.pythonScript, .json]
    static let movies = ends(films), pictures = ends(images), scenes = ends([.pythonScript, .json])
    private static func ends(_ types: [UTType]) -> Set<String> { Set(types.flatMap { $0.tags[.filenameExtension] ?? [] }) }
    static func opens(_ path: String) -> Bool { [movies, pictures, scenes].contains { $0.contains((path as NSString).pathExtension.lowercased()) } }

    static let files = FileManager.default

    static func stamp(_ path: String) -> Double? {
        var s = stat()
        guard lstat(path, &s) == 0 else { return nil }
        return Double(s.st_mtimespec.tv_sec) + Double(s.st_mtimespec.tv_nsec)/1e9
    }

    static func list(_ path: String) -> [String] { names(path) ?? [] }
    /// `nil` when nobody can say what is in there.
    static func names(_ path: String) -> [String]? {
        guard let dir = opendir(path) else { return nil }
        defer { closedir(dir) }
        var out: [String] = []
        errno = 0
        while let entry = readdir(dir) {
            let name = withUnsafePointer(to: &entry.pointee.d_name) { $0.withMemoryRebound(to: CChar.self, capacity: 1024) { String(cString: $0) } }
            if !name.hasPrefix(".") { out.append(name) }
            errno = 0
        }
        return errno == 0 ? out : nil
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
        if !folder.contains("/takes/"), inside.contains("receipt.json"), let take = shot(folder, stamp) { return [take] }          // one that somebody put elsewhere
        if name.hasPrefix("watch-") {
            let source = json(folder+"/source.json")
            let watched = source?["movie"] as? String ?? ""
            let views = ["look.jpg", "near.jpg", "comparison.jpg", "moments.jpg", "detail.jpg", "motion.mp4"].filter(inside.contains)
            return views.map { file in
                let media = folder+"/"+file
                return sized(Take(path: file == views.first ? folder : media, media: media, kind: file == "motion.mp4" ? .film : .sheet,
                                  date: Date(timeIntervalSince1970: stamp), name: "Watched", source: folder, stamp: stamp, watched: watched,
                                  watchedStamp: source?["stamp"] as? [Int64]))
            }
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

    /// A movie or a picture that lies somewhere by itself.
    static func alone(_ file: String) -> Take? {
        let kind = (file as NSString).pathExtension.lowercased(), name = ((file as NSString).lastPathComponent as NSString).deletingPathExtension
        guard movies.union(pictures).contains(kind), let at = stamp(file) else { return nil }
        let take = sized(Take(path: file, media: file, kind: movies.contains(kind) ? .film : .still, date: Date(timeIntervalSince1970: at), name: name, stamp: at))
        return take.width > 0 ? take : nil
    }

    static func weight(_ file: String) -> Int? {
        var s = stat()
        return stat(file, &s) == 0 ? Int(s.st_size) : nil
    }

    /// Whether two files hold the same picture or movie: as long as each other, with the same first and last megabyte.
    static func same(_ a: String, _ b: String) -> Bool {
        guard let n = weight(a), n > 0, n == weight(b) else { return false }
        func ends(_ file: String) -> Data? {
            guard let read = FileHandle(forReadingAtPath: file) else { return nil }
            defer { try? read.close() }
            let part = 1 << 20
            guard let first = try? read.read(upToCount: part), (try? read.seek(toOffset: UInt64(max(0, n-part)))) != nil, let last = try? read.read(upToCount: part) else { return nil }
            return Data(SHA256.hash(data: first+last))
        }
        guard let one = ends(a) else { return false }
        return one == ends(b)
    }

    /// Whether a file says what is in a scene, and is not a mix, a receipt or a tool.
    static func isScene(_ file: String) -> Bool {
        switch (file as NSString).pathExtension.lowercased() {
        case "json": return json(file)?["objects"] is [String: Any]
        case "py": return files.contents(atPath: file).map { String(decoding: $0.prefix(400_000), as: UTF8.self).range(of: "(?m)^def build\\(", options: .regularExpression) != nil } ?? false
        default: return false
        }
    }

    /// Where the scene of a movie or a picture is that lies by itself. A receipt beside it counts when the very file it is
    /// about has the same content. That names the take, or when its sources are gone the scene in the same folder. Without one
    /// it is the only scene that lies there.
    static func traced(_ take: Take) -> Take {
        var take = take
        let folder = (take.path as NSString).deletingLastPathComponent, inside = list(folder)
        for name in inside where name.hasSuffix(".json") {
            guard let receipt = json(folder+"/"+name), receipt["action"] is String, let file = receipt["file"] as? String, same(file, take.media) else { continue }
            take.receipt = folder+"/"+name
            let made = (file as NSString).deletingLastPathComponent
            if receipt["source_film"] is String { sounded(&take, file, receipt) }
            else if made != folder, ["/film.json", "/shot.py", "/scene.json"].contains(where: { files.fileExists(atPath: made+$0) }) { take.from = made; take.movie = file }
            if take.from != nil { return take }
            break
        }
        let scenes = inside.filter { Reader.scenes.contains(($0 as NSString).pathExtension.lowercased()) }.map { folder+"/"+$0 }.filter(isScene)
        let name = receipt(take)?["name"] as? String
        take.scene = scenes.first { take.receipt != nil && (($0 as NSString).lastPathComponent as NSString).deletingPathExtension == name } ?? (scenes.count == 1 ? scenes[0] : nil)
        return take
    }

    /// A movie with new sound shows the picture of another one, as long as that is the one it was made of.
    private static func sounded(_ take: inout Take, _ file: String, _ receipt: [String: Any]) {
        guard let film = receipt["source_film"] as? String else { return }
        take.movie = film
        guard let then = stamp(film), let now = stamp(file), then < now else { return }
        let folder = (film as NSString).deletingLastPathComponent
        guard let made = json(folder+"/receipt.json") else { if files.fileExists(atPath: folder+"/film.json") { take.from = folder }; return }
        if made["source_film"] is String { sounded(&take, film, made) } else if made["action"] as? String == "render" { take.from = folder }
    }

    static func receipt(_ take: Take) -> [String: Any]? { json(take.receipt ?? (take.from ?? take.path)+"/receipt.json") }

    /// The file a take is drawn from, or a film's list of shots.
    static func source(_ take: Take) -> String? {
        take.scene ?? (take.movie != nil && take.from == nil ? [] : ["/film.json", "/shot.py", "/scene.json"]).map { (take.from ?? take.path)+$0 }.first(where: files.fileExists)
    }

    /// The pictures that were only looked at. Each is called WHEN-NAME.jpg, and one from a time that has not come is none of them.
    static func past(_ folder: String) -> [Take] {
        list(folder).compactMap { look(folder+"/"+$0) }
    }
    static func look(_ path: String) -> Take? {
        let file = (path as NSString).lastPathComponent
        guard file.hasSuffix(".jpg"), let dash = file.firstIndex(of: "-"), let ms = Int(file[..<dash]), ms > 0 else { return nil }
        let at = Double(ms)/1000, name = String(file[file.index(after: dash)...].dropLast(4))
        guard at < Date().timeIntervalSince1970+86400 else { return nil }
        return sized(Take(path: path, media: path, kind: .still, date: Date(timeIntervalSince1970: at), name: name == "look" ? "Looks" : name, stamp: at))
    }

    private static func shot(_ folder: String, _ stamp: Double) -> Take? {
        let inside = Set(list(folder))
        guard let receipt = json(folder+"/receipt.json"),
              let media = ["scored.mp4", "scored.mov", "film.mp4", "film.mov", "preview.png", "board.jpg"].first(where: inside.contains),
              let at = Reader.stamp(folder+"/"+media) else { return nil }
        let film = movies.contains((media as NSString).pathExtension)
        var take = Take(path: folder, media: folder+"/"+media, kind: film ? .film : media == "board.jpg" ? .sheet : .still,
                        date: Date(timeIntervalSince1970: at), stamp: stamp)
        take.width = Running.count(receipt["width"]) ?? 0
        take.height = Running.count(receipt["height"]) ?? 0
        take.seconds = Running.seconds(receipt["seconds"]) ?? 0
        take.name = receipt["name"] as? String
        sounded(&take, take.media, receipt)
        if inside.contains("shot.py"), let text = files.contents(atPath: folder+"/shot.py").map({ String(decoding: $0, as: UTF8.self) }) {
            take.source = String(text.hashValueStable)
            take.called = opening(text)
            take.says = lines(text)
        } else if let scene = json(folder+"/scene.json") {
            (take.called, take.says) = cast(scene)
            take.source = String(take.says.map(String.init).joined(separator: ",").hashValueStable)
        }
        return take.kind == .sheet || take.width == 0 || take.height == 0 || film && take.seconds <= 0 ? sized(take) : take
    }

    /// A film with a folder of its own: takes/films/NAME.
    static func film(_ folder: String) -> Take? {
        let name = (Folder.real(folder) as NSString).lastPathComponent
        guard let doc = json(folder+"/film.json") else { return nil }
        // The engine finds it the same way: what is noted as drawn comes first, by its name, because the folder may be a copy.
        let usual = ["draft.mp4", name+((doc["codec"] as? String)?.hasPrefix("prores") == true ? ".mov" : ".mp4")]
        let own = (json(folder+"/.made.json") ?? json(folder+"/pieces/made.json"))?["files"] as? [String] ?? []          // the second is from an older Ashen
        let noted = ["final", "draft"].compactMap { (json(folder+"/pieces/\($0).json")?["movie"] as? NSString)?.lastPathComponent }+["draft.mp4", name+".mp4", name+".mov"].filter(own.contains)
        func newest(_ some: [String]) -> (String, Double)? { some.compactMap { n in stamp(folder+"/"+n).map { (folder+"/"+n, $0) } }.max { $0.1 < $1.1 } }
        guard let (movie, at) = newest(noted) ?? newest(usual) else { return nil }
        var take = Take(path: folder, media: movie, kind: .film, date: Date(timeIntervalSince1970: at), name: (doc["title"] as? String) ?? name, stamp: at)
        for shot in doc["shots"] as? [[String: Any]] ?? [] {
            if let file = shot["scene"] as? String, file.hasSuffix(".py"), let text = files.contents(atPath: file.hasPrefix("/") ? file : folder+"/"+file) {
                take.says += lines(String(decoding: text, as: UTF8.self))
            }
        }
        return sized(take)
    }

    static func movieStamp(_ file: String) -> [Int64]? {
        var s = stat()
        guard stat(file, &s) == 0 else { return nil }
        return [s.st_size, nanos(s.st_mtimespec), Int64(bitPattern: s.st_ino), nanos(s.st_ctimespec)]
    }

    private static func nanos(_ t: timespec) -> Int64 { Int64(t.tv_sec)*1_000_000_000+Int64(t.tv_nsec) }

    /// The engine keeps the original file stamp, then a digest for copies.
    private static func matches(_ file: String, _ note: [String: Any]) -> Bool {
        let name = (file as NSString).lastPathComponent
        var s = stat()
        guard (note["movie"] as? NSString)?.lastPathComponent == name,
              let saved = (note["published"] as? [String: [Any]])?[name], (5...6).contains(saved.count),
              lstat(file, &s) == 0, s.st_mode & S_IFMT == S_IFREG, saved[1] as? Int64 == s.st_size else { return false }
        if saved[2] as? Int64 == nanos(s.st_mtimespec), saved[3] as? UInt64 == s.st_ino, saved[4] as? Int64 == nanos(s.st_ctimespec) { return true }
        guard saved.count == 6, let digest = saved[5] as? String, let read = FileHandle(forReadingAtPath: file) else { return false }
        defer { try? read.close() }
        var hash = SHA256()
        do {
            while let block = try read.read(upToCount: 1 << 20) { hash.update(data: block) }
        } catch { return false }
        var now = stat()
        guard lstat(file, &now) == 0, now.st_ino == s.st_ino, nanos(now.st_ctimespec) == nanos(s.st_ctimespec) else { return false }
        return hash.finalize().prefix(10).map { String(format: "%02x", $0) }.joined() == digest
    }

    static func found(_ take: Take) -> [Found] {
        guard take.isFilm else { return [] }
        let own = (notes(take) ?? []).compactMap { n -> Found? in
            guard let at = n["at"] as? Double, let says = n["says"] as? String else { return nil }
            return Found(at: at, what: says, fix: "You said this", wrong: false)
        }
        let note = ["final", "draft"].compactMap { json(take.path+"/pieces/\($0).json") }.first { matches(take.media, $0) }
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
    private var kept: [Kept] = [], films: [String: (date: Date, at: Int)] = [:], bySource: [String: Int] = [:], byName: [String: Int] = [:]
    private var who: [Int: Set<Int>] = [:]                   // which of them say a line

    static func works(_ takes: [Take]) -> [Work] {
        var shelf = Shelf()
        let originals = takes.filter { !$0.isCheck }
        // Films first, so that the looks taken on the way to one find it.
        for take in originals where take.isFilm && !take.says.isEmpty && take.source == nil { shelf.place(take) }
        for take in originals.sorted(by: { $0.date < $1.date }) where !(take.isFilm && !take.says.isEmpty && take.source == nil) { shelf.place(take) }
        for take in takes where take.isCheck { shelf.place(take) }
        return shelf.kept.map { k in
            let takes = k.takes.sorted { $0.date > $1.date }
            let title = k.film ?? k.titles.max { ($0.value, $1.key) < ($1.value, $0.key) }?.key ?? Shelf.when(takes.last!.date)
            return Work(id: k.id, title: title, takes: takes)
        }.sorted { $0.date > $1.date }
    }

    static func root(_ take: Take) -> Substring { take.path.range(of: "/takes/").map { take.path[..<$0.lowerBound] } ?? "" }

    private mutating func place(_ take: Take) {
        // The small pictures of a film lie behind that film.
        if let movie = take.watched, let film = films[movie],
           take.watchedStamp.map({ $0 == Reader.movieStamp(movie) }) ?? (take.date >= film.date) {
            var take = take
            take.date = film.date-0.001
            kept[film.at].takes.append(take)
            return
        }
        let own = take.source == nil
        let title = (own ? take.name : take.name ?? take.called).map(Reader.plain)
        var at = take.source.flatMap { bySource[$0] }
        if at == nil, !take.says.isEmpty { at = nearest(take.says) }
        if at == nil, !take.isCheck, let title { at = byName[title.lowercased()] }
        if at == nil {
            at = kept.count
            kept.append(Kept(id: (take.path).hashValueStable, says: []))
        }
        let i = at!
        kept[i].takes.append(take)
        if take.isFilm && !take.isCheck { films[take.media] = (take.date, i) }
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
        return "Study, \(Words.date(date, Calendar.current.isDate(date, equalTo: Date(), toGranularity: .weekOfYear) ? "EEEE" : "d MMMM")) \(part)"
    }
}
