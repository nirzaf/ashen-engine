import AppleArchive
import Foundation
import System

/// The engine that comes packed inside the app, with its own Python and its renderer already built.
/// What puts the engine down or starts it is here.
enum Engine {
    static let packed = Bundle.main.path(forResource: "Engine", ofType: "aar")
    static let version = Bundle.main.object(forInfoDictionaryKey: "AshenEngine") as? String
    static let home = NSHomeDirectory()+"/Ashen"
    private static let note = "/.ashen-app"                    // which engine a release put there
    /// Files of the engine that somebody had changed, and where they are now.
    struct Kept: Equatable { var names: [String], place: String }
    /// A git checkout that has the new version, but not its Python and its renderer.
    struct Unset: Error {}
    /// An Ashen that was on this Mac before the app.
    struct Here: Equatable { var folder: String, takes: Int, used: Double }
    static let newest = version.map { Update.Newest(version: $0, name: Bundle.main.object(forInfoDictionaryKey: "AshenName") as? String, news: nil) }

    private static let disk = FileManager.default

    /// A git checkout belongs to whoever works in it, also when a release was put in there.
    static func isGit(_ folder: String) -> Bool { disk.fileExists(atPath: folder+"/.git") }
    static func isOurs(_ folder: String) -> Bool { !isGit(folder) && disk.fileExists(atPath: folder+note) }

    private static func mark(_ folder: String) -> String { ((try? String(contentsOfFile: folder+note, encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines) }

    /// Whether an engine has its Python and its renderer. A ZIP nobody set up has neither.
    private static func isReady(_ folder: String) -> Bool { disk.isExecutableFile(atPath: folder+"/.venv-metal/bin/python") && disk.fileExists(atPath: folder+"/.build/ashen.dylib") }

    /// Whether the app carries more than this folder has: a newer engine, or the same one ready to run. Versions begin with
    /// their time, and an engine without one is from before there were any.
    static func isBehind(_ folder: String) -> Bool {
        guard packed != nil, let version, !isGit(folder), disk.isWritableFile(atPath: folder) else { return false }
        return mark(folder) < version || mark(folder) == version && !isReady(folder)
    }

    /// Every Ashen on this Mac, the one used last first. Spotlight knows them by a folder each of them has, and the usual places
    /// are looked at without it.
    static func here() -> [Here] {
        let own = NSHomeDirectory()
        let near = (["", "/Downloads", "/Desktop", "/Documents", "/Projects", "/Applications"].map { own+$0 }+["/Applications"]).flatMap { at in
            ["Ashen", "ashen-engine", "ashen-engine-main", "Ashen Studio Director"].map { at+"/"+$0 }
        }
        let far = spotlight("kMDItemFSName == 'Ashen Core'").map { ($0 as NSString).deletingLastPathComponent }.filter { path in
            !path.hasPrefix("/private/") && !path.contains("/Library/") && !path.contains("/.") && path.range(of: "backup", options: .caseInsensitive) == nil
        }
        var seen = Set<UInt64>()
        return (near.flatMap { [$0, $0+"/ashen-engine"] } + far).compactMap(there).filter { one in
            ((try? disk.attributesOfItem(atPath: one.folder))?[.systemFileNumber] as? UInt64).map { seen.insert($0).inserted } ?? false
        }.sorted { $0.used > $1.used }
    }

    /// The Ashen in a folder, when the app may read and change what is in it.
    static func there(_ path: String) -> Here? {
        guard Folder.isEngine(path) else { return nil }
        let folder = Folder.main(of: path)
        guard Folder.isEngine(folder), disk.isWritableFile(atPath: folder), (try? disk.contentsOfDirectory(atPath: folder)) != nil else { return nil }
        let takes = Reader.list(folder+"/takes").filter { $0.hasPrefix("shot-") || $0.hasPrefix("score-") }.map { "\(folder)/takes/\($0)/receipt.json" }
            + Reader.list(folder+"/takes/films").map { "\(folder)/takes/films/\($0)/film.json" }
        let when = takes.compactMap(Reader.stamp)
        return Here(folder: folder, takes: when.count, used: when.max() ?? 0)
    }

    private static func spotlight(_ what: String) -> [String] {
        let run = Process(), say = Pipe()
        run.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
        run.arguments = [what]
        run.standardOutput = say
        run.standardError = FileHandle.nullDevice
        guard (try? run.run()) != nil else { return [] }
        DispatchQueue.global().asyncAfter(deadline: .now()+5) { if run.isRunning { run.terminate() } }
        return String(decoding: say.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self).split(separator: "\n").map(String.init)
    }

    /// Where a new one goes.
    static var free: String {
        var place = home, n = 2
        while disk.fileExists(atPath: place) { place = "\(home) \(n)"; n += 1 }
        return place
    }

    /// Unpack beside the place it goes to, and move it there whole. A folder that is already there is never touched.
    static func install() throws -> String {
        let place = free
        try disk.moveItem(atPath: unpack(beside: place), toPath: place)
        return place
    }

    /// A new engine for a folder that has one. The engine does it itself, the same way as `./run.sh update`: takes, own files and
    /// changed ones stay. A git checkout moves forward to the release, or it is left alone and the error says why.
    /// It waits by itself while something is drawn there: `waits` then gets a way to give up, and `nil` when it goes on.
    /// Gives back what became of files somebody had changed.
    static func renew(_ folder: String, waits: @escaping ((() -> Void)?) -> Void) throws -> Kept? {
        let git = isGit(folder)
        let fresh = try unpack(beside: git ? NSTemporaryDirectory()+"engine" : folder+"/run.sh")       // inside, so that every step is only a move
        defer { try? disk.removeItem(atPath: fresh) }
        let run = Process(), say = Pipe(), wait = Pipe()
        run.executableURL = URL(fileURLWithPath: fresh+"/.python/cpython/bin/python3.14")
        run.arguments = ["-I", "-B", fresh+"/mac/studio/update.py"]+(git ? ["--pull", folder] : ["--put", fresh, folder])
        run.standardOutput = say
        run.standardError = wait
        wait.fileHandleForReading.readabilityHandler = { from in
            if from.availableData.isEmpty { from.readabilityHandler = nil } else { waits { if run.isRunning { run.terminate() } } }
        }
        try run.run()
        let said = say.fileHandleForReading.readDataToEndOfFile()
        run.waitUntilExit()
        waits(nil)
        guard run.terminationStatus == 0, let done = try? JSONSerialization.jsonObject(with: said) as? [String: Any] else {
            throw Trouble((try? JSONSerialization.jsonObject(with: said) as? [String: Any])?["error"] as? String ?? "It stopped half way")
        }
        if git {                                               // its Python and its renderer are made where it is
            let setup = Process()
            setup.executableURL = URL(fileURLWithPath: folder+"/run.sh")
            setup.arguments = ["setup"]
            setup.standardInput = FileHandle.nullDevice
            setup.standardOutput = FileHandle.nullDevice
            setup.standardError = FileHandle.nullDevice
            try setup.run()
            setup.waitUntilExit()
            guard setup.terminationStatus == 0 else { throw Unset() }
        }
        guard let kept = done["kept"] as? [String], !kept.isEmpty, let place = done["in"] as? String else { return nil }
        return Kept(names: kept, place: place)
    }

    static func unpack(_ archive: String? = packed, beside place: String) throws -> String {
        let home = (place as NSString).deletingLastPathComponent
        for old in (try? disk.contentsOfDirectory(atPath: home)) ?? [] where old.wholeMatch(of: #/\.ashen-unpacking-[0-9A-F]{8}/#) != nil {
            // The app was ended in the middle of one. That takes seconds, so after an hour it is nobody's.
            if let began = try? disk.attributesOfItem(atPath: "\(home)/\(old)")[.creationDate] as? Date, began.timeIntervalSinceNow < -3600 { try? disk.removeItem(atPath: "\(home)/\(old)") }
        }
        let folder = "\(home)/.ashen-unpacking-\(UUID().uuidString.prefix(8))"
        try disk.createDirectory(atPath: folder, withIntermediateDirectories: true)
        do {
            guard let archive, let file = ArchiveByteStream.fileStream(path: FilePath(archive), mode: .readOnly, options: [], permissions: []),
                  let bytes = ArchiveByteStream.decompressionStream(readingFrom: file), let items = ArchiveStream.decodeStream(readingFrom: bytes),
                  let out = ArchiveStream.extractStream(extractingTo: FilePath(folder), flags: [.ignoreOperationNotPermitted]) else { throw CocoaError(.fileReadCorruptFile) }
            defer { try? out.close(); try? items.close(); try? bytes.close(); try? file.close() }
            _ = try ArchiveStream.process(readingFrom: items, writingTo: out)
        } catch {
            try? disk.removeItem(atPath: folder)               // only what was just unpacked
            throw error
        }
        return folder
    }

    /// The first film, so that there is something to watch at once. `done` hears whether it worked.
    static func first(in folder: String, _ done: @escaping (Bool) -> Void) {
        let run = Process()
        run.executableURL = URL(fileURLWithPath: folder+"/run.sh")
        run.arguments = ["agent", "render", "halo", "--fps", "30", "--soundtrack", "auto"]
        run.currentDirectoryURL = URL(fileURLWithPath: folder)
        run.standardOutput = FileHandle.nullDevice
        run.standardError = FileHandle.nullDevice
        run.terminationHandler = { run in DispatchQueue.main.async { done(run.terminationStatus == 0) } }
        do { try run.run() } catch { done(false) }
    }
}
