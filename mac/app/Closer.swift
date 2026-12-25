import CoreGraphics
import Foundation

/// A part of a take drawn again by the engine, as sharp as the screen, however close somebody goes.
/// The engine keeps the scene ready while questions come and leaves by itself when none do.
final class Closer {
    struct Ask: Equatable {
        var take: Take, at: Double                     // and the second in its film or scene
        var tile: CGRect                               // the part of the picture that shows this second: all of it, or one of a storyboard
        var box: CGRect                                // what to draw, as a part of the tile. It may reach over the edge
        var size: CGSize                               // in dots
    }

    enum Answer { case picture(CGImage), notHere, no }  // there is none at this moment of a film, or none of this take at all

    private let queue = DispatchQueue(label: "ashen.closer", qos: .userInitiated)
    private var run: Process?, questions: FileHandle?, answers: FileHandle?, root = ""
    private var next = 0, count = 0
    private var was: (key: String, image: CGImage)?    // the moment as the take has it
    private let lock = NSLock()

    /// The folder of the engine that made a take, if that engine can draw closer.
    static func engine(of take: Take) -> String? {
        guard let r = take.path.range(of: "/takes/") else { return Folder.last.flatMap { able($0) && FileManager.default.fileExists(atPath: take.path+"/film.json") ? $0 : nil } }
        let root = String(take.path[..<r.lowerBound])
        guard able(root), !take.isLook else { return nil }
        return ["/film.json", "/shot.py", "/scene.json"].contains { FileManager.default.fileExists(atPath: take.path+$0) } ? root : nil
    }
    static func able(_ root: String) -> Bool { FileManager.default.fileExists(atPath: root+"/mac/studio/closer.py") }

    /// Only the newest question is answered. `no` when it cannot be drawn or no longer looks like the take.
    func ask(_ ask: Ask, _ done: @escaping (Answer) -> Void) {
        lock.lock(); next += 1; let mine = next; lock.unlock()
        queue.async { [self] in
            guard mine == newest, let root = Closer.engine(of: ask.take) else { return }
            var answer = draw(ask, root)
            if case .picture(let image) = answer, !same(image, ask) { answer = .no }
            guard mine == newest else { return }
            DispatchQueue.main.async { done(answer) }
        }
    }
    func forget() { lock.lock(); next += 1; lock.unlock() }
    private var newest: Int { lock.lock(); defer { lock.unlock() }; return next }

    private func draw(_ ask: Ask, _ root: String) -> Answer {
        for _ in 0..<2 {                                // it may have gone to rest just now
            if run?.isRunning != true || root != self.root { start(root) }
            guard let questions, let answers else { return .no }
            count += 1
            let out = Library.cache.appendingPathComponent("closer-\(count % 2).jpg").path
            let words: [String: Any] = ["take": ask.take.path, "media": ask.take.media, "at": ask.at, "out": out,
                                        "box": [ask.box.minX, ask.box.minY, ask.box.width, ask.box.height], "size": [Int(ask.size.width), Int(ask.size.height)]]
            guard let line = try? JSONSerialization.data(withJSONObject: words), (try? questions.write(contentsOf: line+Data([10]))) != nil else { run = nil; continue }
            var said = Data()
            let until = Date().addingTimeInterval(60)
            while said.last != 10 {
                var there = pollfd(fd: answers.fileDescriptor, events: Int16(POLLIN), revents: 0)
                if poll(&there, 1, Int32(max(0, until.timeIntervalSinceNow)*1000)) < 1 {          // it hangs. The next question gets another one
                    if let run { kill(run.processIdentifier, SIGKILL) }
                    run = nil
                    return .no
                }
                let more = answers.availableData
                if more.isEmpty { break }
                said += more
            }
            if said.last != 10 { run = nil; continue }
            let answer = (try? JSONSerialization.jsonObject(with: said)) as? [String: Any] ?? [:]
            guard answer["file"] != nil else { return answer["here"] == nil ? .no : .notHere }
            return Pixels.picture(out, side: 8192).map { .picture($0) } ?? .no
        }
        return .no
    }

    private func start(_ root: String) {
        try? questions?.close()
        let run = Process(), ask = Pipe(), say = Pipe()
        run.executableURL = URL(fileURLWithPath: root+"/run.sh")
        run.arguments = ["closer"]
        run.currentDirectoryURL = URL(fileURLWithPath: root)
        run.standardInput = ask; run.standardOutput = say; run.standardError = FileHandle.nullDevice
        fcntl(ask.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        self.root = root
        do { try run.run() } catch { self.run = nil; questions = nil; answers = nil; return }
        self.run = run; questions = ask.fileHandleForWriting; answers = say.fileHandleForReading
    }

    /// What a scene is made of may have changed since the take. Then the take is right and the new picture is not.
    private func same(_ image: CGImage, _ ask: Ask) -> Bool {
        let key = "\(ask.take.media) \(ask.at) \(ask.tile)"
        if was?.key != key {
            guard let whole = ask.take.isFilm ? Pixels.frame(ask.take.media, at: ask.at, side: 8192, exact: true) : Pixels.picture(ask.take.media, side: 8192) else { return false }
            was = (key, whole)
        }
        guard let whole = was?.image else { return false }
        let w = Double(whole.width), h = Double(whole.height), t = ask.tile
        let part = CGRect(x: (t.minX+ask.box.minX*t.width)*w, y: (t.minY+ask.box.minY*t.height)*h, width: ask.box.width*t.width*w, height: ask.box.height*t.height*h)
        let seen = part.intersection(CGRect(x: t.minX*w, y: t.minY*h, width: t.width*w, height: t.height*h))
        guard seen.width > 2, seen.height > 2, let before = whole.cropping(to: seen.integral) else { return true }
        let k = Double(image.width)/part.width, there = seen.integral
        guard let after = image.cropping(to: CGRect(x: (there.minX-part.minX)*k, y: (there.minY-part.minY)*k, width: there.width*k, height: there.height*k)) else { return true }
        let a = Pixels.grey(before), b = Pixels.grey(after), n = Double(a.count)
        guard a.count == b.count, n > 0 else { return true }
        let ma = a.reduce(0, +)/n, mb = b.reduce(0, +)/n
        var ab = 0.0, aa = 0.0, bb = 0.0, off = 0.0
        for (x, y) in zip(a, b) { ab += (x-ma)*(y-mb); aa += (x-ma)*(x-ma); bb += (y-mb)*(y-mb); off += abs(x-y) }
        if off/n < 5 { return true }                    // flat places have no shape to compare
        return ab/max(1e-6, (aa*bb).squareRoot()) > 0.8
    }
}
