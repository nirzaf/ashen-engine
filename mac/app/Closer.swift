import CoreGraphics
import Foundation

/// Where the engine answers about a take. Above all it draws a part of one again, as sharp as the screen, however close
/// somebody goes. The engine keeps the scene ready while questions come and leaves by itself when none do.
final class Closer {
    struct Ask: Equatable {
        var take: Take, at: Double                     // and the second in its film or scene
        var tile: CGRect                               // the part of the picture that shows this second: all of it, or one of a storyboard
        var box: CGRect                                // what to draw, as a part of the tile. It may reach over the edge
        var size: CGSize                               // in dots
    }

    enum Answer { case picture(CGImage), notHere, no }  // there is none at this moment of a film, or none of this take at all

    private let queue = DispatchQueue(label: "ashen.closer", qos: .userInitiated)
    private var run: Process?, questions: Int32 = -1, answers: FileHandle?, pipe: Pipe?, root = ""
    private var next = 0, count = 0
    private var was: (key: String, image: CGImage)?    // the moment as the take has it
    private let lock = NSLock()

    /// The folder of the engine that answers about a take. `bench` is one that can change what is in a scene.
    static func engine(of take: Take, bench: Bool = false) -> String? {
        guard !take.isLook, Reader.source(take) != nil, let folder = Folder.engine(for: take.from ?? take.path) else { return nil }
        return able(folder, bench: bench || take.scene != nil) ? folder : Folder.engine.flatMap { able($0, bench: bench || take.scene != nil) ? $0 : nil }
    }
    static func able(_ root: String, bench: Bool = false) -> Bool { FileManager.default.fileExists(atPath: root+(bench ? "/mac/studio/bench.py" : "/mac/studio/closer.py")) }
    /// How the engine is told which take is meant.
    private static func who(_ take: Take) -> [String: Any] {
        guard let scene = take.scene else { return ["take": take.from ?? take.path, "media": take.movie ?? take.media] }
        var words: [String: Any] = ["take": take.path, "media": take.media, "scene": scene, "shape": take.aspect]
        words["receipt"] = take.receipt
        return words
    }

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
        let what: [String: Any] = ["at": ask.at, "out": out(), "box": [ask.box.minX, ask.box.minY, ask.box.width, ask.box.height], "size": [Int(ask.size.width), Int(ask.size.height)]]
        let answer = talk(what.merging(Closer.who(ask.take)) { a, _ in a }, root)
        guard let file = answer["file"] as? String else { return answer["here"] == nil ? .no : .notHere }
        return Pixels.picture(file, side: 8192).map { .picture($0) } ?? .no
    }

    /// Any other question, for the bench. Each is answered, in turn, and an answer with `no` says why there is none.
    func ask(_ what: [String: Any], about take: Take, in root: String, _ done: @escaping ([String: Any], CGImage?) -> Void) {
        queue.async { [self] in
            var words = what.merging(Closer.who(take)) { a, _ in a }
            if what["do"] == nil { words["out"] = out() }
            let answer = talk(words, root, patience: what["do"] as? String == "keep" ? 900 : 180)
            let image = what["do"] == nil ? (answer["file"] as? String).flatMap { Pixels.picture($0, side: 8192) } : nil
            DispatchQueue.main.async { done(answer, image) }
        }
    }

    /// Nobody waits for it any more. Whatever runs ends, and nothing is asked again.
    func stop() {
        lock.lock(); next += 1; over = true; let run = helper; lock.unlock()
        run?.end()
    }
    private var over = false, helper: Process?         // under the lock, because the queue waits for an answer meanwhile
    private var isOver: Bool { lock.lock(); defer { lock.unlock() }; return over }

    private func out() -> String { count += 1; return Library.cache.appendingPathComponent("closer-\(count % 2).jpg").path }

    /// Ask, and wait for the answer. Asking and answering have one time together, and an engine that hangs is ended. One that
    /// went to rest just now is started again, and a question that was asked twice is answered with the same thing.
    private func talk(_ words: [String: Any], _ root: String, patience: Double = 60) -> [String: Any] {
        guard let line = try? JSONSerialization.data(withJSONObject: words)+Data([10]) else { return [:] }
        let until = Date().addingTimeInterval(patience)
        for _ in 0..<2 where !isOver {
            if run?.isRunning != true || root != self.root { start(root) }
            guard let answers else { return [:] }
            if put(line, until), let said = hear(answers, until) { return (try? JSONSerialization.jsonObject(with: said)) as? [String: Any] ?? [:] }
            run?.end()
            run = nil
            if Date() >= until { return [:] }
        }
        return [:]
    }
    private func wait(_ file: Int32, _ what: Int32, _ until: Date) -> Bool {
        var there = pollfd(fd: file, events: Int16(what), revents: 0)
        return poll(&there, 1, Int32(max(0, until.timeIntervalSinceNow)*1000)) > 0
    }
    private func put(_ line: Data, _ until: Date) -> Bool {
        var rest = line[...]
        while !rest.isEmpty {
            guard wait(questions, POLLOUT, until) else { return false }
            let n = rest.withUnsafeBytes { write(questions, $0.baseAddress, $0.count) }
            if n < 0, errno != EAGAIN, errno != EINTR { return false }
            rest = rest.dropFirst(max(0, n))
        }
        return true
    }
    private func hear(_ from: FileHandle, _ until: Date) -> Data? {
        var said = Data()
        while said.last != 10 {
            guard wait(from.fileDescriptor, POLLIN, until) else { return nil }
            let more = from.availableData
            if more.isEmpty { return nil }
            said += more
        }
        return said
    }

    private func start(_ root: String) {
        try? pipe?.fileHandleForWriting.close()
        let run = Process(), ask = Pipe(), say = Pipe()
        run.executableURL = URL(fileURLWithPath: root+"/run.sh")
        run.arguments = ["closer"]
        run.environment = Engine.own
        run.currentDirectoryURL = URL(fileURLWithPath: root)
        run.standardInput = ask; run.standardOutput = say; run.standardError = FileHandle.nullDevice
        let to = ask.fileHandleForWriting.fileDescriptor
        _ = fcntl(to, F_SETNOSIGPIPE, 1)
        _ = fcntl(to, F_SETFL, fcntl(to, F_GETFL) | O_NONBLOCK)          // so that one who does not listen cannot hold us
        self.root = root
        self.run = nil; pipe = nil; answers = nil
        do { try run.run() } catch { return }
        self.run = run; pipe = ask; questions = to; answers = say.fileHandleForReading
        lock.lock(); helper = run; let late = over; lock.unlock()
        if late { run.end() }
    }

    /// What a scene is made of may have changed since the take. Then the take is right and the new picture is not.
    private func same(_ image: CGImage, _ ask: Ask) -> Bool {
        let key = "\(ask.take.media) \(ask.take.date) \(ask.at) \(ask.tile)"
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

extension Process {
    /// Only while it is this one that runs. The system gives the number of one that has ended to somebody else.
    func end() { if isRunning { kill(processIdentifier, SIGKILL) } }
}
