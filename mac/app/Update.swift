import AppKit
import Security

/// A newer Ashen. This is the only place that goes online, and only in the app people download: when it opens and once a day it
/// reads a small file from the newest release. It sends nothing about the person or their work. The menu turns it off.
enum Update {
    /// What a release says about itself.
    struct Newest: Codable, Equatable { var version: String, name: String?, news: [String]? }
    enum Found { case newer(Newest), same, nobody }

    static let page = URL(string: "https://github.com/embwl0x/ashen-engine/releases/latest")!
    /// Where a release lies. Another place can be named to try one before it is out. The new app has to be signed by the same maker either way.
    private static let files = (ProcessInfo.processInfo.environment["ASHEN_RELEASE"] ?? page.absoluteString+"/download")+"/Ashen-Mac-App"
    private static let memory = UserDefaults.standard, day = 86_400.0

    /// The same switch as `./run.sh update off`.
    private static let off = NSHomeDirectory()+"/.config/ashen/updates-off"
    static var isDaily: Bool {
        get { !FileManager.default.fileExists(atPath: off) }
        set {
            if newValue { try? FileManager.default.removeItem(atPath: off); return }
            try? FileManager.default.createDirectory(atPath: (off as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: off, contents: nil)
        }
    }
    /// Without asking first.
    static var isSilent: Bool {
        get { memory.bool(forKey: "silent") }
        set { memory.set(newValue, forKey: "silent") }
    }

    private static let line: URLSession = {
        let how = URLSessionConfiguration.ephemeral
        how.httpAdditionalHeaders = ["User-Agent": "Ashen", "Accept-Language": "en"]
        how.timeoutIntervalForRequest = 30
        return URLSession(configuration: how)
    }()

    /// Whether it is time to look by itself: when the app opens, a day after the last answer, the next day after Later, and an hour after a try that reached nobody.
    private static func isTime(_ opened: Bool) -> Bool { isDaily && past("later", 0) && (opened || past("looked", day) && past("tried", 3600)) }
    private static func past(_ key: String, _ wait: Double) -> Bool {
        let now = Date().timeIntervalSince1970, then = memory.double(forKey: key)
        return then > now+2*day || now >= then+wait
    }

    static func look(now: Bool = false, opened: Bool = false, _ done: @escaping (Found) -> Void) {
        guard let mine = Engine.version, now || isTime(opened) else { return }
        memory.set(Date().timeIntervalSince1970, forKey: "tried")
        var ask = URLRequest(url: URL(string: files+".json")!, cachePolicy: .reloadIgnoringLocalCacheData)
        ask.allowsConstrainedNetworkAccess = now
        line.dataTask(with: ask) { data, _, _ in
            let newest = data.flatMap { try? JSONDecoder().decode(Newest.self, from: $0) }
            DispatchQueue.main.async {
                guard let newest else { return done(.nobody) }
                memory.removeObject(forKey: "tried")
                if newest.version > mine { return done(.newer(newest)) }          // not noted, so it is there again when the app opens again without an answer
                looked()
                done(.same)
            }
        }.resume()
    }

    /// This is the newest there is, as far as anybody knows today.
    static func looked() {
        memory.removeObject(forKey: "tried")
        memory.set(Date().timeIntervalSince1970, forKey: "looked")
    }

    /// In an hour.
    static func again() { memory.set(Date().timeIntervalSince1970, forKey: "tried") }

    /// Not today. The next look is tomorrow morning at the earliest.
    static func later() {
        let morning = Calendar.current.startOfDay(for: Date()).addingTimeInterval(day+6*3600)
        memory.set(morning.timeIntervalSince1970, forKey: "later")
        memory.set(Engine.version, forKey: "spared")
    }
    /// Whether somebody said Later today to the engine this app carries. To ask for it takes that back.
    static var isLater: Bool {
        get { !past("later", 0) && memory.string(forKey: "spared") == Engine.version }
        set { if !newValue { memory.removeObject(forKey: "spared") } }
    }

    /// Fetch the newer app and make sure it is whole and from the same maker. `done` gets it, beside the one that runs.
    static func fetch(_ progress: @escaping (Double) -> Void, _ done: @escaping (Result<URL, Error>) -> Void) -> () -> Void {
        let here = Bundle.main.bundleURL
        guard FileManager.default.isWritableFile(atPath: here.deletingLastPathComponent().path), !here.path.contains("/AppTranslocation/") else {
            done(.failure(Trouble("Ashen cannot replace itself where it is now. Move it to your Applications folder and open it there.")))
            return {}
        }
        let task = line.downloadTask(with: URL(string: files+".aar")!) { file, answer, error in
            let made = Result { () throws -> URL in
                guard let file, (answer as? HTTPURLResponse)?.statusCode ?? 200 == 200 else {
                    throw Trouble(error == nil ? "The new Ashen is not on the download page yet." : "The download stopped. Check your internet connection.")
                }
                guard let folder = try? Engine.unpack(file.path, beside: here.path) else { throw Trouble("The download did not arrive whole.") }
                let fresh = URL(fileURLWithPath: folder+"/Ashen.app")
                guard isOurs(fresh) else { try? FileManager.default.removeItem(atPath: folder); throw Trouble("The download is not the Ashen it should be, so it was thrown away.") }
                return fresh
            }
            DispatchQueue.main.async { watch = nil; done(made) }
        }
        watch = task.progress.observe(\.fractionCompleted) { p, _ in let now = p.fractionCompleted; DispatchQueue.main.async { progress(now) } }
        task.resume()
        return { task.cancel() }
    }
    private static var watch: NSKeyValueObservation?

    static func forget(_ fresh: URL) { try? FileManager.default.removeItem(at: fresh.deletingLastPathComponent()) }

    /// Put the new app where this one is and start it when this one is gone, or the Dock keeps both. It goes on with the engine.
    static func change(to fresh: URL, _ failed: @escaping (Error) -> Void) {
        let here = Bundle.main.bundleURL
        do { _ = try FileManager.default.replaceItemAt(here, withItemAt: fresh) } catch { forget(fresh); return failed(error) }
        forget(fresh)
        start(here, ["-renew", "YES"])
        failed(Trouble("The new Ashen is in place. Quit this one and open it again."))
    }

    /// Quit, and open the app there when this one is gone. It comes back when something held this one up.
    static func start(_ app: URL, _ words: [String] = [], opening file: String? = nil) {
        let next = Process(), from = ProcessInfo.processInfo.environment["ASHEN_RELEASE"]
        var how = NSApp.isActive ? [] : ["-g"]
        if let from { how += ["--env", "ASHEN_RELEASE=\(from)"] }
        how += file.map { ["-a", app.path, $0] } ?? [app.path]
        if !words.isEmpty { how += ["--args"]+words }
        next.executableURL = URL(fileURLWithPath: "/bin/sh")
        next.arguments = ["-c", """
            n=0
            while kill -0 "$1" 2>/dev/null; do n=$((n+1)); [ $n -lt 300 ] || exit 1; sleep 0.1; done
            shift
            /usr/bin/open "$@" || { sleep 1; exec /usr/bin/open "$@"; }
            """, "sh", String(getpid())]+how
        if (try? next.run()) != nil {
            NSApp.terminate(nil)
            next.terminate()                             // still here, so something held this one up
        }
    }

    /// Whether an app is whole, signed by whoever signed this one, and newer, or as new.
    static func isOurs(_ app: URL, orSame: Bool = false) -> Bool {
        var me: SecCode?, mine: SecStaticCode?, rule: SecRequirement?, fresh: SecStaticCode?
        let strict = SecCSFlags(rawValue: kSecCSCheckAllArchitectures | kSecCSStrictValidate | kSecCSCheckNestedCode)
        guard SecCodeCopySelf([], &me) == errSecSuccess, let me, SecCodeCopyStaticCode(me, [], &mine) == errSecSuccess, let mine,
              SecCodeCopyDesignatedRequirement(mine, [], &rule) == errSecSuccess, let rule,
              SecStaticCodeCreateWithPath(app as CFURL, [], &fresh) == errSecSuccess, let fresh,
              SecStaticCodeCheckValidity(fresh, strict, rule) == errSecSuccess,
              let version = Bundle(url: app)?.object(forInfoDictionaryKey: "AshenEngine") as? String else { return false }
        return version > Engine.version ?? "" || orSame && version == Engine.version
    }
}

/// Something that went wrong, in words for the person.
struct Trouble: LocalizedError {
    let errorDescription: String?
    init(_ words: String) { errorDescription = words }
}
