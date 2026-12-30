import Foundation

/// Which folders the app may look into, and how it remembers them. Every folder comes from here, so this is the
/// one place to keep a bookmark instead of a path.
enum Folder {
    /// The Ashen the person chose. What runs is the engine in it.
    static var chosen: String? {
        get { UserDefaults.standard.string(forKey: "engine") }
        set { UserDefaults.standard.set(newValue, forKey: "engine"); UserDefaults.standard.removeObject(forKey: "folder") }
    }

    /// The git checkouts the person said may be brought up to date. To choose one, or to watch it, does not say that.
    static var agreed: [String] {
        get { UserDefaults.standard.stringArray(forKey: "agreed") ?? [] }
        set { UserDefaults.standard.set(newValue, forKey: "agreed") }
    }

    /// Earlier apps kept one folder, which was watched and could be any that somebody opened. It is still watched. When it is
    /// the one where the app itself puts its engine, that engine is still the one that runs. Any other is kept until the person
    /// has chosen an engine, because its disk may be away.
    static var before: String? { UserDefaults.standard.string(forKey: "folder") }
    static func bring() {
        guard let before else { return }
        if watched == nil { watched = before }
        if chosen == nil, main(of: before) == real(Engine.home), isEngine(Engine.home) { chosen = real(Engine.home) }
    }

    /// An Ashen from before, or one that is watched, that nobody has said yes or no to, so its engine does not run.
    static var unanswered: String? { Engine.packed != nil && chosen == nil ? [before, watched].compactMap { $0 }.first { isEngine($0) && real($0) != real(Engine.home) } : nil }

    /// The one that is watched. That can be any somebody opened, or an agent that works there, and nothing in it runs for that.
    static var watched: String? {
        get { UserDefaults.standard.string(forKey: "watched") }
        set { UserDefaults.standard.set(newValue, forKey: "watched") }
    }

    /// Films that were drawn outside that folder.
    static var films: [String] {
        get { UserDefaults.standard.stringArray(forKey: "films") ?? [] }
        set { UserDefaults.standard.set(newValue, forKey: "films") }
    }

    /// The folders somebody opened, the last one first. They stay one click away.
    static var opened: [String] {
        get { (UserDefaults.standard.stringArray(forKey: "opened") ?? []).filter(FileManager.default.fileExists) }
        set { UserDefaults.standard.set(Array(newValue.prefix(12)), forKey: "opened") }
    }

    /// The very checkout that is looked at: the watched one, or a worktree of it.
    static var at: String?

    /// Where its films are kept, or else its takes.
    static var work: String? {
        guard let at else { return nil }
        let there = FileManager.default.fileExists(atPath:)
        return there(at+"/films") ? at+"/films" : !Reader.list(at+"/takes/films").isEmpty ? at+"/takes/films" : [at+"/takes", at].first(where: there)
    }

    /// Whether a folder holds the engine.
    static func isEngine(_ path: String) -> Bool {
        FileManager.default.fileExists(atPath: path+"/run.sh") && FileManager.default.fileExists(atPath: path+"/mac/studio")
    }

    /// The Ashen this app was built in, when nobody downloaded it.
    private static let own: String? = {
        guard Engine.packed == nil else { return nil }
        var up = Bundle.main.bundleURL.deletingLastPathComponent()
        while up.path != "/", !isEngine(up.path) { up.deleteLastPathComponent() }
        return up.path == "/" ? nil : up.path
    }()

    /// The one that runs: the Ashen the person chose, the one this app was built in, or the one where an app puts its own. No
    /// other folder ever names a program to run, whoever opens it, whatever a receipt says and wherever a scene lies.
    static var engine: String? { [chosen, own, real(Engine.home)].compactMap { $0 }.first(where: isEngine) }
    /// The one whose engine answers about a file: that one, or the worktree of it that the file lies in.
    static func engine(for path: String) -> String? { checkout(of: path, in: [chosen, own]) ?? engine }
    /// The one where a note about a file waits for the agent that works there.
    static func desk(for path: String, in home: String) -> String { checkout(of: path, in: [home]) ?? home }
    private static func checkout(of path: String, in some: [String?]) -> String? {
        let path = real(path)
        return some.compactMap { $0.map(main) }.flatMap { [$0]+worktrees(of: $0) }.filter { path.hasPrefix($0+"/") }.max { $0.count < $1.count }
    }

    // Worktrees, read from the files git keeps about them.

    /// A path without links on the way, because that is how the system and the engine name it.
    static func real(_ path: String) -> String {
        guard let real = realpath(path, nil) else { return path }
        defer { free(real) }
        return String(cString: real)
    }

    /// The checkout a worktree belongs to, or the folder itself.
    static func main(of path: String) -> String {
        let path = real(path)
        guard let link = try? String(contentsOfFile: path+"/.git", encoding: .utf8), link.hasPrefix("gitdir: ") else { return path }
        let admin = link.dropFirst(8).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let r = admin.range(of: "/.git/worktrees/") else { return path }
        return String(admin[..<r.lowerBound])
    }

    /// Where git writes when a worktree comes or goes.
    static func trees(of home: String) -> String { home+"/.git/worktrees" }

    static func worktrees(of home: String) -> [String] {
        Reader.list(trees(of: home)).sorted().compactMap { name in
            guard let link = try? String(contentsOfFile: "\(trees(of: home))/\(name)/gitdir", encoding: .utf8) else { return nil }
            let path = (link.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).deletingLastPathComponent
            return isEngine(path) ? path : nil
        }
    }
}
