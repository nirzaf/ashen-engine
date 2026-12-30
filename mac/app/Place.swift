import AppKit

/// Where the app itself lives. One opened from its disk image, or where macOS put it aside, can neither be exchanged for a
/// newer one nor be found again. So it offers to move to Applications.
enum Place {
    private static let disk = FileManager.default, here = Bundle.main.bundleURL

    private static var isPassing: Bool {
        guard Engine.packed != nil else { return false }
        return here.path.contains("/AppTranslocation/") || (try? here.resourceValues(forKeys: [.volumeIsReadOnlyKey]))?.volumeIsReadOnly == true
    }

    /// Whether the app is on its way to Applications. `stay` comes when it did not get there and goes on where it is.
    static func moves(_ asked: String?, _ stay: @escaping () -> Void) -> Bool {
        guard isPassing else { return false }
        let ask = NSAlert()
        ask.messageText = "Move Ashen to your Applications folder?"
        ask.informativeText = "There it keeps itself up to date, and you can throw the download away."
        ask.addButton(withTitle: "Move to Applications")
        ask.addButton(withTitle: "Not Now")
        NSApp.activate(ignoringOtherApps: true)
        guard ask.runModal() == .alertFirstButtonReturn else { return false }
        DispatchQueue.global(qos: .userInitiated).async {
            let there = Result { try settle() }
            DispatchQueue.main.async {
                switch there {
                case .success(let app): Update.start(app, opening: asked)
                case .failure(let error):
                    let sorry = NSAlert()
                    sorry.messageText = "Ashen could not move"
                    sorry.informativeText = "\((error as? Trouble)?.errorDescription ?? error.localizedDescription) You can drag it to Applications yourself."
                    sorry.runModal()
                    stay()
                }
            }
        }
        return true
    }

    private static func settle() throws -> URL {
        var folder = URL(fileURLWithPath: "/Applications")
        if !disk.isWritableFile(atPath: folder.path) {
            folder = disk.homeDirectoryForCurrentUser.appendingPathComponent("Applications")
            try disk.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        let to = folder.appendingPathComponent("Ashen.app")
        if disk.fileExists(atPath: to.path) {
            guard let one = Bundle(url: to), one.bundleIdentifier == Bundle.main.bundleIdentifier else { throw Trouble("Another app with this name is in Applications.") }
            if let its = one.object(forInfoDictionaryKey: "AshenEngine") as? String, its >= Engine.version ?? "" {          // it is there already
                guard Update.isOurs(to, orSame: true) else { throw Trouble("The Ashen in Applications is not signed like this one, so it stays closed.") }
                trust(to)
                return to
            }
            for app in NSRunningApplication.runningApplications(withBundleIdentifier: one.bundleIdentifier!) where app != .current {
                app.terminate()
                for _ in 0..<50 where !app.isTerminated { usleep(100_000) }
                guard app.isTerminated else { throw Trouble("An older Ashen is still open. Quit it first.") }
            }
        }
        let beside = try disk.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: to, create: true)
        defer { try? disk.removeItem(at: beside) }
        let copy = beside.appendingPathComponent("Ashen.app")
        try disk.copyItem(at: here, to: copy)
        trust(copy)
        if disk.fileExists(atPath: to.path) { _ = try disk.replaceItemAt(to, withItemAt: copy) } else { try disk.moveItem(at: copy, to: to) }
        return to
    }

    /// The person has said yes to this download already. With its mark macOS would put it aside again.
    private static func trust(_ app: URL) {
        for path in [app.path]+(disk.enumerator(atPath: app.path)?.compactMap { ($0 as? String).map { app.path+"/"+$0 } } ?? []) { removexattr(path, "com.apple.quarantine", XATTR_NOFOLLOW) }
    }
}
