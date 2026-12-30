import AppKit

final class App: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: NSWindow!, room: Room!, asked: String?
    private var calls = false, active = Date.distantPast, came: (path: String, at: Date)?          // whether the window comes forward with the app, and what was opened last

    /// ASHEN_QUIET=1 is for looking at the window from a script while somebody works: it stays behind every other window and never takes the keyboard.
    static let quiet = ProcessInfo.processInfo.environment["ASHEN_QUIET"] == "1"
    /// The window never comes over another app. When a person opens something, the system brings the app forward and the window comes along.
    private func show() {
        if App.quiet { window.level = NSWindow.Level(NSWindow.Level.normal.rawValue-1); window.orderBack(nil) }
        else if NSApp.isActive { window.makeKeyAndOrderFront(nil) }
        else { calls = true; if !window.isVisible, !window.isMiniaturized { window.orderBack(nil) } }
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        if !App.quiet, asked == nil || NSApp.isActive, Place.moves(asked, begin) { return }          // whoever opens a file from a script is not asked anything
        begin()
    }
    private func begin() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 720), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = "Ashen"
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.titlebarSeparatorStyle = .none
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(srgbRed: 0.035, green: 0.035, blue: 0.04, alpha: 1)
        window.minSize = NSSize(width: 480, height: 320)
        window.collectionBehavior = [.fullScreenPrimary]
        window.isReleasedWhenClosed = false
        window.delegate = self
        room = Room(frame: window.contentLayoutRect)
        room.registerForDraggedTypes([.fileURL])
        window.contentView = room
        if !window.setFrameUsingName("Ashen") { window.center() }
        window.setFrameAutosaveName("Ashen")
        menu()
        show()
        window.makeFirstResponder(room.subviews.first)
        Folder.bring()
        room.open(watching: [asked, Folder.watched].compactMap { $0 }.first(where: Folder.isEngine))
        if let asked, !Folder.isEngine(asked) { room.open(file: asked) }
        room.keepLooking()
    }

    func application(_ sender: NSApplication, openFiles files: [String]) {
        if let path = files.first {
            if room == nil { asked = path } else {
                if !Folder.isEngine(path) { show() }          // which folder to watch may come from a script, and that never brings the window forward
                came = (path, Date())
                room.open(file: path, from: active.timeIntervalSinceNow < -1)
            }
        }
        sender.reply(toOpenOrPrint: .success)
    }
    /// Closing the window ends the app. It stays while something is still being written, so that it can say so.
    func windowShouldClose(_ window: NSWindow) -> Bool { NSApp.terminate(nil); return false }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard Writing.isGoing else { return .terminateNow }
        room.wait()
        Writing.wait { sender.reply(toApplicationShouldTerminate: true) }
        return .terminateLater
    }
    func applicationWillTerminate(_ note: Notification) { room?.end() }
    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { room.undo }
    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool { true }
    func applicationDidBecomeActive(_ note: Notification) {
        active = Date()
        if calls { calls = false; window.makeKeyAndOrderFront(nil) }
        if let came, came.at.timeIntervalSinceNow > -1 { room.open(wanted: came.path) }          // it was a person, in the Finder
        came = nil
        room?.lookForUpdate()
    }
    func windowDidChangeOcclusionState(_ note: Notification) { room?.seen(window.occlusionState.contains(.visible)) }

    @objc func about() {
        let name = Engine.newest?.name
        NSApp.orderFrontStandardAboutPanel(options: name.map { [.applicationVersion: $0] } ?? [:])
    }

    private func menu() {
        let bar = NSMenu()
        func add(_ title: String, _ items: [(String, Selector?, String, NSEvent.ModifierFlags, AnyObject?)]) -> NSMenu {
            let menu = NSMenu(title: title)
            for (name, act, key, flags, target) in items {
                if name.isEmpty { menu.addItem(.separator()); continue }
                let item = NSMenuItem(title: name, action: act, keyEquivalent: key)
                item.keyEquivalentModifierMask = flags
                item.target = target
                menu.addItem(item)
            }
            let item = NSMenuItem()
            item.submenu = menu
            bar.addItem(item)
            return menu
        }
        let first = add("Ashen", [("About Ashen", #selector(App.about), "", .command, self), ("", nil, "", [], nil),
                          ("Hide Ashen", #selector(NSApplication.hide(_:)), "h", .command, nil),
                          ("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option], nil), ("", nil, "", [], nil),
                          ("Quit Ashen", #selector(NSApplication.terminate(_:)), "q", .command, nil)])
        if Engine.packed != nil {
            for (n, (name, act)) in [("Check for Updates…", #selector(Room.lookNow)), ("Check by Itself", #selector(Room.lookDaily(_:))), ("Update Without Asking", #selector(Room.updateSilently(_:)))].enumerated() {
                let item = NSMenuItem(title: name, action: act, keyEquivalent: "")
                item.target = room
                if n > 0 { item.state = (n == 1 ? Update.isDaily : Update.isSilent) ? .on : .off }
                first.insertItem(item, at: 1+n)
            }
        }
        _ = add("File", [("Open…", #selector(Room.chooseFile), "o", .command, room), ("Library", #selector(Room.showDrawer), "l", [.command, .shift], room), ("Watch Another Folder…", #selector(Room.chooseFolder), "o", [.command, .shift], room), ("", nil, "", [], nil),
                         ("Keep as a New Take", #selector(Room.keep), "s", .command, room), ("Show in Finder", #selector(Room.finder), "r", .command, room), ("", nil, "", [], nil),
                         ("Close", #selector(NSWindow.performClose(_:)), "w", .command, nil)])
        _ = add("Edit", [("Undo", Selector(("undo:")), "z", .command, nil), ("Redo", Selector(("redo:")), "z", [.command, .shift], nil), ("", nil, "", [], nil), ("Cut", #selector(NSText.cut(_:)), "x", .command, nil), ("Copy", #selector(NSText.copy(_:)), "c", .command, nil),
                         ("Paste", #selector(NSText.paste(_:)), "v", .command, nil), ("Select All", #selector(NSText.selectAll(_:)), "a", .command, nil), ("", nil, "", [], nil),
                         ("Copy This Take", #selector(Room.copyPicture), "c", [.command, .shift], room), ("Copy the Line for Your Agent", #selector(Room.copyInvite), "", [], room)])
        _ = add("View", [("Go Live", #selector(Room.newest), "l", .command, room), ("Compare With the Take Before", #selector(Room.compare), "d", .command, room),
                         ("Change Things in the Picture", #selector(Room.adjust), "e", .command, room), ("Other Work", #selector(Room.showOthers), "", [], room), ("", nil, "", [], nil),
                         ("Play or Pause", #selector(Room.playPause), "p", .command, room), ("Sound On or Off", #selector(Room.mute), "", [], room), ("", nil, "", [], nil),
                         ("Closer", #selector(Room.closer), "+", .command, room), ("Farther", #selector(Room.farther), "-", .command, room), ("Whole Picture", #selector(Room.whole), "0", .command, room),
                         ("", nil, "", [], nil), ("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control], nil)])
        NSApp.windowsMenu = add("Window", [("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m", .command, nil), ("Zoom", #selector(NSWindow.performZoom(_:)), "", [], nil)])
        NSApp.mainMenu = bar
    }
}

/// Takes and notes on their way to the disk. The app ends after them, but a helper that hangs holds it only so long.
enum Writing {
    private static var count = 0, over: (() -> Void)?
    static var rests: () -> Void = {}                       // all of it is written, and the app stays
    private static let most = 120.0                          // seconds
    static var isGoing: Bool { count > 0 }
    static func begin() { count += 1 }
    static func end() { count -= 1; if isGoing { return }; if over == nil { rests() } else { finish() } }
    static func wait(_ done: @escaping () -> Void) {
        over = done
        DispatchQueue.main.asyncAfter(deadline: .now()+most, execute: finish)
    }
    private static func finish() { over?(); over = nil }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(App.quiet ? .accessory : .regular)
app.run()
