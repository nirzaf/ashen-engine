import SwiftUI

/// Everything that can be opened: what was made here, from the first take on, and the folders somebody opened.
final class Drawer: ObservableObject {
    /// One thing to open: a take, a movie or a picture, a scene that is still words, or a folder with some of these in it.
    struct Item: Identifiable, Equatable {
        enum Kind: String { case film = "Films", picture = "Pictures", scene = "Scenes", folder = "Folders" }
        var id: String, title: String, detail: String, kind: Kind, date: Date
        var front: Take?                               // what it looks like
        var words = ""                                 // by what else it is found
    }
    struct Part: Identifiable, Equatable { var id: String { title }; var title: String, items: [Item] }
    enum Place: Hashable { case made, others, folder(String) }

    @Published var words = "" { didSet { if words != oldValue { at = nil; sort() } } }
    @Published var place = Place.made { didSet { if place != oldValue { at = nil; within = []; sort(); fill() } } }
    @Published private(set) var within: [String] = []      // the way down from the folder that was opened
    @Published private(set) var parts: [Part] = []
    @Published private(set) var folders: [String] = []
    @Published private(set) var reading = false
    @Published var at: String?                         // the one the keys are on
    @Published var typing = false                      // the keyboard is for the search field
    var columns = 1
    let thumbs = Thumbs(260)
    var open: (Item) -> Void = { _ in }, choose: () -> Void = {}, close: () -> Void = {}

    private var works: [Work] = [], aside: [Work] = []
    private var known: [String: [Item]] = [:], whole: Set<String> = []          // what lies in a folder, and which are read to the end
    private let queue = DispatchQueue(label: "ashen.drawer", qos: .userInitiated)

    func set(_ works: [Work], _ aside: [Work]) { self.works = works; self.aside = aside; sort() }
    var hasOthers: Bool { !aside.isEmpty }

    /// Look at the folders again.
    func refresh() {
        let own = (Folder.at ?? Folder.watched).map { $0+"/films" }.flatMap { FileManager.default.fileExists(atPath: $0) ? $0 : nil }          // where films are kept beside the takes
        folders = Folder.opened.filter { $0 != own }+[own].compactMap { $0 }
        if case .folder(let f) = place, !folders.contains(f) { place = .made }
        whole = []; known = known.filter { one, _ in folders.contains { one == $0 || one.hasPrefix($0+"/") } }
        fill()
    }

    /// Show a folder, and keep it at hand from now on.
    func show(_ folder: String) {
        Folder.opened = [folder]+Folder.opened.filter { $0 != folder }
        words = ""
        refresh()
        within = []
        place = .folder(folder)
    }
    func forget(_ folder: String) { Folder.opened = Folder.opened.filter { $0 != folder }; refresh() }

    var here: String? { if case .folder(let f) = place { return within.last ?? f }; return nil }
    func enter(_ folder: String) {
        if case .folder = place {} else { return show(folder) }
        words = ""; at = nil; within.append(folder); sort(); fill()
    }
    func up() { at = nil; _ = within.popLast(); sort(); fill() }

    // What lies in the folders is read away from the main thread, and those that can be searched two deep.

    private var search = 0
    private func fill() {
        let first = here, want = Set([first].compactMap { $0 }+folders).filter { !whole.contains($0) }.sorted { a, b in a == first ? b != first : b != first && a < b }
        search += 1
        reading = !want.isEmpty
        guard reading else { return }
        let mine = search
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            func found(_ some: [String: (items: [Item], all: Bool)], last: Bool = false) -> Bool {          // whether somebody still wants it
                DispatchQueue.main.sync {
                    guard let self, self.search == mine else { return false }
                    for (folder, one) in some {
                        if one.all { self.whole.insert(folder) }
                        if one.all || one.items.count > self.known[folder]?.count ?? -1 { self.known[folder] = one.items }          // a list that is read again does not shrink meanwhile
                    }
                    if last { self.reading = false }
                    self.sort()
                    return true
                }
            }
            for folder in want {
                var all: [Item] = [], inside: [String: (items: [Item], all: Bool)] = [:], told = Date()
                guard Drawer.read(folder, { items, last in all = items; return found([folder: (items, last)]) }) else { return }
                for one in all where one.kind == .folder {
                    guard Drawer.read(one.id, { items, last in
                        inside[one.id] = (items, last)
                        guard told.timeIntervalSinceNow < -0.3 else { return true }
                        defer { inside = [:]; told = Date() }
                        return found(inside)
                    }) else { return }
                }
                guard inside.isEmpty || found(inside) else { return }
            }
            _ = found([:], last: true)
        }
    }

    static func title(_ path: String) -> String { Reader.plain((path as NSString).lastPathComponent) }

    /// What can be opened in one folder, the newest first and some at a time, for as long as somebody wants it.
    private static func read(_ folder: String, _ found: (_ soFar: [Item], _ last: Bool) -> Bool) -> Bool {
        var all: [Item] = []
        let names = Reader.list(folder).filter { $0 != "__pycache__" && $0 != "node_modules" }.map { ($0, Reader.stamp(folder+"/"+$0) ?? 0) }.sorted { $0.1 > $1.1 }.map(\.0)
        for from in stride(from: 0, to: max(1, names.count), by: 400) {
            let part = names[from..<min(names.count, from+400)]
            var out = [Item?](repeating: nil, count: part.count)
            out.withUnsafeMutableBufferPointer { room in
                #if compiler(>=5.10)
                nonisolated(unsafe) let room = room
                #endif
                DispatchQueue.concurrentPerform(iterations: room.count) { i in autoreleasepool { room[i] = item(folder+"/"+part[from+i]) } }
            }
            all += out.compactMap { $0 }
            guard found(all, from+400 >= names.count) else { return false }
        }
        return true
    }

    private static func item(_ path: String) -> Item? {
        guard let stamp = Reader.stamp(path) else { return nil }
        let date = Date(timeIntervalSince1970: stamp), kind = (path as NSString).pathExtension.lowercased(), name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        if Reader.movies.union(Reader.pictures).contains(kind) {
            guard let take = Reader.alone(path) else { return nil }
            return Item(id: path, title: Reader.plain(name), detail: take.isFilm ? length(take.seconds)+", "+Words.ago(date) : Words.ago(date), kind: take.isFilm ? .film : .picture, date: date, front: take)
        }
        if Reader.scenes.contains(kind) {
            guard Reader.isScene(path) else { return nil }
            return Item(id: path, title: Reader.plain(name), detail: Words.ago(date), kind: .scene, date: date)
        }
        var isFolder: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isFolder), isFolder.boolValue else { return nil }
        if let take = Library.read(path).first(where: { $0.path == path }) {          // a take or a film with a folder of its own
            return Item(id: path, title: take.name.map(Reader.plain) ?? take.called ?? Reader.plain(name), detail: Words.ago(take.date), kind: take.isFilm ? .film : .picture, date: take.date, front: take)
        }
        let inside = Reader.list(path).filter { !$0.hasSuffix(".notes.json") }
        func count(_ kinds: Set<String>) -> [String] { inside.filter { kinds.contains(($0 as NSString).pathExtension.lowercased()) } }
        let films = count(Reader.movies), pictures = count(Reader.pictures)
        let deeper = inside.contains { one in Reader.stamp(path+"/"+one+"/receipt.json") != nil || Reader.stamp(path+"/"+one+"/film.json") != nil }
        guard !films.isEmpty || !pictures.isEmpty || deeper || count(Reader.scenes).contains(where: { Reader.isScene(path+"/"+$0) }) else { return nil }
        let front = (films.isEmpty ? pictures : films).max { (Reader.stamp(path+"/"+$0) ?? 0) < (Reader.stamp(path+"/"+$1) ?? 0) }
        let says = [(films.count, "film"), (pictures.count, "picture")].filter { $0.0 > 0 }.map { "\($0.0) \($0.1)\($0.0 == 1 ? "" : "s")" }
        return Item(id: path, title: Reader.plain((path as NSString).lastPathComponent), detail: says.isEmpty ? Words.ago(date) : says.joined(separator: ", "), kind: .folder, date: date, front: front.flatMap { Reader.alone(path+"/"+$0) })
    }

    static func length(_ s: Double) -> String { let n = Int(exactly: s.rounded()) ?? 0; return "\(n/60):"+String(format: "%02d", n%60) }

    // What there is to see: one place, or whatever goes by the words from all of them.

    private static func item(_ work: Work, _ front: Take? = nil) -> Item {
        let take = front ?? work.front, n = work.takes.count
        return Item(id: take.path, title: work.title, detail: (n > 1 ? "\(n) takes, " : "")+Words.ago(take.date), kind: take.isFilm ? .film : .picture, date: take.date, front: take)
    }

    private var sorting: DispatchWorkItem?, wanted: UInt16?          // and the key that was pressed meanwhile

    /// Somebody does something else by now, so the key that waited is not for this.
    func forget() { wanted = nil }

    /// Away from the main thread, because a year of work is long. Only the newest answer counts.
    private func sort() {
        sorting?.cancel()
        let mine = DispatchWorkItem {}, (words, place, here, works, aside, known, was) = (words, place, here, works, aside, known, parts)          // only a mark that both threads may read
        sorting = mine
        queue.async { [weak self] in
            if mine.isCancelled { return }
            let parts = Drawer.parts(words, place, here, works, aside, known), same = parts == was
            DispatchQueue.main.async {
                guard let self, !mine.isCancelled else { return }
                self.sorting = nil
                if !same { self.parts = parts }
                if let key = self.wanted { self.wanted = nil; _ = self.press(key) }
            }
        }
    }
    private static func parts(_ words: String, _ place: Place, _ here: String?, _ works: [Work], _ aside: [Work], _ known: [String: [Item]]) -> [Part] {
        let asked = words.lowercased().split(whereSeparator: { " -_".contains($0) }).map(String.init), next: [Part]
        func fits(_ text: String) -> Bool { let text = text.lowercased(); return asked.allSatisfy(text.contains) }
        if !asked.isEmpty {
            var seen = Set<String>()
            let made = (works+aside).compactMap { work -> Item? in
                if fits(work.title) { return Drawer.item(work) }
                return work.takes.first { fits("\($0.name ?? "") \($0.called ?? "") \(($0.path as NSString).lastPathComponent)") }.map { Drawer.item(work, $0) }
            }
            let kept = known.sorted { $0.key < $1.key }.flatMap(\.value).filter { fits($0.title+" "+($0.id as NSString).lastPathComponent) }
            next = [Part(title: "In your folders", items: kept.filter { seen.insert($0.id).inserted }.sorted { $0.date > $1.date }), Part(title: "Made here", items: made.filter { seen.insert($0.id).inserted })]
        } else {
            switch place {
            case .made: next = Drawer.days(works.map { Drawer.item($0) })
            case .others: next = Drawer.days(aside.map { Drawer.item($0) })
            case .folder:
                let all = (here.flatMap { known[$0] } ?? []).sorted { $0.date > $1.date }
                next = [Item.Kind.film, .scene, .picture, .folder].map { kind in Part(title: kind.rawValue, items: all.filter { $0.kind == kind }) }
            }
        }
        return next.filter { !$0.items.isEmpty }
    }

    /// By the day, then by the month.
    private static func days(_ items: [Item]) -> [Part] {
        let cal = Calendar.current
        var out: [Part] = []
        for item in items.sorted(by: { $0.date > $1.date }) {
            let title = cal.isDateInToday(item.date) ? "Today" : cal.isDateInYesterday(item.date) ? "Yesterday" : item.date > Date().addingTimeInterval(-6*86400) ? "This week"
                : Words.date(item.date, cal.isDate(item.date, equalTo: Date(), toGranularity: .year) ? "MMMM" : "MMMM y")
            if out.last?.title == title { out[out.count-1].items.append(item) } else { out.append(Part(title: title, items: [item])) }
        }
        return out
    }

    // The keys: arrows go from one to the next, Return opens it, Escape goes back one step.

    func press(_ key: UInt16) -> Bool {
        if sorting != nil, [36, 76, 125, 126].contains(key) { wanted = key; return true }          // it is about what comes now
        let all = parts.flatMap(\.items)
        switch key {
        case 53: if !words.isEmpty { words = "" } else if !within.isEmpty { up() } else { close() }
        case 36, 76: if let one = all.first(where: { $0.id == at }) ?? (words.isEmpty ? nil : all.first) { open(one) } else { return false }
        case 125, 126: move(key == 125 ? columns : -columns, all)
        case 123 where at != nil || words.isEmpty, 124 where at != nil || words.isEmpty: move(key == 124 ? 1 : -1, all)
        default: return false
        }
        return true
    }
    private func move(_ by: Int, _ all: [Item]) {
        guard !all.isEmpty else { return }
        let i = all.firstIndex { $0.id == at }
        at = all[min(all.count-1, max(0, i.map { $0+by } ?? 0))].id
    }
}

struct DrawerView: View {
    @ObservedObject var drawer: Drawer
    @FocusState private var typing: Bool
    @Environment(\.accessibilityReduceTransparency) private var plain
    private static let tile: CGFloat = 176, gap: CGFloat = 16

    var body: some View {
        GeometryReader { room in
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 10) {
                    HStack(spacing: 7) {
                        Image(systemName: "magnifyingglass").font(.system(size: 12, weight: .medium)).foregroundStyle(.white.opacity(0.7)).accessibilityHidden(true)
                        TextField("Find a film by its name", text: $drawer.words).textFieldStyle(.plain).font(.system(size: 13)).focused($typing).tint(Ember.colour)
                            .accessibilityLabel("Find a film by its name")
                    }
                    .padding(.horizontal, 12).frame(height: 32).frame(maxWidth: 300).background(.white.opacity(0.1), in: Capsule())
                    Spacer(minLength: 0)
                    Button(action: drawer.choose) {
                        Text(room.size.width < 620 ? "Choose…" : "Choose a File or Folder…").font(.system(size: 13, weight: .semibold)).foregroundStyle(.black.opacity(0.88)).lineLimit(1).fixedSize()
                            .padding(.horizontal, 16).frame(height: 32).background(.white, in: Capsule())
                    }
                    .buttonStyle(.plain).help("A movie, a picture, a scene or a folder on this Mac")
                    Button(action: drawer.close) { Text("Done").font(.system(size: 13, weight: .medium)).padding(.horizontal, 14).frame(height: 32).contentShape(Capsule()) }
                        .buttonStyle(.plain).glass(Capsule())
                }
                .padding(.leading, 84).padding(.trailing, 12).padding(.top, 10)
                places.padding(.top, 14)
                grid(columns: max(1, Int((room.size.width-40+Self.gap)/(Self.tile+Self.gap))))
            }
        }
        .foregroundStyle(.white)
        .background { if plain { Color(white: 0.09) } else { Rectangle().fill(.ultraThickMaterial).overlay(Color.black.opacity(0.45)) } }
        .environment(\.colorScheme, .dark)
        .onAppear { DispatchQueue.main.async { typing = true } }
        .onChange(of: drawer.typing) { typing = $0 }
        .accessibilityElement(children: .contain).accessibilityLabel("Open").accessibilityAddTraits(.isModal)
    }

    private var places: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                chip("Made here", .made)
                ForEach(drawer.folders, id: \.self) { folder in
                    chip(Drawer.title(folder), .folder(folder), "folder").help((folder as NSString).abbreviatingWithTildeInPath)
                        .contextMenu {
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: folder)]) }
                            if Folder.opened.contains(folder) { Button("Take It Off This List") { drawer.forget(folder) } }
                        }
                }
                if drawer.hasOthers { chip("Other work", .others, "square.stack") }
            }
            .padding(.horizontal, 20)
        }
        .opacity(drawer.words.isEmpty ? 1 : 0.4)
    }
    private func chip(_ title: String, _ place: Drawer.Place, _ symbol: String? = nil) -> some View {
        let on = drawer.place == place && drawer.words.isEmpty
        return Button { drawer.words = ""; if drawer.place == place { while !drawer.within.isEmpty { drawer.up() } } else { drawer.place = place } } label: {
            HStack(spacing: 6) {
                if let symbol { Image(systemName: symbol).font(.system(size: 11, weight: .medium)) }
                Text(title).font(.system(size: 13, weight: on ? .semibold : .medium)).lineLimit(1)
            }
            .padding(.horizontal, 12).frame(height: 28).background(.white.opacity(on ? 0.22 : 0.07), in: Capsule()).contentShape(Capsule())
        }
        .buttonStyle(.plain).accessibilityAddTraits(on ? .isSelected : [])
    }

    private func grid(columns: Int) -> some View {
        ScrollViewReader { list in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 26) {
                    if let folder = drawer.within.last, drawer.words.isEmpty {
                        Button(action: drawer.up) {
                            HStack(spacing: 7) { Image(systemName: "chevron.left").font(.system(size: 13, weight: .semibold)); Text(Drawer.title(folder)).font(.system(size: 17, weight: .semibold)) }.contentShape(Rectangle())
                        }
                        .buttonStyle(.plain).accessibilityLabel("Back from \(Drawer.title(folder))")
                    }
                    ForEach(drawer.parts) { part in
                        VStack(alignment: .leading, spacing: 12) {
                            Text(part.title).font(.system(size: 13, weight: .semibold)).foregroundStyle(.white.opacity(0.72)).accessibilityAddTraits(.isHeader)
                            // Lazy rows, because a year of work is many pictures.
                            let rows = stride(from: 0, to: part.items.count, by: columns).map { Array(part.items[$0..<min(part.items.count, $0+columns)]) }
                            LazyVStack(alignment: .leading, spacing: 18) {
                                ForEach(rows, id: \.first!.id) { row in
                                    HStack(alignment: .top, spacing: Self.gap) {
                                        ForEach(row) { Tile(drawer: drawer, item: $0, on: drawer.at == $0.id) }
                                        ForEach(row.count..<max(row.count, columns), id: \.self) { _ in Color.clear.frame(maxWidth: .infinity, maxHeight: 1) }
                                    }
                                    .id(row.first!.id)
                                }
                            }
                        }
                    }
                    if drawer.parts.isEmpty {
                        Text(drawer.reading ? "Looking…" : drawer.words.isEmpty ? "There is nothing here that Ashen can open" : "Nothing goes by that name")
                            .font(.system(size: 13)).foregroundStyle(.white.opacity(0.72)).frame(maxWidth: .infinity).padding(.top, 60)
                    }
                }
                .padding(.horizontal, 20).padding(.top, 18).padding(.bottom, 30)
            }
            .onAppear { drawer.columns = columns }
            .onChange(of: columns) { drawer.columns = $0 }
            .onChange(of: drawer.at) { id in
                guard let id else { return }
                for part in drawer.parts { if let i = part.items.firstIndex(where: { $0.id == id }) { withAnimation(.easeOut(duration: 0.15)) { list.scrollTo(part.items[i/columns*columns].id) } } }
            }
        }
    }

    private struct Tile: View {
        let drawer: Drawer, item: Drawer.Item, on: Bool
        @State private var image: CGImage?
        @State private var over = false
        var body: some View {
            Button { drawer.open(item) } label: {
                VStack(alignment: .leading, spacing: 7) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 9, style: .continuous).fill(.white.opacity(0.07))
                        if let image { Image(decorative: image, scale: 2).resizable().aspectRatio(contentMode: .fit) }
                        else if item.kind == .scene { Image(systemName: "doc.text").font(.system(size: 26, weight: .light)).foregroundStyle(.white.opacity(0.7)) }
                    }
                    .aspectRatio(16/9, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    .overlay(alignment: .bottomLeading) { if item.kind == .folder { Image(systemName: "folder.fill").font(.system(size: 13)).padding(7).background(.black.opacity(0.55), in: Circle()).padding(6) } }
                    .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(.white.opacity(on ? 0.95 : over ? 0.5 : 0.1), lineWidth: on ? 2 : 1))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.title).font(.system(size: 13, weight: .medium)).lineLimit(1).truncationMode(.middle)
                        Text(item.detail).font(.system(size: 11)).foregroundStyle(.white.opacity(0.68)).lineLimit(1).monospacedDigit()
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain).frame(maxWidth: .infinity)
            .onHover { over = $0 }
            .help(item.title)
            .contextMenu { Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: item.front.map { $0.path == item.id ? $0.media : item.id } ?? item.id)]) } }
            .accessibilityLabel("\(item.title), \(item.detail)\(item.kind == .folder ? ", folder" : item.kind == .scene ? ", scene" : "")")
            .onAppear {
                guard image == nil, let take = item.front else { return }
                if let ready = drawer.thumbs.ready(take) { image = ready } else { drawer.thumbs.want(take) { image = $0 } }
            }
            .onDisappear { if image == nil, let take = item.front { drawer.thumbs.drop(take) } }
        }
    }
}
