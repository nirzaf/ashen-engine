import Foundation

/// Words for the agent that are not sent yet, with everything they are about. A note has all of that from its first word on:
/// nothing that happens later changes it, and what is sent is what it holds. It is gone when it lies on the disk for the
/// agent or was taken back with Escape. Until then it waits where it was written, also when the app has ended meanwhile.
struct Note: Codable {
    var says = "" { didSet { keep() } }
    var id = UUID().uuidString
    var take: Take, home: String                       // home: the Ashen whose agent it is for
    var spot: CGPoint, at: Double?
    var thing: String?, title: String?, view: Viewpoint?, hand: Data?          // from the bench

    init(_ take: Take, _ spot: CGPoint = CGPoint(x: 0.5, y: 0.5), at: Double? = nil) {
        self.take = take; self.spot = spot; self.at = at
        let shown = take.path.range(of: "/takes/.live/past/").map { String(take.path[..<$0.lowerBound]) }          // by an agent, about its own work, wherever that is
        home = shown.flatMap { Folder.isEngine($0) ? $0 : nil } ?? Folder.watched ?? ""
    }

    var isEmpty: Bool { says.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    /// It was pointed at while it was being drawn. Then the frame is kept.
    var isDrawn: Bool { take.media.isEmpty }
    var frame: String { file("-frame") }
    /// What the window showed, with a ring round the spot.
    var seen: String { file("") }
    private func file(_ end: String) -> String { Library.cache.appendingPathComponent("note-\(id)\(end).jpg").path }

    /// Whether another film or picture lies there by now. The ones that were only looked at are never drawn again.
    var isOld: Bool { !isDrawn && !take.isLook && !take.isCheck && Reader.stamp(take.media).map { abs($0-take.date.timeIntervalSince1970) > 0.001 } == true }

    private static var all: [String: Note] = UserDefaults.standard.data(forKey: "unsent").flatMap { try? PropertyListDecoder().decode([String: Note].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(all.isEmpty ? nil : try? PropertyListEncoder().encode(all), forKey: "unsent") }
    }
    /// The one about a take, when none of that is on its way.
    static func of(_ path: String) -> Note? { all.values.first { $0.take.path == path && !going.contains($0.id) } }
    static var going: Set<String> = []
    func keep() { if !isEmpty { Note.all[id] = self } else if Note.all[id] != nil { forget() } }
    func forget() { Note.all[id] = nil }
}
