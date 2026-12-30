import Foundation

/// What the app says, the way a person would.
enum Words {
    static func ago(_ date: Date) -> String {
        let s = -date.timeIntervalSinceNow, cal = Calendar.current
        if s < 50 { return "just now" }
        if s < 3570 { let m = max(1, Int((s/60).rounded())); return m == 1 ? "a minute ago" : "\(m) minutes ago" }
        if cal.isDateInToday(date) { return "today at \(Words.date(date, "jmm"))" }
        if cal.isDateInYesterday(date) { return "yesterday at \(Words.date(date, "jmm"))" }
        return Words.date(date, s < 6*86400 ? "EEEE jmm" : cal.isDate(date, equalTo: Date(), toGranularity: .year) ? "d MMMM" : "d MMMM y")
    }

    private static let shapes = Dictionary(uniqueKeysWithValues: ["jmm", "EEEE jmm", "EEEE", "d MMMM", "d MMMM y", "MMMM", "MMMM y"].map { shape in
        let f = DateFormatter()                          // each takes long to make, and a library has thousands of dates
        f.setLocalizedDateFormatFromTemplate(shape)
        return (shape, f)
    })
    static func date(_ date: Date, _ shape: String) -> String { shapes[shape]!.string(from: date) }

    static func left(_ s: Double) -> String {
        switch s {
        case ..<4: return "almost done"
        case ..<10: return "a few seconds left"
        case ..<55: return "about \(Int((s/5).rounded())*5) seconds left"
        case ..<90: return "about a minute left"
        case ..<3300: return "about \(Int((s/60).rounded())) minutes left"
        default: let h = Int(exactly: (s/3600).rounded()) ?? 0; return h <= 1 ? "about an hour left" : "about \(h) hours left"
        }
    }

    /// One line for everything that runs.
    static func status(_ runs: [Running], _ films: [Drawing], _ seen: String?) -> String? {
        let now = Date().timeIntervalSince1970
        var lines: [String] = []
        for film in films {
            switch film.doing {
            case "waiting": lines.append("\(film.title) waits for another film")
            case "joining": lines.append("Putting \(film.title) together")
            case "watching": lines.append("Watching \(film.title) through")
            case "making copies": lines.append("Making copies of \(film.title) to share")
            default:
                var line = "Drawing \(film.title)"
                let keys = Set(runs.filter { $0.folder == film.folder }.compactMap(\.piece))
                let at = film.parts.first { $0.key == seen && keys.contains($0.key) } ?? film.parts.first { keys.contains($0.key) } ?? film.parts.first { !$0.done }
                if let at, film.shots.count > 1, let n = film.shots.firstIndex(of: at.shot) { line += ", shot \(n+1) of \(film.shots.count)" }
                if let left = film.left { line += ", "+Words.left(left-(now-film.noted)) }
                lines.append(line)
            }
        }
        for run in runs where run.doing != "piece" {
            let name = run.name.map(Reader.plain)
            switch run.doing {
            case "waiting": lines.append((name ?? "A film")+" waits for another film")
            case "sound": lines.append("Adding sound"+(name.map { " to \($0)" } ?? ""))
            case "sculpt": lines.append("Shaping "+(name ?? "something new"))
            case "bring": lines.append("Bringing "+(name ?? "a picture")+" to life")
            case "watch": lines.append("Watching "+(name ?? "a film")+" through")
            case "board": lines.append("Drawing a storyboard"+(name.map { " of \($0)" } ?? ""))
            case "preview": lines.append("Drawing "+(name ?? "a picture"))
            default: lines.append("Drawing "+(name ?? "a film")+(run.left.map { ", "+Words.left($0-(now-run.pictured)) } ?? ""))
            }
        }
        guard let first = lines.first else { return nil }
        return lines.count == 1 ? first : "\(first), and \(lines.count-1) more"
    }

    /// The line an agent gets when someone points at a picture.
    static func note(_ says: String, _ take: Take, _ spot: CGPoint, at: Double?, drawn: Bool = false, old: Bool = false, thing: String? = nil) -> String {
        let x = Int((spot.x*Double(take.width)).rounded()), y = Int((spot.y*Double(take.height)).rounded())
        let when = at.map { String(format: ", %.2f seconds in", $0) } ?? ""
        return "About \(drawn ? "\(take.path) while it was being drawn" : old ? "\(take.media) as it was before it was drawn again" : take.media)\(when), at the spot \(Int((spot.x*100).rounded()))% from the left and \(Int((spot.y*100).rounded()))% from the top (pixel \(x), \(y) of \(take.width)x\(take.height))\(thing.map { ", on \($0)" } ?? ""): \(says)"
    }

    static func invite(_ folder: String?) -> String {
        guard let folder else { return "Set up Ashen from github.com/embwl0x/ashen-engine. Read AGENTS.md there, then make me a picture." }
        return "Use the Ashen engine in \((folder as NSString).abbreviatingWithTildeInPath). Read AGENTS.md there, then make me a picture."
    }
}
