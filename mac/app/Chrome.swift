import SwiftUI

/// What floats over the picture. The room fills it in, and these only draw it.
final class Looks: ObservableObject {
    @Published var title = ""
    @Published var when = ""
    @Published var status: String?
    @Published var waiting = false                    // something new came while looking at something else
    @Published var live = true                        // the stage goes along with what the agent does
    @Published var edited: String?                    // the file it is changing between two pictures
    @Published var bright = false                     // the controls are there
    @Published var sharpening = false
    @Published var film = false
    @Published var playing = false
    @Published var stands = false                     // the film on stage is there, and whether it plays is settled
    @Published var asking = false                     // somebody is writing about a spot in the picture
    @Published var muted = true
    @Published var comparing = false
    @Published var canCompare = false
    @Published var still = false                      // a take is on stage, so there is something to change
    @Published var bench: Bench?
    @Published var hover: (String, String)?
    @Published var found: Found?
    @Published var said: String?                      // a word that goes away again
    @Published var making: String?                    // the scene that gets its first picture
    @Published var sent: Sent?                        // what became of the note for the agent
    @Published var folder: String?
    @Published var copied = false
    @Published var offer: Offer?                      // the one thing worth doing next
    @Published var settling = false                   // the engine is being put in its place
    @Published var trouble: String?
    @Published var note: Note?                        // about what is on stage
    @Published var why: String?                       // what the person should know about it: it was not sent, or the film is another one by now
    var write: (String) -> Void = { _ in }, typing: () -> Void = {}
    var words: Binding<String> { Binding(get: { [weak self] in self?.note?.says ?? "" }, set: { [weak self] in self?.write($0) }) }

    var play: () -> Void = {}, mute: () -> Void = {}, compare: () -> Void = {}, newest: () -> Void = {}
    var change: () -> Void = {}, keep: () -> Void = {}, undo: () -> Void = {}, redo: () -> Void = {}
    @Published var step: Step?                        // the update, while it has something to say
    @Published var release: Update.Newest?

    @Published var here: [Engine.Here] = []           // an Ashen this Mac has already, the one to use first
    @Published var looking = false

    var accept: () -> Void = {}, settle: () -> Void = {}, adopt: () -> Void = {}
    var update: () -> Void = {}, later: () -> Void = {}, hush: () -> Void = {}, again: () -> Void = {}
    var choose: () -> Void = {}, open: () -> Void = {}, browse: () -> Void = {}, copy: () -> Void = {}, send: () -> Void = {}, drop: () -> Void = {}
}

/// A note on its way. While nobody has taken it, it can be pasted.
enum Sent: String {
    case off = "Sent"
    case here = "Your agent has it"
    case waits = "No agent has it yet. Copy the line"
}

/// What the status line suggests when nothing is being drawn.
enum Offer: String {
    case ask = "Now ask your agent. Copy the line"
    case wait = "Ashen updates when this is drawn"
    case renew = "Update and Use It"
    case use = "Use the engine in this folder"
}

extension View {
    /// Liquid Glass where the system has it, and its older cousin where it does not.
    @ViewBuilder func glass(_ shape: some Shape) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26, *) { glassEffect(.regular, in: shape) } else { old(shape) }
        #else
        old(shape)
        #endif
    }
    private func old(_ shape: some Shape) -> some View {
        background(.ultraThinMaterial, in: shape).overlay(shape.stroke(.white.opacity(0.12), lineWidth: 0.5))
    }
}

/// What is on stage, or what the pointer is on in the strip.
struct Name: View {
    @ObservedObject var face: Looks
    private var title: some View { Text(face.hover?.0 ?? face.title).font(.system(size: 22, weight: .semibold)).tracking(-0.25) }
    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                title
                Text(face.hover?.1 ?? face.when).font(.system(size: 13, weight: .medium)).foregroundStyle(.white.opacity(0.72)).monospacedDigit()
            }
            title.frame(minWidth: 90, idealWidth: 90, maxWidth: .infinity, alignment: .leading)
            Color.clear.frame(width: 1)
        }
        .foregroundStyle(.white)
        .shadow(color: .black.opacity(0.35), radius: 8)
        .lineLimit(1)
        .frame(height: 34)
    }
}

/// Live, or the way back to it. While live it says what the agent does.
struct Status: View {
    @ObservedObject var face: Looks
    private var does: String? { face.status ?? face.edited.map { "Changing \($0)" } }
    var body: some View {
        let sent = face.sent == .waits && !face.bright ? nil : face.sent?.rawValue        // it stays, but out of the way
        let aside = face.said ?? face.making ?? sent ?? (face.sharpening ? "Drawing this closer…" : face.offer == .wait || face.live && does == nil ? face.offer?.rawValue : nil)
        HStack(spacing: 8) {
            if let aside {
                Button(action: { if face.said == nil, face.making == nil, sent != nil || !face.sharpening { face.accept() } }) { Text(aside).capsule() }
                    .buttonStyle(.plain).glass(Capsule()).transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
            if does != nil || face.waiting {
                Button(action: face.newest) {
                    HStack(spacing: 9) {
                        Ember(alive: does != nil || face.waiting)
                        if face.live {
                            Text("Live").fontWeight(.semibold)
                            if let does { Text(does).foregroundStyle(.white.opacity(0.78)).contentTransition(.opacity) }
                        } else {
                            Text(face.waiting ? "Go live, there is something new" : "Go live").fontWeight(.semibold)
                        }
                    }
                    .capsule()
                }
                .buttonStyle(.plain).glass(Capsule())
                .help(face.live ? "You see what your agent makes as it makes it" : "Go along with your agent again")
                .transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
        }
        .foregroundStyle(.white)
        .animation(.spring(response: 0.45, dampingFraction: 0.82), value: aside == nil)
        .animation(.easeInOut(duration: 0.3), value: does)
        .animation(.easeInOut(duration: 0.3), value: face.live)
        .animation(.easeInOut(duration: 0.3), value: face.bright)
        .frame(minHeight: 34)
        .fixedSize()
    }
}

private extension View {
    func capsule() -> some View {
        font(.system(size: 13, weight: .medium)).monospacedDigit().lineLimit(1).padding(.horizontal, 16).frame(height: 34).contentShape(Capsule())
    }
}

/// The one spot of colour: it glows while something is being drawn.
struct Ember: View {
    static let colour = Color(red: 1, green: 0.7, blue: 0.38)
    var alive: Bool
    var body: some View {
        Circle().fill(Ember.colour).frame(width: 7, height: 7)
            .shadow(color: Color(red: 1, green: 0.55, blue: 0.2).opacity(alive ? 0.9 : 0), radius: 5)
    }
}

/// The three places a picture comes from: what the agent does now, what was made before, and the rest of the Mac.
/// It stays while everything else goes away, so nobody has to know that it is there.
struct Bar: View {
    @ObservedObject var face: Looks
    var body: some View {
        ViewThatFits(in: .horizontal) { row(words: true); row(words: false) }.frame(maxWidth: .infinity, alignment: .leading)
    }
    private func row(words: Bool) -> some View {
        HStack(spacing: 2) {
            place("Live", "See what your agent makes as it makes it", on: face.live, words, face.newest) { Ember(alive: face.status != nil || face.waiting) }
            place("Library", "Every film, picture and scene made here", words, face.browse) { Image(systemName: "square.grid.2x2").font(.system(size: 11.5, weight: .semibold)) }
            place("Open…", "A film, a picture, a scene or a folder on this Mac", words, face.open) { Image(systemName: "folder").font(.system(size: 11.5, weight: .semibold)) }
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 3).frame(height: 32).glass(Capsule())
        .fixedSize()
    }
    private func place(_ name: String, _ help: String, on: Bool = false, _ words: Bool, _ act: @escaping () -> Void, @ViewBuilder _ sign: () -> some View) -> some View {
        Button(action: act) {
            HStack(spacing: 6) { sign(); if words { Text(name).font(.system(size: 13, weight: on ? .semibold : .medium)) } }
                .padding(.horizontal, 11).frame(height: 26).background(.white.opacity(on ? 0.16 : 0), in: Capsule()).contentShape(Capsule())
        }
        .buttonStyle(.plain).help(help).accessibilityLabel(name).accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// A film that stands still says how it goes on. This stays while everything else goes away.
struct Play: View {
    @ObservedObject var face: Looks
    private var there: Bool { face.film && face.stands && !face.playing && !face.asking && face.found == nil && face.bench == nil && face.step == nil }
    var body: some View {
        ZStack {
            if there {
                Button(action: face.play) {
                    Image(systemName: "play.fill").font(.system(size: 24, weight: .semibold)).offset(x: 2).foregroundStyle(.white).frame(width: 64, height: 64).contentShape(Circle())
                }
                .buttonStyle(.plain).glass(Circle()).help("Play (Space)").accessibilityLabel("Play")
                .transition(.opacity.combined(with: .scale(scale: 0.9)))
            }
        }
        .frame(width: 64, height: 64)
        .animation(.easeOut(duration: 0.18), value: there)
    }
}

struct Actions: View {
    @ObservedObject var face: Looks
    var body: some View {
        ViewThatFits(in: .horizontal) { ForEach(Room.allCases, id: \.self, content: row) }
            .frame(maxWidth: .infinity, alignment: .trailing)
            .animation(.easeInOut(duration: 0.2), value: face.bench == nil)
    }
    /// What has words when there is room, what has a sign when there is less, and signs close together.
    enum Room: CaseIterable { case words, fewer, signs, close }
    private func row(_ room: Room) -> some View {
        HStack(spacing: room == .close ? 5 : 8) {
            if let bench = face.bench { Hand(face: face, bench: bench, room: room) }
            take(room)
        }
        .environment(\.close, room == .close)
        .fixedSize()
    }
    private func take(_ room: Room) -> some View {
        HStack(spacing: 2) {
            if face.film {
                mark(face.playing ? "pause.fill" : "play.fill", face.playing ? "Pause" : "Play", face.play)
                mark(face.muted ? "speaker.slash.fill" : "speaker.wave.2.fill", face.muted ? "Turn the sound on" : "Turn the sound off", face.mute)
            }
            if face.canCompare, face.bench == nil {
                mark(face.comparing ? "xmark" : "square.split.2x1", face.comparing ? "Stop comparing" : "Compare with the take before", face.compare)
            }
            if face.still {
                if face.bench == nil { mark("slider.horizontal.3", "Change things in this picture", face.change) } else {
                    if room == .words || room == .fewer {
                        Button(action: face.change) { Text("Done").font(.system(size: 13, weight: .medium)).padding(.horizontal, 12).frame(height: 28).contentShape(Rectangle()) }
                            .buttonStyle(.plain).help("Leave the bench. The take is as it was")
                    } else { mark("xmark", "Done", face.change) }
                }
            }
        }
        .padding(.horizontal, room == .close ? 2 : 4).frame(height: 32)
        .glass(Capsule())
        .opacity(face.film || face.canCompare || face.still ? 1 : 0)
    }
}

private struct Close: EnvironmentKey { static let defaultValue = false }
private extension EnvironmentValues { var close: Bool { get { self[Close.self] } set { self[Close.self] = newValue } } }

private struct Mark: View {
    let symbol: String, words: String, act: () -> Void
    @Environment(\.close) private var close
    var body: some View {
        Button(action: act) {
            Image(systemName: symbol).font(.system(size: 12.5, weight: .semibold)).frame(width: close ? 26 : 32, height: 28).contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(words).accessibilityLabel(words)
    }
}
private func mark(_ symbol: String, _ words: String, _ act: @escaping () -> Void) -> some View { Mark(symbol: symbol, words: words, act: act) }

/// What a hand did on the bench: one step back, one forward, and a new take of it.
private struct Hand: View {
    @ObservedObject var face: Looks
    @ObservedObject var bench: Bench
    let room: Actions.Room
    private var side: CGFloat { room == .close ? 2 : 4 }
    var body: some View {
        if bench.view != nil {
            if room == .words {
                Button(action: bench.ownCamera) { Text("Back to the Film’s Camera").font(.system(size: 13, weight: .medium)).padding(.horizontal, 14).frame(height: 32).contentShape(Capsule()) }
                    .buttonStyle(.plain).glass(Capsule())
            } else { mark("video", "Back to the Film’s Camera", bench.ownCamera).padding(.horizontal, side).frame(height: 32).glass(Capsule()) }
        }
        HStack(spacing: 2) {
            mark("arrow.uturn.backward", "Undo", face.undo).disabled(!bench.canUndo).opacity(bench.canUndo ? 1 : 0.4)
            mark("arrow.uturn.forward", "Redo", face.redo).disabled(!bench.canRedo).opacity(bench.canRedo ? 1 : 0.4)
        }
        .padding(.horizontal, side).frame(height: 32).glass(Capsule())
        if bench.canKeep || bench.keeping {
            let words = room == .words || room == .fewer
            Button(action: face.keep) {
                HStack(spacing: 7) {
                    if bench.keeping { ProgressView().controlSize(.small).environment(\.colorScheme, .light) }
                    else if !words { Image(systemName: "checkmark").font(.system(size: 12.5, weight: .bold)) }
                    if words { Text(bench.keeping ? "Keeping…" : "Keep").font(.system(size: 13, weight: .semibold)) }
                }
                .foregroundStyle(.black.opacity(0.88))
                .padding(.horizontal, words ? 16 : 8).frame(height: 32).background(.white, in: Capsule())
            }
            .accessibilityLabel(bench.keeping ? "Keeping" : "Keep")
            .buttonStyle(.plain).disabled(bench.keeping).help("Make a new take of it. The one you have stays")
        }
    }
}

/// What Ashen found at this second of a film.
struct Bubble: View {
    @ObservedObject var face: Looks
    var body: some View {
        ZStack {
            if let f = face.found {
                VStack(alignment: .leading, spacing: 5) {
                    Text(f.what).font(.system(size: 13, weight: .semibold))
                    if !f.fix.isEmpty { Text(f.fix).font(.system(size: 13)).foregroundStyle(.white.opacity(0.78)) }
                }
                .foregroundStyle(.white)
                .fixedSize(horizontal: false, vertical: true)
                .frame(width: 330, alignment: .leading)
                .padding(.horizontal, 18).padding(.vertical, 14)
                .glass(RoundedRectangle(cornerRadius: 20, style: .continuous))
                .transition(.opacity.combined(with: .scale(scale: 0.97, anchor: .bottom)))
            }
        }
        .animation(.spring(response: 0.32, dampingFraction: 0.8), value: face.found)
        .fixedSize()
    }
}

struct Pointed: View {
    @ObservedObject var face: Looks
    @FocusState private var typing: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                TextField("Tell your agent what to change here", text: face.words)
                    .textFieldStyle(.plain).font(.system(size: 13)).focused($typing).frame(width: 250)
                    .onSubmit(face.send).onExitCommand(perform: face.drop)
                Send(text: face.words.wrappedValue, act: face.send)
            }
            .frame(height: 36)
            if let why = face.why { Text(why).font(.system(size: 12)).foregroundStyle(.white.opacity(0.78)).fixedSize(horizontal: false, vertical: true).frame(width: 250, alignment: .leading).padding(.bottom, 10) }
        }
        .padding(.leading, 16).padding(.trailing, 6)
        .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .onAppear { DispatchQueue.main.async { typing = true; DispatchQueue.main.async(execute: face.typing) } }
    }
}

struct Send: View {
    let text: String, act: () -> Void
    private var empty: Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var body: some View {
        Button(action: act) {
            Image(systemName: "arrow.up").font(.system(size: 11, weight: .bold)).foregroundStyle(.black.opacity(0.85))
                .frame(width: 24, height: 24).background(.white.opacity(empty ? 0.3 : 0.95), in: Circle())
        }
        .buttonStyle(.plain).disabled(empty).accessibilityLabel("Send to your agent")
    }
}

/// Before the first take.
struct Welcome: View {
    @ObservedObject var face: Looks
    var body: some View {
        GeometryReader { room in
            let size = min(46, max(26, room.size.height*0.045)), short = room.size.height < 460
            ZStack(alignment: .bottomLeading) {
                if let image = Bundle.main.image(forResource: "Welcome") {
                    Image(nsImage: image).resizable().aspectRatio(contentMode: .fill)
                        .frame(width: room.size.width, height: room.size.height).clipped()
                }
                LinearGradient(stops: [.init(color: .black.opacity(0.66), location: 0), .init(color: .black.opacity(0.4), location: 0.42), .init(color: .clear, location: 0.72)], startPoint: .bottom, endPoint: .top)
                if short { Color.black.opacity(0.3) }            // the words reach up to the sun
                ViewThatFits(in: .vertical) { words(size); ScrollView(showsIndicators: false) { words(size) } }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                    .padding(.leading, max(36, room.size.width*0.055)).padding(.bottom, short ? 20 : max(36, room.size.height*0.09)).padding(.trailing, 30)
                    .padding(.top, 52)                   // the bar stands above them
            }
        }
        .ignoresSafeArea()
        .disabled(face.step != nil)                      // Return is for the card in front
    }

    private func words(_ size: Double) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            if Engine.packed != nil, face.folder == nil || face.settling { setup(size) } else { ask(size) }
        }
        .foregroundStyle(.white)
    }

    private func short(_ folder: String) -> String { (folder as NSString).abbreviatingWithTildeInPath }
    private func takes(_ n: Int) -> String { n == 1 ? "one take" : "\(n) takes" }

    /// The app brought the engine along. One button puts it down and draws the first film, or brings the Ashen that is here up to date.
    @ViewBuilder private func setup(_ size: Double) -> some View {
        let old = face.settling ? nil : face.here.first, new = old.map { Engine.isCurrent($0.folder) } ?? false
        Text(old == nil ? "Watch your agent\nmake pictures and films." : "Your Ashen is\nalready on this Mac.").font(.system(size: size, weight: .semibold)).tracking(-0.4).lineSpacing(1)
        Text(face.trouble ?? old.map { "It is in \(short($0.folder))\($0.takes > 0 ? " and has \(takes($0.takes))" : ""). One click \(new ? "shows" : "brings it up to date and shows") here what your agent makes with it. Your takes and your own files stay." }
             ?? "Ashen puts its film engine in a folder called Ashen in your home folder and draws a first film. Nothing else to install.")
            .font(.system(size: max(14, size*0.44))).foregroundStyle(.white.opacity(0.82)).fixedSize(horizontal: false, vertical: true).frame(maxWidth: max(400, size*13), alignment: .leading).padding(.top, 12)
        Button(action: old == nil ? face.settle : face.adopt) {
            HStack(spacing: 9) {
                if face.settling || face.looking { ProgressView().controlSize(.small).environment(\.colorScheme, .light) }
                Text(face.looking ? "Looking for your Ashen…" : old != nil ? new ? "Use It" : "Update and Use It" : !face.settling ? "Set Up Ashen" : face.folder == nil ? "Setting up…" : "Drawing your first film…").font(.system(size: 15, weight: .semibold)).foregroundStyle(.black.opacity(0.88))
            }
            .padding(.horizontal, 24).frame(height: 44).background(.white, in: Capsule())
        }
        .buttonStyle(.plain).keyboardShortcut(.defaultAction).disabled(face.looking).padding(.top, 26)
        VStack(alignment: .leading, spacing: 9) {
            if old != nil {
                ForEach(face.here.dropFirst().prefix(3), id: \.folder) { one in
                    Button("Take the one in \(short(one.folder)) instead\(one.takes > 0 ? ", with \(takes(one.takes))" : "")") { face.here = [one]+face.here.filter { $0 != one } }
                }
                Button("Start with a new one in \(short(Engine.free))", action: face.settle)
            }
            Button(old == nil ? "Or choose an Ashen folder you already have" : "Choose another folder", action: face.choose)
        }
        .buttonStyle(.plain).font(.system(size: 13)).foregroundStyle(.white.opacity(0.7)).padding(.top, 18).padding(.leading, 2).opacity(face.settling || face.looking ? 0 : 1).disabled(face.settling || face.looking)
    }

    @ViewBuilder private func ask(_ size: Double) -> some View {
        Text("Nothing here yet.\nAsk your agent for a picture.").font(.system(size: size, weight: .semibold)).tracking(-0.4).lineSpacing(1)
        Text("Give it this line. What it makes appears here while it is being drawn.")
            .font(.system(size: max(14, size*0.44))).foregroundStyle(.white.opacity(0.82)).padding(.top, 12)
        HStack(spacing: 12) {
            Text(Words.invite(face.folder)).font(.system(size: 13)).lineLimit(3).fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled).frame(maxWidth: 400, alignment: .leading)
            Button {
                face.copy(); face.copied = true
                DispatchQueue.main.asyncAfter(deadline: .now()+2) { face.copied = false }
            } label: {
                Text(face.copied ? "Copied" : "Copy").font(.system(size: 13, weight: .semibold)).foregroundStyle(.black.opacity(0.88))
                    .frame(width: 72, height: 32).background(.white, in: Capsule())
            }
            .buttonStyle(.plain)
        }
        .padding(.leading, 20).padding(.trailing, 12).padding(.vertical, 12)
        .glass(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .padding(.top, 26)
        Button(face.folder == nil ? "Or choose an Ashen folder you already have" : "Watch another Ashen folder", action: face.choose)
            .buttonStyle(.plain).font(.system(size: 13)).foregroundStyle(.white.opacity(0.7)).padding(.top, 18).padding(.leading, 2)
    }
}
