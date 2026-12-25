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
    @Published var muted = true
    @Published var comparing = false
    @Published var canCompare = false
    @Published var hover: (String, String)?
    @Published var found: Found?
    @Published var said: String?                      // a word that goes away again
    @Published var folder: String?
    @Published var copied = false
    @Published var offer: Offer?                      // the one thing worth doing next
    @Published var settling = false                   // the engine is being put in its place
    @Published var trouble: String?
    @Published var note = ""

    var play: () -> Void = {}, mute: () -> Void = {}, compare: () -> Void = {}, newest: () -> Void = {}
    @Published var step: Step?                        // the update, while it has something to say
    @Published var release: Update.Newest?

    @Published var here: [Engine.Here] = []           // an Ashen this Mac has already, the one to use first
    @Published var looking = false

    var accept: () -> Void = {}, settle: () -> Void = {}, adopt: () -> Void = {}
    var update: () -> Void = {}, later: () -> Void = {}, hush: () -> Void = {}, again: () -> Void = {}
    var choose: () -> Void = {}, copy: () -> Void = {}, send: () -> Void = {}, drop: () -> Void = {}
}

/// What the status line suggests when nothing is being drawn.
enum Offer: String {
    case ask = "Now ask your agent. Copy the line"
    case wait = "Ashen updates when this is drawn"
    case renew = "Update and Use It"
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
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(face.hover?.0 ?? face.title).font(.system(size: 22, weight: .semibold)).tracking(-0.25)
            Text(face.hover?.1 ?? face.when).font(.system(size: 13, weight: .medium)).foregroundStyle(.white.opacity(0.72)).monospacedDigit()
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
        let aside = face.said ?? (face.sharpening ? "Drawing this closer…" : face.offer == .wait || face.live && does == nil ? face.offer?.rawValue : nil)
        HStack(spacing: 8) {
            if let aside {
                Button(action: { if face.said == nil, !face.sharpening { face.accept() } }) { Text(aside).capsule() }
                    .buttonStyle(.plain).glass(Capsule()).transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
            if face.bright || does != nil || face.waiting {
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

struct Actions: View {
    @ObservedObject var face: Looks
    var body: some View {
        HStack(spacing: 2) {
            if face.film {
                mark(face.playing ? "pause.fill" : "play.fill", face.playing ? "Pause" : "Play", face.play)
                mark(face.muted ? "speaker.slash.fill" : "speaker.wave.2.fill", face.muted ? "Turn the sound on" : "Turn the sound off", face.mute)
            }
            if face.canCompare {
                mark(face.comparing ? "xmark" : "square.split.2x1", face.comparing ? "Stop comparing" : "Compare with the take before", face.compare)
            }
        }
        .padding(.horizontal, 4).frame(height: 32)
        .glass(Capsule())
        .opacity(face.film || face.canCompare ? 1 : 0)
    }
    private func mark(_ symbol: String, _ words: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            Image(systemName: symbol).font(.system(size: 12.5, weight: .semibold)).frame(width: 32, height: 28).contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(words).accessibilityLabel(words)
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
        HStack(spacing: 8) {
            TextField("Tell your agent what to change here", text: $face.note)
                .textFieldStyle(.plain).font(.system(size: 13)).focused($typing).frame(width: 250)
                .onSubmit(face.send).onExitCommand(perform: face.drop)
            Button(action: face.send) {
                Image(systemName: "arrow.up").font(.system(size: 11, weight: .bold)).foregroundStyle(.black.opacity(0.85))
                    .frame(width: 24, height: 24).background(.white.opacity(face.note.isEmpty ? 0.3 : 0.95), in: Circle())
            }
            .buttonStyle(.plain).disabled(face.note.isEmpty).accessibilityLabel("Send to your agent")
        }
        .padding(.leading, 16).padding(.trailing, 6).frame(height: 36)
        .glass(Capsule())
        .onAppear { DispatchQueue.main.async { typing = true } }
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
                VStack(alignment: .leading, spacing: 0) {
                    if Engine.packed != nil, face.folder == nil || face.settling { setup(size) } else { ask(size) }
                }
                .foregroundStyle(.white)
                .padding(.leading, max(36, room.size.width*0.055)).padding(.bottom, max(36, room.size.height*0.09)).padding(.trailing, 30)
            }
        }
        .ignoresSafeArea()
        .disabled(face.step != nil)                      // Return is for the card in front
    }

    private func short(_ folder: String) -> String { (folder as NSString).abbreviatingWithTildeInPath }
    private func takes(_ n: Int) -> String { n == 1 ? "one take" : "\(n) takes" }

    /// The app brought the engine along. One button puts it down and draws the first film, or brings the Ashen that is here up to date.
    @ViewBuilder private func setup(_ size: Double) -> some View {
        let old = face.settling ? nil : face.here.first
        Text(old == nil ? "Watch your agent\nmake pictures and films." : "Your Ashen is\nalready on this Mac.").font(.system(size: size, weight: .semibold)).tracking(-0.4).lineSpacing(1)
        Text(face.trouble ?? old.map { "It is in \(short($0.folder))\($0.takes > 0 ? " and has \(takes($0.takes))" : ""). One click brings it up to date and shows here what your agent makes with it. Your takes and your own files stay." }
             ?? "Ashen puts its film engine in a folder called Ashen in your home folder and draws a first film. Nothing else to install.")
            .font(.system(size: max(14, size*0.44))).foregroundStyle(.white.opacity(0.82)).fixedSize(horizontal: false, vertical: true).frame(maxWidth: max(400, size*13), alignment: .leading).padding(.top, 12)
        Button(action: old == nil ? face.settle : face.adopt) {
            HStack(spacing: 9) {
                if face.settling || face.looking { ProgressView().controlSize(.small).environment(\.colorScheme, .light) }
                Text(face.looking ? "Looking for your Ashen…" : old != nil ? "Update and Use It" : !face.settling ? "Set Up Ashen" : face.folder == nil ? "Setting up…" : "Drawing your first film…").font(.system(size: 15, weight: .semibold)).foregroundStyle(.black.opacity(0.88))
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
