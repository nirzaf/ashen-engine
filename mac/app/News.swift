import SwiftUI

/// What the update is doing. One card goes through all of it.
enum Step: Equatable {
    case news, getting(Double), waiting, engine
    case adopt(String)                                // whether the engine in a folder is to be brought up to date and used
    case done(String?, Engine.Kept? = nil, title: String = "You are up to date")
    case failed(String, String)
}

/// A newer Ashen, in the middle of the room.
struct News: View {
    @ObservedObject var face: Looks
    var body: some View {
        GeometryReader { room in
            ZStack {
                Color.black.opacity(face.step == nil ? 0 : 0.45)
                if let step = face.step {
                    card(step, tall: room.size.height > 500)
                        .frame(width: min(420, room.size.width-32))
                        .frame(maxHeight: room.size.height-24)
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity.combined(with: .scale(scale: 0.96)))
                }
            }
            .frame(width: room.size.width, height: room.size.height)
        }
        .ignoresSafeArea()
        .animation(.spring(response: 0.42, dampingFraction: 0.8), value: face.step.map(kind))
    }

    /// Steps that look alike do not move the card.
    private func kind(_ step: Step) -> Int {
        switch step { case .news: 0; case .getting: 1; case .waiting: 2; case .engine: 3; case .done: 4; case .failed: 5; case .adopt: 6 }
    }

    private func card(_ step: Step, tall: Bool) -> some View {
        let shape = RoundedRectangle(cornerRadius: 26, style: .continuous)
        return VStack(alignment: .leading, spacing: 0) {
            if tall, let image = Bundle.main.image(forResource: "Welcome") {
                Color.clear.frame(height: 150)
                    .overlay(alignment: .bottom) { Image(nsImage: image).resizable().aspectRatio(contentMode: .fill).frame(height: 236).offset(y: 58) }
                    .clipped()
                    .accessibilityHidden(true)
            }
            VStack(alignment: .leading, spacing: 0) {
                Text(title(step)).font(.system(size: 22, weight: .semibold)).tracking(-0.25).fixedSize(horizontal: false, vertical: true)
                words(step, tall)
                buttons(step).padding(.top, 22)
            }
            .padding(.horizontal, 26).padding(.top, 22).padding(.bottom, 22)
        }
        .foregroundStyle(.white)
        .background(Color(red: 0.10, green: 0.098, blue: 0.105))
        .clipShape(shape)
        .overlay(shape.strokeBorder(.white.opacity(0.12), lineWidth: 1))
        .shadow(color: .black.opacity(0.5), radius: 40, y: 16)
        .accessibilityElement(children: .contain).accessibilityAddTraits(.isModal)
    }

    private var name: String { "Ashen"+(face.release?.name.map { " \($0)" } ?? "") }

    private func title(_ step: Step) -> String {
        switch step {
        case .news: return face.release?.name.map { "Ashen \($0) is here" } ?? "A new Ashen is here"
        case .getting: return "Getting \(name)"
        case .waiting: return "\(name) is ready"
        case .engine: return "Updating the engine"
        case .adopt(let folder): return "\(Engine.isNewest(folder) ? "Use" : "Update") the Ashen in “\((folder as NSString).lastPathComponent)” too?"
        case .done(_, _, let title), .failed(let title, _): return title
        }
    }

    @ViewBuilder private func words(_ step: Step, _ tall: Bool) -> some View {
        switch step {
        case .news:
            VStack(alignment: .leading, spacing: 9) {
                ForEach((face.release?.news ?? []).prefix(tall ? 5 : 3), id: \.self) { line in
                    HStack(alignment: .firstTextBaseline, spacing: 11) {
                        Circle().fill(Ember.colour).frame(width: 5, height: 5).offset(y: -2.5)
                        Text(line).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .font(.system(size: 14)).foregroundStyle(.white.opacity(0.85)).padding(.top, 14)
            if tall { say("Your films and your own files stay as they are.") }
        case .getting(let part):
            bar(part).padding(.top, 20)
            say(part < 1 ? "\(Int(part*100)) percent" : "Making sure it is whole").monospacedDigit()
        case .waiting: say("Waiting for a render to finish. Ashen updates as soon as it is done.")
        case .engine: busy.padding(.top, 20); say("Your films and your own files stay as they are.")
        case .adopt(let folder):
            say(Engine.isNewest(folder) ? "The app does not use the engine in this folder yet. Say yes, and it does from now on." : "The app is new. The engine in this folder is not the one that came with it. Say yes, and Ashen brings it up to date and uses it from now on.")
            Text((folder as NSString).abbreviatingWithTildeInPath).font(.system(size: 13, weight: .medium)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 12).padding(.vertical, 8).background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 9, style: .continuous)).padding(.top, 14)
            say("Your films and your own files stay as they are.")
        case .done(let more, let kept, _):
            say(more ?? "\(name) is the newest there is.")
            if let kept, kept.place.hasSuffix("/before") { say("The old engine files are in kept/before.") }
            else if let kept { say("You had changed \(kept.names.count == 1 ? (kept.names[0] as NSString).lastPathComponent : "\(kept.names.count) files of the engine"), and so did this release. Your version is in the folder “kept”.") }
        case .failed(_, let why): say(why)
        }
    }

    private func say(_ words: String) -> some View {
        Text(words).font(.system(size: 14)).lineSpacing(2).foregroundStyle(.white.opacity(0.72)).fixedSize(horizontal: false, vertical: true).padding(.top, 12)
    }

    private func bar(_ part: Double) -> some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(.white.opacity(0.14))
                Capsule().fill(Ember.colour).frame(width: max(6, g.size.width*part)).animation(.linear(duration: 0.2), value: part)
            }
        }
        .frame(height: 6).accessibilityElement().accessibilityLabel("Download").accessibilityValue("\(Int(part*100)) percent")
    }

    /// How long this takes is not known, only that it goes on.
    private var busy: some View {
        TimelineView(.animation) { now in
            let t = now.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.6)/1.6
            GeometryReader { g in
                Capsule().fill(.white.opacity(0.14)).overlay(alignment: .leading) {
                    Capsule().fill(Ember.colour).frame(width: g.size.width*0.3).offset(x: g.size.width*(1.3*(t*t*(3-2*t))-0.3))
                }
                .clipShape(Capsule())
            }
        }
        .frame(height: 6).accessibilityElement().accessibilityLabel("Updating the engine")
    }

    private func buttons(_ step: Step) -> some View {
        HStack(spacing: 10) {
            if case .failed = step { Button("Download Page") { NSWorkspace.shared.open(Update.page) }.buttonStyle(.plain).font(.system(size: 13)).foregroundStyle(.white.opacity(0.7)) }
            if case .done(_, let kept?, _) = step { Button("Show in Finder") { NSWorkspace.shared.open(URL(fileURLWithPath: kept.place)) }.buttonStyle(.plain).font(.system(size: 13)).foregroundStyle(.white.opacity(0.7)) }
            Spacer(minLength: 0)
            switch step {
            case .news: quiet("Later", face.later); loud("Update", face.update)
            case .getting: quiet("Later", face.later)
            case .waiting: quiet("Later", face.later); loud("Keep Watching", face.hush)
            case .engine: EmptyView()
            case .adopt(let folder): quiet("Later", face.later); loud(Engine.isNewest(folder) ? "Use It" : "Update and Use It", face.again)
            case .done: loud("Done", face.hush)
            case .failed: quiet("Later", face.later); loud("Try Again", face.again)
            }
        }
        .frame(height: step == .engine ? 0 : 36)
    }
    private func loud(_ words: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Text(words).font(.system(size: 14, weight: .semibold)).foregroundStyle(.black.opacity(0.88)).padding(.horizontal, 20).frame(height: 36).background(.white, in: Capsule()) }
            .buttonStyle(.plain).keyboardShortcut(.defaultAction)
    }
    private func quiet(_ words: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Text(words).font(.system(size: 14, weight: .medium)).padding(.horizontal, 18).frame(height: 36).background(.white.opacity(0.12), in: Capsule()) }
            .buttonStyle(.plain).keyboardShortcut(.cancelAction)
    }
}
