import SwiftUI

/// Left on the bench: what is in the scene.
struct Outline: View {
    static let wide: CGFloat = 230
    @ObservedObject var bench: Bench

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary).accessibilityHidden(true)
                TextField("Find a thing", text: $bench.words).accessibilityLabel("Find a thing").textFieldStyle(.plain).font(.system(size: 13))
                if !bench.words.isEmpty {
                    Button { bench.words = "" } label: { Image(systemName: "xmark.circle.fill").font(.system(size: 12)).foregroundStyle(.secondary) }
                        .buttonStyle(.plain).accessibilityLabel("Clear")
                }
            }
            .padding(.horizontal, 10).frame(height: 28).background(.white.opacity(0.09), in: Capsule())
            .padding(.horizontal, 10).padding(.top, 10).padding(.bottom, 4)
            .opacity(bench.things.isEmpty ? 0 : 1)
            ScrollViewReader { list in
                List(selection: Binding(get: { bench.picked?.name }, set: { bench.choose($0) })) {
                    if bench.things.isEmpty {} else if bench.words.isEmpty {
                        Section("Scene") { ForEach(bench.things.filter(\.isScene)) { Row(bench: bench, thing: $0) } }
                        Section("Things") { ForEach(bench.things.filter { !$0.isScene }) { Row(bench: bench, thing: $0) } }
                    } else {
                        ForEach(bench.like(bench.words)) { Label(thing: $0) }
                    }
                }
                .listStyle(.sidebar).scrollContentBackground(.hidden).accessibilityLabel("Things")
                .onChange(of: bench.picked?.name) { name in if let name { withAnimation(nil) { list.scrollTo(name) } } }
            }
        }
        .accessibilityElement(children: .contain).accessibilityLabel("Things in the scene")
    }

    private struct Row: View {
        @ObservedObject var bench: Bench
        let thing: Thing
        var body: some View {
            if bench.inside(thing).isEmpty, !bench.hasMore(thing) { Label(thing: thing) } else {
                DisclosureGroup(isExpanded: Binding(get: { bench.open.contains(thing.name) }, set: { if $0 { bench.open.insert(thing.name) } else { bench.open.remove(thing.name) } })) {
                    ForEach(bench.inside(thing)) { Row(bench: bench, thing: $0) }
                    if bench.hasMore(thing), !bench.inside(thing).isEmpty { Button("Show More") { bench.load(thing.name) }.buttonStyle(.plain).font(.system(size: 13, weight: .medium)).foregroundStyle(.white.opacity(0.75)) }
                } label: { Label(thing: thing) }
            }
        }
    }

    private struct Label: View {
        let thing: Thing
        @Environment(\.colorSchemeContrast) private var contrast
        private var away: Bool { thing.box == nil && !thing.isScene }
        var body: some View {
            HStack(spacing: 6) {
                Text(thing.title).lineLimit(1).truncationMode(.middle).foregroundStyle(.white.opacity(away ? contrast == .increased ? 0.8 : 0.55 : 1))
                Spacer(minLength: 4)
                if thing.count > 1 { Text("\(thing.count)").font(.system(size: 11)).monospacedDigit().foregroundStyle(.white.opacity(contrast == .increased ? 1 : 0.65)) }
            }
            .font(.system(size: 13))
            .tag(thing.name).id(thing.name)
            .help(away ? "Not in the picture now" : thing.title)
            .accessibilityElement(children: .ignore).accessibilityAddTraits(.isStaticText)
            .accessibilityLabel(thing.title+(thing.count > 1 ? ", \(thing.count) of them" : "")+(away ? ", not in the picture now" : ""))
        }
    }
}

/// Right on the bench: what is picked, and what can be changed about it.
struct Controls: View {
    static let wide: CGFloat = 290, first = 6
    @ObservedObject var bench: Bench
    @ObservedObject var face: Looks
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let why = bench.trouble {
                        Text("Nothing to change here").font(.system(size: 17, weight: .semibold))
                        quiet(why)
                        if Reader.source(bench.take) != nil, bench.take.isFilm || Reader.receipt(bench.take) != nil { Button("Try Again", action: bench.again) }
                    }
                    else if bench.opening {
                        waiting("Opening the scene…")
                        quiet("The first time, a large one takes up to a minute.")
                    }
                    else if let picked = bench.picked { about(picked) }
                    else {
                        Text("Click anything in the picture").font(.system(size: 17, weight: .semibold))
                        quiet("Its colors, sizes and lights appear here. What you change shows at once, and the take you have stays as it is.")
                        quiet("Hold Option and drag to look around. Scroll to go closer.")
                    }
                    if let problem = bench.problem, bench.trouble == nil { quiet(problem) }
                }
                .padding(.horizontal, 16).padding(.top, 16).padding(.bottom, 12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .overlay(alignment: .bottom) {
                if bench.slow {
                    HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Drawing it…").font(.system(size: 13, weight: .medium)) }
                        .padding(.horizontal, 14).frame(height: 32).background(.black.opacity(0.6), in: Capsule()).transition(.opacity)
                }
            }
            .animation(.easeInOut(duration: 0.2), value: bench.slow)
            if let note = face.note, !bench.shows(note) { quiet(bench.about(note)).padding(.horizontal, 24).padding(.top, 8) }
            if let why = face.why { quiet(why).padding(.horizontal, 24).padding(.top, 8) }
            Say(prompt: "Say what you want changed here", text: face.words, send: face.send, drop: face.drop)
                .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .padding(10)
        }
        .foregroundStyle(.white)
        .accessibilityElement(children: .contain).accessibilityLabel("What you picked")
    }

    private func quiet(_ words: String) -> some View {
        Text(words).font(.system(size: 13)).lineSpacing(2).foregroundStyle(.white.opacity(contrast == .increased ? 1 : 0.75)).fixedSize(horizontal: false, vertical: true)
    }
    private func waiting(_ words: String) -> some View {
        HStack(spacing: 8) { ProgressView().controlSize(.small); quiet(words) }
    }

    @ViewBuilder private func about(_ picked: Bench.Picked) -> some View {
        HStack(spacing: 8) {
            Text(bench.heading).font(.system(size: 17, weight: .semibold)).lineLimit(2).accessibilityAddTraits(.isHeader)
            Spacer(minLength: 0)
            if bench.reading { ProgressView().controlSize(.small) }
        }
        if picked.only != nil {
            Picker("Change", selection: Binding(get: { bench.alone }, set: { bench.only($0) })) { Text("All of them").tag(false); Text("Only this one").tag(true) }
                .pickerStyle(.segmented).labelsHidden().tint(.white.opacity(0.3))
        }
        let fields = bench.panel?.fields ?? []
        Group {
            ForEach(fields.prefix(Controls.first)) { Control(bench: bench, field: $0) }
            if fields.count > Controls.first {
                DisclosureGroup(isExpanded: $bench.more) {
                    VStack(alignment: .leading, spacing: 16) { ForEach(fields.dropFirst(Controls.first)) { Control(bench: bench, field: $0) } }.padding(.top, 12)
                } label: { Text("More").font(.system(size: 13, weight: .medium)) }
            }
        }
        .disabled(!bench.isReady)                      // they still belong to the row before
        if bench.isReady, fields.isEmpty, bench.problem == nil { quiet("There is no control for this. Say below what you want changed.") }
    }
}

/// One control, with its name above it. Amber is what a hand changed, and the arrow puts it back.
private struct Control: View {
    @ObservedObject var bench: Bench
    let field: Field
    @Environment(\.colorSchemeContrast) private var contrast

    private var changed: Bool { bench.isChanged(field) }
    private func set(_ value: Value, going: Bool = false) { bench.set(field, value, going: going) }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text(field.title).font(.system(size: 13)).lineLimit(1)
                if changed {
                    Button { bench.clear(field) } label: { Image(systemName: "arrow.uturn.backward").font(.system(size: 10, weight: .bold)).foregroundStyle(Ember.colour).frame(width: 20, height: 18).contentShape(Rectangle()) }
                        .buttonStyle(.plain).help("Put it back").accessibilityLabel("Put \(field.title) back")
                }
                Spacer(minLength: 4)
                if beside { control }
            }
            .frame(minHeight: 20)
            if !beside { control }
        }
        .help(field.about)
        .accessibilityHint(field.about)
    }

    private var beside: Bool {
        switch field.kind { case .color, .switch: true; case .choice: field.choices.allSatisfy { $0.text.count < 16 }; default: false }
    }

    @ViewBuilder private var control: some View {
        switch field.kind {
        case .number:
            HStack(spacing: 10) {
                Slider(value: Binding(get: { min(field.range.upperBound, max(field.range.lowerBound, field.value.number ?? field.range.lowerBound)) }, set: { set(.number(round($0)), going: true) }), in: field.range, onEditingChanged: { bench.hold($0) })
                    .controlSize(.small).tint(changed ? Ember.colour : .white.opacity(contrast == .increased ? 1 : 0.7)).labelsHidden()
                    .accessibilityLabel(field.title).accessibilityValue(field.value.text+(field.unit.isEmpty ? "" : " \(field.unit)"))
                Number(value: field.value.number, title: field.title, unit: field.unit, bench: bench) { set(.number(min(field.range.upperBound, max(field.range.lowerBound, $0)))) }.frame(width: 62)
            }
        case .color:
            ColorPicker(field.title, selection: Binding(get: { Color(nsColor: field.value.colour ?? .gray) }, set: { set(field.value.with(NSColor($0)), going: true) }), supportsOpacity: false).labelsHidden()
        case .choice:
            Picker(field.title, selection: Binding(get: { field.value.text }, set: { now in if let one = field.choices.first(where: { $0.text == now }) { set(one) } })) {
                if !field.choices.contains(field.value) { Text(field.value.text.isEmpty ? "Not set" : field.value.text).tag(field.value.text) }
                ForEach(field.choices.map(\.text), id: \.self) { Text(Reader.plain($0)).tag($0) }
            }
            .labelsHidden().fixedSize()
        case .switch:
            Toggle(field.title, isOn: Binding(get: { field.value == .yes(true) }, set: { set(.yes($0)) })).toggleStyle(.switch).controlSize(.small).tint(changed ? Ember.colour : .white.opacity(0.45)).labelsHidden()
        case .text:
            Typed(value: field.value.text, title: field.title, bench: bench) { set(.words($0)); return true }
        case .place:
            HStack(spacing: 8) {
                ForEach(Array(["Across", "Along", "Up"].enumerated()), id: \.offset) { i, name in
                    VStack(alignment: .leading, spacing: 3) {
                        Number(value: field.value.many.flatMap { $0.indices.contains(i) ? $0[i] : nil }, title: "\(field.title), \(name.lowercased())", unit: "", bench: bench) { now in
                            var all = field.value.many ?? [0, 0, 0]
                            if all.indices.contains(i) { all[i] = now; set(.many(all)) }
                        }
                        Text(name).font(.system(size: 11)).foregroundStyle(.white.opacity(contrast == .increased ? 1 : 0.7))
                    }
                }
            }
        }
    }

    /// As fine as the engine says, or a two hundredth of the way.
    private func round(_ v: Double) -> Double {
        let step = field.step ?? pow(10, floor(log10((field.range.upperBound-field.range.lowerBound)/200)))
        return ((v/step).rounded()*step*1e6).rounded()/1e6
    }
}

/// A box that is typed into. It counts when Return is pressed, the cursor leaves, or the bench takes in what stands there. Once
/// the cursor is gone the box shows what counts.
private struct Typed: View {
    let value: String, title: String, bench: Bench
    let done: (String) -> Bool
    @State private var now = ""
    @FocusState private var here: Bool
    var body: some View {
        TextField(title, text: Binding(get: { now }, set: { new in guard new != now else { return }; now = new; bench.typed = new == value ? nil : { done(new) } })).textFieldStyle(.plain).font(.system(size: 13)).labelsHidden().focused($here)
            .padding(.horizontal, 8).frame(height: 24).background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .onAppear { now = value }
            .onChange(of: value) { now = $0 }
            .onChange(of: here) { if !$0 { bench.commit(); now = value } }
            .onSubmit { bench.commit(stays: true) }
            .accessibilityLabel(title)
    }
}

private struct Number: View {
    let value: Double?, title: String, unit: String, bench: Bench
    let done: (Double) -> Void
    private var text: String { value.map { Value.number($0).text } ?? "" }
    var body: some View {
        Typed(value: text+(unit.isEmpty ? "" : " \(unit)"), title: title, bench: bench) { said in
            let bare = said.trimmingCharacters(in: .whitespaces), of = !unit.isEmpty && bare.hasSuffix(unit) ? String(bare.dropLast(unit.count)) : bare
            guard let n = Double(of.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: ".")), n.isFinite else { bench.problem = "“\(said)” is not a number"; return false }
            done(n)
            return true
        }
        .monospacedDigit()
    }
}

/// Words for the agent.
struct Say: View {
    let prompt: String
    @Binding var text: String
    let send: () -> Void, drop: () -> Void
    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField(prompt, text: $text, axis: .vertical).lineLimit(1...5).textFieldStyle(.plain).font(.system(size: 13)).padding(.vertical, 10)
                .tint(Ember.colour).accessibilityLabel(prompt).onSubmit(send).onExitCommand(perform: drop)
            Send(text: text, act: send).padding(.bottom, 6)
        }
        .padding(.leading, 14).padding(.trailing, 6)
    }
}
