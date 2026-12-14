import NaturalLanguage
import SwiftUI

/// The conversation: a card for each turn, newest at the bottom, and the controls under it.
///
/// Each part reads only the session state it shows, so the voice's level (12.5 times a second
/// while someone speaks) and each word of a translation update the views that show them, not
/// the whole screen. Nothing moves on its own: each change of the screen costs the render
/// server a pass over the whole screen, on the GPU the model runs on.
struct MainView: View {
    @Environment(LiveSession.self) private var session
    @State private var showSettings = false
    @State private var showRecordings = false

    var body: some View {
        VStack(spacing: 0) {
            Header(showSettings: $showSettings)
            if !session.directions.isEmpty { DirectionSwitch() }
            if session.showDetails { Details().transition(.move(edge: .top).combined(with: .opacity)) }
            Conversation()
            Dock(showRecordings: $showRecordings)
        }
        .background(Theme.background)
        .overlay(alignment: .top) { Toast() }
        .animation(.spring(response: 0.4, dampingFraction: 0.85), value: session.showDetails)
        .sheet(isPresented: $showSettings) {
            SettingsView()
                #if os(macOS)
                .frame(width: 420, height: 720)  // a minimum let the form outgrow the window
                #endif
        }
        .sheet(isPresented: $showRecordings) {
            RecordingsView()
                #if os(macOS)
                .frame(minWidth: 440, minHeight: 640)
                #endif
        }
        // A session started from the Mac: Recordings would list its files while they are written.
        .onChange(of: session.isActive) { _, active in if active { showRecordings = false } }
        .alert("Microphone access is off", isPresented: Bindable(session).microphoneDenied) {
            Button("Open Settings") { Platform.openMicrophoneSettings() }
            Button("Not Now", role: .cancel) {}
        } message: {
            Text("Speech Live needs the microphone to hear what you say. Turn it on in Settings.")
        }
        .sensoryFeedback(trigger: session.phase) { old, new in
            new == .running ? .start : old == .running ? .stop : nil
        }
    }
}

private struct Header: View {
    @Environment(LiveSession.self) private var session
    @Binding var showSettings: Bool

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Speech Live")
                    .font(.system(.title2, design: .rounded, weight: .bold))
                    .foregroundStyle(Theme.text)
                Text("Tiếng Việt ⇄ English · on this \(Platform.device)")
                    .font(.footnote)
                    .foregroundStyle(Theme.muted)
            }
            Spacer()
            if session.turns.contains(where: { !$0.live }) {
                RoundButton(symbol: "trash", label: "Clear the conversation") {
                    withAnimation(.spring(response: 0.4)) { session.clear() }
                }
                .transition(.scale.combined(with: .opacity))
            }
            RoundButton(symbol: "gearshape.fill", label: "Settings") { showSettings = true }
        }
        .padding(.horizontal, 20)
        .padding(.top, 8)
        .padding(.bottom, 12)
        .animation(.spring(response: 0.4), value: session.turns.isEmpty)
    }
}

/// Which way a model with the direction table translates; a change applies from the next turn.
private struct DirectionSwitch: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        @Bindable var session = session
        Picker("Direction", selection: $session.direction) {
            ForEach(session.directions, id: \.self) { Text(LiveSession.name(of: $0)).tag($0) }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .padding(.horizontal, 20)
        .padding(.bottom, 10)
    }
}

private struct Details: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        let ms = session.stats?.msPerFrame ?? 0
        let thermal = ["normal", "fair", "serious", "critical"][min(session.thermal.rawValue, 3)]
        HStack(spacing: 14) {
            Label(ms > 0 ? String(format: "%.0f ms", ms) : "–", systemImage: "speedometer")
                .foregroundStyle(ms > 0 && ms < 80 ? Theme.mint : ms > 0 ? Theme.coral : Theme.muted)
            Label(String(format: "%.1f s", session.behindSeconds), systemImage: "clock.arrow.circlepath")
            Label(thermal, systemImage: "thermometer.medium")
            Label(String(format: "%.1f GB", session.footprintMB / 1024), systemImage: "memorychip")
        }
        .font(.caption.monospacedDigit().weight(.medium))
        .foregroundStyle(Theme.muted)
        .labelStyle(CompactLabel())
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .panel(Capsule())
        .padding(.bottom, 8)
        .accessibilityElement(children: .combine)
    }
}

private struct Conversation: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        ScrollView {
            if session.turns.isEmpty {
                EmptyConversation().padding(.top, 40)
            } else {
                LazyVStack(spacing: 14) {
                    ForEach(session.turns) { turn in
                        TurnCard(turn: turn)
                            .transition(.asymmetric(
                                insertion: .move(edge: .bottom).combined(with: .opacity).combined(with: .scale(scale: 0.96)),
                                removal: .opacity.combined(with: .scale(scale: 0.96))))
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
                .animation(.spring(response: 0.45, dampingFraction: 0.82), value: session.turns.map(\.id))
            }
        }
        .defaultScrollAnchor(.bottom, for: .sizeChanges)
        .scrollIndicators(.hidden)
        .scrollDismissesKeyboard(.never)
    }
}

private struct Dock: View {
    @Environment(LiveSession.self) private var session
    @Binding var showRecordings: Bool

    var body: some View {
        VStack(spacing: 6) {
            HStack {
                #if os(macOS)
                AudioMenu()
                #else
                RoundButton(
                    symbol: session.speakAloud ? "speaker.wave.2.fill" : "speaker.slash.fill",
                    label: session.speakAloud ? "Mute the spoken translation" : "Speak the translation aloud",
                    dimmed: !session.speakAloud
                ) { session.speakAloud.toggle() }
                #endif
                Spacer()
                Orb()
                    .disabled(!(session.phase == .ready || session.phase == .running))
                    .padding(.vertical, -10)  // room for the halos to swell inside the dock
                Spacer()
                RoundButton(symbol: "recordingtape", label: "Recordings", dimmed: session.isActive) {
                    showRecordings = true
                }
                .disabled(session.isActive)
            }
            .padding(.horizontal, 10)
            Status()
                .padding(.top, 8)
            if let headphones = session.headphones, !session.isActive || session.fileName == nil {
                Label("iPhone mic → \(headphones)", systemImage: "headphones")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Theme.muted)
                    .lineLimit(1)
                    .accessibilityLabel("The iPhone's microphone listens; the translation plays in \(headphones)")
            }
        }
        .padding(.top, 14)
        .padding(.bottom, 16)
        .padding(.horizontal, 12)
        .panel(RoundedRectangle(cornerRadius: 36, style: .continuous))
        .padding(.horizontal, 12)
        .padding(.bottom, 6)
    }
}

#if os(macOS)
/// The speaker button as a call app's audio menu: the translation spoken aloud or not, and the
/// microphone and speaker; a running session moves to a new one.
private struct AudioMenu: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        @Bindable var session = session
        let devices = session.devices
        Menu {
            Toggle("Speak the translation aloud", isOn: $session.speakAloud)
            devicePicker("Microphone", $session.microphoneUID, devices.inputs, devices.defaultInput)
            devicePicker("Speaker", $session.speakerUID, devices.outputs, devices.defaultOutput)
        } label: {
            RoundFace(symbol: session.speakAloud ? "speaker.wave.2.fill" : "speaker.slash.fill", dimmed: !session.speakAloud)
                .overlay(alignment: .bottomTrailing) {
                    Image(systemName: "chevron.up")
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(Theme.muted)
                        .frame(width: 16, height: 16)
                        .background(Circle().fill(Theme.ink))
                        .overlay(Circle().strokeBorder(.white.opacity(0.1), lineWidth: 1))
                }
                .contentShape(Circle())
        }
        .menuStyle(.button)
        .buttonStyle(PressStyle())
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Audio: speaking aloud, microphone and speaker")
    }

    /// The system's default, named, and every device; a chosen one not connected stays listed.
    private func devicePicker(
        _ title: String, _ selection: Binding<String>, _ devices: [AudioDevice], _ systemDefault: AudioDevice?
    ) -> some View {
        Picker(title, selection: selection) {
            Text("System default (\(systemDefault?.name ?? "none"))").tag("")
            ForEach(devices) { Text($0.name).tag($0.uid) }
            if !selection.wrappedValue.isEmpty, !devices.contains(where: { $0.uid == selection.wrappedValue }) {
                Text("Not connected").tag(selection.wrappedValue)
            }
        }
        .pickerStyle(.inline)
    }
}
#endif

private struct Orb: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        let mode: OrbMode =
            switch session.phase {
            case .loading: .loading
            case .finishing: .finishing
            case .running: session.hearing ? .hearing : session.turnActive ? .translating : .listening
            default: .off
            }
        // The halos swell only while someone speaks; otherwise the orb does not read the levels,
        // so they leave it as it is.
        MicOrb(mode: mode, level: mode == .hearing ? session.micLevel : 0) { session.toggle() }
    }
}

private struct Status: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        Text(status)
            .font(.subheadline.weight(.medium))
            .foregroundStyle(Theme.muted)
            .lineLimit(1)
            .contentTransition(.opacity)
            .animation(.easeInOut(duration: 0.25), value: status)
    }

    private var status: String {
        switch session.phase {
        case .noModel: "Add the model to start"
        case .loading: "Preparing the translator…"
        case .failed: "The model did not load"
        case .ready: "Tap to start"
        case .finishing: "Finishing the translation…"
        case .running:
            if session.turnActive && session.behindSeconds >= 1 {
                String(format: "Catching up · %.0f s behind", session.behindSeconds)
            } else if let file = session.fileName {
                "Translating \(file)"
            } else if session.hearing {
                "Listening…"
            } else if session.turnActive {
                "Translating"
            } else if session.directions.isEmpty {
                "Speak Vietnamese or English · tap to stop"
            } else {
                "Speak \(session.direction.hasPrefix("vi") ? "Vietnamese" : "English") · tap to stop"
            }
        }
    }
}

private struct Toast: View {
    @Environment(LiveSession.self) private var session

    var body: some View {
        if let notice = session.notice {
            Text(notice)
                .font(.footnote.weight(.medium))
                .foregroundStyle(Theme.text)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
                .glass(Capsule())
                .padding(.horizontal, 24)
                .padding(.top, 4)
                .transition(.move(edge: .top).combined(with: .opacity))
                .onTapGesture { session.notice = nil }
                .task(id: notice) {
                    try? await Task.sleep(for: .seconds(5))
                    withAnimation { session.notice = nil }
                }
        }
    }
}

/// One turn: which way it went, and the translation, its newest word in mint while it arrives.
struct TurnCard: View {
    let turn: LiveSession.Turn

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text(direction)
                    .font(.caption.weight(.semibold))
                    .tracking(0.4)
                    .foregroundStyle(Theme.muted)
                    .contentTransition(.opacity)
                Spacer()
                if turn.live {
                    Image(systemName: "circle.fill")
                        .font(.system(size: 7))
                        .foregroundStyle(Theme.mint)
                }
            }
            if turn.text.isEmpty {
                Image(systemName: "ellipsis")
                    .font(.system(size: 26, weight: .bold))
                    .foregroundStyle(Theme.mint)
                    .frame(height: 30)
            } else {
                Text(styled)
                    .font(.system(size: 23, weight: .medium, design: .rounded))
                    .foregroundStyle(Theme.text)
                    .lineSpacing(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .panel(RoundedRectangle(cornerRadius: 26, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .strokeBorder(Theme.accent, lineWidth: 1.2)
                .opacity(turn.live ? 0.7 : 0)
                .animation(.easeOut(duration: 0.6), value: turn.live)
        }
        .contextMenu {
            if !turn.text.isEmpty {
                Button("Copy", systemImage: "doc.on.doc") { Platform.copy(turn.text) }
                ShareLink(item: turn.text)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var direction: String {
        switch turn.output {
        case .vietnamese: "ENGLISH → TIẾNG VIỆT"
        case .english: "TIẾNG VIỆT → ENGLISH"
        default: turn.live ? "TRANSLATING" : "TRANSLATION"
        }
    }

    /// The text with its newest word in mint while the turn is live.
    private var styled: AttributedString {
        var text = AttributedString(turn.text)
        if turn.live, let range = turn.text.range(of: " ", options: .backwards).map({ $0.upperBound..<turn.text.endIndex }),
            let start = AttributedString.Index(range.lowerBound, within: text),
            let end = AttributedString.Index(range.upperBound, within: text)
        {
            text[start..<end].foregroundColor = Theme.mint
        }
        return text
    }
}

struct EmptyConversation: View {
    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "bubble.left.and.text.bubble.right.fill")
                .font(.system(size: 52, weight: .semibold))
                .foregroundStyle(Theme.accent)
                .padding(26)
                .background(Circle().fill(Theme.mint.opacity(0.08)))
            Text("Speak Vietnamese or English")
                .font(.system(.title3, design: .rounded, weight: .semibold))
                .foregroundStyle(Theme.text)
            Text("Tap the microphone and talk. A few seconds behind you, the translation plays out loud and appears here. Take turns: each person speaks their own language.")
                .font(.subheadline)
                .foregroundStyle(Theme.muted)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 36)
            HStack(spacing: 10) {
                pill("Tiếng Việt")
                Image(systemName: "arrow.left.arrow.right").foregroundStyle(Theme.mint)
                pill("English")
            }
            .font(.footnote.weight(.semibold))
            .padding(.top, 4)
        }
        .frame(maxWidth: .infinity)
    }

    private func pill(_ text: String) -> some View {
        Text(text)
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .glass(Capsule())
    }
}

private struct CompactLabel: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 4) {
            configuration.icon
            configuration.title
        }
    }
}
