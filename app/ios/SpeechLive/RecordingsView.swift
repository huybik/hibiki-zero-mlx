import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// The saved sessions, newest first, each titled by the first words of its translation; one opens
/// to listen to it, share, save or delete it. A recording to translate is picked here too.
struct RecordingsView: View {
    @Environment(LiveSession.self) private var session
    @Environment(\.dismiss) private var dismiss
    @State private var recordings = Result { try SessionAudio.recordings() }
    @State private var pickFile = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Button {
                        pickFile = true
                    } label: {
                        Label("Translate an audio file", systemImage: "waveform.badge.plus")
                    }
                    .disabled(session.phase != .ready)
                    .fileImporter(isPresented: $pickFile, allowedContentTypes: [.audio]) { result in
                        if case .success(let url) = result {
                            session.translate(file: url)
                            dismiss()
                        }
                    }
                }
                Section {
                    switch recordings {
                    case .success(let list) where list.isEmpty:
                        Text("No recordings yet").foregroundStyle(Theme.muted)
                    case .success(let list):
                        ForEach(list) { recording in
                            NavigationLink {
                                RecordingView(recording: recording) { recordings = Result { try SessionAudio.recordings() } }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(recording.title).lineLimit(1).foregroundStyle(Theme.text)
                                    Text(recording.details).font(.caption.monospacedDigit()).foregroundStyle(Theme.muted)
                                }
                            }
                        }
                    case .failure(let error):
                        Text(error.localizedDescription).foregroundStyle(Theme.coral)
                    }
                } header: {
                    Text("Recordings")
                } footer: {
                    Text("Each session is saved as two WAV files on one timeline: the voice (what the microphone heard) and the translation (what the \(Platform.deviceShort) played). Open one to listen to it, share, save or delete it.")
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.background)
            .navigationTitle("Recordings")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .tint(Theme.mint)
    }
}

/// One saved session: its translation's text, its voice and translation to play, and Share, Save
/// and Delete.
private struct RecordingView: View {
    let recording: SessionAudio.Recording
    let onDelete: () -> Void
    @Environment(LiveSession.self) private var session
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.dismiss) private var dismiss
    @State private var player = Player()
    @State private var saving = false
    @State private var deleting = false
    /// What the last action did, and whether it failed.
    @State private var result: (text: String, failed: Bool)?

    var body: some View {
        Form {
            Section {
                if recording.text.isEmpty {
                    Text("No text was saved with this session.").foregroundStyle(Theme.muted)
                } else {
                    Text(recording.text).foregroundStyle(Theme.text).textSelection(.enabled)
                }
            } footer: {
                Text("Length \(clock(recording.seconds))")
            }
            Section("Listen") {
                track("Voice", "What the microphone heard", recording.voice)
                track("Translation", "What the \(Platform.deviceShort) played", recording.translation)
            }
            Section {
                ShareLink(items: [recording.voice, recording.translation]) {
                    Label("Share", systemImage: "square.and.arrow.up")
                }
                Button {
                    result = nil
                    saving = true
                } label: {
                    Label("Save to Files", systemImage: "arrow.down.circle")
                }
                Button(role: .destructive) {
                    deleting = true
                } label: {
                    Label("Delete", systemImage: "trash")
                }
                .tint(Theme.coral)
            } footer: {
                if let result {
                    Text(result.text).foregroundStyle(result.failed ? Theme.coral : Theme.mint)
                } else {
                    Text("Share and Save take both WAV files.")
                }
            }
        }
        .fileExporter(
            isPresented: $saving, items: [WavFile(url: recording.voice), WavFile(url: recording.translation)],
            contentTypes: [.wav]
        ) { result in
            self.result = switch result {
            case .success(let urls): ("Saved \(urls.map(\.lastPathComponent).joined(separator: " and ")).", false)
            case .failure(let error): ("Not saved: \(error.localizedDescription)", true)
            }
        }
        .confirmationDialog("Delete the recording", isPresented: $deleting) {
            Button("Delete", role: .destructive) {
                player.close(release: true)
                do {
                    try SessionAudio.delete(recording)
                    onDelete()
                    dismiss()
                } catch {
                    result = ("Not deleted: \(error.localizedDescription)", true)
                }
            }
        } message: {
            Text("Its voice, translation and text are removed from this \(Platform.device).")
        }
        // A session that starts takes the audio: the player stops at once and leaves the audio
        // session to it. Leaving the screen, or the app, stops the player too.
        .onChange(of: session.isActive) { _, active in if active { player.close(release: false) } }
        .onChange(of: scenePhase) { _, phase in if phase == .background { player.close(release: !session.isActive) } }
        .onDisappear { player.close(release: !session.isActive) }
        #if os(iOS)
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in
            player.interrupted()
        }
        #endif
        .scrollContentBackground(.hidden)
        .background(Theme.background)
        .navigationTitle(recording.started.formatted(date: .abbreviated, time: .shortened))
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
    }

    /// A file to play: its play button, what it holds, and while it is in hand, how far it has got.
    private func track(_ title: String, _ subtitle: String, _ url: URL) -> some View {
        let current = player.url == url
        return Button {
            do {
                try player.toggle(url)
            } catch {
                result = ("Could not play the \(title.lowercased()): \(error.localizedDescription)", true)
            }
        } label: {
            HStack(spacing: 14) {
                Image(systemName: current && player.playing ? "pause.circle.fill" : "play.circle.fill")
                    .font(.system(size: 34))
                    .foregroundStyle(Theme.mint)
                // Redrawn ten times a second while the file plays, to move its bar and its time.
                TimelineView(.periodic(from: .now, by: current && player.playing ? 0.1 : 3600)) { _ in
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(title).foregroundStyle(Theme.text)
                            Group {
                                if current {
                                    ProgressView(value: recording.seconds > 0 ? min(player.time, recording.seconds) : 0, total: recording.seconds > 0 ? recording.seconds : 1)
                                } else {
                                    Text(subtitle).font(.caption).foregroundStyle(Theme.muted)
                                }
                            }
                            .frame(height: 16, alignment: .leading)  // the row keeps its height as the bar comes and goes
                        }
                        Spacer()
                        Text(current ? "\(clock(player.time)) / \(clock(recording.seconds))" : clock(recording.seconds))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(Theme.muted)
                    }
                }
            }
        }
        .accessibilityLabel(current && player.playing ? "Pause the \(title.lowercased())" : "Play the \(title.lowercased())")
    }
}

/// Plays one of a recording's files at a time: another file stops the one in hand. It sets the
/// audio session up for playback on the first play, and gives it back on `close`.
@MainActor @Observable
private final class Player: NSObject, AVAudioPlayerDelegate {
    private(set) var url: URL?
    private(set) var playing = false
    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var holdsSession = false

    /// Seconds into the file.
    var time: Double { player?.currentTime ?? 0 }

    /// Plays `url`, or pauses or resumes it when it is the file in hand.
    func toggle(_ url: URL) throws {
        if url == self.url, let player {
            if player.isPlaying { player.pause() } else { player.play() }
            playing = player.isPlaying
            return
        }
        stop()
        #if os(iOS)
        if !holdsSession {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default)
            try session.setActive(true)
            holdsSession = true
        }
        #endif
        let player = try AVAudioPlayer(contentsOf: url)
        player.delegate = self
        player.play()
        self.player = player
        self.url = url
        playing = true
    }

    /// Stops the file in hand.
    func stop() {
        player?.stop()
        player = nil
        url = nil
        playing = false
    }

    /// A call or Siri paused the player and took the audio session: stop, and set it up again on
    /// the next play.
    func interrupted() {
        stop()
        holdsSession = false
    }

    /// Stops, and gives the audio session back to other apps; `release` false leaves it to a
    /// translation session that now holds it.
    func close(release: Bool) {
        stop()
        #if os(iOS)
        if holdsSession && release {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
        #endif
        holdsSession = false
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let finished = ObjectIdentifier(player)
        Task { @MainActor in
            // Not if another file started in the meantime.
            if let current = self.player, ObjectIdentifier(current) == finished { self.stop() }
        }
    }
}

extension SessionAudio.Recording {
    /// Its first words; its time when it has none.
    var title: String { text.isEmpty ? started.formatted(date: .abbreviated, time: .standard) : text }

    /// When it started and how long it ran (the length alone when the title is the time).
    var details: String {
        text.isEmpty ? clock(seconds) : "\(started.formatted(date: .abbreviated, time: .standard)) · \(clock(seconds))"
    }
}

/// Seconds as `0:13`.
private func clock(_ seconds: Double) -> String {
    Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond))
}

/// A session file for the Save button's exporter, under its own name.
private struct WavFile: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .wav) { SentTransferredFile($0.url) }
            .suggestedFileName { $0.url.lastPathComponent }
    }
}
