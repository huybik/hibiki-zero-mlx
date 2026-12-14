import SwiftUI

struct SettingsView: View {
    @Environment(ModelStore.self) private var store
    @Environment(LiveSession.self) private var session
    @Environment(\.dismiss) private var dismiss
    @State private var removing: ModelStore.Model?

    var body: some View {
        @Bindable var session = session
        NavigationStack {
            Form {
                Section {
                    Toggle("Speak translations aloud", isOn: $session.speakAloud)
                } footer: {
                    Text("The microphone ignores the \(Platform.deviceShort)'s own voice, so the translation can play on the speaker while you talk.")
                }
                Section {
                    ForEach(store.releases) { release in
                        if let model = store.models.first(where: { $0.name == release.name }) {
                            modelRow(model)
                        } else {
                            releaseRow(release)
                        }
                    }
                    // Model folders copied in through Files.
                    ForEach(store.models.filter { model in !store.releases.contains { $0.name == model.name } }) {
                        modelRow($0)
                    }
                } header: {
                    Text("Model")
                } footer: {
                    if let error = store.releasesError {
                        Text(error)
                    } else if store.releases.contains(where: { release in !store.models.contains { $0.name == release.name } }) {
                        Text("Keep Speech Live open while a model downloads; Wi-Fi is best.")
                    }
                }
                Section {
                    Toggle("Save session audio", isOn: $session.saveAudio)
                } footer: {
                    Text("Each session's voice (what the microphone hears) and translation (what the \(Platform.deviceShort) plays) are saved as two WAV files on the same timeline, with the translation's text, in \(Platform.folderName) › Sessions. The recordings button, right of the microphone, lists them to share or save.")
                }
                Section {
                    Toggle("Show performance details", isOn: $session.showDetails)
                } footer: {
                    Text("Time the model takes for each 80 ms of speech (under 80 ms keeps up), how far it is behind, the \(Platform.deviceShort)'s temperature and the app's memory. While on, each session's measurements are saved in \(Platform.folderName) › Sessions.")
                }
                Section {
                    LabeledContent("Model", value: "Hibiki-Zero 1.3B, Vietnamese ⇄ English")
                    LabeledContent("Licence", value: "CC BY-NC-SA 4.0")
                    LabeledContent("Version", value: Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "")
                } footer: {
                    Text("Speech and translations stay on this \(Platform.device). The network is used only to download models.")
                }
            }
            .formStyle(.grouped)
            .confirmationDialog(
                "Remove the model",
                isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }),
                presenting: removing
            ) { model in
                Button("Remove \(model.name)", role: .destructive) { store.delete(model) }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.background)
            .navigationTitle("Settings")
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
        .onAppear { store.refresh() }
        .task { await store.loadReleases() }
    }

    /// A model on the phone: tap it to use it; the trash button removes it.
    private func modelRow(_ model: ModelStore.Model) -> some View {
        // Borderless: a Form row's plain buttons all take a tap anywhere in the row.
        HStack(spacing: 16) {
            Button {
                store.selectedName = model.name
            } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.name).foregroundStyle(Theme.text)
                        Text(ByteCountFormatter.string(fromByteCount: model.bytes, countStyle: .file))
                            .font(.caption)
                            .foregroundStyle(Theme.muted)
                    }
                    Spacer()
                    if model == store.selected {
                        Image(systemName: "checkmark").foregroundStyle(Theme.mint)
                    }
                }
                .contentShape(Rectangle())
            }
            .disabled(session.isActive)
            Button {
                removing = model
            } label: {
                Label("Remove", systemImage: "trash").labelStyle(.iconOnly)
            }
            .tint(Theme.coral)
            .disabled(session.isActive || session.phase == .loading)
        }
        .buttonStyle(.borderless)
    }

    /// A release not on the phone: tap it to download it.
    @ViewBuilder private func releaseRow(_ release: ModelStore.Release) -> some View {
        switch store.downloads[release] {
        case .running(let done, let total):
            VStack(alignment: .leading, spacing: 6) {
                Text(release.name).foregroundStyle(Theme.text)
                HStack(spacing: 12) {
                    ProgressView(value: total > 0 ? Double(done) / Double(total) : 0)
                    Text(ModelStore.progressText(done: done, total: total))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(Theme.muted)
                    Button("Cancel") { store.cancelDownload() }.buttonStyle(.borderless)
                }
            }
        case let state:
            Button {
                store.startDownload(release)
            } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(release.name).foregroundStyle(Theme.text)
                        if case .failed(let message) = state {
                            Text(message).font(.caption).foregroundStyle(Theme.coral)
                        } else {
                            Text(release.size).font(.caption).foregroundStyle(Theme.muted)
                        }
                    }
                    Spacer()
                    Label(state == nil ? "Download" : "Try Again", systemImage: state == nil ? "arrow.down.circle" : "arrow.clockwise")
                        .labelStyle(.iconOnly)
                        .font(.title3)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)  // the Mac's bordered button drew a box inside the row
            .disabled(store.isDownloading)
        }
    }
}
