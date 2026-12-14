import SwiftUI

/// First run: no model is on the phone yet. Choose one to download, or copy a model folder in.
struct SetupView: View {
    @Environment(ModelStore.self) private var store
    @Environment(LiveSession.self) private var session

    var body: some View {
        VStack(spacing: 22) {
            Spacer()
            ZStack {
                Circle().fill(Theme.mint.opacity(0.3)).frame(width: 120, height: 120).blur(radius: 30)
                Circle().fill(Theme.accent).frame(width: 104, height: 104)
                Image(systemName: "bubble.left.and.text.bubble.right.fill")
                    .font(.system(size: 42, weight: .semibold))
                    .foregroundStyle(Theme.ink)
            }
            .padding(.bottom, 6)
            Text("Speech Live")
                .font(.system(.largeTitle, design: .rounded, weight: .bold))
                .foregroundStyle(Theme.text)
            Text("Live speech translation between Vietnamese and English. It runs on this \(Platform.device) and needs no network once the model is here.")
                .font(.body)
                .foregroundStyle(Theme.muted)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 32)
            if case .failed(let message) = session.phase {
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(Theme.coral)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
            }
            Spacer()
            card
        }
        .padding(.bottom, 12)
        .background(Theme.background)
        .animation(.spring(response: 0.45, dampingFraction: 0.85), value: store.downloads)
        .task { await store.loadReleases() }
    }

    private var card: some View {
        // A download started in Settings shows here too, if its model was the last one removed.
        let download = store.downloads.first
        return VStack(spacing: 16) {
            if case .running(let done, let total) = download?.value {
                progress(done: done, total: total)
            } else {
                if case .failed(let message) = download?.value {
                    Text(message)
                        .font(.footnote)
                        .foregroundStyle(Theme.coral)
                        .multilineTextAlignment(.center)
                }
                if !store.releases.isEmpty {
                    Text("Choose a model to download")
                        .font(.headline)
                        .foregroundStyle(Theme.text)
                    VStack(spacing: 0) {
                        ForEach(store.releases) { downloadButton(release: $0) }
                    }
                    Text("One time. Keep Speech Live open while it downloads; Wi-Fi is best.")
                        .font(.footnote)
                        .foregroundStyle(Theme.muted)
                        .multilineTextAlignment(.center)
                } else if let error = store.releasesError {
                    Text(error)
                        .font(.footnote)
                        .foregroundStyle(Theme.coral)
                        .multilineTextAlignment(.center)
                    Button("Try Again") { Task { await store.loadReleases() } }
                        .font(.headline)
                        .foregroundStyle(Theme.mint)
                } else {
                    ProgressView()
                }
            }
            Divider().overlay(Theme.muted.opacity(0.3))
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("Have a model folder? Copy it into \(Platform.folderName).")
                    .font(.footnote)
                    .foregroundStyle(Theme.muted)
                Spacer(minLength: 0)
                Button("Check") { store.refresh() }
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(Theme.mint)
            }
        }
        .padding(20)
        .glass(RoundedRectangle(cornerRadius: 30, style: .continuous))
        .padding(.horizontal, 16)
    }

    /// A model's row: its name and size; a tap downloads it.
    private func downloadButton(release: ModelStore.Release) -> some View {
        Button { store.startDownload(release) } label: {
            HStack(spacing: 10) {
                Text(release.name)
                    .foregroundStyle(Theme.text)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Text(release.size).foregroundStyle(Theme.muted)
                Image(systemName: "arrow.down.circle.fill").foregroundStyle(Theme.accent)
            }
            .font(.subheadline.weight(.medium))
            .padding(.vertical, 11)
            .contentShape(Rectangle())
        }
        .buttonStyle(PressStyle())
    }

    private func progress(done: Int64, total: Int64) -> some View {
        let fraction = total > 0 ? Double(done) / Double(total) : 0
        return HStack(spacing: 16) {
            ZStack {
                Circle().stroke(Theme.muted.opacity(0.25), lineWidth: 6)
                Circle()
                    .trim(from: 0, to: fraction)
                    .stroke(Theme.accent, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.3), value: fraction)
                Text("\(Int(fraction * 100))%")
                    .font(.caption.monospacedDigit().weight(.bold))
                    .foregroundStyle(Theme.text)
                    .contentTransition(.numericText())
            }
            .frame(width: 58, height: 58)
            VStack(alignment: .leading, spacing: 4) {
                Text("Downloading the model")
                    .font(.headline)
                    .foregroundStyle(Theme.text)
                Text(ModelStore.progressText(done: done, total: total))
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(Theme.muted)
            }
            Spacer()
            Button("Cancel") { store.cancelDownload() }
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Theme.muted)
        }
    }
}
