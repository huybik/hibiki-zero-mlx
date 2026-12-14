// Speech Live: live speech translation between Vietnamese and English on an iPhone, and the same
// app on a Mac, to test it there. The model runs on the Neural Engine with Core ML (HibikiCore),
// Mimi encodes on the GPU and decodes on the Neural Engine; an MLX model runs on the GPU with
// Mimi encoding on the CPU. Silero VAD keeps the model at rest while nobody speaks.

import SwiftUI

@main
struct SpeechLiveApp: App {
    #if os(macOS)
    @NSApplicationDelegateAdaptor private var delegate: MacDelegate
    #endif
    @State private var store = ModelStore()
    @State private var session = LiveSession()
    @Environment(\.scenePhase) private var scenePhase
    @State private var launchRunDone = false

    var body: some Scene {
        WindowGroup { content }
        #if os(macOS)
            .defaultSize(width: 440, height: 900)
            // macOS saves the window under its content's type: after a build that changes it, the
            // saved window is restored as nothing and no window opens.
            .restorationBehavior(.disabled)
            // One window: a second (File › New Window) would drive the same session.
            .commands { CommandGroup(replacing: .newItem) {} }
        #endif
    }

    private var content: some View {
        Group {
            if store.models.isEmpty {
                SetupView()
            } else {
                MainView()
            }
        }
        .environment(store)
        .environment(session)
        .preferredColorScheme(.dark)
        .tint(Theme.mint)
        .task(id: store.selected?.id) { session.load(store.selected) }
        // The screen stays on through a download (it stops if the phone locks: its URL session
        // is not a background one), the model's load, a session and runs from the Mac.
        .onChange(of: store.isDownloading || session.phase == .loading || session.isActive || session.stayAwake) {
            _, awake in
            Platform.keepAwake(awake)
        }
        // Runs from the Mac (`devicectl device process launch … --console`): each turn and
        // the session's summary go to the console, and `-showDetails YES` keeps the session's
        // measurements (`SessionLog`).
        .task(id: session.phase) {
            // `--file NAME` translates Documents/NAME once the model is ready, as the Mac
            // app's `live.py --file`.
            let args = ProcessInfo.processInfo.arguments
            guard session.phase == .ready, !launchRunDone, let i = args.firstIndex(of: "--file"), i + 1 < args.count
            else { return }
            launchRunDone = true
            session.translate(file: Platform.folder.appending(path: args[i + 1]))
        }
        .task {
            // `--remote`: the Mac starts and stops listening, as taps on the button would
            // (`devicectl device notification post --name com.huybik.speechlive.start`, or
            // `.stop`), and the phone stays awake between sessions.
            guard ProcessInfo.processInfo.arguments.contains("--remote") else { return }
            session.stayAwake = true
            for await name in Remote.notifications() {
                switch name {
                case Remote.start: if session.phase == .ready { session.toggle() }
                default: session.stop()
                }
            }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            #if os(iOS)
            case .background: session.leaveForeground()
            #endif
            case .active:
                store.refresh()  // a folder may have been copied in through Files
                session.load(store.selected)  // the model left memory with the app
            default: break
            }
        }
        #if os(macOS)
        // Quitting (or closing the window) mid-session keeps the turn in progress in its files.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            session.cancel()
        }
        #endif
    }
}

#if os(macOS)
/// Closing the window quits the app, so the model leaves memory with it.
final class MacDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
#endif

/// Darwin notifications from the Mac, for runs without a hand on the phone.
private enum Remote {
    static let start = "com.huybik.speechlive.start"
    static let stop = "com.huybik.speechlive.stop"
    nonisolated(unsafe) private static var continuation: AsyncStream<String>.Continuation?

    static func notifications() -> AsyncStream<String> {
        AsyncStream { continuation in
            Remote.continuation = continuation
            for name in [start, stop] {
                CFNotificationCenterAddObserver(
                    CFNotificationCenterGetDarwinNotifyCenter(), nil,
                    { _, _, name, _, _ in
                        if let name { Remote.continuation?.yield(name.rawValue as String) }
                    }, name as CFString, nil, .deliverImmediately)
            }
        }
    }
}
