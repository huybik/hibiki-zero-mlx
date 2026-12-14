import Foundation

#if os(iOS)
import UIKit

typealias PlatformView = UIView
typealias PlatformColor = UIColor
#else
import AppKit

typealias PlatformView = NSView
typealias PlatformColor = NSColor
#endif

/// What differs between the iPhone and the Mac, where the same app runs for testing: the folder
/// that holds the models and sessions, the names the screen uses for them, and the calls that
/// keep the device awake, copy text and open the microphone's privacy settings.
enum Platform {
    #if os(iOS)
    static let device = "iPhone"
    /// The device in running text ("the phone's own voice").
    static let deviceShort = "phone"
    /// The app's Documents, which Files shows.
    static let folder = URL.documentsDirectory
    static let folderName = "Files › On My iPhone › Speech Live"
    #else
    static let device = "Mac"
    static let deviceShort = "Mac"
    static let folder = URL.documentsDirectory.appending(path: "Speech Live")
    static let folderName = "Documents › Speech Live"
    #endif

    #if os(macOS)
    nonisolated(unsafe) private static var activity: NSObjectProtocol?
    #endif

    /// Keeps the screen on, and on the Mac keeps App Nap from slowing the model in a window
    /// left behind others.
    @MainActor static func keepAwake(_ on: Bool) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = on
        #else
        if on, activity == nil {
            activity = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .idleDisplaySleepDisabled], reason: "Speech Live is translating")
        } else if !on, let current = activity {
            ProcessInfo.processInfo.endActivity(current)
            activity = nil
        }
        #endif
    }

    @MainActor static func copy(_ text: String) {
        #if os(iOS)
        UIPasteboard.general.string = text
        #else
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        #endif
    }

    @MainActor static func openMicrophoneSettings() {
        #if os(iOS)
        UIApplication.shared.open(URL(string: UIApplication.openSettingsURLString)!)
        #else
        NSWorkspace.shared.open(
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
        #endif
    }
}
