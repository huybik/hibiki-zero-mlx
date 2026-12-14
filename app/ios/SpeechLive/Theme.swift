import SwiftUI

enum Theme {
    static let ink = Color(red: 0.027, green: 0.035, blue: 0.067)
    static let mint = Color(red: 0.24, green: 0.86, blue: 0.59)
    static let sky = Color(red: 0.49, green: 0.77, blue: 1.0)
    static let text = Color(red: 0.95, green: 0.96, blue: 0.97)
    static let muted = Color(red: 0.58, green: 0.61, blue: 0.67)
    static let coral = Color(red: 1.0, green: 0.45, blue: 0.43)
    static let accent = LinearGradient(colors: [mint, sky], startPoint: .topLeading, endPoint: .bottomTrailing)

    /// A still mesh of deep blues with a hint of teal: drawn once, so the GPU stays with the model.
    static var background: some View {
        MeshGradient(
            width: 3, height: 3,
            points: [
                [0, 0], [0.5, 0], [1, 0],
                [0, 0.5], [0.62, 0.42], [1, 0.5],
                [0, 1], [0.5, 1], [1, 1],
            ],
            colors: [
                Color(red: 0.05, green: 0.07, blue: 0.14), Color(red: 0.03, green: 0.05, blue: 0.10), ink,
                Color(red: 0.02, green: 0.10, blue: 0.11), Color(red: 0.06, green: 0.08, blue: 0.17), ink,
                ink, Color(red: 0.03, green: 0.09, blue: 0.10), Color(red: 0.05, green: 0.05, blue: 0.12),
            ]
        )
        .ignoresSafeArea()
    }
}

extension View {
    /// Liquid Glass where the system has it, a frosted material before.
    @ViewBuilder
    func glass<S: Shape>(_ shape: S) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(.white.opacity(0.08), lineWidth: 1))
        }
    }
}

extension View {
    /// A flat translucent surface, as the glass looks over the still background, for surfaces that
    /// change or hold something moving while the model runs (a card grows with each word; the dock
    /// holds the orb). The render server redraws glass under every change, and its
    /// GPU time is the model's encoder's: in a session the glass took 192 ms of GPU a second,
    /// these fills 23.
    func panel<S: InsettableShape>(_ shape: S) -> some View {
        background(.white.opacity(0.07), in: shape)
            .overlay(shape.strokeBorder(.white.opacity(0.1), lineWidth: 1))
    }
}

/// Buttons sink a little under the finger.
struct PressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.93 : 1)
            .animation(.spring(response: 0.25, dampingFraction: 0.6), value: configuration.isPressed)
    }
}
