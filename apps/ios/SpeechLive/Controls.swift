import SwiftUI

/// What the microphone button shows.
enum OrbMode: Equatable {
    case off  // tap to start
    case loading
    case listening  // waiting for speech: the model rests
    case hearing  // the voice gate is open: speech, or a pause inside it
    case translating  // the model finishes a turn
    case finishing  // stopped; the last turn plays out

    var symbol: String {
        switch self {
        case .off, .listening: "mic.fill"
        case .loading: "hourglass"
        case .hearing: "waveform"
        case .translating: "text.bubble.fill"
        case .finishing: "ellipsis"
        }
    }

    var spins: Bool { self == .loading || self == .translating || self == .finishing }
}

/// The big round button: a glowing mint start button at rest; while a session runs, halos that
/// swell with your voice, and a turning ring while the model finishes a turn.
struct MicOrb: View {
    let mode: OrbMode
    /// The microphone's level (0–1) the halos swell to while hearing.
    let level: Float
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                if mode == .off {
                    Circle().fill(Theme.mint.opacity(0.35)).frame(width: 92, height: 92).blur(radius: 22)
                } else {
                    OrbMotion(mode: mode, level: level)
                }
                face
            }
            .frame(width: 150, height: 150)
            .animation(.spring(response: 0.45, dampingFraction: 0.75), value: mode)
        }
        .buttonStyle(PressStyle())
        .accessibilityLabel(mode == .off ? "Start translating" : "Stop translating")
    }

    private var tint: Color { mode == .hearing ? Theme.sky : Theme.mint }

    /// The button itself; its glow (a shadow, redrawn whenever anything near it moves) only at
    /// rest, where the halos are gone.
    private var face: some View {
        let off = mode == .off
        return ZStack {
            Circle()
                .fill(off ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(Color.white.opacity(0.07)))
                .overlay(Circle().stroke(tint.opacity(off ? 0 : 0.55), lineWidth: 1.5))
                .frame(width: 88, height: 88)
                .shadow(color: tint.opacity(off ? 0.5 : 0), radius: off ? 16 : 0)
            Image(systemName: mode.symbol)
                .font(.system(size: 30, weight: .semibold))
                .foregroundStyle(off ? Theme.ink : Theme.text)
                .contentTransition(.symbolEffect(.replace))
        }
    }
}

#if os(iOS)
private struct OrbMotion: UIViewRepresentable {
    let mode: OrbMode
    let level: Float

    func makeUIView(context: Context) -> OrbMotionView { OrbMotionView() }
    func updateUIView(_ view: OrbMotionView, context: Context) { view.show(mode: mode, level: level) }
}
#else
private struct OrbMotion: NSViewRepresentable {
    let mode: OrbMode
    let level: Float

    func makeNSView(context: Context) -> OrbMotionView { OrbMotionView() }
    func updateNSView(_ view: OrbMotionView, context: Context) { view.show(mode: mode, level: level) }
}
#endif

/// The orb's halos and ring as plain layers. The halos take each new level of the voice, 12.5
/// times a second while someone speaks; the ring, an arc drawn once, is turned by Core Animation
/// in the render server, so the app does nothing per frame.
final class OrbMotionView: PlatformView {
    /// The halos' opacity, their scale at rest, and how far the voice swells them: at most to 78 pt
    /// from the center, inside the dock.
    private static let halos: [(opacity: CGFloat, scale: CGFloat, swell: CGFloat)] = [(0.16, 1.1, 0.35), (0.07, 1.3, 0.4)]
    private let circles = halos.map { _ in CALayer() }
    private let ring = CALayer()
    private var hearing: Bool?
    private var swell: CGFloat = -1
    private var spinning = false

    init() {
        super.init(frame: .zero)
        #if os(iOS)
        isUserInteractionEnabled = false
        let layer = layer
        #else
        let layer = CALayer()
        self.layer = layer  // hosts the halos and the ring, as a UIView's own layer does
        wantsLayer = true
        #endif
        for circle in circles {
            circle.bounds = CGRect(x: 0, y: 0, width: 92, height: 92)
            circle.cornerRadius = 46
            layer.addSublayer(circle)
        }
        ring.bounds = CGRect(x: 0, y: 0, width: 111, height: 111)
        ring.isHidden = true
        layer.addSublayer(ring)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    #if os(iOS)
    override func layoutSubviews() {
        super.layoutSubviews()
        centerLayers()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        guard window != nil else { return }
        drawRing(scale: traitCollection.displayScale)
    }
    #else
    override func layout() {
        super.layout()
        centerLayers()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard let window else { return }
        drawRing(scale: window.backingScaleFactor)
    }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }  // taps go to the button
    #endif

    private func centerLayers() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        for circle in circles { circle.position = center }
        ring.position = center
        CATransaction.commit()
    }

    private func drawRing(scale: CGFloat) {
        guard ring.contents == nil else { return }
        let renderer = ImageRenderer(
            content: Circle()
                .trim(from: 0, to: 0.7)
                .stroke(
                    AngularGradient(colors: [Theme.mint.opacity(0), Theme.mint, Theme.sky], center: .center),
                    style: StrokeStyle(lineWidth: 3, lineCap: .round)
                )
                .frame(width: 108, height: 108)
                .padding(1.5))
        renderer.scale = scale
        ring.contents = renderer.cgImage
        ring.contentsScale = renderer.scale
    }

    func show(mode: OrbMode, level: Float) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if hearing != (mode == .hearing) {
            hearing = mode == .hearing
            let tint = PlatformColor(mode == .hearing ? Theme.sky : Theme.mint)
            for (circle, halo) in zip(circles, Self.halos) {
                circle.backgroundColor = tint.withAlphaComponent(halo.opacity).cgColor
            }
        }
        let swell = mode == .hearing ? CGFloat(level) : 0
        if swell != self.swell {
            self.swell = swell
            for (circle, halo) in zip(circles, Self.halos) {
                let scale = halo.scale + halo.swell * swell
                circle.transform = CATransform3DMakeScale(scale, scale, 1)
            }
        }
        if mode.spins != spinning {
            spinning = mode.spins
            ring.isHidden = !spinning
            if spinning {
                let turn = CABasicAnimation(keyPath: "transform.rotation.z")
                turn.fromValue = 0
                turn.toValue = 2 * Double.pi
                turn.duration = 2 * .pi / 2.4
                turn.repeatCount = .infinity
                turn.isRemovedOnCompletion = false  // iOS drops the others when the app leaves the screen
                turn.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 30, preferred: 30)
                ring.add(turn, forKey: "turn")
            } else {
                ring.removeAnimation(forKey: "turn")
            }
        }
        CATransaction.commit()
    }
}

/// A small round glass button.
struct RoundButton: View {
    let symbol: String
    let label: String
    var dimmed = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            RoundFace(symbol: symbol, dimmed: dimmed)
        }
        .buttonStyle(PressStyle())
        .accessibilityLabel(label)
    }
}

/// The look of `RoundButton`, for a menu's button too.
struct RoundFace: View {
    let symbol: String
    var dimmed = false

    var body: some View {
        Image(systemName: symbol)
            .font(.system(size: 18, weight: .semibold))
            .foregroundStyle(dimmed ? Theme.muted : Theme.text)
            .contentTransition(.symbolEffect(.replace))
            .frame(width: 50, height: 50)
            .panel(Circle())
    }
}
