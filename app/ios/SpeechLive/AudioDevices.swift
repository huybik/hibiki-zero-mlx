#if os(macOS)
import AVFoundation
import AudioToolbox
import CoreAudio
import Observation

/// A sound device of the Mac, as the speaker button's menu lists it for the microphone and the speaker.
struct AudioDevice: Hashable, Identifiable {
    let id: AudioDeviceID
    /// Stays the same across reconnections, which give a device a new `id`.
    let uid: String
    let name: String
    /// Plays into the ears: Bluetooth, or the headphone jack.
    let headphones: Bool
}

/// The microphone and speaker a session uses: the ones chosen in the speaker button's menu, nil for the system's
/// default.
struct AudioRoute {
    var microphone: AudioDevice?
    var speaker: AudioDevice?
}

/// The Mac's sound devices, read from Core Audio.
///
/// While a voice processing unit exists, Core Audio adds devices of its own to the process: a
/// `VPAUAggregateAudioDevice-…` and, on every output device, an input stream with the output's
/// own channels (its echo reference), of terminal type speaker or headphones, or unknown on the
/// built-in speakers. Neither opens as a microphone (-10851, 'bfmt'), so neither is listed.
enum AudioDevices {
    static func inputs() -> [AudioDevice] { all().filter(hearsSound) }
    static func outputs() -> [AudioDevice] { all().filter { !streams($0.id, kAudioObjectPropertyScopeOutput).isEmpty } }

    static func defaultInput() -> AudioDevice? { systemDevice(kAudioHardwarePropertyDefaultInputDevice) }
    static func defaultOutput() -> AudioDevice? { systemDevice(kAudioHardwarePropertyDefaultOutputDevice) }

    private static func all() -> [AudioDevice] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        let system = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &ids) == noErr else { return [] }
        return ids.compactMap(device).filter { !$0.uid.hasPrefix("VPAUAggregateAudioDevice") }
    }

    /// An input stream that is not voice processing's echo reference.
    private static func hearsSound(_ device: AudioDevice) -> Bool {
        let plays = !streams(device.id, kAudioObjectPropertyScopeOutput).isEmpty
        return streams(device.id, kAudioObjectPropertyScopeInput).contains { stream in
            var terminal: UInt32 = 0
            _ = get(stream, kAudioStreamPropertyTerminalType, &terminal)
            return !outputTerminals.contains(terminal) && !(terminal == kAudioStreamTerminalTypeUnknown && plays)
        }
    }

    private static let outputTerminals: Set<UInt32> = [
        kAudioStreamTerminalTypeSpeaker, kAudioStreamTerminalTypeHeadphones, kAudioStreamTerminalTypeLFESpeaker,
        kAudioStreamTerminalTypeReceiverSpeaker,
    ]

    private static func systemDevice(_ selector: AudioObjectPropertySelector) -> AudioDevice? {
        var id = AudioDeviceID(0)
        guard get(AudioObjectID(kAudioObjectSystemObject), selector, &id) == noErr else { return nil }
        return device(id)
    }

    private static func device(_ id: AudioDeviceID) -> AudioDevice? {
        var name: Unmanaged<CFString>?
        var uid: Unmanaged<CFString>?
        let named = get(id, kAudioObjectPropertyName, &name) == noErr
        let identified = get(id, kAudioDevicePropertyDeviceUID, &uid) == noErr
        // Take both before guarding: Swift's `guard` short-circuits, which would leak `uid` if `name` failed.
        let resolvedName = named ? name?.takeRetainedValue() as String? : nil
        let resolvedUID = identified ? uid?.takeRetainedValue() as String? : nil
        guard let name = resolvedName, let uid = resolvedUID else { return nil }
        var transport: UInt32 = 0
        _ = get(id, kAudioDevicePropertyTransportType, &transport)
        var source: UInt32 = 0
        let jack = get(id, kAudioDevicePropertyDataSource, &source, scope: kAudioObjectPropertyScopeOutput) == noErr
            && source == kHeadphonesDataSource
        let bluetooth = [kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE].contains(transport)
        return AudioDevice(id: id, uid: uid, name: name, headphones: bluetooth || jack)
    }

    /// The built-in output's data source while headphones are in its jack ('hdpn').
    private static let kHeadphonesDataSource: UInt32 = 0x6864_706E

    private static func streams(_ id: AudioDeviceID, _ scope: AudioObjectPropertyScope) -> [AudioStreamID] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr, size > 0 else { return [] }
        var ids = [AudioStreamID](repeating: 0, count: Int(size) / MemoryLayout<AudioStreamID>.size)
        guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, &ids) == noErr else { return [] }
        return ids
    }

    private static func get<T>(
        _ id: AudioObjectID, _ selector: AudioObjectPropertySelector, _ value: inout T,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) -> OSStatus {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var size = UInt32(MemoryLayout<T>.size)
        return AudioObjectGetPropertyData(id, &address, 0, nil, &size, &value)
    }
}

/// The connected devices and the system's defaults, kept current as devices come and go, for the
/// speaker button's menu. Its listeners hold it for the app's life.
@MainActor @Observable
final class DeviceList {
    private(set) var inputs = AudioDevices.inputs()
    private(set) var outputs = AudioDevices.outputs()
    private(set) var defaultInput = AudioDevices.defaultInput()
    private(set) var defaultOutput = AudioDevices.defaultOutput()

    init() {
        let selectors = [
            kAudioHardwarePropertyDevices, kAudioHardwarePropertyDefaultInputDevice,
            kAudioHardwarePropertyDefaultOutputDevice,
        ]
        for selector in selectors {
            var address = AudioObjectPropertyAddress(
                mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            AudioObjectAddPropertyListener(
                AudioObjectID(kAudioObjectSystemObject), &address, Self.changed, Unmanaged.passRetained(self).toOpaque())
        }
    }

    /// On a Core Audio thread.
    private static let changed: AudioObjectPropertyListenerProc = { _, _, _, refCon in
        let list = Unmanaged<DeviceList>.fromOpaque(refCon!).takeUnretainedValue()
        DispatchQueue.main.async { MainActor.assumeIsolated { list.refresh() } }
        return noErr
    }

    /// Sets only what changed, so the menus redraw only then.
    private func refresh() {
        let inputs = AudioDevices.inputs(), outputs = AudioDevices.outputs()
        let defaultInput = AudioDevices.defaultInput(), defaultOutput = AudioDevices.defaultOutput()
        if inputs != self.inputs { self.inputs = inputs }
        if outputs != self.outputs { self.outputs = outputs }
        if defaultInput != self.defaultInput { self.defaultInput = defaultInput }
        if defaultOutput != self.defaultOutput { self.defaultOutput = defaultOutput }
    }
}

/// The Mac's microphone and speaker, on Core Audio's own units: AVAudioEngine runs voice
/// processing on chosen devices only in part (for most pairs no sound comes), while Apple's voice
/// processing unit, given its devices before it starts, takes any pair. The engine renders the
/// speaker's audio in its manual rendering mode; these units play it, and hand on what the
/// microphone hears.
///
/// With voice processing, one unit has both devices, and both its sides at the engine's format:
/// it takes no output rate other than its input's. Without it (headphones, or a file's session,
/// which has no microphone), one plain unit plays, and another listens at the device's own rate,
/// since a plain unit's input loses audio when it converts the rate.
final class DeviceAudio {
    typealias Handler = (AVAudioPCMBuffer, AVAudioTime) -> Void

    let microphone: AudioDevice?
    let speaker: AudioDevice
    /// Removes the speaker's echo from what the microphone hears; headphones leave none to remove.
    var processing: Bool { microphone != nil && !speaker.headphones }

    private let format: AVAudioFormat
    private let renderBlock: AVAudioEngineManualRenderingBlock
    private let onInput: Handler
    private let onOutput: Handler
    private let onFailure: (String) -> Void
    private var units: [AudioUnit] = []
    private var input: (unit: AudioUnit, buffer: AVAudioPCMBuffer)?
    private var inputSample: AVAudioFramePosition = 0  // on the I/O thread
    private var outputSample: AVAudioFramePosition = 0
    private var renderFailed = false  // on the I/O thread: reported once
    private let queue = DispatchQueue(label: "device audio", qos: .userInteractive)
    private var listening: Bool  // on `queue`
    private var heard = false  // on `queue`: a microphone buffer came
    private var watching = false  // on main: the device list's listener is on

    /// The devices `route` chooses, else the system's defaults; with `microphone` false, only a
    /// speaker. `onInput` and `onOutput` get the microphone's and the speaker's buffers on a queue
    /// of their own; `onFailure` says why the audio stopped, on the main queue.
    init(
        route: AudioRoute, microphone: Bool, format: AVAudioFormat, render: @escaping AVAudioEngineManualRenderingBlock,
        onInput: @escaping Handler, onOutput: @escaping Handler, onFailure: @escaping (String) -> Void
    ) throws {
        guard let speaker = route.speaker ?? AudioDevices.defaultOutput() else { throw AudioError.noSpeaker }
        if microphone {
            guard let device = route.microphone ?? AudioDevices.defaultInput() else { throw AudioError.noMicrophone }
            self.microphone = device
        } else {
            self.microphone = nil
        }
        self.speaker = speaker
        self.format = format
        renderBlock = render
        self.onInput = onInput
        self.onOutput = onOutput
        self.onFailure = onFailure
        listening = microphone
    }

    func start() throws {
        do {
            try makeUnits()
            for unit in units {
                try check(AudioUnitInitialize(unit))
                try check(AudioOutputUnitStart(unit))
            }
        } catch {
            stop()
            throw error
        }
        watchDevices()
        if let microphone { expectSound(from: microphone) }
    }

    /// The microphone's buffers stop; the speaker plays on.
    func stopMicrophone() {
        queue.sync { listening = false }
        guard !processing, let unit = input?.unit else { return }  // voice processing listens as it plays
        dispose(unit)
        units.removeAll { $0 == unit }
        input = nil
    }

    deinit {
        if watching {
            var address = Self.devicesAddress
            AudioObjectRemovePropertyListener(
                AudioObjectID(kAudioObjectSystemObject), &address, Self.devicesChanged, Unmanaged.passUnretained(self).toOpaque())
        }
        units.forEach(dispose)
    }

    func stop() {
        if watching {
            var address = Self.devicesAddress
            AudioObjectRemovePropertyListener(
                AudioObjectID(kAudioObjectSystemObject), &address, Self.devicesChanged, Unmanaged.passUnretained(self).toOpaque())
            watching = false
        }
        units.forEach(dispose)
        units = []
        queue.sync { listening = false }
    }

    private func makeUnits() throws {
        if processing, let microphone {
            let unit = try makeUnit(kAudioUnitSubType_VoiceProcessingIO)
            try set(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, UInt32(1))
            try set(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 1, microphone.id)
            try set(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, speaker.id)
            // The model's own level stage sets the level; other apps' sound stays as loud as it was.
            try set(unit, kAUVoiceIOProperty_VoiceProcessingEnableAGC, kAudioUnitScope_Global, 0, UInt32(0))
            try set(
                unit, kAUVoiceIOProperty_OtherAudioDuckingConfiguration, kAudioUnitScope_Global, 0,
                AUVoiceIOOtherAudioDuckingConfiguration(mEnableAdvancedDucking: false, mDuckingLevel: .min))
            try listen(on: unit, format: format)
            try play(on: unit)
            return
        }
        let speakerUnit = try makeUnit(kAudioUnitSubType_HALOutput)
        try set(speakerUnit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, speaker.id)
        try play(on: speakerUnit)
        guard let microphone else { return }
        let unit = try makeUnit(kAudioUnitSubType_HALOutput)
        try set(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, UInt32(1))
        try set(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, UInt32(0))
        try set(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, microphone.id)
        var hardware = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        try check(AudioUnitGetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &hardware, &size))
        guard hardware.mSampleRate > 0, let own = AVAudioFormat(standardFormatWithSampleRate: hardware.mSampleRate, channels: 1)
        else { throw AudioError.noMicrophone }
        try listen(on: unit, format: own)
    }

    private func makeUnit(_ subtype: OSType) throws -> AudioUnit {
        var description = AudioComponentDescription(
            componentType: kAudioUnitType_Output, componentSubType: subtype,
            componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
        guard let component = AudioComponentFindNext(nil, &description) else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_InvalidElement))
        }
        var unit: AudioUnit?
        try check(AudioComponentInstanceNew(component, &unit))
        units.append(unit!)
        return unit!
    }

    /// The microphone's side of `unit`: its audio in `format`, to `receive`.
    private func listen(on unit: AudioUnit, format: AVAudioFormat) throws {
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192) else { throw AudioError.noMicrophone }
        try set(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, format.streamDescription.pointee)
        try set(
            unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0,
            AURenderCallbackStruct(
                inputProc: { refCon, flags, time, bus, frames, _ in
                    Unmanaged<DeviceAudio>.fromOpaque(refCon).takeUnretainedValue().receive(flags, time, bus, frames)
                },
                inputProcRefCon: Unmanaged.passUnretained(self).toOpaque()))
        input = (unit, buffer)
    }

    /// The speaker's side of `unit`: the engine's audio, in its format, from `render`.
    private func play(on unit: AudioUnit) throws {
        try set(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, format.streamDescription.pointee)
        try set(
            unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0,
            AURenderCallbackStruct(
                inputProc: { refCon, _, time, _, frames, data in
                    Unmanaged<DeviceAudio>.fromOpaque(refCon).takeUnretainedValue().render(time, frames, data!)
                },
                inputProcRefCon: Unmanaged.passUnretained(self).toOpaque()))
    }

    /// On Core Audio's I/O thread: the microphone's frames, copied and handed on.
    private func receive(
        _ flags: UnsafeMutablePointer<AudioUnitRenderActionFlags>, _ time: UnsafePointer<AudioTimeStamp>,
        _ bus: UInt32, _ frames: UInt32
    ) -> OSStatus {
        guard let (unit, buffer) = input else { return noErr }
        guard frames <= buffer.frameCapacity else { return kAudioUnitErr_TooManyFramesToProcess }
        buffer.frameLength = frames
        let status = AudioUnitRender(unit, flags, time, bus, frames, buffer.mutableAudioBufferList)
        let when = AVAudioTime(hostTime: time.pointee.mHostTime, sampleTime: inputSample, atRate: buffer.format.sampleRate)
        inputSample += AVAudioFramePosition(frames)  // a lost buffer leaves its gap in the session audio
        guard status == noErr else { return status }
        guard let copy = Self.copy(buffer.audioBufferList, frames, buffer.format) else { return noErr }
        queue.async { [self] in
            guard listening else { return }
            heard = true
            onInput(copy, when)
        }
        return noErr
    }

    /// On Core Audio's I/O thread: the engine renders into the speaker's buffer, and a copy goes on.
    private func render(
        _ time: UnsafePointer<AudioTimeStamp>, _ frames: UInt32, _ data: UnsafeMutablePointer<AudioBufferList>
    ) -> OSStatus {
        var error: OSStatus = noErr
        let status = renderBlock(frames, data, &error)
        let when = AVAudioTime(hostTime: time.pointee.mHostTime, sampleTime: outputSample, atRate: format.sampleRate)
        outputSample += AVAudioFramePosition(frames)  // silence played leaves its gap in the session audio
        guard status == .success else {
            for buffer in UnsafeMutableAudioBufferListPointer(data) { memset(buffer.mData, 0, Int(buffer.mDataByteSize)) }
            if status == .error, !renderFailed {  // not `cannotDoInCurrentContext`, which passes
                renderFailed = true
                DispatchQueue.main.async { [onFailure] in onFailure("Stopped: the speaker's audio failed (\(error)).") }
            }
            return noErr
        }
        guard let copy = Self.copy(UnsafePointer(data), frames, format) else { return noErr }
        queue.async { [onOutput] in onOutput(copy, when) }
        return noErr
    }

    private static func copy(_ list: UnsafePointer<AudioBufferList>, _ frames: UInt32, _ format: AVAudioFormat)
        -> AVAudioPCMBuffer?
    {
        guard let copy = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
            let samples = list.pointee.mBuffers.mData?.assumingMemoryBound(to: Float.self)
        else { return nil }
        copy.frameLength = frames
        copy.floatChannelData![0].update(from: samples, count: Int(frames))
        return copy
    }

    private static var devicesAddress = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)

    /// A device the session uses taken away stops it. The function listener, not the block one:
    /// Swift hands Core Audio a new block on each call, so the block one is never removed.
    private func watchDevices() {
        var address = Self.devicesAddress
        watching = AudioObjectAddPropertyListener(
            AudioObjectID(kAudioObjectSystemObject), &address, Self.devicesChanged,
            Unmanaged.passUnretained(self).toOpaque()) == noErr
    }

    /// On a Core Audio thread; `stop` removes it before `self` goes.
    private static let devicesChanged: AudioObjectPropertyListenerProc = { _, _, _, refCon in
        let audio = Unmanaged<DeviceAudio>.fromOpaque(refCon!).takeUnretainedValue()
        DispatchQueue.main.async { audio.checkDevices() }
        return noErr
    }

    private func checkDevices() {
        guard watching else { return }  // stopped since the change
        let connected = Set((AudioDevices.inputs() + AudioDevices.outputs()).map(\.uid))
        if let gone = [microphone, speaker].compactMap({ $0 }).first(where: { !connected.contains($0.uid) }) {
            onFailure("Stopped: \(gone.name) was disconnected.")
        }
    }

    /// Voice processing takes some pairs of devices and gives no sound: say so, and stop. A
    /// Bluetooth microphone changing profile can take a few seconds to start.
    private func expectSound(from microphone: AudioDevice) {
        queue.asyncAfter(deadline: .now() + 6) { [weak self] in
            guard let self, self.listening, !self.heard else { return }
            let echo = self.processing ? " with echo removal on \(self.speaker.name)" : ""
            DispatchQueue.main.async { self.onFailure("Stopped: no sound came from \(microphone.name)\(echo).") }
        }
    }

    private func dispose(_ unit: AudioUnit) {
        AudioOutputUnitStop(unit)
        AudioUnitUninitialize(unit)
        AudioComponentInstanceDispose(unit)
    }

    private func set<T>(
        _ unit: AudioUnit, _ property: AudioUnitPropertyID, _ scope: AudioUnitScope, _ element: AudioUnitElement,
        _ value: T
    ) throws {
        var value = value
        try check(AudioUnitSetProperty(unit, property, scope, element, &value, UInt32(MemoryLayout<T>.size)))
    }
}

private func check(_ status: OSStatus) throws {
    if status != noErr { throw NSError(domain: NSOSStatusErrorDomain, code: Int(status)) }
}
#endif
