import AppKit
import FreefallClient
import FreefallCore
import ServiceManagement
import SwiftUI

/// Settings: 700 x 520, sidebar + grouped forms.
struct SettingsView: View {
    enum Pane: String, CaseIterable, Identifiable {
        case general = "General", voice = "Voice", models = "Models", safety = "Safety", shortcuts = "Shortcuts", privacy = "Privacy", about = "About"
        var id: String { rawValue }
        var icon: (String, Color) {
            switch self {
            case .general: return ("gearshape.fill", .gray)
            case .voice: return ("mic.fill", P.canopy)
            case .models: return ("cpu", P.sky)
            case .safety: return ("shield.fill", P.hold)
            case .shortcuts: return ("command", .gray)
            case .privacy: return ("lock.fill", P.landed)
            case .about: return ("info", .gray)
            }
        }
    }

    @ObservedObject var state: AppState
    @StateObject var perms = PermissionsModel()
    @State var pane: Pane? = .general
    @State var launchAtLogin = SMAppService.mainApp.status == .enabled
    @State var loginError: String?
    @State var shortcutNote: String?

    var body: some View {
        NavigationSplitView {
            List(Pane.allCases, selection: $pane) { p in
                Label {
                    Text(p.rawValue).font(T.body)
                } icon: {
                    Image(systemName: p.icon.0).font(.system(size: 10, weight: .semibold)).foregroundStyle(.white)
                        .frame(width: 20, height: 20)
                        .background(RoundedRectangle(cornerRadius: 5).fill(p.icon.1.opacity(0.85)))
                }
                .tag(p)
            }
            .navigationSplitViewColumnWidth(170)
        } detail: {
            Group {
                switch pane ?? .general {
                case .general: general
                case .models: models
                case .safety: safety
                case .privacy: privacy
                case .shortcuts: shortcuts
                case .voice: voice
                case .about: about
                }
            }
            .formStyle(.grouped)
            .toggleStyle(CanopySwitch())
            .safeAreaInset(edge: .top, spacing: 0) {
                Text((pane ?? .general).rawValue).font(T.title).foregroundStyle(P.ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 20).padding(.top, 14)
            }
        }
        .tint(P.canopy)
        .frame(width: 700, height: 520)
    }

    var general: some View {
        Form {
            Section(header: FormHeader("Behaviour")) {
                LabeledContent("Input mode") {
                    ModeSegments(mode: $state.mode, driveAllowed: state.driveConsent).frame(width: 250)
                }
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Speed")
                        Spacer()
                        Text("Careful").font(T.caption).foregroundStyle(P.ink3)
                        Slider(value: $state.speed, in: 0...1, step: 0.5).frame(width: 150)
                        Text("Fast").font(T.caption).foregroundStyle(P.ink3)
                    }
                    Text("Careful waits for the screen to settle after every step.").font(T.callout).foregroundStyle(P.ink2)
                }
                Toggle("Show overlay", isOn: $state.showBuddy)
                if state.showBuddy {
                    LabeledContent("Overlay style") {
                        Picker("", selection: $state.overlayStyle) {
                            Text("Top center (no cursor)").tag(BuddyModel.OverlayStyle.topCenter)
                            Text("Floating buddy").tag(BuddyModel.OverlayStyle.buddy)
                        }
                        .labelsHidden()
                        .frame(width: 190)
                    }
                    if state.overlayStyle == .buddy {
                        Toggle("Follow my cursor when idle", isOn: $state.followCursor)
                    }
                }
                Toggle("Always listen (start Live mode on launch)", isOn: $state.autoStartLive)
                Toggle("Launch Freefall at login", isOn: Binding(
                    get: { launchAtLogin },
                    set: { on in
                        do {
                            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
                            launchAtLogin = SMAppService.mainApp.status == .enabled
                            loginError = nil
                        } catch {
                            launchAtLogin = SMAppService.mainApp.status == .enabled
                            loginError = "Install Freefall in /Applications to enable Launch at login."
                        }
                    }
                ))
                if let loginError {
                    Text(loginError).font(T.caption).foregroundStyle(P.hold)
                }
            }
            safetySection
            brainSection
        }
    }

    var safetySection: some View {
        Section(header: FormHeader("Safety")) {
            Toggle("Confirm before sending, deleting or paying", isOn: $state.confirmRisky)
            Stepper(value: $state.countdown, in: 1...10) {
                HStack { Text("Countdown"); Spacer(); Text("\(state.countdown) s").font(T.mono.monospacedDigit()).foregroundStyle(P.ink2) }
            }
            Toggle(isOn: $state.driveConsent) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Allow Drive mode")
                    Text("Drive uses your real mouse and keyboard. Press Esc twice to stop.").font(T.callout).foregroundStyle(P.ink2)
                }
            }
            LabeledContent("Stop") { Text("Esc twice, always on").foregroundStyle(P.ink2) }
        }
    }

    var brainSection: some View {
        Section(header: FormHeader("Brain")) {
            LabeledContent("Brain") {
                HStack(spacing: 8) {
                    statusDot
                    TextField("", text: $state.brainURL).font(T.mono).textFieldStyle(.roundedBorder).frame(width: 230)
                    if case .unreachable = state.status { Button("Retry") { state.connect() } }
                }
            }
            if let note = state.brainNote {
                Text(note).font(T.callout).foregroundStyle(P.ink2).textSelection(.enabled)
            }
            Toggle(isOn: $state.autoStartBrain) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Start the brain automatically")
                    Text("When nothing answers at a local brain URL, Freefall starts one with your model and keys.")
                        .font(T.callout).foregroundStyle(P.ink2)
                }
            }
            LabeledContent("Provider and model") {
                HStack {
                    Picker("", selection: Binding(get: { state.provider }, set: { name in
                        state.provider = name
                        state.model = BrainLaunch.provider(named: name).defaultModel
                        state.brainSettingsChanged()
                    })) {
                        ForEach(BrainLaunch.providers, id: \.name) { Text($0.name).tag($0.name) }
                    }.labelsHidden().frame(width: 110)
                    TextField("", text: $state.model).font(T.mono).textFieldStyle(.roundedBorder).frame(width: 130)
                        .onSubmit { state.brainSettingsChanged() }
                }
            }
            LabeledContent("Live mode model") {
                HStack(spacing: 6) {
                    TextField("gemini-live:gemini-4-live", text: $state.liveProvider)
                        .font(T.mono).textFieldStyle(.roundedBorder).frame(width: 210)
                        .onSubmit { state.liveProvider = LiveProviders.forApp(state.liveProvider) }
                    Menu {
                        Button("Gemini 4 Live (default)") { state.liveProvider = LiveProviders.appDefault }
                        Button("OpenAI Realtime") { state.liveProvider = "openai-realtime:gpt-realtime" }
                    } label: {
                        Image(systemName: "chevron.down.circle").foregroundStyle(P.ink2)
                    }
                    .menuStyle(.borderlessButton).fixedSize()
                }
            }
        }
    }

    var statusDot: some View {
        let (text, color): (String, Color) = {
            switch state.status {
            case .connected: return ("Connected", P.landed)
            case .connecting: return ("Connecting", P.hold)
            case .unreachable: return ("Not reachable", P.cutaway)
            case .off: return ("Not connected", P.ink3)
            }
        }()
        return HStack(spacing: 5) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(text).font(T.caption).foregroundStyle(P.ink2)
        }
    }

    @State var keyDraft = ""
    @State var keyAccount = "OPENAI_API_KEY"
    @State var keySaved = false
    @State var replacing = false
    @State var saveFailed = false

    var models: some View {
        Form {
            brainSection
            Section(header: FormHeader("API keys")) {
                Picker("Key", selection: $keyAccount) {
                    ForEach(BrainLaunch.keyAccounts, id: \.self) { Text($0).font(T.mono) }
                }
                .onChange(of: keyAccount) { _, _ in
                    replacing = false
                    saveFailed = false
                    keyDraft = ""
                }
                if KeychainStore.has(account: keyAccount) && !replacing {
                    LabeledContent("Saved in Keychain") {
                        Button("Replace") { replacing = true }
                    }
                } else {
                    HStack {
                        SecureField("Paste the key", text: $keyDraft)
                        Button("Save") {
                            saveFailed = !KeychainStore.save(keyDraft.trimmingCharacters(in: .whitespacesAndNewlines), account: keyAccount)
                            guard !saveFailed else { return }
                            replacing = false
                            keyDraft = ""
                            keySaved.toggle()
                            state.brainSettingsChanged()
                        }.disabled(keyDraft.isEmpty)
                    }
                }
                if saveFailed { Text("Could not save to Keychain. Try again.").foregroundStyle(.red) }
                Text("Keys stay in your login Keychain. Freefall hands them to the brain it starts on this Mac; they are never written to files. A brain you start yourself reads environment variables.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
            .id(keySaved)
        }
    }

    var safety: some View { Form { safetySection } }

    var privacy: some View {
        Form {
            Section(header: FormHeader("What the model sees")) {
                Toggle("Let the model see Freefall", isOn: $state.letModelSeeFreefall)
                Text("Off: the buddy, pills and popover are hidden from screen capture.").font(T.callout).foregroundStyle(P.ink2)
            }
            Section(header: FormHeader("Permissions")) {
                permissionRow("Screen Recording", perms.screen, "Privacy_ScreenCapture")
                permissionRow("Accessibility", perms.accessibility, "Privacy_Accessibility")
                permissionRow("Microphone", perms.microphone, "Privacy_Microphone")
            }
        }
        .onAppear { perms.poll() }
        .onDisappear { perms.stop() }
    }

    func permissionRow(_ name: String, _ ok: Bool, _ pane: String) -> some View {
        LabeledContent(name) {
            HStack {
                Image(systemName: ok ? "checkmark.circle.fill" : "circle").foregroundStyle(ok ? P.landed : P.ink3)
                Button("Open") { PermissionsModel.open(pane) }
            }
        }
    }

    var shortcuts: some View {
        Form {
            Section(header: FormHeader("Global shortcuts")) {
                LabeledContent("Push to talk") {
                    HStack(spacing: 8) {
                        ShortcutRecorder(
                            shortcut: Binding(
                                get: { state.pushToTalkShortcut },
                                set: { next in
                                    guard let next else { return }
                                    if next == state.toggleLiveShortcut {
                                        shortcutNote = "Already assigned to Toggle Live mode."
                                        return
                                    }
                                    shortcutNote = nil
                                    state.pushToTalkShortcut = next
                                }
                            ),
                            allowClear: false,
                            onRecordingChange: { state.recordingShortcut = $0 }
                        )
                        if state.pushToTalkShortcut != .defaultPushToTalk {
                            Button("Reset") {
                                shortcutNote = nil
                                state.pushToTalkShortcut = .defaultPushToTalk
                            }
                            .buttonStyle(LinkButton())
                        }
                    }
                }
                LabeledContent("Toggle Live mode") {
                    HStack(spacing: 8) {
                        ShortcutRecorder(
                            shortcut: Binding(
                                get: { state.toggleLiveShortcut },
                                set: { next in
                                    if let next, next == state.pushToTalkShortcut {
                                        shortcutNote = "Already assigned to Push to talk."
                                        return
                                    }
                                    shortcutNote = nil
                                    state.toggleLiveShortcut = next
                                }
                            ),
                            allowClear: true,
                            onRecordingChange: { state.recordingShortcut = $0 }
                        )
                        if state.toggleLiveShortcut != .defaultToggleLive {
                            Button("Reset") {
                                shortcutNote = nil
                                state.toggleLiveShortcut = .defaultToggleLive
                            }
                            .buttonStyle(LinkButton())
                        }
                    }
                }
                if let shortcutNote {
                    Text(shortcutNote).font(T.caption).foregroundStyle(P.hold)
                }
                Text("Click a shortcut and press a new modifier + key combo (or a function key). Press Esc to cancel.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
            Section(header: FormHeader("Safety & confirmation (fixed)")) {
                LabeledContent("Stop everything") { Keycap(text: "Esc Esc") }
                LabeledContent("Confirm / cancel") { HStack { Keycap(text: "Return"); Keycap(text: "Esc") } }
            }
        }
        .onDisappear { state.recordingShortcut = false }
    }

    var voice: some View {
        Form {
            Section(header: FormHeader("Voice")) {
                LabeledContent("Microphone") { Text("System default").foregroundStyle(P.ink2) }
                LabeledContent("Format") { Text("24 kHz mono, 40 ms chunks").font(T.mono).foregroundStyle(P.ink2) }
                Text("The microphone opens only while you hold the talk keys.").font(T.callout).foregroundStyle(P.ink2)
            }
        }
    }

    var about: some View {
        Form {
            Section {
                HStack(spacing: 12) {
                    DropMark(size: 36)
                    VStack(alignment: .leading) {
                        Text("Freefall").font(T.title)
                        Text("Version \(Freefall.version). Open source, model-agnostic.").font(T.callout).foregroundStyle(P.ink2)
                    }
                }
            }
        }
    }
}

/// Interactive macOS shortcut recorder button using a local NSEvent key monitor.
struct ShortcutRecorder: View {
    @Binding var shortcut: Shortcut?
    var allowClear: Bool = false
    var onRecordingChange: (Bool) -> Void = { _ in }

    @State private var recording = false
    @State private var monitor: Any?

    var body: some View {
        HStack(spacing: 6) {
            Button {
                recording ? stopRecording() : startRecording()
            } label: {
                Text(recording ? "Press keys…" : (shortcut?.display ?? "Not set"))
                    .font(T.mono)
                    .foregroundStyle(recording ? P.canopy : (shortcut == nil ? P.ink3 : P.ink))
                    .padding(.horizontal, 8)
                    .frame(minWidth: 74, minHeight: 22)
                    .background(RoundedRectangle(cornerRadius: 6).fill(recording ? P.canopySoft : P.surface))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(recording ? P.canopy : P.hairlineStrong, lineWidth: recording ? 1.5 : 0.75))
            }
            .buttonStyle(.plain)
            .accessibilityLabel(recording ? "Recording shortcut, press keys" : "Record shortcut")

            if allowClear, shortcut != nil, !recording {
                Button {
                    shortcut = nil
                } label: {
                    Image(systemName: "xmark.circle.fill").font(.system(size: 12)).foregroundStyle(P.ink3)
                }
                .buttonStyle(.plain)
                .help("Clear shortcut")
                .accessibilityLabel("Clear shortcut")
            }
        }
        .onDisappear { stopRecording() }
    }

    private func startRecording() {
        stopRecording()
        recording = true
        onRecordingChange(true)
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let code = UInt32(event.keyCode)
            let mods = Self.carbonModifiers(from: event.modifierFlags)
            // Esc without modifiers cancels recording.
            if code == 53 && mods == 0 {
                stopRecording()
                return nil
            }
            // Delete/Backspace without modifiers clears optional shortcut.
            if allowClear && (code == 51 || code == 117) && mods == 0 {
                shortcut = nil
                stopRecording()
                return nil
            }
            let candidate = Shortcut(keyCode: code, modifiers: mods)
            if candidate.isValid {
                shortcut = candidate
                stopRecording()
                return nil
            }
            NSSound.beep()
            return nil
        }
    }

    private func stopRecording() {
        if let m = monitor {
            NSEvent.removeMonitor(m)
            monitor = nil
        }
        if recording {
            recording = false
            onRecordingChange(false)
        }
    }

    private static func carbonModifiers(from flags: NSEvent.ModifierFlags) -> UInt32 {
        var out: UInt32 = 0
        if flags.contains(.control) { out |= Shortcut.Mod.control }
        if flags.contains(.option) { out |= Shortcut.Mod.option }
        if flags.contains(.shift) { out |= Shortcut.Mod.shift }
        if flags.contains(.command) { out |= Shortcut.Mod.command }
        return out
    }
}
