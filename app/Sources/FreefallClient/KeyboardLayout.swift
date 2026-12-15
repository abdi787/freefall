import Carbon
import Foundation
import FreefallCore

/// Maps characters to virtual key codes for the user's current keyboard
/// layout. Virtual key codes are positions, not letters: on AZERTY, code 0 is
/// "q", so `press cmd+a` must not send code 0 blindly (that would be cmd+q).
///
/// Carbon's TIS APIs assert that they run on the main thread, while `Executor`
/// runs on a background queue (`freefall.exec`). We therefore populate and
/// refresh the lookup table exclusively on the main thread (on warm-up and
/// whenever `kTISNotifySelectedKeyboardInputSourceChanged` fires) and read the
/// cached table lock-safely from any thread.
public final class KeyboardLayout {
    public static let shared = KeyboardLayout()

    private var cache: [String: UInt16] = [:]
    private var layoutID = ""
    private var warmed = false
    private let lock = NSLock()
    private var observer: NSObjectProtocol?

    private init() {
        let noteName = Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String)
        observer = DistributedNotificationCenter.default().addObserver(
            forName: noteName,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.refreshOnMain()
        }
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            DispatchQueue.main.async { [weak self] in self?.refreshOnMain() }
        }
    }

    deinit {
        if let observer { DistributedNotificationCenter.default().removeObserver(observer) }
    }

    /// Ensure the layout table is populated on the main thread before background execution.
    public func warmUp() {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            DispatchQueue.main.sync { self.refreshOnMain() }
        }
    }

    /// Key code that types `char` (lowercase, no modifiers) on the current
    /// layout, or nil when no single key does. Safe to call from any thread.
    public func keyCode(for char: String) -> UInt16? {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            lock.lock()
            let needsWarm = !warmed
            lock.unlock()
            if needsWarm { DispatchQueue.main.sync { self.refreshOnMain() } }
        }
        lock.lock()
        defer { lock.unlock() }
        return cache[char.lowercased()]
    }

    /// Resolve a grammar key name: character keys go through the layout,
    /// named keys (return, tab, arrows, F-keys, modifiers) keep their fixed codes.
    public func resolve(_ key: String) -> UInt16? {
        if key.count == 1 { return keyCode(for: key) }
        return Keys.codes[key]
    }

    private func refreshOnMain() {
        dispatchPrecondition(condition: .onQueue(.main))
        let kbdType = UInt32(LMGetKbdType())
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue() else {
            lock.lock()
            cache.removeAll()
            layoutID = ""
            warmed = true
            lock.unlock()
            return
        }
        let id = (TISGetInputSourceProperty(source, kTISPropertyInputSourceID)).map {
            Unmanaged<CFString>.fromOpaque($0).takeUnretainedValue() as String
        } ?? ""

        lock.lock()
        let unchanged = warmed && id == layoutID && !cache.isEmpty
        lock.unlock()
        if unchanged { return }

        var next = Self.table(for: source, kbdType: kbdType)
        // For non-Latin layouts (e.g. Cyrillic/Kazakh), merge ASCII-capable
        // fallback keys so Latin shortcuts like `cmd+c` / `cmd+l` still resolve.
        if let ascii = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue() {
            for (k, v) in Self.table(for: ascii, kbdType: kbdType) where next[k] == nil {
                next[k] = v
            }
        }

        lock.lock()
        layoutID = id
        cache = next
        warmed = true
        lock.unlock()
    }

    static func table(for source: TISInputSource, kbdType: UInt32) -> [String: UInt16] {
        guard let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return [:] }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue() as Data
        var out: [String: UInt16] = [:]
        data.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            guard let layout = buf.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return }
            for code in UInt16(0)..<UInt16(128) {
                var dead: UInt32 = 0
                var chars = [UniChar](repeating: 0, count: 4)
                var len = 0
                let err = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), 0, kbdType,
                                         OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, chars.count, &len, &chars)
                guard err == noErr, len == 1 else { continue }
                let s = String(utf16CodeUnits: chars, count: len).lowercased()
                // Keep the first (lowest) code for a character; skip control chars.
                if out[s] == nil, let u = s.unicodeScalars.first, u.value >= 0x20 { out[s] = code }
            }
        }
        return out
    }

    public var currentLayoutID: String {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            lock.lock()
            let needsWarm = !warmed
            lock.unlock()
            if needsWarm { DispatchQueue.main.sync { self.refreshOnMain() } }
        }
        lock.lock()
        defer { lock.unlock() }
        return layoutID
    }
}
