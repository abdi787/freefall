import Foundation

/// A global keyboard shortcut stored as a macOS virtual keyCode + Carbon modifier mask.
/// Pure value type so FreefallCore stays platform-neutral and unit-testable.
public struct Shortcut: Codable, Equatable, Hashable, Sendable {
    /// Carbon modifier flag values (match `<Carbon/HIToolbox/Events.h>`).
    public enum Mod {
        public static let command: UInt32 = 0x0100   // cmdKey
        public static let shift: UInt32 = 0x0200     // shiftKey
        public static let option: UInt32 = 0x0800    // optionKey
        public static let control: UInt32 = 0x1000   // controlKey
        public static let mask: UInt32 = command | shift | option | control
    }

    public var keyCode: UInt32
    public var modifiers: UInt32

    public init(keyCode: UInt32, modifiers: UInt32) {
        self.keyCode = keyCode
        self.modifiers = modifiers & Mod.mask
    }

    /// Default Push-to-talk shortcut: ⌃Space.
    public static let defaultPushToTalk = Shortcut(keyCode: 49, modifiers: Mod.control)

    /// Default Live mode toggle shortcut: ⌃⌥L.
    public static let defaultToggleLive = Shortcut(keyCode: 37, modifiers: Mod.control | Mod.option)

    /// Function keys F1..F20 may be bound without modifiers.
    public static let functionKeyCodes: Set<UInt32> = [
        122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111,  // F1..F12
        105, 107, 113, 106, 64, 79, 80, 90,                      // F13..F20
    ]

    /// Escape (53) without modifiers is reserved for the Esc-Esc kill switch.
    public var isValid: Bool {
        if keyCode == 53 && modifiers == 0 { return false }
        if modifiers != 0 { return true }
        return Self.functionKeyCodes.contains(keyCode)
    }

    /// Standard macOS modifier glyph order: ⌃⌥⇧⌘.
    public var modifierSymbols: String {
        var s = ""
        if (modifiers & Mod.control) != 0 { s += "⌃" }
        if (modifiers & Mod.option) != 0 { s += "⌥" }
        if (modifiers & Mod.shift) != 0 { s += "⇧" }
        if (modifiers & Mod.command) != 0 { s += "⌘" }
        return s
    }

    /// Human-readable label for the key itself (e.g. "Space", "L", "F5").
    public var keyLabel: String {
        Self.keyLabels[keyCode] ?? "Key \(keyCode)"
    }

    /// Compact display string for keycaps, e.g. "⌃Space" or "⌃⌥L".
    public var display: String {
        modifierSymbols + keyLabel
    }

    /// Individual cap descriptors for onboarding visual keycaps.
    public struct Cap: Equatable, Sendable {
        public let small: String?
        public let main: String
        public let wide: Bool
        public init(small: String?, main: String, wide: Bool = false) {
            self.small = small
            self.main = main
            self.wide = wide
        }
    }

    public var caps: [Cap] {
        var out: [Cap] = []
        if (modifiers & Mod.control) != 0 { out.append(Cap(small: "control", main: "⌃")) }
        if (modifiers & Mod.option) != 0 { out.append(Cap(small: "option", main: "⌥")) }
        if (modifiers & Mod.shift) != 0 { out.append(Cap(small: "shift", main: "⇧")) }
        if (modifiers & Mod.command) != 0 { out.append(Cap(small: "command", main: "⌘")) }
        let label = keyLabel
        out.append(Cap(small: nil, main: label == "Space" ? "space" : label, wide: label.count > 2))
        return out
    }

    /// Encode to JSON data for UserDefaults persistence.
    public func encoded() -> Data? {
        try? JSONEncoder().encode(self)
    }

    /// Decode from JSON data stored in UserDefaults.
    public static func decoded(from data: Data?) -> Shortcut? {
        guard let data, let s = try? JSONDecoder().decode(Shortcut.self, from: data), s.isValid else { return nil }
        return s
    }

    static let keyLabels: [UInt32: String] = [
        0: "A", 1: "S", 2: "D", 3: "F", 4: "H", 5: "G", 6: "Z", 7: "X", 8: "C", 9: "V",
        11: "B", 12: "Q", 13: "W", 14: "E", 15: "R", 16: "Y", 17: "T",
        18: "1", 19: "2", 20: "3", 21: "4", 22: "6", 23: "5", 24: "=", 25: "9", 26: "7",
        27: "-", 28: "8", 29: "0", 30: "]", 31: "O", 32: "U", 33: "[", 34: "I", 35: "P",
        36: "Return", 37: "L", 38: "J", 39: "'", 40: "K", 41: ";", 42: "\\", 43: ",",
        44: "/", 45: "N", 46: "M", 47: ".", 48: "Tab", 49: "Space", 50: "`", 51: "Delete",
        53: "Esc",
        64: "F17", 79: "F18", 80: "F19", 90: "F20",
        96: "F5", 97: "F6", 98: "F7", 99: "F3", 100: "F8", 101: "F9",
        103: "F11", 105: "F13", 106: "F16", 107: "F14", 109: "F10", 111: "F12", 113: "F15",
        115: "Home", 116: "PageUp", 117: "FwdDel", 118: "F4", 119: "End", 120: "F2",
        121: "PageDown", 122: "F1", 123: "←", 124: "→", 125: "↓", 126: "↑",
    ]
}
