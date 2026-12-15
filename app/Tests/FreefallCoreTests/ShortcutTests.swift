import XCTest
@testable import FreefallCore

final class ShortcutTests: XCTestCase {
    func testDefaultsAndDisplay() {
        XCTAssertEqual(Shortcut.defaultPushToTalk.display, "⌃Space")
        XCTAssertEqual(Shortcut.defaultToggleLive.display, "⌃⌥L")
        XCTAssertTrue(Shortcut.defaultPushToTalk.isValid)
        XCTAssertTrue(Shortcut.defaultToggleLive.isValid)
    }

    func testModifierOrdering() {
        let all = Shortcut(
            keyCode: 40,  // K
            modifiers: Shortcut.Mod.command | Shortcut.Mod.shift | Shortcut.Mod.option | Shortcut.Mod.control
        )
        XCTAssertEqual(all.display, "⌃⌥⇧⌘K")
    }

    func testValidationRejectsBareKeysAllowsFunctionKeys() {
        XCTAssertFalse(Shortcut(keyCode: 49, modifiers: 0).isValid)  // bare Space
        XCTAssertFalse(Shortcut(keyCode: 53, modifiers: 0).isValid)  // bare Esc
        XCTAssertFalse(Shortcut(keyCode: 0, modifiers: 0).isValid)   // bare A
        XCTAssertTrue(Shortcut(keyCode: 96, modifiers: 0).isValid)   // bare F5
        XCTAssertTrue(Shortcut(keyCode: 49, modifiers: Shortcut.Mod.option).isValid)  // ⌥Space
    }

    func testCapsFormatting() {
        let caps = Shortcut(keyCode: 49, modifiers: Shortcut.Mod.option).caps
        XCTAssertEqual(caps.count, 2)
        XCTAssertEqual(caps[0], Shortcut.Cap(small: "option", main: "⌥", wide: false))
        XCTAssertEqual(caps[1], Shortcut.Cap(small: nil, main: "space", wide: true))
    }

    func testRoundTripEncoding() {
        let s = Shortcut(keyCode: 14, modifiers: Shortcut.Mod.command | Shortcut.Mod.shift)
        let decoded = Shortcut.decoded(from: s.encoded())
        XCTAssertEqual(decoded, s)
        XCTAssertNil(Shortcut.decoded(from: nil))
    }
}
