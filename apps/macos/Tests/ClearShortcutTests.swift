@main
struct ClearShortcutTests {
    static func main() {
        var shortcut = ClearShortcut()
        precondition(!shortcut.press(path: "a", at: 0, isRepeat: false))
        precondition(!shortcut.press(path: "a", at: 0.1, isRepeat: true))
        precondition(!shortcut.press(path: "a", at: 0.2, isRepeat: false))
        precondition(!shortcut.press(path: "a", at: 0.8, isRepeat: false))
        precondition(!shortcut.press(path: "b", at: 0.9, isRepeat: false))
        shortcut.cancel()
        precondition(!shortcut.press(path: "b", at: 1.0, isRepeat: false))
        precondition(shortcut.press(path: "b", at: 1.5, isRepeat: false))
        precondition(!shortcut.press(path: "b", at: 1.6, isRepeat: false))
    }
}
