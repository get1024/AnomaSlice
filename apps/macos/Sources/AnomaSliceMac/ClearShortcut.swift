/// A sequence belongs to one image and is consumed by the second press.
struct ClearShortcut {
    private var first: (path: String, time: Double)?

    mutating func cancel() { first = nil }

    mutating func press(path: String, at time: Double, isRepeat: Bool) -> Bool {
        let previous = first
        cancel()
        guard !isRepeat, !path.isEmpty else { return false }
        if let previous, previous.path == path, (0...0.5).contains(time - previous.time) {
            return true
        }
        first = (path, time)
        return false
    }
}
