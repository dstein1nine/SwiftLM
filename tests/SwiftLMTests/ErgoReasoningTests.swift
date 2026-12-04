import XCTest
@testable import SwiftLM

/// Amazon Ergo writes reasoning between `<ctrl1>` and `<ctrl2>`. Its template ends the
/// generation prompt with `Assistant<ctrl0><ctrl1>` (thinking on) or `…<ctrl1><ctrl2>`
/// (thinking off). Raw output from the full model with thinking on (2026-12-04):
/// `I'll respond directly.<ctrl2>4`.
final class ErgoReasoningTests: XCTestCase {

    func testThinkingOnPromptOpensTheBlock() {
        XCTAssertTrue(ThinkingStateTracker.opensUnclosedThinkingBlock("<ctrl100>\nAssistant<ctrl0><ctrl1>"))
    }

    func testThinkingOffPromptIsClosed() {
        XCTAssertFalse(ThinkingStateTracker.opensUnclosedThinkingBlock("<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>"))
    }

    func testStreamSplitsReasoningFromTheAnswer() {
        var tracker = ThinkingStateTracker(startInThinking: true)
        var reasoning = "", content = ""
        for piece in ["I'll respond ", "directly.<ct", "rl2>", "4"] {
            let (r, c) = tracker.process(piece)
            reasoning += r
            content += c
        }
        let (r, c) = tracker.flush()
        reasoning += r
        content += c
        XCTAssertEqual(reasoning, "I'll respond directly.")
        XCTAssertEqual(content, "4")
    }

    func testNonStreamingSplit() {
        let (reasoning, content) = extractThinkingBlock(from: "I'll respond directly.<ctrl2>4", alreadyOpen: true)
        XCTAssertEqual(reasoning, "I'll respond directly.")
        XCTAssertEqual(content, "4")
    }

    func testThinkingOffAnswerIsAllContent() {
        var tracker = ThinkingStateTracker(startInThinking: false)
        let (r, c) = tracker.process("Red, blue, yellow")
        let (r2, c2) = tracker.flush()
        XCTAssertEqual(r + r2, "")
        XCTAssertEqual(c + c2, "Red, blue, yellow")
    }
}
