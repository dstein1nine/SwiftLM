import Foundation
import MLXLMCommon
import XCTest
@testable import SwiftLM

/// Amazon Ergo's chat template uses Python-Jinja features swift-jinja lacks, so the model folder
/// holds a rewrite (chat_template.jinja) next to the original (chat_template.amazon.jinja).
/// stream/scripts/ergo-template-golden.py renders the original with transformers for each case;
/// the rewrite, rendered here through the server's tokenizer loader, must give the same ids.
final class ErgoChatTemplateTests: XCTestCase {

    private func path(_ relative: String) -> URL {
        URL(fileURLWithPath: NSString(string: "~/dev/stream/models/\(relative)").expandingTildeInPath)
    }

    /// JSON values as the Sendable dictionaries and arrays the template API takes.
    private func sendable(_ value: Any) -> any Sendable {
        switch value {
        case let dict as [String: Any]: return dict.mapValues { sendable($0) }
        case let array as [Any]: return array.map { sendable($0) }
        case let number as NSNumber where CFGetTypeID(number) == CFBooleanGetTypeID():
            return number.boolValue
        case let number as NSNumber:
            return number.doubleValue == Double(number.intValue) ? number.intValue : number.doubleValue
        case let string as String: return string
        default: return String(describing: value)
        }
    }

    func testRewriteMatchesTransformersOnAmazonsTemplate() async throws {
        let folder = path("Ergo-mxfp4")
        let golden = path("_testing/ergo-template-golden.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: folder.appendingPathComponent("chat_template.jinja").path)
                && FileManager.default.fileExists(atPath: golden.path),
            "Ergo model folder or template golden data not present")
        let cases = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: golden)) as? [String: [String: Any]])
        XCTAssertGreaterThanOrEqual(cases.count, 11)
        let tokenizer = try await TransformersTokenizerLoader(modelId: "ergo").load(from: folder)

        for (name, c) in cases.sorted(by: { $0.key < $1.key }) {
            let messages = try XCTUnwrap(c["messages"] as? [Any]).map { sendable($0) as! [String: any Sendable] }
            let tools = (c["tools"] as? [Any])?.map { sendable($0) as! [String: any Sendable] }
            let context = (c["kwargs"] as? [String: Any])?.mapValues { sendable($0) }
            let expected = try XCTUnwrap(c["ids"] as? [Int])
            let ids = try tokenizer.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: context)
            if ids != expected {
                let text = tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
                XCTFail("\(name): ids differ\n swift: \(text.debugDescription)\n reference: \((c["text"] as? String ?? "").debugDescription)")
            }
        }
    }
}
