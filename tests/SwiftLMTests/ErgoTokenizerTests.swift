import Foundation
import MLX
import XCTest
@testable import SwiftLM

/// Amazon Ergo declares `tokenizer_class: ErgoTokenizer`, which swift-transformers does not
/// know; SwiftLM loads it as BPE (SentencePiece-style, byte fallback). The ids must match
/// transformers 5.26's ErgoTokenizer exactly. Expected ids below come from it; the golden
/// prompts come from `golden.safetensors` (stream/scripts/ergo-golden.py).
final class ErgoTokenizerTests: XCTestCase {

    private func folder() throws -> URL {
        let path = ProcessInfo.processInfo.environment["ERGO_GOLDEN_DIR"]
            ?? NSString(string: "~/dev/stream/models/_testing/Ergo-trunc4").expandingTildeInPath
        let url = URL(fileURLWithPath: path)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: url.appendingPathComponent("tokenizer.json").path),
            "Ergo tokenizer not present")
        return url
    }

    func testErgoTokenizerMatchesTransformers() async throws {
        let folder = try folder()
        let tokenizer = try await TransformersTokenizerLoader(modelId: "ergo").load(from: folder)
        let expected: [(String, [Int])] = [
            ("The capital of France is", [1120, 5339, 544, 8630, 593]),
            (
                "User<ctrl0>What is 2+2?<ctrl100>\nAssistant<ctrl0><ctrl1>think<ctrl2>4<ctrl100>",
                [2196, 7, 5128, 593, 251316, 251353, 251448, 251353, 251434, 248, 108, 70701, 7, 8,
                 33808, 9, 251386, 248]
            ),
            (
                "héllo 世界 ∫x²dx\n\n  tabs\tend",
                [46858, 65002, 162228, 173563, 251357, 252451, 14840, 109, 139, 26260, 258, 650]
            ),
            (" leading space", [5831, 3153]),
            ("🦊 emoji", [489, 408, 415, 387, 61051]),  // byte fallback
        ]
        for (text, ids) in expected {
            let got = tokenizer.encode(text: text, addSpecialTokens: true)
            XCTAssertEqual(got, ids, text)
            XCTAssertEqual(tokenizer.decode(tokenIds: got, skipSpecialTokens: false), text, text)
        }
        XCTAssertEqual(tokenizer.convertTokenToId("<eos>"), 1)
        XCTAssertEqual(tokenizer.convertTokenToId("<bos>"), 2)
        XCTAssertEqual(tokenizer.convertTokenToId("<ctrl100>"), 248)
    }

    /// The 1200-token golden prompt is the start of the Ergo README.
    func testLongGoldenPromptIds() async throws {
        let folder = try folder()
        let golden = folder.appendingPathComponent("golden.safetensors")
        let readme = URL(
            fileURLWithPath: NSString(string: "~/dev/stream/models/Ergo-mxfp4/README.md")
                .expandingTildeInPath)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: golden.path)
                && FileManager.default.fileExists(atPath: readme.path),
            "golden data or Ergo README not present")
        let expected = try XCTUnwrap(try loadArrays(url: golden)["long.ids"]).asArray(Int32.self)
        let tokenizer = try await TransformersTokenizerLoader(modelId: "ergo").load(from: folder)
        let got = tokenizer.encode(text: try String(contentsOf: readme, encoding: .utf8), addSpecialTokens: true)
        XCTAssertGreaterThanOrEqual(got.count, expected.count)
        XCTAssertEqual(got.prefix(expected.count).map(Int32.init), expected)
    }
}
