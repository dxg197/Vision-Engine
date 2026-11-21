import XCTest
@testable import PhotoMeasure

/// Runs the shared Rust core through the Swift bridge on a virtual-scene
/// capture folder (true poses, JPEG frames), as the 3D scan screen does.
final class PhotoMeasureCoreBridgeTests: XCTestCase {
    func testVersionIsReported() {
        XCTAssertTrue(PhotoMeasureCoreBridge.version.contains("photo-measure-core/"))
    }

    func testCaptureFolderReconstructsOnDevice() throws {
        let bundle = Bundle(for: Self.self)
        let fixture = try XCTUnwrap(bundle.url(forResource: "scan", withExtension: nil))
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.copyItem(at: fixture, to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }

        let summary = PhotoMeasureCoreBridge.reconstruct(captureFolder: folder)
        XCTAssertNil(summary["error"], "\(summary)")
        XCTAssertEqual(summary["status"] as? String, "reconstructed", "\(summary)")
        XCTAssertGreaterThan(summary["releasedPoints"] as? Int ?? 0, 100)
        XCTAssertEqual(summary["measurementEligible"] as? Bool, true)

        let report = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("reconstruction.json"))) as? [String: Any]
        XCTAssertEqual(report?["schema_version"] as? String, "diamond-spatial/1")
        XCTAssertEqual(report?["world_id"] as? String, "capture:fixture-baseline")
    }

    func testMissingFrameIsReportedNotCrashed() throws {
        let bundle = Bundle(for: Self.self)
        let fixture = try XCTUnwrap(bundle.url(forResource: "scan", withExtension: nil))
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.copyItem(at: fixture, to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.removeItem(at: folder.appendingPathComponent("frame_0003.jpg"))
        XCTAssertNotNil(PhotoMeasureCoreBridge.reconstruct(captureFolder: folder)["error"])
    }
}
