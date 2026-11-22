import CoreGraphics
import Foundation
import ImageIO
import PhotoMeasureCore

/// On-device 3D reconstruction through the shared Rust core (C ABI in
/// `photo_measure_core.h`). Runs for seconds: never call on the main thread.
enum PhotoMeasureCoreBridge {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static var version: String {
        guard let text = pm_version() else { return "unknown" }
        defer { pm_string_free(text) }
        return String(cString: text)
    }

    /// Reconstruct a finalized capture folder (`manifest.json` + frames),
    /// write the report to `reconstruction.json` in the folder, and return the
    /// compact summary sent to the web UI (`payload.reconstruction`).
    static func reconstruct(captureFolder: URL) -> [String: Any] {
        do {
            let manifestData = try Data(contentsOf: captureFolder.appendingPathComponent("manifest.json"))
            guard let manifest = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any],
                  let frames = manifest["frames"] as? [[String: Any]], let manifestText = String(data: manifestData, encoding: .utf8)
            else { throw Failure(message: "The capture manifest could not be read.") }

            // Decode one frame at a time into tightly packed RGB8 of the calibrated size.
            var buffers: [UnsafeMutablePointer<UInt8>] = []
            var lengths: [Int] = []
            defer { buffers.forEach { $0.deallocate() } }
            for frame in frames {
                guard let file = frame["file"] as? String, !file.contains("/"),
                      let intrinsics = frame["intrinsics"] as? [String: Any],
                      let width = intrinsics["width"] as? Int, let height = intrinsics["height"] as? Int
                else { throw Failure(message: "A capture frame entry is incomplete.") }
                let (pixels, count) = try decodeRGB8(captureFolder.appendingPathComponent(file), width: width, height: height)
                buffers.append(pixels); lengths.append(count)
            }

            let pointers: [UnsafePointer<UInt8>?] = buffers.map { UnsafePointer($0) }
            let coreStarted = Date()
            let result: String = try pointers.withUnsafeBufferPointer { framePtrs in
                try lengths.withUnsafeBufferPointer { lengthPtrs in
                    guard let out = manifestText.withCString({ pm_reconstruct($0, framePtrs.baseAddress, lengthPtrs.baseAddress, frames.count) })
                    else { throw Failure(message: "The reconstruction core could not allocate its result.") }
                    defer { pm_string_free(out) }
                    return String(cString: out)
                }
            }
            guard let envelope = try JSONSerialization.jsonObject(with: Data(result.utf8)) as? [String: Any]
            else { throw Failure(message: "The reconstruction result could not be read.") }
            if let message = envelope["error"] as? String { throw Failure(message: message) }
            guard let report = envelope["ok"] as? [String: Any] else { throw Failure(message: "The reconstruction result is empty.") }
            let reportData = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
            try reportData.write(to: captureFolder.appendingPathComponent("reconstruction.json"), options: .atomic)
            // As Android: time spent in the core call only, to 0.1 s.
            return summary(report, seconds: (Date().timeIntervalSince(coreStarted) * 10).rounded() / 10)
        } catch {
            return ["error": error.localizedDescription]
        }
    }

    static func summary(_ report: [String: Any], seconds: TimeInterval) -> [String: Any] {
        let quality = report["quality"] as? [String: Any] ?? [:]
        let refinement = quality["pose_refinement"] as? [String: Any]
        var scale: Any = NSNull()
        if let check = quality["scale_check"] as? [String: Any], (check["verdict"] as? String) != "not_requested" {
            scale = ["verdict": check["verdict"] ?? NSNull(), "reason": check["reason"] ?? NSNull(),
                     "verifiedWithin": check["verified_within"] ?? NSNull()]
        }
        return ["status": report["status"] ?? "retake",
                "releasedPoints": (report["points"] as? [Any])?.count ?? 0,
                "withheldPoints": (report["withheld_points"] as? [Any])?.count ?? 0,
                "measurementEligible": quality["measurement_eligible"] as? Bool ?? false,
                "failureReasons": quality["failure_reasons"] ?? [],
                "guidance": quality["guidance"] ?? NSNull(),
                "poseRefinementAccepted": refinement?["accepted"] as? Bool ?? false,
                "scaleCheck": scale,
                "engine": report["engine"] ?? NSNull(),
                "seconds": seconds,
                "cloud": cloud(report)]
    }

    /// Released points for the in-app 3D viewer: [x, y, z, r, g, b, sigma] in metres
    /// (ARKit world, gravity-aligned, +y up). sigma bounds each point's position: a
    /// verified point meets its relative precision (2%) of its range from the cameras.
    static let maxCloudPoints = 20_000
    static func cloud(_ report: [String: Any]) -> [String: Any] {
        let points = (report["points"] as? [[String: Any]]) ?? []
        let round4 = { (v: Double) in (v * 10_000).rounded() / 10_000 }
        let compact: [[Double]] = points.prefix(maxCloudPoints).compactMap { p in
            guard let xyz = p["point_world_m"] as? [Double], xyz.count == 3, xyz.allSatisfy({ $0.isFinite }) else { return nil }
            let rgb = (p["color_rgb"] as? [Int]) ?? [160, 160, 160]
            let support = p["support"] as? [String: Any]
            let range = support?["range_m"] as? Double ?? 0, precision = support?["relative_precision"] as? Double ?? 0.02
            return xyz.map(round4) + rgb.prefix(3).map(Double.init) + [round4(range * precision)]
        }
        return ["up": [0, 1, 0], "points": compact, "truncated": points.count > maxCloudPoints]
    }

    /// JPEG/PNG -> tightly packed RGB8; the decoded size must equal the calibration raster.
    private static func decodeRGB8(_ url: URL, width: Int, height: Int) throws -> (UnsafeMutablePointer<UInt8>, Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw Failure(message: "A capture frame could not be decoded.") }
        guard image.width == width, image.height == height
        else { throw Failure(message: "A capture frame does not match its calibration size.") }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw Failure(message: "A capture frame could not be converted to RGB.") }
        let count = width * height * 3
        let rgb = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
        for i in 0..<(width * height) {
            rgb[3 * i] = rgba[4 * i]; rgb[3 * i + 1] = rgba[4 * i + 1]; rgb[3 * i + 2] = rgba[4 * i + 2]
        }
        return (rgb, count)
    }
}
