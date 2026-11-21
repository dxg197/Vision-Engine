import ARKit
import CoreImage
import CryptoKit
import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

/// Bounded sampled-image recorder for a single continuous ARKit world session.
/// This is integration source; call offer from ARSessionDelegate and connect the
/// host's lifecycle, crop overlay, progress UI, finish and interruption handlers.
/// The recorded raster stays in camera pixel coordinates, independently of UI
/// rotation. No ARFrame is retained by the background writer.
final class SpatialCaptureRecorder {
    enum OfferResult { case queued, skipped, limitReached, stopped }
    enum CaptureError: Error, LocalizedError {
        case invalid(String)
        var errorDescription: String? { if case let .invalid(message) = self { return message }; return nil }
    }

    let sessionID: String
    let directory: URL
    let maximumSide = 1280
    private let writer = DispatchQueue(label: "diamond.spatial.capture.writer", qos: .userInitiated)
    private let lock = NSLock()
    private let context = CIContext(options: [.cacheIntermediates: false])
    private var accepting = true
    private var finishing = false
    private var inFlight = false
    private var scheduledCount = 0
    private var firstTimestamp: Double?
    private var lastScheduled = -Double.infinity
    private var terminalError: Error?
    // Only accessed on writer, after any offered frame has been enqueued.
    private var frames: [[String: Any]] = []
    private var totalPixels = 0
    private var totalBytes = 0
    var onProgress: ((Int) -> Void)?

    init(directory: URL, sessionID: String = UUID().uuidString) throws {
        guard directory.isFileURL, !sessionID.isEmpty,
              sessionID.range(of: "^[A-Za-z0-9_-]{1,128}$", options: .regularExpression) != nil else {
            throw CaptureError.invalid("Use a host-owned file directory and a valid session identifier.")
        }
        guard !FileManager.default.fileExists(atPath: directory.path) else {
            throw CaptureError.invalid("Capture directory must be new; existing captures are never overwritten.")
        }
        self.directory = directory
        self.sessionID = sessionID
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                               attributes: [.protectionKey: FileProtectionType.complete])
    }

    /// Call on the AR session callback queue. OfferResult.limitReached asks the
    /// host to finish. Move the camera around stationary objects; no audio is used.
    @discardableResult
    func offer(_ frame: ARFrame, displayRotationDegrees: Int = 0) -> OfferResult {
        lock.lock()
        defer { lock.unlock() }
        guard accepting, terminalError == nil else { return .stopped }
        guard case .normal = frame.camera.trackingState else {
            if scheduledCount > 0 {
                accepting = false
                terminalError = CaptureError.invalid("Tracking was lost. Start a new capture and world session.")
                return .stopped
            }
            return .skipped
        }
        let timestamp = frame.timestamp
        guard timestamp.isFinite, timestamp >= 0 else { return .skipped }
        let start = firstTimestamp ?? timestamp
        if scheduledCount >= 30 || timestamp - start > 15.0 { return .limitReached }
        guard !inFlight, timestamp - lastScheduled >= 0.5 else { return .skipped }
        let buffer = frame.capturedImage
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let resolution = frame.camera.imageResolution
        guard width == Int(resolution.width), height == Int(resolution.height), width > 0, height > 0 else {
            accepting = false
            terminalError = CaptureError.invalid("Camera image and intrinsics resolutions differ.")
            return .stopped
        }
        guard [0, 90, 180, 270].contains(displayRotationDegrees) else { return .skipped }
        let cropWidth = min(width, maximumSide)
        let cropHeight = min(height, maximumSide)
        let left = (width - cropWidth) / 2
        let top = (height - cropHeight) / 2
        let intrinsics = frame.camera.intrinsics
        let nativeWorldFromCamera = frame.camera.transform
        let cvAxes = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))
        let worldFromCamera = nativeWorldFromCamera * cvAxes
        let matrix = (0..<4).map { row in (0..<4).map { column in Double(worldFromCamera[column][row]) } }
        let index = scheduledCount
        let calibration: [String: Any] = [
            "fx": Double(intrinsics[0][0]), "fy": Double(intrinsics[1][1]),
            "cx": Double(intrinsics[2][0]) - Double(left),
            "cy": Double(intrinsics[2][1]) - Double(top),
            "width": cropWidth, "height": cropHeight, "distortion": [Double]()
        ]
        firstTimestamp = start
        lastScheduled = timestamp
        scheduledCount += 1
        inFlight = true
        // Enqueue while holding lock so finish cannot overtake a reserved frame.
        writer.async { [self, buffer] in
            defer { lock.lock(); inFlight = false; lock.unlock() }
            do {
                lock.lock(); let aborted = terminalError != nil; lock.unlock()
                guard !aborted else { return }
                // Core Image's crop rectangle has a bottom-left origin. The
                // saved JPEG raster and crop_top use a top-left pixel origin.
                let crop = CGRect(x: CGFloat(left), y: CGFloat(height - top - cropHeight),
                                  width: CGFloat(cropWidth), height: CGFloat(cropHeight))
                let image = CIImage(cvPixelBuffer: buffer).cropped(to: crop)
                guard let cgImage = context.createCGImage(image, from: crop) else {
                    throw CaptureError.invalid("Could not convert the camera image.")
                }
                let data = NSMutableData()
                guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
                    throw CaptureError.invalid("Could not create a JPEG encoder.")
                }
                CGImageDestinationAddImage(destination, cgImage, [kCGImageDestinationLossyCompressionQuality: 0.94] as CFDictionary)
                guard CGImageDestinationFinalize(destination) else { throw CaptureError.invalid("JPEG encoding failed.") }
                let bytes = data as Data
                guard bytes.count > 0, bytes.count <= 12_000_000,
                      totalBytes + bytes.count <= 240_000_000,
                      totalPixels + cropWidth * cropHeight <= 50_000_000 else {
                    throw CaptureError.invalid("Capture resource budget exceeded.")
                }
                let filename = String(format: "frame_%04d.jpg", index)
                try bytes.write(to: directory.appendingPathComponent(filename), options: [.atomic, .completeFileProtection])
                let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
                frames.append([
                    "file": filename, "frame_index": index, "timestamp_s": timestamp - start,
                    "camera_timestamp_s": timestamp, "sha256": digest, "intrinsics": calibration,
                    "world_from_camera": matrix, "tracking_state": "normal", "orientation_normalized": true,
                    "source_width": width, "source_height": height, "crop_left": left, "crop_top": top,
                    "display_rotation_degrees": displayRotationDegrees
                ])
                totalPixels += cropWidth * cropHeight
                totalBytes += bytes.count
                let completed = frames.count
                DispatchQueue.main.async { [weak self] in self?.onProgress?(completed) }
            } catch {
                lock.lock(); terminalError = error; accepting = false; lock.unlock()
            }
        }
        return .queued
    }

    /// Must be called for session interruption, backgrounding, reset, camera/lens
    /// reconfiguration or cancellation. A restarted AR world needs a new recorder.
    func invalidate(_ reason: String) {
        lock.lock()
        accepting = false
        terminalError = CaptureError.invalid(reason)
        lock.unlock()
    }

    /// Publishes a manifest only after all frame writes complete. The caller owns
    /// the directory and decides retention/deletion after a failed/cancelled scan.
    func finish(completion: @escaping (Result<URL, Error>) -> Void) {
        lock.lock()
        guard !finishing else {
            lock.unlock()
            DispatchQueue.main.async { completion(.failure(CaptureError.invalid("Capture has already been finished."))) }
            return
        }
        finishing = true
        accepting = false
        writer.async { [self] in
            do {
                lock.lock(); let error = terminalError; lock.unlock()
                if let error = error { throw error }
                guard frames.count >= 3 else { throw CaptureError.invalid("Capture at least three usable camera positions.") }
                let manifest: [String: Any] = [
                    "schema_version": "diamond-spatial-capture/1", "session_id": sessionID,
                    "pose_source": "arkit", "units": "m", "coordinate_convention": "opencv_camera_to_world",
                    "raster_orientation": "native_camera_pixels", "accuracy_validated": false,
                    "distortion_assumption": "ARKit pinhole intrinsics; residual distortion is not calibrated by this recorder",
                    "color_conversion": "CoreImage camera pixel buffer conversion",
                    "capture_limits": ["max_frames": 30, "max_duration_s": 15.0, "max_side": maximumSide,
                                       "max_total_pixels": 50_000_000, "sample_interval_s": 0.5],
                    "frames": frames
                ]
                let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
                try data.write(to: directory.appendingPathComponent("manifest.json"), options: [.atomic, .completeFileProtection])
                DispatchQueue.main.async { completion(.success(directory)) }
            } catch { DispatchQueue.main.async { completion(.failure(error)) } }
        }
        lock.unlock()
    }
}
