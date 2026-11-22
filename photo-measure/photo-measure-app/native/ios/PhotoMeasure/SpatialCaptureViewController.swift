import ARKit
import UIKit

/// Reachable native 3D Scan screen. Saves a sampled capture folder, then
/// reconstructs sparse 3D points on the phone with the shared Rust core
/// (`reconstruction.json` is written into the folder before export). Results
/// are unvalidated for real-device accuracy.
final class SpatialCaptureViewController: UIViewController, ARSessionDelegate, UIDocumentPickerDelegate {
    private let scene = ARSCNView(frame: .zero)
    private let instructions = UILabel()
    private let status = UILabel()
    private let start = UIButton(type: .system)
    private let finish = UIButton(type: .system)
    private let cancel = UIButton(type: .system)
    private let cropBorder = CAShapeLayer()
    private let completion: ([String: Any]) -> Void
    private var recorder: SpatialCaptureRecorder?
    private var outputDirectory: URL?
    private var savedFrames = 0
    private var started = false
    private var ending = false
    private var completed = false
    private var trackingNormal = false
    private var reconstruction: [String: Any]?

    init(completion: @escaping ([String: Any]) -> Void) {
        self.completion = completion
        super.init(nibName: nil, bundle: nil)
    }
    required init?(coder: NSCoder) { fatalError("Use init(completion:)") }

    override func viewDidLoad() {
        super.viewDidLoad()
        scene.frame = view.bounds
        scene.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        scene.session.delegate = self
        // Callbacks and UI state share the main queue; image encoding is on the
        // recorder's bounded background writer.
        scene.session.delegateQueue = .main
        view.addSubview(scene)
        cropBorder.strokeColor = UIColor.systemMint.cgColor
        cropBorder.fillColor = UIColor.clear.cgColor
        cropBorder.lineWidth = 2
        view.layer.addSublayer(cropBorder)
        let panel = UIStackView()
        panel.axis = .vertical; panel.spacing = 10
        panel.backgroundColor = UIColor.black.withAlphaComponent(0.8)
        panel.isLayoutMarginsRelativeArrangement = true
        panel.layoutMargins = UIEdgeInsets(top: 16, left: 16, bottom: 16, right: 16)
        panel.translatesAutoresizingMaskIntoConstraints = false
        instructions.text = "Keep the objects still and inside the outline. Move the phone sideways and around them to reveal multiple views. Keep your measured reference visible when practical."
        status.text = "Move slowly until camera tracking is ready."
        for label in [instructions, status] { label.textColor = .white; label.numberOfLines = 0; panel.addArrangedSubview(label) }
        let buttons = UIStackView(); buttons.spacing = 10; buttons.distribution = .fillEqually
        start.setTitle("Start scan", for: .normal); start.addTarget(self, action: #selector(startScan), for: .touchUpInside)
        finish.setTitle("Finish and save", for: .normal); finish.addTarget(self, action: #selector(finishScan), for: .touchUpInside)
        cancel.setTitle("Cancel", for: .normal); cancel.addTarget(self, action: #selector(cancelScan), for: .touchUpInside)
        for button in [cancel, start, finish] { button.tintColor = .white; button.heightAnchor.constraint(greaterThanOrEqualToConstant: 48).isActive = true; buttons.addArrangedSubview(button) }
        start.isEnabled = false; finish.isEnabled = false
        panel.addArrangedSubview(buttons); view.addSubview(panel)
        NSLayoutConstraint.activate([panel.leadingAnchor.constraint(equalTo: view.leadingAnchor), panel.trailingAnchor.constraint(equalTo: view.trailingAnchor), panel.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor)])
        NotificationCenter.default.addObserver(self, selector: #selector(backgrounded), name: UIApplication.didEnterBackgroundNotification, object: nil)
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard !ending, !completed else { return }
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        configuration.planeDetection = []
        scene.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }
    override func viewWillDisappear(_ animated: Bool) { super.viewWillDisappear(animated); scene.session.pause() }
    deinit { NotificationCenter.default.removeObserver(self) }

    @objc private func startScan() {
        guard trackingNormal, !started, !ending, !completed else { return }
        do {
            let parent = FileManager.default.temporaryDirectory
            let folder = parent.appendingPathComponent("PhotoMeasureScan-" + UUID().uuidString, isDirectory: true)
            let capture = try SpatialCaptureRecorder(directory: folder)
            capture.onProgress = { [weak self] count in
                guard let self else { return }
                self.savedFrames = count
                guard !self.ending else { return }
                self.status.text = "\(count)/30 views saved. Move sideways; reveal different surfaces."
                self.finish.isEnabled = count >= 3
            }
            recorder = capture; outputDirectory = folder; started = true
            start.isEnabled = false
            status.text = "Recording camera positions. Move slowly around the stationary objects."
        } catch { fail(error.localizedDescription) }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard !ending, !completed else { return }
        trackingNormal = { if case .normal = frame.camera.trackingState { return true }; return false }()
        start.isEnabled = trackingNormal && !started
        let orientation = view.window?.windowScene?.interfaceOrientation ?? .landscapeRight
        let imageSize = frame.camera.imageResolution
        let cropWidth = min(imageSize.width, 1280), cropHeight = min(imageSize.height, 1280)
        let left = floor((imageSize.width - cropWidth) / 2), top = floor((imageSize.height - cropHeight) / 2)
        let normalized = CGRect(x: left / imageSize.width, y: top / imageSize.height,
                                width: cropWidth / imageSize.width, height: cropHeight / imageSize.height)
        let transform = frame.displayTransform(for: orientation, viewportSize: view.bounds.size)
        let mapped = normalized.applying(transform)
        let rect = CGRect(x: mapped.minX * view.bounds.width, y: mapped.minY * view.bounds.height,
                          width: mapped.width * view.bounds.width, height: mapped.height * view.bounds.height)
        cropBorder.path = UIBezierPath(rect: rect).cgPath
        guard let recorder, started else { status.text = trackingNormal ? "Tracking ready. Tap Start scan." : "Move slowly until tracking is ready."; return }
        switch recorder.offer(frame, displayRotationDegrees: Self.rasterToDisplayRotation(orientation)) {
        case .limitReached: finishScan()
        case .stopped: fail("Tracking or capture failed. Start a new scan.")
        default: break
        }
    }

    /// Clockwise rotation that makes the unrotated sensor raster (native
    /// landscape-right) appear upright in this interface orientation.
    /// Presentation metadata only; pixels are never rotated.
    private static func rasterToDisplayRotation(_ orientation: UIInterfaceOrientation) -> Int {
        switch orientation {
        case .portrait: return 90
        case .portraitUpsideDown: return 270
        case .landscapeLeft: return 180
        default: return 0 // .landscapeRight is the sensor orientation; .unknown matches the overlay fallback.
        }
    }

    @objc private func finishScan() {
        guard started, !ending, !completed, let recorder else { return }
        ending = true
        start.isEnabled = false; finish.isEnabled = false; cancel.isEnabled = false
        status.text = "Finishing capture files…"
        scene.session.pause()
        recorder.finish { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let error): self.deliver(["error": ["code": "capture_failed", "message": error.localizedDescription]])
            case .success(let directory):
                self.status.text = "Reconstructing on this phone…"
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    let summary = PhotoMeasureCoreBridge.reconstruct(captureFolder: directory)
                    DispatchQueue.main.async {
                        guard let self, !self.completed else { return }
                        self.reconstruction = summary
                        self.status.text = Self.describe(summary) + " Choose a location to save the scan folder."
                        let picker = UIDocumentPickerViewController(forExporting: [directory], asCopy: true)
                        picker.delegate = self
                        picker.shouldShowFileExtensions = true
                        self.present(picker, animated: true)
                    }
                }
            }
        }
    }

    private static func describe(_ summary: [String: Any]) -> String {
        if let error = summary["error"] as? String { return "On-phone reconstruction failed: \(error)." }
        let points = summary["releasedPoints"] as? Int ?? 0
        return (summary["status"] as? String) == "reconstructed"
            ? "Reconstructed \(points) checked 3D points (unvalidated accuracy)."
            : "Not enough 3D evidence; a retake is recommended."
    }

    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        guard !urls.isEmpty, let recorder else {
            deliver(["error": ["code": "export_failed", "message": "No export destination was returned."]]); return
        }
        deliver(["mode": "scan", "schemaVersion": "diamond-spatial-export/1", "exported": true,
                 "sessionId": recorder.sessionID, "frameCount": savedFrames,
                 "filename": outputDirectory?.lastPathComponent ?? "PhotoMeasureScan", "accuracyValidated": false,
                 "reconstruction": reconstruction ?? NSNull()])
    }
    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        deliver(["error": ["code": "export_cancelled", "message": "Scan folder export was cancelled. Start a new scan to try again."]])
    }
    @objc private func cancelScan() { fail("3D scan was cancelled.") }
    @objc private func backgrounded() { if !ending { fail("Scan interrupted when the app entered the background. Start a new scan.") } }
    func sessionWasInterrupted(_ session: ARSession) { if !ending { fail("AR tracking was interrupted. Start a new scan.") } }
    func session(_ session: ARSession, didFailWithError error: Error) { if !ending { fail(error.localizedDescription) } }

    private func fail(_ message: String) {
        guard !completed, !ending else { return }
        ending = true
        scene.session.pause()
        if let recorder {
            recorder.invalidate(message)
            recorder.finish { [weak self] _ in self?.deliver(["error": ["code": "capture_failed", "message": message]]) }
        } else { deliver(["error": ["code": "capture_failed", "message": message]]) }
    }
    private func deliver(_ payload: [String: Any]) {
        guard !completed else { return }
        completed = true
        scene.session.pause()
        // Export copies have completed, and recorder callbacks guarantee writer drain.
        if let outputDirectory { try? FileManager.default.removeItem(at: outputDirectory) }
        completion(payload)
    }
}
