import UIKit
import ARKit
import SceneKit
import simd

final class ARMeasureViewController: UIViewController, ARSCNViewDelegate, ARSessionDelegate {
    private let sceneView = ARSCNView(frame: .zero)
    private let instructions = UILabel()
    private let status = UILabel()
    private let add = UIButton(type: .system)
    private let undo = UIButton(type: .system)
    private let finish = UIButton(type: .system)
    private let mode: String
    private let completion: ([String: Any]) -> Void
    private let sessionID = UUID().uuidString
    private var anchors: [ARAnchor] = []
    private var completed = false
    private var trackingNormal = false

    init(mode: String, completion: @escaping ([String: Any]) -> Void) {
        self.mode = mode; self.completion = completion
        super.init(nibName: nil, bundle: nil)
    }
    required init?(coder: NSCoder) { fatalError("Use init(mode:completion:)") }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        sceneView.translatesAutoresizingMaskIntoConstraints = false
        sceneView.delegate = self; sceneView.session.delegate = self
        sceneView.automaticallyUpdatesLighting = true
        view.addSubview(sceneView)
        NSLayoutConstraint.activate([
            sceneView.leadingAnchor.constraint(equalTo: view.leadingAnchor), sceneView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            sceneView.topAnchor.constraint(equalTo: view.topAnchor), sceneView.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
        let reticle = UILabel(); reticle.text = "+"; reticle.textColor = .white
        reticle.font = .systemFont(ofSize: 42, weight: .light); reticle.translatesAutoresizingMaskIntoConstraints = false
        reticle.isAccessibilityElement = false; view.addSubview(reticle)
        NSLayoutConstraint.activate([reticle.centerXAnchor.constraint(equalTo: view.centerXAnchor), reticle.centerYAnchor.constraint(equalTo: view.centerYAnchor)])
        let bar = UIStackView(); bar.axis = .vertical; bar.spacing = 10
        bar.backgroundColor = UIColor.black.withAlphaComponent(0.76)
        bar.isLayoutMarginsRelativeArrangement = true; bar.layoutMargins = UIEdgeInsets(top: 14, left: 16, bottom: 14, right: 16)
        bar.translatesAutoresizingMaskIntoConstraints = false
        for label in [instructions, status] { label.textColor = .white; label.numberOfLines = 0; label.font = .preferredFont(forTextStyle: .body); bar.addArrangedSubview(label) }
        status.text = "Move slowly to find surfaces. Live tracking must be normal before capture."
        let buttons = UIStackView(); buttons.distribution = .fillEqually; buttons.spacing = 8
        let cancel = UIButton(type: .system); cancel.setTitle("Cancel", for: .normal); cancel.addTarget(self, action: #selector(cancelCapture), for: .touchUpInside)
        add.setTitle(mode == "distance" ? "Measure" : "Add point", for: .normal); add.addTarget(self, action: #selector(addPoint), for: .touchUpInside)
        undo.setTitle("Undo", for: .normal); undo.addTarget(self, action: #selector(undoPoint), for: .touchUpInside)
        finish.setTitle("Finish", for: .normal); finish.addTarget(self, action: #selector(finishCapture), for: .touchUpInside)
        for button in [cancel, undo, add, finish] { button.tintColor = .white; button.backgroundColor = UIColor(red: 0.02, green: 0.42, blue: 0.36, alpha: 1); button.layer.cornerRadius = 6; button.heightAnchor.constraint(greaterThanOrEqualToConstant: 46).isActive = true; buttons.addArrangedSubview(button) }
        finish.isHidden = mode == "distance"; bar.addArrangedSubview(buttons); view.addSubview(bar)
        NSLayoutConstraint.activate([bar.leadingAnchor.constraint(equalTo: view.leadingAnchor),bar.trailingAnchor.constraint(equalTo: view.trailingAnchor),bar.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor)])
        NotificationCenter.default.addObserver(self, selector: #selector(backgrounded), name: UIApplication.didEnterBackgroundNotification, object: nil)
        refreshInstructions()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard !completed else { return }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = mode == "room" ? [.horizontal] : [.horizontal, .vertical]
        // Geometry-backed plane hits are the baseline. No unvalidated depth fallback is used.
        sceneView.session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }
    override func viewWillDisappear(_ animated: Bool) { super.viewWillDisappear(animated); sceneView.session.pause() }
    deinit { NotificationCenter.default.removeObserver(self) }

    private func refreshInstructions() {
        switch mode {
        case "distance": instructions.text = "Aim the center cross at a detected physical surface, then Measure. Range is from the camera at that instant."
        case "box":
            let labels = ["common corner", "width endpoint", "depth endpoint", "height endpoint"]
            instructions.text = anchors.count < 4 ? "Box point \(anchors.count + 1)/4: \(labels[anchors.count]). All three edges start at the same corner." : "Four box points captured. Finish or Undo to adjust."
        default: instructions.text = "Room: add floor corners in perimeter order (\(anchors.count) captured). Use the same floor level; do not repeat the first corner."
        }
        add.isEnabled = trackingNormal && (mode != "box" || anchors.count < 4) && anchors.count < 100
        undo.isEnabled = !anchors.isEmpty
        finish.isEnabled = trackingNormal && (mode == "box" ? anchors.count == 4 : anchors.count >= 3)
    }

    @objc private func addPoint() {
        guard !completed, anchors.count < 100, mode != "box" || anchors.count < 4 else { return }
        guard let frame = sceneView.session.currentFrame, case .normal = frame.camera.trackingState else { status.text = "Tracking is not normal. Move slowly and wait."; return }
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .existingPlaneGeometry, alignment: mode == "room" ? .horizontal : .any)
        guard let hit = sceneView.session.raycast(query).first else { status.text = "No detected surface at the cross. Move the phone to reveal texture, then try again."; return }
        let point = hit.worldTransform.columns.3
        if mode == "room" {
            // Horizontal plane hits include ceilings and table undersides. Floor corners
            // must lie on an upward-facing plane below the camera.
            guard let plane = hit.anchor as? ARPlaneAnchor, plane.transform.columns.1.y > 0.9,
                  point.y < frame.camera.transform.columns.3.y else {
                status.text = "That surface is not a floor below the camera. Aim the cross at the floor, then try again."; return
            }
        }
        if let previous = anchors.last, simd_distance(SIMD3<Float>(point.x,point.y,point.z), SIMD3<Float>(previous.transform.columns.3.x,previous.transform.columns.3.y,previous.transform.columns.3.z)) < 0.005 {
            status.text = "That point is too close to the previous point."; return
        }
        if mode == "room" {
            let current = Dictionary(uniqueKeysWithValues: frame.anchors.map { ($0.identifier, $0.transform) })
            guard anchors.allSatisfy({ current[$0.identifier] != nil }) else { status.text = "Wait for the captured floor anchors to update."; return }
            let heights = anchors.compactMap { current[$0.identifier]?.columns.3.y } + [point.y]
            if let low = heights.min(), let high = heights.max(), high - low > 0.02 {
                status.text = "Choose one floor level. The captured height span must stay within 2 cm."; return
            }
        }
        if mode == "distance" {
            deliver(payload(points: [hit.worldTransform], camera: frame.camera.transform, frame: frame))
            return
        }
        let anchor = ARAnchor(name: "measurement-\(anchors.count + 1)", transform: hit.worldTransform)
        anchors.append(anchor); sceneView.session.add(anchor: anchor)
        status.text = "Point \(anchors.count) captured on a detected plane."
        refreshInstructions()
    }
    @objc private func undoPoint() { guard !completed, let last = anchors.popLast() else { return }; sceneView.session.remove(anchor: last); refreshInstructions() }
    @objc private func finishCapture() {
        guard !completed else { return }
        guard let frame = sceneView.session.currentFrame, case .normal = frame.camera.trackingState else { status.text = "Wait for normal tracking before finishing."; return }
        guard (mode == "box" ? anchors.count == 4 : anchors.count >= 3) else { return }
        let current = Dictionary(uniqueKeysWithValues: frame.anchors.map { ($0.identifier, $0.transform) })
        guard anchors.allSatisfy({ current[$0.identifier] != nil }) else { status.text = "An anchor is unavailable. Undo or restart this capture."; return }
        let positions = anchors.compactMap { current[$0.identifier] }
        if mode == "room" {
            let heights = positions.map { $0.columns.3.y }
            if let low = heights.min(), let high = heights.max(), high - low > 0.02 {
                status.text = "Refined floor anchors differ by more than 2 cm. Undo and recapture the affected corners."; return
            }
        }
        deliver(payload(points: positions, camera: frame.camera.transform, frame: frame))
    }
    private func vector(_ transform: simd_float4x4) -> [String: Double] { let p = transform.columns.3; return ["x": Double(p.x),"y": Double(p.y),"z": Double(p.z)] }
    private func payload(points: [simd_float4x4], camera: simd_float4x4, frame: ARFrame) -> [String: Any] {
        let labels = mode == "box" ? ["origin","width","depth","height"] : points.indices.map { mode == "distance" ? "target" : "floor-\($0+1)" }
        return ["schemaVersion":"1.0", "sessionId":sessionID, "coordinateSystem":"right-handed-y-up", "units":"m", "tracking":"normal", "timestamp":ISO8601DateFormatter().string(from: Date()), "points":points.map(vector), "pointLabels":labels, "cameraPosition":vector(camera), "source":"arkit", "mode":mode, "captureMethod":"existing_plane_geometry", "frameTimestampSeconds":frame.timestamp, "accuracyValidated":false]
    }
    private func deliver(_ payload: [String: Any]) { guard !completed else { return }; completed = true; sceneView.session.pause(); completion(payload) }
    @objc private func cancelCapture() { deliver(["error":["code":"cancelled","message":"Live capture was cancelled."]]) }
    @objc private func backgrounded() { deliver(["error":["code":"session_interrupted","message":"Capture stopped when the app entered the background. Start a new capture."]]) }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        DispatchQueue.main.async {
            if case .normal = camera.trackingState { self.trackingNormal = true; self.status.text = "Tracking normal. Aim at a detected surface." }
            else { self.trackingNormal = false; self.status.text = "Tracking limited. Move slowly in a well-lit area with visible texture." }
            self.refreshInstructions()
        }
    }
    func sessionWasInterrupted(_ session: ARSession) { DispatchQueue.main.async { self.deliver(["error":["code":"session_interrupted","message":"The AR session was interrupted. Start again; coordinates cannot be mixed across sessions."]]) } }
    func session(_ session: ARSession, didFailWithError error: Error) { DispatchQueue.main.async { self.deliver(["error":["code":"ar_failed","message":error.localizedDescription]]) } }
    func renderer(_ renderer: SCNSceneRenderer, nodeFor anchor: ARAnchor) -> SCNNode? {
        guard anchor.name?.hasPrefix("measurement-") == true else { return nil }
        let ball = SCNSphere(radius: 0.008); ball.firstMaterial?.diffuse.contents = UIColor.systemMint
        return SCNNode(geometry: ball)
    }
}
