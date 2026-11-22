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
    private var guideNodes: [SCNNode] = []
    private var lastLive = Date.distantPast
    // Ceiling room mode: floor height, ceiling height above it, and the wall-base point used to measure it.
    private var floorY: Float?
    private var ceilingHeight: Float?
    private var ceilingSource = ""
    private var ceilingBase: ARAnchor?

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
        config.planeDetection = mode == "room" || mode == "roomceiling" ? [.horizontal] : [.horizontal, .vertical]
        // Geometry-backed plane hits are the baseline. No unvalidated depth fallback is used.
        sceneView.session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }
    override func viewWillDisappear(_ animated: Bool) { super.viewWillDisappear(animated); sceneView.session.pause() }
    deinit { NotificationCenter.default.removeObserver(self) }

    private func refreshInstructions() {
        switch mode {
        case "distance": instructions.text = "Aim the center cross at a detected physical surface, then Measure. Range is from the camera at that instant."
        case "box":
            let labels = ["put the cross where one bottom corner meets the floor or table",
                          "move along one bottom edge to the next corner (width)",
                          "go back to the first corner and along the other bottom edge to its corner (depth)",
                          "aim at the top of any marked corner, following its line up (height)"]
            instructions.text = anchors.count < 4 ? "Box point \(anchors.count + 1)/4: \(labels[anchors.count])." : "Four box points captured. Finish or Undo to adjust."
        case "roomceiling":
            if ceilingHeight == nil {
                instructions.text = ceilingBase == nil
                    ? "Step 1: find the ceiling height. Point at the floor, then put the cross where a wall meets the floor at a clear spot and tap Add point."
                    : "Step 2: aim straight up that wall to where it meets the ceiling, then tap Add point."
            } else {
                instructions.text = "Ceiling corners: tap each corner where two walls meet the ceiling, in order around the room (\(anchors.count) captured). Do not repeat the first corner."
            }
        default: instructions.text = "Room: add floor corners in perimeter order (\(anchors.count) captured). Use the same floor level; do not repeat the first corner."
        }
        updateGuides()
        add.isEnabled = trackingNormal && (mode != "box" || anchors.count < 4) && anchors.count < 100
        undo.isEnabled = !anchors.isEmpty
        finish.isEnabled = trackingNormal && (mode == "box" ? anchors.count == 4 : anchors.count >= 3) && (mode != "roomceiling" || ceilingHeight != nil)
    }

    @objc private func addPoint() {
        guard !completed, anchors.count < 100, mode != "box" || anchors.count < 4 else { return }
        guard let frame = sceneView.session.currentFrame, case .normal = frame.camera.trackingState else { status.text = "Tracking is not normal. Move slowly and wait."; return }
        if mode == "box" { addBoxPoint(frame); return }
        if mode == "roomceiling" { addCeilingPoint(frame); return }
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
    /// Box corners without needing the box's own faces to be detected: the three bottom
    /// corners lie on the floor or table plane the box stands on (a large surface ARKit
    /// finds quickly), and the height is measured straight up from the first corner to
    /// where the cross ray passes closest to that vertical line.
    private func addBoxPoint(_ frame: ARFrame) {
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .existingPlaneInfinite, alignment: .horizontal)
        let cameraY = frame.camera.transform.columns.3.y
        if anchors.count < 3 {
            let hit = sceneView.session.raycast(query).first { r in
                guard let plane = r.anchor as? ARPlaneAnchor else { return false }
                return plane.transform.columns.1.y > 0.9 && r.worldTransform.columns.3.y < cameraY - 0.05
            }
            guard let hit else {
                status.text = "Point at the floor or table the box stands on until the phone finds it, then aim at the corner where the box meets it."; return
            }
            let p = hit.worldTransform.columns.3
            if let first = anchors.first, abs(p.y - first.transform.columns.3.y) > 0.03 {
                status.text = "That point is not on the same surface as the first corner. Aim where the box meets the floor or table."; return
            }
            if let previous = anchors.last, simd_distance(SIMD3<Float>(p.x, p.y, p.z), SIMD3<Float>(previous.transform.columns.3.x, previous.transform.columns.3.y, previous.transform.columns.3.z)) < 0.02 {
                status.text = "That point is too close to the previous one."; return
            }
            let anchor = ARAnchor(name: "measurement-\(anchors.count + 1)", transform: hit.worldTransform)
            anchors.append(anchor); sceneView.session.add(anchor: anchor)
            status.text = "Corner \(anchors.count) placed."
        } else {
            guard let c = heightCandidate(frame) else {
                status.text = "Aim at the top of one of the marked corners: follow its line straight up."; return
            }
            // The capture format puts the height point above the first corner; the
            // height is the same whichever corner's line was used.
            let m0 = frame.anchors.first { $0.identifier == anchors[0].identifier }?.transform ?? anchors[0].transform
            var top = matrix_identity_float4x4; top.columns.3 = SIMD4<Float>(m0.columns.3.x, m0.columns.3.y + c.height, m0.columns.3.z, 1)
            let anchor = ARAnchor(name: "measurement-4", transform: top)
            anchors.append(anchor); sceneView.session.add(anchor: anchor)
            status.text = String(format: "Height %.1f in. Finish, or Undo to aim again.", Double(c.height) / 0.0254)
        }
        refreshInstructions()
    }

    /// Height from the cross: for each marked bottom corner, the point on its vertical
    /// line closest to the cross ray. Use the corner whose line the ray passes nearest,
    /// and only if it passes close (so aiming beside a corner cannot give a height).
    private func heightCandidate(_ frame: ARFrame) -> (height: Float, corner: Int, base: SIMD3<Float>)? {
        guard mode == "box", anchors.count == 3 else { return nil }
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .estimatedPlane, alignment: .any)
        let o = query.origin, d = simd_normalize(query.direction), up = SIMD3<Float>(0, 1, 0)
        var best: (height: Float, corner: Int, base: SIMD3<Float>, miss: Float)?
        for (i, a) in anchors.enumerated() {
            let m = frame.anchors.first { $0.identifier == a.identifier }?.transform ?? a.transform
            let base = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z), w = base - o
            let b = simd_dot(up, d), dd = simd_dot(up, w), e = simd_dot(d, w), den = 1 - b * b
            guard den > 1e-6 else { continue }
            let h = (b * e - dd) / den, t = (e - b * dd) / den
            guard h > 0.02, t > 0 else { continue }
            let miss = simd_distance(base + h * up, o + t * d)
            guard miss <= max(0.04, 0.05 * t) else { continue }
            if best == nil || miss < best!.miss { best = (h, i + 1, base, miss) }
        }
        return best.map { ($0.height, $0.corner, $0.base) }
    }

    /// Thin vertical guide lines above the three bottom corners while aiming for the height.
    private func updateGuides() {
        let want = mode == "box" && anchors.count == 3
        if !want { guideNodes.forEach { $0.removeFromParentNode() }; guideNodes = []; return }
        guard guideNodes.isEmpty else { return }
        for a in anchors {
            let line = SCNCylinder(radius: 0.002, height: 1.5)
            line.firstMaterial?.diffuse.contents = UIColor.systemMint.withAlphaComponent(0.8)
            let node = SCNNode(geometry: line)
            node.simdPosition = SIMD3<Float>(a.transform.columns.3.x, a.transform.columns.3.y + 0.75, a.transform.columns.3.z)
            sceneView.scene.rootNode.addChildNode(node); guideNodes.append(node)
        }
    }

    // MARK: ceiling room mode

    /// The floor under the cross (an upward horizontal plane below the camera).
    private func floorHit(_ frame: ARFrame) -> simd_float4x4? {
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .existingPlaneInfinite, alignment: .horizontal)
        let cameraY = frame.camera.transform.columns.3.y
        return sceneView.session.raycast(query).first { r in
            guard let plane = r.anchor as? ARPlaneAnchor else { return false }
            return plane.transform.columns.1.y > 0.9 && r.worldTransform.columns.3.y < cameraY - 0.25
        }?.worldTransform
    }

    /// Ceiling height from the wall-base point: closest approach of the cross ray to the vertical through it.
    private func ceilingCandidate(_ frame: ARFrame) -> Float? {
        guard let base = ceilingBase else { return nil }
        let m = frame.anchors.first { $0.identifier == base.identifier }?.transform ?? base.transform
        let b0 = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .estimatedPlane, alignment: .any)
        let o = query.origin, d = simd_normalize(query.direction), up = SIMD3<Float>(0, 1, 0), w = b0 - o
        let b = simd_dot(up, d), dd = simd_dot(up, w), e = simd_dot(d, w), den = 1 - b * b
        guard den > 1e-6 else { return nil }
        let h = (b * e - dd) / den, t = (e - b * dd) / den
        guard t > 0, h > 1.5, h < 6, simd_distance(b0 + h * up, o + t * d) <= max(0.05, 0.05 * t) else { return nil }
        return h
    }

    /// A ceiling plane ARKit found and classified (textured ceilings), as a height above the floor.
    private func detectedCeiling(_ frame: ARFrame) -> Float? {
        guard let floorY else { return nil }
        let cameraY = frame.camera.transform.columns.3.y
        let heights = frame.anchors.compactMap { $0 as? ARPlaneAnchor }.filter {
            if case .ceiling = $0.classification { return $0.transform.columns.3.y > cameraY + 0.2 }; return false
        }.map { $0.transform.columns.3.y - floorY }
        return heights.filter { $0 > 1.5 && $0 < 6 }.max()
    }

    private func addCeilingPoint(_ frame: ARFrame) {
        if ceilingHeight == nil {
            if ceilingBase == nil {
                guard let hit = floorHit(frame) else { status.text = "Point at the floor until the phone finds it, then aim where a wall meets the floor."; return }
                floorY = hit.columns.3.y
                if let found = detectedCeiling(frame) { ceilingHeight = found; ceilingSource = "arkit-ceiling-plane"; status.text = String(format: "The phone found the ceiling: %.1f in up. Now tap the ceiling corners.", Double(found) / 0.0254); refreshInstructions(); return }
                let anchor = ARAnchor(name: "measurement-base", transform: hit)
                ceilingBase = anchor; sceneView.session.add(anchor: anchor)
                status.text = "Wall base marked. Now aim straight up the wall to the ceiling."
            } else {
                guard let h = ceilingCandidate(frame) else { status.text = "Aim straight up from the marked spot to where the wall meets the ceiling."; return }
                ceilingHeight = h; ceilingSource = "vertical-from-wall-base"
                status.text = String(format: "Ceiling height %.1f in. Now tap the ceiling corners in order.", Double(h) / 0.0254)
            }
            refreshInstructions(); return
        }
        guard let floorY, let h = ceilingHeight else { return }
        let query = frame.raycastQuery(from: CGPoint(x: 0.5, y: 0.5), allowing: .estimatedPlane, alignment: .any)
        let o = query.origin, d = simd_normalize(query.direction), ceilingY = floorY + h
        // Flat rays meet the ceiling far away, where small aiming errors grow: require some upward tilt.
        guard asin(max(-1, min(1, d.y))) > Float(8.0 * .pi / 180) else { status.text = "Tilt the phone up more at that corner, or step farther from its walls' far side."; return }
        let t = (ceilingY - o.y) / d.y
        guard t > 0, t < 20 else { status.text = "That corner is too far away. Move closer."; return }
        let p = o + t * d
        if let previous = anchors.last, simd_distance(p, SIMD3<Float>(previous.transform.columns.3.x, previous.transform.columns.3.y, previous.transform.columns.3.z)) < 0.05 {
            status.text = "That corner is too close to the previous one."; return
        }
        var m = matrix_identity_float4x4; m.columns.3 = SIMD4<Float>(p.x, p.y, p.z, 1)
        let anchor = ARAnchor(name: "measurement-\(anchors.count + 1)", transform: m)
        anchors.append(anchor); sceneView.session.add(anchor: anchor)
        status.text = "Ceiling corner \(anchors.count) placed."
        refreshInstructions()
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        if mode == "roomceiling", ceilingHeight == nil, ceilingBase != nil, !completed, Date().timeIntervalSince(lastLive) > 0.1 {
            lastLive = Date()
            status.text = ceilingCandidate(frame).map { String(format: "Ceiling height %.1f in. Tap Add point to keep it.", Double($0) / 0.0254) }
                ?? "Aim straight up from the marked spot to where the wall meets the ceiling."
            return
        }
        guard mode == "box", anchors.count == 3, !completed, Date().timeIntervalSince(lastLive) > 0.1 else { return }
        lastLive = Date()
        if let c = heightCandidate(frame) {
            status.text = String(format: "Height %.1f in, above corner %d. Tap Add point to keep it.", Double(c.height) / 0.0254, c.corner)
        } else {
            status.text = "Aim at the top of one of the marked corners: follow its line straight up."
        }
    }

    @objc private func undoPoint() {
        guard !completed else { return }
        if let last = anchors.popLast() { sceneView.session.remove(anchor: last) }
        else if mode == "roomceiling", ceilingHeight != nil { ceilingHeight = nil; if ceilingSource == "arkit-ceiling-plane" { floorY = nil } }
        else if mode == "roomceiling", let base = ceilingBase { sceneView.session.remove(anchor: base); ceilingBase = nil; floorY = nil }
        refreshInstructions()
    }
    @objc private func finishCapture() {
        guard !completed else { return }
        guard let frame = sceneView.session.currentFrame, case .normal = frame.camera.trackingState else { status.text = "Wait for normal tracking before finishing."; return }
        guard (mode == "box" ? anchors.count == 4 : anchors.count >= 3) else { return }
        let current = Dictionary(uniqueKeysWithValues: frame.anchors.map { ($0.identifier, $0.transform) })
        guard anchors.allSatisfy({ current[$0.identifier] != nil }) else { status.text = "An anchor is unavailable. Undo or restart this capture."; return }
        var positions = anchors.compactMap { current[$0.identifier] }
        if mode == "roomceiling" {
            guard let floorY, let h = ceilingHeight else { return }
            // Ceiling corners straight down to floor level give the floor plan.
            positions = positions.map { var m = $0; m.columns.3.y = floorY; return m }
            var out = payload(points: positions, camera: frame.camera.transform, frame: frame)
            out["mode"] = "room"; out["captureMethod"] = "ceiling_plane_intersection"
            out["ceilingHeightM"] = Double(h); out["ceilingHeightSource"] = ceilingSource
            out["pointLabels"] = positions.indices.map { "ceiling-corner-\($0 + 1)" }
            deliver(out); return
        }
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
