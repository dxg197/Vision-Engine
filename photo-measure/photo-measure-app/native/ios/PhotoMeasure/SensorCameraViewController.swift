import UIKit
import ARKit
import CoreImage
import simd

/// A camera that reads the phone's own sensors through ARKit:
/// - the exact camera intrinsics (focal length in pixels) for the captured photo,
/// - the tilt of the camera's line of sight from gravity (accelerometer + gyro),
/// - the phone's height above the detected floor (visual-inertial tracking).
///
/// Modes: `photo` returns an oriented JPEG with matching intrinsics, gravity and floor
/// height (a floor-calibrated photo); `aim` returns the tilt and height when the cross
/// is on the base of a target; `live` measures continuously from the floor plane:
/// distance to the floor point under the cross, floor lengths, and object heights.
final class SensorCameraViewController: UIViewController, ARSessionDelegate {
    private let sceneView = ARSCNView(frame: .zero)
    private let readout = UILabel()
    private let hint = UILabel()
    private let shutter = UIButton(type: .system)
    private let mode: String
    private let completion: ([String: Any]) -> Void
    private var completed = false
    private var capturing = false
    private var trackingNormal = false
    private var floorHeightM: Float?
    private var tiltDownDeg: Double?
    private var lastHUD = Date.distantPast
    private var lastLog = Date.distantPast
    private let ciContext = CIContext()
    // Live floor measuring.
    private let kindControl = UISegmentedControl(items: ["Distance", "Height"])
    private let mark = UIButton(type: .system)
    private var marked: SIMD3<Float>?
    private var markedHorizontalM: Float?
    private var markerNode: SCNNode?
    private var liveValue: [String: Any]?

    init(mode: String, completion: @escaping ([String: Any]) -> Void) {
        self.mode = mode; self.completion = completion
        super.init(nibName: nil, bundle: nil)
    }
    required init?(coder: NSCoder) { fatalError("Use init(mode:completion:)") }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        sceneView.translatesAutoresizingMaskIntoConstraints = false
        sceneView.session.delegate = self
        view.addSubview(sceneView)
        NSLayoutConstraint.activate([
            sceneView.leadingAnchor.constraint(equalTo: view.leadingAnchor), sceneView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            sceneView.topAnchor.constraint(equalTo: view.topAnchor), sceneView.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
        if mode == "aim" || mode == "live" {
            let cross = UILabel(); cross.text = "+"; cross.textColor = .white
            cross.font = .systemFont(ofSize: 48, weight: .thin); cross.translatesAutoresizingMaskIntoConstraints = false
            cross.isAccessibilityElement = false; view.addSubview(cross)
            NSLayoutConstraint.activate([cross.centerXAnchor.constraint(equalTo: view.centerXAnchor), cross.centerYAnchor.constraint(equalTo: view.centerYAnchor)])
        }

        let top = UIStackView(arrangedSubviews: [readout, hint]); top.axis = .vertical; top.spacing = 4
        top.backgroundColor = UIColor.black.withAlphaComponent(0.6)
        top.isLayoutMarginsRelativeArrangement = true; top.layoutMargins = UIEdgeInsets(top: 10, left: 14, bottom: 10, right: 14)
        top.translatesAutoresizingMaskIntoConstraints = false
        readout.font = .monospacedDigitSystemFont(ofSize: 20, weight: .semibold); readout.textColor = .white; readout.numberOfLines = 0
        hint.font = .preferredFont(forTextStyle: .subheadline); hint.textColor = UIColor.white.withAlphaComponent(0.85); hint.numberOfLines = 0
        view.addSubview(top)

        let cancel = UIButton(type: .system); cancel.setTitle("Cancel", for: .normal); cancel.addTarget(self, action: #selector(cancelTapped), for: .touchUpInside)
        shutter.setTitle(mode == "aim" ? "Measure" : mode == "live" ? "Save" : "Take photo", for: .normal); shutter.addTarget(self, action: #selector(shutterTapped), for: .touchUpInside)
        mark.addTarget(self, action: #selector(markTapped), for: .touchUpInside)
        let buttons = UIStackView(arrangedSubviews: mode == "live" ? [cancel, mark, shutter] : [cancel, shutter]); buttons.distribution = .fillEqually; buttons.spacing = 10
        if mode == "live" {
            kindControl.selectedSegmentIndex = 0
            kindControl.addTarget(self, action: #selector(kindChanged), for: .valueChanged)
            kindControl.selectedSegmentTintColor = UIColor(red: 0.02, green: 0.42, blue: 0.36, alpha: 1)
            kindControl.setTitleTextAttributes([.foregroundColor: UIColor.white], for: .normal)
            top.addArrangedSubview(kindControl)
        }
        for b in [cancel, shutter, mark] {
            b.tintColor = .white; b.titleLabel?.font = .preferredFont(forTextStyle: .headline)
            b.backgroundColor = UIColor(red: 0.02, green: 0.42, blue: 0.36, alpha: 1); b.layer.cornerRadius = 8
            b.heightAnchor.constraint(greaterThanOrEqualToConstant: 52).isActive = true
        }
        buttons.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(buttons)
        NSLayoutConstraint.activate([
            top.leadingAnchor.constraint(equalTo: view.leadingAnchor), top.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            top.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            buttons.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 16), buttons.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -16),
            buttons.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -12)
        ])
        NotificationCenter.default.addObserver(self, selector: #selector(backgrounded), name: UIApplication.didEnterBackgroundNotification, object: nil)
        updateHUD()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard !completed else { return }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal]
        if mode == "photo", #available(iOS 16.0, *),
           let format = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = format
        }
        sceneView.session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }
    override func viewWillDisappear(_ animated: Bool) { super.viewWillDisappear(animated); sceneView.session.pause() }
    deinit { NotificationCenter.default.removeObserver(self) }

    // MARK: sensors

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let camera = frame.camera.transform
        let forward = -SIMD3<Float>(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z)
        let tilt = Double(asin(max(-1, min(1, -forward.y)))) * 180 / .pi
        let cameraY = camera.columns.3.y
        // Floor: an upward-facing horizontal plane at least 25 cm below the camera.
        // Prefer one ARKit classifies as floor; otherwise the lowest such plane.
        let planes = frame.anchors.compactMap { $0 as? ARPlaneAnchor }
            .filter { $0.alignment == .horizontal && $0.transform.columns.1.y > 0.9 && cameraY - $0.transform.columns.3.y > 0.25 }
        let floors = planes.filter { if case .floor = $0.classification { return true }; return false }
        let floorY = (floors.isEmpty ? planes : floors).map { $0.transform.columns.3.y }.min()
        let normal: Bool = { if case .normal = frame.camera.trackingState { return true }; return false }()
        DispatchQueue.main.async {
            self.tiltDownDeg = tilt
            self.trackingNormal = normal
            self.floorHeightM = floorY.map { cameraY - $0 }
            if self.mode == "live" { self.updateLive(floorY: floorY, camera: camera) }
            if Date().timeIntervalSince(self.lastHUD) > 0.1 { self.lastHUD = Date(); self.updateHUD() }
            #if DEBUG
            if Date().timeIntervalSince(self.lastLog) > 1.0 {
                self.lastLog = Date()
                let (o, d) = self.centreRay()
                let planeText = planes.map { p -> String in
                    let cls: String = { switch p.classification { case .floor: return "floor"; case .table: return "table"; case .seat: return "seat"; case .wall: return "wall"; case .ceiling: return "ceiling"; default: return "none" } }()
                    return String(format: "%@ y=%.3f below=%.3f", cls, p.transform.columns.3.y, cameraY - p.transform.columns.3.y)
                }.joined(separator: "; ")
                print(String(format: "PMDIAG mode=%@ tilt=%.2f fwd=(%.3f,%.3f,%.3f) cam=(%.3f,%.3f,%.3f) ray=(%.3f,%.3f,%.3f) rayDown=%.2f floorY=%@ height=%@ view=%.0fx%.0f planes=[%@] live=%@",
                             self.mode, tilt, forward.x, forward.y, forward.z, camera.columns.3.x, cameraY, camera.columns.3.z, d.x, d.y, d.z,
                             Double(asin(max(-1, min(1, -d.y)))) * 180 / .pi,
                             floorY.map { String(format: "%.3f", $0) } ?? "nil", self.floorHeightM.map { String(format: "%.3f", $0) } ?? "nil",
                             self.sceneView.bounds.width, self.sceneView.bounds.height, planeText, String(describing: self.liveValue ?? [:])))
                _ = o
            }
            #endif
        }
    }

    // MARK: live floor measuring

    /// World ray through the centre of the screen (where the cross is).
    private func centreRay() -> (SIMD3<Float>, SIMD3<Float>) {
        let c = CGPoint(x: sceneView.bounds.midX, y: sceneView.bounds.midY)
        let near = sceneView.unprojectPoint(SCNVector3(Float(c.x), Float(c.y), 0))
        let far = sceneView.unprojectPoint(SCNVector3(Float(c.x), Float(c.y), 1))
        let o = SIMD3<Float>(near.x, near.y, near.z)
        return (o, simd_normalize(SIMD3<Float>(far.x, far.y, far.z) - o))
    }
    private func floorHit(_ floorY: Float) -> SIMD3<Float>? {
        let (o, d) = centreRay()
        guard d.y < -sin(Float(1.5) * .pi / 180) else { return nil }   // at or near the horizon
        let t = (floorY - o.y) / d.y
        guard t > 0, t < 60 else { return nil }
        return o + t * d
    }
    private var heightMode: Bool { kindControl.selectedSegmentIndex == 1 }

    private func updateLive(floorY: Float?, camera: simd_float4x4) {
        liveValue = nil
        let cam = SIMD3<Float>(camera.columns.3.x, camera.columns.3.y, camera.columns.3.z)
        let horizontalTo = { (p: SIMD3<Float>) -> Float in simd_length(SIMD2<Float>(p.x - cam.x, p.z - cam.z)) }
        // Height measures up from a floor base; distance can use a wall before the floor is found.
        if heightMode && floorY == nil { return }
        if heightMode, let base = marked {
            // Closest approach between the vertical line through the base and the cross ray.
            let (o, r) = centreRay(), up = SIMD3<Float>(0, 1, 0), w = base - o
            let b = simd_dot(up, r), d = simd_dot(up, w), e = simd_dot(r, w), den = 1 - b * b
            if den > 1e-6 {
                let s = (b * e - d) / den, t = (e - b * d) / den
                // Only when the cross passes close to the object's vertical line, not beside it.
                let miss = simd_distance(base + s * up, o + t * r)
                if s > 0, t > 0, miss <= max(0.04, 0.05 * t) { liveValue = ["kind": "height", "heightM": Double(s), "horizontalM": Double(markedHorizontalM ?? horizontalTo(base))] }
            }
        } else if let (hit, surface) = aimedPoint(floorY: floorY, camera: cam) {
            if let start = marked { liveValue = ["kind": "floor-length", "lengthM": Double(simd_length(hit - start)), "surface": surface] }
            else { liveValue = ["kind": "point", "horizontalM": Double(horizontalTo(hit)), "slantRangeM": Double(simd_length(hit - cam)), "surface": surface] }
        }
    }

    /// The point under the cross: the floor-plane intersection, unless ARKit finds a
    /// wall or object in front of it along the same line (the floor point would then
    /// lie hidden behind that surface). Returns the point and "floor", "wall" or "surface".
    private func aimedPoint(floorY: Float?, camera cam: SIMD3<Float>) -> (SIMD3<Float>, String)? {
        let floor = floorY.flatMap { floorHit($0) }
        let centre = CGPoint(x: sceneView.bounds.midX, y: sceneView.bounds.midY)
        var surface: (SIMD3<Float>, String)?
        if let query = sceneView.raycastQuery(from: centre, allowing: .estimatedPlane, alignment: .any),
           let result = sceneView.session.raycast(query).first {
            let t = result.worldTransform
            let p = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
            let normalUp = abs(t.columns.1.y)
            // Horizontal hits at floor height are the floor itself; keep the plane intersection for those.
            let horizontal = normalUp > 0.9
            let isFloor = horizontal && floorY.map { p.y - $0 < 0.10 } == true
            if !isFloor { surface = (p, normalUp < 0.3 ? "wall" : "surface") }
        }
        switch (floor, surface) {
        case let (f?, s?): return simd_length(s.0 - cam) + 0.05 < simd_length(f - cam) ? s : (f, "floor")
        case let (f?, nil): return (f, "floor")
        case let (nil, s?): return s
        default: return nil
        }
    }

    /// What the cross is on in aim mode: a wall or object nearer than the floor point.
    private func aimSurface() -> (kind: String, horizontalM: Double, slantM: Double)? {
        guard let cam4 = sceneView.session.currentFrame?.camera.transform.columns.3 else { return nil }
        let cam = SIMD3<Float>(cam4.x, cam4.y, cam4.z)
        guard let (hit, kind) = aimedPoint(floorY: currentFloorY(), camera: cam), kind != "floor" else { return nil }
        return (kind, Double(simd_length(SIMD2<Float>(hit.x - cam.x, hit.z - cam.z))), Double(simd_length(hit - cam)))
    }

    private func liveText() -> String {
        guard let v = liveValue else {
            if floorHeightM == nil { return heightMode ? "Finding the floor…" : "Finding the floor… (or aim at a wall)" }
            return heightMode && marked != nil ? "Aim the cross at the top of the object." : "Aim at the floor or a wall; move a little so the phone can find it."
        }
        let f = { (k: String) in self.feetInches(Float(v[k] as? Double ?? 0)) }
        switch v["kind"] as? String {
        case "height": return "Height  \(f("heightM"))"
        case "floor-length": return "From start  \(f("lengthM"))"
        default:
            let name = (v["surface"] as? String).map { $0 == "floor" ? "Floor point" : $0 == "wall" ? "Wall" : "Surface" } ?? "Floor point"
            return "\(name)  \(f("horizontalM")) away\nStraight line  \(f("slantRangeM"))"
        }
    }

    @objc private func markTapped() {
        let floorY = currentFloorY()
        guard let cam = sceneView.session.currentFrame?.camera.transform.columns.3, floorY != nil || !heightMode else { hint.text = "Point at the floor for a moment so the phone can find it."; return }
        // Height needs a base on the floor; distance starts wherever the readout points.
        let aimed = heightMode ? floorY.flatMap { floorHit($0) }.map { ($0, "floor") } : aimedPoint(floorY: floorY, camera: SIMD3<Float>(cam.x, cam.y, cam.z))
        guard let pair = aimed, !heightMode || pair.1 == "floor" else { hint.text = heightMode ? "Put the cross where the object meets the floor." : "Aim at the floor or a wall first."; return }
        let hit = pair.0
        marked = hit
        if let cam = sceneView.session.currentFrame?.camera.transform.columns.3 {
            markedHorizontalM = simd_length(SIMD2<Float>(hit.x - cam.x, hit.z - cam.z))
        }
        markerNode?.removeFromParentNode()
        let dot = SCNNode(geometry: SCNSphere(radius: 0.02)); dot.geometry?.firstMaterial?.diffuse.contents = UIColor.systemMint
        dot.simdPosition = hit; sceneView.scene.rootNode.addChildNode(dot); markerNode = dot
        updateHUD()
    }
    @objc private func kindChanged() { marked = nil; markedHorizontalM = nil; markerNode?.removeFromParentNode(); markerNode = nil; liveValue = nil; updateHUD() }
    private func currentFloorY() -> Float? {
        guard let h = floorHeightM, let cam = sceneView.session.currentFrame?.camera.transform.columns.3 else { return nil }
        return cam.y - h
    }

    private func feetInches(_ meters: Float) -> String {
        let inches = Double(meters) / 0.0254
        let feet = Int(inches / 12), rest = inches - Double(feet) * 12
        return String(format: "%d ft %.1f in", feet, rest)
    }

    private func updateHUD() {
        var lines: [String] = []
        if let tilt = tiltDownDeg {
            lines.append(tilt >= 0 ? String(format: "Tilt  %.1f° down", tilt) : String(format: "Tilt  %.1f° up", -tilt))
        } else { lines.append("Tilt  —") }
        lines.append(floorHeightM.map { "Phone height  \(feetInches($0))" } ?? "Phone height  finding floor…")
        if mode == "aim", let s = aimSurface() {
            lines.append("\(s.kind == "wall" ? "Wall" : "Surface") under the cross  \(feetInches(Float(s.horizontalM)))")
        }
        if mode == "live" {
            // Diagnostic line: aim angle and phone height, to check against reality.
            let aim = tiltDownDeg.map { String(format: "Aim %.1f° %@", abs($0), $0 >= 0 ? "down" : "up") } ?? "Aim —"
            lines = [liveText(), aim + (floorHeightM.map { " · phone \(feetInches($0))" } ?? "")]
        }
        readout.text = lines.joined(separator: "\n")
        if !trackingNormal {
            hint.text = "Move the phone slowly so it can track the room."
        } else if floorHeightM == nil {
            hint.text = "Point at the floor for a moment so the phone can measure its height."
        } else {
            switch mode {
            case "aim": hint.text = "Hold the phone where you'll measure from. Put the cross on the base of the target, then tap Measure."
            case "live":
                if heightMode { hint.text = marked == nil ? "Put the cross where the object meets the floor, then tap Mark base." : "Now aim at the top of the object, then tap Save." }
                else { hint.text = marked == nil ? "The distance to the floor under the cross updates live. Tap Mark start to measure from a point." : "Aim at the end point on the floor, then tap Save." }
            default: hint.text = "Take the photo where you stand. Keep the floor in view; the phone records its height and tilt with it."
            }
        }
        if mode == "live" {
            mark.setTitle(heightMode ? "Mark base" : "Mark start", for: .normal)
            mark.isEnabled = trackingNormal && (floorHeightM != nil || !heightMode); mark.alpha = mark.isEnabled ? 1 : 0.5
        }
        shutter.isEnabled = !capturing && (mode == "photo" || trackingNormal) && (mode != "live" || liveValue != nil)
        shutter.alpha = shutter.isEnabled ? 1 : 0.5
    }

    // MARK: capture

    @objc private func shutterTapped() {
        guard !completed, !capturing, let frame = sceneView.session.currentFrame else { return }
        if mode == "live" {
            guard trackingNormal, var value = liveValue else { return }
            value["mode"] = "live-floor"; value["source"] = "arkit"; value["cameraHeightM"] = floorHeightM.map { Double($0) } ?? NSNull()
            value["tiltDownDeg"] = tiltDownDeg ?? NSNull(); value["accuracyValidated"] = false
            value["timestamp"] = ISO8601DateFormatter().string(from: Date())
            deliver(value)
            return
        }
        if mode == "aim" {
            guard trackingNormal, let tilt = tiltDownDeg else { return }
            var result: [String: Any] = ["mode": "aim", "source": "arkit", "tiltDownDeg": tilt, "accuracyValidated": false,
                                         "trackingNormal": true, "timestamp": ISO8601DateFormatter().string(from: Date())]
            // Pointed at a wall or object: height-and-tilt would hit the floor behind it,
            // so also report the distance to the surface ARKit finds under the cross.
            if let s = aimSurface() {
                result["surface"] = s.kind; result["surfaceHorizontalM"] = s.horizontalM; result["surfaceSlantM"] = s.slantM
            }
            result["cameraHeightM"] = floorHeightM.map { Double($0) } ?? NSNull()
            result["heightSource"] = floorHeightM == nil ? NSNull() : "arkit-floor-plane"
            deliver(result)
            return
        }
        capturing = true; updateHUD()
        let tilt = tiltDownDeg, height = floorHeightM, normal = trackingNormal
        let finish: (ARFrame) -> Void = { [weak self] captured in
            guard let self else { return }
            DispatchQueue.global(qos: .userInitiated).async {
                let result = self.photoPayload(captured, tilt: tilt, height: height, trackingNormal: normal)
                DispatchQueue.main.async { self.capturing = false; self.deliver(result) }
            }
        }
        if #available(iOS 16.0, *) {
            sceneView.session.captureHighResolutionFrame { highRes, _ in
                DispatchQueue.main.async { finish(highRes ?? frame) }
            }
        } else { finish(frame) }
    }

    /// Orient the raw (landscape) camera image so world-up is at the top, scale its
    /// long side to at most 3024 px, and transform the intrinsics to match.
    private func photoPayload(_ frame: ARFrame, tilt: Double?, height: Float?, trackingNormal: Bool) -> [String: Any] {
        let buffer = frame.capturedImage
        let w = Double(CVPixelBufferGetWidth(buffer)), h = Double(CVPixelBufferGetHeight(buffer))
        let K = frame.camera.intrinsics
        // Intrinsics refer to camera.imageResolution; a high-resolution capture's
        // buffer can be larger, so rescale to the buffer actually encoded.
        let res = frame.camera.imageResolution
        let sx = res.width > 0 ? w / Double(res.width) : 1, sy = res.height > 0 ? h / Double(res.height) : 1
        guard abs(sx - sy) <= 0.01 * sx else {
            return ["error": ["code": "intrinsics_mismatch", "message": "The photo and the camera's calibration don't match. Take the photo again."]]
        }
        var fx = Double(K[0][0]) * sx, fy = Double(K[1][1]) * sy, cx = Double(K[2][0]) * sx, cy = Double(K[2][1]) * sy
        #if DEBUG
        NSLog("PhotoMeasure capture: buffer %.0fx%.0f, intrinsics for %.0fx%.0f, fx %.1f -> %.1f", w, h, Double(res.width), Double(res.height), Double(K[0][0]), fx)
        #endif
        // World up in camera axes (x right along the raw image, y up, z backward).
        let R = frame.camera.transform
        let up = SIMD3<Float>(R.columns.0.y, R.columns.1.y, R.columns.2.y)
        let orientation: CGImagePropertyOrientation
        var outW = w, outH = h
        if abs(up.x) > abs(up.y) {
            outW = h; outH = w; swap(&fx, &fy)
            if up.x < 0 { orientation = .right; (cx, cy) = (h - cy, cx) }   // portrait
            else { orientation = .left; (cx, cy) = (cy, w - cx) }           // portrait upside down
        } else if up.y >= 0 { orientation = .up }
        else { orientation = .down; (cx, cy) = (w - cx, h - cy) }
        // Gravity (down) in OpenCV camera axes of the oriented image: x right, y down, z forward.
        let raw = SIMD3<Double>(Double(-up.x), Double(up.y), Double(up.z))
        let gravity: [Double]
        switch orientation {
        case .right: gravity = [-raw.y, raw.x, raw.z]
        case .left: gravity = [raw.y, -raw.x, raw.z]
        case .down: gravity = [-raw.x, -raw.y, raw.z]
        default: gravity = [raw.x, raw.y, raw.z]
        }
        let scale = min(1, 3024 / max(outW, outH))
        var image = CIImage(cvPixelBuffer: buffer).oriented(orientation)
        if scale < 1 { image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) }
        let width = Int((outW * scale).rounded()), heightPx = Int((outH * scale).rounded())
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = ciContext.jpegRepresentation(of: image, colorSpace: space,
                                                      options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.92])
        else { return ["error": ["code": "capture_failed", "message": "The photo could not be encoded."]] }
        var result: [String: Any] = [
            "mode": "photo", "source": "arkit", "accuracyValidated": false,
            "imageBase64": jpeg.base64EncodedString(), "width": width, "height": heightPx,
            "intrinsics": ["fx": fx * scale, "fy": fy * scale, "cx": cx * scale, "cy": cy * scale, "width": width, "height": heightPx],
            "trackingNormal": trackingNormal, "timestamp": ISO8601DateFormatter().string(from: Date())
        ]
        result["tiltDownDeg"] = tilt ?? NSNull()
        result["cameraHeightM"] = height.map { Double($0) } ?? NSNull()
        result["gravity"] = gravity
        return result
    }

    private func deliver(_ payload: [String: Any]) { guard !completed else { return }; completed = true; sceneView.session.pause(); completion(payload) }
    @objc private func cancelTapped() { deliver(["error": ["code": "cancelled", "message": "The camera was closed."]]) }
    @objc private func backgrounded() { deliver(["error": ["code": "session_interrupted", "message": "The camera stopped when the app went to the background."]]) }
    func session(_ session: ARSession, didFailWithError error: Error) { DispatchQueue.main.async { self.deliver(["error": ["code": "ar_failed", "message": error.localizedDescription]]) } }
}
