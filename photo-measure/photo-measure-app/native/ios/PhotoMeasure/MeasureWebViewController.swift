import UIKit
import WebKit
import ARKit
import AVFoundation

private final class WeakScriptHandler: NSObject, WKScriptMessageHandler {
    weak var target: WKScriptMessageHandler?
    init(_ target: WKScriptMessageHandler) { self.target = target }
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(userContentController, didReceive: message)
    }
}

final class MeasureWebViewController: UIViewController, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate {
    private var web: WKWebView!
    private var webRoot: URL!
    private var captureActive = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        guard let root = Bundle.main.url(forResource: "www", withExtension: nil) else {
            let label = UILabel(frame: view.bounds)
            label.numberOfLines = 0
            label.text = "Web assets missing. Run scripts/sync_native_assets.py, then rebuild."
            view.addSubview(label)
            return
        }
        webRoot = root.standardizedFileURL
        let configuration = WKWebViewConfiguration()
        configuration.userContentController.add(WeakScriptHandler(self), name: "photoMeasure")
        configuration.defaultWebpagePreferences.allowsContentJavaScript = true
        configuration.websiteDataStore = .default()
        web = WKWebView(frame: .zero, configuration: configuration)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(web)
        NSLayoutConstraint.activate([
            web.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            web.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            web.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor)
        ])
        web.loadFileURL(root.appendingPathComponent("index.html"), allowingReadAccessTo: root)
    }

    private func isTrusted(_ url: URL?) -> Bool {
        guard let url, url.isFileURL, let webRoot else { return false }
        return url.standardizedFileURL.path.hasPrefix(webRoot.path + "/")
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        decisionHandler(isTrusted(navigationAction.request.url) ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? { nil }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        guard frame.isMainFrame, isTrusted(frame.request.url), presentedViewController == nil else { completionHandler(false); return }
        let alert = UIAlertController(title: "Photo Measure", message: String(message.prefix(4000)), preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "Cancel", style: .cancel) { _ in completionHandler(false) })
        alert.addAction(UIAlertAction(title: "Continue", style: .destructive) { _ in completionHandler(true) })
        present(alert, animated: true)
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "photoMeasure", message.frameInfo.isMainFrame,
              isTrusted(message.frameInfo.request.url), let body = message.body as? [String: Any],
              let action = body["action"] as? String else { return }
        switch action {
        case "capture":
            guard let mode = body["mode"] as? String, ["distance", "box", "room", "roomceiling", "scan", "photo", "aim", "live"].contains(mode) else {
                sendError("invalid_mode", "Select distance, box, room, 3D scan, photo, or aim capture."); return
            }
            startCapture(mode: mode)
        case "saveFile": saveFile(body)
        default: sendError("unsupported_action", "This native action is not supported.")
        }
    }

    private func startCapture(mode: String) {
        guard !captureActive, presentedViewController == nil else {
            sendError("busy", "Finish the current native action first."); return
        }
        guard ARWorldTrackingConfiguration.isSupported else {
            sendError("ar_unavailable", "This device does not support AR world tracking. Use photo or manual measurement."); return
        }
        captureActive = true
        let presentCapture = { [weak self] in
            guard let self else { return }
            guard self.presentedViewController == nil, self.view.window != nil,
                  UIApplication.shared.applicationState != .background else {
                self.captureActive = false
                self.sendError("session_interrupted", "Return to the app and start a new capture.")
                return
            }
            let onComplete: ([String: Any]) -> Void = { [weak self] result in
                guard let self else { return }
                self.dismiss(animated: true) {
                    self.captureActive = false
                    self.send(result)
                }
            }
            let controller: UIViewController
            switch mode {
            case "scan": controller = SpatialCaptureViewController(completion: onComplete)
            case "photo", "aim", "live": controller = SensorCameraViewController(mode: mode, completion: onComplete)
            default: controller = ARMeasureViewController(mode: mode, completion: onComplete)
            }
            controller.modalPresentationStyle = .fullScreen
            self.present(controller, animated: true)
        }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: presentCapture()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    if granted { presentCapture() }
                    else { self?.captureActive = false; self?.sendError("camera_denied", "Camera permission is needed for live measurements.") }
                }
            }
        default: captureActive = false; sendError("camera_denied", "Allow camera access in Settings to use live measurements.")
        }
    }

    private func send(_ payload: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(payload),
              let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        web.evaluateJavaScript("window.PhotoMeasureBridge && window.PhotoMeasureBridge.receive(\(json));", completionHandler: nil)
    }
    private func sendError(_ code: String, _ message: String) { send(["error": ["code": code, "message": message]]) }

    private func saveFile(_ body: [String: Any]) {
        guard !captureActive, presentedViewController == nil else { sendError("busy", "Close the current native view first."); return }
        guard let name = body["name"] as? String, !name.isEmpty, name.count <= 120,
              name == URL(fileURLWithPath: name).lastPathComponent,
              !name.contains("\\"), !name.contains(".."),
              let base64 = body["base64"] as? String, base64.count <= 24_000_000,
              let data = Data(base64Encoded: base64), data.count <= 16_000_000 else {
            sendError("invalid_export", "The export name or data is invalid, or the export exceeds 16 MB."); return
        }
        do {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let file = folder.appendingPathComponent(name)
            try data.write(to: file, options: .atomic)
            let share = UIActivityViewController(activityItems: [file], applicationActivities: nil)
            share.popoverPresentationController?.sourceView = view
            share.popoverPresentationController?.sourceRect = CGRect(x: view.bounds.midX, y: view.bounds.midY, width: 1, height: 1)
            share.completionWithItemsHandler = { _, _, _, _ in try? FileManager.default.removeItem(at: folder) }
            present(share, animated: true)
        } catch { sendError("export_failed", "The export could not be prepared.") }
    }
}
