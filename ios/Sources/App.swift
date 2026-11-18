import SwiftUI
import WebKit

/// Inspection Station for iPhone and iPad: the bundled web app in a WKWebView, fully offline.
/// The files are served by LocalServer on http://127.0.0.1:<port>. WebKit treats loopback as a secure context, so the
/// camera (getUserMedia), module Web Workers, WASM and IndexedDB all work as they do in Safari.
@main
struct InspectionStationApp: App {
    var body: some Scene {
        WindowGroup {
            StationView()
                .ignoresSafeArea(.container, edges: .bottom)
                .background(Color(red: 0.086, green: 0.075, blue: 0.059))
                .onAppear { UIApplication.shared.isIdleTimerDisabled = true }   // stations stay awake on the line
        }
    }
}

struct StationView: UIViewRepresentable {
    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.userContentController.add(context.coordinator, name: "saveFile")
        cfg.userContentController.add(context.coordinator, name: "log")
        // Page errors go to the device log (Console.app / `log stream`), so field problems can be diagnosed.
        let js = """
        (function(){ const send = (k, a) => { try { window.webkit.messageHandlers.log.postMessage(k + ': ' + Array.from(a).map(String).join(' ')); } catch (e) {} };
          const e0 = console.error; console.error = function(){ send('error', arguments); e0.apply(console, arguments); };
          window.addEventListener('error', ev => send('uncaught', [ev.message, ev.filename + ':' + ev.lineno]));
          window.addEventListener('unhandledrejection', ev => send('rejection', [ev.reason && (ev.reason.stack || ev.reason)]));
          document.addEventListener('DOMContentLoaded', () => send('ready', [document.title, innerWidth + 'x' + innerHeight])); })();
        """
        cfg.userContentController.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentStart, forMainFrameOnly: false))
        let web = WKWebView(frame: .zero, configuration: cfg)
        web.isOpaque = false
        web.backgroundColor = UIColor(red: 0.086, green: 0.075, blue: 0.059, alpha: 1)
        web.scrollView.contentInsetAdjustmentBehavior = .never
        web.uiDelegate = context.coordinator
        if #available(iOS 16.4, *) { web.isInspectable = true }   // Safari > Develop menu, for debugging builds
        context.coordinator.web = web
        do {
            let port = try context.coordinator.server.start()
            web.load(URLRequest(url: URL(string: "http://127.0.0.1:\(port)/index.html")!))
        } catch {
            web.loadHTMLString("<h2 style='font:20px system-ui;color:#fff'>Could not start the app server: \(error)</h2>", baseURL: nil)
        }
        return web
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}

    final class Coordinator: NSObject, WKUIDelegate, WKScriptMessageHandler {
        let server = LocalServer(root: Bundle.main.url(forResource: "www", withExtension: nil)!)
        weak var web: WKWebView?

        /// Camera prompt: the system permission dialog (NSCameraUsageDescription) is the user's decision; WebKit's
        /// second per-page prompt is skipped because the page is our own bundled code.
        @available(iOS 15.0, *)
        func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                     initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                     decisionHandler: @escaping (WKPermissionDecision) -> Void) {
            decisionHandler(origin.host == "127.0.0.1" ? .grant : .deny)
        }

        func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
            let a = UIAlertController(title: nil, message: message, preferredStyle: .alert)
            a.addAction(UIAlertAction(title: "Cancel", style: .cancel) { _ in completionHandler(false) })
            a.addAction(UIAlertAction(title: "OK", style: .default) { _ in completionHandler(true) })
            top()?.present(a, animated: true)
        }

        /// window.webkit.messageHandlers.saveFile.postMessage({name, type, text}) -> share sheet (Save to Files, AirDrop, Mail)
        func userContentController(_ c: WKUserContentController, didReceive msg: WKScriptMessage) {
            if msg.name == "log" { NSLog("[station] %@", String(describing: msg.body)); return }
            guard msg.name == "saveFile", let d = msg.body as? [String: Any], let name = d["name"] as? String,
                  let text = d["text"] as? String else { return }
            let safe = name.replacingOccurrences(of: "/", with: "_")
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(safe)
            do { try text.write(to: url, atomically: true, encoding: .utf8) } catch { return }
            let share = UIActivityViewController(activityItems: [url], applicationActivities: nil)
            if let pop = share.popoverPresentationController, let v = web {
                pop.sourceView = v; pop.sourceRect = CGRect(x: v.bounds.midX, y: v.bounds.midY, width: 1, height: 1)
            }
            top()?.present(share, animated: true)
        }

        private func top() -> UIViewController? {
            var vc = UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }.first?.rootViewController
            while let p = vc?.presentedViewController { vc = p }
            return vc
        }
    }
}
