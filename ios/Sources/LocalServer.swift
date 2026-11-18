import Foundation
import Network

/// A minimal static-file HTTP/1.1 server bound to the loopback interface only, serving the bundled web app.
/// GET only, one request per connection, no directory listings, no paths outside the bundle folder.
final class LocalServer {
    private let root: URL
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "station.server")
    private static let mime: [String: String] = [
        "html": "text/html; charset=utf-8", "js": "text/javascript", "mjs": "text/javascript", "css": "text/css",
        "json": "application/json", "wasm": "application/wasm", "onnx": "application/octet-stream",
        "svg": "image/svg+xml", "png": "image/png", "webmanifest": "application/manifest+json",
    ]

    init(root: URL) { self.root = root.standardizedFileURL }

    /// Starts on an ephemeral loopback port and returns it.
    func start() throws -> UInt16 {
        // Bind to 127.0.0.1 explicitly: loopback-only, so nothing off the device can connect. (acceptLocalOnly /
        // requiredInterfaceType silently drop WebKit's connections in the simulator.)
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
        let l = try NWListener(using: params)
        let ready = DispatchSemaphore(value: 0)
        l.stateUpdateHandler = { if case .ready = $0 { ready.signal() } }
        l.newConnectionHandler = { [weak self] c in self?.handle(c) }
        l.start(queue: queue)
        listener = l
        _ = ready.wait(timeout: .now() + 5)
        guard let port = l.port?.rawValue else { throw NSError(domain: "LocalServer", code: 1) }
        return port
    }

    private func handle(_ c: NWConnection) {
        c.start(queue: queue)
        receive(c, Data())
    }

    private func receive(_ c: NWConnection, _ buf: Data) {
        c.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, done, err in
            guard let self = self else { return }
            var b = buf; if let d = data { b.append(d) }
            if let end = b.range(of: Data("\r\n\r\n".utf8)) {
                self.respond(c, String(decoding: b[..<end.lowerBound], as: UTF8.self))
            } else if err == nil && !done && b.count < 16384 {
                self.receive(c, b)
            } else { c.cancel() }
        }
    }

    private func respond(_ c: NWConnection, _ head: String) {
        let parts = head.split(separator: "\r\n").first?.split(separator: " ") ?? []
        guard parts.count >= 2, parts[0] == "GET" else { return send(c, 405, "text/plain", Data("method not allowed".utf8)) }
        var path = String(parts[1]).components(separatedBy: "?")[0].removingPercentEncoding ?? "/"
        if path == "/" { path = "/index.html" }
        let file = root.appendingPathComponent(String(path.dropFirst())).standardizedFileURL
        guard file.path.hasPrefix(root.path + "/"), let body = try? Data(contentsOf: file) else {
            return send(c, 404, "text/plain", Data("not found".utf8))
        }
        send(c, 200, Self.mime[file.pathExtension.lowercased()] ?? "application/octet-stream", body)
    }

    private func send(_ c: NWConnection, _ code: Int, _ type: String, _ body: Data) {
        let reason = [200: "OK", 404: "Not Found", 405: "Method Not Allowed"][code] ?? "Error"
        var out = Data("HTTP/1.1 \(code) \(reason)\r\nContent-Type: \(type)\r\nContent-Length: \(body.count)\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".utf8)
        out.append(body)
        c.send(content: out, completion: .contentProcessed { _ in c.cancel() })
    }
}
