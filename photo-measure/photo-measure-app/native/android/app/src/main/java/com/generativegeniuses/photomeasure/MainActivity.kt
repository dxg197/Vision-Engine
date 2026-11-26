package com.generativegeniuses.photomeasure

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Base64
import android.view.WindowInsets
import android.webkit.JavascriptInterface
import android.webkit.JsResult
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import androidx.webkit.WebViewAssetLoader
import com.google.ar.core.ArCoreApk
import org.json.JSONObject
import java.io.ByteArrayInputStream

/** Local-only web host. The bridge is exposed only to bundled, trusted app code. */
class MainActivity : Activity() {
    private lateinit var web: WebView
    private var chooser: ValueCallback<Array<Uri>>? = null
    private var pendingExport: ByteArray? = null
    private var captureActive = false
    private val fileRequest = 20
    private val captureRequest = 21
    private val exportRequest = 22
    private val origin = "appassets.androidplatform.net"
    private val externalLinks = setOf("https://play.google.com/store/apps/details?id=com.google.ar.core", "https://policies.google.com/privacy")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // ARCore's availability check can take a moment; when it settles, the page re-reads sensorCamera().
        try { ArCoreApk.getInstance().checkAvailabilityAsync(this) { runOnUiThread { refreshSensors() } } } catch (_: Exception) {}
        val root = FrameLayout(this)
        root.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars())
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            } else {
                @Suppress("DEPRECATION")
                view.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop, insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
            }
            insets
        }
        web = WebView(this)
        root.addView(web, FrameLayout.LayoutParams(-1, -1))
        setContentView(root)
        val assets = WebViewAssetLoader.Builder().addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this)).build()
        with(web.settings) {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = false
            allowContentAccess = true
            mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
            setSupportMultipleWindows(false)
        }
        web.addJavascriptInterface(NativeBridge(), "PhotoMeasureNative")
        web.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                if (trusted(request.url)) return false
                // The ARCore notice's two links open outside the app; every other navigation stays blocked.
                if (request.hasGesture() && request.url.toString() in externalLinks) {
                    try { startActivity(Intent(Intent.ACTION_VIEW, request.url)) } catch (_: Exception) {}
                }
                return true
            }
            override fun onPageFinished(view: WebView, url: String) { refreshSensors() }
            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? {
                if (trusted(request.url)) return assets.shouldInterceptRequest(request.url)
                    ?: blocked("Missing local asset")
                return blocked("External requests are disabled")
            }
        }
        web.webChromeClient = object : WebChromeClient() {
            override fun onJsConfirm(view: WebView, url: String, message: String, result: JsResult): Boolean {
                if (!trusted(Uri.parse(url)) || captureActive) { result.cancel(); return true }
                AlertDialog.Builder(this@MainActivity).setTitle("Photo Measure").setMessage(message.take(4000))
                    .setPositiveButton("Continue") { _, _ -> result.confirm() }
                    .setNegativeButton("Cancel") { _, _ -> result.cancel() }
                    .setOnCancelListener { result.cancel() }.show()
                return true
            }
            override fun onShowFileChooser(view: WebView, callback: ValueCallback<Array<Uri>>, params: FileChooserParams): Boolean {
                chooser?.onReceiveValue(null); chooser = callback
                val accepts = params.acceptTypes.filter { it.contains('/') }.ifEmpty { listOf("image/*", "application/json", "text/plain") }
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).apply {
                    type = if (accepts.size == 1) accepts.first() else "*/*"
                    putExtra(Intent.EXTRA_MIME_TYPES, accepts.toTypedArray())
                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, false)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                return try { startActivityForResult(intent, fileRequest); true }
                catch (_: Exception) { chooser?.onReceiveValue(null); chooser = null; false }
            }
        }
        web.loadUrl("https://$origin/assets/www/index.html")
    }

    private fun refreshSensors() {
        if (!::web.isInitialized || !trusted(Uri.parse(web.url ?: ""))) return
        web.evaluateJavascript("window.PhotoMeasureSensorsChanged && window.PhotoMeasureSensorsChanged();", null)
    }
    private fun trusted(uri: Uri): Boolean = uri.scheme == "https" && uri.host == origin && uri.path?.startsWith("/assets/www/") == true
    private fun blocked(text: String) = WebResourceResponse("text/plain", "utf-8", 403, "Blocked", emptyMap(), ByteArrayInputStream(text.toByteArray()))
    private fun sendError(code: String, message: String) = send(JSONObject().put("error", JSONObject().put("code", code).put("message", message)))
    private fun send(payload: JSONObject) {
        if (!::web.isInitialized || !trusted(Uri.parse(web.url ?: ""))) return
        web.evaluateJavascript("window.PhotoMeasureBridge && window.PhotoMeasureBridge.receive($payload);", null)
    }

    inner class NativeBridge {
        /** Tells the web app this build has the ARCore sensor camera (photo, aim, live). */
        @JavascriptInterface fun sensorCamera(): Boolean = try {
            ArCoreApk.getInstance().checkAvailability(this@MainActivity).isSupported
        } catch (_: Exception) { false }
        @JavascriptInterface fun capture(raw: String) {
            if (raw.length > 8192) return
            runOnUiThread {
                if (!trusted(Uri.parse(web.url ?: ""))) return@runOnUiThread
                if (captureActive || pendingExport != null) { sendError("busy", "Finish the current native action first."); return@runOnUiThread }
                try {
                    val mode = JSONObject(raw).getString("mode")
                    require(mode in setOf("distance", "box", "room", "roomceiling", "scan", "photo", "aim", "live"))
                    captureActive = true
                    val activity = when (mode) {
                        "scan" -> SpatialCaptureActivity::class.java
                        "photo", "aim", "live" -> SensorCameraActivity::class.java
                        else -> ARCaptureActivity::class.java
                    }
                    startActivityForResult(Intent(this@MainActivity, activity).putExtra("mode", mode), captureRequest)
                } catch (_: Exception) { captureActive = false; sendError("invalid_capture", "That camera mode isn't available. Try again from the app.") }
            }
        }
        @JavascriptInterface fun saveFile(raw: String) {
            if (raw.length > 25_000_000) { runOnUiThread { sendError("invalid_export", "Export exceeds the 16 MB native limit.") }; return }
            runOnUiThread {
                if (!trusted(Uri.parse(web.url ?: ""))) return@runOnUiThread
                if (pendingExport != null || captureActive) { sendError("busy", "Finish the current native action first."); return@runOnUiThread }
                try {
                    val request = JSONObject(raw)
                    val name = request.getString("name")
                    require(name.matches(Regex("[A-Za-z0-9][A-Za-z0-9._ -]{0,119}")) && !name.contains(".."))
                    val mime = request.optString("mimeType", "application/octet-stream")
                    require(mime in setOf("application/json", "text/plain", "text/csv", "image/png", "image/jpeg", "application/pdf", "application/octet-stream"))
                    val bytes = Base64.decode(request.getString("base64"), Base64.DEFAULT)
                    require(bytes.size <= 16_000_000)
                    pendingExport = bytes
                    val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType(mime).putExtra(Intent.EXTRA_TITLE, name)
                    startActivityForResult(intent, exportRequest)
                } catch (_: Exception) { pendingExport = null; sendError("invalid_export", "The file name or export data is invalid.") }
            }
        }
    }

    @Deprecated("Platform Activity result API retained to keep this shell dependency-light")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        when (requestCode) {
            fileRequest -> { chooser?.onReceiveValue(if (resultCode == RESULT_OK && data?.data != null) arrayOf(data.data!!) else null); chooser = null }
            captureRequest -> {
                captureActive = false
                val raw = if (data?.getBooleanExtra("held", false) == true) CaptureResultHolder.take() else data?.getStringExtra("capture")
                if (raw != null) try { send(JSONObject(raw)) } catch (_: Exception) { sendError("invalid_capture", "Native capture data was invalid.") }
                else sendError("cancelled", "Live capture was cancelled.")
            }
            exportRequest -> {
                val bytes = pendingExport; pendingExport = null
                if (resultCode == RESULT_OK && data?.data != null && bytes != null) {
                    val destination=data.data!!
                    Thread {
                        try {
                            contentResolver.openOutputStream(destination, "w")?.use { it.write(bytes) } ?: throw IllegalStateException("No output stream")
                        } catch (_: Exception) {
                            runOnUiThread { if(!isDestroyed)sendError("export_failed", "The file could not be written to the selected destination.") }
                        }
                    }.start()
                }
            }
        }
    }
    override fun onDestroy() {
        chooser?.onReceiveValue(null); chooser = null; pendingExport = null
        web.removeJavascriptInterface("PhotoMeasureNative"); web.destroy()
        super.onDestroy()
    }
}
