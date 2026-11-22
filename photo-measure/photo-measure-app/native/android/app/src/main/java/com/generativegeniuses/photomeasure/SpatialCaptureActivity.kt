package com.generativegeniuses.photomeasure

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.net.Uri
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONObject
import java.io.File
import java.util.UUID
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Native scan UI. After capture it reconstructs on the phone (photo-measure-core),
 * adds reconstruction.json to the folder, and exports the folder.
 */
class SpatialCaptureActivity : Activity() {
    private lateinit var surface: GLSurfaceView
    private lateinit var overlay: CropOverlay
    private lateinit var status: TextView
    private lateinit var start: Button
    private lateinit var done: Button
    private lateinit var cancel: Button
    @Volatile private var session: Session? = null
    @Volatile private var recorder: SpatialCaptureRecorder? = null
    @Volatile private var renderReady = false
    @Volatile private var ending = false
    @Volatile private var completed = false
    @Volatile private var normalTracking = false
    private var resumed = false
    private var hadRunningSession = false
    private var installRequested = false
    private var permissionRequested = false
    private var availabilityAttempts = 0
    private var savedFrames = 0
    /** Compact on-phone reconstruction summary (or {"error": ...}) for the scan payload. */
    @Volatile private var reconstruction: JSONObject? = null
    private val exportRequest = 47

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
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
        surface = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(ScanRenderer())
        }
        root.addView(surface, FrameLayout.LayoutParams(-1, -1))
        overlay = CropOverlay(this); root.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(18, 18, 18, 18); setBackgroundColor(0xDD102C35.toInt())
        }
        val instructions = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 17f
            text = "Keep objects still and inside the outline. Move the phone sideways and around them to reveal multiple views. Keep your measured reference visible when practical."
        }
        status = TextView(this).apply { setTextColor(Color.WHITE); text = "Move slowly until tracking is ready."; setPadding(0, 12, 0, 12) }
        panel.addView(instructions); panel.addView(status)
        val buttons = LinearLayout(this)
        fun button(label: String, action: () -> Unit): Button = Button(this).apply {
            text = label; isAllCaps = false; setOnClickListener { action() }
            buttons.addView(this, LinearLayout.LayoutParams(0, -2, 1f))
        }
        cancel = button("Cancel") { fail("3D scan was cancelled.") }
        start = button("Start scan") { startScan() }.apply { isEnabled = false }
        done = button("Finish and save") { finishScan() }.apply { isEnabled = false }
        panel.addView(buttons)
        root.addView(panel, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)
    }

    override fun onResume() { super.onResume(); resumed = true; if (!ending && !completed) startAR() }
    private fun startAR() {
        if (!resumed || ending || completed || isFinishing || hadRunningSession) return
        try {
            if (session == null) {
                val availability = ArCoreApk.getInstance().checkAvailability(this)
                if (availability.isTransient && availabilityAttempts++ < 10) {
                    status.postDelayed({ startAR() }, 300); return
                }
                if (!availability.isSupported) { fail("AR world tracking is not supported on this device."); return }
                if (ArCoreApk.getInstance().requestInstall(this, !installRequested) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    installRequested = true; return
                }
                if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                    if (!permissionRequested) { permissionRequested = true; requestPermissions(arrayOf(Manifest.permission.CAMERA), 46) }
                    return
                }
                val created = Session(this)
                preferredCameraConfig(created)?.let { created.cameraConfig = it }
                created.configure(Config(created).apply {
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    planeFindingMode = Config.PlaneFindingMode.DISABLED
                    depthMode = Config.DepthMode.DISABLED
                })
                session = created
            }
            session?.resume(); hadRunningSession = true; renderReady = true; surface.onResume()
        } catch (error: Exception) { fail(error.message ?: "Camera tracking could not start.") }
    }
    /**
     * ARCore's default CPU image is often 640x480. Prefer a back-camera config whose
     * CPU image long side is 1280-1600 px (largest such), else the largest at or below
     * 1600 px, else keep the default. The recorder still checks image size against
     * getImageIntrinsics() for every frame.
     */
    private fun preferredCameraConfig(session: Session): CameraConfig? {
        val configs = session.getSupportedCameraConfigs(
            CameraConfigFilter(session).setFacingDirection(CameraConfig.FacingDirection.BACK))
        fun longSide(config: CameraConfig) = maxOf(config.imageSize.width, config.imageSize.height)
        fun pixels(config: CameraConfig) = config.imageSize.width.toLong() * config.imageSize.height
        val bounded = configs.filter { it.facingDirection == CameraConfig.FacingDirection.BACK && longSide(it) <= 1600 }
        return bounded.filter { longSide(it) >= 1280 }.maxByOrNull(::pixels) ?: bounded.maxByOrNull(::pixels)
    }

    override fun onRequestPermissionsResult(code: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(code, permissions, results)
        if (code == 46) {
            if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) startAR()
            else fail("Camera permission is required for 3D scan.")
        }
    }
    override fun onPause() {
        resumed = false; renderReady = false
        if (::surface.isInitialized) surface.onPause()
        session?.pause()
        if (hadRunningSession && !ending && !completed) fail("Capture interrupted. Start a new scan.")
        super.onPause()
    }
    override fun onDestroy() { recorder?.close(); session?.close(); session = null; super.onDestroy() }
    @Deprecated("Native capture has an explicit cancellation path")
    override fun onBackPressed() { if (!ending) fail("3D scan was cancelled.") }

    private fun startScan() {
        if (!normalTracking || recorder != null || ending || completed) return
        try {
            val directory = File(cacheDir, "PhotoMeasureScan-${UUID.randomUUID()}")
            recorder = SpatialCaptureRecorder(directory) { count ->
                savedFrames = count
                if (!ending && !completed) {
                    status.text = "$count/30 views saved. Move sideways and reveal different surfaces."
                    done.isEnabled = count >= 3
                }
            }
            start.isEnabled = false
            status.text = "Recording camera positions. Move slowly around the stationary objects."
        } catch (error: Exception) { fail(error.message ?: "Capture could not start.") }
    }

    private fun finishScan() {
        val capture = recorder ?: return
        if (ending || completed) return
        ending = true; renderReady = false
        start.isEnabled = false; done.isEnabled = false; cancel.isEnabled = false
        surface.onPause(); session?.pause()
        status.text = "Finishing capture files…"
        capture.finish { result ->
            result.onFailure { error -> deliverError(error.message ?: "Capture failed") }
                .onSuccess { directory ->
                    if (isFinishing || isDestroyed) { deliverError("Capture screen closed before export."); return@onSuccess }
                    status.text = "Reconstructing on this phone…"
                    // pm_reconstruct runs for seconds: keep it off the UI thread.
                    Thread {
                        val summary = SpatialReconstruction.run(directory)
                        runOnUiThread { reconstruction = summary; chooseExportFolder() }
                    }.start()
                }
        }
    }

    private fun chooseExportFolder() {
        if (completed) return
        if (isFinishing || isDestroyed) { deliverError("Capture screen closed before export."); return }
        val done = reconstruction?.optString("status").orEmpty()
        status.text = (if (done.isNotEmpty()) "On-phone reconstruction finished ($done). " else "On-phone reconstruction did not complete. ") +
            "Choose a folder. The scan will be saved in its own subfolder."
        try {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT_TREE)
                .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION), exportRequest)
        } catch (error: Exception) { deliverError(error.message ?: "Folder export is unavailable") }
    }

    @Deprecated("Platform Activity result API keeps this capture module dependency-light")
    override fun onActivityResult(code: Int, result: Int, data: Intent?) {
        super.onActivityResult(code, result, data)
        if (code != exportRequest) return
        val tree = data?.data
        val capture = recorder
        if (result != RESULT_OK || tree == null || capture == null) { deliverError("Scan folder export was cancelled."); return }
        if (isFinishing || isDestroyed) { deliverError("Capture screen closed before export."); return }
        status.text = "Saving scan folder…"
        Thread {
            var createdFolder: Uri? = null
            try {
                val parent = DocumentsContract.buildDocumentUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))
                val folder = DocumentsContract.createDocument(contentResolver, parent,
                    DocumentsContract.Document.MIME_TYPE_DIR, capture.directory.name)
                    ?: throw IllegalStateException("Could not create capture folder")
                createdFolder = folder
                val files = capture.directory.listFiles()?.filter {
                        it.name == "manifest.json" || it.name == SpatialReconstruction.REPORT_FILE || it.name.matches(Regex("frame_[0-9]{4}\\.jpg"))
                    }
                    ?.sortedBy { if (it.name == "manifest.json") "z" else it.name } // manifest last
                    ?: throw IllegalStateException("Capture files are unavailable")
                // Frames + manifest, plus reconstruction.json when the on-phone core produced a report.
                val reportFiles = if (File(capture.directory, SpatialReconstruction.REPORT_FILE).isFile) 1 else 0
                check(files.size == savedFrames + 1 + reportFiles) { "Capture frame inventory differs" }
                for (file in files) {
                    val uri = DocumentsContract.createDocument(contentResolver, folder,
                        if (file.name.endsWith(".jpg")) "image/jpeg" else "application/json", file.name)
                        ?: throw IllegalStateException("Could not create ${file.name}")
                    contentResolver.query(uri, arrayOf(DocumentsContract.Document.COLUMN_DISPLAY_NAME), null, null, null)?.use { cursor ->
                        check(cursor.moveToFirst() && cursor.getString(0) == file.name) { "Provider changed a capture filename" }
                    } ?: throw IllegalStateException("Could not verify exported filename")
                    contentResolver.openOutputStream(uri, "w")?.use { output -> file.inputStream().use { it.copyTo(output) } }
                        ?: throw IllegalStateException("Could not write ${file.name}")
                }
                runOnUiThread {
                    deliver(JSONObject().put("mode", "scan").put("schemaVersion", "diamond-spatial-export/1")
                        .put("exported", true).put("sessionId", capture.sessionId).put("frameCount", savedFrames)
                        .put("filename", capture.directory.name).put("accuracyValidated", false)
                        .put("reconstruction", reconstruction ?: JSONObject().put("error", "On-phone reconstruction did not run.")))
                }
            } catch (error: Exception) {
                createdFolder?.let { try { DocumentsContract.deleteDocument(contentResolver, it) } catch (_: Exception) {} }
                runOnUiThread { deliverError(error.message ?: "Capture folder export failed") }
            }
        }.start()
    }

    private fun fail(message: String) = runOnUiThread {
        if (completed || ending) return@runOnUiThread
        ending = true; renderReady = false
        val capture = recorder
        if (capture == null) deliverError(message)
        else { capture.invalidate(message); capture.finish { deliverError(message) } }
    }
    private fun deliverError(message: String) = deliver(JSONObject().put("error", JSONObject().put("code", "capture_failed").put("message", message)))
    private fun deliver(payload: JSONObject) {
        if (completed) return
        completed = true; renderReady = false
        // Only called after writer completion or before any recorder existed.
        recorder?.directory?.deleteRecursively()
        // Background export/finish callbacks can arrive after the activity is gone;
        // a destroyed instance can no longer return a result, so only clean up.
        if (isDestroyed) return
        setResult(RESULT_OK, Intent().putExtra("capture", payload.toString())); finish()
    }

    private inner class ScanRenderer : GLSurfaceView.Renderer {
        private val background = CameraBackground()
        private var boundSession: Session? = null
        private var width = 1
        private var height = 1
        private var lastOverlay = 0L
        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            try { background.create(); boundSession = null; GLES20.glClearColor(0f, 0f, 0f, 1f) }
            catch (error: Exception) { fail(error.message ?: "Camera renderer failed") }
        }
        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { width = w.coerceAtLeast(1); height = h.coerceAtLeast(1); GLES20.glViewport(0, 0, width, height) }
        override fun onDrawFrame(gl: GL10?) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (!renderReady || ending || completed) return
            val active = session ?: return
            try {
                if (boundSession !== active) { active.setCameraTextureName(background.textureId); boundSession = active }
                @Suppress("DEPRECATION")
                active.setDisplayGeometry(windowManager.defaultDisplay.rotation, width, height)
                val frame = active.update()
                background.draw(frame)
                normalTracking = frame.camera.trackingState == TrackingState.TRACKING
                val capture = recorder
                if (capture != null) {
                    when (capture.offer(frame, rasterToDisplayRotation(frame))) {
                        SpatialCaptureRecorder.OfferResult.LIMIT_REACHED -> runOnUiThread { finishScan() }
                        SpatialCaptureRecorder.OfferResult.STOPPED -> fail("Tracking or camera capture failed. Start a new scan.")
                        else -> Unit
                    }
                }
                if (frame.timestamp - lastOverlay > 100_000_000L) {
                    lastOverlay = frame.timestamp
                    val dimensions = frame.camera.imageIntrinsics.imageDimensions
                    val w = minOf(dimensions[0], 1280); val h = minOf(dimensions[1], 1280)
                    val left = ((dimensions[0] - w) / 2).toFloat(); val top = ((dimensions[1] - h) / 2).toFloat()
                    val pixels = floatArrayOf(left, top, left+w, top, left+w, top+h, left, top+h)
                    val viewPoints = FloatArray(8)
                    frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, pixels, Coordinates2d.VIEW, viewPoints)
                    runOnUiThread {
                        if (!ending && !completed) {
                            overlay.points = viewPoints; overlay.invalidate()
                            start.isEnabled = normalTracking && recorder == null
                            if (recorder == null) status.text = if (normalTracking) "Tracking ready. Tap Start scan." else "Move slowly until tracking is ready."
                        }
                    }
                }
            } catch (error: Exception) { fail(error.message ?: "Camera tracking failed") }
        }
    }

    /**
     * Clockwise rotation (0/90/180/270) that makes the saved, unrotated sensor raster
     * appear upright on the current display, derived from ARCore's image-to-view
     * mapping for the configured display geometry. Presentation metadata only.
     */
    private fun rasterToDisplayRotation(frame: Frame): Int {
        val view = FloatArray(4)
        frame.transformCoordinates2d(Coordinates2d.IMAGE_NORMALIZED, floatArrayOf(0f, 0f, 1f, 0f), Coordinates2d.VIEW_NORMALIZED, view)
        val dx = view[2] - view[0]; val dy = view[3] - view[1]
        return if (kotlin.math.abs(dx) >= kotlin.math.abs(dy)) { if (dx > 0) 0 else 180 } else { if (dy > 0) 90 else 270 }
    }

    private class CropOverlay(activity: Activity) : View(activity) {
        var points = FloatArray(0)
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(100, 240, 180); strokeWidth = 3f }
        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            if (points.size != 8) return
            for (i in 0 until 4) { val j = (i + 1) % 4; canvas.drawLine(points[2*i], points[2*i+1], points[2*j], points[2*j+1], paint) }
        }
    }
}
