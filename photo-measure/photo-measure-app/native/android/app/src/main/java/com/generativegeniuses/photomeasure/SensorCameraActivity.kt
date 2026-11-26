package com.generativegeniuses.photomeasure

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Paint
import android.graphics.PointF
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.Build
import android.os.Bundle
import android.util.Base64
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
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.time.Instant
import java.util.concurrent.ConcurrentLinkedQueue
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/** Large capture results (a photo is several hundred kB) go through memory, not an Intent extra. */
internal object CaptureResultHolder {
    @Volatile private var value: String? = null
    fun put(payload: String) { value = payload }
    fun take(): String? { val v = value; value = null; return v }
}

/**
 * The phone's own sensors through ARCore (port of the iOS SensorCameraViewController):
 * - `photo`: an upright JPEG with matching intrinsics, gravity and the phone's height above the floor;
 * - `aim`: the tilt and height when the cross is on the base of a target (plus a wall/surface hit);
 * - `live`: distance to the floor point (or wall) under the cross, floor lengths, and object heights.
 * ARCore world coordinates are metres, gravity-aligned, Y up.
 */
class SensorCameraActivity : Activity() {
    private lateinit var surface: GLSurfaceView
    private lateinit var overlay: Overlay
    private lateinit var readout: TextView
    private lateinit var hint: TextView
    private lateinit var shutter: Button
    private lateinit var cancel: Button
    private lateinit var mark: Button
    private lateinit var distanceTab: Button
    private lateinit var heightTab: Button
    private lateinit var mode: String
    @Volatile private var session: Session? = null
    @Volatile private var completed = false
    @Volatile private var renderReady = false
    @Volatile private var capturing = false
    @Volatile private var worker: Thread? = null
    private var hadRunningSession = false
    private var installRequested = false
    private var permissionRequested = false
    private var resumed = false
    private var availabilityAttempts = 0
    private val commands = ConcurrentLinkedQueue<String>()
    // Written on the render thread, read on the UI thread.
    @Volatile private var trackingNormal = false
    @Volatile private var floorHeightM: Float? = null
    @Volatile private var tiltDownDeg: Double? = null
    @Volatile private var liveValue: JSONObject? = null
    @Volatile private var heightMode = false
    @Volatile private var marked: FloatArray? = null
    @Volatile private var markedHorizontalM: Float? = null
    @Volatile private var aimSurfaceText: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        mode = intent.getStringExtra("mode") ?: "live"
        if (mode !in setOf("photo", "aim", "live")) { fail("invalid_mode", "Unsupported camera mode."); return }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = FrameLayout(this)
        root.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars()); view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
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
            setRenderer(Renderer())
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        root.addView(surface, FrameLayout.LayoutParams(-1, -1))
        overlay = Overlay(this, mode == "aim" || mode == "live"); root.addView(overlay, FrameLayout.LayoutParams(-1, -1))

        val top = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(14), dp(10), dp(14), dp(10)); setBackgroundColor(0x99000000.toInt()) }
        readout = TextView(this).apply { setTextColor(Color.WHITE); textSize = 20f; typeface = android.graphics.Typeface.DEFAULT_BOLD }
        hint = TextView(this).apply { setTextColor(0xD9FFFFFF.toInt()); textSize = 15f; setPadding(0, dp(4), 0, 0) }
        top.addView(readout); top.addView(hint)
        val teal = Color.rgb(5, 107, 92)
        if (mode == "live") {
            val tabs = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; setPadding(0, dp(8), 0, 0) }
            fun tab(title: String, height: Boolean) = Button(this).apply {
                text = title; isAllCaps = false; setTextColor(Color.WHITE)
                setOnClickListener { if (heightMode != height) { heightMode = height; commands.add("reset") ; refreshControls() } }
                tabs.addView(this, LinearLayout.LayoutParams(0, dp(44), 1f))
            }
            distanceTab = tab("Distance", false); heightTab = tab("Height", true)
            top.addView(tabs)
        }
        root.addView(top, FrameLayout.LayoutParams(-1, -2, Gravity.TOP))

        val buttons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; setPadding(dp(16), 0, dp(16), dp(12)) }
        fun button(title: String, action: () -> Unit) = Button(this).apply {
            text = title; isAllCaps = false; setTextColor(Color.WHITE); setBackgroundColor(teal); textSize = 17f
            setOnClickListener { action() }
            buttons.addView(this, LinearLayout.LayoutParams(0, dp(52), 1f).apply { setMargins(dp(5), 0, dp(5), 0) })
        }
        cancel = button("Cancel") { if (!capturing) fail("cancelled", "The camera was closed.") }
        mark = button("Mark start") { commands.add("mark") }.apply { visibility = if (mode == "live") View.VISIBLE else View.GONE }
        shutter = button(when (mode) { "aim" -> "Measure"; "live" -> "Save"; else -> "Take photo" }) { commands.add("shutter") }
        root.addView(buttons, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)
        refreshControls()
    }

    override fun onResume() { super.onResume(); resumed = true; if (!completed && ::surface.isInitialized) startAR() }

    private fun startAR() {
        if (completed || isFinishing || isDestroyed || !resumed || hadRunningSession) return
        if (session == null) {
            try {
                val availability = ArCoreApk.getInstance().checkAvailability(this)
                if (availability.isTransient && availabilityAttempts++ < 10) {
                    hint.text = "Checking AR support…"
                    hint.postDelayed({ if (!isFinishing && !completed) startAR() }, 300)
                    return
                }
                if (!availability.isSupported) { fail("ar_unsupported", "AR tracking is not supported on this device. Use the photo or manual methods."); return }
                if (ArCoreApk.getInstance().requestInstall(this, !installRequested) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) { installRequested = true; return }
                if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                    if (!permissionRequested) { permissionRequested = true; requestPermissions(arrayOf(Manifest.permission.CAMERA), 41) }
                    return
                }
                val created = Session(this)
                if (mode == "photo") photoCameraConfig(created)?.let { created.cameraConfig = it }
                created.configure(Config(created).apply {
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    // Depth lets a hit land on a plain wall before ARCore has found it as a plane.
                    depthMode = if (mode != "photo" && created.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
                })
                session = created
            } catch (error: Exception) { fail("ar_unavailable", error.message ?: "AR tracking could not start."); return }
        }
        try { session?.resume(); renderReady = true; hadRunningSession = true; surface.onResume() }
        catch (error: Exception) { fail("camera_unavailable", error.message ?: "The camera is unavailable.") }
    }

    /** The largest CPU camera image ARCore offers (long side up to 3024 px) for the photo. */
    private fun photoCameraConfig(session: Session): CameraConfig? {
        val configs = session.getSupportedCameraConfigs(CameraConfigFilter(session).setFacingDirection(CameraConfig.FacingDirection.BACK))
        fun longSide(c: CameraConfig) = maxOf(c.imageSize.width, c.imageSize.height)
        return configs.filter { longSide(it) <= 3024 }.maxByOrNull { it.imageSize.width.toLong() * it.imageSize.height }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 41) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) startAR()
            else fail("camera_denied", "Camera permission is needed to measure with the camera.")
        }
    }
    override fun onPause() {
        resumed = false; renderReady = false
        if (::surface.isInitialized) surface.onPause()
        session?.pause()
        if (hadRunningSession && !completed && !capturing) fail("session_interrupted", "The camera stopped when the app went to the background.")
        super.onPause()
    }
    override fun onDestroy() {
        session?.close(); session = null; super.onDestroy()
    }
    @Deprecated("Handled explicitly for the native camera activity")
    override fun onBackPressed() { if (!capturing) fail("cancelled", "The camera was closed.") }

    @Synchronized private fun deliver(payload: JSONObject) {
        if (completed) return
        completed = true
        CaptureResultHolder.put(payload.toString())
        runOnUiThread { if (!isDestroyed) { setResult(RESULT_OK, Intent().putExtra("held", true)); finish() } }
    }
    private fun fail(code: String, message: String) = deliver(JSONObject().put("error", JSONObject().put("code", code).put("message", message)))

    // MARK: HUD

    private fun feetInches(meters: Float): String {
        val inches = meters / 0.0254
        val feet = (inches / 12).toInt()
        return "%d ft %.1f in".format(feet, inches - feet * 12)
    }

    private fun liveText(): String {
        val v = liveValue
        if (v == null) {
            if (floorHeightM == null) return if (heightMode) "Finding the floor…" else "Finding the floor… (or aim at a wall)"
            return if (heightMode && marked != null) "Aim the cross at the top of the object." else "Aim at the floor or a wall; move a little so the phone can find it."
        }
        fun f(k: String) = feetInches(v.optDouble(k, 0.0).toFloat())
        return when (v.optString("kind")) {
            "height" -> "Height  ${f("heightM")}"
            "floor-length" -> "From start  ${f("lengthM")}"
            else -> {
                val name = when (v.optString("surface")) { "wall" -> "Wall"; "surface" -> "Surface"; else -> "Floor point" }
                "$name  ${f("horizontalM")} away\nStraight line  ${f("slantRangeM")}"
            }
        }
    }

    private fun refreshControls() {
        if (completed) return
        val tilt = tiltDownDeg; val height = floorHeightM
        val lines = ArrayList<String>()
        lines.add(if (tilt == null) "Tilt  —" else if (tilt >= 0) "Tilt  %.1f° down".format(tilt) else "Tilt  %.1f° up".format(-tilt))
        lines.add(if (height != null) "Phone height  ${feetInches(height)}" else "Phone height  finding floor…")
        if (mode == "aim") aimSurfaceText?.let { lines.add(it) }
        if (mode == "live") {
            val aim = if (tilt == null) "Aim —" else "Aim %.1f° %s".format(abs(tilt), if (tilt >= 0) "down" else "up")
            lines.clear(); lines.add(liveText()); lines.add(aim + (height?.let { " · phone ${feetInches(it)}" } ?: ""))
        }
        readout.text = lines.joinToString("\n")
        hint.text = when {
            capturing -> "Saving the photo…"
            !trackingNormal -> "Move the phone slowly so it can track the room."
            height == null -> "Point at the floor for a moment so the phone can measure its height."
            mode == "aim" -> "Hold the phone where you'll measure from. Put the cross on the base of the target, then tap Measure."
            mode == "live" && heightMode -> if (marked == null) "Put the cross where the object meets the floor, then tap Mark base." else "Now aim at the top of the object, then tap Save."
            mode == "live" -> if (marked == null) "The distance to the floor under the cross updates live. Tap Mark start to measure from a point." else "Aim at the end point on the floor, then tap Save."
            else -> "Take the photo where you stand. Keep the floor in view; the phone records its height and tilt with it."
        }
        if (mode == "live") {
            mark.text = if (heightMode) "Mark base" else "Mark start"
            mark.isEnabled = trackingNormal && (height != null || !heightMode); mark.alpha = if (mark.isEnabled) 1f else 0.5f
            val on = Color.rgb(5, 107, 92); val off = 0x55FFFFFF
            distanceTab.setBackgroundColor(if (heightMode) off else on); heightTab.setBackgroundColor(if (heightMode) on else off)
        }
        cancel.isEnabled = !capturing; cancel.alpha = if (capturing) 0.5f else 1f
        shutter.isEnabled = !capturing && (mode == "photo" || trackingNormal) && (mode != "live" || liveValue != null)
        shutter.alpha = if (shutter.isEnabled) 1f else 0.5f
    }

    // MARK: rendering and measuring (render thread)

    private inner class Renderer : GLSurfaceView.Renderer {
        private val background = CameraBackground()
        private var width = 1; private var height = 1
        private var boundSession: Session? = null
        private var lastHud = 0L
        private val projection = FloatArray(16); private val viewM = FloatArray(16)
        private val viewProjection = FloatArray(16); private val inverse = FloatArray(16)

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            try { background.create(); boundSession = null; GLES20.glClearColor(0f, 0f, 0f, 1f) }
            catch (error: Exception) { fail("renderer_failed", error.message ?: "Camera rendering could not start.") }
        }
        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { width = w.coerceAtLeast(1); height = h.coerceAtLeast(1); GLES20.glViewport(0, 0, width, height) }

        override fun onDrawFrame(gl: GL10?) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (completed || !renderReady) return
            val active = session ?: return
            try {
                if (boundSession !== active) { active.setCameraTextureName(background.textureId); boundSession = active }
                @Suppress("DEPRECATION")
                active.setDisplayGeometry(windowManager.defaultDisplay.rotation, width, height)
                val frame = active.update()
                background.draw(frame)
                val camera = frame.camera
                trackingNormal = camera.trackingState == TrackingState.TRACKING
                camera.getProjectionMatrix(projection, 0, 0.01f, 1000f); camera.getViewMatrix(viewM, 0)
                Matrix.multiplyMM(viewProjection, 0, projection, 0, viewM, 0)
                val inverted = Matrix.invertM(inverse, 0, viewProjection, 0)
                val pose = camera.pose
                val z = pose.zAxis
                tiltDownDeg = Math.toDegrees(asin(z[1].toDouble().coerceIn(-1.0, 1.0)))   // forward = -z; tilt down = asin(-forward.y)
                val cameraY = pose.ty()
                // Floor: the lowest upward-facing plane at least 25 cm below the camera.
                val floorY = active.getAllTrackables(Plane::class.java)
                    .filter { it.trackingState == TrackingState.TRACKING && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING && cameraY - it.centerPose.ty() > 0.25f }
                    .minOfOrNull { it.centerPose.ty() }
                floorHeightM = floorY?.let { cameraY - it }
                val cam = floatArrayOf(pose.tx(), pose.ty(), pose.tz())
                val ray = if (inverted) centreRay() else null

                var command = commands.poll()
                while (command != null && !completed) {
                    when (command) {
                        "reset" -> { marked = null; markedHorizontalM = null; liveValue = null }
                        "mark" -> if (mode == "live" && ray != null) markPoint(frame, ray, floorY, cam)
                        "shutter" -> shutter(frame, floorY, cam, ray)
                    }
                    command = commands.poll()
                }
                if (completed) return
                if (mode == "live") liveValue = if (trackingNormal && ray != null) live(frame, ray, floorY, cam) else null
                if (frame.timestamp - lastHud > 100_000_000L) {
                    lastHud = frame.timestamp
                    if (mode == "aim") aimSurfaceText = ray?.let { aimedPoint(frame, it, floorY, cam) }?.takeIf { it.second != "floor" }?.let {
                        "${if (it.second == "wall") "Wall" else "Surface"} under the cross  ${feetInches(horizontal(it.first, cam))}"
                    }
                    val m = marked
                    val dot = m?.let { project(it) }
                    val onTarget = liveValue != null || (mode == "aim" && floorY != null)
                    overlay.post { overlay.marker = dot; overlay.onTarget = onTarget; overlay.invalidate(); refreshControls() }
                }
            } catch (error: Exception) { fail("ar_failed", error.message ?: "The AR camera failed. Start again.") }
        }

        /** World ray through the screen centre (where the cross is), from the inverse view-projection. */
        private fun centreRay(): Pair<FloatArray, FloatArray> {
            fun unproject(zNdc: Float): FloatArray {
                val out = FloatArray(4); Matrix.multiplyMV(out, 0, inverse, 0, floatArrayOf(0f, 0f, zNdc, 1f), 0)
                return floatArrayOf(out[0] / out[3], out[1] / out[3], out[2] / out[3])
            }
            val near = unproject(-1f); val far = unproject(1f)
            val d = floatArrayOf(far[0] - near[0], far[1] - near[1], far[2] - near[2])
            val n = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            return Pair(near, floatArrayOf(d[0] / n, d[1] / n, d[2] / n))
        }
        private fun project(p: FloatArray): PointF? {
            val clip = FloatArray(4)
            Matrix.multiplyMV(clip, 0, viewProjection, 0, floatArrayOf(p[0], p[1], p[2], 1f), 0)
            if (clip[3] <= 0f) return null
            return PointF((clip[0] / clip[3] + 1) * width / 2, (1 - clip[1] / clip[3]) * height / 2)
        }
        private fun floorHit(ray: Pair<FloatArray, FloatArray>, floorY: Float): FloatArray? {
            val (o, d) = ray
            if (d[1] >= -sin(Math.toRadians(1.5)).toFloat()) return null   // at or near the horizon
            val t = (floorY - o[1]) / d[1]
            if (t <= 0f || t >= 60f) return null
            return floatArrayOf(o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2])
        }

        /**
         * The point under the cross: the floor-plane intersection, unless ARCore finds a wall or
         * object in front of it along the same line. Returns the point and "floor", "wall" or "surface".
         */
        private fun aimedPoint(frame: Frame, ray: Pair<FloatArray, FloatArray>, floorY: Float?, cam: FloatArray): Pair<FloatArray, String>? {
            val floor = floorY?.let { floorHit(ray, it) }
            var surface: Pair<FloatArray, String>? = null
            val hit = frame.hitTest(width / 2f, height / 2f).firstOrNull {
                when (val t = it.trackable) {
                    is Plane -> t.trackingState == TrackingState.TRACKING && t.isPoseInPolygon(it.hitPose)
                    is DepthPoint -> t.trackingState == TrackingState.TRACKING
                    is Point -> t.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
                    else -> false
                }
            }
            if (hit != null) {
                val p = floatArrayOf(hit.hitPose.tx(), hit.hitPose.ty(), hit.hitPose.tz())
                val normalUp = abs(hit.hitPose.yAxis[1])
                // Horizontal hits at floor height are the floor itself; keep the plane intersection for those.
                val isFloor = normalUp > 0.9f && floorY != null && p[1] - floorY < 0.10f
                if (!isFloor) surface = Pair(p, if (normalUp < 0.3f) "wall" else "surface")
            }
            return when {
                floor != null && surface != null -> if (dist(surface.first, cam) + 0.05f < dist(floor, cam)) surface else Pair(floor, "floor")
                floor != null -> Pair(floor, "floor")
                else -> surface
            }
        }

        private fun live(frame: Frame, ray: Pair<FloatArray, FloatArray>, floorY: Float?, cam: FloatArray): JSONObject? {
            // Height measures up from a floor base; distance can use a wall before the floor is found.
            if (heightMode && floorY == null) return null
            val base = marked
            if (heightMode && base != null) {
                // Closest approach between the vertical line through the base and the cross ray.
                val (o, r) = ray
                val w = floatArrayOf(base[0] - o[0], base[1] - o[1], base[2] - o[2])
                val b = r[1]; val dd = w[1]; val e = r[0] * w[0] + r[1] * w[1] + r[2] * w[2]; val den = 1 - b * b
                if (den <= 1e-6f) return null
                val s = (b * e - dd) / den; val t = (e - b * dd) / den
                if (s <= 0f || t <= 0f) return null
                // Only when the cross passes close to the object's vertical line, not beside it.
                val mx = base[0] - (o[0] + t * r[0]); val my = base[1] + s - (o[1] + t * r[1]); val mz = base[2] - (o[2] + t * r[2])
                if (sqrt(mx * mx + my * my + mz * mz) > maxOf(0.04f, 0.05f * t)) return null
                return JSONObject().put("kind", "height").put("heightM", s.toDouble()).put("horizontalM", (markedHorizontalM ?: horizontal(base, cam)).toDouble())
            }
            val (hit, surface) = aimedPoint(frame, ray, floorY, cam) ?: return null
            if (base != null) return JSONObject().put("kind", "floor-length").put("lengthM", dist(hit, base).toDouble()).put("surface", surface)
            return JSONObject().put("kind", "point").put("horizontalM", horizontal(hit, cam).toDouble()).put("slantRangeM", dist(hit, cam).toDouble()).put("surface", surface)
        }

        private fun markPoint(frame: Frame, ray: Pair<FloatArray, FloatArray>, floorY: Float?, cam: FloatArray) {
            if (!trackingNormal || (heightMode && floorY == null)) { toast("Point at the floor for a moment so the phone can find it."); return }
            // Height needs a base on the floor; distance starts wherever the readout points.
            val aimed = if (heightMode) floorY?.let { floorHit(ray, it) }?.let { Pair(it, "floor") } else aimedPoint(frame, ray, floorY, cam)
            if (aimed == null || (heightMode && aimed.second != "floor")) {
                toast(if (heightMode) "Put the cross where the object meets the floor." else "Aim at the floor or a wall first."); return
            }
            marked = aimed.first; markedHorizontalM = horizontal(aimed.first, cam)
        }

        private fun shutter(frame: Frame, floorY: Float?, cam: FloatArray, ray: Pair<FloatArray, FloatArray>?) {
            if (completed || capturing) return
            val now = Instant.now().toString()
            val height = floorHeightM
            when (mode) {
                "live" -> {
                    val value = liveValue ?: return
                    if (!trackingNormal) return
                    deliver(JSONObject(value.toString()).put("mode", "live-floor").put("source", "arcore")
                        .put("cameraHeightM", height?.toDouble() ?: JSONObject.NULL).put("tiltDownDeg", tiltDownDeg ?: JSONObject.NULL)
                        .put("accuracyValidated", false).put("timestamp", now))
                }
                "aim" -> {
                    val tilt = tiltDownDeg ?: return
                    if (!trackingNormal) return
                    val result = JSONObject().put("mode", "aim").put("source", "arcore").put("tiltDownDeg", tilt)
                        .put("accuracyValidated", false).put("trackingNormal", true).put("timestamp", now)
                    // Pointed at a wall or object: height-and-tilt would hit the floor behind it,
                    // so also report the distance to the surface ARCore finds under the cross.
                    ray?.let { aimedPoint(frame, it, floorY, cam) }?.takeIf { it.second != "floor" }?.let { (p, kind) ->
                        result.put("surface", kind).put("surfaceHorizontalM", horizontal(p, cam).toDouble()).put("surfaceSlantM", dist(p, cam).toDouble())
                    }
                    result.put("cameraHeightM", height?.toDouble() ?: JSONObject.NULL)
                        .put("heightSource", if (height == null) JSONObject.NULL else "arcore-floor-plane")
                    deliver(result)
                }
                else -> capturePhoto(frame, height)
            }
        }

        /** Snapshot the CPU camera image with its intrinsics and pose, then encode off the render thread. */
        private fun capturePhoto(frame: Frame, height: Float?) {
            val camera = frame.camera
            val intrinsics = camera.imageIntrinsics
            val focal = intrinsics.focalLength; val principal = intrinsics.principalPoint; val dims = intrinsics.imageDimensions
            val pose = camera.pose
            // World up in camera axes (x right along the image readout, y up, z backward).
            val up = floatArrayOf(pose.xAxis[1], pose.yAxis[1], pose.zAxis[1])
            val tilt = tiltDownDeg; val normal = trackingNormal
            // Copy the image and release it at once: pausing or closing the session can't then touch what the worker reads.
            val yuv = try { frame.acquireCameraImage().use { YuvCopy.of(it) } } catch (_: Exception) { toast("The camera image wasn't ready. Try again."); return }
            capturing = true
            runOnUiThread { refreshControls() }
            worker = Thread {
                val result = try { photoPayload(yuv, focal, principal, dims, up, tilt, height, normal) }
                    catch (error: Exception) { JSONObject().put("error", JSONObject().put("code", "capture_failed").put("message", error.message ?: "The photo could not be encoded.")) }
                deliver(result)
            }.also { it.start() }
        }
    }

    /**
     * Orient the raw (landscape) camera image so world-up is at the top, scale its long side to
     * at most 3024 px, and transform the intrinsics to match (same conventions as the iOS app).
     */
    private fun photoPayload(image: YuvCopy, focal: FloatArray, principal: FloatArray, dims: IntArray, up: FloatArray,
                             tilt: Double?, height: Float?, trackingNormal: Boolean): JSONObject {
        val w = image.width.toDouble(); val h = image.height.toDouble()
        val sx = if (dims[0] > 0) w / dims[0] else 1.0; val sy = if (dims[1] > 0) h / dims[1] else 1.0
        if (abs(sx - sy) > 0.01 * sx) {
            return JSONObject().put("error", JSONObject().put("code", "intrinsics_mismatch").put("message", "The photo and the camera's calibration don't match. Take the photo again."))
        }
        var fx = focal[0] * sx; var fy = focal[1] * sy; var cx = principal[0] * sx; var cy = principal[1] * sy
        val rotation: Int
        var outW = w; var outH = h
        if (abs(up[0]) > abs(up[1])) {
            outW = h; outH = w; val f = fx; fx = fy; fy = f
            if (up[0] < 0) { rotation = 90; val ncx = h - cy; cy = cx; cx = ncx }          // portrait
            else { rotation = 270; val ncx = cy; cy = w - cx; cx = ncx }                   // portrait upside down
        } else if (up[1] >= 0) rotation = 0
        else { rotation = 180; cx = w - cx; cy = h - cy }
        // Gravity (down) in OpenCV camera axes of the oriented image: x right, y down, z forward.
        val raw = doubleArrayOf(-up[0].toDouble(), up[1].toDouble(), up[2].toDouble())
        val gravity = when (rotation) {
            90 -> doubleArrayOf(-raw[1], raw[0], raw[2])
            270 -> doubleArrayOf(raw[1], -raw[0], raw[2])
            180 -> doubleArrayOf(-raw[0], -raw[1], raw[2])
            else -> raw
        }
        val scale = minOf(1.0, 3024 / maxOf(outW, outH))
        val source = yuvToBitmap(image)
        val m = android.graphics.Matrix().apply { postRotate(rotation.toFloat()); if (scale < 1) postScale(scale.toFloat(), scale.toFloat()) }
        val oriented = if (rotation == 0 && scale >= 1) source else Bitmap.createBitmap(source, 0, 0, source.width, source.height, m, true)
        val jpeg = ByteArrayOutputStream().use { out ->
            check(oriented.compress(Bitmap.CompressFormat.JPEG, 92, out)) { "JPEG encoding failed" }; out.toByteArray()
        }
        val width = oriented.width; val heightPx = oriented.height
        if (oriented !== source) oriented.recycle(); source.recycle()
        check(abs(width - outW * scale) <= 1 && abs(heightPx - outH * scale) <= 1) { "Oriented photo size mismatch." }
        return JSONObject().put("mode", "photo").put("source", "arcore").put("accuracyValidated", false)
            .put("imageBase64", Base64.encodeToString(jpeg, Base64.NO_WRAP)).put("width", width).put("height", heightPx)
            .put("intrinsics", JSONObject().put("fx", fx * scale).put("fy", fy * scale).put("cx", cx * scale).put("cy", cy * scale).put("width", width).put("height", heightPx))
            .put("trackingNormal", trackingNormal).put("timestamp", Instant.now().toString())
            .put("tiltDownDeg", tilt ?: JSONObject.NULL).put("cameraHeightM", height?.toDouble() ?: JSONObject.NULL)
            .put("gravity", JSONArray(gravity.toList()))
    }

    /** BT.601 limited-range YUV_420_888 to ARGB, honouring each plane's row and pixel stride. */
    private fun yuvToBitmap(image: YuvCopy): Bitmap {
        val width = image.width; val height = image.height
        val y = image.y; val u = image.u; val v = image.v
        val yRow = image.yRow; val yPix = image.yPix
        val uRow = image.uRow; val uPix = image.uPix
        val vRow = image.vRow; val vPix = image.vPix
        val y0 = 0; val u0 = 0; val v0 = 0
        val pixels = IntArray(width * height)
        for (row in 0 until height) {
            val yBase = y0 + row * yRow; val uBase = u0 + (row / 2) * uRow; val vBase = v0 + (row / 2) * vRow
            for (col in 0 until width) {
                val yy = maxOf(0, (y.get(yBase + col * yPix).toInt() and 255) - 16)
                val uu = (u.get(uBase + (col / 2) * uPix).toInt() and 255) - 128
                val vv = (v.get(vBase + (col / 2) * vPix).toInt() and 255) - 128
                val r = ((298 * yy + 409 * vv + 128) shr 8).coerceIn(0, 255)
                val g = ((298 * yy - 100 * uu - 208 * vv + 128) shr 8).coerceIn(0, 255)
                val b = ((298 * yy + 516 * uu + 128) shr 8).coerceIn(0, 255)
                pixels[row * width + col] = (255 shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    /** The three planes of a YUV_420_888 camera image, copied out so the Image can be closed immediately. */
    private class YuvCopy(val width: Int, val height: Int, val y: ByteArray, val yRow: Int, val yPix: Int,
                          val u: ByteArray, val uRow: Int, val uPix: Int, val v: ByteArray, val vRow: Int, val vPix: Int) {
        companion object {
            fun of(image: Image): YuvCopy {
                require(image.format == ImageFormat.YUV_420_888 && image.planes.size == 3) { "Unexpected camera image format." }
                fun bytes(i: Int): ByteArray { val b = image.planes[i].buffer.duplicate(); val out = ByteArray(b.remaining()); b.get(out); return out }
                val p = image.planes
                return YuvCopy(image.width, image.height, bytes(0), p[0].rowStride, p[0].pixelStride,
                    bytes(1), p[1].rowStride, p[1].pixelStride, bytes(2), p[2].rowStride, p[2].pixelStride)
            }
        }
    }

    private fun toast(message: String) = runOnUiThread { if (!completed) hint.text = message }
    private fun dist(a: FloatArray, b: FloatArray): Float { val x = a[0] - b[0]; val y = a[1] - b[1]; val z = a[2] - b[2]; return sqrt(x * x + y * y + z * z) }
    private fun horizontal(p: FloatArray, cam: FloatArray) = hypot(p[0] - cam[0], p[2] - cam[2])
    private fun dp(value: Int) = (value * resources.displayMetrics.density).roundToInt()

    private class Overlay(activity: Activity, private val cross: Boolean) : View(activity) {
        var marker: PointF? = null
        var onTarget = false
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            if (cross) {
                paint.color = if (onTarget) Color.rgb(100, 240, 180) else Color.WHITE; paint.strokeWidth = 2 * d
                canvas.drawLine(width / 2f - 16 * d, height / 2f, width / 2f + 16 * d, height / 2f, paint)
                canvas.drawLine(width / 2f, height / 2f - 16 * d, width / 2f, height / 2f + 16 * d, paint)
            }
            marker?.let { paint.color = Color.rgb(100, 240, 180); canvas.drawCircle(it.x, it.y, 8 * d, paint) }
        }
    }
}
