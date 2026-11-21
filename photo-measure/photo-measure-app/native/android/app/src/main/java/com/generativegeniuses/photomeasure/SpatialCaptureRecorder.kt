package com.generativegeniuses.photomeasure

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import android.os.Handler
import android.os.Looper
import com.google.ar.core.Frame
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.Executors

/**
 * Bounded sampled-image recorder for one uninterrupted ARCore world session.
 * Call offer(frame) on the render/session-update thread before another update.
 * The writer retains at most one acquired Image, never a mutable Frame/Camera.
 * Native integration source; build and device validation remain required.
 */
class SpatialCaptureRecorder(
    val directory: File,
    val sessionId: String = UUID.randomUUID().toString(),
    private val onProgress: (Int) -> Unit = {}
) : AutoCloseable {
    enum class OfferResult { QUEUED, SKIPPED, LIMIT_REACHED, STOPPED }

    val maximumSide = 1280
    private val guard = Any()
    private val writer = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var accepting = true
    private var finishing = false
    private var inFlight = false
    private var scheduledCount = 0
    private var firstTimestampNs: Long? = null
    private var lastScheduledNs = Long.MIN_VALUE
    private var terminalError: Exception? = null
    // These are only accessed on writer.
    private val frames = JSONArray()
    private var totalPixels = 0L
    private var totalBytes = 0L

    init {
        require(sessionId.matches(Regex("[A-Za-z0-9_-]{1,128}"))) { "Invalid session identifier" }
        require(!directory.exists()) { "Capture directory must be new; existing captures are never overwritten" }
        require(directory.parentFile?.isDirectory == true && directory.mkdir()) { "Use a writable host-owned capture parent directory" }
    }

    /** Show a centered crop overlay matching the recorded width and height. */
    fun offer(frame: Frame, displayRotationDegrees: Int = 0): OfferResult = synchronized(guard) {
        if (!accepting || terminalError != null) return@synchronized OfferResult.STOPPED
        val camera = frame.camera
        if (camera.trackingState != TrackingState.TRACKING) {
            if (scheduledCount > 0) {
                terminalError = IllegalStateException("Tracking was lost. Start a new capture and world session.")
                accepting = false
                return@synchronized OfferResult.STOPPED
            }
            return@synchronized OfferResult.SKIPPED
        }
        val timestampNs = frame.timestamp
        if (timestampNs <= 0L) return@synchronized OfferResult.SKIPPED
        val startNs = firstTimestampNs ?: timestampNs
        if (scheduledCount >= 30 || timestampNs - startNs > 15_000_000_000L) return@synchronized OfferResult.LIMIT_REACHED
        if (inFlight || (lastScheduledNs != Long.MIN_VALUE && timestampNs - lastScheduledNs < 500_000_000L)) return@synchronized OfferResult.SKIPPED
        if (displayRotationDegrees !in setOf(0, 90, 180, 270)) return@synchronized OfferResult.SKIPPED

        // Snapshot mutable ARCore values before returning to Session.update().
        val imageIntrinsics = camera.imageIntrinsics
        val dimensions = imageIntrinsics.imageDimensions
        val focalLength = imageIntrinsics.focalLength
        val principalPoint = imageIntrinsics.principalPoint
        val nativePose = FloatArray(16)
        camera.pose.toMatrix(nativePose, 0)
        val image = try {
            frame.acquireCameraImage()
        } catch (_: NotYetAvailableException) {
            return@synchronized OfferResult.SKIPPED
        } catch (error: Exception) {
            terminalError = error; accepting = false
            return@synchronized OfferResult.STOPPED
        }
        val sourceWidth = image.width
        val sourceHeight = image.height
        val rect = image.cropRect
        if (image.format != ImageFormat.YUV_420_888 || image.planes.size != 3 ||
            sourceWidth != dimensions[0] || sourceHeight != dimensions[1] ||
            rect.left != 0 || rect.top != 0 || rect.width() != sourceWidth || rect.height() != sourceHeight) {
            image.close()
            terminalError = IllegalStateException("Camera image format, crop or intrinsics dimensions differ")
            accepting = false
            return@synchronized OfferResult.STOPPED
        }
        // The Android sensor timestamp belongs to this exact acquired image.
        val androidTimestampNs = frame.androidCameraTimestamp
        if (androidTimestampNs > 0 && image.timestamp != androidTimestampNs) {
            image.close()
            return@synchronized OfferResult.SKIPPED
        }
        val width = minOf(sourceWidth, maximumSide)
        val height = minOf(sourceHeight, maximumSide)
        val left = (sourceWidth - width) / 2
        val top = (sourceHeight - height) / 2
        val index = scheduledCount
        val intrinsics = JSONObject()
            .put("fx", focalLength[0].toDouble()).put("fy", focalLength[1].toDouble())
            .put("cx", principalPoint[0].toDouble() - left).put("cy", principalPoint[1].toDouble() - top)
            .put("width", width).put("height", height).put("distortion", JSONArray())
        // Physical ARCore camera uses x right, y up, z back. Postmultiply the
        // camera-to-world transform by diag(1,-1,-1,1), then serialize row-major.
        val signs = doubleArrayOf(1.0, -1.0, -1.0, 1.0)
        val worldFromCamera = JSONArray()
        for (row in 0 until 4) {
            val values = JSONArray()
            for (column in 0 until 4) values.put(nativePose[column * 4 + row].toDouble() * signs[column])
            worldFromCamera.put(values)
        }
        firstTimestampNs = startNs
        lastScheduledNs = timestampNs
        scheduledCount++
        inFlight = true
        // Queue under guard, so finish cannot overtake the reserved frame.
        writer.execute {
            try {
                val aborted = synchronized(guard) { terminalError != null }
                if (!aborted) {
                    val bytes = encodeCrop(image, left, top, width, height)
                    check(bytes.isNotEmpty() && bytes.size <= 12_000_000 &&
                        totalBytes + bytes.size <= 240_000_000 &&
                        totalPixels + width.toLong() * height <= 50_000_000) { "Capture resource budget exceeded" }
                    val filename = "frame_%04d.jpg".format(java.util.Locale.ROOT, index)
                    writeAtomic(File(directory, filename), bytes)
                    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
                        .joinToString("") { "%02x".format(it.toInt() and 255) }
                    frames.put(JSONObject()
                        .put("file", filename).put("frame_index", index)
                        .put("timestamp_s", (timestampNs - startNs) / 1e9)
                        .put("camera_timestamp_s", timestampNs / 1e9)
                        .put("sha256", digest).put("intrinsics", intrinsics)
                        .put("world_from_camera", worldFromCamera)
                        .put("tracking_state", "normal").put("orientation_normalized", true)
                        .put("source_width", sourceWidth).put("source_height", sourceHeight)
                        .put("crop_left", left).put("crop_top", top)
                        .put("display_rotation_degrees", displayRotationDegrees))
                    totalPixels += width.toLong() * height
                    totalBytes += bytes.size
                    val count = frames.length()
                    main.post { onProgress(count) }
                }
            } catch (error: Exception) {
                synchronized(guard) { terminalError = error; accepting = false }
            } finally {
                image.close()
                synchronized(guard) { inFlight = false }
            }
        }
        OfferResult.QUEUED
    }

    /** Call before backgrounding, AR restart/reset, camera change or cancellation. */
    fun invalidate(reason: String) = synchronized(guard) {
        accepting = false
        terminalError = IllegalStateException(reason)
    }

    fun finish(onComplete: (Result<File>) -> Unit) = synchronized(guard) {
        if (finishing) {
            main.post { onComplete(Result.failure(IllegalStateException("Capture already finished"))) }
            return@synchronized
        }
        finishing = true
        accepting = false
        writer.execute {
            val result = runCatching {
                synchronized(guard) { terminalError }?.let { throw it }
                check(frames.length() >= 3) { "Capture at least three usable camera positions" }
                val manifest = JSONObject()
                    .put("schema_version", "diamond-spatial-capture/1").put("session_id", sessionId)
                    .put("pose_source", "arcore").put("units", "m")
                    .put("coordinate_convention", "opencv_camera_to_world")
                    .put("raster_orientation", "native_camera_pixels").put("accuracy_validated", false)
                    .put("distortion_assumption", "ARCore image pinhole intrinsics; residual distortion is not calibrated by this recorder")
                    .put("color_conversion", "BT601 limited-range YUV assumed; color inspection requires device validation")
                    .put("capture_limits", JSONObject().put("max_frames", 30).put("max_duration_s", 15)
                        .put("max_side", maximumSide).put("max_total_pixels", 50_000_000).put("sample_interval_s", 0.5))
                    .put("frames", frames)
                writeAtomic(File(directory, "manifest.json"), manifest.toString(2).toByteArray(Charsets.UTF_8))
                directory
            }
            main.post { onComplete(result) }
            writer.shutdown()
        }
    }

    /** Cancels without publishing a manifest. The host owns partial-file retention. */
    override fun close() = synchronized(guard) {
        if (!finishing) {
            accepting = false
            terminalError = IllegalStateException("Capture cancelled")
            finishing = true
            writer.shutdown() // Already queued image writes still release their Image.
        }
    }

    private fun writeAtomic(destination: File, bytes: ByteArray) {
        check(!destination.exists()) { "Capture file would overwrite existing evidence" }
        val temporary = File(directory, destination.name + ".tmp")
        FileOutputStream(temporary).use { stream -> stream.write(bytes); stream.fd.sync() }
        check(temporary.renameTo(destination)) { "Could not finalize capture file" }
    }

    private fun encodeCrop(image: Image, left: Int, top: Int, width: Int, height: Int): ByteArray {
        // Absolute indexed reads respect each Y/U/V plane's row AND pixel stride.
        // No assumption is made about I420 vs interleaved chroma memory layouts.
        val planes = image.planes
        val buffers = planes.map { it.buffer.duplicate() }
        val starts = buffers.map { it.position() }
        fun sample(plane: Int, x: Int, y: Int): Int {
            val offset = starts[plane] + y * planes[plane].rowStride + x * planes[plane].pixelStride
            require(offset >= starts[plane] && offset < buffers[plane].limit()) { "Camera plane stride bounds invalid" }
            return buffers[plane].get(offset).toInt() and 255
        }
        val pixels = IntArray(width * height)
        for (y in 0 until height) for (x in 0 until width) {
            val sx = left + x
            val sy = top + y
            val yy = maxOf(0, sample(0, sx, sy) - 16)
            val uu = sample(1, sx / 2, sy / 2) - 128
            val vv = sample(2, sx / 2, sy / 2) - 128
            val r = ((298 * yy + 409 * vv + 128) shr 8).coerceIn(0, 255)
            val g = ((298 * yy - 100 * uu - 208 * vv + 128) shr 8).coerceIn(0, 255)
            val b = ((298 * yy + 516 * uu + 128) shr 8).coerceIn(0, 255)
            pixels[y * width + x] = (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        val bitmap = Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        try {
            return ByteArrayOutputStream().use { output ->
                check(bitmap.compress(Bitmap.CompressFormat.JPEG, 94, output)) { "JPEG encoding failed" }
                output.toByteArray()
            }
        } finally { bitmap.recycle() }
    }
}
