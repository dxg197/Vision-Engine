package com.generativegeniuses.photomeasure

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

/**
 * Runs photo-measure-core reconstruction on a finished `diamond-spatial-capture/1`
 * folder, on the calling (background) thread. Writes the `diamond-spatial/1` report
 * as `reconstruction.json` in the folder when the core succeeds, and returns the
 * compact summary that rides on the scan payload as `reconstruction`.
 */
object SpatialReconstruction {
    const val REPORT_FILE = "reconstruction.json"

    fun run(directory: File): JSONObject = try {
        val manifestText = File(directory, "manifest.json").readText(Charsets.UTF_8)
        val entries = JSONObject(manifestText).getJSONArray("frames")
        val frames = Array(entries.length()) { i -> decodeRgb(directory, entries.getJSONObject(i)) }
        val started = SystemClock.elapsedRealtime()
        val result = JSONObject(CoreBridge.reconstruct(manifestText, frames))
        val seconds = (SystemClock.elapsedRealtime() - started) / 1000.0
        val report = result.optJSONObject("ok")
        if (report == null) {
            error(result.optString("error").ifEmpty { "photo-measure-core returned no report" })
        } else {
            writeAtomic(File(directory, REPORT_FILE), report.toString().toByteArray(Charsets.UTF_8))
            summarize(report, seconds)
        }
    } catch (failure: OutOfMemoryError) {
        error("Not enough memory to reconstruct this scan on the phone.")
    } catch (failure: UnsatisfiedLinkError) {
        error("The on-phone reconstruction library is unavailable.")
    } catch (failure: Exception) {
        error(failure.message ?: "On-phone reconstruction failed.")
    }

    private fun error(message: String) = JSONObject().put("error", message.take(500))

    /** JPEG -> tightly packed RGB8 at exactly the manifest intrinsics size. No Bitmap is retained. */
    private fun decodeRgb(directory: File, frame: JSONObject): ByteArray {
        val name = frame.getString("file")
        require(name.matches(Regex("frame_[0-9]{4}\\.jpg"))) { "Unexpected frame file name" }
        val intrinsics = frame.getJSONObject("intrinsics")
        val width = intrinsics.getInt("width"); val height = intrinsics.getInt("height")
        val options = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888; inScaled = false }
        val bitmap = BitmapFactory.decodeFile(File(directory, name).path, options)
            ?: throw IllegalStateException("Could not decode $name")
        try {
            check(bitmap.width == width && bitmap.height == height) {
                "$name is ${bitmap.width}x${bitmap.height}, manifest intrinsics say ${width}x$height"
            }
            val rgb = ByteArray(width * height * 3)
            val row = IntArray(width)
            var o = 0
            for (y in 0 until height) {
                bitmap.getPixels(row, 0, width, 0, y, width, 1)
                for (argb in row) {
                    rgb[o++] = (argb shr 16).toByte(); rgb[o++] = (argb shr 8).toByte(); rgb[o++] = argb.toByte()
                }
            }
            return rgb
        } finally { bitmap.recycle() }
    }

    /** Keys match the iOS shell's summary exactly; see native/README.md. */
    private fun summarize(report: JSONObject, seconds: Double): JSONObject {
        val quality = report.optJSONObject("quality") ?: JSONObject()
        val reasons = quality.optJSONArray("failure_reasons") ?: JSONArray()
        val scale = quality.optJSONObject("scale_check")
        val scaleSummary: Any = if (scale == null || scale.optString("verdict") == "not_requested") JSONObject.NULL
            else JSONObject().put("verdict", scale.optString("verdict"))
                .put("reason", if (scale.has("reason") && !scale.isNull("reason")) scale.optString("reason") else JSONObject.NULL)
                .put("verifiedWithin", if (scale.isNull("verified_within")) JSONObject.NULL else scale.optDouble("verified_within"))
        return JSONObject()
            .put("status", report.optString("status"))
            .put("releasedPoints", report.optJSONArray("points")?.length() ?: 0)
            .put("withheldPoints", report.optJSONArray("withheld_points")?.length() ?: 0)
            .put("measurementEligible", quality.optBoolean("measurement_eligible", false))
            .put("failureReasons", reasons)
            .put("guidance", quality.optString("guidance"))
            .put("poseRefinementAccepted", quality.optJSONObject("pose_refinement")?.optBoolean("accepted", false) ?: false)
            .put("scaleCheck", scaleSummary)
            .put("engine", report.optString("engine"))
            .put("seconds", Math.round(seconds * 10) / 10.0)
    }

    private fun writeAtomic(destination: File, bytes: ByteArray) {
        check(!destination.exists()) { "Reconstruction report already exists" }
        val temporary = File(destination.parentFile, destination.name + ".tmp")
        FileOutputStream(temporary).use { stream -> stream.write(bytes); stream.fd.sync() }
        check(temporary.renameTo(destination)) { "Could not finalize reconstruction report" }
    }
}
