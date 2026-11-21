package com.generativegeniuses.photomeasure

import android.os.Looper

/**
 * Kotlin entry to photo-measure-core (Rust, linked statically into libpm_jni.so).
 * Every call returns the core's JSON text: {"ok": ...} or {"error": "..."}.
 * Strings cross JNI as UTF-8 bytes so non-ASCII text is preserved exactly.
 */
object CoreBridge {
    init { System.loadLibrary("pm_jni") }

    @JvmStatic private external fun nativeVersion(): ByteArray?
    @JvmStatic private external fun nativeQuick(call: ByteArray): ByteArray?
    @JvmStatic private external fun nativeReconstruct(request: ByteArray, frames: Array<ByteArray>): ByteArray?

    private fun cString(text: String): ByteArray {
        val utf8 = text.toByteArray(Charsets.UTF_8)
        require(utf8.none { it == 0.toByte() }) { "JSON text contains a NUL character" }
        return utf8.copyOf(utf8.size + 1) // trailing NUL
    }
    private fun text(result: ByteArray?): String =
        result?.toString(Charsets.UTF_8) ?: """{"error":"photo-measure-core returned no result"}"""

    /** `{"abi": 1, "engine": "photo-measure-core/x.y.z"}` (pm_version has no "ok" wrapper). */
    fun version(): String = text(nativeVersion())

    /** Quick measurement call, e.g. `{"fn": "measure", "args": [...]}`. */
    fun quick(callJson: String): String = text(nativeQuick(cString(callJson)))

    /**
     * Runs sparse reconstruction for seconds. [requestJson] may be a
     * `diamond-spatial-capture/1` manifest; [frames] holds one tightly packed
     * RGB8 buffer per manifest frame, in manifest order. Never call on the UI thread.
     */
    fun reconstruct(requestJson: String, frames: Array<ByteArray>): String {
        check(Looper.myLooper() != Looper.getMainLooper()) { "CoreBridge.reconstruct must not run on the UI thread" }
        return text(nativeReconstruct(cString(requestJson), frames))
    }
}
