/*
 * JNI shim over the photo-measure-core C ABI (include/photo_measure_core.h).
 *
 * Strings cross as UTF-8 byte arrays (not JNI "modified UTF-8"), so any
 * Unicode the core emits survives intact; CoreBridge.kt decodes them.
 * Inputs are NUL-terminated UTF-8 byte arrays prepared by CoreBridge.kt.
 * nativeReconstruct blocks for seconds: never call it on the UI thread.
 */
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "photo_measure_core.h"

static jbyteArray bytes_of(JNIEnv *env, const char *text) {
    size_t n = strlen(text);
    jbyteArray out = (*env)->NewByteArray(env, (jsize)n);
    if (out != NULL) (*env)->SetByteArrayRegion(env, out, 0, (jsize)n, (const jbyte *)text);
    return out; /* NULL leaves a pending OutOfMemoryError */
}

/* Copies a core result into a Java byte[] and releases it. */
static jbyteArray take(JNIEnv *env, char *result) {
    if (result == NULL) return bytes_of(env, "{\"error\":\"photo-measure-core could not allocate its result\"}");
    jbyteArray out = bytes_of(env, result);
    pm_string_free(result);
    return out;
}

/* Borrow a NUL-terminated byte[]; caller releases with JNI_ABORT. */
static jbyte *borrow_text(JNIEnv *env, jbyteArray text) {
    if (text == NULL) return NULL;
    jsize n = (*env)->GetArrayLength(env, text);
    if (n < 1) return NULL;
    jbyte *data = (*env)->GetByteArrayElements(env, text, NULL);
    if (data != NULL && data[n - 1] != 0) {
        (*env)->ReleaseByteArrayElements(env, text, data, JNI_ABORT);
        return NULL;
    }
    return data;
}

JNIEXPORT jbyteArray JNICALL
Java_com_generativegeniuses_photomeasure_CoreBridge_nativeVersion(JNIEnv *env, jclass cls) {
    (void)cls;
    return take(env, pm_version());
}

JNIEXPORT jbyteArray JNICALL
Java_com_generativegeniuses_photomeasure_CoreBridge_nativeQuick(JNIEnv *env, jclass cls, jbyteArray call) {
    (void)cls;
    jbyte *text = borrow_text(env, call);
    if (text == NULL) return bytes_of(env, "{\"error\":\"quick-measure call is missing or not NUL-terminated\"}");
    char *result = pm_quick((const char *)text);
    (*env)->ReleaseByteArrayElements(env, call, text, JNI_ABORT);
    return take(env, result);
}

JNIEXPORT jbyteArray JNICALL
Java_com_generativegeniuses_photomeasure_CoreBridge_nativeReconstruct(JNIEnv *env, jclass cls,
                                                                       jbyteArray request, jobjectArray frames) {
    (void)cls;
    jsize count = frames == NULL ? 0 : (*env)->GetArrayLength(env, frames);
    if (count < 0 || count > 64) return bytes_of(env, "{\"error\":\"3D capture requires 2 to 30 frames\"}");
    /* One local reference per frame array, plus a few for the result. */
    if ((*env)->EnsureLocalCapacity(env, count + 8) != JNI_OK) return NULL;

    jbyte *text = borrow_text(env, request);
    if (text == NULL) return bytes_of(env, "{\"error\":\"reconstruction request is missing or not NUL-terminated\"}");

    jbyteArray *arrays = calloc((size_t)count + 1, sizeof *arrays);
    jbyte **pixels = calloc((size_t)count + 1, sizeof *pixels);
    size_t *lengths = calloc((size_t)count + 1, sizeof *lengths);
    char *result = NULL;
    const char *failure = NULL;
    jsize held = 0;
    if (arrays == NULL || pixels == NULL || lengths == NULL) {
        failure = "{\"error\":\"could not allocate frame table\"}";
        goto release;
    }
    for (; held < count; held++) {
        arrays[held] = (jbyteArray)(*env)->GetObjectArrayElement(env, frames, held);
        if (arrays[held] == NULL) { failure = "{\"error\":\"a frame buffer is missing\"}"; goto release; }
        lengths[held] = (size_t)(*env)->GetArrayLength(env, arrays[held]);
        pixels[held] = (*env)->GetByteArrayElements(env, arrays[held], NULL);
        if (pixels[held] == NULL) {
            (*env)->ExceptionClear(env);
            (*env)->DeleteLocalRef(env, arrays[held]);
            failure = "{\"error\":\"could not access frame pixels\"}";
            goto release;
        }
    }
    result = pm_reconstruct((const char *)text, (const uint8_t *const *)pixels, lengths, (size_t)count);

release:
    for (jsize i = 0; i < held; i++) {
        /* The core copies the pixels; JNI_ABORT skips any write-back. */
        (*env)->ReleaseByteArrayElements(env, arrays[i], pixels[i], JNI_ABORT);
        (*env)->DeleteLocalRef(env, arrays[i]);
    }
    free(arrays); free(pixels); free(lengths);
    (*env)->ReleaseByteArrayElements(env, request, text, JNI_ABORT);
    if (failure != NULL) return bytes_of(env, failure);
    return take(env, result);
}
