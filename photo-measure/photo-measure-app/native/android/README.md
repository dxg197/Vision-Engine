# Android native source

**Status: source complete for review; not compiled, signed, or device-validated here.**

Pinned build setup:

- JDK 17.
- Gradle 8.13.
- Android SDK Platform 36 and SDK Build Tools 35.0.0.
- Android Gradle Plugin 8.13.2, Kotlin 2.1.20.
- AndroidX WebKit 1.12.1 and ARCore 1.48.0 from Google/Maven Central.
- Minimum Android API 26; target/compile API 36.

These are explicit, conservative dependency pins, not a claim to use each dependency's latest release. Review dependency advisories and current store requirements before production.

Run from the package root:

```sh
python3 scripts/sync_native_assets.py
cd native/android
gradle --version
gradle :app:assembleDebug
```

Use an installed Gradle 8.13 distribution from https://gradle.org/releases/ or configure that version in Android Studio. The package intentionally does not pretend to include a Gradle wrapper JAR. To generate a wrapper after installing Gradle:

```sh
gradle wrapper --gradle-version 8.13 --distribution-type bin
```

Configure `ANDROID_HOME` for your SDK or use an untracked `local.properties` with `sdk.dir=/absolute/path/to/Android/sdk`. `ANDROID_HOME` is a standard SDK setting; do not commit local machine paths. The debug APK is written to `app/build/outputs/apk/debug/app-debug.apk` after a successful build. Install it on a device with Android Studio or `adb install -r`.

The application is AR-optional. The shell is usable without Google Play Services for AR; starting live capture checks support, offers installation/update through ARCore, and requests camera permission. Distance, Box and Room capture use actual detected planes. The new 3D Scan activity records matched CPU images, camera intrinsics and physical camera poses for companion reconstruction. There is no Cloud Anchor or geospatial feature and no application Internet permission. The local HTTPS asset origin is handled by WebViewAssetLoader, not by a remote server.

The UI's photo selector uses `ACTION_OPEN_DOCUMENT`. The HTML `capture` hint does not launch a separate camera intent in this Android shell; use an existing camera photo or the system picker's available options. Live AR uses the camera directly. Export opens `ACTION_CREATE_DOCUMENT`, and writes only to the URI the user selects. No broad photo-library/storage permissions are requested.

For **3D scan**, select the tab, tap Start scan after tracking becomes ready, move the phone around stationary objects, and tap Finish and save. Its folder export uses `ACTION_OPEN_DOCUMENT_TREE`, creates one new scan subfolder and writes exact image filenames followed by its manifest. Before export, the shell runs photo-measure-core on the phone (background thread) and adds `reconstruction.json` to the folder; the scan payload carries a compact `reconstruction` summary (see `../README.md`). Import the full folder with the companion spatial inspection SDK for review.

### Native core (JNI)

`app/src/main/cpp/` holds a C JNI shim (`pm_jni.c`) and `CMakeLists.txt`, which links the prebuilt static library `../../../core/dist/android/arm64-v8a/libphoto_measure_core.a` (relative to this folder: `photo-measure/core/dist/...`) as a CMake IMPORTED STATIC library. Build it first with `core/scripts/build_mobile.sh android`; CMake stops with an explicit error if it is missing (override the location with `-DPM_CORE_DIR=`). Kotlin entry: `CoreBridge.version()`, `CoreBridge.quick(json)`, `CoreBridge.reconstruct(json, frames)`. Only `arm64-v8a` is packaged. NDK `30.0.16248370` and CMake 3.22.1 from the Android SDK are required. The manifest sets `android:largeHeap` because up to 30 decoded RGB8 frames (~150 MB) are held during reconstruction.

Keep the privileged WebView restricted to bundled assets. Remote navigation and subresources are blocked. Production validation must exercise file selection, URI permissions, exports, system back, ARCore install flow, interruptions, and gesture navigation insets. Add release icons, approved app ID, signing, store declarations, and dependency license notices before distribution.

The activities handle orientation and screen-size changes in place so a tablet resize does not discard an active WebView file chooser or its pending export. Android 16 may ignore portrait requests on large screens, so test the resized layouts on tablets and foldables. Process death still abandons an in-progress capture, file selection, or unsaved export; reopen the app and start that action again. No raw AR coordinates are restored across sessions.

Read `../README.md` for bridge payloads, geometry assumptions, cancellation behavior, and physical-device acceptance tests.
