# iOS native source

**Status: source complete for review; not compiled, signed, or device-validated here.**

Requirements: a Mac with Xcode 16 or later, an installed iOS SDK, Xcode command-line tools, and XcodeGen. The app's minimum deployment target is iOS 16. AR requires a physical supported iPhone/iPad; the simulator can inspect the shared UI but cannot validate camera tracking.

From the package root:

```sh
python3 scripts/sync_native_assets.py
cd native/ios
xcodegen generate
open PhotoMeasure.xcodeproj
```

Select the PhotoMeasure scheme, set your development team and an available bundle identifier, and run on a physical device. For an unsigned simulator compile check:

```sh
xcodebuild -project PhotoMeasure.xcodeproj -scheme PhotoMeasure \
  -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
```

XcodeGen's project specification and all Swift/plist sources are included. A generated Xcode project, provisioning profile, signing credentials, and IPA are not included. Install XcodeGen from its official project, https://github.com/yonaskolb/XcodeGen, then generate locally. No Apple developer credentials should be placed in this package.

The app is AR-optional: `ARWorldTrackingConfiguration.isSupported` is checked at runtime. It requests camera access only when live capture is started. The WKWebView uses bundled files, and native script messages require a trusted main-frame bundle URL. Camera input and photo-picker behavior must be checked on both iPhone and iPad.

The **3D scan** tab launches `SpatialCaptureViewController`. It records up to 30 cropped camera images with matched intrinsics and camera poses in a single 15-second session, shows the capture outline, and exports the complete folder through the Files document picker. Keep all frame images and `manifest.json` together when importing into the companion spatial inspection SDK. The native shell captures and exports; it does not execute the Python reconstruction backend on the phone. No microphone input or audio recording is used.

The privacy manifest declares no tracking, collection, or required-reason API use by this authored source. Review the final linked application and dependencies before submission; this manifest is not a substitute for that review. App icons and release branding must be supplied before store release.

Read `../README.md` for bridge payloads, geometry assumptions, cancellation behavior, and physical-device acceptance tests.
