# Start here

This package contains a working browser app, native mobile source, and a developer integration handoff. You can try the browser app immediately with Node.js 18 or later. Native installation requires a developer build.

## 1. Open the app

Extract the entire folder, then open a terminal in it and run:

```sh
node scripts/serve.mjs
```

Open **http://127.0.0.1:8080/**. No `npm install` is needed. The macOS `start.command` and Windows `start.bat` files are convenient alternatives. Leave the server terminal open while using the app.

## 2. Try each mode

1. **Object size:** try the example, then choose your own photo containing a rectangular object with known width and height. Put that reference on the same flat surface as the feature you want to measure. Mark the reference's four corners in order, enter its real dimensions, and measure a segment or outline an area.
2. **Distance:** try **Known target in a photo** with the included example. Your own photo needs a known edge and camera calibration for that exact image. **Height and angle** works from measured camera height and a downward ray angle over level ground. These modes estimate distance from stated inputs.
3. **3D measure:** use **Try example** to inspect box width, depth, height, and volume. A real capture needs the native app or a correctly formatted metric capture file. Pick the origin, width endpoint, depth endpoint, then height endpoint.
4. **Room:** use **Try example** or import a capture to inspect floor area, perimeter, and wall lengths. Enter a constant room height if you want a volume estimate.

The example labels are intentional: a synthetic example demonstrates the software and is not a measurement of a real object. Actual user measurements also remain unvalidated until a physical accuracy study supports them.

## 3. Keep the result

Save a measurement to view it under **Saved**, then export its JSON or the full record collection. For photo evidence, export an annotated image. Saved measurement history does not automatically contain the original photo and is not a backup outside this device/browser.

## 4. Put it on a phone

The native projects add live AR capture and platform save/share dialogs. They have not yet been compiled or tested on physical devices in this delivery environment. See [native/README.md](native/README.md), then the [iOS](native/ios/README.md) or [Android](native/android/README.md) instructions.

On Android, the photo button opens the system picker; live AR opens the camera. These are separate input paths. This version uses detected planes, with no depth fusion or automatic 3D reconstruction.

## 5. Give the package to a developer

Ask the developer to run:

```sh
python3 scripts/sync_native_assets.py
node scripts/test.mjs
```

The Python bridge test requires Python 3.10+ as well as Node. Then read [docs/integration.md](docs/integration.md) for Diamond/Vision integration and [docs/VALIDATION.md](docs/VALIDATION.md) for the completed checks and outstanding device work. The supplied adapter prepares local review attachments; it is not an already-deployed Diamond import service.

For more detail, see [README.md](README.md).
