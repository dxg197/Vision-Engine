# Controlled virtual scene format

The `photo_measure_vision.virtual_scene` module renders three genuine six-faced
boxes at different depths, a floor, a back wall, and a known-size marker. It
provides a reproducible test world with exact camera and surface geometry.
The renderer uses finite textured planes, perspective projection, and a metric
depth buffer. It models self-occlusion and occlusion between surfaces.

This is a controlled raster simulation. Materials, lighting, and sensor effects
are deliberately simple. Results do not establish performance on phones,
reflective objects, transparent surfaces, or arbitrary scenes.

## Python interface

```python
from photo_measure_vision.virtual_scene import make_virtual_scene, write_virtual_scene

frames, intrinsics, reference, truth = make_virtual_scene("baseline")
write_virtual_scene("local-output/virtual/baseline", "baseline")
```

The default sequence has eight 640 by 426 frames. The camera translates 0.44 m.
The verified reference is a 0.20 m black ArUco square in the synthetic world.
All nominal boxes measure 0.22 by 0.30 by 0.18 m. Their centers have different
depth coordinates, making apparent image size different despite equal physical
dimensions. Distinct fixed textures support feature tracking.

The camera uses a pinhole model with no lens distortion. World coordinates use
marker x right, y up, and z out of its printed face. Camera coordinates use
OpenCV x right, y down, and z forward. `world_from_camera` maps camera points to
the marker world in metres.

## Keep inference and truth separate

The Python `frames` dictionaries contain only RGB images, frame indexes,
timestamps, orientation flags, and intrinsics. They do not contain camera
poses, depth, masks, dimensions, or synthetic tracking state.

The exported folders enforce the same split:

| Path | Purpose |
| --- | --- |
| `inputs/config.json` | Known camera intrinsics, known reference specification, and synthetic/static-scene flags |
| `inputs/frames.json` | Image filenames, frame indexes, timestamps, orientation flags |
| `inputs/frame-000.png` and later frames | RGB inputs for the real reconstruction pipeline |
| `truth/truth.json` | Camera poses, object bounds and dimensions, scenario settings, seed, and expected baseline |
| `truth/frame-000.npz` and later frames | Exact depth and instance labels for scoring |

Reconstruct from `inputs/` first. Open `truth/` only in the scorer after an
estimate has been produced. Ground-truth masks may identify objects for scoring;
using them as production detections would not test automatic object detection.
Providing truth camera poses would bypass the camera-pose estimation test.

NPZ arrays must be opened with `allow_pickle=False`. `depth_z_m` is optical-axis
depth, not Euclidean distance from the camera. A ray through pixel `(u, v)` has
camera direction `[(u-cx)/fx, (v-cy)/fy, 1]`; multiplying by `depth_z_m` gives the
camera-space surface point. Non-hit pixels contain NaN. `instance_labels` is a
uint16 raster: 1, 2, and 3 identify boxes a, b, and c; 0 identifies the environment
or reference. Arrays retain ideal geometric labels even when RGB is blurred or
noisy, so the scorer must handle mixed pixels near boundaries.

## Scenarios

| Name | Controlled change |
| --- | --- |
| `baseline` | Textured, static boxes; translating camera; visible reference |
| `size_outlier` | Box c is 30% wider; other dimensions and centers are preserved |
| `blur_noise` | Gaussian image blur and independent Gaussian pixel noise |
| `pure_rotation` | Camera rotates about one fixed center; true translation is zero |
| `low_texture` | Flat-color faces and floor, preserving the reference marker |
| `missing_reference` | Marker removed while retaining the white mounting board |

The scene seed fixes textures and noise. The renderer accepts bounded options
for frame count, raster size, translation, blur, noise, and outlier scale. It
does not implement near-plane clipping, rolling shutter, autofocus variation,
distortion, physically based lighting, or transparent/reflective materials.
Every authored surface is in front of the supported camera path.

The renderer tests independently back-project labeled pixels to their actual
box bounds and verify depth against ray–box first intersections. These checks
validate the test world's geometry; the separate benchmark checks the app's
estimates against that geometry without fitting away scale error.
