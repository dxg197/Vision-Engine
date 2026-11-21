# Diamond Photo Measure - Virtual Lab 0.2.1

This is the complete source handoff with the new virtual-world benchmark and
proposed Free Personal and Internal Business Use License. It includes the
existing 3D reconstruction app, iOS and Android capture source, photo modes,
Vision integration examples, and both handoff documents.

1. Read Diamond_Virtual_Lab_and_License_Handoff_0_2_1.docx.
2. Read LICENSE-DRAFT.txt and LICENSING_POLICY.md. The actual rights holder must
   complete the publication fields and adopt final terms before public release.
3. In photo-measure-vision-integration, install requirements-spatial.txt.
4. Run python -m photo_measure_vision serve for the existing local app.
5. Run python scripts/run_virtual_benchmark.py --output local-output/virtual-lab
   to regenerate the six controlled virtual scenes and evaluate reconstruction.
6. Inspect virtual-lab-results/benchmark.json, benchmark.csv, and BENCHMARK.md for the
   recorded run. Each case contains RGB-only inputs/ and separate evaluator
   truth/ data. The estimator must never be given the truth poses/depth/labels.

The virtual lab is a deterministic geometric raster renderer, not a
photorealistic game engine or a demonstration of phone accuracy. Targets were
fixed before its first run; recorded failures are retained. A wider-object
case evaluates geometry, not automatic defect detection. Visible point spans
do not establish complete object dimensions.

Observed limitation: the low-texture scan remained measurement-eligible despite
large depth errors, and even the baseline retained some severe point outliers.
The current geometric checks do not establish per-point accuracy. Strengthen
uncertainty, outlier rejection, and scan acceptance before inspection deployment.

Native capture source still needs compilation and device testing. Reconstruction
runs in the local Python app or a Diamond Desktop worker. Production Vision
model connection, authorized capture/attachment transport, and on-phone
reconstruction remain development work. See the original spatial handoff too.

Application code is proposed as free for personal and internal business use,
including ordinary paid professional work that delivers reports. Resale, paid
product integration, and commercial hosted access require separate permission.
Third-party components keep their own terms. No public release or app-store
publication is performed by this source handoff.

All authored runtime files, imports, test generators, and actual run evidence are
included. Third-party dependencies are declared for installation; binaries,
neural weights, private Diamond host code, and platform SDKs are not bundled.
FILE_MANIFEST.json records SHA256 checksums for every other packaged file.
