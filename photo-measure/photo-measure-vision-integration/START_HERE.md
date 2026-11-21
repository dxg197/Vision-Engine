# Start Diamond Photo Measure 3D

Version 0.2.1 adds virtual-world validation. After installation, run
`python scripts/run_virtual_benchmark.py --output local-output/virtual-benchmark`
and read `docs/VIRTUAL_LAB_HANDOFF.md`. The source archive includes its recorded
results and the new license draft. `LICENSING_POLICY.md` explains free personal
and internal business use, commercial integration restrictions, and the required
licensor confirmation before public release.

This complete source handoff includes a working local development application. The native starter apps capture and export calibrated scans; reconstruction currently runs in this Python application or a Diamond Desktop worker. Native builds, physical accuracy tests, and the production Vision model connection remain release work.

## Install and start

Use Python 3.10 or later. In this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spatial.txt
python -m photo_measure_vision serve
```

On Windows, use `.venv\Scripts\activate` for activation. Once installed, `start.command` or `start.bat` uses this environment automatically. Open **http://127.0.0.1:8765** on the same computer. FFmpeg and ffprobe must be installed for video-file import; hosts supplying decoded frames do not need that development decoder.

1. Choose **Try a generated 3D scene**.
2. Choose **Build 3D scan**. The example is reconstructed from its images and may take tens of seconds on a computer.
3. Rotate the cloud and review the three separated objects and visible extents.
4. Open **Source frames** and select two tracked points to estimate their separation.
5. Export the JSON report or PLY cloud.

Use **Quick Photo & Compare** for existing photo dimensions, batch comparison, and approved reference inspection. Images are processed locally by this development app.

## Use an actual phone scan

The companion `photo-measure-app/native` contains iOS and Android starter projects with a default **3D scan** tab. Follow their build instructions. Start a scan, keep the scene fixed, move the camera, finish, and export the capture folder. Import it here:

```bash
python -m photo_measure_vision scan /path/to/capture-folder \
  --native-capture --config examples/spatial_native_config.json \
  --output local-output/scan.json --ply local-output/scan.ply
```

That configuration uses native AR poses as the metric scale estimate. To use a verified reference instead, add the `reference` object shown in `examples/spatial/reference.json`, with the actual printed black-square dimension. The standalone printable SVG is nominally **100 mm**; the rendered scene uses a **200 mm** reference. Check an actual print with a ruler.

Ordinary uploaded videos need their exact camera profile. The generated scene calibration must not be reused on a phone clip. Native capture supplies matched intrinsics automatically.

## Developer reading order

1. `docs/SPATIAL_HANDOFF.md` or the Word handoff in the archive root.
2. `docs/SPATIAL_MOBILE.md` for capture and native integration.
3. `docs/SPATIAL_CONTRACT.md` for result and evidence semantics.
4. `examples/spatial_vision_bridge.py` for multi-object Vision masks and proposed review attachments.
5. `docs/SPATIAL_VALIDATION.md` for actual checks and outstanding device work.

Run Python checks with `python -m unittest discover -s tests -v`. Regenerate the synthetic report with `python scripts/run_spatial_demo.py`. `tests/test_spatial_api.py` demonstrates multiple Vision masks across views. No trained model weights are bundled.

The existing 2D API and Station adapter are preserved. A spatial report is a new `diamond-spatial/1` contract and an unsigned derived attachment. Production host operations must explicitly accept the new capture and evidence types.
