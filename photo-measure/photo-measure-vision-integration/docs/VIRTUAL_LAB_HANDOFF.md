# Diamond Virtual Lab and License Handoff

Version 0.2.1 for the Diamond development team and Claude Code

## Product decision

Keep the app free for personal use and for a company's own operations. Require a separate written license when another party wants to resell it, embed its implementation in a paid product, white-label it, or sell hosted access to its measurement functionality. The proposed label is Free Personal and Internal Business Use License. Calling this only non-commercial would obscure the intended permission for company use.

This release adds a working virtual-world validation harness to the existing 3D scan development package. It retains the local reconstruction app, calibrated iOS and Android capture source, still-image modes, Vision bridge, and earlier spatial handoff. The reconstruction algorithm has not been changed to make the new benchmark pass. Native compilation, physical device measurement qualification, and the production Diamond/Vision connection remain development work.

The tests found a material accuracy weakness: the low-texture scan was accepted despite large errors, and even the baseline scene retained a few badly reconstructed points. The current measurement_eligible flag means the existing geometric checks passed; it does not establish that every point is reliable. Stronger point-level uncertainty and scan-acceptance checks are the next priority before inspection release.

## Rendering and perception

A renderer starts from a known scene and camera, then produces pixels. The measurement app starts from those pixels and calibration, estimates the camera motion, and recovers visible geometry. A virtual world is therefore a useful controlled laboratory: its true dimensions, camera path, depth, and object identities are available to an independent evaluator.

The moving-camera method still requires useful translation, overlap, stationary objects, and image features that can be tracked. One verified reference supplies scale to the connected reconstruction. Other objects may occupy different depths. Unknown and unseen surfaces remain unknown.

## Implemented virtual world

The new renderer creates three actual six-faced boxes, a floor, a back wall, and a 200 mm ArUco reference. Nominal boxes measure 220 by 300 by 180 mm and are positioned at different depths. The wider-object case changes the third box's width to 286 mm. A translating virtual camera moves through a 440 mm baseline and records eight 640 by 426 views. Camera intrinsics match those exact rasters.

The renderer applies perspective textures and a metric depth buffer. It handles visibility and occlusion between its finite surfaces. This is a controlled geometric raster simulation with simple face shading, not a photorealistic game engine. It does not simulate rolling shutter, autofocus, lens distortion, transparent materials, physically based lighting, or independently moving objects.

![Rendered inputs from two virtual scenes. Their exact geometry is retained separately for scoring; the full result figure and error tables are included in the package.](../examples/virtual_world_doc_preview.png)

## Preventing answer leakage

The exported inputs/ directory contains only RGB frames, frame indexes, timestamps, orientation flags, exact intrinsics, and the known reference specification. Ground-truth poses, metric depth maps, object labels, and dimensions are saved separately under truth/. The reconstruction entry point uses an explicit allowlist and rejects unexpected truth fields.

The benchmark completes the real RGB reconstruction before loading the truth directory. It does not provide perfect simulator poses, segmentation masks, or depth to the estimator. Such inputs would bypass parts of the system being tested. A future test of native AR pose import must be labeled as a different test path.

The evaluator measures errors directly in the reference-marker coordinate system. It performs no fitted rotation, translation, or scale alignment to the answer. This prevents a scale error from disappearing behind a favorable alignment score. True object labels are used only after inference to score observations on the visible object surfaces.

## Recorded six-scene evaluation

The following development targets were fixed before the first suite run: at least 50 reconstructed points, at least 75 percent of views registered, no more than 10 percent camera-baseline error, camera-center RMSE no more than 75 mm, and median object-point depth error no more than 25 mm with at least ten scored object points. These are deliberately initial engineering targets, not customer tolerances, an advertised accuracy specification, or release certification.

| Scene | Outcome | Observation |
| --- | --- | --- |
| Equal boxes | PASS: reconstructed | 8/8 views; 1380 points; 5.87% baseline error; 13.42 mm median supported-point depth error |
| Wider object | PASS: reconstructed | 8/8 views; 1370 points; 6.02% baseline error; 14.86 mm median supported-point depth error |
| Blur and noise | OBSERVED: reconstructed | 8/8 views; 1000 points; 6.53% baseline error; 16.62 mm median supported-point depth error |
| Low texture | OBSERVED: reconstructed | 8/8 views; 172 points; 10.73% baseline error; 54.30 mm median supported-point depth error |
| Rotation only | PASS: retake | Measurements withheld; expected rejection |
| Missing reference | PASS: retake | Measurements withheld; expected rejection |

All targeted cases passed in this controlled run. The blur/noise and low-texture cases were exploratory and do not contribute a pass verdict.

The recorded suite took 98.8 seconds in this execution environment, including rendering and evaluation. That time is not a mobile performance measurement. Exact case timings, source/runtime identity, targets, input and truth hashes, and individual checks are in benchmark.json. The CSV and BENCHMARK.md are easier to inspect, and every case preserves its inputs, truth, reconstruction, and evaluation files.

### Error tails and acceptance weakness

| Scene | Median / 90th percentile / maximum depth error | Support and acceptance |
| --- | --- | --- |
| Equal boxes | 13.42 / 23.64 / 481.71 mm | 1062 scored points; measurement_eligible = True |
| Wider object | 14.86 / 26.43 / 241.16 mm | 1072 scored points; measurement_eligible = True |
| Blur and noise | 16.62 / 32.59 / 219.04 mm | 788 scored points; measurement_eligible = True |
| Low texture | 54.30 / 203.70 / 2040.14 mm | 44 scored points; measurement_eligible = True |

The low-texture scene's median error was about 54 mm and its worst scored point exceeded 2 m, yet the app returned measurement_eligible = true. Even the baseline scene's worst scored point was about 482 mm from the true depth. Passing a median-error target therefore does not establish per-point reliability. The low-texture case was exploratory, so it is not retrospectively relabeled as a failed preregistered test; the observed acceptance weakness is nonetheless a release-relevant finding.

Add per-point uncertainty and robust outlier checks, track/coverage diagnostics, and scan-level rejection before treating measurements as inspection evidence. Freeze new acceptance criteria before the next evaluation and test them on held-out scenes and physical captures. Do not hard-code this simulator's answers or tune a point-count cutoff merely to make these six cases pass.

Depth error is evaluated only at reconstructed points that have valid visible object-surface truth. It excludes the marker, environmental surfaces, and mixed object-boundary pixels. Each point receives equal weight regardless of track length. This measures the accuracy of supported points; it does not measure unobserved surfaces or establish full object dimensions. Per-object observed-feature spans are also recorded and expressly labeled partial.

A passed rotation-only or missing-reference case means the app correctly requested a retake and withheld measurements. Low texture and blur/noise are exploratory cases without a pass threshold. They can reveal limitations even when the renderer itself is functioning correctly.

## Inspection validation

The wider-object scene checks geometric recovery. No automatic defect classifier is evaluated in this six-case suite, and simulator object labels are never substituted for actual Vision detections. To test the complete inspection product, add the actual Vision instance model, then score object detection/association and defect decisions separately from reconstruction.

Extend the virtual scenarios with missing components, deformations, scratches, acceptable manufacturing variation, shadows, partial occlusion, and multiple identical items. Reserve unseen shapes, textures, camera paths, and seeds for evaluation. Record missed defects, false alarms, object association errors, dimensional error, scan rejection, and false acceptance of invalid measurements. A whole batch sharing the same defect still needs an approved reference or explicit rule.

After the controlled renderer, use a physically based renderer such as Blender to export rendered images and separate depth/object-label passes. Preserve the same inputs/truth boundary. Blender documents depth, world position, and object-index outputs; its depth convention must be checked and converted to this benchmark's optical-axis depth when needed. This release does not install or execute Blender, Unity, Unreal, or Omniverse.

Finish with real objects of independently measured dimensions, representative phones, and repeated captures. Synthetic success cannot establish physical accuracy, reflective/transparent-surface behavior, or a validated manufacturing defect verdict.

## Run and extend

From photo-measure-vision-integration, install the existing spatial requirements and run:

```bash
python -m pip install -r requirements-spatial.txt
python scripts/run_virtual_benchmark.py --output local-output/virtual-lab
```

Add --strict to return a nonzero status when a targeted case fails, while retaining the evidence. Use --scenarios to select cases, or --seed to generate another reproducible texture/noise realization. Changed seeds are new evaluations, not permission to discard an earlier failure. The complete source archive includes the recorded six-case results and all authored runtime modules.

| Component | Responsibility |
| --- | --- |
| virtual_scene.py | Bounded virtual geometry, RGB rendering, metric truth, separate exports |
| virtual_benchmark.py | Input allowlist, real reconstruction call, independent evaluator, frozen targets |
| run_virtual_benchmark.py | Reproducible command-line suite and per-case evidence |
| test_virtual_scene.py | Geometry/depth correctness, determinism, resource bounds, truth separation |
| test_virtual_benchmark.py | Leakage prevention, metric semantics, evidence binding, rejection scoring |
| LICENSE-DRAFT.txt | Proposed operative software terms; publication fields need confirmation |
| LICENSING_POLICY.md | Business examples and release implementation guidance |

The renderer has 11 passing tests and the evaluator has 13 passing integrity tests. These tests are distinct from the actual six-scene reconstruction results above. The earlier 0.2.0 release's validation record remains in the package; it must not be confused with a fresh physical device test.

## Free-use licensing policy

The draft permits personal, educational, research, and internal business use, private internal integrations, employee/contractor operation, and free sharing with the same restrictions. A professional may use the app in paid work and deliver a report or measurement result. A customer-facing automated processing API, a paid app bundle, or an embedded engine in a product sold to others requires a separate written license.

The actual rights holder retains the ability to integrate and distribute it through Diamond or authorize commercial partners. Third-party libraries and SDKs retain their own terms. User data and outputs are not claimed by the licensor merely because the app processed them. Valid prior grants are preserved.

The licensor identity, copyright notice, and commercial licensing contact have not been supplied, so those fields are explicit in the draft. Before public release, the actual owner should obtain legal review and adopt the final text, including app-store acceptance and the narrow patent permission. The source archive remains a development handoff. A license defines authorized uses; it does not make copying impossible or give ownership of an underlying idea.

## Primary references

- [Blender render passes](https://docs.blender.org/manual/en/latest/render/layers/passes.html): rendered color, depth, world position, and object identity data for a later physically based test stage.
- [Creative Commons software guidance](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software): CC recommends software-specific licenses for software.
- [Open Source Definition](https://opensource.org/osd): open-source redistribution permits selling copies, so this restricted policy should be described as proprietary/source-available.
- [PolyForm Internal Use 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0): an established internal-use licensing model for comparison; this draft is a different original proposal.
- [U.S. Copyright Office Circular 1](https://www.copyright.gov/circs/circ01.pdf): copyright ownership, rights, and the distinction between expression and ideas or methods.

<!-- pagebreak -->

# Appendix: Proposed License Terms

DIAMOND PHOTO MEASURE
FREE PERSONAL AND INTERNAL BUSINESS USE LICENSE
Proposed version 1.0 - DRAFT FOR LEGAL REVIEW

Publication fields to complete before offering this license to the public:
Licensor legal name: [CONFIRM RIGHTS HOLDER]
Copyright notice: [CONFIRM OWNER AND YEAR]
Commercial licensing contact: [CONFIRM CONTACT]

This file records the requested distribution policy and proposed operative
terms. It is supplied for owner and legal review in a development handoff. It
does not assert who owns the software, change third-party licenses, or by itself
publish an offer from an unidentified rights holder. Once the actual Licensor
adopts these terms and completes the fields above, the following terms apply to
the Software identified in that release.

1. Definitions and acceptance

The Licensor is the rights holder identified above, acting only with respect to
rights the Licensor owns or is authorized to license. Software means the Photo
Measure application source, executables, authored assets, examples, and
documentation that the Licensor expressly supplies under these terms, including
your modifications to those materials. Separately licensed third-party
components are excluded from this definition.

You means the individual or legal entity accepting these terms. Your Personnel
means your employees and contractors acting on your behalf for permitted uses.
An Output is a measurement, report, image, point cloud, inspection record, or
other result produced by running the Software that does not contain a
substantial portion of its source code or executable implementation.

By exercising a permission granted by this license, you accept its conditions.
If you act for an organization, you must have authority to accept for it. Rights
that applicable law gives you independently of this license remain unaffected.

2. Free permitted uses

Subject to these terms, the Licensor grants you a worldwide, nonexclusive,
royalty-free copyright license to install, run, reproduce, study, and modify the
Software for personal use, education, research, and your organization's
internal operations. For-profit companies may use it for their own operations
without paying a license fee.

You may deploy copies to Your Personnel, make backups, and connect the Software
to private internal systems used by Your Personnel. This includes using it for
inventory, quality checks, measurement, and inspection in an ordinary business.
Your Personnel must follow these terms, and you are responsible for use you
authorize on your behalf. Contractors receive no independent right to resell
the Software or offer its functionality to others.

You may use the Software as an internal tool while performing paid professional
work and may deliver Outputs to a customer. For example, charging for a
technician's inspection report is permitted when the customer receives the
report rather than access to the Software or an automated measurement service.

3. Free sharing and modifications

You may share unmodified or modified copies without payment or other
consideration for the Software, access to it, or a bundle containing it, provided
you include these terms and required notices, identify your modifications, and
do not claim that the Licensor endorses your version. You may license original
contributions you own separately, but you may not use that separate license to
remove the restrictions on the Licensor's Software or authorize a prohibited
combined offering. Recipients obtain their permissions for the Licensor's
Software directly under these terms.

Sharing a download link to an authorized free release is permitted. Ordinary
internet or device charges paid to unrelated providers do not turn a free copy
into a sale of the Software. Selling installation media or a product bundle
containing the Software requires separate permission.

4. Commercialization requiring a separate written license

Except as expressly permitted in section 2, you may not do any of the following
without a separate written license from the Licensor:

(a) sell, resell, rent, lease, sublicense for payment, or otherwise charge for
    the Software, a modified version, or access to its functionality;
(b) incorporate, embed, link, bundle, or white-label the Software or a
    substantial portion of its implementation in a product, application, SDK,
    device, appliance, or service that is sold, licensed for a fee, or otherwise
    supplied to third parties for commercial consideration;
(c) operate the Software for third parties as a paid, subscription-supported,
    advertising-supported, or other commercially monetized hosted service,
    API, processing endpoint, or self-service measurement or inspection tool;
(d) avoid these restrictions by listing the Software as free while charging
    for a required companion product, access plan, credits, or bundle through
    which the Software is supplied; or
(e) remove notices or misrepresent ownership to facilitate any prohibited use.

Use of Outputs in an ordinary paid business service under section 2 remains
permitted. Merely relaying customer uploads through the Software and returning
automatically generated results as a commercial processing service is an offer
of its functionality and requires a separate license, even if customers never
receive a copy of the program.

5. Outputs and user data

The Licensor claims no ownership of your input data or Outputs merely because
you use the Software. You may keep, share, publish, sell, or use Outputs in your
work, subject to rights in the underlying material and applicable law. These
permissions do not authorize distributing the Software itself as an Output or
operating a prohibited hosted service.

6. Licensor rights and Diamond integration

The Licensor retains rights not expressly granted and may use, integrate,
distribute, or license the Software under other terms, including as part of
Diamond or through an authorized commercial partner. The restrictions on
recipients do not restrict the Licensor's exercise of its own rights. Mention
of Diamond does not identify the Licensor or grant an unrelated party authority
to commercialize the Software.

7. Third-party materials, patents, and branding

Third-party code, libraries, platform SDKs, models, and other materials remain
governed by their own licenses. These terms do not replace, restrict, or expand
permissions granted directly by those licenses. Preserve required third-party
notices. No rights are granted in third-party patents or trademarks.

To the extent necessary to exercise the permitted uses of the unmodified
Software, the Licensor grants a royalty-free license under patent claims it
controls that would necessarily be infringed by those uses. This narrow grant
does not extend to prohibited commercialization, unrelated combinations, or
new claims infringed only by your modifications. It does not represent that
the Software is free of third-party patent claims.

You may describe the Software accurately and retain its required notices. No
right is granted to use the Licensor's branding to imply endorsement of a
modified version, your business, or an unauthorized product.

8. Duration, breach, and prior grants

These permissions continue for the applicable copyright term while you comply
with the license. On written notice of a breach, you must stop the violating
activity and correct it within 30 days. If you do not, these permissions end.
Termination does not authorize continued prohibited distribution or resolve
liability for an earlier breach. A separate written agreement may specify
different remedies, subject to applicable law.

Changing the terms for a later release does not rewrite an existing permission
for an earlier copy. This license does not revoke any valid rights already
granted to you under a different license. It also does not restrict independent
implementation of unprotected ideas, methods, or facts.

9. Warranty and liability

To the extent permitted by applicable law, the Software is provided without
promises about accuracy, fitness for a purpose, availability, or freedom from
defects. Measurement and inspection outputs require validation for their
intended use. The Licensor is not responsible for losses arising from use of
the Software to the extent applicable law permits that exclusion. Nothing in
these terms excludes a right or liability that cannot lawfully be excluded.

10. Interpretation and separate agreements

An unenforceable provision is limited to the extent necessary while the
remaining provisions continue to apply. A separately signed license may grant
additional rights to its named parties. No such additional permission arises
merely because the Software or source is available at no charge.

This is an original proposed software license. It is not an OSI-approved open
source license and is not a Creative Commons or PolyForm license. The release
owner should obtain legal review of ownership, acceptance, patent scope,
distribution channels, and jurisdiction-specific requirements before adoption.
