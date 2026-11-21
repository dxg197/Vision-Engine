# Dependencies and distribution notes

This file identifies dependencies declared by the source handoff. It is not a license grant for the owner's application and is not a complete notice bundle for a future compiled release. The proposed Free Personal and Internal Business Use terms are in LICENSE-DRAFT.txt and LICENSING_POLICY.md. The actual rights holder must adopt the final terms before public release and preserve the resolved build dependencies' own terms and notice requirements.

## Bundled application code and assets

The web interface, measurement geometry, adapters, scripts, SVG assets, native bridge code, and camera renderer are newly authored application source in this handoff. No third-party JavaScript library, CDN bundle, SDK sample source, pretrained model, photograph collection, or font package is bundled. There is no npm dependency installation for the web app or shared geometry.

The synchronized native `www` directories are copies of this package's `web/` directory, not additional third-party packages.

## Declared native dependencies

| Component | Declaration in this package | Distribution responsibility |
|---|---|---|
| Apple platform frameworks | ARKit, SceneKit, WebKit, AVFoundation, and platform UI/Foundation APIs; see [iOS project specification](native/ios/project.yml). | Supplied through Apple's SDK/platform. Follow the applicable SDK and distribution terms when building/releasing. Framework binaries are not bundled in this source handoff. |
| AndroidX WebKit | `androidx.webkit:webkit:1.12.1`; see [Android app build file](native/android/app/build.gradle.kts). | Resolved by Gradle. Review the resolved artifact and its transitive dependencies for required licenses/notices in a compiled release. |
| Google ARCore | `com.google.ar:core:1.48.0`; same build file. | Resolved by Gradle; platform support also depends on Google Play Services for AR. Review the applicable SDK/service terms and release requirements. No ARCore binaries are included here. |
| Android Gradle Plugin | `8.13.2`; see [Android root build file](native/android/build.gradle.kts). | Build-time dependency. |
| Kotlin Android plugin | `2.1.20`; same build file. | Build-time dependency; resolved runtime/transitive artifacts must also be reviewed for release. |

These versions describe this handoff's declared pins. They are not assertions that the pins are the newest available versions. A native build has not been completed here, so a final resolved dependency inventory has not been produced.

## Developer tools

Node.js, Python, JDK, Gradle, Android SDK/Studio, Xcode, and XcodeGen are developer-installed tools. Their binaries, license grants, credentials, and signing material are not included in this package. The [iOS](native/ios/README.md) and [Android](native/android/README.md) guides specify the required toolchains.

## Diamond and Vision Engine references

The integration document links to inspected private repository files and identifies their revisions. Source from those repositories is not copied into this handoff. The existing vendored Vision Engine in Diamond Desktop has its own provenance and release process; this package's developer examples do not redistribute that engine or alter its terms.

Before distributing a compiled app, generate a dependency/notice inventory from the actual successful build, include the required notices, and apply the adopted application license and branding. The proposed application policy does not restrict rights granted directly by third-party licenses.
