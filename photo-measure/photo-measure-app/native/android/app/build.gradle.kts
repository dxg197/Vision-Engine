import java.util.Properties

plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }

// Play upload key: kept outside the repo. Override the location with -PphotoMeasureSigning=<file>.
val signingFile = file((findProperty("photoMeasureSigning") as String?) ?: "${System.getProperty("user.home")}/.android-keys/photomeasure-upload.properties")
val uploadSigning = Properties().apply { if (signingFile.isFile) signingFile.inputStream().use { load(it) } }

android {
    namespace = "com.generativegeniuses.photomeasure"
    compileSdk = 36
    ndkVersion = "30.0.16248370"
    defaultConfig {
        applicationId = "com.generativegeniuses.photomeasure"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        // photo-measure-core is built for arm64 only (core/scripts/build_mobile.sh android).
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=none") } }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    signingConfigs {
        if (uploadSigning.getProperty("storeFile") != null) create("upload") {
            storeFile = signingFile.parentFile.resolve(uploadSigning.getProperty("storeFile"))   // relative paths: next to the properties file
            storePassword = uploadSigning.getProperty("storePassword")
            keyAlias = uploadSigning.getProperty("keyAlias")
            keyPassword = uploadSigning.getProperty("keyPassword")
        }
    }
    buildTypes {
        getByName("release") {
            isMinifyEnabled = false
            // Unsigned when the upload key is absent (e.g. on another machine).
            signingConfigs.findByName("upload")?.let { signingConfig = it }
        }
    }
}

dependencies {
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("com.google.ar:core:1.48.0")
}
