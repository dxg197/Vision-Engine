plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }

android {
    namespace = "com.generativegeniuses.photomeasure"
    compileSdk = 36
    ndkVersion = "30.0.16248370"
    defaultConfig {
        applicationId = "com.generativegeniuses.photomeasure"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.2.0"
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
    buildTypes {
        getByName("release") { isMinifyEnabled = false }
    }
}

dependencies {
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("com.google.ar:core:1.48.0")
}
