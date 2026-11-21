plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }

android {
    namespace = "com.generativegeniuses.photomeasure"
    compileSdk = 36
    defaultConfig {
        applicationId = "com.generativegeniuses.photomeasure"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.2.0"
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
