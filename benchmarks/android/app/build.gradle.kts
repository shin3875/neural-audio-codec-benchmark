plugins {
    id("com.android.application")
}

android {
    namespace = "org.codecbench.android"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.codecbench.android"
        minSdk = 30
        targetSdk = 36
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    packaging.jniLibs.useLegacyPackaging = true
    flavorDimensions += "backend"
    productFlavors {
        create("cpu") { dimension = "backend" }
        create("qnn") {
            dimension = "backend"
            applicationIdSuffix = ".qnn"
        }
    }
}

dependencies {
    add("cpuImplementation", "com.microsoft.onnxruntime:onnxruntime-android:1.24.2")
    add("qnnImplementation", "com.microsoft.onnxruntime:onnxruntime-android-qnn:1.24.2")
}
