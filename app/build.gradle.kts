import java.net.URI

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.example.assetcapturerig"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.assetcapturerig"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "2.2"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    androidResources {
        noCompress += listOf("task", "tflite")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    // CameraX
    val cameraxVersion = "1.4.2"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")
    implementation("androidx.camera:camera-mlkit-vision:$cameraxVersion")

    // Bundled On-Device ML Kit Object Detection & Tracking
    implementation("com.google.mlkit:object-detection:17.0.2")

    // MediaPipe Tasks Vision (On-Device Hand Landmarker)
    implementation("com.google.mediapipe:tasks-vision:0.10.29")

    // Modal Batch Upload Client
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}

// Automatically fetches the official MediaPipe Hand Landmarker model during build if absent
val downloadHandLandmarkerModel by tasks.registering {
    val modelFile = layout.projectDirectory.file("src/main/assets/hand_landmarker.task").asFile
    outputs.file(modelFile)
    doLast {
        if (!modelFile.exists() || modelFile.length() < 100_000L) {
            modelFile.parentFile.mkdirs()
            val modelUrl = URI(
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            ).toURL()
            modelUrl.openStream().use { input ->
                modelFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }
    }
}

tasks.matching { it.name == "preBuild" }.configureEach {
    dependsOn(downloadHandLandmarkerModel)
}
