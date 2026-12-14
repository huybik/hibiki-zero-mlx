plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

// ONNX Runtime with its QNN execution provider runs the graphs on the Snapdragon NPU. The engine
// (C++) links against its library and headers, unpacked here from the same AAR the app packages.
val ortVersion = "1.29.0"
val ort = configurations.create("ort")
val ortDir = layout.buildDirectory.dir("ort")
val extractOrt = tasks.register<Copy>("extractOrt") {
    from(ort.elements.map { files -> files.map { zipTree(it.asFile) } }) {
        include("headers/**", "jni/arm64-v8a/libonnxruntime.so")
    }
    into(ortDir)
}

android {
    namespace = "com.huybik.speechlive"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "com.huybik.speechlive"
        minSdk = 31  // Build.SOC_MODEL, and the NPU through <uses-native-library>
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_static", "-DORT_DIR=${ortDir.get().asFile}")
            }
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging {
        jniLibs {
            // The NPU loads libQnnHtpV<arch>Skel.so from a real file, so the libraries must be extracted.
            useLegacyPackaging = true
            // Context binaries need no graph preparation (HtpPrepare), and the app uses only the HTP
            // backend of V69 (8 Gen 1) and newer, and ONNX Runtime's C API.
            excludes += listOf(
                "**/libQnnHtpPrepare.so", "**/libQnnGpu.so", "**/libQnnDsp*.so",
                "**/libQnnHtpV68*.so", "**/libonnxruntime4j_jni.so",
            )
        }
    }
}

tasks.matching { it.name.startsWith("configureCMake") || it.name.startsWith("buildCMake") }
    .configureEach { dependsOn(extractOrt) }

dependencies {
    ort("com.microsoft.onnxruntime:onnxruntime-android-qnn:$ortVersion@aar")
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:$ortVersion")
    // The QNN runtime the graphs were compiled for (QAIRT 2.50), over the older one ORT names.
    implementation("com.qualcomm.qti:qnn-runtime:2.50.0")

    implementation(platform("androidx.compose:compose-bom:2026.12.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.1")
}
