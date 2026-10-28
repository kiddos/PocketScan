plugins {
    alias(libs.plugins.android.application)
}

val natives: Configuration by configurations.creating

android {
    namespace = "app.kiddos.pocketscan"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "app.kiddos.pocketscan"
        minSdk = 30
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        externalNativeBuild {
            cmake {
                cppFlags("-std=c++20 -O3 -ffast-math -fno-finite-math-only -fopenmp")
                arguments("-DANDROID_STL=c++_shared")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildFeatures {
        viewBinding = true
    }
    androidResources {
        noCompress += listOf("tflite", "onnx")
    }
}

val extractNativeDependencies by tasks.registering {
    val arcoreOutDir = layout.projectDirectory.dir("src/main/cpp/third_party/arcore")
    val litertOutDir = layout.projectDirectory.dir("src/main/cpp/third_party/litert")
    inputs.files(natives)
    outputs.dirs(arcoreOutDir, litertOutDir)

    doLast {
        natives.resolvedConfiguration.resolvedArtifacts.forEach { artifact ->
            val name = artifact.name
            val file = artifact.file
            when {
                name == "core" -> {
                    copy {
                        from(zipTree(file))
                        into(arcoreOutDir)
                        include("jni/arm64-v8a/*.so", "jni/x86_64/*.so")
                    }
                }
                name.startsWith("litert") -> {
                    copy {
                        from(zipTree(file))
                        into(litertOutDir)
                        include("jni/arm64-v8a/*.so", "jni/x86_64/*.so", "headers/**")
                    }
                }
            }
        }

        val litertDir = litertOutDir.asFile
        val headersTflite = File(litertDir, "headers/tflite")
        if (headersTflite.exists()) {
            copy {
                from(headersTflite)
                into(File(litertDir, "include/tflite"))
            }
            copy {
                from(headersTflite)
                into(File(litertDir, "include/tensorflow/lite"))
            }
        }
        val headersOrgTf = File(litertDir, "headers/external/org_tensorflow/tensorflow")
        if (headersOrgTf.exists()) {
            copy {
                from(headersOrgTf)
                into(File(litertDir, "include/tensorflow"))
            }
        }

        listOf("arm64-v8a", "x86_64").forEach { abi ->
            val abiDir = File(litertDir, "jni/$abi")
            val tfliteJni = File(abiDir, "libtensorflowlite_jni.so")
            val tfliteC = File(abiDir, "libtensorflowlite_c.so")
            if (tfliteJni.exists() && !tfliteC.exists()) {
                tfliteJni.copyTo(tfliteC, overwrite = true)
            }
            val gpuJni = File(abiDir, "libtensorflowlite_gpu_jni.so")
            val gpuDelegate = File(abiDir, "libtensorflowlite_gpu_delegate.so")
            if (gpuJni.exists() && !gpuDelegate.exists()) {
                gpuJni.copyTo(gpuDelegate, overwrite = true)
            }
        }
    }
}

tasks.named("preBuild") {
    dependsOn(extractNativeDependencies)
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.fragment.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.arcore)
    implementation(libs.litert)
    implementation(libs.litert.gpu)
    implementation(libs.sceneview)

    natives(libs.arcore)
    natives(libs.litert)
    natives(libs.litert.gpu)

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}
