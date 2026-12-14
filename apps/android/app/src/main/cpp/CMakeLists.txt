cmake_minimum_required(VERSION 3.22)
project(speechlive CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ORT_DIR: ONNX Runtime's headers and library, unpacked from its AAR by app/build.gradle.kts.
add_library(engine SHARED jni.cpp)
target_include_directories(engine PRIVATE ${ORT_DIR}/headers)
target_link_libraries(engine PRIVATE ${ORT_DIR}/jni/arm64-v8a/libonnxruntime.so binder_ndk log)
target_compile_options(engine PRIVATE -O3)
