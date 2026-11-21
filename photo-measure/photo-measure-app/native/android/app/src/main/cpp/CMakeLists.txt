cmake_minimum_required(VERSION 3.22.1)
project(pm_jni C)

# photo-measure-core is a prebuilt Rust static library. Default location is the
# repository's core/dist output; override with -DPM_CORE_DIR=/path/to/core.
set(PM_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../../core" CACHE PATH "photo-measure core directory")
get_filename_component(PM_CORE_DIR "${PM_CORE_DIR}" ABSOLUTE)
set(PM_CORE_LIB "${PM_CORE_DIR}/dist/android/${ANDROID_ABI}/libphoto_measure_core.a")
set(PM_CORE_INCLUDE "${PM_CORE_DIR}/include")

if(NOT EXISTS "${PM_CORE_LIB}")
    message(FATAL_ERROR
        "photo-measure-core static library not found for ABI ${ANDROID_ABI}:\n  ${PM_CORE_LIB}\n"
        "Build it with:  ${PM_CORE_DIR}/scripts/build_mobile.sh android\n"
        "(requires rustup target aarch64-linux-android), or pass -DPM_CORE_DIR=<core directory>.")
endif()
if(NOT EXISTS "${PM_CORE_INCLUDE}/photo_measure_core.h")
    message(FATAL_ERROR "photo_measure_core.h not found in ${PM_CORE_INCLUDE}")
endif()

add_library(photo_measure_core STATIC IMPORTED)
set_target_properties(photo_measure_core PROPERTIES
    IMPORTED_LOCATION "${PM_CORE_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${PM_CORE_INCLUDE}")

add_library(pm_jni SHARED pm_jni.c)
target_compile_options(pm_jni PRIVATE -Wall -Wextra -Werror=implicit-function-declaration)
# Keep only what the JNI entry points reach from the large Rust archive.
target_link_options(pm_jni PRIVATE -Wl,--gc-sections -Wl,--as-needed)
target_link_libraries(pm_jni PRIVATE photo_measure_core log dl m)
