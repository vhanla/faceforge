cmake_minimum_required(VERSION 3.21)
project(faceforge LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export every public symbol from the shared library on Windows, so the C ABI
# does not need __declspec annotations in the header.
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Hot loops already dispatch to AVX2/FMA at runtime, so packaged binaries stay
# portable and still use the vector paths on capable CPUs. This option is for
# local builds that want the compiler to tune every loop for the build host.
option(FF_NATIVE_BUILD "Optimize for the build machine's CPU" OFF)
if(FF_NATIVE_BUILD)
    if(MSVC)
        # MSVC has no -march=native; AVX2 is the closest portable equivalent.
        add_compile_options(/arch:AVX2)
    else()
        add_compile_options(-march=native -mtune=native)
    endif()
    message(STATUS "FF_NATIVE_BUILD: tuning for the build machine")
endif()

# Pin all artifacts to the build root so the native GUI project (gui-native)
# can find them regardless of the generator (Makefiles/Ninja vs. Visual Studio
# multi-config).
set(_ff_out ${CMAKE_BINARY_DIR})
foreach(_cfg "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY${_cfg} ${_ff_out})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY${_cfg} ${_ff_out})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY${_cfg} ${_ff_out})
endforeach()

set(FF_ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "ONNX Runtime C/C++ SDK root")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
# OpenCV 5 moved estimateAffinePartial2D/invertAffineTransform into the
# "geometry" module; OpenCV 4 still ships them in calib3d.
find_path(FF_OCV_GEOMETRY opencv2/geometry.hpp PATHS ${OpenCV_INCLUDE_DIRS} NO_DEFAULT_PATH)
if(FF_OCV_GEOMETRY)
    find_package(OpenCV REQUIRED COMPONENTS geometry)
else()
    find_package(OpenCV REQUIRED COMPONENTS calib3d)
endif()
find_package(Threads REQUIRED)

message(STATUS "OpenCV ${OpenCV_VERSION}: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "ONNX Runtime: ${FF_ORT_ROOT}")

# On Windows the import library is onnxruntime.lib; on Linux libonnxruntime.so.
set(FF_ORT_LIB onnxruntime)

add_library(faceforge SHARED
    core/src/align.cpp
    core/src/engine.cpp
    core/src/models.cpp
    core/src/ort_session.cpp
    core/src/simd_avx2.cpp
    core/src/video.cpp
)

# The AVX2/FMA kernels live in simd_avx2.cpp because MSVC has no per-function
# target attribute: the ISA is enabled for that file only and every entry point
# is called behind ff::simd::available(), so packaged binaries stay portable and
# GCC/Clang compile the same source instead of an attribute-tagged copy.
if(MSVC)
    set_source_files_properties(core/src/simd_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(core/src/simd_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off")
endif()

# Every float operation in the kernels is explicit; stop the compiler from
# contracting a * b + c into FMA (an explicit _mm256_fmadd_ps is unaffected) so
# the scalar fallbacks in align.cpp stay bit-identical to the vector paths,
# including in FF_NATIVE_BUILD builds that enable FMA for every translation unit.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(core/src/align.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off")
endif()

target_include_directories(faceforge
    PUBLIC  core/include
    PRIVATE core/src "${FF_ORT_ROOT}/include"
)
target_include_directories(faceforge PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_directories(faceforge PRIVATE "${FF_ORT_ROOT}/lib")

if(WIN32)
    target_link_libraries(faceforge PRIVATE
        ${FF_ORT_LIB}
        ${OpenCV_LIBS}
        Threads::Threads
        psapi
    )
else()
    target_link_libraries(faceforge PRIVATE
        ${FF_ORT_LIB}
        ${OpenCV_LIBS}
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
endif()

if(UNIX)
    set_target_properties(faceforge PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib"
        INSTALL_RPATH "$ORIGIN/../third_party/onnxruntime/lib"
    )
endif()

add_executable(ffbench bench/bench_main.cpp)
target_link_libraries(ffbench PRIVATE faceforge ${OpenCV_LIBS})
if(UNIX)
    set_target_properties(ffbench PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# Models-free micro-benchmarks for the CPU fast paths.
add_executable(ffblend bench/blend_main.cpp)
target_link_libraries(ffblend PRIVATE faceforge)
if(UNIX)
    set_target_properties(ffblend PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# Frame delivery: owning copy versus the borrowed view.
add_executable(ffvideo bench/video_main.cpp)
target_link_libraries(ffvideo PRIVATE faceforge)
if(UNIX)
    set_target_properties(ffvideo PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# BGR -> planar float preprocess (detection/recognition blob).
add_executable(ffblob bench/blob_main.cpp)
target_link_libraries(ffblob PRIVATE faceforge ${OpenCV_LIBS})
if(UNIX)
    set_target_properties(ffblob PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# Model output planes -> interleaved BGR (enhancer/upscaler postprocess).
add_executable(ffplanes bench/planes_main.cpp)
target_link_libraries(ffplanes PRIVATE faceforge)
if(UNIX)
    set_target_properties(ffplanes PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# Feathered paste: rectangle-limited versus full-canvas blending.
add_executable(ffpaste bench/paste_main.cpp)
target_link_libraries(ffpaste PRIVATE faceforge ${OpenCV_LIBS})
if(UNIX)
    set_target_properties(ffpaste PROPERTIES
        BUILD_RPATH "${FF_ORT_ROOT}/lib;${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

# On Windows the ONNX Runtime and provider DLLs must sit next to the binaries.
if(WIN32)
    file(GLOB FF_ORT_DLLS "${FF_ORT_ROOT}/lib/*.dll")
    # opencv_world loads its video backends from separate plugin DLLs
    # (opencv_videoio_ffmpeg*.dll / opencv_videoio_msmf*.dll) at runtime, from
    # OpenCV's bin directory next to the world DLL. Without them
    # cv::VideoCapture cannot open any file, so video is dead on Windows. The
    # bin directory is a sibling of the lib directory holding OpenCVConfig
    # (or, for a top-level pack config, under build/x64/vcNN).
    set(FF_OCV_IO_DLLS "")
    foreach(_cand "${OpenCV_DIR}/../bin" "${OpenCV_DIR}/build/x64/vc16/bin"
                  "${OpenCV_DIR}/build/x64/vc17/bin")
        get_filename_component(_abs "${_cand}" ABSOLUTE)
        file(GLOB _hits "${_abs}/opencv_videoio_*.dll")
        # Skip the debug plugins (opencv_videoio_*d.dll): they want the debug CRT
        # and are never loaded by a release build.
        list(FILTER _hits EXCLUDE REGEX "[0-9]d\\.dll$")
        if(_hits)
            set(FF_OCV_IO_DLLS ${_hits})
            break()
        endif()
    endforeach()
    if(NOT FF_OCV_IO_DLLS)
        message(WARNING "opencv_videoio_* plugins not found for OpenCV_DIR="
                        "${OpenCV_DIR}; video decoding will fail at runtime")
    endif()
    foreach(_target faceforge ffbench ffblend ffvideo ffblob ffplanes ffpaste)
        # OpenCV ships as a normal imported target, so this copies its runtime
        # DLL next to the executable as well ($<TARGET_RUNTIME_DLLS> needs 3.21);
        # the videoio plugins and ORT providers join them.
        add_custom_command(TARGET ${_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:${_target}> ${FF_ORT_DLLS} ${FF_OCV_IO_DLLS}
                    "$<TARGET_FILE_DIR:${_target}>"
            COMMAND_EXPAND_LISTS
            VERBATIM)
    endforeach()
endif()

install(TARGETS faceforge ffbench ffblend ffvideo ffblob ffplanes ffpaste
        RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
if(WIN32)
    install(FILES ${FF_ORT_DLLS} ${FF_OCV_IO_DLLS} DESTINATION bin)
endif()
