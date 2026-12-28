# av1gpu builds an AV1 still-image encoder with CUDA or HIP, or the CPU libraries and tests.
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV1GPU_BACKEND=CUDA
#   cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV1GPU_BACKEND=HIP
#   cmake -S . -B build-cpu -G Ninja -DAV1GPU_BACKEND=CPU
#
# Set CMAKE_CUDA_ARCHITECTURES or CMAKE_HIP_ARCHITECTURES to target a specific GPU.
# CPU builds provide the bitstream writer, AVIF muxer and decoder tests without a GPU toolkit.
# On Windows, tools/windows/build.ps1 builds CUDA with MSVC and vcpkg image libraries.
# For HIP with AMD Clang in a Visual Studio developer shell, see docs/GPU_BACKENDS.md.
cmake_minimum_required(VERSION 3.24)
project(av1gpu VERSION 0.14.0 LANGUAGES C CXX)

set(AV1GPU_BACKEND "CUDA" CACHE STRING "Build backend (CPU, CUDA or HIP)")
set_property(CACHE AV1GPU_BACKEND PROPERTY STRINGS CPU CUDA HIP)
string(TOUPPER "${AV1GPU_BACKEND}" _av1gpu_backend)
if(_av1gpu_backend STREQUAL "HIP")
  set(host_suffix "_hip")
elseif(_av1gpu_backend MATCHES "^(CPU|CUDA)$")
  set(host_suffix "")
else()
  message(FATAL_ERROR "AV1GPU_BACKEND must be CPU, CUDA or HIP")
endif()
# Accept existing presets and build caches that disable the selected GPU backend.
if(DEFINED AV1GPU_${_av1gpu_backend} AND NOT AV1GPU_${_av1gpu_backend})
  set(_av1gpu_backend CPU)
endif()
if(WIN32)
  # the tests use POSIX file APIs and run dav1d / aomdec; on Windows only the encoder is built
  option(AV1GPU_TESTS "Build the tests" OFF)
else()
  option(AV1GPU_TESTS "Build the tests" ON)
endif()
option(AV1GPU_STATIC_DEPS "Use static image libraries where available" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
  add_link_options("LINKER:/STACK:8388608")
else()
  set(AV1GPU_CXX_WARNINGS -Wall -Wno-missing-braces -Wno-unused-function)
endif()
if(WIN32)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------------------------------
# av1core: decision record -> AV1 bitstream (CPU writer), AVIF muxer, shared DSP headers
add_library(av1core STATIC av1core/src/encoder.cpp av1core/src/avif.cpp)
target_include_directories(av1core PUBLIC av1core/include av1core/src)
if(_av1gpu_backend STREQUAL "HIP")
  target_compile_definitions(av1core PUBLIC AV1GPU_USE_HIP=1)
endif()
if(NOT MSVC)
  target_compile_options(av1core PRIVATE -Wall -Wno-missing-braces -Wno-unused-variable -Wno-unused-function)
endif()

if(AV1GPU_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)
  add_executable(hip_lifetime_test tests/hip_lifetime_test.cpp)
  add_test(NAME hip_lifetime COMMAND hip_lifetime_test)
  add_executable(hip_pool_test tests/hip_pool_test.cpp)
  target_link_libraries(hip_pool_test PRIVATE Threads::Threads)
  add_test(NAME hip_pool COMMAND hip_pool_test)
  add_executable(entropy_queue_test tests/entropy_queue_test.cpp)
  target_link_libraries(entropy_queue_test PRIVATE Threads::Threads)
  add_test(NAME entropy_queue COMMAND entropy_queue_test)
  set_tests_properties(entropy_queue PROPERTIES TIMEOUT 60)
  # random legal decision records -> av1core -> dav1d + aomdec must reproduce the reconstruction exactly
  add_executable(av1g_fuzz tests/fuzz${host_suffix}.cpp)
  target_link_libraries(av1g_fuzz av1core)
  add_test(NAME fuzz_dav1d_aomdec COMMAND av1g_fuzz --seed 1 --count 200 --quiet)
  # lossless only: closed-loop records whose reconstruction must equal their random source picture
  add_test(NAME fuzz_lossless COMMAND av1g_fuzz --seed 1000000 --count 120 --lossless 100 --quiet)
  # AVIF with an alpha auxiliary image: box layout (libavif 1.4's), item payloads decoded by dav1d + aomdec
  add_executable(avif_alpha_test tests/avif_alpha_test.cpp)
  target_link_libraries(avif_alpha_test av1core)
  add_test(NAME avif_alpha COMMAND avif_alpha_test)
endif()

if(_av1gpu_backend STREQUAL "CPU")
  return()
endif()

string(TOLOWER "${_av1gpu_backend}" backend_module)
include(cmake/${backend_module}.cmake)
if(AV1GPU_STATIC_DEPS AND NOT WIN32)
  set(CMAKE_FIND_LIBRARY_SUFFIXES .a)
endif()
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
if(WIN32)
  find_package(WebP CONFIG REQUIRED)   # vcpkg's libwebp
  set(AV1GPU_WEBP WebP::webp)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
  set(AV1GPU_WEBP PkgConfig::WEBP)
endif()
find_package(Threads REQUIRED)

# av1core GPU backend: symbolization + entropy coding, deblocking + CDEF.
# av1gpu_configure_backend() applies the default-stream policy in cmake/{cuda,hip}.cmake.
add_library(av1core_gpu STATIC av1core/src/gpu_entropy.${gpu_ext} av1core/src/gpu_postfilter.${gpu_ext})
target_link_libraries(av1core_gpu PUBLIC av1core ${gpu_runtime})
# av1f: libaom tune=iq decisions, variance boost, loop-filter / CDEF strength search
add_library(av1f STATIC av1f/src/varboost.${gpu_ext} av1f/src/lfsearch.${gpu_ext})
target_include_directories(av1f PUBLIC av1f/include)
target_link_libraries(av1f PUBLIC av1core ${gpu_runtime})

# JPEG ingest produces GPU-resident image planes.
add_library(gpujpegingest STATIC ingest/src/jpeg_reader.cpp ingest/src/kernels.${gpu_ext} ingest/src/pipeline.${gpu_ext})
target_include_directories(gpujpegingest PUBLIC ingest/src)
target_link_libraries(gpujpegingest PUBLIC ${gpu_runtime} ${jpeg_accelerator} JPEG::JPEG Threads::Threads ${CMAKE_DL_LIBS}
  $<$<NOT:$<PLATFORM_ID:Windows>>:rt>)
if(_av1gpu_backend STREQUAL "HIP")
  target_compile_definitions(gpujpegingest PUBLIC AV1GPU_USE_HIP=1)
endif()
# wavefront reconstruction, one instantiation (layout x bit depth) per file.  Their compile memory depends on the
# toolkit and the targets: peak RSS per file up to 18.4 GB with CUDA 12.8 (75;120, cicc, 10-bit), 10.4 GB with
# CUDA 13.2 for the default targets (ptxas for sm_100 / sm_120), under 2 GB with CUDA 12.9 / 13.0 or for one older target
# (L4 instance, 2026-10-31).  So with Ninja at most AV1GPU_RECON_JOBS of them compile at once (the rest of the build
# stays parallel).  Default: one per 20 GB of memory available at configure time, 1-4.
# AV1GPU_RECON_OBJECTS=<dir> links k_recon.cu.o, k_recon_444_8.cu.o, ... (.obj with MSVC) from <dir> instead: each
# built separately in this same configuration, as the target CMakeFiles/av1gpu_recon.dir/encoder/src/<file>.cu.o
# (the release workflow compiles the four in parallel jobs)
set(AV1GPU_RECON_SOURCES
  encoder/src/k_recon.${gpu_ext} encoder/src/k_recon_444_8.${gpu_ext} encoder/src/k_recon_420_10.${gpu_ext} encoder/src/k_recon_444_10.${gpu_ext})
set(AV1GPU_RECON_OBJECTS "" CACHE PATH "Directory with the prebuilt k_recon objects (empty: compile them)")
if(AV1GPU_RECON_OBJECTS)
  set(_av1gpu_recon_objects "")
  foreach(_src ${AV1GPU_RECON_SOURCES})
    get_filename_component(_obj ${_src} NAME)
    set(_obj "${AV1GPU_RECON_OBJECTS}/${_obj}${CMAKE_${_av1gpu_backend}_OUTPUT_EXTENSION}")
    if(NOT EXISTS "${_obj}")
      message(FATAL_ERROR "AV1GPU_RECON_OBJECTS: ${_obj} not found")
    endif()
    list(APPEND _av1gpu_recon_objects "${_obj}")
  endforeach()
  message(STATUS "av1gpu: k_recon objects from ${AV1GPU_RECON_OBJECTS}")
else()
  if(NOT DEFINED AV1GPU_RECON_JOBS)
    cmake_host_system_information(RESULT _av1gpu_mem_mib QUERY AVAILABLE_PHYSICAL_MEMORY)
    math(EXPR _av1gpu_recon_jobs "${_av1gpu_mem_mib} / 20480")
    if(_av1gpu_recon_jobs LESS 1)
      set(_av1gpu_recon_jobs 1)
    elseif(_av1gpu_recon_jobs GREATER 4)
      set(_av1gpu_recon_jobs 4)
    endif()
    set(AV1GPU_RECON_JOBS ${_av1gpu_recon_jobs} CACHE STRING "k_recon files compiled at once (up to ~18 GB of memory each)")
    message(STATUS "av1gpu: ${_av1gpu_mem_mib} MiB available, compiling ${AV1GPU_RECON_JOBS} k_recon file(s) at once")
  endif()
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS av1gpu_recon=${AV1GPU_RECON_JOBS})
  add_library(av1gpu_recon OBJECT ${AV1GPU_RECON_SOURCES})
  set_property(TARGET av1gpu_recon PROPERTY JOB_POOL_COMPILE av1gpu_recon)
  target_include_directories(av1gpu_recon PRIVATE encoder/src)
  target_link_libraries(av1gpu_recon PRIVATE av1f av1core_gpu gpujpegingest PNG::PNG ${AV1GPU_WEBP} Threads::Threads)
  set(_av1gpu_recon_objects $<TARGET_OBJECTS:av1gpu_recon>)
endif()

# encoder: analysis, partition DP, wavefront reconstruction, batching
add_library(av1gpu_encoder STATIC
  encoder/src/k_misc.${gpu_ext}
  encoder/src/k_imageops.${gpu_ext}
  encoder/src/k_an_a.${gpu_ext}
  encoder/src/k_an_b.${gpu_ext}
  encoder/src/k_an_c.${gpu_ext}
  encoder/src/k_an_d.${gpu_ext}
  encoder/src/k_an_x.${gpu_ext}
  encoder/src/k_an_uv.${gpu_ext}
  ${_av1gpu_recon_objects}
  encoder/src/k_recon_order.${gpu_ext}
  encoder/src/k_leafprep.${gpu_ext}
  encoder/src/k_lossless.${gpu_ext}
  encoder/src/k_pal.${gpu_ext}
  encoder/src/pipeline${host_suffix}.cpp
  encoder/src/imageio.cpp
  encoder/src/imageops${host_suffix}.cpp
  encoder/src/entropy_gpu${host_suffix}.cpp
  encoder/src/entropy_dev.${gpu_ext}
  encoder/src/batch${host_suffix}.cpp)
target_include_directories(av1gpu_encoder PUBLIC encoder/src)
target_compile_options(av1gpu_encoder PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:${AV1GPU_CXX_WARNINGS}>")
target_link_libraries(av1gpu_encoder PUBLIC av1f av1core_gpu gpujpegingest PNG::PNG ${AV1GPU_WEBP} Threads::Threads)

add_executable(av1gpu encoder/apps/av1gpu${host_suffix}.cpp)
target_link_libraries(av1gpu PRIVATE av1gpu_encoder)
if(WIN32)
  target_sources(av1gpu PRIVATE encoder/apps/av1gpu.manifest)
  target_link_libraries(av1gpu PRIVATE winmm)
endif()
av1gpu_configure_backend()
install(TARGETS av1gpu RUNTIME DESTINATION bin)

if(AV1GPU_TESTS)
  include(cmake/gpu-tests.cmake)
endif()
