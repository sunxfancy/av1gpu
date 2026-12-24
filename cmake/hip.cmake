# Default AMD GPU targets (RDNA2/3/4 and CDNA2/3).  Building for one architecture is much faster:
# -DCMAKE_HIP_ARCHITECTURES=native (or e.g. gfx1100, gfx942).
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(AV1GPU_HIP_DEFAULT_ARCHS ON)
endif()

add_compile_definitions(AV1GPU_USE_HIP=1)
if(WIN32)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

option(AV1GPU_HIP "Build the ROCm/HIP encoder" ON)
if(WIN32)
  # the tests use POSIX file APIs and run dav1d / aomdec; on Windows only the encoder is built
  option(AV1GPU_TESTS "Build the tests" OFF)
else()
  option(AV1GPU_TESTS "Build the tests" ON)
endif()
# release binaries: libjpeg, libpng, zlib and libwebp linked statically where available
option(AV1GPU_STATIC_DEPS "Link the image libraries statically" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(MSVC)
  # static C++ runtime (as vcpkg's x64-windows-static), UTF-8 sources; M_PI; no min / max macros
  # from windows.h; POSIX names without warnings
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
  set(CMAKE_CXX_FLAGS_RELEASE "/O2")
  # 8 MB thread stacks as on Linux (std::thread takes the executable's default, 1 MB unless set)
  add_link_options("LINKER:/STACK:8388608")
  set(AV1GPU_CXX_WARNINGS "")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -g")
  set(AV1GPU_CXX_WARNINGS -Wall -Wno-missing-braces -Wno-unused-function)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------------------------------
# av1core: decision record -> AV1 bitstream (CPU writer), AVIF muxer, shared DSP headers
add_library(av1core STATIC av1core/src/encoder.cpp av1core/src/avif.cpp)
target_include_directories(av1core PUBLIC av1core/include av1core/src)
if(NOT MSVC)
  target_compile_options(av1core PRIVATE -Wall -Wno-missing-braces -Wno-unused-variable -Wno-unused-function)
endif()

if(AV1GPU_TESTS)
  enable_testing()
  # random legal decision records -> av1core -> dav1d + aomdec must reproduce the reconstruction exactly
  add_executable(av1g_fuzz tests/fuzz_hip.cpp)
  target_link_libraries(av1g_fuzz av1core)
  add_test(NAME fuzz_dav1d_aomdec COMMAND av1g_fuzz --seed 1 --count 200 --quiet)
  # lossless only: closed-loop records whose reconstruction must equal their random source picture
  add_test(NAME fuzz_lossless COMMAND av1g_fuzz --seed 1000000 --count 120 --lossless 100 --quiet)
  # AVIF with an alpha auxiliary image: box layout (libavif 1.4's), item payloads decoded by dav1d + aomdec
  add_executable(avif_alpha_test tests/avif_alpha_test.cpp)
  target_link_libraries(avif_alpha_test av1core)
  add_test(NAME avif_alpha COMMAND avif_alpha_test)
endif()

if(NOT AV1GPU_HIP)
  return()
endif()

# ---------------------------------------------------------------------------------------------------
if(DEFINED ENV{ROCM_PATH})
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
endif()
list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")

if(AV1GPU_HIP_DEFAULT_ARCHS)
  set(CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1100;gfx1101;gfx1102;gfx90a;gfx942")
endif()

enable_language(HIP)
if(AV1GPU_HIP_DEFAULT_ARCHS AND CMAKE_HIP_COMPILER_VERSION VERSION_GREATER_EQUAL 19)
  list(APPEND CMAKE_HIP_ARCHITECTURES gfx1200 gfx1201)
endif()
find_package(hip CONFIG REQUIRED)
find_package(hipcub CONFIG REQUIRED)
message(STATUS "HIP ${hip_VERSION} (${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION}), architectures: ${CMAKE_HIP_ARCHITECTURES}")
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_FLAGS_RELEASE "-O3 -DNDEBUG")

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

# av1core GPU backend: symbolization + entropy coding, deblocking + CDEF
add_library(av1core_gpu STATIC av1core/src/gpu_entropy.hip av1core/src/gpu_postfilter.hip)
target_link_libraries(av1core_gpu PUBLIC av1core hip::host PRIVATE hip::hipcub)
# Keep stream 0 consistent with the callers that allocate and fill the device records.

# av1f: libaom tune=iq decisions, variance boost, loop-filter / CDEF strength search
add_library(av1f STATIC av1f/src/varboost.hip av1f/src/lfsearch.hip)
target_include_directories(av1f PUBLIC av1f/include)
target_link_libraries(av1f PUBLIC av1core hip::host)

# ingest: JPEG -> GPU-resident 4:2:0/4:4:4 planes (optional AMD rocJPEG hardware decode + CPU libjpeg-turbo/GPU IDCT fallback)
option(AV1GPU_ROCJPEG "Enable optional AMD rocJPEG hardware JPEG decode in ingest" ON)
add_library(gpujpegingest STATIC ingest/src/jpeg_reader.cpp ingest/src/kernels.hip ingest/src/pipeline.hip)
target_include_directories(gpujpegingest PUBLIC ingest/src)
target_link_libraries(gpujpegingest PUBLIC hip::host JPEG::JPEG Threads::Threads ${CMAKE_DL_LIBS}
  $<$<NOT:$<PLATFORM_ID:Windows>>:rt>)
if(AV1GPU_ROCJPEG)
  find_package(rocjpeg CONFIG QUIET)
  if(rocjpeg_FOUND)
    target_link_libraries(gpujpegingest PRIVATE rocjpeg::rocjpeg)
    if(rocjpeg_INCLUDE_DIR)
      target_include_directories(gpujpegingest PRIVATE ${rocjpeg_INCLUDE_DIR})
    endif()
    target_compile_definitions(gpujpegingest PRIVATE AV1GPU_HAVE_ROCJPEG=1)
    message(STATUS "av1gpu: rocJPEG ${rocjpeg_VERSION} enabled for hardware JPEG ingest")
  else()
    message(STATUS "av1gpu: rocJPEG not found; ingest uses CPU libjpeg-turbo + GPU IDCT")
  endif()
endif()

# wavefront reconstruction, one instantiation (layout x bit depth) per file.  With Ninja at most
# AV1GPU_RECON_JOBS of them compile at once (the rest of the build stays parallel).
# Default: one per 20 GB of memory available at configure time, 1-4.
# AV1GPU_RECON_OBJECTS=<dir> links k_recon.hip.o, k_recon_444_8.hip.o, ... (.obj with MSVC) from <dir> instead.
set(AV1GPU_RECON_SOURCES
  encoder/src/k_recon.hip encoder/src/k_recon_444_8.hip encoder/src/k_recon_420_10.hip encoder/src/k_recon_444_10.hip)
set(AV1GPU_RECON_OBJECTS "" CACHE PATH "Directory with the prebuilt k_recon objects (empty: compile them)")
if(AV1GPU_RECON_OBJECTS)
  set(_av1gpu_recon_objects "")
  foreach(_src ${AV1GPU_RECON_SOURCES})
    get_filename_component(_obj ${_src} NAME)
    set(_obj "${AV1GPU_RECON_OBJECTS}/${_obj}${CMAKE_HIP_OUTPUT_EXTENSION}")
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
    set(AV1GPU_RECON_JOBS ${_av1gpu_recon_jobs} CACHE STRING "k_recon files compiled at once")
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
  encoder/src/k_misc.hip encoder/src/k_imageops.hip encoder/src/k_an_a.hip encoder/src/k_an_b.hip encoder/src/k_an_c.hip encoder/src/k_an_d.hip
  encoder/src/k_an_x.hip
  encoder/src/k_an_uv.hip ${_av1gpu_recon_objects} encoder/src/k_recon_order.hip encoder/src/k_leafprep.hip encoder/src/k_lossless.hip encoder/src/k_pal.hip encoder/src/pipeline_hip.cpp
  encoder/src/imageio.cpp encoder/src/imageops_hip.cpp encoder/src/entropy_gpu_hip.cpp encoder/src/entropy_dev.hip encoder/src/batch_hip.cpp)
target_include_directories(av1gpu_encoder PUBLIC encoder/src)
target_compile_options(av1gpu_encoder PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:${AV1GPU_CXX_WARNINGS}>")
target_link_libraries(av1gpu_encoder PUBLIC av1f av1core_gpu gpujpegingest PNG::PNG ${AV1GPU_WEBP} Threads::Threads)

if(WIN32)
  # the manifest makes the narrow (char) Windows APIs use UTF-8, so non-ASCII file names work (Windows 10 1903+)
  add_executable(av1gpu encoder/apps/av1gpu_hip.cpp encoder/apps/av1gpu.manifest)
  target_link_libraries(av1gpu winmm)
else()
  add_executable(av1gpu encoder/apps/av1gpu_hip.cpp)
endif()
target_link_libraries(av1gpu av1gpu_encoder)
install(TARGETS av1gpu RUNTIME DESTINATION bin)

if(AV1GPU_TESTS)
  foreach(t gpu_fuzz_test gpu_postfilter_test)
    add_executable(${t} tests/${t}.hip)
    target_link_libraries(${t} av1core_gpu)
  endforeach()
  add_executable(gpu_dsp_test tests/gpu_dsp_test.hip)
  target_link_libraries(gpu_dsp_test av1core hip::host)
  add_executable(varboost_test tests/varboost_test.hip)
  target_link_libraries(varboost_test av1f)
  # k_recon's rc_eval (whole warp and half-warp) against warp_eval_rt, which it replaced: levels, eob, D and R bit
  # for bit, all tx sizes and types, QM on / off, 8 and 10 bits
  add_executable(rc_eval_drift_test tests/rc_eval_drift_test.hip)
  target_link_libraries(rc_eval_drift_test av1gpu_encoder)
  add_test(NAME rc_eval_drift COMMAND rc_eval_drift_test)
  # gray JPEGs tagged 1x1 / 2x2 / 2x1 / 1x2 (jpeg_gray_sampling_test.py) and, with --ycbcr, 3-component JPEGs with
  # unusual sampling factors (jpeg_inverted_sampling_test.py), with libjpeg-turbo's decode of them
  add_executable(jpeg_gray_gen tests/jpeg_gray_gen.cpp)
  target_link_libraries(jpeg_gray_gen JPEG::JPEG)
  # decoder identity on tests/gate_images (dav1d + aomdec): cfl_edge_211x149.png gets CfL blocks with a split
  # luma tx on the bottom frame edge (CfL MaxLumaW/H); AB-only partitions make --preset slow reach them
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    # options of the decoder-gate tests below (each runs once more with GP_POISON, after them)
    set(AV1G_GATE_cfl_edge --preset slow --small-preset none --partN 0xF0)
    set(AV1G_GATE_crop_resize --crop 171x120+19+13 --max-size 97x97 --small-preset none)
    set(AV1G_GATE_trim --trim --fuzz 5% --trim-margin 3 --small-preset none)
    set(AV1G_GATE_imageops --resize 173% --level 5%,90%,1.3 --grayscale Rec709Luma --small-preset none)
    set(AV1G_GATE_specks_tone --trim --fuzz 5% --trim-specks 2 --brightness-contrast 5x10 --sigmoidal-contrast 4x45%
        --modulate 105,110,95 --small-preset none)
    add_test(NAME gate_cfl_edge COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_cfl_edge})
    add_test(NAME maxpart_flat_pruning COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/maxpart_test.py
             --bin $<TARGET_FILE:av1gpu>)
    add_test(NAME gate_shortlist COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- --uv-shortlist 3 --tx-shortlist 4 --small-preset none)
    add_test(NAME gate_shortlist_444_10 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120 --expect-format 444
             --expect-depth 10 -- --uv-shortlist 3 --tx-shortlist 4 --yuv 444 --depth 10 --small-preset none)
    add_test(NAME shortlist COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/shortlist_test.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images)
    add_test(NAME batch_skip_unreadable COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/batch_skip_test.py
             --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
    add_test(NAME crop_resize COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/crop_resize_test.py
             --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
    add_test(NAME gate_crop_resize COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_crop_resize})
    add_test(NAME trim COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/trim_test.py --bin $<TARGET_FILE:av1gpu>)
    add_test(NAME gate_trim COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_trim})
    add_test(NAME imageops COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/imageops_test.py
             --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
    add_test(NAME gate_imageops COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_imageops})
    add_test(NAME trim_specks COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/trim_specks_test.py --bin $<TARGET_FILE:av1gpu>)
    add_test(NAME identify_chroma COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/identify_chroma_test.py
             --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
    add_test(NAME tone_extra COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tone_extra_test.py --bin $<TARGET_FILE:av1gpu>)
    add_test(NAME gate_specks_tone COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_specks_tone})
    foreach(g cfl_edge crop_resize trim imageops specks_tone)
      add_test(NAME gate_${g}_poison COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
               --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
               -- ${AV1G_GATE_${g}})
      set_tests_properties(gate_${g}_poison PROPERTIES ENVIRONMENT GP_POISON=120)
    endforeach()
    add_test(NAME imageops_jpeg COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/imageops_jpeg_test.py
             --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
    add_test(NAME help_lists_options COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/help_test.py
             --bin $<TARGET_FILE:av1gpu> --source ${PROJECT_SOURCE_DIR}/encoder/apps/av1gpu_hip.cpp)
    add_test(NAME staged_analysis COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/staged_analysis_test.py
             --bin $<TARGET_FILE:av1gpu>)
    add_test(NAME jpeg_gray_sampling COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_gray_sampling_test.py
             --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
    add_test(NAME jpeg_inverted_sampling COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_inverted_sampling_test.py
             --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
    add_test(NAME jpeg_icc_segments COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_icc_test.py
             --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
  endif()
endif()

# Each HIP module owns a separately uploaded set of transform tables.
file(GLOB encoder_hip_sources "${CMAKE_CURRENT_SOURCE_DIR}/encoder/src/*.hip")
foreach(source IN LISTS encoder_hip_sources)
  get_filename_component(module "${source}" NAME_WE)
  set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_DEFINITIONS "GP_TABLE_NAMESPACE=gp_tables_${module}")
endforeach()
