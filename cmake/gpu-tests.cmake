foreach(t gpu_fuzz_test gpu_postfilter_test)
  add_executable(${t} tests/${t}.${gpu_ext})
  target_link_libraries(${t} av1core_gpu)
endforeach()
add_executable(gpu_dsp_test tests/gpu_dsp_test.${gpu_ext})
target_link_libraries(gpu_dsp_test av1core ${gpu_runtime})
add_executable(varboost_test tests/varboost_test.${gpu_ext})
target_link_libraries(varboost_test av1f)
# k_recon's rc_eval (whole warp and half-warp) against warp_eval_rt, which it replaced: levels, eob, D and R bit
# for bit, all tx sizes and types, QM on / off, 8 and 10 bits
add_executable(rc_eval_drift_test tests/rc_eval_drift_test.${gpu_ext})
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
  # partition options that leave the flat / variance pruning nothing to fall back on (--maxpart 8 / 4, --partN 0 or
  # without NONE, small --prune-area): every leaf of the DP has an analysis record (decoder identity, no k_dp safety
  # net, the same bytes with device allocations filled with 0 and 120); the safety net when made to act
  # (GP_DP_UNCHECKED); options without any partition refused, also for the small-image preset
  add_test(NAME maxpart_flat_pruning COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/maxpart_test.py
           --bin $<TARGET_FILE:av1gpu>)
  # --uv-shortlist / --tx-shortlist (k_leafprep): decoder identity on the gate images, 4:2:0 8-bit and 4:4:4 10-bit;
  # determinism, independence of the batch, --check / --check-entropy, --tx-shortlist 7 = no shortlist
  add_test(NAME gate_shortlist COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
           -- --uv-shortlist 3 --tx-shortlist 4 --small-preset none)
  add_test(NAME gate_shortlist_444_10 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120 --expect-format 444
           --expect-depth 10 -- --uv-shortlist 3 --tx-shortlist 4 --yuv 444 --depth 10 --small-preset none)
  add_test(NAME shortlist COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/shortlist_test.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images)
  # unreadable inputs (a directory, a missing or empty file) are skipped, the rest is encoded
  add_test(NAME batch_skip_unreadable COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/batch_skip_test.py
           --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
  # --crop / --max-size: ImageMagick's geometry, identities, exact lossless crops, alpha-weighted colour, errors and
  # the --batch list options; then decoder identity on cropped + shrunk frames (odd offset, odd output size)
  add_test(NAME crop_resize COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/crop_resize_test.py
           --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
  add_test(NAME gate_crop_resize COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
           -- ${AV1G_GATE_crop_resize})
  # --trim / --fuzz and the trim conditions: boxes (4:2:0 / 4:4:4, 8 / 10-bit, exact with --lossless), ImageMagick's
  # fuzz threshold, identities, margin / limits / lightness / --skip-blank, the order with --crop / --max-size, alpha,
  # errors and a --batch run; then decoder identity on trimmed frames
  add_test(NAME trim COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/trim_test.py --bin $<TARGET_FILE:av1gpu>)
  add_test(NAME gate_trim COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
           -- ${AV1G_GATE_trim})
  # --resize (ImageMagick's geometry, Mitchell when enlarging), --grayscale / --colorspace Gray, --auto-level / --level /
  # --gamma / --negate: sizes, identities, known samples, errors (and ImageMagick's own output when it is installed);
  # then decoder identity on enlarged, grayscaled and tone-mapped frames
  add_test(NAME imageops COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/imageops_test.py
           --bin $<TARGET_FILE:av1gpu> --image ${PROJECT_SOURCE_DIR}/tests/gate_images/cfl_edge_211x149.png)
  add_test(NAME gate_imageops COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
           -- ${AV1G_GATE_imageops})
  # --trim-specks (specks ignored, page numbers and lines kept, every format) and --identify (fields, batch mode, the
  # kept size); --brightness-contrast / --sigmoidal-contrast / --modulate against their formulas and ImageMagick; then
  # decoder identity on frames trimmed past specks and tone-mapped with the three
  add_test(NAME trim_specks COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/trim_specks_test.py --bin $<TARGET_FILE:av1gpu>)
  # --identify-chroma: both fields against the same statistic of the PNGs' pixels and of libjpeg-turbo's decode of JPEGs
  # (nvJPEG and CPU route), gray JPEGs, the percentile's rank, batch = single, nothing else changed
  add_test(NAME identify_chroma COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/identify_chroma_test.py
           --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
  add_test(NAME tone_extra COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tone_extra_test.py --bin $<TARGET_FILE:av1gpu>)
  add_test(NAME gate_specks_tone COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
           --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
           -- ${AV1G_GATE_specks_tone})
  # the same decoder-gate tests with every device allocation filled with 120 (GP_POISON=120): a decision taken from
  # unwritten device memory shows there (v0.12.0's record-less leaves passed the gate on zero-filled memory)
  foreach(g cfl_edge crop_resize trim imageops specks_tone)
    add_test(NAME gate_${g}_poison COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/decoder_gate.py
             --bin $<TARGET_FILE:av1gpu> --images ${PROJECT_SOURCE_DIR}/tests/gate_images --q 60,120
             -- ${AV1G_GATE_${g}})
    set_tests_properties(gate_${g}_poison PROPERTIES ENVIRONMENT GP_POISON=120)
  endforeach()
  # the same operations on JPEGs (the batch path that starts from the ingest): EXIF-turned geometries, the box, blank
  # pages, --negate exact at 4:2:0, the size refusals and their --max-mp hint, one bad list line among good ones
  add_test(NAME imageops_jpeg COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/imageops_jpeg_test.py
           --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
  # --help prints every option the parser takes
  add_test(NAME help_lists_options COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/help_test.py
           --bin $<TARGET_FILE:av1gpu> --source ${PROJECT_SOURCE_DIR}/encoder/apps/av1gpu${host_suffix}.cpp)
  # the staged-analysis switches (--topdown, --prune-41; on in base and turbo): the same bytes with one encoder and the list reversed, their
  # off values = no switches, and decoder identity with both (default and base presets)
  add_test(NAME staged_analysis COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/staged_analysis_test.py
           --bin $<TARGET_FILE:av1gpu>)
  # #44: a gray JPEG's sampling factors (2x2, 2x1, 1x2) do not change its planes, on the nvJPEG and the CPU route
  add_test(NAME jpeg_gray_sampling COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_gray_sampling_test.py
           --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
  # luma with smaller sampling factors than chroma (Y 1x1, Cb / Cr 2x2, ...): libjpeg-turbo's planes, 4:2:0 and 4:4:4
  add_test(NAME jpeg_inverted_sampling COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_inverted_sampling_test.py
           --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
  # #67: a JPEG's ICC profile only when its APP2 segments are numbered 1..N once each (libjpeg-turbo's rule), else none
  add_test(NAME jpeg_icc_segments COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/jpeg_icc_test.py
           --bin $<TARGET_FILE:av1gpu> --gen $<TARGET_FILE:jpeg_gray_gen>)
endif()
