# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
enable_language(ASC)
set_source_files_properties(tp_add_rms_norm.asc PROPERTIES LANGUAGE ASC COMPILE_OPTIONS --npu-arch=dav-2201)
add_library(tp_add_rms_norm MODULE tp_add_rms_norm.asc)
set_target_properties(tp_add_rms_norm PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(tp_add_rms_norm PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(tp_add_rms_norm PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(tp_add_rms_norm PRIVATE ascendc_runtime ascendcl runtime)
install(TARGETS tp_add_rms_norm LIBRARY DESTINATION "packages/vendors/${vendor}/lib")
