# Ling-3.2-air (bailingmoe3) model extension.

gufo_extension_target(
  NAME gufo_ling32_air
  SOURCES
    ling_config.cpp
    ling_weights.cpp
    ling_probe.cpp
    ling_cpu.cpp
    ling_tokenizer.cpp
    ling_chat.cpp
    ling_prompt.cpp
    ling_vision.cpp
    ling_vision_prompt.cpp
    ling_extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
    ICU::i18n
)
if(TARGET gufo_ling32_air)
  target_include_directories(gufo_ling32_air PUBLIC ${PROJECT_SOURCE_DIR})
endif()
gufo_extension_export(TARGET gufo_ling32_air NAME ling32_air)

gufo_extension_target(
  NAME gufo_ling32_air_hip
  SOURCES
    ling_provider.cpp
    ling_gpu.cpp
    ling_mtp_backend.cpp
    ling_spec_verifier.cpp
    ling_runner.cpp
    ling_continuation_adapter.cpp
    ling_vision_hip.cpp
  LINK_LIBRARIES
    gufo_ling32_air
    gufo_core
    gufo_ext_runtime
    gufo_ext_hip
    gufo_qwen_kernels
    gufo_qwen_hip_common
    hip::host
)
if(TARGET gufo_ling32_air_hip)
  gufo_extension_hip_sources(gufo_ling32_air_hip
    SOURCES
      kernels/ling_batch.hip.cpp
      kernels/ling_kernels.hip.cpp
      kernels/ling_q8_experiment.hip.cpp
      kernels/ling_wmma_experts.hip.cpp
      kernels/ling_vision_kernels.hip.cpp
  )
  target_compile_definitions(gufo_ling32_air_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_ling32_air_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_ling32_air_hip PUBLIC ${PROJECT_SOURCE_DIR})
endif()
gufo_extension_export(TARGET gufo_ling32_air_hip NAME ling32_air_hip)

gufo_extension_target(
  NAME ling32_probe_test
  SOURCES tests/ling_probe_test.cpp
  LINK_LIBRARIES gufo_ling32_air
)
if(TARGET ling32_probe_test)
  add_test(NAME ling32_air.probe COMMAND ling32_probe_test)
  set_tests_properties(ling32_air.probe PROPERTIES LABELS "cpu;ling32-air")
endif()

gufo_extension_target(
  NAME ling32_weights_test
  SOURCES tests/ling_weights_test.cpp
  LINK_LIBRARIES gufo_ling32_air
)

gufo_extension_target(
  NAME ling32_cpu_logits
  SOURCES tests/ling_cpu_logits.cpp
  LINK_LIBRARIES gufo_ling32_air
)

gufo_extension_target(
  NAME ling32_kernel_test
  SOURCES tests/ling_kernel_test.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_kernel_test)
  target_link_libraries(ling32_kernel_test PRIVATE hip::host)
  add_test(NAME ling32_air.kernels COMMAND ling32_kernel_test)
  set_tests_properties(ling32_air.kernels PROPERTIES
    LABELS "hip;ling32-air;external-model" SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME ling32_gpu_logits
  SOURCES tests/ling_gpu_logits.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)

gufo_extension_target(
  NAME ling32_spec_decode
  SOURCES tests/ling_spec_decode.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)

gufo_extension_target(
  NAME ling32_mtp_logits
  SOURCES tests/ling_mtp_logits.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)

gufo_extension_target(
  NAME ling32_spec_verify
  SOURCES tests/ling_spec_verify.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_spec_verify)
  add_test(NAME ling32_air.spec_verify COMMAND ling32_spec_verify)
  set_tests_properties(ling32_air.spec_verify PROPERTIES
    LABELS "hip;ling32-air;external-model" SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME ling32_text_test
  SOURCES tests/ling_text_test.cpp
  LINK_LIBRARIES gufo_ling32_air
)
if(TARGET ling32_text_test)
  add_test(NAME ling32_air.text COMMAND ling32_text_test)
  set_tests_properties(ling32_air.text PROPERTIES LABELS "cpu;ling32-air")
endif()

gufo_extension_target(
  NAME ling32_vision_test
  SOURCES tests/ling_vision_test.cpp
  LINK_LIBRARIES gufo_ling32_air
)
if(TARGET ling32_vision_test)
  add_test(NAME ling32_air.vision COMMAND ling32_vision_test)
  set_tests_properties(ling32_air.vision PROPERTIES LABELS "cpu;ling32-air")
endif()

gufo_extension_target(
  NAME ling32_lookup_test
  SOURCES tests/ling_lookup_test.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_lookup_test)
  target_link_libraries(ling32_lookup_test PRIVATE hip::host)
  add_test(NAME ling32_air.lookup COMMAND ling32_lookup_test)
  set_tests_properties(ling32_air.lookup PROPERTIES
    LABELS "hip;ling32-air;external-model" SKIP_RETURN_CODE 77)
  add_test(NAME ling32_air.lookup_policy COMMAND ling32_lookup_test --cpu-only)
  set_tests_properties(ling32_air.lookup_policy PROPERTIES LABELS "cpu;ling32-air")
endif()

gufo_extension_target(
  NAME ling32_phase_test
  SOURCES tests/ling_phase_test.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_phase_test)
  target_link_libraries(ling32_phase_test PRIVATE hip::host gufo_ext_cache)
  add_test(NAME ling32_air.phase COMMAND ling32_phase_test)
  set_tests_properties(ling32_air.phase PROPERTIES
    LABELS "hip;ling32-air;external-model" SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME ling32_wmma_experiment
  SOURCES tests/ling_wmma_experiment.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_wmma_experiment)
  target_link_libraries(ling32_wmma_experiment PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_precision_eval
  LINK_LIBRARIES gufo_ling32_air_hip hip::host
)
if(TARGET ling32_precision_eval)
  set_target_properties(ling32_precision_eval PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
  gufo_extension_hip_sources(ling32_precision_eval
    SOURCES tests/ling_precision_eval.cpp
    OPTIONS ${GUFO_CLANG_OPTION}-O3
  )
endif()

gufo_extension_target(
  NAME ling32_projection_probe
  SOURCES tests/ling_projection_probe.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_projection_probe)
  target_link_libraries(ling32_projection_probe PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_precision_selftest
  SOURCES tests/ling_precision_selftest.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_precision_selftest)
  target_link_libraries(ling32_precision_selftest PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_state_probe
  SOURCES tests/ling_state_probe.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_state_probe)
  target_link_libraries(ling32_state_probe PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_mla_wmma_bench
  LINK_LIBRARIES gufo_ling32_air_hip hip::host
)
if(TARGET ling32_mla_wmma_bench)
  set_target_properties(ling32_mla_wmma_bench PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
  gufo_extension_hip_sources(ling32_mla_wmma_bench
    SOURCES tests/ling_mla_wmma_bench.hip.cpp
    OPTIONS ${GUFO_CLANG_OPTION}-O3
  )
endif()

gufo_extension_target(
  NAME ling32_mla_bench
  SOURCES tests/ling_mla_bench.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_mla_bench)
  target_link_libraries(ling32_mla_bench PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_quant_bench
  SOURCES tests/ling_quant_bench.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_quant_bench)
  target_link_libraries(ling32_quant_bench PRIVATE hip::host)
endif()

gufo_extension_target(
  NAME ling32_vision_hip_test
  SOURCES tests/ling_vision_hip_test.cpp
  LINK_LIBRARIES gufo_ling32_air_hip
)
if(TARGET ling32_vision_hip_test)
  add_test(NAME ling32_air.vision_hip COMMAND ling32_vision_hip_test)
  set_tests_properties(ling32_air.vision_hip PROPERTIES
    LABELS "hip;ling32-air;external-model" SKIP_RETURN_CODE 77)
endif()
