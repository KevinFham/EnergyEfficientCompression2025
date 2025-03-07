add_executable_m7(energy_comp
    energy_comp.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/saved_models/spie24mscomp/tflite_files/tfanalysis-EnergyEff-UnboundMSEr0e500lmbda0.8alpha0.8-202502182204.tflite
)

target_link_libraries(energy_comp
    libs_base-m7_freertos
)
