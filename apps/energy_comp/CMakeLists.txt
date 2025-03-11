set(CAMERA_STREAMING_LINK_LIBRARIES
    libs_base-m7_http_server
    libs_jpeg_m7
)

add_executable_m7(energy_comp
    energy_comp.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/saved_models/spie24mscomp/tflite_files/edgetpu/tfanalysisUINT8FULL-EnergyEff-UnboundMSEr0e500lmbda0.8alpha0.8-202502182204_edgetpu.tflite
    ${CMAKE_CURRENT_SOURCE_DIR}/web/coral_micro_camera.html>/coral_micro_camera.html
)

target_link_libraries(energy_comp
    libs_base-m7_freertos
    ${CAMERA_STREAMING_LINK_LIBRARIES}
)

