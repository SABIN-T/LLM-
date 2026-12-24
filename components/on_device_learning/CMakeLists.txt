idf_component_register(
    SRCS
        "src/on_device_learner.cpp"
    INCLUDE_DIRS "include"
    REQUIRES hdc_memory
)

target_compile_features(${COMPONENT_LIB} PUBLIC cxx_std_17)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
