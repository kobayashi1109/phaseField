# Add the script to an executable
add_executable(expand_template_instantiations_exe expand_template_instantiations.cc)

target_compile_features(expand_template_instantiations_exe PRIVATE cxx_std_20)

# nvcc_wrapper passes this file to nvcc, which cannot compile the C++20
# ranges used here. Compile it with the host compiler only.
if(CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper")
  target_compile_options(expand_template_instantiations_exe PRIVATE --host-only)
endif()

set_target_properties(
  expand_template_instantiations_exe
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY
      "${CMAKE_CURRENT_BINARY_DIR}"
    CXX_EXTENSIONS
      OFF
    CXX_STANDARD
      20
    CXX_STANDARD_REQUIRED
      ON
)
