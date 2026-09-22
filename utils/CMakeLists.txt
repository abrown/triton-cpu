# libcpu_utils: the fiber barrier the generated kernels call into. Installed
# alongside the plugin into the triton_cpu_backend package.
find_package(Boost REQUIRED COMPONENTS fiber context)

add_library(cpu_utils SHARED cpu_utils.cpp)
target_include_directories(cpu_utils PRIVATE ${Boost_INCLUDE_DIRS})
target_link_libraries(cpu_utils PRIVATE ${Boost_LIBRARIES})
set_target_properties(cpu_utils PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
