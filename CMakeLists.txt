# ---------------------------------------------------------------------------
# triton-cpu-backend: an out-of-tree CPU backend for Triton, built as a
# triton-ext plugin.
#
# Builds a single shared library, `libtriton_cpu_backend.so`, containing the
# TritonCPU dialect, its passes and the TritonCPU -> LLVM conversion, plus the
# `tritonGetPluginInfo()` entry point that registers them with Triton (see
# plugin/ExportTritonCPU.cpp). The library is bundled into the
# `triton_cpu_backend` wheel and loaded on import (see
# python/triton_cpu_backend/__init__.py).
#
# Driven by scikit-build-core (`pip install .`), or configured directly:
#
#   cmake -S . -B build -G Ninja \
#       -DLLVM_INSTALL_DIR=/path/to/llvm \
#       -DPython_EXECUTABLE=$(which python)
#   cmake --build build
# ---------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.20)

# The plugin must be compiled with the same compiler *family* as libtriton.
# MLIR resolves the TypeID of op traits (e.g. `OpTrait::IsTerminator`) from
# `__PRETTY_FUNCTION__`, whose formatting differs between GCC and Clang for the
# function-local type MLIR uses there; mixing compilers makes libtriton and the
# plugin disagree about which ops are terminators and the like, with crashes
# deep inside the verifier as the only symptom. The official Triton wheels are
# built with Clang, so default to it when the user did not choose a compiler.
# (plugin/ExportTritonCPU.cpp double-checks this at load time.)
if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(TRITON_CPU_CLANGXX NAMES clang++ clang++-21 clang++-20 clang++-19 clang++-18 clang++-17)
  find_program(TRITON_CPU_CLANG NAMES clang clang-21 clang-20 clang-19 clang-18 clang-17)
  if(TRITON_CPU_CLANGXX AND TRITON_CPU_CLANG)
    set(CMAKE_C_COMPILER "${TRITON_CPU_CLANG}")
    set(CMAKE_CXX_COMPILER "${TRITON_CPU_CLANGXX}")
  endif()
endif()

project(triton_cpu_backend LANGUAGES C CXX)
include("${CMAKE_CURRENT_LIST_DIR}/triton-ext/cmake/triton-ext.cmake")
configure_triton_extension()

option(TRITON_CPU_ALLOW_ANY_COMPILER
  "Do not insist on a Clang-family compiler (only sensible for a libtriton built with the same compiler)" OFF)
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT TRITON_CPU_ALLOW_ANY_COMPILER)
  message(FATAL_ERROR
    "The compiler (${CMAKE_CXX_COMPILER_ID}) must match libtriton's, which is "
    "Clang for the official Triton wheels; see the note at the top of "
    "CMakeLists.txt. Install clang or set CXX=clang++, or pass "
    "-DTRITON_CPU_ALLOW_ANY_COMPILER=ON if your libtriton was built with "
    "${CMAKE_CXX_COMPILER_ID}.")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The sources include headers as `cpu/include/...` (and their TableGen output
# as `cpu/include/....inc`), relative to the repository root.
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set(triton_cpu_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ---------------------------------------------------------------------------
# add_triton_library(): the same OBJECT-library recipe as upstream Triton, so
# that cpu/**/CMakeLists.txt need no changes to build in- or out-of-tree.
# ---------------------------------------------------------------------------
set_property(GLOBAL PROPERTY TRITON_CPU_LIBS "")
function(add_triton_library name)
  cmake_parse_arguments(ARG "" "" "DEPENDS;LINK_LIBS" ${ARGN})
  set_property(GLOBAL APPEND PROPERTY TRITON_CPU_LIBS ${name})
  add_library(${name} OBJECT)
  target_sources(${name}
    PRIVATE ${ARG_UNPARSED_ARGUMENTS}
    INTERFACE $<TARGET_OBJECTS:${name}>
  )
  if(ARG_DEPENDS)
    add_dependencies(${name} ${ARG_DEPENDS})
  endif()
  if(ARG_LINK_LIBS)
    target_link_libraries(${name} PUBLIC ${ARG_LINK_LIBS})
  endif()
  target_compile_options(${name} PRIVATE -fno-exceptions -fno-rtti)
endfunction()

# ---------------------------------------------------------------------------
# MLIR static archives that libtriton does NOT link, so the plugin must bring
# them along. These are linked by *path* rather than through the imported
# CMake targets: the imported targets would transitively drag core LLVM/MLIR
# into the plugin, duplicating libtriton's copies (duplicated `cl::opt`
# registrations abort at load; duplicated TypeIDs break dialect lookups).
# Everything else these archives reference resolves from the already-loaded
# libtriton at dlopen time.
# ---------------------------------------------------------------------------
function(triton_cpu_llvm_archives out_var)
  set(_archives "")
  foreach(lib ${ARGN})
    list(APPEND _archives "${LLVM_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${lib}${CMAKE_STATIC_LIBRARY_SUFFIX}")
  endforeach()
  set(${out_var} "${_archives}" PARENT_SCOPE)
endfunction()

# NOTE: the host's LLVM target (X86, AArch64, ...) is *not* listed here on
# purpose. Triton's prebuilt LLVM is configured with the build host as the
# native target and libtriton links lld (for the AMD backend), which pulls in
# every configured target; so the host target is already in libtriton. Linking
# a second copy here registers its `cl::opt`s twice and aborts at load time.
# The plugin only *initializes* the host target (see
# plugin/ExportTritonCPU.cpp).
set(ARM_SME_LIBS
  MLIRArmSMEToSCF
  MLIRArmSMEToLLVM
  MLIRArmSMEToLLVMIRTranslation
  MLIRArmSMETransforms
  MLIRArmSMEDialect
  MLIRArithToArmSME
  MLIRVectorToArmSME
  MLIRVectorToLLVM
  MLIRVectorTransforms
  MLIRTensorDialect
)

triton_cpu_llvm_archives(TRITON_CPU_EXTRA_ARCHIVES ${ARM_SME_LIBS})

# ---------------------------------------------------------------------------
# Dialect, passes, conversion; and the fiber-barrier runtime library.
# ---------------------------------------------------------------------------
add_subdirectory(cpu)
add_subdirectory(utils)

# ---------------------------------------------------------------------------
# Plugin library.
# ---------------------------------------------------------------------------
get_property(_triton_cpu_libs GLOBAL PROPERTY TRITON_CPU_LIBS)

add_library(${TRITON_EXT_NAME} SHARED
  plugin/ExportTritonCPU.cpp
  plugin/CApi.cpp
)
target_compile_options(${TRITON_EXT_NAME} PRIVATE -fno-exceptions -fno-rtti)
target_compile_definitions(${TRITON_EXT_NAME} PRIVATE
  TRITON_EXT_VERSION="${TRITON_EXT_VERSION}")

# Shared compile flags + link-only-against-libtriton (single source of truth).
target_link_libraries(${TRITON_EXT_NAME} PRIVATE
  ${_triton_cpu_libs}
  triton_ext::plugin
  ${TRITON_CPU_EXTRA_ARCHIVES}
)
if(NOT APPLE)
  # The archives may reference each other in either order.
  target_link_options(${TRITON_EXT_NAME} PRIVATE
    -Wl,--start-group ${TRITON_CPU_EXTRA_ARCHIVES} -Wl,--end-group)
endif()

set_target_properties(${TRITON_EXT_NAME} PROPERTIES
  PREFIX "lib"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  CXX_STANDARD 20)

install(TARGETS ${TRITON_EXT_NAME} cpu_utils
        LIBRARY DESTINATION triton_cpu_backend)

# ---------------------------------------------------------------------------
# uKernel libs
# ---------------------------------------------------------------------------
option(BUILD_SLEEF "Build SLEEF library" OFF)
if(BUILD_SLEEF)
  include(ExternalProject)

  set(SLEEF_SRC_DIR "${CMAKE_BINARY_DIR}/_deps/sleef-src")

  # Sleef clones TLFloat as an external project which is problematic, as it will
  # cache temp ninja paths and not get the new path on a re-configure. Delete the
  # directory manually if it exists to force a re-install for each re-configure.
  if(EXISTS "${SLEEF_SRC_DIR}/src/sleef/submodules/tlfloat")
    file(REMOVE_RECURSE "${SLEEF_SRC_DIR}/src/sleef/submodules/tlfloat")
    file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/_deps/sleef-build/ext_tlfloat-prefix")
  endif()

  set(SLEEF_INSTALL_DIR ${CMAKE_BINARY_DIR}/_deps/sleef-install)

  ExternalProject_Add(sleef
    PREFIX ${SLEEF_SRC_DIR}
    GIT_REPOSITORY https://github.com/shibatch/sleef.git
    GIT_TAG master

    CMAKE_ARGS
      -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
      -DCMAKE_INSTALL_PREFIX=${SLEEF_INSTALL_DIR}
      -DCMAKE_BUILD_TYPE=Release
      -DSLEEF_BUILD_SHARED_LIBS=OFF
      -DSLEEF_BUILD_DFT=OFF
      -DSLEEF_BUILD_GNUABI_LIBS=OFF
      -DSLEEF_BUILD_TESTS=OFF
      -DSLEEF_BUILD_SCALAR_LIB=OFF

    BINARY_DIR ${CMAKE_BINARY_DIR}/_deps/sleef-build

    UPDATE_DISCONNECTED 1    # don't re-fetch every time
    INSTALL_DIR ${SLEEF_INSTALL_DIR}
  )

  # Try lib64 first, fall back to lib.
  if(EXISTS ${SLEEF_INSTALL_DIR}/lib64/libsleef.a)
    set(SLEEF_LIB_PATH ${SLEEF_INSTALL_DIR}/lib64/libsleef.a)
  else()
    set(SLEEF_LIB_PATH ${SLEEF_INSTALL_DIR}/lib/libsleef.a)
  endif()

  add_dependencies(${TRITON_EXT_NAME} sleef)
  install(FILES ${SLEEF_LIB_PATH} DESTINATION triton_cpu_backend)
endif()
