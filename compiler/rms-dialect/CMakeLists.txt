cmake_minimum_required(VERSION 3.20)
project(rms-dialect LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)

# Find the installed MLIR (and the LLVM it was built with).
find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

# MLIR's CMake helpers: tablegen rules, add_mlir_dialect, add_llvm_executable, ...
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
# Our own headers, and the ones tablegen generates into the build directory.
include_directories(${PROJECT_SOURCE_DIR}/include ${PROJECT_BINARY_DIR}/include)
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(rms-opt)
add_subdirectory(test)