cmake_minimum_required(VERSION 3.18)
project(g1_controller LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cpp/cmake")

find_package(CUDAToolkit REQUIRED)
find_package(TensorRT 10 REQUIRED COMPONENTS nvinfer nvinfer_plugin nvonnxparser)

if(DEFINED TENSORRT_EXPECTED_VERSION AND NOT TENSORRT_EXPECTED_VERSION STREQUAL "")
  if(NOT DEFINED TensorRT_VERSION_MAJOR OR TensorRT_VERSION_MAJOR STREQUAL "")
    message(FATAL_ERROR
      "Cannot determine the TensorRT version from "
      "${TensorRT_INCLUDE_DIR}/NvInferVersion.h. Re-extract the TensorRT TAR package.")
  endif()
  set(_tensorrt_found_version "${TensorRT_VERSION_MAJOR}.${TensorRT_VERSION_MINOR}")
  if(NOT _tensorrt_found_version STREQUAL TENSORRT_EXPECTED_VERSION)
    message(FATAL_ERROR
      "TensorRT ${TensorRT_VERSION} was found at ${TensorRT_INCLUDE_DIR}, but "
      "${TENSORRT_EXPECTED_VERSION}.x is required for this deployment target. "
      "A mismatched TensorRT version can produce incorrect inference results. "
      "Set TensorRT_ROOT to the matching TAR package.")
  endif()
endif()

find_package(onnxruntime REQUIRED)
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED IMPORTED_TARGET libzmq)
find_path(MSGPACK_INCLUDE_DIR msgpack.hpp REQUIRED)
find_path(CPPZMQ_INCLUDE_DIR zmq.hpp HINTS "${cppzmq_ROOT}" REQUIRED)

set(UNITREE_SDK2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/unitree_sdk2"
    CACHE PATH "Unitree SDK2 checkout")
if(NOT EXISTS "${UNITREE_SDK2_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR "Run deploy/unitree_g1/scripts/setup_dependencies.sh first")
endif()
set(BUILD_EXAMPLES OFF CACHE BOOL "Build Unitree SDK2 examples" FORCE)
add_subdirectory("${UNITREE_SDK2_ROOT}" "${CMAKE_BINARY_DIR}/unitree_sdk2")
add_subdirectory(cpp/src/inference)
add_subdirectory(cpp/src/audio)

add_library(g1_runtime STATIC
  cpp/src/cnpy.cpp
  cpp/src/file_sink.cpp
  cpp/src/fk.cpp
  cpp/src/state_logger.cpp)
target_include_directories(g1_runtime PUBLIC cpp/include)
target_link_libraries(g1_runtime PUBLIC Eigen3::Eigen ZLIB::ZLIB)

add_executable(g1_controller cpp/src/main.cpp)
target_include_directories(g1_controller PRIVATE cpp/src "${MSGPACK_INCLUDE_DIR}" "${CPPZMQ_INCLUDE_DIR}")
target_link_libraries(g1_controller PRIVATE
  g1_runtime audio_thread unitree_sdk2 TRTInference
  onnxruntime::onnxruntime CUDA::cudart PkgConfig::ZMQ Threads::Threads)

# Orin uses cuDLA; Thor and desktop GPUs do not.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(IS_THOR "$ENV{IS_THOR}")
  if(EXISTS "/proc/device-tree/model")
    file(READ "/proc/device-tree/model" DEVICE_MODEL)
    if(DEVICE_MODEL MATCHES "Thor")
      set(IS_THOR TRUE)
    endif()
  endif()
  if(NOT IS_THOR)
    find_library(CUDLA_LIBRARY cudla HINTS "${CUDAToolkit_LIBRARY_DIR}" REQUIRED)
    target_link_libraries(g1_controller PRIVATE "${CUDLA_LIBRARY}")
  endif()
endif()

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)
if(ENABLE_ASAN)
  target_compile_options(g1_controller PRIVATE -fsanitize=address -fno-omit-frame-pointer)
  target_link_options(g1_controller PRIVATE -fsanitize=address)
endif()

if("$ENV{HAS_ROS2}" STREQUAL "1")
  find_package(rclcpp REQUIRED)
  find_package(std_msgs REQUIRED)
  include(cpp/cmake/ROS2.cmake)
  target_include_directories(g1_controller PRIVATE ${ROS2_INCLUDE_DIRS})
  target_link_libraries(g1_controller PRIVATE ${ROS2_LIBS})
  target_compile_definitions(g1_controller PRIVATE HAS_ROS2=1)
else()
  target_compile_definitions(g1_controller PRIVATE HAS_ROS2=0)
endif()
