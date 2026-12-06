add_library(TRTInference InferenceEngine.cpp)
target_include_directories(TRTInference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(TRTInference PUBLIC
  trt::nvinfer trt::nvinfer_plugin trt::nvonnxparser CUDA::cudart)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(TRTInference PRIVATE -Wno-deprecated-declarations)
endif()
