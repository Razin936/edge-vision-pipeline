# Jetson Nano (JetPack 4.6.1): CUDA 10.2, TensorRT 8.2, OpenCV 4.1.1, GCC 7, CMake 3.10
cmake_minimum_required(VERSION 3.10)
project(edge_vision_jetson LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(CUDA REQUIRED)

# Own CUDA kernel, compiled by nvcc for the Nano's Maxwell GPU (compute capability 5.3)
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -O3 -arch=sm_53)
cuda_add_library(preprocess_cuda STATIC src/preprocess_cuda.cu)

add_executable(detect_bench_trt src/detect_bench_trt.cpp)
target_include_directories(detect_bench_trt PRIVATE ${OpenCV_INCLUDE_DIRS} ${CUDA_INCLUDE_DIRS})
target_link_libraries(detect_bench_trt preprocess_cuda ${OpenCV_LIBS} ${CUDA_LIBRARIES} nvinfer)