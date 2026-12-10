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

add_executable(detect_bench_trt src/detect_bench_trt.cpp)
target_include_directories(detect_bench_trt PRIVATE ${OpenCV_INCLUDE_DIRS} ${CUDA_INCLUDE_DIRS})
target_link_libraries(detect_bench_trt ${OpenCV_LIBS} ${CUDA_LIBRARIES} nvinfer)