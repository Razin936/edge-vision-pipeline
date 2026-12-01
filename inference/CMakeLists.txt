cmake_minimum_required(VERSION 3.20)
project(edge_inference CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)

# YOLO26n on OpenVINO: timing per stage and detections as CSV (for the parity check against Python)
add_executable(detect_bench src/detect_bench.cpp)
target_include_directories(detect_bench PRIVATE src)
target_link_libraries(detect_bench PRIVATE ${OpenCV_LIBS} openvino::runtime)