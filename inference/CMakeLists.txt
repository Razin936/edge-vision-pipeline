cmake_minimum_required(VERSION 3.20)
project(edge_inference CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)

# detect_bench : YOLO26n on OpenVINO, timing per stage and detections as CSV (parity check against Python)
# tl_bench     : TLNet on the traffic-light test crops, parity with Python and time per crop
# pipeline_demo: YOLO finds traffic lights, TLNet reads their state, timing and annotated frames
foreach(target detect_bench tl_bench pipeline_demo)
    add_executable(${target} src/${target}.cpp)
    target_include_directories(${target} PRIVATE src)
    target_link_libraries(${target} PRIVATE ${OpenCV_LIBS} openvino::runtime)
endforeach()