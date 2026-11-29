cmake_minimum_required(VERSION 3.20)
project(classical_vision CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Finds OpenCV through the OpenCV_DIR environment variable (OpenCVConfig.cmake)
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} found in ${OpenCV_DIR}")

add_executable(hello_opencv src/hello_opencv.cpp)
target_link_libraries(hello_opencv PRIVATE ${OpenCV_LIBS})

add_executable(birds_eye src/birds_eye.cpp)
target_link_libraries(birds_eye PRIVATE ${OpenCV_LIBS})

add_executable(check_geometry src/check_geometry.cpp)
target_link_libraries(check_geometry PRIVATE ${OpenCV_LIBS})

add_executable(lane_pixels src/lane_pixels.cpp)
target_link_libraries(lane_pixels PRIVATE ${OpenCV_LIBS})

add_executable(lane_eval src/lane_eval.cpp)
target_link_libraries(lane_eval PRIVATE ${OpenCV_LIBS})

add_executable(lane_fit src/lane_fit.cpp)
target_link_libraries(lane_fit PRIVATE ${OpenCV_LIBS})

add_executable(lane_line_eval src/lane_line_eval.cpp)
target_link_libraries(lane_line_eval PRIVATE ${OpenCV_LIBS})