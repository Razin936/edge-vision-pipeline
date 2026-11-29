cmake_minimum_required(VERSION 3.20)
project(classical_vision CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Finds OpenCV through the OpenCV_DIR environment variable (OpenCVConfig.cmake)
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} found in ${OpenCV_DIR}")

add_executable(hello_opencv src/hello_opencv.cpp)
target_link_libraries(hello_opencv PRIVATE ${OpenCV_LIBS})