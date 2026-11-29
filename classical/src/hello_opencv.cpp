// First OpenCV C++ test: load a CARLA image, detect edges, measure the processing time.
#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: hello_opencv <input_image> <output_image>\n";
        return 1;
    }
    std::cout << "OpenCV version: " << CV_VERSION << "\n";

    cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read " << argv[1] << "\n";
        return 1;
    }
    std::cout << "Image: " << image.cols << " x " << image.rows
              << ", channels: " << image.channels() << "\n";

    auto start = std::chrono::steady_clock::now();
    cv::Mat gray, blurred, edges;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);        // colour -> grey
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);   // smooth away noise
    cv::Canny(blurred, edges, 50, 150);                   // find edges
    auto end = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Grey + blur + Canny: " << ms << " ms\n";

    cv::imwrite(argv[2], edges);
    std::cout << "Saved edges to " << argv[2] << "\n";
    return 0;
}