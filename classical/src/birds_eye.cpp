// Bird's-eye view of a CARLA frame from the known camera geometry.
// Saves the camera image with the road area outlined, next to the bird's-eye view with a metre grid.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: birds_eye <input_image> <output_image>\n";
        return 1;
    }
    cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read " << argv[1] << "\n";
        return 1;
    }

    const ev::CameraModel cam;
    const ev::BevConfig bev;
    std::cout << "Homography (bird's-eye pixel -> image pixel):\n"
              << cv::Mat(ev::bevToImageHomography(cam, bev)) << "\n";

    cv::Mat top = ev::warpToBev(image, cam, bev);   // first call also warms up OpenCV
    std::cout << "Bird's-eye image: " << top.cols << " x " << top.rows << " px ("
              << 2 * bev.lateral_m << " m wide, " << bev.near_m << " to " << bev.far_m
              << " m ahead, " << bev.px_per_m << " px per m)\n";

    // Timing: 100 runs, report median and worst case
    std::vector<double> times;
    for (int i = 0; i < 100; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        cv::Mat tmp = ev::warpToBev(image, cam, bev);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "Warp time over 100 runs: median " << times[50] << " ms, worst "
              << times.back() << " ms\n";

    // Metre grid on a copy: lines every 1 m sideways (yellow = camera centre), every 5 m ahead
    cv::Mat view = top.clone();
    const double s = bev.px_per_m;
    for (int x = -static_cast<int>(bev.lateral_m); x <= static_cast<int>(bev.lateral_m); ++x) {
        int bx = cvRound((x + bev.lateral_m) * s);
        cv::Scalar colour = (x == 0) ? cv::Scalar(0, 255, 255) : cv::Scalar(80, 80, 80);
        cv::line(view, cv::Point(bx, 0), cv::Point(bx, view.rows - 1), colour, 1);
    }
    for (int z = 5; z < static_cast<int>(bev.far_m); z += 5) {
        int by = cvRound((bev.far_m - z) * s);
        cv::line(view, cv::Point(0, by), cv::Point(view.cols - 1, by), cv::Scalar(80, 80, 80), 1);
        cv::putText(view, std::to_string(z) + " m", cv::Point(4, by - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
    }

    // Outline of the bird's-eye area on the camera image
    cv::Mat framed = image.clone();
    std::vector<cv::Point> outline;
    for (auto [x, z] : {std::pair{-bev.lateral_m, bev.near_m}, std::pair{bev.lateral_m, bev.near_m},
                        std::pair{bev.lateral_m, bev.far_m}, std::pair{-bev.lateral_m, bev.far_m}}) {
        cv::Point2d p = ev::groundToImage(cam, x, z);
        outline.emplace_back(cvRound(p.x), cvRound(p.y));
    }
    cv::polylines(framed, outline, true, cv::Scalar(0, 255, 0), 2);

    // Side by side: camera image | bird's-eye view scaled to the same height
    cv::Mat viewScaled, combined;
    int scaledWidth = cvRound(view.cols * static_cast<double>(framed.rows) / view.rows);
    cv::resize(view, viewScaled, cv::Size(scaledWidth, framed.rows));
    cv::hconcat(framed, viewScaled, combined);

    cv::imwrite(argv[2], combined);
    std::cout << "Saved " << argv[2] << "\n";
    return 0;
}