// Checks the flat-road camera model against CARLA ground truth (depth + semantic images).
// For a road pixel in row v with true depth Z, the model gives the camera height h = (v - cy) * Z / fy.
// If the model is right, every band of rows gives about the same height.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include "ipm.hpp"

namespace {

constexpr int ROAD_TAG = 1;        // CARLA semantic tag: road surface
constexpr int ROAD_LINE_TAG = 24;  // CARLA semantic tag: road markings
constexpr int BAND_HEIGHT = 30;    // image rows per band
constexpr size_t MIN_PIXELS = 100; // skip bands with too little road

// CARLA raw depth: (R + G*256 + B*65536) / (256^3 - 1) * 1000 m. OpenCV stores pixels as B, G, R.
double depthMetres(const cv::Vec3b& bgr) {
    double normalized = (bgr[2] + bgr[1] * 256.0 + bgr[0] * 65536.0) / 16777215.0;
    return 1000.0 * normalized;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: check_geometry <run_folder> <frame>   (frame e.g. 000010)\n";
        return 1;
    }
    const std::string run = argv[1];
    const std::string frame = argv[2];
    cv::Mat depth = cv::imread(run + "/depth/" + frame + ".png", cv::IMREAD_COLOR);
    cv::Mat semantic = cv::imread(run + "/semantic/" + frame + ".png", cv::IMREAD_COLOR);
    if (depth.empty() || semantic.empty()) {
        std::cerr << "Could not read depth or semantic image for frame " << frame << "\n";
        return 1;
    }

    const ev::CameraModel cam;
    std::vector<double> allHeights;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "rows       distance   road px   camera height\n";

    for (int top = static_cast<int>(cam.cy) + 15; top < depth.rows; top += BAND_HEIGHT) {
        const int bottom = std::min(top + BAND_HEIGHT, depth.rows);
        std::vector<double> heights, distances;
        for (int v = top; v < bottom; ++v) {
            for (int u = 0; u < depth.cols; ++u) {
                int tag = semantic.at<cv::Vec3b>(v, u)[2];   // tag is in the red channel
                if (tag != ROAD_TAG && tag != ROAD_LINE_TAG) continue;
                double z = depthMetres(depth.at<cv::Vec3b>(v, u));
                heights.push_back((v + 0.5 - cam.cy) * z / cam.fy);
                distances.push_back(z);
            }
        }
        if (heights.size() < MIN_PIXELS) continue;
        allHeights.insert(allHeights.end(), heights.begin(), heights.end());
        std::cout << std::setw(3) << top << " to " << std::setw(3) << bottom - 1
                  << "   " << std::setw(6) << median(distances) << " m"
                  << "   " << std::setw(7) << heights.size()
                  << "   " << median(heights) << " m\n";
    }

    if (allHeights.empty()) {
        std::cerr << "No road pixels found\n";
        return 1;
    }
    double measured = median(allHeights);
    std::cout << "Measured camera height: " << measured << " m (model: " << cam.height_m
              << " m, difference " << (measured - cam.height_m) * 100.0 << " cm)\n";
    return 0;
}