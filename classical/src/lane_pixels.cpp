// Lane pixel mask on the bird's-eye view, scored against CARLA ground truth (semantic tag 24).
// Output: top view | overlay (green = correct, red = false alarm, blue = missed).
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"
#include "lane_mask.hpp"

namespace {
constexpr int ROAD_LINE_TAG = 24;
constexpr int TOLERANCE_PX = 2;   // 2 px = 10 cm
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: lane_pixels <run_folder> <frame> <output_image>\n";
        return 1;
    }
    const std::string run = argv[1];
    const std::string frame = argv[2];
    cv::Mat rgb = cv::imread(run + "/rgb/" + frame + ".png", cv::IMREAD_COLOR);
    cv::Mat semantic = cv::imread(run + "/semantic/" + frame + ".png", cv::IMREAD_COLOR);
    if (rgb.empty() || semantic.empty()) {
        std::cerr << "Could not read rgb or semantic image for frame " << frame << "\n";
        return 1;
    }

    const ev::CameraModel cam;
    const ev::BevConfig bev;
    const ev::LaneMaskConfig cfg;

    // Area of the top view that the camera really sees (no black triangles), shrunk by 2 px
    cv::Mat seen(rgb.size(), CV_8U, cv::Scalar(255));
    cv::Mat valid = ev::warpToBev(seen, cam, bev, cv::INTER_NEAREST);
    cv::erode(valid, valid, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    // Detected lane pixels
    cv::Mat top = ev::warpToBev(rgb, cam, bev);
    cv::Mat detected = ev::laneMask(top, cfg);
    cv::bitwise_and(detected, valid, detected);

    // Ground truth: road-marking pixels from the semantic camera (tag in the red channel)
    cv::Mat semTop = ev::warpToBev(semantic, cam, bev, cv::INTER_NEAREST);
    cv::Mat tags, truth;
    cv::extractChannel(semTop, tags, 2);
    cv::compare(tags, ROAD_LINE_TAG, truth, cv::CMP_EQ);
    cv::bitwise_and(truth, valid, truth);

    // Scores with 10 cm tolerance
    cv::Mat round = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(2 * TOLERANCE_PX + 1, 2 * TOLERANCE_PX + 1));
    cv::Mat truthNear, detectedNear;
    cv::dilate(truth, truthNear, round);
    cv::dilate(detected, detectedNear, round);

    cv::Mat correct, falseAlarm, missed, notTruthNear, notDetectedNear;
    cv::bitwise_not(truthNear, notTruthNear);
    cv::bitwise_not(detectedNear, notDetectedNear);
    cv::bitwise_and(detected, truthNear, correct);
    cv::bitwise_and(detected, notTruthNear, falseAlarm);
    cv::bitwise_and(truth, notDetectedNear, missed);

    const int nDetected = cv::countNonZero(detected);
    const int nTruth = cv::countNonZero(truth);
    const int nCorrect = cv::countNonZero(correct);
    const int nFound = nTruth - cv::countNonZero(missed);
    const double precision = nDetected > 0 ? 100.0 * nCorrect / nDetected : 0.0;
    const double recall = nTruth > 0 ? 100.0 * nFound / nTruth : 0.0;

    std::cout << "Detected lane pixels: " << nDetected << ", true lane pixels: " << nTruth << "\n";
    std::cout << "Precision: " << precision << " %  (detected pixels that are real paint)\n";
    std::cout << "Recall:    " << recall << " %  (real paint that was found)\n";

    // Timing of the mask: 100 runs, median and worst case
    std::vector<double> times;
    for (int i = 0; i < 100; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        cv::Mat tmp = ev::laneMask(top, cfg);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "Mask time over 100 runs: median " << times[50] << " ms, worst "
              << times.back() << " ms\n";

    // Overlay on a darkened top view
    cv::Mat overlay;
    top.convertTo(overlay, -1, 0.4);
    overlay.setTo(cv::Scalar(0, 255, 0), correct);
    overlay.setTo(cv::Scalar(0, 0, 255), falseAlarm);
    overlay.setTo(cv::Scalar(255, 0, 0), missed);

    cv::Mat combined;
    cv::hconcat(top, overlay, combined);
    cv::putText(combined, "top view", cv::Point(6, 18), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255), 1);
    cv::putText(combined, "green ok, red false, blue missed", cv::Point(top.cols + 6, 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
    cv::imwrite(argv[3], combined);
    std::cout << "Saved " << argv[3] << "\n";
    return 0;
}