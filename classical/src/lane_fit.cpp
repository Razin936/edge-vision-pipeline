// Lane detection on one CARLA frame: bird's-eye view, paint mask, line search and fit.
// Output: camera image with the detected lane | bird's-eye view with windows, used paint and fitted lines.
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"
#include "lane_fit.hpp"
#include "lane_mask.hpp"

namespace {

void printLine(const char* name, const std::optional<ev::LaneLine>& line) {
    std::cout << name << ": ";
    if (!line) {
        std::cout << "not found\n";
        return;
    }
    std::cout << line->points.size() << " paint points, x at 5 / 10 / 20 m: " << line->x(5.0)
              << " / " << line->x(10.0) << " / " << line->x(20.0) << " m\n";
}

// Fitted line as pixel points in the bird's-eye view
std::vector<cv::Point> toBev(const ev::BevConfig& bev, const ev::LaneLine& line, double nearM, double farM) {
    std::vector<cv::Point> pts;
    for (double z = nearM; z <= farM; z += 0.25) {
        pts.emplace_back(cvRound(ev::xToCol(bev, line.x(z))), cvRound(ev::zToRow(bev, z)));
    }
    return pts;
}

// Fitted line as pixel points in the camera image
std::vector<cv::Point> toImage(const ev::CameraModel& cam, const ev::LaneLine& line, double nearM, double farM) {
    std::vector<cv::Point> pts;
    for (double z = nearM; z <= farM; z += 0.25) {
        const cv::Point2d p = ev::groundToImage(cam, line.x(z), z);
        pts.emplace_back(cvRound(p.x), cvRound(p.y));
    }
    return pts;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: lane_fit <run_folder> <frame> <output_image>\n";
        return 1;
    }
    const std::string run = argv[1];
    const std::string frame = argv[2];
    cv::Mat rgb = cv::imread(run + "/rgb/" + frame + ".png", cv::IMREAD_COLOR);
    if (rgb.empty()) {
        std::cerr << "Could not read rgb image for frame " << frame << "\n";
        return 1;
    }

    const ev::CameraModel cam;
    const ev::BevConfig bev;
    const ev::LaneMaskConfig maskCfg;
    const ev::LaneFitConfig fitCfg;
    const cv::Mat valid = ev::visibleArea(rgb.size(), cam, bev);

    cv::Mat top = ev::warpToBev(rgb, cam, bev);
    cv::Mat mask = ev::laneMask(top, maskCfg);
    cv::bitwise_and(mask, valid, mask);
    const ev::LaneResult lanes = ev::findLanes(mask, bev, fitCfg);

    std::cout << std::fixed << std::setprecision(2);
    printLine("Left line ", lanes.left);
    printLine("Right line", lanes.right);
    if (lanes.left && lanes.right) {
        const double width = lanes.right->x(5.0) - lanes.left->x(5.0);
        const double centre = 0.5 * (lanes.left->x(bev.near_m) + lanes.right->x(bev.near_m));
        const double radius = 0.5 * (lanes.left->radius(10.0) + lanes.right->radius(10.0));
        std::cout << "Lane width at 5 m: " << width << " m\n";
        std::cout << "Camera offset from lane centre: " << -centre << " m (positive = right of centre)\n";
        if (radius > 1000.0) {
            std::cout << "Curve radius at 10 m: straight (over 1000 m)\n";
        } else {
            std::cout << "Curve radius at 10 m: " << radius << " m\n";
        }
    }

    // Timing: warp + mask + line search, 100 runs
    std::vector<double> times;
    for (int i = 0; i < 100; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        cv::Mat t = ev::warpToBev(rgb, cam, bev);
        cv::Mat m = ev::laneMask(t, maskCfg);
        cv::bitwise_and(m, valid, m);
        ev::LaneResult r = ev::findLanes(m, bev, fitCfg);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "Warp + mask + line search over 100 runs: median " << times[50] << " ms, worst "
              << times.back() << " ms\n";

    // Bird's-eye drawing: all paint grey, windows yellow, used paint green, fitted line blue
    cv::Mat view;
    top.convertTo(view, -1, 0.5);
    view.setTo(cv::Scalar(110, 110, 110), mask);
    for (const auto* line : {&lanes.left, &lanes.right}) {
        if (!*line) continue;
        for (const auto& w : (*line)->windows) cv::rectangle(view, w, cv::Scalar(0, 255, 255), 1);
        for (const auto& p : (*line)->points) {
            view.at<cv::Vec3b>(cvRound(ev::zToRow(bev, p.y)), cvRound(ev::xToCol(bev, p.x))) =
                cv::Vec3b(0, 255, 0);
        }
        cv::polylines(view, toBev(bev, **line, bev.near_m, fitCfg.farM), false, cv::Scalar(255, 128, 0), 2);
    }

    // Camera drawing: lane area green, lines blue
    cv::Mat framed = rgb.clone();
    if (lanes.left && lanes.right) {
        std::vector<cv::Point> area = toImage(cam, *lanes.left, bev.near_m, fitCfg.farM);
        const std::vector<cv::Point> right = toImage(cam, *lanes.right, bev.near_m, fitCfg.farM);
        area.insert(area.end(), right.rbegin(), right.rend());
        cv::Mat fill = framed.clone();
        cv::fillPoly(fill, std::vector<std::vector<cv::Point>>{area}, cv::Scalar(0, 200, 0));
        cv::addWeighted(fill, 0.35, framed, 0.65, 0.0, framed);
    }
    for (const auto* line : {&lanes.left, &lanes.right}) {
        if (*line) cv::polylines(framed, toImage(cam, **line, bev.near_m, fitCfg.farM), false,
                                 cv::Scalar(255, 128, 0), 3);
    }

    // Side by side
    cv::Mat viewScaled, combined;
    const int scaledWidth = cvRound(view.cols * static_cast<double>(framed.rows) / view.rows);
    cv::resize(view, viewScaled, cv::Size(scaledWidth, framed.rows));
    cv::hconcat(framed, viewScaled, combined);
    cv::imwrite(argv[3], combined);
    std::cout << "Saved " << argv[3] << "\n";
    return 0;
}