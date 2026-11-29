// Evaluates the lane pixel mask over many recorded frames, per weather, for several threshold settings.
// Ground truth is used only for scoring: semantic tag 24 (paint) and tags 1 + 24 (road surface).
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"
#include "lane_mask.hpp"

namespace fs = std::filesystem;

namespace {

constexpr int ROAD_TAG = 1;
constexpr int ROAD_LINE_TAG = 24;
constexpr int TOLERANCE_PX = 2;   // 2 px = 10 cm
const std::vector<std::string> WEATHERS = {"clear_noon", "clear_sunset", "fog", "rain_noon", "rain_night"};

struct Counts {
    long long detected = 0, correct = 0, truth = 0, found = 0;
    void add(const Counts& o) {
        detected += o.detected; correct += o.correct; truth += o.truth; found += o.found;
    }
    double precision() const { return detected > 0 ? 100.0 * correct / detected : 0.0; }
    double recall() const { return truth > 0 ? 100.0 * found / truth : 0.0; }
    double f1() const {
        double p = precision(), r = recall();
        return p + r > 0 ? 2.0 * p * r / (p + r) : 0.0;
    }
};

// Precision and recall counts inside an area, with a tolerance of TOLERANCE_PX
Counts score(const cv::Mat& detectedAll, const cv::Mat& truth, const cv::Mat& area, const cv::Mat& round) {
    cv::Mat detected, truthNear, detectedNear, both;
    cv::bitwise_and(detectedAll, area, detected);
    cv::dilate(truth, truthNear, round);
    cv::dilate(detected, detectedNear, round);
    Counts c;
    c.detected = cv::countNonZero(detected);
    cv::bitwise_and(detected, truthNear, both);
    c.correct = cv::countNonZero(both);
    c.truth = cv::countNonZero(truth);
    cv::bitwise_and(truth, detectedNear, both);
    c.found = cv::countNonZero(both);
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: lane_eval <raw_folder> <town> [<town> ...]\n"
                  << "Example: lane_eval data\\raw Town03 Town04 Town05 Town10HD\n";
        return 1;
    }

    // Find the newest run per town and weather (folder names start with a time stamp)
    std::map<std::string, fs::path> runs;   // key "Town03 rain_noon"
    for (const auto& entry : fs::directory_iterator(argv[1])) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        for (int i = 2; i < argc; ++i) {
            const std::string town = argv[i];
            const std::string marker = "_" + town + "_Opt_";
            const auto pos = name.find(marker);
            if (pos == std::string::npos) continue;
            const std::string key = town + " " + name.substr(pos + marker.size());
            if (!runs.count(key) || name > runs[key].filename().string()) runs[key] = entry.path();
        }
    }
    if (runs.empty()) {
        std::cerr << "No runs found\n";
        return 1;
    }

    // Threshold settings to compare (centred on the best of the first search: 24 / 0.20)
    std::vector<ev::LaneMaskConfig> configs;
    for (int contrast : {24, 32, 40}) {
        for (double ratio : {0.10, 0.15, 0.20}) {
            ev::LaneMaskConfig cfg;
            cfg.minContrast = contrast;
            cfg.minRatio = ratio;
            configs.push_back(cfg);
        }
    }
    std::vector<std::map<std::string, Counts>> onRoad(configs.size()), whole(configs.size());

    const ev::CameraModel cam;
    const ev::BevConfig bev;
    const cv::Mat round = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(2 * TOLERANCE_PX + 1, 2 * TOLERANCE_PX + 1));
    cv::Mat valid;
    int totalFrames = 0;
    const auto start = std::chrono::steady_clock::now();

    for (const auto& [key, runPath] : runs) {
        const std::string weather = key.substr(key.find(' ') + 1);
        std::vector<fs::path> frames;
        for (const auto& f : fs::directory_iterator(runPath / "rgb")) {
            if (f.path().extension() == ".png") frames.push_back(f.path());
        }
        std::sort(frames.begin(), frames.end());

        for (const auto& rgbPath : frames) {
            cv::Mat rgb = cv::imread(rgbPath.string(), cv::IMREAD_COLOR);
            cv::Mat semantic = cv::imread((runPath / "semantic" / rgbPath.filename()).string(),
                                          cv::IMREAD_COLOR);
            if (rgb.empty() || semantic.empty()) continue;

            if (valid.empty()) {   // area the camera really sees, computed once
                cv::Mat seen(rgb.size(), CV_8U, cv::Scalar(255));
                valid = ev::warpToBev(seen, cam, bev, cv::INTER_NEAREST);
                cv::erode(valid, valid, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
            }

            cv::Mat top = ev::warpToBev(rgb, cam, bev);
            cv::Mat tags, truth, roadSurface, road;
            cv::extractChannel(ev::warpToBev(semantic, cam, bev, cv::INTER_NEAREST), tags, 2);
            cv::compare(tags, ROAD_LINE_TAG, truth, cv::CMP_EQ);
            cv::bitwise_and(truth, valid, truth);
            cv::compare(tags, ROAD_TAG, roadSurface, cv::CMP_EQ);
            cv::bitwise_or(roadSurface, truth, road);
            cv::bitwise_and(road, valid, road);

            for (size_t i = 0; i < configs.size(); ++i) {
                cv::Mat mask = ev::laneMask(top, configs[i]);
                onRoad[i][weather].add(score(mask, truth, road, round));
                whole[i][weather].add(score(mask, truth, valid, round));
            }
            ++totalFrames;
        }
        std::cout << key << ": " << frames.size() << " frames\n";
    }

    // Table: one row per setting, precision / recall on the road surface per weather
    std::cout << std::fixed << "\nOn the road surface, precision / recall in %:\n";
    std::cout << "contrast ratio";
    for (const auto& w : WEATHERS) std::cout << std::setw(14) << w;
    std::cout << "   mean F1\n";

    size_t best = 0;
    double bestF1 = -1.0;
    for (size_t i = 0; i < configs.size(); ++i) {
        double sumF1 = 0.0;
        int n = 0;
        std::cout << std::setw(8) << configs[i].minContrast
                  << std::setw(6) << std::setprecision(2) << configs[i].minRatio;
        for (const auto& w : WEATHERS) {
            const Counts& c = onRoad[i][w];
            std::ostringstream cell;
            cell << std::fixed << std::setprecision(0) << c.precision() << " / " << c.recall();
            std::cout << std::setw(14) << cell.str();
            if (c.truth > 0) { sumF1 += c.f1(); ++n; }
        }
        const double meanF1 = n > 0 ? sumF1 / n : 0.0;
        std::cout << std::setw(10) << std::setprecision(1) << meanF1 << "\n";
        if (meanF1 > bestF1) { bestF1 = meanF1; best = i; }
    }

    // Details for the best setting
    std::cout << "\nBest setting: contrast " << configs[best].minContrast
              << ", ratio " << std::setprecision(2) << configs[best].minRatio << "\n";
    std::cout << "weather        precision road   precision all   recall\n" << std::setprecision(1);
    for (const auto& w : WEATHERS) {
        std::cout << std::left << std::setw(15) << w << std::right
                  << std::setw(12) << onRoad[best][w].precision() << " %"
                  << std::setw(14) << whole[best][w].precision() << " %"
                  << std::setw(9) << onRoad[best][w].recall() << " %\n";
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << totalFrames << " frames in " << seconds << " s\n";
    return 0;
}