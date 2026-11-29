// Evaluates the full lane detection (warp, mask, line search, fit) against CARLA ground truth, per weather.
// For each detected line: is it on real paint, and how far (cm) is it from the paint centre at 5, 10, 20 m.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"
#include "lane_fit.hpp"
#include "lane_mask.hpp"

namespace fs = std::filesystem;

namespace {

constexpr int ROAD_LINE_TAG = 24;
constexpr double ON_PAINT_M = 0.3;       // a detected line is correct if within 30 cm of true paint
constexpr double MATCH_RANGE_M = 1.0;    // true paint further than 1 m away belongs to another line
constexpr double ROW_BAND_M = 0.75;      // look for true paint within +-0.75 m of each distance
constexpr int MIN_TRUTH_PIXELS = 20;     // true paint pixels needed to say "a line exists here"
const std::vector<double> DISTANCES = {5.0, 10.0, 20.0};
const std::vector<double> CHECK_DISTANCES = {4.0, 6.0, 8.0};   // near distances for the "on paint" check
const std::vector<std::string> WEATHERS = {"clear_noon", "clear_sunset", "fog", "rain_noon", "rain_night"};

struct Stats {
    int truthLines = 0;   // own-lane lines present in ground truth
    int found = 0;        // lines reported by the detector
    int onPaint = 0;      // reported lines within ON_PAINT_M of true paint
    std::map<double, std::vector<double>> errorsCm;   // per distance, lines on paint only
};

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5));
    return v[i];
}

// Centre x (metres) of the true paint closest to x around distance z; none if further than MATCH_RANGE_M
std::optional<double> truePaintNear(const cv::Mat& truth, const ev::BevConfig& bev, double x, double z) {
    const int r0 = std::max(0, cvRound(ev::zToRow(bev, z + ROW_BAND_M)));
    const int r1 = std::min(truth.rows, cvRound(ev::zToRow(bev, z - ROW_BAND_M)));
    std::vector<double> xs;
    for (int r = r0; r < r1; ++r) {
        const uchar* row = truth.ptr<uchar>(r);
        for (int c = 0; c < truth.cols; ++c) {
            if (row[c]) xs.push_back(ev::colToX(bev, c));
        }
    }
    double bestDist = 1e9, nearest = 0.0;
    for (double v : xs) {
        if (std::abs(v - x) < bestDist) { bestDist = std::abs(v - x); nearest = v; }
    }
    if (bestDist > MATCH_RANGE_M) return std::nullopt;
    double sum = 0.0;   // centre of that paint stripe: mean of its pixels within 15 cm
    int n = 0;
    for (double v : xs) {
        if (std::abs(v - nearest) <= 0.15) { sum += v; ++n; }
    }
    return sum / n;
}

// Does ground truth have paint in the search corridor on this side (same region as the start search)?
bool truthLineOnSide(const cv::Mat& truth, const ev::BevConfig& bev, const ev::LaneFitConfig& cfg, bool left) {
    const double xFrom = left ? -cfg.searchOuterM : cfg.searchInnerM;
    const double xTo = left ? -cfg.searchInnerM : cfg.searchOuterM;
    const int c0 = std::max(0, cvRound(ev::xToCol(bev, xFrom)));
    const int c1 = std::min(truth.cols, cvRound(ev::xToCol(bev, xTo)));
    const int r0 = std::max(0, cvRound(ev::zToRow(bev, cfg.startFarM)));
    if (c1 <= c0 || r0 >= truth.rows) return false;
    return cv::countNonZero(truth(cv::Rect(c0, r0, c1 - c0, truth.rows - r0))) >= MIN_TRUTH_PIXELS;
}

void scoreLine(const std::optional<ev::LaneLine>& line, bool truthPresent, const cv::Mat& truth,
               const ev::BevConfig& bev, Stats& s) {
    if (truthPresent) ++s.truthLines;
    if (!line) return;
    ++s.found;

    // On paint? Use the first near distance where true paint exists (dashed lines have gaps)
    bool onPaint = false;
    for (double z : CHECK_DISTANCES) {
        if (auto t = truePaintNear(truth, bev, line->x(z), z)) {
            onPaint = std::abs(*t - line->x(z)) <= ON_PAINT_M;
            break;
        }
    }
    if (!onPaint) return;
    ++s.onPaint;
    for (double z : DISTANCES) {
        if (auto t = truePaintNear(truth, bev, line->x(z), z)) {
            s.errorsCm[z].push_back(100.0 * std::abs(*t - line->x(z)));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: lane_line_eval <raw_folder> <town> [<town> ...]\n"
                  << "Example: lane_line_eval data\\raw Town03 Town04 Town05 Town10HD\n";
        return 1;
    }

    // Newest run per town and weather (folder names start with a time stamp)
    std::map<std::string, fs::path> runs;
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

    const ev::CameraModel cam;
    const ev::BevConfig bev;
    const ev::LaneMaskConfig maskCfg;
    const ev::LaneFitConfig fitCfg;
    std::map<std::string, Stats> stats;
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
            if (valid.empty()) valid = ev::visibleArea(rgb.size(), cam, bev);

            // Detection (no ground truth used here)
            cv::Mat top = ev::warpToBev(rgb, cam, bev);
            cv::Mat mask = ev::laneMask(top, maskCfg);
            cv::bitwise_and(mask, valid, mask);
            const ev::LaneResult lanes = ev::findLanes(mask, bev, fitCfg);

            // Ground truth: road-marking pixels in the same top view
            cv::Mat tags, truth;
            cv::extractChannel(ev::warpToBev(semantic, cam, bev, cv::INTER_NEAREST), tags, 2);
            cv::compare(tags, ROAD_LINE_TAG, truth, cv::CMP_EQ);
            cv::bitwise_and(truth, valid, truth);

            Stats& s = stats[weather];
            scoreLine(lanes.left, truthLineOnSide(truth, bev, fitCfg, true), truth, bev, s);
            scoreLine(lanes.right, truthLineOnSide(truth, bev, fitCfg, false), truth, bev, s);
            ++totalFrames;
        }
        std::cout << key << ": " << frames.size() << " frames\n";
    }

    std::cout << std::fixed << std::setprecision(0)
              << "\nweather       true  found  on paint  wrong  recall   median error cm at 5/10/20 m   p95 at 5 m\n";
    for (const auto& w : WEATHERS) {
        const Stats& s = stats[w];
        const double recall = s.truthLines > 0 ? 100.0 * s.onPaint / s.truthLines : 0.0;
        const auto med = [&](double z) {
            auto it = s.errorsCm.find(z);
            return it == s.errorsCm.end() ? -1.0 : percentile(it->second, 0.5);
        };
        const auto it5 = s.errorsCm.find(5.0);
        const double p95 = it5 == s.errorsCm.end() ? -1.0 : percentile(it5->second, 0.95);
        std::cout << std::left << std::setw(13) << w << std::right
                  << std::setw(5) << s.truthLines << std::setw(7) << s.found
                  << std::setw(10) << s.onPaint << std::setw(7) << (s.found - s.onPaint)
                  << std::setw(7) << recall << " %"
                  << std::setw(12) << med(5.0) << " / " << med(10.0) << " / " << med(20.0)
                  << std::setw(18) << p95 << "\n";
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << totalFrames << " frames in " << std::setprecision(1) << seconds << " s\n";
    return 0;
}