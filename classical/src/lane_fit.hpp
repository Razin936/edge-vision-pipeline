// Lane line search on the bird's-eye mask: start points from a column histogram, sliding windows,
// then a polynomial fit x = a z^2 + b z + c in metres (x to the right, z ahead of the camera).
// Afterwards, plausibility checks remove lines that cannot be real lane lines.
#pragma once
#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "ipm.hpp"

namespace ev {

struct LaneFitConfig {
    double searchInnerM = 0.5;      // own-lane lines are searched 0.5 to 3.0 m left and right of the camera
    double searchOuterM = 3.0;
    double startFarM = 10.0;        // start points come from the paint between near_m and 10 m ahead
    double minStartPixels = 15.0;   // paint pixels per column (smoothed) needed for a start point
    double windowHeightM = 1.5;     // sliding window: 1.5 m long ...
    double windowHalfWidthM = 0.5;  // ... and 1 m wide
    double lineHalfWidthM = 0.2;    // inside a window, only paint within 0.2 m of the densest column counts
    double farM = 25.0;             // follow the line up to 25 m ahead
    int minWindowPixels = 20;       // a window re-centres only if it holds this many paint pixels
    int minPoints = 60;             // paint pixels needed for a valid line
    double maxResidualM = 0.3;      // points further than this from the first fit are dropped
    double minSpanForCurveM = 8.0;  // fit a curve only if the points cover at least 8 m, else a straight line
};

// What to do when the two lines together are not a plausible lane
enum class ConflictPolicy { Off, DropWeaker, DropBoth };

struct PlausibilityConfig {
    double minRadiusM = 15.0;       // curves tighter than this at 10 m are bad fits, not roads
    double minWidthM = 2.5;         // lane width at 5 m must be 2.5 to 4.5 m
    double maxWidthM = 4.5;
    double maxWidthChangeM = 0.6;   // parallel: width at 10 and 15 m within 0.6 m of the width at 5 m,
                                    // checked only where both lines have paint (no judging extrapolation)
    ConflictPolicy policy = ConflictPolicy::Off;   // measured: removes ~3 correct lines per wrong one, so off
};

// One lane line: x = a z^2 + b z + c (metres)
struct LaneLine {
    double a = 0.0, b = 0.0, c = 0.0;
    double maxZ = 0.0;                 // farthest paint point used for the fit: the line is supported up to here
    std::vector<cv::Point2d> points;   // paint points used for the fit, (x, z) in metres
    std::vector<cv::Rect> windows;     // search windows in bird's-eye pixels, for drawing
    double x(double z) const { return (a * z + b) * z + c; }
    // Radius of the curve at distance z (1e9 = straight)
    double radius(double z) const {
        const double slope = 2.0 * a * z + b;
        return std::abs(a) < 1e-9 ? 1e9 : std::pow(1.0 + slope * slope, 1.5) / std::abs(2.0 * a);
    }
};

struct LaneResult {
    std::optional<LaneLine> left, right;
};

// Bird's-eye pixel <-> metres (same convention as bevToImageHomography)
inline double colToX(const BevConfig& bev, double col) { return col / bev.px_per_m - bev.lateral_m; }
inline double rowToZ(const BevConfig& bev, double row) { return bev.far_m - row / bev.px_per_m; }
inline double xToCol(const BevConfig& bev, double x) { return (x + bev.lateral_m) * bev.px_per_m; }
inline double zToRow(const BevConfig& bev, double z) { return (bev.far_m - z) * bev.px_per_m; }

// Part of the bird's-eye view the camera really sees (no black triangles), shrunk by 2 px
inline cv::Mat visibleArea(cv::Size imageSize, const CameraModel& cam, const BevConfig& bev) {
    cv::Mat seen(imageSize, CV_8U, cv::Scalar(255));
    cv::Mat valid = warpToBev(seen, cam, bev, cv::INTER_NEAREST);
    cv::erode(valid, valid, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    return valid;
}

// Least-squares fit; straight line if the points cover less than minSpanForCurveM
inline bool fitLine(const std::vector<cv::Point2d>& pts, const LaneFitConfig& cfg, LaneLine& line) {
    if (pts.size() < 3) return false;
    const auto [lo, hi] = std::minmax_element(pts.begin(), pts.end(),
        [](const cv::Point2d& p, const cv::Point2d& q) { return p.y < q.y; });
    const bool curve = (hi->y - lo->y) >= cfg.minSpanForCurveM;

    const int n = static_cast<int>(pts.size());
    cv::Mat A(n, curve ? 3 : 2, CV_64F), xs(n, 1, CV_64F);
    for (int i = 0; i < n; ++i) {
        const double z = pts[i].y;
        int k = 0;
        if (curve) A.at<double>(i, k++) = z * z;
        A.at<double>(i, k++) = z;
        A.at<double>(i, k) = 1.0;
        xs.at<double>(i) = pts[i].x;
    }
    cv::Mat coef;
    if (!cv::solve(A, xs, coef, cv::DECOMP_SVD)) return false;
    line.a = curve ? coef.at<double>(0) : 0.0;
    line.b = coef.at<double>(curve ? 1 : 0);
    line.c = coef.at<double>(curve ? 2 : 1);
    line.maxZ = hi->y;
    return true;
}

// Column with the most paint inside a region (smoothed over 3 or 5 columns); returns -1 if empty
inline int densestColumn(const cv::Mat& mask, const cv::Rect& region, int smoothWidth, double* peakValue) {
    cv::Mat counts, smooth;
    cv::reduce(mask(region) / 255, counts, 0, cv::REDUCE_SUM, CV_32F);   // paint pixels per column
    cv::blur(counts, smooth, cv::Size(smoothWidth, 1));                 // a 3 px wide line gives one peak
    double maxVal = 0.0;
    cv::Point maxLoc;
    cv::minMaxLoc(smooth, nullptr, &maxVal, nullptr, &maxLoc);
    if (peakValue) *peakValue = maxVal;
    return maxVal > 0.0 ? region.x + maxLoc.x : -1;
}

// Start column on one side of the camera, from the paint in the near range (-1 if none)
inline int findStart(const cv::Mat& mask, const BevConfig& bev, const LaneFitConfig& cfg, bool leftSide) {
    const double xFrom = leftSide ? -cfg.searchOuterM : cfg.searchInnerM;
    const double xTo = leftSide ? -cfg.searchInnerM : cfg.searchOuterM;
    const int c0 = std::max(0, cvRound(xToCol(bev, xFrom)));
    const int c1 = std::min(mask.cols, cvRound(xToCol(bev, xTo)));
    const int r0 = std::max(0, cvRound(zToRow(bev, cfg.startFarM)));
    if (c1 - c0 < 5 || r0 >= mask.rows) return -1;

    double peak = 0.0;
    const int col = densestColumn(mask, cv::Rect(c0, r0, c1 - c0, mask.rows - r0), 5, &peak);
    return peak >= cfg.minStartPixels ? col : -1;
}

// Follow one line upward with sliding windows, then fit it (two passes, outliers removed)
inline std::optional<LaneLine> traceLine(const cv::Mat& mask, const BevConfig& bev,
                                         const LaneFitConfig& cfg, int startCol) {
    const int winH = std::max(1, cvRound(cfg.windowHeightM * bev.px_per_m));
    const int halfW = std::max(1, cvRound(cfg.windowHalfWidthM * bev.px_per_m));
    const int lineHalf = std::max(1, cvRound(cfg.lineHalfWidthM * bev.px_per_m));
    const int topRow = std::max(0, cvRound(zToRow(bev, cfg.farM)));
    const cv::Rect image(0, 0, mask.cols, mask.rows);

    LaneLine line;
    std::vector<cv::Point2d> pts;
    int centre = startCol;
    int shift = 0;   // last sideways step: keeps following a curve through gaps in dashed lines
    for (int bottom = mask.rows; bottom - winH >= topRow; bottom -= winH) {
        const cv::Rect win = cv::Rect(centre - halfW, bottom - winH, 2 * halfW + 1, winH) & image;
        if (win.area() == 0) break;
        line.windows.push_back(win);

        // Densest column in the window = the line; spread-out clutter does not move it
        const int peakCol = densestColumn(mask, win, 3, nullptr);
        std::vector<cv::Point> paint;
        cv::Rect band;
        if (peakCol >= 0) {
            band = cv::Rect(peakCol - lineHalf, win.y, 2 * lineHalf + 1, win.height) & win;
            cv::findNonZero(mask(band), paint);
        }
        if (static_cast<int>(paint.size()) >= cfg.minWindowPixels) {
            for (const auto& p : paint) {
                pts.emplace_back(colToX(bev, p.x + band.x), rowToZ(bev, p.y + band.y));
            }
            shift = std::clamp(peakCol - centre, -halfW, halfW);
            centre = peakCol;
        } else {
            centre += shift;
        }
    }

    if (static_cast<int>(pts.size()) < cfg.minPoints || !fitLine(pts, cfg, line)) return std::nullopt;
    std::vector<cv::Point2d> inliers;
    for (const auto& p : pts) {
        if (std::abs(line.x(p.y) - p.x) <= cfg.maxResidualM) inliers.push_back(p);
    }
    if (static_cast<int>(inliers.size()) < cfg.minPoints || !fitLine(inliers, cfg, line)) return std::nullopt;
    line.points = std::move(inliers);
    return line;
}

// Left and right line of the own lane
inline LaneResult findLanes(const cv::Mat& mask, const BevConfig& bev, const LaneFitConfig& cfg = {}) {
    LaneResult result;
    if (const int col = findStart(mask, bev, cfg, true); col >= 0) result.left = traceLine(mask, bev, cfg, col);
    if (const int col = findStart(mask, bev, cfg, false); col >= 0) result.right = traceLine(mask, bev, cfg, col);
    return result;
}

// Removes lines that cannot be real lane lines. Returns the reasons ("" if nothing was removed).
inline std::string applyPlausibility(LaneResult& lanes, const PlausibilityConfig& cfg) {
    if (cfg.policy == ConflictPolicy::Off) return "";
    std::string reasons;

    // Single line: not too curved
    if (lanes.left && lanes.left->radius(10.0) < cfg.minRadiusM) {
        lanes.left.reset();
        reasons += "left too curved; ";
    }
    if (lanes.right && lanes.right->radius(10.0) < cfg.minRadiusM) {
        lanes.right.reset();
        reasons += "right too curved; ";
    }

    // Pair: realistic width and roughly parallel, only where both lines are supported by paint
    if (lanes.left && lanes.right) {
        const double width5 = lanes.right->x(5.0) - lanes.left->x(5.0);
        const double supported = std::min(lanes.left->maxZ, lanes.right->maxZ);
        bool plausible = width5 >= cfg.minWidthM && width5 <= cfg.maxWidthM;
        for (double z : {10.0, 15.0}) {
            if (z > supported) continue;   // beyond the paint of one line: extrapolation, do not judge
            const double width = lanes.right->x(z) - lanes.left->x(z);
            if (std::abs(width - width5) > cfg.maxWidthChangeM) plausible = false;
        }
        if (!plausible) {
            reasons += "width or parallel check failed; ";
            if (cfg.policy == ConflictPolicy::DropBoth) {
                lanes.left.reset();
                lanes.right.reset();
            } else if (lanes.left->points.size() < lanes.right->points.size()) {
                lanes.left.reset();
            } else {
                lanes.right.reset();
            }
        }
    }
    return reasons;
}

}  // namespace ev