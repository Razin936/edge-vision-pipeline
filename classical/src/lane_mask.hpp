// Lane-marking pixel mask on the bird's-eye view: thin bright stripes (white paint) or thin yellow stripes.
#pragma once
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace ev {

// Defaults chosen by grid search over 1,600 frames of the training towns (lane_eval)
struct LaneMaskConfig {
    int tophatWidthPx = 15;      // wider than a lane line (about 0.15 m = 3 px); 15 px = 0.75 m
    // White paint must be brighter than the road next to it by BOTH of these:
    int minContrast = 24;        // at least 24 grey levels (best in the grid search)
    double minRatio = 0.0;       // relative part (share of road brightness): tested, no gain, so off
    // Yellow paint
    int yellowHueMin = 15;       // OpenCV hue range is 0 to 180, yellow is about 30
    int yellowHueMax = 35;
    int yellowSatMin = 60;       // clearly coloured
    int yellowLightMin = 25;     // low, because yellow paint is dark at night
};

inline cv::Mat laneMask(const cv::Mat& bevBgr, const LaneMaskConfig& cfg = {}) {
    cv::Mat hls;
    cv::cvtColor(bevBgr, hls, cv::COLOR_BGR2HLS);
    std::vector<cv::Mat> channels;
    cv::split(hls, channels);    // 0 hue, 1 lightness, 2 saturation
    const cv::Mat& light = channels[1];

    const cv::Mat wide = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(cfg.tophatWidthPx, 1));

    // White paint: compare each pixel with the road next to it ("background" = thin bright things removed)
    cv::Mat background, contrast;
    cv::morphologyEx(light, background, cv::MORPH_OPEN, wide);
    cv::subtract(light, background, contrast);            // how much brighter than the road next to it

    cv::Mat needed, contrastF;
    background.convertTo(needed, CV_32F, cfg.minRatio);   // share of the road brightness ...
    cv::max(needed, static_cast<double>(cfg.minContrast), needed);  // ... but at least minContrast
    contrast.convertTo(contrastF, CV_32F);
    cv::Mat white;
    cv::compare(contrastF, needed, white, cv::CMP_GT);

    // Yellow paint: yellow colour AND narrow (removes yellow cars, which are about 1.8 m wide)
    cv::Mat yellowAll, yellowWide, yellow;
    cv::inRange(hls, cv::Scalar(cfg.yellowHueMin, cfg.yellowLightMin, cfg.yellowSatMin),
                cv::Scalar(cfg.yellowHueMax, 255, 255), yellowAll);
    cv::morphologyEx(yellowAll, yellowWide, cv::MORPH_OPEN, wide);  // yellow areas wider than 0.75 m
    cv::subtract(yellowAll, yellowWide, yellow);                    // keep only narrow yellow stripes

    cv::Mat mask;
    cv::bitwise_or(white, yellow, mask);

    // Remove specks: keep only structures at least 3 px (15 cm) long in driving direction
    const cv::Mat tall = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, tall);
    return mask;
}

}  // namespace ev