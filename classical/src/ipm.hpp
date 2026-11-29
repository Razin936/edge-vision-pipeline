// Inverse perspective mapping (bird's-eye view) for a forward-looking pinhole camera over a flat road.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace ev {

// Pinhole camera looking straight ahead (no pitch, no roll), mounted above a flat road.
// Values match meta.json of the CARLA recordings.
struct CameraModel {
    double fx = 400.0, fy = 400.0;   // focal length in pixels (800 px wide, FOV 90 degrees)
    double cx = 400.0, cy = 300.0;   // principal point (image centre)
    double height_m = 1.4;           // camera height above the road
};

// Road area shown in the bird's-eye image.
struct BevConfig {
    double lateral_m = 8.0;    // metres to the left and to the right of the camera
    double near_m = 3.0;       // closest distance ahead
    double far_m = 30.0;       // farthest distance ahead
    double px_per_m = 20.0;    // resolution of the bird's-eye image

    cv::Size size() const {
        return {static_cast<int>(2.0 * lateral_m * px_per_m),
                static_cast<int>((far_m - near_m) * px_per_m)};
    }
};

// Road point (X to the right, Z ahead, in metres) -> camera image pixel.
inline cv::Point2d groundToImage(const CameraModel& cam, double x_m, double z_m) {
    return {cam.fx * x_m / z_m + cam.cx, cam.fy * cam.height_m / z_m + cam.cy};
}

// Homography that maps a bird's-eye pixel to the matching camera image pixel.
inline cv::Matx33d bevToImageHomography(const CameraModel& cam, const BevConfig& bev) {
    const double s = bev.px_per_m;
    // bird's-eye pixel (bx, by) -> road point (X, Z); far away is at the top (by = 0)
    const cv::Matx33d bevToGround(1.0 / s, 0.0, -bev.lateral_m,
                                  0.0, -1.0 / s, bev.far_m,
                                  0.0, 0.0, 1.0);
    // road point (X, Z, 1) -> image pixel (u, v, 1) for a flat road height_m below the camera
    const cv::Matx33d groundToImg(cam.fx, cam.cx, 0.0,
                                  0.0, cam.cy, cam.fy * cam.height_m,
                                  0.0, 1.0, 0.0);
    return groundToImg * bevToGround;
}

// Warp a camera image into the bird's-eye view.
// Use cv::INTER_NEAREST for label images (semantic masks) so class ids are not blended.
inline cv::Mat warpToBev(const cv::Mat& image, const CameraModel& cam, const BevConfig& bev,
                         int interpolation = cv::INTER_LINEAR) {
    cv::Mat out;
    cv::warpPerspective(image, out, cv::Mat(bevToImageHomography(cam, bev)), bev.size(),
                        interpolation | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT,
                        cv::Scalar::all(0));
    return out;
}

}  // namespace ev