// TLNet traffic-light state classifier on OpenVINO: crop -> 32 x 64, BGR, 0..1 -> red, yellow, green, back.
// Same preprocessing as training (ml/tl_model.py); the -0.5 is inside the model.
// The batch size is flexible: all traffic lights of a frame are classified in one call.
#pragma once

#include <openvino/openvino.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace ev {

inline const std::array<const char*, 4> TL_STATES = {"red", "yellow", "green", "back"};

struct TLState {
    int label;
    float prob;
};

// Cut out a box with a border of `margin` x the longer box side (as in carla_tools/extract_tl_crops.py)
inline cv::Mat crop_with_margin(const cv::Mat& image, const cv::Rect2f& box, float margin = 0.25f) {
    const int pad = static_cast<int>(std::lround(margin * std::max(box.width, box.height)));
    const int x1 = std::max(0, static_cast<int>(std::floor(box.x)) - pad);
    const int y1 = std::max(0, static_cast<int>(std::floor(box.y)) - pad);
    const int x2 = std::min(image.cols, static_cast<int>(std::ceil(box.x + box.width)) + pad);
    const int y2 = std::min(image.rows, static_cast<int>(std::ceil(box.y + box.height)) + pad);
    return image(cv::Rect(x1, y1, std::max(1, x2 - x1), std::max(1, y2 - y1)));
}

class TLClassifierOpenVINO {
public:
    explicit TLClassifierOpenVINO(const std::string& xml, const std::string& device = "CPU") {
        compiled_ = core_.compile_model(xml, device,
                                        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        request_ = compiled_.create_infer_request();
    }

    std::vector<TLState> classify(const std::vector<cv::Mat>& crops) {
        std::vector<TLState> out;
        if (crops.empty()) return out;
        const size_t n = crops.size();
        ov::Tensor input(ov::element::f32, ov::Shape{n, 3, static_cast<size_t>(H), static_cast<size_t>(W)});
        float* data = input.data<float>();
        cv::Mat resized, scaled;
        for (size_t i = 0; i < n; ++i) {
            cv::resize(crops[i], resized, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
            resized.convertTo(scaled, CV_32FC3, 1.0 / 255.0);
            std::vector<cv::Mat> planes;   // views into the tensor: B, G, R planes of crop i (BGR as in training)
            for (int c = 0; c < 3; ++c)
                planes.emplace_back(H, W, CV_32FC1, data + (i * 3 + c) * static_cast<size_t>(H * W));
            cv::split(scaled, planes);
        }
        request_.set_input_tensor(input);
        request_.infer();
        const float* logits = request_.get_output_tensor().data<const float>();
        for (size_t i = 0; i < n; ++i) {
            const float* l = logits + i * 4;
            const int best = static_cast<int>(std::max_element(l, l + 4) - l);
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) sum += std::exp(l[k] - l[best]);
            out.push_back({best, 1.0f / sum});   // softmax probability of the chosen state
        }
        return out;
    }

private:
    static constexpr int W = 32, H = 64;
    ov::Core core_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
};

}  // namespace ev