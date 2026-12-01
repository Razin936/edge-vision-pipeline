// YOLO26n detector on OpenVINO: letterbox preprocessing, inference, decoding and NMS.
// Matches Ultralytics: square input (800 x 800), grey padding (114), RGB, values 0..1.
// Model output [1, 4 + classes, N]: box centre x, centre y, width, height in input pixels,
// then one score per class (already passed through a sigmoid). N = 13125 candidate boxes.
#pragma once

#include <openvino/openvino.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

namespace ev {

struct Detection {
    int cls;
    float conf;
    cv::Rect2f box;   // original image pixels
};

struct StageTimes {
    double pre_ms = 0, infer_ms = 0, post_ms = 0;
};

struct Letterbox {
    float scale = 1.0f;
    int left = 0, top = 0;
};

class YoloOpenVINO {
public:
    YoloOpenVINO(const std::string& xml, const std::string& device, const std::string& cache_dir = "",
                 float conf = 0.25f, float iou = 0.7f, int max_det = 300)
        : conf_(conf), iou_(iou), max_det_(max_det) {
        if (!cache_dir.empty()) core_.set_property(ov::cache_dir(cache_dir));   // faster start next time
        auto model = core_.read_model(xml);
        size_ = static_cast<int>(model->input().get_shape()[3]);                // input {1, 3, H, W}
        compiled_ = core_.compile_model(model, device,
                                        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        request_ = compiled_.create_infer_request();
    }

    int input_size() const { return size_; }

    std::vector<Detection> detect(const cv::Mat& bgr, StageTimes* times = nullptr) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        const Letterbox lb = preprocess(bgr);
        const auto t1 = clock::now();
        request_.infer();
        const auto t2 = clock::now();
        std::vector<Detection> dets = postprocess(lb, bgr.cols, bgr.rows);
        const auto t3 = clock::now();
        if (times) {
            times->pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times->infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            times->post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
        return dets;
    }

private:
    // Keep aspect ratio, pad to size x size with grey, BGR -> RGB, 0..1, written straight into the input tensor
    Letterbox preprocess(const cv::Mat& bgr) {
        Letterbox lb;
        lb.scale = std::min(static_cast<float>(size_) / bgr.rows, static_cast<float>(size_) / bgr.cols);
        const int new_w = static_cast<int>(std::lround(bgr.cols * lb.scale));
        const int new_h = static_cast<int>(std::lround(bgr.rows * lb.scale));
        const float dw = (size_ - new_w) / 2.0f, dh = (size_ - new_h) / 2.0f;
        lb.left = static_cast<int>(std::lround(dw - 0.1f));
        lb.top = static_cast<int>(std::lround(dh - 0.1f));
        const int right = static_cast<int>(std::lround(dw + 0.1f));
        const int bottom = static_cast<int>(std::lround(dh + 0.1f));

        cv::Mat resized = bgr;
        if (new_w != bgr.cols || new_h != bgr.rows)
            cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
        cv::copyMakeBorder(resized, padded_, lb.top, bottom, lb.left, right, cv::BORDER_CONSTANT,
                           cv::Scalar(114, 114, 114));
        cv::cvtColor(padded_, rgb_, cv::COLOR_BGR2RGB);
        rgb_.convertTo(rgbf_, CV_32FC3, 1.0 / 255.0);

        float* data = request_.get_input_tensor().data<float>();
        std::vector<cv::Mat> planes;   // three views into the tensor memory: R plane, G plane, B plane
        for (int c = 0; c < 3; ++c)
            planes.emplace_back(size_, size_, CV_32FC1, data + static_cast<size_t>(c) * size_ * size_);
        cv::split(rgbf_, planes);      // interleaved RGB (HWC) -> planes (CHW), no extra copy
        return lb;
    }

    // Best class per candidate, confidence threshold, NMS per class, then back to original image pixels
    std::vector<Detection> postprocess(const Letterbox& lb, int img_w, int img_h) {
        const ov::Tensor out = request_.get_output_tensor(0);
        const auto shape = out.get_shape();                  // {1, 4 + classes, N}
        const int classes = static_cast<int>(shape[1]) - 4;
        const int n = static_cast<int>(shape[2]);
        const float* o = out.data<const float>();

        std::vector<Detection> candidates;
        for (int j = 0; j < n; ++j) {
            int best = 0;
            float score = o[4 * n + j];
            for (int c = 1; c < classes; ++c) {
                const float s = o[(4 + c) * n + j];
                if (s > score) { score = s; best = c; }
            }
            if (score <= conf_) continue;
            const float cx = o[j], cy = o[n + j], w = o[2 * n + j], h = o[3 * n + j];
            const cv::Point2f p1((cx - w / 2 - lb.left) / lb.scale, (cy - h / 2 - lb.top) / lb.scale);
            const cv::Point2f p2((cx + w / 2 - lb.left) / lb.scale, (cy + h / 2 - lb.top) / lb.scale);
            candidates.push_back({best, score, cv::Rect2f(p1, p2)});
        }

        std::vector<Detection> kept = nms(std::move(candidates));
        for (auto& d : kept) {   // clip to the image after NMS, as Ultralytics does
            const float x1 = std::clamp(d.box.x, 0.0f, static_cast<float>(img_w));
            const float y1 = std::clamp(d.box.y, 0.0f, static_cast<float>(img_h));
            const float x2 = std::clamp(d.box.x + d.box.width, 0.0f, static_cast<float>(img_w));
            const float y2 = std::clamp(d.box.y + d.box.height, 0.0f, static_cast<float>(img_h));
            d.box = cv::Rect2f(cv::Point2f(x1, y1), cv::Point2f(x2, y2));
        }
        return kept;
    }

    // Greedy non-maximum suppression per class: keep the most confident box, drop same-class boxes that overlap it
    std::vector<Detection> nms(std::vector<Detection> cand) const {
        std::sort(cand.begin(), cand.end(), [](const Detection& a, const Detection& b) { return a.conf > b.conf; });
        std::vector<Detection> keep;
        std::vector<bool> removed(cand.size(), false);
        for (size_t i = 0; i < cand.size() && static_cast<int>(keep.size()) < max_det_; ++i) {
            if (removed[i]) continue;
            keep.push_back(cand[i]);
            for (size_t k = i + 1; k < cand.size(); ++k)
                if (!removed[k] && cand[k].cls == cand[i].cls && iou(cand[i].box, cand[k].box) > iou_)
                    removed[k] = true;
        }
        return keep;
    }

    static float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
        const float inter = (a & b).area();
        return inter / (a.area() + b.area() - inter + 1e-9f);
    }

    ov::Core core_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    int size_ = 800;
    float conf_, iou_;
    int max_det_;
    cv::Mat padded_, rgb_, rgbf_;   // reused buffers: no new memory per frame
};

}  // namespace ev