// YOLO26n detector on TensorRT (Jetson): letterbox preprocessing, inference, decoding and NMS.
// Port of inference/src/yolo_openvino.hpp: identical preprocessing and postprocessing, only the
// inference engine differs. Square input (800 x 800), grey padding (114), RGB, values 0..1.
// Preprocessing runs either on the ARM CPU (OpenCV, as on the laptop) or on the GPU (own CUDA kernel).
// Model output [1, 4 + classes, N]: box centre x, centre y, width, height in input pixels,
// then one score per class (already passed through a sigmoid). N = 13125 candidate boxes.
#pragma once

#include "preprocess_cuda.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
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
    int left = 0, top = 0, new_w = 0, new_h = 0, right = 0, bottom = 0;
};

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// TensorRT reports through a logger: print warnings and errors only
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << "\n";
    }
};

class YoloTensorRT {
public:
    // gpu_preprocess: false = OpenCV on the ARM CPU, true = own CUDA kernel on the GPU
    YoloTensorRT(const std::string& engine_path, bool gpu_preprocess, float conf = 0.25f, float iou = 0.7f,
                 int max_det = 300)
        : gpu_pre_(gpu_preprocess), conf_(conf), iou_(iou), max_det_(max_det) {
        std::ifstream file(engine_path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot open engine file " + engine_path);
        const std::vector<char> blob((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) throw std::runtime_error("Cannot load engine " + engine_path);
        context_.reset(engine_->createExecutionContext());
        if (engine_->getNbBindings() != 2) throw std::runtime_error("Expected one input and one output");

        in_ = engine_->getBindingIndex("images");
        out_ = engine_->getBindingIndex("output0");
        if (in_ < 0 || out_ < 0) throw std::runtime_error("Engine has no 'images' or 'output0' binding");
        const nvinfer1::Dims in_dims = engine_->getBindingDimensions(in_);     // {1, 3, H, W}
        const nvinfer1::Dims out_dims = engine_->getBindingDimensions(out_);   // {1, 4 + classes, N}
        size_ = in_dims.d[3];
        rows_ = out_dims.d[1];
        n_ = out_dims.d[2];

        input_host_.resize(static_cast<size_t>(3) * size_ * size_);
        output_host_.resize(static_cast<size_t>(rows_) * n_);
        check_cuda(cudaMalloc(&buffers_[in_], input_host_.size() * sizeof(float)), "cudaMalloc input");
        check_cuda(cudaMalloc(&buffers_[out_], output_host_.size() * sizeof(float)), "cudaMalloc output");
    }

    ~YoloTensorRT() {
        cudaFree(buffers_[0]);
        cudaFree(buffers_[1]);
        cudaFree(image_dev_);
    }
    YoloTensorRT(const YoloTensorRT&) = delete;
    YoloTensorRT& operator=(const YoloTensorRT&) = delete;

    int input_size() const { return size_; }

    std::vector<Detection> detect(const cv::Mat& bgr, StageTimes* times = nullptr) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        const Letterbox lb = gpu_pre_ ? preprocess_gpu(bgr) : preprocess_cpu(bgr);
        const auto t1 = clock::now();
        infer();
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
    // Scale and padding of the letterbox (same rounding as Ultralytics)
    Letterbox geometry(const cv::Mat& bgr) const {
        Letterbox lb;
        lb.scale = std::min(static_cast<float>(size_) / bgr.rows, static_cast<float>(size_) / bgr.cols);
        lb.new_w = static_cast<int>(std::lround(bgr.cols * lb.scale));
        lb.new_h = static_cast<int>(std::lround(bgr.rows * lb.scale));
        const float dw = (size_ - lb.new_w) / 2.0f, dh = (size_ - lb.new_h) / 2.0f;
        lb.left = static_cast<int>(std::lround(dw - 0.1f));
        lb.top = static_cast<int>(std::lround(dh - 0.1f));
        lb.right = static_cast<int>(std::lround(dw + 0.1f));
        lb.bottom = static_cast<int>(std::lround(dh + 0.1f));
        return lb;
    }

    // CPU path: pad, BGR -> RGB, 0..1 with OpenCV, written into the host buffer as CHW, then copied to the GPU
    Letterbox preprocess_cpu(const cv::Mat& bgr) {
        const Letterbox lb = geometry(bgr);
        cv::Mat resized = bgr;
        if (lb.new_w != bgr.cols || lb.new_h != bgr.rows)
            cv::resize(bgr, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
        cv::copyMakeBorder(resized, padded_, lb.top, lb.bottom, lb.left, lb.right, cv::BORDER_CONSTANT,
                           cv::Scalar(114, 114, 114));
        cv::cvtColor(padded_, rgb_, cv::COLOR_BGR2RGB);
        rgb_.convertTo(rgbf_, CV_32FC3, 1.0 / 255.0);

        float* data = input_host_.data();
        std::vector<cv::Mat> planes;   // three views into the host buffer: R plane, G plane, B plane
        for (int c = 0; c < 3; ++c)
            planes.emplace_back(size_, size_, CV_32FC1, data + static_cast<size_t>(c) * size_ * size_);
        cv::split(rgbf_, planes);      // interleaved RGB (HWC) -> planes (CHW)
        check_cuda(cudaMemcpy(buffers_[in_], input_host_.data(), input_host_.size() * sizeof(float),
                              cudaMemcpyHostToDevice), "copy input to GPU");
        return lb;
    }

    // GPU path: copy only the raw BGR image (5x smaller than the float tensor), the CUDA kernel does the rest
    Letterbox preprocess_gpu(const cv::Mat& bgr) {
        const Letterbox lb = geometry(bgr);
        const size_t bytes = static_cast<size_t>(bgr.rows) * bgr.cols * 3;
        if (bytes > image_bytes_) {   // (re)allocate only when a larger image arrives
            cudaFree(image_dev_);
            check_cuda(cudaMalloc(&image_dev_, bytes), "cudaMalloc image");
            image_bytes_ = bytes;
        }
        const int step = bgr.cols * 3;   // rows stored without gaps on the GPU
        check_cuda(cudaMemcpy2D(image_dev_, step, bgr.data, bgr.step, step, bgr.rows, cudaMemcpyHostToDevice),
                   "copy image to GPU");
        launch_letterbox(static_cast<unsigned char*>(image_dev_), bgr.cols, bgr.rows, step,
                         static_cast<float*>(buffers_[in_]), size_, lb.scale, lb.left, lb.top, lb.new_w, lb.new_h);
        check_cuda(cudaGetLastError(), "letterbox kernel launch");
        check_cuda(cudaDeviceSynchronize(), "letterbox kernel");   // finish before timing stops
        return lb;
    }

    // Run the engine on the input already on the GPU, copy the raw output back
    void infer() {
        if (!context_->executeV2(buffers_)) throw std::runtime_error("TensorRT inference failed");
        check_cuda(cudaMemcpy(output_host_.data(), buffers_[out_], output_host_.size() * sizeof(float),
                              cudaMemcpyDeviceToHost), "copy output from GPU");
    }

    // Best class per candidate, confidence threshold, NMS per class, then back to original image pixels
    std::vector<Detection> postprocess(const Letterbox& lb, int img_w, int img_h) {
        const int classes = rows_ - 4;
        const int n = n_;
        const float* o = output_host_.data();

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

    TrtLogger logger_;                                    // must outlive runtime, engine and context
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    void* buffers_[2] = {nullptr, nullptr};               // GPU memory for input and output
    void* image_dev_ = nullptr;                           // GPU memory for the raw BGR image (GPU path)
    size_t image_bytes_ = 0;
    int in_ = 0, out_ = 1;
    int size_ = 800, rows_ = 10, n_ = 13125;
    bool gpu_pre_;
    float conf_, iou_;
    int max_det_;
    std::vector<float> input_host_, output_host_;          // CPU copies of input and output
    cv::Mat padded_, rgb_, rgbf_;                          // reused buffers: no new memory per frame
};

}  // namespace ev