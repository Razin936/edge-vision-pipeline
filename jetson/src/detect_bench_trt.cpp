// Run the YOLO TensorRT detector over a folder of images on the Jetson: timing per stage and all detections as CSV.
// Same CSV format as inference/src/detect_bench.cpp (OpenVINO), so ml/parity_cpp.py can compare both.
// Usage: detect_bench_trt <model.engine> <image folder> <max images> <detections.csv> [cpu|gpu]
//   cpu = preprocessing with OpenCV on the ARM CPU (default), gpu = own CUDA kernel.
// Reading the image from disk is not timed (in a car the frame comes from the camera in memory).
#include "yolo_tensorrt.hpp"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>

static const char* CLASS_NAMES[] = {"car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"};

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; };
    std::cout << std::left << std::setw(12) << name << std::right << std::fixed << std::setprecision(2)
              << " median " << std::setw(7) << pct(0.5) << " ms   p90 " << std::setw(7) << pct(0.9)
              << "   p99 " << std::setw(7) << pct(0.99) << "\n";
}

static std::string file_name(const std::string& path) {
    const auto pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: detect_bench_trt <model.engine> <image folder> <max images> <detections.csv> [cpu|gpu]\n";
        return 1;
    }
    const std::string engine_path = argv[1], folder = argv[2];
    const size_t max_images = static_cast<size_t>(std::stoul(argv[3]));
    const std::string out_csv = argv[4];
    const std::string mode = argc > 5 ? argv[5] : "cpu";
    if (mode != "cpu" && mode != "gpu") {
        std::cerr << "Preprocessing mode must be cpu or gpu\n";
        return 1;
    }

    std::vector<cv::String> found, images;
    cv::glob(folder + "/*.png", found, false);
    images.insert(images.end(), found.begin(), found.end());
    cv::glob(folder + "/*.jpg", found, false);
    images.insert(images.end(), found.begin(), found.end());
    std::sort(images.begin(), images.end());
    if (images.size() > max_images) images.resize(max_images);
    if (images.empty()) {
        std::cerr << "No images in " << folder << "\n";
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ev::YoloTensorRT detector(engine_path, mode == "gpu");
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Engine " << engine_path << "\nInput " << detector.input_size() << " x " << detector.input_size()
              << ", preprocessing on " << (mode == "gpu" ? "GPU (CUDA kernel)" : "CPU (OpenCV)") << ", load "
              << std::fixed << std::setprecision(1) << load_s << " s\n";

    const cv::Mat warm = cv::imread(images[0]);
    for (int i = 0; i < 10; ++i) detector.detect(warm);   // warm-up

    std::vector<double> pre, infer, post, total;
    std::ofstream csv(out_csv);
    csv << "image,class,conf,x1,y1,x2,y2\n";
    size_t n_det = 0;
    for (const auto& path : images) {
        const cv::Mat bgr = cv::imread(path);
        ev::StageTimes t;
        const auto dets = detector.detect(bgr, &t);
        pre.push_back(t.pre_ms);
        infer.push_back(t.infer_ms);
        post.push_back(t.post_ms);
        total.push_back(t.pre_ms + t.infer_ms + t.post_ms);
        n_det += dets.size();
        for (const auto& d : dets)
            csv << file_name(path) << ',' << CLASS_NAMES[d.cls] << ',' << d.conf << ',' << d.box.x << ','
                << d.box.y << ',' << d.box.x + d.box.width << ',' << d.box.y + d.box.height << '\n';
    }
    std::cout << images.size() << " images, " << n_det << " detections, written to " << out_csv << "\n";
    report("preprocess", pre);
    report("inference", infer);
    report("postprocess", post);
    report("total", total);
    return 0;
}