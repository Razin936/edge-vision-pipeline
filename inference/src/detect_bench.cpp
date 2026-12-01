// Run the YOLO OpenVINO detector over a folder of images: timing per stage and all detections as CSV.
// Usage: detect_bench <model.xml> <device: CPU | GPU | NPU> <image folder> <max images> <detections.csv>
// Reading the image from disk is not timed (in a car the frame comes from the camera in memory).
#include "yolo_openvino.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

static const char* CLASS_NAMES[] = {"car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"};

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; };
    std::cout << std::left << std::setw(12) << name << std::right << std::fixed << std::setprecision(2)
              << " median " << std::setw(7) << pct(0.5) << " ms   p90 " << std::setw(7) << pct(0.9)
              << "   p99 " << std::setw(7) << pct(0.99) << "\n";
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: detect_bench <model.xml> <CPU|GPU|NPU> <image folder> <max images> <detections.csv>\n";
        return 1;
    }
    const std::string xml = argv[1], device = argv[2];
    const fs::path folder = argv[3];
    const size_t max_images = static_cast<size_t>(std::stoi(argv[4]));
    const std::string out_csv = argv[5];

    std::vector<fs::path> images;
    for (const auto& entry : fs::directory_iterator(folder)) {
        const auto ext = entry.path().extension().string();
        if (ext == ".png" || ext == ".jpg") images.push_back(entry.path());
    }
    std::sort(images.begin(), images.end());
    if (images.size() > max_images) images.resize(max_images);
    if (images.empty()) {
        std::cerr << "No images in " << folder << "\n";
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ev::YoloOpenVINO detector(xml, device, "ml/weights/ov_cache_cpp");
    const double compile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Model " << xml << "\nDevice " << device << ", input " << detector.input_size() << " x "
              << detector.input_size() << ", load + compile " << std::fixed << std::setprecision(1) << compile_s
              << " s\n";

    const cv::Mat warm = cv::imread(images[0].string());
    for (int i = 0; i < 10; ++i) detector.detect(warm);   // warm-up

    std::vector<double> pre, infer, post, total;
    std::ofstream csv(out_csv);
    csv << "image,class,conf,x1,y1,x2,y2\n";
    size_t n_det = 0;
    for (const auto& path : images) {
        const cv::Mat bgr = cv::imread(path.string());
        ev::StageTimes t;
        const auto dets = detector.detect(bgr, &t);
        pre.push_back(t.pre_ms);
        infer.push_back(t.infer_ms);
        post.push_back(t.post_ms);
        total.push_back(t.pre_ms + t.infer_ms + t.post_ms);
        n_det += dets.size();
        for (const auto& d : dets)
            csv << path.filename().string() << ',' << CLASS_NAMES[d.cls] << ',' << d.conf << ',' << d.box.x << ','
                << d.box.y << ',' << d.box.x + d.box.width << ',' << d.box.y + d.box.height << '\n';
    }
    std::cout << images.size() << " images, " << n_det << " detections, written to " << out_csv << "\n";
    report("preprocess", pre);
    report("inference", infer);
    report("postprocess", post);
    report("total", total);
    return 0;
}