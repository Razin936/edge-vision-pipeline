// Perception step in C++: YOLO (OpenVINO, chosen device) finds objects; every traffic light is cut out and
// TLNet (OpenVINO, CPU) reads its state, all lights of a frame in one call. Timing per stage;
// the first 6 frames with traffic lights are saved with boxes (colour = state).
// Usage: pipeline_demo <yolo.xml> <yolo device> <tlnet.xml> <image folder> <max images> <output folder>
#include "tl_classifier.hpp"
#include "yolo_openvino.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace fs = std::filesystem;

static const char* CLASS_NAMES[] = {"car", "truck", "pedestrian", "cyclist", "traffic_light", "traffic_sign"};
static const cv::Scalar STATE_COLOURS[] = {{0, 0, 255}, {0, 220, 255}, {0, 200, 0}, {170, 170, 170}};  // BGR
constexpr int TRAFFIC_LIGHT = 4;

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; };
    std::cout << std::left << std::setw(22) << name << std::right << std::fixed << std::setprecision(2)
              << " median " << std::setw(7) << pct(0.5) << " ms   p90 " << std::setw(7) << pct(0.9)
              << "   p99 " << std::setw(7) << pct(0.99) << "\n";
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "Usage: pipeline_demo <yolo.xml> <yolo device> <tlnet.xml> <image folder> <max images> <out folder>\n";
        return 1;
    }
    const std::string yolo_xml = argv[1], device = argv[2], tl_xml = argv[3];
    const fs::path folder = argv[4], out_dir = argv[6];
    const size_t max_images = static_cast<size_t>(std::stoi(argv[5]));
    fs::create_directories(out_dir);

    std::vector<fs::path> images;
    for (const auto& entry : fs::directory_iterator(folder)) {
        const auto ext = entry.path().extension().string();
        if (ext == ".png" || ext == ".jpg") images.push_back(entry.path());
    }
    std::sort(images.begin(), images.end());
    if (images.size() > max_images) images.resize(max_images);

    ev::YoloOpenVINO detector(yolo_xml, device, "ml/weights/ov_cache_cpp");
    ev::TLClassifierOpenVINO classifier(tl_xml, "CPU");
    const cv::Mat warm = cv::imread(images[0].string());
    for (int i = 0; i < 10; ++i) {
        const auto dets = detector.detect(warm);
        classifier.classify({warm(cv::Rect(0, 0, 32, 64))});
    }

    std::vector<double> t_det, t_tl, t_total;
    std::map<int, int> state_count;
    size_t lights = 0, frames_with_lights = 0;
    int saved = 0;
    for (const auto& path : images) {
        cv::Mat image = cv::imread(path.string());
        const auto t0 = std::chrono::steady_clock::now();
        const auto dets = detector.detect(image);
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<cv::Mat> crops;
        std::vector<size_t> light_idx;
        for (size_t i = 0; i < dets.size(); ++i)
            if (dets[i].cls == TRAFFIC_LIGHT) {
                crops.push_back(ev::crop_with_margin(image, dets[i].box));
                light_idx.push_back(i);
            }
        const auto states = classifier.classify(crops);
        const auto t2 = std::chrono::steady_clock::now();

        t_det.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        t_tl.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        t_total.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
        lights += states.size();
        frames_with_lights += !states.empty();
        for (const auto& s : states) state_count[s.label]++;

        if (!states.empty() && saved < 6) {   // annotated example frames
            for (const auto& d : dets)
                if (d.cls != TRAFFIC_LIGHT) {
                    cv::rectangle(image, d.box, cv::Scalar(255, 255, 255), 1);
                    cv::putText(image, CLASS_NAMES[d.cls], d.box.tl() + cv::Point2f(0, -3),
                                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
                }
            for (size_t k = 0; k < states.size(); ++k) {
                const auto& box = dets[light_idx[k]].box;
                std::ostringstream text;
                text << ev::TL_STATES[states[k].label] << ' ' << std::fixed << std::setprecision(2) << states[k].prob;
                cv::rectangle(image, box, STATE_COLOURS[states[k].label], 2);
                cv::putText(image, text.str(), box.tl() + cv::Point2f(0, -4), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                            cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
                cv::putText(image, text.str(), box.tl() + cv::Point2f(0, -4), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                            STATE_COLOURS[states[k].label], 1, cv::LINE_AA);
            }
            const fs::path out = out_dir / ("pipeline_" + std::to_string(saved) + "_" + path.stem().string() + ".jpg");
            cv::imwrite(out.string(), image);
            ++saved;
        }
    }

    std::cout << images.size() << " frames, YOLO on " << device << ", TLNet on CPU\n"
              << lights << " traffic lights in " << frames_with_lights << " frames: ";
    for (int s = 0; s < 4; ++s) std::cout << ev::TL_STATES[s] << ' ' << state_count[s] << "  ";
    std::cout << "\n";
    report("YOLO (pre+infer+post)", t_det);
    report("crop + TLNet", t_tl);
    report("total per frame", t_total);
    std::cout << saved << " annotated frames saved in " << out_dir << "\n";
    return 0;
}