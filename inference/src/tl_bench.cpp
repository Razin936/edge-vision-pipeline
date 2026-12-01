// TLNet in C++ on the traffic-light test crops: parity with Python (macro F1 0.980) and time per crop.
// Usage: tl_bench <tlnet.xml> <crops folder containing index.csv> <device, default CPU>
#include "tl_classifier.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> cells;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) cells.push_back(cell);
    return cells;
}

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))]; };
    std::cout << std::left << std::setw(26) << name << std::right << std::fixed << std::setprecision(3)
              << " median " << std::setw(7) << pct(0.5) << " ms   p99 " << std::setw(7) << pct(0.99) << "\n";
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: tl_bench <tlnet.xml> <crops folder with index.csv> [device]\n";
        return 1;
    }
    const std::string xml = argv[1];
    const fs::path folder = argv[2];
    const std::string device = argc > 3 ? argv[3] : "CPU";

    std::ifstream index(folder / "index.csv");
    std::string line;
    std::getline(index, line);
    const auto header = split_csv(line);
    auto col = [&](const std::string& name) {
        return static_cast<size_t>(std::find(header.begin(), header.end(), name) - header.begin());
    };
    const size_t c_file = col("file"), c_split = col("split"), c_label = col("label");

    std::vector<cv::Mat> crops;
    std::vector<int> truth;
    while (std::getline(index, line)) {
        const auto cells = split_csv(line);
        if (cells.size() <= c_label || cells[c_split] != "test") continue;
        crops.push_back(cv::imread((folder / cells[c_file]).string()));
        const auto it = std::find_if(ev::TL_STATES.begin(), ev::TL_STATES.end(),
                                     [&](const char* s) { return cells[c_label] == s; });
        truth.push_back(static_cast<int>(it - ev::TL_STATES.begin()));
    }
    std::cout << crops.size() << " test crops\n";

    ev::TLClassifierOpenVINO classifier(xml, device);
    for (int i = 0; i < 10; ++i) classifier.classify({crops[0]});   // warm-up

    std::vector<double> t_single, t_batch4;
    std::vector<int> pred;
    for (const auto& crop : crops) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = classifier.classify({crop});
        t_single.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        pred.push_back(r[0].label);
    }
    for (size_t i = 0; i + 4 <= crops.size(); i += 4) {   // a typical frame: 4 lights in one call
        const std::vector<cv::Mat> batch(crops.begin() + i, crops.begin() + i + 4);
        const auto t0 = std::chrono::steady_clock::now();
        classifier.classify(batch);
        t_batch4.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    int m[4][4] = {};
    for (size_t i = 0; i < pred.size(); ++i) m[truth[i]][pred[i]]++;
    double f1_sum = 0;
    std::cout << "\ntrue/pred        red   yellow    green     back\n";
    for (int r = 0; r < 4; ++r) {
        std::cout << std::left << std::setw(10) << ev::TL_STATES[r] << std::right;
        int row = 0, colsum = 0;
        for (int c = 0; c < 4; ++c) { std::cout << std::setw(9) << m[r][c]; row += m[r][c]; colsum += m[c][r]; }
        const double recall = row ? double(m[r][r]) / row : 0, precision = colsum ? double(m[r][r]) / colsum : 0;
        const double f1 = recall + precision > 0 ? 2 * recall * precision / (recall + precision) : 0;
        f1_sum += f1;
        std::cout << "   recall " << std::fixed << std::setprecision(3) << recall << "  F1 " << f1 << "\n";
    }
    std::cout << "Macro F1 (C++): " << std::setprecision(3) << f1_sum / 4 << "\n\n";
    report("one crop per call", t_single);
    report("4 crops per call (total)", t_batch4);
    return 0;
}