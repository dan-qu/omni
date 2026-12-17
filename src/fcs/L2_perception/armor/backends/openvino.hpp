#pragma once

#include "../backend.hpp"
#include "../config.hpp"
#include "L2_perception/armor/backends/base.hpp"
#include "core/armor_types.hpp"
#include "core/types.hpp"

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fcs::L2 {

class OpenVINOBackend : public DetectorBackendBase<OpenVINOBackend> {
public:
    static constexpr int INPUT_W     = 416;
    static constexpr int INPUT_H     = 416;
    static constexpr int NUM_COLORS  = 4;
    static constexpr int NUM_SIZES   = 2;
    static constexpr int NUM_CLASSES = 8;
    static constexpr int NUM_KPTS    = 4;

    using DetectionResult = std::expected<std::vector<ArmorDetection>, std::string>;
    using Config          = ArmorOrtConfig;

    [[nodiscard]] static std::expected<OpenVINOBackend, std::string> create(Config config) noexcept;

    ~OpenVINOBackend();
    OpenVINOBackend(OpenVINOBackend&&) noexcept;
    OpenVINOBackend& operator=(OpenVINOBackend&&) noexcept;

    OpenVINOBackend(const OpenVINOBackend&)            = delete;
    OpenVINOBackend& operator=(const OpenVINOBackend&) = delete;

    [[nodiscard]] DetectionResult detect_impl(const cv::Mat& image, ArmorColor color) noexcept;

    [[nodiscard]] const Config& get_config() const noexcept { return config_; }

private:
    explicit OpenVINOBackend(Config config) noexcept;

    struct PreprocContext {
        cv::Mat preprocessed;
        float scale_x = 1.0f;
        float scale_y = 1.0f;
        float pad_x   = 0.0f;
        float pad_y   = 0.0f;
        int orig_w    = 0;
        int orig_h    = 0;
    };

    [[nodiscard]] PreprocContext
        preprocess(const cv::Mat& image, const ArmorOrtConfig& cfg) const noexcept;

    [[nodiscard]] bool infer(const PreprocContext& ctx) noexcept;

    [[nodiscard]] std::vector<ArmorDetection>
        postprocess(const PreprocContext& ctx, const ArmorOrtConfig& cfg) const noexcept;

    [[nodiscard]] std::vector<ArmorDetection>
        nms(std::vector<ArmorDetection>& detections, const ArmorOrtConfig& cfg) const noexcept;

    Config config_;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fcs::L2