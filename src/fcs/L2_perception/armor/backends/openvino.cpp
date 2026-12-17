#include "L2_perception/armor/backends/openvino.hpp"

#include "L2_perception/armor/config.hpp"
#include "L2_perception/common/geometry.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

namespace fcs::L2 {

namespace {

// TUP 模型颜色 argmax 索引 → 项目 ArmorColor 枚举
// 模型顺序: 0=BLUE, 1=RED, 2=PURPLE, 3=NONE
// 项目枚举: Red=0, Blue=1, Neutral=2, Purple=3
constexpr std::array<ArmorColor, 4> g_color_mappings = {
    ArmorColor::Blue,    // 0: BLUE
    ArmorColor::Red,     // 1: RED
    ArmorColor::Purple,  // 2: PURPLE
    ArmorColor::Neutral, // 3: NONE
};

// TUP 模型类别 argmax 索引 → 项目 ArmorName 枚举
// 模型顺序: 0=SENTRY,1=NO1,2=NO2,3=NO3,4=NO4,5=NO5,6=OUTPOST,7=BASE
// 项目枚举: Sentry=0,One=1,Two=2,Three=3,Four=4,Five=5,Outpost=6,Base=7 （完全对应）
constexpr std::array<ArmorName, 8> g_name_mappings = {
    ArmorName::Sentry,  // 0
    ArmorName::One,     // 1
    ArmorName::Two,     // 2
    ArmorName::Three,   // 3
    ArmorName::Four,    // 4
    ArmorName::Five,    // 5
    ArmorName::Outpost, // 6
    ArmorName::Base,    // 7
};

} // namespace

struct OpenVINOBackend::Impl {
    ov::Core             core;
    ov::CompiledModel    compiled;
    ov::InferRequest     infer_request;
    std::array<int64_t, 4> input_shape{1, 3, INPUT_H, INPUT_W};
    std::string          input_name;
    std::string          output_name;
    std::vector<size_t>  output_shape;
    const float*         output_data = nullptr;
};

OpenVINOBackend::OpenVINOBackend(Config config) noexcept
    : config_(std::move(config)), impl_(std::make_unique<Impl>()) {}

OpenVINOBackend::~OpenVINOBackend() = default;

OpenVINOBackend::OpenVINOBackend(OpenVINOBackend&&) noexcept            = default;
OpenVINOBackend& OpenVINOBackend::operator=(OpenVINOBackend&&) noexcept = default;

std::expected<OpenVINOBackend, std::string> OpenVINOBackend::create(Config config) noexcept {
    try {
        OpenVINOBackend backend(std::move(config));
        auto& impl  = *backend.impl_;
        auto& cfg   = backend.get_config();

        SPDLOG_INFO("[OpenVINOBackend] Loading model: {}", cfg.model_path);

        auto model = impl.core.read_model(cfg.model_path);

        auto input_port = model->input();
        auto input_shape = input_port.get_shape();
        if (input_shape.size() != 4) {
            return std::unexpected("[OpenVINOBackend] Expected input shape [1,3,H,W]");
        }
        if (input_shape[0] <= 0) input_shape[0] = 1;
        if (input_shape[1] <= 0) input_shape[1] = 3;
        if (input_shape[2] <= 0) input_shape[2] = INPUT_H;
        if (input_shape[3] <= 0) input_shape[3] = INPUT_W;
        if (input_shape[0] != 1 || input_shape[1] != 3) {
            return std::unexpected("[OpenVINOBackend] Only NCHW input [1,3,H,W] is supported");
        }
        impl.input_shape = {
            static_cast<int64_t>(input_shape[0]),
            static_cast<int64_t>(input_shape[1]),
            static_cast<int64_t>(input_shape[2]),
            static_cast<int64_t>(input_shape[3])};
        impl.input_name  = input_port.get_any_name();

        auto output_port = model->output();
        impl.output_name = output_port.get_any_name();

        // TUP 模型规格：推理设备固定 CPU（避免 Intel iGPU 热降频）
        const std::string device = "CPU";

        // OpenVINO 预处理 API：uint8 NHWC BGR → float32 NCHW BGR
        // TUP 模型 USE_NORM=false：不归一化，0-255 原始像素值直接输入，只转 float32
        ov::preprocess::PrePostProcessor ppp(model);
        ppp.input().tensor()
            .set_element_type(ov::element::u8)
            .set_layout("NHWC")
            .set_color_format(ov::preprocess::ColorFormat::BGR);
        ppp.input().preprocess()
            .convert_element_type(ov::element::f32);
        ppp.input().model().set_layout("NCHW");
        model = ppp.build();

        impl.compiled = impl.core.compile_model(
            model, "CPU",
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::hint::inference_precision(ov::element::f32),
            ov::inference_num_threads(4));

        impl.infer_request = impl.compiled.create_infer_request();

        const auto out_shape = output_port.get_shape();
        impl.output_shape.assign(out_shape.begin(), out_shape.end());

        SPDLOG_INFO(
            "[OpenVINOBackend] Initialized. device={}, input={}, output={}, shape=[{},{},{},{}]",
            device, impl.input_name, impl.output_name,
            impl.input_shape[0], impl.input_shape[1], impl.input_shape[2], impl.input_shape[3]);

        return backend;
    } catch (const std::exception& e) {
        return std::unexpected(
            std::string("[OpenVINOBackend] Failed to create backend: ") + e.what());
    }
}

OpenVINOBackend::PreprocContext
OpenVINOBackend::preprocess(const cv::Mat& image, const ArmorOrtConfig& /*cfg*/) const noexcept {
    PreprocContext ctx;
    ctx.orig_w = image.cols;
    ctx.orig_h = image.rows;

    if (!impl_) {
        SPDLOG_ERROR("[OpenVINOBackend] Not initialized");
        return ctx;
    }

    const auto& shp = impl_->input_shape;
    const int input_h = static_cast<int>(shp[2]);
    const int input_w = static_cast<int>(shp[3]);

    const float r = std::min(
        static_cast<float>(input_w) / static_cast<float>(image.cols),
        static_cast<float>(input_h) / static_cast<float>(image.rows));

    const int unpad_w = static_cast<int>(std::round(r * static_cast<float>(image.cols)));
    const int unpad_h = static_cast<int>(std::round(r * static_cast<float>(image.rows)));

    const int pad_w = input_w - unpad_w;
    const int pad_h = input_h - unpad_h;
    const int left   = pad_w / 2;
    const int right  = pad_w - left;
    const int top    = pad_h / 2;
    const int bottom = pad_h - top;

    ctx.scale_x = 1.0f / r;
    ctx.scale_y = 1.0f / r;
    ctx.pad_x   = static_cast<float>(left);
    ctx.pad_y   = static_cast<float>(top);

    // 仅做 resize + letterbox padding，保持 uint8 BGR 格式
    // float 转换 + HWC→NCHW 由 OpenVINO 预处理 API 内部完成（不归一化，0-255直接输入）
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(unpad_w, unpad_h));
    cv::copyMakeBorder(
        resized, resized, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    ctx.preprocessed = resized;

    return ctx;
}

bool OpenVINOBackend::infer(const PreprocContext& ctx) noexcept {
    if (ctx.preprocessed.empty() || !impl_) {
        return false;
    }

    try {
        // 直接用 uint8 NHWC 图像数据创建张量，零拷贝
        // OpenVINO 预处理 API 自动完成 uint8→float32 + 归一化 + NHWC→NCHW
        const int h = ctx.preprocessed.rows;
        const int w = ctx.preprocessed.cols;
        const int c = ctx.preprocessed.channels();

        auto input_tensor = ov::Tensor(
            ov::element::u8,
            ov::Shape{1, static_cast<size_t>(h), static_cast<size_t>(w), static_cast<size_t>(c)},
            ctx.preprocessed.data);

        impl_->infer_request.set_input_tensor(input_tensor);
        impl_->infer_request.infer();

        auto output_tensor = impl_->infer_request.get_output_tensor();
        impl_->output_data = output_tensor.data<float>();

        auto out_shape = output_tensor.get_shape();
        impl_->output_shape.assign(out_shape.begin(), out_shape.end());

        return impl_->output_data != nullptr;
    } catch (const std::exception& e) {
        SPDLOG_ERROR("[OpenVINOBackend] Inference failed: {}", e.what());
        return false;
    }
}

std::vector<ArmorDetection>
OpenVINOBackend::postprocess(const PreprocContext& ctx, const ArmorOrtConfig& cfg) const noexcept {
    std::vector<ArmorDetection> detections;

    if (!impl_ || !impl_->output_data || impl_->output_shape.size() != 3) {
        return detections;
    }

    const float* p = impl_->output_data;
    const int num_anchors = static_cast<int>(impl_->output_shape[1]);
    const int output_dim  = static_cast<int>(impl_->output_shape[2]);

    // TUP YOLOv5 输出格式: [1, 3549, 21]
    //   dim[0:8]   = 4个关键点 xy 偏移（网格单位）
    //   dim[8]     = 置信度 confidence
    //   dim[9:13]  = 4个颜色分数 [BLUE, RED, PURPLE, NONE]
    //   dim[13:21] = 8个类别分数 [SENTRY, NO1, NO2, NO3, NO4, NO5, OUTPOST, BASE]
    if (output_dim < 21) {
        return detections;
    }

    // 关键点重排: 模型输出 [左上,左下,右下,右上] → 项目 [左上,右上,右下,左下]
    static constexpr std::array<int, 4> keypoint_remap = {0, 3, 2, 1};

    detections.reserve(128);

    const float conf_thresh = static_cast<float>(cfg.confidence_threshold);
    // ctx.scale_x = 1/r，规格中 scale = r，故 scale = 1/ctx.scale_x
    const float scale = 1.0f / ctx.scale_x;
    const float pad_x = ctx.pad_x;
    const float pad_y = ctx.pad_y;

    // 生成 grid_strides: stride=8(52×52) → 16(26×26) → 32(13×13)，每层先 y 后 x
    int anchor_idx = 0;
    constexpr int strides[] = {8, 16, 32};

    for (int stride : strides) {
        const int grid_size = INPUT_H / stride;
        const int num_grid  = grid_size * grid_size;
        if (anchor_idx + num_grid > num_anchors) break;

        for (int gy = 0; gy < grid_size; ++gy) {
            for (int gx = 0; gx < grid_size; ++gx) {
                const float* row = p + anchor_idx * output_dim;
                ++anchor_idx;

                // 置信度直接取第 8 列
                const float conf = row[8];
                if (!std::isfinite(conf) || conf < conf_thresh) continue;

                // 颜色 argmax (列 9-12)
                int color_idx = 0;
                float best_color = row[9];
                for (int c = 1; c < NUM_COLORS; ++c) {
                    if (row[9 + c] > best_color) {
                        best_color = row[9 + c];
                        color_idx = c;
                    }
                }

                // 类别 argmax (列 13-20)
                int class_idx = 0;
                float best_cls = row[13];
                for (int c = 1; c < NUM_CLASSES; ++c) {
                    if (row[13 + c] > best_cls) {
                        best_cls = row[13 + c];
                        class_idx = c;
                    }
                }

                if (color_idx < 0 || color_idx >= static_cast<int>(g_color_mappings.size())) continue;
                if (class_idx < 0 || class_idx >= static_cast<int>(g_name_mappings.size())) continue;

                const auto color = g_color_mappings[color_idx];
                const auto name  = g_name_mappings[class_idx];

                // 解码 4 个关键点: kpt_xy = (offset + grid) * stride
                std::array<cv::Point2f, 4> pts;
                for (int k = 0; k < 4; ++k) {
                    float kx = (row[2 * k]     + static_cast<float>(gx)) * static_cast<float>(stride);
                    float ky = (row[2 * k + 1] + static_cast<float>(gy)) * static_cast<float>(stride);
                    // 坐标反变换: 模型空间 → 原始图像空间
                    kx = (kx - pad_x) / scale;
                    ky = (ky - pad_y) / scale;
                    pts[keypoint_remap[k]] = cv::Point2f(kx, ky);
                }

                ArmorDetection det(pts, name, color, conf);
                if (det.area > 0) {
                    detections.push_back(det);
                }
            }
        }
    }

    return detections;
}

std::vector<ArmorDetection> OpenVINOBackend::nms(
    std::vector<ArmorDetection>& detections, const ArmorOrtConfig& cfg) const noexcept {
    if (detections.empty()) {
        return {};
    }

    std::sort(
        detections.begin(), detections.end(), [](const ArmorDetection& a, const ArmorDetection& b) {
            return a.confidence > b.confidence;
        });

    const float nms_thresh = static_cast<float>(cfg.nms_threshold);
    std::vector<bool> suppressed(detections.size(), false);
    std::vector<ArmorDetection> result;
    result.reserve(detections.size());

    for (size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) continue;
        result.push_back(detections[i]);
        for (size_t j = i + 1; j < detections.size(); ++j) {
            if (suppressed[j]) continue;
            if (at_legacy::detail::iou(detections[i].rect, detections[j].rect) > nms_thresh) {
                suppressed[j] = true;
            }
        }
    }

    if (static_cast<int>(result.size()) > cfg.top_k) {
        result.resize(cfg.top_k);
    }

    return result;
}

OpenVINOBackend::DetectionResult
OpenVINOBackend::detect_impl(const cv::Mat& image, [[maybe_unused]] ArmorColor color) noexcept {
    if (image.empty()) {
        return std::unexpected("Empty image passed to OpenVINO backend");
    }

    const auto& cfg = get_config();

    auto ctx = preprocess(image, cfg);
    if (ctx.preprocessed.empty()) {
        return std::unexpected("OpenVINO backend preprocessing failed");
    }

    if (!infer(ctx)) {
        return std::unexpected("OpenVINO backend inference failed");
    }

    auto detections = postprocess(ctx, cfg);
    auto result     = nms(detections, cfg);

    return result;
}

} // namespace fcs::L2