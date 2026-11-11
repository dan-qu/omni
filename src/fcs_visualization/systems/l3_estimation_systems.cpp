#include "L3_estimation/tracker/types.hpp"
#include "base.hpp"
#include "foxglove_types.hpp"
#include "scene_builder.hpp"
#include "scheduler/scheduler.hpp"
#include "vis_helpers.hpp"

#include "L2_perception/ldm/types.hpp"
#include "L3_estimation/ldm_naive/types.hpp"
#include "L3_estimation/tracker/util.hpp"
#include "core/channel_topics.hpp"
#include "core/types.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <magic_enum.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <string>
#include <vector>

namespace fcs::visualization::foxglove::systems {

[[nodiscard]] inline std::string tracker_image_center_text(double value) {
    return std::isfinite(value) ? fmt::format("{:.1f}", value) : "n/a";
}

[[nodiscard]] inline std::string tracker_label(const ::fcs::L3::TrackerOutput& output) {
    return fmt::format(
        "{}/{} · {}",
        magic_enum::enum_name(output.target_color),
        magic_enum::enum_name(output.target_name),
        magic_enum::enum_name(output.status));
}

[[nodiscard]] inline bool timestamp_close(
    uint64_t lhs_timestamp_ns, uint64_t rhs_timestamp_ns, uint64_t max_skew_ns) noexcept {
    const uint64_t skew = lhs_timestamp_ns > rhs_timestamp_ns ? lhs_timestamp_ns - rhs_timestamp_ns
                                                              : rhs_timestamp_ns - lhs_timestamp_ns;
    return skew <= max_skew_ns;
}

[[nodiscard]] inline std::string ldm_tracker_label(const ::fcs::L3::ldm::LdmState& state) {
    return fmt::format("LDM · {}", magic_enum::enum_name(state.status));
}

[[nodiscard]] inline ::foxglove::schemas::SceneEntity
    make_ldm_axes_entity(const ::fcs::L3::ldm::LdmState& state) {
    constexpr double kAxisLength = 0.18;
    constexpr double kThickness  = 0.006;
    auto builder = viz::EntityBuilder::create<fast_tf::odom>("l3", "ldm_axes");
    builder.timestamp(state.timestamp_ns).position(state.position()).orientation(Eigen::Quaterniond(state.rotation()));
    builder.line_strip({viz::make_point3(0.0, 0.0, 0.0), viz::make_point3(kAxisLength, 0.0, 0.0)}, tac::Axis::X, kThickness);
    builder.line_strip({viz::make_point3(0.0, 0.0, 0.0), viz::make_point3(0.0, kAxisLength, 0.0)}, tac::Axis::Y, kThickness);
    builder.line_strip({viz::make_point3(0.0, 0.0, 0.0), viz::make_point3(0.0, 0.0, kAxisLength)}, tac::Axis::Z, kThickness);
    return builder.build();
}

[[nodiscard]] inline ::foxglove::schemas::SceneEntity
    make_ldm_state_entity(const ::fcs::L3::ldm::LdmState& state) {
    return viz::EntityBuilder::create<fast_tf::odom>("l3", "ldm_tracker")
        .timestamp(state.timestamp_ns)
        .position(state.position())
        .orientation(Eigen::Quaterniond(state.rotation()))
        .color(tac::tracker_status_color(static_cast<int>(state.status)))
        .cube(0.08, 0.08, 0.08)
        .text_with_offset(ldm_tracker_label(state), 0.0, 0.0, tac::L3::LABEL_OFFSET_Z, tac::Text::SIZE_SMALL)
        .metadata("status", std::string(magic_enum::enum_name(state.status)))
        .metadata("last_observation_timestamp_ns", std::to_string(state.last_observation_timestamp_ns))
        .build();
}

[[nodiscard]] inline ::foxglove::schemas::SceneEntity
    make_ldm_measurement_entity(const ::fcs::L2::ldm::LdmMeasurement& measurement) {
    const auto& pose = *measurement.transform_odom;
    return viz::EntityBuilder::create<fast_tf::odom>("l3", "ldm_measurement")
        .timestamp(measurement.timestamp_ns)
        .position(pose.translation())
        .orientation(pose.quaternion())
        .color(tac::L2::MEASUREMENT_GHOST)
        .cube(0.05, 0.05, 0.05)
        .text_with_offset("LDM meas", 0.0, 0.0, 0.08, tac::Text::SIZE_SMALL)
        .metadata("confidence", fmt::format("{:.3f}", measurement.confidence))
        .metadata("depth_quality", std::string(magic_enum::enum_name(measurement.depth_quality)))
        .build();
}

[[nodiscard]] inline double ekf_target_yaw(const ::fcs::L3::TrackerOutput& output) noexcept {
    if (output.is_robot()) return output.robot_state()->yaw;
    if (output.is_outpost()) return output.outpost_state()->yaw;
    return 0.0;
}

[[nodiscard]] inline Eigen::Vector3d ekf_position_sigma(const ::fcs::L3::TrackerOutput& output) noexcept {
    const auto stddev = [](const Eigen::MatrixXd& P, int index) noexcept {
        return std::sqrt(std::max(P(index, index), 0.0));
    };
    if (output.is_robot()) {
        const auto& state = *output.robot_state();
        if (state.P.rows() < ::fcs::L3::STATE_MAX || state.P.cols() < ::fcs::L3::STATE_MAX) return Eigen::Vector3d::Zero();
        return {stddev(state.P, ::fcs::L3::XC), stddev(state.P, ::fcs::L3::YC), stddev(state.P, ::fcs::L3::Z0)};
    }
    if (output.is_outpost()) {
        const auto& state = *output.outpost_state();
        if (state.P.rows() < ::fcs::L3::O_STATE_MAX || state.P.cols() < ::fcs::L3::O_STATE_MAX) return Eigen::Vector3d::Zero();
        const double var_z = (state.P(::fcs::L3::O_Z0, ::fcs::L3::O_Z0) + state.P(::fcs::L3::O_Z1, ::fcs::L3::O_Z1) + state.P(::fcs::L3::O_Z2, ::fcs::L3::O_Z2)) / 3.0;
        return {stddev(state.P, ::fcs::L3::O_XC), stddev(state.P, ::fcs::L3::O_YC), std::sqrt(std::max(var_z, 0.0))};
    }
    return Eigen::Vector3d::Zero();
}

void register_l3_estimation_systems(talos::scheduler::Scheduler& app) {
    using namespace L3::vis;

    // 系统1：通用目标跟踪3D场景发布（TrackScene）
    app.add_system<talos::pool_compute>(
        "foxglove_l3_tracker_scene",
        [](talos::spmc<std::vector<::fcs::L3::TrackerOutput>, TrackerOutputChannelTopic> tracker_in,
           talos::res<std::shared_ptr<FoxgloveServer>> server) {
            if (!detail::foxglove_ready(*server, tracker_in)) return;
            auto outputs = tracker_in.read();
            if (!outputs || outputs->empty()) return;
            std::vector<::foxglove::schemas::SceneEntity> entities;
            for (const auto& output : *outputs) {
                if (!output.is_tracking()) continue;
                const std::string target_key = fmt::format("{}_{}", output.target_color, output.target_name);
                const auto pos_opt = get_tracker_position(output);
                if (!pos_opt) continue;
                const auto& pos  = *pos_opt;
                const auto vel   = get_tracker_velocity(output);
                const auto v_yaw = get_tracker_v_yaw(output);

                entities.push_back(viz::patterns::tracker_target<fast_tf::odom>(Eigen::Vector3d(pos.x, pos.y, pos.z), static_cast<int>(output.status), output.timestamp_ns, fmt::format("target_{}", target_key)));
                entities.push_back(
                    viz::EntityBuilder::create<fast_tf::odom>("l3", fmt::format("tracker_info_{}_{}", output.target_color, output.target_name))
                        .timestamp(output.timestamp_ns).position(pos).color(tac::Text::PRIMARY)
                        .text_with_offset(tracker_label(output), tac::L3::TARGET_SIZE * 1.4, 0.0, tac::L3::LABEL_OFFSET_Z, tac::Text::SIZE_SMALL)
                        .metadata("target_name", std::string(magic_enum::enum_name(output.target_name)))
                        .metadata("target_color", std::string(magic_enum::enum_name(output.target_color)))
                        .metadata("status", std::string(magic_enum::enum_name(output.status)))
                        .metadata("last_image_center_distance_px", tracker_image_center_text(output.last_image_center_distance_px))
                        .metadata("last_observation_timestamp_ns", std::to_string(output.last_observation_timestamp_ns))
                        .build());
                entities.push_back(viz::patterns::velocity_arrows<fast_tf::odom>(Eigen::Vector3d(pos.x, pos.y, pos.z), vel, v_yaw, output.timestamp_ns, fmt::format("velocity_{}", target_key)));
                
                if (output.is_robot()) {
                    auto builder = viz::EntityBuilder::create<fast_tf::odom>("l3", fmt::format("robot_armors_{}_{}", output.target_color, output.target_name)).timestamp(output.timestamp_ns);
                    add_robot_armor_cubes(builder, *output.robot_state(), output.target_name);
                    entities.push_back(std::move(builder).build());
                } else if (output.is_outpost()) {
                    auto builder = viz::EntityBuilder::create<fast_tf::odom>("l3", fmt::format("outpost_armors_{}", output.target_color)).timestamp(output.timestamp_ns);
                    add_outpost_armor_cubes(builder, *output.outpost_state());
                    entities.push_back(std::move(builder).build());
                }
            }
            publish_scene_if_nonempty<TrackSceneMessage>(*server, std::move(entities));
        });

    // 系统2：EKF目标状态3D调试场景（EkfStateScene）
    app.add_system<talos::pool_compute>(
        "foxglove_l3_ekf_state_scene",
        [](talos::spmc<std::vector<::fcs::L3::TrackerOutput>, TrackerOutputChannelTopic> tracker_in,
           talos::res<std::shared_ptr<FoxgloveServer>> server) {
            if (!detail::foxglove_ready(*server, tracker_in)) return;
            auto outputs = tracker_in.read();
            if (!outputs || outputs->empty()) return;
            std::vector<::foxglove::schemas::SceneEntity> entities;
            for (const auto& output : *outputs) {
                if (!output.is_tracking()) continue;
                const auto pos_opt = get_tracker_position(output);
                if (!pos_opt) continue;
                const std::string target_key = fmt::format("{}_{}", output.target_color, output.target_name);
                const Eigen::Vector3d position(pos_opt->x, pos_opt->y, pos_opt->z);
                const Eigen::Vector3d velocity = get_tracker_velocity(output);
                const double yaw              = ekf_target_yaw(output);
                const Eigen::Vector3d sigma   = ekf_position_sigma(output);
                auto scene = viz::patterns::build_ekf_scene(position, velocity, yaw, sigma, output.timestamp_ns, fmt::format("ekf_{}", target_key));
                for (auto& entity : scene) entities.push_back(std::move(entity));
            }
            publish_scene_if_nonempty<EkfStateSceneMessage>(*server, std::move(entities));
        });

    // 系统3：能量机关LDM跟踪3D可视化
    app.add_system<talos::pool_compute>(
        "foxglove_l3_ldm_tracker_scene",
        [](talos::spmc<::fcs::L3::ldm::LdmState> ldm_in, talos::spmc<::fcs::L2::ldm::LdmMeasurement, LdmMeasurementChannelTopic> ldm_meas_in, talos::res<std::shared_ptr<FoxgloveServer>> server) {
            if (!detail::foxglove_ready(*server, ldm_in)) return;
            const auto state = ldm_in.read();
            if (!state || !state->is_tracking()) return;
            std::vector<::foxglove::schemas::SceneEntity> entities;
            entities.push_back(make_ldm_state_entity(*state));
            entities.push_back(make_ldm_axes_entity(*state));
            entities.push_back(viz::patterns::velocity_arrows<fast_tf::odom>(state->position(), state->velocity_world(), 0.0, state->timestamp_ns, "ldm_velocity"));
            constexpr uint64_t kMaxMeasurementSkewNs = 200'000'000;
            const auto measurement = ldm_meas_in.read_current();
            if (measurement && measurement->transform_odom.has_value() && timestamp_close(measurement->timestamp_ns, state->timestamp_ns, kMaxMeasurementSkewNs)) {
                entities.push_back(make_ldm_measurement_entity(*measurement));
            }
            publish_scene_if_nonempty<LdmTrackSceneMessage>(*server, std::move(entities));
        });

    // 系统4：数据关联可视化
    app.add_system<talos::pool_compute>(
        "foxglove_l3_association_scene",
        [](talos::spmc<std::vector<::fcs::L3::TrackerOutput>, TrackerOutputChannelTopic> tracker_in, talos::spmc<ArmorMeasurementBatch, MeasurementChannelTopic> meas_in, talos::res<std::shared_ptr<FoxgloveServer>> server) {
            if (!detail::foxglove_ready(*server, tracker_in)) return;
            auto outputs = tracker_in.read();
            if (!outputs || outputs->empty()) return;
            auto batch = meas_in.read_current();
            if (!batch) return;
            std::vector<::foxglove::schemas::SceneEntity> entities;
            for (const auto& output : *outputs) {
                if (!output.is_tracking()) continue;
                const std::string target_key = fmt::format("{}_{}", output.target_color, output.target_name);
                if (output.is_robot()) {
                    const auto& state = *output.robot_state();
                    const auto armors = state.armor_poses();
                    for (int i = 0; i < 4; i++) {
                        entities.push_back(viz::patterns::predicted_armor<fast_tf::odom>(Eigen::Vector3d(armors[i][0], armors[i][1], armors[i][2]), i, output.timestamp_ns, fmt::format("pred_{}_{}", target_key, i)));
                    }
                } else if (output.is_outpost()) {
                    const auto& state           = *output.outpost_state();
                    constexpr double kAngleStep = 2.0 * std::numbers::pi / 3.0;
                    for (int i = 0; i < 3; i++) {
                        const double armor_yaw = state.yaw + i * kAngleStep;
                        const auto& pos        = state.position;
                        constexpr double r     = L3::OutpostTargetState::radius;
                        const Eigen::Vector3d armor_pos{pos.x() + r * std::cos(armor_yaw), pos.y() + r * std::sin(armor_yaw), state.z[i]};
                        entities.push_back(viz::EntityBuilder::create<fast_tf::odom>("l3", fmt::format("pred_{}_{}", target_key, i)).position(armor_pos).size(tac::L3::ARMOR_PLATE_SIZE).color(tac::L3::PREDICTION_CONTEXT).sphere().text_with_offset(fmt::format("{}:{}", target_key, i), 0, 0, tac::L3::LABEL_OFFSET_Z).timestamp(output.timestamp_ns).build());
                    }
                }
            }
            for (const auto& m : batch->measurements) {
                const auto t = m.transform.translation();
                entities.push_back(viz::patterns::measurement_sphere<fast_tf::odom>(Eigen::Vector3d(t.x(), t.y(), t.z()), m.confidence, m.timestamp_ns));
            }
            publish_scene_if_nonempty<AssociationSceneMessage>(*server, std::move(entities));
        });

    // 系统5：EKF卡尔曼矩阵热力图可视化（保持 return 禁用）
    app.add_system<talos::pool_compute>(
        "foxglove_l3_ekf_heatmap",
        [](talos::spmc<std::vector<::fcs::L3::TrackerOutput>, TrackerOutputChannelTopic> tracker_in, talos::res<std::shared_ptr<FoxgloveServer>> server) {
            return;
            // ... (省略未改动部分，保持你原来的 return 即可)
        });

    // 系统6：LDM跟踪完整状态JSON结构化数据下发
    app.add_system<talos::pool_compute>(
        "foxglove_l3_ldm_tracker_json",
        [](talos::spmc<::fcs::L3::ldm::LdmState> ldm_in, talos::res<std::shared_ptr<FoxgloveServer>> server) {
            if (!detail::foxglove_ready(*server, ldm_in)) return;
            const auto state = ldm_in.read();
            if (!state) return;
            nlohmann::json j;
            j["timestamp_ns"] = state->timestamp_ns;
            j["last_observation_timestamp_ns"] = state->last_observation_timestamp_ns;
            j["timestamp"]         = nlohmann::json::object();
            j["timestamp"]["sec"]  = state->timestamp_ns / 1000000000L;
            j["timestamp"]["nsec"] = state->timestamp_ns % 1000000000L;
            j["status"] = std::string(magic_enum::enum_name(state->status));
            j["accurate"] = state->accurate;
            j["position"] = {state->position().x(), state->position().y(), state->position().z()};
            const auto& R = state->rotation();
            j["rotation"] = nlohmann::json::array();
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    j["rotation"].push_back(R(row, col));
                }
            }
            j["velocity_body"] = {state->velocity_body().x(), state->velocity_body().y(), state->velocity_body().z()};
            j["velocity_world"] = {state->velocity_world().x(), state->velocity_world().y(), state->velocity_world().z()};
            j["predicted_position_odom"] = {state->predicted_position_odom.x(), state->predicted_position_odom.y(), state->predicted_position_odom.z()};
            j["predicted_future_ns"] = state->predicted_future_ns;
            detail::publish_json_message<LdmStateMessage>(*server, j);
        });
}

} // namespace fcs::visualization::foxglove::systems