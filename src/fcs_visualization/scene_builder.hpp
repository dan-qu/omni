#pragma once

#include "frame.hpp"
#include "tactical_palette.hpp"

#include <Eigen/Core>
#include <cmath>
#include <fmt/core.h>
#include <foxglove/schemas.hpp>
#include <optional>
#include <string>
#include <utility.hpp>
#include <vector>

namespace fcs::visualization {

inline ::foxglove::schemas::Vector3 make_vector3(double x, double y, double z) noexcept {
    ::foxglove::schemas::Vector3 v;
    v.x = x; v.y = y; v.z = z;
    return v;
}

inline ::foxglove::schemas::Vector3 make_vector3(const Eigen::Vector3d& vec) noexcept {
    return make_vector3(vec.x(), vec.y(), vec.z());
}

inline ::foxglove::schemas::Point3 make_point3(double x, double y, double z) noexcept {
    ::foxglove::schemas::Point3 p;
    p.x = x; p.y = y; p.z = z;
    return p;
}

inline ::foxglove::schemas::Point3 make_point3(const Eigen::Vector3d& vec) noexcept {
    return make_point3(vec.x(), vec.y(), vec.z());
}

inline ::foxglove::schemas::Point3 make_point3(const ::foxglove::schemas::Vector3& v) noexcept {
    return make_point3(v.x, v.y, v.z);
}

inline ::foxglove::schemas::Quaternion make_quaternion(double x, double y, double z, double w) noexcept {
    ::foxglove::schemas::Quaternion q;
    q.x = x; q.y = y; q.z = z; q.w = w;
    return q;
}

inline ::foxglove::schemas::Quaternion make_quaternion(const Eigen::Quaterniond& q) noexcept {
    return make_quaternion(q.x(), q.y(), q.z(), q.w());
}

inline ::foxglove::schemas::Quaternion identity_quaternion() noexcept {
    return make_quaternion(0.0, 0.0, 0.0, 1.0);
}

inline ::foxglove::schemas::Color make_color(double r, double g, double b, double a) noexcept {
    ::foxglove::schemas::Color c;
    c.r = r; c.g = g; c.b = b; c.a = a;
    return c;
}

inline ::foxglove::schemas::Pose make_pose(
    std::optional<::foxglove::schemas::Vector3> position       = std::nullopt,
    std::optional<::foxglove::schemas::Quaternion> orientation = std::nullopt) noexcept {
    ::foxglove::schemas::Pose pose;
    pose.position    = position;
    pose.orientation = orientation;
    return pose;
}

inline ::foxglove::schemas::Pose make_pose(const ::foxglove::schemas::Vector3& position) noexcept {
    return make_pose(position, identity_quaternion());
}

class EntityBuilder {
public:
    template <fast_tf::frame T>
    [[nodiscard]] static EntityBuilder create(std::string layer, std::string entity_id) {
        EntityBuilder builder;
        builder.entity_.id       = fmt::format("{}.{}", layer, entity_id);
        builder.entity_.frame_id = T::frame_id;
        builder.layer_           = std::move(layer);
        return builder;
    }

    EntityBuilder& position(double x, double y, double z);
    EntityBuilder& position(const Eigen::Vector3d& pos);
    EntityBuilder& position(const ::foxglove::schemas::Vector3& pos);

    EntityBuilder& orientation(double qx, double qy, double qz, double qw);
    EntityBuilder& orientation(const Eigen::Quaterniond& q);
    EntityBuilder& orientation(const ::foxglove::schemas::Quaternion& q);
    EntityBuilder& orientation_euler(double yaw, double pitch, double roll);

    EntityBuilder& reset_position();
    EntityBuilder& reset_orientation();

    EntityBuilder& color(double r, double g, double b, double a = 1.0);
    EntityBuilder& color(const ::foxglove::schemas::Color& c);

    EntityBuilder& size(double s);
    EntityBuilder& size(double sx, double sy, double sz);
    EntityBuilder& alpha(double a);

    EntityBuilder& sphere();
    EntityBuilder& cube(double width, double height, double depth);
    EntityBuilder& text(std::string content, double font_size = tactical::Text::SIZE_MEDIUM);
    EntityBuilder& text_with_offset(std::string content, double offset_x, double offset_y, double offset_z, double font_size = tactical::Text::SIZE_MEDIUM);

    EntityBuilder& line_strip(std::vector<::foxglove::schemas::Point3> points, const ::foxglove::schemas::Color& color, double thickness = 0.01);
    EntityBuilder& line_list(std::vector<::foxglove::schemas::Point3> points, const ::foxglove::schemas::Color& color, double thickness = 0.01);
    EntityBuilder& line_loop(std::vector<::foxglove::schemas::Point3> points, const ::foxglove::schemas::Color& color, double thickness = 0.01);
    EntityBuilder& cylinder(double diameter, double height);

    EntityBuilder& add_cube(::foxglove::schemas::CubePrimitive cube);
    EntityBuilder& add_sphere(::foxglove::schemas::SpherePrimitive sphere);
    EntityBuilder& add_text(::foxglove::schemas::TextPrimitive text);
    EntityBuilder& add_arrow(::foxglove::schemas::ArrowPrimitive arrow);
    EntityBuilder& add_line(::foxglove::schemas::LinePrimitive line);
    EntityBuilder& add_cylinder(::foxglove::schemas::CylinderPrimitive cyl);

    EntityBuilder& merge_primitives(const ::foxglove::schemas::SceneEntity& other);

    EntityBuilder& metadata(std::string key, std::string value);
    EntityBuilder& timestamp(uint64_t ns);
    EntityBuilder& lifetime(uint64_t ns);

    EntityBuilder& clear() noexcept;
    EntityBuilder& retain() noexcept;

    [[nodiscard]] ::foxglove::schemas::SceneEntity build() &&;
    [[nodiscard]] ::foxglove::schemas::SceneEntity build() const&;

private:
    EntityBuilder() = default;
    ::foxglove::schemas::SceneEntity entity_;
    std::string layer_;
    ::foxglove::schemas::Pose current_pose_{};
    std::optional<::foxglove::schemas::Color> current_color_;
    std::optional<::foxglove::schemas::Vector3> current_size_;
};

namespace patterns {

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity measurement_sphere(const Eigen::Vector3d& pos, double confidence, uint64_t timestamp_ns) noexcept {
    using namespace tactical;
    const auto color = (confidence > 0.5) ? L2::MEASUREMENT_CONFIDENCE : L2::MEASUREMENT_GHOST;
    return EntityBuilder::create<Frame>("l2", "measurement")
        .position(pos).size(L2::ARMOR_SIZE).color(color).sphere()
        .metadata("confidence", fmt::format("{:.3f}", confidence))
        .timestamp(timestamp_ns).build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity measurement_cube(const Eigen::Vector3d& pos, const Eigen::Quaterniond& orientation, const std::string& label, double confidence = 0.0) noexcept {
    using namespace tactical;
    return EntityBuilder::create<Frame>("l2", "measurement")
        .position(pos).orientation(orientation)
        .cube(Geometry::ARMOR_THICKNESS, Geometry::ARMOR_HEIGHT_SMALL, Geometry::ARMOR_WIDTH)
        .text_with_offset(label, 0, -Text::SIZE_MEDIUM, 0, L2::LABEL_FONT_SIZE)
        .metadata("confidence", fmt::format("{:.3f}", confidence)).build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity tracker_target(const Eigen::Vector3d& pos, int status_int, uint64_t timestamp_ns, std::string entity_id = "target") noexcept {
    using namespace tactical;
    return EntityBuilder::create<Frame>("l3", std::move(entity_id))
        .position(pos).size(L3::TARGET_SIZE).color(tracker_status_color(status_int)).sphere()
        .timestamp(timestamp_ns).build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity predicted_armor(const Eigen::Vector3d& pos, int armor_id, uint64_t timestamp_ns, std::string entity_id = {}) noexcept {
    using namespace tactical;
    if (entity_id.empty()) {
        entity_id = fmt::format("armor_{}", armor_id);
    }
    return EntityBuilder::create<Frame>("l3", std::move(entity_id))
        .position(pos).size(L3::ARMOR_PLATE_SIZE).color(L3::PREDICTION_CONTEXT).sphere()
        .text_with_offset(fmt::format("pred_{}", armor_id), 0, 0, L3::LABEL_OFFSET_Z, Text::SIZE_MEDIUM)
        .timestamp(timestamp_ns).build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity robot_center(const Eigen::Vector3d& pos, int status_int) noexcept {
    using namespace tactical;
    return EntityBuilder::create<Frame>("l3", "robot_center")
        .position(pos).size(L3::ROBOT_CENTER_SIZE).color(tracker_status_color(status_int)).sphere().build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity outpost_center(const Eigen::Vector3d& pos, int status_int) noexcept {
    using namespace tactical;
    return EntityBuilder::create<Frame>("l3", "outpost_center")
        .position(pos).size(L3::OUTPOST_CENTER_SIZE).color(tracker_status_color(status_int)).sphere().build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity armor_cube(const Eigen::Vector3d& pos, double yaw, bool is_big_armor) noexcept {
    using namespace tactical;
    const Eigen::Quaterniond q = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(Geometry::ARMOR_TILT_ANGLE, Eigen::Vector3d::UnitY());
    return EntityBuilder::create<Frame>("l3", "armor_plate")
        .position(pos).orientation(q)
        .cube(Geometry::ARMOR_THICKNESS, is_big_armor ? Geometry::ARMOR_HEIGHT_BIG : Geometry::ARMOR_HEIGHT_SMALL, Geometry::ARMOR_WIDTH).build();
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity mpc_trajectory_point(::foxglove::schemas::Vector3&& pos, int temporal_distance, bool is_reference, uint64_t timestamp_ns) noexcept {
    using namespace tactical;
    const auto base_color  = is_reference ? L4::MPC_REFERENCE : L4::MPC_PRESENT;
    const auto faded_color = temporal_fade(base_color, temporal_distance);
    const std::string type = is_reference ? "reference" : "optimized";
    return EntityBuilder::create<Frame>("l4", fmt::format("mpc_{}_{}", type, temporal_distance))
        .position(pos).size(L4::TRAJECTORY_DOT).color(faded_color).sphere()
        .metadata("temporal_offset", std::to_string(temporal_distance))
        .metadata("type", type).timestamp(timestamp_ns).build();
}

std::vector<::foxglove::schemas::SceneEntity> bullet_trajectory(const std::vector<Eigen::Vector3d>& points, bool can_fire, uint64_t timestamp_ns) noexcept;

namespace Vel {
constexpr double PARALLEL_THRESHOLD = 1e-6;
inline std::optional<::foxglove::schemas::ArrowPrimitive> linear_arrow(const ::foxglove::schemas::Vector3& position, const Eigen::Vector3d& velocity) noexcept {
    using namespace tactical;
    const double length = velocity.norm();
    if (length <= Velocity::ARROW_MIN_LENGTH) return std::nullopt;
    ::foxglove::schemas::ArrowPrimitive arrow;
    arrow.pose = make_pose(position);
    const Eigen::Vector3d vel_dir = velocity.normalized();
    const Eigen::Vector3d default_dir(1, 0, 0);
    Eigen::Quaterniond q;
    if ((vel_dir + default_dir).norm() < PARALLEL_THRESHOLD) {
        q = Eigen::Quaterniond(0, 0, 0, 1);
    } else {
        const double d             = default_dir.dot(vel_dir);
        const Eigen::Vector3d axis = default_dir.cross(vel_dir);
        q = Eigen::Quaterniond(1.0 + d, axis.x(), axis.y(), axis.z()).normalized();
    }
    arrow.pose->orientation = make_quaternion(q);
    arrow.shaft_length      = length * Velocity::ARROW_SHAFT_RATIO;
    arrow.shaft_diameter    = Velocity::ARROW_SHAFT_DIAMETER;
    arrow.head_length       = length * Velocity::ARROW_HEAD_RATIO;
    arrow.head_diameter     = Velocity::ARROW_HEAD_DIAMETER;
    arrow.color             = Velocity::LINEAR;
    return arrow;
}

inline std::optional<::foxglove::schemas::ArrowPrimitive> angular_arrow(const ::foxglove::schemas::Vector3& position, double v_yaw) noexcept {
    using namespace tactical;
    const double length = std::abs(v_yaw) / M_PI;
    if (length <= Velocity::ARROW_MIN_LENGTH) return std::nullopt;
    ::foxglove::schemas::ArrowPrimitive arrow;
    arrow.pose = make_pose(position);
    const double sign       = v_yaw >= 0 ? -1.0 : 1.0;
    arrow.pose->orientation = make_quaternion(0.0, sign * 0.7071, 0.0, 0.7071);
    arrow.shaft_length      = length * Velocity::ARROW_SHAFT_RATIO;
    arrow.shaft_diameter    = Velocity::ARROW_SHAFT_DIAMETER;
    arrow.head_length       = length * Velocity::ARROW_HEAD_RATIO;
    arrow.head_diameter     = Velocity::ARROW_HEAD_DIAMETER;
    arrow.color             = Velocity::ANGULAR;
    return arrow;
}
} // namespace Vel

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity velocity_arrows(const Eigen::Vector3d& pos, const Eigen::Vector3d& linear_vel, double angular_vel_yaw, uint64_t timestamp_ns, std::string entity_id = "velocity") noexcept {
    using namespace tactical;
    const auto vec3_pos = make_vector3(pos);
    auto entity = EntityBuilder::create<Frame>("l3", std::move(entity_id)).timestamp(timestamp_ns).build();
    if (auto linear_arrow = Vel::linear_arrow(vec3_pos, linear_vel)) {
        entity.arrows.push_back(*linear_arrow);
    }
    if (auto angular_arrow = Vel::angular_arrow(vec3_pos, angular_vel_yaw)) {
        entity.arrows.push_back(*angular_arrow);
    }
    return entity;
}

template <fast_tf::frame Frame>
inline ::foxglove::schemas::SceneEntity uncertainty_sphere(const Eigen::Vector3d& pos, double scale, uint64_t timestamp_ns) noexcept {
    using namespace tactical;
    const double scaled_size = L3::TARGET_SIZE * L3::UNCERTAINTY_SCALE * scale;
    return EntityBuilder::create<Frame>("l3", "uncertainty")
        .position(pos).size(scaled_size).color(L3::UNCERTAINTY_ORANGE).sphere()
        .metadata("scale", fmt::format("{:.3f}", scale)).timestamp(timestamp_ns).build();
}

[[nodiscard]] std::vector<::foxglove::schemas::SceneEntity> build_ekf_scene(
    const Eigen::Vector3d& position, const Eigen::Vector3d& velocity, double yaw,
    const Eigen::Vector3d& sigma, uint64_t timestamp_ns, std::string entity_id = "ekf_state");

} // namespace patterns
} // namespace fcs::visualization
