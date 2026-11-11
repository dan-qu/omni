#include "L1_sensor/output_interface.hpp"
// 新talos chiral上层云台控制端点
#include "chiral/gimbal.hpp"
// 激光雷达Quanta数据包定义
#include "quanta/stream_transport.hpp"
// 共享内存IPC客户端
#include "shm_client.hpp"
// 串口/USB云台MCU底层设备句柄、通信数据包
#include "talos_gimbal/mcu_device.hpp"
#include "talos_gimbal/packet.hpp"

// 日志打印
#include <spdlog/spdlog.h>
// 内存拷贝memcpy
#include <cstring>
// std::min/max等算法
#include <algorithm>
// 标准库基础
#include <chrono>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <variant>
// fmt格式化库
#include <fmt/core.h>
#include <fmt/std.h>

namespace fcs::L1 {

namespace {
// 弧度转角度系数 180/π
constexpr double kRadToDeg = 180.0 / M_PI;
} // 匿名常量命名空间

// ============================================================================
// IpcOutput 共享内存输出实现（多进程仿真，下发指令到其他进程）
// ============================================================================

IpcOutput::IpcOutput(std::shared_ptr<ipc::ShmClient> client) noexcept
    : client_(std::move(client)) {}

void IpcOutput::send(const L5::WeaponCommand& cmd) const noexcept {
    if (!client_) [[unlikely]] {
        SPDLOG_ERROR("IpcOutput::send: client is null, dropping weapon command");
        return;
    }

    const auto yaw_deg    = static_cast<float>(cmd.yaw * kRadToDeg);
    const auto pitch_deg  = -static_cast<float>(cmd.pitch * kRadToDeg);
    const auto distance_m = static_cast<float>(cmd.distance);

    client_->send_gimbal_cmd(yaw_deg, pitch_deg, distance_m, cmd.fire);
}

void IpcOutput::send_quanta(const quanta::QuantaPacket& pakcet) const noexcept {
    /// No-op
}

// ============================================================================
// McuOutput 串口/USB直连云台MCU硬件输出
// ============================================================================

static_assert(std::is_trivially_copyable_v<talos_gimbal::SendSimpleVisionData>);
static_assert(std::is_trivially_copyable_v<talos_gimbal::SendVisionData>);
static_assert(std::is_trivially_copyable_v<talos_gimbal::SendQuantaData>);

McuOutput::McuOutput(std::shared_ptr<talos_gimbal::McuDeviceHandle> device) noexcept
    : device_(std::move(device)) {}

void McuOutput::send(const L5::WeaponCommand& cmd) const noexcept {
    if (!device_) [[unlikely]] {
        SPDLOG_ERROR("McuOutput::send: device is null, dropping weapon command");
        return;
    }
    if (!device_->is_connected()) [[unlikely]] {
        SPDLOG_ERROR("McuOutput::send: device disconnected, dropping weapon command");
        return;
    }

    // 串口模式：改成下发完整数据包（包含开火指令和pitch）
    if (device_->is_serial()) 
    {
        talos_gimbal::SendVisionData packet{
            .header = {
                .sof = talos_gimbal::HeaderFrame::SoF(), 
                .len = sizeof(talos_gimbal::SendVisionData::data), 
                .id  = 0x02, // 使用完整视觉指令包ID
            },
            .data = {
                .fire_advice  = cmd.fire,
                .target_yaw   = static_cast<float>(cmd.yaw * kRadToDeg),
                .target_pitch = -static_cast<float>(cmd.pitch * kRadToDeg),
                .ref_yaw_v    = static_cast<float>(cmd.yaw_vel * kRadToDeg),
                .ref_pitch_v  = -static_cast<float>(cmd.pitch_vel * kRadToDeg),
                .ref_yaw_a    = static_cast<float>(cmd.yaw_accel * kRadToDeg),
                .ref_pitch_a  = -static_cast<float>(cmd.pitch_accel * kRadToDeg),
                .distance     = static_cast<float>(cmd.distance),
            },
            .eof = talos_gimbal::HeaderFrame::EoF(),
        };
        
        // 打印发送的数据，方便调试
        SPDLOG_INFO("发给串口MCU -> ID: 0x02, Yaw: {:.2f}°, Pitch: {:.2f}°, Fire: {}, Dist: {:.2f}m", 
                    packet.data.target_yaw, 
                    packet.data.target_pitch, 
                    packet.data.fire_advice, 
                    packet.data.distance);

        if (auto result = device_->send_sync(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet)); !result) {
            SPDLOG_ERROR("🚨发送串口失败: {}", result.error());
        }
    } else {
        // USB模式：下发完整视觉指令
        talos_gimbal::SendVisionData packet{
            .header =
                {
                         .sof = talos_gimbal::HeaderFrame::SoF(),
                         .len = sizeof(talos_gimbal::SendVisionData::data),
                         .id  = 0x02,
                         },
            .data =
                {
                         .fire_advice  = cmd.fire,
                         .target_yaw   = static_cast<float>(cmd.yaw * kRadToDeg),
                         .target_pitch = -static_cast<float>(cmd.pitch * kRadToDeg),
                         .ref_yaw_v    = static_cast<float>(cmd.yaw_vel * kRadToDeg),
                         .ref_pitch_v  = -static_cast<float>(cmd.pitch_vel * kRadToDeg),
                         .ref_yaw_a    = static_cast<float>(cmd.yaw_accel * kRadToDeg),
                         .ref_pitch_a  = -static_cast<float>(cmd.pitch_accel * kRadToDeg),
                         .distance     = static_cast<float>(cmd.distance),
                         },
            .eof = talos_gimbal::HeaderFrame::EoF(),
        };
        
        SPDLOG_INFO("发给USB MCU -> ID: 0x02, Yaw: {:.2f}°, Pitch: {:.2f}°, Fire: {}, Dist: {:.2f}m", 
                    packet.data.target_yaw, 
                    packet.data.target_pitch, 
                    packet.data.fire_advice, 
                    packet.data.distance);

        if (auto result = device_->send_sync(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet)); !result) {
            SPDLOG_ERROR("🚨发送USB失败: {}", result.error());
        }
    }
}

void McuOutput::send_quanta(const quanta::QuantaPacket& packet) const noexcept {
    if (!device_) [[unlikely]] return;
    if (!device_->is_connected()) [[unlikely]] return;
    if (device_->is_serial()) return;

    constexpr auto data_length_raw = sizeof(talos_gimbal::SendQuantaData::data);
    static_assert(data_length_raw < 4096);
    constexpr uint8_t data_length_hi = data_length_raw >> 8;
    static_assert((data_length_hi & 0b1111) == data_length_hi);
    constexpr uint8_t data_length_protocol = data_length_raw & 0b11111111;
    constexpr uint8_t data_id_protocol = (data_length_hi << 4) | 0x04;

    constexpr std::size_t kMaxCustomBlockBytes =
        sizeof(std::declval<talos_gimbal::SendQuantaData>().data.custom_byte_block);

    const auto bytes = packet.bytes();
    if (bytes.empty() || bytes.size() > kMaxCustomBlockBytes) return;

    static uint32_t s = 0;
    talos_gimbal::SendQuantaData out{
        .header =
            {
                     .sof = talos_gimbal::HeaderFrame::SoF(),
                     .len = data_length_protocol,
                     .id  = data_id_protocol,
                     },
        .time_stamp = static_cast<uint32_t>(s++),
        .data =
            {
                     .custom_byte_block_len = static_cast<uint16_t>(bytes.size()),
                     .custom_byte_block     = {},
                     },
        .eof = talos_gimbal::HeaderFrame::EoF(),
    };

    std::memcpy(out.data.custom_byte_block, bytes.data(), bytes.size());
    device_->send_sync(reinterpret_cast<uint8_t*>(&out), sizeof(out));
}

// ============================================================================
// ChiralOutput 新一代Chiral协议云台输出
// ============================================================================

ChiralOutput::ChiralOutput(std::shared_ptr<talos::chiral::gimbal::TalosEndpoint> device) noexcept
    : device_(std::move(device)) {}

void ChiralOutput::send(const L5::WeaponCommand& cmd) const noexcept {
    if (!device_) [[unlikely]] {
        SPDLOG_ERROR("ChiralOutput::send: device is null, dropping weapon command");
        return;
    }

    device_->write(
        talos::chiral::gimbal::McuRequest{
            .timestamp_ns_system_clock = static_cast<int64_t>(cmd.timestamp_ns),
            .fire_advice               = cmd.fire,
            .target_yaw                = static_cast<float>(cmd.yaw * kRadToDeg),
            .target_pitch              = -static_cast<float>(cmd.pitch * kRadToDeg),
            .ref_yaw_v                 = static_cast<float>(cmd.yaw_vel * kRadToDeg),
            .ref_pitch_v               = -static_cast<float>(cmd.pitch_vel * kRadToDeg),
            .ref_yaw_a                 = static_cast<float>(cmd.yaw_accel * kRadToDeg),
            .ref_pitch_a               = -static_cast<float>(cmd.pitch_accel * kRadToDeg),
            .distance                  = static_cast<float>(cmd.distance),
        });
        
    SPDLOG_INFO("发给Chiral云台 -> Yaw: {:.2f}°, Pitch: {:.2f}°, Fire: {}, Dist: {:.2f}m", 
                cmd.yaw * kRadToDeg, 
                -cmd.pitch * kRadToDeg, 
                cmd.fire, 
                cmd.distance);
}

void ChiralOutput::send_quanta(const quanta::QuantaPacket& packet) const noexcept {
    (void)packet;
}

// ============================================================================
// OutputInterface 顶层统一输出接口
// ============================================================================

OutputInterface::OutputInterface(OutputMode mode) noexcept
    : mode_(std::move(mode)) {}

void OutputInterface::send(const L5::WeaponCommand& cmd) noexcept {
    std::visit([&cmd](auto& output) { output.send(cmd); }, mode_);
}

auto OutputInterface::create_ipc(std::shared_ptr<ipc::ShmClient> client) noexcept
    -> std::expected<OutputInterface, std::string> {
    return OutputInterface(IpcOutput(std::move(client)));
}

auto OutputInterface::create_chiral(
    std::shared_ptr<talos::chiral::gimbal::TalosEndpoint> client) noexcept
    -> std::expected<OutputInterface, std::string> {
    return OutputInterface(ChiralOutput(std::move(client)));
}

auto OutputInterface::create_usb(
    const uint16_t vendor_id, const std::optional<uint16_t> product_id) noexcept
    -> std::expected<OutputInterface, std::string> {
    auto device_result = talos_gimbal::McuDeviceHandle::create_usb(vendor_id, product_id);
    if (!device_result) {
        return std::unexpected(std::move(device_result).error());
    }
    return OutputInterface(McuOutput(
        std::make_shared<talos_gimbal::McuDeviceHandle>(std::move(device_result).value())));
}

auto OutputInterface::create_serial(const std::string& device_path, int baud_rate) noexcept
    -> std::expected<OutputInterface, std::string> {
    auto device_result = talos_gimbal::McuDeviceHandle::create_serial(device_path, baud_rate);
    if (!device_result) {
        return std::unexpected(std::move(device_result).error());
    }
    return OutputInterface(McuOutput(
        std::make_shared<talos_gimbal::McuDeviceHandle>(std::move(device_result).value())));
}

} // namespace fcs::L1

