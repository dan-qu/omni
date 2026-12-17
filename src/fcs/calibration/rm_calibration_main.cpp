/**
 * @file rm_calibration_main.cpp
 * @brief RM 机器人标定工具主程序 - 相机内参标定 + 手眼外参标定一体化工具
 */

#include "calibration/calibration_board.hpp"        
#include "calibration/calibration_config.hpp"         
#include "calibration/calibration_systems.hpp"        
#include "calibration/chessboard_detector.hpp"        
#include "calibration/handeye_calibrator.hpp"         
#include "calibration/intrinsic_calibrator.hpp"        

#include "camera_config.hpp"                          
#include "core/armor_types.hpp"                       
#include "core/trajectory/resource.hpp"               
#include "L5_weapon/enhanced/weapon_systems.hpp"
#include "core/runtime.hpp"                           

#include "spdlog_hook.hpp"                            

#include "config.hpp"                                 
#include "core/channel_topics.hpp"                    
#include "core/time.hpp"                              
#include "foxglove_server.hpp"                        
#include "foxglove_sink.hpp"                          
#include "runtime/l1_l2_setup.hpp"                    
#include "scheduler/scheduler.hpp"                    
#include "toml_helper.hpp"                             
#include "toml_helper_eigen.hpp"                      

#include "scheduler/error_formatter.hpp"

#include <atomic>                                     
#include <chrono>                                     
#include <csignal>                                    
#include <iostream>                                   
#include <spdlog/spdlog.h>                            
#include <thread>                                     

using namespace fcs::calibration;

std::atomic<bool> g_running{true};

void signal_handler(int /*sig*/) {
    g_running = false;
}

void print_usage() {
    std::cout << R"(
RM Calibration Tool - Camera Intrinsic and Hand-Eye Calibration
Usage: rm_calibration [options]
)";
}

int main(int argc, char* argv[]) {
    init_logger();

    std::string config_path = "calibration.toml";
    std::string intrinsic_path;
    std::optional<CalibrationMode> mode_override;
    std::optional<bool> daedalus_override;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string mode_str = argv[++i];
            auto mode = magic_enum::enum_cast<CalibrationMode>(mode_str);
            if (mode) mode_override = *mode;
            else { return 1; }
        } else if (arg == "--intrinsic" && i + 1 < argc) {
            intrinsic_path = argv[++i];
        } else if (arg == "--daedalus") {
            daedalus_override = true;
        }
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    auto config_result = CalibrationConfig::load_from_file(config_path);
    if (!config_result) {
        return 1;
    }
    auto config = std::make_shared<CalibrationConfig>(std::move(*config_result));

    if (mode_override) config->mode = *mode_override;
    if (daedalus_override) config->input.daedalus = *daedalus_override;

    const bool use_daedalus = config->input.daedalus;

    auto board_result = create_board(config->board, config->charuco);
    if (!board_result) {
        return 1;
    }
    auto board = std::shared_ptr<CalibrationBoard>(std::move(*board_result));

    auto intrinsic_calibrator = std::make_shared<IntrinsicCalibrator>(config->capture, config->intrinsic);
    auto handeye_calibrator = std::make_shared<HandEyeCalibrator>(config->capture, config->handeye);

    auto intrinsic_result = std::make_shared<IntrinsicResult>();
    if (!intrinsic_path.empty()) {
        auto loaded = toml::parse_file(intrinsic_path);
        if (!loaded) {
            return 1;
        }
        if (auto cam = loaded.table()["camera"].as_table()) {
            auto cam_cfg = toml_helper::from_table<fcs::CameraConfig>(*cam);
            if (cam_cfg) {
                intrinsic_result->camera_matrix       = cam_cfg->camera_matrix;
                intrinsic_result->distort_coefficient = cam_cfg->distort_coefficient;
                intrinsic_result->width               = cam_cfg->width;
                intrinsic_result->height              = cam_cfg->height;
            }
        }
    }

    if (config->mode == CalibrationMode::Handeye && intrinsic_result->width == 0) {
        return 1;
    }

    auto status = std::make_shared<CalibrationStatus>();
    status->state = CalibrationState::Idle;
    status->target_samples = config->capture.min_samples;

    talos::Scheduler scheduler;
    auto& world = scheduler.world();

    [[maybe_unused]] auto& tf_buffer = world.emplace_resource<fast_tf::CoordinateSystem>();

    fcs::HardwareConfig hardware_config;
    hardware_config.camera          = fcs::CameraConfig{};
    hardware_config.camera->width   = config->width;
    hardware_config.camera->height  = config->height;
    hardware_config.camera->profile = config->profile;
    
    hardware_config.mcu             = fcs::McuConfig{};
    hardware_config.mcu->mcu_backend = fcs::McuBackend::Serial;
    hardware_config.mcu->serial_device = "/dev/ttyACM0";
    hardware_config.mcu->serial_baud_rate = 115200;
    
    hardware_config.extrinsic       = fcs::RobotExtrinsicConfig{};
    
    world.insert_resource(fcs::core::trajectory::bullet_speed_data{.bullet_speed = 25.0});
    world.insert_resource(fcs::ArmorColor::Blue);
    world.emplace_resource<fcs::core::CapabilityState>(fcs::core::CapabilityMask{});
    static_cast<void>(world.emplace_resource<fcs::core::FollowingState>());

    fcs::hardware::HardwareBackendConfig backend_cfg;
    if (use_daedalus) {
        backend_cfg = fcs::hardware::DaedalusConfig{};
    } else {
        backend_cfg = fcs::hardware::DirectConfig{
            .camera_only = false,
            .transport   = fcs::hardware::Transport::Direct,
            .hardware    = hardware_config,
        };
    }

    auto setup_result = fcs::runtime::setup_l1(world, scheduler, std::move(backend_cfg));
    if (!setup_result) {
        return 1;
    }

    std::shared_ptr<fcs::visualization::FoxgloveServer> foxglove_server;
    if (config->foxglove.enabled) {
        auto server_result = fcs::visualization::create_foxglove_server(config->foxglove);
        if (!server_result) {
        } else {
            foxglove_server = std::move(*server_result);
            fcs::visualization::attach_foxglove_sink(*foxglove_server);
            world.insert_resource(foxglove_server);
        }
    }

    world.insert_resource(config);
    world.insert_resource(status);
    world.insert_resource(intrinsic_result);

    register_calibration_systems(
        scheduler, config, board, intrinsic_calibrator, handeye_calibrator, intrinsic_result);

    scheduler.add_system<talos::fixed_rate<100, 1>>(
        "dummy_weapon_writer",
        [](talos::spmc_mut<fcs::L5::WeaponCommand, fcs::WeaponCommandChannelTopic> weapon_out) {
            fcs::L5::WeaponCommand dummy{};
            dummy.fire = false;
            weapon_out.write(dummy);
        });

    if (auto build_result = scheduler.build(); !build_result) {
        return 1;
    }

    status->state = CalibrationState::Capturing;

    std::thread scheduler_thread([&scheduler]() {
        if (const auto result = scheduler.run(); !result) {
        }
    });

    while (g_running) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        uint32_t current_samples = 0;
        if (config->mode == CalibrationMode::Intrinsic) {
            current_samples = intrinsic_calibrator->sample_count();
        } else if (config->mode == CalibrationMode::Handeye) {
            current_samples = handeye_calibrator->sample_count();
        }

        if (config->capture.auto_capture && current_samples >= config->capture.min_samples && status->state == CalibrationState::Capturing) {
            SPDLOG_INFO("已采集足够标定样本，自动执行标定计算...");
            status->state = CalibrationState::Calibrating;

            if (config->mode == CalibrationMode::Intrinsic) {
                auto result = intrinsic_calibrator->calibrate(cv::Size(config->width, config->height));
                if (result) {
                    *intrinsic_result = *result;
                    if (auto save_result = save_intrinsic_result(*result, config->output.intrinsic_path); !save_result) {
                        SPDLOG_ERROR("内参结果保存失败: {}", save_result.error());
                    } else {
                        SPDLOG_INFO("相机内参已保存至: {}", config->output.intrinsic_path);
                        SPDLOG_INFO("内参标定重投影RMS误差: {:.4f} 像素", result->rms_error);
                        status->state = CalibrationState::Completed;
                    }
                } else {
                    SPDLOG_ERROR("内参标定求解失败: {}", result.error());
                    status->state = CalibrationState::Failed;
                }
            } else if (config->mode == CalibrationMode::Handeye) {
                auto result = handeye_calibrator->calibrate();
                if (result) {
                    if (auto save_result = save_handeye_result(*result, config->output.extrinsic_path, config->handeye.method); !save_result) {
                        SPDLOG_ERROR("手眼外参保存失败: {}", save_result.error());
                    } else {
                        SPDLOG_INFO("手眼外参矩阵已保存至: {}", config->output.extrinsic_path);
                        SPDLOG_INFO("手眼标定RMS误差: {:.4f} mm", result->rms_error * 1000.0);
                        status->state = CalibrationState::Completed;
                    }
                } else {
                    SPDLOG_ERROR("手眼标定求解失败: {}", result.error());
                    status->state = CalibrationState::Failed;
                }
            }
            if (status->state == CalibrationState::Completed) g_running = false;
        }
    }

    scheduler.stop();
    if (scheduler_thread.joinable()) scheduler_thread.join();

    return 0;
}