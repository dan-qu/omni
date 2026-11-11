/**
 * @file rm_calibration_main.cpp
 * @brief RM 机器人标定工具主程序 - 相机内参标定 + 手眼外参标定一体化工具
 */

// ===================== 标定业务模块头文件 =====================
#include "calibration/calibration_board.hpp"        
#include "calibration/calibration_config.hpp"         
#include "calibration/calibration_systems.hpp"        
#include "calibration/chessboard_detector.hpp"        
#include "calibration/handeye_calibrator.hpp"         
#include "calibration/intrinsic_calibrator.hpp"        

// ===================== 机器人通用业务头文件 =====================
#include "camera_config.hpp"                          
#include "core/armor_types.hpp"                       
#include "core/trajectory/resource.hpp"               
#include "L5_weapon/enhanced/weapon_systems.hpp"      // 用于 WeaponCommand
#include "core/runtime.hpp"                           // 用于补充 ECS 资源

// ===================== 日志、调试可视化 =====================
#include "spdlog_hook.hpp"                            

// ===================== Talos框架底层公共头文件 =====================
#include "config.hpp"                                 
#include "core/channel_topics.hpp"                    
#include "core/time.hpp"                              
#include "foxglove_server.hpp"                        
#include "foxglove_sink.hpp"                          
#include "runtime/l1_l2_setup.hpp"                    
#include "scheduler/scheduler.hpp"                    
#include "toml_helper.hpp"                             
#include "toml_helper_eigen.hpp"                      

// ===================== 调度器错误格式化打印 =====================
#include "scheduler/error_formatter.hpp"

// ===================== C++标准库 =====================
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
            else { SPDLOG_ERROR("无效标定模式: {}", mode_str); return 1; }
        } else if (arg == "--intrinsic" && i + 1 < argc) {
            intrinsic_path = argv[++i];
        } else if (arg == "--daedalus") {
            daedalus_override = true;
        }
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    SPDLOG_INFO("RM标定工具启动中...");
    SPDLOG_INFO("加载配置文件: {}", config_path);

    auto config_result = CalibrationConfig::load_from_file(config_path);
    if (!config_result) {
        SPDLOG_ERROR("加载标定配置失败: {}", config_result.error());
        return 1;
    }
    auto config = std::make_shared<CalibrationConfig>(std::move(*config_result));

    if (mode_override) config->mode = *mode_override;
    if (daedalus_override) config->input.daedalus = *daedalus_override;

    const bool use_daedalus = config->input.daedalus;

    SPDLOG_INFO("标定模式: {}", magic_enum::enum_name(config->mode));
    SPDLOG_INFO("图像输入源: {}", use_daedalus ? "Daedalus仿真器" : "真实硬件相机");
    SPDLOG_INFO("标定板类型: {}", magic_enum::enum_name(config->board.type));
    SPDLOG_INFO("标定板尺寸: {}x{}格, 方格边长 {} mm", config->board.width, config->board.height, config->board.square_size * 1000);

    auto board_result = create_board(config->board, config->charuco);
    if (!board_result) {
        SPDLOG_ERROR("创建标定板检测器失败: {}", board_result.error());
        return 1;
    }
    auto board = std::shared_ptr<CalibrationBoard>(std::move(*board_result));

    auto intrinsic_calibrator = std::make_shared<IntrinsicCalibrator>(config->capture, config->intrinsic);
    auto handeye_calibrator = std::make_shared<HandEyeCalibrator>(config->capture, config->handeye);

    auto intrinsic_result = std::make_shared<IntrinsicResult>();
    if (!intrinsic_path.empty()) {
        auto loaded = toml::parse_file(intrinsic_path);
        if (!loaded) {
            SPDLOG_ERROR("加载外部内参文件失败: {}", intrinsic_path);
            return 1;
        }
        if (auto cam = loaded.table()["camera"].as_table()) {
            auto cam_cfg = toml_helper::from_table<fcs::CameraConfig>(*cam);
            if (cam_cfg) {
                intrinsic_result->camera_matrix       = cam_cfg->camera_matrix;
                intrinsic_result->distort_coefficient = cam_cfg->distort_coefficient;
                intrinsic_result->width               = cam_cfg->width;
                intrinsic_result->height              = cam_cfg->height;
                SPDLOG_INFO("成功从 {} 加载相机内参", intrinsic_path);
            }
        }
    }

    if (config->mode == CalibrationMode::Handeye && intrinsic_result->width == 0) {
        SPDLOG_ERROR("手眼标定模式必须传入相机内参文件，请使用 --intrinsic <路径>");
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
    // 强制指定标定工具连接串口
    hardware_config.mcu->mcu_backend = fcs::McuBackend::Serial;
    hardware_config.mcu->serial_device = "/dev/ttyACM0";
    hardware_config.mcu->serial_baud_rate = 115200;
    
    hardware_config.extrinsic       = fcs::RobotExtrinsicConfig{};
    
    // 插入底层依赖的全部 ECS 资源
    world.insert_resource(fcs::core::trajectory::bullet_speed_data{.bullet_speed = 25.0});
    world.insert_resource(fcs::ArmorColor::Blue);
    world.emplace_resource<fcs::core::CapabilityState>(fcs::core::CapabilityMask{});
    static_cast<void>(world.emplace_resource<fcs::core::FollowingState>());

    fcs::hardware::HardwareBackendConfig backend_cfg;
    if (use_daedalus) {
        backend_cfg = fcs::hardware::DaedalusConfig{};
    } else {
        backend_cfg = fcs::hardware::DirectConfig{
            .camera_only = false, // 开启 MCU
            .transport   = fcs::hardware::Transport::Direct,
            .hardware    = hardware_config,
        };
    }

    auto setup_result = fcs::runtime::setup_l1(world, scheduler, std::move(backend_cfg));
    if (!setup_result) {
        SPDLOG_ERROR("L1/L2运行时环境初始化失败: {}", setup_result.error());
        return 1;
    }

    std::shared_ptr<fcs::visualization::FoxgloveServer> foxglove_server;
    if (config->foxglove.enabled) {
        auto server_result = fcs::visualization::create_foxglove_server(config->foxglove);
        if (!server_result) {
            SPDLOG_WARN("Foxglove可视化服务启动失败: {}", server_result.error());
        } else {
            foxglove_server = std::move(*server_result);
            fcs::visualization::attach_foxglove_sink(*foxglove_server);
            world.insert_resource(foxglove_server);
            if (config->foxglove.transport == fcs::FoxgloveTransport::WebSocket) {
                SPDLOG_INFO("Foxglove WebSocket可视化服务启动 {}:{}", config->foxglove.host, config->foxglove.port);
            } else {
                SPDLOG_INFO("Foxglove MCAP录包文件输出路径: {}", config->foxglove.mcap_path);
            }
        }
    }

    world.insert_resource(config);
    world.insert_resource(status);
    world.insert_resource(intrinsic_result);

    register_calibration_systems(
        scheduler, config, board, intrinsic_calibrator, handeye_calibrator, intrinsic_result);

    // 注册假的武器写入端，解决 OrphanedReader 报错
    scheduler.add_system<talos::fixed_rate<100, 1>>(
        "dummy_weapon_writer",
        [](talos::spmc_mut<fcs::L5::WeaponCommand, fcs::WeaponCommandChannelTopic> weapon_out) {
            fcs::L5::WeaponCommand dummy{};
            dummy.fire = false;
            weapon_out.write(dummy);
        });

    if (auto build_result = scheduler.build(); !build_result) {
        SPDLOG_CRITICAL("调度器构建失败，System依赖冲突: {}", build_result.error());
        return 1;
    }
    SPDLOG_INFO("标定系统调度器构建完成");
    SPDLOG_INFO("调度器后台线程启动，Ctrl+C安全退出");

    status->state = CalibrationState::Capturing;

    std::thread scheduler_thread([&scheduler]() {
        if (const auto result = scheduler.run(); !result) {
            SPDLOG_ERROR("调度器运行过程发生异常");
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
                        print_handeye_result(*result);
                        SPDLOG_INFO("手眼外参矩阵已保存至: {}", config->output.extrinsic_path);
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

    SPDLOG_INFO("收到退出信号，开始清理资源...");
    scheduler.stop();
    if (scheduler_thread.joinable()) scheduler_thread.join();

    return 0;
}
