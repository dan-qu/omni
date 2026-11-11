#pragma once
// 全局轨迹顶层配置结构体 TrajectoryConfig
#include "../config.hpp"
// 模型通用配置结构体（重力、阻力系数、模型类型枚举 ModelType）
#include "../model/config.hpp"
// 理想无阻力弹道模型 IdealModel 头文件
#include "../model/ideal.hpp"
// 线性空气阻力模型 LinearDragModel 头文件
#include "../model/linear_drag.hpp"
// 求解器抽象接口定义
#include "solver_interfaces.hpp"
// 直接解析解求解器 DirectSolver、TrajectorySolver 基类
#include "trajectory_solver.hpp"

// 智能独占指针 std::unique_ptr、std::make_unique
#include <memory>

namespace fcs::core::trajectory::solver {

/**
 * @brief 轨迹求解器工厂内联函数，根据配置自动生成对应弹道求解器实例
 */
[[nodiscard]] inline std::unique_ptr<TrajectorySolver>
    create_solver(const TrajectoryConfig& config) noexcept {
    switch (config.model->type) {
    case model::ModelType::Ideal:
        return std::make_unique<DirectSolver>(
            std::make_unique<model::IdealModel>(config.model->gravity));
    case model::ModelType::LinearDrag:
        return std::make_unique<DirectSolver>(std::make_unique<model::LinearDragModel>(model::LinearDragModel::ResistanceParams
            {.gravity = config.model->gravity, .resistance = config.model->resistance}));
    }
    return nullptr;  // 兜底
}

} // namespace fcs::core::trajectory::solver
