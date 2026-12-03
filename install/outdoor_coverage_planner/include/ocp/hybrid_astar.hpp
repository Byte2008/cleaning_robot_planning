#pragma once

// =============================================================================
//  hybrid_astar.hpp
//  带曲率约束的 Hybrid A* 连接器。
//
//  用途：
//    牛耕式车道之间、沿边轮廓段之间、以及补扫段之间的“转场”不能是任意折线，
//    因为车辆是阿克曼/舵轮底盘，必须满足最小转弯半径
//        R = max(0.2140646, 0.8270821) = 0.8270821 m。
//    普通 A* 的 8 邻域折线会产生原地拐角，无法执行。
//
//  做法：
//    - 状态 = (x, y, yaw)，用 0.2m × 0.2m × 5° 离散化；
//    - 运动基元 = 前进/倒车 × 左转/直行/右转，曲率固定为 ±1/R 或 0；
//    - 每个基元按 0.1m 细分做安全外廓碰撞检查；
//    - 目标附近用 xy/yaw 容差收束，避免离散化导致永远到不了精确点。
//
//  倒车速度 0.3m/s 是允许的，因此基元包含倒车，便于在狭窄处完成掉头；
//  但倒车代价更高，搜索会优先选择前进。
// =============================================================================

#include <vector>

#include "ocp/geometry.hpp"
#include "ocp/planning_grid.hpp"
#include "ocp/vehicle_model.hpp"

namespace ocp
{

struct HybridAStarConfig
{
  double xy_resolution = 0.20;       // 位置离散分辨率
  int yaw_bins = 72;                 // 航向离散数（72 -> 5°）
  double step_forward = 0.25;        // 前进基元长度
  double step_reverse = 0.20;        // 倒车基元长度
  double goal_xy_tolerance = 0.45;   // 到目标点的位置容差
  double goal_yaw_tolerance = 0.25;  // 到目标航向的容差（rad）
  int max_expansions = 150000;       // 搜索节点上限
  double max_plan_time_sec = 2.0;    // 单次连接时间上限
  double reverse_cost_factor = 1.5;  // 倒车代价放大
  double steer_cost = 0.04;          // 打方向盘的小惩罚
  double clearance_margin = 0.02;    // 运动基元碰撞检查额外裕量
  double start_goal_margin = 0.005;  // 起终点允许的最小净距（贴边清扫段可能需要更小）
};

class HybridAStar
{
public:
  HybridAStar(const PlanningGrid & grid, const VehicleModel & vehicle,
    const HybridAStarConfig & cfg = HybridAStarConfig());

  // 规划从 start 到 goal 的可行路径（包含起终点，按 0.1m 重采样）。
  // 返回 false 表示在限定时间内没有找到可行连接。
  bool plan(const Pose2 & start, const Pose2 & goal, std::vector<Pose2> & path) const;

  // 供可视化/统计使用
  double minTurningRadius() const {return radius_;}
  int lastExpansions() const {return last_expansions_;}

private:
  const PlanningGrid & grid_;
  const VehicleModel & vehicle_;
  HybridAStarConfig cfg_;
  double radius_ = 0.8270821405296154;
  double curvature_ = 1.0 / 0.8270821405296154;
  mutable int last_expansions_ = 0;

  // 内部节点
  struct Node
  {
    Pose2 pose;
    double g = 0.0;   // 已走代价
    double f = 0.0;   // g + heuristic
    uint64_t parent_key = 0;
    bool has_parent = false;
    uint64_t key = 0;
    double steer = 0.0;
    bool reverse = false;
  };

  uint64_t makeKey(int ix, int iy, int iyaw) const;
  int yawIndex(double yaw) const;

  // 把一个运动基元按 ds 积分，得到终点位姿
  static Pose2 integrate(const Pose2 & p, double curvature, double ds);

  // 检查一个基元从 pose 出发是否安全；返回终点位姿
  bool checkPrimitive(const Pose2 & start, double curvature, double ds,
    Pose2 & end) const;

  // 计算启发式：欧氏距离 + 航向差惩罚
  double heuristic(const Pose2 & a, const Pose2 & goal) const;

  // 把离散路径重采样为 0.1m 的连续位姿
  std::vector<Pose2> resamplePath(const std::vector<Pose2> & raw, double step) const;
};

}  // namespace ocp
