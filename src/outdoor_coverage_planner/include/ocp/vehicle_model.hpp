#pragma once

// =============================================================================
//  vehicle_model.hpp
//  车辆模型：读取 vehicle_model.current.json，并向规划器提供：
//    1) 物理外廓 / 带 0.5m 安全距离的碰撞外廓；
//    2) 双前刷的几何（扫幅、刷盘中心、覆盖带宽）；
//    3) 最小转弯半径、速度、清扫行距等约束；
//    4) 碰撞检测用的足迹采样点。
//
//  重要约定（来自资料与 JSON）：
//    - base_link 位于前后轴中点，车头朝 +x。
//    - 前刷圆心在 (0.39945, ±0.305245) m，半径 0.191 m。
//    - 有效扫幅 = 两前刷最外缘之间的整体宽度 = 2*(0.305245+0.191) = 0.99249 m。
//      两个刷盘之间的 0.22849 m 间隙按用户要求“不算漏扫”。
//    - 车辆实际安全外廓 safety_footprint 已经包含 0.5m 缓冲，因此碰撞检测时
//      只需检查该外廓是否进入“禁行区域”，不需要再额外加一次 0.5m。
// =============================================================================

#include <string>
#include <vector>

#include "ocp/geometry.hpp"

namespace ocp
{

// 单个刷盘参数（JSON 中的 brushes 数组）
struct Brush
{
  std::string name;
  double center_x = 0.0;   // 刷盘圆心相对 base_link 的 x
  double center_y = 0.0;   // 刷盘圆心相对 base_link 的 y
  double radius = 0.0;     // 刷盘半径
};

struct VehicleModel
{
  std::string model_id;

  // ---- 尺寸与运动学 ----
  double wheelbase = 0.7989;                 // 轴距
  double rear_to_base_offset = 0.39945;      // 后轴到 base_link 的距离
  double vehicle_length = 1.4595;
  double vehicle_width = 0.70;
  double vehicle_height = 1.214;
  double max_steering_deg = 75.0;            // 舵轮最大转角

  // 名义自行车模型最小转弯半径（798.9mm / tan75°）与 gz-sim8 后端限制分别记录；
  // 规划时取两者较大值，保证仿真后端也能执行。
  double kinematic_min_radius = 0.21406460983322392;
  double gz_sim_min_radius = 0.8270821405296154;
  double planning_radius = 0.8270821405296154;

  // ---- 安全与清扫 ----
  double safety_distance = 0.5;              // 实体外廓到障碍/禁区的净距
  double sweep_width = 0.99249;              // 双前刷整体有效扫幅
  double nominal_cleaning_width = 1.0;       // 名义清扫宽度（资料中用于行距计算）
  double overlap = 0.10;                     // 相邻路线最小重叠
  double lane_pitch = 0.90;                  // JSON 推荐行距
  double min_speed = 0.3;
  double max_speed = 0.5;
  double reverse_speed = 0.3;                // 资料：倒车最大 0.3 m/s，JSON 未存该字段

  // ---- 刷盘 ----
  std::vector<Brush> brushes;
  double brush_center_distance = 0.61049;    // 两刷圆心距
  double dual_brush_gap = 0.22849;           // 两刷内缘间隙（覆盖时忽略）

  // ---- 外廓（base_link 坐标系） ----
  std::vector<Vec2> physical_footprint;      // 物理外廓（含刷盘外缘）
  std::vector<Vec2> safety_footprint;        // 物理外廓 + 0.5m 安全距离

  // 安全外廓的凸包。碰撞检测时只检查凸包边界/内部采样点，
  // 因为资料明确该外廓是“circumscribed convex body+two-brush hull”。
  std::vector<Vec2> safety_hull;

  // 预计算的 footprint 采样点（base_link 坐标系）。用于快速碰撞检测。
  std::vector<Vec2> safety_samples;

  // ---------------------------------------------------------------------------
  // 读取 JSON。失败时抛出 std::runtime_error，并在异常信息中给出文件路径。
  // ---------------------------------------------------------------------------
  static VehicleModel fromJsonFile(const std::string & path);

  // 计算/刷新凸包与碰撞采样点。step 为采样间距（米）。
  void buildCollisionSamples(double step = 0.12);

  // 双前刷最外侧到 base_link 中线的横向半宽 = 0.305245 + 0.191
  double brushHalfWidth() const;

  // 刷盘前沿相对 base_link 的最远纵向距离 = 0.39945 + 0.191
  double brushFrontOffset() const;

  // 刷盘后沿相对 base_link 的最近纵向距离 = 0.39945 - 0.191
  double brushRearOffset() const;

  // 一个直线清扫段的“刷盘外包矩形”四个角点（世界坐标）。
  // a、b 为车辆 base_link 沿行驶方向的起点和终点（含运动方向，a->b）。
  // 覆盖带位于车头刷盘处，因此矩形沿行驶方向从 a+rearOffset 延伸到 b+frontOffset，
  // 横向半宽为 brushHalfWidth()。两盘之间的间隙按用户要求整体计入覆盖。
  std::vector<Vec2> brushSwathCorners(const Vec2 & a, const Vec2 & b) const;

  // 把“实际安全外廓”从 base_link 坐标变换到世界坐标
  std::vector<Vec2> safetyFootprintWorld(const Pose2 & pose) const;

  // 把预计算采样点变换到世界坐标
  std::vector<Vec2> safetySamplesWorld(const Pose2 & pose) const;

  // 严格满足“至少 100mm 重叠”的行距：
  //   sweep_width - overlap = 0.99249 - 0.100 = 0.89249 m。
  // 注意：JSON 中 lane_pitch=0.9 是按 1.0m 名义宽度算的；
  // 若用真实刷包络 0.99249m，0.9m 行距只剩 92.49mm 重叠，不满足 100mm。
  // 因此规划默认取 min(0.9, sweep_width-overlap)=0.89249m，并保留可配置项。
  double strictLanePitch() const;

  // 把 JSON 参数与资料文字做一致性检查，返回人类可读的警告列表。
  std::vector<std::string> validateAgainstDocumentation() const;

  // 输出摘要（用于日志/统计 JSON）
  std::string summary() const;
};

}  // namespace ocp
