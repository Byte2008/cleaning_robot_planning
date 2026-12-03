#pragma once

// =============================================================================
//  coverage_planner.hpp
//  全覆盖路径规划核心。
//
//  总体流程：
//    1) 用安全距离场把作业区切成若干“车辆中心可到达”的连通分区（island）。
//       由于 0.5m 安全距离 + 车宽，真实地图会被建筑/树木/禁区切成多个互不连通的
//       区域，这是物理约束决定的，规划器必须显式处理，不能假装有一条连续路线。
//    2) 每个分区内部：
//         a. 沿分区边界生成“沿边清扫段”（轮廓），保证边界附近的覆盖；
//         b. 在分区内部按牛耕式（boustrophedon）生成等间距直车道；
//         c. 用贪心最近邻确定清扫段顺序；
//         d. 段与段之间用 Hybrid A*（曲率约束 R=0.827m）连接。
//    3) 把每个清扫段的刷盘扫幅栅格化，统计覆盖率。
//    4) 所有分区各自形成一条 tour；分区之间不强行连接（否则会穿越障碍/安全区）。
//
//  术语：
//    - 目标区 target：刷盘能安全扫到的区域（到禁行区 >= 0.5m）。
//    - 中心种子 centerSeed：base_link 能到达的种子区域（到禁行区 >= 刷半宽+0.5m）。
//    - 分区 island：centerSeed 的 8 连通分量。
// =============================================================================

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ocp/geometry.hpp"
#include "ocp/hybrid_astar.hpp"
#include "ocp/planning_grid.hpp"
#include "ocp/vehicle_model.hpp"

namespace ocp
{

// 路径点类型：清扫 / 转场
enum class PathPointType
{
  CLEAN = 0,
  TRANSIT = 1
};

struct PathSample
{
  Pose2 pose;
  double s = 0.0;                 // 从 tour 起点累计的弧长
  PathPointType type = PathPointType::CLEAN;
  int segment_id = -1;
};

// 一个清扫段。centerline 的先后顺序不代表实际行驶方向；
// 实际方向由排序阶段的 reversed 标志决定。
struct CleaningSegment
{
  int id = -1;
  int island_id = -1;
  bool is_contour = false;
  Polyline centerline;
  double length = 0.0;
};

// 一条完整作业路线（一个分区一条）
struct Tour
{
  int id = -1;
  int island_id = -1;
  std::vector<PathSample> samples;
  std::vector<int> sequence;      // 实际执行的 segment id 顺序（含方向信息在路径里）
  double cleaning_length = 0.0;
  double transit_length = 0.0;
  double total_length = 0.0;
  bool complete = false;          // 该分区所有生成的清扫段是否都执行完
  bool disconnected_start = false; // 该 leg 的起点与上一条 leg 不连通（需人工/拖车转移）
  std::vector<int> unreachable_segments;
};

struct CoveragePlannerConfig
{
  double grid_resolution = 0.10;      // 精细栅格 0.1m
  double grid_margin = 5.0;           // 地图裁剪余量

  // 行距为 0 时使用车辆模型 strictLanePitch()（0.89249m，保证 >=100mm 重叠）
  double lane_pitch = 0.0;
  double min_island_area = 2.0;       // 小于该面积的分区忽略（m^2）
  double min_segment_length = 0.60;   // 过短的清扫段丢弃
  double lane_end_margin = 0.25;      // 车道两端预留的转弯余量

  // 沿边轮廓：在距离禁行区 contour_offset 的位置提取等距轮廓。
  // 1.05 = 刷半宽 0.496245 + 安全距离 0.5 + 约 0.054 的栅格/曲率裕量。
  // 下限由安全外廓横向半宽（≈0.997m）决定；上限由内部核心区边界
  // (interior_clearance - 刷半宽 ≈ 1.104m) 决定，1.05 取在下界附近。
  bool enable_contour = true;
  double contour_offset = 1.05;
  double contour_approx_eps = 0.12;
  double contour_resample_step = 0.15;
  double min_contour_area = 0.0;      // 小于该面积的轮廓（小树/小杆）不做沿边，避免切得过碎
  double min_contour_length = 0.6;    // 沿边子段最短长度

  // 内部牛耕车道：只生成在距离禁行区 >= interior_clearance 的核心区，
  // 避免与沿边轮廓重复覆盖。
  // 1.60 ≈ contour_offset 1.05 + 刷半宽 0.496 + 0.054，使核心区刚好从
  // 轮廓扫幅外缘（1.05+0.496=1.546m）之外开始，避免两者之间留下未覆盖带。
  bool enable_interior_lanes = true;
  double interior_clearance = 1.60;

  // 补扫：主清扫后仍然漏扫的目标连通块，若面积大于阈值则尝试补充沿边/牛耕段
  bool enable_gap_fill = true;
  double gap_fill_min_area = 1.0;
  double gap_fill_pitch = 0.80;
  int gap_fill_iterations = 1;

  // 转场时刷盘是否仍然工作。实际清洁车转场通常不关刷；
  // 打开后统计的覆盖率会把转场扫过的区域也算进去（更符合“刷盘扫过即算”）。
  bool count_transit_coverage = true;

  // 可选起始位姿。未指定时每个分区从自身最左侧的清扫段开始。
  bool has_start_pose = false;
  Pose2 start_pose;

  // 连接器参数
  HybridAStarConfig astar;
};

struct CoveragePlannerResult
{
  CoveragePlannerConfig config;
  std::vector<Tour> tours;
  std::vector<CleaningSegment> segments;

  cv::Mat1b covered_mask;         // 精细栅格上的刷盘覆盖掩码
  double target_area = 0.0;       // m^2
  double covered_area = 0.0;      // m^2（covered ∩ target）
  double coverage_ratio = 0.0;    // 0~1
  int island_count = 0;
  int planned_island_count = 0;
  int leg_count = 0;                 // 互不连通的子路线数量
  int disconnection_count = 0;       // leg 之间的断点数
  int total_segment_count = 0;
  int executed_segment_count = 0;
  int unreachable_segment_count = 0;

  double total_path_length = 0.0;
  double total_cleaning_length = 0.0;
  double total_transit_length = 0.0;
  double estimated_time_sec = 0.0;
};

class CoveragePlanner
{
public:
  CoveragePlanner(const PlanningGrid & grid, const VehicleModel & vehicle,
    const CoveragePlannerConfig & cfg);

  CoveragePlannerResult plan();

private:
  const PlanningGrid & grid_;
  const VehicleModel & vehicle_;
  CoveragePlannerConfig cfg_;
  double lane_pitch_ = 0.0;

  // ---- 分区 ----
  struct Island
  {
    int label = -1;
    int id = -1;
    double area = 0.0;
    Vec2 centroid;
    cv::Rect bbox;
  };
  std::vector<Island> islands_;
  cv::Mat1i island_labels_;   // 每个精细栅格属于哪个 centerSeed 连通分量

  // buildTour 在排序过程中直接把扫幅画到这张掩码上。
  // 它引用 plan() 里 result.covered_mask 的数据（cv::Mat 浅拷贝共享缓冲区）。
  cv::Mat1b result_covered_;

  // 步骤 1：连通分区
  void buildIslands();

  // 步骤 2：沿边轮廓清扫段
  std::vector<CleaningSegment> buildContourSegments(const Island & island);

  // 步骤 3：内部牛耕车道
  std::vector<CleaningSegment> buildInteriorLaneSegments(const Island & island);

  // 通用：在给定掩码上生成牛耕式直车道。
  //   mask        : 允许生成车道的栅格区域（0/255）
  //   island_id   : 所属分区
  //   pitch       : 行距
  //   require_label: 是否要求采样点属于同一 island label
  std::vector<CleaningSegment> generateLanes(const cv::Mat1b & mask,
    int island_id, double pitch, bool require_label);

  // 步骤 4：排序 + Hybrid A* 连接。
  // 若某个段在当前位姿下确实无法连通（例如被建筑隔断），会结束当前 leg，
  // 在剩余段中另起一条 leg。这样不会因为一处断点丢掉后面整片区域。
  std::vector<Tour> buildTours(const Island & island, std::vector<CleaningSegment> & segments);

  // 把一条清扫段按实际方向加入路径并栅格化覆盖
  void appendCleaningSegment(const CleaningSegment & seg, bool reversed,
    Tour & tour, cv::Mat1b & covered);

  // 检查某个清扫段按指定方向行驶时，整条路径上的位姿是否都满足安全外廓约束。
  // 清扫段可能被正向或反向执行；安全外廓不对称，因此两个方向要分别检查。
  bool segmentDirectionSafe(const CleaningSegment & seg, bool reversed) const;

  // 把整条 centerline 按方向重采样成 0.1m 位姿
  std::vector<Pose2> orientedPoses(const CleaningSegment & seg, bool reversed) const;

  // 计算一个位姿序列的起终点
  Pose2 startPoseOf(const CleaningSegment & seg, bool reversed) const;
  Pose2 endPoseOf(const CleaningSegment & seg, bool reversed) const;

  // 把清扫段两端逐步向内收缩，直到用“实际子折线航向”计算出的起终点位姿安全。
  // 原因：轮廓段在切分时用的是整条轮廓的切线航向，子折线首点的航向可能不同，
  // 直接拿子折线首点作为 A* 起点会偶发“起点不安全”（expansions=0）。
  bool trimSegmentToSafe(CleaningSegment & seg) const;

  // 刷盘扫幅栅格化（只对一个直线子段）
  void rasterizeSwath(const Vec2 & a, const Vec2 & b, cv::Mat1b & covered) const;

  // 转场路径的扫幅栅格化。注意转场可能包含倒车：刷盘在车头，
  // 覆盖带应沿“车头朝向”偏移，而不是沿运动方向。
  void rasterizeTransitSwath(const std::vector<Pose2> & poses,
    cv::Mat1b & covered) const;

  // 补扫：对尚未覆盖的目标连通块，沿其主轴补充牛耕段
  void gapFill(cv::Mat1b & covered, std::vector<CleaningSegment> & extra_segments);

  // 主方向：用 PCA 求点集协方差最大特征向量
  static Vec2 principalDirection(const std::vector<Vec2> & pts);

  // 估计路径时间（清扫 0.4m/s，转场 0.4m/s，倒车已在连接器中体现）
  double estimateTime(const Tour & tour) const;
};

}  // namespace ocp
