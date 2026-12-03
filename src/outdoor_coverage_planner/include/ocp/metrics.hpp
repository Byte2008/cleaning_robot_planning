#pragma once

// =============================================================================
//  metrics.hpp
//  路径统计与结果落盘。
//
//  统计内容：
//    - 路线总长、清扫段长度、转场长度；
//    - 覆盖面积/覆盖率（相对于“目标可清扫区”，即到禁行区 >= 0.5m 的区域）；
//    - 沿路径按 0.1~0.2m 采样，统计到
//         * 作业区边界
//         * 禁区边界
//         * 分区（island）边界
//         * 综合禁行边界
//      的最小/平均/中位/P95/最大距离；
//    - 安全外廓相对禁行区的额外净距（0 表示刚好 0.5m）。
//
//  输出：
//    - coverage_path.csv                每个路径采样点
//    - boundary_distance_samples.csv    每个采样点的边界距离明细
//    - coverage_lanes.csv               每个清扫段
//    - coverage_stats.json              汇总统计
// =============================================================================

#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>

#include "ocp/coverage_planner.hpp"
#include "ocp/geometry.hpp"
#include "ocp/planning_grid.hpp"
#include "ocp/vehicle_model.hpp"

namespace ocp
{

struct SummaryStats
{
  double min = 0.0;
  double mean = 0.0;
  double median = 0.0;
  double p95 = 0.0;
  double max = 0.0;
};

struct BoundarySample
{
  int tour_id = -1;
  int index = -1;
  double s = 0.0;
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  int type = 0;               // 0=clean, 1=transit
  int segment_id = -1;
  double d_work = 0.0;        // 到作业区外边界
  double d_prohibit = 0.0;    // 到禁区边界
  double d_partition = 0.0;   // 到所属分区边界
  double d_forbidden = 0.0;   // 到综合禁行区（作业区外/禁区/障碍）
  double clearance_extra = 0.0; // 安全外廓相对 0.5m 的额外净距
};

struct PathMetrics
{
  double total_length = 0.0;
  double cleaning_length = 0.0;
  double transit_length = 0.0;
  int sample_count = 0;
  double min_clearance_extra = 0.0;
  int safety_violation_count = 0;
  SummaryStats d_work;
  SummaryStats d_prohibit;
  SummaryStats d_partition;
  SummaryStats d_forbidden;
  std::vector<BoundarySample> samples;
};

// 计算统计指标
PathMetrics computeMetrics(const CoveragePlannerResult & result,
  const PlanningGrid & grid, const VehicleModel & vehicle);

// 汇总统计（min/mean/median/p95/max）
SummaryStats summarize(std::vector<double> values);

// ---- 文件输出 ----
bool writePathCsv(const CoveragePlannerResult & result, const std::string & path);
bool writeBoundaryCsv(const PathMetrics & metrics, const std::string & path);
bool writeSegmentCsv(const CoveragePlannerResult & result, const std::string & path);

// 生成完整统计 JSON；vehicle_summary 为车辆参数文字摘要。
bool writeStatsJson(const CoveragePlannerResult & result, const PathMetrics & metrics,
  const VehicleModel & vehicle, const std::string & path);

// 把指标转成 JSON 片段，供 ROS 节点发布
nlohmann::json metricsToJson(const CoveragePlannerResult & result,
  const PathMetrics & metrics, const VehicleModel & vehicle);

}  // namespace ocp
