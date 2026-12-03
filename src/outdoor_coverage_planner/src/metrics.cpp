#include "ocp/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ocp
{
namespace
{

// 求一个位姿下安全外廓的最小距离场值。
// 值 >= 0 表示安全外廓完全在禁行区外；数值本身是“额外净距”。
// 求一个位姿下安全外廓的最小距离场值。
// 返回值 >= 0 表示安全外廓完全在禁行区外；数值本身是“额外净距”
// （相对 0.5m 安全距离多出来的部分）。
double clearanceExtra(const PlanningGrid & grid, const VehicleModel & vehicle,
  const Pose2 & pose)
{
  const double c = std::cos(pose.yaw);
  const double s = std::sin(pose.yaw);
  double best = std::numeric_limits<double>::infinity();
  for (const auto & p : vehicle.safety_samples) {
    const double wx = pose.x + c * p.x - s * p.y;
    const double wy = pose.y + s * p.x + c * p.y;
    best = std::min(best, static_cast<double>(grid.distanceToForbidden(wx, wy)));
  }
  return std::isfinite(best) ? best : 0.0;
}

// 线性插值分位数。p=0.95 时返回 95% 分位，用于观察尾部风险
// （例如少量贴边采样点的净距分布），比只看 min/max 更稳健。
double percentile(std::vector<double> v, double p)
{
  if (v.empty()) {return 0.0;}
  std::sort(v.begin(), v.end());
  const double idx = p * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double t = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - t) + v[hi] * t;
}

}  // namespace

// 汇总统计：min/mean/median/p95/max。
// 入参按值传递，因为函数内部需要排序；调用者通常不再需要原顺序。
SummaryStats summarize(std::vector<double> values)
{
  SummaryStats s;
  if (values.empty()) {return s;}
  std::sort(values.begin(), values.end());
  s.min = values.front();
  s.max = values.back();
  double sum = 0.0;
  for (double v : values) {sum += v;}
  s.mean = sum / static_cast<double>(values.size());
  s.median = percentile(values, 0.5);
  s.p95 = percentile(values, 0.95);
  return s;
}

// 对规划结果的每个路径采样点计算指标。
// 注意：这里用距离场采样，与 PlanningGrid::poseSafe 使用同一套判据，
// 保证“规划时认为安全”和“统计时认为安全”不会出现口径不一致。
PathMetrics computeMetrics(const CoveragePlannerResult & result,
  const PlanningGrid & grid, const VehicleModel & vehicle)
{
  PathMetrics m;
  std::vector<double> work_d;
  std::vector<double> prohibit_d;
  std::vector<double> partition_d;
  std::vector<double> forbidden_d;
  double min_extra = std::numeric_limits<double>::infinity();
  int violations = 0;

  for (const auto & tour : result.tours) {
    for (size_t i = 0; i < tour.samples.size(); ++i) {
      const auto & ps = tour.samples[i];
      BoundarySample bs;
      bs.tour_id = tour.id;
      bs.index = static_cast<int>(i);
      bs.s = ps.s;
      bs.x = ps.pose.x;
      bs.y = ps.pose.y;
      bs.yaw = ps.pose.yaw;
      bs.type = static_cast<int>(ps.type);
      bs.segment_id = ps.segment_id;

      // 注意：这里用距离场采样，与路径规划使用的安全判据保持一致。
      bs.d_work = grid.distanceToWorkBoundary(ps.pose.x, ps.pose.y);
      bs.d_prohibit = grid.distanceToProhibitBoundary(ps.pose.x, ps.pose.y);
      bs.d_partition = grid.distanceToCenterBoundary(ps.pose.x, ps.pose.y);
      bs.d_forbidden = grid.distanceToForbidden(ps.pose.x, ps.pose.y);
      bs.clearance_extra = clearanceExtra(grid, vehicle, ps.pose);

      if (bs.clearance_extra < 0.0) {++violations;}
      min_extra = std::min(min_extra, bs.clearance_extra);

      work_d.push_back(bs.d_work);
      prohibit_d.push_back(bs.d_prohibit);
      partition_d.push_back(bs.d_partition);
      forbidden_d.push_back(bs.d_forbidden);
      m.samples.push_back(bs);
    }
  }

  m.sample_count = static_cast<int>(m.samples.size());
  m.min_clearance_extra = std::isfinite(min_extra) ? min_extra : 0.0;
  m.safety_violation_count = violations;
  m.d_work = summarize(work_d);
  m.d_prohibit = summarize(prohibit_d);
  m.d_partition = summarize(partition_d);
  m.d_forbidden = summarize(forbidden_d);

  m.total_length = result.total_path_length;
  m.cleaning_length = result.total_cleaning_length;
  m.transit_length = result.total_transit_length;
  return m;
}

// 输出每个路径采样点的位姿/类型/段 id。这是最基础的轨迹文件，
// 可直接导入 Excel/Python 做轨迹回放或误差分析。
bool writePathCsv(const CoveragePlannerResult & result, const std::string & path)
{
  std::ofstream ofs(path);
  if (!ofs) {return false;}
  ofs << "tour_id,index,s,x,y,yaw,type,segment_id\n";
  ofs << std::fixed << std::setprecision(4);
  for (const auto & tour : result.tours) {
    for (size_t i = 0; i < tour.samples.size(); ++i) {
      const auto & s = tour.samples[i];
      ofs << tour.id << ',' << i << ',' << s.s << ',' << s.pose.x << ','
          << s.pose.y << ',' << s.pose.yaw << ','
          << (s.type == PathPointType::CLEAN ? "clean" : "transit") << ','
          << s.segment_id << '\n';
    }
  }
  return true;
}

// 输出每个采样点到四类边界的距离和额外净距。
// clearance_extra 为负表示安全外廓越过了 0.5m 安全线；正常情况下应为 0 违规。
bool writeBoundaryCsv(const PathMetrics & metrics, const std::string & path)
{
  std::ofstream ofs(path);
  if (!ofs) {return false;}
  ofs << "tour_id,index,s,x,y,yaw,type,segment_id,"
         "d_work_boundary,d_prohibit_boundary,d_partition_boundary,"
         "d_forbidden,clearance_extra_beyond_0.5m\n";
  ofs << std::fixed << std::setprecision(4);
  for (const auto & s : metrics.samples) {
    ofs << s.tour_id << ',' << s.index << ',' << s.s << ',' << s.x << ',' << s.y
        << ',' << s.yaw << ',' << (s.type == 0 ? "clean" : "transit") << ','
        << s.segment_id << ',' << s.d_work << ',' << s.d_prohibit << ','
        << s.d_partition << ',' << s.d_forbidden << ',' << s.clearance_extra << '\n';
  }
  return true;
}

// 输出每个清扫段的元数据，并标记它是否被执行。
// 先收集所有 tour.sequence 里的 id 并排序，再用 binary_search 判断，
// 比每个段都遍历一遍 tours 更高效。
bool writeSegmentCsv(const CoveragePlannerResult & result, const std::string & path)
{
  std::ofstream ofs(path);
  if (!ofs) {return false;}
  ofs << "segment_id,island_id,type,length,start_x,start_y,end_x,end_y,"
         "executed\n";
  ofs << std::fixed << std::setprecision(4);

  // 统计哪些段被执行
  std::vector<int> executed_ids;
  for (const auto & tour : result.tours) {
    executed_ids.insert(executed_ids.end(), tour.sequence.begin(), tour.sequence.end());
  }
  std::sort(executed_ids.begin(), executed_ids.end());

  for (const auto & seg : result.segments) {
    if (seg.centerline.empty()) {continue;}
    const bool executed = std::binary_search(executed_ids.begin(), executed_ids.end(), seg.id);
    ofs << seg.id << ',' << seg.island_id << ','
        << (seg.is_contour ? "contour" : "lane") << ',' << seg.length << ','
        << seg.centerline.front().x << ',' << seg.centerline.front().y << ','
        << seg.centerline.back().x << ',' << seg.centerline.back().y << ','
        << (executed ? 1 : 0) << '\n';
  }
  return true;
}

// 把规划结果组织成稳定的 JSON 结构。
// 字段按 vehicle / planning / coverage / path / boundary_distance / tours
// 分组，便于下游脚本按固定路径读取；新增字段应保持向后兼容。
nlohmann::json metricsToJson(const CoveragePlannerResult & result,
  const PathMetrics & metrics, const VehicleModel & vehicle)
{
  nlohmann::json j;
  j["vehicle"] = {
    {"model_id", vehicle.model_id},
    {"wheelbase_m", vehicle.wheelbase},
    {"vehicle_size_m", {vehicle.vehicle_length, vehicle.vehicle_width, vehicle.vehicle_height}},
    {"brush_radius_m", vehicle.brushes.empty() ? 0.0 : vehicle.brushes.front().radius},
    {"brush_center_distance_m", vehicle.brush_center_distance},
    {"sweep_width_m", vehicle.sweep_width},
    {"overlap_required_m", vehicle.overlap},
    {"lane_pitch_used_m", (result.config.lane_pitch > 1e-6) ? result.config.lane_pitch : vehicle.strictLanePitch()},
    {"planning_min_turning_radius_m", vehicle.planning_radius},
    {"safety_distance_m", vehicle.safety_distance},
    {"speed_range_m_s", {vehicle.min_speed, vehicle.max_speed}},
    {"reverse_speed_m_s", vehicle.reverse_speed}
  };

  j["planning"] = {
    {"grid_resolution_m", result.config.grid_resolution},
    {"contour_enabled", result.config.enable_contour},
    {"contour_offset_m", result.config.contour_offset},
    {"interior_clearance_m", result.config.interior_clearance},
    {"min_segment_length_m", result.config.min_segment_length},
    {"lane_end_margin_m", result.config.lane_end_margin},
    {"coverage_includes_transit", result.config.count_transit_coverage}
  };

  j["coverage"] = {
    {"target_area_m2", result.target_area},
    {"covered_area_m2", result.covered_area},
    {"uncovered_area_m2", result.target_area - result.covered_area},
    {"coverage_ratio", result.coverage_ratio},
    {"island_count", result.island_count},
    {"planned_island_count", result.planned_island_count},
    {"leg_count", result.leg_count},
    {"disconnection_count", result.disconnection_count},
    {"generated_segments", result.segments.size()},
    {"executed_segments", result.executed_segment_count},
    {"unreachable_segments", result.unreachable_segment_count}
  };

  j["path"] = {
    {"total_length_m", result.total_path_length},
    {"cleaning_length_m", result.total_cleaning_length},
    {"transit_length_m", result.total_transit_length},
    {"estimated_time_s", result.estimated_time_sec},
    {"sample_count", metrics.sample_count},
    {"min_clearance_extra_m", metrics.min_clearance_extra},
    {"min_physical_clearance_to_forbidden_m", 0.5 + metrics.min_clearance_extra},
    {"safety_violation_samples", metrics.safety_violation_count}
  };

  const auto statsJson = [](const SummaryStats & s) {
      return nlohmann::json{
        {"min", s.min}, {"mean", s.mean}, {"median", s.median},
        {"p95", s.p95}, {"max", s.max}};
    };
  j["boundary_distance"] = {
    {"work_boundary", statsJson(metrics.d_work)},
    {"prohibit_boundary", statsJson(metrics.d_prohibit)},
    {"partition_boundary", statsJson(metrics.d_partition)},
    {"forbidden", statsJson(metrics.d_forbidden)}
  };

  nlohmann::json tours = nlohmann::json::array();
  for (const auto & t : result.tours) {
    tours.push_back({
      {"id", t.id},
      {"island_id", t.island_id},
      {"samples", t.samples.size()},
      {"cleaning_length_m", t.cleaning_length},
      {"transit_length_m", t.transit_length},
      {"total_length_m", t.total_length},
      {"complete", t.complete},
      {"disconnected_start", t.disconnected_start},
      {"segments_executed", t.sequence.size()},
      {"unreachable_segments", t.unreachable_segments}
    });
  }
  j["tours"] = tours;
  return j;
}

// 把统计 JSON 写入文件。dump(2) 带缩进，方便人工查看和 diff。
bool writeStatsJson(const CoveragePlannerResult & result, const PathMetrics & metrics,
  const VehicleModel & vehicle, const std::string & path)
{
  std::ofstream ofs(path);
  if (!ofs) {return false;}
  ofs << metricsToJson(result, metrics, vehicle).dump(2) << std::endl;
  return true;
}

}  // namespace ocp
