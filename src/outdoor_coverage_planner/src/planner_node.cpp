// =============================================================================
//  planner_node.cpp
//  ROS 2 节点封装。
//
//  节点启动后执行一次完整规划，然后：
//    - 把最大分区的路线发布到 /coverage_path（nav_msgs/Path）；
//    - 把所有 tour/作业区/禁区/起终点发布到 /coverage_path_markers（RViz 可视化）；
//    - 把统计 JSON 发布到 /coverage_stats（std_msgs/String）；
//    - 同时把 PNG/CSV/JSON 写入 output_dir，便于离线查看。
//
//  参数见 config/planner_params.yaml。
// =============================================================================

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "ocp/coverage_planner.hpp"
#include "ocp/io_utils.hpp"
#include "ocp/map_processor.hpp"
#include "ocp/metrics.hpp"
#include "ocp/occupancy_map.hpp"
#include "ocp/planning_grid.hpp"
#include "ocp/vehicle_model.hpp"
#include "ocp/visualization.hpp"

namespace
{

geometry_msgs::msg::PoseStamped toRosPose(const ocp::Pose2 & p, const std::string & frame)
{
  geometry_msgs::msg::PoseStamped msg;
  msg.header.frame_id = frame;
  msg.pose.position.x = p.x;
  msg.pose.position.y = p.y;
  msg.pose.position.z = 0.0;
  const double half = 0.5 * p.yaw;
  msg.pose.orientation.z = std::sin(half);
  msg.pose.orientation.w = std::cos(half);
  return msg;
}

visualization_msgs::msg::Marker makeLineMarker(int id, const std::string & ns,
  const std::string & frame, const std::vector<ocp::Vec2> & points,
  const std::vector<std::array<float, 3>> & colors,
  double width)
{
  visualization_msgs::msg::Marker m;
  m.header.frame_id = frame;
  m.header.stamp = rclcpp::Clock().now();
  m.ns = ns;
  m.id = id;
  m.type = visualization_msgs::msg::Marker::LINE_STRIP;
  m.action = visualization_msgs::msg::Marker::ADD;
  m.scale.x = width;
  m.pose.orientation.w = 1.0;
  for (size_t i = 0; i < points.size(); ++i) {
    geometry_msgs::msg::Point p;
    p.x = points[i].x;
    p.y = points[i].y;
    p.z = 0.02;
    m.points.push_back(p);
    if (!colors.empty()) {
      std_msgs::msg::ColorRGBA c;
      const auto & col = colors[std::min(i, colors.size() - 1)];
      c.r = col[0]; c.g = col[1]; c.b = col[2]; c.a = 1.0f;
      m.colors.push_back(c);
    }
  }
  return m;
}

// -----------------------------------------------------------------------------
// 地图输入文件戳：用于检测“地图变了”。
// 规划器的输入完全来自 data_dir 下的文件（地图/作业区/禁区/车辆模型），
// 重新建图或编辑这些文件后，mtime/size 会变化。用文件戳比较比订阅 /map
// 更贴合当前“文件驱动”的架构，也不依赖 map_server。
// -----------------------------------------------------------------------------
struct InputFileStamp
{
  std::string path;
  bool exists = false;
  std::filesystem::file_time_type mtime{};
  std::uintmax_t size = 0;
};

std::vector<InputFileStamp> readInputStamps(const std::string & data_dir)
{
  const std::array<const char *, 5> names = {
    "map.yaml", "map.pgm", "work_area.json",
    "prohibit_area.json", "vehicle_model.current.json"};
  std::vector<InputFileStamp> stamps;
  stamps.reserve(names.size());
  for (const char * name : names) {
    InputFileStamp s;
    s.path = ocp::joinPath(data_dir, name);
    std::error_code ec;
    s.exists = std::filesystem::exists(s.path, ec);
    if (s.exists) {
      s.mtime = std::filesystem::last_write_time(s.path, ec);
      if (ec) {
        s.exists = false;
      } else {
        s.size = std::filesystem::file_size(s.path, ec);
        if (ec) {
          s.exists = false;
          s.size = 0;
        }
      }
    }
    stamps.push_back(std::move(s));
  }
  return stamps;
}

bool sameInputStamps(const std::vector<InputFileStamp> & a,
  const std::vector<InputFileStamp> & b)
{
  if (a.size() != b.size()) {return false;}
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].path != b[i].path || a[i].exists != b[i].exists) {return false;}
    if (a[i].exists && (a[i].mtime != b[i].mtime || a[i].size != b[i].size)) {
      return false;
    }
  }
  return true;
}

}  // namespace

class CoveragePlannerNode : public rclcpp::Node
{
public:
  CoveragePlannerNode() : rclcpp::Node("outdoor_coverage_planner")
  {
    // ---- 参数声明 ----
    data_dir_ = declare_parameter<std::string>(
      "data_dir", "/home/qin/akeman_path/清洁机器人路径规划资料");
    output_dir_ = declare_parameter<std::string>("output_dir", "/home/qin/akeman_path/output");
    frame_id_ = declare_parameter<std::string>("frame_id", "map");
    lane_pitch_ = declare_parameter<double>("lane_pitch", 0.0);
    grid_res_ = declare_parameter<double>("grid_resolution", 0.10);
    contour_offset_ = declare_parameter<double>("contour_offset", 1.05);
    interior_clearance_ = declare_parameter<double>("interior_clearance", 1.60);
    enable_contour_ = declare_parameter<bool>("enable_contour", true);
    enable_interior_ = declare_parameter<bool>("enable_interior_lanes", true);
    publish_ = declare_parameter<bool>("publish", true);

    // 起始位姿：true 时从 (start_x, start_y, start_yaw) 开始规划，
    // 先由 Hybrid A* 接入首段，再按贪心顺序覆盖整个分区。
    has_start_pose_ = declare_parameter<bool>("has_start_pose", false);
    start_x_ = declare_parameter<double>("start_x", 0.0);
    start_y_ = declare_parameter<double>("start_y", 0.0);
    start_yaw_ = declare_parameter<double>("start_yaw", 0.0);

    // 地图变化自动重规划：定时比较 data_dir 下输入文件的 mtime/size。
    auto_replan_ = declare_parameter<bool>("auto_replan", true);
    map_check_period_sec_ = declare_parameter<double>("map_check_period_sec", 1.0);
    map_settle_sec_ = declare_parameter<double>("map_settle_sec", 1.0);

    // 使用 transient_local，RViz/订阅者晚加入也能收到
    const auto qos = rclcpp::QoS(1).transient_local();
    path_pub_ = create_publisher<nav_msgs::msg::Path>("/coverage_path", qos);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "/coverage_path_markers", qos);
    stats_pub_ = create_publisher<std_msgs::msg::String>("/coverage_stats", qos);

    runPlanning();

    if (auto_replan_) {
      // 下限 0.1s，避免参数误设为 0 时忙等。
      const auto period = std::chrono::milliseconds(
        static_cast<int64_t>(std::max(0.1, map_check_period_sec_) * 1000.0));
      map_watch_timer_ = create_wall_timer(period, [this]() {checkMapInputs();});
      RCLCPP_INFO(get_logger(), "自动重规划已开启: 每 %.1fs 检查一次输入文件",
        std::max(0.1, map_check_period_sec_));
    }
  }

private:
  // 定时检查输入文件是否变化。检测到变化后先等待 map_settle_sec_，
  // 确认文件不再变化（避免读到正在写入的半张地图），再重新规划。
  void checkMapInputs()
  {
    const auto current = readInputStamps(data_dir_);
    if (sameInputStamps(current, planned_stamps_)) {
      replan_pending_ = false;
      return;
    }

    // 第一次发现变化，或文件仍在持续变化：重新开始计时。
    if (!replan_pending_ || !sameInputStamps(current, pending_stamps_)) {
      replan_pending_ = true;
      pending_stamps_ = current;
      replan_pending_since_ = now();
      RCLCPP_INFO(get_logger(),
        "检测到地图/资料文件变化，等待写入稳定后自动重规划");
      return;
    }

    if ((now() - replan_pending_since_).seconds() < map_settle_sec_) {return;}

    RCLCPP_INFO(get_logger(), "输入文件已稳定，开始重新规划");
    runPlanning();
  }

  // 执行一次完整规划并把结果发布/落盘。启动时调用一次；
  // 之后由 checkMapInputs() 在检测到地图变化时再次调用。
  void runPlanning()
  {
    // 先记录本次规划读取的输入版本。即使规划失败也记录，
    // 避免一个坏文件导致每个检查周期都重复报错；文件修好后 mtime 变化会再次触发。
    planned_stamps_ = readInputStamps(data_dir_);
    replan_pending_ = false;

    try {
      ocp::ensureDirectory(output_dir_);

      const ocp::MapData map = ocp::loadMapYaml(ocp::joinPath(data_dir_, "map.yaml"));
      const auto work = ocp::loadWorkArea(ocp::joinPath(data_dir_, "work_area.json"));
      const auto prohibit = ocp::loadProhibitAreas(
        ocp::joinPath(data_dir_, "prohibit_area.json"));
      const ocp::VehicleModel vehicle = ocp::VehicleModel::fromJsonFile(
        ocp::joinPath(data_dir_, "vehicle_model.current.json"));
      vehicle_ = vehicle;

      RCLCPP_INFO(get_logger(), "%s", vehicle.summary().c_str());
      for (const auto & w : vehicle.validateAgainstDocumentation()) {
        RCLCPP_WARN(get_logger(), "%s", w.c_str());
      }

      // 起点种子交给地图预处理：起点所在的自由连通分量会被视为开放区，
      // 避免小车被放在一个没有边界开口但自身可达的区域时被误涂黑。
      const std::optional<ocp::Vec2> seed = has_start_pose_ ?
        std::optional<ocp::Vec2>(ocp::Vec2(start_x_, start_y_)) : std::nullopt;

      // ---- 地图预处理：禁行区 + 障碍物封闭区 ----
      ocp::MapProcessReport process_report;
      ocp::MapProcessor processor;
      const ocp::MapData processed = processor.process(
        map, work, prohibit, seed, &process_report);

      ocp::PlanningGrid grid;
      grid.build(processed, work, prohibit, vehicle, grid_res_, 5.0);

      if (has_start_pose_) {
        const ocp::Pose2 start(start_x_, start_y_, start_yaw_);
        RCLCPP_INFO(get_logger(), "起始位姿: (%.3f, %.3f, %.3f rad)",
          start.x, start.y, start.yaw);
        if (!grid.poseSafe(start, vehicle, 0.005)) {
          RCLCPP_ERROR(get_logger(),
            "起始位姿不满足安全外廓约束（可能在作业区外/障碍/禁区内），"
            "无法从该位姿接入路径");
        }
      }

      ocp::CoveragePlannerConfig cfg;
      cfg.grid_resolution = grid_res_;
      cfg.lane_pitch = lane_pitch_;
      cfg.contour_offset = contour_offset_;
      cfg.interior_clearance = interior_clearance_;
      cfg.enable_contour = enable_contour_;
      cfg.enable_interior_lanes = enable_interior_;
      cfg.has_start_pose = has_start_pose_;
      cfg.start_pose = ocp::Pose2(start_x_, start_y_, start_yaw_);

      ocp::CoveragePlanner planner(grid, vehicle, cfg);
      result_ = planner.plan();
      metrics_ = ocp::computeMetrics(result_, grid, vehicle);

      ocp::writePathCsv(result_, ocp::joinPath(output_dir_, "coverage_path.csv"));
      ocp::writeBoundaryCsv(metrics_, ocp::joinPath(output_dir_, "boundary_distance_samples.csv"));
      ocp::writeSegmentCsv(result_, ocp::joinPath(output_dir_, "coverage_lanes.csv"));
      ocp::writeStatsJson(result_, metrics_, vehicle,
        ocp::joinPath(output_dir_, "coverage_stats.json"));
      ocp::renderCoveragePng(result_, grid, processed, work, prohibit,
        ocp::joinPath(output_dir_, "coverage_path.png"));
      ocp::renderCoverageMaskPng(result_, grid, processed, work,
        ocp::joinPath(output_dir_, "coverage_mask.png"));

      RCLCPP_INFO(get_logger(),
        "完成: 分区 %d/%d, leg %d, 断点 %d, 覆盖率 %.2f%%, 路径 %.2fm, 安全违规采样 %d",
        result_.planned_island_count, result_.island_count, result_.leg_count,
        result_.disconnection_count, result_.coverage_ratio * 100.0,
        result_.total_path_length, metrics_.safety_violation_count);

      if (publish_) {
        publishResults(work, prohibit);
      }
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "规划失败: %s", e.what());
    }
  }

  // 发布三类结果：
  //   1) 最大分区的 nav_msgs/Path（给导航/回放用）；
  //   2) MarkerArray（给 RViz 看所有 tour、作业区、禁区、起点）；
  //   3) 统计 JSON 字符串（给监控/记录用）。
  void publishResults(const std::vector<ocp::Vec2> & work,
    const std::vector<std::vector<ocp::Vec2>> & prohibit)
  {
    const auto stamp = this->now();

    // 1) 最大分区路线 -> nav_msgs/Path
    if (!result_.tours.empty()) {
      nav_msgs::msg::Path path;
      path.header.frame_id = frame_id_;
      path.header.stamp = stamp;
      const auto & tour = result_.tours.front();
      for (const auto & s : tour.samples) {
        auto ps = toRosPose(s.pose, frame_id_);
        ps.header.stamp = stamp;
        path.poses.push_back(ps);
      }
      path_pub_->publish(path);
    }

    // 2) MarkerArray
    visualization_msgs::msg::MarkerArray arr;
    for (size_t ti = 0; ti < result_.tours.size(); ++ti) {
      const auto & tour = result_.tours[ti];
      std::vector<ocp::Vec2> pts;
      pts.reserve(tour.samples.size());
      for (const auto & s : tour.samples) {pts.push_back(s.pose.position());}
      // 不同 tour 用不同颜色：主分区橙色，其余青色
      const std::array<float, 3> color = (ti == 0) ?
        std::array<float, 3>{1.0f, 0.55f, 0.0f} : std::array<float, 3>{0.0f, 0.8f, 1.0f};
      auto m = makeLineMarker(static_cast<int>(ti), "coverage_tours", frame_id_,
          pts, {color}, 0.15);
      m.header.stamp = stamp;
      arr.markers.push_back(m);

      if (!tour.samples.empty()) {
        visualization_msgs::msg::Marker start;
        start.header.frame_id = frame_id_;
        start.header.stamp = stamp;
        start.ns = "starts";
        start.id = static_cast<int>(ti);
        start.type = visualization_msgs::msg::Marker::SPHERE;
        start.action = visualization_msgs::msg::Marker::ADD;
        start.scale.x = start.scale.y = start.scale.z = 0.6;
        start.color.g = 1.0f;
        start.color.a = 1.0f;
        start.pose.position.x = tour.samples.front().pose.x;
        start.pose.position.y = tour.samples.front().pose.y;
        arr.markers.push_back(start);
      }
    }

    // 作业区边界
    auto wm = makeLineMarker(1000, "work_area", frame_id_, work, {}, 0.12);
    wm.color.g = 1.0f;
    wm.color.a = 1.0f;
    wm.header.stamp = stamp;
    arr.markers.push_back(wm);

    // 禁区
    for (size_t i = 0; i < prohibit.size(); ++i) {
      auto pm = makeLineMarker(2000 + static_cast<int>(i), "prohibited", frame_id_,
          prohibit[i], {}, 0.10);
      pm.color.r = 1.0f;
      pm.color.a = 1.0f;
      pm.header.stamp = stamp;
      arr.markers.push_back(pm);
    }
    marker_pub_->publish(arr);

    // 3) 统计 JSON
    std_msgs::msg::String stats;
    stats.data = ocp::metricsToJson(result_, metrics_, vehicle_).dump(2);
    stats_pub_->publish(stats);
  }

  std::string data_dir_;
  std::string output_dir_;
  std::string frame_id_;
  double lane_pitch_ = 0.0;
  double grid_res_ = 0.10;
  double contour_offset_ = 1.05;
  double interior_clearance_ = 1.60;
  bool enable_contour_ = true;
  bool enable_interior_ = true;
  bool publish_ = true;

  bool has_start_pose_ = false;
  double start_x_ = 0.0;
  double start_y_ = 0.0;
  double start_yaw_ = 0.0;

  // 地图变化自动重规划
  bool auto_replan_ = true;
  double map_check_period_sec_ = 1.0;
  double map_settle_sec_ = 1.0;
  rclcpp::TimerBase::SharedPtr map_watch_timer_;
  std::vector<InputFileStamp> planned_stamps_;   // 上一次规划读取的输入版本
  std::vector<InputFileStamp> pending_stamps_;   // 正在等待稳定的新版本
  bool replan_pending_ = false;
  rclcpp::Time replan_pending_since_;

  ocp::CoveragePlannerResult result_;
  ocp::PathMetrics metrics_;
  ocp::VehicleModel vehicle_;

  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr stats_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<CoveragePlannerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
