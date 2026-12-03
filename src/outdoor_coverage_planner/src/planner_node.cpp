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
#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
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

    // 使用 transient_local，RViz/订阅者晚加入也能收到
    const auto qos = rclcpp::QoS(1).transient_local();
    path_pub_ = create_publisher<nav_msgs::msg::Path>("/coverage_path", qos);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "/coverage_path_markers", qos);
    stats_pub_ = create_publisher<std_msgs::msg::String>("/coverage_stats", qos);

    runPlanning();
  }

private:
  void runPlanning()
  {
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

      // ---- 地图预处理：禁行区 + 障碍物封闭区 ----
      ocp::MapProcessReport process_report;
      ocp::MapProcessor processor;
      const ocp::MapData processed = processor.process(
        map, work, prohibit, std::nullopt, &process_report);

      ocp::PlanningGrid grid;
      grid.build(processed, work, prohibit, vehicle, grid_res_, 5.0);

      ocp::CoveragePlannerConfig cfg;
      cfg.grid_resolution = grid_res_;
      cfg.lane_pitch = lane_pitch_;
      cfg.contour_offset = contour_offset_;
      cfg.interior_clearance = interior_clearance_;
      cfg.enable_contour = enable_contour_;
      cfg.enable_interior_lanes = enable_interior_;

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
