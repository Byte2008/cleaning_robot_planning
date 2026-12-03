// =============================================================================
//  planner_cli.cpp
//  离线命令行入口：不启动 ROS 节点也能完整跑通规划、统计和可视化。
//  这样便于在没有图形界面 / 没有 ROS graph 的环境里验证算法。
// =============================================================================

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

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

struct CliOptions
{
  std::string data_dir = "/home/qin/akeman_path/清洁机器人路径规划资料";
  std::string output_dir = "/home/qin/akeman_path/output";
  double lane_pitch = 0.0;
  double grid_res = 0.10;
  double contour_offset = 1.05;
  double interior_clearance = 1.60;
  bool contour = true;
  bool interior = true;
  bool has_start = false;
  double start_x = 0.0;
  double start_y = 0.0;
  double start_yaw = 0.0;
};

void printHelp()
{
  std::cout <<
    "用法: coverage_planner_cli [选项]\n"
    "  --data-dir PATH        资料目录（含 map.yaml/work_area.json 等）\n"
    "  --output-dir PATH      输出目录\n"
    "  --lane-pitch M         覆盖行距（默认使用车辆模型严格行距 0.89249m）\n"
    "  --grid-res M           精细栅格分辨率（默认 0.10m）\n"
    "  --contour-offset M     沿边轮廓到禁行区距离（默认 1.05m）\n"
    "  --interior-clearance M 内部牛耕核心区到禁行区距离（默认 1.60m）\n"
    "  --no-contour           关闭沿边轮廓\n"
    "  --no-interior          关闭内部牛耕\n"
    "  --start X Y YAW        指定起始位姿（弧度）\n"
    "  --help                 显示本帮助\n";
}

CliOptions parseArgs(int argc, char ** argv)
{
  CliOptions opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto need = [&](int n) {
        if (i + n >= argc) {
          throw std::runtime_error("参数 " + a + " 缺少值");
        }
      };
    if (a == "--data-dir") {need(1); opt.data_dir = argv[++i];}
    else if (a == "--output-dir") {need(1); opt.output_dir = argv[++i];}
    else if (a == "--lane-pitch") {need(1); opt.lane_pitch = std::stod(argv[++i]);}
    else if (a == "--grid-res") {need(1); opt.grid_res = std::stod(argv[++i]);}
    else if (a == "--contour-offset") {need(1); opt.contour_offset = std::stod(argv[++i]);}
    else if (a == "--interior-clearance") {need(1); opt.interior_clearance = std::stod(argv[++i]);}
    else if (a == "--no-contour") {opt.contour = false;}
    else if (a == "--no-interior") {opt.interior = false;}
    else if (a == "--start") {
      need(3);
      opt.has_start = true;
      opt.start_x = std::stod(argv[++i]);
      opt.start_y = std::stod(argv[++i]);
      opt.start_yaw = std::stod(argv[++i]);
    } else if (a == "--help" || a == "-h") {
      printHelp();
      std::exit(0);
    } else {
      throw std::runtime_error("未知参数: " + a);
    }
  }
  return opt;
}

}  // namespace

// 离线主流程：读取 -> 预处理 -> 建栅格 -> 规划 -> 统计 -> 落盘。
// 与 ROS 节点共用同一套 coverage_core，因此 CLI 的结果可以直接用来
// 验证节点里的算法行为，只是不发布话题。
int main(int argc, char ** argv)
{
  try {
    const CliOptions opt = parseArgs(argc, argv);
    if (!ocp::ensureDirectory(opt.output_dir)) {
      std::cerr << "无法创建输出目录: " << opt.output_dir << std::endl;
      return 1;
    }

    const std::string map_yaml = ocp::joinPath(opt.data_dir, "map.yaml");
    const std::string work_json = ocp::joinPath(opt.data_dir, "work_area.json");
    const std::string prohibit_json = ocp::joinPath(opt.data_dir, "prohibit_area.json");
    const std::string vehicle_json = ocp::joinPath(opt.data_dir, "vehicle_model.current.json");

    std::cout << "== 读取资料 ==" << std::endl;
    const ocp::MapData map = ocp::loadMapYaml(map_yaml);
    const auto work = ocp::loadWorkArea(work_json);
    const auto prohibit = ocp::loadProhibitAreas(prohibit_json);
    const ocp::VehicleModel vehicle = ocp::VehicleModel::fromJsonFile(vehicle_json);

    std::cout << "地图: " << map.width << "x" << map.height
              << ", res=" << map.resolution
              << ", origin=(" << map.origin.x << ", " << map.origin.y << ")" << std::endl;
    std::cout << "作业区顶点=" << work.size() << ", 禁区组数=" << prohibit.size() << std::endl;
    std::cout << "车辆: " << vehicle.summary() << std::endl;
    for (const auto & w : vehicle.validateAgainstDocumentation()) {
      std::cout << "[模型校验] " << w << std::endl;
    }

    // ---- 地图预处理：禁行区 + 障碍物封闭区 ----
    const std::optional<ocp::Vec2> seed = opt.has_start ?
      std::optional<ocp::Vec2>(ocp::Vec2(opt.start_x, opt.start_y)) : std::nullopt;
    ocp::MapProcessReport process_report;
    ocp::MapProcessor processor;
    ocp::MapData processed = processor.process(map, work, prohibit, seed,
        &process_report);

    // ---- 构建精细栅格 ----
    ocp::PlanningGrid grid;
    grid.build(processed, work, prohibit, vehicle, opt.grid_res, 5.0);

    // ---- 规划参数 ----
    ocp::CoveragePlannerConfig cfg;
    cfg.grid_resolution = opt.grid_res;
    cfg.lane_pitch = opt.lane_pitch;
    cfg.enable_contour = opt.contour;
    cfg.contour_offset = opt.contour_offset;
    cfg.enable_interior_lanes = opt.interior;
    cfg.interior_clearance = opt.interior_clearance;
    cfg.has_start_pose = opt.has_start;
    cfg.start_pose = ocp::Pose2(opt.start_x, opt.start_y, opt.start_yaw);

    std::cout << "== 开始规划 ==" << std::endl;
    ocp::CoveragePlanner planner(grid, vehicle, cfg);
    ocp::CoveragePlannerResult result = planner.plan();

    // ---- 统计 ----
    ocp::PathMetrics metrics = ocp::computeMetrics(result, grid, vehicle);

    std::cout << "== 结果 ==" << std::endl;
    std::cout << "分区: " << result.planned_island_count << "/" << result.island_count
              << ", 子路线(leg)=" << result.leg_count
              << ", 断点(需转移)=" << result.disconnection_count
              << ", 清扫段=" << result.executed_segment_count
              << ", 不可达段=" << result.unreachable_segment_count << std::endl;
    std::cout << "路径总长=" << result.total_path_length << "m (清扫 "
              << result.total_cleaning_length << "m + 转场 "
              << result.total_transit_length << "m)" << std::endl;
    std::cout << "目标面积=" << result.target_area << "m^2, 覆盖="
              << result.covered_area << "m^2 (" << result.coverage_ratio * 100.0 << "%)"
              << ", 漏扫=" << (result.target_area - result.covered_area) << "m^2" << std::endl;
    std::cout << "安全外廓最小额外净距=" << metrics.min_clearance_extra
              << "m (相对 0.5m 安全距离), 违规采样=" << metrics.safety_violation_count
              << std::endl;
    std::cout << "到作业区边界距离: min=" << metrics.d_work.min
              << ", mean=" << metrics.d_work.mean << ", median=" << metrics.d_work.median
              << ", p95=" << metrics.d_work.p95 << std::endl;
    std::cout << "到禁区边界距离:   min=" << metrics.d_prohibit.min
              << ", mean=" << metrics.d_prohibit.mean << std::endl;
    std::cout << "到分区边界距离:   min=" << metrics.d_partition.min
              << ", mean=" << metrics.d_partition.mean << std::endl;

    // ---- 输出 ----
    const std::string path_csv = ocp::joinPath(opt.output_dir, "coverage_path.csv");
    const std::string boundary_csv = ocp::joinPath(opt.output_dir, "boundary_distance_samples.csv");
    const std::string segment_csv = ocp::joinPath(opt.output_dir, "coverage_lanes.csv");
    const std::string stats_json = ocp::joinPath(opt.output_dir, "coverage_stats.json");
    const std::string png = ocp::joinPath(opt.output_dir, "coverage_path.png");
    const std::string mask_png = ocp::joinPath(opt.output_dir, "coverage_mask.png");
    const std::string processed_pgm = ocp::joinPath(opt.output_dir, "map_processed.pgm");
    const std::string processed_png = ocp::joinPath(opt.output_dir, "map_processed.png");

    ocp::writePathCsv(result, path_csv);
    ocp::writeBoundaryCsv(metrics, boundary_csv);
    ocp::writeSegmentCsv(result, segment_csv);
    ocp::writeStatsJson(result, metrics, vehicle, stats_json);
    ocp::renderCoveragePng(result, grid, processed, work, prohibit, png);
    ocp::renderCoverageMaskPng(result, grid, processed, work, mask_png);

    cv::Mat processed_gray(processed.height, processed.width, CV_8U,
      processed.gray.data());
    cv::imwrite(processed_pgm, processed_gray);

    // PNG 是给人看的：转成彩色后叠加工作区边界；PGM 保持纯地图供 map_server 使用。
    cv::Mat processed_vis;
    cv::cvtColor(processed_gray, processed_vis, cv::COLOR_GRAY2BGR);
    if (work.size() >= 3) {
      std::vector<cv::Point> work_px;
      work_px.reserve(work.size());
      for (const auto & p : work) {
        double c = 0.0;
        double r = 0.0;
        processed.worldToPixel(p.x, p.y, c, r);
        work_px.emplace_back(static_cast<int>(std::lround(c)),
          static_cast<int>(std::lround(r)));
      }
      cv::polylines(processed_vis, work_px, true, cv::Scalar(0, 220, 0), 3,
        cv::LINE_AA);
    }
    cv::imwrite(processed_png, processed_vis);

    std::cout << "== 输出 ==" << std::endl;
    std::cout << png << "\n" << mask_png << "\n" << processed_pgm << "\n"
              << processed_png << "\n"
              << path_csv << "\n"
              << boundary_csv << "\n" << segment_csv << "\n" << stats_json << std::endl;
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "错误: " << e.what() << std::endl;
    return 1;
  }
}
