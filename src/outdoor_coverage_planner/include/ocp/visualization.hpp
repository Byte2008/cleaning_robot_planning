#pragma once

// =============================================================================
//  visualization.hpp
//  把规划结果画成一张直观的 PNG 路线图。
//
//  图层顺序（从下到上）：
//    1) 原始栅格地图（灰度）
//    2) 目标可清扫区（未覆盖部分淡红）
//    3) 已覆盖区域（淡绿）
//    4) 禁区（红色半透明）
//    5) 作业区边界（绿色）
//    6) 清扫路径（橙色）与转场路径（洋红）
//    7) 起点/终点、方向箭头、图例和统计文字
// =============================================================================

#include <string>

#include <opencv2/core.hpp>

#include "ocp/coverage_planner.hpp"
#include "ocp/occupancy_map.hpp"
#include "ocp/planning_grid.hpp"

namespace ocp
{

struct VisualizationOptions
{
  double pixels_per_meter = 6.0;  // 输出分辨率
  double margin_m = 5.0;          // 作业区外接框外扩
};

// 生成总览图。成功返回 true。
bool renderCoveragePng(const CoveragePlannerResult & result,
  const PlanningGrid & grid,
  const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::vector<std::vector<Vec2>> & prohibited,
  const std::string & output_path,
  const VisualizationOptions & opt = VisualizationOptions());

// 单独输出“目标区/覆盖区”掩码图，便于检查漏扫。
bool renderCoverageMaskPng(const CoveragePlannerResult & result,
  const PlanningGrid & grid,
  const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::string & output_path,
  const VisualizationOptions & opt = VisualizationOptions());

}  // namespace ocp
