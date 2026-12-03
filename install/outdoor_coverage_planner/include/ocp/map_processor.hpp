#pragma once

// =============================================================================
//  map_processor.hpp
//  地图预处理：在原始栅格地图的副本上，把两类区域烘焙成障碍像素：
//    1) 工作区内、与工作区有像素交集的禁行区多边形；
//    2) 工作区内被障碍物封闭的自由连通分量。
//
//  设计要点：
//    - 只读输入 MapData，返回新的副本；分辨率、origin、negate 等元数据不变；
//    - 全部计算限制在工作区外接框（ROI）内，禁行区按自身局部 bbox 处理，
//      与工作区完全无关的禁行区不会分配掩码；
//    - 封闭区按“自由像素连通分量能否到达工作区边界开口”判定，默认不依赖
//      机器人起点，也不扫描工作区外的地图；
//    - 这是像素级拓扑判据，不考虑车宽与安全距离。车辆可达性仍由
//      PlanningGrid / CoveragePlanner 负责。
//
//  像素语义：
//    - 自由像素 = traversableAt(c,r) 为真；
//    - 障碍灰度值 = negate ? 255 : 0，不能无条件写 0。
// =============================================================================

#include <cstddef>
#include <optional>
#include <vector>

#include "ocp/geometry.hpp"
#include "ocp/occupancy_map.hpp"

namespace ocp
{

enum class EnclosedJudge
{
  BoundaryOpening,   // 默认：自由连通分量能否经由工作区边界开口到达
  StartReachable,    // 可选：严格以机器人起点所在分量为唯一开放区
};

struct MapProcessOptions
{
  bool fill_prohibited = true;
  bool fill_enclosed = true;

  // 连通性：4 可避免斜向漏缝（8-连通障碍墙能阻断 4-连通自由路径）；8 更宽松。
  int free_connectivity = 4;

  // 禁行区光栅化后的像素膨胀，用于补偿 0.2m 分辨率下的细长条带。
  int prohibited_dilate_px = 0;

  // 小于该面积的封闭分量不涂黑，用于过滤栅格噪声。
  double min_enclosed_area_m2 = 0.0;

  EnclosedJudge judge = EnclosedJudge::BoundaryOpening;

  // 起点不在自由像素上时，在该半径内寻找最近的自由像素。
  double start_snap_radius_m = 1.0;

  // BoundaryOpening 模式下，起点只把其所在分量补充进开放集。
  // false 表示边界判据完全不参考起点。
  bool start_only_adds_open = true;

  // 严格开口：边界内侧的自由像素必须在边界外侧也有自由像素，才算真实开口。
  // 用于避免工作区边界恰好压在墙上时把院落误判为开放。
  bool strict_boundary_opening = true;
};

struct MapProcessReport
{
  int skipped_prohibited = 0;        // 与工作区无像素交集的禁行区数
  int boundary_seed_components = 0;  // 含边界开口的连通分量数
  bool start_seed_used = false;
  bool start_snapped = false;        // 起点被吸附到了附近的自由像素
  bool seed_missing = false;         // 无任何开放种子，已跳过封闭区涂黑

  std::size_t prohibited_pixels = 0;
  std::size_t enclosed_pixels = 0;
  int enclosed_components = 0;

  double prohibited_area_m2 = 0.0;
  double enclosed_area_m2 = 0.0;
};

class MapProcessor
{
public:
  explicit MapProcessor(MapProcessOptions options = {});

  // 不修改输入 map，返回处理后的新副本。
  // seed_world 为机器人起点（世界坐标，可为空）。
  MapData process(const MapData & map,
    const std::vector<Vec2> & work_area,
    const std::vector<std::vector<Vec2>> & prohibited,
    const std::optional<Vec2> & seed_world,
    MapProcessReport * report = nullptr) const;

  const MapProcessOptions & options() const {return options_;}

private:
  MapProcessOptions options_;
};

}  // namespace ocp
