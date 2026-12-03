#pragma once

// =============================================================================
//  occupancy_map.hpp
//  读取 ROS 标准栅格地图（map.yaml + map.pgm）。
//
//  设计说明：
//    - 这里不依赖 nav_msgs / map_server，离线 CLI 也能直接读取；
//    - PGM 自己解析 P5/P6，避免 OpenCV 对彩色 PGM 做通道转换时与
//      ROS map_server 的像素语义产生偏差；
//    - 坐标变换严格遵循 ROS map_server 约定：
//        cell(col,row) 的中心世界坐标：
//          x = origin.x + (col + 0.5) * resolution
//          y = origin.y + (height - row - 0.5) * resolution
//      也就是说图像第 0 行对应地图最上方（y 最大）。
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "ocp/geometry.hpp"

namespace ocp
{

struct MapData
{
  int width = 0;
  int height = 0;
  double resolution = 0.2;
  Vec2 origin{0.0, 0.0};
  double occupied_thresh = 0.65;
  double free_thresh = 0.196;
  bool negate = false;

  // 灰度像素值，行优先，row 0 是图像最上面一行（ROS 约定）。
  std::vector<uint8_t> gray;

  bool valid() const
  {
    return width > 0 && height > 0 &&
           gray.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
  }

  // 世界坐标 -> 像素列/行（连续值，便于双线性/最近邻采样）
  bool worldToPixel(double x, double y, double & col, double & row) const;

  // 像素中心的世界坐标
  Vec2 cellCenter(int col, int row) const;

  // 该像素的占据概率：occ = negate ? v/255 : (255-v)/255
  double occupancyAt(int col, int row) const;

  // 该像素是否可通行：occupancy < free_thresh。
  // 未知区域（介于 free 与 occupied 之间）一律视为不可通行，保证安全。
  bool traversableAt(int col, int row) const;

  // 世界坐标是否可通行（最近邻采样，超出地图范围返回 false）
  bool traversableAtWorld(double x, double y) const;
};

// 读取 map.yaml 及其引用的 PGM 文件。
// 说明：资料里的 map.yaml 指向 /home/lanhai/... 的旧路径，文件不存在；
// 这里会自动回退到 yaml 同目录下的 map.pgm（或 image 字段的 basename）。
MapData loadMapYaml(const std::string & yaml_path);

// 直接读取 PGM（P5/P6），返回灰度图。
MapData loadPgm(const std::string & pgm_path);

}  // namespace ocp
