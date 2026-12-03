#pragma once

// =============================================================================
//  planning_grid.hpp
//  规划用的精细栅格（默认 0.1m，比原始地图 0.2m 更细），负责：
//    - 把作业区多边形、禁区多边形、地图障碍栅格化到同一分辨率；
//    - 计算“到禁行区域的距离场”，用于 0.5m 安全距离检查和碰撞检测；
//    - 计算作业区边界、禁区边界、障碍、分区边界的距离场，供统计使用；
//    - 提供位姿安全性检查（把车辆安全外廓的全部采样点映射到距离场）。
//
//  为什么用距离场：
//    - 安全外廓是不规则凸多边形，若每到一个位姿都做多边形相交，计算量太大；
//    - 预先把“到最近禁行像素”的距离算成一张图，之后任意点只需双线性采样，
//      既快又足够精确（0.1m 栅格 + 0.12m 足迹采样）。
//
//  禁行区域的定义：
//    forbidden = 作业区外 ∪ 禁区多边形 ∪ 地图 occupied/unknown 像素。
//    车辆安全外廓（已含 0.5m 缓冲）只要完全落在 forbidden 之外，即满足要求。
// =============================================================================

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ocp/geometry.hpp"
#include "ocp/occupancy_map.hpp"
#include "ocp/vehicle_model.hpp"

namespace ocp
{

class PlanningGrid
{
public:
  PlanningGrid() = default;

  // 构建精细栅格。
  //   map             : 原始 ROS 地图
  //   work_area       : 作业区多边形（世界坐标）
  //   prohibited      : 12 组禁区多边形（世界坐标）
  //   vehicle         : 车辆模型（用于确定作业区外沿的安全缓冲）
  //   resolution      : 精细栅格分辨率，建议 0.1m
  //   margin          : 作业区外接框向外扩展的余量（米）
  void build(const MapData & map,
    const std::vector<Vec2> & work_area,
    const std::vector<std::vector<Vec2>> & prohibited,
    const VehicleModel & vehicle,
    double resolution = 0.1,
    double margin = 5.0);

  // ---- 基本坐标变换 ----
  int width() const {return width_;}
  int height() const {return height_;}
  double resolution() const {return res_;}
  Vec2 origin() const {return origin_;}

  // 世界坐标 -> 栅格列/行（连续值）
  void worldToGrid(double x, double y, double & col, double & row) const;
  // 栅格中心 -> 世界坐标
  Vec2 cellCenter(int col, int row) const;
  // 世界坐标是否在栅格范围内
  bool inGrid(double x, double y) const;

  // ---- 掩码访问 ----
  const cv::Mat1b & insideWork() const {return inside_work_;}
  const cv::Mat1b & prohibitedMask() const {return prohibited_;}
  const cv::Mat1b & occupiedMask() const {return occupied_;}
  const cv::Mat1b & forbiddenMask() const {return forbidden_;}
  const cv::Mat1b & targetMask() const {return target_;}
  const cv::Mat1b & centerSeedMask() const {return center_seed_;}

  // ---- 距离场（单位：米） ----
  const cv::Mat1f & distForbidden() const {return dist_forbidden_;}
  const cv::Mat1f & distWorkBoundary() const {return dist_work_;}
  const cv::Mat1f & distProhibitBoundary() const {return dist_prohibit_;}
  const cv::Mat1f & distObstacle() const {return dist_obstacle_;}
  const cv::Mat1f & distCenterBoundary() const {return dist_center_;}

  // 双线性采样；超出栅格返回 0（视作禁行边界）
  float distanceToForbidden(double x, double y) const;
  float distanceToWorkBoundary(double x, double y) const;
  float distanceToProhibitBoundary(double x, double y) const;
  float distanceToObstacle(double x, double y) const;
  float distanceToCenterBoundary(double x, double y) const;

  // 位姿安全性：车辆安全外廓的所有采样点都必须位于 forbidden 之外。
  // margin 是额外的数值裕量（米），默认 2cm，用于抵消栅格离散误差。
  bool poseSafe(const Pose2 & pose, const VehicleModel & vehicle,
    double margin = 0.02) const;

  // 某个世界坐标点是否在作业区内
  bool insideWorkAt(double x, double y) const;

  // 调试：把 cv::Mat 掩码保存成图片（0/255）
  static void saveMask(const cv::Mat1b & mask, const std::string & path);

private:
  int width_ = 0;
  int height_ = 0;
  double res_ = 0.1;
  Vec2 origin_{0.0, 0.0};

  cv::Mat1b inside_work_;
  cv::Mat1b prohibited_;
  cv::Mat1b occupied_;
  cv::Mat1b forbidden_;
  cv::Mat1b target_;        // 可清扫目标区：到 forbidden 的距离 >= 0.5m
  cv::Mat1b center_seed_;   // 车辆中心可到达的种子区：距离 >= 刷半宽+0.5

  cv::Mat1f dist_forbidden_;
  cv::Mat1f dist_work_;
  cv::Mat1f dist_prohibit_;
  cv::Mat1f dist_obstacle_;
  cv::Mat1f dist_center_;

  // 掩码填充辅助
  void fillPolygonMask(cv::Mat1b & mask, const std::vector<Vec2> & poly, uint8_t value) const;
  // 计算有符号距离场并乘以分辨率：
  //   free_mask 非零 = 自由区，零 = 禁行区；
  //   自由区内为正，禁行区内为负，零等值线就是边界。
  // 为什么必须有符号：如果只用 distanceTransform(free)，禁行区内部和边界都返回 0，
  // 无法区分“刚好压线”和“已经越界 0.3m”，会导致安全外廓越界却被当成安全。
  cv::Mat1f signedDistanceMeters(const cv::Mat1b & free_mask) const;
  // 双线性采样
  static float bilinear(const cv::Mat1f & img, double col, double row);
};

}  // namespace ocp
