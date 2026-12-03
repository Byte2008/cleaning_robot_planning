// =============================================================================
//  planning_grid.cpp
//  PlanningGrid 的实现。构建顺序与 build() 中的步骤号一致：
//    1) 以作业区外接框建立精细栅格范围；
//    2) 栅格化作业区/禁区；
//    3) 采样原始地图障碍；
//    4) 合成 forbidden = 作业区外 ∪ 禁区 ∪ 障碍；
//    5) 计算有符号距离场；
//    6) 派生 target / center_seed。
//  其中第 5 步是后续所有安全判断的性能基础：把多边形相交降级为距离场查表。
// =============================================================================

#include "ocp/planning_grid.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

namespace ocp
{

// 构建精细栅格。这里是整个规划器的“几何底图”：
// 所有禁行区域、目标区、中心种子区和距离场都在这个函数里一次性算好，
// 后续 CoveragePlanner / HybridAStar 只做查询，不再修改栅格。
void PlanningGrid::build(const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::vector<std::vector<Vec2>> & prohibited,
  const VehicleModel & vehicle,
  double resolution,
  double margin)
{
  if (!map.valid()) {
    throw std::runtime_error("PlanningGrid::build 收到无效地图");
  }
  if (work_area.size() < 3) {
    throw std::runtime_error("作业区多边形少于 3 个点");
  }
  res_ = std::max(0.02, resolution);

  // ---- 1. 计算栅格范围 ----
  // 以作业区外接框为准，向外扩 margin；禁区通常都在作业区内，但也并入外接框以防万一。
  Vec2 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  Vec2 hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (const auto & p : work_area) {
    lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
    hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
  }
  for (const auto & poly : prohibited) {
    for (const auto & p : poly) {
      lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
      hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
    }
  }
  origin_ = {lo.x - margin, lo.y - margin};
  width_ = static_cast<int>(std::ceil((hi.x - lo.x + 2.0 * margin) / res_)) + 1;
  height_ = static_cast<int>(std::ceil((hi.y - lo.y + 2.0 * margin) / res_)) + 1;

  inside_work_ = cv::Mat1b::zeros(height_, width_);
  prohibited_ = cv::Mat1b::zeros(height_, width_);
  occupied_ = cv::Mat1b::zeros(height_, width_);
  forbidden_ = cv::Mat1b::zeros(height_, width_);
  target_ = cv::Mat1b::zeros(height_, width_);
  center_seed_ = cv::Mat1b::zeros(height_, width_);

  // ---- 2. 栅格化作业区与禁区 ----
  fillPolygonMask(inside_work_, work_area, 1);
  for (const auto & poly : prohibited) {
    fillPolygonMask(prohibited_, poly, 1);
  }

  // ---- 3. 采样原始地图障碍 ----
  // 对精细栅格的每个中心点，用最近邻去查原始地图。未知/占据都视为障碍。
  for (int r = 0; r < height_; ++r) {
    for (int c = 0; c < width_; ++c) {
      const Vec2 p = cellCenter(c, r);
      if (!map.traversableAtWorld(p.x, p.y)) {
        occupied_(r, c) = 1;
      }
    }
  }

  // ---- 4. 合成禁行区域 ----
  // 作业区外、禁区、障碍三者取并集。
  for (int r = 0; r < height_; ++r) {
    for (int c = 0; c < width_; ++c) {
      forbidden_(r, c) = (inside_work_(r, c) == 0 ||
        prohibited_(r, c) != 0 ||
        occupied_(r, c) != 0) ? 1 : 0;
    }
  }

  // ---- 5. 有符号距离场 ----
  // 自由区内为正、禁行区内为负。poseSafe 要求所有安全外廓采样点 >= 0，
  // 从而严格禁止外廓越出作业区/压入禁区。
  dist_forbidden_ = signedDistanceMeters((forbidden_ == 0));
  dist_work_ = signedDistanceMeters(inside_work_);
  // 禁区/障碍：希望“在禁区外为正”，所以自由侧是 prohibited_==0 / occupied_==0。
  dist_prohibit_ = signedDistanceMeters((prohibited_ == 0));
  dist_obstacle_ = signedDistanceMeters((occupied_ == 0));

  // ---- 6. 目标区与中心种子区 ----
  // target：刷盘最外缘能够到达、且与实体边界保持 0.5m 的区域。
  // 刷盘边缘到禁行区 0.5m <=> 目标点本身到禁行区 >= 0.5m。
  const float safety = static_cast<float>(vehicle.safety_distance);
  // center_seed：base_link 可以存在的位置。横向最宽处是刷盘：
  //   刷盘外缘到禁行区 0.5m <=> base_link（刷盘横向中心）到禁行区 >= 刷半宽 + 0.5m。
  // 这里只用于连通分区，最终车道仍会用完整安全外廓逐位姿校验。
  const float center_clearance = static_cast<float>(vehicle.brushHalfWidth() + vehicle.safety_distance);
  for (int r = 0; r < height_; ++r) {
    for (int c = 0; c < width_; ++c) {
      target_(r, c) = (dist_forbidden_(r, c) >= safety) ? 1 : 0;
      center_seed_(r, c) = (dist_forbidden_(r, c) >= center_clearance) ? 1 : 0;
    }
  }
  dist_center_ = signedDistanceMeters(center_seed_);

  std::cout << "[PlanningGrid] 分辨率=" << res_ << "m, 尺寸=" << width_ << "x" << height_
            << ", 作业区栅格=" << cv::countNonZero(inside_work_)
            << ", 目标可清扫面积=" << cv::countNonZero(target_) * res_ * res_
            << "m^2, 中心可达种子面积=" << cv::countNonZero(center_seed_) * res_ * res_
            << "m^2" << std::endl;
}

// 世界坐标 -> 栅格列/行（连续值）。
// 减 0.5 是为了让整数索引对应“栅格中心”：cellCenter(c,r) 的逆变换。
void PlanningGrid::worldToGrid(double x, double y, double & col, double & row) const
{
  col = (x - origin_.x) / res_ - 0.5;
  row = (y - origin_.y) / res_ - 0.5;
}

// 栅格索引 -> 栅格中心的世界坐标。与 worldToGrid 严格互逆。
Vec2 PlanningGrid::cellCenter(int col, int row) const
{
  return {origin_.x + (static_cast<double>(col) + 0.5) * res_,
    origin_.y + (static_cast<double>(row) + 0.5) * res_};
}

// 判断世界坐标是否落在栅格范围内。注意这里用连续坐标比较，
// 因此刚好在边界上的点也算在内，避免边界位姿被误判为越界。
bool PlanningGrid::inGrid(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return c >= 0.0 && r >= 0.0 && c <= width_ - 1.0 && r <= height_ - 1.0;
}

// 把世界坐标多边形填进掩码。OpenCV 的 fillPoly 使用像素索引，
// 这里用 lround 把世界坐标四舍五入到最近的像素，与 distanceTransform 的
// 像素中心语义保持一致。
void PlanningGrid::fillPolygonMask(cv::Mat1b & mask, const std::vector<Vec2> & poly,
  uint8_t value) const
{
  if (poly.size() < 3) {return;}
  std::vector<cv::Point> pts;
  pts.reserve(poly.size());
  for (const auto & p : poly) {
    const int c = static_cast<int>(std::lround((p.x - origin_.x) / res_));
    const int r = static_cast<int>(std::lround((p.y - origin_.y) / res_));
    pts.emplace_back(c, r);
  }
  cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(value));
}

// 计算有符号距离场（单位：米）。
// 为什么不能用 distanceTransform(free) 的单一结果：
//   禁行区内部和边界都返回 0，无法区分“刚好压线”和“已经越界 0.3m”，
//   会让安全外廓越界却被当成安全。
// 这里分别算“自由区到最近禁行像素”和“禁行区到最近自由像素”，相减得到
// 正/负号明确的距离：自由区为正、禁行区为负，零等值线就是边界。
cv::Mat1f PlanningGrid::signedDistanceMeters(const cv::Mat1b & free_mask) const
{
  // d_in：自由区内部到最近禁行像素的距离
  // d_out：禁行区内部到最近自由像素的距离
  // signed = d_in - d_out，得到正/负号明确的距离场。
  cv::Mat1f d_in;
  cv::Mat1f d_out;
  cv::distanceTransform(free_mask, d_in, cv::DIST_L2, 5);

  cv::Mat1b inv;
  // 注意 free_mask 可能是 0/1，也可能是 0/255；compare 能统一转成 0/255。
  cv::compare(free_mask, 0, inv, cv::CMP_EQ);
  cv::distanceTransform(inv, d_out, cv::DIST_L2, 5);

  cv::Mat1f s = d_in - d_out;
  s *= static_cast<float>(res_);
  return s;
}

// 双线性采样距离场。超出栅格返回 0，等价于“视作禁行边界”，
// 这样越界位姿一定不安全，不需要额外分支。
float PlanningGrid::bilinear(const cv::Mat1f & img, double col, double row)
{
  if (img.empty()) {return 0.0f;}
  const int h = img.rows;
  const int w = img.cols;
  if (col < 0.0 || row < 0.0 || col > w - 1.0 || row > h - 1.0) {return 0.0f;}

  const int c0 = static_cast<int>(std::floor(col));
  const int r0 = static_cast<int>(std::floor(row));
  const int c1 = std::min(c0 + 1, w - 1);
  const int r1 = std::min(r0 + 1, h - 1);
  const double fx = col - c0;
  const double fy = row - r0;

  const float v00 = img(r0, c0);
  const float v10 = img(r0, c1);
  const float v01 = img(r1, c0);
  const float v11 = img(r1, c1);
  return static_cast<float>(
    (1.0 - fx) * (1.0 - fy) * v00 +
    fx * (1.0 - fy) * v10 +
    (1.0 - fx) * fy * v01 +
    fx * fy * v11);
}

// 以下 5 个 distanceTo* 都是“世界坐标 -> 栅格连续坐标 -> 双线性采样”的组合，
// 只是查询的距离场不同：
//   forbidden  : 作业区外/禁区/障碍的综合禁行区（安全判断用）
//   work       : 作业区外边界
//   prohibit   : 禁区边界
//   obstacle   : 地图障碍边界
//   center     : 分区（centerSeed）边界
float PlanningGrid::distanceToForbidden(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return bilinear(dist_forbidden_, c, r);
}

float PlanningGrid::distanceToWorkBoundary(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return bilinear(dist_work_, c, r);
}

float PlanningGrid::distanceToProhibitBoundary(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return bilinear(dist_prohibit_, c, r);
}

float PlanningGrid::distanceToObstacle(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return bilinear(dist_obstacle_, c, r);
}

float PlanningGrid::distanceToCenterBoundary(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  return bilinear(dist_center_, c, r);
}

// 位姿安全性：车辆安全外廓的所有采样点都必须位于 forbidden 之外。
// 为什么直接内联采样而不调用 VehicleModel::safetySamplesWorld：
//   Hybrid A* 会对每个基元调用几十万次，构造 vector 的开销不可忽略；
//   这里直接遍历预计算采样点，只做旋转平移和一次距离场查询。
// margin 是额外数值裕量，用于抵消 0.1m 栅格和双线性插值的离散误差。
bool PlanningGrid::poseSafe(const Pose2 & pose, const VehicleModel & vehicle,
  double margin) const
{
  if (!inGrid(pose.x, pose.y)) {return false;}
  const double c = std::cos(pose.yaw);
  const double s = std::sin(pose.yaw);

  // 直接内联采样，避免每个位姿构造 vector 带来的开销。
  for (const auto & p : vehicle.safety_samples) {
    const double wx = pose.x + c * p.x - s * p.y;
    const double wy = pose.y + s * p.x + c * p.y;
    if (distanceToForbidden(wx, wy) < margin) {
      return false;
    }
  }
  return true;
}

// 世界坐标点是否在作业区内。这里用最近邻取整，而不是双线性，
// 因为 inside_work_ 是布尔掩码，插值没有意义。
bool PlanningGrid::insideWorkAt(double x, double y) const
{
  double c = 0.0;
  double r = 0.0;
  worldToGrid(x, y, c, r);
  if (c < 0.0 || r < 0.0 || c > width_ - 1.0 || r > height_ - 1.0) {return false;}
  return inside_work_(static_cast<int>(std::lround(r)), static_cast<int>(std::lround(c))) != 0;
}

// 调试辅助：把 0/1 或 0/255 掩码统一放大成 0/255 后保存为图片。
void PlanningGrid::saveMask(const cv::Mat1b & mask, const std::string & path)
{
  cv::Mat out;
  mask.convertTo(out, CV_8U, 255.0);
  cv::imwrite(path, out);
}

}  // namespace ocp
