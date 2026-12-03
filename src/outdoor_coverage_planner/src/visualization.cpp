#include "ocp/visualization.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

namespace ocp
{
namespace
{

// 世界坐标 -> 输出图像像素
struct Canvas
{
  double min_x = 0.0;
  double max_y = 0.0;
  double scale = 6.0;
  cv::Mat3b img;

  cv::Point toPixel(const Vec2 & p) const
  {
    return {
      static_cast<int>(std::lround((p.x - min_x) * scale)),
      static_cast<int>(std::lround((max_y - p.y) * scale))
    };
  }
  Vec2 toWorld(int px, int py) const
  {
    return {min_x + static_cast<double>(px) / scale,
      max_y - static_cast<double>(py) / scale};
  }
};

Canvas makeCanvas(const std::vector<Vec2> & work_area, const MapData & map,
  const VisualizationOptions & opt)
{
  Vec2 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  Vec2 hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (const auto & p : work_area) {
    lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
    hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
  }
  lo.x -= opt.margin_m; lo.y -= opt.margin_m;
  hi.x += opt.margin_m; hi.y += opt.margin_m;

  Canvas c;
  c.min_x = lo.x;
  c.max_y = hi.y;
  c.scale = opt.pixels_per_meter;
  const int w = std::max(1, static_cast<int>(std::lround((hi.x - lo.x) * c.scale)));
  const int h = std::max(1, static_cast<int>(std::lround((hi.y - lo.y) * c.scale)));
  c.img.create(h, w);

  // 背景：采样原始地图灰度。地图外为白色。
  for (int py = 0; py < h; ++py) {
    for (int px = 0; px < w; ++px) {
      const Vec2 wp = c.toWorld(px, py);
      double col = 0.0;
      double row = 0.0;
      uint8_t v = 255;
      if (map.worldToPixel(wp.x, wp.y, col, row)) {
        const int mc = static_cast<int>(std::lround(col));
        const int mr = static_cast<int>(std::lround(row));
        if (mc >= 0 && mr >= 0 && mc < map.width && mr < map.height) {
          v = map.gray[static_cast<size_t>(mr) * map.width + mc];
        }
      }
      c.img(py, px) = cv::Vec3b(v, v, v);
    }
  }
  return c;
}

// 在画布上叠加一层 0/255 掩码的纯色（alpha 混合）
void overlayMask(Canvas & c, const cv::Mat1b & mask, const PlanningGrid & grid,
  const cv::Scalar & color_bgr, double alpha)
{
  const cv::Vec3b color(static_cast<uint8_t>(color_bgr[0]),
    static_cast<uint8_t>(color_bgr[1]), static_cast<uint8_t>(color_bgr[2]));
  for (int py = 0; py < c.img.rows; ++py) {
    for (int px = 0; px < c.img.cols; ++px) {
      const Vec2 wp = c.toWorld(px, py);
      double col = 0.0;
      double row = 0.0;
      grid.worldToGrid(wp.x, wp.y, col, row);
      const int gc = static_cast<int>(std::lround(col));
      const int gr = static_cast<int>(std::lround(row));
      if (gc < 0 || gr < 0 || gc >= grid.width() || gr >= grid.height()) {continue;}
      if (!mask(gr, gc)) {continue;}
      cv::Vec3b & dst = c.img(py, px);
      for (int k = 0; k < 3; ++k) {
        dst[k] = static_cast<uint8_t>(
          (1.0 - alpha) * dst[k] + alpha * static_cast<double>(color[k]));
      }
    }
  }
}

void drawPolygon(Canvas & c, const std::vector<Vec2> & poly,
  const cv::Scalar & color, int thickness, bool fill, double alpha)
{
  if (poly.size() < 3) {return;}
  std::vector<cv::Point> pts;
  pts.reserve(poly.size());
  for (const auto & p : poly) {pts.push_back(c.toPixel(p));}

  if (fill) {
    // 用一张临时掩码做半透明填充，避免直接覆盖掉底图细节
    cv::Mat3b overlay = c.img.clone();
    cv::fillPoly(overlay, std::vector<std::vector<cv::Point>>{pts}, color);
    cv::addWeighted(overlay, alpha, c.img, 1.0 - alpha, 0.0, c.img);
  }
  cv::polylines(c.img, std::vector<std::vector<cv::Point>>{pts}, true, color, thickness,
    cv::LINE_AA);
}

void drawArrow(Canvas & c, const Pose2 & pose, const cv::Scalar & color)
{
  const double len = 0.7;  // 箭头长度 0.7m
  const Vec2 p = pose.position();
  const Vec2 dir = pose.direction();
  const Vec2 left = dir.leftPerp();
  const Vec2 tip = p + dir * len;
  const Vec2 a = tip - dir * 0.35 + left * 0.25;
  const Vec2 b = tip - dir * 0.35 - left * 0.25;
  cv::line(c.img, c.toPixel(p), c.toPixel(tip), color, 1, cv::LINE_AA);
  cv::line(c.img, c.toPixel(tip), c.toPixel(a), color, 1, cv::LINE_AA);
  cv::line(c.img, c.toPixel(tip), c.toPixel(b), color, 1, cv::LINE_AA);
}

void putText(cv::Mat3b & img, const std::string & text, int x, int y,
  double scale = 0.5, const cv::Scalar & color = cv::Scalar(0, 0, 0))
{
  cv::putText(img, text, {x, y}, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

}  // namespace

bool renderCoveragePng(const CoveragePlannerResult & result,
  const PlanningGrid & grid,
  const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::vector<std::vector<Vec2>> & prohibited,
  const std::string & output_path,
  const VisualizationOptions & opt)
{
  Canvas c = makeCanvas(work_area, map, opt);

  // 目标区未覆盖部分（淡红）+ 已覆盖部分（淡绿）
  cv::Mat1b not_covered;
  cv::bitwise_not(result.covered_mask, not_covered);
  cv::Mat1b uncovered;
  cv::bitwise_and(grid.targetMask(), not_covered, uncovered);

  overlayMask(c, uncovered, grid, cv::Scalar(0, 0, 255), 0.28);
  overlayMask(c, result.covered_mask, grid, cv::Scalar(0, 200, 0), 0.20);

  // 禁区：紫色填充 + 紫色边线，避免和“漏扫红色”混淆
  for (const auto & poly : prohibited) {
    drawPolygon(c, poly, cv::Scalar(200, 0, 160), 2, true, 0.35);
  }

  // 作业区边界
  drawPolygon(c, work_area, cv::Scalar(0, 200, 0), 2, false, 0.0);

  // 路径：先画转场，再画清扫，保证清扫线在最上层
  for (const auto & tour : result.tours) {
    for (size_t i = 0; i + 1 < tour.samples.size(); ++i) {
      if (tour.samples[i + 1].type != PathPointType::TRANSIT) {continue;}
      cv::line(c.img, c.toPixel(tour.samples[i].pose.position()),
        c.toPixel(tour.samples[i + 1].pose.position()),
        cv::Scalar(255, 0, 255), 1, cv::LINE_AA);
    }
  }
  for (const auto & tour : result.tours) {
    for (size_t i = 0; i + 1 < tour.samples.size(); ++i) {
      if (tour.samples[i + 1].type != PathPointType::CLEAN) {continue;}
      cv::line(c.img, c.toPixel(tour.samples[i].pose.position()),
        c.toPixel(tour.samples[i + 1].pose.position()),
        cv::Scalar(0, 140, 255), 2, cv::LINE_AA);
    }
    // 方向箭头（每 5m 左右一个）
    int last_arrow = -1000;
    for (size_t i = 0; i < tour.samples.size(); ++i) {
      if (tour.samples[i].type != PathPointType::CLEAN) {continue;}
      if (static_cast<int>(i) - last_arrow < 50) {continue;}
      drawArrow(c, tour.samples[i].pose, cv::Scalar(0, 90, 200));
      last_arrow = static_cast<int>(i);
    }
    // 起点/终点。断开的子路线起点用黄色标记，提醒需要人工/拖车转移。
    if (!tour.samples.empty()) {
      const auto start = c.toPixel(tour.samples.front().pose.position());
      const auto end = c.toPixel(tour.samples.back().pose.position());
      cv::circle(c.img, start, 6,
        tour.disconnected_start ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 180, 0),
        -1, cv::LINE_AA);
      cv::circle(c.img, end, 6, cv::Scalar(0, 0, 220), -1, cv::LINE_AA);
    }
  }

  // 图例与统计（白色半透明底，避免压在复杂地图上看不清）
  const cv::Rect legend_rect(8, 8, 560, 158);
  if (legend_rect.br().x < c.img.cols && legend_rect.br().y < c.img.rows) {
    cv::Mat roi = c.img(legend_rect);
    cv::Mat white(roi.size(), CV_8UC3, cv::Scalar(255, 255, 255));
    cv::addWeighted(white, 0.80, roi, 0.20, 0.0, roi);
    cv::rectangle(c.img, legend_rect, cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
  }

  int y = 28;
  putText(c.img, "Outdoor cleaning coverage plan", 16, y, 0.62, cv::Scalar(0, 0, 0));
  y += 22;
  putText(c.img, "green: work area   purple: prohibited   red: uncovered target",
    16, y, 0.42);
  y += 17;
  putText(c.img, "orange: cleaning path   magenta: transit   yellow: transfer start",
    16, y, 0.42);
  y += 20;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(1)
      << "coverage " << result.coverage_ratio * 100.0 << "%  |  path "
      << result.total_path_length << " m  |  islands " << result.planned_island_count
      << "/" << result.island_count << "  |  legs " << result.leg_count;
  putText(c.img, oss.str(), 16, y, 0.45, cv::Scalar(0, 0, 0));

  std::ostringstream oss2;
  oss2 << std::fixed << std::setprecision(1)
       << "clean " << result.total_cleaning_length << " m  |  transit "
       << result.total_transit_length << " m  |  target "
       << result.target_area << " m2  |  uncovered "
       << (result.target_area - result.covered_area) << " m2";
  putText(c.img, oss2.str(), 16, y + 18, 0.45, cv::Scalar(0, 0, 0));

  // 比例尺：10m
  const int bar_px = static_cast<int>(std::lround(10.0 * c.scale));
  const int bar_x = 20;
  const int bar_y = c.img.rows - 24;
  if (bar_x + bar_px < c.img.cols) {
    cv::line(c.img, {bar_x, bar_y}, {bar_x + bar_px, bar_y},
      cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
    cv::line(c.img, {bar_x, bar_y - 4}, {bar_x, bar_y + 4},
      cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::line(c.img, {bar_x + bar_px, bar_y - 4}, {bar_x + bar_px, bar_y + 4},
      cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    putText(c.img, "10 m", bar_x + bar_px / 2 - 14, bar_y - 8, 0.42);
  }

  return cv::imwrite(output_path, c.img);
}

bool renderCoverageMaskPng(const CoveragePlannerResult & result,
  const PlanningGrid & grid,
  const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::string & output_path,
  const VisualizationOptions & opt)
{
  Canvas c = makeCanvas(work_area, map, opt);
  // 覆盖=绿色，目标未覆盖=红色，其它=原图灰
  cv::Mat1b not_covered;
  cv::bitwise_not(result.covered_mask, not_covered);
  cv::Mat1b uncovered;
  cv::bitwise_and(grid.targetMask(), not_covered, uncovered);
  overlayMask(c, uncovered, grid, cv::Scalar(0, 0, 255), 0.45);
  overlayMask(c, result.covered_mask, grid, cv::Scalar(0, 200, 0), 0.45);
  drawPolygon(c, work_area, cv::Scalar(0, 180, 0), 2, false, 0.0);
  return cv::imwrite(output_path, c.img);
}

}  // namespace ocp
