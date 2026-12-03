// =============================================================================
//  map_processor.cpp
//  MapProcessor 的实现。处理顺序：
//    1) 建立工作区 ROI；
//    2) 把与工作区相交的禁行区多边形烘焙成障碍像素；
//    3) 对工作区内自由像素做连通分量，按“边界开口”判据找出封闭区并涂黑；
//    4) 把结果写入地图副本。
//  所有计算都限制在 ROI 内，避免对整张大图做无意义的光栅化/连通分析。
// =============================================================================

#include "ocp/map_processor.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace ocp
{
namespace
{

// 防止世界坐标 -> 像素坐标时远超出地图的顶点把 int 撑爆。
constexpr double kBigPixel = 1.0e7;

struct Roi
{
  int c0 = 0;
  int r0 = 0;
  int cols = 0;
  int rows = 0;

  bool valid() const {return cols > 0 && rows > 0;}
};

int toPixelIndex(double v)
{
  const double clamped = std::max(-kBigPixel, std::min(kBigPixel, v));
  return static_cast<int>(std::lround(clamped));
}

// 世界坐标包围盒 -> 像素 ROI。注意 MapData::worldToPixel 的 row 轴已翻转：
// y1（世界坐标上边）对应较小的 row，所以这里传入 (x0,y1) 和 (x1,y0)。
Roi pixelBoxToRoi(const MapData & map, double x0, double y0, double x1, double y1,
  int margin)
{
  double c_lo = 0.0;
  double r_lo = 0.0;
  double c_hi = 0.0;
  double r_hi = 0.0;
  // worldToPixel 的 row 轴已经翻转：y1（上边）对应较小的 row。
  map.worldToPixel(x0, y1, c_lo, r_lo);
  map.worldToPixel(x1, y0, c_hi, r_hi);

  int c0 = static_cast<int>(std::floor(c_lo)) - margin;
  int r0 = static_cast<int>(std::floor(r_lo)) - margin;
  int c1 = static_cast<int>(std::ceil(c_hi)) + margin;
  int r1 = static_cast<int>(std::ceil(r_hi)) + margin;

  c0 = std::max(0, c0);
  r0 = std::max(0, r0);
  c1 = std::min(map.width - 1, c1);
  r1 = std::min(map.height - 1, r1);

  if (c1 < c0 || r1 < r0) {return {};}
  return {c0, r0, c1 - c0 + 1, r1 - r0 + 1};
}

// 两个 ROI 求交。用于把禁行区的局部 bbox 裁剪到工作区 ROI 内，
// 这样后续 fillPoly/dilate 只在真正可能相交的小块上做。
bool intersectRoi(const Roi & a, const Roi & b, Roi & out)
{
  const int c0 = std::max(a.c0, b.c0);
  const int r0 = std::max(a.r0, b.r0);
  const int c1 = std::min(a.c0 + a.cols - 1, b.c0 + b.cols - 1);
  const int r1 = std::min(a.r0 + a.rows - 1, b.r0 + b.rows - 1);
  if (c1 < c0 || r1 < r0) {return false;}
  out = {c0, r0, c1 - c0 + 1, r1 - r0 + 1};
  return true;
}

// 多边形在世界坐标下的包围盒，转换成像素 ROI。margin 以像素为单位。
Roi polygonPixelBox(const MapData & map, const std::vector<Vec2> & poly, int margin = 0)
{
  double x0 = std::numeric_limits<double>::infinity();
  double y0 = std::numeric_limits<double>::infinity();
  double x1 = -std::numeric_limits<double>::infinity();
  double y1 = -std::numeric_limits<double>::infinity();
  for (const auto & p : poly) {
    x0 = std::min(x0, p.x);
    y0 = std::min(y0, p.y);
    x1 = std::max(x1, p.x);
    y1 = std::max(y1, p.y);
  }
  return pixelBoxToRoi(map, x0, y0, x1, y1, margin);
}

// 把多边形填入已经建立好的局部掩码；顶点坐标平移到 ROI 原点。
// 这里用 toPixelIndex 而不是 lround，是为了防止远超出地图的顶点把 int 撑爆。
void fillPolygonInRoi(const MapData & map, const std::vector<Vec2> & poly,
  const Roi & roi, cv::Mat1b & mask)
{
  std::vector<cv::Point> pts;
  pts.reserve(poly.size());
  for (const auto & p : poly) {
    double c = 0.0;
    double r = 0.0;
    map.worldToPixel(p.x, p.y, c, r);
    pts.emplace_back(toPixelIndex(c) - roi.c0, toPixelIndex(r) - roi.r0);
  }
  const std::vector<std::vector<cv::Point>> contours{pts};
  cv::fillPoly(mask, contours, cv::Scalar(1));
}

}  // namespace

// 构造函数只做参数边界检查：非法连通性回退到 4，负值归零。
// 这样上层即使传入奇怪参数，process() 内部也不会出现负半径/负面积。
MapProcessor::MapProcessor(MapProcessOptions options)
: options_(options)
{
  if (options_.free_connectivity != 4 && options_.free_connectivity != 8) {
    options_.free_connectivity = 4;
  }
  options_.prohibited_dilate_px = std::max(0, options_.prohibited_dilate_px);
  options_.start_snap_radius_m = std::max(0.0, options_.start_snap_radius_m);
  options_.min_enclosed_area_m2 = std::max(0.0, options_.min_enclosed_area_m2);
}

// 地图预处理主函数。输入只读，返回修改后的副本。
// 输出地图的像素语义与输入保持一致：障碍灰度值 = negate ? 255 : 0，
// 不能无条件写 0，否则 negate 地图会被反转。
MapData MapProcessor::process(const MapData & map,
  const std::vector<Vec2> & work_area,
  const std::vector<std::vector<Vec2>> & prohibited,
  const std::optional<Vec2> & seed_world,
  MapProcessReport * report) const
{
  if (!map.valid()) {
    throw std::runtime_error("MapProcessor::process 收到无效地图");
  }
  if (work_area.size() < 3) {
    throw std::runtime_error("MapProcessor::process 作业区多边形少于 3 个点");
  }

  MapProcessReport local_report;
  MapProcessReport & rep = report ? *report : local_report;
  rep = MapProcessReport{};

  // ---- 1. 工作区 ROI（外扩 1 像素，便于判断边界外侧） ----
  Roi work_roi = polygonPixelBox(map, work_area);
  if (!work_roi.valid()) {
    throw std::runtime_error("MapProcessor::process 作业区与地图无交集");
  }
  {
    const int c0 = std::max(0, work_roi.c0 - 1);
    const int r0 = std::max(0, work_roi.r0 - 1);
    const int c1 = std::min(map.width - 1, work_roi.c0 + work_roi.cols);
    const int r1 = std::min(map.height - 1, work_roi.r0 + work_roi.rows);
    work_roi = {c0, r0, c1 - c0 + 1, r1 - r0 + 1};
  }

  cv::Mat1b work_mask = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
  cv::Mat1b free_mask = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
  fillPolygonInRoi(map, work_area, work_roi, work_mask);
  for (int r = 0; r < work_roi.rows; ++r) {
    for (int c = 0; c < work_roi.cols; ++c) {
      if (map.traversableAt(work_roi.c0 + c, work_roi.r0 + r)) {
        free_mask(r, c) = 1;
      }
    }
  }

  // ---- 2. 禁行区：bbox 粗筛 + 局部像素交集精筛 ----
  cv::Mat1b prohibited_mask = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
  if (options_.fill_prohibited) {
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    for (const auto & poly : prohibited) {
      if (poly.size() < 3) {continue;}

      const Roi poly_box = polygonPixelBox(map, poly, options_.prohibited_dilate_px);
      Roi overlap;
      if (!poly_box.valid() || !intersectRoi(poly_box, work_roi, overlap)) {
        ++rep.skipped_prohibited;
        continue;
      }

      cv::Mat1b local = cv::Mat1b::zeros(overlap.rows, overlap.cols);
      fillPolygonInRoi(map, poly, overlap, local);
      if (options_.prohibited_dilate_px > 0) {
        cv::dilate(local, local, kernel, cv::Point(-1, -1),
          options_.prohibited_dilate_px);
      }

      // 只保留工作区内的部分。
      const cv::Rect slice(overlap.c0 - work_roi.c0, overlap.r0 - work_roi.r0,
        overlap.cols, overlap.rows);
      const cv::Mat work_slice = work_mask(slice);
      cv::bitwise_and(local, work_slice, local);
      if (cv::countNonZero(local) == 0) {
        ++rep.skipped_prohibited;
        continue;
      }

      cv::Mat dst = prohibited_mask(slice);
      cv::bitwise_or(dst, local, dst);
    }

    // 禁行区先变障碍，这样后续封闭区判定能看到“被禁行区封住”的口袋。
    for (int r = 0; r < work_roi.rows; ++r) {
      for (int c = 0; c < work_roi.cols; ++c) {
        if (prohibited_mask(r, c)) {free_mask(r, c) = 0;}
      }
    }
  }

  // ---- 3. 封闭区：工作区内自由连通分量 + 边界开口种子 ----
  // 思路：先把“禁行区已经变成障碍”后的自由空间做连通分量，再判断哪些分量
  // 能通过工作区边界开口与外界连通。不能连通的，就是被建筑/围墙封死的口袋，
  // 直接涂成障碍，避免规划器把车开进去。
  cv::Mat1b enclosed_mask = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
  if (options_.fill_enclosed) {
    cv::Mat1b free_work = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
    cv::bitwise_and(free_mask, work_mask, free_work);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int label_count = cv::connectedComponentsWithStats(
      free_work, labels, stats, centroids, options_.free_connectivity, CV_32S);

    if (label_count > 1) {
      // 3.1 边界开口：自由像素贴住工作区边界，且（严格模式）边界外侧也有自由像素。
      cv::Mat1b opening = cv::Mat1b::zeros(work_roi.rows, work_roi.cols);
      static const int kDc[4] = {1, -1, 0, 0};
      static const int kDr[4] = {0, 0, 1, -1};
      for (int r = 0; r < work_roi.rows; ++r) {
        for (int c = 0; c < work_roi.cols; ++c) {
          if (free_work(r, c) == 0) {continue;}

          bool touches_boundary = false;
          bool outside_is_free = false;
          for (int k = 0; k < 4; ++k) {
            const int nr = r + kDr[k];
            const int nc = c + kDc[k];
            if (nr < 0 || nr >= work_roi.rows || nc < 0 || nc >= work_roi.cols) {
              // ROI 外视为工作区外；没有自由像素数据，不能算真实开口。
              touches_boundary = true;
              continue;
            }
            if (work_mask(nr, nc) == 0) {
              touches_boundary = true;
              if (free_mask(nr, nc) != 0) {outside_is_free = true;}
            }
          }
          if (touches_boundary &&
            (!options_.strict_boundary_opening || outside_is_free)) {
            opening(r, c) = 1;
          }
        }
      }

      std::vector<unsigned char> open_label(static_cast<std::size_t>(label_count), 0);
      std::set<int> boundary_labels;
      for (int r = 0; r < work_roi.rows; ++r) {
        for (int c = 0; c < work_roi.cols; ++c) {
          if (opening(r, c) == 0) {continue;}
          const int label = labels.at<int>(r, c);
          if (label > 0) {boundary_labels.insert(label);}
        }
      }
      for (int label : boundary_labels) {open_label[label] = 1;}
      rep.boundary_seed_components = static_cast<int>(boundary_labels.size());

      // 3.2 起点种子：只吸附到工作区内的自由像素。
      int start_label = -1;
      double start_snap_distance = 0.0;
      if (seed_world) {
        double sc = 0.0;
        double sr = 0.0;
        if (map.worldToPixel(seed_world->x, seed_world->y, sc, sr)) {
          const int sc0 = toPixelIndex(sc) - work_roi.c0;
          const int sr0 = toPixelIndex(sr) - work_roi.r0;
          int radius_px = 0;
          if (options_.start_snap_radius_m > 0.0) {
            radius_px = static_cast<int>(
              std::ceil(options_.start_snap_radius_m / std::max(map.resolution, 1e-6)));
            radius_px = std::min(radius_px, 4096);
          }

          double best = std::numeric_limits<double>::infinity();
          for (int dr = -radius_px; dr <= radius_px; ++dr) {
            for (int dc = -radius_px; dc <= radius_px; ++dc) {
              const int nr = sr0 + dr;
              const int nc = sc0 + dc;
              if (nr < 0 || nr >= work_roi.rows || nc < 0 || nc >= work_roi.cols) {
                continue;
              }
              if (free_work(nr, nc) == 0) {continue;}
              const double d = std::hypot(static_cast<double>(dc),
                static_cast<double>(dr)) * map.resolution;
              if (d <= options_.start_snap_radius_m + 1e-9 && d < best) {
                best = d;
                start_label = labels.at<int>(nr, nc);
              }
            }
          }
          if (start_label > 0) {
            start_snap_distance = best;
          } else {
            std::cout << "[MapProcessor] 警告: 起点 (" << seed_world->x << ", "
                      << seed_world->y << ") 附近 "
                      << options_.start_snap_radius_m
                      << "m 内没有工作区自由像素" << std::endl;
          }
        } else {
          std::cout << "[MapProcessor] 警告: 起点 (" << seed_world->x << ", "
                    << seed_world->y << ") 不在地图范围内" << std::endl;
        }
      }

      const bool start_valid = start_label > 0;
      rep.start_snapped = start_valid && start_snap_distance > 1e-9;

      if (options_.judge == EnclosedJudge::StartReachable) {
        if (!start_valid) {
          rep.seed_missing = true;
        } else {
          std::fill(open_label.begin(), open_label.end(), 0);
          open_label[start_label] = 1;
          rep.start_seed_used = true;
        }
      } else {
        if (start_valid && options_.start_only_adds_open) {
          open_label[start_label] = 1;
          rep.start_seed_used = true;
        }
        const bool has_open = std::any_of(open_label.begin(), open_label.end(),
            [](unsigned char v) {return v != 0;});
        if (!has_open) {rep.seed_missing = true;}
      }

      // 3.3 未与开放种子连通的分量 = 封闭区。
      if (!rep.seed_missing) {
        const double cell_area = map.resolution * map.resolution;
        std::vector<unsigned char> fill_label(static_cast<std::size_t>(label_count), 0);
        for (int label = 1; label < label_count; ++label) {
          if (open_label[label]) {continue;}
          const int area = stats.at<int>(label, cv::CC_STAT_AREA);
          if (static_cast<double>(area) * cell_area < options_.min_enclosed_area_m2) {
            continue;
          }
          fill_label[label] = 1;
          ++rep.enclosed_components;
        }

        for (int r = 0; r < work_roi.rows; ++r) {
          for (int c = 0; c < work_roi.cols; ++c) {
            if (free_work(r, c) == 0) {continue;}
            const int label = labels.at<int>(r, c);
            if (label > 0 && fill_label[label]) {enclosed_mask(r, c) = 1;}
          }
        }
      }
    }
  }

  // ---- 4. 写入副本 ----
  // 只遍历 ROI，且只写两类像素；地图其余部分保持原样。
  MapData out = map;
  const uint8_t obstacle_gray = map.negate ? 255 : 0;
  for (int r = 0; r < work_roi.rows; ++r) {
    const int gr = work_roi.r0 + r;
    const std::size_t row_offset = static_cast<std::size_t>(gr) * map.width;
    for (int c = 0; c < work_roi.cols; ++c) {
      const int gc = work_roi.c0 + c;
      if (prohibited_mask(r, c)) {
        out.gray[row_offset + static_cast<std::size_t>(gc)] = obstacle_gray;
        ++rep.prohibited_pixels;
      }
      if (enclosed_mask(r, c)) {
        out.gray[row_offset + static_cast<std::size_t>(gc)] = obstacle_gray;
        ++rep.enclosed_pixels;
      }
    }
  }

  const double cell_area = map.resolution * map.resolution;
  rep.prohibited_area_m2 = static_cast<double>(rep.prohibited_pixels) * cell_area;
  rep.enclosed_area_m2 = static_cast<double>(rep.enclosed_pixels) * cell_area;

  std::cout << "[MapProcessor] 判据="
            << (options_.judge == EnclosedJudge::StartReachable ?
    "起点可达" : "边界开口")
            << ", ROI=" << work_roi.cols << "x" << work_roi.rows
            << ", 跳过禁行区=" << rep.skipped_prohibited
            << ", 边界种子分量=" << rep.boundary_seed_components
            << ", 起点种子=" << (rep.start_seed_used ? "是" : "否")
            << ", 禁行像素=" << rep.prohibited_pixels
            << " (" << rep.prohibited_area_m2 << " m^2)"
            << ", 封闭分量=" << rep.enclosed_components
            << ", 封闭像素=" << rep.enclosed_pixels
            << " (" << rep.enclosed_area_m2 << " m^2)" << std::endl;
  if (rep.seed_missing) {
    std::cout << "[MapProcessor] 警告: 没有可用的开放种子，已跳过封闭区涂黑"
              << std::endl;
  }

  return out;
}

}  // namespace ocp
