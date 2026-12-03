#include "ocp/coverage_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_set>

#include <opencv2/imgproc.hpp>

namespace ocp
{
namespace
{

// 从掩码中提取所有非零像素中心的世界坐标，用作 PCA 样本。
std::vector<Vec2> maskToWorldPoints(const cv::Mat1b & mask, const PlanningGrid & grid)
{
  std::vector<Vec2> pts;
  pts.reserve(cv::countNonZero(mask));
  for (int r = 0; r < mask.rows; ++r) {
    const uint8_t * row = mask.ptr<uint8_t>(r);
    for (int c = 0; c < mask.cols; ++c) {
      if (row[c]) {pts.push_back(grid.cellCenter(c, r));}
    }
  }
  return pts;
}

// 判断世界点是否落在掩码内（最近邻）
bool maskAtWorld(const cv::Mat1b & mask, const PlanningGrid & grid, double x, double y)
{
  double col = 0.0;
  double row = 0.0;
  grid.worldToGrid(x, y, col, row);
  const int c = static_cast<int>(std::lround(col));
  const int r = static_cast<int>(std::lround(row));
  if (c < 0 || r < 0 || c >= mask.cols || r >= mask.rows) {return false;}
  return mask(r, c) != 0;
}

// 把 cv::Mat1i 中某个 label 的区域提取成 0/255 掩码，并与另一个掩码取交
cv::Mat1b labelMask(const cv::Mat1i & labels, int label)
{
  cv::Mat1b out(labels.size(), 0);
  for (int r = 0; r < labels.rows; ++r) {
    const int * lrow = labels.ptr<int>(r);
    uint8_t * orow = out.ptr<uint8_t>(r);
    for (int c = 0; c < labels.cols; ++c) {
      if (lrow[c] == label) {orow[c] = 255;}
    }
  }
  return out;
}

}  // namespace

CoveragePlanner::CoveragePlanner(const PlanningGrid & grid, const VehicleModel & vehicle,
  const CoveragePlannerConfig & cfg)
: grid_(grid), vehicle_(vehicle), cfg_(cfg)
{
  lane_pitch_ = (cfg_.lane_pitch > 1e-6) ? cfg_.lane_pitch : vehicle_.strictLanePitch();
  // Hybrid A* 参数中的最小转弯半径来自车辆模型，这里只同步搜索步长/容差。
  // 有符号距离场下，安全外廓采样点 >= 0 才算在禁行区外。
  // 轮廓段本身要贴着 0.5m 安全边界走，端点额外净距可能只有几厘米；
  // 因此起终点允许 5mm 裕量，而运动基元内部要求 1cm，避免转场插值产生负净距。
  cfg_.astar.clearance_margin = 0.01;
  cfg_.astar.start_goal_margin = 0.005;
  // 连接器可能需要在多个障碍之间绕行；默认 2s 对长距离转场太短。
  cfg_.astar.max_plan_time_sec = std::max(cfg_.astar.max_plan_time_sec, 6.0);
  cfg_.astar.max_expansions = std::max(cfg_.astar.max_expansions, 500000);
}

Vec2 CoveragePlanner::principalDirection(const std::vector<Vec2> & pts)
{
  if (pts.size() < 2) {return {1.0, 0.0};}
  Vec2 mean{0.0, 0.0};
  for (const auto & p : pts) {mean += p;}
  mean = mean / static_cast<double>(pts.size());

  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const auto & p : pts) {
    const double dx = p.x - mean.x;
    const double dy = p.y - mean.y;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  // 2x2 协方差矩阵的主特征向量角度
  const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  Vec2 u(std::cos(theta), std::sin(theta));
  // 统一朝向，保证结果可复现
  if (u.x < 0.0 || (std::fabs(u.x) < 1e-9 && u.y < 0.0)) {u = u * -1.0;}
  return u;
}

void CoveragePlanner::buildIslands()
{
  cv::Mat1i labels;
  cv::Mat1i stats;
  cv::Mat centroids;
  // 8 连通：允许斜向通过；安全距离已由 centerSeed 保证。
  const int n = cv::connectedComponentsWithStats(
    grid_.centerSeedMask(), labels, stats, centroids, 8, CV_32S);

  island_labels_ = labels;
  islands_.clear();
  for (int i = 1; i < n; ++i) {
    Island isl;
    isl.label = i;
    isl.area = static_cast<double>(stats(i, cv::CC_STAT_AREA)) *
      grid_.resolution() * grid_.resolution();
    if (isl.area < cfg_.min_island_area) {continue;}
    isl.bbox = cv::Rect(stats(i, cv::CC_STAT_LEFT), stats(i, cv::CC_STAT_TOP),
        stats(i, cv::CC_STAT_WIDTH), stats(i, cv::CC_STAT_HEIGHT));
    isl.centroid = {centroids.at<double>(i, 0), centroids.at<double>(i, 1)};
    // 注意：centroids 是栅格坐标，换回世界坐标
    isl.centroid = grid_.cellCenter(
      static_cast<int>(std::lround(isl.centroid.x)),
      static_cast<int>(std::lround(isl.centroid.y)));
    isl.id = static_cast<int>(islands_.size());
    islands_.push_back(isl);
  }
  // 面积大的分区优先规划
  std::sort(islands_.begin(), islands_.end(), [](const Island & a, const Island & b) {
      return a.area > b.area;
    });
  for (size_t i = 0; i < islands_.size(); ++i) {islands_[i].id = static_cast<int>(i);}

  std::cout << "[CoveragePlanner] 检测到 " << islands_.size()
            << " 个面积 >= " << cfg_.min_island_area << "m^2 的可达分区" << std::endl;
  for (const auto & isl : islands_) {
    std::cout << "  分区 " << isl.id << ": area=" << isl.area
              << "m^2, centroid=(" << isl.centroid.x << ", " << isl.centroid.y << ")"
              << std::endl;
  }
}

std::vector<CleaningSegment> CoveragePlanner::generateLanes(const cv::Mat1b & mask,
  int island_id, double pitch, bool require_label)
{
  std::vector<CleaningSegment> out;
  const auto pts = maskToWorldPoints(mask, grid_);
  if (pts.size() < 20) {return out;}

  const Vec2 u = principalDirection(pts);
  const Vec2 v = u.leftPerp();

  double umin = std::numeric_limits<double>::infinity();
  double umax = -std::numeric_limits<double>::infinity();
  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  for (const auto & p : pts) {
    const double pu = p.dot(u);
    const double pv = p.dot(v);
    umin = std::min(umin, pu); umax = std::max(umax, pu);
    vmin = std::min(vmin, pv); vmax = std::max(vmax, pv);
  }
  if (vmax - vmin < 0.2) {return out;}

  const double step = 0.10;
  const int lane_count = static_cast<int>(std::ceil((vmax - vmin) / pitch)) + 1;

  for (int k = 0; k < lane_count; ++k) {
    const double lane_v = vmin + static_cast<double>(k) * pitch;
    if (lane_v > vmax + 1e-9) {break;}

    // 沿车道方向逐点采样，得到“该车道可安全行驶”的连续区间
    std::vector<double> u_samples;
    std::vector<uint8_t> valid;
    for (double pu = umin - 0.2; pu <= umax + 0.2 + 1e-9; pu += step) {
      const Vec2 p = u * pu + v * lane_v;
      bool ok = maskAtWorld(mask, grid_, p.x, p.y);
      if (ok && require_label) {
        double col = 0.0;
        double row = 0.0;
        grid_.worldToGrid(p.x, p.y, col, row);
        const int c = static_cast<int>(std::lround(col));
        const int r = static_cast<int>(std::lround(row));
        if (c < 0 || r < 0 || c >= island_labels_.cols || r >= island_labels_.rows ||
          island_labels_(r, c) != island_id)
        {
          ok = false;
        }
      }
      if (ok) {
        // 车道可能被反向行驶；两个方向都安全才生成，
        // 这样排序阶段可以自由选择方向，不必再回头裁剪。
        const double yaw = u.angle();
        ok = grid_.poseSafe(Pose2(p.x, p.y, yaw), vehicle_, 0.02) &&
          grid_.poseSafe(Pose2(p.x, p.y, normalizeAngle(yaw + kPi)), vehicle_, 0.02);
      }
      u_samples.push_back(pu);
      valid.push_back(ok ? 1 : 0);
    }

    // 提取连续区间
    size_t i = 0;
    while (i < valid.size()) {
      if (!valid[i]) {++i; continue;}
      size_t j = i;
      while (j + 1 < valid.size() && valid[j + 1]) {++j;}
      // 两端各留 lane_end_margin，给转向/连接器留空间
      const double u0 = u_samples[i] + cfg_.lane_end_margin;
      const double u1 = u_samples[j] - cfg_.lane_end_margin;
      if (u1 - u0 >= cfg_.min_segment_length) {
        CleaningSegment seg;
        seg.island_id = island_id;
        seg.is_contour = false;
        seg.centerline = {u * u0 + v * lane_v, u * u1 + v * lane_v};
        seg.length = u1 - u0;
        if (trimSegmentToSafe(seg)) {out.push_back(seg);}
      }
      i = j + 1;
    }
  }
  return out;
}

std::vector<CleaningSegment> CoveragePlanner::buildInteriorLaneSegments(const Island & island)
{
  if (!cfg_.enable_interior_lanes) {return {};}

  // 只取距离禁行区 >= interior_clearance 的核心区域。
  // 外圈由沿边轮廓负责，这样避免同一条带被扫两遍。
  // 注意 cv::Mat 是 (rows, cols) = (height, width)。
  cv::Mat1b mask = cv::Mat1b::zeros(grid_.height(), grid_.width());
  int count = 0;
  const cv::Mat1f & d = grid_.distForbidden();
  for (int r = 0; r < grid_.height(); ++r) {
    const int * lrow = island_labels_.ptr<int>(r);
    const float * drow = d.ptr<float>(r);
    uint8_t * mrow = mask.ptr<uint8_t>(r);
    for (int c = 0; c < grid_.width(); ++c) {
      if (lrow[c] == island.label && drow[c] >= cfg_.interior_clearance) {
        mrow[c] = 255;
        ++count;
      }
    }
  }
  const double area = count * grid_.resolution() * grid_.resolution();
  std::cout << "[CoveragePlanner]   内部核心区(D>=" << cfg_.interior_clearance
            << "m) 面积=" << area << "m^2" << std::endl;
  if (area < 1.0) {
    return {};
  }
  // mask 已经按 island.label 限制过，这里不再重复比较 label；
  // 注意 island.label 是 OpenCV 连通分量编号，island.id 是排序后的序号，二者不同。
  return generateLanes(mask, island.id, lane_pitch_, false);
}

bool CoveragePlanner::trimSegmentToSafe(CleaningSegment & seg) const
{
  Polyline & line = seg.centerline;
  if (line.size() < 2) {return false;}

  // 内部 lambda：把折线两端逐步向内收缩 0.1m，直到用当前折线航向计算出的
  // 起点/终点位姿安全。返回 false 表示无法收缩到安全。
  const auto trim_ends = [&](Polyline & l) -> bool {
      for (int iter = 0; iter < 200; ++iter) {
        if (l.size() < 2) {return false;}
        auto poses = polylineToPoses(l);
        const bool front_ok = grid_.poseSafe(poses.front(), vehicle_, 0.005);
        const bool back_ok = grid_.poseSafe(poses.back(), vehicle_, 0.005);
        if (front_ok && back_ok) {return true;}

        if (!front_ok) {
          const Vec2 d = l[1] - l[0];
          if (d.norm() <= 0.101) {
            l.erase(l.begin());
          } else {
            l.front() += d.normalized() * 0.10;
          }
        }
        if (l.size() < 2) {return false;}
        if (!back_ok) {
          const Vec2 d = l[l.size() - 2] - l.back();
          if (d.norm() <= 0.101) {
            l.pop_back();
          } else {
            l.back() += d.normalized() * 0.10;
          }
        }
      }
      return false;
    };

  if (!trim_ends(line)) {return false;}

  // 关键：最终路径会用 resamplePolyline(line, 0.1) 重新采样。
  // 重采样后首点的航向可能取的是“下一段”的方向，和原始首段不同，
  // 因此必须对重采样后的折线再做一次端点安全检查。
  line = resamplePolyline(line, 0.10);
  if (line.size() < 2 || !trim_ends(line)) {return false;}

  auto poses = polylineToPoses(line);
  // 内部点也要安全；若中间存在坏点，说明该段跨过了障碍拐角，保守丢弃。
  for (const auto & p : poses) {
    if (!grid_.poseSafe(p, vehicle_, 0.005)) {return false;}
  }
  seg.length = polylineLength(line);
  return seg.length >= cfg_.min_segment_length;
}

std::vector<CleaningSegment> CoveragePlanner::buildContourSegments(const Island & island)
{
  std::vector<CleaningSegment> out;
  if (!cfg_.enable_contour) {return out;}

  // 在距离禁行区 contour_offset 的等距线上找轮廓。
  // 比 centerSeed 边界略往里一点，给足迹纵向留一点余量。
  cv::Mat1b level = cv::Mat1b::zeros(grid_.height(), grid_.width());
  const cv::Mat1f & d = grid_.distForbidden();
  for (int r = 0; r < grid_.height(); ++r) {
    const int * lrow = island_labels_.ptr<int>(r);
    const float * drow = d.ptr<float>(r);
    uint8_t * mrow = level.ptr<uint8_t>(r);
    for (int c = 0; c < grid_.width(); ++c) {
      if (lrow[c] == island.label && drow[c] >= cfg_.contour_offset) {
        mrow[c] = 255;
      }
    }
  }
  if (cv::countNonZero(level) == 0) {return out;}

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(level, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
  if (contours.empty()) {return out;}

  const double eps_px = std::max(0.05, cfg_.contour_approx_eps) / grid_.resolution();
  const double max_curvature = 1.0 / std::max(0.1, vehicle_.planning_radius);

  for (const auto & contour : contours) {
    if (contour.size() < 12) {continue;}
    // 跳过很小的孔洞（单棵树/灯杆）。这些位置的沿边段通常只有 1~2m，
    // 却会制造大量断点；牛耕车道和相邻轮廓的扫幅通常已经能覆盖其周边。
    const double contour_area = cv::contourArea(contour) *
      grid_.resolution() * grid_.resolution();
    if (contour_area < cfg_.min_contour_area) {continue;}

    // 先做像素级简化，去掉栅格锯齿
    std::vector<cv::Point> approx;
    cv::approxPolyDP(contour, approx, eps_px, true);
    if (approx.size() < 4) {continue;}

    // 转世界坐标，并闭合
    Polyline world;
    world.reserve(approx.size() + 1);
    for (const auto & p : approx) {
      world.push_back(grid_.cellCenter(p.x, p.y));
    }
    if (!world.empty() && (world.front() - world.back()).norm() > 0.3) {
      world.push_back(world.front());
    }

    Polyline line = resamplePolyline(world, cfg_.contour_resample_step);
    if (line.size() < 3) {continue;}

    // 按“安全”和“曲率”切成若干段。每段都是可执行的平滑折线；
    // 段间由 Hybrid A* 负责转弯。
    std::vector<Pose2> poses = polylineToPoses(line);
    size_t chunk_start = 0;
    for (size_t i = 0; i < line.size(); ++i) {
      const Pose2 & pose = poses[i];
      bool safe = grid_.poseSafe(pose, vehicle_, 0.005);

      // 曲率检查：用前后两小段的转角估算
      if (safe && i > 0 && i + 1 < line.size()) {
        const Vec2 din = (line[i] - line[i - 1]);
        const Vec2 dout = (line[i + 1] - line[i]);
        const double ds = 0.5 * (din.norm() + dout.norm());
        const double dtheta = std::fabs(angleDiff(dout.angle(), din.angle()));
        if (ds > 1e-6 && dtheta / ds > max_curvature * 1.02) {safe = false;}
      }

      if (!safe || i + 1 == line.size()) {
        // 当前点之前（含当前点如果安全）形成一段
        const size_t chunk_end = safe ? i : (i > chunk_start ? i - 1 : chunk_start);
        if (chunk_end > chunk_start) {
          Polyline sub(line.begin() + chunk_start, line.begin() + chunk_end + 1);
          if (polylineLength(sub) >= cfg_.min_contour_length) {
            CleaningSegment seg;
            seg.island_id = island.id;
            seg.is_contour = true;
            seg.centerline = std::move(sub);
            seg.length = polylineLength(seg.centerline);
            if (trimSegmentToSafe(seg)) {out.push_back(seg);}
          }
        }
        chunk_start = i + 1;
      }
    }
  }
  return out;
}

std::vector<Pose2> CoveragePlanner::orientedPoses(const CleaningSegment & seg,
  bool reversed) const
{
  Polyline line = seg.centerline;
  if (reversed) {std::reverse(line.begin(), line.end());}
  line = resamplePolyline(line, 0.10);
  return polylineToPoses(line);
}

Pose2 CoveragePlanner::startPoseOf(const CleaningSegment & seg, bool reversed) const
{
  Polyline line = seg.centerline;
  if (reversed) {std::reverse(line.begin(), line.end());}
  const auto poses = polylineToPoses(line);
  return poses.empty() ? Pose2() : poses.front();
}

Pose2 CoveragePlanner::endPoseOf(const CleaningSegment & seg, bool reversed) const
{
  Polyline line = seg.centerline;
  if (reversed) {std::reverse(line.begin(), line.end());}
  const auto poses = polylineToPoses(line);
  return poses.empty() ? Pose2() : poses.back();
}

void CoveragePlanner::rasterizeSwath(const Vec2 & a, const Vec2 & b,
  cv::Mat1b & covered) const
{
  if ((b - a).norm() < 1e-6) {return;}
  const auto corners = vehicle_.brushSwathCorners(a, b);
  std::vector<cv::Point> pts;
  pts.reserve(corners.size());
  for (const auto & p : corners) {
    double col = 0.0;
    double row = 0.0;
    grid_.worldToGrid(p.x, p.y, col, row);
    pts.emplace_back(static_cast<int>(std::lround(col)),
      static_cast<int>(std::lround(row)));
  }
  cv::fillConvexPoly(covered, pts, cv::Scalar(255));
}

bool CoveragePlanner::segmentDirectionSafe(const CleaningSegment & seg, bool reversed) const
{
  const auto poses = orientedPoses(seg, reversed);
  if (poses.empty()) {return false;}
  for (const auto & p : poses) {
    if (!grid_.poseSafe(p, vehicle_, 0.005)) {return false;}
  }
  return true;
}

void CoveragePlanner::rasterizeTransitSwath(const std::vector<Pose2> & poses,
  cv::Mat1b & covered) const
{
  if (!cfg_.count_transit_coverage) {return;}
  for (size_t i = 0; i + 1 < poses.size(); ++i) {
    const Pose2 & p1 = poses[i];
    const Pose2 & p2 = poses[i + 1];
    const Vec2 d = p2.position() - p1.position();
    if (d.norm() < 1e-6) {continue;}
    // 刷盘在车头：用 p1 的航向判断这一小段是前进还是倒车。
    const double forward = d.dot(p1.direction());
    if (forward >= 0.0) {
      rasterizeSwath(p1.position(), p2.position(), covered);
    } else {
      rasterizeSwath(p2.position(), p1.position(), covered);
    }
  }
}

void CoveragePlanner::appendCleaningSegment(const CleaningSegment & seg, bool reversed,
  Tour & tour, cv::Mat1b & covered)
{
  Polyline line = seg.centerline;
  if (reversed) {std::reverse(line.begin(), line.end());}

  // 1) 覆盖栅格化：用未重采样的原始折线，保证直车道只画一次大矩形
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    rasterizeSwath(line[i], line[i + 1], covered);
  }

  // 2) 路径记录：重采样成 0.1m，统一统计/ROS 发布
  auto poses = orientedPoses(seg, reversed);
  if (poses.empty()) {return;}

  // 防御性检查：正常情况 trimSegmentToSafe 已保证；若仍有不安全点，
  // 打印出来便于定位（实际运行应为 0 条）。
  for (size_t k = 0; k < poses.size(); ++k) {
    if (!grid_.poseSafe(poses[k], vehicle_, 0.005)) {
      std::cout << "[warn] 清扫段 " << seg.id << " 第 " << k
                << " 个姿态不安全: (" << poses[k].x << "," << poses[k].y
                << "," << poses[k].yaw << ")" << std::endl;
      break;
    }
  }

  // 避免与上一段终点重复
  size_t begin = 0;
  if (!tour.samples.empty()) {
    const Pose2 & last = tour.samples.back().pose;
    if ((poses.front().position() - last.position()).norm() < 1e-3) {begin = 1;}
  }
  for (size_t i = begin; i < poses.size(); ++i) {
    PathSample s;
    s.pose = poses[i];
    s.type = PathPointType::CLEAN;
    s.segment_id = seg.id;
    if (tour.samples.empty()) {
      s.s = 0.0;
    } else {
      s.s = tour.samples.back().s +
        (s.pose.position() - tour.samples.back().pose.position()).norm();
    }
    tour.samples.push_back(s);
  }
  tour.cleaning_length += seg.length;
  tour.sequence.push_back(seg.id);
}

std::vector<Tour> CoveragePlanner::buildTours(const Island & island,
  std::vector<CleaningSegment> & segments)
{
  std::vector<Tour> tours;
  if (segments.empty()) {return tours;}

  std::vector<int> remaining;
  std::vector<int> permanently_unreachable;
  // 预计算每个段两个方向是否安全。安全外廓是前后不对称的，轮廓段正向安全
  // 不代表反向也安全，所以排序时必须先筛掉不可执行的方向。
  std::vector<std::array<bool, 2>> dir_ok(segments.size());
  for (size_t i = 0; i < segments.size(); ++i) {
    dir_ok[i][0] = segmentDirectionSafe(segments[i], false);
    dir_ok[i][1] = segmentDirectionSafe(segments[i], true);
    if (dir_ok[i][0] || dir_ok[i][1]) {
      remaining.push_back(static_cast<int>(i));
    } else {
      permanently_unreachable.push_back(segments[i].id);
    }
  }
  if (remaining.empty()) {
    if (!permanently_unreachable.empty()) {
      Tour t;
      t.island_id = island.id;
      t.unreachable_segments = permanently_unreachable;
      tours.push_back(t);
    }
    return tours;
  }

  HybridAStar astar(grid_, vehicle_, cfg_.astar);

  // 单条 leg 内允许的最长转场距离。超过该距离说明中间很可能被建筑/树木
  // 隔断，继续让 A* 搜 45m 以上的连接既慢又容易失败；直接另起一条 leg，
  // 并在统计里明确标记“需要人工/拖车转移”。
  const double max_leg_transit = 20.0;

  Tour tour;
  bool leg_active = false;
  Pose2 last_leg_end;
  bool has_last_leg_end = false;

  while (!remaining.empty()) {
    // ---------------------------------------------------------------------
    // 开启一条新 leg
    // ---------------------------------------------------------------------
    if (!leg_active) {
      size_t seed_idx = 0;
      bool seed_rev = false;
      double best = std::numeric_limits<double>::infinity();

      for (size_t ri : remaining) {
        for (int rev = 0; rev < 2; ++rev) {
          if (!dir_ok[ri][rev]) {continue;}
          const Pose2 p = startPoseOf(segments[ri], rev != 0);
          double cost = 0.0;
          if (has_last_leg_end) {
            // 后续 leg：从上一 leg 终点附近重新开始（实际部署时可由人工转移）
            cost = (p.position() - last_leg_end.position()).norm() +
              1.5 * std::fabs(angleDiff(p.yaw, last_leg_end.yaw));
          } else if (cfg_.has_start_pose) {
            cost = (p.position() - cfg_.start_pose.position()).norm() +
              0.4 * std::fabs(angleDiff(p.yaw, cfg_.start_pose.yaw));
          } else {
            // 第一条 leg：从分区左侧开始，形成从左往右的牛耕顺序
            cost = p.x - p.y * 0.2;
          }
          if (cost < best) {best = cost; seed_idx = ri; seed_rev = rev != 0;}
        }
      }

      tour = Tour();
      tour.island_id = island.id;
      tour.disconnected_start = has_last_leg_end;
      leg_active = true;

      // 第一次规划且用户给了起始位姿：先规划起点 -> 首段的转场
      if (!has_last_leg_end && cfg_.has_start_pose) {
        std::vector<Pose2> connector;
        if (astar.plan(cfg_.start_pose, startPoseOf(segments[seed_idx], seed_rev),
          connector))
        {
          rasterizeTransitSwath(connector, result_covered_);
          for (size_t i = 1; i < connector.size(); ++i) {
            PathSample s;
            s.pose = connector[i];
            s.type = PathPointType::TRANSIT;
            s.segment_id = -1;
            tour.samples.push_back(s);
            tour.transit_length +=
              (connector[i].position() - connector[i - 1].position()).norm();
          }
        }
      }

      // 直接执行 seed 段（新 leg 的起点，不需要连接器）
      appendCleaningSegment(segments[seed_idx], seed_rev, tour, result_covered_);
      remaining.erase(std::remove(remaining.begin(), remaining.end(), seed_idx),
        remaining.end());
      continue;
    }

    // ---------------------------------------------------------------------
    // 当前 leg 内：贪心选择下一段
    // ---------------------------------------------------------------------
    const Pose2 current = tour.samples.back().pose;

    struct Candidate
    {
      size_t idx;
      bool reversed;
      double cost;
      Pose2 start;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(remaining.size() * 2);
    for (size_t ri : remaining) {
      for (int rev = 0; rev < 2; ++rev) {
        if (!dir_ok[ri][rev]) {continue;}
        const Pose2 sp = startPoseOf(segments[ri], rev != 0);
        const double d = (sp.position() - current.position()).norm();
        // 航向权重必须足够大：相邻轮廓段端点可能几乎重合，但正向/反向
        // 的航向差 180°。如果只看距离，会选到需要原地掉头的方向。
        const double cost = d + 1.5 * std::fabs(angleDiff(sp.yaw, current.yaw));
        candidates.push_back({ri, rev != 0, cost, sp});
      }
    }
    std::sort(candidates.begin(), candidates.end(),
      [](const Candidate & a, const Candidate & b) {return a.cost < b.cost;});

    // 最近候选都超过 leg 内转场上限 -> 结束本条 leg
    if (candidates.empty() ||
      (candidates.front().start.position() - current.position()).norm() > max_leg_transit)
    {
      std::cout << "[leg] 分区 " << island.id << " 距离超限换 leg: current=("
                << current.x << "," << current.y << "), 最近="
                << (candidates.empty() ? -1.0 :
      (candidates.front().start.position() - current.position()).norm())
                << "m, 剩余=" << remaining.size() << std::endl;
      tour.complete = false;
      tour.total_length = tour.cleaning_length + tour.transit_length;
      tours.push_back(tour);
      last_leg_end = tour.samples.back().pose;
      has_last_leg_end = true;
      leg_active = false;
      continue;
    }

    int chosen = -1;
    std::vector<Pose2> connector;
    // 只尝试最近的 8 个候选；再远说明不是同一条连续走廊
    for (size_t ci = 0; ci < candidates.size() && ci < 8; ++ci) {
      const Candidate & cand = candidates[ci];
      const double d = (cand.start.position() - current.position()).norm();
      if (d < 1e-3 && std::fabs(angleDiff(cand.start.yaw, current.yaw)) < 0.05) {
        chosen = static_cast<int>(ci);
        connector.clear();
        break;
      }
      if (astar.plan(current, cand.start, connector)) {
        chosen = static_cast<int>(ci);
        break;
      }
    }

    if (chosen < 0) {
      // 附近的段都连不过去（可能是窄通道/障碍），结束当前 leg
      std::cout << "[leg] 分区 " << island.id << " A*失败换 leg: current=("
                << current.x << "," << current.y << "), 最近="
                << (candidates.empty() ? -1.0 :
      (candidates.front().start.position() - current.position()).norm())
                << "m, expansions=" << astar.lastExpansions()
                << ", safe_cur=" << grid_.poseSafe(current, vehicle_, 0.005)
                << ", safe_goal=" << (candidates.empty() ? 0 :
      static_cast<int>(grid_.poseSafe(candidates.front().start, vehicle_, 0.005)))
                << ", 剩余=" << remaining.size() << std::endl;
      tour.complete = false;
      tour.total_length = tour.cleaning_length + tour.transit_length;
      tours.push_back(tour);
      last_leg_end = tour.samples.back().pose;
      has_last_leg_end = true;
      leg_active = false;
      continue;
    }

    const Candidate & cand = candidates[chosen];

    // 1) 转场路径
    if (!connector.empty()) {
      rasterizeTransitSwath(connector, result_covered_);
      size_t begin = 0;
      if (!tour.samples.empty() &&
        (connector.front().position() - tour.samples.back().pose.position()).norm() < 1e-3)
      {
        begin = 1;
      }
      for (size_t i = begin; i < connector.size(); ++i) {
        PathSample s;
        s.pose = connector[i];
        s.type = PathPointType::TRANSIT;
        s.segment_id = -1;
        if (tour.samples.empty()) {s.s = 0.0;} else {
          s.s = tour.samples.back().s +
            (s.pose.position() - tour.samples.back().pose.position()).norm();
        }
        tour.samples.push_back(s);
        if (i > 0) {
          tour.transit_length +=
            (connector[i].position() - connector[i - 1].position()).norm();
        }
      }
    }

    // 2) 清扫段
    appendCleaningSegment(segments[cand.idx], cand.reversed, tour, result_covered_);
    remaining.erase(std::remove(remaining.begin(), remaining.end(), cand.idx),
      remaining.end());
  }

  if (leg_active && !tour.samples.empty()) {
    tour.complete = remaining.empty();
    tour.total_length = tour.cleaning_length + tour.transit_length;
    tours.push_back(tour);
  }
  if (!permanently_unreachable.empty() && !tours.empty()) {
    tours.back().unreachable_segments.insert(tours.back().unreachable_segments.end(),
      permanently_unreachable.begin(), permanently_unreachable.end());
  }
  return tours;
}

void CoveragePlanner::gapFill(cv::Mat1b & covered,
  std::vector<CleaningSegment> & extra_segments)
{
  // 预留的补扫入口：主清扫后若仍有漏扫连通块，可在此生成补充段。
  // 当前实现把结果交给统计层，由 stats 中 uncovered_area 报告；
  // 只有在确实存在较大漏扫块时才建议启用更细行距/轮廓。
  (void)covered;
  (void)extra_segments;
}

double CoveragePlanner::estimateTime(const Tour & tour) const
{
  // 清扫/转场按 0.4m/s 估算；实际速度可在 0.3~0.5m/s 之间调整。
  const double v = std::max(0.1, 0.5 * (vehicle_.min_speed + vehicle_.max_speed));
  return tour.total_length / v;
}

CoveragePlannerResult CoveragePlanner::plan()
{
  CoveragePlannerResult result;
  result.config = cfg_;
  result.covered_mask = cv::Mat1b::zeros(grid_.height(), grid_.width());
  // 把覆盖掩码成员暴露给 buildTour 使用（避免大量参数传递）
  result_covered_ = result.covered_mask;

  buildIslands();
  result.island_count = static_cast<int>(islands_.size());

  int next_seg_id = 0;
  for (const auto & island : islands_) {
    std::vector<CleaningSegment> segs;

    auto contour = buildContourSegments(island);
    auto interior = buildInteriorLaneSegments(island);
    std::cout << "[CoveragePlanner] 分区 " << island.id << " (area=" << island.area
              << "m^2): 沿边段=" << contour.size()
              << ", 内部牛耕段=" << interior.size() << std::endl;

    segs.insert(segs.end(), contour.begin(), contour.end());
    segs.insert(segs.end(), interior.begin(), interior.end());
    if (segs.empty()) {continue;}

    for (auto & s : segs) {s.id = next_seg_id++;}
    result.segments.insert(result.segments.end(), segs.begin(), segs.end());

    auto legs = buildTours(island, segs);
    if (!legs.empty()) {++result.planned_island_count;}
    for (auto & tour : legs) {
      if (tour.samples.empty()) {continue;}
      tour.id = static_cast<int>(result.tours.size());
      if (tour.disconnected_start) {++result.disconnection_count;}
      result.total_path_length += tour.total_length;
      result.total_cleaning_length += tour.cleaning_length;
      result.total_transit_length += tour.transit_length;
      result.estimated_time_sec += estimateTime(tour);
      result.total_segment_count += static_cast<int>(tour.sequence.size());
      result.unreachable_segment_count += static_cast<int>(tour.unreachable_segments.size());
      result.tours.push_back(tour);
      ++result.leg_count;
    }
  }

  // 覆盖率统计
  const cv::Mat1b & target = grid_.targetMask();
  result.target_area = cv::countNonZero(target) * grid_.resolution() * grid_.resolution();
  cv::Mat1b both;
  cv::bitwise_and(target, result.covered_mask, both);
  result.covered_area = cv::countNonZero(both) * grid_.resolution() * grid_.resolution();
  result.coverage_ratio = result.target_area > 1e-9 ?
    result.covered_area / result.target_area : 0.0;
  result.executed_segment_count = result.total_segment_count;

  return result;
}

}  // namespace ocp
