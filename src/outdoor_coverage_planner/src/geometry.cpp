#include "ocp/geometry.hpp"

#include <algorithm>
#include <cstddef>

namespace ocp
{

// -----------------------------------------------------------------------------
// Polygon
// -----------------------------------------------------------------------------
double Polygon::signedArea() const {return polygonSignedArea(pts);}

double Polygon::perimeter() const
{
  if (pts.size() < 2) {return 0.0;}
  double len = 0.0;
  for (size_t i = 0; i < pts.size(); ++i) {
    len += (pts[(i + 1) % pts.size()] - pts[i]).norm();
  }
  return len;
}

bool Polygon::contains(const Vec2 & p) const {return pointInPolygon(p, pts);}

double Polygon::distanceToBoundary(const Vec2 & p) const
{
  return distanceToPolygonBoundary(p, pts);
}

void Polygon::boundingBox(Vec2 & lo, Vec2 & hi) const
{
  lo = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  hi = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (const auto & p : pts) {
    lo.x = std::min(lo.x, p.x);
    lo.y = std::min(lo.y, p.y);
    hi.x = std::max(hi.x, p.x);
    hi.y = std::max(hi.y, p.y);
  }
}

// -----------------------------------------------------------------------------
// 角度工具
// -----------------------------------------------------------------------------
double normalizeAngle(double a)
{
  // 用 fmod 把角度压到 (-pi, pi]。相比 while 循环，数值更稳定。
  a = std::fmod(a + kPi, 2.0 * kPi);
  if (a <= 0.0) {a += 2.0 * kPi;}
  return a - kPi;
}

double angleDiff(double a, double b)
{
  return normalizeAngle(a - b);
}

// -----------------------------------------------------------------------------
// 点/线段距离
// -----------------------------------------------------------------------------
double pointSegmentDistance(const Vec2 & p, const Vec2 & a, const Vec2 & b)
{
  const Vec2 ab = b - a;
  const double len2 = ab.normSq();
  if (len2 < kEps) {return (p - a).norm();}
  // 投影参数 t 截断到 [0,1]，即点在线段上的最近点
  double t = (p - a).dot(ab) / len2;
  t = std::max(0.0, std::min(1.0, t));
  return (p - (a + ab * t)).norm();
}

double pointPolylineDistance(const Vec2 & p, const Polyline & line)
{
  if (line.empty()) {return std::numeric_limits<double>::infinity();}
  if (line.size() == 1) {return (p - line.front()).norm();}
  double best = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    best = std::min(best, pointSegmentDistance(p, line[i], line[i + 1]));
  }
  return best;
}

bool pointOnSegment(const Vec2 & p, const Vec2 & a, const Vec2 & b, double tol)
{
  return pointSegmentDistance(p, a, b) <= tol;
}

// 叉积符号判断 + 跨立实验。共线情况这里不需要严格处理，因为只用于粗略自交检测。
bool segmentsIntersect(const Vec2 & a, const Vec2 & b, const Vec2 & c, const Vec2 & d)
{
  const auto cross = [](const Vec2 & o, const Vec2 & p, const Vec2 & q) {
      return (p - o).cross(q - o);
    };
  const double d1 = cross(c, d, a);
  const double d2 = cross(c, d, b);
  const double d3 = cross(a, b, c);
  const double d4 = cross(a, b, d);
  return ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0));
}

// -----------------------------------------------------------------------------
// 点在多边形内：射线法
// -----------------------------------------------------------------------------
bool pointInPolygon(const Vec2 & p, const std::vector<Vec2> & poly)
{
  if (poly.size() < 3) {return false;}

  // 先判断是否落在边界上。边界点算内部，避免栅格化时出现一条缝。
  for (size_t i = 0; i < poly.size(); ++i) {
    if (pointOnSegment(p, poly[i], poly[(i + 1) % poly.size()], 1e-7)) {
      return true;
    }
  }

  bool inside = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const Vec2 & pi = poly[i];
    const Vec2 & pj = poly[j];
    // 只有射线真正跨过边时才翻转状态
    if (((pi.y > p.y) != (pj.y > p.y)) &&
      (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + kEps) + pi.x))
    {
      inside = !inside;
    }
  }
  return inside;
}

double distanceToPolygonBoundary(const Vec2 & p, const std::vector<Vec2> & poly)
{
  if (poly.empty()) {return std::numeric_limits<double>::infinity();}
  if (poly.size() == 1) {return (p - poly.front()).norm();}
  double best = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < poly.size(); ++i) {
    best = std::min(best, pointSegmentDistance(p, poly[i], poly[(i + 1) % poly.size()]));
  }
  return best;
}

double polygonBoundaryDistance(const std::vector<Vec2> & a, const std::vector<Vec2> & b)
{
  if (a.empty() || b.empty()) {return std::numeric_limits<double>::infinity();}
  double best = std::numeric_limits<double>::infinity();
  for (const auto & p : a) {
    best = std::min(best, distanceToPolygonBoundary(p, b));
  }
  for (const auto & p : b) {
    best = std::min(best, distanceToPolygonBoundary(p, a));
  }
  return best;
}

// -----------------------------------------------------------------------------
// 多边形面积：鞋带公式
// -----------------------------------------------------------------------------
double polygonSignedArea(const std::vector<Vec2> & poly)
{
  if (poly.size() < 3) {return 0.0;}
  double s = 0.0;
  for (size_t i = 0; i < poly.size(); ++i) {
    const Vec2 & a = poly[i];
    const Vec2 & b = poly[(i + 1) % poly.size()];
    s += a.x * b.y - b.x * a.y;
  }
  return 0.5 * s;
}

// -----------------------------------------------------------------------------
// 凸包：Andrew monotone chain
// -----------------------------------------------------------------------------
std::vector<Vec2> convexHull(std::vector<Vec2> pts)
{
  if (pts.size() <= 2) {return pts;}
  std::sort(pts.begin(), pts.end(), [](const Vec2 & a, const Vec2 & b) {
      return a.x < b.x || (std::fabs(a.x - b.x) < kEps && a.y < b.y);
    });
  // 去重
  pts.erase(std::unique(pts.begin(), pts.end(), [](const Vec2 & a, const Vec2 & b) {
      return std::fabs(a.x - b.x) < kEps && std::fabs(a.y - b.y) < kEps;
    }), pts.end());
  if (pts.size() <= 2) {return pts;}

  std::vector<Vec2> hull(2 * pts.size());
  size_t k = 0;
  // 下凸包
  for (size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && (hull[k - 1] - hull[k - 2]).cross(pts[i] - hull[k - 2]) <= 0.0) {--k;}
    hull[k++] = pts[i];
  }
  // 上凸包
  const size_t lower = k + 1;
  for (size_t i = pts.size() - 1; i-- > 0;) {
    while (k >= lower && (hull[k - 1] - hull[k - 2]).cross(pts[i] - hull[k - 2]) <= 0.0) {--k;}
    hull[k++] = pts[i];
  }
  hull.resize(k - 1);  // 去掉重复的起点
  return hull;
}

// -----------------------------------------------------------------------------
// 折线工具
// -----------------------------------------------------------------------------
double polylineLength(const Polyline & line)
{
  double len = 0.0;
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    len += (line[i + 1] - line[i]).norm();
  }
  return len;
}

Polyline resamplePolyline(const Polyline & line, double step)
{
  if (line.empty()) {return {};}
  if (line.size() == 1 || step <= kEps) {return line;}

  Polyline out;
  out.push_back(line.front());
  double carry = 0.0;  // 距离上一个已输出点走过的弧长
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    const Vec2 a = line[i];
    const Vec2 b = line[i + 1];
    const Vec2 d = b - a;
    const double seg_len = d.norm();
    if (seg_len < kEps) {continue;}

    double s = step - carry;
    while (s <= seg_len + kEps) {
      out.push_back(a + d * (s / seg_len));
      s += step;
    }
    carry = seg_len - (s - step);
    if (carry < 0.0) {carry = 0.0;}
  }
  // 保证终点被包含（避免最后一段被截掉）
  if ((out.back() - line.back()).norm() > 1e-6) {
    out.push_back(line.back());
  }
  return out;
}

std::vector<Pose2> polylineToPoses(const Polyline & line)
{
  std::vector<Pose2> poses;
  if (line.empty()) {return poses;}
  if (line.size() == 1) {
    poses.emplace_back(line[0].x, line[0].y, 0.0);
    return poses;
  }
  for (size_t i = 0; i < line.size(); ++i) {
    Vec2 dir;
    if (i == 0) {
      dir = line[1] - line[0];
    } else if (i + 1 == line.size()) {
      dir = line[i] - line[i - 1];
    } else {
      // 顶点处用前后线段的平均方向，让航向连续
      dir = (line[i + 1] - line[i]).normalized() + (line[i] - line[i - 1]).normalized();
    }
    poses.emplace_back(line[i].x, line[i].y, dir.normalized().angle());
  }
  return poses;
}

Pose2 interpolatePose(const Pose2 & a, const Pose2 & b, double t)
{
  t = std::max(0.0, std::min(1.0, t));
  return Pose2(
    a.x + (b.x - a.x) * t,
    a.y + (b.y - a.y) * t,
    normalizeAngle(a.yaw + angleDiff(b.yaw, a.yaw) * t));
}

Vec2 transformPoint(const Pose2 & pose, const Vec2 & local)
{
  const double c = std::cos(pose.yaw);
  const double s = std::sin(pose.yaw);
  return {pose.x + c * local.x - s * local.y,
    pose.y + s * local.x + c * local.y};
}

}  // namespace ocp
