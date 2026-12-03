#pragma once

// =============================================================================
//  geometry.hpp
//  基础平面几何工具。
//
//  为什么单独拆出来：
//    - 路径规划里反复用到点、线段、多边形、位姿、夹角、重采样等操作；
//    - 把纯几何逻辑与 ROS / OpenCV / 栅格地图解耦，方便单元测试和复用；
//    - 所有坐标统一使用地图世界坐标（米），角度统一使用弧度，逆时针为正。
// =============================================================================

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace ocp
{

// 圆周率。这里手动定义，避免依赖 M_PI 在不同标准库下的可见性问题。
constexpr double kPi = 3.14159265358979323846;
// 浮点比较/除零保护使用的小量。
constexpr double kEps = 1e-9;

// -----------------------------------------------------------------------------
// 二维向量（同时当点使用）
// -----------------------------------------------------------------------------
struct Vec2
{
  double x = 0.0;
  double y = 0.0;

  Vec2() = default;
  Vec2(double x_, double y_) : x(x_), y(y_) {}

  Vec2 operator+(const Vec2 & o) const {return {x + o.x, y + o.y};}
  Vec2 operator-(const Vec2 & o) const {return {x - o.x, y - o.y};}
  Vec2 operator*(double s) const {return {x * s, y * s};}
  Vec2 operator/(double s) const {return {x / s, y / s};}
  Vec2 & operator+=(const Vec2 & o) {x += o.x; y += o.y; return *this;}
  Vec2 & operator-=(const Vec2 & o) {x -= o.x; y -= o.y; return *this;}

  // 点积、叉积、模长、单位化
  double dot(const Vec2 & o) const {return x * o.x + y * o.y;}
  double cross(const Vec2 & o) const {return x * o.y - y * o.x;}
  double norm() const {return std::hypot(x, y);}
  double normSq() const {return x * x + y * y;}
  Vec2 normalized() const
  {
    const double n = norm();
    return n < kEps ? Vec2(1.0, 0.0) : Vec2(x / n, y / n);
  }
  // 逆时针旋转 90°，得到左法向量
  Vec2 leftPerp() const {return {-y, x};}
  double angle() const {return std::atan2(y, x);}
};

// -----------------------------------------------------------------------------
// 平面位姿：位置 + 航向角
// -----------------------------------------------------------------------------
struct Pose2
{
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;

  Pose2() = default;
  Pose2(double x_, double y_, double yaw_) : x(x_), y(y_), yaw(yaw_) {}
  Vec2 position() const {return {x, y};}
  Vec2 direction() const {return {std::cos(yaw), std::sin(yaw)};}
  Vec2 leftNormal() const {return {-std::sin(yaw), std::cos(yaw)};}
};

// 一条折线（有序点列）
using Polyline = std::vector<Vec2>;

// 多边形（首尾不重复），约定内部点由 pointInPolygon 判断，顶点顺序可顺可逆。
struct Polygon
{
  std::vector<Vec2> pts;

  bool empty() const {return pts.size() < 3;}
  size_t size() const {return pts.size();}
  double signedArea() const;
  double area() const {return std::fabs(signedArea());}
  double perimeter() const;
  bool contains(const Vec2 & p) const;
  double distanceToBoundary(const Vec2 & p) const;
  void boundingBox(Vec2 & lo, Vec2 & hi) const;
};

// -----------------------------------------------------------------------------
// 角度工具
// -----------------------------------------------------------------------------
// 把角度归一化到 (-pi, pi]
double normalizeAngle(double a);
// 两个角度之间的最小差值（带符号，范围 (-pi, pi]）
double angleDiff(double a, double b);

// -----------------------------------------------------------------------------
// 点/线段/多边形几何
// -----------------------------------------------------------------------------
double pointSegmentDistance(const Vec2 & p, const Vec2 & a, const Vec2 & b);
double pointPolylineDistance(const Vec2 & p, const Polyline & line);
// 点是否在线段上（容差 tol）
bool pointOnSegment(const Vec2 & p, const Vec2 & a, const Vec2 & b, double tol = 1e-6);
// 两条线段是否严格相交（用于多边形自交检测）
bool segmentsIntersect(const Vec2 & a, const Vec2 & b, const Vec2 & c, const Vec2 & d);

// 射线法判断点是否在多边形内部；边界上的点按“内部”处理，避免规划时把边界丢空。
bool pointInPolygon(const Vec2 & p, const std::vector<Vec2> & poly);
// 多边形边界到点的最近距离
double distanceToPolygonBoundary(const Vec2 & p, const std::vector<Vec2> & poly);
// 两个多边形边界的最近距离（粗略但足够做可视化/统计）
double polygonBoundaryDistance(const std::vector<Vec2> & a, const std::vector<Vec2> & b);

// 多边形面积（鞋带公式，带符号，逆时针为正）
double polygonSignedArea(const std::vector<Vec2> & poly);

// 凸包（Andrew monotone chain），返回逆时针顶点序列，不重复首点
std::vector<Vec2> convexHull(std::vector<Vec2> pts);

// 对折线按固定弧长重采样，返回点列（包含首尾）
Polyline resamplePolyline(const Polyline & line, double step);

// 计算折线总长度
double polylineLength(const Polyline & line);

// 把折线转成带航向的位姿序列：每个点的航向取相邻线段的平均方向
std::vector<Pose2> polylineToPoses(const Polyline & line);

// 位姿插值（用于把规划结果统一重采样为 0.1m 等间隔）
Pose2 interpolatePose(const Pose2 & a, const Pose2 & b, double t);

// 把局部坐标点按位姿变换到世界坐标：world = R(yaw) * local + translation
Vec2 transformPoint(const Pose2 & pose, const Vec2 & local);

}  // namespace ocp
