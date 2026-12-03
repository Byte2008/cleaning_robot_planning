#include "ocp/io_utils.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace ocp
{
namespace
{

bool samePoint(const Vec2 & a, const Vec2 & b)
{
  return std::abs(a.x - b.x) <= kEps && std::abs(a.y - b.y) <= kEps;
}

bool sameCycle(const std::vector<Vec2> & a, const std::vector<Vec2> & b)
{
  if (a.size() != b.size()) {return false;}
  bool forward = true;
  bool backward = true;
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (!samePoint(a[i], b[i])) {forward = false;}
    // 反向环：两个序列都从同一点出发，所以是 b[(n-i)%n]，而不是 b[n-1-i]。
    if (!samePoint(a[i], b[(n - i) % n])) {backward = false;}
  }
  return forward || backward;
}

double segmentCross(const Vec2 & o, const Vec2 & a, const Vec2 & b)
{
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

bool pointInSegmentBounds(const Vec2 & a, const Vec2 & b, const Vec2 & p)
{
  return p.x >= std::min(a.x, b.x) - kEps && p.x <= std::max(a.x, b.x) + kEps &&
         p.y >= std::min(a.y, b.y) - kEps && p.y <= std::max(a.y, b.y) + kEps;
}

bool edgesIntersect(const Vec2 & a, const Vec2 & b, const Vec2 & c, const Vec2 & d)
{
  const double d1 = segmentCross(c, d, a);
  const double d2 = segmentCross(c, d, b);
  const double d3 = segmentCross(a, b, c);
  const double d4 = segmentCross(a, b, d);

  const bool proper =
    ((d1 > kEps && d2 < -kEps) || (d1 < -kEps && d2 > kEps)) &&
    ((d3 > kEps && d4 < -kEps) || (d3 < -kEps && d4 > kEps));
  if (proper) {return true;}

  if (std::abs(d1) <= kEps && pointInSegmentBounds(c, d, a)) {return true;}
  if (std::abs(d2) <= kEps && pointInSegmentBounds(c, d, b)) {return true;}
  if (std::abs(d3) <= kEps && pointInSegmentBounds(a, b, c)) {return true;}
  if (std::abs(d4) <= kEps && pointInSegmentBounds(a, b, d)) {return true;}
  return false;
}

// 只检查“简单多边形”：非相邻边不能相交。
bool isSimplePolygon(const std::vector<Vec2> & poly)
{
  const int n = static_cast<int>(poly.size());
  for (int i = 0; i < n; ++i) {
    const int i_next = (i + 1) % n;
    for (int j = i + 1; j < n; ++j) {
      const int j_next = (j + 1) % n;
      if (j == i || j_next == i || i_next == j) {continue;}
      if (edgesIntersect(poly[i], poly[i_next], poly[j], poly[j_next])) {
        return false;
      }
    }
  }
  return true;
}

double signedArea(const std::vector<Vec2> & poly)
{
  double area = 0.0;
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const Vec2 & a = poly[i];
    const Vec2 & b = poly[(i + 1) % poly.size()];
    area += a.x * b.y - b.x * a.y;
  }
  return 0.5 * area;
}

// n 较小时穷举所有排列，得到最小周长的简单多边形；固定第 0 个点消除旋转对称。
std::vector<Vec2> exactTspOrder(const std::vector<Vec2> & poly)
{
  const int n = static_cast<int>(poly.size());
  std::vector<int> perm(static_cast<std::size_t>(n - 1));
  std::iota(perm.begin(), perm.end(), 1);

  double best = std::numeric_limits<double>::infinity();
  std::vector<int> best_perm;
  do {
    double len = (poly[perm.front()] - poly[0]).norm();
    for (std::size_t i = 0; i + 1 < perm.size(); ++i) {
      len += (poly[perm[i + 1]] - poly[perm[i]]).norm();
    }
    len += (poly[0] - poly[perm.back()]).norm();
    if (len < best) {
      best = len;
      best_perm = perm;
    }
  } while (std::next_permutation(perm.begin(), perm.end()));

  std::vector<Vec2> out;
  out.reserve(poly.size());
  out.push_back(poly[0]);
  for (int idx : best_perm) {out.push_back(poly[idx]);}
  return out;
}

// n 较大时的近似：最近邻 + 2-opt。
std::vector<Vec2> heuristicTspOrder(const std::vector<Vec2> & poly)
{
  const int n = static_cast<int>(poly.size());
  std::vector<int> order{0};
  std::vector<bool> used(static_cast<std::size_t>(n), false);
  used[0] = true;
  for (int k = 1; k < n; ++k) {
    const int last = order.back();
    int best = -1;
    double best_dist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
      if (used[i]) {continue;}
      const double d = (poly[i] - poly[last]).norm();
      if (d < best_dist) {
        best_dist = d;
        best = i;
      }
    }
    order.push_back(best);
    used[best] = true;
  }

  bool improved = true;
  int guard = 0;
  while (improved && guard++ < 100) {
    improved = false;
    for (int i = 0; i < n - 1; ++i) {
      for (int j = i + 2; j < n; ++j) {
        if (i == 0 && j == n - 1) {continue;}
        const int a = order[i];
        const int b = order[i + 1];
        const int c = order[j];
        const int d = order[(j + 1) % n];
        const double before = (poly[b] - poly[a]).norm() + (poly[d] - poly[c]).norm();
        const double after = (poly[c] - poly[a]).norm() + (poly[d] - poly[b]).norm();
        if (after + kEps < before) {
          std::reverse(order.begin() + i + 1, order.begin() + j + 1);
          improved = true;
        }
      }
    }
  }

  std::vector<Vec2> out;
  out.reserve(poly.size());
  for (int idx : order) {out.push_back(poly[idx]);}
  return out;
}

// 去重 + 必要时重排 + 统一逆时针。
// 为什么需要重排：栅格化 fillPoly 对自交/乱序顶点会得到错误区域；
// 小规模（<=10）用穷举最小周长，大规模用最近邻 + 2-opt 近似。
std::vector<Vec2> normalizePolygonOrder(std::vector<Vec2> poly, bool always_reorder)
{
  std::vector<Vec2> unique;
  unique.reserve(poly.size());
  for (const auto & p : poly) {
    bool duplicate = false;
    for (const auto & q : unique) {
      if (samePoint(p, q)) {duplicate = true; break;}
    }
    if (!duplicate) {unique.push_back(p);}
  }
  poly.swap(unique);
  if (poly.size() < 3) {return poly;}

  if (always_reorder || !isSimplePolygon(poly)) {
    const std::vector<Vec2> original = poly;
    poly = poly.size() <= 10 ? exactTspOrder(poly) : heuristicTspOrder(poly);
    if (!sameCycle(poly, original)) {
      std::cout << "[io] 多边形顶点顺序异常，已按最小周长重排 (n="
                << poly.size() << ", first=(" << poly.front().x << ", "
                << poly.front().y << "))" << std::endl;
    }
  }

  if (signedArea(poly) < 0.0) {std::reverse(poly.begin(), poly.end());}
  return poly;
}

}  // namespace

bool ensureDirectory(const std::string & path)
{
  if (path.empty()) {return false;}
  std::error_code ec;
  if (std::filesystem::exists(path, ec)) {return std::filesystem::is_directory(path, ec);}
  return std::filesystem::create_directories(path, ec) && !ec;
}

std::string joinPath(const std::string & a, const std::string & b)
{
  if (a.empty()) {return b;}
  if (b.empty()) {return a;}
  const char last = a.back();
  if (last == '/' || last == '\\') {return a + b;}
  return a + "/" + b;
}

// 读取作业区 JSON。顶点顺序可能来自人工编辑，可能无序或自交，
// 因此统一走 normalizePolygonOrder 做去重/重排/逆时针化。
std::vector<Vec2> loadWorkArea(const std::string & path)
{
  std::ifstream ifs(path);
  if (!ifs) {throw std::runtime_error("无法打开作业区文件: " + path);}
  nlohmann::json j;
  ifs >> j;
  if (!j.contains("points") || !j["points"].is_array()) {
    throw std::runtime_error("work_area.json 缺少 points 数组");
  }
  std::vector<Vec2> pts;
  for (const auto & p : j["points"]) {
    pts.emplace_back(p.at("x").get<double>(), p.at("y").get<double>());
  }
  if (pts.size() < 3) {throw std::runtime_error("作业区点数少于 3");}
  return normalizePolygonOrder(std::move(pts), false);
}

// 读取禁区 JSON（数组的数组）。每个多边形至少 3 点；
// always_reorder=true 表示即使看起来简单，也按最小周长重排，
// 因为禁区多边形通常是人工从图纸抄录的，顶点顺序经常不可靠。
std::vector<std::vector<Vec2>> loadProhibitAreas(const std::string & path)
{
  std::ifstream ifs(path);
  if (!ifs) {throw std::runtime_error("无法打开禁区文件: " + path);}
  nlohmann::json j;
  ifs >> j;
  if (!j.is_array()) {throw std::runtime_error("prohibit_area.json 应为数组");}
  std::vector<std::vector<Vec2>> polys;
  for (const auto & poly_json : j) {
    std::vector<Vec2> poly;
    for (const auto & p : poly_json) {
      poly.emplace_back(p.at("x").get<double>(), p.at("y").get<double>());
    }
    if (poly.size() >= 3) {
      polys.push_back(normalizePolygonOrder(std::move(poly), true));
    }
  }
  return polys;
}

}  // namespace ocp
