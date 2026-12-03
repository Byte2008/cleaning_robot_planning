// =============================================================================
//  hybrid_astar.cpp
//  Hybrid A* 连接器实现。搜索状态是 (x, y, yaw)，运动基元是
//  前进/倒车 × 左转/直行/右转，曲率固定为 ±1/R 或 0。
//  这样搜索出的每一小段都满足最小转弯半径，不需要后处理平滑。
//  阅读顺序：plan() -> checkPrimitive() -> integrate()。
// =============================================================================

#include "ocp/hybrid_astar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>

namespace ocp
{
namespace
{
// 代价队列元素。priority_queue 默认大顶堆，这里用 greater 让小 f 先出队。
struct QueueItem
{
  double f;
  double g;
  uint64_t key;
  bool operator>(const QueueItem & o) const {return f > o.f;}
};
}  // namespace

// 最小转弯半径取“名义自行车模型”和“仿真后端限制”的较大值。
// 如果只取名义值，规划出的路径在 gz-sim8 里可能因为舵轮限位而无法执行。
HybridAStar::HybridAStar(const PlanningGrid & grid, const VehicleModel & vehicle,
  const HybridAStarConfig & cfg)
: grid_(grid), vehicle_(vehicle), cfg_(cfg)
{
  radius_ = std::max(vehicle_.planning_radius, vehicle_.kinematic_min_radius);
  curvature_ = 1.0 / radius_;
}

// 把 (ix, iy, iyaw) 三个离散索引拼成一个 64 位 key，用作哈希表键。
// 每个字段 21 位，位置范围 ±100 万格，足够覆盖本项目地图；
// 用位运算而不是字符串/结构体，是为了让 unordered_map 的哈希和比较足够快。
uint64_t HybridAStar::makeKey(int ix, int iy, int iyaw) const
{
  // 三个 21 位字段拼成一个 64 位 key。位置范围 ±100 万格，足够覆盖本项目地图。
  const uint64_t ux = static_cast<uint64_t>(ix + (1 << 20)) & 0x1FFFFF;
  const uint64_t uy = static_cast<uint64_t>(iy + (1 << 20)) & 0x1FFFFF;
  const uint64_t uyaw = static_cast<uint64_t>(iyaw) & 0x1FFFFF;
  return (ux << 42) | (uy << 21) | uyaw;
}

// 把连续航向映射到 [0, yaw_bins) 的离散索引。
// 先 normalizeAngle 到 (-pi, pi]，再四舍五入；最后处理负数取模，
// 保证 -pi 和 +pi 落在同一个 bin 附近，不会因为边界产生重复状态。
int HybridAStar::yawIndex(double yaw) const
{
  const double bin = 2.0 * kPi / static_cast<double>(cfg_.yaw_bins);
  int idx = static_cast<int>(std::lround(normalizeAngle(yaw) / bin));
  idx %= cfg_.yaw_bins;
  if (idx < 0) {idx += cfg_.yaw_bins;}
  return idx;
}

Pose2 HybridAStar::integrate(const Pose2 & p, double k, double ds)
{
  // 自行车模型：
  //   x(s) = x0 + ∫cos(yaw0 + k*s) ds
  //   y(s) = y0 + ∫sin(yaw0 + k*s) ds
  // 曲率 k=0 时退化为直线。
  if (std::fabs(k) < 1e-9) {
    return Pose2(p.x + ds * std::cos(p.yaw), p.y + ds * std::sin(p.yaw), p.yaw);
  }
  const double new_yaw = p.yaw + k * ds;
  const double x = p.x + (std::sin(new_yaw) - std::sin(p.yaw)) / k;
  const double y = p.y - (std::cos(new_yaw) - std::cos(p.yaw)) / k;
  return Pose2(x, y, normalizeAngle(new_yaw));
}

// 检查一个运动基元从 start 出发是否安全，并返回终点位姿。
// 关键：基元长度可能是 0.25m，但碰撞检查必须按约 0.1m 细分。
// 如果不细分，基元可能“跨过”一根细杆或墙角，导致搜索认为可行、
// 实际执行时却撞上。
bool HybridAStar::checkPrimitive(const Pose2 & start, double k, double ds,
  Pose2 & end) const
{
  // 把基元按约 0.1m 细分，逐点检查安全外廓。
  // 这样即使基元跨越 0.25m，也不会“跳过”一根细杆或墙角。
  const double len = std::fabs(ds);
  const int n = std::max(2, static_cast<int>(std::ceil(len / 0.10)));
  for (int i = 1; i <= n; ++i) {
    const double s = ds * static_cast<double>(i) / static_cast<double>(n);
    const Pose2 p = integrate(start, k, s);
    if (!grid_.poseSafe(p, vehicle_, cfg_.clearance_margin)) {
      return false;
    }
  }
  end = integrate(start, k, ds);
  return true;
}

double HybridAStar::heuristic(const Pose2 & a, const Pose2 & goal) const
{
  // 欧氏距离下界 + 航向差惩罚。
  // 航向惩罚不是严格可采纳的，但能让搜索更倾向朝目标方向展开，实际更快。
  const double d = (a.position() - goal.position()).norm();
  const double dyaw = std::fabs(angleDiff(a.yaw, goal.yaw));
  return d + 0.5 * dyaw;
}

// 主搜索循环。整体是标准 A* 框架，但有三个 Hybrid 化改动：
//   1) 状态离散化包含 yaw，同一个 (x,y) 可以对应多个 yaw；
//   2) 扩展用车辆运动基元，而不是栅格邻接；
//   3) 到达目标用 xy/yaw 容差收束，避免离散化导致永远到不了精确点。
bool HybridAStar::plan(const Pose2 & start, const Pose2 & goal,
  std::vector<Pose2> & path) const
{
  path.clear();
  last_expansions_ = 0;

  // 起终点本身必须安全，否则连接没有意义。
  // 起终点允许比运动基元更小的裕量：沿边清扫段本身贴着安全边界走，
  // 若这里要求 1cm，会导致合法的贴边清扫段无法作为连接端点。
  if (!grid_.poseSafe(start, vehicle_, cfg_.start_goal_margin) ||
    !grid_.poseSafe(goal, vehicle_, cfg_.start_goal_margin))
  {
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();

  // 起点离散化。注意：搜索状态用离散 key，但节点里保存的 pose 是连续值，
  // 这样回溯出的路径不会因为离散化而变成锯齿。
  const int sx = static_cast<int>(std::floor((start.x - grid_.origin().x) / cfg_.xy_resolution));
  const int sy = static_cast<int>(std::floor((start.y - grid_.origin().y) / cfg_.xy_resolution));
  const int syaw = yawIndex(start.yaw);
  const uint64_t start_key = makeKey(sx, sy, syaw);

  std::unordered_map<uint64_t, Node> nodes;
  std::unordered_map<uint64_t, double> best_g;
  std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> open;

  Node start_node;
  start_node.pose = start;
  start_node.g = 0.0;
  start_node.f = heuristic(start, goal);
  start_node.key = start_key;
  nodes[start_key] = start_node;
  best_g[start_key] = 0.0;
  open.push({start_node.f, 0.0, start_key});

  // 6 个运动基元：前进/倒车 × 左转/直行/右转。
  // 曲率固定为 ±1/R，保证生成的每一段都满足最小转弯半径；
  // 倒车 ds 为负，直接复用同一套积分和碰撞检查。
  struct Primitive
  {
    double curvature;
    double ds;
    bool reverse;
  };
  std::vector<Primitive> primitives;
  for (int rev = 0; rev < 2; ++rev) {
    const double ds = rev ? -cfg_.step_reverse : cfg_.step_forward;
    primitives.push_back({-curvature_, ds, rev != 0});
    primitives.push_back({0.0, ds, rev != 0});
    primitives.push_back({curvature_, ds, rev != 0});
  }

  uint64_t best_goal_key = 0;
  bool found = false;

  // 主循环：每次取 f 最小的节点扩展，直到到达目标容差、超时或超节点上限。
  while (!open.empty()) {
    if (++last_expansions_ > cfg_.max_expansions) {break;}
    const auto elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t0).count();
    if (elapsed > cfg_.max_plan_time_sec) {break;}

    const QueueItem item = open.top();
    open.pop();

    auto it = nodes.find(item.key);
    if (it == nodes.end()) {continue;}
    const Node cur = it->second;
    // 过期条目
    if (item.g > cur.g + 1e-9) {continue;}

    // 到达目标附近即认为成功
    const double dxy = (cur.pose.position() - goal.position()).norm();
    const double dyaw = std::fabs(angleDiff(cur.pose.yaw, goal.yaw));
    if (dxy <= cfg_.goal_xy_tolerance && dyaw <= cfg_.goal_yaw_tolerance) {
      best_goal_key = cur.key;
      found = true;
      break;
    }

    for (const auto & prim : primitives) {
      Pose2 end;
      if (!checkPrimitive(cur.pose, prim.curvature, prim.ds, end)) {continue;}

      const int ix = static_cast<int>(std::floor((end.x - grid_.origin().x) / cfg_.xy_resolution));
      const int iy = static_cast<int>(std::floor((end.y - grid_.origin().y) / cfg_.xy_resolution));
      const int iyaw = yawIndex(end.yaw);
      const uint64_t key = makeKey(ix, iy, iyaw);

      // 代价：行驶距离 × （倒车惩罚）+ 打方向盘惩罚
      double step_cost = std::fabs(prim.ds);
      if (prim.reverse) {step_cost *= cfg_.reverse_cost_factor;}
      step_cost += cfg_.steer_cost * std::fabs(prim.curvature) * std::fabs(prim.ds);
      const double new_g = cur.g + step_cost;

      auto bg = best_g.find(key);
      if (bg != best_g.end() && new_g >= bg->second - 1e-9) {continue;}
      best_g[key] = new_g;

      Node nd;
      nd.pose = end;
      nd.g = new_g;
      nd.f = new_g + heuristic(end, goal);
      nd.parent_key = cur.key;
      nd.has_parent = true;
      nd.key = key;
      nd.steer = prim.curvature;
      nd.reverse = prim.reverse;
      nodes[key] = nd;
      open.push({nd.f, new_g, key});
    }
  }

  if (!found) {
    return false;
  }

  // 回溯。从目标 key 沿 parent_key 一路走回起点；raw 里保存的是连续 pose，
  // 不是离散 key，所以最终路径不会出现栅格台阶。
  std::vector<Pose2> raw;
  uint64_t key = best_goal_key;
  while (true) {
    auto it = nodes.find(key);
    if (it == nodes.end()) {break;}
    raw.push_back(it->second.pose);
    if (!it->second.has_parent) {break;}
    key = it->second.parent_key;
  }
  std::reverse(raw.begin(), raw.end());
  raw.front() = start;

  // 尝试把最后一个离散点平滑接到精确目标点。
  // 若直线连接安全则补上，避免清洗段起点与连接器终点出现小跳变。
  if ((raw.back().position() - goal.position()).norm() > 1e-6) {
    bool direct_ok = true;
    const int n = 12;
    for (int i = 1; i <= n; ++i) {
      const double t = static_cast<double>(i) / n;
      const Pose2 p = interpolatePose(raw.back(), goal, t);
      if (!grid_.poseSafe(p, vehicle_, cfg_.clearance_margin)) {
        direct_ok = false;
        break;
      }
    }
    if (direct_ok) {
      raw.push_back(goal);
    }
  }

  path = resamplePath(raw, 0.10);
  return !path.empty();
}

// 把离散路径按弧长重采样成固定间隔（默认 0.1m）的连续位姿。
// 这样下游统计、可视化和 ROS 发布都面对统一采样密度，不需要关心
// Hybrid A* 内部基元长度（前进 0.25m / 倒车 0.20m）。
std::vector<Pose2> HybridAStar::resamplePath(const std::vector<Pose2> & raw,
  double step) const
{
  // 按弧长对位姿序列重采样，便于统一统计和可视化。
  if (raw.size() < 2) {return raw;}
  std::vector<Pose2> out;
  out.push_back(raw.front());
  double carry = 0.0;
  for (size_t i = 0; i + 1 < raw.size(); ++i) {
    const double seg = (raw[i + 1].position() - raw[i].position()).norm();
    if (seg < 1e-9) {continue;}
    double s = step - carry;
    while (s <= seg + 1e-9) {
      const double t = s / seg;
      out.push_back(interpolatePose(raw[i], raw[i + 1], t));
      s += step;
    }
    carry = seg - (s - step);
    if (carry < 0.0) {carry = 0.0;}
  }
  if ((out.back().position() - raw.back().position()).norm() > 1e-6) {
    out.push_back(raw.back());
  }
  return out;
}

}  // namespace ocp
