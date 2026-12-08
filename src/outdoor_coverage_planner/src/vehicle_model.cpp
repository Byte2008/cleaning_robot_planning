#include "ocp/vehicle_model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace ocp
{
  //匿名命名空间（unnamed namespace）。它相当于现代 C++ 版的 static：里面的函数只有内部链接，仅在本翻译单元（这个 .cpp）可见。
  // 好处是 getDouble 这种通用名字不会和其他 .cpp 里的同名函数发生链接冲突，也不会暴露到符号表中。
namespace
{
// const nlohmann::json &：json 对象可能很大，用 const 引用避免拷贝，同时保证函数不修改它。
//字段名的 C 字符串。选它是因为下面要和字符串字面量拼接；调用处传的都是字面量（如 "wheelbase_m"），不需要 std::string 的构造开销。
//函数本身不检查 nullptr，调用方需保证传入有效字符串。
double getDouble(const nlohmann::json & j, const char * key)
{
  //contains() 是 nlohmann::json 提供的成员检查：对象里有这个 key 才返回 true。对非对象类型（数组、标量）它返回 false 而不抛异常，
  //所以这里同时承担了"顶层不是对象"的防护。
  if (!j.contains(key)) {
    throw std::runtime_error(std::string("vehicle_model 缺少字段: ") + key);
  }
  //at(key) 按下标取值的引用；contains 已确认存在，所以这里不会再抛 out_of_range。 get<double>() 做显式类型转换：
  //JSON 数字（整数或浮点）都能转 double；如果字段是字符串 "0.5"，会抛 type_error 而不是静默转换——这也是"安全读取"的另一层含义。
  return j.at(key).get<double>();
}
}  // namespace

// 从 JSON 读取车辆模型。所有尺寸都以 base_link 为参考系；
// 读取完成后立即预计算碰撞采样点，因为规划器会反复使用同一个模型，
// 把采样放在构造阶段可以避免每个位姿重复生成。
VehicleModel VehicleModel::fromJsonFile(const std::string & path)
{
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("无法打开车辆模型文件: " + path);
  }
  nlohmann::json j;
  ifs >> j;

  VehicleModel m;
  m.model_id = j.value("vehicle_model_id", std::string("unknown"));

  m.wheelbase = getDouble(j, "wheelbase_m");
  m.rear_to_base_offset = getDouble(j, "rear_to_base_offset_m");
  m.vehicle_length = getDouble(j, "vehicle_length_m");
  m.vehicle_width = getDouble(j, "vehicle_width_m");
  m.vehicle_height = getDouble(j, "vehicle_height_m");
  m.safety_distance = getDouble(j, "safety_distance_m");
  m.sweep_width = getDouble(j, "sweep_width_m");
  m.nominal_cleaning_width = getDouble(j, "nominal_cleaning_width_m");
  m.overlap = getDouble(j, "overlap_m");
  m.lane_pitch = getDouble(j, "lane_pitch_m");
  m.max_steering_deg = j.value("max_steering_deg", 75.0);
  m.min_speed = j.value("minimum_speed_m_s", 0.3);
  m.max_speed = j.value("maximum_speed_m_s", 0.5);
  m.reverse_speed = 0.3;  // 资料文字给出，JSON 中没有

  m.kinematic_min_radius = j.value("kinematic_minimum_turning_radius_m", 0.21406460983322392);
  m.gz_sim_min_radius = j.value("gz_sim8_minimum_turning_radius_m", 0.8270821405296154);
  m.planning_radius = std::max(m.kinematic_min_radius, m.gz_sim_min_radius);
  // JSON 中也有 minimum_turning_radius_m，做一次交叉校验（不作为主值）
  const double json_min_radius = j.value("minimum_turning_radius_m", m.planning_radius);
  if (std::fabs(json_min_radius - m.planning_radius) > 1e-6) {
    throw std::runtime_error(
            "vehicle_model 的 minimum_turning_radius_m 与 max(kinematic, gz_sim8) 不一致");
  }

  // 刷盘
  if (!j.contains("brushes") || !j["brushes"].is_array()) {
    throw std::runtime_error("vehicle_model 缺少 brushes 数组");
  }
  for (const auto & b : j["brushes"]) {
    Brush brush;
    brush.name = b.value("name", std::string("brush"));
    brush.center_x = getDouble(b, "center_x_m");
    brush.center_y = getDouble(b, "center_y_m");
    brush.radius = getDouble(b, "radius_m");
    m.brushes.push_back(brush);
  }
  if (m.brushes.size() != 2) {
    throw std::runtime_error("当前模型要求恰好两个前刷");
  }
  m.brush_center_distance = std::fabs(m.brushes[0].center_y - m.brushes[1].center_y);
  m.dual_brush_gap = m.brush_center_distance - 2.0 * m.brushes[0].radius;

  // 外廓：JSON 数组是 [[x,y], ...]
  const auto readPolygon = [](const nlohmann::json & arr) {
      std::vector<Vec2> poly;
      for (const auto & p : arr) {
        poly.emplace_back(p.at(0).get<double>(), p.at(1).get<double>());
      }
      return poly;
    };
  if (!j.contains("physical_footprint_base_link_m") ||
    !j.contains("safety_footprint_base_link_m"))
  {
    throw std::runtime_error("vehicle_model 缺少 footprint 字段");
  }
  m.physical_footprint = readPolygon(j.at("physical_footprint_base_link_m"));
  m.safety_footprint = readPolygon(j.at("safety_footprint_base_link_m"));

  // 预计算碰撞采样，规划器会反复使用
  m.buildCollisionSamples(0.12);
  return m;
}

// 预计算安全外廓的碰撞采样点（base_link 坐标系）。
// 为什么既做内部网格采样又做边界加密：
//   只检查边界时，一棵很小的树/杆子可能整个落在足迹内部，而边界采样点
//   到它的距离都大于 0，会漏检；内部网格能覆盖这种“完全在体内”的障碍。
// 边界加密则保证凸包边缘不会出现大于 step 的空隙。
void VehicleModel::buildCollisionSamples(double step)
{
  step = std::max(0.05, step);
  safety_hull = convexHull(safety_footprint);
  safety_samples.clear();
  if (safety_hull.size() < 3) {return;}

  Vec2 lo, hi;
  Polygon hull;
  hull.pts = safety_hull;
  hull.boundingBox(lo, hi);

  // 1) 内部网格采样：不能只检查边界，否则很小的树/杆子可能整个落在足迹内部
  //    而边界采样点距离它都大于 0，导致漏检。
  for (double y = lo.y; y <= hi.y + kEps; y += step) {
    for (double x = lo.x; x <= hi.x + kEps; x += step) {
      const Vec2 p(x, y);
      if (hull.contains(p)) {safety_samples.push_back(p);}
    }
  }
  // 2) 边界加密采样：保证凸包边缘不会出现大于 step 的空隙
  for (size_t i = 0; i < safety_hull.size(); ++i) {
    const Vec2 a = safety_hull[i];
    const Vec2 b = safety_hull[(i + 1) % safety_hull.size()];
    const double len = (b - a).norm();
    const int n = std::max(1, static_cast<int>(std::ceil(len / step)));
    for (int k = 0; k < n; ++k) {
      safety_samples.push_back(a + (b - a) * (static_cast<double>(k) / n));
    }
  }
}

// 双前刷最外侧到 base_link 中线的横向半宽 = max(|center_y| + radius)。
// 这个值用于 centerSeed 阈值和扫幅矩形宽度；两个刷盘之间的间隙按用户要求
// 整体计入覆盖，所以不做“内缘”修正。
double VehicleModel::brushHalfWidth() const
{
  // 双刷左右对称：|center_y| + radius
  double half = 0.0;
  for (const auto & b : brushes) {
    half = std::max(half, std::fabs(b.center_y) + b.radius);
  }
  return half;
}

// 刷盘前沿相对 base_link 的最远纵向距离 = max(center_x + radius)。
// 覆盖带从 base_link 向前延伸到这里。
double VehicleModel::brushFrontOffset() const
{
  double off = 0.0;
  for (const auto & b : brushes) {
    off = std::max(off, b.center_x + b.radius);
  }
  return off;
}

// 刷盘后沿相对 base_link 的最近纵向距离 = min(center_x - radius)。
// 覆盖带的起点需要从这里开始，否则会漏掉刷盘后半部分扫过的区域。
double VehicleModel::brushRearOffset() const
{
  double off = std::numeric_limits<double>::infinity();
  for (const auto & b : brushes) {
    off = std::min(off, b.center_x - b.radius);
  }
  return off;
}

std::vector<Vec2> VehicleModel::brushSwathCorners(const Vec2 & a, const Vec2 & b) const
{
  // 注意：a、b 是 base_link 的起终点，且 a->b 就是行驶方向。
  // 覆盖带在车头，不能简单地把 a、b 各向两侧扩 0.5m，而要做纵向平移。
  const Vec2 dir = (b - a).normalized();
  const Vec2 left = dir.leftPerp();
  const double half_w = brushHalfWidth();
  const Vec2 start = a + dir * brushRearOffset();
  const Vec2 end = b + dir * brushFrontOffset();
  return {
    start + left * half_w,
    end + left * half_w,
    end - left * half_w,
    start - left * half_w
  };
}

// 把安全外廓顶点从 base_link 坐标变换到世界坐标。
// 主要用于调试/可视化；规划热路径用的是预计算的 safety_samples。
std::vector<Vec2> VehicleModel::safetyFootprintWorld(const Pose2 & pose) const
{
  std::vector<Vec2> out;
  out.reserve(safety_footprint.size());
  for (const auto & p : safety_footprint) {
    out.push_back(transformPoint(pose, p));
  }
  return out;
}

// 把预计算的碰撞采样点变换到世界坐标。
// 这里会构造 vector，适合调试；Hybrid A* 的热路径由 PlanningGrid::poseSafe
// 直接内联同样的变换，避免频繁分配。
std::vector<Vec2> VehicleModel::safetySamplesWorld(const Pose2 & pose) const
{
  std::vector<Vec2> out;
  out.reserve(safety_samples.size());
  const double c = std::cos(pose.yaw);
  const double s = std::sin(pose.yaw);
  for (const auto & p : safety_samples) {
    out.emplace_back(pose.x + c * p.x - s * p.y,
      pose.y + s * p.x + c * p.y);
  }
  return out;
}

// 严格满足“相邻路线至少 100mm 重叠”的行距。
// JSON 中的 lane_pitch=0.9 是按 1.0m 名义宽度算的；用真实刷包络 0.99249m
// 时，0.9m 行距只剩 92.49mm 重叠，不满足要求。因此取
//   min(0.9, sweep_width - overlap) = min(0.9, 0.89249) = 0.89249m。
double VehicleModel::strictLanePitch() const
{
  // 资料文字要求相邻路线至少 100mm 重叠。
  // 用真实刷包络计算：0.99249 - 0.10 = 0.89249m。
  return std::min(lane_pitch, sweep_width - overlap);
}

// 把 JSON 参数与资料文字做一致性检查，返回人类可读的警告列表。
// 这里不抛异常，因为有些差异是“资料文字与权威 JSON 不一致”，
// 规划器应按 JSON 继续运行，但需要把差异显式打印出来，避免误以为漏读。
std::vector<std::string> VehicleModel::validateAgainstDocumentation() const
{
  std::vector<std::string> warnings;
  const auto check = [&warnings](bool ok, const std::string & msg) {
      if (!ok) {warnings.push_back(msg);}
    };

  check(std::fabs(wheelbase - 0.7989) < 1e-4, "轴距与资料 798.9mm 不一致");
  check(std::fabs(vehicle_length - 1.4595) < 1e-4, "车长与资料 1459.5mm 不一致");
  check(std::fabs(vehicle_width - 0.70) < 1e-4, "车宽与资料 700mm 不一致");
  check(std::fabs(vehicle_height - 1.214) < 1e-4, "车高与资料 1214mm 不一致");
  check(std::fabs(brush_center_distance - 0.61049) < 1e-5,
    "双刷圆心距与资料 610.49mm 不一致（注意资料文字写 535.49，但 JSON 与工程图给 610.49）");
  // 原始需求文字写“两个车刷之间的距离为 535.49mm”，而权威 JSON 的两个刷心分别为
  // y=±0.305245m，即圆心距 610.49mm；且 610.49 + 2×191 = 992.49mm 正好等于 JSON
  // 的有效扫幅，自洽性更强。按“以 vehicle_model.current.json 为准”的要求采用
  // 610.49mm，这里显式打印差异，避免后续读代码/看日志时误以为漏掉了 535.49。
  if (std::fabs(brush_center_distance - 0.61049) < 1e-5) {
    warnings.push_back(
            "双刷圆心距：需求文字为 535.49mm，权威 JSON 为 610.49mm；"
            "已按 JSON 采用 610.49mm（与有效扫幅 992.49mm 自洽）。");
  }
  check(std::fabs(brushes[0].radius - 0.191) < 1e-6, "刷盘半径与资料 191mm 不一致");
  check(std::fabs(sweep_width - 0.99249) < 1e-5, "有效扫幅与 992.49mm 不一致");
  check(std::fabs(dual_brush_gap - 0.22849) < 1e-5, "盘间间隙与 228.49mm 不一致");
  check(std::fabs(safety_distance - 0.5) < 1e-9, "安全距离不是 0.5m");
  check(std::fabs(planning_radius - 0.8270821405296154) < 1e-9,
    "规划最小半径未取 gz-sim8 限制 0.827082m");

  // 行距与重叠的一致性提醒
  const double actual_overlap = sweep_width - lane_pitch;
  if (actual_overlap < overlap - 1e-6) {
    std::ostringstream oss;
    oss << "JSON 行距 " << lane_pitch << "m 与真实扫幅 " << sweep_width
        << "m 只有 " << actual_overlap * 1000.0
        << "mm 重叠，小于要求的 100mm；规划器将使用严格行距 "
        << strictLanePitch() << "m。";
    warnings.push_back(oss.str());
  }
  return warnings;
}

// 输出一行人类可读摘要，用于 CLI 日志和规划结果 JSON。
std::string VehicleModel::summary() const
{
  std::ostringstream oss;
  oss << "model=" << model_id
      << ", 尺寸=" << vehicle_length << "x" << vehicle_width << "x" << vehicle_height
      << "m, 轴距=" << wheelbase
      << "m, 安全距离=" << safety_distance
      << "m, 扫幅=" << sweep_width
      << "m, 刷半宽=" << brushHalfWidth()
      << "m, 严格行距=" << strictLanePitch()
      << "m, 规划最小半径=" << planning_radius
      << "m, 速度=" << min_speed << "~" << max_speed
      << "m/s, 倒车<=" << reverse_speed << "m/s";
  return oss.str();
}

}  // namespace ocp
