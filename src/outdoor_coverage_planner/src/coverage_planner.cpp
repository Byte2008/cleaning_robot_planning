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

// =============================================================================
//  coverage_planner.cpp
//  CoveragePlanner 的实现。整个文件按“分区 -> 生成段 -> 排序连接 -> 覆盖统计”
//  四层组织，阅读顺序建议与 plan() 的调用顺序一致：
//      buildIslands()
//        -> buildContourSegments() / buildInteriorLaneSegments()
//        -> buildTours()
//        -> 覆盖率栅格化与统计
//
//  核心设计：清扫段的“几何生成”与“运动可行性”分离。
//    - 几何生成只回答“这块区域怎么扫”，输出 CleaningSegment 的中心线；
//    - 运动可行性由 trimSegmentToSafe()（端点安全）和 HybridAStar（曲率约束）
//      在排序阶段统一保证。
//  这样某一段被判定不可执行时，只需丢弃或切分该段，不会影响其它区域的规划。
// =============================================================================

namespace ocp
{
namespace
{

// 从掩码中提取所有非零像素中心的世界坐标，用作 PCA 样本。
//mask	const cv::Mat1b &	单通道 8 位无符号掩码图（CV_8U），尺寸 = 栅格行×列。像素非零表示该格属于作业区，零表示不属于。
// 这里通常是 grid.insideWork() 的引用
//grid	const PlanningGrid &	规划栅格对象，提供 cellCenter(col,row) 做索引→世界坐标换算（内部用 origin_ 和 res_）
std::vector<Vec2> maskToWorldPoints(const cv::Mat1b & mask, const PlanningGrid & grid)
{
  std::vector<Vec2> pts;
  //countNonZero 先把非零像素数一遍，reserve 一次性把容量开够。代价是多扫一遍掩码，换来的是循环里 0 次 realloc。
  // cv::countNonZero(mask)   // 数掩码里非零像素的个数 = K          pts.reserve(K)           // 把 capacity 提到至少 K
  // 注意它只对单通道 CV_8U 有效，正好匹配 cv::Mat1b。
  pts.reserve(cv::countNonZero(mask));
  for (int r = 0; r < mask.rows; ++r) {
    //取第 r 行首地址，而不是用 mask.at<uint8_t>(r,c)。两个好处：① 省掉每次访问的行列计算和 Debug 下的边界检查；② ptr(row) 内部按 step 偏移，
    // 所以即使 mask 是某个大图的 ROI 子矩阵（行尾有 padding），也能正确跳到行首。这是 OpenCV 里遍历像素的标准写法。
    const uint8_t * row = mask.ptr<uint8_t>(r);
    for (int c = 0; c < mask.cols; ++c) {
      //判据是非零，不要求等于 255——掩码的语义只是“这个格子属于作业区”，1 和 255 等价。cellCenter的实现world.x = origin.x + (col + 0.5) * res 
      // 中+0.5 是关键：整数索引 (c,r) 指的是格子的左上角， 而采样点应该落在格子中心，所以要偏半格。它和 worldToGrid() 里的 -0.5 严格互逆，两边改动必须同步。
      if (row[c]) {pts.push_back(grid.cellCenter(c, r));}
    }
  }
  //返回值是 std::vector<Vec2>，每个元素是 {x, y} 世界坐标（单位：米），长度等于掩码非零像素数。
  return pts;
}

// maskToWorldPoints 把格子中心变成世界点，maskAtWorld 把任意世界点落回格子上查掩码。它被调用的位置很关键——coverage_planner.cpp:224，
// 沿每条车道每 0.1 m 采一个点，用来判断“这个位置还在作业区里吗”。
bool maskAtWorld(const cv::Mat1b & mask, const PlanningGrid & grid, double x, double y)
{
  double col = 0.0;
  double row = 0.0;
  //worldToGrid 输出的不是格子索引，而是以格为单位的连续坐标：整数部分对应格子编号，小数部分是格内的相对位置。所以 col = 2.0 
  // 表示正好落在 2 号格子的中心，col = 2.38 表示在 2 号格里偏右 38% 处。
  grid.worldToGrid(x, y, col, row);
  //lround 就是注释里“最近邻”三个字的全部含义：四舍五入到最近的格子中心。注意不能用 static_cast<int>(col) 截断——截断是向零取整，
  // 等于把格子边界当成左边界，会系统性地偏半格，而且对负坐标行为不一致（-0.3 → 0，但那个点其实属于 -1 号格）。
  // lround 对 ±0.5 的平局是“远离零取整”（2.5 → 3），所以恰好在格线上的点归到索引大的一侧。
  //static_cast 是 C++ 的显式类型转换：std::lround 返回 long，赋给 int 是收窄。
  const int c = static_cast<int>(std::lround(col));
  const int r = static_cast<int>(std::lround(row));
  //越界返回 false（视为不在作业区）。这是必须的：mask(r,c) 不做范围检查，越界就是读野内存。
  //取整发生在越界检查之前，所以判定实际是“最近的格子中心是否在作业区”，等价于把掩码向外膨胀了半格（Chebyshev 意义下）。一个落在多边形外、
  // 但离某个内部格中心不到 res/2 的点，会被判为 true。0.2 m 分辨率下这是最多 10 cm 的宽容度——对覆盖规划是有益的（避免边界锯齿导致车道被切碎），
  // 但如果要做精确贴边，就得换双线性插值或距离场。
  if (c < 0 || r < 0 || c >= mask.cols || r >= mask.rows) {return false;}
  return mask(r, c) != 0;
}

// 把 cv::Mat1i 中某个 label 的区域提取成 0/255 掩码，并与另一个掩码取交
//这个函数是“标签图 → 单目标二值掩码”的过滤器：labels 里每个格子存的是所属岛的编号（0 表示不属于任何岛），函数把 == label 的格子写成 255，其余保持 0。
//labelMask() 输出的不是原始占据地图，而是一张"派生二值掩码"——在这类掩码里约定是 0 = 否/背景，非零 = 是/选中。
//labels 是 connectedComponentsWithStats() 产生的标签图：0 是背景，1, 2, 3... 是各个连通分区的编号。labelMask(labels, k) 的目的不
// 是"标记障碍"，而是把第 k 个岛从标签图里抠出来，形成一张单目标的前景图：lrow[c] == label → orow[c] = 255：这个格子属于目标岛（前景，选中）
//其余 → 0：背景 / 不属于，后续所有消费者都按"非零为真"来读这类掩码。
//原始占据图 MapData::gray  0 的含义	黑色 → 障碍/占据（negate=0）   255 的含义	白色 → 自由
//派生二值掩码 cv::Mat1b    0 的含义		否、背景、不属于该类          255 的含义	是、选中、属于该类
cv::Mat1b labelMask(const cv::Mat1i & labels, int label)
{
  //用 (Size, 初值) 构造：分配与 labels 同尺寸的 CV_8U 单通道图，并整体填 0
  cv::Mat1b out(labels.size(), 0);
  //每行取一次首地址。labels 是 const&，所以 ptr<int>() 的 const 重载返回 const int*；out 非 const，返回可写的 uint8_t*。这是双层循环的标准优化：把 row * step 的乘法提到内层之外，内层只剩 [c] 的偏移。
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

// 构造函数把配置解析成运行期参数：
//   - lane_pitch 为 0 时使用车辆模型的严格行距，保证 100mm 重叠；
//   - 同步 Hybrid A* 的裕量/时间/节点上限。这些值必须在这里统一设置，
//     否则调用者只改 CoveragePlannerConfig 时容易漏掉连接器参数。
CoveragePlanner::CoveragePlanner(const PlanningGrid & grid, const VehicleModel & vehicle,
  const CoveragePlannerConfig & cfg)
: grid_(grid), vehicle_(vehicle), cfg_(cfg)
{
  lane_pitch_ = (cfg_.lane_pitch > 1e-6) ? cfg_.lane_pitch : vehicle_.strictLanePitch();
  // Hybrid A* 参数中的最小转弯半径来自车辆模型，这里只同步搜索步长/容差。
  // 有符号距离场下，安全外廓采样点 >= 0 才算在禁行区外。
  // 轮廓段本身要贴着 0.5m 安全边界走，端点额外净距可能只有几厘米；
  // 因此起终点允许 5mm 裕量，而运动基元内部要求 1cm，避免转场插值产生负净距。
  //这不是“把安全距离放宽”，而是给同一张有符号距离场设了两个不同的检查门槛。poseSafe() 会把车辆安全外廓的采样点变换到世界坐标后查表；采样值 ≥ 0 表示外廓在禁行区外，
  // margin 是额外要求的净距。贴边轮廓段的端点本身可能只剩几厘米净距，如果端点也要求 1cm，合法的贴边段就没法当转场端点；但转场基元内部和终点插值还会进一步吃掉净距，
  // 所以那里仍必须保持 1cm。
  cfg_.astar.clearance_margin = 0.01;
  cfg_.astar.start_goal_margin = 0.005;
  // 连接器可能需要在多个障碍之间绕行；默认 2s 对长距离转场太短。
  //HybridAStarConfig 的默认值是 clearance_margin=0.02 、start_goal_margin=0.005 、max_plan_time_sec=2.0、 max_expansions=150000。
  //把前者压到 0.01、保留后者 0.005，并把时间和节点上限用 std::max 抬到 6s / 50 万。调用者就算只构造了默认 CoveragePlannerConfig，也不会因为漏改 cfg_.astar 而得到 2s 就放弃的长距离转场。
  cfg_.astar.max_plan_time_sec = std::max(cfg_.astar.max_plan_time_sec, 6.0);
  cfg_.astar.max_expansions = std::max(cfg_.astar.max_expansions, 500000);
}

// 这段函数做的是一个标准的 2×2 PCA：把栅格点集的中心和“散布形状”算出来，再取方差最大的方向作为车道走向。PCA 估计的“主方向”，
// 就是把点集投影上去后方差最大的那个单位方向——直观上就是这团点摊成椭圆后的长轴方向。它等价于：过质心的所有直线中，各点到直线的垂直距离平方和最小的那条直线的方向。
// 用 PCA 估计点集的主方向，作为牛耕车道的走向。
// 为什么不用固定 0°/90°：作业区通常是不规则多边形，沿长轴走行车道数最少、
// 转弯最少；PCA 的主特征向量就是这个“最长方向”，且对栅格噪声不敏感。
//参数pts中每个元素是含 double x; double y; 的结构体（外加 +、-、*、/、+= 等运算符），这里表示一个世界坐标点，是"可通行的内部核心区格点"，不是障碍/禁行区。
//pts 中每个 {x, y} 是：精细栅格（0.1m）中属于作业区、不在禁区、不是障碍/未知、车辆中心可达、且离禁行区至少 1.6m 的格子中心世界坐标。他们是可以自由通行的点（更准确说是内部牛耕核心区的可行驶点），用来做 PCA 求车道长轴方向。
Vec2 CoveragePlanner::principalDirection(const std::vector<Vec2> & pts)
{
  //pts.size() < 2 时返回 (1,0)。调用方 generateLanes() 已经要求至少 20 个点，所以这是通用函数的防御性写法。
  //return {1.0, 0.0}; 是列表初始化：编译器知道返回类型是 Vec2，于是用花括号里的两个值调用 Vec2(double, double) 构造函数，
  // 构造出一个 x=1, y=0 的临时对象返回。"点不够时方向无解"，就退化为沿 x 轴的单位向量，
  if (pts.size() < 2) {return {1.0, 0.0};}
  //求质心：把所有世界坐标点相加再除以数量，得到 mean。 PCA 必须围绕数据中心做，否则算出来的是点集相对原点的“扇形偏向”，不是点集自身的长轴。
  Vec2 mean{0.0, 0.0};
  for (const auto & p : pts) {
    mean += p;
  }
  mean = mean / static_cast<double>(pts.size());

  //累加协方差：cxx += dx*dx、    cxy += dx*dy、    cyy += dy*dy 构造的是未归一化的 2×2 协方差矩阵，
  //没有除以点数 N 是故意的：这里只要特征向量的方向，而整体乘以同一个正比例因子不会改变方向，θ 只取决于比值 2cxy / (cxx−cyy)。除以 N 或 N−1 结果完全一样。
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
  // 对对称矩阵 C，方差最大的方向（主特征向量）角度满足 tan(2θ) = 2cxy / (cxx−cyy)    θ = ½ · atan2(2cxy, cxx − cyy)
  //用 atan2 而不是 atan 有两个好处：能正确判断象限；当 cxx == cyy（点集接近各向同性）时不会除零。几个边界情形可以自检：
  // cxx > cyy, cxy = 0 → atan2(0, +) = 0 → θ = 0，沿 x 轴，正确；
  // cxx < cyy, cxy = 0 → atan2(0, −) = π → θ = π/2，沿 y 轴，正确；
  // cxx == cyy, cxy > 0 → θ = π/4，沿正对角线，正确。

  const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  Vec2 u(std::cos(theta), std::sin(theta));
  // 统一朝向，保证结果可复现,特征向量本身有符号歧义：u 和 −u 都是合法特征向量。atan2 折半后 θ ∈ (−π/2, π/2]，通常 cosθ > 0，
  // 但接近竖直时 u.x 可能落在零附近且符号被浮点误差左右。这句把结果固定为“x 分量为正；若 x≈0 则 y 为正”。
  if (u.x < 0.0 || (std::fabs(u.x) < 1e-9 && u.y < 0.0)) {u = u * -1.0;}
  return u;
}

// 把 centerSeed（base_link 可到达的区域）做 8 连通分量，得到互不连通的作业分区。
// 为什么在 centerSeed 而不是 target 上分区：target 只要求刷盘能扫到，可能包含
// 车辆中心根本进不去的窄缝；按 centerSeed 分区才能保证每个分区内部存在一条
// 车辆真正能走的中心线。
// 为什么用 8 连通：安全距离已经由 centerSeed 的阈值保证，允许斜向通过可以
// 避免把一条本可通行的斜向走廊切成两半。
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

// 在给定掩码上生成牛耕式直车道。这是“内部车道”和“补扫车道”共用的底层函数。
// 调用者只需提供允许行驶的掩码、行距，以及是否要求采样点属于同一分区。
std::vector<CleaningSegment> CoveragePlanner::generateLanes(const cv::Mat1b & mask,
  int island_id, double pitch, bool require_label)
{
  std::vector<CleaningSegment> out;
  const auto pts = maskToWorldPoints(mask, grid_);
  if (pts.size() < 20) {return out;}

  // 阶段 1：用掩码内所有像素中心估计主方向，并把点投影到 (u, v) 坐标系。
  // u 沿主方向（车道方向），v 垂直主方向（换道方向）。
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

  // 阶段 2：按行距 pitch 在 v 方向铺车道，每条车道再沿 u 方向以 0.1m 采样，
  // 得到“该车道哪些区间可以安全行驶”的布尔序列。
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

    // 阶段 3：把连续的 true 区间变成清扫段。两端各缩 lane_end_margin，
    // 给连接器留出转弯空间；长度不足 min_segment_length 的碎片直接丢弃。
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

// 内部牛耕车道：只在离禁行区足够远的核心区生成，避免和沿边轮廓重复清扫。
// 外圈由 contour 负责，内圈由 lane 负责，两者在空间上互斥，这是本规划器
// 控制“总路径长度/重复覆盖率”的主要手段。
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

// 把清扫段两端逐步向内收缩，直到用“实际子折线航向”计算出的起终点位姿安全。
// 为什么需要它：轮廓段在切分时用的是整条轮廓的切线航向，子折线首点的航向
// 可能不同；直接拿子折线首点作为 A* 起点会偶发“起点不安全”（expansions=0）。
// 收缩按 0.1m 步进，最多 200 次，避免在极端几何下死循环。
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

// 沿边轮廓：在“到禁行区距离 = contour_offset”的等值线上提取闭合轮廓，
// 再把轮廓按安全性和曲率切成若干可执行子段。
// 为什么用等值线而不是直接沿 centerSeed 边界：centerSeed 的阈值是刷半宽+0.5m，
// 直接沿它走会让车体离障碍太近；contour_offset 取 1.05m，使刷盘外缘仍保持
// 约 0.5m 安全距离，同时给纵向 footprint 留余量。
// 1.05 的来源：安全外廓横向半宽 ≈ 刷半宽 0.496 + 安全距离 0.5 = 0.996m，
// 再加约 0.05m（半个 0.1m 栅格）的离散/曲率裕量；上限受 interior_clearance
// 约束：1.60 - 刷半宽 0.496 ≈ 1.104m，超过它轮廓扫幅会侵入内部核心区。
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
  // RETR_LIST 取所有轮廓（外轮廓和孔洞），因为树/建筑可能形成内部孔洞；
  // CHAIN_APPROX_NONE 保留全部像素点，后续再按米制容差简化。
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

// 把清扫段按指定方向重采样成 0.1m 位姿序列。
// 段本身不保存方向，reversed 是排序阶段做出的调度决策；这样同一段几何
// 可以被正向或反向执行，而不需要复制两份数据。
std::vector<Pose2> CoveragePlanner::orientedPoses(const CleaningSegment & seg,
  bool reversed) const
{
  Polyline line = seg.centerline;
  if (reversed) {std::reverse(line.begin(), line.end());}
  line = resamplePolyline(line, 0.10);
  return polylineToPoses(line);
}

// 计算清扫段按指定方向执行时的起点/终点位姿。
// 这里不做重采样，直接取折线端点的航向，用于排序阶段的代价估计；
// 真正执行时会用 orientedPoses() 的 0.1m 重采样结果。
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

// 把一条直线清扫段的刷盘扫幅栅格化到覆盖掩码上。
// 这里传入的是 base_link 的起终点 a->b，扫幅矩形的纵向偏移由车辆模型负责，
// 不能简单地把 a、b 各向两侧扩半宽。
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

// 检查某个清扫段按指定方向行驶时，整条重采样路径上的位姿是否都安全。
// 安全外廓前后不对称，因此正向和反向必须分别检查；排序阶段只会在
// dir_ok 为 true 的方向中选择。
bool CoveragePlanner::segmentDirectionSafe(const CleaningSegment & seg, bool reversed) const
{
  const auto poses = orientedPoses(seg, reversed);
  if (poses.empty()) {return false;}
  for (const auto & p : poses) {
    if (!grid_.poseSafe(p, vehicle_, 0.005)) {return false;}
  }
  return true;
}

// 转场路径的扫幅栅格化。转场可能包含倒车，刷盘在车头，
// 因此覆盖带应沿“车头朝向”偏移，而不是沿运动方向。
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

// 把一条清扫段按实际方向加入 tour，并同步更新覆盖掩码。
// 覆盖栅格化用未重采样的原始折线，避免把一条直车道拆成很多小矩形后
// 在边界处产生锯齿；路径记录则用 0.1m 重采样，保证下游统计/发布一致。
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

// 排序 + 连接：把一堆无序清扫段组织成一条（或若干条）可执行 tour。
//
// 三个阶段：
//   1) 预筛方向：安全外廓前后不对称，同一段正向安全不代表反向安全；
//   2) 开启新 leg：从剩余段中选一个“最合适”的起点，后续 leg 从上一 leg
//      终点附近重新开始（实际部署时可由人工/拖车转移）；
//   3) 贪心扩展：每次在最近候选中用 Hybrid A* 验证连通性，选第一个能连通的段。
//
// 为什么要分 leg：地图可能被建筑/围墙物理隔断，强行用一条路径连接会穿越障碍。
// 本规划器不伪造连接，而是显式输出 disconnected_start，提示需要人工/拖车转移。
std::vector<Tour> CoveragePlanner::buildTours(const Island & island,
  std::vector<CleaningSegment> & segments)
{
  std::vector<Tour> tours;
  if (segments.empty()) {return tours;}

  std::vector<int> remaining;
  std::vector<int> permanently_unreachable;
  // 阶段 1：预计算每个段两个方向是否安全。安全外廓是前后不对称的，轮廓段正向安全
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
    // 阶段 2：开启一条新 leg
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
          // 从 connector[0]（即起点本身）开始记录，保证路径第一个采样点
          // 就是用户设置的起始位姿，而不是起点后 0.1m 的位置。
          for (size_t i = 0; i < connector.size(); ++i) {
            PathSample s;
            s.pose = connector[i];
            s.type = PathPointType::TRANSIT;
            s.segment_id = -1;
            tour.samples.push_back(s);
            if (i > 0) {
              tour.transit_length +=
                (connector[i].position() - connector[i - 1].position()).norm();
            }
          }
        } else {
          std::cout << "[warn] 起点 (" << cfg_.start_pose.x << ", "
                    << cfg_.start_pose.y << ", " << cfg_.start_pose.yaw
                    << ") 无法通过 A* 连接到分区 " << island.id
                    << " 的首段，该 leg 将直接从首段开始" << std::endl;
        }
      }

      // 直接执行 seed 段（新 leg 的起点，不需要连接器）
      appendCleaningSegment(segments[seed_idx], seed_rev, tour, result_covered_);
      remaining.erase(std::remove(remaining.begin(), remaining.end(), seed_idx),
        remaining.end());
      continue;
    }

    // ---------------------------------------------------------------------
    // 阶段 3：当前 leg 内贪心选择下一段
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

// 规划主入口。返回值同时包含路径（tours）和覆盖统计，
// 调用者不需要再单独触发一次覆盖计算。
CoveragePlannerResult CoveragePlanner::plan()
{
  CoveragePlannerResult result;
  result.config = cfg_;
  result.covered_mask = cv::Mat1b::zeros(grid_.height(), grid_.width());
  // 把覆盖掩码成员暴露给 buildTour 使用（避免大量参数传递）。
  // cv::Mat 是浅拷贝，result_covered_ 与 result.covered_mask 共享同一块缓冲区，
  // 因此 buildTours 里画上的扫幅会直接出现在最终结果中。
  result_covered_ = result.covered_mask;

  // 步骤 1：连通分区。
  buildIslands();
  result.island_count = static_cast<int>(islands_.size());

  // 步骤 2~5：逐分区生成段、排序、连接。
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

  // 步骤 6：覆盖率统计。
  // target 是“刷盘能安全扫到”的目标区，不是整个作业区；covered 是规划过程中
  // 由 appendCleaningSegment / rasterizeTransitSwath 直接画出的扫幅掩码。
  // 覆盖率只统计二者交集，避免把车辆根本不能靠近的边界算成漏扫。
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
