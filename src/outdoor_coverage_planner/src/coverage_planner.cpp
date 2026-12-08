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
// 为什么在 centerSeed 而不是 target 上分区：target 只要求刷盘能扫到，可能包含 车辆中心根本进不去的窄缝；按 centerSeed 
// 分区才能保证每个分区内部存在一条车辆真正能走的中心线。
// 为什么用 8 连通：安全距离已经由 centerSeed 的阈值保证，允许斜向通过可以避免把一条本可通行的斜向走廊切成两半。
//函数返回 void，结果全写在两个成员变量里，同时打印到控制台：
// island_labels_：标签图，0 为背景，1…n-1 为连通块编号（保持 OpenCV 原始编号，不随排序改变）。
// islands_：vector<Island>，只包含面积 ≥ 2.0 m² 的岛，按 area 降序排列，id 已被重编为 0, 1, 2…。
// 控制台输出形如：
// plaintext
// [CoveragePlanner] 检测到 4 个面积 >= 2m^2 的可达分区
//   分区 0: area=183.4m^2, centroid=(12.35, 8.70)
//   分区 1: area=57.12m^2, centroid=(3.05, 19.4)
//   ...
// 随后 plan() 按这个顺序遍历 islands_，为每个岛生成沿边轮廓段 + 内部牛耕段，再排序连接成 tour。所以"大区优先"体现在处理顺序上，而不是最终路径的物理位置。
//三个值得记住的点
// label ≠ id：前者是连通分量的原始身份（和标签图绑定），后者是面积排序后的调度序号。写调试信息时别混用。
// 坐标不统一：bbox 留在栅格像素坐标，centroid 换成世界坐标（米）。这是刻意的——抠图用像素框，路径规划用米。
// 面积过滤有代价：被 continue 掉的小岛不会进入 islands_，plan() 完全不会处理它们，其像素仍留在 targetMask 里，最终拉低 coverage_ratio。如果发现覆盖率莫名上不去，先检查是不是 min_island_area 设大了。
void CoveragePlanner::buildIslands()
{
  //在 cv::connectedComponentsWithStats(...) 调用内部。严格说它们不是通过 = 赋值的：这三个参数是 OpenCV 的 OutputArray（输出参数），
  // 函数内部为它们各自分配缓冲区并写入数据。
  //栈上定义的只是三个 cv::Mat 对象头，真正的数据由 OpenCV 在堆上分配；其中只有 labels 的数据通过浅拷贝活到了函数之外。
  cv::Mat1i labels;
  cv::Mat1i stats;
  cv::Mat centroids;
  // 8 连通：允许斜向通过；安全距离已由 centerSeed 保证。
  //n分量总数，含背景 0，故 n ≥ 1;centerSeedMask() 输入：8-bit 单通道二值图，非零 = 车辆中心可达
  //labels 输出：H×W，CV_32S；0=背景，1..n-1=分区,labels：输出标签图，和输入同尺寸。像素值为 0（背景）或 1…n-1（所属连通块）。;   
  // stats 输出：n×5，CV_32S：L T W H AREA（像素),n 行 × 5 列。每行对应一个标签（第 0 行是背景的统计），五列依次是 LEFT / TOP / WIDTH / HEIGHT / AREA，全部是像素单位。
  //centroids  输出：n×2，CV_64F，亚像素质心（栅格坐标）;centroids：输出质心表，n 行 × 2 列，double 类型。第 0 行是背景质心，无意义。列 0 是栅格 x，列 1 是栅格 y，都是亚像素坐标。
  // 8  连通表示上下左右 + 四个对角都算相邻；4 则只算上下左右。这里选 8 是因为安全距离已由 centerSeed 阈值保证，斜向通过不会碰撞，避免把一条本可通行的斜走廊切成两块。
  //CV_32S：ltype，决定 labels 的元素类型（32 位有符号整数）。可选项还有 CV_16U（分量少于 65536 时更省内存）。注意它不约束后两张表——stats 固定是 CV_32S，centroids 固定是 CV_64F。
  //函数内部做了什么?一次调用完成三件事，内部只扫描两遍：第一遍：逐像素扫描前景，打临时标签；遇到已标记邻居时记录等价关系，用并查集合并。
  // 第二遍：把等价类归一为最终标签，同时累加每类的像素数、坐标和、最小/最大行列（得到包围盒），最后用坐标和 ÷ 像素数得到质心。所以它比"先调 connectedComponents()，
  // 再自己逐个分量统计"高效得多——后者要多扫一遍图。在这一段代码里的作用
  // 这一行是所有后续步骤的数据源头：n 决定循环次数，labels 存进 island_labels_，stats 提供面积和 bbox，centroids 提供分区质心。后面过滤、排序、编号都基于这四个结果。
  const int n = cv::connectedComponentsWithStats(
    grid_.centerSeedMask(), labels, stats, centroids, 8, CV_32S);

  //island_labels_ = labels; — cv::Mat 是引用计数浅拷贝，浅拷贝只复制"对象头"，不复制真正的像素数据——两个 cv::Mat 变量指向同一块内存，共享缓冲区。标签图被保存下来，供 generateLanes(..., require_label=true) 检查采样点是否仍在同一岛内。
  island_labels_ = labels;
  //保证函数可重复调用，结果幂等。islands_ 定义在头文件里，是 CoveragePlanner 类的私有成员变量：它是 Island 结构的容器std::vector<Island> islands_; ，作为分区清单贯穿整个规划流程
  //调用 islands_.clear() 会销毁容器里所有 Island 对象，把 size() 归零，但保留已分配的 capacity（内存不还给系统，下次 push_back 可直接复用）。
  islands_.clear();
  for (int i = 1; i < n; ++i) {
    /*
    struct Island          // ← 第 165 行，就在这里
   {
      int label = -1;      // OpenCV 连通分量原始编号
      int id = -1;         // 面积排序后的新编号
      double area = 0.0;   // m²
      Vec2 centroid;       // 世界坐标（米）
      cv::Rect bbox;       // 栅格坐标（像素）
   };
    
    */
    Island isl;
    isl.label = i;
    //area = 像素数 × res² — res = 0.1 m，所以 1 像素 = 0.01 m²；阈值 2.0 m² 相当于 200 像素。
    isl.area = static_cast<double>(stats(i, cv::CC_STAT_AREA)) *grid_.resolution() * grid_.resolution();
    //小岛完全不进入 vector，后续 plan() 只遍历 islands_，因此这些区域不会产生任何清扫段，最终会留在 target 里算作漏扫。
    if (isl.area < cfg_.min_island_area) {continue;}
    // bbox 用 Rect(L, T, W, H) 包住连通块的外接矩形，始终是栅格像素坐标。
    //cv::Rect 的构造函数签名是 Rect(x, y, width, height)，四个参数分别是左上角坐标和宽高。
    //CC_STAT_LEFT	0	连通块最左列的列索引	x；CC_STAT_TOP	1	连通块最上行的行索引	y
    isl.bbox = cv::Rect(stats(i, cv::CC_STAT_LEFT), stats(i, cv::CC_STAT_TOP),
        stats(i, cv::CC_STAT_WIDTH), stats(i, cv::CC_STAT_HEIGHT));
    //centroid 先被赋成栅格坐标，再经 lround → cellCenter 转成世界坐标。这是唯一一个转成世界坐标的几何量。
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
//这个函数做的事情可以一句话概括：把一张“哪里能扫”的掩码，变成若干条沿区域长轴的直线清扫段（CleaningSegment），供后面的排序与连接阶段使用。
std::vector<CleaningSegment> CoveragePlanner::generateLanes(const cv::Mat1b & mask,
  int island_id, double pitch, bool require_label)
{
  std::vector<CleaningSegment> out;
  //mask（const cv::Mat1b&）​：单通道 8 位二值掩码（CV_8U），尺寸是规划栅格的行×列，即 grid_.height() × grid_.width()；非零表示该格可用。注意在这条调用链里它不是原始占据图，
  // 也不是注释里提到的 grid_.insideWork()，而是 buildInteriorLaneSegments() 临时构造的“内部核心区”掩码，函数只按“非零/零”解释它，值写 1 还是 255 都一样。
  //grid_（const PlanningGrid&）​：CoveragePlanner 的成员，不是图像，而是规划栅格对象，内部保存 width_ / height_ / res_（默认 0.1 m）/ origin_ 以及各张掩码和距离场。
  // 这里只用到它的 cellCenter(c, r)：把掩码中每个非零格的格子中心换算成世界坐标（米），作为 PCA 样本；返回值 pts 的长度等于掩码非零格数。
  /*
  origin_ = {lo.x - margin, lo.y - margin};   // margin = 5 m
  width_  = ceil((hi.x - lo.x + 2*margin) / res_) + 1;  // res_ = 0.1 m
  height_ = ceil((hi.y - lo.y + 2*margin) / res_) + 1;
  其中 lo/hi 是作业区和禁区多边形的世界坐标外接框。也就是说：
  原始地图 MapData.gray 是 W0 × H0 像素、分辨率默认 0.2 m/像素，原点也由地图 YAML 决定；
  规划栅格是另起的一套坐标：原点 = 工作区包围盒左下角再外扩 5 m，分辨率 0.1 m，尺寸按上式算；
  例如工作区 40 m × 30 m，则栅格约为 ceil(50/0.1)+1 = 501 × ceil(40/0.1)+1 = 401，和原始图宽度没有必然关系。
  grid_ 内部的所有掩码（inside_work_、forbidden_、island_labels_、这里的局部 mask 等）都是这套规划栅格尺寸，彼此一致；maskToWorldPoints() 依赖这个不变量——如果传入的 
  mask 行列数和 grid_ 不一致，cellCenter(c,r) 的索引→世界坐标换算就会错位，PCA 得到的车道方向也是错的。  
  */
  const auto pts = maskToWorldPoints(mask, grid_);
  if (pts.size() < 20) {return out;}

  // 阶段 1：定坐标系。​ maskToWorldPoints() 把掩码里所有非零格子的中心转成世界坐标；少于 20 个点直接放弃（样本太少，PCA 没意义）。principalDirection(pts) 
  // 用 2×2 协方差矩阵的主特征向量给出区域长轴 u = (cosθ, sinθ)，其中 θ = ½·atan2(2cxy, cxx−cyy)；v = u.leftPerp() 是逆时针转 90° 的换道方向。
  // 随后把所有点投影到这两个正交轴上，得到 [umin, umax] 和 [vmin, vmax]——相当于把区域旋转到一个“横平竖直”的局部坐标系里，车道的行距就沿 v 方向铺。
  // 若 vmax − vmin < 0.2 m，区域太窄，返回空。
  const Vec2 u = principalDirection(pts);
  const Vec2 v = u.leftPerp();

  //把点集从世界坐标投影到刚求出的正交坐标系 (u, v)，并扫描出所有点在这两个轴上的最小/最大坐标，即旋转坐标系下的包围盒。
  //把 umin 初始化为 +∞（来自 <limits>）。
  double umin = std::numeric_limits<double>::infinity();
  //对称地初始化为 −∞，作为“求最大值”的哨兵：任何有限值都大于 −∞，第一次 std::max(−∞, pu) 必然返回 pu。
  double umax = -std::numeric_limits<double>::infinity();
  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  //遍历 pts（maskToWorldPoints 产出的 std::vector<Vec2>，每个元素是格子中心的世界坐标，单位米）。const auto& 避免复制；p 在循环内只读。
  for (const auto & p : pts) {
    //向量点积。因为 u 是单位向量（|u|=1），p·u = |p|·cosα 正好等于 点 p 在 u 轴上的有符号投影坐标（米）。u 是区域主方向，所以 pu 可以理解为“沿车道方向走到哪儿了”。
    const double pu = p.dot(u);
    //v 是与 u 正交的单位向量，pv 是点在 换道方向 上的投影坐标，决定“这条点属于第几条车道”。
    const double pv = p.dot(v);
    //用当前点的 pu 更新 u 方向的极值。遍历结束后，[umin, umax] 就是整个点集沿主方向的覆盖范围。
    umin = std::min(umin, pu); umax = std::max(umax, pu);
    //同理更新 v 方向极值，得到 [vmin, vmax]，即区域在换道方向上的宽度范围。
    vmin = std::min(vmin, pv); vmax = std::max(vmax, pv);
  }
  /*
  循环结束后，这四个数就是后续铺车道的依据：
  vmax - vmin < 0.2 → 区域太窄，直接返回空；
  lane_count = ceil((vmax - vmin) / pitch) + 1，第 k 条车道位于 lane_v = vmin + k * pitch；
  每条车道沿 u 方向的采样区间是 [umin - 0.2, umax + 0.2]，两端各多留 0.2 m 覆盖边缘格。
  */
  if (vmax - vmin < 0.2) {return out;}

  // 阶段 2：铺车道 + 采样判定。​ lane_count = ceil((vmax−vmin)/pitch)+1，第 k 条车道位于 lane_v = vmin + k·pitch，超过 vmax 就停。每条车道沿 u 从 umin−0.2 
  // 到 umax+0.2 每 0.1 m 采一个点 p = u·pu + v·lane_v（两端各多采 0.2 m 是为了覆盖旋转后投影略微越界的边缘格）。每个采样点要过三关：
  // maskAtWorld()——最近邻取整回格子，掩码非零才算在作业区；若 require_label，再查 island_labels_ 是否等于 island_id，防止采样点串到相邻分区；
  // poseSafe()——以 yaw = u.angle() 和 yaw + π 两个朝向各检查一次，两个方向都安全才记为有效，这样后续排序阶段可以自由选行驶方向，不必回头重裁。
  // 结果存成两条平行数组：u_samples（采样位置）和 valid（0/1 可行序列）。
  //这段是生成车道的核心循环：沿 v 方向铺车道，沿每条车道的 u 方向每 0.1 m 采一个点，逐点做“能不能走”的判定，最后把结果记成布尔序列。
  //采样步长 0.1 m，与规划栅格分辨率一致（也是 trimSegmentToSafe() 的收缩步长）。它决定后续区间端点的定位精度。
  const double step = 0.10;
  //预估车道条数。ceil 给出覆盖宽度所需的步数，+1 把“步数”变成“线条数”，并保证宽度恰好是 pitch 整数倍时最后一条边界车道也能生成；多算的那条由下面的 break 兜底。
  const int lane_count = static_cast<int>(std::ceil((vmax - vmin) / pitch)) + 1;
  //k 是车道序号，从 vmin 那侧开始逐条向 vmax 推进。
  for (int k = 0; k < lane_count; ++k) {
    //第 k 条车道在 v 轴上的坐标。显式转 double 避免整数乘法带来精度问题。static_cast<double>(k) 的作用是把变量 k 显式转换成 double 类型。常用于避免整数除法
    const double lane_v = vmin + static_cast<double>(k) * pitch;
    //超出区域宽度就退出。1e-9 是浮点容差，避免误差把恰好落在 vmax 上的车道误判为越界；因为 k 递增，后面只会更大，所以用 break 而非 continue。
    if (lane_v > vmax + 1e-9) {break;}

    // 沿车道方向逐点采样，得到“该车道可安全行驶”的连续区间
    //两个平行数组，下标一一对应：u_samples[i] 是采样位置，valid[i] 是该点是否可行。uint8_t 存 0/1 比 bool 更直观且无代理类型问题。
    std::vector<double> u_samples;
    std::vector<uint8_t> valid;
    //沿 u 方向从 umin-0.2 采样到 umax+0.2：两端多 0.2 m 是为了覆盖旋转后投影略微越界的边缘格；末尾 +1e-9 抵消浮点累加误差，确保最后一个采样点不被漏掉。
    for (double pu = umin - 0.2; pu <= umax + 0.2 + 1e-9; pu += step) {
      //把局部坐标 (pu, lane_v) 反变换回世界坐标。因为 u、v 是正交单位向量，这就是旋转坐标系的逆变换（转置即逆）。
      const Vec2 p = u * pu + v * lane_v;
      //最近邻查掩码：worldToGrid → lround → 越界检查 → 非零为真。这里的 mask 是“内部核心区”掩码，所以已隐含了岛标签和距禁区距离两重约束。
      bool ok = maskAtWorld(mask, grid_, p.x, p.y);
      //只有掩码判定通过、且调用方要求二次校验时才执行标签检查。当前调用传的是 false，这段不会走到。
      //require_label 分支里比较的是 island_labels_ 的原始连通分量label，而参数名和调用方传的是排序后的 island.id。当前 require_label=false所以不会触发；
      // 将来若打开这个开关，必须传 island.label，否则所有点都会被判为异岛、车道全空。
      if (ok && require_label) {
        double col = 0.0;
        double row = 0.0;
        //世界坐标 → 连续栅格坐标（以格为单位）。整数部分是格号，小数部分是格内偏移。
        grid_.worldToGrid(p.x, p.y, col, row);
        //四舍五入到最近的格中心，与 maskAtWorld() 的取整方式完全一致，保证两处判定落在同一格。lround 在平局时远离零取整。
        const int c = static_cast<int>(std::lround(col));
        const int r = static_cast<int>(std::lround(row));
        //边界检查 + island_labels_(r, c) != island_id → ok = false;
        // 先查越界（cv::Mat::operator() 不做范围检查，越界是读野内存），再要求该格标签等于目标岛，防止采样点串到相邻分区。
        if (c < 0 || r < 0 || c >= island_labels_.cols || r >= island_labels_.rows ||
          island_labels_(r, c) != island_id)
        {
          ok = false;
        }
      }
      //只有通过掩码（和可选标签）判定的点，才值得做更贵的车辆位姿检查。
      if (ok) {
        // 车道可能被反向行驶；两个方向都安全才生成， 这样排序阶段可以自由选择方向，不必再回头裁剪。
        //取车道主方向的航向角，即 atan2(u.y, u.x)。
        const double yaw = u.angle();
        //分别以正向和反向（kPi 就是 π，normalizeAngle 把角度规整到标准区间）检查车辆外廓是否全部避开禁行区，额外余量 0.02 m 抵消栅格离散误差。&& 是短路运算：正向不安全就不查反向。
        // 要求双向都安全，排序阶段才能自由选行驶方向，不必回头重裁。
        ok = grid_.poseSafe(Pose2(p.x, p.y, yaw), vehicle_, 0.02) &&
          grid_.poseSafe(Pose2(p.x, p.y, normalizeAngle(yaw + kPi)), vehicle_, 0.02);
      }
      //无论 ok 与否都记录，保证两数组始终同步；ok ? 1 : 0 把 bool 转成 0/1。下一阶段正是扫描 valid 里连续的 1，再用 u_samples[i]/[j] 取区间端点。
      u_samples.push_back(pu);
      valid.push_back(ok ? 1 : 0);
    }

    // 阶段 3：把有效区间变成清扫段。​ 扫描 valid 找出每段连续的 true（下标 i..j），两端各缩进 cfg_.lane_end_margin，给连接器留下掉头空间；如果剩余长度不足 
    // cfg_.min_segment_length 就丢弃碎片。合格的段写成：centerline = {u·u0 + v·lane_v, u·u1 + v·lane_v}（一条两点直线折线），is_contour = false，length = u1 − u0。
    // 最后还要过 trimSegmentToSafe() 这道总闸门：按实际折线航向重新检查起终点安全（余量 5 mm），不足就每次向内缩 0.1 m（最多 200 次）；再按 0.1 m 重采样、复查所有中间位姿，
    // 并更新长度——任何一步失败都不产出该段。
    //扫描游标。size_t 是无符号类型，与 vector::size() 一致，避免有符号/无符号比较警告。
    size_t i = 0;
    //用 while 而非 for，是因为找到区间后要把 i 直接跳到区间末尾之后，不能只靠固定步进。
    while (i < valid.size()) {
      //跳过判定为不可行的采样点（0），只从第一个有效点开始提取区间。
      if (!valid[i]) {++i; continue;}
      //用 j 作为区间右端游标，从 i 出发向右探。
      size_t j = i;
      //只要“下一个点存在且仍有效”就扩展 j。循环结束时 j 就是这段连续 1 的最后一个下标。&& 短路保证先查边界再访问 valid[j+1]；若只有一个 true，则 j == i，形成长度为 1 的区间
      // （后面会被最小长度过滤掉）。
      while (j + 1 < valid.size() && valid[j + 1]) {++j;}
      // 两端各留 lane_end_margin，给转向/连接器留空间
      //区间起点对应的 u 坐标 = 第一个有效采样位置 + lane_end_margin。缩掉端头是为了给连接器/掉头留出空间；注意缩的是米数，不是采样点个数。
      const double u0 = u_samples[i] + cfg_.lane_end_margin;
      const double u1 = u_samples[j] - cfg_.lane_end_margin;
      //缩端后的实际长度不足阈值就丢弃碎片，避免产出“刚起步就要转弯”的极短段，减少转场次数。
      if (u1 - u0 >= cfg_.min_segment_length) {
        //默认构造一个清扫段对象。
        CleaningSegment seg;
        //记录所属岛，供后续排序、覆盖率统计使用。
        seg.island_id = island_id;
        //标记为内部车道段，区别于沿边轮廓段（buildContourSegments() 生成），排序阶段会区分处理。
        seg.is_contour = false;
        //把局部坐标 (u0, lane_v)、(u1, lane_v) 反变换回世界坐标，得到一条两点的直线折线。花括号是 std::vector<Vec2> 的初始化列表。几何上方向是 u 正方向，
        // 但实际执行方向由排序阶段决定——采样阶段已要求正反都 poseSafe。
        seg.centerline = {u * u0 + v * lane_v, u * u1 + v * lane_v};
        //段长度（米），因为中心线是直线，它就等于两点欧氏距离；用缩端后的值，而非原始区间长度。
        seg.length = u1 - u0;
        //最后一道安全闸门：按实际折线航向复查两端位姿，不安全就每次向内缩 0.1 m（最多 200 次）；成功才加入输出，失败则整段丢弃（不尝试切分）。
        if (trimSegmentToSafe(seg)) {out.push_back(seg);}
      }
      //游标移动到当前区间之后继续扫描；中间被缩掉的端头不会被重复访问。
      i = j + 1;
      /*
      两点补充：这段输出的车道段没有排序：generateLanes() 按车道编号 k 从 vmin 向 vmax 逐条产出，每段方向固定为 u 正方向；执行顺序和是否反向行驶留给后面的
       buildTours() / Hybrid A* 决定。前面采样时要求正反两个朝向都 poseSafe，正是为了让这里可以自由选方向。lane_end_margin 和 trimSegmentToSafe() 是两级不同的收缩：
       前者在这里按 u 方向统一缩掉端头、给转场留空间；后者在构造完段之后，根据实际折线航向复查位姿安全，不够就再按 0.1 m 逐步内缩——后者失败时整段丢弃，不会尝试切分成更短的段。
       */
    }
  }
  return out;
}

// 内部牛耕车道：只在离禁行区足够远的核心区生成，避免和沿边轮廓重复清扫。
// 外圈由 contour 负责，内圈由 lane 负责，两者在空间上互斥，这是本规划器
// 控制“总路径长度/重复覆盖率”的主要手段。
//把三张尺寸完全一致的栅格图“按格子对齐”扫一遍，从中裁出一张只属于当前岛、且离禁区足够远的二值掩码。
//buildContourSegments() 负责外圈等距轮廓，本函数负责内部牛耕车道。它在"中心线生成区域"上刻意与轮廓互斥——轮廓走 d≈1.05 m 的等值线，车道只在 d≥1.60 m 处生成，
// 从而控制总路径长度和重复覆盖率。输入 const Island & island 是私有结构：label = OpenCV 连通分量原编号，id = 按面积排序后的序号，centroid 是世界坐标，bbox 是像素坐标。
// 返回 std::vector<CleaningSegment>。i返回段数组，每段含 id / island_id / is_contour / centerline(Polyline) / length。
//功能：三张 H×W 图中，island_labels_（CV_32SC1）和 distForbidden()（CV_32FC1）全程只读，通过行指针逐格比对；mask（CV_8UC1）是本函数新建并唯一写入的图，它把"属于本岛"和"离禁区够远"
// 两条约束压缩成一张二值图，使下游 generateLanes 完全不必再接触标签图和距离场。
std::vector<CleaningSegment> CoveragePlanner::buildInteriorLaneSegments(const Island & island)
{
  if (!cfg_.enable_interior_lanes) {return {};}

  // 只取距离禁行区 >= interior_clearance 的核心区域。
  // 外圈由沿边轮廓负责，这样避免同一条带被扫两遍。
  // 注意 cv::Mat 是 (rows, cols) = (height, width)。
  //新建一张 H×W 的 cv::Mat1b（=Mat_<uint8_t>，CV_8UC1，1 字节/格），全 0 初始化。这是本函数唯一被修改的图对象，也是唯一产物：255=允许铺车道，0=禁止。zeros 分配独立缓冲区，不是浅拷贝。
  cv::Mat1b mask = cv::Mat1b::zeros(grid_.height(), grid_.width());
  //累计被置 255 的格子数，供第 24 行换算面积。
  int count = 0;
  // H×W 的 cv::Mat1f（=Mat_<float>，CV_32FC1，4 字节/格）距离场的 const&，零拷贝。值是到禁区的最近距离（米），禁区内部为负、外部为正。
  const cv::Mat1f & d = grid_.distForbidden();
  //遍历 H 行。r 是图像行号（y 方向），不是世界坐标；grid_.height() 是廉价 inline getter。
  for (int r = 0; r < grid_.height(); ++r) {
    //取 H×W 的 cv::Mat1i（CV_32SC1，4 字节/格）标签图第 r 行首地址。ptr(r) 内部按 step 跳过前 r 行，即使 Mat 是带 padding 的 ROI 也正确；const 图返回只读指针。
    //island_labels_：H×W，CV_32S；0=背景，1..n-1=分区,labels：输出标签图，和输入同尺寸。像素值为 0（背景）或 1…n-1（所属连通块）。;  
    const int * lrow = island_labels_.ptr<int>(r);
    //取距离图同一行首地址。行号 r 在两张图中严格对应同一物理栅格。
    const float * drow = d.ptr<float>(r);
    //mask 非 const，得到可写指针；元素类型 uint8_t 与 Mat1b 一致。
    uint8_t * mrow = mask.ptr<uint8_t>(r);
    //遍历该行的 W 列。至此 (r,c) 在三张图中指向同一格，世界中心为 cellCenter(c, r)（注意列在前）。
    for (int c = 0; c < grid_.width(); ++c) {
      //双重过滤：① 该格属于当前连通块——必须用 label（OpenCV 连通分量原编号）​，不能用 id（排序序号）；② 到禁区距离 ≥ 1.60 m——有符号距离使禁区内负值自动淘汰。
      // 1.60 ≈ 轮廓 1.05 + 刷半宽 0.496 + 余量 0.054，使车道带与轮廓扫幅不重不漏。
      if (lrow[c] == island.label && drow[c] >= cfg_.interior_clearance) {
        //在掩码对应格写 255，遵循 OpenCV 二值图惯例；下游 generateLanes 只判断"非零"。
        mrow[c] = 255;
        ++count;
      }
    }
  }
  //像素数 × 格边长² = 实际面积（0.1 m 格 → 0.01 m²/格）。用 double 避免小数截断。
  const double area = count * grid_.resolution() * grid_.resolution();
  //打印核心区面积和阈值，便于用日志核对调参效果。
  std::cout << "[CoveragePlanner]   内部核心区(D>=" << cfg_.interior_clearance
            << "m) 面积=" << area << "m^2" << std::endl;
  //核心区不足 1 m² 就放弃，避免生成"刚起步就得掉头"的碎片短段。注意门槛针对核心区，不是岛的总面积。
  if (area < 1.0) {
    return {};
  }
  // mask 已经按 island.label 限制过，这里不再重复比较 label；
  // 注意 island.label 是 OpenCV 连通分量编号，island.id 是排序后的序号，二者不同。
  //把筛好的掩码交给通用车道生成器：PCA 求主方向 → 按 lane_pitch_（为 0 时构造期取车辆 strictLanePitch()≈0.8925 m）铺道 → 每 0.1 m 采样并做 maskAtWorld + 双向 poseSafe → 
  // 生成段。island.id 只用于段的归属标记；require_label=false 因为标签已在 mask 中筛过——⚠️ 该函数内部标签分支实际比较 island_labels_ == island_id，若改成 true，
  // 排序号与 OpenCV 标签号不匹配会导致校验全失败。
  return generateLanes(mask, island.id, lane_pitch_, false);
}

// 把清扫段两端逐步向内收缩，直到用“实际子折线航向”计算出的起终点位姿安全。
// 为什么需要它：轮廓段在切分时用的是整条轮廓的切线航向，子折线首点的航向
// 可能不同；直接拿子折线首点作为 A* 起点会偶发“起点不安全”（expansions=0）。
// 收缩按 0.1m 步进，最多 200 次，避免在极端几何下死循环。
/*
trimSegmentToSafe 是清扫段进入排序/A* 连接之前的最后一道安全闸门。generateLanes() 和 buildContourSegments() 生成段后都会调用它。它要解决的问题是：
轮廓段切分时用整条轮廓的切线航向判断安全，但子折线首/末点的实际航向由子折线自己决定。直接把这个位姿交给 Hybrid A* 当起点，会偶发“起点不安全”，
A* 直接 expansions=0 失败。
它做四件事：
用当前折线的真实航向算起终点位姿，以 5 mm 净距检查；不安全就从两端每次向内缩 0.1 m（端点段太短则直接删掉该端点），最多 200 次。
把折线按 0.1 m 弧长重采样。
重采样会改变首点航向，所以再修剪一次端点，并检查全部内部位姿。
重算长度，短于 min_segment_length（默认 0.60 m）就整段丢弃。
输出：seg 原地被改写（centerline 被裁短并重采样，length 被更新）；返回 true 表示保留该段，false 表示丢弃，不做切分重试。
它做四件事：
用当前折线的真实航向算起终点位姿，以 5 mm 净距检查；不安全就从两端每次向内缩 0.1 m（端点段太短则直接删掉该端点），最多 200 次。
把折线按 0.1 m 弧长重采样。
重采样会改变首点航向，所以再修剪一次端点，并检查全部内部位姿。
重算长度，短于 min_segment_length（默认 0.60 m）就整段丢弃。
输出：seg 原地被改写（centerline 被裁短并重采样，length 被更新）；返回 true 表示保留该段，false 表示丢弃，不做切分重试。
*/
bool CoveragePlanner::trimSegmentToSafe(CleaningSegment & seg) const
{
  //取引用别名，后面所有收缩、重采样都直接作用在 seg.centerline 上，无需回写。
  Polyline & line = seg.centerline;
  if (line.size() < 2) {return false;}

  // 内部 lambda：把折线两端逐步向内收缩 0.1m，直到用当前折线航向计算出的起点/终点位姿安全。返回 false 表示无法收缩到安全。
  //内部 lambda，[&] 按引用捕获 grid_/vehicle_；参数 l 是引用，所以能原地收缩。它被复用两次：一次对原始折线，一次对重采样后的折线。
  const auto trim_ends = [&](Polyline & l) -> bool {
    //最多 200 轮，即单端最多内缩 20 m，避免极端几何下死循环。
      for (int iter = 0; iter < 200; ++iter) {
        //每轮开头复查点数：上一轮可能把首点 erase 掉，只剩 1 个点就无法再判断。
        if (l.size() < 2) {return false;}
        //把折线转成位姿序列。关键点：首点航向 = 首段方向，末点航向 = 末段方向，中间点 = 前后两段单位向量之和。这就是注释说的“按当前折线航向”，而不是原轮廓切线。
        auto poses = polylineToPoses(l);
        //对首尾位姿各做一次 poseSafe(..., 0.005)：车辆外廓所有采样点在 dist_forbidden_ 上的值必须 ≥ 5 mm
        const bool front_ok = grid_.poseSafe(poses.front(), vehicle_, 0.005);
        const bool back_ok = grid_.poseSafe(poses.back(), vehicle_, 0.005);
        //两端都安全即成功退出，不再裁剪。
        if (front_ok && back_ok) {return true;}
        //首端不安全：d 是从首点指向第二点的向量，即“向内”的方向。
        if (!front_ok) {
          const Vec2 d = l[1] - l[0];
          //首段剩余长度 ≤ 0.101 m（0.10 m 步长 + 1 mm 容差）时，再移 0.1 m 会留下零长甚至反向段，所以直接删掉整个首点；否则首点沿 d 前进 0.10 m，
          // 完成一次内缩。
          if (d.norm() <= 0.101) {
            l.erase(l.begin());
          } else {
            l.front() += d.normalized() * 0.10;
          }
        }
        //完首点后再次检查：可能只剩 1 个点。
        if (l.size() < 2) {return false;}
        //末端完全对称：d = l[n-2] - l.back() 指向前一个点；≤0.101 m 就 pop_back()，否则末点沿 d 移动 0.10 m。注意两端在同一轮里都会按需各缩一次。
        if (!back_ok) {
          const Vec2 d = l[l.size() - 2] - l.back();
          if (d.norm() <= 0.101) {
            l.pop_back();
          } else {
            l.back() += d.normalized() * 0.10;
          }
        }
      }
      //200 轮仍调不出安全端点 → 整段放弃。
      return false;
    };
    //第一次调用：对生成器给出的原始折线做端点收缩。
  if (!trim_ends(line)) {return false;}

  // 关键：最终路径会用 resamplePolyline(line, 0.1) 重新采样。
  // 重采样后首点的航向可能取的是“下一段”的方向，和原始首段不同，
  // 因此必须对重采样后的折线再做一次端点安全检查。
  //按弧长每 0.1 m 采一个点，强制包含首尾。若首段短于 0.1 m，第二个采样点会落到下一段上，首点航向随之改变——这正是上面注释的成因。
  line = resamplePolyline(line, 0.10);
  //|| 短路：点数不够就不调 lambda；否则对重采样后的折线再做一次端点收缩。
  if (line.size() < 2 || !trim_ends(line)) {return false;}
  //拿到最终会用于执行的 0.1 m 位姿序列。
  auto poses = polylineToPoses(line);
  // 内部点也要安全；若中间存在坏点，说明该段跨过了障碍拐角，保守丢弃。
  //不只查两端，内部每个点也以 5 mm 净距检查。中间出现坏点说明这一段跨过了障碍拐角，保守起见整段丢弃，而不是在坏点处再切成两段。
  for (const auto & p : poses) {
    if (!grid_.poseSafe(p, vehicle_, 0.005)) {return false;}
  }
  //裁剪和重采样后旧长度已失效，重新累加各小段欧氏距离。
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
/*
为一个 Island 生成沿禁行区等距边界的清扫段。它不是把整条轮廓直接作为一条路径，而是先提取边界，再按“车辆碰撞安全 + 曲率可执行”切成若干短折线；断开处交给 Hybrid A* 做转弯连接。
1. 整体思路
构造安全区域掩码
在本岛内，只保留距离禁行区 >= contour_offset 的格子（默认约 1.05 m）。这块区域的边界，就是靠近禁行区的沿边清扫位置。
提取轮廓
用 findContours 取所有边界，包括外轮廓和孔洞。孔洞可能来自树、建筑等障碍物。
过滤与规整
丢掉点数太少、面积太小的孔；用 approxPolyDP 去掉栅格锯齿；转成世界坐标、闭合、按固定步长重采样。
切分可执行段
沿重采样后的折线逐点检查：车辆安全外廓是否安全、局部曲率是否超过车辆最小转弯半径允许值。不安全或急弯处断开。
裁剪与输出
子段长度达标后，调用 trimSegmentToSafe() 做最后端点安全收缩，通过后才作为 CleaningSegment 输出。
关键理解：轮廓只是几何线索，真正输出的是一组车辆可以直接执行的平滑子段；段与段之间的非完整转弯由后续 Hybrid A* 负责。
*/
std::vector<CleaningSegment> CoveragePlanner::buildContourSegments(const Island & island)
{
  std::vector<CleaningSegment> out;
  //如果配置关闭沿边轮廓，直接返回空。
  if (!cfg_.enable_contour) {return out;}

  //② 构造 level 二值掩码
  cv::Mat1b level = cv::Mat1b::zeros(grid_.height(), grid_.width());  //新建一张和栅格同尺寸的 8 位单通道图，初始全 0。
  const cv::Mat1f & d = grid_.distForbidden();  //拿到禁区距离场的只读引用，单位是米。
  for (int r = 0; r < grid_.height(); ++r) {
    const int * lrow = island_labels_.ptr<int>(r);//当前行的岛标签；
    const float * drow = d.ptr<float>(r);         //当前行的距离值；
    uint8_t * mrow = level.ptr<uint8_t>(r);      //当前行要写入的掩码。用行指针比逐元素 at() 更快。
    for (int c = 0; c < grid_.width(); ++c) {
      //只有“属于当前岛”且“距离禁区不少于 contour_offset”的格子才置为 255。
      if (lrow[c] == island.label && drow[c] >= cfg_.contour_offset) {
        mrow[c] = 255;
      }
    }
  }
  if (cv::countNonZero(level) == 0) {return out;}

  // ③ 提取轮廓
  std::vector<std::vector<cv::Point>> contours;     //存放所有轮廓，每条轮廓是一串像素坐标。
  // RETR_LIST 取所有轮廓（外轮廓和孔洞），因为树/建筑可能形成内部孔洞；
  // CHAIN_APPROX_NONE 保留全部像素点，后续再按米制容差简化。
  cv::findContours(level, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
  //没有轮廓则退出。
  if (contours.empty()) {return out;}
  //④ 准备两个阈值
  // eps_px把米制简化容差换成像素。默认 0.12 m / 0.1 m = 1.2 px；下限 0.05 m 防止设置过小导致锯齿保留过多。
  // max_curvature最大允许曲率，等于最小转弯半径的倒数。max(0.1, ...) 防止半径为 0 时除零。
  const double eps_px = std::max(0.05, cfg_.contour_approx_eps) / grid_.resolution();
  const double max_curvature = 1.0 / std::max(0.1, vehicle_.planning_radius);

  for (const auto & contour : contours) {
    //像素点太少的轮廓通常是噪声或极小孔，直接跳过。
    if (contour.size() < 12) {continue;}
    // 跳过很小的孔洞（单棵树/灯杆）。这些位置的沿边段通常只有 1~2m， 却会制造大量断点；牛耕车道和相邻轮廓的扫幅通常已经能覆盖其周边。
    //把像素面积换算成平方米。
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
