# `coverage_planner.cpp` 代码解析

> 解析对象：`src/outdoor_coverage_planner/src/coverage_planner.cpp`（约 980 行）
> 关联头文件：`include/ocp/coverage_planner.hpp`、`geometry.hpp`、`planning_grid.hpp`、`vehicle_model.hpp`
> 整理日期：2026-12-05
>
> 本文重点回答三个问题：**操作的对象长什么样**、**为什么要这么做**、**每层代码的功能是什么**。

---

## 0. 阅读指引

源文件开头的注释已经给出建议阅读顺序——按 `plan()` 的调用链read：

```
buildIslands()
  → buildContourSegments() / buildInteriorLaneSegments()
  → buildTours()
  → 覆盖率栅格化与统计
```

全文按这四层组织。**核心设计**：清扫段的"几何生成"与"运动可行性"分离。

- 几何生成只回答"这块区域怎么扫"，输出 `CleaningSegment` 的中心线；
- 运动可行性由 `trimSegmentToSafe()`（端点安全）和 `HybridAStar`（曲率约束）在排序阶段统一保证；
- 某一段被判定不可执行时，只需丢弃或切分这一段，不影响其它区域的规划。

---

## 1. 一句话总览

这是一个**室外清扫车全覆盖路径规划器**的核心实现：输入地图、作业区多边形、禁区多边形和车辆模型，输出"先扫哪里、后扫哪里、中间怎么开过去"的完整路径，以及诚实的覆盖率与断点统计。

它要同时满足四类约束：

1. 刷盘扫过的区域覆盖尽可能多的可清扫目标区；
2. 车辆中心（base_link）全程可达且安全外廓不越界；
3. 转弯半径受限（规划用 R = 0.827 m，取 gz-sim 后端与运动学模型的较大值）；
4. 被建筑/围墙物理隔断的区域**不伪造连接**，而是显式报告断点。

---

## 2. 操作的对象长什么样

整条数据流是五层递进的结构：

```mermaid
graph LR
    A["map / work_area / prohibited / vehicle"] --> B["PlanningGrid 0.1m 掩码 + 距离场"]
    B --> C["Island 分区"]
    C --> D["CleaningSegment 沿边 + 内部"]
    D --> E["Tour 排序 + Hybrid A*"]
    E --> F["CoveragePlannerResult 覆盖率统计"]
```

### 2.1 `PlanningGrid`：0.1 m 精细栅格与几张关键图

`PlanningGrid` 把地图、作业区、禁区、障碍统一光栅化到 0.1 m 网格。规划器直接操作的是以下几种图：

| 类型 | 名称 | 含义 |
|---|---|---|
| `cv::Mat1b`（0/255） | `centerSeedMask()` | 车辆中心可到达的种子区：到禁行区 ≥ 刷半宽 + 0.5 m ≈ 0.996 m |
| `cv::Mat1b`（0/255） | `targetMask()` | 刷盘可安全扫到的目标区：到禁行区 ≥ 0.5 m |
| `cv::Mat1b`（0/255） | `island_labels_` | `connectedComponentsWithStats` 的标签图：0=背景，1,2,3…=分区编号 |
| `cv::Mat1f`（米） | `distForbidden()` | 到禁行区的**有符号距离场**：自由区为正，禁区为负，零等值线是边界 |

坐标换算互逆：`cellCenter(col,row) = origin + (col+0.5, row+0.5)·res`，`worldToGrid()` 里对应 `-0.5`。整数索引指的是格子左上角，采样点要落在格子中心，所以偏半格；两边改动必须同步。

为什么用距离场而不是逐位姿做多边形相交：安全外廓是不规则凸多边形，直接相交计算量太大；预计算距离场后任意点只需双线性采样，快且足够精确。

### 2.2 `Island`：分区

```cpp
struct Island {
  int label;        // OpenCV 连通分量编号（原始编号）
  int id;           // 按面积降序重新编号后的序号
  double area;      // m²，= 像素数 × res²
  Vec2 centroid;    // 世界坐标（已从栅格坐标转换回来）
  cv::Rect bbox;    // 栅格坐标系下的包围盒
};
```

**为什么按 `centerSeed` 而不是 `target` 分区**：`target` 只要求刷盘能扫到，可能包含车辆中心根本进不去的窄缝；按 `centerSeed` 分区才能保证每块内部存在车辆真正能走的中心线。

**为什么 8 连通**：安全距离已由 `centerSeed` 阈值保证，允许斜向通过可以避免把一条本可通行的斜向走廊切成两半。

面积小于 `min_island_area = 2.0 m²` 的分区丢弃，其余按面积降序排序并重编号——大区优先规划。

### 2.3 `CleaningSegment`：清扫段

```cpp
struct CleaningSegment {
  int id = -1;
  int island_id = -1;
  bool is_contour = false;   // true=沿边轮廓，false=内部牛耕直道
  Polyline centerline;       // std::vector<Vec2>，世界坐标点列
  double length = 0.0;
};
```

关键语义：

- `centerline` 是**车辆 base_link 的轨迹**，不是刷盘轨迹。刷盘在车头（相对 base_link 前方约 0.4 m），覆盖带要按车头朝向偏移。
- **方向不存段里**。执行时由调度阶段的 `reversed` 标志决定正扫还是反扫，同一份几何可双向使用，无需复制两份数据。
- 段可以是直线（`generateLanes` 生成，两点）或弯曲折线（`buildContourSegments` 生成，多点）。

### 2.4 `Tour` / `PathSample`：一条 leg 的完整路径

```cpp
struct PathSample {
  Pose2 pose;        // x, y, yaw（世界坐标 + 航向角）
  double s;          // 从 tour 起点累计的弧长
  PathPointType type;// CLEAN 或 TRANSIT
  int segment_id;    // 所属清扫段；TRANSIT 点为 -1
};

struct Tour {
  int id, island_id;
  std::vector<PathSample> samples;   // 0.1 m 等间距位姿序列
  std::vector<int> sequence;         // 实际执行的段 id 顺序
  double cleaning_length, transit_length, total_length;
  bool complete;                     // 该分区所有段是否都执行完
  bool disconnected_start;           // 本 leg 起点与上一条 leg 不连通
  std::vector<int> unreachable_segments;
};
```

**`leg` 的概念很重要**：一个分区可能输出多条 tour，每条 tour 对应一条物理上连续可行驶的路线。地图被隔断时，规划器结束当前 leg、标记 `disconnected_start`，提示需要人工/拖车转移，而不是穿越障碍硬连。

### 2.5 `CoveragePlannerResult`：最终结果

包含：`tours`、`segments`、`covered_mask`（刷盘覆盖掩码，0/255）、`target_area`、`covered_area`、`coverage_ratio`，以及岛数、leg 数、断点数、各段数、总长度、估计时间等统计。

`plan()` 用 `cv::Mat` 浅拷贝让 `result_covered_` 与 `result.covered_mask` 共享同一块缓冲区，`buildTours()` 里陆续画上的扫幅会直接出现在最终结果里，省去大量参数传递和最后再合并一遍掩码。

---

## 3. 那些距离阈值为什么是这些数

配置文件里的 0.5 / 1.05 / 1.546 / 1.60 不是拍脑袋，而是一组**耦合的几何量**：

| 量 | 数值 | 来源 | 用途 |
|---|---|---|---|
| `safety_distance` | 0.50 m | 车辆模型，实体外廓到障碍的净距 | 定义 target：刷盘可安全扫到 |
| 刷半宽 | 0.496245 m | 0.305245（刷心横距）+ 0.191（刷半径） | 定义 centerSeed：车中心可到达 |
| `contour_offset` | 1.05 m | 0.496 + 0.5 + 约 0.054 m 栅格/曲率裕量 | 沿边清扫的等值线位置 |
| 轮廓扫幅外缘 | 1.546 m | 1.05 + 0.496 | 外圈覆盖的最外边界 |
| `interior_clearance` | 1.60 m | 1.546 + 约 0.054 m 间隙 | 内部牛耕核心区起点 |
| `lane_pitch` | 0.89249 m | 扫幅 0.99249 − 重叠 0.10 | 相邻车道间距，保证 ≥100 mm 重叠 |

剖面示意（从禁行区边界向作业区内部走）：

```
D=0        D=0.5       D≈0.996   D=1.05        D=1.546   D=1.60
 |----------|-----------|---------|-------------|---------|-----→ 作业区内部
 禁行区      target     centerSeed 轮廓中心线     扫幅外缘    内部牛耕核心区
 边界                   边界                               起点
```

**为什么把清扫分成"沿边轮廓 + 内部牛耕"两套**：外圈在离禁行区 1.05 m 的等距线上走，刷盘外缘到 1.546 m；内部牛耕只在 D ≥ 1.60 m 的核心区生成。两者空间上互斥，这是规划器控制总路径长度与重复覆盖率的主要手段——外圈靠轮廓贴边，内圈靠牛耕高效扫，互不重复也不留明显缝隙（只留约 5.4 cm 离散余量）。如果直接沿 `centerSeed` 边界走，车体离障碍太近，所以轮廓要内缩到 1.05 m。

**为什么行距用 0.89249 m 而不是配置里的 0.9 m**：JSON 推荐行距 0.9 m 是按 1.0 m 名义清扫宽度算的，但真实双前刷外包络只有 0.99249 m，0.9 m 间距仅剩 92.49 mm 重叠，不满足 100 mm 要求。所以 `lane_pitch = 0` 时回退到 `vehicle.strictLanePitch() = 0.89249 m`。

---

## 4. `plan()` 的总流程

```mermaid
graph TD
    A["1 buildIslands<br/>centerSeed 8 连通分区"] --> B["2 生成清扫段<br/>沿边轮廓 + 内部牛耕"]
    B --> C["3 buildTours<br/>方向预筛 → 贪心 → Hybrid A*"]
    C --> D["4 覆盖栅格化与统计<br/>covered ∩ target"]
```

`plan()` 的具体步骤：

1. 初始化 `covered_mask`，与成员 `result_covered_` 共享缓冲区；
2. `buildIslands()`，记录 `island_count`；
3. 遍历每个岛：
   - `buildContourSegments()` + `buildInteriorLaneSegments()`；
   - 给所有段分配全局递增的 `id`，追加到 `result.segments`；
   - `buildTours()` 得到若干条 leg；
   - 合并长度、时间、段数、断点数等统计；
4. 覆盖率：`target_area = count(target)·res²`，`covered_area = count(target ∩ covered)·res²`，`coverage_ratio = covered_area / target_area`。分母只算"刷盘能安全扫到"的区域，避免把车辆根本不能靠近的边界算成漏扫。

注意：分区之间**不强行连接**。

---

## 5. 函数逐层解析

### 5.1 匿名命名空间的三个工具函数

| 函数 | 功能 | 为什么这么做 |
|---|---|---|
| `maskToWorldPoints` | 掩码非零像素中心 → `vector<Vec2>` 世界坐标 | 先 `countNonZero` + `reserve`，避免循环内 realloc；用 `ptr(row)` 而不是 `at()`，兼容 ROI 子矩阵的行 padding |
| `maskAtWorld` | 世界点 → 最近格中心 → 查掩码 | 必须 `lround` 四舍五入，不能用 `static_cast<int>` 截断（会系统性偏半格、负坐标行为不一致）；半格宽容度能避免边界锯齿把车道切碎，但精确贴边要靠距离场 |
| `labelMask` | 从标签图抠出单个分区的 0/255 掩码 | 后续所有消费者都按"非零为真"读派生二值掩码 |

注意两类掩码里 `0` 的含义不同：原始占据图 `MapData::gray` 的 0 表示障碍；派生二值掩码的 0 表示背景/不属于。

### 5.2 构造函数

- `lane_pitch_ = cfg.lane_pitch > 1e-6 ? cfg.lane_pitch : vehicle.strictLanePitch()`：0 是哨兵值；
- 同步 Hybrid A* 参数：`clearance_margin = 0.01`（基元内部）、`start_goal_margin = 0.005`（起终点）、`max_plan_time_sec ≥ 6.0`、`max_expansions ≥ 500000`。

**这不是放宽安全距离**，而是给同一张有符号距离场设两个检查门槛：贴边轮廓段的端点本身只剩几厘米净距，端点也要求 1 cm 会让合法贴边段没法当转场端点；但转场基元内部和终点插值还会继续吃掉净距，那里必须保持 1 cm。时间/节点上限用 `std::max` 抬高，是为了避免调用者漏改 `cfg.astar` 时，长距离转场 2 秒就放弃。

### 5.3 `principalDirection`：PCA 求主方向

标准 2×2 PCA：先求质心，累加 `cxx / cxy / cyy`（不除以 N，因为只取特征向量方向，整体正比例缩放不影响结果），然后

```
θ = ½ · atan2(2·cxy, cxx − cyy)
u = (cosθ, sinθ)
```

`atan2` 能正确处理象限且在 `cxx == cyy` 时不除零。特征向量有符号歧义，最后统一为"x 分量为正，x≈0 时 y 为正"，保证结果可复现。

**为什么不用固定 0°/90°**：作业区通常是不规则多边形，沿长轴布车道，车道数最少、转弯最少；PCA 对栅格噪声不敏感。

### 5.4 `buildIslands`：连通分区

源码位置：`src/outdoor_coverage_planner/src/coverage_planner.cpp:183-223`。

**一句话总览**：把"车辆中心可到达区域"这张二值图切成若干互不连通的块（island），丢掉太小的，按面积从大到小编号，存进成员变量。函数返回 `void`，不生成任何路径，只产出后续步骤要用的分区清单和一张标签图。

#### 5.4.1 数据怎么流动

```mermaid
graph LR
    A["centerSeedMask()<br/>cv::Mat1b · 0/255 · 0.1m"] --> B["connectedComponentsWithStats<br/>8 连通 · CV_32S · 返回 n"]
    B --> C1["labels · Mat1i<br/>H×W · 0背景 1..n-1"]
    B --> C2["stats · Mat1i<br/>n×5 · L T W H AREA"]
    B --> C3["centroids · Mat<br/>n×2 double · 栅格坐标"]
    C1 --> D["Island 对象<br/>label / id / area / centroid / bbox"]
    C2 --> D
    C3 --> D
    D --> E["islands_ 按面积降序<br/>island_labels_ 标签图"]
```

#### 5.4.2 输入：`grid_.centerSeedMask()`

一张 `cv::Mat1b` 二值图（0/255，0.1 m 分辨率）。非零像素表示"车辆中心 base_link 能安全放置的位置"，即到禁行区距离 ≥ 刷半宽 + 0.5 m ≈ 0.996 m。

注意它**不是** `targetMask()`：后者只要求刷盘能扫到（≥ 0.5 m），里面可能包含车辆中心根本进不去的窄缝。按 `centerSeed` 分区，才能保证每块内部存在车辆真正能走的中心线。

#### 5.4.3 三个输出对象（OpenCV 一次调用同时产出）

| 对象 | 类型 | 形状与内容 |
|---|---|---|
| `labels` | `cv::Mat1i` = `Mat_<int>` | 和输入同尺寸（H×W）。每个像素写入所属分量编号：`0` = 背景，`1…n-1` = 各连通块 |
| `stats` | `cv::Mat1i` | n 行 × 5 列，第 0 行是背景。列为 `CC_STAT_LEFT/TOP/WIDTH/HEIGHT/AREA`，单位都是**像素** |
| `centroids` | `cv::Mat`（CV_64F） | n 行 × 2 列，`at<double>(i,0)` 是列 x，`at<double>(i,1)` 是行 y。是**栅格坐标系下的亚像素质心** |

`n` 是标签总数（含背景），所以循环从 `i = 1` 开始，跳过背景。

`8` 是连通性：斜对角也算相邻。安全距离已经由 `centerSeed` 阈值保证，允许斜向通过可以避免把一条本可通行的斜走廊切成两半。

#### 5.4.4 `Island` 对象

定义在 `include/ocp/coverage_planner.hpp:165-172`：

```cpp
struct Island {
  int label = -1;       // OpenCV 原始连通分量编号
  int id = -1;          // 面积排序后的新编号
  double area = 0.0;    // m²
  Vec2 centroid;        // 世界坐标，米
  cv::Rect bbox;        // 栅格坐标，像素
};
```

两个编号体系并存：`label` 必须和标签图 `island_labels_` 对应，用来从图中抠出本岛掩码；`id` 是规划阶段对外使用的序号，`CleaningSegment::island_id`、`Tour::island_id` 引用的都是它。

#### 5.4.5 逐段做了什么

- `island_labels_ = labels;` — `cv::Mat` 是引用计数浅拷贝，共享缓冲区。标签图被保存下来，供 `generateLanes(..., require_label=true)` 检查采样点是否仍在同一岛内。
- `islands_.clear();` — 保证函数可重复调用，结果幂等。
- `area = 像素数 × res²` — `res = 0.1 m`，所以 1 像素 = 0.01 m²；阈值 2.0 m² 相当于 200 像素。
- `if (isl.area < cfg_.min_island_area) continue;` — 小岛**完全不进入 vector**，后续 `plan()` 只遍历 `islands_`，因此这些区域不会产生任何清扫段，最终会留在 `target` 里算作漏扫。
- `bbox` 用 `Rect(L, T, W, H)` 包住连通块的外接矩形，始终是栅格像素坐标。
- `centroid` 先被赋成栅格坐标，再经 `lround` → `cellCenter` 转成世界坐标。这是唯一一个转成世界坐标的几何量。
- `isl.id = islands_.size()`（第 207 行）存的是 push 之前的临时下标，排序后第 214 行会**全部覆盖**——这行是冗余的，无害但可删。

#### 5.4.6 质心为什么必须 `lround` + `cellCenter`

`centroids` 返回的是亚像素值（比如列 2.3），它悬在两个格子之间；而后续所有几何操作都以格中心为基准。所以要四舍五入到真实格子索引，再换算成世界坐标：

```
centroids.col = 2.3（位于格子 2 和格子 3 之间）
lround(2.3) = 2  →  取格子 2
cellCenter(2).x = origin.x + (2 + 0.5) × 0.1 = origin.x + 0.25 m
```

`cellCenter(col,row) = origin + (col+0.5, row+0.5) × res`，与 `worldToGrid()` 严格互逆。整数索引指的是格子左上角，采样点要落在格子中心，所以偏半格。这里用 `lround` 而不是 `static_cast<int>` 截断，是为了避免系统性偏半格（截断对负坐标行为也不一致）。

#### 5.4.7 结果是什么

函数返回 `void`，结果全写在两个成员变量里，同时打印到控制台：

- `island_labels_`：标签图，`0` 为背景，`1…n-1` 为连通块编号（**保持 OpenCV 原始编号，不随排序改变**）。
- `islands_`：`vector<Island>`，只包含面积 ≥ 2.0 m² 的岛，按 `area` **降序**排列，`id` 已被重编为 `0, 1, 2…`。
- 控制台输出形如：

```
[CoveragePlanner] 检测到 4 个面积 >= 2m^2 的可达分区
  分区 0: area=183.4m^2, centroid=(12.35, 8.70)
  分区 1: area=57.12m^2, centroid=(3.05, 19.4)
  ...
```

随后 `plan()` 按这个顺序遍历 `islands_`，为每个岛生成沿边轮廓段 + 内部牛耕段，再排序连接成 tour。所以"大区优先"体现在**处理顺序**上，而不是最终路径的物理位置。

#### 5.4.8 三个值得记住的点

1. **`label` ≠ `id`**：前者是连通分量的原始身份（和标签图绑定），后者是面积排序后的调度序号。写调试信息时别混用。
2. **坐标不统一**：`bbox` 留在栅格像素坐标，`centroid` 换成世界坐标（米）。这是刻意的——抠图用像素框，路径规划用米。
3. **面积过滤有代价**：被 `continue` 掉的小岛不会进入 `islands_`，`plan()` 完全不会处理它们，其像素仍留在 `targetMask` 里，最终拉低 `coverage_ratio`。如果发现覆盖率莫名上不去，先检查是不是 `min_island_area` 设大了。

#### 5.4.9 逐语句深挖

> 本节把 `buildIslands()` 中各条语句涉及的 C++ / OpenCV 机制单独拆开讲，是 5.4.1~5.4.8 的补充。

##### 5.4.9.1 三个局部 `Mat` 变量：不是常量，定义与赋值分离

```cpp
cv::Mat1i labels;
cv::Mat1i stats;
cv::Mat centroids;
```

这三行在函数体开头（原始实现 `coverage_planner.cpp:185-187`；当前文件因补充注释行号已后移）。三个都是**普通局部自动变量，没有任何 `const` 修饰**。真正的常量是下一行的 `const int n`。

这里只调用了 `cv::Mat` 的默认构造函数，得到三个空的**对象头**（`rows=0`、`data=nullptr`），此时还没有任何像素数据。作用域从函数开头到函数结束。

赋值发生在 `cv::connectedComponentsWithStats(...)` 调用**内部**。它们不是通过 `=` 赋值的：这三个参数是 OpenCV 的 `OutputArray`（输出参数），函数内部为它们各自分配缓冲区并写入数据。

| 变量 | 类型 | 由谁分配 | 形状 / 元素类型 |
|---|---|---|---|
| `labels` | `cv::Mat1i`（即 `Mat_<int>`） | OpenCV 函数内部 | H×W，CV_32S |
| `stats` | `cv::Mat1i` | OpenCV 函数内部 | n×5，CV_32S |
| `centroids` | `cv::Mat` | OpenCV 函数内部 | n×2，CV_64F（double） |

`centroids` 用 `cv::Mat` 而不是 `cv::Mat1i`，是因为质心是 double：`ltype = CV_32S` 只约束标签图和统计表，质心固定是 CV_64F，必须用通用 `cv::Mat` 配 `at<double>()` 读取。`stats` 用 `Mat1i` 则是因为它要用类型安全的 `operator()`，也就是 `stats(i, cv::CC_STAT_AREA)`。

生命周期：`labels` 经 `island_labels_ = labels` 浅拷贝给成员，函数返回后仍存活；`stats` / `centroids` 没有存进任何成员，函数返回时引用计数归零、缓冲区释放。一句话概括：**栈上定义的只是三个 `cv::Mat` 对象头，真正的数据由 OpenCV 在堆上分配，其中只有 `labels` 的数据通过浅拷贝活到了函数之外。**

##### 5.4.9.2 什么是浅拷贝

`cv::Mat` 内部由两层组成：

- **对象头**：几十字节，存 `rows`、`cols`、`data` 指针、引用计数指针等元信息，在栈上（或作为成员在对象里）。
- **像素缓冲区**：真正的数据，在堆上。一张 1000×1000 的 `Mat1i` 就是 4 MB。

**浅拷贝**只复制对象头，把 `data` 指针原样抄过去——两个 `cv::Mat` 变量指向同一块堆数据，`O(1)` 完成，不碰那 4 MB。**深拷贝**（`clone()`）重新分配缓冲区并逐字节复制，`O(图像大小)`。

引用计数配合浅拷贝的流程：

1. `labels` 被 OpenCV 填充后，缓冲区引用计数 = 1。
2. `island_labels_ = labels;` 浅拷贝，计数变成 2。
3. 函数返回，`labels` 局部变量析构，计数减到 1——**不释放**缓冲区，因为成员还引用着它。
4. `CoveragePlanner` 对象析构时，`island_labels_` 析构，计数归零，缓冲区才真正释放。

**关键坑**：OpenCV 的 `Mat` **不是写时复制（copy-on-write）**。浅拷贝之后两个变量是同一块数据的两个入口：

```cpp
island_labels_ = labels;
island_labels_.at<int>(0, 0) = 7;   // labels.at<int>(0,0) 也变成 7
```

要独立副本必须显式深拷贝：`island_labels_ = labels.clone();` 或 `labels.copyTo(island_labels_);`。这跟 `std::vector` 不同——`vector` 的 `b = a` 是深拷贝，会复制全部元素。浅拷贝 + 引用计数是 `cv::Mat` 特意设计的内存模型。

##### 5.4.9.3 `const int n = cv::connectedComponentsWithStats(...)` 逐参数解剖

函数原型：

```cpp
int cv::connectedComponentsWithStats(
    cv::InputArray  image,       // 8-bit 单通道二值图
    cv::OutputArray labels,      // 标签图
    cv::OutputArray stats,       // 统计表
    cv::OutputArray centroids,   // 质心表
    int connectivity = 8,        // 连通性
    int ltype = CV_32S           // 标签类型
);
```

| 组成 | 角色 |
|---|---|
| `const int n` | 返回值：标签总数，**包含背景 0**，故 n ≥ 1。`const` 表示初始化后不应改动 |
| `grid_.centerSeedMask()` | 输入：`const cv::Mat1b&`，8-bit 单通道二值图，非零像素 = 车辆中心可安全放置 |
| `labels` | 输出：H×W，CV_32S，0=背景，1..n-1=分区 |
| `stats` | 输出：n×5，CV_32S，五列为 L / T / W / H / AREA，单位像素；第 0 行是背景 |
| `centroids` | 输出：n×2，CV_64F，亚像素质心（栅格坐标）；第 0 行是背景质心，无意义 |
| `8` | connectivity：8 连通，斜对角也算相邻 |
| `CV_32S` | ltype：标签元素类型；可选 `CV_16U`；**不约束** stats / centroids |

返回值含背景，所以循环写成 `for (int i = 1; i < n; ++i)`——从 1 开始跳过背景，到 `n-1` 结束。

函数内部只扫描两遍：

1. **第一遍**：逐像素扫描前景，打临时标签；遇到已标记邻居时记录等价关系，用并查集合并。
2. **第二遍**：把等价类归一为最终标签，同时累加每类的像素数、坐标和、最小/最大行列（得到包围盒），最后用坐标和 ÷ 像素数得到质心。

所以它比"先调 `connectedComponents()`，再自己逐个分量统计"高效得多——后者要多扫一遍图。

##### 5.4.9.4 `islands_.clear()`：定义位置与作用

定义在 `include/ocp/coverage_planner.hpp:173`，是 `CoveragePlanner` 类的**私有成员变量**：

```cpp
private:
  // ---- 分区 ----
  struct Island { ... };
  std::vector<Island> islands_;   // ← 第 173 行
  cv::Mat1i island_labels_;
```

`clear()` 销毁容器里所有 `Island` 对象，把 `size()` 归零，但**保留已分配的 capacity**（内存不还给系统，下次 `push_back` 可直接复用）。

必须先清空的原因：**`buildIslands()` 可能被多次调用**——调整参数后重新规划、同一个 planner 对象处理新地图。不清空的话新分区会追加到旧分区后面，`plan()` 会对已不存在的旧岛重复生成路径。清空之后函数才是幂等的。

补充细节：

- `clear()` 只清 `islands_`，不动 `island_labels_`。但下一行 `connectedComponentsWithStats` 会重新填 `labels` 并重新赋值给 `island_labels_`，两者总是同步重建。
- 若所有连通块都小于 `min_island_area`，`islands_` 清空后保持为空，`plan()` 的循环不执行，`result.island_count = 0`、覆盖率为 0，不会崩溃。
- 作为成员它有双重身份：`buildIslands()` 的**输出**（分区清单）和 `plan()` 的**输入**（遍历源），把第一步和后续步骤串起来。

##### 5.4.9.5 `Island isl;`：类型定义与默认初值

`Island` 定义在 `include/ocp/coverage_planner.hpp:165-172`，是 `CoveragePlanner` 类的**私有嵌套结构体**（不是全局类型）：

```cpp
class CoveragePlanner {
public:
  ...
private:
  // ---- 分区 ----
  struct Island
  {
    int label = -1;      // OpenCV 连通分量原始编号
    int id = -1;         // 面积排序后的新编号
    double area = 0.0;   // m²
    Vec2 centroid;       // 世界坐标（米）
    cv::Rect bbox;       // 栅格坐标（像素）
  };
  std::vector<Island> islands_;
  ...
};
```

`Island isl;` 在 `for` 循环体内（原始实现 `coverage_planner.cpp:195`）创建**局部自动变量**（栈上对象），调用默认构造函数。因为有默认成员初始化器，构造后初值是：

| 字段 | 初值 | 来源 |
|---|---|---|
| `label` | `-1` | `int label = -1;` |
| `id` | `-1` | `int id = -1;` |
| `area` | `0.0` | `double area = 0.0;` |
| `centroid` | `(0.0, 0.0)` | `Vec2` 的成员 `x = 0.0; y = 0.0;`（`geometry.hpp:29-32`） |
| `bbox` | 空矩形（全 0） | `cv::Rect` 默认构造 |

随后几行逐个覆盖默认值：`isl.label = i`、`isl.area = ...`、`isl.bbox = ...`、`isl.centroid = ...`、`isl.id = ...`，最后 `islands_.push_back(isl)` 把这个填好的对象**按值拷贝**进容器。

定义成私有的原因：`Island` 只是规划器内部流转的中间数据，外部通过 `CoveragePlannerResult` 拿到的是 `Tour`、`CleaningSegment` 和统计值。放进 `private` 可以限制接口面；代价是外部写不了 `ocp::Island x;`（类型不可见），但这里也不需要。

##### 5.4.9.6 `isl.bbox = cv::Rect(...)`：四列拼成外接矩形

```cpp
isl.bbox = cv::Rect(stats(i, cv::CC_STAT_LEFT), stats(i, cv::CC_STAT_TOP),
    stats(i, cv::CC_STAT_WIDTH), stats(i, cv::CC_STAT_HEIGHT));
```

`cv::Rect` 的构造函数是 `Rect(x, y, width, height)`——左上角坐标 + 宽高。四个值正好来自 `stats` 的第 `i` 行：

| `stats` 常量 | 列号 | 含义 | 对应 `Rect` 参数 |
|---|---|---|---|
| `CC_STAT_LEFT` | 0 | 连通块最左列的列索引 | `x` |
| `CC_STAT_TOP` | 1 | 连通块最上行的行索引 | `y` |
| `CC_STAT_WIDTH` | 2 | 横向跨了几列 | `width` |
| `CC_STAT_HEIGHT` | 3 | 纵向跨了几行 | `height` |

`stats(i, ...)` 是 `cv::Mat_<int>` 的 `operator()(row, col)` 访问——第一个参数是**标签号**，第二个是**列号**。所以 `stats(i, cv::CC_STAT_AREA)` 取的是第 `i` 个连通块的面积。

结果 `isl.bbox` 是能框住该连通块所有像素的最小外接矩形，坐标单位是**像素（栅格索引）**，左上角为原点，`x` 向右是列，`y` 向下是行。

**和 `area` 的区别**：`area` 乘了 `res²` 变成平方米，而 `bbox` 完全没换算。这不是遗漏——面积要和配置阈值 `min_island_area`（m²）比较，而矩形坐标要直接用来索引标签图 `island_labels_`。

**当前项目里 `bbox` 其实没有被消费**：搜索整个 `src/outdoor_coverage_planner`，`Island::bbox` 只在 hpp:171 定义、在 cpp 里赋值，没有任何地方读取它。后续 `buildContourSegments()` / `buildInteriorLaneSegments()` 用的是标签图和距离场，不是 bbox。所以这行目前是**预留字段**——为将来做局部裁剪（比如只在 bbox 范围内扫描像素以加速）留的口子。删掉它不影响现有规划结果，但保留着也没坏处（赋值成本可忽略）。

### 5.5 `generateLanes`：牛耕车道的通用生成器

内部车道与补扫车道共用这个函数。分三个阶段：

1. **定方向**：`maskToWorldPoints` 取样本（少于 20 点直接返回），PCA 求 `u`（车道方向），`v = u.leftPerp()`（换道方向）；求点在 (u,v) 下的包围范围。
2. **铺车道**：按 `pitch` 沿 v 方向铺 `lane_count` 条车道；每条沿 u 方向每 0.1 m 采样，逐点检查三个条件：
   - 在给定掩码内；
   - `require_label` 为真时，采样点必须属于指定岛的 label；
   - **正反两个航向都 `poseSafe(..., 0.02)` 通过**——这样排序阶段可自由选方向，不用回头裁剪。
3. **切成段**：取连续有效区间，两端各缩 `lane_end_margin = 0.25 m` 给连接器留转弯空间；长度不足 `min_segment_length = 0.60 m` 的碎片丢弃；最后过 `trimSegmentToSafe()`。

### 5.6 `buildInteriorLaneSegments`：内部核心区车道

构造掩码 = 本岛 label 且 `distForbidden >= interior_clearance (1.60 m)`；面积 ≥ 1.0 m² 才调用 `generateLanes(mask, island.id, lane_pitch_, false)`。外圈由轮廓负责，两者空间互斥，避免重复清扫。

### 5.7 `trimSegmentToSafe`：端点安全裁剪

两段折线都必须经过它。做法：

1. 用"当前折线的实际航向"计算首尾位姿，若不安全则每次向内缩 0.1 m（最多 200 次）；
2. 缩小后先 `resamplePolyline(line, 0.10)`，**再查一遍端点**——重采样会改变首点航向；
3. 逐点检查内部所有位姿（中间有坏点说明跨过了障碍拐角，保守丢弃）；
4. 更新长度，不足 `min_segment_length` 则拒绝。

**为什么需要**：轮廓切段时用的是整条轮廓的切线航向，子折线首点的航向可能不同；直接拿子折线首点当 A* 起点会偶发"起点不安全、expansions=0"。

### 5.8 `buildContourSegments`：沿边轮廓清扫段

1. 在 `level` 图上取本岛内 `distForbidden >= contour_offset (1.05 m)` 的像素；
2. `findContours(RETR_LIST, CHAIN_APPROX_NONE)`——取外轮廓和所有孔洞（树/建筑可能形成内部孔洞），保留全部像素点；
3. 过滤点数 < 12、面积小于 `min_contour_area` 的小孔（单棵树/灯杆，沿边段只有 1~2 m 却制造大量断点，周围通常已被牛耕段和相邻轮廓覆盖）；
4. `approxPolyDP` 去栅格锯齿 → 转世界坐标 → 首尾距离 > 0.3 m 时闭合；
5. 0.15 m 重采样；
6. 边走边检查"安全 + 曲率"：曲率 `κ = |Δθ| / Δs > (1/R)·1.02` 就断开；
7. 得到的可执行子段（长度 ≥ `min_contour_length = 0.6 m`）过 `trimSegmentToSafe()` 后输出。

段间转弯交给 Hybrid A*，**不要求一条轮廓一整段可执行**。

### 5.9 方向与位姿的辅助函数

- `orientedPoses(seg, reversed)`：按方向反转折线 → 0.1 m 重采样 → `polylineToPoses`（每点航向取相邻线段平均方向）；
- `startPoseOf` / `endPoseOf`：不重采样，直接取端点航向，用于排序阶段估算代价；真正执行时用 `orientedPoses` 的结果。

### 5.10 覆盖栅格化

- `rasterizeSwath(a, b, covered)`：传入的是 base_link 的起终点 `a→b`，调用 `vehicle.brushSwathCorners(a,b)` 得到车头刷盘的外包矩形（纵向从 `a + brushRearOffset` 到 `b + brushFrontOffset`，横向半宽 `brushHalfWidth()`），再 `fillConvexPoly` 填 255。**不能简单把 a、b 各向两侧扩半宽**，因为刷盘在车头。
- `rasterizeTransitSwath(poses, covered)`：转场可能包含倒车。用 `d = p2 − p1` 与 `p1.direction()` 的点积判断前进/倒车，倒车时交换端点，保证扫幅按**车头朝向**而非运动方向偏移。`count_transit_coverage = false` 时直接跳过。
- `appendCleaningSegment(seg, reversed, tour, covered)`：
  - 覆盖用**未重采样**的原始折线逐子段画矩形，避免直车道拆成大量小矩形后在边界拼出锯齿；
  - 路径记录用 0.1 m 重采样，跳过与上段终点重合（< 1e-3 m）的点；
  - 每点写 `CLEAN` 类型、`segment_id`、累计弧长 `s`；累加 `cleaning_length` 和 `sequence`。

### 5.11 `buildTours`：排序与连接

三个阶段：

**阶段 1 · 方向预筛**：安全外廓前后不对称，每段正反各跑一遍 `segmentDirectionSafe`（0.1 m 重采样后逐点 `poseSafe(..., 0.005)`）。两个方向都不安全的段记入 `permanently_unreachable`，不参与排序。

**阶段 2 · 开启新 leg**：

- 第一条 leg：无配置起点时按 `cost = x − 0.2·y` 选最左段，形成从左往右的牛耕顺序；
- 有 `start_pose` 时按 `距离 + 0.4·|Δyaw|` 选首段，并先用 A* 接入起点（失败只告警，仍从首段开始）；
- 后续 leg：从上一 leg 终点附近开始，按 `距离 + 1.5·|Δyaw|` 选种子段，并标记新 leg 的 `disconnected_start = true`。

首段直接执行，不需要连接器。

**阶段 3 · 贪心扩展**：

- 对所有剩余段的合法方向，按 `cost = 距离 + 1.5·|Δyaw|` 排序。航向权重必须足够大：相邻轮廓段端点可能几乎重合但航向差 180°，只看距离会选到需要原地掉头的方向。
- 若最近候选距离 > `max_leg_transit = 20.0 m`，结束当前 leg（再远的 A* 搜索既慢又容易失败）。
- 只试最近 **8 个**候选；端点距离 < 1 mm 且航向差 < 0.05 rad 时直接相连（无需 A*），否则用 Hybrid A* 验证连通性。
- 8 个候选全失败也结束当前 leg，输出 `complete = false`，从上一 leg 终点附近重新起一条 leg。
- 转场路径（TRANSIT 点）和清扫段依次写入 `tour.samples`，同时把转场扫幅画进覆盖掩码。

收尾：把 `permanently_unreachable` 挂到最后一条 tour 上。

**分 leg 是这里最重要的取舍**：地图可能被建筑/围墙物理隔断，强行用一条路径连接会穿越障碍；规划器不伪造连接，而是显式输出断点，提示需要人工/拖车转移。

### 5.12 其余函数

- `gapFill()`：预留的补扫入口，当前为空实现；漏扫只在统计层的 `uncovered_area` 报告，确实有较大漏扫块时建议调细行距/轮廓。
- `estimateTime()`：`total_length / v`，其中 `v = (min_speed + max_speed)/2 = 0.4 m/s`。
- `plan()`：总装配，见第 4 节。

---

## 6. 贯穿全局的设计取舍

1. **几何与可行性分离**：生成阶段只管几何形状，不可执行时只丢弃/切分该段，不牵连其它区域。
2. **分级安全裕量**：`0.02 m`（车道生成）、`0.005 m`（端点裁剪、执行检查、A* 起终点）、`0.01 m`（A* 基元内部）——同一张距离场上的不同门槛，不是统一放宽安全距离。
3. **分区不强连**：多个 leg + `disconnected_start` + `unreachable_segments`，诚实表达物理隔断。
4. **轮廓与内部互补**：空间互斥，控制总路径长度与重复覆盖率。
5. **统一 0.1 m 离散化**：掩码、重采样、路径记录、覆盖率统计在同一分辨率上，彼此一致。

---

## 7. 容易混淆的点

| 易混点 | 正确理解 |
|---|---|
| `island.label` vs `island.id` | 前者是 OpenCV 连通分量原始编号，后者是面积排序后的序号 |
| `centerline` 是刷盘轨迹吗？ | 不是，是 base_link 轨迹；刷盘在车头，覆盖带需按车头朝向偏移 |
| 段的方向存在哪里？ | 不存在段里；`reversed` 是排序阶段的调度决策 |
| 一个分区 = 一条 tour 吗？ | 不一定；被隔断时一个分区可输出多条 tour（leg） |
| 覆盖率的 denominator 是整个作业区吗？ | 不是；是 `targetMask`（刷盘可安全扫到的区域） |
| 原始占据图的 0 vs 派生掩码的 0 | 前者表示障碍，后者表示背景/不属于 |

---

## 8. 参数速查

来自 `include/ocp/coverage_planner.hpp` 与 `config/planner_params.yaml`：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `grid_resolution` | 0.10 m | 精细栅格分辨率 |
| `lane_pitch` | 0.0 | 哨兵值，回退到 0.89249 m |
| `min_island_area` | 2.0 m² | 小于此面积的分区忽略 |
| `min_segment_length` | 0.60 m | 过短清扫段丢弃 |
| `lane_end_margin` | 0.25 m | 车道两端转弯余量 |
| `enable_contour` / `contour_offset` | true / 1.05 m | 沿边清扫及其等值线位置 |
| `contour_approx_eps` / `contour_resample_step` | 0.12 / 0.15 m | 轮廓简化与重采样 |
| `min_contour_length` | 0.6 m | 沿边子段最短长度 |
| `enable_interior_lanes` / `interior_clearance` | true / 1.60 m | 内部牛耕及其核心区阈值 |
| `enable_gap_fill` / `gap_fill_min_area` | true / 1.0 m² | 补扫（当前为空实现） |
| `count_transit_coverage` | true | 转场扫幅计入覆盖率 |
| `has_start_pose` / `start_pose` | false | 可选起始位姿 |
| 规划转弯半径 | 0.827 m | 取运动学与 gz-sim 后端限制较大者 |

---

## 9. 相关源文件索引

| 文件 | 作用 |
|---|---|
| `src/outdoor_coverage_planner/src/coverage_planner.cpp` | 本文解析对象：分区、生成段、排序连接、覆盖统计 |
| `include/ocp/coverage_planner.hpp` | 数据结构与配置定义 |
| `include/ocp/planning_grid.hpp` | 栅格化、距离场、位姿安全检查 |
| `include/ocp/vehicle_model.hpp` | 车辆尺寸、刷盘几何、安全外廓、行距与转弯半径 |
| `include/ocp/geometry.hpp` | `Vec2`、`Pose2`、`Polyline`、重采样、多边形工具 |
| `include/ocp/hybrid_astar.hpp` | 曲率约束连接器 |
| `config/planner_params.yaml` | ROS 参数配置 |
