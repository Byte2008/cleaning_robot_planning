// =============================================================================
//  occupancy_map.cpp
//  地图读取与像素语义实现。这里最容易出错的是 row 轴：
//  ROS map_server 约定图像第 0 行对应地图最上方（y 最大），而世界坐标 y 向上，
//  因此 worldToPixel / cellCenter 里都做了翻转。所有下游栅格化都依赖这两处，
//  修改时必须成对检查。
// =============================================================================
//障碍/未知/自由的灰度区间：自由：occ < 0.196 --> 255-v < 49.98 -->  v>=206     占据（障碍）​：occ ≥ 0.65  -->255 -v >=165.75 -->v =<89
// 未知：介于两者之间 --> 90 =<v =< 205  对规划器而言，v =<205 一律不可通行（未知区被当成障碍处理，保证安全）
#include "ocp/occupancy_map.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ocp
{
namespace
{

std::string trim(const std::string & s)
{
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {++b;}
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {--e;}
  return s.substr(b, e - b);
}

std::string dirnameOf(const std::string & path)
{
  const size_t pos = path.find_last_of("/\\");
  return pos == std::string::npos ? std::string(".") : path.substr(0, pos);
}

bool fileExists(const std::string & path)
{
  std::ifstream ifs(path, std::ios::binary);
  return static_cast<bool>(ifs);
}

// 解析 origin: [-85.812714, -70.760574, 0.000000]
std::vector<double> parseNumberList(const std::string & value)
{
  std::string s = value;
  for (char & c : s) {
    if (c == '[' || c == ']' || c == ',') {c = ' ';}
  }
  std::istringstream iss(s);
  std::vector<double> out;
  double v = 0.0;
  while (iss >> v) {out.push_back(v);}
  return out;
}

// 跳过 PGM 头中的空白和注释
void skipWhitespaceAndComments(std::istream & is)
{
  while (true) {
    const int c = is.peek();
    if (c == '#') {
      std::string dummy;
      std::getline(is, dummy);
    } else if (std::isspace(c)) {
      is.get();
    } else {
      break;
    }
  }
}

}  // namespace

// 世界坐标 -> 连续像素坐标。
// col 方向正常；row 方向翻转：世界 y 越大，图像 row 越小（图像第 0 行在最上方）。
// 返回 false 表示点在地图范围外，调用者应把该点视为不可通行。
bool MapData::worldToPixel(double x, double y, double & col, double & row) const
{
  col = (x - origin.x) / resolution - 0.5;
  row = (static_cast<double>(height) - 1.0) - ((y - origin.y) / resolution - 0.5);
  return col >= -0.5 && row >= -0.5 &&
         col <= static_cast<double>(width) - 0.5 &&
         row <= static_cast<double>(height) - 0.5;
}

// 像素中心 -> 世界坐标。与 worldToPixel 严格互逆：
//   x = origin.x + (col + 0.5) * res
//   y = origin.y + (height - row - 0.5) * res
Vec2 MapData::cellCenter(int col, int row) const
{
  return {
    origin.x + (static_cast<double>(col) + 0.5) * resolution,
    origin.y + (static_cast<double>(height - row) - 0.5) * resolution
  };
}

// 该像素的占据概率：occ = negate ? v/255 : (255-v)/255。
// negate=0 时，灰度越黑（v 越小）占据概率越高，符合 ROS 地图习惯。
double MapData::occupancyAt(int col, int row) const
{
  if (col < 0 || col >= width || row < 0 || row >= height) {return 1.0;}
  const double v = static_cast<double>(gray[static_cast<size_t>(row) * width + col]);
  return negate ? (v / 255.0) : ((255.0 - v) / 255.0);
}

// 该像素是否可通行：occupancy < free_thresh。
// 未知区域（介于 free 与 occupied 之间）一律视为不可通行，保证安全。
bool MapData::traversableAt(int col, int row) const
{
  if (col < 0 || col >= width || row < 0 || row >= height) {return false;}
  return occupancyAt(col, row) < free_thresh;
}

// 世界坐标是否可通行：最近邻取整后查像素。
// 超出地图范围直接返回 false，与 PlanningGrid 的“地图外即禁行”保持一致。
bool MapData::traversableAtWorld(double x, double y) const
{
  double col = 0.0;
  double row = 0.0;
  if (!worldToPixel(x, y, col, row)) {return false;}
  // 最近邻，四舍五入到像素中心
  const int c = static_cast<int>(std::lround(col));
  const int r = static_cast<int>(std::lround(row));
  return traversableAt(c, r);
}

// 直接解析 P5/P6 PGM，避免 OpenCV 对彩色 PGM 做通道转换时与 ROS
// map_server 的像素语义产生偏差。P6 取 RGB 平均值（资料里 R=G=B）。
MapData loadPgm(const std::string & pgm_path)
{
  std::ifstream ifs(pgm_path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("无法打开 PGM 文件: " + pgm_path);
  }

  std::string magic;
  ifs >> magic;
  if (magic != "P5" && magic != "P6") {
    throw std::runtime_error("只支持 P5/P6 PGM，文件: " + pgm_path);
  }

  skipWhitespaceAndComments(ifs);
  int width = 0;
  int height = 0;
  int maxval = 0;
  ifs >> width >> height;
  skipWhitespaceAndComments(ifs);
  ifs >> maxval;
  ifs.get();  // 跳过 maxval 后的单个换行/空白

  if (width <= 0 || height <= 0 || maxval <= 0 || maxval > 255) {
    throw std::runtime_error("PGM 头部非法: " + pgm_path);
  }

  const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<uint8_t> raw(n * (magic == "P6" ? 3 : 1));
  ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
  if (ifs.gcount() != static_cast<std::streamsize>(raw.size())) {
    throw std::runtime_error("PGM 像素数据长度不足: " + pgm_path);
  }

  MapData map;
  map.width = width;
  map.height = height;
  map.gray.resize(n);
  if (magic == "P6") {
    // P6 每像素 RGB。资料里的地图 R=G=B，这里取平均值更稳健。
    for (size_t i = 0; i < n; ++i) {
      map.gray[i] = static_cast<uint8_t>(
        (static_cast<int>(raw[3 * i]) + raw[3 * i + 1] + raw[3 * i + 2]) / 3);
    }
  } else {
    map.gray = std::move(raw);
  }
  return map;
}

// 读取 ROS 标准 map.yaml。资料里的 image 指向旧机器的绝对路径，
// 文件通常不存在，因此这里按候选顺序回退：
//   1) 原样路径；
//   2) 相对 yaml 目录；
//   3) yaml 同目录的 map.pgm；
//   4) image 的 basename 放到 yaml 目录下。
MapData loadMapYaml(const std::string & yaml_path)
{
  std::ifstream ifs(yaml_path);
  if (!ifs) {
    throw std::runtime_error("无法打开地图 YAML: " + yaml_path);
  }

  std::string image;
  double resolution = 0.0;
  std::vector<double> origin;
  double occupied_thresh = 0.65;
  double free_thresh = 0.196;
  bool negate = false;
  int negate_int = 0;

  std::string line;
  while (std::getline(ifs, line)) {
    // 去掉注释
    const size_t hash = line.find('#');
    if (hash != std::string::npos) {line = line.substr(0, hash);}
    line = trim(line);
    if (line.empty()) {continue;}
    const size_t colon = line.find(':');
    if (colon == std::string::npos) {continue;}
    const std::string key = trim(line.substr(0, colon));
    const std::string value = trim(line.substr(colon + 1));

    if (key == "image") {
      image = value;
    } else if (key == "resolution") {
      resolution = std::stod(value);
    } else if (key == "origin") {
      origin = parseNumberList(value);
    } else if (key == "occupied_thresh") {
      occupied_thresh = std::stod(value);
    } else if (key == "free_thresh") {
      free_thresh = std::stod(value);
    } else if (key == "negate") {
      negate_int = std::stoi(value);
      negate = negate_int != 0;
    }
  }

  if (image.empty() || resolution <= 0.0 || origin.size() < 2) {
    throw std::runtime_error("map.yaml 缺少 image/resolution/origin: " + yaml_path);
  }

  const std::string yaml_dir = dirnameOf(yaml_path);
  // ROS map_server 的 image 字段可能有相对路径；这里同时尝试：
  //   1) 原样路径（绝对或相对当前工作目录）
  //   2) 相对 yaml 目录
  //   3) yaml 同目录的 map.pgm（资料中的旧绝对路径失效时最有用）
  //   4) image 的 basename 放到 yaml 目录下
  std::string resolved = image;
  std::vector<std::string> candidates;
  candidates.push_back(image);
  if (!image.empty() && image[0] != '/') {candidates.push_back(yaml_dir + "/" + image);}
  candidates.push_back(yaml_dir + "/map.pgm");
  const size_t slash = image.find_last_of("/\\");
  const std::string base = (slash == std::string::npos) ? image : image.substr(slash + 1);
  candidates.push_back(yaml_dir + "/" + base);

  bool found = false;
  for (const auto & c : candidates) {
    if (fileExists(c)) {
      resolved = c;
      found = true;
      break;
    }
  }
  if (!found) {
    throw std::runtime_error(
            "找不到 map.yaml 引用的图像，已尝试: " + image + " 和 " + yaml_dir + "/map.pgm");
  }

  MapData map = loadPgm(resolved);
  map.resolution = resolution;
  map.origin = {origin[0], origin[1]};
  map.occupied_thresh = occupied_thresh;
  map.free_thresh = free_thresh;
  map.negate = negate;
  return map;
}

}  // namespace ocp
