#pragma once

// =============================================================================
//  io_utils.hpp
//  工程文件读取/目录创建的小工具。
//  作业区、禁区都是简单 JSON，这里不引入额外依赖，直接使用 nlohmann/json。
// =============================================================================

#include <string>
#include <vector>

#include "ocp/geometry.hpp"

namespace ocp
{

// 递归创建目录；已存在返回 true
bool ensureDirectory(const std::string & path);

// 拼接路径（自动处理斜杠）
std::string joinPath(const std::string & a, const std::string & b);

// 读取 work_area.json：{"points":[{"x":..,"y":..}, ...]}
std::vector<Vec2> loadWorkArea(const std::string & path);

// 读取 prohibit_area.json：[[{"x":..,"y":..}, ...], ...]
std::vector<std::vector<Vec2>> loadProhibitAreas(const std::string & path);

}  // namespace ocp
