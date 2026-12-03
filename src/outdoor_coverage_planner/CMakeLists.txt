cmake_minimum_required(VERSION 3.16)
project(outdoor_coverage_planner CXX)

# C++17：使用 std::filesystem / 结构化绑定等
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json REQUIRED)

# -----------------------------------------------------------------------------
# 核心库：不依赖 ROS，可被 CLI 和 ROS 节点同时链接
# -----------------------------------------------------------------------------
add_library(coverage_core SHARED
  src/geometry.cpp
  src/vehicle_model.cpp
  src/occupancy_map.cpp
  src/map_processor.cpp
  src/planning_grid.cpp
  src/hybrid_astar.cpp
  src/coverage_planner.cpp
  src/metrics.cpp
  src/visualization.cpp
  src/io_utils.cpp
)
target_include_directories(coverage_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(coverage_core PUBLIC
  ${OpenCV_LIBS}
  nlohmann_json::nlohmann_json
)

# -----------------------------------------------------------------------------
# 离线 CLI：无 ROS graph 即可运行，生成全部结果
# -----------------------------------------------------------------------------
add_executable(coverage_planner_cli src/planner_cli.cpp)
target_link_libraries(coverage_planner_cli PRIVATE coverage_core)

# -----------------------------------------------------------------------------
# ROS 2 节点
# -----------------------------------------------------------------------------
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(coverage_planner_node src/planner_node.cpp)
ament_target_dependencies(coverage_planner_node
  rclcpp
  nav_msgs
  geometry_msgs
  visualization_msgs
  std_msgs
)
target_link_libraries(coverage_planner_node coverage_core)

# -----------------------------------------------------------------------------
# 安装
# -----------------------------------------------------------------------------
install(TARGETS coverage_planner_cli coverage_planner_node
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS coverage_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_libraries(coverage_core)
ament_export_dependencies(OpenCV nlohmann_json)
ament_package()
