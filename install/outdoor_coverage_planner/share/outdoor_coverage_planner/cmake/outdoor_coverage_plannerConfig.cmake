# generated from ament/cmake/core/templates/nameConfig.cmake.in

# prevent multiple inclusion
if(_outdoor_coverage_planner_CONFIG_INCLUDED)
  # ensure to keep the found flag the same
  if(NOT DEFINED outdoor_coverage_planner_FOUND)
    # explicitly set it to FALSE, otherwise CMake will set it to TRUE
    set(outdoor_coverage_planner_FOUND FALSE)
  elseif(NOT outdoor_coverage_planner_FOUND)
    # use separate condition to avoid uninitialized variable warning
    set(outdoor_coverage_planner_FOUND FALSE)
  endif()
  return()
endif()
set(_outdoor_coverage_planner_CONFIG_INCLUDED TRUE)

# output package information
if(NOT outdoor_coverage_planner_FIND_QUIETLY)
  message(STATUS "Found outdoor_coverage_planner: 1.0.0 (${outdoor_coverage_planner_DIR})")
endif()

# warn when using a deprecated package
if(NOT "" STREQUAL "")
  set(_msg "Package 'outdoor_coverage_planner' is deprecated")
  # append custom deprecation text if available
  if(NOT "" STREQUAL "TRUE")
    set(_msg "${_msg} ()")
  endif()
  # optionally quiet the deprecation message
  if(NOT outdoor_coverage_planner_DEPRECATED_QUIET)
    message(DEPRECATION "${_msg}")
  endif()
endif()

# flag package as ament-based to distinguish it after being find_package()-ed
set(outdoor_coverage_planner_FOUND_AMENT_PACKAGE TRUE)

# include all config extra files
set(_extras "ament_cmake_export_include_directories-extras.cmake;ament_cmake_export_libraries-extras.cmake;ament_cmake_export_dependencies-extras.cmake")
foreach(_extra ${_extras})
  include("${outdoor_coverage_planner_DIR}/${_extra}")
endforeach()
