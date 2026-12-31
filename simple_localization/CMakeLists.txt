cmake_minimum_required(VERSION 3.16)
project(simple_localization VERSION 0.1.0 LANGUAGES C CXX)

option(SIMPLE_LOC_BUILD_TESTS "Build standalone pure-C++ unit tests for core (zero ROS required)" ON)
option(SIMPLE_LOC_USE_OPENMP "Enable OpenMP parallelization for core" ON)
option(SIMPLE_LOC_BUILD_ROS2 "Build ROS 2 Web Viewer and install ROS 2 assets (auto-detected if ament_cmake is available)" ON)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(small_gicp REQUIRED)
if(SIMPLE_LOC_USE_OPENMP)
  find_package(OpenMP)
endif()

# ============================================================================
# 1. Pure C++17 Core Library (ZERO ROS 2, ZERO PCL dependencies)
#    Headers live in: include/simple_localization/core/
# ============================================================================
add_library(simple_localization_core INTERFACE)
add_library(simple_localization::core ALIAS simple_localization_core)

target_compile_features(simple_localization_core INTERFACE cxx_std_17)
target_include_directories(simple_localization_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(simple_localization_core INTERFACE
  Eigen3::Eigen
  small_gicp::small_gicp
)

# Resolve common_utils::common_utils_core (supports ROS 2 colcon, standalone install, or sibling checkout)
set(SIMPLE_LOC_USE_COMMON_UTILS_TARGET FALSE)
if(SIMPLE_LOC_BUILD_ROS2)
  find_package(ament_cmake QUIET)
endif()

if(NOT TARGET common_utils::common_utils_core)
  if(SIMPLE_LOC_BUILD_ROS2 AND ament_cmake_FOUND)
    find_package(common_utils REQUIRED)
  else()
    set(COMMON_UTILS_INCLUDE_DIR "" CACHE PATH "Path to common_utils/include (for standalone pure-CMake builds)")
    if(NOT COMMON_UTILS_INCLUDE_DIR)
      foreach(_cand
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ros2_common_tools/common_utils/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../ros2_common_tools/common_utils/include"
      )
        if(EXISTS "${_cand}/common_utils/utility/math_utils.hpp")
          get_filename_component(COMMON_UTILS_INCLUDE_DIR "${_cand}" ABSOLUTE)
          break()
        endif()
      endforeach()
    endif()
    if(NOT EXISTS "${COMMON_UTILS_INCLUDE_DIR}/common_utils/utility/math_utils.hpp")
      find_package(common_utils QUIET)
    endif()
  endif()
endif()

if(TARGET common_utils::common_utils_core)
  target_link_libraries(simple_localization_core INTERFACE common_utils::common_utils_core)
  set(SIMPLE_LOC_USE_COMMON_UTILS_TARGET TRUE)
elseif(EXISTS "${COMMON_UTILS_INCLUDE_DIR}/common_utils/utility/math_utils.hpp")
  target_include_directories(simple_localization_core INTERFACE
    $<BUILD_INTERFACE:${COMMON_UTILS_INCLUDE_DIR}>
  )
else()
  message(FATAL_ERROR "Could not locate common_utils/utility/math_utils.hpp. Install common_utils or pass -DCOMMON_UTILS_INCLUDE_DIR=<path>.")
endif()

if(SIMPLE_LOC_USE_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(simple_localization_core INTERFACE OpenMP::OpenMP_CXX)
endif()

if(SIMPLE_LOC_BUILD_TESTS)
  enable_testing()

  set(SIMPLE_LOC_CORE_TESTS
    test_map_localizer_core
    test_particle_filter_estimator
  )

  foreach(test_name ${SIMPLE_LOC_CORE_TESTS})
    add_executable(${test_name} test/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE simple_localization::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${test_name} PRIVATE -O2 -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()

# ============================================================================
# 2. Optional ROS 2 Layer (Web Viewer + launches + configs)
# ============================================================================
if(SIMPLE_LOC_BUILD_ROS2)
  find_package(ament_cmake QUIET)
endif()

if(SIMPLE_LOC_BUILD_ROS2 AND ament_cmake_FOUND)
  add_compile_options(-O3)
  if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()

  find_package(Boost REQUIRED)
  find_package(PCL REQUIRED COMPONENTS common io)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_components REQUIRED)
  find_package(ament_index_cpp REQUIRED)
  find_package(rcl_interfaces REQUIRED)
  find_package(diagnostic_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(std_srvs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(nav_msgs REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(tf2 REQUIRED)
  find_package(tf2_ros REQUIRED)
  find_package(tf2_eigen REQUIRED)
  find_package(tf2_geometry_msgs REQUIRED)
  find_package(common_utils REQUIRED)
  find_package(extension_node REQUIRED)

  add_library(simple_loc_web_viewer_component SHARED
    src/web_viewer_main.cpp
  )
  target_include_directories(simple_loc_web_viewer_component PRIVATE
    include
    ${Boost_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
  )
  target_link_libraries(simple_loc_web_viewer_component
    simple_localization::core
    pthread
    ${PCL_LIBRARIES}
  )
  target_compile_definitions(simple_loc_web_viewer_component PRIVATE ${PCL_DEFINITIONS})

  ament_target_dependencies(simple_loc_web_viewer_component
    rclcpp
    rclcpp_components
    ament_index_cpp
    rcl_interfaces
    diagnostic_msgs
    std_msgs
    std_srvs
    geometry_msgs
    nav_msgs
    sensor_msgs
    tf2
    tf2_ros
    tf2_eigen
    tf2_geometry_msgs
    common_utils
    extension_node
  )

  rclcpp_components_register_node(simple_loc_web_viewer_component
    PLUGIN "simple_localization::WebViewer"
    EXECUTABLE web_viewer
  )

  install(DIRECTORY include/
    DESTINATION include
  )

  install(TARGETS simple_localization_core
    EXPORT export_simple_localization_core
  )
  ament_export_targets(export_simple_localization_core HAS_LIBRARY_TARGET)
  ament_export_dependencies(Eigen3 small_gicp common_utils)
  if(SIMPLE_LOC_USE_OPENMP AND OpenMP_CXX_FOUND)
    ament_export_dependencies(OpenMP)
  endif()

  install(TARGETS simple_loc_web_viewer_component
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
  install(TARGETS web_viewer
    DESTINATION lib/${PROJECT_NAME}
  )

  install(
    DIRECTORY config launch web
    DESTINATION share/${PROJECT_NAME}/
  )

  ament_package()
else()
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(DIRECTORY include/simple_localization/core
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simple_localization
  )
  install(TARGETS simple_localization_core
    EXPORT simple_localizationCoreTargets
  )
  install(EXPORT simple_localizationCoreTargets
    FILE simple_localizationCoreTargets.cmake
    NAMESPACE simple_localization::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simple_localization
  )
  configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/simple_localizationConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/simple_localizationConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simple_localization
  )
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/simple_localizationConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )
  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/simple_localizationConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/simple_localizationConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simple_localization
  )
endif()
