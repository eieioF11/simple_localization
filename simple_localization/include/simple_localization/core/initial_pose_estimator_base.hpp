#pragma once

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include "simple_localization/core/types.hpp"

namespace simple_localization {

  /**
   * @brief Pluggable abstract interface for initial pose estimation methods
   *        (e.g., particle_filter, grid_search, feature_matching).
   */
  class InitialPoseEstimatorBase {
  public:
    using ProgressCallback = std::function<void(int stage, const std::vector<Particle>& particles)>;

    /**
     * @brief Virtual destructor
     */
    virtual ~InitialPoseEstimatorBase() = default;

    /**
     * @brief Get the unique identifier name of this estimation method
     * @return Method name string (e.g., "particle_filter")
     */
    virtual std::string name() const = 0;

    /**
     * @brief Assign prebuilt prior map search structures for matching
     * @param map_cloud Preprocessed prior map point cloud
     * @param map_tree KdTree built on map_cloud
     * @param map_voxelmap GaussianVoxelMap built on map_cloud
     */
    virtual void setMap(const small_gicp::PointCloud::ConstPtr& map_cloud,
                        const std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>>& map_tree,
                        const small_gicp::GaussianVoxelMap::ConstPtr& map_voxelmap) = 0;

    /**
     * @brief Check whether a valid prior map has been assigned
     * @return True if map structures are ready, false otherwise
     */
    virtual bool hasMap() const = 0;

    /**
     * @brief Estimate the robot initial pose in the map frame around an approximate seed
     * @param scan_base_points Live scan 3D points expressed in the base_link frame
     * @param req Seed pose and search bounds
     * @param on_progress Optional callback invoked per stage with intermediate debug particles
     * @return InitialPoseResult containing convergence flag, refined pose, metrics, and debug particles
     */
    virtual InitialPoseResult estimate(const std::vector<Eigen::Vector3f>& scan_base_points,
                                       const InitialPoseRequest& req,
                                       ProgressCallback on_progress = nullptr) = 0;
  };

} // namespace simple_localization
