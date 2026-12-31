#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>

#include "simple_localization/core/types.hpp"

namespace simple_localization {

  /**
   * @brief Configuration parameters for MapLocalizerCore scan-to-prior-map registration
   */
  struct MapLocalizerConfig {
    // Map & scan preprocessing
    double map_voxel_size  = 0.25; // [m] Prior map downsampling resolution
    double scan_voxel_size = 0.25; // [m] Live scan downsampling resolution
    double min_range       = 0.5;  // [m] Minimum live scan range filter
    double max_range       = 50.0; // [m] Maximum live scan range filter
    int num_neighbors      = 10;   // Neighbors for covariance estimation
    int num_threads        = 2;    // OpenMP threads (2 recommended on RPi5)

    // Registration (VGICP or GICP)
    std::string registration_type      = "VGICP"; // "VGICP" or "GICP"
    double vgicp_voxel_resolution      = 0.8;     // [m]
    double max_correspondence_distance = 1.5;     // [m]
    int max_iterations                 = 25;

    // Fitness & degeneracy validation
    double inlier_dist_thresh  = 0.5;   // [m] Max point-to-map distance counted as inlier
    double max_rmse            = 0.40;  // [m] Maximum acceptable inlier RMSE
    double min_inlier_ratio    = 0.35;  // Minimum fraction of scan points matching prior map
    int min_inlier_count       = 30;    // Minimum absolute inlier point count
    double min_eigenvalue      = 10.0;  // Minimum translation Hessian eigenvalue (degeneracy guard)
    bool enable_degeneracy_chk = true;

    // Smooth map -> odom correction and jump guard
    double correction_alpha     = 0.35; // SE(3) smoothing factor in (0, 1]
    double max_correction_trans = 2.0;  // [m] Reject sudden jumps larger than this
    double max_correction_rot   = 0.55; // [rad] Reject sudden yaw/rot jumps larger than this
  };

  /**
   * @brief Pure C++ (ROS-free, PCL-free) scan-to-prior-map localization engine built on small_gicp.
   *        Precomputes a frozen GaussianVoxelMap + KdTree once for the prior 3D map, aligns live
   *        deskewed scans against it, validates geometric fit & degeneracy, and smoothly updates
   *        T_map_odom = T_map_base * T_odom_base^-1.
   */
  class MapLocalizerCore {
  public:
    /**
     * @brief Construct MapLocalizerCore with the specified configuration
     * @param cfg Map localizer configuration parameters
     */
    explicit MapLocalizerCore(const MapLocalizerConfig& cfg = MapLocalizerConfig()) : cfg_(cfg) {}

    /**
     * @brief Update the localizer configuration
     * @param cfg New configuration parameters
     */
    void setConfig(const MapLocalizerConfig& cfg) {
      std::lock_guard<std::mutex> lock(mtx_);
      cfg_ = cfg;
    }

    /**
     * @brief Get a copy of the active localizer configuration
     * @return Current MapLocalizerConfig
     */
    MapLocalizerConfig config() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return cfg_;
    }

    /**
     * @brief Load and preprocess a static prior 3D point cloud map once
     * @param raw_points Prior map 3D points in the map frame
     * @return True if the map is non-empty and structures were built successfully, false otherwise
     */
    bool setMap(const std::vector<Eigen::Vector3f>& raw_points) {
      if (raw_points.empty()) return false;

      double map_res   = 0.25;
      double vgicp_res = 0.8;
      int k_nn         = 10;
      int threads      = 2;
      {
        std::lock_guard<std::mutex> lock(mtx_);
        map_res   = std::max(0.05, cfg_.map_voxel_size);
        vgicp_res = std::max(0.15, cfg_.vgicp_voxel_resolution);
        k_nn      = std::max(5, cfg_.num_neighbors);
        threads   = std::max(1, cfg_.num_threads);
      }

      std::vector<Eigen::Vector4d> pts;
      pts.reserve(raw_points.size());
      for (const auto& p : raw_points) {
        if (!p.allFinite()) continue;
        pts.emplace_back(static_cast<double>(p.x()), static_cast<double>(p.y()), static_cast<double>(p.z()), 1.0);
      }
      if (pts.size() < 10) return false;

      auto [cloud, tree] = small_gicp::preprocess_points(pts, map_res, k_nn, threads);
      if (!cloud || cloud->empty() || !tree) return false;

      auto vmap = small_gicp::create_gaussian_voxelmap(*cloud, vgicp_res);
      if (!vmap) return false;
      vmap->set_search_offsets(7);

      std::lock_guard<std::mutex> lock(mtx_);
      map_cloud_    = std::move(cloud);
      map_tree_     = std::move(tree);
      map_voxelmap_ = std::move(vmap);
      return true;
    }

    /**
     * @brief Check whether a valid prior 3D map has been loaded
     * @return True if the prior map is ready for registration, false otherwise
     */
    bool hasMap() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return static_cast<bool>(map_cloud_) && !map_cloud_->empty() && static_cast<bool>(map_tree_) && static_cast<bool>(map_voxelmap_);
    }

    /**
     * @brief Get the preprocessed prior map point cloud
     * @return Shared pointer to const small_gicp::PointCloud, or nullptr if unset
     */
    small_gicp::PointCloud::ConstPtr mapCloud() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return map_cloud_;
    }

    /**
     * @brief Get the KdTree built on the prior map point cloud
     * @return Shared pointer to const KdTree, or nullptr if unset
     */
    std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>> mapTree() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return map_tree_;
    }

    /**
     * @brief Get the GaussianVoxelMap built on the prior map point cloud
     * @return Shared pointer to const GaussianVoxelMap, or nullptr if unset
     */
    small_gicp::GaussianVoxelMap::ConstPtr mapVoxelmap() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return map_voxelmap_;
    }

    /**
     * @brief Set the initial (or externally aligned) robot pose in the map frame and update T_map_odom
     * @param T_map_base Robot pose in the map frame
     * @param T_odom_base Current robot odometry pose in the odom frame
     */
    void setInitialPose(const Eigen::Isometry3d& T_map_base, const Eigen::Isometry3d& T_odom_base = Eigen::Isometry3d::Identity()) {
      std::lock_guard<std::mutex> lock(mtx_);
      T_map_odom_        = T_map_base * T_odom_base.inverse();
      T_map_base_        = T_map_base;
      initialized_       = true;
      just_initialized_  = true;
    }

    /**
     * @brief Reset localization initialization state without unloading the prior map
     */
    void resetPose() {
      std::lock_guard<std::mutex> lock(mtx_);
      T_map_odom_       = Eigen::Isometry3d::Identity();
      T_map_base_       = Eigen::Isometry3d::Identity();
      initialized_      = false;
      just_initialized_ = false;
    }

    /**
     * @brief Check whether localization has been initialized with a valid pose
     * @return True if initialized, false otherwise
     */
    bool isInitialized() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return initialized_;
    }

    /**
     * @brief Get the latest map-to-odom correction transform
     * @return Current T_map_odom transform
     */
    Eigen::Isometry3d getMapToOdom() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return T_map_odom_;
    }

    /**
     * @brief Get the latest estimated robot pose in the map frame
     * @return Current T_map_base transform
     */
    Eigen::Isometry3d getMapToBase() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return T_map_base_;
    }

    /**
     * @brief Register a live base-frame scan against the frozen prior map and smoothly update T_map_odom
     * @param scan_base_points Live scan 3D points expressed in the robot base_link frame
     * @param T_odom_base Current odometry transform (odom -> base_link)
     * @return MapMatchResult with acceptance decision, fitness metrics, and updated transforms
     */
    MapMatchResult update(const std::vector<Eigen::Vector3f>& scan_base_points, const Eigen::Isometry3d& T_odom_base) {
      MapMatchResult res;
      const auto t0 = std::chrono::steady_clock::now();

      MapLocalizerConfig cfg;
      small_gicp::PointCloud::ConstPtr map_cloud;
      std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>> map_tree;
      small_gicp::GaussianVoxelMap::ConstPtr map_voxelmap;
      Eigen::Isometry3d T_map_odom_cur = Eigen::Isometry3d::Identity();
      bool first_after_init            = false;
      {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!map_cloud_ || map_cloud_->empty() || !map_tree_ || !map_voxelmap_) {
          res.reject_reason = "No prior map loaded";
          return res;
        }
        if (!initialized_) {
          res.reject_reason = "Initial pose not set";
          return res;
        }
        cfg              = cfg_;
        map_cloud        = map_cloud_;
        map_tree         = map_tree_;
        map_voxelmap     = map_voxelmap_;
        T_map_odom_cur   = T_map_odom_;
        first_after_init = just_initialized_;
      }

      res.T_map_odom = T_map_odom_cur;
      res.T_map_base = T_map_odom_cur * T_odom_base;

      // Range-filter input scan in base_link frame
      const double min_r2 = cfg.min_range * cfg.min_range;
      const double max_r2 = cfg.max_range * cfg.max_range;
      std::vector<Eigen::Vector4d> scan_pts;
      scan_pts.reserve(scan_base_points.size());
      for (const auto& p : scan_base_points) {
        if (!p.allFinite()) continue;
        const double r2 = static_cast<double>(p.x()) * p.x() + static_cast<double>(p.y()) * p.y() + static_cast<double>(p.z()) * p.z();
        if (r2 < min_r2 || r2 > max_r2) continue;
        scan_pts.emplace_back(static_cast<double>(p.x()), static_cast<double>(p.y()), static_cast<double>(p.z()), 1.0);
      }
      if (scan_pts.size() < static_cast<size_t>(std::max(10, cfg.min_inlier_count))) {
        res.reject_reason = "Insufficient live scan points";
        return res;
      }

      res.attempted = true;

      auto [scan_cloud, scan_tree] =
          small_gicp::preprocess_points(scan_pts, std::max(0.05, cfg.scan_voxel_size), std::max(5, cfg.num_neighbors), std::max(1, cfg.num_threads));
      (void)scan_tree;
      if (!scan_cloud || scan_cloud->size() < 10) {
        res.reject_reason = "Downsampled scan is too sparse";
        return res;
      }

      const Eigen::Isometry3d T_pred = T_map_odom_cur * T_odom_base;

      small_gicp::RegistrationSetting setting;
      setting.num_threads                 = std::max(1, cfg.num_threads);
      setting.max_iterations              = std::max(5, cfg.max_iterations);
      setting.max_correspondence_distance = std::max(0.1, cfg.max_correspondence_distance);
      setting.voxel_resolution            = std::max(0.15, cfg.vgicp_voxel_resolution);

      small_gicp::RegistrationResult reg;
      if (cfg.registration_type == "GICP") {
        setting.type = small_gicp::RegistrationSetting::GICP;
        reg          = small_gicp::align(*map_cloud, *scan_cloud, *map_tree, T_pred, setting);
      } else {
        setting.type = small_gicp::RegistrationSetting::VGICP;
        reg          = small_gicp::align(*map_voxelmap, *scan_cloud, T_pred, setting);
      }

      const Eigen::Isometry3d T_est = reg.T_target_source;

      // Exact geometric inlier ratio & RMSE against prior map KdTree
      const double inlier_sq_thr = cfg.inlier_dist_thresh * cfg.inlier_dist_thresh;
      double sum_sq              = 0.0;
      int inliers                = 0;
      const int n_eval           = static_cast<int>(scan_cloud->size());
      for (int i = 0; i < n_eval; ++i) {
        const Eigen::Vector4d pt_map = T_est * scan_cloud->point(static_cast<size_t>(i));
        size_t k_idx                 = 0;
        double k_sq_dist             = 0.0;
        if (map_tree->nearest_neighbor_search(pt_map, &k_idx, &k_sq_dist) > 0 && k_sq_dist <= inlier_sq_thr) {
          sum_sq += k_sq_dist;
          ++inliers;
        }
      }

      res.num_inliers       = inliers;
      res.total_eval_points = n_eval;
      res.inlier_ratio      = (n_eval > 0) ? (static_cast<double>(inliers) / static_cast<double>(n_eval)) : 0.0;
      res.rmse              = (inliers > 0) ? std::sqrt(sum_sq / static_cast<double>(inliers)) : 999.0;

      // Degeneracy check on translation block of 6x6 information matrix H
      const Eigen::Matrix3d H_trans = reg.H.bottomRightCorner<3, 3>();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(H_trans);
      res.min_eigenvalue = (eig.info() == Eigen::Success) ? eig.eigenvalues().minCoeff() : 0.0;
      res.degenerate     = cfg.enable_degeneracy_chk && (res.min_eigenvalue < cfg.min_eigenvalue);

      res.trans_correction = (T_est.translation() - T_pred.translation()).norm();
      res.rot_correction   = rotationAngleDiff(T_pred, T_est);

      const auto t1 = std::chrono::steady_clock::now();
      res.solve_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();

      // Acceptance validation
      if (!T_est.matrix().allFinite()) {
        res.reject_reason = "Non-finite registration result";
        return res;
      }
      if (inliers < cfg.min_inlier_count) {
        res.reject_reason = "Inlier count below threshold";
        return res;
      }
      if (res.inlier_ratio < cfg.min_inlier_ratio) {
        res.reject_reason = "Inlier ratio below threshold";
        return res;
      }
      if (res.rmse > cfg.max_rmse) {
        res.reject_reason = "Inlier RMSE exceeds threshold";
        return res;
      }
      if (res.degenerate) {
        res.reject_reason = "Degenerate scan-to-map geometry";
        return res;
      }
      if (!first_after_init &&
          (res.trans_correction > cfg.max_correction_trans || res.rot_correction > cfg.max_correction_rot)) {
        res.reject_reason = "Correction jump exceeded safety limit";
        return res;
      }

      const Eigen::Isometry3d T_map_odom_target = T_est * T_odom_base.inverse();
      const double alpha                        = first_after_init ? 1.0 : std::clamp(cfg.correction_alpha, 0.05, 1.0);
      const Eigen::Isometry3d T_map_odom_new    = interpolateIsometry(T_map_odom_cur, T_map_odom_target, alpha);

      {
        std::lock_guard<std::mutex> lock(mtx_);
        T_map_odom_       = T_map_odom_new;
        T_map_base_       = T_map_odom_new * T_odom_base;
        just_initialized_ = false;
      }

      res.accepted   = true;
      res.T_map_odom = T_map_odom_new;
      res.T_map_base = T_map_odom_new * T_odom_base;
      return res;
    }

  private:
    mutable std::mutex mtx_;
    MapLocalizerConfig cfg_;
    small_gicp::PointCloud::Ptr map_cloud_;
    std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> map_tree_;
    small_gicp::GaussianVoxelMap::Ptr map_voxelmap_;
    Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_map_base_ = Eigen::Isometry3d::Identity();
    bool initialized_             = false;
    bool just_initialized_        = false;
  };

} // namespace simple_localization
