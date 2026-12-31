#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <Eigen/Dense>

#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>

#include "common_utils/utility/math_utils.hpp"
#include "simple_localization/core/initial_pose_estimator_base.hpp"

namespace simple_localization {

  /**
   * @brief Configuration parameters for the multi-stage 3D/2.5D Particle Filter initial pose estimator
   */
  struct ParticleFilterConfig {
    int num_particles      = 300;   // Number of particles sampled around the seed pose
    int num_iterations     = 3;     // Number of importance-sampling + resampling stages
    double decay_factor    = 0.55;  // Perturbation std shrinkage per resampling stage
    double likelihood_sigma = 0.45; // [m] Gaussian observation model std for particle scoring
    double max_point_dist  = 1.5;   // [m] Truncation distance in observation likelihood
    double temperature     = 0.35;  // Softmax temperature for importance weight sharpness

    // Scan preprocessing for fast particle scoring
    double scan_voxel_size = 0.35; // [m]
    double min_range       = 0.5;  // [m]
    double max_range       = 45.0; // [m]
    int eval_max_points    = 300;  // Max scan points evaluated per particle (RPi5 speed guard)
    int num_threads        = 2;    // OpenMP threads

    // Optional Z snapping to local map elevation around each particle
    bool snap_z_to_map    = false;
    double z_snap_radius  = 1.5; // [m]

    // Final local small_gicp refinement of top distinct particle modes
    bool enable_gicp_refine          = true;
    int refine_top_k                 = 3;
    double mode_min_dist             = 0.8; // [m] Minimum separation between top-K modes
    double mode_min_yaw_deg          = 20.0;
    double refine_max_corr_dist      = 1.5; // [m]
    double refine_voxel_resolution   = 0.8; // [m]
    int refine_max_iterations        = 25;

    // Strict convergence / alignment quality verification
    double inlier_dist_thresh = 0.45; // [m] Point-to-map threshold for inlier verification
    double min_inlier_ratio   = 0.45; // Minimum inlier ratio required to accept alignment
    double max_rmse           = 0.35; // [m] Maximum inlier RMSE required to accept alignment
    int min_inlier_count      = 25;   // Minimum inlier points required

    uint64_t random_seed = 42; // 0 = non-deterministic std::random_device
  };

  /**
   * @brief Multi-stage 3D/2.5D Particle Filter (SIR + Systematic Resampling + top-K small_gicp
   *        refinement) for initial pose estimation around an approximate user-specified pose.
   *        Exposes all particles and weights for debug visualization and strictly flags
   *        non-converged alignments so callers can warn the operator.
   */
  class ParticleFilterEstimator : public InitialPoseEstimatorBase {
  public:
    /**
     * @brief Construct a ParticleFilterEstimator with the specified configuration
     * @param cfg Particle filter configuration parameters
     */
    explicit ParticleFilterEstimator(const ParticleFilterConfig& cfg = ParticleFilterConfig()) : cfg_(cfg) {}

    /**
     * @brief Update the particle filter configuration
     * @param cfg New configuration parameters
     */
    void setConfig(const ParticleFilterConfig& cfg) {
      std::lock_guard<std::mutex> lock(mtx_);
      cfg_ = cfg;
    }

    /**
     * @brief Get a copy of the active particle filter configuration
     * @return Current ParticleFilterConfig
     */
    ParticleFilterConfig config() const {
      std::lock_guard<std::mutex> lock(mtx_);
      return cfg_;
    }

    /**
     * @brief Get the identifier name of this estimator
     * @return "particle_filter"
     */
    std::string name() const override { return "particle_filter"; }

    /**
     * @brief Assign prebuilt prior map search structures
     * @param map_cloud Preprocessed prior map point cloud
     * @param map_tree KdTree built on map_cloud
     * @param map_voxelmap GaussianVoxelMap built on map_cloud
     */
    void setMap(const small_gicp::PointCloud::ConstPtr& map_cloud,
                const std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>>& map_tree,
                const small_gicp::GaussianVoxelMap::ConstPtr& map_voxelmap) override {
      std::lock_guard<std::mutex> lock(mtx_);
      map_cloud_    = map_cloud;
      map_tree_     = map_tree;
      map_voxelmap_ = map_voxelmap;
    }

    /**
     * @brief Check whether prior map search structures are ready
     * @return True if map_cloud and map_tree are valid, false otherwise
     */
    bool hasMap() const override {
      std::lock_guard<std::mutex> lock(mtx_);
      return static_cast<bool>(map_cloud_) && !map_cloud_->empty() && static_cast<bool>(map_tree_);
    }

    /**
     * @brief Run multi-stage particle filtering and top-K small_gicp refinement around req.seed
     * @param scan_base_points Live 3D scan points in the base_link frame
     * @param req Seed pose and search bounds
     * @param on_progress Optional callback invoked after each resampling stage with debug particles
     * @return InitialPoseResult containing convergence status, refined pose, metrics, and particles
     */
    InitialPoseResult estimate(const std::vector<Eigen::Vector3f>& scan_base_points,
                               const InitialPoseRequest& req,
                               ProgressCallback on_progress = nullptr) override {
      InitialPoseResult res;
      res.method = name();
      const auto t0 = std::chrono::steady_clock::now();

      ParticleFilterConfig cfg;
      small_gicp::PointCloud::ConstPtr map_cloud;
      std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>> map_tree;
      small_gicp::GaussianVoxelMap::ConstPtr map_voxelmap;
      {
        std::lock_guard<std::mutex> lock(mtx_);
        cfg          = cfg_;
        map_cloud    = map_cloud_;
        map_tree     = map_tree_;
        map_voxelmap = map_voxelmap_;
      }

      if (!map_cloud || map_cloud->empty() || !map_tree) {
        res.message = "Prior 3D map is not loaded.";
        return res;
      }

      // Range-filter and downsample live scan in base_link frame
      const double min_r2 = cfg.min_range * cfg.min_range;
      const double max_r2 = cfg.max_range * cfg.max_range;
      std::vector<Eigen::Vector4d> filtered_pts;
      filtered_pts.reserve(scan_base_points.size());
      for (const auto& p : scan_base_points) {
        if (!p.allFinite()) continue;
        const double r2 = static_cast<double>(p.x()) * p.x() + static_cast<double>(p.y()) * p.y() + static_cast<double>(p.z()) * p.z();
        if (r2 < min_r2 || r2 > max_r2) continue;
        filtered_pts.emplace_back(static_cast<double>(p.x()), static_cast<double>(p.y()), static_cast<double>(p.z()), 1.0);
      }
      if (filtered_pts.size() < static_cast<size_t>(std::max(10, cfg.min_inlier_count))) {
        res.message = "Insufficient live LiDAR scan points (check LiDAR topic / TF).";
        return res;
      }

      const int threads = std::max(1, cfg.num_threads);
      auto [scan_cloud, scan_tree] = small_gicp::preprocess_points(filtered_pts, std::max(0.05, cfg.scan_voxel_size), 10, threads);
      (void)scan_tree;
      if (!scan_cloud || scan_cloud->size() < 10) {
        res.message = "Downsampled live scan is too sparse for matching.";
        return res;
      }

      // Uniformly stride-subsample scan points for fast particle likelihood evaluation
      std::vector<Eigen::Vector4d> eval_pts;
      const size_t n_scan = scan_cloud->size();
      const size_t max_ev = static_cast<size_t>(std::max(20, cfg.eval_max_points));
      if (n_scan <= max_ev) {
        eval_pts.reserve(n_scan);
        for (size_t i = 0; i < n_scan; ++i) eval_pts.push_back(scan_cloud->point(i));
      } else {
        eval_pts.reserve(max_ev);
        const double stride = static_cast<double>(n_scan) / static_cast<double>(max_ev);
        for (size_t i = 0; i < max_ev; ++i) {
          const size_t idx = std::min(n_scan - 1, static_cast<size_t>(static_cast<double>(i) * stride));
          eval_pts.push_back(scan_cloud->point(idx));
        }
      }

      res.success = true;

      // RNG initialization
      std::mt19937_64 rng(cfg.random_seed != 0 ? cfg.random_seed : std::random_device{}());

      const int n_particles  = std::max(20, cfg.num_particles);
      const int n_iters      = std::max(1, cfg.num_iterations);
      const double s_xy      = std::max(0.05, req.search_xy);
      const double s_z       = std::max(0.0, req.search_z);
      const double s_yaw_rad = common_utils::deg_to_rad(std::clamp(req.search_yaw_deg, 1.0, 180.0));

      std::uniform_real_distribution<double> u_xy(-s_xy, s_xy);
      std::uniform_real_distribution<double> u_z(-s_z, s_z);
      std::uniform_real_distribution<double> u_yaw(-s_yaw_rad, s_yaw_rad);

      // 1. Initialize particles around seed pose (particle 0 is exact seed)
      std::vector<Particle> particles(static_cast<size_t>(n_particles));
      particles[0].pose = req.seed.toIsometry();
      for (int i = 1; i < n_particles; ++i) {
        Pose6D p = req.seed;
        p.x += u_xy(rng);
        p.y += u_xy(rng);
        p.z += (s_z > 1e-4) ? u_z(rng) : 0.0;
        p.yaw = common_utils::normalize_angle(p.yaw + u_yaw(rng));
        if (cfg.snap_z_to_map) {
          Eigen::Vector4d q(p.x, p.y, p.z, 1.0);
          size_t k_idx = 0;
          double sq_d  = 0.0;
          if (map_tree->nearest_neighbor_search(q, &k_idx, &sq_d) > 0 && sq_d <= cfg.z_snap_radius * cfg.z_snap_radius) {
            p.z = map_cloud->point(k_idx).z();
          }
        }
        particles[static_cast<size_t>(i)].pose = p.toIsometry();
      }

      // 2. Multi-stage Importance Sampling + Systematic Resampling
      double jitter_xy  = 0.35 * s_xy;
      double jitter_z   = 0.35 * s_z;
      double jitter_yaw = 0.35 * s_yaw_rad;

      for (int iter = 0; iter < n_iters; ++iter) {
        scoreParticles(particles, eval_pts, *map_tree, cfg, threads);
        if (on_progress) {
          on_progress(iter, particles);
        }

        if (iter + 1 < n_iters) {
          particles = systematicResampleAndPerturb(particles, jitter_xy, jitter_z, jitter_yaw, rng);
          jitter_xy *= std::clamp(cfg.decay_factor, 0.2, 0.9);
          jitter_z *= std::clamp(cfg.decay_factor, 0.2, 0.9);
          jitter_yaw *= std::clamp(cfg.decay_factor, 0.2, 0.9);
        }
      }

      // Sort particles by descending weight for mode extraction & debug visualization
      std::vector<size_t> order(particles.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return particles[a].weight > particles[b].weight; });

      // Compute weighted spread (position std & yaw std) across final particles
      computeParticleSpread(particles, res.position_std, res.yaw_std_deg);

      // 3. Select top-K spatially distinct modes and refine with small_gicp
      std::vector<Eigen::Isometry3d> candidates;
      const int top_k          = std::max(1, cfg.refine_top_k);
      const double min_yaw_rad = common_utils::deg_to_rad(cfg.mode_min_yaw_deg);
      for (size_t idx : order) {
        const auto& cand = particles[idx].pose;
        bool too_close   = false;
        for (const auto& prev : candidates) {
          const double d_xy  = (cand.translation().head<2>() - prev.translation().head<2>()).norm();
          const double d_yaw = rotationAngleDiff(cand, prev);
          if (d_xy < cfg.mode_min_dist && d_yaw < min_yaw_rad) {
            too_close = true;
            break;
          }
        }
        if (!too_close) {
          candidates.push_back(cand);
          if (static_cast<int>(candidates.size()) >= top_k) break;
        }
      }
      if (candidates.empty()) {
        candidates.push_back(particles[order[0]].pose);
      }

      Eigen::Isometry3d best_pose = candidates[0];
      double best_inlier_ratio    = -1.0;
      double best_rmse            = 999.0;
      int best_inliers            = 0;

      small_gicp::RegistrationSetting reg_setting;
      reg_setting.num_threads                 = threads;
      reg_setting.max_iterations              = std::max(5, cfg.refine_max_iterations);
      reg_setting.max_correspondence_distance = std::max(0.2, cfg.refine_max_corr_dist);
      reg_setting.voxel_resolution            = std::max(0.15, cfg.refine_voxel_resolution);

      for (const auto& init_T : candidates) {
        Eigen::Isometry3d refined_T = init_T;
        if (cfg.enable_gicp_refine) {
          small_gicp::RegistrationResult reg;
          if (map_voxelmap) {
            reg_setting.type = small_gicp::RegistrationSetting::VGICP;
            reg              = small_gicp::align(*map_voxelmap, *scan_cloud, init_T, reg_setting);
          } else {
            reg_setting.type = small_gicp::RegistrationSetting::GICP;
            reg              = small_gicp::align(*map_cloud, *scan_cloud, *map_tree, init_T, reg_setting);
          }
          if (reg.T_target_source.matrix().allFinite()) {
            refined_T = reg.T_target_source;
          }
        }

        double ratio = 0.0;
        double rmse  = 999.0;
        int inliers  = 0;
        evaluatePoseFit(refined_T, *scan_cloud, *map_tree, cfg.inlier_dist_thresh, inliers, ratio, rmse);

        // Prefer higher inlier ratio; break near-ties by lower RMSE
        const bool better = (ratio > best_inlier_ratio + 0.02) ||
                            (std::abs(ratio - best_inlier_ratio) <= 0.02 && rmse < best_rmse);
        if (better) {
          best_pose         = refined_T;
          best_inlier_ratio = ratio;
          best_rmse         = rmse;
          best_inliers      = inliers;
        }
      }

      res.pose              = best_pose;
      res.inlier_ratio      = std::max(0.0, best_inlier_ratio);
      res.rmse              = best_rmse;
      res.num_inliers       = best_inliers;
      res.total_eval_points = static_cast<int>(scan_cloud->size());
      res.particles         = std::move(particles);

      // 4. Strict convergence verification
      const bool ok_count = (res.num_inliers >= cfg.min_inlier_count);
      const bool ok_ratio = (res.inlier_ratio >= cfg.min_inlier_ratio);
      const bool ok_rmse  = (res.rmse <= cfg.max_rmse);
      res.converged       = ok_count && ok_ratio && ok_rmse && best_pose.matrix().allFinite();

      std::ostringstream oss;
      oss.precision(3);
      oss << std::fixed;
      if (res.converged) {
        oss << "Aligned (inlier=" << (res.inlier_ratio * 100.0) << "%, rmse=" << res.rmse << "m, pts=" << res.num_inliers << "/"
            << res.total_eval_points << ")";
      } else {
        oss << "Alignment FAILED: ";
        if (!ok_count) {
          oss << "inliers=" << res.num_inliers << " < " << cfg.min_inlier_count << " ";
        }
        if (!ok_ratio) {
          oss << "inlier_ratio=" << (res.inlier_ratio * 100.0) << "% < " << (cfg.min_inlier_ratio * 100.0) << "% ";
        }
        if (!ok_rmse) {
          oss << "rmse=" << res.rmse << "m > " << cfg.max_rmse << "m ";
        }
        oss << "— adjust approximate pose or search window and retry.";
      }
      res.message = oss.str();

      const auto t1  = std::chrono::steady_clock::now();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      return res;
    }

  private:
    mutable std::mutex mtx_;
    ParticleFilterConfig cfg_;
    small_gicp::PointCloud::ConstPtr map_cloud_;
    std::shared_ptr<const small_gicp::KdTree<small_gicp::PointCloud>> map_tree_;
    small_gicp::GaussianVoxelMap::ConstPtr map_voxelmap_;

    /**
     * @brief Score all particles in parallel against the prior map KdTree and normalize importance weights
     * @param particles Particle array updated in place with weights, inlier ratios, and RMSEs
     * @param eval_pts Subsampled scan points in base_link frame
     * @param map_tree KdTree of the prior 3D map
     * @param cfg Particle filter parameters
     * @param num_threads Number of OpenMP threads
     */
    static void scoreParticles(std::vector<Particle>& particles,
                               const std::vector<Eigen::Vector4d>& eval_pts,
                               const small_gicp::KdTree<small_gicp::PointCloud>& map_tree,
                               const ParticleFilterConfig& cfg,
                               int num_threads) {
      const double max_d2    = cfg.max_point_dist * cfg.max_point_dist;
      const double inv_2sig2 = 1.0 / (2.0 * std::max(0.05, cfg.likelihood_sigma) * std::max(0.05, cfg.likelihood_sigma));
      const double inl_d2    = cfg.inlier_dist_thresh * cfg.inlier_dist_thresh;
      const int n_part       = static_cast<int>(particles.size());
      const size_t n_pts     = eval_pts.size();

#ifdef _OPENMP
#pragma omp parallel for num_threads(num_threads) schedule(static)
#endif
      for (int i = 0; i < n_part; ++i) {
        auto& p      = particles[static_cast<size_t>(i)];
        double loss  = 0.0;
        double sq_in = 0.0;
        int inliers  = 0;

        for (size_t k = 0; k < n_pts; ++k) {
          const Eigen::Vector4d q = p.pose * eval_pts[k];
          size_t idx              = 0;
          double sq_d             = max_d2;
          if (map_tree.nearest_neighbor_search(q, &idx, &sq_d) == 0) {
            sq_d = max_d2;
          }
          loss += std::min(sq_d, max_d2) * inv_2sig2;
          if (sq_d <= inl_d2) {
            sq_in += sq_d;
            ++inliers;
          }
        }
        p.log_weight   = -loss / static_cast<double>(std::max<size_t>(1, n_pts));
        p.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(std::max<size_t>(1, n_pts));
        p.rmse         = (inliers > 0) ? std::sqrt(sq_in / static_cast<double>(inliers)) : cfg.max_point_dist;
      }

      // Log-sum-exp weight normalization with temperature scaling
      double max_lw = -std::numeric_limits<double>::infinity();
      for (const auto& p : particles) {
        if (p.log_weight > max_lw) max_lw = p.log_weight;
      }
      const double inv_temp = 1.0 / std::max(0.05, cfg.temperature);
      double sum_w          = 0.0;
      for (auto& p : particles) {
        const double w = std::exp((p.log_weight - max_lw) * inv_temp);
        p.weight       = std::isfinite(w) ? w : 0.0;
        sum_w += p.weight;
      }
      if (sum_w > 1e-12) {
        const double inv_sum = 1.0 / sum_w;
        for (auto& p : particles) p.weight *= inv_sum;
      } else {
        const double uni = 1.0 / static_cast<double>(std::max<size_t>(1, particles.size()));
        for (auto& p : particles) p.weight = uni;
      }
    }

    /**
     * @brief Perform low-variance systematic resampling followed by Gaussian pose perturbation
     * @param prev Previous weighted particle set
     * @param jitter_xy Gaussian XY perturbation standard deviation in meters
     * @param jitter_z Gaussian Z perturbation standard deviation in meters
     * @param jitter_yaw Gaussian yaw perturbation standard deviation in radians
     * @param rng Random number generator
     * @return Resampled and perturbed particle set
     */
    static std::vector<Particle> systematicResampleAndPerturb(const std::vector<Particle>& prev,
                                                              double jitter_xy,
                                                              double jitter_z,
                                                              double jitter_yaw,
                                                              std::mt19937_64& rng) {
      const size_t N = prev.size();
      std::vector<Particle> next(N);
      if (N == 0) return next;

      // Preserve the single highest-weight particle without perturbation (elitism)
      size_t best_idx = 0;
      for (size_t i = 1; i < N; ++i) {
        if (prev[i].weight > prev[best_idx].weight) best_idx = i;
      }
      next[0].pose = prev[best_idx].pose;

      std::uniform_real_distribution<double> u01(0.0, 1.0 / static_cast<double>(N));
      std::normal_distribution<double> n_xy(0.0, std::max(1e-4, jitter_xy));
      std::normal_distribution<double> n_z(0.0, std::max(1e-4, jitter_z));
      std::normal_distribution<double> n_yaw(0.0, std::max(1e-4, jitter_yaw));

      const double r0 = u01(rng);
      double cdf      = prev[0].weight;
      size_t j        = 0;
      for (size_t i = 1; i < N; ++i) {
        const double u = r0 + static_cast<double>(i) / static_cast<double>(N);
        while (u > cdf && j + 1 < N) {
          ++j;
          cdf += prev[j].weight;
        }
        Pose6D p = Pose6D::fromIsometry(prev[j].pose);
        p.x += n_xy(rng);
        p.y += n_xy(rng);
        if (jitter_z > 1e-4) p.z += n_z(rng);
        p.yaw        = common_utils::normalize_angle(p.yaw + n_yaw(rng));
        next[i].pose = p.toIsometry();
      }
      return next;
    }

    /**
     * @brief Compute weighted XY position and yaw standard deviations of a particle set
     * @param particles Weighted particles
     * @param pos_std_out Output weighted XY standard deviation in meters
     * @param yaw_std_deg_out Output weighted circular yaw standard deviation in degrees
     */
    static void computeParticleSpread(const std::vector<Particle>& particles, double& pos_std_out, double& yaw_std_deg_out) {
      pos_std_out     = 0.0;
      yaw_std_deg_out = 0.0;
      if (particles.empty()) return;

      double mx = 0.0, my = 0.0, sum_c = 0.0, sum_s = 0.0;
      for (const auto& p : particles) {
        const Pose6D p6 = Pose6D::fromIsometry(p.pose);
        mx += p.weight * p6.x;
        my += p.weight * p6.y;
        sum_c += p.weight * std::cos(p6.yaw);
        sum_s += p.weight * std::sin(p6.yaw);
      }
      const double mean_yaw = std::atan2(sum_s, sum_c);
      double var_pos        = 0.0;
      double var_yaw        = 0.0;
      for (const auto& p : particles) {
        const Pose6D p6 = Pose6D::fromIsometry(p.pose);
        const double dx = p6.x - mx;
        const double dy = p6.y - my;
        const double dyaw = common_utils::normalize_angle(p6.yaw - mean_yaw);
        var_pos += p.weight * (dx * dx + dy * dy);
        var_yaw += p.weight * (dyaw * dyaw);
      }
      pos_std_out     = std::sqrt(std::max(0.0, var_pos));
      yaw_std_deg_out = common_utils::rad_to_deg(std::sqrt(std::max(0.0, var_yaw)));
    }

    /**
     * @brief Evaluate full-scan geometric fit (inlier count, inlier ratio, RMSE) for a candidate pose
     * @param T_map_base Candidate robot pose in map frame
     * @param scan_cloud Preprocessed live scan cloud in base_link frame
     * @param map_tree KdTree of the prior 3D map
     * @param inlier_dist_thresh Distance threshold in meters for inlier classification
     * @param inliers_out Output count of inlier points
     * @param ratio_out Output fraction of inlier points in [0, 1]
     * @param rmse_out Output inlier RMSE in meters
     */
    static void evaluatePoseFit(const Eigen::Isometry3d& T_map_base,
                                const small_gicp::PointCloud& scan_cloud,
                                const small_gicp::KdTree<small_gicp::PointCloud>& map_tree,
                                double inlier_dist_thresh,
                                int& inliers_out,
                                double& ratio_out,
                                double& rmse_out) {
      const double thr2 = inlier_dist_thresh * inlier_dist_thresh;
      double sum_sq     = 0.0;
      int inliers       = 0;
      const size_t n    = scan_cloud.size();
      for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector4d q = T_map_base * scan_cloud.point(i);
        size_t idx              = 0;
        double sq_d             = 0.0;
        if (map_tree.nearest_neighbor_search(q, &idx, &sq_d) > 0 && sq_d <= thr2) {
          sum_sq += sq_d;
          ++inliers;
        }
      }
      inliers_out = inliers;
      ratio_out   = (n > 0) ? (static_cast<double>(inliers) / static_cast<double>(n)) : 0.0;
      rmse_out    = (inliers > 0) ? std::sqrt(sum_sq / static_cast<double>(inliers)) : 999.0;
    }
  };

  /**
   * @brief Factory for instantiating pluggable initial pose estimation methods by name
   */
  class InitialPoseEstimatorFactory {
  public:
    /**
     * @brief Check whether a given estimator method name is supported
     * @param method Method name string (e.g., "particle_filter")
     * @return True if supported, false otherwise
     */
    static bool isSupported(const std::string& method) {
      return method == "particle_filter" || method == "pf" || method == "mcl";
    }

    /**
     * @brief Get a comma-separated list of supported estimator method names
     * @return Available method names string
     */
    static std::string availableMethods() { return "particle_filter"; }

    /**
     * @brief Create an estimator instance by method name
     * @param method Estimator method identifier
     * @param pf_cfg Configuration used when creating a particle_filter estimator
     * @return Shared pointer to the created InitialPoseEstimatorBase, or nullptr if unsupported
     */
    static std::shared_ptr<InitialPoseEstimatorBase> create(const std::string& method,
                                                            const ParticleFilterConfig& pf_cfg = ParticleFilterConfig()) {
      if (method == "particle_filter" || method == "pf" || method == "mcl") {
        return std::make_shared<ParticleFilterEstimator>(pf_cfg);
      }
      return nullptr;
    }
  };

} // namespace simple_localization
