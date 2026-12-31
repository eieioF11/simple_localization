#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common_utils/utility/math_utils.hpp"

namespace simple_localization {

  /**
   * @brief 6-DoF pose representation (position [m] and ZYX Euler angles [rad])
   */
  struct Pose6D {
    double x     = 0.0;
    double y     = 0.0;
    double z     = 0.0;
    double roll  = 0.0;
    double pitch = 0.0;
    double yaw   = 0.0;

    /**
     * @brief Convert this 6-DoF pose to an Eigen::Isometry3d transform
     * @return Rigid transformation in SE(3)
     */
    Eigen::Isometry3d toIsometry() const {
      Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
      T.translation()     = Eigen::Vector3d(x, y, z);
      Eigen::AngleAxisd rz(yaw, Eigen::Vector3d::UnitZ());
      Eigen::AngleAxisd ry(pitch, Eigen::Vector3d::UnitY());
      Eigen::AngleAxisd rx(roll, Eigen::Vector3d::UnitX());
      T.linear() = (rz * ry * rx).toRotationMatrix();
      return T;
    }

    /**
     * @brief Construct a Pose6D from an Eigen::Isometry3d transform
     * @param T Rigid transformation in SE(3)
     * @return Extracted 6-DoF pose with normalized ZYX Euler angles
     */
    static Pose6D fromIsometry(const Eigen::Isometry3d& T) {
      Pose6D p;
      p.x = T.translation().x();
      p.y = T.translation().y();
      p.z = T.translation().z();

      const Eigen::Matrix3d R = T.linear();
      const double sy         = -R(2, 0);
      if (std::abs(sy) < 0.999999) {
        p.pitch = std::asin(std::clamp(sy, -1.0, 1.0));
        p.roll  = std::atan2(R(2, 1), R(2, 2));
        p.yaw   = std::atan2(R(1, 0), R(0, 0));
      } else {
        p.pitch = (sy >= 0.0) ? (0.5 * common_utils::PI) : (-0.5 * common_utils::PI);
        p.roll  = std::atan2(-R(1, 2), R(1, 1));
        p.yaw   = 0.0;
      }
      p.roll  = common_utils::normalize_angle(p.roll);
      p.pitch = common_utils::normalize_angle(p.pitch);
      p.yaw   = common_utils::normalize_angle(p.yaw);
      return p;
    }
  };

  /**
   * @brief Smoothly interpolate between two SE(3) transforms using linear translation and SLERP rotation
   * @param T0 Start rigid transform
   * @param T1 Target rigid transform
   * @param alpha Interpolation factor clamped to [0, 1]
   * @return Interpolated rigid transform in SE(3)
   */
  inline Eigen::Isometry3d interpolateIsometry(const Eigen::Isometry3d& T0, const Eigen::Isometry3d& T1, double alpha) {
    const double a      = std::clamp(alpha, 0.0, 1.0);
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation()     = (1.0 - a) * T0.translation() + a * T1.translation();
    Eigen::Quaterniond q0(T0.linear());
    Eigen::Quaterniond q1(T1.linear());
    q0.normalize();
    q1.normalize();
    if (q0.dot(q1) < 0.0) {
      q1.coeffs() = -q1.coeffs();
    }
    T.linear() = q0.slerp(a, q1).toRotationMatrix();
    return T;
  }

  /**
   * @brief Compute the rotational angle distance between two SE(3) transforms
   * @param T0 First rigid transform
   * @param T1 Second rigid transform
   * @return Angular difference in radians in [0, pi]
   */
  inline double rotationAngleDiff(const Eigen::Isometry3d& T0, const Eigen::Isometry3d& T1) {
    Eigen::Quaterniond q0(T0.linear());
    Eigen::Quaterniond q1(T1.linear());
    q0.normalize();
    q1.normalize();
    return q0.angularDistance(q1);
  }

  /**
   * @brief Single particle hypothesis with pose, normalized importance weight, and geometric fit metrics
   */
  struct Particle {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    double weight          = 0.0;
    double log_weight      = 0.0;
    double inlier_ratio    = 0.0;
    double rmse            = 0.0;
  };

  /**
   * @brief Request parameters for initial pose estimation around an approximate user-provided seed
   */
  struct InitialPoseRequest {
    Pose6D seed;
    double search_xy      = 2.5;  // [m] Half-width / std-scale of XY search window
    double search_z       = 0.4;  // [m] Half-width of Z search window
    double search_yaw_deg = 45.0; // [deg] Half-width of yaw search window (set 180 for full circle)
  };

  /**
   * @brief Result of an initial pose estimation run including debug particles and convergence diagnostics
   */
  struct InitialPoseResult {
    bool success           = false; // True if estimation ran without missing map/scan errors
    bool converged         = false; // True only if geometric quality thresholds passed
    std::string method     = "particle_filter";
    std::string message;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    double rmse            = 0.0;
    double inlier_ratio    = 0.0;
    int num_inliers        = 0;
    int total_eval_points  = 0;
    double position_std    = 0.0;
    double yaw_std_deg     = 0.0;
    double elapsed_ms      = 0.0;
    std::vector<Particle> particles;
  };

  /**
   * @brief Result of one scan-to-prior-map localization step
   */
  struct MapMatchResult {
    bool attempted          = false;
    bool accepted           = false;
    bool degenerate         = false;
    double rmse             = 0.0;
    double inlier_ratio     = 0.0;
    int num_inliers         = 0;
    int total_eval_points   = 0;
    double min_eigenvalue   = 0.0;
    double trans_correction = 0.0;
    double rot_correction   = 0.0;
    double solve_ms         = 0.0;
    Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    std::string reject_reason;
  };

} // namespace simple_localization
