#include <cmath>
#include <iostream>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common_utils/utility/math_utils.hpp"
#include "simple_localization/core/map_localizer_core.hpp"

using namespace simple_localization;

namespace {

  int g_failures = 0;

  /**
   * @brief Assert a test condition and increment the failure count on error
   * @param cond Condition expected to be true
   * @param msg Error description printed when cond is false
   */
  void check(bool cond, const char* msg) {
    if (!cond) {
      std::cerr << "[FAIL] " << msg << "\n";
      ++g_failures;
    }
  }

  /**
   * @brief Generate a structured synthetic 3D indoor room (floor, walls, and pillars) for registration tests
   * @return Dense vector of 3D map points in world frame
   */
  std::vector<Eigen::Vector3f> makeSyntheticRoomMap() {
    std::vector<Eigen::Vector3f> pts;
    // Floor (z = 0)
    for (float x = -8.0f; x <= 8.0f; x += 0.25f) {
      for (float y = -6.0f; y <= 6.0f; y += 0.25f) {
        pts.emplace_back(x, y, 0.0f);
      }
    }
    // 4 outer walls (height 0..2.5m)
    for (float z = 0.2f; z <= 2.4f; z += 0.25f) {
      for (float x = -8.0f; x <= 8.0f; x += 0.2f) {
        pts.emplace_back(x, -6.0f, z);
        pts.emplace_back(x, 6.0f, z);
      }
      for (float y = -6.0f; y <= 6.0f; y += 0.2f) {
        pts.emplace_back(-8.0f, y, z);
        pts.emplace_back(8.0f, y, z);
      }
    }
    // Asymmetric interior partition + pillar so yaw & XY are uniquely constrained
    for (float z = 0.2f; z <= 2.4f; z += 0.2f) {
      for (float y = -6.0f; y <= -1.0f; y += 0.2f) {
        pts.emplace_back(2.5f, y, z);
      }
      for (float x = -4.0f; x <= -2.0f; x += 0.2f) {
        pts.emplace_back(x, 2.0f, z);
      }
      for (float a = 0.0f; a < 6.283f; a += 0.3f) {
        pts.emplace_back(4.0f + 0.6f * std::cos(a), 3.0f + 0.6f * std::sin(a), z);
      }
    }
    return pts;
  }

  /**
   * @brief Transform world-frame map points into a robot base_link scan by inverse ground-truth pose
   * @param world_pts World-frame 3D environment points
   * @param T_map_base_gt Ground-truth robot pose in map frame
   * @return Simulated scan points in base_link frame
   */
  std::vector<Eigen::Vector3f> simulateScanAtPose(const std::vector<Eigen::Vector3f>& world_pts,
                                                  const Eigen::Isometry3d& T_map_base_gt) {
    const Eigen::Isometry3f T_inv = T_map_base_gt.inverse().cast<float>();
    std::vector<Eigen::Vector3f> scan;
    scan.reserve(world_pts.size() / 2);
    for (size_t i = 0; i < world_pts.size(); i += 2) {
      const Eigen::Vector3f p = T_inv * world_pts[i];
      const float r           = p.norm();
      if (r >= 0.8f && r <= 12.0f) {
        scan.push_back(p);
      }
    }
    return scan;
  }

  /**
   * @brief Verify MapLocalizerCore converges from a perturbed pose and rejects completely mismatched scans
   */
  void test_map_localizer_convergence_and_rejection() {
    auto map_pts = makeSyntheticRoomMap();

    MapLocalizerConfig cfg;
    cfg.map_voxel_size              = 0.25;
    cfg.scan_voxel_size             = 0.25;
    cfg.vgicp_voxel_resolution      = 0.8;
    cfg.max_correspondence_distance = 1.5;
    cfg.num_threads                 = 2;
    cfg.correction_alpha            = 1.0;
    cfg.min_inlier_ratio            = 0.50;
    cfg.max_rmse                    = 0.30;

    MapLocalizerCore loc(cfg);
    check(loc.setMap(map_pts), "setMap must succeed on synthetic room map");
    check(loc.hasMap(), "hasMap must be true after setMap");

    Pose6D gt;
    gt.x   = 1.2;
    gt.y   = -0.8;
    gt.z   = 0.0;
    gt.yaw = common_utils::deg_to_rad(25.0);
    const Eigen::Isometry3d T_gt = gt.toIsometry();

    // Perturbed initial guess (0.45m XY error, 8 deg yaw error)
    Pose6D init = gt;
    init.x += 0.35;
    init.y -= 0.30;
    init.yaw += common_utils::deg_to_rad(8.0);
    loc.setInitialPose(init.toIsometry(), Eigen::Isometry3d::Identity());

    auto scan      = simulateScanAtPose(map_pts, T_gt);
    const auto res = loc.update(scan, Eigen::Isometry3d::Identity());

    std::cout << "[test_map_localizer_core] accepted=" << res.accepted << " reason='" << res.reject_reason
              << "' inlier=" << res.inlier_ratio << " (" << res.num_inliers << "/" << res.total_eval_points
              << ") rmse=" << res.rmse << " min_eig=" << res.min_eigenvalue << "\n";

    check(res.attempted && res.accepted, "MapLocalizerCore update must accept well-matched scan");
    const double pos_err = (res.T_map_base.translation() - T_gt.translation()).norm();
    const double rot_err = common_utils::rad_to_deg(rotationAngleDiff(res.T_map_base, T_gt));
    check(pos_err < 0.12, "Converged position error must be < 0.12 m");
    check(rot_err < 2.5, "Converged rotation error must be < 2.5 deg");
    check(res.inlier_ratio > 0.75, "Inlier ratio should exceed 75% on synthetic room");

    // Completely mismatched scan far outside the room -> must be rejected
    Pose6D far_pose;
    far_pose.x = 50.0;
    far_pose.y = 50.0;
    loc.setInitialPose(far_pose.toIsometry(), Eigen::Isometry3d::Identity());
    const auto bad = loc.update(scan, Eigen::Isometry3d::Identity());
    check(bad.attempted && !bad.accepted, "Completely mismatched scan must be rejected");
  }

} // namespace

/**
 * @brief Entry point for MapLocalizerCore standalone pure-C++ unit tests
 * @return 0 on success, 1 on failure
 */
int main() {
  test_map_localizer_convergence_and_rejection();
  if (g_failures > 0) {
    std::cerr << "test_map_localizer_core FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "test_map_localizer_core PASSED\n";
  return 0;
}
