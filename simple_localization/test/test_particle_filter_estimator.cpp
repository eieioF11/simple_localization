#include <cmath>
#include <iostream>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common_utils/utility/math_utils.hpp"
#include "simple_localization/core/map_localizer_core.hpp"
#include "simple_localization/core/particle_filter_estimator.hpp"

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
   * @brief Generate an asymmetric 3D room map with walls and internal partitions
   * @return Vector of 3D points in world frame
   */
  std::vector<Eigen::Vector3f> makeRoomMap() {
    std::vector<Eigen::Vector3f> pts;
    for (float x = -8.0f; x <= 8.0f; x += 0.3f) {
      for (float y = -6.0f; y <= 6.0f; y += 0.3f) {
        pts.emplace_back(x, y, 0.0f);
      }
    }
    for (float z = 0.25f; z <= 2.4f; z += 0.25f) {
      for (float x = -8.0f; x <= 8.0f; x += 0.22f) {
        pts.emplace_back(x, -6.0f, z);
        pts.emplace_back(x, 6.0f, z);
      }
      for (float y = -6.0f; y <= 6.0f; y += 0.22f) {
        pts.emplace_back(-8.0f, y, z);
        pts.emplace_back(8.0f, y, z);
      }
      for (float y = -6.0f; y <= 0.5f; y += 0.22f) {
        pts.emplace_back(3.0f, y, z);
      }
      for (float x = -5.0f; x <= -1.5f; x += 0.22f) {
        pts.emplace_back(x, 2.5f, z);
      }
    }
    return pts;
  }

  /**
   * @brief Simulate a base_link scan from a ground-truth pose in the room map
   * @param world_pts World-frame map points
   * @param T_gt Ground-truth pose
   * @return Simulated base-frame scan points
   */
  std::vector<Eigen::Vector3f> makeScan(const std::vector<Eigen::Vector3f>& world_pts, const Eigen::Isometry3d& T_gt) {
    const Eigen::Isometry3f T_inv = T_gt.inverse().cast<float>();
    std::vector<Eigen::Vector3f> scan;
    for (size_t i = 0; i < world_pts.size(); i += 2) {
      const Eigen::Vector3f p = T_inv * world_pts[i];
      const float r           = p.norm();
      if (r >= 0.8f && r <= 12.0f) scan.push_back(p);
    }
    return scan;
  }

  /**
   * @brief Verify ParticleFilterEstimator converges from a rough user pose, emits debug particles, and warns on failure
   */
  void test_particle_filter_success_and_failure() {
    auto map_pts = makeRoomMap();

    MapLocalizerConfig mcfg;
    mcfg.map_voxel_size         = 0.25;
    mcfg.vgicp_voxel_resolution = 0.8;
    mcfg.num_threads            = 2;
    MapLocalizerCore loc(mcfg);
    check(loc.setMap(map_pts), "Prior map setup must succeed");

    ParticleFilterConfig pcfg;
    pcfg.num_particles      = 240;
    pcfg.num_iterations     = 3;
    pcfg.num_threads        = 2;
    pcfg.min_inlier_ratio   = 0.55;
    pcfg.max_rmse           = 0.30;
    pcfg.random_seed        = 12345;

    auto est = InitialPoseEstimatorFactory::create("particle_filter", pcfg);
    check(static_cast<bool>(est) && est->name() == "particle_filter", "Factory must create particle_filter");
    est->setMap(loc.mapCloud(), loc.mapTree(), loc.mapVoxelmap());
    check(est->hasMap(), "Estimator must report hasMap() == true");

    // True pose
    Pose6D gt;
    gt.x   = -1.5;
    gt.y   = -1.0;
    gt.z   = 0.0;
    gt.yaw = common_utils::deg_to_rad(-35.0);
    const Eigen::Isometry3d T_gt = gt.toIsometry();
    auto scan                    = makeScan(map_pts, T_gt);

    // Rough user approximate seed (off by ~1.3m XY and 28 deg yaw!)
    InitialPoseRequest req;
    req.seed.x         = gt.x + 1.0;
    req.seed.y         = gt.y - 0.8;
    req.seed.z         = 0.0;
    req.seed.yaw       = gt.yaw + common_utils::deg_to_rad(28.0);
    req.search_xy      = 2.2;
    req.search_z       = 0.1;
    req.search_yaw_deg = 45.0;

    int progress_calls = 0;
    const auto res = est->estimate(scan, req, [&](int /*stage*/, const std::vector<Particle>& pts) {
      if (!pts.empty()) ++progress_calls;
    });

    check(res.success && res.converged, "ParticleFilter must converge from approximate seed");
    check(progress_calls == pcfg.num_iterations, "Progress callback must fire once per stage for debug visualization");
    check(static_cast<int>(res.particles.size()) == pcfg.num_particles, "Final debug particles must be populated");

    const double pos_err = (res.pose.translation() - T_gt.translation()).norm();
    const double rot_err = common_utils::rad_to_deg(rotationAngleDiff(res.pose, T_gt));
    check(pos_err < 0.15, "Aligned position error must be < 0.15 m");
    check(rot_err < 3.0, "Aligned yaw error must be < 3.0 deg");

    // Case 2: Seed placed completely outside the map (30 m away) -> must fail convergence cleanly!
    InitialPoseRequest bad_req = req;
    bad_req.seed.x             = 30.0;
    bad_req.seed.y             = -25.0;
    bad_req.search_xy          = 2.0;
    const auto bad_res         = est->estimate(scan, bad_req);
    check(bad_res.success && !bad_res.converged, "Out-of-map seed must report converged=false (triggering UI warning)");
    check(!bad_res.message.empty(), "Failed alignment must include a human-readable warning message");
  }

} // namespace

/**
 * @brief Entry point for ParticleFilterEstimator standalone pure-C++ unit tests
 * @return 0 on success, 1 on failure
 */
int main() {
  test_particle_filter_success_and_failure();
  if (g_failures > 0) {
    std::cerr << "test_particle_filter_estimator FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "test_particle_filter_estimator PASSED\n";
  return 0;
}
