# simple_localization

[![Release .deb](https://github.com/eieioF11/simple_localization/actions/workflows/release.yml/badge.svg)](https://github.com/eieioF11/simple_localization/actions/workflows/release.yml)

A modular 3D LiDAR **Localization & Initial Pose Estimation** stack for ROS 2 (Jazzy), built to reuse `simple_slam`'s odometry frontends (`lio_odometry` / `scan_matcher`) and integrate seamlessly with `mpc_navigation`.

---

## Architecture

- **Pure C++17 Core (`simple_localization::core`)** — **ZERO ROS 2 / ZERO PCL** (`Eigen3` + `small_gicp` + `common_utils::core` + `OpenMP`):
  - `MapLocalizerCore`: Precomputes a frozen `small_gicp::GaussianVoxelMap` + `KdTree` once for a prior 3D map, aligns live deskewed scans (`VGICP` / `GICP`), checks geometric inlier ratio, RMSE, and Hessian degeneracy, and smoothly updates $T_{\text{map}\leftarrow\text{odom}}$ via SE(3) SLERP.
  - `InitialPoseEstimatorBase` + `InitialPoseEstimatorFactory`: Pluggable interface designed to experiment with multiple initial pose estimation algorithms.
  - `ParticleFilterEstimator`: Multi-stage 3D/2.5D SIR Particle Filter (importance sampling + systematic resampling + top-K `small_gicp` refinement) with debug particle export and strict convergence verification.
- **Thin ROS 2 Composable Nodes (`component_container_mt` / Intra-Process)**:
  - `map_localizer`: Loads `map.pcd` (+ optional `map.yaml`/`map.pgm`), publishes latched `/map_builder/global_map` & `/map`, aligns live `/scan_matcher/out_points`, and broadcasts `map -> odom` TF at 20 Hz.
  - `initial_pose_estimator`: Subscribes to `/map_builder/global_map`, `/scan_matcher/out_points`, and `/initialpose`, runs the selected estimator on `/initial_pose_estimator/estimate`, publishes debug particles (`/initial_pose_estimator/particles` & `/initial_pose_estimator/particles_debug`), and applies converged poses to `/simple_localization/aligned_pose`.
- **Built-in Offline Web Viewer (`web_viewer`, port `8082`)**:
  - 3-way viewer switching via `/web_viewer/registry` (`simple_slam` :8080 ⇔ `simple_localization` :8082 ⇔ `mpc_navigation` :8081).
  - Saved map selection & loading (`~/map`), interactive click-and-drag approximate pose placement, one-click **PF 位置合わせ**, color-coded **Debug Particles** visualization, prominent **Warning Banner** on alignment failure, and one-click **「Navigation に戻る」** banner upon convergence.
  - `/diagnostics` compact 3D sensor pill + Manage → Sensor Details panel, YAML Parameter Editor, Launch Control, Rosbag Recorder/Manager, and System Monitor.

---

## Packages

| Package | Description |
| --- | --- |
| `simple_localization` | Pure C++17 core (`include/simple_localization/core/`), WebViewer (`web_viewer`), launches, YAML configs, standalone CTest unit tests |
| `map_localizer` | ROS 2 component node wrapping `MapLocalizerCore` |
| `initial_pose_estimator` | ROS 2 component node wrapping `InitialPoseEstimatorBase` (`ParticleFilterEstimator`, etc.) |

---

## Quick Start

### Build (ROS 2 Jazzy)

```bash
cd ~/ros2_ws
colcon build --packages-select simple_localization map_localizer initial_pose_estimator --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

### Launch

```bash
# With LIO frontend (3D LiDAR + IMU) + WebViewer (http://<host>:8082)
ros2 launch simple_localization simple_localization.launch.py map_path:=~/map/<your_map_dir>/map.pcd

# Without IMU (scan_matcher v1 frontend) + WebViewer
ros2 launch simple_localization simple_localization_v1.launch.py map_path:=~/map/<your_map_dir>/map.pcd

# Combined: simple_slam frontend + simple_localization (:8082) + mpc_navigation (:8081)
ros2 launch simple_localization localization_navigation.launch.py \
  frontend:=lio \
  robot_type:=ugv \
  map_path:=~/map/<your_map_dir>/map.pcd

# Combined Gazebo 3D Simulation: sim_3d + simple_slam frontend + simple_localization (:8082) + mpc_navigation (:8081)
# (Build & save a map first with: ros2 launch mpc_navigation sim_3d_slam.launch.py)
ros2 launch simple_localization sim_3d_localization_navigation.launch.py \
  robot_type:=ugv \
  map_path:=~/map/<your_map_dir>/map.pcd

# Standalone WebViewer only (launch localization from browser)
ros2 launch simple_localization web_viewer.launch.py
```

### Pure C++ Standalone Core Tests (No ROS 2 Required)

```bash
cmake -S src/simple_localization/simple_localization -B /tmp/build_sloc_core \
  -DSIMPLE_LOC_BUILD_ROS2=OFF \
  -DCMAKE_PREFIX_PATH="$PWD/install/small_gicp;$PWD/install/common_utils"
cmake --build /tmp/build_sloc_core -j2
ctest --test-dir /tmp/build_sloc_core --output-on-failure
```

---

## License

MIT License — see [LICENSE](LICENSE).
