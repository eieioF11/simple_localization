#include "initial_pose_estimator/initial_pose_estimator_component.hpp"

/**
 * @brief Standalone executable entry point for the InitialPoseEstimator component node
 * @param argc Number of command-line arguments
 * @param argv Array of command-line argument strings
 * @return Exit status code
 */
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<simple_localization::InitialPoseEstimator>();
  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  exec.spin();
  rclcpp::shutdown();
  return 0;
}
