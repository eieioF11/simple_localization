#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <tf2/utils.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "common_utils/utility/math_utils.hpp"
#include "extension_node/extension_node.hpp"
#include "simple_localization/core/particle_filter_estimator.hpp"

namespace simple_localization {

  /**
   * @brief Thin ROS 2 component wrapper around InitialPoseEstimatorBase (default: ParticleFilterEstimator).
   *        Receives the latched prior 3D map, live deskewed scan, and an approximate user seed pose
   *        on /initialpose, then executes the selected initial pose estimation method on /initial_pose_estimator/estimate,
   *        publishing debug particles (/initial_pose_estimator/particles) and applying converged poses
   *        to /simple_localization/aligned_pose.
   */
  class InitialPoseEstimator : public ext_rclcpp::ExtensionNode {
  public:
    /**
     * @brief Construct InitialPoseEstimator with ROS 2 component options
     * @param options ROS 2 node options
     */
    explicit InitialPoseEstimator(const rclcpp::NodeOptions& options) : InitialPoseEstimator("", options) {}

    /**
     * @brief Construct InitialPoseEstimator, declare parameters, create the estimator backend, and bind ROS interfaces
     * @param name_space Optional ROS namespace
     * @param options ROS 2 node options
     */
    InitialPoseEstimator(const std::string& name_space = "", const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : ext_rclcpp::ExtensionNode("initial_pose_estimator", name_space, options), tf_buffer_(get_clock()), tf_listener_(tf_buffer_) {
      RCLCPP_INFO(this->get_logger(), "Starting InitialPoseEstimator component...");

      map_frame_id_  = param<std::string>("initial_pose_estimator.map_frame_id", "map");
      base_frame_id_ = param<std::string>("initial_pose_estimator.base_frame_id", "base_link");

      std::string global_map_topic   = param<std::string>("initial_pose_estimator.global_map_topic", "/map_builder/global_map");
      std::string scan_topic         = param<std::string>("initial_pose_estimator.scan_topic", "/scan_matcher/out_points");
      std::string initialpose_topic  = param<std::string>("initial_pose_estimator.initialpose_topic", "/initialpose");
      std::string aligned_pose_topic = param<std::string>("initial_pose_estimator.aligned_pose_topic", "/simple_localization/aligned_pose");

      method_                       = param<std::string>("initial_pose_estimator.method", "particle_filter");
      map_voxel_size_               = param<double>("initial_pose_estimator.map_voxel_size", 0.25);
      map_vgicp_resolution_         = param<double>("initial_pose_estimator.map_vgicp_resolution", 0.8);
      auto_estimate_on_initialpose_ = param<bool>("initial_pose_estimator.auto_estimate_on_initialpose", false);

      req_cfg_.search_xy      = param<double>("initial_pose_estimator.search_xy", 2.5);
      req_cfg_.search_z       = param<double>("initial_pose_estimator.search_z", 0.4);
      req_cfg_.search_yaw_deg = param<double>("initial_pose_estimator.search_yaw_deg", 45.0);

      pf_cfg_.num_particles           = param<int>("initial_pose_estimator.particle_filter.num_particles", 300);
      pf_cfg_.num_iterations          = param<int>("initial_pose_estimator.particle_filter.num_iterations", 3);
      pf_cfg_.decay_factor            = param<double>("initial_pose_estimator.particle_filter.decay_factor", 0.55);
      pf_cfg_.likelihood_sigma        = param<double>("initial_pose_estimator.particle_filter.likelihood_sigma", 0.45);
      pf_cfg_.max_point_dist          = param<double>("initial_pose_estimator.particle_filter.max_point_dist", 1.5);
      pf_cfg_.temperature             = param<double>("initial_pose_estimator.particle_filter.temperature", 0.35);
      pf_cfg_.scan_voxel_size         = param<double>("initial_pose_estimator.particle_filter.scan_voxel_size", 0.35);
      pf_cfg_.min_range               = param<double>("initial_pose_estimator.particle_filter.min_range", 0.5);
      pf_cfg_.max_range               = param<double>("initial_pose_estimator.particle_filter.max_range", 45.0);
      pf_cfg_.eval_max_points         = param<int>("initial_pose_estimator.particle_filter.eval_max_points", 300);
      pf_cfg_.num_threads             = param<int>("initial_pose_estimator.particle_filter.num_threads", 2);
      pf_cfg_.snap_z_to_map           = param<bool>("initial_pose_estimator.particle_filter.snap_z_to_map", false);
      pf_cfg_.z_snap_radius           = param<double>("initial_pose_estimator.particle_filter.z_snap_radius", 1.5);
      pf_cfg_.enable_gicp_refine      = param<bool>("initial_pose_estimator.particle_filter.enable_gicp_refine", true);
      pf_cfg_.refine_top_k            = param<int>("initial_pose_estimator.particle_filter.refine_top_k", 3);
      pf_cfg_.refine_max_corr_dist    = param<double>("initial_pose_estimator.particle_filter.refine_max_corr_dist", 1.5);
      pf_cfg_.refine_voxel_resolution = param<double>("initial_pose_estimator.particle_filter.refine_voxel_resolution", 0.8);
      pf_cfg_.refine_max_iterations   = param<int>("initial_pose_estimator.particle_filter.refine_max_iterations", 25);
      pf_cfg_.inlier_dist_thresh      = param<double>("initial_pose_estimator.particle_filter.inlier_dist_thresh", 0.45);
      pf_cfg_.min_inlier_ratio        = param<double>("initial_pose_estimator.particle_filter.min_inlier_ratio", 0.45);
      pf_cfg_.max_rmse                = param<double>("initial_pose_estimator.particle_filter.max_rmse", 0.35);
      pf_cfg_.min_inlier_count        = param<int>("initial_pose_estimator.particle_filter.min_inlier_count", 25);
      pf_cfg_.random_seed             = static_cast<uint64_t>(param<int>("initial_pose_estimator.particle_filter.random_seed", 42));

      estimator_ = InitialPoseEstimatorFactory::create(method_, pf_cfg_);
      if (!estimator_) {
        RCLCPP_WARN(this->get_logger(), "Unsupported method '%s', falling back to 'particle_filter'", method_.c_str());
        method_    = "particle_filter";
        estimator_ = InitialPoseEstimatorFactory::create(method_, pf_cfg_);
      }

      // Publishers
      aligned_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(aligned_pose_topic, rclcpp::QoS(10));
      seed_pose_pub_    = this->create_publisher<geometry_msgs::msg::PoseStamped>("/initial_pose_estimator/seed_pose", rclcpp::QoS(10));
      particles_pub_    = this->create_publisher<geometry_msgs::msg::PoseArray>("/initial_pose_estimator/particles", rclcpp::QoS(10));
      particles_json_pub_ =
          this->create_publisher<std_msgs::msg::String>("/initial_pose_estimator/particles_debug", rclcpp::QoS(10));
      result_pub_ = this->create_publisher<std_msgs::msg::String>("/initial_pose_estimator/result", rclcpp::QoS(10));

      // Subscribers
      rclcpp::SubscriptionOptions latched_sub_opts;
      latched_sub_opts.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
      map_sub_                                = this->create_subscription<sensor_msgs::msg::PointCloud2>(
          global_map_topic, rclcpp::QoS(1).transient_local().reliable(),
          std::bind(&InitialPoseEstimator::mapCallback, this, std::placeholders::_1), latched_sub_opts);

      scan_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
          scan_topic, rclcpp::QoS(5).best_effort(), std::bind(&InitialPoseEstimator::scanCallback, this, std::placeholders::_1));

      initialpose_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
          initialpose_topic, rclcpp::QoS(10), std::bind(&InitialPoseEstimator::initialPoseCallback, this, std::placeholders::_1));

      // Estimate service
      estimate_srv_ = this->create_service<std_srvs::srv::Trigger>(
          "/initial_pose_estimator/estimate",
          [this](const std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr res) {
            const InitialPoseResult est = runEstimation();
            res->success                = est.converged;
            res->message                = est.message;
          });

      // Dynamic parameter callback
      param_cb_handle_ = this->add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        std::lock_guard<std::mutex> lock(state_mtx_);
        bool rebuild_pf = false;

        for (const auto& p : params) {
          const auto& name = p.get_name();
          if (name == "initial_pose_estimator.method") {
            const std::string next = p.as_string();
            if (!InitialPoseEstimatorFactory::isSupported(next)) {
              result.successful = false;
              result.reason     = "Unsupported method '" + next + "'. Available: " + InitialPoseEstimatorFactory::availableMethods();
              return result;
            }
            method_    = next;
            rebuild_pf = true;
          } else if (name == "initial_pose_estimator.search_xy") {
            req_cfg_.search_xy = std::max(0.1, p.as_double());
          } else if (name == "initial_pose_estimator.search_z") {
            req_cfg_.search_z = std::max(0.0, p.as_double());
          } else if (name == "initial_pose_estimator.search_yaw_deg") {
            req_cfg_.search_yaw_deg = std::clamp(p.as_double(), 1.0, 180.0);
          } else if (name == "initial_pose_estimator.particle_filter.num_particles") {
            pf_cfg_.num_particles = std::clamp(static_cast<int>(p.as_int()), 20, 5000);
            rebuild_pf            = true;
          } else if (name == "initial_pose_estimator.particle_filter.num_iterations") {
            pf_cfg_.num_iterations = std::clamp(static_cast<int>(p.as_int()), 1, 15);
            rebuild_pf             = true;
          } else if (name == "initial_pose_estimator.particle_filter.min_inlier_ratio") {
            pf_cfg_.min_inlier_ratio = std::clamp(p.as_double(), 0.05, 1.0);
            rebuild_pf               = true;
          } else if (name == "initial_pose_estimator.particle_filter.max_rmse") {
            pf_cfg_.max_rmse = std::max(0.05, p.as_double());
            rebuild_pf       = true;
          } else if (name == "initial_pose_estimator.particle_filter.snap_z_to_map") {
            pf_cfg_.snap_z_to_map = p.as_bool();
            rebuild_pf            = true;
          } else if (name == "initial_pose_estimator.auto_estimate_on_initialpose") {
            auto_estimate_on_initialpose_ = p.as_bool();
          }
        }

        if (rebuild_pf) {
          estimator_ = InitialPoseEstimatorFactory::create(method_, pf_cfg_);
          if (estimator_ && map_cloud_ && map_tree_) {
            estimator_->setMap(map_cloud_, map_tree_, map_voxelmap_);
          }
        }
        return result;
      });
    }

  private:
    std::string map_frame_id_;
    std::string base_frame_id_;
    std::string method_ = "particle_filter";
    double map_voxel_size_               = 0.25;
    double map_vgicp_resolution_         = 0.8;
    bool auto_estimate_on_initialpose_   = false;

    InitialPoseRequest req_cfg_;
    ParticleFilterConfig pf_cfg_;
    std::shared_ptr<InitialPoseEstimatorBase> estimator_;

    small_gicp::PointCloud::Ptr map_cloud_;
    std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> map_tree_;
    small_gicp::GaussianVoxelMap::Ptr map_voxelmap_;

    std::vector<Eigen::Vector3f> latest_scan_base_;
    Pose6D seed_pose_;
    bool has_seed_ = false;
    std::mutex state_mtx_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr aligned_pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr seed_pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr particles_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr particles_json_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr map_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initialpose_sub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr estimate_srv_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

    /**
     * @brief Escape special characters for safe JSON string serialization
     * @param s Input string
     * @return Escaped JSON string
     */
    static std::string escapeJson(const std::string& s) {
      std::string out;
      out.reserve(s.size() + 8);
      for (char c : s) {
        if (c == '\"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
      }
      return out;
    }

    /**
     * @brief Preprocess incoming latched global 3D map and pass search structures to the active estimator
     * @param msg Latched PointCloud2 prior map in map frame
     */
    void mapCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      const size_t n_total = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
      if (n_total < 10) return;

      std::vector<Eigen::Vector4d> pts;
      pts.reserve(n_total);
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        pts.emplace_back(static_cast<double>(*ix), static_cast<double>(*iy), static_cast<double>(*iz), 1.0);
      }
      if (pts.size() < 10) return;

      int threads = 2;
      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        threads = std::max(1, pf_cfg_.num_threads);
      }

      auto [cloud, tree] = small_gicp::preprocess_points(pts, std::max(0.05, map_voxel_size_), 10, threads);
      if (!cloud || cloud->empty() || !tree) return;
      auto vmap = small_gicp::create_gaussian_voxelmap(*cloud, std::max(0.15, map_vgicp_resolution_));
      if (vmap) vmap->set_search_offsets(7);

      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        map_cloud_    = cloud;
        map_tree_     = tree;
        map_voxelmap_ = vmap;
        if (estimator_) {
          estimator_->setMap(map_cloud_, map_tree_, map_voxelmap_);
        }
      }
      RCLCPP_INFO(this->get_logger(), "InitialPoseEstimator indexed prior map (%zu voxels)", cloud->size());
    }

    /**
     * @brief Transform and cache the latest live scan point cloud in base_link frame
     * @param msg Live scan PointCloud2 message
     */
    void scanCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      const std::string src_frame  = msg->header.frame_id.empty() ? base_frame_id_ : msg->header.frame_id;
      Eigen::Isometry3f T_base_src = Eigen::Isometry3f::Identity();
      const bool need_tf           = (src_frame != base_frame_id_);
      if (need_tf) {
        if (!tf_buffer_.canTransform(base_frame_id_, src_frame, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
          return;
        }
        try {
          auto tf_msg = tf_buffer_.lookupTransform(base_frame_id_, src_frame, tf2::TimePointZero);
          T_base_src  = tf2::transformToEigen(tf_msg.transform).cast<float>();
        } catch (const tf2::TransformException&) {
          return;
        }
      }

      const size_t n_total = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
      std::vector<Eigen::Vector3f> pts;
      pts.reserve(n_total);
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        Eigen::Vector3f pt(*ix, *iy, *iz);
        if (need_tf) pt = T_base_src * pt;
        pts.push_back(pt);
      }
      if (!pts.empty()) {
        std::lock_guard<std::mutex> lock(state_mtx_);
        latest_scan_base_ = std::move(pts);
      }
    }

    /**
     * @brief Store an approximate seed pose from /initialpose and optionally trigger immediate estimation
     * @param msg Approximate pose in the map frame
     */
    void initialPoseCallback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {
      Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
      tf2::fromMsg(msg->pose.pose, T);
      const Pose6D p6 = Pose6D::fromIsometry(T);

      bool auto_run = false;
      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        seed_pose_ = p6;
        has_seed_  = true;
        auto_run   = auto_estimate_on_initialpose_;
      }

      if (rclcpp::ok() && seed_pose_pub_) {
        geometry_msgs::msg::PoseStamped ps;
        ps.header.stamp    = this->now();
        ps.header.frame_id = map_frame_id_;
        ps.pose            = msg->pose.pose;
        seed_pose_pub_->publish(ps);
      }

      RCLCPP_INFO(this->get_logger(), "Received approximate seed pose: (%.2f, %.2f, %.2f), yaw=%.1f deg",
                  p6.x, p6.y, p6.z, common_utils::rad_to_deg(p6.yaw));
      if (auto_run) {
        (void)runEstimation();
      }
    }

    /**
     * @brief Publish debug particle poses to RViz (PoseArray) and WebViewer (weighted JSON)
     * @param stage Current particle filter iteration index
     * @param particles Weighted particle hypotheses
     */
    void publishParticles(int stage, const std::vector<Particle>& particles) {
      if (!rclcpp::ok() || particles.empty()) return;
      const rclcpp::Time stamp = this->now();

      if (particles_pub_) {
        geometry_msgs::msg::PoseArray pa;
        pa.header.stamp    = stamp;
        pa.header.frame_id = map_frame_id_;
        pa.poses.reserve(particles.size());
        for (const auto& pt : particles) {
          pa.poses.push_back(tf2::toMsg(pt.pose));
        }
        particles_pub_->publish(pa);
      }

      if (particles_json_pub_) {
        double max_w = 1e-12;
        for (const auto& pt : particles) {
          if (pt.weight > max_w) max_w = pt.weight;
        }
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(3);
        ss << "{\"stage\":" << stage << ",\"count\":" << particles.size() << ",\"particles\":[";
        for (size_t i = 0; i < particles.size(); ++i) {
          const Pose6D p6     = Pose6D::fromIsometry(particles[i].pose);
          const double w_norm = std::clamp(particles[i].weight / max_w, 0.0, 1.0);
          if (i > 0) ss << ",";
          ss << "[" << p6.x << "," << p6.y << "," << p6.z << "," << p6.yaw << "," << w_norm << "," << particles[i].inlier_ratio << "]";
        }
        ss << "]}";
        std_msgs::msg::String msg;
        msg.data = ss.str();
        particles_json_pub_->publish(msg);
      }
    }

    /**
     * @brief Execute the active initial pose estimator, publish debug particles and result, and apply pose on convergence
     * @return InitialPoseResult from the estimator
     */
    InitialPoseResult runEstimation() {
      std::shared_ptr<InitialPoseEstimatorBase> est;
      std::vector<Eigen::Vector3f> scan;
      InitialPoseRequest req;
      bool has_seed = false;
      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        est      = estimator_;
        scan     = latest_scan_base_;
        req      = req_cfg_;
        req.seed = seed_pose_;
        has_seed = has_seed_;
      }

      InitialPoseResult res;
      if (!est) {
        res.message = "Estimator backend is not initialized.";
        publishResult(res);
        return res;
      }
      if (!has_seed) {
        res.message = "Approximate initial pose has not been set yet. Click on the map to set an approximate pose first.";
        publishResult(res);
        return res;
      }

      res = est->estimate(scan, req, [this](int stage, const std::vector<Particle>& pts) { publishParticles(stage, pts); });

      if (!res.particles.empty()) {
        publishParticles(pf_cfg_.num_iterations, res.particles);
      }
      publishResult(res);

      if (res.converged && rclcpp::ok() && aligned_pose_pub_) {
        geometry_msgs::msg::PoseWithCovarianceStamped out;
        out.header.stamp    = this->now();
        out.header.frame_id = map_frame_id_;
        out.pose.pose       = tf2::toMsg(res.pose);
        aligned_pose_pub_->publish(out);
        RCLCPP_INFO(this->get_logger(), "Initial pose aligned! %s (%.1f ms)", res.message.c_str(), res.elapsed_ms);
      } else {
        RCLCPP_WARN(this->get_logger(), "Initial pose NOT aligned: %s (%.1f ms)", res.message.c_str(), res.elapsed_ms);
      }
      return res;
    }

    /**
     * @brief Publish estimation outcome and diagnostics as a JSON string
     * @param res Result structure from the initial pose estimator
     */
    void publishResult(const InitialPoseResult& res) {
      if (!rclcpp::ok() || !result_pub_) return;
      const Pose6D p6 = Pose6D::fromIsometry(res.pose);
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(4);
      ss << "{\"success\":" << (res.success ? "true" : "false")
         << ",\"converged\":" << (res.converged ? "true" : "false")
         << ",\"method\":\"" << escapeJson(res.method) << "\""
         << ",\"message\":\"" << escapeJson(res.message) << "\""
         << ",\"rmse\":" << res.rmse
         << ",\"inlier_ratio\":" << res.inlier_ratio
         << ",\"num_inliers\":" << res.num_inliers
         << ",\"total_eval_points\":" << res.total_eval_points
         << ",\"position_std\":" << res.position_std
         << ",\"yaw_std_deg\":" << res.yaw_std_deg
         << ",\"elapsed_ms\":" << res.elapsed_ms
         << ",\"particle_count\":" << res.particles.size()
         << ",\"pose\":{\"x\":" << p6.x << ",\"y\":" << p6.y << ",\"z\":" << p6.z
         << ",\"roll\":" << p6.roll << ",\"pitch\":" << p6.pitch << ",\"yaw\":" << p6.yaw << "}}";

      std_msgs::msg::String msg;
      msg.data = ss.str();
      result_pub_->publish(msg);
    }
  };

} // namespace simple_localization

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(simple_localization::InitialPoseEstimator)
