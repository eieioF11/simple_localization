#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rcl_interfaces/msg/log.hpp>
#include <rcl_interfaces/msg/parameter.hpp>
#include <rcl_interfaces/srv/set_parameters.hpp>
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

#include "extension_node/extension_node.hpp"
#include "simple_localization/core/types.hpp"
#include "simple_localization/viewer/web_viewer_server.hpp"
#include "simple_localization/viewer/web_viewer_system.hpp"

namespace simple_localization {

  /**
   * @brief ROS 2 WebViewer component for simple_localization (default port 8082).
   *        Provides prior map selection/loading, 3D WebGL visualization (map, live scan,
   *        debug particles, seed pose, robot pose), interactive approximate pose placement,
   *        Particle Filter alignment trigger with convergence warning / return-to-navigation flow,
   *        /diagnostics sensor status, YAML parameter editor, Launch/Rosbag/SysMon management,
   *        and sibling viewer switching via /web_viewer/registry.
   */
  class WebViewer : public ext_rclcpp::ExtensionNode {
  public:
    /**
     * @brief Construct WebViewer with ROS 2 component options
     * @param options ROS 2 node options
     */
    explicit WebViewer(const rclcpp::NodeOptions& options) : WebViewer("", options) {}

    /**
     * @brief Construct WebViewer, configure HTTP/WS server, register actions, and bind ROS interfaces
     * @param name_space Optional ROS namespace
     * @param options ROS 2 node options
     */
    WebViewer(const std::string& name_space = "", const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : ext_rclcpp::ExtensionNode("web_viewer", name_space, options) {
      RCLCPP_INFO(this->get_logger(), "Starting simple_localization Web Viewer Component...");

      web_server_config_t server_cfg;
      server_cfg.host     = param<std::string>("web_viewer.host", "0.0.0.0");
      server_cfg.port     = static_cast<uint16_t>(param<int>("web_viewer.port", 8082));
      server_cfg.web_root = param<std::string>("web_viewer.web_root", "");
      server_cfg.app_name = "simple_localization";
      server_port_        = server_cfg.port;

      std::string pkg_share_dir;
      try {
        pkg_share_dir = ament_index_cpp::get_package_share_directory("simple_localization");
      } catch (const std::exception& e) {
        RCLCPP_WARN(this->get_logger(), "Failed to resolve simple_localization share dir (%s).", e.what());
      }

      if (server_cfg.web_root.empty()) {
        server_cfg.web_root = pkg_share_dir.empty() ? "web" : (pkg_share_dir + "/web");
      }

      custom_launch_dir_   = param<std::string>("web_viewer.launch_dir", "");
      custom_config_dir_   = param<std::string>("web_viewer.config_dir", "");
      default_launch_file_ = param<std::string>("web_viewer.default_launch_file", "");
      auto_start_launch_   = param<std::string>("web_viewer.auto_start_launch", "");
      launch_extra_args_   = param<std::string>("web_viewer.launch_args", "");
      if (!pkg_share_dir.empty()) {
        default_launch_dir_ = pkg_share_dir + "/launch";
        default_config_dir_ = pkg_share_dir + "/config";
      }

      default_map_dir_        = param<std::string>("web_viewer.default_map_dir", "~/map");
      active_map_dir_         = default_map_dir_;
      default_rosbag_dir_     = param<std::string>("web_viewer.default_rosbag_dir", "~/rosbag");
      active_rosbag_dir_      = default_rosbag_dir_;
      shutdown_command_       = param<std::string>("web_viewer.shutdown_command", "");
      diag_stale_timeout_sec_ = std::max(1.0, param<double>("web_viewer.diagnostics_stale_sec", 5.0));

      map_frame_id_  = param<std::string>("web_viewer.map_frame_id", "map");
      odom_frame_id_ = param<std::string>("web_viewer.odom_frame_id", "odom");
      base_frame_id_ = param<std::string>("web_viewer.base_frame_id", "base_link");

      std::string global_map_topic = param<std::string>("web_viewer.topic_name.global_map", "/map_builder/global_map");
      std::string scan_topic       = param<std::string>("web_viewer.topic_name.scan", "/scan_matcher/out_points");
      std::string grid_map_topic   = param<std::string>("web_viewer.topic_name.grid_map", "/map");

      max_map_points_  = static_cast<size_t>(param<int>("web_viewer.max_map_points", 150000));
      max_scan_points_ = static_cast<size_t>(param<int>("web_viewer.max_scan_points", 30000));

      const double pose_rate_hz = param<double>("web_viewer.pose_publish_rate", 15.0);
      const double scan_rate_hz = param<double>("web_viewer.scan_rate", 5.0);
      scan_min_period_          = (scan_rate_hz > 0.0) ? (1.0 / scan_rate_hz) : 0.0;

      tf_buffer_   = std::make_unique<tf2_ros::Buffer>(this->get_clock());
      tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

      server_ = std::make_unique<WebViewerServer>(server_cfg);
      server_->setInfoLogger([this](const std::string& msg) { RCLCPP_INFO(this->get_logger(), "%s", msg.c_str()); });
      server_->setWarnLogger([this](const std::string& msg) { RCLCPP_WARN(this->get_logger(), "%s", msg.c_str()); });

      // Child process log forwarding
      loc_proc_.setOutputCallback([this](const std::string& line) {
        if (shutting_down_ || !server_) return;
        std::string lvl = (line.find("ERROR") != std::string::npos || line.find("error:") != std::string::npos) ? "ERROR"
                        : (line.find("WARN") != std::string::npos)                                              ? "WARN"
                                                                                                                : "INFO";
        server_->pushLog({lvl, "loc_launch", line});
      });
      rosbag_proc_.setOutputCallback([this](const std::string& line) {
        if (shutting_down_ || !server_) return;
        std::string lvl = (line.find("ERROR") != std::string::npos || line.find("error:") != std::string::npos) ? "ERROR"
                        : (line.find("WARN") != std::string::npos)                                              ? "WARN"
                                                                                                                : "INFO";
        server_->pushLog({lvl, "rosbag_record", line});
      });

      // Publishers & Service Clients
      initialpose_pub_   = this->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/initialpose", rclcpp::QoS(10));
      aligned_pose_pub_  = this->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/simple_localization/aligned_pose", rclcpp::QoS(10));
      estimate_cli_      = this->create_client<std_srvs::srv::Trigger>("/initial_pose_estimator/estimate");
      reset_cli_         = this->create_client<std_srvs::srv::Trigger>("/simple_localization/reset");
      map_param_cli_     = this->create_client<rcl_interfaces::srv::SetParameters>("/map_localizer/set_parameters");
      est_param_cli_     = this->create_client<rcl_interfaces::srv::SetParameters>("/initial_pose_estimator/set_parameters");

      stop_launch_srv_ = this->create_service<std_srvs::srv::Trigger>(
          "/simple_localization/web_viewer/stop_launch",
          [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>, std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
            bool stopped = false;
            {
              std::lock_guard<std::mutex> lock(sys_mtx_);
              stopped = loc_proc_.stop(5000);
            }
            if (!shutting_down_) {
              publishSystemState();
            }
            res->success = true;
            res->message = stopped ? "Stopped simple_localization launch process." : "simple_localization launch was not running.";
            RCLCPP_INFO(this->get_logger(), "Peer requested stop_launch: %s", res->message.c_str());
          });
      peer_stop_cli_ = this->create_client<std_srvs::srv::Trigger>("/simple_slam/web_viewer/stop_launch");

      registerLocalizationActions();
      registerSystemActions();

      // Subscriptions
      rclcpp::SubscriptionOptions latched_sub_opts;
      latched_sub_opts.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;

      global_map_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
          global_map_topic, rclcpp::QoS(1).transient_local().reliable(),
          std::bind(&WebViewer::globalMapCallback, this, std::placeholders::_1), latched_sub_opts);

      grid_map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
          grid_map_topic, rclcpp::QoS(1).transient_local().reliable(),
          std::bind(&WebViewer::gridMapCallback, this, std::placeholders::_1), latched_sub_opts);

      scan_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
          scan_topic, rclcpp::QoS(5).best_effort(), std::bind(&WebViewer::scanCallback, this, std::placeholders::_1));

      particles_sub_ = this->create_subscription<std_msgs::msg::String>(
          "/initial_pose_estimator/particles_debug", rclcpp::QoS(10),
          std::bind(&WebViewer::particlesDebugCallback, this, std::placeholders::_1));

      align_result_sub_ = this->create_subscription<std_msgs::msg::String>(
          "/initial_pose_estimator/result", rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
            if (shutting_down_ || !server_) return;
            {
              std::lock_guard<std::mutex> lock(loc_mtx_);
              last_align_result_json_ = msg->data;
            }
            server_->broadcastJson("{\"type\":\"alignment_result\",\"data\":" + msg->data + "}");
          });

      loc_status_sub_ = this->create_subscription<std_msgs::msg::String>(
          "/simple_localization/status", rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
            if (shutting_down_ || !server_) return;
            {
              std::lock_guard<std::mutex> lock(loc_mtx_);
              last_loc_status_json_ = msg->data;
              const bool inited     = extractJsonBoolField(msg->data, "initialized", false);
              is_localized_         = inited;
            }
            server_->broadcastJson("{\"type\":\"localization_status\",\"data\":" + msg->data + "}");
          });

      rosout_sub_ = this->create_subscription<rcl_interfaces::msg::Log>(
          "/rosout", rclcpp::QoS(50), std::bind(&WebViewer::rosoutCallback, this, std::placeholders::_1));

      diagnostics_sub_ = this->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
          "/diagnostics", rclcpp::QoS(50), std::bind(&WebViewer::diagnosticsCallback, this, std::placeholders::_1));

      // Sibling viewer discovery registry (/web_viewer/registry)
      viewer_registry_pub_ = this->create_publisher<std_msgs::msg::String>("/web_viewer/registry", rclcpp::QoS(10));
      viewer_registry_sub_ = this->create_subscription<std_msgs::msg::String>(
          "/web_viewer/registry", rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
            std::string id = extractJsonStringField(msg->data, "id");
            int port       = extractJsonIntField(msg->data, "port", 0);
            if (id.empty() || id == "simple_localization" || port <= 0 || port > 65535) return;
            peer_viewer_info_t info;
            info.id             = id;
            info.label          = extractJsonStringField(msg->data, "label");
            info.description    = extractJsonStringField(msg->data, "description");
            if (info.label.empty()) info.label = id;
            info.port           = static_cast<uint16_t>(port);
            info.launch_running = extractJsonBoolField(msg->data, "launch_running", false);
            info.launch_file    = extractJsonStringField(msg->data, "launch_file");
            info.last_seen      = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lock(peer_mtx_);
            peer_viewers_[id] = std::move(info);
          });

      const auto pose_period = std::chrono::milliseconds(static_cast<int>(1000.0 / std::max(1.0, pose_rate_hz)));
      pose_timer_            = this->create_wall_timer(pose_period, std::bind(&WebViewer::publishPoseAndStats, this));
      system_timer_          = this->create_wall_timer(std::chrono::seconds(1), std::bind(&WebViewer::publishSystemState, this));

      publishSystemState();
      publishDiagnosticsSnapshot(true);

      if (!server_->start()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to start Web Viewer HTTP/WS server on %s:%u", server_cfg.host.c_str(), server_cfg.port);
      } else {
        RCLCPP_INFO(this->get_logger(), "simple_localization Web Viewer ready! Open http://<host-ip>:%u (web_root=%s)",
                    server_cfg.port, server_cfg.web_root.c_str());
      }

      this->get_node_base_interface()->get_context()->add_pre_shutdown_callback([this]() {
        shutting_down_ = true;
        rosbag_proc_.stop(3000);
        loc_proc_.stop(3000);
      });

      if (!auto_start_launch_.empty()) {
        std::string target_launch = auto_start_launch_;
        std::thread([this, target_launch]() {
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
          if (shutting_down_) return;
          auto conflict = detectPeerConflict();
          if (conflict.active) {
            RCLCPP_WARN(this->get_logger(), "Auto-start '%s' skipped because %s is already active.",
                        target_launch.c_str(), conflict.peer_label.c_str());
            return;
          }
          std::string err;
          if (!startManagedLocLaunch(target_launch, err)) {
            RCLCPP_WARN(this->get_logger(), "Auto-start '%s' failed: %s", target_launch.c_str(), err.c_str());
          }
        }).detach();
      }
    }

    /**
     * @brief Destroy WebViewer, stop HTTP/WS server, and safely terminate managed child processes
     */
    ~WebViewer() {
      RCLCPP_INFO(this->get_logger(), "Shutting down simple_localization Web Viewer...");
      shutting_down_ = true;
      if (server_) {
        server_->stop();
      }
      rosbag_proc_.stop(5000);
      loc_proc_.stop(5000);
    }

  private:
    struct diag_kv_t {
      std::string key;
      std::string value;
    };

    struct diag_entry_t {
      std::string name;
      std::string hardware_id;
      int level = 3; // 0=OK, 1=WARN, 2=ERROR, 3=STALE
      std::string message;
      std::vector<diag_kv_t> values;
      std::chrono::steady_clock::time_point last_seen;
    };

    struct peer_viewer_info_t {
      std::string id;
      std::string label;
      std::string description;
      uint16_t port       = 0;
      bool launch_running = false;
      std::string launch_file;
      std::chrono::steady_clock::time_point last_seen;
    };

    struct conflict_info_t {
      bool active            = false;
      std::string peer_id    = "simple_slam";
      std::string peer_label = "simple_slam";
      uint16_t peer_port     = 8080;
      std::string launch_file;
      bool managed_by_peer = false;
      std::vector<std::string> nodes;
    };

    std::unique_ptr<WebViewerServer> server_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initialpose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr aligned_pose_pub_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr estimate_cli_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_cli_;
    rclcpp::Client<rcl_interfaces::srv::SetParameters>::SharedPtr map_param_cli_;
    rclcpp::Client<rcl_interfaces::srv::SetParameters>::SharedPtr est_param_cli_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr global_map_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_map_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr particles_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr align_result_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr loc_status_sub_;
    rclcpp::Subscription<rcl_interfaces::msg::Log>::SharedPtr rosout_sub_;
    rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_sub_;

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr viewer_registry_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr viewer_registry_sub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr stop_launch_srv_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr peer_stop_cli_;
    std::mutex peer_mtx_;
    std::unordered_map<std::string, peer_viewer_info_t> peer_viewers_;
    uint16_t server_port_ = 8082;

    rclcpp::TimerBase::SharedPtr pose_timer_;
    rclcpp::TimerBase::SharedPtr system_timer_;

    std::string map_frame_id_;
    std::string odom_frame_id_;
    std::string base_frame_id_;
    size_t max_map_points_  = 150000;
    size_t max_scan_points_ = 30000;
    double scan_min_period_ = 0.2;

    std::atomic<bool> shutting_down_{false};
    std::atomic<size_t> map_pt_count_{0};
    std::atomic<size_t> scan_pt_count_{0};
    std::atomic<size_t> particle_count_{0};

    std::mutex scan_rate_mtx_;
    std::chrono::steady_clock::time_point last_scan_sent_{};

    std::mutex loc_mtx_;
    std::optional<Pose6D> seed_pose_;
    bool is_localized_ = false;
    std::string selected_map_name_;
    std::string last_loc_status_json_;
    std::string last_align_result_json_;

    std::mutex sys_mtx_;
    ManagedProcess loc_proc_;
    ManagedProcess rosbag_proc_;
    SystemMonitor sys_monitor_;
    std::string custom_launch_dir_;
    std::string default_launch_dir_;
    std::string default_launch_file_;
    std::string auto_start_launch_;
    std::string launch_extra_args_;
    std::string custom_config_dir_;
    std::string default_config_dir_;
    std::string default_map_dir_;
    std::string active_map_dir_;
    std::string default_rosbag_dir_;
    std::string active_rosbag_dir_;
    std::string shutdown_command_;

    std::mutex diag_mtx_;
    std::unordered_map<std::string, diag_entry_t> diag_entries_;
    double diag_stale_timeout_sec_ = 5.0;
    std::chrono::steady_clock::time_point last_diag_broadcast_{};

    /**
     * @brief Build ordered list of directories to scan for simple_localization launch files
     * @return Vector of launch directory paths
     */
    std::vector<std::string> getLaunchSearchDirs() {
      std::vector<std::string> dirs;
      std::string custom;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        custom = custom_launch_dir_;
      }
      if (!custom.empty()) dirs.push_back(custom);
      if (const char* ws = std::getenv("ROS_WS")) {
        dirs.push_back(std::string(ws) + "/src/simple_localization/simple_localization/launch");
      }
      if (!default_launch_dir_.empty()) dirs.push_back(default_launch_dir_);
      dirs.push_back("~/ros2_ws/src/simple_localization/simple_localization/launch");
      return dirs;
    }

    /**
     * @brief Build ordered list of directories to scan for editable YAML configuration files
     * @return Vector of config directory paths
     */
    std::vector<std::string> getConfigSearchDirs() {
      std::vector<std::string> dirs;
      std::string custom;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        custom = custom_config_dir_;
      }
      if (!custom.empty()) dirs.push_back(custom);
      if (const char* ws = std::getenv("ROS_WS")) {
        dirs.push_back(std::string(ws) + "/src/simple_localization/simple_localization/config");
      }
      if (!default_config_dir_.empty()) dirs.push_back(default_config_dir_);
      dirs.push_back("~/ros2_ws/src/simple_localization/simple_localization/config");
      return dirs;
    }

    /**
     * @brief Pack an array of 3D floats into a WebViewer binary point cloud frame
     * @param type Binary layer type identifier
     * @param xyz Pointer to contiguous [x,y,z,...] float array
     * @param count Number of 3D points
     * @return Serialized byte buffer
     */
    static std::vector<uint8_t> packPointCloudFrame(WebBinaryType type, const float* xyz, uint32_t count) {
      std::vector<uint8_t> buf(8 + static_cast<size_t>(count) * 12);
      buf[0] = static_cast<uint8_t>(type);
      buf[1] = 0;
      buf[2] = 0;
      buf[3] = 0;
      std::memcpy(buf.data() + 4, &count, sizeof(uint32_t));
      if (count > 0 && xyz) {
        std::memcpy(buf.data() + 8, xyz, static_cast<size_t>(count) * 12);
      }
      return buf;
    }

    /**
     * @brief Pack an OccupancyGrid into a WebViewer binary GRID_MAP frame
     * @param w Grid width
     * @param h Grid height
     * @param res Grid resolution [m/cell]
     * @param ox Origin X [m]
     * @param oy Origin Y [m]
     * @param oz Origin Z [m]
     * @param data Pointer to w*h int8 occupancy bytes
     * @return Serialized byte buffer
     */
    static std::vector<uint8_t> packGridMapFrame(uint32_t w, uint32_t h, float res, float ox, float oy, float oz, const int8_t* data) {
      const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
      std::vector<uint8_t> buf(28 + n);
      buf[0] = static_cast<uint8_t>(WebBinaryType::GRID_MAP);
      buf[1] = 0;
      buf[2] = 0;
      buf[3] = 0;
      std::memcpy(buf.data() + 4, &w, 4);
      std::memcpy(buf.data() + 8, &h, 4);
      std::memcpy(buf.data() + 12, &res, 4);
      std::memcpy(buf.data() + 16, &ox, 4);
      std::memcpy(buf.data() + 20, &oy, 4);
      std::memcpy(buf.data() + 24, &oz, 4);
      if (n > 0 && data) {
        std::memcpy(buf.data() + 28, data, n);
      }
      return buf;
    }

    /**
     * @brief Pack debug particle records (x,y,z,yaw,weight_norm,inlier_ratio) into a binary PARTICLES frame
     * @param vals Contiguous float buffer of length 6 * count
     * @param count Number of particles
     * @return Serialized byte buffer
     */
    static std::vector<uint8_t> packParticlesFrame(const float* vals, uint32_t count) {
      std::vector<uint8_t> buf(8 + static_cast<size_t>(count) * 24);
      buf[0] = static_cast<uint8_t>(WebBinaryType::PARTICLES);
      buf[1] = 0;
      buf[2] = 0;
      buf[3] = 0;
      std::memcpy(buf.data() + 4, &count, sizeof(uint32_t));
      if (count > 0 && vals) {
        std::memcpy(buf.data() + 8, vals, static_cast<size_t>(count) * 24);
      }
      return buf;
    }

    /**
     * @brief Register localization-specific web actions (map select/load, initial pose, PF align, direct pose, reset)
     */
    void registerLocalizationActions() {
      // 1. Saved Map List
      server_->registerAction({"map_list", "List Saved Maps", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string dir = extractJsonStringField(raw_json, "dir");
                                {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  if (!dir.empty()) active_map_dir_ = dir;
                                  else dir = active_map_dir_;
                                }
                                publishMapList(dir);
                                respond(true, "Refreshed map list.");
                              });

      // 2. Load Selected Map into map_localizer (+ immediate preview fallback)
      server_->registerAction({"map_load", "Load Map", "primary", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string dir      = extractJsonStringField(raw_json, "dir");
                                std::string map_name = extractJsonStringField(raw_json, "name");
                                if (dir.empty()) {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  dir = active_map_dir_;
                                }
                                if (map_name.empty()) {
                                  respond(false, "Map name is empty.");
                                  return;
                                }
                                std::filesystem::path map_dir;
                                std::string err;
                                if (!resolveSavedMapDir(dir, map_name, map_dir, err)) {
                                  respond(false, err);
                                  return;
                                }
                                std::string pcd_file, yaml_file, pgm_file;
                                detectMapFilesInDir(map_dir, pcd_file, yaml_file, pgm_file);
                                if (pcd_file.empty()) {
                                  respond(false, "No .pcd file found in " + map_name);
                                  return;
                                }
                                const std::string pcd_full = (map_dir / pcd_file).string();

                                {
                                  std::lock_guard<std::mutex> lock(loc_mtx_);
                                  selected_map_name_ = map_name;
                                }

                                // Preview directly in WebViewer so user sees map immediately even before/without map_localizer
                                previewLocalMapDir(map_dir, pcd_file);

                                // Forward map_path to map_localizer via /map_localizer/set_parameters
                                if (map_param_cli_ && map_param_cli_->service_is_ready()) {
                                  auto req = std::make_shared<rcl_interfaces::srv::SetParameters::Request>();
                                  rcl_interfaces::msg::Parameter p;
                                  p.name               = "map_localizer.map_path";
                                  p.value.type         = rcl_interfaces::msg::ParameterType::PARAMETER_STRING;
                                  p.value.string_value = pcd_full;
                                  req->parameters.push_back(p);

                                  map_param_cli_->async_send_request(
                                      req, [this, respond, map_name](rclcpp::Client<rcl_interfaces::srv::SetParameters>::SharedFuture fut) {
                                        try {
                                          auto r = fut.get();
                                          if (!r->results.empty() && r->results[0].successful) {
                                            respond(true, "Loaded map into localizer: " + map_name);
                                          } else {
                                            std::string reason = (!r->results.empty()) ? r->results[0].reason : "unknown error";
                                            respond(false, "MapLocalizer rejected map: " + reason);
                                          }
                                        } catch (const std::exception& e) {
                                          respond(false, std::string("Service call failed: ") + e.what());
                                        }
                                      });
                                } else {
                                  respond(true, "Preview loaded (" + map_name + "). Start Localization Launch to activate matching.");
                                }
                              });

      // 3. Set Approximate Initial Pose (/initialpose)
      server_->registerAction({"set_initial_pose", "Set Approximate Pose", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                Pose6D p;
                                p.x   = extractJsonDoubleField(raw_json, "x", 0.0);
                                p.y   = extractJsonDoubleField(raw_json, "y", 0.0);
                                p.z   = extractJsonDoubleField(raw_json, "z", 0.0);
                                p.yaw = extractJsonDoubleField(raw_json, "yaw", 0.0);

                                {
                                  std::lock_guard<std::mutex> lock(loc_mtx_);
                                  seed_pose_ = p;
                                }

                                geometry_msgs::msg::PoseWithCovarianceStamped msg;
                                msg.header.stamp    = this->now();
                                msg.header.frame_id = map_frame_id_;
                                msg.pose.pose       = tf2::toMsg(p.toIsometry());
                                if (rclcpp::ok() && initialpose_pub_) {
                                  initialpose_pub_->publish(msg);
                                }
                                respond(true, "Approximate pose set. Click 'Align (PF)' to match.");
                              });

      // 4. Run Initial Pose Alignment (Particle Filter / selected method)
      server_->registerAction({"run_align", "Align (Particle Filter)", "primary", "actions"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                if (!estimate_cli_ || !estimate_cli_->service_is_ready()) {
                                  respond(false, "initial_pose_estimator service is not ready. Start Localization first.");
                                  return;
                                }

                                // Optionally update search/PF params before running
                                auto param_req = std::make_shared<rcl_interfaces::srv::SetParameters::Request>();
                                auto addDouble = [&](const char* json_k, const char* ros_k) {
                                  bool found = false;
                                  double val = extractJsonDoubleField(raw_json, json_k, 0.0, &found);
                                  if (found) {
                                    rcl_interfaces::msg::Parameter p;
                                    p.name               = ros_k;
                                    p.value.type         = rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE;
                                    p.value.double_value = val;
                                    param_req->parameters.push_back(p);
                                  }
                                };
                                auto addInt = [&](const char* json_k, const char* ros_k) {
                                  if (raw_json.find(std::string("\"") + json_k + "\"") != std::string::npos) {
                                    int val = extractJsonIntField(raw_json, json_k, 0);
                                    if (val > 0) {
                                      rcl_interfaces::msg::Parameter p;
                                      p.name                = ros_k;
                                      p.value.type          = rcl_interfaces::msg::ParameterType::PARAMETER_INTEGER;
                                      p.value.integer_value = val;
                                      param_req->parameters.push_back(p);
                                    }
                                  }
                                };
                                std::string method = extractJsonStringField(raw_json, "method");
                                if (!method.empty()) {
                                  rcl_interfaces::msg::Parameter p;
                                  p.name               = "initial_pose_estimator.method";
                                  p.value.type         = rcl_interfaces::msg::ParameterType::PARAMETER_STRING;
                                  p.value.string_value = method;
                                  param_req->parameters.push_back(p);
                                }
                                addDouble("search_xy", "initial_pose_estimator.search_xy");
                                addDouble("search_z", "initial_pose_estimator.search_z");
                                addDouble("search_yaw_deg", "initial_pose_estimator.search_yaw_deg");
                                addDouble("min_inlier_ratio", "initial_pose_estimator.particle_filter.min_inlier_ratio");
                                addDouble("max_rmse", "initial_pose_estimator.particle_filter.max_rmse");
                                addInt("num_particles", "initial_pose_estimator.particle_filter.num_particles");
                                addInt("num_iterations", "initial_pose_estimator.particle_filter.num_iterations");

                                auto triggerEstimate = [this, respond]() {
                                  auto req = std::make_shared<std_srvs::srv::Trigger::Request>();
                                  estimate_cli_->async_send_request(
                                      req, [respond](rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture fut) {
                                        try {
                                          auto r = fut.get();
                                          respond(r->success, r->message);
                                        } catch (const std::exception& e) {
                                          respond(false, std::string("Estimate call failed: ") + e.what());
                                        }
                                      });
                                };

                                if (!param_req->parameters.empty() && est_param_cli_ && est_param_cli_->service_is_ready()) {
                                  est_param_cli_->async_send_request(
                                      param_req, [triggerEstimate](rclcpp::Client<rcl_interfaces::srv::SetParameters>::SharedFuture) {
                                        triggerEstimate();
                                      });
                                } else {
                                  triggerEstimate();
                                }
                              });

      // 5. Direct manual pose apply (bypass PF if operator wants exact manual placement)
      server_->registerAction({"apply_direct_pose", "Apply Pose Directly", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                Pose6D p;
                                p.x   = extractJsonDoubleField(raw_json, "x", 0.0);
                                p.y   = extractJsonDoubleField(raw_json, "y", 0.0);
                                p.z   = extractJsonDoubleField(raw_json, "z", 0.0);
                                p.yaw = extractJsonDoubleField(raw_json, "yaw", 0.0);
                                {
                                  std::lock_guard<std::mutex> lock(loc_mtx_);
                                  seed_pose_ = p;
                                }
                                geometry_msgs::msg::PoseWithCovarianceStamped msg;
                                msg.header.stamp    = this->now();
                                msg.header.frame_id = map_frame_id_;
                                msg.pose.pose       = tf2::toMsg(p.toIsometry());
                                if (rclcpp::ok() && aligned_pose_pub_) {
                                  aligned_pose_pub_->publish(msg);
                                }
                                respond(true, "Applied pose directly to map_localizer.");
                              });

      // 6. Reset localization pose
      server_->registerAction({"reset_localization", "Reset Pose", "danger", "actions"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                {
                                  std::lock_guard<std::mutex> lock(loc_mtx_);
                                  seed_pose_.reset();
                                  is_localized_ = false;
                                }
                                if (reset_cli_ && reset_cli_->service_is_ready()) {
                                  auto req = std::make_shared<std_srvs::srv::Trigger::Request>();
                                  reset_cli_->async_send_request(
                                      req, [respond](rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture fut) {
                                        try {
                                          auto r = fut.get();
                                          respond(r->success, r->message);
                                        } catch (const std::exception& e) {
                                          respond(false, e.what());
                                        }
                                      });
                                } else {
                                  respond(true, "Cleared local seed pose.");
                                }
                              });
    }

    /**
     * @brief Split whitespace-separated launch argument tokens (e.g. "use_sim_time:=true robot_type:=ugv")
     * @param s Raw launch argument string
     * @return Vector of CLI tokens
     */
    static std::vector<std::string> splitLaunchArgs(const std::string& s) {
      std::vector<std::string> out;
      std::istringstream iss(s);
      std::string tok;
      while (iss >> tok) out.push_back(tok);
      return out;
    }

    /**
     * @brief Detect whether simple_slam is currently running (via peer registry or active ROS 2 nodes)
     * @return Conflict status including peer metadata and conflicting node names
     */
    conflict_info_t detectPeerConflict() {
      conflict_info_t c;
      const auto now = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lock(peer_mtx_);
        auto it = peer_viewers_.find("simple_slam");
        if (it != peer_viewers_.end() && std::chrono::duration<double>(now - it->second.last_seen).count() <= 5.0) {
          c.peer_label = it->second.label;
          c.peer_port  = it->second.port;
          if (it->second.launch_running) {
            c.active          = true;
            c.managed_by_peer = true;
            c.launch_file     = it->second.launch_file;
          }
        }
      }
      try {
        auto node_names = this->get_node_names();
        for (const auto& full : node_names) {
          std::string base = full;
          auto slash       = base.find_last_of('/');
          if (slash != std::string::npos) base = base.substr(slash + 1);
          if (base == "pose_graph_optimizer" || base == "map_builder" || base == "loop_closure") {
            c.active = true;
            if (std::find(c.nodes.begin(), c.nodes.end(), base) == c.nodes.end()) {
              c.nodes.push_back(base);
            }
          }
        }
      } catch (const std::exception&) {
      }
      if (c.active && !c.managed_by_peer && peer_stop_cli_ && peer_stop_cli_->service_is_ready()) {
        std::lock_guard<std::mutex> lock(peer_mtx_);
        auto it = peer_viewers_.find("simple_slam");
        if (it != peer_viewers_.end() && it->second.launch_running) {
          c.managed_by_peer = true;
          c.launch_file     = it->second.launch_file;
        }
      }
      return c;
    }

    /**
     * @brief Serialize a conflict_info_t into a JSON object string
     * @param c Conflict info struct
     * @return JSON object representation
     */
    static std::string serializeConflictJson(const conflict_info_t& c) {
      std::ostringstream ss;
      ss << "{\"active\":" << (c.active ? "true" : "false")
         << ",\"peer_id\":\"" << escapeJsonString(c.peer_id)
         << "\",\"peer_label\":\"" << escapeJsonString(c.peer_label)
         << "\",\"peer_port\":" << c.peer_port
         << ",\"launch_file\":\"" << escapeJsonString(c.launch_file)
         << "\",\"managed_by_peer\":" << (c.managed_by_peer ? "true" : "false")
         << ",\"nodes\":[";
      for (size_t i = 0; i < c.nodes.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << escapeJsonString(c.nodes[i]) << "\"";
      }
      ss << "]}";
      return ss.str();
    }

    /**
     * @brief Request the peer simple_slam WebViewer to stop its running launch and wait for nodes to exit
     * @param msg_out Output status or error message
     * @return True if peer was stopped and no conflicting nodes remain
     */
    bool stopPeerSlam(std::string& msg_out) {
      if (!peer_stop_cli_ || !peer_stop_cli_->wait_for_service(std::chrono::seconds(2))) {
        msg_out = "simple_slam の停止サービスに接続できません。別ターミナルで起動している場合は手動で停止してください。";
        return false;
      }
      auto req = std::make_shared<std_srvs::srv::Trigger::Request>();
      auto fut = peer_stop_cli_->async_send_request(req);
      if (fut.wait_for(std::chrono::seconds(8)) != std::future_status::ready) {
        msg_out = "simple_slam の停止要求がタイムアウトしました。";
        return false;
      }
      auto res = fut.get();
      if (!res->success) {
        msg_out = res->message;
        return false;
      }
      for (int i = 0; i < 25; ++i) {
        if (shutting_down_) return false;
        auto c = detectPeerConflict();
        if (!c.active) {
          msg_out = res->message;
          return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      auto rem = detectPeerConflict();
      if (rem.active) {
        msg_out = "simple_slam の一部ノードが外部プロセスとして稼働中のままです。手動で停止してください。";
        return false;
      }
      msg_out = res->message;
      return true;
    }

    /**
     * @brief Resolve launch file name and start managed ros2 launch process with configured launch_args
     * @param launch_file Launch file name (basename)
     * @param err Output error message on failure
     * @return True on successful launch
     */
    bool startManagedLocLaunch(const std::string& launch_file, std::string& err) {
      auto files = scanLaunchFiles(getLaunchSearchDirs());
      std::string matched_path;
      for (const auto& f : files) {
        if (f.name == launch_file) {
          matched_path = f.path;
          break;
        }
      }
      if (matched_path.empty()) {
        err = "Launch file not found: " + launch_file;
        return false;
      }
      std::vector<std::string> cmd = {"ros2", "launch", matched_path};
      for (const auto& tok : splitLaunchArgs(launch_extra_args_)) {
        cmd.push_back(tok);
      }
      bool ok = false;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        ok = loc_proc_.start(cmd, launch_file, matched_path, err);
      }
      if (!shutting_down_) publishSystemState();
      return ok;
    }

    /**
     * @brief Register system management actions (Launch, Rosbag, Config YAML, Diagnostics, Shutdown)
     */
    void registerSystemActions() {
      server_->registerAction({"loc_start", "Start Localization", "primary", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string launch_file = extractJsonStringField(raw_json, "launch_file");
                                bool stop_peer          = extractJsonBoolField(raw_json, "stop_peer", false);
                                if (launch_file.empty()) {
                                  respond(false, "Launch file is not specified.");
                                  return;
                                }

                                auto conflict = detectPeerConflict();
                                if (conflict.active && !stop_peer) {
                                  std::string payload = "{\"type\":\"launch_conflict\",\"target_launch\":\"" +
                                                        escapeJsonString(launch_file) + "\",\"conflict\":" +
                                                        serializeConflictJson(conflict) + "}";
                                  server_->broadcastJson(payload);
                                  respond(false, "simple_slam が起動中のため Localization を起動できません。先に停止してください。");
                                  return;
                                }

                                if (conflict.active && stop_peer) {
                                  std::thread([this, launch_file, respond]() {
                                    std::string stop_msg;
                                    if (!stopPeerSlam(stop_msg)) {
                                      if (!shutting_down_) publishSystemState();
                                      respond(false, stop_msg);
                                      return;
                                    }
                                    std::string err;
                                    bool ok = startManagedLocLaunch(launch_file, err);
                                    respond(ok, ok ? ("Stopped SLAM & started Localization: " + launch_file) : err);
                                  }).detach();
                                  return;
                                }

                                std::string err;
                                bool ok = startManagedLocLaunch(launch_file, err);
                                respond(ok, ok ? ("Started: " + launch_file) : err);
                              });

      server_->registerAction({"stop_peer_launch", "Stop SLAM", "danger", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                std::thread([this, respond]() {
                                  std::string msg;
                                  bool ok = stopPeerSlam(msg);
                                  if (!shutting_down_) publishSystemState();
                                  respond(ok, msg);
                                }).detach();
                              });

      server_->registerAction({"loc_stop", "Stop Localization", "danger", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                std::thread([this, respond]() {
                                  bool stopped = false;
                                  {
                                    std::lock_guard<std::mutex> lock(sys_mtx_);
                                    stopped = loc_proc_.stop(5000);
                                  }
                                  publishSystemState();
                                  respond(true, stopped ? "Stopped Localization process." : "No process was running.");
                                }).detach();
                              });

      server_->registerAction({"refresh_launch_files", "Refresh Launch", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                if (raw_json.find("\"launch_dir\"") != std::string::npos) {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  custom_launch_dir_ = extractJsonStringField(raw_json, "launch_dir");
                                }
                                publishSystemState();
                                respond(true, "Refreshed launch files.");
                              });

      server_->registerAction({"viewer_reset", "Clear Viewer", "default", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                map_pt_count_.store(0);
                                scan_pt_count_.store(0);
                                particle_count_.store(0);
                                server_->clearVisualState();
                                respond(true, "Cleared viewer display.");
                              });

      // Rosbag actions
      server_->registerAction({"rosbag_start", "Start Rosbag", "primary", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string dir    = extractJsonStringField(raw_json, "dir");
                                std::string prefix = extractJsonStringField(raw_json, "name");
                                auto topics        = extractJsonStringArrayField(raw_json, "topics");
                                if (dir.empty()) {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  dir = default_rosbag_dir_;
                                }
                                if (topics.empty()) {
                                  respond(false, "Please select at least one topic to record.");
                                  return;
                                }
                                std::filesystem::path expanded_dir(expandHomePath(dir));
                                std::error_code ec;
                                std::filesystem::create_directories(expanded_dir, ec);
                                if (ec) {
                                  respond(false, "Failed to create directory: " + expanded_dir.string());
                                  return;
                                }
                                std::time_t now_tt = std::time(nullptr);
                                std::tm tm_buf{};
                                localtime_r(&now_tt, &tm_buf);
                                char ts_buf[32];
                                std::strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", &tm_buf);
                                std::string bag_name = (prefix.empty() ? "rosbag_" : (prefix + "_")) + std::string(ts_buf);
                                std::string out_path = (expanded_dir / bag_name).string();

                                std::vector<std::string> cmd = {"ros2", "bag", "record", "-o", out_path, "--topics"};
                                for (const auto& t : topics) cmd.push_back(t);

                                std::string err;
                                bool ok = false;
                                {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  active_rosbag_dir_ = dir;
                                  ok                 = rosbag_proc_.start(cmd, bag_name, out_path, err);
                                }
                                publishSystemState();
                                respond(ok, ok ? ("Recording to " + out_path) : err);
                              });

      server_->registerAction({"rosbag_stop", "Stop Rosbag", "danger", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                std::thread([this, respond]() {
                                  bool stopped = false;
                                  {
                                    std::lock_guard<std::mutex> lock(sys_mtx_);
                                    stopped = rosbag_proc_.stop(8000);
                                  }
                                  publishSystemState();
                                  respond(true, stopped ? "Stopped rosbag recording." : "No rosbag recording active.");
                                }).detach();
                              });

      server_->registerAction({"rosbag_list", "List Rosbags", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string dir = extractJsonStringField(raw_json, "dir");
                                {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  if (!dir.empty()) active_rosbag_dir_ = dir;
                                  else dir = active_rosbag_dir_;
                                }
                                publishRosbagList(dir);
                                respond(true, "Refreshed rosbag list.");
                              });

      server_->registerAction({"rosbag_delete", "Delete Rosbags", "danger", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                if (!extractJsonBoolField(raw_json, "confirm", false)) {
                                  respond(false, "Confirmation required.");
                                  return;
                                }
                                std::string dir = extractJsonStringField(raw_json, "dir");
                                auto names      = extractJsonStringArrayField(raw_json, "names");
                                std::string active_out;
                                {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  if (dir.empty()) dir = active_rosbag_dir_;
                                  active_out = rosbag_proc_.getStatus().detail;
                                }
                                int deleted = 0;
                                uint64_t freed = 0;
                                std::string last_err;
                                for (const auto& n : names) {
                                  uint64_t f = 0;
                                  std::string err;
                                  if (deleteRosbagDirectory(dir, n, active_out, f, err)) {
                                    ++deleted;
                                    freed += f;
                                  } else {
                                    last_err = err;
                                  }
                                }
                                publishRosbagList(dir);
                                respond(deleted > 0, deleted > 0 ? ("Deleted " + std::to_string(deleted) + " rosbag(s).") : last_err);
                              });

      server_->registerAction({"refresh_topics", "Refresh Topics", "default", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                publishSystemState();
                                respond(true, "Refreshed ROS 2 topics.");
                              });

      // YAML Config Editor actions (same as simple_slam / mpc_navigation)
      server_->registerAction({"config_list", "List Configs", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                if (raw_json.find("\"config_dir\"") != std::string::npos) {
                                  std::lock_guard<std::mutex> lock(sys_mtx_);
                                  custom_config_dir_ = extractJsonStringField(raw_json, "config_dir");
                                }
                                publishConfigList();
                                respond(true, "Refreshed config list.");
                              });

      server_->registerAction({"config_read", "Read Config", "default", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string rel = extractJsonStringField(raw_json, "file");
                                std::string err;
                                bool ok = publishConfigData(rel, err);
                                respond(ok, ok ? ("Loaded " + rel) : err);
                              });

      server_->registerAction({"config_save_params", "Save Config Params", "primary", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string rel  = extractJsonStringField(raw_json, "file");
                                auto keys        = extractJsonStringArrayField(raw_json, "keys");
                                auto values      = extractJsonStringArrayField(raw_json, "values");
                                std::string full = resolveConfigFilePath(rel);
                                if (full.empty()) {
                                  respond(false, "Config file not found: " + rel);
                                  return;
                                }
                                if (keys.empty() || keys.size() != values.size()) {
                                  respond(false, "No parameter updates specified.");
                                  return;
                                }
                                std::vector<std::pair<std::string, std::string>> updates;
                                updates.reserve(keys.size());
                                for (size_t i = 0; i < keys.size(); ++i) {
                                  updates.emplace_back(keys[i], values[i]);
                                }
                                size_t count = 0;
                                std::string err;
                                bool ok = updateYamlParametersInPlace(full, updates, count, err);
                                if (ok) {
                                  std::string dummy;
                                  publishConfigData(rel, dummy);
                                  respond(true, "Saved " + std::to_string(count) + " parameter(s) to " + rel);
                                } else {
                                  respond(false, err);
                                }
                              });

      server_->registerAction({"config_save_raw", "Save Raw YAML", "primary", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                std::string rel  = extractJsonStringField(raw_json, "file");
                                std::string full = resolveConfigFilePath(rel);
                                if (full.empty()) {
                                  respond(false, "Config file not found: " + rel);
                                  return;
                                }
                                std::string content = extractJsonStringField(raw_json, "raw");
                                std::ofstream ofs(full, std::ios::trunc);
                                if (!ofs) {
                                  respond(false, "Failed to write file: " + full);
                                  return;
                                }
                                ofs << content;
                                if (!content.empty() && content.back() != '\n') ofs << "\n";
                                ofs.close();
                                std::string dummy;
                                publishConfigData(rel, dummy);
                                respond(true, "Saved raw YAML: " + rel);
                              });

      // Diagnostics clear
      server_->registerAction({"diagnostics_clear", "Clear Diagnostics", "default", "system"},
                              [this](const std::string&, WebViewerServer::ActionResponder respond) {
                                {
                                  std::lock_guard<std::mutex> lock(diag_mtx_);
                                  diag_entries_.clear();
                                }
                                publishDiagnosticsSnapshot(true);
                                respond(true, "Cleared diagnostics entries.");
                              });

      // Host Shutdown
      server_->registerAction({"system_shutdown", "Shutdown", "danger", "system"},
                              [this](const std::string& raw_json, WebViewerServer::ActionResponder respond) {
                                if (!extractJsonBoolField(raw_json, "confirm", false)) {
                                  respond(false, "Confirmation required.");
                                  return;
                                }
                                std::thread([this, respond]() {
                                  {
                                    std::lock_guard<std::mutex> lock(sys_mtx_);
                                    rosbag_proc_.stop(5000);
                                    loc_proc_.stop(5000);
                                  }
                                  std::string err;
                                  bool ok = executeShutdownCommand(shutdown_command_, err);
                                  respond(ok, ok ? "Shutdown command issued." : err);
                                }).detach();
                              });
    }

    /**
     * @brief Load a local saved map directory (3D PCD + optional 2D PGM) directly into the viewer binary layers
     * @param map_dir Directory containing saved map files
     * @param pcd_file Filename of the 3D PCD file inside map_dir
     */
    void previewLocalMapDir(const std::filesystem::path& map_dir, const std::string& pcd_file) {
      pcl::PointCloud<pcl::PointXYZ> cloud;
      if (pcl::io::loadPCDFile<pcl::PointXYZ>((map_dir / pcd_file).string(), cloud) == 0 && !cloud.empty()) {
        const size_t total  = cloud.size();
        const size_t stride = (max_map_points_ > 0 && total > max_map_points_) ? ((total + max_map_points_ - 1) / max_map_points_) : 1;
        std::vector<float> xyz;
        xyz.reserve(((total + stride - 1) / stride) * 3);
        for (size_t i = 0; i < total; i += stride) {
          const auto& pt = cloud.points[i];
          if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
          xyz.push_back(pt.x);
          xyz.push_back(pt.y);
          xyz.push_back(pt.z);
        }
        const uint32_t cnt = static_cast<uint32_t>(xyz.size() / 3);
        map_pt_count_.store(cnt);
        server_->updateBinaryLayer(WebBinaryType::PRIOR_MAP, packPointCloudFrame(WebBinaryType::PRIOR_MAP, xyz.data(), cnt));
      }

      saved_grid_map_t gm;
      std::string err;
      if (loadSaved2DMap(map_dir, gm, err)) {
        server_->updateBinaryLayer(WebBinaryType::GRID_MAP,
                                   packGridMapFrame(gm.width, gm.height, gm.resolution, gm.origin_x, gm.origin_y, gm.origin_z, gm.data.data()));
      }
    }

    /**
     * @brief Handle incoming latched prior 3D global map and broadcast downsampled binary PRIOR_MAP frame
     * @param msg PointCloud2 prior map in map frame
     */
    void globalMapCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      if (shutting_down_ || !server_) return;
      const size_t total = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
      if (total == 0) return;

      const size_t stride = (max_map_points_ > 0 && total > max_map_points_) ? ((total + max_map_points_ - 1) / max_map_points_) : 1;
      std::vector<float> xyz;
      xyz.reserve(((total + stride - 1) / stride) * 3);

      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      size_t idx = 0;
      for (; ix != ix.end(); ++ix, ++iy, ++iz, ++idx) {
        if ((idx % stride) != 0) continue;
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        xyz.push_back(*ix);
        xyz.push_back(*iy);
        xyz.push_back(*iz);
      }
      const uint32_t cnt = static_cast<uint32_t>(xyz.size() / 3);
      map_pt_count_.store(cnt);
      server_->updateBinaryLayer(WebBinaryType::PRIOR_MAP, packPointCloudFrame(WebBinaryType::PRIOR_MAP, xyz.data(), cnt));
    }

    /**
     * @brief Handle incoming 2D OccupancyGrid and broadcast GRID_MAP binary frame
     * @param msg OccupancyGrid message
     */
    void gridMapCallback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
      if (shutting_down_ || !server_ || msg->info.width == 0 || msg->info.height == 0) return;
      server_->updateBinaryLayer(WebBinaryType::GRID_MAP,
                                 packGridMapFrame(msg->info.width, msg->info.height, msg->info.resolution,
                                                  static_cast<float>(msg->info.origin.position.x),
                                                  static_cast<float>(msg->info.origin.position.y),
                                                  static_cast<float>(msg->info.origin.position.z), msg->data.data()));
    }

    /**
     * @brief Handle incoming live scan PointCloud2, transform to map frame (or seed preview), and broadcast LIVE_SCAN
     * @param msg Live scan PointCloud2
     */
    void scanCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      if (shutting_down_ || !server_ || server_->clientCount() == 0) return;
      const auto now_tp = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lock(scan_rate_mtx_);
        if (scan_min_period_ > 0.0 && last_scan_sent_.time_since_epoch().count() > 0 &&
            std::chrono::duration<double>(now_tp - last_scan_sent_).count() < scan_min_period_) {
          return;
        }
        last_scan_sent_ = now_tp;
      }

      const std::string src_frame = msg->header.frame_id.empty() ? base_frame_id_ : msg->header.frame_id;
      Eigen::Isometry3f T_map_src = Eigen::Isometry3f::Identity();
      bool has_tf                 = false;

      bool localized = false;
      std::optional<Pose6D> seed;
      {
        std::lock_guard<std::mutex> lock(loc_mtx_);
        localized = is_localized_;
        seed      = seed_pose_;
      }

      if (localized && tf_buffer_->canTransform(map_frame_id_, src_frame, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
        try {
          auto tf_msg = tf_buffer_->lookupTransform(map_frame_id_, src_frame, tf2::TimePointZero);
          T_map_src   = tf2::transformToEigen(tf_msg.transform).cast<float>();
          has_tf      = true;
        } catch (const tf2::TransformException&) {
        }
      } else if (seed.has_value()) {
        // Preview scan at user's approximate seed pose before alignment completes!
        Eigen::Isometry3d T_base_src = Eigen::Isometry3d::Identity();
        if (src_frame != base_frame_id_ &&
            tf_buffer_->canTransform(base_frame_id_, src_frame, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
          try {
            auto tf_msg = tf_buffer_->lookupTransform(base_frame_id_, src_frame, tf2::TimePointZero);
            T_base_src  = tf2::transformToEigen(tf_msg.transform);
          } catch (const tf2::TransformException&) {
          }
        }
        T_map_src = (seed->toIsometry() * T_base_src).cast<float>();
        has_tf    = true;
      } else if (tf_buffer_->canTransform(map_frame_id_, src_frame, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
        try {
          auto tf_msg = tf_buffer_->lookupTransform(map_frame_id_, src_frame, tf2::TimePointZero);
          T_map_src   = tf2::transformToEigen(tf_msg.transform).cast<float>();
          has_tf      = true;
        } catch (const tf2::TransformException&) {
        }
      }

      const size_t total  = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
      if (total == 0) return;
      const size_t stride = (max_scan_points_ > 0 && total > max_scan_points_) ? ((total + max_scan_points_ - 1) / max_scan_points_) : 1;

      std::vector<float> xyz;
      xyz.reserve(((total + stride - 1) / stride) * 3);
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      size_t idx = 0;
      for (; ix != ix.end(); ++ix, ++iy, ++iz, ++idx) {
        if ((idx % stride) != 0) continue;
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        Eigen::Vector3f pt(*ix, *iy, *iz);
        if (has_tf) pt = T_map_src * pt;
        xyz.push_back(pt.x());
        xyz.push_back(pt.y());
        xyz.push_back(pt.z());
      }
      const uint32_t cnt = static_cast<uint32_t>(xyz.size() / 3);
      scan_pt_count_.store(cnt);
      server_->updateBinaryLayer(WebBinaryType::LIVE_SCAN, packPointCloudFrame(WebBinaryType::LIVE_SCAN, xyz.data(), cnt));
    }

    /**
     * @brief Parse debug particle JSON from initial_pose_estimator and broadcast a compact binary PARTICLES frame
     * @param msg JSON string containing stage and [x,y,z,yaw,w,inlier] particle arrays
     */
    void particlesDebugCallback(const std_msgs::msg::String::SharedPtr msg) {
      if (shutting_down_ || !server_) return;
      const std::string& s = msg->data;
      size_t pos           = s.find("\"particles\"");
      if (pos == std::string::npos) return;
      pos = s.find('[', pos);
      if (pos == std::string::npos) return;

      std::vector<float> vals;
      size_t i = pos + 1;
      while (i < s.size()) {
        size_t lb = s.find('[', i);
        if (lb == std::string::npos) break;
        size_t rb = s.find(']', lb + 1);
        if (rb == std::string::npos) break;
        std::stringstream ss(s.substr(lb + 1, rb - lb - 1));
        float f[6] = {0, 0, 0, 0, 0, 0};
        int k      = 0;
        std::string tok;
        while (k < 6 && std::getline(ss, tok, ',')) {
          f[k++] = std::strtof(tok.c_str(), nullptr);
        }
        if (k >= 5) {
          for (int j = 0; j < 6; ++j) vals.push_back(f[j]);
        }
        i = rb + 1;
      }

      const uint32_t cnt = static_cast<uint32_t>(vals.size() / 6);
      particle_count_.store(cnt);
      server_->updateBinaryLayer(WebBinaryType::PARTICLES, packParticlesFrame(vals.data(), cnt));
    }

    /**
     * @brief Forward /rosout logs to the WebViewer log buffer
     * @param msg Incoming ROS log message
     */
    void rosoutCallback(const rcl_interfaces::msg::Log::SharedPtr msg) {
      if (shutting_down_ || !server_) return;
      std::string lvl = "INFO";
      if (msg->level >= rcl_interfaces::msg::Log::ERROR) lvl = "ERROR";
      else if (msg->level >= rcl_interfaces::msg::Log::WARN) lvl = "WARN";
      else if (msg->level <= rcl_interfaces::msg::Log::DEBUG) lvl = "DEBUG";
      server_->pushLog({lvl, msg->name, msg->msg});
    }

    /**
     * @brief Update cached sensor diagnostics from /diagnostics and broadcast a throttled snapshot
     * @param msg Incoming DiagnosticArray message
     */
    void diagnosticsCallback(const diagnostic_msgs::msg::DiagnosticArray::SharedPtr msg) {
      if (shutting_down_ || !server_ || !msg) return;
      const auto now_tp = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lock(diag_mtx_);
        for (const auto& st : msg->status) {
          if (st.name.empty()) continue;
          diag_entry_t e;
          e.name        = st.name;
          e.hardware_id = st.hardware_id;
          e.level       = static_cast<int>(st.level);
          e.message     = st.message;
          e.last_seen   = now_tp;
          e.values.reserve(st.values.size());
          for (const auto& kv : st.values) {
            e.values.push_back({kv.key, kv.value});
          }
          diag_entries_[st.name] = std::move(e);
        }
      }
      publishDiagnosticsSnapshot(false);
    }

    /**
     * @brief Serialize and broadcast the current /diagnostics sensor state snapshot
     * @param force Bypass throttling interval if true
     */
    void publishDiagnosticsSnapshot(bool force) {
      if (shutting_down_ || !server_) return;
      const auto now_tp = std::chrono::steady_clock::now();
      std::vector<diag_entry_t> items;
      {
        std::lock_guard<std::mutex> lock(diag_mtx_);
        if (!force && last_diag_broadcast_.time_since_epoch().count() > 0 &&
            std::chrono::duration<double>(now_tp - last_diag_broadcast_).count() < 0.25) {
          return;
        }
        last_diag_broadcast_ = now_tp;
        items.reserve(diag_entries_.size());
        for (const auto& kv : diag_entries_) items.push_back(kv.second);
      }

      std::sort(items.begin(), items.end(), [](const diag_entry_t& a, const diag_entry_t& b) { return a.name < b.name; });

      std::ostringstream ss;
      ss << std::fixed << std::setprecision(2);
      ss << "{\"type\":\"diagnostics\",\"stale_timeout_sec\":" << diag_stale_timeout_sec_ << ",\"items\":[";
      for (size_t i = 0; i < items.size(); ++i) {
        const auto& it   = items[i];
        const double age = std::chrono::duration<double>(now_tp - it.last_seen).count();
        const bool stale = (age > diag_stale_timeout_sec_);
        const int eff_lv = stale ? 3 : it.level;
        if (i > 0) ss << ",";
        ss << "{\"name\":\"" << escapeJsonString(it.name) << "\",\"hardware_id\":\"" << escapeJsonString(it.hardware_id)
           << "\",\"level\":" << eff_lv << ",\"raw_level\":" << it.level << ",\"stale\":" << (stale ? "true" : "false")
           << ",\"age_sec\":" << age << ",\"message\":\"" << escapeJsonString(it.message) << "\",\"values\":[";
        for (size_t j = 0; j < it.values.size(); ++j) {
          if (j > 0) ss << ",";
          ss << "{\"key\":\"" << escapeJsonString(it.values[j].key) << "\",\"value\":\"" << escapeJsonString(it.values[j].value) << "\"}";
        }
        ss << "]}";
      }
      ss << "]}";
      server_->updateDiagnosticsJson(ss.str());
    }

    /**
     * @brief Broadcast current TF robot pose, seed pose, and visualization counts at pose_publish_rate
     */
    void publishPoseAndStats() {
      if (shutting_down_ || !server_) return;
      bool has_tf = false;
      Pose6D robot_p;
      if (tf_buffer_->canTransform(map_frame_id_, base_frame_id_, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
        try {
          auto tf_msg = tf_buffer_->lookupTransform(map_frame_id_, base_frame_id_, tf2::TimePointZero);
          robot_p     = Pose6D::fromIsometry(tf2::transformToEigen(tf_msg.transform));
          has_tf      = true;
        } catch (const tf2::TransformException&) {
        }
      }

      std::optional<Pose6D> seed;
      bool localized = false;
      std::string sel_map;
      {
        std::lock_guard<std::mutex> lock(loc_mtx_);
        seed      = seed_pose_;
        localized = is_localized_;
        sel_map   = selected_map_name_;
      }

      std::ostringstream ss;
      ss << std::fixed << std::setprecision(4);
      ss << "{\"type\":\"pose\",\"has_tf\":" << (has_tf ? "true" : "false")
         << ",\"localized\":" << (localized ? "true" : "false")
         << ",\"robot\":{\"x\":" << robot_p.x << ",\"y\":" << robot_p.y << ",\"z\":" << robot_p.z << ",\"yaw\":" << robot_p.yaw << "}";
      if (seed.has_value()) {
        ss << ",\"seed\":{\"x\":" << seed->x << ",\"y\":" << seed->y << ",\"z\":" << seed->z << ",\"yaw\":" << seed->yaw << "}";
      } else {
        ss << ",\"seed\":null";
      }
      ss << ",\"selected_map\":\"" << escapeJsonString(sel_map) << "\""
         << ",\"map_points\":" << map_pt_count_.load()
         << ",\"scan_points\":" << scan_pt_count_.load()
         << ",\"particle_count\":" << particle_count_.load()
         << ",\"clients\":" << server_->clientCount() << "}";
      server_->updatePoseJson(ss.str());
    }

    /**
     * @brief Broadcast system metrics, launch/rosbag status, active ROS topics, and sibling viewer registry at 1 Hz
     */
    void publishSystemState() {
      if (shutting_down_ || !server_) return;

      ManagedProcess::status_t loc_st, bag_st;
      std::string bag_dir, map_dir, custom_ldir;
      system_metrics_t metrics;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        loc_st      = loc_proc_.getStatus();
        bag_st      = rosbag_proc_.getStatus();
        bag_dir     = active_rosbag_dir_;
        map_dir     = active_map_dir_;
        custom_ldir = custom_launch_dir_;
        metrics     = sys_monitor_.sample(bag_dir);
      }

      bool loc_nodes_active = loc_st.running;
      if (!loc_nodes_active && map_param_cli_ && map_param_cli_->service_is_ready()) {
        loc_nodes_active = true;
      }
      if (!loc_nodes_active) {
        try {
          for (const auto& full : this->get_node_names()) {
            std::string base = full;
            auto slash       = base.find_last_of('/');
            if (slash != std::string::npos) base = base.substr(slash + 1);
            if (base == "map_localizer") {
              loc_nodes_active = true;
              break;
            }
          }
        } catch (const std::exception&) {
        }
      }

      // Publish heartbeat to /web_viewer/registry (including launch running state for mutual exclusion)
      if (rclcpp::ok() && viewer_registry_pub_) {
        std_msgs::msg::String reg;
        reg.data = "{\"id\":\"simple_localization\",\"label\":\"simple_localization\",\"description\":\"Localization / Initial Pose\",\"port\":" +
                   std::to_string(server_port_) + ",\"launch_running\":" + (loc_nodes_active ? "true" : "false") +
                   ",\"launch_file\":\"" + escapeJsonString(loc_st.label) + "\"}";
        viewer_registry_pub_->publish(reg);
      }

      const auto conflict  = detectPeerConflict();
      const char* act_mode = conflict.active ? "slam" : (loc_nodes_active ? "localization" : "none");

      publishDiagnosticsSnapshot(false);

      auto launch_files = scanLaunchFiles(getLaunchSearchDirs());
      auto topic_map    = this->get_topic_names_and_types();

      // Active sibling viewers
      std::vector<peer_viewer_info_t> peers;
      const auto now_tp = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lock(peer_mtx_);
        for (auto it = peer_viewers_.begin(); it != peer_viewers_.end();) {
          if (std::chrono::duration<double>(now_tp - it->second.last_seen).count() > 5.0) {
            it = peer_viewers_.erase(it);
          } else {
            peers.push_back(it->second);
            ++it;
          }
        }
      }

      std::ostringstream ss;
      ss << std::fixed << std::setprecision(1);
      ss << "{\"type\":\"system_state\""
         << ",\"launch_dir\":\"" << escapeJsonString(custom_ldir) << "\""
         << ",\"default_launch_file\":\"" << escapeJsonString(default_launch_file_) << "\""
         << ",\"active_mode\":\"" << act_mode << "\""
         << ",\"conflict\":" << serializeConflictJson(conflict)
         << ",\"default_map_dir\":\"" << escapeJsonString(map_dir) << "\""
         << ",\"launch_files\":[";
      for (size_t i = 0; i < launch_files.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"name\":\"" << escapeJsonString(launch_files[i].name) << "\",\"path\":\"" << escapeJsonString(launch_files[i].path) << "\"}";
      }
      ss << "],\"loc\":{\"running\":" << (loc_st.running ? "true" : "false")
         << ",\"nodes_active\":" << (loc_nodes_active ? "true" : "false")
         << ",\"map_loaded\":" << (map_pt_count_.load() > 0 ? "true" : "false")
         << ",\"launch_file\":\"" << escapeJsonString(loc_st.label) << "\",\"uptime_sec\":" << loc_st.elapsed_sec << "}"
         << ",\"rosbag\":{\"recording\":" << (bag_st.running ? "true" : "false")
         << ",\"output_path\":\"" << escapeJsonString(bag_st.detail) << "\",\"duration_sec\":" << bag_st.elapsed_sec
         << ",\"default_dir\":\"" << escapeJsonString(bag_dir) << "\"}"
         << ",\"topics\":[";
      bool first_t = true;
      for (const auto& kv : topic_map) {
        if (!first_t) ss << ",";
        first_t          = false;
        std::string type = kv.second.empty() ? "" : kv.second.front();
        ss << "{\"name\":\"" << escapeJsonString(kv.first) << "\",\"type\":\"" << escapeJsonString(type) << "\"}";
      }
      ss << "],\"metrics\":{\"cpu_pct\":" << metrics.cpu_percent
         << ",\"mem_pct\":" << metrics.mem_percent
         << ",\"mem_used_gb\":" << (metrics.mem_used_mb / 1024.0)
         << ",\"mem_total_gb\":" << (metrics.mem_total_mb / 1024.0)
         << ",\"temp_c\":" << metrics.cpu_temp_c
         << ",\"has_temp\":" << (metrics.has_temp ? "true" : "false")
         << ",\"disk_pct\":" << metrics.disk_used_percent
         << ",\"disk_free_gb\":" << metrics.disk_free_gb
         << ",\"load1\":" << metrics.load_1m << ",\"load5\":" << metrics.load_5m << ",\"load15\":" << metrics.load_15m << "}"
         << ",\"viewers\":[{\"id\":\"simple_localization\",\"label\":\"simple_localization\",\"description\":\"Localization / Initial Pose\",\"port\":"
         << server_port_ << ",\"online\":true,\"current\":true,\"launch_running\":" << (loc_nodes_active ? "true" : "false")
         << ",\"launch_file\":\"" << escapeJsonString(loc_st.label) << "\"}";
      for (size_t i = 0; i < peers.size(); ++i) {
        const bool p_run = peers[i].launch_running || (peers[i].id == "simple_slam" && conflict.active);
        ss << ",{\"id\":\"" << escapeJsonString(peers[i].id) << "\",\"label\":\"" << escapeJsonString(peers[i].label)
           << "\",\"description\":\"" << escapeJsonString(peers[i].description) << "\",\"port\":" << peers[i].port
           << ",\"online\":true,\"current\":false,\"launch_running\":" << (p_run ? "true" : "false")
           << ",\"launch_file\":\"" << escapeJsonString(peers[i].launch_file) << "\"}";
      }
      ss << "]}";
      server_->updateSystemStateJson(ss.str());
    }

    /**
     * @brief Scan saved maps directory and broadcast JSON list to clients
     * @param dir_raw Base map directory path
     */
    void publishMapList(const std::string& dir_raw) {
      auto maps = scanSavedMaps(dir_raw);
      std::ostringstream ss;
      ss << "{\"type\":\"map_list\",\"dir\":\"" << escapeJsonString(dir_raw) << "\",\"maps\":[";
      for (size_t i = 0; i < maps.size(); ++i) {
        if (i > 0) ss << ",";
        const auto& m = maps[i];
        ss << "{\"name\":\"" << escapeJsonString(m.name) << "\",\"path\":\"" << escapeJsonString(m.path)
           << "\",\"modified\":\"" << escapeJsonString(m.modified_str) << "\",\"has_3d\":" << (m.has_3d ? "true" : "false")
           << ",\"has_2d\":" << (m.has_2d ? "true" : "false") << ",\"size_bytes\":" << m.size_bytes
           << ",\"pcd_file\":\"" << escapeJsonString(m.pcd_file) << "\",\"pgm_file\":\"" << escapeJsonString(m.pgm_file) << "\"}";
      }
      ss << "]}";
      server_->broadcastJson(ss.str());
    }

    /**
     * @brief Scan rosbag directory and broadcast JSON list to clients
     * @param dir_raw Base rosbag directory path
     */
    void publishRosbagList(const std::string& dir_raw) {
      std::string active_out;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        active_out = rosbag_proc_.getStatus().detail;
      }
      auto bags = scanRosbags(dir_raw, active_out);
      std::ostringstream ss;
      ss << "{\"type\":\"rosbag_list\",\"dir\":\"" << escapeJsonString(dir_raw) << "\",\"bags\":[";
      for (size_t i = 0; i < bags.size(); ++i) {
        if (i > 0) ss << ",";
        const auto& b = bags[i];
        ss << "{\"name\":\"" << escapeJsonString(b.name) << "\",\"size_bytes\":" << b.size_bytes
           << ",\"modified\":\"" << escapeJsonString(b.modified_str) << "\",\"format\":\"" << escapeJsonString(b.storage_type)
           << "\",\"active\":" << (b.is_recording ? "true" : "false") << "}";
      }
      ss << "]}";
      server_->broadcastJson(ss.str());
    }

    /**
     * @brief Resolve a relative YAML config file path to its full path on disk
     * @param rel_file Relative config path
     * @return Full filesystem path or empty string
     */
    std::string resolveConfigFilePath(const std::string& rel_file) {
      auto files = scanConfigFiles(getConfigSearchDirs());
      for (const auto& f : files) {
        if (f.rel_path == rel_file) return f.full_path;
      }
      return "";
    }

    /**
     * @brief Broadcast available YAML config files to connected clients
     */
    void publishConfigList() {
      auto files = scanConfigFiles(getConfigSearchDirs());
      std::string cur_dir;
      {
        std::lock_guard<std::mutex> lock(sys_mtx_);
        cur_dir = custom_config_dir_.empty() ? default_config_dir_ : custom_config_dir_;
      }
      std::ostringstream ss;
      ss << "{\"type\":\"config_list\",\"config_dir\":\"" << escapeJsonString(cur_dir) << "\",\"files\":[";
      for (size_t i = 0; i < files.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"rel_path\":\"" << escapeJsonString(files[i].rel_path) << "\",\"full_path\":\"" << escapeJsonString(files[i].full_path) << "\"}";
      }
      ss << "]}";
      server_->broadcastJson(ss.str());
    }

    /**
     * @brief Parse and broadcast structured parameters and raw text of a YAML config file
     * @param rel_file Relative config file path
     * @param err_msg Output error message on failure
     * @return True if found and broadcast, false otherwise
     */
    bool publishConfigData(const std::string& rel_file, std::string& err_msg) {
      std::string full_path = resolveConfigFilePath(rel_file);
      if (full_path.empty()) {
        err_msg = "Config file not found: " + rel_file;
        return false;
      }
      std::string raw_text;
      auto params = parseYamlParameters(full_path, raw_text);
      std::ostringstream ss;
      ss << "{\"type\":\"config_data\",\"file\":\"" << escapeJsonString(rel_file) << "\",\"full_path\":\"" << escapeJsonString(full_path)
         << "\",\"params\":[";
      for (size_t i = 0; i < params.size(); ++i) {
        if (i > 0) ss << ",";
        const auto& p = params[i];
        ss << "{\"key\":\"" << escapeJsonString(p.full_key) << "\",\"display_key\":\"" << escapeJsonString(p.display_key)
           << "\",\"value\":\"" << escapeJsonString(p.value) << "\",\"raw_value\":\"" << escapeJsonString(p.raw_value)
           << "\",\"value_type\":\"" << escapeJsonString(p.value_type) << "\",\"comment\":\"" << escapeJsonString(p.comment)
           << "\",\"line\":" << (p.line_index + 1) << "}";
      }
      ss << "],\"raw\":\"" << escapeJsonString(raw_text) << "\"}";
      server_->broadcastJson(ss.str());
      return true;
    }
  };

} // namespace simple_localization

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(simple_localization::WebViewer)
