#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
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
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include "common_utils/utility/math_utils.hpp"
#include "extension_node/extension_node.hpp"
#include "simple_localization/core/map_localizer_core.hpp"

namespace simple_localization {

  /**
   * @brief Thin ROS 2 component wrapper around MapLocalizerCore.
   *        Loads a static prior 3D map (map.pcd + optional map.pgm/map.yaml), publishes latched
   *        /map_builder/global_map and /map, registers live deskewed scans from lio_odometry or
   *        scan_matcher, and broadcasts the map -> odom TF at high rate.
   */
  class MapLocalizer : public ext_rclcpp::ExtensionNode {
  public:
    /**
     * @brief Construct MapLocalizer with ROS 2 component options
     * @param options ROS 2 node options
     */
    explicit MapLocalizer(const rclcpp::NodeOptions& options) : MapLocalizer("", options) {}

    /**
     * @brief Construct MapLocalizer, declare parameters, load initial map if configured, and set up ROS interfaces
     * @param name_space Optional ROS namespace
     * @param options ROS 2 node options
     */
    MapLocalizer(const std::string& name_space = "", const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : ext_rclcpp::ExtensionNode("map_localizer", name_space, options), tf_buffer_(get_clock()), tf_listener_(tf_buffer_) {
      RCLCPP_INFO(this->get_logger(), "Starting MapLocalizer component...");

      map_frame_id_  = param<std::string>("map_localizer.map_frame_id", "map");
      odom_frame_id_ = param<std::string>("map_localizer.odom_frame_id", "odom");
      base_frame_id_ = param<std::string>("map_localizer.base_frame_id", "base_link");

      std::string scan_topic         = param<std::string>("map_localizer.scan_topic", "/scan_matcher/out_points");
      std::string global_map_topic   = param<std::string>("map_localizer.global_map_topic", "/map_builder/global_map");
      std::string grid_map_topic     = param<std::string>("map_localizer.grid_map_topic", "/map");
      std::string aligned_pose_topic = param<std::string>("map_localizer.aligned_pose_topic", "/simple_localization/aligned_pose");
      std::string initialpose_topic  = param<std::string>("map_localizer.initialpose_topic", "/initialpose");

      map_path_                  = param<std::string>("map_localizer.map_path", "");
      accept_direct_initialpose_ = param<bool>("map_localizer.accept_direct_initialpose", false);
      match_rate_hz_             = std::max(0.2, param<double>("map_localizer.match_rate_hz", 2.0));
      tf_publish_rate_hz_        = std::clamp(param<double>("map_localizer.tf_publish_rate_hz", 20.0), 1.0, 100.0);
      auto_init_at_origin_       = param<bool>("map_localizer.auto_init_at_origin", false);

      MapLocalizerConfig cfg;
      cfg.map_voxel_size              = param<double>("map_localizer.map_voxel_size", 0.25);
      cfg.scan_voxel_size             = param<double>("map_localizer.scan_voxel_size", 0.25);
      cfg.min_range                   = param<double>("map_localizer.min_range", 0.5);
      cfg.max_range                   = param<double>("map_localizer.max_range", 50.0);
      cfg.num_neighbors               = param<int>("map_localizer.num_neighbors", 10);
      cfg.num_threads                 = param<int>("map_localizer.num_threads", 2);
      cfg.registration_type           = param<std::string>("map_localizer.registration_type", "VGICP");
      cfg.vgicp_voxel_resolution      = param<double>("map_localizer.vgicp_voxel_resolution", 0.8);
      cfg.max_correspondence_distance = param<double>("map_localizer.max_correspondence_distance", 1.5);
      cfg.max_iterations              = param<int>("map_localizer.max_iterations", 25);
      cfg.inlier_dist_thresh          = param<double>("map_localizer.inlier_dist_thresh", 0.5);
      cfg.max_rmse                    = param<double>("map_localizer.max_rmse", 0.40);
      cfg.min_inlier_ratio            = param<double>("map_localizer.min_inlier_ratio", 0.35);
      cfg.min_inlier_count            = param<int>("map_localizer.min_inlier_count", 30);
      cfg.min_eigenvalue              = param<double>("map_localizer.min_eigenvalue", 10.0);
      cfg.enable_degeneracy_chk       = param<bool>("map_localizer.enable_degeneracy_check", true);
      cfg.correction_alpha            = param<double>("map_localizer.correction_alpha", 0.35);
      cfg.max_correction_trans        = param<double>("map_localizer.max_correction_trans", 2.0);
      cfg.max_correction_rot          = param<double>("map_localizer.max_correction_rot", 0.55);
      core_.setConfig(cfg);

      const double init_x   = param<double>("map_localizer.init_x", 0.0);
      const double init_y   = param<double>("map_localizer.init_y", 0.0);
      const double init_z   = param<double>("map_localizer.init_z", 0.0);
      const double init_yaw = param<double>("map_localizer.init_yaw", 0.0);

      tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

      // Latched map publishers (IntraProcessSetting::Disable required for transient_local)
      rclcpp::PublisherOptions latched_opts;
      latched_opts.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
      global_map_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
          global_map_topic, rclcpp::QoS(1).transient_local().reliable(), latched_opts);
      grid_map_pub_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
          grid_map_topic, rclcpp::QoS(1).transient_local().reliable(), latched_opts);

      status_pub_         = this->create_publisher<std_msgs::msg::String>("/simple_localization/status", rclcpp::QoS(10));
      localized_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/simple_localization/localized_pose", rclcpp::QoS(10));

      // Subscribers
      scan_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
          scan_topic, rclcpp::QoS(5).best_effort(), std::bind(&MapLocalizer::scanCallback, this, std::placeholders::_1));

      aligned_pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
          aligned_pose_topic, rclcpp::QoS(10),
          [this](const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) { applyExternalPose(*msg, "aligned_pose"); });

      initialpose_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
          initialpose_topic, rclcpp::QoS(10), [this](const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {
            if (accept_direct_initialpose_) {
              applyExternalPose(*msg, "direct_initialpose");
            }
          });

      // Reset service
      reset_srv_ = this->create_service<std_srvs::srv::Trigger>(
          "/simple_localization/reset",
          [this](const std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr res) {
            core_.resetPose();
            {
              std::lock_guard<std::mutex> lock(status_mtx_);
              last_match_ = MapMatchResult{};
            }
            publishStatus();
            res->success = true;
            res->message = "Localization pose reset.";
          });

      // Dynamic parameter callback (supports runtime map loading via map_localizer.map_path)
      param_cb_handle_ = this->add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        auto cur_cfg      = core_.config();
        bool cfg_changed  = false;

        for (const auto& p : params) {
          const auto& name = p.get_name();
          if (name == "map_localizer.map_path") {
            if (p.get_type() != rclcpp::ParameterType::PARAMETER_STRING) {
              result.successful = false;
              result.reason     = "map_localizer.map_path must be a string";
              return result;
            }
            std::string err;
            if (!loadMapFromPath(p.as_string(), err)) {
              result.successful = false;
              result.reason     = err;
              return result;
            }
          } else if (name == "map_localizer.accept_direct_initialpose") {
            accept_direct_initialpose_ = p.as_bool();
          } else if (name == "map_localizer.correction_alpha") {
            cur_cfg.correction_alpha = std::clamp(p.as_double(), 0.05, 1.0);
            cfg_changed              = true;
          } else if (name == "map_localizer.max_rmse") {
            cur_cfg.max_rmse = std::max(0.05, p.as_double());
            cfg_changed      = true;
          } else if (name == "map_localizer.min_inlier_ratio") {
            cur_cfg.min_inlier_ratio = std::clamp(p.as_double(), 0.05, 1.0);
            cfg_changed              = true;
          } else if (name == "map_localizer.match_rate_hz") {
            match_rate_hz_ = std::max(0.2, p.as_double());
          }
        }
        if (cfg_changed) {
          core_.setConfig(cur_cfg);
        }
        return result;
      });

      if (!map_path_.empty()) {
        std::string err;
        if (!loadMapFromPath(map_path_, err)) {
          RCLCPP_WARN(this->get_logger(), "Initial map load failed (%s): %s", map_path_.c_str(), err.c_str());
        }
      }

      if (auto_init_at_origin_) {
        Pose6D p;
        p.x   = init_x;
        p.y   = init_y;
        p.z   = init_z;
        p.yaw = init_yaw;
        core_.setInitialPose(p.toIsometry(), Eigen::Isometry3d::Identity());
        RCLCPP_INFO(this->get_logger(), "Auto-initialized pose at (%.2f, %.2f, %.2f, yaw=%.2f rad)", p.x, p.y, p.z, p.yaw);
      }

      const auto tf_period = std::chrono::milliseconds(static_cast<int>(1000.0 / tf_publish_rate_hz_));
      tf_timer_            = this->create_wall_timer(tf_period, std::bind(&MapLocalizer::publishTfTimer, this));
      status_timer_        = this->create_wall_timer(std::chrono::seconds(1), std::bind(&MapLocalizer::publishStatus, this));

      publishStatus();
    }

  private:
    std::string map_frame_id_;
    std::string odom_frame_id_;
    std::string base_frame_id_;
    std::string map_path_;
    std::string loaded_map_pcd_path_;
    size_t loaded_map_points_ = 0;

    bool accept_direct_initialpose_ = false;
    bool auto_init_at_origin_       = false;
    double match_rate_hz_           = 2.0;
    double tf_publish_rate_hz_      = 20.0;

    MapLocalizerCore core_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr global_map_pub_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_map_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr localized_pose_pub_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr aligned_pose_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initialpose_sub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

    rclcpp::TimerBase::SharedPtr tf_timer_;
    rclcpp::TimerBase::SharedPtr status_timer_;

    std::mutex match_mtx_;
    std::chrono::steady_clock::time_point last_match_tp_{};

    std::mutex status_mtx_;
    MapMatchResult last_match_;

    /**
     * @brief Expand a leading tilde (~) path using the HOME environment variable
     * @param raw Input path string
     * @return Expanded filesystem path string
     */
    static std::string expandHome(const std::string& raw) {
      if (raw.empty() || raw[0] != '~') return raw;
      const char* home = std::getenv("HOME");
      if (!home) return raw;
      if (raw.size() == 1) return std::string(home);
      if (raw[1] == '/') return std::string(home) + raw.substr(1);
      return raw;
    }

    /**
     * @brief Escape special characters for safe JSON string serialization
     * @param s Input raw string
     * @return JSON-escaped string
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
     * @brief Load a prior 3D map from a .pcd file or a map directory containing map.pcd and publish latched maps
     * @param raw_path Path to a .pcd file or directory containing map.pcd
     * @param err_out Output error message if loading fails
     * @return True if the prior map was loaded and indexed successfully, false otherwise
     */
    bool loadMapFromPath(const std::string& raw_path, std::string& err_out) {
      namespace fs = std::filesystem;
      if (raw_path.empty()) {
        err_out = "Map path is empty.";
        return false;
      }
      fs::path p(expandHome(raw_path));
      std::error_code ec;
      if (fs::is_directory(p, ec)) {
        fs::path cand = p / "map.pcd";
        if (fs::is_regular_file(cand, ec)) {
          p = cand;
        } else {
          // Pick first .pcd in directory
          bool found = false;
          for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".pcd") {
              p     = entry.path();
              found = true;
              break;
            }
          }
          if (!found) {
            err_out = "No .pcd file found in directory: " + p.string();
            return false;
          }
        }
      }
      if (!fs::is_regular_file(p, ec)) {
        err_out = "PCD file does not exist: " + p.string();
        return false;
      }

      pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud(new pcl::PointCloud<pcl::PointXYZ>);
      if (pcl::io::loadPCDFile<pcl::PointXYZ>(p.string(), *pcl_cloud) != 0 || pcl_cloud->empty()) {
        err_out = "Failed to load non-empty PCD: " + p.string();
        return false;
      }

      std::vector<Eigen::Vector3f> pts;
      pts.reserve(pcl_cloud->size());
      for (const auto& pt : pcl_cloud->points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        pts.emplace_back(pt.x, pt.y, pt.z);
      }

      if (!core_.setMap(pts)) {
        err_out = "Failed to build small_gicp structures for PCD: " + p.string();
        return false;
      }

      {
        std::lock_guard<std::mutex> lock(status_mtx_);
        loaded_map_pcd_path_ = p.string();
        loaded_map_points_   = pts.size();
      }

      // Publish latched 3D global map PointCloud2
      sensor_msgs::msg::PointCloud2 msg;
      pcl::toROSMsg(*pcl_cloud, msg);
      msg.header.stamp    = this->now();
      msg.header.frame_id = map_frame_id_;
      if (rclcpp::ok() && global_map_pub_) {
        global_map_pub_->publish(msg);
      }

      // Optionally publish accompanying 2D OccupancyGrid if map.yaml + map.pgm exist
      tryPublishOptional2DGrid(p.parent_path());

      RCLCPP_INFO(this->get_logger(), "Loaded prior 3D map: %s (%zu points)", p.string().c_str(), pts.size());
      publishStatus();
      return true;
    }

    /**
     * @brief Attempt to load and publish an accompanying 2D OccupancyGrid (map.yaml + map.pgm) if present
     * @param map_dir Directory containing the loaded map.pcd
     */
    void tryPublishOptional2DGrid(const std::filesystem::path& map_dir) {
      namespace fs = std::filesystem;
      std::error_code ec;
      fs::path yaml_path = map_dir / "map.yaml";
      if (!fs::is_regular_file(yaml_path, ec)) return;

      std::ifstream yf(yaml_path);
      if (!yf.is_open()) return;

      std::string image_name = "map.pgm";
      double resolution      = 0.05;
      double ox = 0.0, oy = 0.0;
      double occ_thresh  = 0.65;
      double free_thresh = 0.196;
      int negate         = 0;

      std::string line;
      while (std::getline(yf, line)) {
        auto trim = [](std::string s) {
          size_t a = s.find_first_not_of(" \t\r\n");
          if (a == std::string::npos) return std::string();
          size_t b = s.find_last_not_of(" \t\r\n");
          return s.substr(a, b - a + 1);
        };
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));
        if (key == "image") {
          if (!val.empty() && (val.front() == '"' || val.front() == '\'')) val = val.substr(1, val.size() - 2);
          image_name = val;
        } else if (key == "resolution") {
          resolution = std::stod(val);
        } else if (key == "occupied_thresh") {
          occ_thresh = std::stod(val);
        } else if (key == "free_thresh") {
          free_thresh = std::stod(val);
        } else if (key == "negate") {
          negate = std::stoi(val);
        } else if (key == "origin") {
          size_t l = val.find('[');
          size_t r = val.find(']');
          if (l != std::string::npos && r != std::string::npos && r > l) {
            std::stringstream ss(val.substr(l + 1, r - l - 1));
            std::string tok;
            if (std::getline(ss, tok, ',')) ox = std::stod(tok);
            if (std::getline(ss, tok, ',')) oy = std::stod(tok);
          }
        }
      }

      fs::path pgm_path = fs::path(image_name).is_absolute() ? fs::path(image_name) : (map_dir / image_name);
      std::ifstream pf(pgm_path, std::ios::binary);
      if (!pf.is_open()) return;

      auto nextToken = [&pf]() -> std::string {
        std::string tok;
        char c = 0;
        while (pf.get(c)) {
          if (c == '#') {
            std::string dummy;
            std::getline(pf, dummy);
            continue;
          }
          if (!std::isspace(static_cast<unsigned char>(c))) {
            tok.push_back(c);
            break;
          }
        }
        while (pf.get(c)) {
          if (std::isspace(static_cast<unsigned char>(c))) break;
          tok.push_back(c);
        }
        return tok;
      };

      const std::string magic = nextToken();
      if (magic != "P5" && magic != "P2") return;
      const int w    = std::stoi(nextToken());
      const int h    = std::stoi(nextToken());
      const int maxv = std::max(1, std::stoi(nextToken()));
      if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return;

      std::vector<uint8_t> pixels(static_cast<size_t>(w) * static_cast<size_t>(h), 205);
      if (magic == "P5") {
        pf.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
      } else {
        for (size_t i = 0; i < pixels.size(); ++i) {
          std::string t = nextToken();
          if (t.empty()) break;
          pixels[i] = static_cast<uint8_t>(std::clamp(std::stoi(t), 0, 255));
        }
      }

      nav_msgs::msg::OccupancyGrid grid;
      grid.header.stamp             = this->now();
      grid.header.frame_id          = map_frame_id_;
      grid.info.resolution          = static_cast<float>(resolution);
      grid.info.width               = static_cast<uint32_t>(w);
      grid.info.height              = static_cast<uint32_t>(h);
      grid.info.origin.position.x   = ox;
      grid.info.origin.position.y   = oy;
      grid.info.origin.orientation.w = 1.0;
      grid.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h), -1);

      for (int y = 0; y < h; ++y) {
        const int src_row = (h - 1 - y);
        for (int x = 0; x < w; ++x) {
          const double p_raw = static_cast<double>(pixels[static_cast<size_t>(src_row) * w + x]) / static_cast<double>(maxv);
          const double occ   = negate ? p_raw : (1.0 - p_raw);
          int8_t cell        = -1;
          if (occ > occ_thresh) cell = 100;
          else if (occ < free_thresh) cell = 0;
          grid.data[static_cast<size_t>(y) * w + x] = cell;
        }
      }
      if (rclcpp::ok() && grid_map_pub_) {
        grid_map_pub_->publish(grid);
      }
    }

    /**
     * @brief Look up current odom -> base_link transform without blocking
     * @param T_odom_base Output transform from base_link to odom frame
     * @return True if the transform is available, false otherwise
     */
    bool lookupOdomToBase(Eigen::Isometry3d& T_odom_base) {
      if (!tf_buffer_.canTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
        return false;
      }
      try {
        auto tf_msg = tf_buffer_.lookupTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero);
        T_odom_base = tf2::transformToEigen(tf_msg.transform);
        return true;
      } catch (const tf2::TransformException&) {
        return false;
      }
    }

    /**
     * @brief Apply an externally provided robot pose in the map frame to MapLocalizerCore
     * @param msg Incoming PoseWithCovarianceStamped in map frame
     * @param source Short label describing the pose source for logging
     */
    void applyExternalPose(const geometry_msgs::msg::PoseWithCovarianceStamped& msg, const std::string& source) {
      Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
      tf2::fromMsg(msg.pose.pose, T_map_base);

      Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
      if (!lookupOdomToBase(T_odom_base)) {
        RCLCPP_WARN(this->get_logger(), "[%s] odom->base_link TF unavailable; assuming identity odom", source.c_str());
      }
      core_.setInitialPose(T_map_base, T_odom_base);
      const Pose6D p = Pose6D::fromIsometry(T_map_base);
      RCLCPP_INFO(this->get_logger(), "[%s] Pose applied: (%.2f, %.2f, %.2f), yaw=%.1f deg",
                  source.c_str(), p.x, p.y, p.z, common_utils::rad_to_deg(p.yaw));
      publishTfTimer();
      publishStatus();
    }

    /**
     * @brief Convert incoming PointCloud2 into base_link frame and run throttled scan-to-map registration
     * @param msg Incoming live scan PointCloud2
     */
    void scanCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
      if (!core_.hasMap() || !core_.isInitialized()) return;

      const auto now_tp = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::mutex> lock(match_mtx_);
        const double min_period = 1.0 / std::max(0.2, match_rate_hz_);
        if (last_match_tp_.time_since_epoch().count() > 0 &&
            std::chrono::duration<double>(now_tp - last_match_tp_).count() < min_period) {
          return;
        }
        last_match_tp_ = now_tp;
      }

      Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
      if (!lookupOdomToBase(T_odom_base)) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "Waiting for TF %s -> %s",
                             odom_frame_id_.c_str(), base_frame_id_.c_str());
        return;
      }

      // Transform incoming cloud to base_link frame if needed (e.g. scan_matcher/out_points is in odom frame)
      const std::string src_frame = msg->header.frame_id.empty() ? base_frame_id_ : msg->header.frame_id;
      Eigen::Isometry3f T_base_src = Eigen::Isometry3f::Identity();
      if (src_frame != base_frame_id_) {
        if (!tf_buffer_.canTransform(base_frame_id_, src_frame, tf2::TimePointZero, tf2::durationFromSec(0.0))) {
          RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "Cannot transform scan from %s to %s",
                               src_frame.c_str(), base_frame_id_.c_str());
          return;
        }
        try {
          auto tf_msg = tf_buffer_.lookupTransform(base_frame_id_, src_frame, tf2::TimePointZero);
          T_base_src  = tf2::transformToEigen(tf_msg.transform).cast<float>();
        } catch (const tf2::TransformException&) {
          return;
        }
      }

      std::vector<Eigen::Vector3f> scan_base;
      const size_t n_total = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
      scan_base.reserve(n_total);
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      const bool need_tf = (src_frame != base_frame_id_);
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        Eigen::Vector3f pt(*ix, *iy, *iz);
        if (need_tf) pt = T_base_src * pt;
        scan_base.push_back(pt);
      }

      const MapMatchResult res = core_.update(scan_base, T_odom_base);
      {
        std::lock_guard<std::mutex> lock(status_mtx_);
        last_match_ = res;
      }

      if (res.attempted && !res.accepted) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "Scan-to-map rejected (%s): rmse=%.3f, inlier=%.1f%%, min_eig=%.1f",
                             res.reject_reason.c_str(), res.rmse, res.inlier_ratio * 100.0, res.min_eigenvalue);
      }
      publishStatus();
    }

    /**
     * @brief Periodically broadcast the map -> odom TF transform and localized PoseStamped
     */
    void publishTfTimer() {
      if (!rclcpp::ok() || !tf_broadcaster_) return;
      const rclcpp::Time stamp = this->now();

      const Eigen::Isometry3d T_map_odom = core_.getMapToOdom();
      geometry_msgs::msg::TransformStamped tf_msg;
      tf_msg.header.stamp    = stamp;
      tf_msg.header.frame_id = map_frame_id_;
      tf_msg.child_frame_id  = odom_frame_id_;
      tf_msg.transform       = tf2::eigenToTransform(T_map_odom).transform;
      tf_broadcaster_->sendTransform(tf_msg);

      if (core_.isInitialized() && localized_pose_pub_ && localized_pose_pub_->get_subscription_count() > 0) {
        Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
        lookupOdomToBase(T_odom_base);
        const Eigen::Isometry3d T_map_base = T_map_odom * T_odom_base;
        geometry_msgs::msg::PoseStamped pose_msg;
        pose_msg.header.stamp    = stamp;
        pose_msg.header.frame_id = map_frame_id_;
        pose_msg.pose            = tf2::toMsg(T_map_base);
        localized_pose_pub_->publish(pose_msg);
      }
    }

    /**
     * @brief Publish current localization status metrics as a JSON string
     */
    void publishStatus() {
      if (!rclcpp::ok() || !status_pub_) return;

      MapMatchResult lm;
      std::string map_p;
      size_t map_pts = 0;
      {
        std::lock_guard<std::mutex> lock(status_mtx_);
        lm      = last_match_;
        map_p   = loaded_map_pcd_path_;
        map_pts = loaded_map_points_;
      }

      const bool has_map = core_.hasMap();
      const bool inited  = core_.isInitialized();
      const Pose6D p6    = Pose6D::fromIsometry(core_.getMapToBase());

      std::ostringstream ss;
      ss << std::fixed << std::setprecision(4);
      ss << "{\"map_loaded\":" << (has_map ? "true" : "false")
         << ",\"initialized\":" << (inited ? "true" : "false")
         << ",\"map_path\":\"" << escapeJson(map_p) << "\""
         << ",\"map_points\":" << map_pts
         << ",\"attempted\":" << (lm.attempted ? "true" : "false")
         << ",\"accepted\":" << (lm.accepted ? "true" : "false")
         << ",\"degenerate\":" << (lm.degenerate ? "true" : "false")
         << ",\"rmse\":" << lm.rmse
         << ",\"inlier_ratio\":" << lm.inlier_ratio
         << ",\"num_inliers\":" << lm.num_inliers
         << ",\"total_eval_points\":" << lm.total_eval_points
         << ",\"min_eigenvalue\":" << lm.min_eigenvalue
         << ",\"solve_ms\":" << lm.solve_ms
         << ",\"reject_reason\":\"" << escapeJson(lm.reject_reason) << "\""
         << ",\"pose\":{\"x\":" << p6.x << ",\"y\":" << p6.y << ",\"z\":" << p6.z
         << ",\"roll\":" << p6.roll << ",\"pitch\":" << p6.pitch << ",\"yaw\":" << p6.yaw << "}}";

      std_msgs::msg::String msg;
      msg.data = ss.str();
      status_pub_->publish(msg);
    }
  };

} // namespace simple_localization

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(simple_localization::MapLocalizer)
