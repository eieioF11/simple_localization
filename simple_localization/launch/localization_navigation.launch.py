import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode


def _as_bool(value: str) -> bool:
    return value.strip().lower() in ('true', '1', 'yes')


def launch_setup(context, *args, **kwargs):
    loc_share = get_package_share_directory('simple_localization')
    slam_share = get_package_share_directory('simple_slam')
    nav_share = get_package_share_directory('mpc_navigation')

    use_sim_time = _as_bool(LaunchConfiguration('use_sim_time').perform(context))
    frontend = LaunchConfiguration('frontend').perform(context).strip().lower()
    if frontend not in ('lio', 'scan_matcher'):
        frontend = 'lio'

    map_path = LaunchConfiguration('map_path').perform(context)
    auto_init_at_origin = _as_bool(LaunchConfiguration('auto_init_at_origin').perform(context))
    points_topic = LaunchConfiguration('points_topic').perform(context)
    imu_topic = LaunchConfiguration('imu_topic').perform(context)
    lio_param_override = LaunchConfiguration('lio_param_file').perform(context).strip()
    sm_param_override = LaunchConfiguration('scan_matcher_param_file').perform(context).strip()

    robot_type = LaunchConfiguration('robot_type').perform(context).strip().lower()
    planner_type = LaunchConfiguration('planner_type').perform(context)
    planar_mode = LaunchConfiguration('planar_mode').perform(context)

    launch_nav = _as_bool(LaunchConfiguration('launch_nav').perform(context))
    launch_loc_web = _as_bool(LaunchConfiguration('launch_loc_web').perform(context))
    launch_nav_web = _as_bool(LaunchConfiguration('launch_nav_web').perform(context))
    loc_web_port = int(LaunchConfiguration('loc_web_port').perform(context))
    nav_web_port = LaunchConfiguration('nav_web_port').perform(context)
    web_host = LaunchConfiguration('web_host').perform(context)
    rosbag_dir = LaunchConfiguration('rosbag_dir').perform(context)
    data_log_dir = LaunchConfiguration('data_log_dir').perform(context)

    loc_cfg_dir = os.path.join(loc_share, 'config')
    lio_param = lio_param_override or os.path.join(slam_share, 'config', '3D', 'lio_odometry_param.yaml')
    sm_param = sm_param_override or os.path.join(slam_share, 'config', '3D_v1', 'scan_matcher_param.yaml')
    map_loc_param = os.path.join(loc_cfg_dir, 'map_localizer_param.yaml')
    init_est_param = os.path.join(loc_cfg_dir, 'initial_pose_estimator_param.yaml')
    loc_web_param = os.path.join(loc_cfg_dir, 'web_viewer_param.yaml')

    # 1. simple_slam odometry frontend + simple_localization container
    loc_nodes = []
    if frontend == 'lio':
        loc_nodes.append(
            ComposableNode(
                package='lio_odometry',
                plugin='simple_slam::LioOdometry',
                name='lio_odometry',
                parameters=[
                    lio_param,
                    {'use_sim_time': use_sim_time},
                ],
                remappings=[
                    ('in_points', points_topic),
                    ('imu', imu_topic),
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            )
        )
    else:
        loc_nodes.append(
            ComposableNode(
                package='scan_matcher',
                plugin='simple_slam::ScanMatcher',
                name='scan_matcher',
                parameters=[
                    sm_param,
                    {'use_sim_time': use_sim_time},
                ],
                remappings=[
                    ('in_points', points_topic),
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            )
        )

    loc_nodes.extend([
        ComposableNode(
            package='map_localizer',
            plugin='simple_localization::MapLocalizer',
            name='map_localizer',
            parameters=[
                map_loc_param,
                {
                    'use_sim_time': use_sim_time,
                    'map_localizer.map_path': map_path,
                    'map_localizer.auto_init_at_origin': auto_init_at_origin,
                },
            ],
            extra_arguments=[{'use_intra_process_comms': True}],
        ),
        ComposableNode(
            package='initial_pose_estimator',
            plugin='simple_localization::InitialPoseEstimator',
            name='initial_pose_estimator',
            parameters=[
                init_est_param,
                {'use_sim_time': use_sim_time},
            ],
            extra_arguments=[{'use_intra_process_comms': True}],
        ),
    ])

    if launch_loc_web:
        loc_nodes.append(
            ComposableNode(
                package='simple_localization',
                plugin='simple_localization::WebViewer',
                name='simple_localization_web_viewer',
                parameters=[
                    loc_web_param,
                    {
                        'use_sim_time': use_sim_time,
                        'web_viewer.host': web_host,
                        'web_viewer.port': loc_web_port,
                        'web_viewer.config_dir': loc_cfg_dir,
                        'web_viewer.default_rosbag_dir': rosbag_dir,
                    },
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            )
        )

    ros_distro = os.environ.get('ROS_DISTRO', '')
    events_cbg_bin = f'/opt/ros/{ros_distro}/lib/rclcpp_components/component_container_events_cbg'
    container_exec = 'component_container_events_cbg' if os.path.exists(events_cbg_bin) else 'component_container_mt'

    loc_container = ComposableNodeContainer(
        name='simple_localization_container',
        namespace='',
        package='rclcpp_components',
        executable=container_exec,
        parameters=[{'use_sim_time': use_sim_time}],
        composable_node_descriptions=loc_nodes,
        output='screen',
    )

    actions = [
        SetEnvironmentVariable('OMP_WAIT_POLICY', 'PASSIVE'),
        SetEnvironmentVariable('GOMP_SPINCOUNT', '0'),
        SetParameter(name='use_sim_time', value=use_sim_time),
        loc_container,
    ]

    # 2. mpc_navigation 3D Navigation stack consuming localization outputs
    #    (TF map->odom->base_link, /scan_matcher/out_points, /map_builder/global_map)
    if launch_nav:
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav_share, 'launch', 'mpc_3d.launch.py')),
                launch_arguments={
                    'use_sim_time': 'true' if use_sim_time else 'false',
                    'robot_type': robot_type,
                    'planner_type': planner_type,
                    'planar_mode': planar_mode,
                    'pointcloud_topic': '/scan_matcher/out_points',
                    'map_pointcloud_topic': '/map_builder/global_map',
                    'global_pointcloud_topic': '/scan_matcher/out_points',
                    'launch_web': 'true' if launch_nav_web else 'false',
                    'web_port': nav_web_port,
                    'web_host': web_host,
                    'rosbag_dir': rosbag_dir,
                    'data_log_dir': data_log_dir,
                }.items(),
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation /clock time.',
        ),
        DeclareLaunchArgument(
            'frontend',
            default_value='lio',
            description='simple_slam odometry frontend: lio (LiDAR+IMU) or scan_matcher (LiDAR only).',
        ),
        DeclareLaunchArgument(
            'map_path',
            default_value='',
            description='Path to prior .pcd file or map directory (empty selects map from WebViewer).',
        ),
        DeclareLaunchArgument(
            'auto_init_at_origin',
            default_value='false',
            description='Automatically initialize localization at origin instead of waiting for PF initial pose.',
        ),
        DeclareLaunchArgument(
            'points_topic',
            default_value='/velodyne_points',
            description='Raw 3D LiDAR PointCloud2 input topic for simple_slam frontend.',
        ),
        DeclareLaunchArgument(
            'imu_topic',
            default_value='/witmotion/imu',
            description='IMU topic used when frontend:=lio.',
        ),
        DeclareLaunchArgument(
            'lio_param_file',
            default_value='',
            description='Optional custom lio_odometry YAML path (empty uses simple_slam default).',
        ),
        DeclareLaunchArgument(
            'scan_matcher_param_file',
            default_value='',
            description='Optional custom scan_matcher YAML path (empty uses simple_slam default).',
        ),
        DeclareLaunchArgument(
            'robot_type',
            default_value='ugv',
            description='mpc_navigation robot preset: ugv, ackermann, quadruped, or drone.',
        ),
        DeclareLaunchArgument(
            'planner_type',
            default_value='',
            description='MPC planner override (ilqr or mppi). Empty uses YAML setting.',
        ),
        DeclareLaunchArgument(
            'planar_mode',
            default_value='false',
            description='Enable planar 2D obstacle mode in mpc_navigation.',
        ),
        DeclareLaunchArgument(
            'launch_nav',
            default_value='true',
            description='Also launch mpc_navigation (mpc_3d.launch.py).',
        ),
        DeclareLaunchArgument(
            'launch_loc_web',
            default_value='true',
            description='Launch simple_localization Web Viewer (default port 8082).',
        ),
        DeclareLaunchArgument(
            'launch_nav_web',
            default_value='true',
            description='Launch mpc_navigation Web Viewer (default port 8081).',
        ),
        DeclareLaunchArgument('loc_web_port', default_value='8082'),
        DeclareLaunchArgument('nav_web_port', default_value='8081'),
        DeclareLaunchArgument('web_host', default_value='0.0.0.0'),
        DeclareLaunchArgument('rosbag_dir', default_value='~/rosbag'),
        DeclareLaunchArgument('data_log_dir', default_value=''),
        OpaqueFunction(function=launch_setup),
    ])
