import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode


# LiDAR frame -> IMU frame extrinsics [x, y, z, qx, qy, qz, qw] matching mpc_navigation/launch/sim_3d.launch.py
ROBOT_T_LIDAR_IMU = {
    'ugv':       [-0.08, 0.0, -0.19, 0.0, 0.0, 0.0, 1.0],
    'quadruped': [-0.06, 0.0, -0.13, 0.0, 0.0, 0.0, 1.0],
    'drone':     [0.0,   0.0, -0.075, 0.0, 0.0, 0.0, 1.0],
    'ackermann': [0.0,   0.0, -0.20, 0.0, 0.0, 0.0, 1.0],
}


def _as_bool(value: str) -> bool:
    return value.strip().lower() in ('true', '1', 'yes')


def launch_setup(context, *args, **kwargs):
    loc_share = get_package_share_directory('simple_localization')
    slam_share = get_package_share_directory('simple_slam')
    nav_share = get_package_share_directory('mpc_navigation')

    loc_cfg_dir = os.path.join(loc_share, 'config')
    sim_slam_cfg_dir = os.path.join(nav_share, 'config', 'slam3D')

    robot_type = LaunchConfiguration('robot_type').perform(context).strip().lower()
    if robot_type not in ROBOT_T_LIDAR_IMU:
        robot_type = 'ugv'
    t_lidar_imu = ROBOT_T_LIDAR_IMU[robot_type]

    frontend = LaunchConfiguration('frontend').perform(context).strip().lower()
    if frontend not in ('lio', 'scan_matcher'):
        frontend = 'lio'

    map_path = LaunchConfiguration('map_path').perform(context)
    auto_init_at_origin = _as_bool(LaunchConfiguration('auto_init_at_origin').perform(context))
    planner_type = LaunchConfiguration('planner_type').perform(context)
    headless = LaunchConfiguration('headless').perform(context)
    use_nvidia_gpu = LaunchConfiguration('use_nvidia_gpu').perform(context)
    launch_nav = _as_bool(LaunchConfiguration('launch_nav').perform(context))
    launch_loc_web = _as_bool(LaunchConfiguration('launch_loc_web').perform(context))
    launch_nav_web = _as_bool(LaunchConfiguration('launch_nav_web').perform(context))
    loc_web_port = int(LaunchConfiguration('loc_web_port').perform(context))
    nav_web_port = LaunchConfiguration('nav_web_port').perform(context)
    web_host = LaunchConfiguration('web_host').perform(context)
    raw_lidar_topic = LaunchConfiguration('raw_lidar_topic').perform(context)
    imu_topic = LaunchConfiguration('imu_topic').perform(context)

    # 1. Gazebo 3D Simulation (GT TF & SDF static map disabled; Localization provides map->odom->base_link TF & map)
    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav_share, 'launch', 'sim_3d.launch.py')),
        launch_arguments={
            'robot_type': robot_type,
            'headless': headless,
            'use_nvidia_gpu': use_nvidia_gpu,
            'publish_gt_tf': 'false',
            'publish_sim_map': 'false',
            'launch_nav': 'false',
            'launch_web': 'false',
            'lidar_topic': raw_lidar_topic,
            'map_pointcloud_topic': '',
        }.items(),
    )

    # 2. simple_slam odometry frontend + simple_localization container
    loc_nodes = []
    if frontend == 'lio':
        loc_nodes.append(
            ComposableNode(
                package='lio_odometry',
                plugin='simple_slam::LioOdometry',
                name='lio_odometry',
                parameters=[
                    os.path.join(sim_slam_cfg_dir, 'lio_odometry_param.yaml'),
                    {
                        'use_sim_time': True,
                        'lio.T_lidar_imu': t_lidar_imu,
                    },
                ],
                remappings=[
                    ('in_points', raw_lidar_topic),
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
                    os.path.join(slam_share, 'config', '3D_v1', 'scan_matcher_param.yaml'),
                    {'use_sim_time': True},
                ],
                remappings=[
                    ('in_points', raw_lidar_topic),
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
                os.path.join(loc_cfg_dir, 'map_localizer_param.yaml'),
                {
                    'use_sim_time': True,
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
                os.path.join(loc_cfg_dir, 'initial_pose_estimator_param.yaml'),
                {'use_sim_time': True},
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
                    os.path.join(loc_cfg_dir, 'web_viewer_param.yaml'),
                    {
                        'use_sim_time': True,
                        'web_viewer.host': web_host,
                        'web_viewer.port': loc_web_port,
                        'web_viewer.config_dir': loc_cfg_dir,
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
        parameters=[{'use_sim_time': True}],
        composable_node_descriptions=loc_nodes,
        output='screen',
    )

    actions = [
        SetEnvironmentVariable('OMP_WAIT_POLICY', 'PASSIVE'),
        SetEnvironmentVariable('GOMP_SPINCOUNT', '0'),
        SetParameter(name='use_sim_time', value=True),
        sim_launch,
        loc_container,
    ]

    # 3. mpc_navigation 3D Navigation stack consuming localization outputs
    if launch_nav:
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav_share, 'launch', 'mpc_3d.launch.py')),
                launch_arguments={
                    'use_sim_time': 'true',
                    'robot_type': robot_type,
                    'planner_type': planner_type,
                    'pointcloud_topic': '/scan_matcher/out_points',
                    'map_pointcloud_topic': '/map_builder/global_map',
                    'global_pointcloud_topic': '/scan_matcher/out_points',
                    'launch_web': 'true' if launch_nav_web else 'false',
                    'web_port': nav_web_port,
                    'web_host': web_host,
                }.items(),
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_type',
            default_value='ugv',
            description='Robot to simulate: ugv, ackermann, quadruped, or drone.',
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
            'planner_type',
            default_value='',
            description='MPC planner override (ilqr or mppi). Empty uses YAML setting.',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo server-only (-s --headless-rendering) without GUI.',
        ),
        DeclareLaunchArgument(
            'use_nvidia_gpu',
            default_value='auto',
            description='Offload Gazebo rendering & gpu_lidar to discrete NVIDIA GPU (auto, true, or false).',
        ),
        DeclareLaunchArgument(
            'launch_nav',
            default_value='true',
            description='Also launch mpc_3d navigation stack.',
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
        DeclareLaunchArgument('raw_lidar_topic', default_value='/sim/lidar/points'),
        DeclareLaunchArgument('imu_topic', default_value='/imu'),
        OpaqueFunction(function=launch_setup),
    ])
