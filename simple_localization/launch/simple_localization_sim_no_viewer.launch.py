import os
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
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


def launch_setup(context, *args, **kwargs):
    loc_share = get_package_share_directory('simple_localization')
    slam_share = get_package_share_directory('simple_slam')

    lio_param = ''
    try:
        nav_share = get_package_share_directory('mpc_navigation')
        cand = os.path.join(nav_share, 'config', 'slam3D', 'lio_odometry_param.yaml')
        if os.path.isfile(cand):
            lio_param = cand
    except PackageNotFoundError:
        pass
    if not lio_param:
        lio_param = os.path.join(slam_share, 'config', '3D_sim', 'lio_odometry_param.yaml')

    sm_param = os.path.join(slam_share, 'config', '3D_v1', 'scan_matcher_param.yaml')
    loc_cfg_dir = os.path.join(loc_share, 'config')

    robot_type = LaunchConfiguration('robot_type').perform(context).strip().lower()
    if robot_type not in ROBOT_T_LIDAR_IMU:
        robot_type = 'ugv'
    t_lidar_imu = ROBOT_T_LIDAR_IMU[robot_type]

    frontend = LaunchConfiguration('frontend').perform(context).strip().lower()
    if frontend not in ('lio', 'scan_matcher'):
        frontend = 'lio'

    raw_lidar_topic = LaunchConfiguration('raw_lidar_topic').perform(context)
    imu_topic = LaunchConfiguration('imu_topic').perform(context)
    map_path = LaunchConfiguration('map_path').perform(context)
    auto_init_at_origin = LaunchConfiguration('auto_init_at_origin').perform(context).strip().lower() in ('true', '1', 'yes')

    nodes = []
    if frontend == 'lio':
        nodes.append(
            ComposableNode(
                package='lio_odometry',
                plugin='simple_slam::LioOdometry',
                name='lio_odometry',
                parameters=[
                    lio_param,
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
        nodes.append(
            ComposableNode(
                package='scan_matcher',
                plugin='simple_slam::ScanMatcher',
                name='scan_matcher',
                parameters=[
                    sm_param,
                    {'use_sim_time': True},
                ],
                remappings=[
                    ('in_points', raw_lidar_topic),
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            )
        )

    nodes.extend([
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

    ros_distro = os.environ.get('ROS_DISTRO', '')
    events_cbg_bin = f'/opt/ros/{ros_distro}/lib/rclcpp_components/component_container_events_cbg'
    container_exec = 'component_container_events_cbg' if os.path.exists(events_cbg_bin) else 'component_container_mt'

    container = ComposableNodeContainer(
        name='simple_localization_container',
        namespace='',
        package='rclcpp_components',
        executable=container_exec,
        parameters=[{'use_sim_time': True}],
        composable_node_descriptions=nodes,
        output='screen',
    )

    return [
        SetEnvironmentVariable('OMP_WAIT_POLICY', 'PASSIVE'),
        SetEnvironmentVariable('GOMP_SPINCOUNT', '0'),
        SetParameter(name='use_sim_time', value=True),
        container,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_type',
            default_value='ugv',
            description='Simulated robot preset for T_lidar_imu: ugv, ackermann, quadruped, or drone.',
        ),
        DeclareLaunchArgument(
            'frontend',
            default_value='lio',
            description='simple_slam odometry frontend: lio (LiDAR+IMU) or scan_matcher (LiDAR only).',
        ),
        DeclareLaunchArgument('raw_lidar_topic', default_value='/sim/lidar/points'),
        DeclareLaunchArgument('imu_topic', default_value='/imu'),
        DeclareLaunchArgument('map_path', default_value=''),
        DeclareLaunchArgument('auto_init_at_origin', default_value='false'),
        OpaqueFunction(function=launch_setup),
    ])
