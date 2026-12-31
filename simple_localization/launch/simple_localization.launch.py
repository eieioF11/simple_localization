import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    loc_share = get_package_share_directory('simple_localization')
    slam_share = get_package_share_directory('simple_slam')

    lio_param = os.path.join(slam_share, 'config', '3D', 'lio_odometry_param.yaml')
    map_loc_param = os.path.join(loc_share, 'config', 'map_localizer_param.yaml')
    init_est_param = os.path.join(loc_share, 'config', 'initial_pose_estimator_param.yaml')
    web_param = os.path.join(loc_share, 'config', 'web_viewer_param.yaml')

    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='false')
    map_path_arg = DeclareLaunchArgument('map_path', default_value='')
    web_port_arg = DeclareLaunchArgument('web_port', default_value='8082')
    web_host_arg = DeclareLaunchArgument('web_host', default_value='0.0.0.0')
    points_topic_arg = DeclareLaunchArgument('points_topic', default_value='/velodyne_points')
    imu_topic_arg = DeclareLaunchArgument('imu_topic', default_value='/witmotion/imu')

    container = ComposableNodeContainer(
        name='simple_localization_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(
                package='lio_odometry',
                plugin='simple_slam::LioOdometry',
                name='lio_odometry',
                parameters=[lio_param],
                remappings=[
                    ('in_points', LaunchConfiguration('points_topic')),
                    ('imu', LaunchConfiguration('imu_topic')),
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
            ComposableNode(
                package='map_localizer',
                plugin='simple_localization::MapLocalizer',
                name='map_localizer',
                parameters=[
                    map_loc_param,
                    {'map_localizer.map_path': LaunchConfiguration('map_path')},
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
            ComposableNode(
                package='initial_pose_estimator',
                plugin='simple_localization::InitialPoseEstimator',
                name='initial_pose_estimator',
                parameters=[init_est_param],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
            ComposableNode(
                package='simple_localization',
                plugin='simple_localization::WebViewer',
                name='web_viewer',
                parameters=[
                    web_param,
                    {
                        'web_viewer.host': LaunchConfiguration('web_host'),
                        'web_viewer.port': ParameterValue(LaunchConfiguration('web_port'), value_type=int),
                    },
                ],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
        ],
        output='screen',
    )

    return LaunchDescription([
        use_sim_time_arg,
        map_path_arg,
        web_port_arg,
        web_host_arg,
        points_topic_arg,
        imu_topic_arg,
        SetParameter(name='use_sim_time', value=ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)),
        container,
    ])
