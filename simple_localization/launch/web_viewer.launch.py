import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    loc_share = get_package_share_directory('simple_localization')
    web_param = os.path.join(loc_share, 'config', 'web_viewer_param.yaml')

    web_port_arg = DeclareLaunchArgument('web_port', default_value='8082')
    web_host_arg = DeclareLaunchArgument('web_host', default_value='0.0.0.0')

    viewer = Node(
        package='simple_localization',
        executable='web_viewer',
        name='web_viewer',
        parameters=[
            web_param,
            {
                'web_viewer.host': LaunchConfiguration('web_host'),
                'web_viewer.port': ParameterValue(LaunchConfiguration('web_port'), value_type=int),
            },
        ],
        output='screen',
    )

    return LaunchDescription([
        web_port_arg,
        web_host_arg,
        viewer,
    ])
