import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription

from launch_ros.actions import Node


def generate_launch_description():
    parameter_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[
            {
                'config_file': os.path.join(
                    get_package_share_directory('athomesim_gazebo'),
                    'config',
                    'bridge.yaml',
                ),
                'use_sim_time': True,
            }
        ],
        output='screen',
    )

    return LaunchDescription([
        parameter_bridge,
    ])
