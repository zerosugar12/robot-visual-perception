"""AthomeSim + SLAM di apartment (tanpa argumen).

    ros2 launch athomesim_navigation slam.launch.py

Simpan peta hasil SLAM sebagai map/apartment.yaml agar dipakai navigation.launch.py:

    ros2 run nav2_map_server map_saver_cli -f <path-ke>/athomesim_navigation/map/apartment
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    nav_pkg = get_package_share_directory('athomesim_navigation')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('athomesim_gazebo'), 'launch', 'gazebo.launch.py'
            ])
        ])
    )

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory("slam_toolbox"), 'launch', 'online_async_launch.py'
            ])
        ]),
        launch_arguments={
            "params_file": os.path.join(nav_pkg, 'config', 'slam.yaml'),
            "use_sim_time": "true",
        }.items()
    )

    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(nav_pkg, 'rviz', 'navigation.rviz')],
        parameters=[{'use_sim_time': True}]
    )

    ld = LaunchDescription()
    ld.add_action(gazebo)
    ld.add_action(slam)
    ld.add_action(rviz2)
    return ld
