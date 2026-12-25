"""AthomeSim + SLAM di apartment (tanpa argumen).

    ros2 launch navigation slam.launch.py

Simpan peta hasil SLAM sebagai map/apartment.yaml agar dipakai navigation.launch.py:

    ros2 run nav2_map_server map_saver_cli -f <path-ke>/navigation/map/apartment
"""
import os
from shlex import quote
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    nav_pkg = get_package_share_directory('navigation')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('gazebo'), 'launch', 'gazebo.launch.py'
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
            "slam_params_file": os.path.join(nav_pkg, 'config', 'slam.yaml'),
            "use_sim_time": "true",
        }.items()
    )

    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        prefix=[quote(os.path.join(get_package_share_directory('gazebo'), 'scripts', 'rviz_shader_fix'))],
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(nav_pkg, 'rviz', 'navigation.rviz')],
        parameters=[{'use_sim_time': True}]
    )

    ld = LaunchDescription()
    ld.add_action(SetEnvironmentVariable(
        'RMW_IMPLEMENTATION',
        EnvironmentVariable('RMW_IMPLEMENTATION', default_value='rmw_cyclonedds_cpp')))
    ld.add_action(gazebo)
    ld.add_action(slam)
    ld.add_action(rviz2)
    return ld
