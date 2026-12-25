"""Start Nav2 for an already-running robot.

    ros2 launch navigation navigation.launch.py

Pose spawn (-2.5, -0.5, 0.0) sesuai AMCL initial_pose di config/navigation.yaml.
"""
import os
from shlex import quote
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    nav_pkg = get_package_share_directory('navigation')

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory("nav2_bringup"), 'launch', 'bringup_launch.py'
            ])
        ]),
        launch_arguments={
            "map": os.path.join(nav_pkg, 'map', 'apartment.yaml'),
            "params_file": os.path.join(nav_pkg, 'config', 'navigation.yaml'),
            "use_sim_time": 'true',
        }.items()
    )

    rviz2 = Node(
        condition=IfCondition(LaunchConfiguration('rviz')),
        package='rviz2',
        executable='rviz2',
        prefix=[quote(os.path.join(nav_pkg, 'scripts', 'rviz_shader_fix'))],
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(nav_pkg, 'rviz', 'navigation.rviz')],
        parameters=[{'use_sim_time': True}]
    )

    ld = LaunchDescription()
    ld.add_action(SetEnvironmentVariable(
        'RMW_IMPLEMENTATION',
        EnvironmentVariable('RMW_IMPLEMENTATION', default_value='rmw_cyclonedds_cpp')))
    ld.add_action(DeclareLaunchArgument('rviz', default_value='true'))
    ld.add_action(nav2)
    ld.add_action(rviz2)
    return ld
