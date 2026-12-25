"""AthomeSim + Nav2 di apartment (tanpa argumen).

    ros2 launch navigation navigation.launch.py

Pose spawn (-2.5, -0.5, 0.0) sesuai AMCL initial_pose di config/navigation.yaml.
"""
import os
from shlex import quote
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.conditions import UnlessCondition
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    nav_pkg = get_package_share_directory('navigation')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('gazebo'), 'launch', 'gazebo.launch.py'
            ])
        ]),
        launch_arguments={'rviz': 'false', 'headless': LaunchConfiguration('headless')}.items(),
    )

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
    delayed_nav2 = TimerAction(period=5.0, actions=[nav2])

    rviz2 = Node(
        condition=UnlessCondition(LaunchConfiguration('headless')),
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
    ld.add_action(DeclareLaunchArgument('headless', default_value='false'))
    ld.add_action(gazebo)
    ld.add_action(delayed_nav2)
    ld.add_action(rviz2)
    return ld
