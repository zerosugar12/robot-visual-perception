from pathlib import Path

from launch_ros.actions import Node

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def include(package, name, **args):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', name])
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=args.items())


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable(
            'RMW_IMPLEMENTATION',
            EnvironmentVariable('RMW_IMPLEMENTATION', default_value='rmw_cyclonedds_cpp')),
        DeclareLaunchArgument('headless', default_value='false'),
        include('navigation', 'navigation.launch.py',
                headless=LaunchConfiguration('headless')),
        DeclareLaunchArgument('object_db', default_value=str(
            Path.home() / '.local/share/robot-visual-perception/objects.sqlite3')),
        Node(package='semantic_mapping', executable='object_map', output='screen',
             parameters=[{'database': LaunchConfiguration('object_db')}]),
        include('vision', 'vision.launch.py'),
    ])
