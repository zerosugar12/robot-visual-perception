from vision.detector import CONFIG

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
        include('vision', 'vision.launch.py', image_size=str(CONFIG['search_image_size'])),
    ])
