from vision.detector import CONFIG, DEFAULTS

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def include(package, name, **args):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', name])
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=args.items())


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('yolo_weights', default_value=DEFAULTS['yolo_weights']),
        include('navigation', 'navigation.launch.py',
                headless=LaunchConfiguration('headless')),
        include('vision', 'vision.launch.py', image_size=str(CONFIG['search_image_size']),
                yolo_weights=LaunchConfiguration('yolo_weights')),
    ])
