from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from vision.florence_inference import CONFIG, DEFAULTS


def generate_launch_description():
    args = {'image_topic': CONFIG['image_topic'], **DEFAULTS}
    return LaunchDescription([
        *(DeclareLaunchArgument(key, default_value=str(value)) for key, value in args.items()),
        Node(package='vision', executable='vision_node', output='screen',
             remappings=[('image', LaunchConfiguration('image_topic'))],
             parameters=[{key: LaunchConfiguration(key) for key in DEFAULTS}]),
    ])
