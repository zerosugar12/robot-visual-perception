from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from vision.florence_inference import CONFIG, DEFAULTS


def generate_launch_description():
    args = {'image_topic': CONFIG['image_topic'], 'show_camera': 'false', **DEFAULTS}
    return LaunchDescription([
        *(DeclareLaunchArgument(key, default_value=str(value)) for key, value in args.items()),
        Node(package='vision', executable='vision_node', output='screen',
             remappings=[('image', LaunchConfiguration('image_topic'))],
             parameters=[{key: LaunchConfiguration(key) for key in DEFAULTS},
                         {'show_camera': ParameterValue(LaunchConfiguration('show_camera'),
                                                        value_type=bool)}]),
    ])
