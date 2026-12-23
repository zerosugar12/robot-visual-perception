from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    local_python = Path(__file__).resolve().parents[2] / '.venv-vqa/bin/python'
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image'),
        DeclareLaunchArgument('image_size', default_value='1024', choices=['512', '1024']),
        DeclareLaunchArgument('model', default_value='HuggingFaceTB/SmolVLM-256M-Instruct'),
        Node(
            package='athomesim_vision', executable='vqa_node', output='screen',
            prefix=[str(local_python)] if local_python.exists() else None,
            remappings=[('image', LaunchConfiguration('image_topic'))],
            parameters=[{
                'model': LaunchConfiguration('model'),
                'image_size': LaunchConfiguration('image_size'),
            }],
        ),
    ])
