from launch import LaunchDescription

from launch_ros.actions import Node


def generate_launch_description():
    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    omni_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'omni_controller',
            '--controller-manager', '/controller_manager',
            '--controller-ros-args',
            '--remap /omni_controller/odom:=/odom',
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    twist_stamper = Node(
        package='twist_stamper',
        executable='twist_stamper',
        name='twist_stamper',
        remappings=[
            ('cmd_vel_in', '/cmd_vel'),
            ('cmd_vel_out', '/omni_controller/cmd_vel'),
        ],
        parameters=[{'use_sim_time': True, 'frame_id': 'base_footprint'}],
        output='screen',
    )

    return LaunchDescription([
        joint_state_broadcaster,
        omni_controller,
        twist_stamper,
    ])
