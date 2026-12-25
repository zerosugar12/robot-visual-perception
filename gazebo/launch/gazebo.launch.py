import os
from shlex import quote

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    AndSubstitution, Command, EnvironmentVariable, IfElseSubstitution, LaunchConfiguration,
    NotSubstitution, PathJoinSubstitution,
)

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue

SPAWN_X = '-2.5'
SPAWN_Y = '-0.5'
SPAWN_Z = '0.0'
SPAWN_YAW = '0.0'


def generate_launch_description():
    gazebo_pkg = get_package_share_directory('gazebo')
    desc_pkg = get_package_share_directory('description')
    nav_pkg = get_package_share_directory('navigation')
    demo = LaunchConfiguration('demo')
    show_rviz = LaunchConfiguration('rviz')

    controllers_file = os.path.join(gazebo_pkg, 'config', 'controllers.yaml')
    xacro_file = os.path.join(desc_pkg, 'urdf', 'athomesim_robot.urdf.xacro')

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file, ' controllers_file:=', controllers_file,
                 ' evaluation_camera:=', LaunchConfiguration('evaluation_camera')]),
        value_type=str,
    )

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py',
            ]),
        ]),
        launch_arguments={
            'gz_args': [os.path.join(desc_pkg, 'worlds', 'apartment.sdf'), ' -r',
                        IfElseSubstitution(LaunchConfiguration('headless'),
                                           if_value=' -s --headless-rendering', else_value='')],
        }.items(),
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'athomesim',
            '-x', SPAWN_X,
            '-y', SPAWN_Y,
            '-z', SPAWN_Z,
            '-Y', SPAWN_YAW,
        ],
        output='screen',
    )

    bridge = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(gazebo_pkg, 'launch', 'bridge.launch.py'),
        ]),
    )

    controllers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(gazebo_pkg, 'launch', 'controllers.launch.py'),
        ]),
    )

    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        prefix=[quote(os.path.join(nav_pkg, 'scripts', 'rviz_shader_fix'))],
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(gazebo_pkg, 'rviz', 'odom.rviz')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(AndSubstitution(NotSubstitution(demo), show_rviz)),
    )

    nav2 = TimerAction(
        period=5.0,
        condition=IfCondition(demo),
        actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav_pkg, 'launch', 'navigation.launch.py')),
            launch_arguments={'rviz': show_rviz}.items())],
    )
    vision = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('vision'), 'launch', 'vision.launch.py'])),
        condition=IfCondition(demo),
    )

    # Use NVIDIA EGL when available.
    egl_env = []
    nvidia_egl = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
    if (not os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES')
            and os.path.exists('/dev/nvidia0') and os.path.isfile(nvidia_egl)):
        egl_env.append(SetEnvironmentVariable(
            name='__EGL_VENDOR_LIBRARY_FILENAMES', value=nvidia_egl))

    return LaunchDescription([
        SetEnvironmentVariable(
            'RMW_IMPLEMENTATION',
            EnvironmentVariable('RMW_IMPLEMENTATION', default_value='rmw_cyclonedds_cpp')),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('demo', default_value='true',
                              description='Start Nav2 and Florence-2 with the simulator'),
        DeclareLaunchArgument('evaluation_camera', default_value='false',
                              description='Publish ground-truth boxes'),
        DeclareLaunchArgument('show_camera', default_value=IfElseSubstitution(
            LaunchConfiguration('headless'), if_value='false', else_value='true'),
            description='Show the Robot POV window'),
        DeclareLaunchArgument('rviz', default_value=IfElseSubstitution(
            LaunchConfiguration('headless'), if_value='false', else_value='true'),
            description='Show navigation or odometry in RViz'),
        *egl_env,
        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=[
                gazebo_pkg,
                os.pathsep,
                os.path.join(desc_pkg, 'worlds'),
            ],
        ),
        node_robot_state_publisher,
        gazebo,
        spawn_robot,
        bridge,
        Node(package='gazebo', executable='camera_view',
             condition=IfCondition(LaunchConfiguration('show_camera'))),
        controllers,
        rviz2,
        nav2,
        vision,
    ])
