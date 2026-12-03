from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # 默认参数文件放在 share/outdoor_coverage_planner/config 下
    default_params = os.path.join(
        get_package_share_directory('outdoor_coverage_planner'),
        'config', 'planner_params.yaml')

    params_file = LaunchConfiguration('params_file')
    data_dir = LaunchConfiguration('data_dir')
    output_dir = LaunchConfiguration('output_dir')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='ROS 2 参数文件路径'),
        DeclareLaunchArgument(
            'data_dir', default_value='/home/qin/akeman_path/清洁机器人路径规划资料',
            description='资料目录'),
        DeclareLaunchArgument(
            'output_dir', default_value='/home/qin/akeman_path/output',
            description='输出目录'),
        Node(
            package='outdoor_coverage_planner',
            executable='coverage_planner_node',
            name='outdoor_coverage_planner',
            output='screen',
            parameters=[
                params_file,
                {'data_dir': data_dir, 'output_dir': output_dir},
            ],
        ),
    ])
