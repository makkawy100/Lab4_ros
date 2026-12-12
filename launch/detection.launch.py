"""Start the image publisher and the detection node together."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('face_detection')
    config_file = os.path.join(share, 'config', 'detection.yaml')
    default_video = os.path.join(share, 'videos', 'face.mp4')

    source = LaunchConfiguration('source')
    video_path = LaunchConfiguration('video_path')
    camera_index = LaunchConfiguration('camera_index')

    publisher = Node(
        package='face_detection',
        executable='image_publisher.py',
        name='image_publisher',
        output='screen',
        parameters=[config_file, {
            'source': source,
            'video_path': video_path,
            'camera_index': camera_index,
        }],
    )

    detector = Node(
        package='face_detection',
        executable='detection_node.py',
        name='detection_node',
        output='screen',
        parameters=[config_file],
    )

    return LaunchDescription([
        DeclareLaunchArgument('source', default_value='video',
                              description="'video' or 'camera'"),
        DeclareLaunchArgument('video_path', default_value=default_video,
                              description='video file to publish'),
        DeclareLaunchArgument('camera_index', default_value='0',
                              description='camera device index'),
        publisher,
        detector,
    ])
