#!/usr/bin/env python3
"""Image publisher node.

Reads frames from a video file or from a camera and publishes them as
sensor_msgs/Image messages, by default on /image_raw.
"""

import os
import threading

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class ImagePublisher(Node):
    """Publish the frames of a video file or a camera as an image topic."""

    def __init__(self):
        super().__init__('image_publisher')

        self.declare_parameter('source', 'video')          # 'video' or 'camera'
        self.declare_parameter('video_path', '')           # empty: bundled sample clip
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('fps', 0.0)
        self.declare_parameter('max_width', 640)
        self.declare_parameter('loop', True)
        self.declare_parameter('frame_id', 'camera')
        self.declare_parameter('topic', '/image_raw')

        self.source = self.get_parameter('source').value
        self.fps = float(self.get_parameter('fps').value)
        self.max_width = int(self.get_parameter('max_width').value)
        self.loop = bool(self.get_parameter('loop').value)
        self.frame_id = self.get_parameter('frame_id').value
        topic = self.get_parameter('topic').value

        self.capture = self._open_capture()
        if self.capture is None:
            raise RuntimeError('could not open the video source')

        if self.fps <= 0.0:
            src_fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            if 1.0 <= src_fps <= 120.0:
                self.fps = src_fps
            else:
                self.fps = 30.0 if self.source == 'camera' else 15.0

        self._lock = threading.Lock()
        self._latest_frame = None
        self._frame_seq = 0
        self._last_pub_seq = 0
        self._stop_event = threading.Event()
        self._reader_thread = None
        if self.source == 'camera':
            self._reader_thread = threading.Thread(
                target=self._camera_loop, daemon=True)
            self._reader_thread.start()

        self.bridge = CvBridge()
        # Reliable QoS with depth 10 so FastDDS doesn't evict fragments before BEST_EFFORT readers finish.
        self.publisher = self.create_publisher(Image, topic, 10)

        period = 1.0 / self.fps
        self.timer = self.create_timer(period, self.publish_frame)
        self.frames_sent = 0
        self.get_logger().info(
            'publishing %s frames to %s at %.1f Hz'
            % (self.source, topic, self.fps))

    def _open_capture(self):
        """Open the configured video source and return the capture object."""
        if self.source == 'camera':
            index = int(self.get_parameter('camera_index').value)
            capture = cv2.VideoCapture(index)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            description = 'camera %d' % index
        else:
            path = self.get_parameter('video_path').value
            if not path:
                path = os.path.join(
                    get_package_share_directory('face_detection'),
                    'videos', 'face.mp4')
            if not os.path.isfile(path):
                self.get_logger().error('video file not found: %s' % path)
                return None
            capture = cv2.VideoCapture(path)
            description = path

        if not capture.isOpened():
            self.get_logger().error('failed to open %s' % description)
            return None

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(
            'opened %s (%dx%d)' % (description, width, height))
        return capture

    def _camera_loop(self):
        """Continuously grab the newest camera frame to avoid V4L2 buffer lag."""
        while not self._stop_event.is_set():
            ok, frame = self.capture.read()
            if not ok:
                continue
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1

    def publish_frame(self):
        if self.source == 'camera':
            with self._lock:
                if self._latest_frame is None or self._frame_seq == self._last_pub_seq:
                    return
                frame = self._latest_frame.copy()
                self._last_pub_seq = self._frame_seq
        else:
            ok, frame = self.capture.read()
            if not ok:
                if self.loop:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.capture.read()
                if not ok:
                    self.get_logger().info('end of stream, stopping publisher')
                    self.timer.cancel()
                    return

        if self.max_width > 0 and frame.shape[1] > self.max_width:
            scale = self.max_width / float(frame.shape[1])
            new_height = max(1, int(round(frame.shape[0] * scale)))
            frame = cv2.resize(
                frame, (self.max_width, new_height), interpolation=cv2.INTER_AREA)

        if cv2.CV_8UC3 == 16:
            message = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        else:
            message = Image()
            message.height, message.width = frame.shape[:2]
            message.encoding = 'bgr8'
            message.step = message.width * 3
            message.data.frombytes(np.ascontiguousarray(frame).tobytes())
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame_id
        self.publisher.publish(message)
        self.frames_sent += 1

    def destroy_node(self):
        if hasattr(self, '_stop_event'):
            self._stop_event.set()
        if getattr(self, '_reader_thread', None) is not None:
            self._reader_thread.join(timeout=1.0)
        if getattr(self, 'capture', None) is not None:
            self.capture.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ImagePublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print('image_publisher: %s' % error)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
