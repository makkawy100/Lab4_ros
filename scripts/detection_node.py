#!/usr/bin/env python3
"""Detection node.

Subscribes to an image topic, runs OpenCV face detection on every frame and
publishes two outputs:

  /image_with_detection  sensor_msgs/Image   frame with the boxes drawn on it
  /raw_detection         BBoxArray           the boxes themselves, plus an
                                             estimated pose for each one
"""

import math
import os

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from face_detection.msg import BBox, BBoxArray


class DetectionNode(Node):
    """Detect faces on an image stream and publish the boxes."""

    def __init__(self):
        super().__init__('detection_node')

        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('annotated_topic', '/image_with_detection')
        self.declare_parameter('bbox_topic', '/raw_detection')
        self.declare_parameter('cascade_path', '')     # empty: bundled cascade
        self.declare_parameter('scale_factor', 1.2)
        self.declare_parameter("min_neighbors", 10)
        self.declare_parameter("min_size_px", 90)
        self.declare_parameter('equalize_histogram', True)
        # Monocular pose estimate (bonus). face_width is the assumed real
        # width of a face in metres and hfov_deg the camera horizontal field
        # of view, used to turn the box size into a distance.
        self.declare_parameter('estimate_pose', True)
        self.declare_parameter('face_width', 0.16)
        self.declare_parameter('hfov_deg', 62.0)

        image_topic = self.get_parameter('image_topic').value
        annotated_topic = self.get_parameter('annotated_topic').value
        bbox_topic = self.get_parameter('bbox_topic').value

        self.scale_factor = float(self.get_parameter('scale_factor').value)
        self.min_neighbors = int(self.get_parameter('min_neighbors').value)
        self.min_size = int(self.get_parameter('min_size_px').value)
        self.equalize = bool(self.get_parameter('equalize_histogram').value)
        self.estimate_pose = bool(self.get_parameter('estimate_pose').value)
        self.face_width = float(self.get_parameter('face_width').value)
        self.hfov = math.radians(float(self.get_parameter('hfov_deg').value))

        cascade_path = self.get_parameter('cascade_path').value
        if not cascade_path:
            cascade_path = os.path.join(
                get_package_share_directory('face_detection'),
                'models', 'haarcascade_frontalface_default.xml')
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError('could not load cascade from %s' % cascade_path)

        self.bridge = CvBridge()
        self.image_publisher = self.create_publisher(Image, annotated_topic, 10)
        self.compressed_publisher = self.create_publisher(
            CompressedImage, annotated_topic + '/compressed', 10)
        self.bbox_publisher = self.create_publisher(BBoxArray, bbox_topic, 10)
        self.subscription = self.create_subscription(
            Image, image_topic, self.image_callback, 1)

        self.frames = 0
        self.detections = 0
        self.get_logger().info(
            'detecting on %s, publishing %s and %s'
            % (image_topic, annotated_topic, bbox_topic))

    def image_callback(self, message):
        frame = self._imgmsg_to_bgr(message)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.equalize:
            gray = cv2.equalizeHist(gray)

        rectangles = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_size, self.min_size),
            flags=cv2.CASCADE_SCALE_IMAGE)

        height, width = frame.shape[:2]
        focal_px = (width / 2.0) / math.tan(self.hfov / 2.0)

        boxes = BBoxArray()
        for index, (x, y, w, h) in enumerate(rectangles):
            box = BBox()
            box.x = float(x)
            box.y = float(y)
            box.w = float(w)
            box.h = float(h)
            if self.estimate_pose:
                self.fill_pose(box, width, height, focal_px)
            boxes.boxes.append(box)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = 'face %d' % (index + 1)
            if self.estimate_pose:
                label += '  %.2f m' % box.pose.position.z
            self.draw_label(frame, label, x, y)

        self.bbox_publisher.publish(boxes)

        annotated = self._bgr_to_imgmsg(frame, message.header)
        self.image_publisher.publish(annotated)

        if self.compressed_publisher.get_subscription_count() > 0:
            ok, encoded = cv2.imencode(
                '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                compressed = CompressedImage()
                compressed.header = message.header
                compressed.format = 'jpeg'
                compressed.data.frombytes(encoded.tobytes())
                self.compressed_publisher.publish(compressed)

        self.frames += 1
        self.detections += len(boxes.boxes)
        self.get_logger().info(
            'frame %d: %d face(s)' % (self.frames, len(boxes.boxes)),
            throttle_duration_sec=5.0)

    def _imgmsg_to_bgr(self, message):
        """Convert a sensor_msgs/Image to a BGR OpenCV array."""
        if cv2.CV_8UC3 == 16:
            return self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        channels = max(1, message.step // max(message.width, 1))
        arr = np.frombuffer(message.data, dtype=np.uint8)
        if channels == 1:
            img = arr.reshape((message.height, message.width))
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = arr.reshape((message.height, message.width, channels)).copy()
        if message.encoding == 'rgb8':
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if message.encoding == 'rgba8':
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        if message.encoding == 'bgra8':
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def _bgr_to_imgmsg(self, frame, header):
        """Convert a BGR OpenCV array to a sensor_msgs/Image message."""
        if cv2.CV_8UC3 == 16:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            msg.header = header
            return msg
        msg = Image()
        msg.header = header
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = 'bgr8'
        msg.step = msg.width * 3
        msg.data.frombytes(np.ascontiguousarray(frame).tobytes())
        return msg

    @staticmethod
    def draw_label(frame, text, x, y):
        """Draw a label in a filled box above the detection, inside the frame."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.6, 2
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
        top = y - text_height - 10
        if top < 0:                      # no room above: draw inside the box
            top = y + 2
        cv2.rectangle(frame, (x, top), (x + text_width + 8, top + text_height + 10),
                      (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, text, (x + 4, top + text_height + 4), font, scale,
                    (0, 0, 0), thickness, cv2.LINE_AA)

    def fill_pose(self, box, image_width, image_height, focal_px):
        """Estimate the detection pose from its apparent size (pinhole model)."""
        centre_x = box.x + box.w / 2.0
        centre_y = box.y + box.h / 2.0
        depth = self.face_width * focal_px / max(box.w, 1.0)
        box.pose.position.x = (centre_x - image_width / 2.0) * depth / focal_px
        box.pose.position.y = (centre_y - image_height / 2.0) * depth / focal_px
        box.pose.position.z = depth
        box.pose.orientation.w = 1.0

    def destroy_node(self):
        self.get_logger().info(
            'processed %d frame(s), %d detection(s)'
            % (self.frames, self.detections))
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print('detection_node: %s' % error)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
