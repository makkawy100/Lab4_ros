# Lab 4: Face Detection (`face_detection`)

ROS 2 Humble package that publishes frames on `/image_raw`, detects faces with OpenCV, and publishes `/image_with_detection` (`/image_with_detection/compressed`) and `/raw_detection` (`face_detection/BBoxArray`).

## Team Members
- Asser Maged - 9478
- Osama Mohammed - 9686
- Youssef Mahmoud - 9385

## 1. Clone & Build

```bash
sudo apt install -y ros-humble-cv-bridge python3-opencv
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/makkawy100/Lab4_ros.git face_detection
cd ~/ros2_ws && colcon build --packages-select face_detection && source install/setup.bash
```

## 2. Run

**Video (default):**
```bash
pkill -f '[d]etection\.launch\.py|[i]mage_publisher\.py|[d]etection_node\.py' || true
source ~/ros2_ws/install/setup.bash
ros2 launch face_detection detection.launch.py
```

**Webcam:**
```bash
pkill -f '[d]etection\.launch\.py|[i]mage_publisher\.py|[d]etection_node\.py' || true
source ~/ros2_ws/install/setup.bash
ros2 launch face_detection detection.launch.py source:=camera camera_index:=0
```

## 3. View Output (Terminal 2)

```bash
source ~/ros2_ws/install/setup.bash
ros2 topic echo /raw_detection --once && ros2 run rqt_image_view rqt_image_view /image_with_detection/compressed
```

![detection result in rqt_image_view](screenshots/rqt_image_view.png)
