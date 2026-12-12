# Axis-aligned bounding box of a single detection, in pixel coordinates of the
# frame the detection was made on. (x, y) is the top-left corner, w and h are
# the box width and height.
float64 x
float64 y
float64 w
float64 h

# Bonus: estimated pose of the detection in the camera optical frame.
# Position is a monocular distance estimate from the apparent box size
# (see detection_node.py, parameter face_width); orientation is the identity
# for a frontal detection.
geometry_msgs/Pose pose
