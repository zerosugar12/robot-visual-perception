"""Conversion helpers for ROS camera images."""

from PIL import Image


def to_rgb(msg):
    """Return a PIL RGB image from an rgb8 or bgr8 sensor_msgs/Image message."""
    mode = {'rgb8': 'RGB', 'bgr8': 'BGR'}.get(msg.encoding)
    if not mode:
        raise ValueError(f'Unsupported camera encoding: {msg.encoding}')
    return Image.frombytes('RGB', (msg.width, msg.height), msg.data.tobytes(),
                           'raw', mode, msg.step, 1)
