#!/usr/bin/env python3
"""Capture RGB-D frames and visible-2D ground-truth boxes from Gazebo."""
import argparse
import json
import math
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image as RosImage
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection2DArray

OBJECT_META = {
    "coke_can": {"label": "can", "color": "red"},
    "blue_can": {"label": "can", "color": "blue"},
    "water_bottle": {"label": "bottle", "color": "clear"},
    "green_apple": {"label": "apple", "color": "green"},
    "yellow_mug": {"label": "mug", "color": "yellow"},
    "tv_remote": {"label": "remote control", "color": "black"},
    "purple_book": {"label": "book", "color": "purple"},
    "tissue_box": {"label": "tissue box", "color": "orange"},
}


def parse_world(path):
    root = ET.parse(path).getroot()
    objects = {}
    for model in root.iter("model"):
        name = model.get("name")
        label = None
        for plugin in model.findall("plugin"):
            if plugin.get("filename") == "gz-sim-label-system":
                label = int(plugin.findtext("label"))
        if label is None:
            continue
        pose = [float(v) for v in model.findtext("pose", "0 0 0 0 0 0").split()]
        objects[label] = {
            "object": name,
            "label": OBJECT_META.get(name, {}).get("label", name.replace("_", " ")),
            "position": pose[:3],
            "pose_rpy": pose[3:],
        }
    return objects


def stamp_seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def matrix_from_xyzw_xyz(rotation, translation):
    x, y, z, w = rotation
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = translation
    return m


def pose_matrix(x, y, z, yaw):
    m = np.eye(4)
    m[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    m[:3, 3] = [x, y, z]
    return m


class Capture(Node):
    def __init__(self):
        super().__init__("grounding_dataset_capture")
        self.rgb = self.depth = self.info = self.gt = None
        self.recv = {}
        self.create_subscription(RosImage, "/camera/image", lambda m: self._set("rgb", m), qos_profile_sensor_data)
        self.create_subscription(RosImage, "/camera/depth_image", lambda m: self._set("depth", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", lambda m: self._set("info", m), qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, "/camera/gt_boxes", lambda m: self._set("gt", m),
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                            durability=DurabilityPolicy.VOLATILE))
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)

    def _set(self, name, message):
        setattr(self, name, message)
        self.recv[name] = time.monotonic()

    def reset_frames(self):
        self.rgb = self.depth = self.info = self.gt = None

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_frame(self, timeout=8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if not all((self.rgb, self.depth, self.info, self.gt)):
                continue
            times = [stamp_seconds(m.header) for m in (self.rgb, self.depth, self.info, self.gt)]
            if max(times) - min(times) < 0.35:
                return
        raise RuntimeError("Timed out waiting for synchronized RGB-D and ground-truth boxes")

    def camera_from_base(self):
        for _ in range(200):
            try:
                transform = self.tf.lookup_transform("base_link", "camera_optical_frame", rclpy.time.Time())
                break
            except Exception:
                rclpy.spin_once(self, timeout_sec=0.05)
        else:
            raise RuntimeError("Static transform base_link -> camera_optical_frame unavailable")
        t = transform.transform.translation
        q = transform.transform.rotation
        return matrix_from_xyzw_xyz((q.x, q.y, q.z, q.w), (t.x, t.y, t.z))


def set_pose(world, pose):
    x, y, yaw = pose
    q = f"z: {math.sin(yaw / 2):.9f} w: {math.cos(yaw / 2):.9f}"
    text = (f"name: \"athomesim\" position {{x: {x:.6f} y: {y:.6f} z: 0.0}} "
            f"orientation {{x: 0 y: 0 {q}}}")
    subprocess.run([
        "gz", "service", "-s", f"/world/{world}/set_pose",
        "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
        "--timeout", "3000", "--req", text,
    ], check=True, stdout=subprocess.DEVNULL)


def decode_image(message, rgb=True):
    data = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    if rgb:
        data = data[:, :message.width * 3].reshape(message.height, message.width, 3)
        return data[:, :, ::-1].copy() if message.encoding == "bgr8" else data.copy()
    return np.frombuffer(message.data, dtype=np.float32).reshape(message.height, message.width).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--world-file", type=Path, required=True)
    parser.add_argument("--world", default="default")
    parser.add_argument("--settle", type=float, default=1.5)
    parser.add_argument("--save-depth", action="store_true", default=True)
    args = parser.parse_args()

    schedule = json.loads(args.schedule.read_text())
    world_objects = parse_world(args.world_file)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frames").mkdir(exist_ok=True)

    rclpy.init()
    node = Capture()
    base_to_camera = node.camera_from_base()
    records = []
    try:
        for item in schedule:
            set_pose(args.world, item["pose"])
            node.spin_for(args.settle)
            node.reset_frames()
            node.wait_frame()
            rgb = decode_image(node.rgb)
            depth = decode_image(node.depth, rgb=False)
            info = node.info
            camera_pose = pose_matrix(item["pose"][0], item["pose"][1], 0.0, item["pose"][2]) @ base_to_camera
            boxes = []
            for det in node.gt.detections:
                if not det.results:
                    continue
                label_id = int(det.results[0].hypothesis.class_id)
                if label_id not in world_objects:
                    continue
                cx = det.bbox.center.position.x
                cy = det.bbox.center.position.y
                sx = det.bbox.size_x
                sy = det.bbox.size_y
                meta = world_objects[label_id]
                boxes.append({
                    "object": meta["object"],
                    "label": meta["label"],
                    "label_id": label_id,
                    "bbox": [cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2],
                    "center": [cx, cy],
                    "size": [sx, sy],
                })
            frame_dir = args.output / "frames" / item["id"]
            frame_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(frame_dir / "rgb.png")
            if args.save_depth:
                np.save(frame_dir / "depth.npy", depth)
            K = list(info.k)
            k_matrix = np.array(K).reshape(3, 3)
            checks = []
            for box in boxes:
                p = np.array(world_objects[box["label_id"]]["position"] + [1.0])
                pc = np.linalg.inv(camera_pose) @ p
                uv = k_matrix @ pc[:3]
                uv = uv[:2] / uv[2]
                checks.append({"object": box["object"], "projected_center": uv.tolist(),
                               "inside_gt": bool(box["bbox"][0] <= uv[0] <= box["bbox"][2] and
                                                 box["bbox"][1] <= uv[1] <= box["bbox"][3])})
            record = {
                "id": item["id"],
                "viewpoint": item["viewpoint"],
                "condition": item["condition"],
                "rgb": f"frames/{item['id']}/rgb.png",
                "depth": f"frames/{item['id']}/depth.npy",
                "width": int(node.rgb.width),
                "height": int(node.rgb.height),
                "camera_info": {
                    "k": K, "distortion_model": info.distortion_model,
                    "d": list(info.d), "frame_id": info.header.frame_id,
                },
                "robot_pose": {"x": item["pose"][0], "y": item["pose"][1], "yaw": item["pose"][2]},
                "camera_pose": camera_pose.tolist(),
                "gt_boxes": boxes,
                "projection_check": checks,
            }
            (frame_dir / "frame.json").write_text(json.dumps(record, indent=2))
            records.append(record)
            print(f"{item['id']}: {len(boxes)} box(es) " +
                  ", ".join(f"{b['label']}@{b['object']}" for b in boxes), flush=True)
            for c in checks:
                if not c["inside_gt"]:
                    print(f"  WARN projected center outside GT for {c['object']}: {c['projected_center']}", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    dataset = {
        "name": "gazebo_apartment_grounding_v1",
        "description": "RGB-D frames captured from Gazebo with visible-2D ground-truth boxes.",
        "objects": {str(k): v for k, v in world_objects.items()},
        "frames": records,
    }
    (args.output / "capture.json").write_text(json.dumps(dataset, indent=2))
    print(f"Captured {len(records)} frames into {args.output}")


if __name__ == "__main__":
    main()
