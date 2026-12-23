"""Run the perception portion of the GPSR fetch command."""
import math
from time import monotonic

import message_filters
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener

from athomesim_vision.srv import AskImage
from .planner import VIEWS
from .task import candidates, grounded


class Search(Node):
    def __init__(self):
        super().__init__('gpsr_search')
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.paths = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.vqa = self.create_client(AskImage, '/vision/ask_image')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.frame = self.info = None
        self.create_subscription(CameraInfo, '/camera/camera_info', self.calibration,
                                 qos_profile_sensor_data)
        streams = [message_filters.Subscriber(self, Image, '/camera/' + topic,
                                              qos_profile=qos_profile_sensor_data)
                   for topic in ('image', 'depth_image')]
        self.sync = message_filters.TimeSynchronizer(streams, 4)
        self.sync.registerCallback(self.capture)

    def calibration(self, info):
        self.info = info

    def capture(self, rgb, depth):
        self.frame = rgb, depth

    def wait(self, test, timeout, error):
        end = monotonic() + timeout
        while rclpy.ok() and not test():
            if monotonic() > end:
                raise TimeoutError(error)
            rclpy.spin_once(self, timeout_sec=0.1)
        if not rclpy.ok():
            raise KeyboardInterrupt

    def path_length(self, view):
        goal = ComputePathToPose.Goal()
        goal.goal.header.frame_id = 'map'
        x, y, yaw = view.pose
        pose = goal.goal.pose
        pose.position.x, pose.position.y = x, y
        pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        pending = self.paths.send_goal_async(goal)
        self.wait(pending.done, 6, 'Path planner unavailable')
        handle = pending.result()
        if not handle.accepted:
            return None
        result = handle.get_result_async()
        try:
            self.wait(result.done, 10, 'Path computation timed out')
        finally:
            if not result.done() and rclpy.ok():
                handle.cancel_goal_async()
        response = result.result()
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            return None
        points = [p.pose.position for p in response.result.path.poses]
        if not points or math.hypot(points[-1].x-x, points[-1].y-y) > 0.2:
            return None
        return sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(points, points[1:]))

    def select(self, mission, policy, history):
        available = mission.available(history)
        distances = {}
        for name, view in available.items():
            distance = self.path_length(view)
            if distance is not None:
                distances[name] = distance
            else:
                print('No current Nav2 path:', name, flush=True)
        if not distances:
            return None
        print('Reachable views (m):', {k: round(v, 2) for k, v in distances.items()}, flush=True)
        name = policy.next_view(mission, history, distances)
        if name not in distances:
            raise RuntimeError('Planner selected an unavailable viewpoint')
        print('Qwen selected:', name, flush=True)
        return name

    def approach(self, view):
        # Passage poses only guide Nav2 around the two narrow kitchen turns.
        start = self.tf.lookup_transform('map', 'base_link', Time()).transform.translation
        if view.room == 'kitchen':
            if start.x < 0 and start.y < 0:
                if not self.navigate(0.55, -0.46, 0.0, transit=True):
                    return False
            if start.x < 1.1 and start.y < 1.55 and view.pose[0] > 1.0:
                if not self.navigate(0.62, 1.92, 1.57, transit=True):
                    return False
        return self.navigate(*view.pose)

    def navigate(self, x, y, yaw, transit=False):
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        pose = goal.pose.pose
        pose.position.x, pose.position.y = x, y
        pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        # An intermediate waypoint has no required viewing direction.
        reached = False

        def feedback(message):
            nonlocal reached
            current = message.feedback.current_pose
            if transit and current.header.frame_id == 'map':
                pos = current.pose.position
                reached = math.hypot(pos.x - x, pos.y - y) <= 0.14

        pending = self.nav.send_goal_async(goal, feedback_callback=feedback)
        self.wait(pending.done, 10, 'No response from Nav2')
        handle = pending.result()
        if not handle.accepted:
            raise RuntimeError('Nav2 rejected the goal. Check that navigation is active.')
        result = handle.get_result_async()
        try:
            self.wait(lambda: result.done() or reached, 180, 'Navigation timed out')
        finally:
            if not result.done() and rclpy.ok():
                cancel = handle.cancel_goal_async()
                self.wait(cancel.done, 5, 'No response to navigation cancellation')
                self.wait(result.done, 8, 'Nav2 did not stop after cancellation')
        status = result.result().status
        return (status == GoalStatus.STATUS_SUCCEEDED or
                (reached and status == GoalStatus.STATUS_CANCELED))

    def observe(self, surface='counter'):
        # Discard images taken while moving. Use the transform at exposure time.
        after = monotonic() + 0.6
        self.wait(lambda: monotonic() > after, 3, 'Camera wait failed')
        self.frame = None
        self.wait(lambda: self.frame and self.info, 12, 'No synchronized RGB-D and CameraInfo')
        rgb, depth = self.frame
        info = self.info
        if (rgb.encoding != 'rgb8' or depth.encoding != '32FC1' or depth.is_bigendian
                or not rgb.header.frame_id == depth.header.frame_id == info.header.frame_id
                or not rgb.width == depth.width == info.width
                or not rgb.height == depth.height == info.height
                or min(info.k[0], info.k[4]) <= 0):
            raise ValueError('Expected registered RGB8 and little-endian 32FC1 with matching intrinsics')
        image = np.ndarray((rgb.height, rgb.width, 3), np.uint8, rgb.data,
                           strides=(rgb.step, 3, 1))
        meters = np.ndarray((depth.height, depth.width), '<f4', depth.data,
                            strides=(depth.step, 4))
        scene = self.ask(image, f'What objects are visible on the {surface}? '
                                'Describe them from left to right.')
        print('Scene (VLM, unverified):', scene, flush=True)
        regions = sorted(candidates(image, meters, info.k), key=lambda r: r.box[0])
        if not regions:
            return None, scene
        # Capture TF before slower crop inference evicts this timestamp from the buffer.
        args = ('map', rgb.header.frame_id, Time.from_msg(rgb.header.stamp))
        self.wait(lambda: self.tf.can_transform(*args), 6, 'Missing map to camera TF')
        transform = self.tf.lookup_transform(*args)
        matches = []
        descriptions = []
        for region in regions:
            description = self.ask(region.crop, 'Describe the object and its colors briefly.')
            print(f'VLM region (x,y,w,h) {region.box}: {description}', flush=True)
            descriptions.append(description)
            if grounded(region, description, scene):
                matches.append(region)
        evidence = scene + ' ' + ' '.join(descriptions)
        if len(matches) != 1:
            print('No unique verified match.', flush=True)
            return None, evidence
        point = PointStamped(header=rgb.header)
        point.point.x, point.point.y, point.point.z = map(float, matches[0].point)
        index = next(i for i, r in enumerate(regions) if r is matches[0])
        print(f'Grounded Coke candidate {index+1}/{len(regions)} from the left:',
              matches[0].box, flush=True)
        return do_transform_point(point, transform).point, evidence

    def ask(self, image, question):
        height, width = image.shape[:2]
        msg = Image(height=height, width=width, encoding='rgb8',
                    step=width*3, data=image.tobytes())
        future = self.vqa.call_async(AskImage.Request(image=msg, question=question))
        self.wait(future.done, 60, 'VQA timed out')
        result = future.result()
        if not result.success:
            raise RuntimeError(result.answer)
        return result.answer.strip()

    def execute(self, mission, policy):
        if not self.vqa.wait_for_service(timeout_sec=30):
            raise RuntimeError('Start the VQA service first.')
        if not self.nav.wait_for_server(timeout_sec=45):
            raise RuntimeError('Nav2 unavailable')
        self.wait(lambda: self.tf.can_transform('map', 'base_link', Time()), 30,
                  'Localization is not ready')
        if not self.paths.wait_for_server(timeout_sec=15):
            raise RuntimeError('Nav2 path planner unavailable')
        history = {}
        while (name := self.select(mission, policy, history)) is not None:
            view = VIEWS[name]
            print('Navigating to', name, flush=True)
            if self.approach(view):
                point, history[name] = self.observe(view.surface)
                if point is not None:
                    print(f'Simulated {mission.target} detected at {name}. Surface in map (m): '
                          f'({point.x:.3f}, {point.y:.3f}, {point.z:.3f}).')
                    if mission.intent == 'fetch':
                        print('Partial execution only. No arm available for pickup or delivery.')
                    return 0
            else:
                history[name] = None
                print('Navigation failed.', flush=True)
        visited = sum(v is not None for v in history.values())
        print(f'No confirmed target. Reached {visited}/{len(mission.available({}))} scoped views.')
        return 2
