"""Interactive or single-question client for the AthomeSim VQA service."""

import sys

import rclpy
from rclpy.utilities import remove_ros_args

from athomesim_vision.srv import Ask


def main():
    once = ' '.join(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    try:
        node = rclpy.create_node('vqa_cli')
        client = node.create_client(Ask, '/vision/ask')
        if not client.wait_for_service(timeout_sec=30):
            sys.exit('Service unavailable. Run ros2 launch athomesim_vision vqa.launch.py')
        if not once:
            print('AthomeSim VQA | Ask in English. Type exit to quit.')
        while rclpy.ok():
            question = once or input('You: ').strip()
            if question.lower() in ('exit', 'quit'):
                break
            if not question:
                continue
            future = client.call_async(Ask.Request(question=question))
            rclpy.spin_until_future_complete(node, future, timeout_sec=120)
            if not future.done():
                client.remove_pending_request(future)
                sys.exit('VQA timeout.')
            result = future.result()
            print('Robot:' if result.success else 'Error:', result.answer)
            if once:
                return 0 if result.success else 1
    finally:
        rclpy.try_shutdown()
