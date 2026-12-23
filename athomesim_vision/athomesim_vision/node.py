"""ROS 2 node that answers visual questions from the latest RGB frame."""

from threading import Condition
from time import monotonic

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as RosImage
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from athomesim_vision.images import to_rgb
from athomesim_vision.srv import Ask, AskImage


class VisualQA(Node):
    def __init__(self):
        super().__init__('athomesim_vision')
        self.latest = None
        self.frames = Condition()
        model_id = self.declare_parameter('model', 'HuggingFaceTB/SmolVLM-256M-Instruct').value
        self.get_logger().info(f'Loading {model_id} on CPU...')
        torch.set_num_threads(4)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        edge = self.declare_parameter('image_size', 1024).value
        self.processor.image_processor.size = {'longest_edge': edge}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(RosImage, 'image', self.on_image, qos)
        # Keep receiving frames while the service runs CPU inference.
        inference = MutuallyExclusiveCallbackGroup()
        self.create_service(Ask, '/vision/ask', self.ask, callback_group=inference)
        self.create_service(AskImage, '/vision/ask_image', self.ask,
                            callback_group=inference)
        self.get_logger().info('Ready: /vision/ask')

    def on_image(self, msg):
        with self.frames:
            self.latest = (monotonic(), msg)
            self.frames.notify()

    @torch.inference_mode()
    def infer(self, image, question):
        messages = [{'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors='pt')
        output = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        tokens = output[0, inputs.input_ids.shape[1]:]
        return self.processor.decode(tokens, skip_special_tokens=True).strip()

    def ask(self, request, response):
        question = request.question.strip()
        if not question or len(question) > 500:
            response.answer = 'Enter a question of 1–500 characters.'
            return response

        if isinstance(request, AskImage.Request):
            image = request.image
        else:
            # Lazy ros_gz bridges may need time to connect on startup.
            with self.frames:
                ready = self.frames.wait_for(
                    lambda: self.latest is not None and monotonic() - self.latest[0] <= 3,
                    timeout=5,
                )
                if not ready:
                    response.answer = 'No recent RGB frame. Check Gazebo and the camera topic.'
                    return response
                image = self.latest[1]

        try:
            answer = self.infer(to_rgb(image), question)
            response.success = bool(answer)
            response.answer = answer or 'The model returned an empty answer.'
        except Exception as error:
            self.get_logger().error(str(error))
            response.answer = f'VQA failed: {error}'
        return response


def main():
    rclpy.init()
    try:
        node = VisualQA()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass
        finally:
            executor.shutdown()
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
