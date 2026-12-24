"""Local visual question answering, independent of ROS."""
from .detector import CONFIG, MODELS, cuda_inference


class SmolVLM:
    def __init__(self, model_id=MODELS['smolvlm'], image_size=CONFIG['smolvlm']['image_size']):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.set_num_threads(4)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        self.processor.image_processor.size = {'longest_edge': image_size}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, local_files_only=True, use_safetensors=True, dtype=torch.float16
        ).eval()

    def ask_rgb(self, image, question):
        from PIL import Image
        return self.infer(Image.fromarray(image), question)

    @cuda_inference
    def infer(self, image, question):
        import torch

        messages = [{'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors='pt').to('cuda', torch.float16)
        output = self.model.generate(
            **inputs, max_new_tokens=CONFIG['smolvlm']['max_new_tokens'], do_sample=False)
        return self.processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
