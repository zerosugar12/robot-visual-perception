"""Open-vocabulary detectors returning pixel boxes, scores and labels."""
import fcntl
from functools import wraps
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'config.yaml').is_file():
    from ament_index_python.packages import get_package_share_directory
    ROOT = Path(get_package_share_directory('vision'))

CONFIG = yaml.safe_load((ROOT / 'config.yaml').read_text())
MODELS = {key: ROOT / 'models' / CONFIG[key]['path']
          for key in ('smolvlm', 'owlvit')}
DEFAULTS = dict(model=str(MODELS['smolvlm']), image_size=CONFIG['smolvlm']['image_size'])


def check_threshold(value):
    if not 0 < value <= 1:
        raise ValueError('Detection threshold must be in (0, 1].')
    return value


def cuda_inference(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Check the NVIDIA driver and PyTorch CUDA build.')
        directory = Path.home() / '.cache' / 'athomesim'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'cuda.lock').open('a') as lock, torch.inference_mode():
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                self.model.to('cuda')
                return fn(self, *args, **kwargs)
            finally:
                self.model.cpu()
                torch.cuda.empty_cache()
    return run


class Grounder:
    def __init__(self, threshold=CONFIG['owlvit']['threshold']):
        self.threshold = check_threshold(threshold)
        import torch
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
        model = MODELS['owlvit']
        self.processor = OwlViTProcessor.from_pretrained(model, local_files_only=True)
        self.model = OwlViTForObjectDetection.from_pretrained(
            model, local_files_only=True, use_safetensors=True, dtype=torch.float16).eval()

    @cuda_inference
    def detect(self, image, terms):
        import torch
        from PIL import Image
        from torchvision.ops import nms
        # Retain the original pixel aspect ratio when mapping normalized boxes back.
        prompts = [f'a photo of a {term}' for term in terms]
        inputs = self.processor(text=[prompts], images=Image.fromarray(image),
                                return_tensors='pt', truncation=True)
        inputs = inputs.to('cuda')
        inputs['pixel_values'] = inputs['pixel_values'].half()
        output = self.model(**inputs)
        scores, labels = output.logits[0].float().sigmoid().max(dim=-1)
        center, size = output.pred_boxes[0].float().chunk(2, dim=-1)
        boxes = torch.cat((center-size/2, center+size/2), dim=-1).clamp(0, 1)
        h, w = image.shape[:2]
        indices = nms(boxes, scores, CONFIG['owlvit']['nms_iou'])[:CONFIG['max_detections']]
        indices = indices[scores[indices] >= self.threshold]
        pixels = (boxes[indices] * boxes.new_tensor([w, h, w, h])).round().int()
        return [(box, score, terms[label]) for box, score, label in
                zip(pixels.tolist(), scores[indices].tolist(), labels[indices].tolist())]
