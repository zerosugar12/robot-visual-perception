"""Florence-2 grounding in RGB pixel coordinates."""
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'config.yaml').is_file():
    from ament_index_python.packages import get_package_share_directory
    ROOT = Path(get_package_share_directory('vision'))

CONFIG = yaml.safe_load((ROOT / 'config.yaml').read_text())
SPEC = CONFIG['florence']
DEFAULTS = dict(model=str(ROOT / 'models' / SPEC['path']), image_size=SPEC['image_size'])
GROUND = '<OPEN_VOCABULARY_DETECTION>'


class Florence:
    def __init__(self, model=DEFAULTS['model'], image_size=DEFAULTS['image_size']):
        import torch
        from transformers import Florence2ForConditionalGeneration, Florence2Processor

        if image_size < 32 or image_size % 32:
            raise ValueError('image_size must be a positive multiple of 32')
        torch.set_num_threads(4)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.processor = Florence2Processor.from_pretrained(model, local_files_only=True)
        self.processor.image_processor.size = dict(height=image_size, width=image_size)
        self.processor.num_image_tokens = (image_size // 32) ** 2 + 1
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model, local_files_only=True, dtype=self.dtype, use_safetensors=True
        ).eval().to(self.device)

    def generate(self, rgb, task, text=''):
        import torch
        from PIL import Image

        image = Image.fromarray(rgb)
        with torch.inference_mode():
            inputs = self.processor(text=task + text, images=image, return_tensors='pt')
            ids = self.model.generate(**inputs.to(self.device, self.dtype), do_sample=False,
                                      max_new_tokens=SPEC['max_new_tokens'])
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        # Join coordinate tokens before parsing.
        raw = re.sub(r"\s+(?=<loc_)", "", raw)
        return self.processor.post_process_generation(raw, task=task, image_size=image.size)[task]

    def candidates(self, rgb, query, prompt=GROUND):
        """Raw prompt proposals without caption verification."""
        result = self.generate(rgb, prompt, query)
        labels = result.get('labels', result.get('bboxes_labels', []))
        h, w = rgb.shape[:2]
        regions = []
        for label, coords in zip(labels, result.get('bboxes', [])):
            x, y, r, b = (max(0, min(round(v), limit)) for v, limit in zip(coords, (w, h, w, h)))
            name = (query or label).strip().lower()
            if name and r - x >= 4 and b - y >= 4:
                regions.append((name, (x, y, r, b)))
        return regions

    def captions(self, rgb, boxes):
        """Generate captions for unique crop boxes."""
        result = {}
        for box in boxes:
            x, y, r, b = box
            pad = max(r - x, b - y) // 6
            crop = rgb[max(0, y-pad):b+pad, max(0, x-pad):r+pad]
            result[box] = self.generate(crop, '<CAPTION>')
        return result

    def verify(self, rgb, candidates):
        """Keep boxes whose crop caption matches the label."""
        boxes = list(dict.fromkeys(box for _, box in candidates))
        captions = self.captions(rgb, boxes)
        return [(name, box) for name, box in candidates
                if self.matches(name, captions[box])]

    def boxes(self, rgb, query=''):
        """Return verified (label, xyxy) pairs."""
        if not query:
            return self.candidates(rgb, '', '<OD>')
        return self.verify(rgb, self.candidates(rgb, query, GROUND))

    @staticmethod
    def _tokens(text):
        tokens = set()
        for token in re.findall(r'[a-z0-9]+', text.lower()):
            if token in {'a', 'an', 'the', 'of'}:
                continue
            if len(token) > 3:
                if token.endswith('ies'):
                    token = token[:-3] + 'y'
                elif token.endswith(('ses', 'xes', 'zes', 'ches', 'shes')):
                    token = token[:-2]
                elif token.endswith('s') and not token.endswith(('ss', 'us', 'is')):
                    token = token[:-1]
            tokens.add(token)
        return tokens

    @classmethod
    def matches(cls, query, caption):
        target = cls._tokens(query)
        return bool(target) and target <= cls._tokens(caption)

    def ask_rgb(self, rgb, question):
        text = question.strip().rstrip('?.')
        if re.fullmatch(r'(what do you see|describe(?: the)? (?:image|scene)|caption)', text, re.I):
            return self.generate(rgb, '<DETAILED_CAPTION>')
        target = re.sub(r'^(?:find|locate|is there|do you see)\s+(?:an? |the )?', '', text, flags=re.I)
        boxes = self.boxes(rgb, target)
        return f'{target}: {[box for _, box in boxes]}' if boxes else f'No match for {target}.'
