"""Florence-2 grounding in RGB pixel coordinates."""
from pathlib import Path
import re
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'config.yaml').is_file():
    from ament_index_python.packages import get_package_share_directory
    ROOT = Path(get_package_share_directory('vision'))

CONFIG = yaml.safe_load((ROOT / 'config.yaml').read_text())
SPEC = CONFIG['florence']
DEFAULTS = dict(model=str(ROOT / 'models' / SPEC['path']), image_size=SPEC['image_size'])
GROUND = '<OPEN_VOCABULARY_DETECTION>'
PHRASE = '<CAPTION_TO_PHRASE_GROUNDING>'
METHODS = ('raw', 'strict', 'verified', 'phrase', 'phrase_verified',
           'consensus', 'consensus_verified')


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

    def captions(self, rgb, boxes, caption_cache=None, caption_costs=None):
        """Cache crop captions and their generation times."""
        for box in boxes:
            if caption_cache is not None and box in caption_cache:
                continue
            x, y, r, b = box
            pad = max(r - x, b - y) // 6
            crop = rgb[max(0, y-pad):b+pad, max(0, x-pad):r+pad]
            started = time.perf_counter()
            caption = self.generate(crop, '<CAPTION>')
            elapsed = time.perf_counter() - started
            if caption_cache is not None:
                caption_cache[box] = caption
                if caption_costs is not None:
                    caption_costs[box] = elapsed

    def verify(self, rgb, candidates, normalize=True, caption_cache=None,
               caption_costs=None):
        """Keep boxes whose crop caption matches the label."""
        boxes = list(dict.fromkeys(box for _, box in candidates))
        cache = caption_cache if caption_cache is not None else {}
        self.captions(rgb, boxes, cache, caption_costs)
        return [(name, box) for name, box in candidates
                if self.matches(name, cache[box], normalize=normalize)]

    @staticmethod
    def _box_iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area = lambda box: max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        return inter / (area(a) + area(b) - inter)

    @classmethod
    def consensus(cls, primary, secondary, threshold=0.4):
        """Keep primary proposals corroborated by the alternate prompt."""
        return [(name, box) for name, box in primary
                if any(cls._box_iou(box, other) >= threshold for _, other in secondary)]

    def boxes(self, rgb, query='', method='verified', proposals=None, caption_cache=None,
              caption_costs=None):
        """Return (label, xyxy) pairs. Default: verify with crop captions."""
        if method not in METHODS:
            raise ValueError(f'Unknown method {method!r}; choose from {METHODS}')
        if not query:
            return self.candidates(rgb, '', '<OD>')
        if proposals is None:
            proposals = {}
        if 'open' not in proposals:
            proposals['open'] = self.candidates(rgb, query, GROUND)
        if 'phrase' not in proposals and method in ('phrase', 'phrase_verified',
                                                    'consensus', 'consensus_verified'):
            proposals['phrase'] = self.candidates(rgb, query, PHRASE)
        if method.startswith('phrase'):
            boxes = proposals['phrase']
        elif method.startswith('consensus'):
            boxes = self.consensus(proposals['open'], proposals['phrase'])
        else:
            boxes = proposals['open']
        if method in ('raw', 'phrase', 'consensus'):
            return boxes
        return self.verify(rgb, boxes, normalize=method != 'strict',
                           caption_cache=caption_cache, caption_costs=caption_costs)

    @staticmethod
    def _tokens(text, normalize=True):
        tokens = set()
        for token in re.findall(r'[a-z0-9]+', text.lower()):
            if token in {'a', 'an', 'the', 'of'}:
                continue
            if normalize and len(token) > 3:
                if token.endswith('ies'):
                    token = token[:-3] + 'y'
                elif token.endswith(('ses', 'xes', 'zes', 'ches', 'shes')):
                    token = token[:-2]
                elif token.endswith('s') and not token.endswith(('ss', 'us', 'is')):
                    token = token[:-1]
            tokens.add(token)
        return tokens

    @classmethod
    def matches(cls, query, caption, normalize=True):
        target = cls._tokens(query, normalize=normalize)
        return bool(target) and target <= cls._tokens(caption, normalize=normalize)

    def ask_rgb(self, rgb, question):
        text = question.strip().rstrip('?.')
        if re.fullmatch(r'(what do you see|describe(?: the)? (?:image|scene)|caption)', text, re.I):
            return self.generate(rgb, '<DETAILED_CAPTION>')
        target = re.sub(r'^(?:find|locate|is there|do you see)\s+(?:an? |the )?', '', text, flags=re.I)
        boxes = self.boxes(rgb, target)
        return f'{target}: {[box for _, box in boxes]}' if boxes else f'No match for {target}.'
