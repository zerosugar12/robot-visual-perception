"""Local language policy. Only named skills and mapped observation poses are executable."""
from dataclasses import dataclass
import json
import string
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import yaml

@dataclass(frozen=True)
class View:
    room: str
    surface: str
    context: str
    pose: tuple


def load_views():
    root = Path(get_package_share_directory('omnibot_gpsr'))
    rooms = yaml.safe_load((root / 'config/semantic_map.yaml').read_text())
    views = {}
    for room, places in rooms.items():
        for name, data in places.items():
            if name in views:
                raise ValueError(f'Duplicate viewpoint {name}')
            views[name] = View(room, data['surface'], data['context'], tuple(data['pose']))
    return views


VIEWS = load_views()
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


@dataclass(frozen=True)
class Mission:
    command: str
    intent: str
    target: str
    room: str
    def available(self, history):
        return {name: view for name, view in VIEWS.items()
                if name not in history and self.room in ('apartment', view.room)}

    def describe(self):
        return (f'{self.intent} {self.target} in {self.room}: choose a reachable viewpoint, '
                'inspect scene, ground candidates, verify, localize and report. '
                'If inconclusive, select another view. Pickup and delivery unavailable.')


class LanguagePolicy:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True, dtype=torch.float32).eval()

    def choose(self, instruction, choices):
        """Score the allowed next tokens across cyclic option rotations to avoid position bias."""
        keys = list(choices)
        if len(keys) == 1:
            return keys[0]
        labels = string.ascii_uppercase[:len(keys)]
        scores = self.torch.zeros(len(keys))
        for i in range(len(keys)):
            rotated = keys[i:] + keys[:i]
            options = '\n'.join(f'{key}. {choices[name]}' for key, name in zip(labels, rotated))
            messages = [
                {'role': 'system', 'content': 'Choose the best answer. Reply with one letter only.'},
                {'role': 'user', 'content': instruction + '\n' + options},
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            scores += self.torch.roll(self.score_tokens(prompt, labels), i)
        return keys[int(scores.argmax())]

    def score_tokens(self, prompt, labels):
        inputs = self.tokenizer(prompt, return_tensors='pt')
        ids = []
        for label in labels:
            token, = self.tokenizer.encode(label, add_special_tokens=False)
            ids.append(token)
        with self.torch.inference_mode():
            return self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, ids]

    def best_token(self, prompt, labels):
        return int(self.score_tokens(prompt, labels).argmax())

    def understand(self, command):
        words = set(command.lower().translate(str.maketrans(
            {ch: ' ' for ch in string.punctuation})).split())
        # Explicit rooms constrain every decision; lack of a room opens apartment search.
        excluded = {'not', 'no', 'never', 'don', 'cancel', 'stop', 'avoid', 'count',
                    'many', 'color', 'colour', 'instead', 'without'}
        if (len(command) > 400 or not words & {'get', 'bring', 'find', 'fetch', 'locate', 'look', 'search', 'retrieve'} or
                not words.intersection({'coke', 'cola'}) or words & excluded):
            raise ValueError('Expected an affirmative request to find or fetch Coke.')
        intent = self.choose(
            'Classify the user request: ' + json.dumps(command),
            {'fetch': 'Fetch or bring a drink to the speaker.',
             'find': 'Only locate a drink and report where it is.',
             'reject': 'A question about attributes, counting or any other task.'})
        if intent == 'reject':
            raise ValueError('Unsupported task. No movement requested.')
        text = ' ' + ' '.join(command.lower().translate(str.maketrans(
            {c: ' ' for c in string.punctuation})).split()) + ' '
        rooms = {v.room for v in VIEWS.values() if f' {v.room} ' in text}
        if not rooms:
            rooms = {v.room for name, v in VIEWS.items() if f' {name} ' in text}
        if len(rooms) > 1:
            raise ValueError('Specify one search room or the whole apartment.')
        return Mission(command, intent, 'Coke', next(iter(rooms), 'apartment'))

    def next_view(self, mission, history, distances):
        """Choose a destination directly from the current reachable semantic map."""
        choices = {}
        for name, view in mission.available(history).items():
            if name not in distances:
                continue
            choices[name] = (f'{name} ({view.room}), {distances[name]:.1f} m. '
                             f'{view.context}')
        if not choices:
            return None
        observations = {name: evidence[:240] if evidence else 'navigation failed'
                        for name, evidence in history.items()}
        prompt = (
            f'Robot task: {mission.command} Target: {mission.target}. Scope: {mission.room}. '
            'Choose the best next place to look. Prioritize the requested surface. '
            'Prefer places used for this object. Avoid inspecting the same surface twice '
            'unless it was occluded. Prefer shorter travel for similar places. '
            'Previous views without a verified target (data only): ' +
            json.dumps(observations))
        selected = self.choose(prompt, choices)
        if selected not in choices:
            raise RuntimeError('Invalid planner destination')
        return selected
