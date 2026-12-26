"""Qwen3-VL wrapper used with fixed prompts by the offline PCHC stage and by CRRM.

The MLLM is never trained (Sec. 3): decoding is greedy so that the same prompt gives the
same answer. Requires a transformers version with Qwen3-VL support (>= 4.57).
"""
import ast
import json
import re

import torch


class QwenVL:
    def __init__(self, model_path, device_map='auto', dtype='auto', attn_implementation=None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        kwargs = {'dtype': dtype, 'device_map': device_map}
        if attn_implementation:
            kwargs['attn_implementation'] = attn_implementation
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        # Left padding keeps every prompt ending at the same position, so the generated part
        # can be sliced off uniformly in batched generation.
        self.processor.tokenizer.padding_side = 'left'

    @staticmethod
    def conversation(text, images=()):
        content = [{'type': 'image', 'image': img} for img in images]
        content.append({'type': 'text', 'text': text})
        return [{'role': 'user', 'content': content}]

    @torch.no_grad()
    def generate(self, conversations, max_new_tokens=128):
        """Greedy decoding for a batch of conversations; returns one string per conversation."""
        if not conversations:
            return []
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt',
            padding=True,
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out = out[:, inputs['input_ids'].shape[1]:]
        texts = self.processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [t.strip() for t in texts]

    def ask(self, prompts, images=None, max_new_tokens=128, batch_size=8):
        """prompts: list of str; images: None or list (same length) of image lists."""
        images = images or [()] * len(prompts)
        answers = []
        for i in range(0, len(prompts), batch_size):
            convs = [self.conversation(p, im) for p, im in zip(prompts[i:i + batch_size], images[i:i + batch_size])]
            answers.extend(self.generate(convs, max_new_tokens=max_new_tokens))
        return answers


_FENCE = re.compile(r'^```(?:json)?\s*|\s*```$', re.IGNORECASE)


def parse_json(text, expect=None):
    """Parse the first JSON object/list in an MLLM answer. `expect` is dict or list."""
    if text is None:
        return None
    text = _FENCE.sub('', text.strip())
    pattern = {dict: r'\{.*\}', list: r'\[.*\]'}.get(expect, r'(\{.*\}|\[.*\])')
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        return None
    snippet = match.group(0)
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(snippet)
        except (ValueError, SyntaxError, TypeError):
            continue
        if expect is None or isinstance(value, expect):
            return value
    return None


_NUMBER = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)')


def parse_score(text):
    """First number in the answer, clipped to [0, 1]; None if there is no number."""
    if text is None:
        return None
    match = _NUMBER.search(text)
    if not match:
        return None
    return float(min(1.0, max(0.0, float(match.group(0)))))


def parse_attribute_list(text):
    """Prompt 4 answer -> list of attribute strings (dicts with a 'caption' key are accepted)."""
    value = parse_json(text, expect=list)
    if value is None:
        return []
    return normalize_attributes(value)


def normalize_attributes(attrs):
    """Accept ['red shirt', ...] or [{'type': 'upper', 'caption': 'red shirt'}, ...]."""
    out = []
    for a in attrs or []:
        if isinstance(a, dict):
            a = a.get('caption') or a.get('attribute') or ''
        a = str(a).strip()
        if a and a not in out:
            out.append(a)
    return out
