"""Test fixtures: a tiny char-level tokenizer with a ChatML template and a scripted generator, so the full
multi-turn rollout / GRPO data path can be tested without downloading a model."""

from __future__ import annotations

import os
import sys
from typing import List

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from crucible.models.policy import Generator, GenOutput  # noqa: E402


class CharTokenizer:
    """ids = unicode code points; special tokens mapped above 0x110000."""

    SPECIAL = {"<|im_start|>": 0x110001, "<|im_end|>": 0x110002, "<pad>": 0x110003}

    def __init__(self):
        self.eos_token, self.pad_token = "<|im_end|>", "<pad>"
        self.eos_token_id, self.pad_token_id = self.SPECIAL["<|im_end|>"], self.SPECIAL["<pad>"]
        self.inv = {v: k for k, v in self.SPECIAL.items()}

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids, i = [], 0
        while i < len(text):
            for s, v in self.SPECIAL.items():
                if text.startswith(s, i):
                    ids.append(v)
                    i += len(s)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            if t in self.inv:
                if not skip_special_tokens:
                    out.append(self.inv[t])
            else:
                out.append(chr(t))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
        return self(s)["input_ids"] if tokenize else s


class ScriptedGenerator(Generator):
    """Replays a fixed list of responses per call index (same script for every episode in the batch)."""

    def __init__(self, tok: CharTokenizer, script: List[str]):
        self.tok, self.script, self.calls = tok, script, 0

    def generate(self, prompts, max_new_tokens, temperature=1.0, top_p=1.0):
        text = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        ids = self.tok(text)["input_ids"] + [self.tok.eos_token_id]
        return [GenOutput(ids=list(ids), text=text) for _ in prompts]


@pytest.fixture
def tok():
    return CharTokenizer()
