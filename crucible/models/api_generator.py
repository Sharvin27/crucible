"""Generator backed by any OpenAI-compatible chat endpoint (e.g. a vLLM server hosting a large teacher on the
A100: ``vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ``). Used for teacher-distillation data and API baselines.

Because a remote API returns text (not our tokenizer's ids), trajectories from this generator are re-tokenised
locally - fine for SFT data, which is exactly what they are used for.
"""

from __future__ import annotations

import concurrent.futures as cf
import os
from typing import List

import httpx

from crucible.models.policy import STOP_STRINGS, Generator, GenOutput


class OpenAICompatGenerator(Generator):
    def __init__(self, tokenizer, model: str, base_url: str | None = None, api_key: str | None = None,
                 concurrency: int | None = None):
        self.tok = tokenizer
        self.model = model
        self.base_url = (base_url or os.environ.get("TEACHER_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("TEACHER_API_KEY", "EMPTY")
        self.concurrency = concurrency or int(os.environ.get("TEACHER_CONCURRENCY", "16"))

    def _one(self, prompt_ids: List[int], max_new_tokens: int, temperature: float, top_p: float) -> GenOutput:
        # Our rollout engine hands us token ids; decode back to a raw prompt and use the completions endpoint so the
        # teacher continues exactly the same conversation (works when teacher and student share a chat template).
        prompt = self.tok.decode(prompt_ids, skip_special_tokens=False)
        r = httpx.post(f"{self.base_url}/completions", timeout=120,
                       headers={"Authorization": f"Bearer {self.api_key}"},
                       json={"model": self.model, "prompt": prompt, "max_tokens": max_new_tokens,
                             "temperature": temperature, "top_p": top_p, "stop": list(STOP_STRINGS)})
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = choice["text"]
        if choice.get("finish_reason") == "stop" and choice.get("stop_reason") in STOP_STRINGS:
            text += choice["stop_reason"]  # vLLM strips the matched stop string; restore it
        elif "<tool>" in text and "</tool>" not in text:
            text += "</tool>"
        elif "<answer>" in text and "</answer>" not in text:
            text += "</answer>"
        ids = self.tok(text, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
        return GenOutput(ids=ids, text=text)

    def generate(self, prompts, max_new_tokens, temperature=1.0, top_p=1.0):
        with cf.ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(lambda p: self._one(p, max_new_tokens, temperature, top_p), prompts))
