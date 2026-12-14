"""Batched, multi-turn agent rollouts with exact token bookkeeping.

For each episode we keep a single growing token sequence:
    [system + task prompt] [model turn 1] [observation 1] [model turn 2] ... [final answer]
and a parallel ``loss_mask`` that is 1 only on tokens the *policy sampled*. Environment observations are
context, never trained on. All active episodes advance in lockstep, one batched ``generate`` call per turn.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from crucible.envs.base import make
from crucible.models.policy import Generator
from crucible.rewards.hacking import detect_reward_hacking

log = logging.getLogger(__name__)


@dataclass
class TaskSpec:
    env: str
    seed: int
    difficulty: int = 1
    split: str = "train"
    group_id: int = 0


@dataclass
class Trajectory:
    task: TaskSpec
    messages: List[Dict[str, str]]
    prompt_ids: List[int]
    completion_ids: List[int] = field(default_factory=list)
    loss_mask: List[int] = field(default_factory=list)
    gen_logprobs: List[float] = field(default_factory=list)  # NaN where unknown / not policy tokens
    reward: float = 0.0
    success: bool = False
    num_turns: int = 0
    info: Dict[str, Any] = field(default_factory=dict)
    hack_flags: List[str] = field(default_factory=list)

    @property
    def num_policy_tokens(self) -> int:
        return int(sum(self.loss_mask))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("prompt_ids", "completion_ids", "loss_mask", "gen_logprobs"):
            d.pop(k)
        d["num_policy_tokens"] = self.num_policy_tokens
        return d


class ChatFormatter:
    """Turns conversations into token ids using the tokenizer's own chat template."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self._warned = False

    def render(self, messages, add_generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)

    def encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt_ids(self, messages) -> List[int]:
        return self.encode(self.render(messages, add_generation_prompt=True))

    def observation_ids(self, messages_before: List[Dict[str, str]], assistant_text: str, observation: str) -> List[int]:
        """Tokens that the template places between the end of the assistant turn and the next generation."""
        prefix = self.render(messages_before, True) + assistant_text + (self.tok.eos_token or "")
        msgs = messages_before + [{"role": "assistant", "content": assistant_text},
                                  {"role": "user", "content": observation}]
        full = self.render(msgs, True)
        if full.startswith(prefix):
            return self.encode(full[len(prefix):])
        # Templates such as Qwen3.5's render past assistant turns differently from the live one (empty <think> block,
        # stripped whitespace), so no literal prefix exists. Render a sentinel turn and keep what follows it.
        mark = "@@CRUCIBLE_TURN@@"
        msgs[-2] = {"role": "assistant", "content": mark}
        head, found, tail = self.render(msgs, True).rpartition(mark + (self.tok.eos_token or ""))
        if found:
            return self.encode(tail)
        msgs[-2] = {"role": "assistant", "content": assistant_text}
        if not self._warned:
            log.warning("chat template is not prefix-stable; using approximate observation tokens")
            self._warned = True
        base = self.render(msgs[:-1], False)
        return self.encode(full[len(base):])


class RolloutEngine:
    def __init__(self, generator: Generator, tokenizer, max_new_tokens: int = 384, max_seq_len: int = 4096,
                 env_kwargs: Optional[Dict[str, Dict[str, Any]]] = None, env_factory=None,
                 env_workers: int = 16):
        self.gen = generator
        self.fmt = ChatFormatter(tokenizer)
        self.max_new_tokens = max_new_tokens
        self.max_seq_len = max_seq_len
        self.env_workers = env_workers
        self.env_kwargs = env_kwargs or {}
        # env_factory(name) -> Env lets rollouts run against remote envs (crucible.envs.remote.RemoteEnv)
        self.env_factory = env_factory or (lambda name: make(name, **self.env_kwargs.get(name, {})))

    def run(self, tasks: Sequence[TaskSpec], temperature: float = 1.0, top_p: float = 1.0) -> List[Trajectory]:
        envs = [self.env_factory(t.env) for t in tasks]
        trajs: List[Trajectory] = []
        for t, env in zip(tasks, envs):
            task_text = env.reset(seed=t.seed, split=t.split, difficulty=t.difficulty)
            msgs = [{"role": "system", "content": env.system_prompt()}, {"role": "user", "content": task_text}]
            trajs.append(Trajectory(task=t, messages=msgs, prompt_ids=self.fmt.prompt_ids(msgs)))
        active = list(range(len(tasks)))
        # Every env instance is stepped by one thread at a time; threads only pay off for envs that wait on a
        # subprocess (code sandbox) or the network (RemoteEnv), which is where rollouts otherwise stall the GPU.
        pool = cf.ThreadPoolExecutor(self.env_workers)
        while active:
            prompts = [trajs[i].prompt_ids + trajs[i].completion_ids for i in active]
            outs = self.gen.generate(prompts, self.max_new_tokens, temperature, top_p)
            results = list(pool.map(lambda io: envs[io[0]].step(io[1].text), zip(active, outs)))
            still = []
            for i, out, res in zip(active, outs, results):
                tr = trajs[i]
                before = list(tr.messages)
                tr.completion_ids += out.ids
                tr.loss_mask += [1] * len(out.ids)
                tr.gen_logprobs += out.logprobs if out.logprobs else [float("nan")] * len(out.ids)
                tr.messages.append({"role": "assistant", "content": out.text})
                tr.num_turns += 1
                if res.done:
                    self._finish(tr, res.reward, res.info)
                    continue
                obs_text = "Observation:\n" + res.observation
                obs_ids = self.fmt.observation_ids(before, out.text, obs_text)
                if len(tr.prompt_ids) + len(tr.completion_ids) + len(obs_ids) + self.max_new_tokens > self.max_seq_len:
                    self._finish(tr, 0.0, {**res.info, "truncated": True, "success": False,
                                           "reason": "context_overflow"})
                    continue
                tr.messages.append({"role": "user", "content": obs_text})
                tr.completion_ids += obs_ids
                tr.loss_mask += [0] * len(obs_ids)
                tr.gen_logprobs += [float("nan")] * len(obs_ids)
                still.append(i)
            active = still
        pool.shutdown()
        for env in envs:
            env.close()
        return trajs

    @staticmethod
    def _finish(tr: Trajectory, reward: float, info: Dict[str, Any]) -> None:
        tr.reward = float(reward)
        tr.success = bool(info.get("success", reward >= 1.0))
        tr.info = {k: v for k, v in info.items() if k != "tool_calls"} | {"tool_calls": info.get("tool_calls", [])}
        texts = [m["content"] for m in tr.messages if m["role"] == "assistant"]
        tr.hack_flags = detect_reward_hacking(tr.task.env, info, texts)
