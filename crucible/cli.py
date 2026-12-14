"""Crucible command line.

  crucible list-envs
  crucible play sql --seed 3 --difficulty 2              # be the agent yourself
  crucible audit sql --json report.json                  # is this environment safe to train on?
  crucible diagnose results/eval.json                    # which wrong habits explain a model's mistakes?
  crucible serve --port 8080                            # env server + tracking API + dashboard
  crucible train-ppo --env cartpole --steps 200000
  crucible train-grpo --config configs/grpo_sql.yaml --set steps=50 tasks_per_step=8
  crucible collect-sft --config configs/sft_distill.yaml
  crucible train-sft --config configs/sft_distill.yaml
  crucible train-dpo --config configs/dpo_sql.yaml
  crucible eval --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/x/checkpoints/final --envs sql,code --k 4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from typing import Any, Dict, List

import yaml


def load_config(cls, path: str | None, overrides: List[str] | None):
    data: Dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    for o in overrides or []:
        k, _, v = o.partition("=")
        data[k.strip()] = yaml.safe_load(v)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise SystemExit(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def cmd_list_envs(a):
    from crucible.envs import list_envs, make
    from crucible.envs.base import describe

    for n in list_envs():
        e = make(n)
        print(f"{n:8s} max_turns={e.max_turns:<3d} {describe(e)}")


def cmd_play(a):
    from crucible.envs import make

    env = make(a.env)
    print("=" * 80 + "\n" + env.system_prompt() + "\n" + "=" * 80)
    print("TASK:", env.reset(seed=a.seed, split=a.split, difficulty=a.difficulty))
    while not env.done:
        try:
            action = input("\nyou> ")
        except EOFError:
            break
        res = env.step(action)
        print(res.observation if not res.done else f"DONE reward={res.reward:.3f} info={json.dumps(res.info, default=str)}")


def cmd_audit(a):
    from crucible.audit import CHECKS, AuditConfig, AuditError, audit, render, write_json

    unknown = set(a.skip) - set(CHECKS)
    if unknown:
        raise SystemExit(f"unknown checks: {', '.join(sorted(unknown))}. Choose from {', '.join(CHECKS)}")
    cfg = AuditConfig(difficulties=a.difficulties, tasks=a.tasks, seed=a.seed)
    reports = []
    for spec in a.env:
        try:
            reports.append(audit(spec, cfg, skip=a.skip))
        except AuditError as e:
            raise SystemExit(f"cannot audit {spec}: {e}") from e
        print(render(reports[-1]) + "\n", flush=True)
    if a.json:
        write_json(reports, a.json)
    return 1 if any(r.status == "fail" for r in reports) else 0


def cmd_audit_sql(a):
    from crucible.audit.text2sql import audit_dataset, render, write_tasks

    report = audit_dataset(a.questions, a.databases, tries=a.tries, workers=a.workers, limit=a.limit)
    print(render(report["summary"]))
    if a.out:
        write_tasks(report, a.out)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report["summary"], f, indent=2)


def cmd_diagnose(a):
    from crucible.audit.diagnose import diagnose_file, render, to_dict

    rows = {path: diagnose_file(path) for path in a.results}
    print("\n\n".join(render(path, r) for path, r in rows.items()))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({path: to_dict(r) for path, r in rows.items()}, f, indent=2)


def cmd_serve(a):
    import uvicorn

    uvicorn.run("crucible.server.app:app", host=a.host, port=a.port, workers=a.workers)


def cmd_train_ppo(a):
    from crucible.envs.classic import make_classic
    from crucible.rl.ppo import PPOConfig, evaluate_ppo, train_ppo
    from crucible.tracking import Tracker

    cfg = PPOConfig(env=a.env, total_steps=a.steps, seed=a.seed)
    tr = Tracker(a.run_name or f"ppo-{a.env}-s{a.seed}", dataclasses.asdict(cfg), kind="ppo")
    agent, _ = train_ppo(cfg, log_fn=lambda m, s: (tr.log(m, s), print(f"step {s:>8d} return {m['train/episode_return']:.2f}")))
    score = evaluate_ppo(agent, make_classic(a.env, seed=999))
    tr.log({"eval/return": score}, cfg.total_steps)
    tr.finish()
    print(f"greedy eval return: {score:.2f}")


def cmd_train_grpo(a):
    from crucible.rl.grpo import GRPOConfig, GRPOTrainer

    cfg = load_config(GRPOConfig, a.config, a.set)
    GRPOTrainer(cfg).train()


def _policy_and_engine(model: str, adapter: str | None, backend: str, max_new_tokens: int, max_seq_len: int):
    from crucible.models.policy import HFGenerator, load_policy
    from crucible.rl.rollout import RolloutEngine

    if backend == "api":
        from transformers import AutoTokenizer

        from crucible.models.api_generator import OpenAICompatGenerator

        tok = AutoTokenizer.from_pretrained(model)
        return None, tok, RolloutEngine(OpenAICompatGenerator(tok, os.environ.get("TEACHER_MODEL", model)), tok,
                                        max_new_tokens, max_seq_len)
    if backend == "vllm":
        from transformers import AutoTokenizer

        from crucible.models.policy import VLLMGenerator

        tok = AutoTokenizer.from_pretrained(model)
        gen = VLLMGenerator(model, tok, gpu_memory_utilization=0.85, max_model_len=max_seq_len,
                            enable_lora=adapter is not None)
        if adapter:
            from vllm.lora.request import LoRARequest

            gen.lora_request = LoRARequest("eval", 1, os.path.abspath(adapter))
        return None, tok, RolloutEngine(gen, tok, max_new_tokens, max_seq_len)
    m, tok = load_policy(model, lora=None, gradient_checkpointing=False, adapter_path=adapter)
    return m, tok, RolloutEngine(HFGenerator(m, tok), tok, max_new_tokens, max_seq_len)


def cmd_eval(a):
    from crucible.eval.harness import evaluate_engine

    _, _, engine = _policy_and_engine(a.model, a.adapter, a.backend, a.max_new_tokens, a.max_seq_len)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = evaluate_engine(engine, a.envs.split(","), a.n, a.difficulty, a.k, a.temperature, out_path=a.out)
    print(json.dumps(res["summary"], indent=2))


def cmd_collect_sft(a):
    from crucible.sft.sft import SFTConfig, collect_verified

    cfg = load_config(SFTConfig, a.config, a.set)
    _, _, engine = _policy_and_engine(a.teacher or cfg.model, None, a.backend, 512, cfg.max_seq_len)
    collect_verified(engine, json.loads(a.env_weights), a.n_tasks, a.samples, seed=a.seed, out_path=cfg.data)


def cmd_train_sft(a):
    from crucible.sft.sft import SFTConfig, train_sft

    print("saved:", train_sft(load_config(SFTConfig, a.config, a.set)))


def cmd_train_dpo(a):
    from crucible.rl.dpo import DPOConfig, mine_pairs, train_dpo
    from crucible.rl.grpo import GRPOConfig, GRPOTrainer

    gcfg = load_config(GRPOConfig, a.config, a.set)
    gcfg.eval_every = 0
    trainer = GRPOTrainer(gcfg)
    trajs = []
    for _ in range(a.rounds):
        trajs += trainer.collect()
    pairs = mine_pairs(trajs)
    print(f"mined {len(pairs)} preference pairs from {len(trajs)} rollouts")
    print("saved:", train_dpo(DPOConfig(beta=a.beta), trainer.model, trainer.tok, pairs))


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="crucible", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-envs").set_defaults(fn=cmd_list_envs)

    s = sub.add_parser("play")
    s.add_argument("env")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train")
    s.add_argument("--difficulty", type=int, default=1)
    s.set_defaults(fn=cmd_play)

    s = sub.add_parser("audit", help="check an environment before training on it; exit code 1 if a check fails")
    s.add_argument("env", nargs="+", help="built-in name, path/to/file.py:Class or package.module:Class")
    s.add_argument("--difficulties", nargs="+", type=int, default=[1, 2, 3])
    s.add_argument("--tasks", type=int, default=20, help="graded tasks per split and difficulty")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--skip", nargs="*", default=[], help="names of checks to leave out")
    s.add_argument("--json", help="also write the report to this file")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("audit-sql", help="audit and repair a text-to-SQL dataset in Spider or BIRD format")
    s.add_argument("--questions", nargs="+", required=True, help="JSON lists with db_id, question and query (or SQL)")
    s.add_argument("--databases", required=True, help="folder with <db_id>/<db_id>.sqlite")
    s.add_argument("--out", help="write the questions with findings and patches to this JSONL file")
    s.add_argument("--json", help="write the summary to this file")
    s.add_argument("--tries", type=int, default=60, help="random edits per question")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--limit", type=int, default=0, help="only the first questions, for a quick look")
    s.set_defaults(fn=cmd_audit_sql)

    s = sub.add_parser("diagnose", help="match a model's wrong answers with known wrong methods")
    s.add_argument("results", nargs="+", help="files written by `crucible eval`")
    s.add_argument("--json", help="also write the counts to this file")
    s.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("train-ppo")
    s.add_argument("--env", default="cartpole", choices=["cartpole", "trading"])
    s.add_argument("--steps", type=int, default=200_000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--run-name")
    s.set_defaults(fn=cmd_train_ppo)

    for name, fn in [("train-grpo", cmd_train_grpo), ("train-sft", cmd_train_sft)]:
        s = sub.add_parser(name)
        s.add_argument("--config")
        s.add_argument("--set", nargs="*", default=[], help="key=value overrides")
        s.set_defaults(fn=fn)

    s = sub.add_parser("train-dpo")
    s.add_argument("--config")
    s.add_argument("--set", nargs="*", default=[])
    s.add_argument("--rounds", type=int, default=8)
    s.add_argument("--beta", type=float, default=0.1)
    s.set_defaults(fn=cmd_train_dpo)

    s = sub.add_parser("collect-sft")
    s.add_argument("--config")
    s.add_argument("--set", nargs="*", default=[])
    s.add_argument("--teacher", help="HF id (local/vllm) or model name served at TEACHER_BASE_URL (api)")
    s.add_argument("--backend", default="api", choices=["api", "vllm", "hf"])
    s.add_argument("--env-weights", default='{"sql": 1, "code": 1, "math": 1, "market": 0.5}')
    s.add_argument("--n-tasks", type=int, default=2000)
    s.add_argument("--samples", type=int, default=4)
    s.add_argument("--seed", type=int, default=0, choices=range(10),
                   help="task-seed block (seed * 1e6); pick one no GRPO run uses. Blocks >= 10 are the test split")
    s.set_defaults(fn=cmd_collect_sft)

    s = sub.add_parser("eval")
    s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--adapter")
    s.add_argument("--backend", default="hf", choices=["hf", "vllm", "api"])
    s.add_argument("--envs", default="sql,code,math,market")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--k", type=int, default=1)
    s.add_argument("--difficulty", type=int, default=2)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--max-new-tokens", type=int, default=512)
    s.add_argument("--max-seq-len", type=int, default=4096)
    s.add_argument("--out", default="results/eval.json")
    s.set_defaults(fn=cmd_eval)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
