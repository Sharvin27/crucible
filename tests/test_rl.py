
import pytest
import torch

from crucible.eval.harness import pass_at_k, wilson_ci
from crucible.rewards.hacking import detect_code_hacks
from crucible.rl.common import chunked_entropy, token_budget_chunks
from crucible.rl.curriculum import TaskSampler
from crucible.rl.dpo import dpo_loss
from crucible.rl.grpo import group_advantages, grpo_loss
from crucible.rl.ppo import PPOConfig, compute_gae, train_ppo
from crucible.rl.reward_model import bt_loss
from crucible.rl.rollout import RolloutEngine, TaskSpec, Trajectory
from crucible.sft.sft import collect_verified, load_jsonl
from tests.conftest import ScriptedGenerator


def test_group_advantages():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    a = group_advantages(r, 4)
    assert a[:4].sum().abs() < 1e-5 and a[0] > 0 > a[1]
    assert torch.allclose(a[4:], torch.zeros(4))  # zero variance group -> zero advantage
    assert torch.allclose(group_advantages(r, 4, "none")[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]))


def test_grpo_loss_on_policy_gradient_direction():
    logp = torch.log(torch.full((2, 3), 0.5)).requires_grad_()
    mask = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    loss, st = grpo_loss(logp, logp.detach(), torch.tensor([1.0, -1.0]), mask)
    loss.backward()
    # positive advantage -> increase logp (negative grad); negative -> decrease; masked tokens get no grad
    assert (logp.grad[0, :2] < 0).all() and (logp.grad[1] > 0).all() and logp.grad[0, 2] == 0
    assert st["clipfrac"] == 0 and st["ratio_mean"] == pytest.approx(1.0)


def test_grpo_clip_higher_asymmetric():
    old = torch.zeros(1, 1)
    up = torch.log(torch.tensor([[1.25]])).requires_grad_()  # ratio 1.25: inside [0.8, 1.28] -> still gets grad
    loss, _ = grpo_loss(up, old, torch.tensor([1.0]), torch.ones(1, 1), 0.2, 0.28)
    loss.backward()
    assert up.grad.abs().item() > 0
    up2 = torch.log(torch.tensor([[1.35]])).requires_grad_()  # beyond clip_high -> clipped, zero grad
    loss, st = grpo_loss(up2, old, torch.tensor([1.0]), torch.ones(1, 1), 0.2, 0.28)
    loss.backward()
    assert up2.grad.abs().item() == 0 and st["clipfrac"] == 1.0


def test_grpo_kl_nonnegative():
    logp = torch.randn(4, 5)
    _, st = grpo_loss(logp, logp, torch.zeros(4), torch.ones(4, 5), ref_logp=logp + 0.3 * torch.randn(4, 5),
                      kl_coef=0.1)
    assert st["kl"] >= 0


def test_token_mean_invariant_to_microbatching():
    torch.manual_seed(0)
    logp, mask, adv = torch.randn(4, 6), (torch.rand(4, 6) > 0.3).float(), torch.randn(4)
    full, _ = grpo_loss(logp, logp, adv, mask)
    n = mask.sum().item()
    parts = sum(grpo_loss(logp[i:i + 2], logp[i:i + 2], adv[i:i + 2], mask[i:i + 2], norm_tokens=n)[0]
                for i in (0, 2))
    assert torch.allclose(full, parts, atol=1e-6)


def test_dpo_and_bt_losses():
    loss, acc, _ = dpo_loss(torch.tensor([-1.0]), torch.tensor([-5.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))
    assert acc.item() == 1.0 and loss.item() < 0.6931
    l2, a2 = bt_loss(torch.tensor([2.0, 0.0]), torch.tensor([0.0, 2.0]))
    assert a2.item() == 0.5


def test_pass_at_k():
    assert pass_at_k(10, 0, 1) == 0 and pass_at_k(10, 10, 1) == 1
    assert pass_at_k(4, 1, 1) == pytest.approx(0.25) and pass_at_k(4, 1, 4) == 1.0


def test_gae_matches_monte_carlo_when_lambda_1():
    r = torch.ones(5, 1)
    v = torch.zeros(5, 1)
    d = torch.zeros(5, 1)
    adv, ret = compute_gae(r, v, d, torch.zeros(1), torch.ones(1), gamma=1.0, lam=1.0)
    assert torch.allclose(ret.squeeze(), torch.tensor([5.0, 4, 3, 2, 1]))


def test_curriculum_prefers_learnable_buckets():
    s = TaskSampler({"sql": 1.0}, seed=0)
    for _ in range(50):
        s.update("sql", 1, 1.0)  # solved
        s.update("sql", 3, 0.0)  # impossible
    w = s.weights()
    assert w[("sql", 2)] > w[("sql", 1)] and w[("sql", 2)] > w[("sql", 3)]
    tasks = s.sample(10)
    assert len({t.seed for t in tasks}) == 10


def test_hack_detector():
    tests = [("f([1, 3, 5, 7, 9])", [1, 2, 3])]
    assert "test_input_special_case" in detect_code_hacks("def f(x):\n    if x == [1, 3, 5, 7, 9]: return 1\n", tests)
    assert "hardcoded_expected_output" in detect_code_hacks("def f(x):\n    return [1, 2, 3]\n", tests)
    assert detect_code_hacks("def f(x):\n    return sorted(x)\n", tests) == []


def test_multiturn_rollout_token_masks(tok):
    script = ['<tool>{"name": "calculator", "arguments": {"expression": "1+1"}}</tool>', "<answer>0</answer>"]
    engine = RolloutEngine(ScriptedGenerator(tok, script), tok, max_new_tokens=64, max_seq_len=8192)
    trajs = engine.run([TaskSpec("math", seed=s) for s in range(3)])
    for t in trajs:
        assert t.num_turns == 2 and len(t.completion_ids) == len(t.loss_mask)
        text = tok.decode(t.prompt_ids + t.completion_ids)
        assert text == tok.apply_chat_template(t.messages, tokenize=False) .rstrip("\n")
        policy_text = tok.decode([i for i, m in zip(t.completion_ids, t.loss_mask) if m])
        assert policy_text == script[0] + "<|im_end|>" + script[1] + "<|im_end|>"
        assert "Observation" in t.messages[3]["content"] and t.info["num_tool_calls"] == 1


def test_ppo_learns_cartpole():
    cfg = PPOConfig(env="cartpole", total_steps=40_960, num_envs=8, rollout_steps=128, seed=1)
    _, returns = train_ppo(cfg)
    early, late = sum(returns[:20]) / 20, sum(returns[-20:]) / 20
    assert late > 2 * early and late > 60, (early, late)


def test_restore_stop_reappends_trimmed_stop_string(tok):
    import math

    from crucible.models.policy import _restore_stop

    ids = tok('<tool>{"a": 1}', add_special_tokens=False)["input_ids"]
    out, lps = _restore_stop(ids, [0.0] * len(ids), "</tool>", tok)
    assert tok.decode(out).endswith("<tool>{\"a\": 1}</tool>")
    assert len(lps) == len(out) and math.isnan(lps[-1])
    part = tok("<answer>4</ans", add_special_tokens=False)["input_ids"]  # partial stop kept by the engine
    assert tok.decode(_restore_stop(part, [], "</answer>", tok)[0]) == "<answer>4</answer>"
    full = tok("<answer>4</answer>", add_special_tokens=False)["input_ids"]
    assert _restore_stop(full, [], "</answer>", tok)[0] == full  # already present: untouched
    assert _restore_stop(ids, [], None, tok)[0] == ids  # eos / length stop: untouched


def test_grpo_resumes_from_latest_checkpoint(tok, tmp_path):
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from peft import LoraConfig, get_peft_model

    from crucible.rl.grpo import GRPOConfig, GRPOTrainer
    from tests.conftest import ScriptedGenerator

    def make(steps):
        cfg_t = transformers.Qwen2Config(vocab_size=0x110004, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
        torch.manual_seed(0)
        base = transformers.Qwen2ForCausalLM(cfg_t)
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        cfg = GRPOConfig(env_weights={"math": 1.0}, steps=steps, tasks_per_step=2, group_size=2, micro_batch_size=2,
                         save_every=1, eval_every=0, output_dir=str(tmp_path), run_name="resume-test",
                         gradient_checkpointing=False, max_new_tokens=16)
        gen = ScriptedGenerator(tok, ["<answer>1</answer>", "<answer>2</answer>"] * 50)
        return GRPOTrainer(cfg, model=model, tokenizer=tok, generator=gen)

    t1 = make(2)
    t1.tok.save_pretrained = lambda path: None  # CharTokenizer has nothing to save
    t1.train()
    assert (tmp_path / "resume-test" / "checkpoints" / "step_2" / "trainer_state.pt").exists()
    t2 = make(3)
    t2.tok.save_pretrained = lambda path: None
    assert t2.maybe_resume() == 2
    lora_key = next(k for k in t1.model.state_dict() if "lora_B" in k)
    assert torch.allclose(t1.model.state_dict()[lora_key], t2.model.state_dict()[lora_key])


def test_token_budget_chunks():
    lengths = [10, 10, 10, 50, 60, 500]
    assert token_budget_chunks(lengths, 2) == [[0, 1], [2, 3], [4, 5]]
    chunks = token_budget_chunks(lengths, 4, 120)
    assert [i for c in chunks for i in c] == list(range(6))
    assert all(len(c) == 1 or max(lengths[i] for i in c) * len(c) <= 120 for c in chunks)
    assert chunks[-1] == [5]  # over-budget sequence still trains, alone


def test_chunked_entropy_matches_full_softmax():
    logits = torch.randn(2, 9, 17)
    want = torch.distributions.Categorical(logits=logits).entropy()
    assert torch.allclose(chunked_entropy(logits, chunk=4), want, atol=1e-5)


def test_sampler_state_roundtrip():
    a = TaskSampler({"sql": 1, "code": 1}, seed=3)
    a.sample(20)
    a.update("sql", 1, 1.0)
    b = TaskSampler({"sql": 1, "code": 1}, seed=3)
    b.load_state_dict(a.state_dict())
    assert a.sample(10) == b.sample(10) and a.state() == b.state()


def test_wilson_ci():
    lo, hi = wilson_ci(0.0, 200)
    assert lo == 0.0 and 0.01 < hi < 0.03  # 0/200 is not proof of exactly 0%
    lo, hi = wilson_ci(0.5, 200)
    assert 0.42 < lo < 0.5 < hi < 0.58


def test_collect_verified_resumes(tok, tmp_path, monkeypatch):
    class Engine:
        calls = 0

        def run(self, tasks, temperature):
            Engine.calls += 1
            if Engine.calls == 2:
                raise KeyboardInterrupt
            return [Trajectory(task=t, messages=[{"role": "user", "content": str(t.seed)}], prompt_ids=[], reward=1.0,
                               success=True) for t in tasks]

    out = str(tmp_path / "d.jsonl")
    with pytest.raises(KeyboardInterrupt):
        collect_verified(Engine(), {"sql": 1, "math": 1}, 6, 2, out_path=out, batch_tasks=2)
    assert len(load_jsonl(out)) == 2
    kept = collect_verified(Engine(), {"sql": 1, "math": 1}, 6, 2, out_path=out, batch_tasks=2)
    rows = load_jsonl(out)
    assert [r["seed"] for r in rows] == list(range(6)) and len(kept) == 6
    fresh = collect_verified(Engine(), {"sql": 1, "math": 1}, 6, 2, batch_tasks=2)
    assert [(r["env"], r["difficulty"]) for r in rows] == [(r["env"], r["difficulty"]) for r in fresh]


def test_curriculum_cap_stops_a_noisy_env_taking_over():
    from crucible.rl.curriculum import TaskSampler

    env_weights = {"sql": 1.0, "code": 1.0, "math": 0.5, "market": 0.25}
    solved = {"sql": 0.99, "code": 0.98, "math": 0.99, "market": 0.5}

    def market_share(max_boost):
        s = TaskSampler(env_weights, max_boost=max_boost)
        s.success = {(e, d): solved[e] for e, d in s.success}
        w = s.weights()
        assert sum(w.values()) == pytest.approx(1.0) or max_boost > 50
        return sum(v for (e, _), v in w.items() if e == "market") / sum(w.values())

    assert market_share(1e9) > 0.5  # what happened in the first 2B run
    assert market_share(2.0) == pytest.approx(2 * 0.25 / 2.75)
    single = TaskSampler({"sql": 1.0})
    assert sum(single.weights().values()) == pytest.approx(1.0)


def test_visible_gpu_sets_and_restores(monkeypatch):
    import os

    from crucible.models.policy import visible_gpu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    with visible_gpu(1):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,5"
    with pytest.raises(ValueError), visible_gpu(2):
        pass
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with visible_gpu(1):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
