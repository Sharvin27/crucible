
import pytest
import torch

from crucible.eval.harness import pass_at_k
from crucible.rewards.hacking import detect_code_hacks
from crucible.rl.curriculum import TaskSampler
from crucible.rl.dpo import dpo_loss
from crucible.rl.grpo import group_advantages, grpo_loss
from crucible.rl.ppo import PPOConfig, compute_gae, train_ppo
from crucible.rl.reward_model import bt_loss
from crucible.rl.rollout import RolloutEngine, TaskSpec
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
