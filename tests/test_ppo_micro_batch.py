"""PPO micro-batching must reproduce the full-batch update (token-weighted accumulation)."""
import torch

from posttrain.ppo import train_ppo
from posttrain.rewards import RewardOutput
from posttrain.tiny import build_tiny_lm


def _reward(prompt, completion, meta):
    v = float(len(completion) % 3) / 2
    return RewardOutput(v, {"true_reward": v}, {})


def _run(micro_batch_size):
    torch.manual_seed(0)
    model, tok = build_tiny_lm(seed=0)
    prompts = [{"prompt": f"p{i}"} for i in range(4)]
    res = train_ppo(prompts, _reward, kl_coef=0.05, steps=2, group_size=2, max_new_tokens=4, seed=0,
                    model=model, tokenizer=tok, micro_batch_size=micro_batch_size, lr=1e-3)
    return res, model


def test_micro_batched_ppo_matches_full_batch():
    r_full, m_full = _run(None)
    r_mb, m_mb = _run(1)
    assert torch.allclose(torch.tensor(r_full["losses"]), torch.tensor(r_mb["losses"]), atol=1e-5)
    diff = max((a - b).abs().max().item() for a, b in zip(m_full.parameters(), m_mb.parameters()))
    assert diff < 1e-4
