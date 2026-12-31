# Showcase final results

Qwen3-4B LoRA, trained on recovery and design. Protocol was not included in the full run: the pilot SFT strict score rose from 0% to 10%, below the +15 point gate.

The selected checkpoint is `grpo_s1`, chosen by dev strict accuracy. GRPO is kept only if its dev strict score is at least the SFT score.

## Strict accuracy and parse rate

Base Qwen3-4B was evaluated on dev only (n=100). Trained arms use dev n=500, test_id n=1000, test_ood n=1000.

| Arm | Skill | Split | Strict | Parse |
|---|---|---|---:|---:|
| Base, 0-shot | recovery | dev | 0.000 | 0.940 |
| Base, 3-shot | recovery | dev | 0.000 | 0.930 |
| Base, 0-shot | design | dev | 0.000 | 0.910 |
| Base, 3-shot | design | dev | 0.030 | 0.840 |
| SFT | recovery | dev | 0.386 | 1.000 |
| SFT | recovery | test_id | 0.339 | 1.000 |
| SFT | recovery | test_ood | 0.160 | 0.998 |
| SFT | design | dev | 0.646 | 1.000 |
| SFT | design | test_id | 0.606 | 1.000 |
| SFT | design | test_ood | 0.252 | 0.951 |
| GRPO s0 | recovery | dev | 0.524 | 1.000 |
| GRPO s0 | recovery | test_id | 0.500 | 1.000 |
| GRPO s0 | recovery | test_ood | 0.237 | 0.999 |
| GRPO s0 | design | dev | 0.650 | 1.000 |
| GRPO s0 | design | test_id | 0.635 | 1.000 |
| GRPO s0 | design | test_ood | 0.258 | 0.952 |
| GRPO s1 | recovery | dev | 0.542 | 1.000 |
| GRPO s1 | recovery | test_id | 0.489 | 0.999 |
| GRPO s1 | recovery | test_ood | 0.237 | 0.999 |
| GRPO s1 | design | dev | 0.662 | 1.000 |
| GRPO s1 | design | test_id | 0.629 | 1.000 |
| GRPO s1 | design | test_ood | 0.269 | 0.968 |
| GRPO format s0 | recovery | dev | 0.374 | 1.000 |
| GRPO format s0 | recovery | test_id | 0.332 | 1.000 |
| GRPO format s0 | recovery | test_ood | 0.159 | 0.998 |
| GRPO format s0 | design | dev | 0.618 | 1.000 |
| GRPO format s0 | design | test_id | 0.574 | 1.000 |
| GRPO format s0 | design | test_ood | 0.274 | 0.955 |

GRPO format s0 is the format-only reward control. It aborted after 20 of 100 planned steps because the zero-variance fraction stayed above 0.3 for 20 consecutive steps. Its reward mean was 0.9948 at the first and last logged steps.

## Other checks

- Leakage checks passed for prompt-hash disjointness, scenario-signature disjointness, OOD axes, few-shot examples drawn only from train SFT, hidden prompt keys, and the canary scan.
- Recovery has 1 dev and 4 test_id exact latent duplicates against train. Design has none. Protocol has 267 / 541 / 238, and protocol was not trained.
- Reward controls passed their thresholds. The recovery control "redo everything" scores 0.318 strict on dev.
- Closed loop, 5 test_id scenarios: the trained policy had 0/5 accepted rounds and failed the protocol step in all 5. Mean final regret was 0.061 for the trained policy, 0.478 for base, 0.190 for the heuristic, and 0.000 for the teacher and oracle. Regret is not evidence of an accepted round.

## Profiling

| Run | Steps | Mean step s | Rollout s | Score s | Fwd/bwd s | Opt s | Tokens/s | Peak GPU GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 1500 | 8.054 | - | - | - | - | 5890.0 | 31.347 |
| GRPO s0 | 200 | 55.132 | 10.824 | 0.333 | 43.417 | 0.512 | 4059.4 | 42.881 |
| GRPO s1 | 200 | 55.183 | 11.143 | 0.338 | 43.182 | 0.473 | 4119.2 | 42.131 |

GPU samples over the job: utilization mean 83.9%, p95 100%; memory used mean 49283 MiB, p95 69959 MiB.

Nsight Systems GRPO capture used the Hugging Face rollout engine for 4 steps, not the vLLM engine used in training. Rollout took 2109.93 s (95.2%), forward/backward 103.01 s (4.7%), optimizer 1.66 s, and scoring 0.66 s. That capture does not describe training throughput.

The first torch-profiler pass crashed while saving the trace because NVTX emission overlapped the profiler. A short rerun without NVTX wrote an SFT trace and a GRPO trace. The GRPO trace covers one step that skipped the optimizer update because the group had no reward variance.

Cumulative spend was $77.08 of the $100 cap.

See `analysis.md` for the review of what these numbers support.
