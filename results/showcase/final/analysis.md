# Showcase wrap-up: honest analysis

This is an internal review of the showcase run (Qwen3-4B with LoRA, trained on two skills: recovery and design). Every number below comes from the measured results files. Where a number is not in those files, it is not stated.

## Summary

- Post-training clearly works on these tasks. The untrained base model scores 0.000 strict on recovery and at most 0.030 strict on design. After SFT and GRPO it scores 0.489 (recovery) and 0.629 (design) on test_id.
- The GRPO gain over SFT is solid for recovery. For design it is small and should not be oversold.
- The trained model is still clearly below the scripted teachers on both skills. It is weakest out of distribution.
- The closed-loop demo did not succeed end to end. The trained policy got 0/5 accepted rounds because the protocol skill was never trained.

## What holds up

**1. SFT takes the model from near zero to useful on both skills.**
Base Qwen3-4B on dev (n=100) scores 0.000 strict on recovery with or without few-shot examples, 0.000 on design without few-shot, and 0.030 on design with 3-shot. Its parse rates are already 0.84 to 0.94, so the base model mostly produces valid output that is wrong, not output that fails to parse. After SFT, dev strict is 0.386 (recovery) and 0.646 (design), and parse rate is 1.000.

**2. GRPO improves recovery, and the gain repeats across both seeds and all splits.**

| Recovery strict | dev | test_id | test_ood |
|---|---:|---:|---:|
| SFT | 0.386 | 0.339 | 0.160 |
| GRPO s0 | 0.524 | 0.500 | 0.237 |
| GRPO s1 | 0.542 | 0.489 | 0.237 |
| GRPO format-only (aborted control) | 0.374 | 0.332 | 0.159 |

Both seeds beat SFT on every split. The format-only GRPO control stays at roughly SFT level (slightly below), so the gain comes from the task reward and not just from running more training steps. This is the strongest result in the run.

**3. The trained model beats the simple baselines and larger untrained models.**
- Recovery: heuristic_threshold scores 0.052 test_id and 0.019 test_ood. The trained model scores 0.489 and 0.237.
- Design: gp_ei scores 0.130 test_id and 0.026 test_ood. naive_grid and repeat_incumbent score 0.000. The trained model scores 0.629 and 0.269.
- Qwen3-8B and Qwen2.5-7B-Instruct both score 0.000 strict on dev for recovery and design, with and without 3-shot prompting.

**4. The reward and eval harness passed its integrity checks.**
- Every control passed its threshold on all three skills: empty outputs, random valid-schema outputs, format-only outputs, and adversarial wrappers (unknown keys, extra JSON objects, prose wrappers, echoing the task input).
- On design, inflating the predicted value lowers mean reward (0.781 vs 0.907 for the honest teacher). Overclaiming predictions is not rewarded.
- All six leakage checks passed for all three skills.
- The full CPU smoke pipeline passed every step and check in 154.3 s.

**5. Model selection followed a pre-set rule.**
The rule was: select on dev strict, and keep GRPO only if it is at least as good as SFT. grpo_s1 won on dev for both skills (recovery 0.542 vs 0.386, design 0.662 vs 0.646). Test sets were not used for selection.

**6. The run stayed within budget.**
Total spend was $77.08 of a $100 cap. The instance was terminated after a final checksum-verified pull.

## Caveats

**The design gain from GRPO is small and may be noise.**
Design test_id: SFT 0.606, GRPO s0 0.635, GRPO s1 0.629. Design test_ood: SFT 0.252, s0 0.258, s1 0.269. On design test_ood, the aborted format-only control scored 0.274, which is higher than both real GRPO seeds. The per-arm strict confidence intervals are in the evaluation summary files, but this review does not use them to claim significance. The honest statement is "GRPO did not hurt design and may have helped slightly."

**The selected seed is not the best seed on test.**
grpo_s1 won on dev, but grpo_s0 is slightly higher on test_id for both recovery (0.500 vs 0.489) and design (0.635 vs 0.629). The two seeds are close, which is reassuring. It also means the specific checkpoint choice does not matter much.

**The trained model is well below the teachers it learned from.**
- Recovery test_id: trained 0.489 vs teacher_search 0.657. Test_ood: 0.237 vs 0.444.
- Design test_id: trained 0.629 vs teacher_laplace 0.799. Test_ood: 0.269 vs 0.726.

Most design SFT targets came from the teacher (4873 teacher and 1127 oracle examples, before dedupe). The model has not caught up with its own data source.

**Out-of-distribution performance drops sharply.**
Recovery falls from 0.489 (test_id) to 0.237 (test_ood). Design falls from 0.629 to 0.269. The design teacher holds up much better out of distribution (0.799 to 0.726), so this drop is a weakness of the model, not just a harder split.

**A degenerate recovery strategy gets a non-trivial strict score.**
The "redo_everything" control scores 0.318 strict on recovery dev. It passed its mean-reward threshold, but that strict score is close to SFT's 0.386. GRPO's 0.542 is clearly above it, but SFT alone barely beats this trivial strategy on strict.

**Design strict and mean reward measure different things.**
The stored design reference completions score 0.994 strict but only 0.926 mean reward. The inflated-prediction control has the same strict score as the honest teacher (0.804), and only mean reward penalizes it. Design strict accuracy alone does not detect overconfident predictions.

**The headroom gate did not cleanly pass.**
The headroom gate table shows status "fail" for recovery and protocol, and "pending" for design. In both failures the base few-shot criterion was the failing item (base_fewshot_strict 0.000), and grpo_filter_kept is still "pending" for all three skills. Recovery was trained in the full run regardless. This should be documented explicitly and not left implicit.

**There is some latent overlap in recovery.**
Leakage checks passed, but recovery has 1 dev and 4 test_id exact latent duplicates against train, and the minimum latent distance is 0 on dev and test_id. That is small relative to n=500 and n=1000, and design has none. Protocol has heavy overlap (267/541/238), but protocol was not trained.

**Base and larger-model baselines are dev only, on smaller samples.**
Base Qwen3-4B was evaluated on n=100, not the full 500, and never on test_id or test_ood. Comparisons between the base and trained models are therefore dev only.

**Profiling has known gaps.**
- The Nsight GRPO profile used the HF rollout engine, not vLLM. Its 95.2% rollout share and 30.3 tokens/s do not represent real training throughput.
- The torch-profiler GRPO trace captured a single step that skipped the optimizer update because the group had no reward variance.
- The original profiling stage crashed because NVTX emission overlapped the torch profiler. Only a short rerun without NVTX succeeded.
- profile_summary.md reports step time as "None" for every run. The per-phase GRPO breakdown exists only in facts.md.

## What is genuinely demo-worthy

1. **Recovery: base 0.000 → SFT 0.339 → GRPO 0.489/0.500 on test_id, replicated over two seeds, with a format-only control that does not move.** This is a clean before/after story with a proper control.
2. **A 4B model with a LoRA beats untrained 7B and 8B models.** Those score 0.000 strict on dev for both skills, while the trained 4B model reaches a parse rate of 1.000.
3. **The reward-hacking and leakage harness.** All controls and adversarial checks passed, including the inflated-prediction penalty on design. This is arguably as valuable as the model result.
4. **The GRPO cost breakdown on the real (vLLM) runs.** A step takes about 55 s, of which about 43 s is forward/backward and about 11 s is rollout. Peak memory is about 42 GB, and mean GPU utilization is 83.9%. This shows where the time actually goes. The format-only run is the exception: rollout was 27.044 s of a 37.006 s step.
5. **Per-scenario closed-loop traces.** They show exactly where the loop breaks (protocol), which is honest and informative even though the loop did not succeed.

## What is NOT claimable

- **No "Nx improvement" claims.** The base strict score is 0.000 on recovery, so any ratio is meaningless. Report absolute strict scores instead.
- **No claim that GRPO meaningfully improves design.** The difference is small, the per-arm confidence intervals were not used to claim significance, and a format-only control matched or beat it on design test_ood.
- **No claim of a working closed loop.** The trained policy had 0/5 accepted rounds and failed protocol in all 5 scenarios ("protocol failed: plate not run"). Its mean final regret of 0.061 must not be presented as a closed-loop success. The heuristic policy (0.190) and the base policy (0.478 overall, but 0.829 → 0.598 in scenario 1) also reduced regret in round 2 without any accepted round. The files do not explain how regret falls in round 2 when round 1 was rejected, so this needs to be understood before any regret number is quoted.
- **No claim of a protocol skill.** Protocol was dropped after the pilot SFT gate failed (0% to 10%, below the +15 point gate).
- **No claim of strong generalization.** Out-of-distribution scores are 0.237 (recovery) and 0.269 (design), far below the teachers' 0.444 and 0.726.
- **No claim that the model matches or beats the teachers or oracle.** It does not, on any split.
- **No drug discovery, wet-lab, or real-instrument claims.** These are simulated tasks scored by a programmatic reward.
- **No claim of a latency improvement.** Trained recovery is slower per item than base (0.4298 vs 0.2738 s/item). Trained design is faster (0.1390 vs 0.1798 s/item), but the latency test used only 32 items.
- **No claim about scaling.** Only one model size was trained.

## Limitations

- One base model (Qwen3-4B) with LoRA, two trained skills, and two GRPO seeds.
- This review does not test whether the small design differences are statistically significant.
- Base and larger-model baselines are dev only, with n=100 or smaller.
- The closed-loop evaluation has only 5 scenarios, and the protocol skill it depends on is untrained.
- The headroom gate status was recorded as fail for recovery and pending for design, and the GRPO prompt filter result is still pending.
- The GRPO profiling traces (Nsight with the HF engine, torch profiler with one step and no optimizer update) do not represent the production training path.
- All tasks are synthetic and scored by a programmatic reward. Nothing here was validated on real lab hardware.
