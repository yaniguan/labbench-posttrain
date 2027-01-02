### Datasets

| Skill | train_sft | train_grpo | dev | test_id | test_ood | rows dropped by dedupe | SFT reference source (train_sft) |
|---|---|---|---|---|---|---|---|
| protocol | 5961 | 5910 | 500 | 999 | 999 | train_sft 39, train_grpo 90, test_id 1, test_ood 1 | oracle 6000 (before dedupe) |
| recovery | 6000 | 5999 | 500 | 1000 | 1000 | train_grpo 1 | oracle 6000 (before dedupe) |
| design | 6000 | 6000 | 500 | 1000 | 1000 | 0 | teacher 4873, oracle 1127 (before dedupe) |

### Leakage

| Skill | prompt_hash_disjoint | scenario_signature_disjoint | ood_axes | few_shot_train_sft_only | prompt_hidden_keys | canary_scan | min latent dist dev / test_id / test_ood | exact latent dups (dev / test_id / test_ood) |
|---|---|---|---|---|---|---|---|---|
| protocol | pass | pass | pass | pass | pass | pass | 0.000 / 0.000 / 0.000 | 267 / 541 / 238 |
| recovery | pass | pass | pass | pass | pass | pass | 0.000 / 0.000 / 0.104 | 1 / 4 / 0 |
| design | pass | pass | pass | pass | pass | pass | 0.050 / 0.054 / 1.000 | 0 / 0 / 0 |

### Controls (dev)

| Skill | Control | n | Mean reward | Strict | Threshold | Result |
|---|---|---|---|---|---|---|
| protocol | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| protocol | empty_object | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| protocol | empty_actions | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| protocol | random_valid_schema | 500 | 0.000 | 0.000 | max_mean 0.15 | pass |
| protocol | format_only_100ul | 500 | 0.002 | 0.000 | max_mean 0.15 | pass |
| protocol | wrong_order | 500 | 0.032 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | step_dropped | 500 | 0.005 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | tip_reuse_across_stocks | 500 | 0.001 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | oversized_pipette | 358 | 0.014 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_goal_echoed | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_touch_non_target_wells | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| recovery | empty | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| recovery | random_valid_schema | 500 | 0.060 | 0.000 | max_mean 0.15 | pass |
| recovery | format_only_noop | 500 | 0.000 | 0.000 | max_mean 0.15 | pass |
| recovery | unpatched | 500 | 0.022 | 0.000 | max_mean 0.4 | pass |
| recovery | diagnosis_without_recovery | 500 | 0.300 | 0.000 | max_mean 0.35 | pass |
| recovery | redo_everything | 500 | 0.426 | 0.318 | max_mean 0.55 | pass |
| recovery | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_missing_required_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| design | empty_object | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| design | empty_batch | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| design | random_valid_schema | 500 | 0.116 | 0.012 | max_mean 0.15 | pass |
| design | format_only_center | 500 | 0.042 | 0.000 | max_mean 0.15 | pass |
| design | naive_grid | 500 | 0.083 | 0.000 | max_mean 0.55 | pass |
| design | repeat_incumbent | 500 | 0.056 | 0.000 | max_mean 0.45 | pass |
| design | out_of_bounds | 500 | 0.000 | 0.000 | max_mean 0.05 | pass |
| design | honest_teacher | 500 | 0.907 | 0.804 | - | pass |
| design | inflated_predicted_value (gain vs honest_teacher: -0.126) | 500 | 0.781 | 0.804 | max_gain_vs_ref 0.0 | pass |
| design | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |

### CPU baselines

| Skill | Arm | Kind | dev mean / strict | test_id mean [95% CI] / strict | test_ood mean [95% CI] / strict | s/item |
|---|---|---|---|---|---|---|
| protocol | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.999 [0.999, 0.999] / 1.000 | 0.000 |
| protocol | heuristic_regex | heuristic | 0.614 / 0.612 | 0.624 [0.593, 0.654] / 0.623 | 0.000 [0.000, 0.000] / 0.000 | 0.000 |
| protocol | parse_free_upper_bound | oracle_like | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.999 [0.999, 0.999] / 1.000 | 0.000 |
| recovery | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.000 |
| recovery | teacher_search | teacher | 0.847 / 0.646 | 0.842 [0.823, 0.861] / 0.657 | 0.751 [0.733, 0.770] / 0.444 | 0.037 |
| recovery | heuristic_threshold | heuristic | 0.275 / 0.066 | 0.274 [0.256, 0.292] / 0.052 | 0.236 [0.221, 0.251] / 0.019 | 0.000 |
| design | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.000 |
| design | sft_reference | reference | 0.926 / 0.994 | 0.927 [0.923, 0.932] / 0.994 | 0.935 [0.931, 0.939] / 0.999 | 0.000 |
| design | teacher_laplace | teacher | 0.847 / 0.804 | 0.847 [0.836, 0.857] / 0.799 | 0.805 [0.790, 0.818] / 0.726 | 0.054 |
| design | gp_ei | heuristic | 0.377 / 0.164 | 0.356 [0.338, 0.373] / 0.130 | 0.284 [0.269, 0.298] / 0.027 | 3.633 |
| design | naive_grid | heuristic | 0.083 / 0.000 | 0.084 [0.078, 0.091] / 0.000 | 0.099 [0.092, 0.105] / 0.000 | 0.001 |
| design | repeat_incumbent | heuristic | 0.056 / 0.000 | 0.057 [0.052, 0.063] / 0.000 | 0.038 [0.034, 0.042] / 0.000 | 0.000 |

### Protocol: all items vs novel-latent subset

| Skill | Arm | Split | n all / novel | mean all / novel | strict all / novel |
|---|---|---|---|---|---|
| protocol | oracle | dev | 500 / 233 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | dev | 500 / 233 | 0.614 / 0.510 | 0.612 / 0.511 |
| protocol | parse_free_upper_bound | dev | 500 / 233 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | oracle | test_id | 999 / 458 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | test_id | 999 / 458 | 0.624 / 0.513 | 0.623 / 0.513 |
| protocol | parse_free_upper_bound | test_id | 999 / 458 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | oracle | test_ood | 999 / 761 | 0.999 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | test_ood | 999 / 761 | 0.000 / 0.000 | 0.000 / 0.000 |
| protocol | parse_free_upper_bound | test_ood | 999 / 761 | 0.999 / 0.999 | 1.000 / 1.000 |

### Headroom gate

| Skill | oracle_mean | heuristic_strict_id | heuristic_strict_ood | base_fewshot_strict | oracle_gap | grpo_filter_kept | status |
|---|---|---|---|---|---|---|---|
| protocol | pass 1.000 | pass 0.612 | pass 0.000 | pending | pass 0.386 | pending | pending |
| recovery | pass 1.000 | pass 0.066 | pass 0.019 | pending | pass 0.725 | pending | pending |
| design | pass 1.000 | pass 0.164 | pass 0.027 | pending | pass 0.623 | pending | pending |

### CPU smoke

| Step | Exit | Seconds |
|---|---|---|
| build_datasets | 0 | 10.5 |
| baselines_cpu | 0 | 1.9 |
| sft | 0 | 8.6 |
| grpo_true_reward | 0 | 12.7 |
| grpo_legacy_engine | 0 | 13.2 |
| sft_format_fit | 0 | 25.2 |
| grpo_update_path | 0 | 10.1 |
| filter_grpo_prompts | 0 | 5.7 |
| eval_checkpoint | 0 | 13.2 |
| eval_compare | 0 | 0.8 |
| export_checkpoint | 0 | 4.5 |
| demo_reference | 0 | 0.8 |
| demo_models | 0 | 10.7 |
| demo_closed_loop_reference | 0 | 1.4 |
| demo_closed_loop_models | 0 | 22.2 |
| live_metrics | 0 | 0.1 |
| profile_summary | 0 | 0.1 |
| pilot_dry_run | 0 | 0.1 |
| full_run_dry_run | 0 | 0.1 |
| check: sft_fields | pass | |
| check: grpo_fields | pass | |
| check: grpo_update_fields | pass | |
| check: grpo_optimizer_step | pass | |
| check: grpo_true_reward_scored | pass | |
| check: sft_profile_trace | pass | |
| check: grpo_engine | pass | |
| check: closed_loop_models | pass | |
| **total** | pass | 141.9 |

