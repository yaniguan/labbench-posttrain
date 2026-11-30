# 6-Method Branched Post-Training GPU Benchmark — `bioprobench` (`Qwen/Qwen3-1.7B`)

- **Hardware**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g34` job `3439651`)
- **Seeds**: `[0, 1, 2]` | **Handoff Invariant**: All 5 downstream branches (`dpo`, `mpo`, `tropd`, `ppo`, `grpo`) fork from the identical per-seed frozen `SFT` checkpoint (`branch_from_sft=True`).

| Method | BioProBench Macro (`mean +/- std`) | PQA | ORD | ERR | LAB-Bench Transfer (`mean +/- std`) | ProtocolQA | CloningScenarios | Mean KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3-1.7B` | `0.2143` | `0.3969` | `0.1135` | `0.1325` | `0.1094` | `0.0370` | `0.1818` | `0.0000` |
| `sft` | `0.2863 +/- 0.0049` | `0.3538` | `0.2575` | `0.2476` | `0.0448 +/- 0.0095` | `0.0895` | `0.0000` | `0.0000` |
| `dpo` | `0.2841 +/- 0.0147` | `0.3520` | `0.2390` | `0.2614` | `0.0417 +/- 0.0038` | `0.0833` | `0.0000` | `0.0303` |
| `mpo` | `0.2540 +/- 0.0367` | `0.3600` | `0.2270` | `0.1749` | `0.0293 +/- 0.0058` | `0.0586` | `0.0000` | `0.0000` |
| `tropd` | `0.2954 +/- 0.0028` | `0.3653` | `0.2629` | `0.2580` | `0.0448 +/- 0.0058` | `0.0895` | `0.0000` | `0.0007` |
| `ppo` | `0.2782 +/- 0.0048` | `0.3310` | `0.2575` | `0.2459` | `0.0386 +/- 0.0044` | `0.0772` | `0.0000` | `0.0029` |
| `grpo` | `0.2961 +/- 0.0064` | `0.3782` | `0.2588` | `0.2513` | `0.0452 +/- 0.0084` | `0.0802` | `0.0101` | `0.0017` |
