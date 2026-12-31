# Profile summary

| Run | Stage | Steps | step s (mean) | tokens/s (mean) | peak GPU GB | rollout | score | fwd_bwd | opt |
|---|---|---|---|---|---|---|---|---|---|
| runs/showcase/full/grpo_format_s0 | grpo | 20 | None | 3830.8 | 42.533 | - | - | - | - |
| runs/showcase/full/grpo_s0 | grpo | 200 | None | 4059.4 | 42.881 | - | - | - | - |
| runs/showcase/full/grpo_s1 | grpo | 200 | None | 4119.2 | 42.131 | - | - | - | - |
| runs/showcase/full/sft | sft | 1500 | None | 5890.0 | 31.347 | - | - | - | - |
| runs/showcase/gpu_smoke/grpo | grpo | 2 | None | 1862.2 | 63.201 | - | - | - | - |
| runs/showcase/gpu_smoke/nsys_sft | sft | 2 | None | 7843.2 | 12.353 | - | - | - | - |
| runs/showcase/gpu_smoke/sft | sft | 3 | None | 8900.6 | 14.685 | - | - | - | - |
| runs/showcase/pilot/grpo | grpo | 8 | None | 3001.6 | 41.88 | - | - | - | - |
| runs/showcase/pilot/sft | sft | 450 | None | 5483.1 | 31.419 | - | - | - | - |
| runs/showcase/profile_grpo | grpo | 4 | None | 30.3 | 32.994 | - | - | - | - |
| runs/showcase/profile_grpo_torch_recovery | grpo | 1 | None | 17.5 | 18.836 | - | - | - | - |
| runs/showcase/profile_sft | sft | 6 | None | 5579.3 | 27.271 | - | - | - | - |
| runs/showcase/profile_sft_torch | sft | 2 | None | 5695.3 | 26.409 | - | - | - | - |
| runs/showcase/profile_sft_torch_recovery | sft | 2 | None | 4797.3 | 15.122 | - | - | - | - |

GPU sampling: utilization.gpu [%]: mean 83.9, p95 100.0, utilization.memory [%]: mean 45.7, p95 70.0, memory.used [MiB]: mean 49283.1, p95 69959.0, power.draw [W]: mean 543.4, p95 689.5, temperature.gpu: mean 52.9, p95 61.0

Nsight `nsys_grpo`: timeline `/home/ubuntu/showcase/labbench-posttrain/results/showcase/profile/nsys_grpo/showcase.nsys-rep` (present)
- :rollout: 2109.93 s over 4 ranges
- :fwd_bwd: 103.01 s over 4 ranges
- :opt: 1.66 s over 4 ranges
- :score: 0.66 s over 128 ranges
- CCCL:cub::DeviceReduce::Sum: 0.01 s over 384 ranges
- CCCL:cub::DeviceSelect::Flagged: 0.01 s over 384 ranges
- cuBLAS:cublasCreate_v2: 0.00 s over 2 ranges
- CCCL:cub::DeviceScan::InclusiveScan: 0.00 s over 2 ranges

Nsight `nsys_sft`: timeline `/home/ubuntu/showcase/labbench-posttrain/results/showcase/profile/nsys_sft/showcase.nsys-rep` (present)
- :fwd: 11.88 s over 48 ranges
- :LigerRMSNormFunction, seq = 0, op_id = 16045: 0.45 s over 1 ranges
- :aten::copy_, seq = 230688, op_id = 3036769: 0.40 s over 1 ranges
- :aten::is_nonzero, seq = 197045, op_id = 2546953: 0.21 s over 1 ranges
- :aten::item, seq = 197045, op_id = 2546954: 0.21 s over 1 ranges
- :aten::_local_scalar_dense, seq = 197045, op_id = 2546955: 0.21 s over 1 ranges
- :aten::item, seq = 197046, op_id = 2594386: 0.20 s over 1 ranges
- :aten::_local_scalar_dense, seq = 197046, op_id = 2594387: 0.20 s over 1 ranges
- :aten::is_nonzero, seq = 43253, op_id = 539273: 0.20 s over 1 ranges
- :aten::item, seq = 43253, op_id = 539274: 0.20 s over 1 ranges
- torch profiler `torch_grpo`: `/home/ubuntu/showcase/labbench-posttrain/results/showcase/profile/torch_grpo/trace.json` (chrome://tracing or Perfetto)
- torch profiler `torch_sft`: `/home/ubuntu/showcase/labbench-posttrain/results/showcase/profile/torch_sft/trace.json` (chrome://tracing or Perfetto)
