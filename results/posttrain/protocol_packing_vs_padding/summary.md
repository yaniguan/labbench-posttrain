# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`Qwen/Qwen3-1.7B`)

- **Model**: `Qwen/Qwen3-1.7B` (`BF16 + PEFT LoRA r=16, alpha=32`, `enable_thinking=False`)
- **Seeds**: `[0, 1, 2]` (`SplitGuard` `0fd85371e4212708`, `0` train/test/LAB-Bench overlap, `bioenvs.audit` passed: `True`)
- **Hoffman2 Hardware Provenance** (all speedup ratios and Iso-Wall-Clock budgets matched strictly within-seed on identical physical GPUs):
  - **Suite 1 (`BioProBench` All-Protocols SFT)**: s0: `NVIDIA A100-SXM4-40GB` (`g15`), s1: `NVIDIA RTX A6000` (`g14`), s2: `NVIDIA RTX A6000` (`g14`)
  - **Suite 2A (`Operator` SFT)**: s0: `NVIDIA L40S` (`g19`), s1: `NVIDIA L40S` (`g19`), s2: `NVIDIA L40S` (`g19`)
  - **Suite 2B (`BioProBench` `SFT -> DPO`)**: s0: `NVIDIA L40S` (`g19`), s1: `NVIDIA H200` (`g32`), s2: `NVIDIA L40S` (`g19`)

## 1. Suite 1A -- Iso-Epoch (`3` Full Epochs, `PQA + ORD + ERR + GEN`, `n_train = 1,198`)

| Mode | Pad Waste (%) | Active `tok/s` | Speedup vs Global Pad | Wall (s) | Peak VRAM (GiB) | Val Seq NLL (PQA / GEN) | BioProBench Test Macro (4-Task) | PQA | ORD | ERR | GEN | LAB-Bench Macro (`n=216`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base | -- | -- | -- | -- | -- | `2.030 / 3.370` | `0.1876` | `0.3770` | `0.1141` | `0.1325` | `0.1268` | `0.0822` |
| `naive_global_pad` | `72.1%` | `1416` | `1.00x` | `816.2` | `25.17` | `0.077 / 1.706` | `0.3549 +/- 0.0327` | `0.5585` | `0.4332` | `0.3094` | `0.1185` | `0.0167 +/- 0.0127` |
| `naive_dynamic_pad` | `31.2%` | `3499` | `2.54x` | `315.7` | `25.17` | `0.079 / 1.706` | `0.3532 +/- 0.0245` | `0.5585` | `0.4397` | `0.2971` | `0.1177` | `0.0690 +/- 0.0489` |
| `naive_concat_unmasked` | `2.1%` | `4094` | `2.90x` | `281.0` | `25.04` | `0.076 / 1.692` | `0.3518 +/- 0.0172` | `0.5718` | `0.4266` | `0.2865` | `0.1224` | `0.0911 +/- 0.1288` |
| `protocol_pack_tok_norm` | `2.1%` | `4038` | `2.85x` | `284.5` | `25.05` | `0.076 / 1.708` | `0.3552 +/- 0.0140` | `0.5619` | `0.4294` | `0.3042` | `0.1255` | `0.0194 +/- 0.0207` |
| `protocol_pack_seq_norm` | `2.1%` | `4020` | `2.84x` | `285.4` | `25.05` | `0.084 / 1.676` | `0.3432 +/- 0.0203` | `0.5718` | `0.4206` | `0.2570` | `0.1233` | `0.0949 +/- 0.0961` |

## 2. Suite 1B -- Iso-Wall-Clock GPU Time (Matched GPU Seconds per Seed)

| Mode | Budgets (s) | Epochs Reached | Steps Reached | Active `tok/s` | BioProBench Test Macro (4-Task) | PQA | ORD | ERR | GEN | LAB-Bench Macro (`n=216`) | ProtocolQA (`108`) | Cloning (`33`) | SeqQA (`75`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_global_pad` | `272.1` | `1.00` | `75` | `1415` | `0.3250 +/- 0.0020` | `0.4856` | `0.3981` | `0.2994` | `0.1171` | `0.1023 +/- 0.0724` | `0.1512` | `0.1111` | `0.0444` |
| `naive_dynamic_pad` | `272.1` | `2.55` | `191` | `3492` | `0.3565 +/- 0.0093` | `0.5718` | `0.4267` | `0.3078` | `0.1198` | `0.0264 +/- 0.0122` | `0.0185` | `0.0606` | `0.0000` |
| `naive_concat_unmasked` | `272.1` | `2.91` | `218` | `4102` | `0.3589 +/- 0.0046` | `0.5783` | `0.4325` | `0.2983` | `0.1264` | `0.0885 +/- 0.1251` | `0.1204` | `0.0606` | `0.0844` |
| `protocol_pack_tok_norm` | `272.1` | `2.88` | `215` | `4043` | `0.3653 +/- 0.0157` | `0.5784` | `0.4327` | `0.3277` | `0.1226` | `0.0307 +/- 0.0224` | `0.0093` | `0.0606` | `0.0222` |
| `protocol_pack_seq_norm` | `272.1` | `2.86` | `214` | `4025` | `0.3741 +/- 0.0089` | `0.5685` | `0.4468` | `0.3681` | `0.1132` | `0.0731 +/- 0.0730` | `0.0772` | `0.1111` | `0.0311` |

## 3. Suite 2A -- `Operator` Protocol-to-Action & Waypoint SFT (`data/v0/tasks/sft_test.jsonl` + `check_constraints.py`)

| Mode | Pad Waste (%) | Active `tok/s` | Speedup | Held-Out Token NLL | Held-Out Seq NLL | `protocol2actions` Schema Valid | `check_constraints.py` Pass Rate | Combined Validity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base | -- | -- | -- | `1.8404` | `1.1136` | `0.0000` | `0.4375` | `0.2188` |
| `naive_global_pad` | `69.8%` | `2197` | `1.00x` | `0.0937 +/- 0.0005` | `0.0994 +/- 0.0041` | `0.9250 +/- 0.0000` | `0.0069 +/- 0.0098` | `0.4660 +/- 0.0049` |
| `naive_dynamic_pad` | `45.4%` | `4380` | `1.99x` | `0.0957 +/- 0.0008` | `0.1032 +/- 0.0034` | `0.9250 +/- 0.0000` | `0.0069 +/- 0.0098` | `0.4660 +/- 0.0049` |
| `naive_concat_unmasked` | `5.2%` | `6277` | `2.86x` | `0.0974 +/- 0.0107` | `0.0845 +/- 0.0146` | `0.9208 +/- 0.0059` | `0.0069 +/- 0.0098` | `0.4639 +/- 0.0069` |
| `protocol_pack_tok_norm` | `5.2%` | `6210` | `2.83x` | `0.0945 +/- 0.0021` | `0.1019 +/- 0.0083` | `0.9250 +/- 0.0000` | `0.0000 +/- 0.0000` | `0.4625 +/- 0.0000` |
| `protocol_pack_seq_norm` | `5.2%` | `6180` | `2.81x` | `0.1305 +/- 0.0080` | `0.1457 +/- 0.0178` | `0.9208 +/- 0.0059` | `0.0000 +/- 0.0000` | `0.4604 +/- 0.0029` |

## 4. Suite 2B -- `BioProBench` Preference `DPO` (`SFT -> DPO`, Frozen SFT Anchor)

| DPO Mode | Pad Waste (%) | Active `tok/s` | Speedup vs Dynamic Pad | Val DPO Loss | Val Pref Margin (`beta * delta`) | Val Pref Acc | Ref Unchanged | BioProBench Test Macro | LAB-Bench Macro |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `naive_dynamic_pad` | `21.1%` | `2705` | `1.00x` | `0.4479 +/- 0.0326` | `1.0580 +/- 0.1149` | `0.7937 +/- 0.0265` | `True` | `0.3678 +/- 0.0141` | `0.1517 +/- 0.1074` |
| `naive_concat_unmasked` | `0.0%` | `3617` | `1.48x` | `0.5260 +/- 0.0019` | `0.6091 +/- 0.0065` | `0.7000 +/- 0.0051` | `True` | `0.3668 +/- 0.0244` | `0.1474 +/- 0.1087` |
| `protocol_pack_dpo` | `0.0%` | `3140` | `1.22x` | `0.4478 +/- 0.0284` | `1.0498 +/- 0.1007` | `0.7979 +/- 0.0383` | `True` | `0.3712 +/- 0.0118` | `0.1559 +/- 0.1121` |
| `protocol_pack_seq_norm` | `0.0%` | `5405` | `4.20x` | `0.5342 +/- 0.0090` | `0.4203 +/- 0.0299` | `0.8750 +/- 0.0051` | `True` | `0.3600 +/- 0.0079` | `0.1721 +/- 0.1229` |
