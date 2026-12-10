# Stage-Normalized VLA — Reproduction Scripts & Progress

[期刊复现指南：LIBERO-Long、RLBench、配对评测及录像](../PAPER_REPRODUCTION.md)

Materialized, runnable bash pipeline for reproducing
`current_idea_stage_normalized_vla.md`. Every training/eval/analysis command
lives in a documented script here so you can read it, modify it, and re-run it.

All scripts assume the **VLA_JEPA** conda env for training/serving
(`/opt/miniconda/envs/VLA_JEPA/bin/...`) and the dedicated LIBERO venv
(`playground/venvs/libero`) for the simulator client. Only **LIBERO** is
runnable on this machine — see "Benchmark gaps" below.

## Pipeline (run in order)

| Step | Script | What it does |
|---|---|---|
| 0 | `experiments/check_runtime_assets.py` | Preflight: VLM, datasets, annotations, fixed-H targets, BC checkpoint. |
| 1 | `scripts/train_stage_vla.sh <experiment>` | Train any variant (15 experiments, one dispatcher). Resumable. |
| 2 | `scripts/run_libero_eval.sh` | Serve a checkpoint + run the LIBERO client; writes task/episode JSONL. |
| 3 | `scripts/analyze_results.sh` | Normalize eval JSONL → paper-result CSV. |

```bash
# 0. preflight (full SPF)
/opt/miniconda/envs/VLA_JEPA/bin/python \
  examples/StageNormalizedVLA/experiments/check_runtime_assets.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --require-spf --require-complete-annotations \
  --bc-checkpoint playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt

# 1. train (list all variants)
bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh --list
bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh stage_normalized_wm_full_spf

# 2. eval a checkpoint on LIBERO (10 tasks x NUM_TRIALS)
CKPT=playground/Checkpoints/stage_normalized_wm_full_spf/checkpoints/steps_5000_pytorch_model.pt \
  NUM_TRIALS=20 bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh

# 3. eval logs -> CSV
EXP=stage_normalized_wm_full_spf SUITE=libero_goal CKPT_NAME=steps_5000_pytorch_model \
  bash examples/StageNormalizedVLA/scripts/analyze_results.sh
```

> The currently-running main job uses `run_id=stage_qwen25_full_spf_seed42`
> (launched via `examples/StageNormalizedVLA/run_qwen25_full_spf_train.sh`,
> which is equivalent to `train_stage_vla.sh stage_normalized_wm_full_spf` with
> a fixed seed/run id). `train_stage_vla.sh` is the general dispatcher for the
> remaining 14 ablation variants.

## Overall reproduction progress

Legend: ✅ done · 🟡 in progress · ⬜ not started · 🚫 blocked (infra missing)

### By contribution

| Contribution (weight) | Code | Training | Eval / result |
|---|:--:|:--:|:--:|
| 1 — Stage-Normalized Latent World Model (70%) | ✅ | 🟡 (full-SPF run live; `stage_normalized_wm` & `fixed_horizon_wm` ⬜) | ⬜ |
| 2 — Stage-Guided Proximal Flow Optimization (20%) | ✅ | 🟡 (full-SPF live; β/λ sweeps & no-proximal ⬜) | ⬜ |
| 3 — Video-LLM Stage Supervision (10%) | ✅ | LIBERO annotations ✅ (canonical+uniform+coarse); oracle ⬜ | ⬜ |

### By experiment (15 training variants)

| Experiment | Trained | Eval'd |
|---|:--:|:--:|
| `stage_qwen25_full_spf_seed42` (= full method) | 🟡 ~0.7% (step ~670/100k) | ⬜ |
| `qwen_gr00t_bc_baseline` | ⬜ (external BC ckpt exists, but pipeline-trained ⬜) | 🟡 partial: libero_goal 2/10 tasks, stopped |
| `stage_normalized_wm`, `fixed_horizon_wm`, `stage_condition_only` | ⬜ | ⬜ |
| `uniform/coarse/oracle_stage_source` | ⬜ (oracle annotations not built) | ⬜ |
| `stage_flow_without_proximal`, `stage_tracker_current_only` | ⬜ | ⬜ |
| `confidence_filter_02/05`, `spf_beta_05/20`, `spf_prox_001/010` | ⬜ | ⬜ |

### By research question

| RQ | Question | Status |
|---|---|---|
| RQ1 | stage-normalized > fixed-horizon target | ⬜ needs both runs + eval |
| RQ2 | larger gain on long-horizon chains (CALVIN) | 🚫 no CALVIN data/sim |
| RQ3 | larger gain on contact-rich stages (RLBench) | 🚫 RLBench data only, no sim |
| RQ4 | SPF > stage-target conditioning alone | ⬜ |
| RQ5 | proximal regularization stabilizes flow | ⬜ (no-proximal + λ sweep) |
| RQ6 | Video-LLM stages > uniform/coarse | ⬜ (annotations ready, training/eval ⬜) |

### Result artifacts

All `examples/StageNormalizedVLA/results_schema/*.csv` are header-only (0 data
rows). `paper/results/` does not exist yet — created on first `analyze_results.sh`.

## Benchmark gaps (must state in the paper)

- **LIBERO**: ✅ data + simulator (`playground/venvs/libero`, `ThirdParty/LIBERO`). The only runnable benchmark here.
- **RLBench**: 🚫 LeRobot training data exists (3 tasks) but no PyRep/CoppeliaSim → cannot evaluate.
- **CALVIN**: 🚫 no data, no simulator → cannot train or evaluate.

The paper's headline benchmarks are CALVIN + RLBench; current reproduction is
**LIBERO-only**. Reporting must flag this.
