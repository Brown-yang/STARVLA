# Stage-Normalized VLA — Reproduction Scripts & Progress

[期刊复现指南（LIBERO-Spatial、Object、Goal、Long 和 RLBench）](../PAPER_REPRODUCTION.md)

Materialized, runnable bash pipeline for reproducing the final `snow_paper.pdf`
LIBERO-Goal experiments, with `current_idea_stage_normalized_vla.md` retained as
the earlier design record. Every training/eval/analysis command
lives in a documented script here so you can read it, modify it, and re-run it.
Downloaded model/data provenance and integrity anchors are recorded in
`examples/StageNormalizedVLA/DOWNLOAD_MANIFEST.md`.

All scripts default to the **starVLA** conda env for training/serving
(`/home/wy2025030152/.conda/envs/starVLA/bin/...`) and the dedicated LIBERO venv
(`playground/venvs/libero`) for the simulator client. Only **LIBERO** is
runnable on this machine — see "Benchmark gaps" below.

## Pipeline (run in order)

| Step | Script | What it does |
|---|---|---|
| 0 | `experiments/check_runtime_assets.py` | Preflight: VLM, datasets, annotations, fixed-H targets, BC checkpoint. |
| 1 | `scripts/train_stage_vla.sh <experiment>` | Train any variant (15 experiments, one dispatcher). Resumable. |
| 1a | `scripts/run_paper_training_queue.sh` | Train formal BC first, then sequentially train/evaluate all seven stage-aware Table 2/3 rows from that BC action head. |
| 2 | `scripts/run_libero_eval.sh` | Serve a checkpoint + run the LIBERO client; writes task/episode JSONL. |
| optional | `scripts/run_bc_eval_chain.sh` | Resume a three-seed diagnostic of the downloaded 4-in-1 BC reference; not a paper method row. |
| 3 | `scripts/analyze_results.sh` | Normalize eval JSONL → paper-result CSV. |
| optional | `scripts/finalize_bc_baseline.sh` | Aggregate a completed three-seed 4-in-1 reference diagnostic, not the paper BC row. |
| 3b | `experiments/build_final_paper_tables.py` | Require all eight method aggregates and write strict Table 2/3 CSVs. |
| gate | `experiments/verify_stage_flow_warmup.py` | Prove that reward weighting switches on after step 1000 with finite, clamped weights. |
| gate | `scripts/smoke_first_stage_checkpoint.sh` | At step 5000, serve the formal checkpoint and require a rollout plus online stage predictions. |
| diagnostic | `scripts/evaluate_flow_stability_curve.sh` | Evaluate Full/No-prox at 20/40/60/80/100% training progress (10 tasks x 10 trials x 3 seeds). |
| diagnostic | `scripts/evaluate_qualitative_rollouts.sh` | Save four Full-method videos, online stage JSONL, and only genuinely predicted stage frames for Figure 7. |
| watchdog | `scripts/run_paper_diagnostics.sh` + `watch_paper_diagnostics.sh` | Wait for the formal queue and guarantee delayed Figure 6/7 post-processing even if the original queue predates those steps. |

```bash
# 0. preflight (full SPF)
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/check_runtime_assets.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --require-spf --require-complete-annotations \
  --bc-checkpoint playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt

# 1. train (list all variants)
bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh --list
bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh stage_normalized_wm_full_spf

# 2. eval a checkpoint on LIBERO (10 tasks x NUM_TRIALS)
CKPT=playground/Checkpoints/stage_normalized_wm_full_spf/checkpoints/steps_5000_pytorch_model.pt \
  NUM_TRIALS=50 SEED=42 bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh

# 3. eval logs -> CSV
EXP=stage_normalized_wm_full_spf SUITE=libero_goal CKPT_NAME=steps_5000_pytorch_model \
  bash examples/StageNormalizedVLA/scripts/analyze_results.sh

# 4. final paper aggregate after seeds 42/43/44 are complete
python examples/StageNormalizedVLA/experiments/aggregate_libero_bootstrap.py \
  --input playground/Checkpoints/<run-seed42>/results/libero_goal/<checkpoint> \
  --input playground/Checkpoints/<run-seed43>/results/libero_goal/<checkpoint> \
  --input playground/Checkpoints/<run-seed44>/results/libero_goal/<checkpoint> \
  --method full_sg_prox --output paper/results/full_sg_prox_bootstrap.json
```

The aggregate command is strict by default: it refuses to report a paper row
unless it finds 10 tasks, 50 episodes per task, and three seeds. Its 95%
interval uses a seed-resampled, task-stratified episode bootstrap rather than a
single-run normal approximation.

Evaluation is restart-stable: every episode derives an independent inference
seed from `(training/evaluation seed, task id, episode index)`, and every fresh
action chunk increments that seed deterministically. The client sends it to the
model server, the server isolates Torch RNG state for that request, and each
episode also reseeds the simulator, Python, and NumPy. Each `episode_result`
records both `episode_inference_seed_base` and `simulator_episode_seed`.
Consequently, skipping already-completed episodes after an interrupted run
cannot change either model sampling or the simulator RNG stream for the
remaining episodes.

The PDF specifies the common action horizon and rollout budget but does not
state the DDIM or action-ensemble settings. The runnable reproduction records
its explicit implementation choice in every episode row: DDIM with 10 steps,
no action ensembling, 300 policy steps for LIBERO-Goal, and 10 initial
stabilization steps. The evaluator executes each predicted action chunk from
its cache before replanning. The formal queue rejects a result grid if any row
is missing or disagrees with this protocol evidence.

The first-checkpoint smoke artifact also records actual model/trainer-state
bytes and projects storage for all 24 runs (eight methods x three seeds) at the configured 5k interval. The
filesystem currently reports ample shared capacity, but `quota` is unavailable,
so this measured projection is the authoritative warning for any user limit.

The formal queue uses run ids of the form `<method>_seed<seed>`.  Old pilot or
published-reference run ids are diagnostic-only and are never consumed as
formal paper rows.

The persistent paper queue is deliberately fail-closed: it trains the formal
Goal-only BC first for independent seeds 42/43/44 and requires each model,
trainer state, and committed 100k summary marker before its seed-matched
stage-aware method can start. It evaluates every checkpoint with its matching seed and
strictly verifies 10 tasks x 50 unique episodes per seed, then verifies the
100k completion artifact after each of the eight required runs. Training and
evaluation retry up to five times through their native checkpoint/episode
resume paths; an independent tmux watchdog recreates the queue session if it
disappears. Checkpoint publication is atomic, and resume ignores a model file
unless its matching trainer state is also present, so a half-written save
cannot silently reset AdamW. A persistently failing or partial run still stops
before aggregation. After all three seeds pass, the queue writes
`paper/results/<method>_bootstrap.json` before starting the next method.

## Overall reproduction progress

Legend: ✅ done · 🟡 in progress · ⬜ not started · 🚫 blocked (infra missing)

### By contribution

| Contribution (weight) | Code | Training | Eval / result |
|---|:--:|:--:|:--:|
| 1 — Stage-Normalized Latent World Model (70%) | ✅ | 🟡 (formal three-seed BC runs first; stage-aware rows queued) | ⬜ |
| 2 — Stage-Guided Proximal Flow Optimization (20%) | ✅ | ⬜ (seed-matched formal BC initialization queued) | ⬜ |
| 3 — Video-LLM Stage Supervision (10%) | ✅ | LIBERO annotations ✅ (canonical+uniform+coarse); oracle ⬜ | ⬜ |

### By experiment

The final paper tables require eight method rows: a same-data/schedule GR00T BC
baseline plus seven Stage-Normalized variants. The downloaded 4-in-1 BC is the
diagnostic external reference only; every stage-aware run uses its seed-matched
fresh formal Goal-only BC action head. The dispatcher also exposes
tracker/history, confidence, beta, and proximal-weight sensitivity runs from
the design document; those are extended diagnostics rather than prerequisites
for Tables 2 and 3.

| Experiment | Trained | Eval'd |
|---|:--:|:--:|
| `stage_normalized_wm_full_spf` (= full method) | ⬜ queued after formal BC and other ablations | ⬜ |
| `qwen_gr00t_bc_baseline` | 🟡 formal Goal-only 100k run starts first; fresh action head | ⬜ follows training; published 4-in-1 seed-42 diagnostic is 481/500 |
| `stage_normalized_wm`, `fixed_horizon_wm`, `stage_condition_only` | ⬜ | ⬜ |
| `uniform_stage_source`, `coarse_phase_source` | ⬜ queued | ⬜ |
| `oracle_stage_source` extended diagnostic | 🚫 original/human oracle annotations unavailable | 🚫 |
| `stage_flow_without_proximal`, `stage_tracker_current_only` | ⬜ | ⬜ |
| `confidence_filter_02/05`, `spf_beta_05/20`, `spf_prox_001/010` | ⬜ | ⬜ |

### By research question

| RQ | Question | Status |
|---|---|---|
| RQ1 | stage-normalized > fixed-horizon target | ⬜ needs both runs + eval |
| RQ2 | goal-token conditioning > stage-label conditioning | ⬜ |
| RQ3 | stage-guided reward weighting > target conditioning alone | ⬜ |
| RQ4 | proximal reference term stabilizes flow fine-tuning | ⬜ (no-proximal + λ sweep) |
| RQ5 | Video-LLM stages > uniform/coarse partitions | ⬜ (annotations ready, training/eval ⬜) |
| RQ6 | online tracker recovers offline stages during rollout | ⬜ |

### Result artifacts

Schema templates under `examples/StageNormalizedVLA/results_schema/` remain
header-only by design. Live gates and diagnostic references are under
`paper/results/`; the formal Table 2/3 rows remain pending. A continuously
refreshed per-run snapshot is available at
`paper/results/runtime_gates/reproduction_status.json`.

## Evaluation scope

- **LIBERO-Goal**: ✅ training data and official simulator are installed; the
  headless EGL reset gate passes for all-suite construction (10 tasks).
- **Real robot**: requires the paper's DOBOT Nova2, cameras, GELLO-style
  teleoperation device, calibration, and task objects; software-only checks do
  not constitute reproduction of Table 1.

CALVIN and RLBench appeared in the earlier idea document but are not benchmark
requirements of the final `snow_paper.pdf`.

## Fidelity notes for the supplied paper/assets

- The downloaded `Qwen2.5-VL-GR00T-LIBERO-4in1` checkpoint is diagnostic-only.
  Its completed seed-42 evaluation scored 481/500 (96.2%), far from the
  paper's 55.1% BC row, proving it cannot initialize the formal baseline.
  The paper queue trains `qwen_gr00t_bc_baseline` with a fresh action head on
  the same LIBERO-Goal data/schedule, then uses its final action head as the
  common initialization and SPF reference. Downloaded-checkpoint rollouts are
  stored only under `paper/results/diagnostics/`.
- The paper states that offline boundaries came from the hosted Qwen3-VL API,
  but no API credentials or original annotation artifact were supplied. The
  runnable reproduction uses the downloaded local Qwen3-VL-4B model and keeps
  its resulting annotations as a separate, auditable artifact. This is a
  deliberate execution substitute, not a claim of bit-identical annotation.
- The PDF reports a “multi-stage SR” but does not enumerate the task IDs in
  that subset. A subset must not be inferred silently when producing Table 2.
- The evaluation protocol says “50 rollouts per task and three seeds” but does
  not explicitly distinguish training from simulator seeds. The formal queue
  uses the stricter interpretation: three independently trained checkpoints
  per method (42/43/44), each evaluated for 50 rollouts on all ten tasks.
- The PDF reports “stage error” without defining its formula or supplying
  simulator-side oracle stages. Training-demonstration IDs cannot be aligned
  with simulator rollout IDs, and the analyzer now rejects that mismatch.
- Figure 6 abbreviates the six stages as `App./Con./Gra./Man./Tra./Rel.`, while
  Figure 7 labels the fourth stage `Lift`. The implementation retains
  `manipulate` at stage ID 3 and records this paper-level naming ambiguity.
