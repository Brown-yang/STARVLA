# Stage-Normalized VLA Reproduction Audit

This file maps `current_idea_stage_normalized_vla.md` to the project-level
implementation. It is intended as the checklist for continuing the reproduction
on a machine with full project dependencies, datasets, and checkpoints.

## Implemented Mapping

| Idea requirement | Project artifact | Notes |
|---|---|---|
| Stage-normalized latent target `delta z_t^K = z_end(K) - z_t` | `starVLA/model/modules/world_model/stage_normalized.py` | `StageNormalizedWorldModel` predicts `predicted_delta`, `predicted_goal`, and optional `stage_loss` against a stage-boundary target. |
| Fixed-horizon target baseline | `starVLA/model/framework/VLM4A/QwenStageGR00T.py` and `examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml` | Set `framework.stage_world_model.target_mode: fixed_horizon` and enable `datasets.vla_data.fixed_horizon_target`. |
| Keep VLM backbone unchanged | `starVLA/model/framework/VLM4A/QwenStageGR00T.py` | The Qwen interface is used as-is. Stage-goal tokens are appended only to the action-side cross-attention context. |
| Action-side stage target conditioning | `Qwen_Stage_GR00T._append_stage_tokens` | The predicted stage-goal token enters the GR00T flow action head context, not the upstream Qwen token stream. |
| Online stage tracker | `StageNormalizedWorldModel.stage_tracker` | A GRU consumes `z_{t-m:t}`; training history comes from LeRobot offsets, inference history is supplied by the policy client, and partial teacher forcing reduces oracle-stage exposure bias. |
| Predicted-stage rollout observability | `Qwen_Stage_GR00T.predict_action`, `PolicyServerWrapper`, CALVIN evaluator | Stage diagnostics survive the websocket boundary and are written to `predicted_stage_rollout.jsonl`. |
| Stage-progress reward | `StageNormalizedWorldModel.stage_progress_reward` | Computes latent progress reward from predicted action-conditioned transition and stage goal. |
| Action-conditioned dynamics `D(z_t, a)` | `StageNormalizedWorldModel.dynamics_predictor` | Separate from the stage-goal predictor so demonstration actions cannot leak into action-side goal conditioning. Supervised by fixed-H observation latents. |
| Stage-guided proximal flow optimization | `starVLA/model/modules/action_model/GR00T_ActionHeader.py` | Flow head supports sample weights, frozen reference velocity penalty, and detail metrics. |
| Video-LLM/offline stage supervision input | `video_llm_stage_annotator.py` and `stage_annotations.py` | Runs a local Hugging Face image-text model on sampled frames, aligns boundaries to robot steps, then filters, merges, smooths and validates annotations. |
| Trajectory-length metadata export | `starVLA/dataloader/stage_annotations.py --source lengths` | Exports `trajectory_lengths.json` from LeRobot episode metadata for deterministic stage-source baselines. |
| Uniform/coarse stage-source baselines | `starVLA/dataloader/stage_annotations.py --source uniform/coarse` | Generates canonical annotation files from trajectory lengths for RQ6 stage-source ablations. |
| Dataloader fields for stage targets | `starVLA/dataloader/gr00t_lerobot/datasets.py` | Adds `stage_id`, `stage_name`, stage boundary indices, optional `stage_end_image`, and fixed-H targets. |
| Training scalar logging | `starVLA/training/train_starvla.py`, `starVLA/training/train_starvla_cotrain.py` | Persists stage/world-model/SPF losses and gradient norm to `summary.jsonl`. |
| Latent artifact export | `starVLA/training/trainer_utils/latent_artifacts.py` | Writes transition vectors consumable by the latent quality analyzer. |
| Ablation plan | `examples/StageNormalizedVLA/experiments/ablation_manifest.yaml` | Covers no-WM, stage-condition-only, fixed-H, stage-normalized, full SPF, no-proximal, and predicted-stage rollout. |
| Reproduction scaffold audit | `examples/StageNormalizedVLA/experiments/audit_reproduction.py` | Checks required files, config keys, ablation coverage, and result schemas without importing the full VLA stack. |
| Required result schemas | `examples/StageNormalizedVLA/results_schema/` | Contains CSV headers for chain success, task success, ablations, stagewise metrics, latent quality, annotation quality, flow stability, and cost. |
| Main benchmark result normalization | `examples/StageNormalizedVLA/experiments/analyze_eval_results.py` | Writes `calvin_chain_results.csv`, `rlbench_task_results.csv`, `ablation_results.csv`, and `stagewise_results.csv` from evaluator logs. |
| Predicted-stage rollout analysis | `examples/StageNormalizedVLA/experiments/analyze_stage_tracker_rollout.py` | Compares rollout `predicted_stage_id` logs against oracle/offline annotations and writes annotation-quality rows. |
| Efficiency/cost summary | `examples/StageNormalizedVLA/experiments/analyze_efficiency_costs.py` | Writes `efficiency_costs.csv` from annotation timing, train runtime, inference latency, and parameter-overhead records. |

## Reproduction Commands

Render the ablation commands:

```bash
python examples/StageNormalizedVLA/experiments/render_ablation_commands.py
python examples/StageNormalizedVLA/experiments/audit_reproduction.py
```

Before a real full-SPF run:

```bash
python examples/StageNormalizedVLA/experiments/check_runtime_assets.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml \
  --require-spf --bc-checkpoint "$BC_CHECKPOINT" \
  --override datasets.vla_data.stage_annotations.path=meta/stage_annotations.jsonl \
  --override datasets.vla_data.fixed_horizon_target.include_target_image=true
```

Convert offline Video-LLM annotations:

```bash
python starVLA/dataloader/stage_annotations.py \
  --input /path/to/videollm_stage_output.json \
  --output playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations.jsonl \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot \
  --stage-map approach=0 \
  --stage-map contact=1 \
  --stage-map grasp=2 \
  --stage-map lift=3 \
  --stage-map transfer=4 \
  --stage-map release=5 \
  --confidence-threshold 0.2 \
  --merge-short-stages 2
```

Generate uniform/coarse stage-source baselines:

```bash
python starVLA/dataloader/stage_annotations.py \
  --source lengths \
  --input playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot \
  --output meta/trajectory_lengths.json \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot

python starVLA/dataloader/stage_annotations.py \
  --source uniform \
  --input meta/trajectory_lengths.json \
  --output meta/stage_annotations_uniform.jsonl \
  --stage-map approach=0 \
  --stage-map contact=1 \
  --stage-map grasp=2 \
  --stage-map lift=3 \
  --stage-map transfer=4 \
  --stage-map release=5

python starVLA/dataloader/stage_annotations.py \
  --source coarse \
  --input meta/trajectory_lengths.json \
  --output meta/stage_annotations_coarse.jsonl \
  --stage-map move=0 \
  --stage-map interact=1 \
  --stage-map release=2 \
  --coarse-ratio 0.4 \
  --coarse-ratio 0.4 \
  --coarse-ratio 0.2
```

Run the full method:

```bash
export BC_CHECKPOINT=/path/to/qwen_gr00t_bc_baseline.pt
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
accelerate launch -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --datasets.vla_data.stage_annotations.path meta/stage_annotations.jsonl \
  --datasets.vla_data.fixed_horizon_target.include_target_image true \
  --framework.stage_world_model.dynamics_loss_weight 0.1 \
  --framework.stage_flow_optimization.enabled true \
  --trainer.pretrained_checkpoint "$BC_CHECKPOINT" \
  --trainer.reload_modules action_model
```

Export latent transition vectors for clustering evidence:

```bash
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
accelerate launch -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --datasets.vla_data.stage_annotations.path meta/stage_annotations.jsonl \
  --framework.stage_world_model.latent_artifact_path paper/results/stage_transition_latents.csv \
  --framework.stage_world_model.latent_artifact_vector target_delta
```

Analyze artifacts:

```bash
python examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind calvin \
  --input paper/raw_eval/calvin_chain.json \
  --output paper/results/calvin_chain_results.csv \
  --experiment stage_normalized_wm_full_spf \
  --split val

python examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind rlbench \
  --input paper/raw_eval/rlbench_tasks.jsonl \
  --output paper/results/rlbench_task_results.csv \
  --experiment stage_normalized_wm_full_spf

python examples/StageNormalizedVLA/experiments/analyze_latent_quality.py \
  --input paper/results/stage_transition_latents.csv \
  --output paper/results/latent_quality.csv

python examples/StageNormalizedVLA/experiments/analyze_annotation_quality.py \
  --annotations playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations.jsonl \
  --dataset libero_goal_no_noops_1.0.0_lerobot \
  --output paper/results/annotation_quality.csv

python examples/StageNormalizedVLA/experiments/analyze_stage_tracker_rollout.py \
  --rollout paper/raw_eval/predicted_stage_rollout.jsonl \
  --oracle playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations_oracle.jsonl \
  --dataset libero_goal_no_noops_1.0.0_lerobot \
  --output paper/results/annotation_quality_predicted_tracker.csv

python examples/StageNormalizedVLA/experiments/analyze_flow_stability.py \
  --log playground/Checkpoints/starvla_stage_gr00t_libero/summary.jsonl \
  --experiment stage_normalized_wm_full_spf \
  --proximal-weight 0.05 \
  --output paper/results/flow_stability.csv

python examples/StageNormalizedVLA/experiments/analyze_efficiency_costs.py \
  --experiment stage_normalized_wm_full_spf \
  --annotation-log paper/results/stage_annotation_timing.jsonl \
  --train-log playground/Checkpoints/starvla_stage_gr00t_libero/summary.jsonl \
  --inference-log paper/full_eval/inference_latency.jsonl \
  --baseline-inference-log paper/bc_eval/inference_latency.jsonl \
  --stage-annotation-model video-llm \
  --model-config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml \
  --output paper/results/efficiency_costs.csv
```

## Local Verification

Run the complete local test suite in the existing project-compatible Python 3.10 environment:

```bash
env -u CUDA_DEVICE_MEMORY_SHARED_CACHE -u NVIDIA_VISIBLE_DEVICES \
  CUDA_VISIBLE_DEVICES='' /opt/miniconda/envs/VLA_JEPA/bin/python \
  -m unittest discover -s tests -v
```

Expected result in the current lightweight environment:

```text
59 tests, OK
```

Real LeRobot dataloader verification was also run against the available
52,042-step LIBERO Goal dataset. The sample contained two current views, two
history steps, two stage-end views, a fixed-H target, and an `[8, 7]` action
chunk:

```bash
python examples/StageNormalizedVLA/experiments/smoke_stage_dataloader.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --data-root playground/Datasets/LEROBOT_LIBERO_DATA \
  --annotations playground/StageAnnotations/libero_goal_uniform.jsonl
```

The real `Qwen/Qwen3-VL-4B-Instruct` checkpoint was downloaded locally and a
single CPU training step was exercised with the same LIBERO sample. The model
build contained 4,632,981,383 parameters, including a 157,032,448-parameter
GR00T DiT. Forward output included action, tracker, stage-goal, dynamics, and
progress-reward metrics. Backward propagation produced nonzero gradients in
both trainable paths (`stage_grad_norm_sum=1.8329`,
`action_grad_norm_sum=139.1800`):

```bash
env -u CUDA_DEVICE_MEMORY_SHARED_CACHE -u NVIDIA_VISIBLE_DEVICES \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  /opt/miniconda/envs/VLA_JEPA/bin/python \
  examples/StageNormalizedVLA/experiments/smoke_stage_model.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --data-root playground/Datasets/LEROBOT_LIBERO_DATA \
  --data-mix libero_goal \
  --annotations playground/StageAnnotations/libero_goal_uniform.jsonl \
  --device cpu --index 20 --backward-stage-action
```

This validates the real data/model integration and gradient path. It is not a
paper training result: SPF was disabled and the uniform stage annotations are
only a smoke/ablation source.

The same command with `--spf-plumbing` exercised the complete SPF computation
against an in-memory frozen action-head snapshot. It emitted
`stage_flow_active=1`, `stage_flow_weight_mean=1.0`, and
`stage_proximal_loss=0.01128`, followed by nonzero stage/action gradients. This
is deliberately labeled plumbing validation: the snapshot was not a trained BC
policy and cannot be used for paper results. The trainer and runtime preflight
continue to reject full SPF runs without `trainer.pretrained_checkpoint`.

The LeRobot manifest builder produced 428 valid LIBERO Goal video records. The
Qwen3-VL-4B CPU annotation pass is now complete: the post-processed canonical
artifact contains 1,935 non-overlapping semantic segments spanning all 428
trajectories and all 52,042 robot steps. The merged timing log contains one
successful record per trajectory and sums to 9.98 CPU model-hours. The local
artifacts are:

```text
playground/StageAnnotations/libero_goal_videollm_canonical.jsonl
playground/StageAnnotations/libero_goal_videollm_timing.jsonl
playground/StageAnnotations/libero_goal_videollm_summary.json
```

An empty-stage response discovered on trajectory 125 previously bypassed
retries while being marked successful. Empty stage lists are now rejected
inside the retry loop; the repaired pipeline completed trajectory 125 and the
full coverage check passes.

The published Qwen2.5 LIBERO GR00T step-30k action head was loaded with
`strict=True` into the dedicated 2048-dimensional compatibility config. A real
five-step CPU trainer pilot (batch size 2, one repeated diffusion step, frozen
VLM, no checkpoint save) then ran against the complete Video-LLM annotation
artifact. Every step logged active SPF weighting, stage/proximal/dynamics/
tracker losses, finite gradients, and nonzero progress rewards. The pilot had
zero non-finite losses and maximum gradient norm 16.712421. These artifacts are
under:

```text
playground/Pilots/stage_qwen25_full_spf_cpu_pilot_5step_20260623/
```

This is integration evidence, not a paper training result: it uses only five
CPU optimization steps, disables final checkpoint saving, and does not include
benchmark evaluation.

A subsequent A100 pilot validated the actual CUDA/FlashAttention path with the
production micro-batch (`per_device_batch_size=16`) and eight repeated flow
samples. Twenty consecutive optimizer steps completed in 178.73 seconds with
zero non-finite losses, maximum gradient norm 9.967782, active reward clipping,
and nonzero proximal/dynamics/tracker losses. The final logged progress reward
was positive (`0.06220`). The run and normalized summaries are under:

```text
playground/Pilots/stage_qwen25_full_spf_gpu_stability_20step_w0_20260623/
```

Within the current 96 GB host-memory quota, both `torchvision_av` and the first
direct-PyAV implementation eventually failed allocation in persistent workers.
The direct implementation was retaining an early-terminated Cython decode
generator and letting libdav1d choose an unbounded automatic decoder thread
count. It now explicitly closes the generator and codec context and defaults
each decoder to one thread. Two stress tests then read 100 batches / 1,600
samples without an allocation failure: 81.15 seconds with no worker and 52.84
seconds with two spawned workers.

The repaired loader subsequently completed a 100/100-step A100 training gate
using the production micro-batch of 16, eight repeated flow samples, two PyAV
workers, and active SPF from step one. The run took 386.30 seconds (0.1073 GPU
hours), had zero non-finite loss/gradient values, maximum gradient norm
25.964863, and mean post-warm-up data wait of 0.901 ms. Action loss moved from
1.52778 to 0.46546 and the final progress reward was 0.33129. Normalized
stability and cost summaries are under:

```text
playground/Pilots/stage_qwen25_full_spf_gpu_pyav_fixed_100step_20260623/
```

This remains an integration/stability gate, not a paper result: it trains for
only 100 steps, saves no final checkpoint, and has no benchmark rollout. The
Qwen2.5 compatibility config now uses `video_backend: pyav`, `num_workers: 2`,
`prefetch_factor: 1`, and the `spawn` multiprocessing context.

The formal training launcher now uses a fixed run ID, 5,000-step checkpoints,
and restores a companion trainer-state file containing AdamW moments and the
LR scheduler. Weight-only legacy checkpoints still resume with an explicit
warning and step-adjusted scheduler. This avoids silently changing optimizer
dynamics after a long-run interruption.

The LIBERO evaluator was also exercised end to end with the published Qwen2.5
GR00T step-30k BC checkpoint: CPU/bfloat16 policy server, websocket transport,
training-time action unnormalization, EGL simulator, and structured JSONL/CSV
output. A one-task/one-episode smoke completed the `open the middle drawer of
the cabinet` rollout successfully in 109 environment steps with 14 policy
calls and 1.088-second mean CPU inference latency. The artifact is under:

```text
playground/EvalResults/qwen25_bc_smoke/
```

The 1/1 success is only integration evidence and must not be reported as a
benchmark rate. Formal LIBERO evaluation still requires 50 trials for all 10
tasks and multiple seeds.

The default shell Python lacks several declared dependencies; the command above
uses the available environment with the repository's pinned Transformers and
Accelerate versions.

## Remaining Full Reproduction Work

The following items require full datasets/checkpoints and are not validated by
the lightweight unit tests:

| Item | Required input | Output artifact |
|---|---|---|
| Full SPF training | Trained BC checkpoint and GPU runtime | Trainer log with `stage_progress_reward`, weighted/raw flow losses, and proximal loss. |
| CALVIN chain evaluation | CALVIN data and evaluator | `paper/results/calvin_chain_results.csv`. |
| RLBench contact-rich evaluation | RLBench tasks and evaluator | `paper/results/rlbench_task_results.csv` and `stagewise_results.csv`. |
| Stage source ablation | Uniform/coarse/Video-LLM/oracle annotations | `paper/results/annotation_quality.csv` and ablation rows. |
| Proximal stability sweep | Multiple `proximal_weight` and clipping settings | `paper/results/flow_stability.csv`. |
| Figure 6(c) checkpoint curve | Full/No-prox checkpoints at 20k intervals | `paper/results/flow_stability_curve.csv`; explicitly uses held-out task success because the PDF omits its normalized-metric definition. |
| Figure 7 qualitative frames | Four Full-method simulator rollouts | Videos, predicted-stage JSONL, and `paper/results/qualitative_stage_frames_manifest.jsonl`. |
| Figure 8 paired similarity | Aligned rollout goals, action chunks, and true stage-end latents | Pair CSV and correlation summary; original aligned oracle records are not supplied. |
| Efficiency accounting | Annotation time, training cost, inference overhead | `paper/results/efficiency_costs.csv`. |

## Reviewer-Critical Checks

Before reporting paper numbers, confirm these conditions from logs and configs:

- Train the formal `qwen_gr00t_bc_baseline` without a LIBERO-trained policy
  checkpoint, then initialize every stage-aware row from its final action head.
  The published LIBERO-4in-1 checkpoint is diagnostic-only.
- Same backbone, visual encoder, action horizon, data split, and seed protocol
  across fixed-H and stage-normalized comparisons.
- `stage_condition_only` has stage-goal and dynamics loss weights at `0.0`,
  retains a positive online tracker classification loss, and has SPF disabled.
- `stage_condition_only` uses `condition_mode: stage_label`, so its token cannot encode a predicted goal.
- `fixed_horizon_wm` changes only the target mode and fixed-H target source.
- `stage_normalized_wm_full_spf` logs both `stage_flow_weight_mean` and
  `stage_proximal_loss`.
- Evaluation for `predicted_stage_tracker_rollout` does not provide `stage_id`
  to the model at inference.
- Latent clustering artifacts distinguish `target_type=stage_completion` from
  `target_type=fixed_horizon`.
