# Stage-Normalized VLA

[期刊复现指南（LIBERO-Spatial、Object、Goal、Long 和 RLBench）](PAPER_REPRODUCTION.md) · [当前复现进展](PAPER_REPRODUCTION_PROGRESS.md)

This example is the implementation entry point for
`current_idea_stage_normalized_vla.md`.

The first supported framework is `QwenStageGR00T`, a minimally invasive variant
of `QwenGR00T`:

```text
observation + instruction + robot state
-> unchanged Qwen VLM backbone
-> pooled latent z_t
-> temporal online stage tracker predicts K_t from z_{t-m:t} when stage_id is not provided
-> StageNormalizedWorldModel predicts z_goal^K = z_t + delta_z_t^K
-> action dynamics model predicts z_next = D(z_t, action_chunk)
-> projected stage-goal token is appended to the action head cross-attention context
-> GR00T flow action head predicts the action chunk
```

The stage target is routed to the action-generation side. It is not prepended to
the Qwen/VLM token stream.

## Training

```bash
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
accelerate launch -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml
```

The config is based on the LIBERO GR00T recipe and changes only the framework
name plus `framework.stage_world_model`.

## Stage Fields

The framework can train in three levels of supervision.

| Field | Required | Meaning |
|---|---:|---|
| `stage_id` | no | Semantic stage id. Missing values default to `0`. |
| `stage_goal_latent` / `stage_end_latent` / `stage_target_latent` | no | Precomputed latent `z_end(K)`. |
| `stage_end_image` | no | Stage-boundary observation used to build `z_end(K)`. |
| `fixed_horizon_image` | no | Fixed-H future observation used for `z_{t+H}` baseline. |

The LeRobot dataloader can attach these fields from offline Video-LLM stage
annotations:

```yaml
datasets:
  vla_data:
    stage_annotations:
      path: meta/stage_annotations.jsonl
      confidence_threshold: 0.2
      merge_short_stages: 2
      smooth_label_flips: 1
      # Set when raw records use timestamp_start/timestamp_end instead of indices.
      video_fps: null
      timestamp_unit: seconds
      include_stage_end_image: true
      stage_name_to_id:
        approach: 0
        contact: 1
        grasp: 2
        manipulate: 3
        transfer: 4
        release: 5
```

Supported annotation records may be JSON or JSONL and can use common key names:

```json
{
  "dataset": "libero_goal_no_noops_1.0.0_lerobot",
  "trajectory_id": 12,
  "start": 34,
  "end": 51,
  "stage": "grasp",
  "confidence": 0.91,
  "evidence": "gripper closes around the object"
}
```

Convert raw Video-LLM output into the canonical file consumed by the dataloader:

```bash
python starVLA/dataloader/stage_annotations.py \
  --input /path/to/videollm_stage_output.json \
  --output playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations.jsonl \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot \
  --stage-map approach=0 \
  --stage-map contact=1 \
  --stage-map grasp=2 \
  --stage-map manipulate=3 \
  --stage-map transfer=4 \
  --stage-map release=5 \
  --confidence-threshold 0.2 \
  --merge-short-stages 2 \
  --smooth-label-flips 1
```

To generate the raw semantic boundaries directly with a local Hugging Face
Video/VLM, prepare a JSONL manifest. For a LeRobot v2 dataset, generate all
trajectory records directly from `meta/info.json` and `meta/episodes.jsonl`:

```bash
python examples/StageNormalizedVLA/experiments/build_stage_annotation_manifest.py \
  --dataset-root playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot \
  --output playground/StageAnnotations/libero_goal_video_manifest.jsonl
```

The generated records have this form:

```json
{"trajectory_id": 0, "video_path": "/data/episode_000.mp4", "instruction": "open the drawer", "num_steps": 180}
```

Then run the offline annotator. It asks the model for normalized progress
boundaries and maps them to robot step indices using `num_steps`:

```bash
python starVLA/dataloader/video_llm_stage_annotator.py \
  --manifest playground/StageAnnotations/libero_goal_video_manifest.jsonl \
  --model /path/to/local/video-vlm \
  --output /path/to/dataset/meta/stage_annotations_raw.jsonl \
  --dataset-name task_D_D \
  --timing-log paper/results/stage_annotation_timing.jsonl \
  --resume
```

Each completed trajectory is appended immediately. `--resume` skips trajectory
ids already present in the output before loading the model, making multi-hour
offline annotation jobs safe to restart.

On CPU hosts, independent shards can use the available memory bandwidth more
effectively than one process. The driver writes per-worker outputs, retries
invalid JSON, keeps only trajectories with complete step coverage, and remaps
stage ids consistently by stage name before merging:

```bash
python examples/StageNormalizedVLA/experiments/parallel_video_llm_stage_annotation.py \
  --manifest playground/StageAnnotations/libero_goal_video_manifest.jsonl \
  --model playground/Pretrained_models/Qwen3-VL-4B-Instruct \
  --output playground/StageAnnotations/libero_goal_videollm.jsonl \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot \
  --workers 4 \
  --threads-per-worker 6 \
  --timing-log playground/StageAnnotations/libero_goal_videollm_timing.jsonl \
  --failure-log playground/StageAnnotations/libero_goal_videollm_failures.jsonl
```

Choose `workers * threads-per-worker` from the container CPU quota (for
example `/sys/fs/cgroup/cpu.max`), not from the host-level `nproc` value.

## Published Qwen2.5 BC compatibility track

The Qwen3 main config has a 2560-dimensional action-head cross-attention input,
so the published Qwen2.5 LIBERO GR00T action head (2048 dimensions) cannot be
loaded into it. A separate config keeps that distinction explicit:

```text
examples/StageNormalizedVLA/train_files/
  starvla_stage_gr00t_libero_qwen25_published_bc.yaml
```

The downloaded `StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1` step-30k checkpoint is
used only for compatibility and external-reference diagnostics: it has already
seen LIBERO-Goal and therefore cannot initialize the paper's formal BC row.
The formal queue first trains `qwen_gr00t_bc_baseline` from a fresh GR00T
action head on Goal, then reloads that exact action head for every stage-aware
comparison; SPF also freezes it as its proximal reference. Qwen3 and Qwen2.5
results must be reported as separate backbone settings.

After generating the complete canonical annotation artifact, run a CPU-only
trainer pilot (no final checkpoint is saved) with:

```bash
bash examples/StageNormalizedVLA/run_qwen25_cpu_pilot.sh
```

The script prepends this checkout to `PYTHONPATH`, avoiding accidental imports
from another StarVLA checkout, disables W&B and GPU-only attention, and writes
pilot logs under `playground/Pilots/`. Override `PILOT_STEPS`,
`PILOT_BATCH_SIZE`, or `PILOT_RUN_ID` as needed.

Before a long GPU run, stress the real AV1/PyAV path with the production batch
and worker settings:

```bash
python examples/StageNormalizedVLA/experiments/smoke_stage_dataloader.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --data-root playground/Datasets/LEROBOT_LIBERO_DATA \
  --annotations playground/StageAnnotations/libero_goal_videollm_canonical.jsonl \
  --num-batches 100 --batch-size 16 --num-workers 2 \
  --prefetch-factor 1 --multiprocessing-context spawn
```

The validated local run read 1,600 samples in 52.84 seconds. PyAV decoding
uses one libdav1d thread per short-lived decoder and explicitly closes decode
generators and codec contexts after early termination.

After the stability gate, start or resume the full 100k-step Qwen2.5 full-SPF
run with:

```bash
bash examples/StageNormalizedVLA/run_qwen25_full_spf_train.sh
```

The fixed default run ID is `stage_qwen25_full_spf_seed42`, checkpoints are
written every 5,000 steps under `playground/Checkpoints/`, and
`trainer.is_resume=true` reloads the latest checkpoint on restart. Environment
variables such as `MAX_TRAIN_STEPS`, `SAVE_INTERVAL`, and `RUN_ID` can override
these defaults without editing the script.

For LIBERO evaluation, install the official repository in an isolated Python
3.10 environment with
`examples/StageNormalizedVLA/libero_eval_requirements.txt`. In particular,
keep `mujoco==2.3.7`: MuJoCo 3.x changes `mj_fullM` incompatibly with
robosuite 1.4. Verify the simulator before launching a policy server:

```bash
LIBERO_PYTHON=/path/to/libero/bin/python
$LIBERO_PYTHON examples/StageNormalizedVLA/experiments/smoke_libero_env.py \
  --libero-home playground/ThirdParty/LIBERO \
  --config-dir playground/LIBERO_CONFIG
```

`examples/LIBERO/eval_files/eval_libero.sh` writes task/suite summaries,
episode records, predicted-stage diagnostics, and inference latency as JSONL.
It disables video saving by default; set `SAVE_VIDEOS=1` when qualitative
rollout videos are required. Normalize the result log with:

```bash
python examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind libero --input /path/to/task_results.jsonl \
  --output /path/to/libero_task_results.csv
```

Run `stage_annotations.py` afterward for confidence filtering, short-stage
merging, isolated-flip smoothing, and validation. Retained annotation
confidence also weights the stage-tracker and transition-prediction losses, so
uncertain Video/VLM segments do not contribute equally to high-confidence
segments.

If Video-LLM boundaries are timestamps, provide the video sampling rate rather
than treating seconds as trajectory indices:

```bash
python starVLA/dataloader/stage_annotations.py \
  --input /path/to/videollm_stage_output.json \
  --output /path/to/meta/stage_annotations.jsonl \
  --video-fps 20 \
  --timestamp-unit seconds
```

The same command with `--validate-only` prints a coverage summary and checks
that stage intervals do not overlap.

Stage-source ablations can be generated from trajectory-length metadata. The
input may be JSON/JSONL records with `trajectory_id` plus `num_steps`, `length`,
`episode_length`, or `trajectory_length`.

Export trajectory lengths from an existing LeRobot dataset:

```bash
python starVLA/dataloader/stage_annotations.py \
  --source lengths \
  --input playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot \
  --output playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/trajectory_lengths.json \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot
```

Uniform segmentation baseline:

```bash
python starVLA/dataloader/stage_annotations.py \
  --source uniform \
  --input playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/trajectory_lengths.json \
  --output playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations_uniform.jsonl \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot \
  --stage-map approach=0 \
  --stage-map contact=1 \
  --stage-map grasp=2 \
  --stage-map manipulate=3 \
  --stage-map transfer=4 \
  --stage-map release=5
```

Coarse phase baseline:

```bash
python starVLA/dataloader/stage_annotations.py \
  --source coarse \
  --input playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/trajectory_lengths.json \
  --output playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations_coarse.jsonl \
  --dataset-name libero_goal_no_noops_1.0.0_lerobot \
  --stage-map move=0 \
  --stage-map interact=1 \
  --stage-map release=2 \
  --coarse-ratio 0.4 \
  --coarse-ratio 0.4 \
  --coarse-ratio 0.2
```

When no goal latent or boundary image is present, `QwenStageGR00T` still uses its
predicted stage-goal token as action-side condition, but `stage_loss` is skipped.
For the full paper idea, the dataloader should provide either precomputed
`stage_goal_latent` or `stage_end_image` from offline Video-LLM stage boundaries.
The offline `stage_id` field also trains the lightweight online stage tracker;
at inference time, if clients do not pass `stage_id`, the tracker predicts
`K_t` from a short latent history. The LeRobot configs use `stage_history.offsets`
for past training observations. Policy-server metadata exposes the required
history length, and the LIBERO/CALVIN client sends a bounded past-observation
history automatically. `stage_teacher_forcing_ratio` randomly replaces some
oracle training-stage inputs with tracker predictions, reducing the
oracle-stage versus predicted-stage deployment gap while retaining the
classification supervision.
`predict_action` returns `predicted_stage_id` and, when the tracker is enabled,
`predicted_stage_logits`, so predicted-stage rollout logs can be audited against
oracle or offline annotations.

For the fixed-horizon baseline, enable:

```yaml
framework:
  stage_world_model:
    target_mode: fixed_horizon
datasets:
  vla_data:
    fixed_horizon_target:
      horizon: 8
      include_target_image: true
```

This changes only the world-model target from stage completion to `z_{t+H}`.
The ablation manifest also sets `use_stage_condition=false`, replacing the
stage embedding with zeros so the fixed-H baseline does not receive semantic
stage information unavailable to a standard fixed-horizon latent predictor.

## Stage-Guided Proximal Flow

The config includes the `framework.stage_flow_optimization` block. Turning it on
uses the stage progress reward to weight the flow matching loss and can add a
proximal velocity penalty against a frozen reference action head:

```yaml
framework:
  stage_flow_optimization:
    enabled: true
    reward_weighting: true
    beta: 1.0
    weight_min: 0.25
    weight_max: 4.0
    proximal_weight: 0.05
    use_reference_action_head: true
```

This implements the paper idea's `Stage-Guided Proximal Flow Optimization`
inside the existing GR00T flow head while keeping standard `QwenGR00T` unchanged.

SPF must start from a trained BC action policy. The trainer snapshots the
loaded `action_model` as the frozen proximal reference after loading the
checkpoint. It also requires `fixed_horizon_image` supervision for the
action-conditioned dynamics model. A from-scratch SPF run is rejected because
regularizing against a random reference policy is not meaningful.

For a first full-path run, enable both stage annotations and SPF from the CLI:

```bash
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
accelerate launch -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --datasets.vla_data.stage_annotations.path meta/stage_annotations.jsonl \
  --framework.stage_flow_optimization.enabled true \
  --datasets.vla_data.fixed_horizon_target.include_target_image true \
  --trainer.pretrained_checkpoint "$BC_CHECKPOINT" \
  --trainer.reload_modules action_model
```

Run the asset/method preflight before allocating GPUs:

```bash
python examples/StageNormalizedVLA/experiments/check_runtime_assets.py \
  --config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml \
  --require-spf \
  --bc-checkpoint "$BC_CHECKPOINT" \
  --override datasets.vla_data.stage_annotations.path=meta/stage_annotations.jsonl \
  --override datasets.vla_data.fixed_horizon_target.include_target_image=true
```

It checks the local VLM, every dataset in the registered mixture, annotation
files, dynamics/action horizon agreement, fixed-H targets, and BC checkpoint.

## Ablations

The paper idea requires separating stage conditioning, stage-normalized target
learning, and proximal flow optimization. The runnable ablation plan lives in:

```text
examples/StageNormalizedVLA/experiments/ablation_manifest.yaml
```

Render concrete training commands with:

```bash
python examples/StageNormalizedVLA/experiments/render_ablation_commands.py
```

For the paper's long-horizon CALVIN setting, reuse the same controlled
ablations with the CALVIN config:

```bash
python examples/StageNormalizedVLA/experiments/render_ablation_commands.py \
  --base-config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml
```

When annotations live outside the dataset's `meta/` directory, substitute
their concrete paths while rendering rather than editing every command:

```bash
python examples/StageNormalizedVLA/experiments/render_ablation_commands.py \
  --base-config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --semantic-annotations /data/starVLA/playground/StageAnnotations/libero_goal_videollm_canonical.jsonl \
  --uniform-annotations /data/starVLA/playground/StageAnnotations/libero_goal_uniform.jsonl \
  --coarse-annotations /data/starVLA/playground/StageAnnotations/libero_goal_coarse.jsonl
```

The oracle experiment intentionally remains unresolved until a human-audited
or simulator-derived annotation file is available.

The config uses the repository's registered mixture key
`calvin_task_D_D_v3.0` (dataset directory `calvin_task_D_D_v3.0`).

Use `--experiment stage_normalized_wm_full_spf` to render a single run. Export
`BC_CHECKPOINT` before rendering/running SPF commands; this must be the trained
`qwen_gr00t_bc_baseline` action policy.

Check that the reproduction scaffold is complete:

```bash
python examples/StageNormalizedVLA/experiments/audit_reproduction.py
```

The manifest covers:

- `qwen_gr00t_bc_baseline`
- `stage_condition_only`
- `fixed_horizon_wm`
- `stage_normalized_wm`
- `uniform_stage_source`
- `coarse_phase_source`
- `oracle_stage_source`
- `stage_normalized_wm_full_spf`
- `stage_flow_without_proximal`
- `predicted_stage_tracker_rollout`
- `stage_tracker_current_only`
- `confidence_filter_02`, `confidence_filter_05`
- `spf_beta_05`, `spf_beta_20`
- `spf_prox_001`, `spf_prox_010`

`stage_condition_only` explicitly sets
`condition_mode=stage_label`: its action-side token depends only on the stage
embedding, not on `predicted_goal`. Its tracker classification loss remains
enabled so deployment can infer the label online, while both stage-goal and
action-conditioned dynamics losses are zero. This makes it a valid test of
“stage label conditioning” rather than a latent world-model variant.

CSV headers for required result artifacts are under:

```text
examples/StageNormalizedVLA/results_schema/
```

Normalize evaluator outputs into the required paper result CSVs:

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

python examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind ablation \
  --input paper/raw_eval/ablation_metrics.csv \
  --output paper/results/ablation_results.csv \
  --benchmark calvin

python examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind stagewise \
  --input paper/raw_eval/stagewise.json \
  --output paper/results/stagewise_results.csv \
  --benchmark rlbench
```

For latent-clustering evidence, export a CSV/NPZ of transition vectors and run:

```bash
PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} \
accelerate launch -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml \
  --datasets.vla_data.stage_annotations.path meta/stage_annotations.jsonl \
  --framework.stage_world_model.latent_artifact_path paper/results/stage_transition_latents.csv \
  --framework.stage_world_model.latent_artifact_vector target_delta
```

Then analyze the exported artifact:

```bash
python examples/StageNormalizedVLA/experiments/analyze_latent_quality.py \
  --input paper/results/stage_transition_latents.csv \
  --output paper/results/latent_quality.csv
```

CSV inputs should include `stage_name` or `stage_id` plus latent vector columns
named `z_0,z_1,...` or `latent_0,latent_1,...`. The output matches
`results_schema/latent_quality.csv`.

For annotation-quality evidence:

```bash
python examples/StageNormalizedVLA/experiments/analyze_annotation_quality.py \
  --annotations playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations.jsonl \
  --dataset libero_goal_no_noops_1.0.0_lerobot \
  --confidence-threshold 0.2 \
  --output paper/results/annotation_quality.csv
```

If human-audited boundaries are available, pass `--oracle path/to/oracle.jsonl`
to compute per-step stage agreement.

For predicted online stage tracker rollout evidence, log `trajectory_id`,
`step`, and `predicted_stage_id` from `predict_action`, then compare against
oracle/offline annotations:

```bash
python examples/StageNormalizedVLA/experiments/analyze_stage_tracker_rollout.py \
  --rollout paper/raw_eval/predicted_stage_rollout.jsonl \
  --oracle playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/stage_annotations_oracle.jsonl \
  --dataset libero_goal_no_noops_1.0.0_lerobot \
  --output paper/results/annotation_quality_predicted_tracker.csv
```

The rollout and oracle files must describe the same trajectories and timestep
indexing. LIBERO simulator IDs such as `task_0_episode_3` do not correspond to
the numeric training-demonstration IDs, so training annotations are not a
valid rollout oracle. The analyzer fails on zero aligned steps instead of
silently reporting zero agreement. Reproducing the paper's rollout stage error
therefore requires simulator-side semantic event labels or the original
aligned rollout annotations; neither is included in the supplied PDF/assets.

For SPF stability evidence:

```bash
python examples/StageNormalizedVLA/experiments/analyze_flow_stability.py \
  --log playground/Checkpoints/starvla_stage_gr00t_libero/summary.jsonl \
  --experiment stage_normalized_wm_full_spf \
  --proximal-weight 0.05 \
  --output paper/results/flow_stability.csv
```

The formal queue additionally evaluates Full SG-Prox and No-proximal at
20k/40k/60k/80k/100k checkpoints, with ten episodes for every LIBERO-Goal task
and each training seed.  This produces
`paper/results/flow_stability_curve.csv`.  We use held-out task success versus
normalized training progress because the PDF does not disclose the exact
"normalized metric" plotted in Figure 6(c); this implementation choice is
therefore explicit and must not be presented as the unpublished original
metric.

Figure 7 qualitative evidence is generated separately from the 500-episode
formal grid:

```bash
bash examples/StageNormalizedVLA/scripts/evaluate_qualitative_rollouts.sh
```

It saves four videos and extracts the first frame for every stage ID actually
emitted by the online tracker. Missing stages are recorded rather than filled
or relabeled. The implementation's canonical stage 3 is `manipulate`, whereas
the PDF uses both `Man.` and `Lift` in different figure text; the original
mapping is unavailable.

This small qualitative run also enables `LOG_STAGE_GOAL_VECTORS=true`, so each
fresh action-chunk record retains the predicted stage-goal vector and the
corresponding unnormalized eight-step action chunk. The 500-episode formal
grid leaves this disabled to avoid many gigabytes of redundant JSON. These
records supply two of the three Figure 8 inputs; true stage-end rollout
latents still require an aligned simulator oracle.

For Figure 8, once an auditable NPZ containing rollout-state predicted goals,
subsequent action chunks, true stage-end latents, task IDs, and stage IDs is
available, run:

```bash
python examples/StageNormalizedVLA/experiments/analyze_stage_goal_similarity.py \
  --input paper/raw_diagnostics/stage_goal_similarity_rollouts.npz
```

The analyzer forms pairs only within the same task and semantic stage and
retains the exact indices. The PDF does not specify action normalization or
pair subsampling, so the output summary records this reproduction's formula
and seed. The supplied PDF and dataset do not include aligned rollout oracle
stage-end latents; the paper's reported correlations cannot be independently
recreated until those records are collected or provided.

For annotation/training/inference cost evidence:

```bash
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

## Logged Scalars

The training scripts now record extra scalar tensors returned by the framework:

- `raw_action_loss`
- `stage_weighted_flow_loss`
- `stage_loss`
- `stage_tracker_loss`
- `stage_progress_reward`
- `stage_flow_weight_mean`
- `stage_flow_weight_min`
- `stage_flow_weight_max`
- `stage_flow_weight_std`
- `stage_proximal_loss`
- `stage_id_mean`

`action_loss` remains the trainer loss and includes
`framework.stage_world_model.loss_weight * stage_loss` when a stage target is
available.
`raw_action_loss` is always the unweighted flow MSE; the separately logged
`stage_weighted_flow_loss` includes SPF sample weights.
