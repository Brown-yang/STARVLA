# DOBOT Nova2 real-robot reproduction checklist

This checklist tracks the software and physical evidence required to reproduce
Table 1 of `snow_paper.pdf`. It deliberately does not treat a simulator run as
evidence for the real-robot result.

## Protocol stated by the paper

- Platform: DOBOT Nova2.
- Demonstration collection: heterogeneous GELLO-style leader arm.
- Observations: head camera, wrist camera, robot state, and language command.
- Tasks: pick-and-place and object-to-container placement.
- Evaluation: 10 physical trials per task.
- Metrics: binary task success and mean completed semantic stages out of six.
- Deployment: receding-horizon action chunks with online predicted stages;
  neither Qwen3-VL annotation nor oracle stage labels are available online.

Paper-reported targets (reference only, not reproduced on this server):

| Task | Success | Avg. completed stages (/6) |
|---|---:|---:|
| Pick and place | 8/10 | 5.6 |
| Object to container | 7/10 | 5.2 |
| Overall | 15/20 (75.0%) | 5.4 |

The same values are pinned in `paper_reported_results.json` for machine-readable
comparison with future physical-trial logs.

## Required physical assets

- [ ] DOBOT Nova2, controller, emergency stop, and vendor SDK connection.
- [ ] GELLO-style leader arm and calibrated leader-to-Nova2 mapping.
- [ ] Synchronized head and wrist RGB cameras.
- [ ] Workspace calibration and camera extrinsics.
- [ ] Pick-and-place and object-to-container task objects matching the paper.
- [ ] A human safety operator and collision/workspace limits.

## Required data and software integration

- [ ] Record synchronized demonstrations containing the two RGB views, Nova2
  state, 7-D end-effector delta action, timestamps, and language instruction.
- [ ] Convert recordings to the LeRobot modality expected by StarVLA.
- [ ] Produce and audit six-stage boundaries for each demonstration.
- [ ] Implement the Nova2 environment-side client using the WebSocket protocol
  documented in `examples/eval_protocol.md`; the repository currently provides
  a Franka example but no Nova2 SDK adapter.
- [ ] Verify action frame, units, Euler convention, gripper sign, limits, and
  control frequency on a stationary/low-speed dry run before policy execution.
- [ ] Execute only a short action-chunk prefix and replan, while carrying the
  bounded observation history required by the online stage tracker.

## Evidence required for a reproduced Table 1

- [ ] Frozen checkpoint hash and full resolved training configuration.
- [ ] Calibration files, SDK/firmware versions, camera serials, and task setup.
- [ ] Per-trial JSONL with task, seed/order, success, completed stages, failure
  reason, latency, and `checkpoint_sha256`. The aggregator requires a JSON
  boolean success value and one identical lowercase 64-hex checkpoint hash
  across all 20 trials.
- [ ] 20 complete trials: 10 per task, with no silently discarded trials.
- [ ] Aggregate success and mean completed stages computed from the JSONL.
- [ ] Representative synchronized rollout videos for qualitative verification.

Once the 20 physical `real_robot_trial` JSONL records exist, run:

```bash
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/aggregate_real_robot.py \
  --input paper/real_robot/trials.jsonl \
  --output paper/results/table1_real_robot.json
```

The aggregator rejects missing, duplicate, out-of-scope, or invalid-stage-count
trials rather than silently producing a partial Table 1.

## Information not specified in the supplied paper

The PDF does not state the number of demonstrations, camera model/resolution,
control frequency, executed chunk-prefix length, calibration procedure, exact
object geometry, success detector, or Nova2 SDK/firmware version. These values
must be supplied from the original experiment record; guessing them would not
be a faithful reproduction.

## Current server audit

At the time of setup, this server exposed no `/dev/video*`, `/dev/ttyUSB*`, or
`/dev/ttyACM*` devices and the repository contained no DOBOT/Nova2 integration.
Consequently the physical trials cannot be executed from this server alone.
LIBERO simulation training and evaluation are independent of this hardware
gap and continue normally.
