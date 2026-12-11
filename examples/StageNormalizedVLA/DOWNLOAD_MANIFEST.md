# Downloaded assets for the paper reproduction

All network assets required by the runnable LIBERO reproduction are present.
Hugging Face downloads used `HF_ENDPOINT=https://hf-mirror.com`. Directory
sizes below include downloader cache/LFS copies and are therefore roughly
twice the transferred model-weight size.

| Asset | Source | Local path | Verified payload / workspace size |
|---|---|---|---:|
| Policy VLM | `Qwen/Qwen2.5-VL-3B-Instruct` | `playground/Pretrained_models/Qwen2.5-VL-3B-Instruct` | shards 3,982,649,232 + 3,526,688,744 bytes; directory 15,034,700,990 bytes |
| Offline annotator substitute | `Qwen/Qwen3-VL-4B-Instruct` | `playground/Pretrained_models/Qwen3-VL-4B-Instruct` | shards 4,967,229,296 + 3,908,490,048 bytes; directory 17,766,828,967 bytes |
| Published GR00T BC reference | `StarVLA/Qwen2.5-VL-GR00T-LIBERO-4in1` | `playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1` | checkpoint 8,442,334,155 bytes; directory 16,884,864,518 bytes |
| LIBERO-Goal demonstrations | `IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot` | `playground/Datasets/LEROBOT_LIBERO_DATA` | commit `222cf888ed360fad0a5f983748c1cc40743d43e7`; directory 676,898,759 bytes |
| LIBERO simulator source/assets | official LIBERO repository archive | `playground/ThirdParty/LIBERO` | commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`; directory 444,152,506 bytes |

Integrity anchors:

```text
26b36799a702ca920467c987096a8ccb5f476c6965af6c7f2fd419ecb6893bf2  playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt
05ffcf8349b2e7ef31b038451253d76ca757debbf88c3a0c1de569ca38a80b14  playground/Downloads/LIBERO-8f1084e.tar.gz
```

The local Qwen3-VL model substitutes for the paper's hosted Qwen3-VL API
annotator because no API credentials or original annotation artifact were
supplied. Generated annotations live separately under
`playground/StageAnnotations/`; this manifest does not claim API-identical
boundaries.

An additional unfiltered official Goal archive was mirrored from
`yifengzhu-hf/LIBERO-datasets/libero_goal` into
`playground/Datasets/LIBERO_OFFICIAL/libero_goal`. It contains ten HDF5 files
with a verified aggregate size of 6,373,112,875 bytes. All ten files now pass
their official SHA256 checks and contain exactly 50 demonstrations each (500
total). This is a coverage
audit/fallback asset, not a silent replacement for the project-documented
`no_noops` LeRobot training set. The resumable downloader validates exact file
sizes and then checks for 50 demonstrations per task; completion is evidenced
by `paper/results/runtime_gates/official_libero_goal_hdf5.json`.
The completed evidence is
`paper/results/runtime_gates/official_libero_goal_hdf5.json`.
`scripts/watch_official_libero_goal_download.sh` recreates the resumable tmux
download if it exits before that report proves 10 files and 500 demonstrations.
Invalid full-size or wrong-hash partials are retained with an `.invalid-*`
suffix and the next watchdog attempt starts a clean copy.

Re-run the complete local integrity check with:

```bash
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/verify_download_assets.py \
  --output paper/results/runtime_gates/download_assets.json
```
