# 训练、评测与证据导出

[2026-12-28 主实验与完整 E4](../../../../paper/results/reproduction-2026-12-28/) · [2026-12-27 固定 H=8 与消融结果](../../../../paper/results/reproduction-2026-12-27/) · [15k 并行队列与校验](seed42/)

[2026-12-22 结果及限制](../../../../paper/results/reproduction-2026-12-22/) · [环境准备](../../PAPER_REPRODUCTION.md)

在仓库根目录、已激活的 StarVLA 环境中执行。脚本沿用服务器的 `playground/` 数据、模型、仿真环境和输出目录布局。训练代码基线为 `96a101a`。如通过 `STARVLA_SOURCE` 指向独立工作树，须确保其包含本次的 RLBench 独立重置修复。可用 `STARVLA_PYTHON` 指定解释器。

## 只运行 Spatial 和 Object

在更新后的复现分支执行。默认沿用 Goal、Long 的 `playground/venvs/libero`、`playground/ThirdParty/LIBERO`、`playground/LIBERO_CONFIG_96a101a` 和 `playground/Pretrained_models/`。后者需有 Qwen2.5-VL-3B-Instruct，以及首次生成阶段标注时使用的 Qwen3-VL-4B-Instruct。请先确认旧队列已经退出。更新代码不会向运行中的 shell 自动追加任务。

```bash
unset STARVLA_SOURCE EVAL_ONLY
export STARVLA_PYTHON="$(command -v python)"
scripts=examples/StageNormalizedVLA/scripts/paper_reproduction
# 首次下载使用 hf CLI。已有数据或离线检查时去掉 --download。
python "$scripts/prepare_libero.py" --download
bash "$scripts/queue.sh" --15k --dry-run
# 依次运行 Spatial 42、43，再运行 Object 42、43
bash "$scripts/queue.sh" --15k
```

离线服务器可在联网机器使用 `--download --data-root /path/to/staging`，将两个完整数据目录复制到服务器的 `playground/Datasets/LEROBOT_LIBERO_DATA/` 下。目录名为 `libero_spatial_no_noops_1.0.0_lerobot` 和 `libero_object_no_noops_1.0.0_lerobot`。队列只做本地检查，核对示范索引、元数据帧数、逐条 Parquet、主相机和腕部视频是否存在且非空。缺少 `meta/modality.json` 时复制仓库模板。

| 目的 | 单独执行以下命令 |
| --- | --- |
| 只跑某一套 15k | `bash "$scripts/queue.sh" --15k libero_object` 或将最后一个参数换为 `libero_spatial` |
| 两套短预算，种子 44 | `bash "$scripts/queue.sh" libero_spatial libero_object` |
| 只重算一套统计 | `PYTHONPATH="$PWD" python "$scripts/summarize.py" --suite libero_spatial --steps 15000` |

两档预算共用队列锁，默认使用 GPU 0。换卡时同步设置 `CUDA_VISIBLE_DEVICES` 与 `GPU_ID`。中断后重跑相同命令，复用已完成的权重、已有标注和评测记录，有训练状态时从检查点恢复。若启动失败请查看对应套件日志。两套正式队列共训练 28 个模型，计划保存 6,400 个验证和测试回合的 MP4，请预留存储空间。

### 选 H 和配对规则

1. 每套件、每种子单独训练 BC，使用同一份 BC 初始化四档 Fixed-H（4、8、16、32）、Endpoint 和 Full。缺少阶段标注时自动生成。要求所有示范都有标注，目标共享轨迹内存在 t+32 的采样限制。
2. 评测种子固定为 7。各 H 在 10 个任务的初态 0–9 上验证，每档 100 次。按成功次数选 H，同分取较小值。保存 `<suite>_s<seed>_selection.json` 后才测试。每任务上限为 Spatial 220 步、Object 280 步。
3. Fixed-H*、Endpoint 和 Full 在初态 10–49 各测试 400 次。核对训练配方、检查点路径、初态指纹和录像。每套件 15k 有 800 组三策略记录，5k 为 400 组。任务等权，按训练种子及任务内配对初态做 20,000 次 bootstrap。5k 区间仅反映初态波动。Full 与 Endpoint 的动力学辅助损失权重也不同，差值不能单独归因于奖励加权。

### 结果位置

- 15k 日志在 `playground/Reproduction/15k-extra/`。查看 `queue.log`、`<suite>-s<seed>.log` 和 `summary.log`。5k 日志在 `playground/Reproduction/1b7e827-5k/`。
- 权重和评测分别在 `playground/Checkpoints/<tag>/` 和 `playground/evaluations/<tag>/`。15k 使用 `paper-15k-extra`，5k 使用 `paper-5k-1b7e827`。训练数据的 E1 统计共用 `playground/evaluations/e1-stages/<suite>/`。
- 评测目录下的 `e2-paired/<suite>-42-43.json` 记录成功率及配对差值区间，同名 `.csv` 是分任务表，`.episodes.csv` 含三策略逐回合结果和相对评测目录的录像路径。5k 文件后缀改为 `-44`。新增数据独立于下方历史导出流程。

## 复算原有 15,000 步结果

需要数据集标注以及本地验证、测试记录。只读取 GitHub 上的汇总表无法重新运行仿真。

```bash
export PYTHONPATH="$PWD"
scripts=examples/StageNormalizedVLA/scripts/paper_reproduction
root=playground/evaluations/paper-15k-1b7e827
python "$scripts/e1_stages.py"
python "$scripts/e2_libero.py"
python "$scripts/export_evidence.py" "$root" "$root/evidence"
```

前两条命令分别写入 `$root/e1-stages` 和 `$root/e2-paired`，后者固定使用种子 42 和 43。导出脚本从原始平铺目录建立录像清单，核对逐回合比较与已有配对 CSV 是否一致。独立重置后的 RLBench 记录在单独的 `rlbench-v2/` 中。

## 生成本地样例包

使用原始录像和已发布的索引。脚本会核对每个文件的 SHA-256，拒绝覆盖已有压缩包。包中包含 `samples.csv` 和以录像 ID 命名的 16 个 MP4。

```bash
python "$scripts/make_preview.py" paper/results/reproduction-2026-12-22 "$root" /tmp/libero-preview.zip
```

## 种子 44 的 5,000 步队列

复用 Long 的 15,000 步 BC 训练目录下的 `checkpoints/steps_5000_pytorch_model.pt`。可用 `LONG_BC` 指定同一检查点的位置。Goal 和 RLBench 各训练一份 BC。每个套件运行四档 Fixed-H、endpoint 和 full，并用验证集选择 H。LIBERO 每任务验证 10 次、测试 40 次，RLBench 每任务验证 10 次、测试 20 次。无参数时按 Long、Goal、RLBench、Spatial、Object 顺序执行。原三套配对测试选定的 Fixed-H 与 endpoint，新增两套还测试 full。

```bash
bash "$scripts/queue.sh"
```

队列使用文件锁避免重复启动，按套件调用 `run_suite.sh`，成功后调用 `summarize.py`。日志写入 `playground/Reproduction/1b7e827-5k/`，权重和评测分别写入 `playground/Checkpoints/paper-5k-1b7e827/` 与 `playground/evaluations/paper-5k-1b7e827/`。单种子区间仅反映任务内初态波动。队列最后会在已有历史权重时单独复测 15,000 步的 RLBench 种子 42、43，保留原始结果。
