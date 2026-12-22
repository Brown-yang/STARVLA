# 训练、评测与证据导出

[2026-12-22 结果及限制](../../../../paper/results/reproduction-2026-12-22/) · [环境准备](../../PAPER_REPRODUCTION.md)

在仓库根目录、已激活的 StarVLA 环境中执行。脚本沿用服务器的 `playground/` 数据、模型、仿真环境和输出目录布局。训练代码基线为 `96a101a`。如通过 `STARVLA_SOURCE` 指向独立工作树，须确保其包含本次的 RLBench 独立重置修复。可用 `STARVLA_PYTHON` 指定解释器。

## 复算 15,000 步结果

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

复用 Long 的 15,000 步 BC 训练目录下的 `checkpoints/steps_5000_pytorch_model.pt`。可用 `LONG_BC` 指定同一检查点的位置。Goal 和 RLBench 各训练一份 BC。每个套件运行四档 Fixed-H、endpoint 和 full，并用验证集选择 H。LIBERO 每任务验证 10 次、测试 40 次，RLBench 每任务验证 10 次、测试 20 次。当前配对测试限于选定的 Fixed-H 与 endpoint。

```bash
bash "$scripts/queue.sh"
```

队列使用文件锁避免重复启动，按套件调用 `run_suite.sh`，成功后调用 `summarize.py`。日志写入 `playground/Reproduction/1b7e827-5k/`，权重和评测分别写入 `playground/Checkpoints/paper-5k-1b7e827/` 与 `playground/evaluations/paper-5k-1b7e827/`。单种子区间仅反映任务内初态波动。队列最后会在已有历史权重时单独复测 15,000 步的 RLBench 种子 42、43，保留原始结果。
