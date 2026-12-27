# STARVLA 单种子复现 · 2026-12-27

[复现清单](../../../examples/StageNormalizedVLA/PAPER_REPRODUCTION_PROGRESS.md) · [脚本与核验命令](../../../examples/StageNormalizedVLA/scripts/paper_reproduction/seed42/) · [统计口径](NOTES.md) · [录像索引](videos.csv) · [Hugging Face 私有数据集](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts)

这版结果覆盖 15 组主实验和 6 组已核验消融。训练 15,000 步，训练种子 42，仿真种子 7。新增实验基于 `e8169c3`，沿用 [12 月 22 日](../reproduction-2026-12-22/) 的 Long 固定 H=8 测试与 Long、Goal 的语义终点评测。没有把早期 5,000 步、验证集、其他种子或按验证集选择 H 的成绩混入本表。

## 配对闭环测试

下表为成功率，单位为百分比。每种方法在四套 LIBERO 上各测 10 个任务，每个任务取 40 个相同初态。RLBench 对两个任务各测 20 个初态，采用每回合独立重置的新版流程。三个方法在 RLBench 均为 0/40，保留所有失败。详情见[终止原因](outcomes.csv)。

| 套件 | Fixed-H=8 | Semantic Endpoint | Full |
| --- | ---: | ---: | ---: |
| Spatial | 58.50 | 61.50 | 51.50 |
| Object | 61.00 | 67.75 | 62.00 |
| Goal | 55.50 | 55.50 | 53.50 |
| Long | 10.75 | 11.00 | 8.75 |
| **LIBERO 均值** | **46.44** | **48.94** | **43.94** |
| RLBench | 0.00 | 0.00 | 0.00 |

Semantic Endpoint 在四套 LIBERO 上的均值比固定 H=8 高 2.50 个百分点，Full 低 2.50 个百分点。本次只报告一个训练种子。[组别统计](main.csv) · [任务统计](tasks.csv) · [配对区间](comparisons.csv) · [LaTeX](main.tex) · [PDF](main_effects.pdf)

![四个 LIBERO 套件相对固定 H=8 的配对差值](main_effects.png)

## E4 消融

6 组通过初态和录像核验。Uniform 和 Coarse 共 4 组尚待核验，未计入成功率。每个已完成的组有 400 个测试回合，配对差值以百分点为单位。12 月 27 日 Goal Uniform 从第 10,000 步检查点恢复并完成 15,000 步，测评还在进行。Long Proximal only 续测时复用了已完成的 360 个回合，补齐其余 40 个并核对了 400 个不同的任务与初态组合。

[逐组状态](e4.csv) · [配对区间](e4_paired.csv) · [LaTeX](e4_ablation.tex) · [PDF](e4_ablation.pdf)

![消融结果与各自参考方法](e4_ablation.png)

## 诊断数据与论文图

| 分析 | 覆盖范围 | 原始记录及汇总 | 插图与表格 |
| --- | --- | --- | --- |
| E1 阶段边界 | 四套 LIBERO 的训练示范 | [跨阶段比例](e1_stages.csv) | [PNG](e1_stages.png) · [PDF](e1_stages.pdf) · [TeX](e1_stages.tex) |
| E3 历史帧扰动 | 20 个任务，240 条记录 | [逐条记录](e3_records.jsonl) · [汇总](speed_summary.csv) · [阶段切换](diagnostics.csv) | [PNG](e3_history.png) · [PDF](e3_history.pdf) · [TeX](e3_history.tex) |
| E7 终态窗口排序 | Goal 的 4 个任务，364 个起点，2,912 个候选 | [状态及评分](e7_records.jsonl) · [汇总](results.csv) | [PNG](e7_ranking.png) · [PDF](e7_ranking.pdf) · [TeX](e7_ranking.tex) |

E3 和 E7 是局部诊断。独立人工标注、闭环暂停恢复、完整轨迹评估及 E6 未纳入本次结果。

## 录像与证据

- [全部正式回合](episodes.csv) 有 7,320 条，包含初态指纹、实际成败、解码帧数和录像路径。主实验 4,920 个视频和已完成消融 2,400 个视频已逐帧核验，共 2,125,131 帧。
- [三方法配对表](all_resets.csv) 覆盖 1,640 个初态。[选例表](video_selection.csv) 按观察到的成败组合选择 33 组、99 个视频，仅供选图。
- [录像总索引](videos.csv) 的路径相对于 Hugging Face 数据集根目录。该清单还包含早期、验证、冒烟测试和进行中的视频。请以正式回合表确定统计范围。截至北京时间 2026-12-27 19:50，本次快照共包含 12,457 个 MP4，逐文件核对远端大小与 SHA-256 通过。包括上次保留的 5,024 个和本次新增的 7,433 个。持续测评中新生成的回合以此时间为界。

[点击浏览 33 组视频对照](video_examples.md) · [固定版本数据集](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts/tree/9fbdb5d039296486664d59ed1f920cf87b79743c) · [数据集内快照索引](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts/tree/9fbdb5d039296486664d59ed1f920cf87b79743c/snapshots/2026-12-27)

| 录像目录 | 文件数 |
| --- | ---: |
| `runs/e4-15k/` | 2,675 |
| `runs/endpoint-full-15k/` | 2,480 |
| `runs/fixed-h8-15k/` | 1,460 |
| `runs/paper-30k-1b7e827/` | 2 |
| `runs/paper-5k-1b7e827/` | 815 |
| `runs/paper-96a101a/` | 1 |
| 12 月 22 日已有录像 | 5,024 |

数据集保持私有。登录获授权的 Hugging Face 账户后，可以按下方命令下载快照并校验。下载量约 3.20 GB。

```bash
hf download brownyangw/STARVLA-rollouts --repo-type dataset --revision 9fbdb5d039296486664d59ed1f920cf87b79743c --local-dir /path/to/STARVLA-rollouts
python examples/StageNormalizedVLA/scripts/paper_reproduction/seed42/verify_snapshot.py paper/results/reproduction-2026-12-27 --movies /path/to/STARVLA-rollouts
```
