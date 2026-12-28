# STARVLA 单种子复现 · 2026-12-28

[复现清单](../../../examples/StageNormalizedVLA/PAPER_REPRODUCTION_PROGRESS.md) · [脚本与核验命令](../../../examples/StageNormalizedVLA/scripts/paper_reproduction/seed42/) · [统计口径](NOTES.md) · [录像索引](videos.csv) · [Hugging Face 私有数据集](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts)

这版结果覆盖 15 组主实验和 10 组已核验消融。训练 15,000 步，训练种子 42，仿真种子 7。新增实验基于 `e8169c3`，沿用 [12 月 22 日](../reproduction-2026-12-22/) 的 Long 固定 H=8 测试与 Long、Goal 的语义终点评测。没有把早期 5,000 步、验证集、其他种子或按验证集选择 H 的成绩混入本表。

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

10 组消融全部完成，每组 400 个回合。与 [12 月 27 日快照](../reproduction-2026-12-27/) 相比，新增 Goal 和 Long 的 Uniform、Coarse 四组，共 1,600 条正式结果。两行参考值取自主表。成功率单位为百分比。

| 方法 | Goal | Long |
| --- | ---: | ---: |
| Full（参考） | 53.50 | 8.75 |
| Neither | 54.50 | 10.50 |
| Reward only | 56.00 | 9.75 |
| Proximal only | 58.50 | 10.75 |
| Semantic Endpoint（参考） | 55.50 | 11.00 |
| Uniform | 58.50 | 10.50 |
| Coarse | 55.75 | 11.25 |

前三个消融与 Full 比较，后两个与 Semantic Endpoint 比较。Goal 上 Uniform 比参考方法高 3.00 个百分点，Long 上 Coarse 高 0.25 个百分点。10 个配对差值的 95% 区间均包含 0。[逐回合配对文件](e4_episodes.csv) 提供每一对的初态指纹、两种结果和视频路径。

12 月 27 日 Goal Uniform 从第 10,000 步恢复到 15,000 步。Long Proximal only 续测保留 360 个已有回合，补齐 40 个，共核验 400 个不同的任务与初态组合。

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

- [正式回合表](episodes.csv) 共 8,920 条。主实验 4,920 条，E4 消融 4,000 条，包含初态指纹、成败、帧数和视频路径。逐帧检查共 2,682,792 帧，未发现解码、时间戳或帧数问题。[分组核验摘要](video_audit.csv)
- [三方法配对表](all_resets.csv) 覆盖 1,640 个初态。[选例表](video_selection.csv) 包含 33 组、99 个对照视频，供选图使用。
- [Long 仿真警告](simulator_warnings.csv) 记录 Full、Neither、Reward only、Uniform、Coarse 日志中的 8 条 MuJoCo QACC 数值不稳定警告。日志无法确定每条警告对应的回合，警告数不能当作受影响的回合数。保留全部回合，不据此推断失败原因。
- [录像总索引](videos.csv) 路径相对 Hugging Face 数据集根目录。包含验证、冒烟测试和早期实验，请按正式回合表确定统计范围。

### 远端版本

[33 组主实验与 20 对消融视频](video_examples.md) · [Hugging Face 固定版本](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts/tree/cc3f9c5dbc7c37b6b7471e11f7bc4af3dc146e8f) · [结果与索引](https://huggingface.co/datasets/brownyangw/STARVLA-rollouts/tree/cc3f9c5dbc7c37b6b7471e11f7bc4af3dc146e8f/snapshots/2026-12-28)

已逐个核对远端文件大小与 SHA-256，共 13,782 个 MP4，合计 3.57 GB。完整保留 12 月 27 日的 12,457 个文件，新增 1,325 个。新增的 1,600 条正式评测记录中，Goal Uniform 的 275 个视频已在上一版保存。

数据集保持私有。授权账户登录 Hugging Face 后，可从仓库根目录下载固定版本并核对本地录像。

```bash
hf download brownyangw/STARVLA-rollouts --repo-type dataset --revision cc3f9c5dbc7c37b6b7471e11f7bc4af3dc146e8f --local-dir /path/to/STARVLA-rollouts
python examples/StageNormalizedVLA/scripts/paper_reproduction/seed42/verify_snapshot.py paper/results/reproduction-2026-12-28 --movies /path/to/STARVLA-rollouts
```
