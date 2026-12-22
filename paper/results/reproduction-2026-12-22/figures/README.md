# 从实测回放生成论文插图

这两张图使用 15,000 步的 LIBERO 测试录像，训练种子为 42，评测种子为 7。配对双方的初始状态指纹、任务、初态编号和结局均与[逐回合记录](../paired_episodes.csv)一致。每个任务从[样例清单](../samples.csv)取两对胜负相反的回合。成功率请引用[完整测试结果](../README.md)。

| 用途 | 论文图 | 插图片段 | 原始帧索引 | 模型预测 |
| --- | --- | --- | --- | --- |
| E6 主文候选 | [LIBERO-Long PDF](libero_long.pdf) | [LaTeX](libero_long.tex) | [20 帧](libero_long_frames.csv) | [时间线](libero_long_tracker.csv) |
| 补充材料候选 | [LIBERO-Goal PDF](libero_goal.pdf) | [LaTeX](libero_goal.tex) | [20 帧](libero_goal_frames.csv) | [时间线](libero_goal_tracker.csv) |

## 插入论文

1. 将 PDF 与同名的 `.tex` 放到论文项目的 `figures/rollouts/` 下。使用已有的 `graphicx` 宏包。
2. 主文用 `\input{figures/rollouts/libero_long.tex}` 替换原始 `fig:libero-stage-rollouts` 图块及其紧前的介绍段。沿用原标签，避免重复定义。相应修改文中的合成数据声明，明确这幅图来自实测，并保留对其他合成结果的披露。
3. 附录可用 `\input{figures/rollouts/libero_goal.tex}`。两图都采用双栏通栏布局。

## 读图与复核

首帧为执行第一个策略动作之前的画面，帧号从 0 开始。前四列在两种方法之间按动作步对齐，最后一列取各自终止观测。时间线每个色标对应一次实际输出，黑线标记回合终点。模型阶段预测不能充当独立人工标注。E6 中的人工阶段边界、首次偏差、首个未完成的前置操作及外部基线仍待补齐。

关键帧来自原始 MP4 解码，保留完整的 256 × 256 像素画面。CSV 中的 `video_id` 对应[录像索引](../videos.csv)，`frame` 是原片帧号，`sha256` 是原片校验值。运行下列命令可在本地重建 40 张单帧 PNG、两张完整 PDF、300 dpi PNG、预览图和 CSV。需要 NumPy、Matplotlib、ImageIO、imageio-ffmpeg 和本地的原始回合记录及视频。

```bash
report=paper/results/reproduction-2026-12-22
python examples/StageNormalizedVLA/scripts/paper_reproduction/render_paper_rollouts.py \
  playground/evaluations/paper-15k-1b7e827 "$report" /tmp/libero-paper-figures
```

### LIBERO-Long · 两件物品放入篮子

![LIBERO-Long 的两对同初态回放和阶段预测](libero_long_preview.png)

### LIBERO-Goal · 打开中间抽屉

![LIBERO-Goal 的两对同初态回放和阶段预测](libero_goal_preview.png)
