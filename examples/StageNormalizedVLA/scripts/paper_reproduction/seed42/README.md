# 15,000 步单种子实验

[结果与已知限制](../../../../../paper/results/reproduction-2026-12-27/) · [环境与数据准备](../../../PAPER_REPRODUCTION.md)

本目录保存 2026 年 12 月复现使用的队列、配方检查、诊断与制图代码。训练种子 42，测评种子 7。主实验固定 H=8，语义终点和 Full 各自独立评测。四套 LIBERO 和两个 RLBench 任务的结果分别汇总。训练核心版本为 `e8169c3`，复用的早期 Goal、Long 产物详见结果页。

## 只复核发布数据

从仓库根目录执行。第一条检查只使用 Python 标准库。第二条适用于已经获得私有数据集访问权限、并将对应版本的录像下载至本地的用户。

```bash
src=examples/StageNormalizedVLA/scripts/paper_reproduction/seed42
results=paper/results/reproduction-2026-12-27
python "$src/verify_snapshot.py" "$results"
python "$src/verify_snapshot.py" "$results" --movies /path/to/STARVLA-rollouts
```

脚本逐回合核对方法、初态指纹和成功数，重算消融差值，检查每条配对录像能在索引中找到。提供录像目录时还会比对字节数和 SHA-256。输入清单包含早期探索、验证和冒烟测试，主表只统计 `episodes.csv` 中的正式测试。

## 续跑服务器队列

以下脚本依赖 [原实验流程](../README.md) 已有的 `playground/` 目录。使用已安装依赖的 Python，准备 `playground/venvs/libero`、`playground/venvs/rlbench-96a101a`、LIBERO 配置及 CoppeliaSim。还需 tmux、flock、Xvfb 和可用的 GPU 0。固定评测端口为 16711 和 16712。

检查点依赖包括 `Checkpoints/paper-15k-1b7e827` 下的 Long、Goal 和 RLBench 的种子 42 模型与训练配方，以及同名评测目录中已有的 Long 固定 H=8 测试和验证、Goal 固定 H=8 验证、Long 与 Goal 的 Endpoint 测试。先按原流程生成这些输入。Spatial 和 Object 的 BC 及阶段标注由固定 H=8 队列准备。发布副本直接读取本仓库源码，运行时先将脚本复制至独立的工作目录。不要在活动队列上覆盖脚本。

```bash
set -e
export STARVLA_PYTHON="$(command -v python)"
src=examples/StageNormalizedVLA/scripts/paper_reproduction/seed42
state="$PWD/playground/Reproduction"
mkdir -p "$state/1b7e827-5k"
for d in fixed-h8-15k endpoint-full-15k parallel-15k e347-15k; do
  test ! -e "$state/$d"
  cp -R "$src/$d" "$state/"
done
cd "$state/e347-15k"
bash partitions.sh
bash e4/preflight.sh
cd "$state"
bash fixed-h8-15k/queue.sh
grep -q 'finished failure_flag=0' <(tail -1 fixed-h8-15k/queue.log)
tmux new-session -d -s starvla-train-15k -c "$state/parallel-15k" 'bash train.sh'
tmux new-session -d -s starvla-endpoint-full-15k -c "$state/endpoint-full-15k" 'bash queue.sh'
tmux new-session -d -s starvla-e4-15k -c "$state/e347-15k" 'bash e4/queue.sh'
```

训练和测评各有一条队列。训练校验通过后写入 `parallel-15k/status/*.ready`。测评按模型等待标记。已有模型、回合和检查点经检查后复用。恢复训练依赖同一步数的模型和训练状态文件，恢复点之后未保存的步数会重跑。检查各队列日志的 `failure_flag` 和各组的 `.failed` 标记。原数据路径和训练配方必须匹配。

E4 在 Goal、Long 各做五个变体。Neither、Reward only 和 Proximal only 分别关闭两项、只保留奖励加权、只保留近端约束，与 Full 共享 0.1 的动力学损失权重。Uniform、Coarse 改变分段方式，与 Endpoint 共享 0 的动力学损失权重。

## 分析与制图

在复制后的 `playground/Reproduction/e347-15k` 下按需执行。E3 使用训练示范。E7 使用 LIBERO Goal 官方 HDF5 示范和软件渲染仿真，保存终态窗口的 8 个候选。每条命令会产生相应中间文件。E1 需要原始 Long、Goal 阶段统计和 Spatial、Object 的完整标注。下面的汇总以主实验 15 组测评通过为前提。

```bash
set -e
source env.sh
"$py" e3/audit.py
bash e3/run.sh
bash e3/run_speed.sh
bash e7.sh 0 50 && date -Is > e7/ready
bash e7/score.sh
bash e7_followup/generate.sh
bash e7_followup/scoring.sh
"$py" followup.py
"$py" closeout/report.py
"$py" closeout/e1_table.py
"$py" closeout/main_paper.py
"$py" closeout/charts.py
"$py" closeout/gallery.py
"$py" closeout/audit_movies.py main
"$py" closeout/build_closeout.py
```

`closeout/report.py --watch` 和 `closeout/build_closeout.py --watch` 可在两个进程中运行，跟随 E4 完成状态更新表格和压缩包。`closeout/audit_movies.py e4` 逐组检查录像。服务器版索引相对于本地 closeout 目录，GitHub 发布版已转换为相对于 Hugging Face 数据集根目录的路径。
