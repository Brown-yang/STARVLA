# Beyond Fixed Horizons 期刊实验复现

从仓库根目录执行以下 Bash 命令。已有 Goal、Long 环境的服务器可直接用[新增两套的 15k 队列](scripts/paper_reproduction/README.md)。下方为逐步执行示例，Long 的代码名是 `libero_10`。训练、仿真、结果统计可分别运行。所有定量结果都由服务器上的策略 rollout 产生。

| 实验 | 训练输入 | 评测 |
| --- | --- | --- |
| LIBERO-Spatial | Spatial 示范，7 维动作 | 10 个空间关系任务 |
| LIBERO-Object | Object 示范，7 维动作 | 10 个物体选择任务 |
| LIBERO-Goal | Goal 示范，7 维动作 | 10 个目标操作任务 |
| LIBERO-Long | Long 示范，7 维动作 | 10 个长时序组合任务 |
| RLBench | 插充电器、叠积木、抓取抬升示范，8 维绝对末端动作 | 默认插充电器与叠积木；可加 `pick_and_lift` |

## 1. 权重和数据

使用仓库的 StarVLA 训练环境。默认视觉语言骨干为 Qwen2.5-VL-3B-Instruct，动作头为 GR00T。下列目录约定也可用训练脚本的 `--vlm` 和 `--data-root` 修改。离线服务器可将下载后的目录整体复制过去。

```bash
export EXP=examples/StageNormalizedVLA/experiments
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export LIB_DATA="$PWD/playground/Datasets/LEROBOT_LIBERO_DATA"
export RL_DATA="$PWD/playground/Datasets/LEROBOT_RLBENCH_DATA"
export VLM="$PWD/playground/Pretrained_models/Qwen2.5-VL-3B-Instruct"

hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir "$VLM"
for suite in libero_goal libero_10 libero_spatial libero_object; do
  name="${suite}_no_noops_1.0.0_lerobot"
  hf download "IPEC-COMMUNITY/$name" --repo-type dataset --local-dir "$LIB_DATA/$name"
  cp -n examples/LIBERO/train_files/modality.json "$LIB_DATA/$name/meta/modality.json"
done

for task in pick_and_lift plug_charger_in_power_supply stack_blocks; do
  name="rlbench_${task}"
  hf download "WWZzz/$name" --repo-type dataset --local-dir "$RL_DATA/$name"
done
python "$EXP/prepare_rlbench_lerobot.py" --data-root "$RL_DATA"
```

RLBench 的这三个 LeRobot v3 数据集均有前置、腕部相机。注册的动作顺序为 `x,y,z,qx,qy,qz,qw,gripper`。两种平台分别训练 BC。若复用已有 LIBERO 4-in-1 BC，请在论文写明它的训练套件含 Long。使用 Long 示范训练的实验属于套件内评测。

**阶段标注**。BC 可以直接使用示范。Fixed-H 和阶段终点两组均读取相同的离线阶段标签，用于监督在线 tracker。已有 canonical JSONL 时，放入各数据集的 `meta/stage_annotations.jsonl`，或使用 `--annotations` 指向带数据集名称的合并文件。缺少标注时，可运行以下函数。选择 Long 的主相机和 RLBench 的前置相机，保持阶段词汇和编号一致。使用仓库已支持的本地视频标注模型设置 `ANNOTATOR`。

```bash
export ANNOTATOR="$PWD/playground/Pretrained_models/Qwen3-VL-4B-Instruct"

annotate_dataset() {
  local ds="$1" camera="$2" name i
  local -a stages=() mapping=()
  name="$(basename "$ds")"
  local labels=(approach contact grasp manipulate transfer release)
  for i in "${!labels[@]}"; do
    stages+=(--stage-name "${labels[i]}")
    mapping+=(--stage-map "${labels[i]}=$i")
  done
  python "$EXP/build_stage_annotation_manifest.py" --dataset-root "$ds" --video-key "$camera" \
    --output "$ds/meta/stage_video_manifest.jsonl" &&
  python starVLA/dataloader/video_llm_stage_annotator.py --manifest "$ds/meta/stage_video_manifest.jsonl" \
    --model "$ANNOTATOR" --dataset-name "$name" "${stages[@]}" --resume \
    --output "$ds/meta/stage_raw.jsonl" &&
  python starVLA/dataloader/stage_annotations.py --input "$ds/meta/stage_raw.jsonl" \
    --dataset-name "$name" "${mapping[@]}" --confidence-threshold 0.2 \
    --merge-short-stages 2 --smooth-label-flips 1 --output "$ds/meta/stage_annotations.jsonl"
}
annotate_dataset "$LIB_DATA/libero_10_no_noops_1.0.0_lerobot" observation.images.image
# 其他套件按需使用同一函数
# for s in libero_goal libero_spatial libero_object; do
#   annotate_dataset "$LIB_DATA/${s}_no_noops_1.0.0_lerobot" observation.images.image || break
# done
# for d in "$RL_DATA"/rlbench_*; do annotate_dataset "$d" observation.images.front || break; done
```

核对标注的轨迹覆盖率、各阶段数量与对应视频。训练启动时会打印每套数据实际保留的帧数。构建语义标签的完整说明见[阶段标注文档](README.md)。

## 2. 训练

`fixed` 与 `endpoint` 使用同一套件的 BC 动作头、冻结的同一骨干、相同 tracker、历史偏移 `[-4,-2]`、动作块长 8、训练步数和采样种子。两者关闭 SPF。改变的是潜变量目标取自 `t+H` 还是当前语义阶段的终点。四个 H 共享同一采样范围，要求当前帧有有效阶段终点且轨迹内存在 `t+32`；短轨迹和尾部样本因此会减少。BC 使用整套示范。如需留出示范轨迹，先构建仅含训练示范的独立数据目录。

先用下方第一条 Python 命令检查 Long 数据和骨干路径，再在单卡用两步训练检查权重加载和保存。冒烟目录与正式目录分开。

```bash
SUITE=libero_10
RUN="$PWD/playground/Checkpoints/paper-smoke"
common=(--run-root "$RUN" --steps 2 --save-interval 1 --batch-size 1 --vlm "$VLM")
python "$EXP/train_paper.py" "$SUITE" bc "${common[@]}" --check-assets
python "$EXP/train_paper.py" "$SUITE" bc "${common[@]}"
BC="$RUN/${SUITE}_bc_s42/final_model/pytorch_model.pt"
python "$EXP/train_paper.py" "$SUITE" fixed --horizon 8 --bc-checkpoint "$BC" "${common[@]}"
python "$EXP/train_paper.py" "$SUITE" endpoint --bc-checkpoint "$BC" "${common[@]}"
```

手动训练示例使用独立的 100k 预算。复现实测 15k 对照请用上方队列。其他套件可将 `SUITE` 改为 `libero_spatial`、`libero_object`、`libero_goal` 或 `rlbench_contact_rich`，分别获得自己的 BC。所有方法保持相同的设备数、每卡批量和训练预算。若仅检查命令，添加 `--print-command` 即可。恢复中断的训练时，在原命令后加 `--resume`。

```bash
SUITE=libero_10
SEED=42
RUN="$PWD/playground/Checkpoints/paper"
common=(--seed "$SEED" --run-root "$RUN" --vlm "$VLM" --batch-size 4 --num-processes 1 --steps 100000)
python "$EXP/train_paper.py" "$SUITE" bc "${common[@]}"
BC="$RUN/${SUITE}_bc_s${SEED}/final_model/pytorch_model.pt"
for H in 4 8 16 32; do
  python "$EXP/train_paper.py" "$SUITE" fixed --horizon "$H" --bc-checkpoint "$BC" "${common[@]}" || break
done
python "$EXP/train_paper.py" "$SUITE" endpoint --bc-checkpoint "$BC" "${common[@]}"
python "$EXP/train_paper.py" "$SUITE" full --bc-checkpoint "$BC" "${common[@]}"
```

`full` 在阶段终点模型中开启 H=8 的动作动力学监督、奖励加权和近端约束。`reward_only` 和 `prox_only` 分别关闭另一项优化。正式统计重复多个训练种子并保留每个种子的结果。单种子配对差值只衡量该次训练的策略。

## 3. LIBERO 评测与录像

使用已安装的 LIBERO 客户端环境。首次配置时运行仓库的环境冒烟脚本，生成指向本机资源的 LIBERO 配置并验证相机。将下方的解释器和 LIBERO 路径改为服务器上的实际位置。本节默认评测上一步正式训练的 Long 检查点。

```bash
export STARVLA_PYTHON="$(command -v python)"
export LIBERO_PYTHON="$PWD/playground/venvs/libero/bin/python"
export LIBERO_HOME="$PWD/playground/ThirdParty/LIBERO"
export LIBERO_CONFIG_DIR="$PWD/playground/LIBERO_CONFIG"
"$LIBERO_PYTHON" "$EXP/smoke_libero_env.py" --libero-home "$LIBERO_HOME" \
  --config-dir "$LIBERO_CONFIG_DIR" --task-suite "$SUITE"
export TASK_SUITE_NAME="$SUITE" EVAL_SEED=7 SAVE_VIDEOS=1
eval_libero_run() {
  CKPT="$RUN/$1/final_model/pytorch_model.pt" \
    EVAL_LOG_DIR="$PWD/playground/evaluations/$1/$2" START_EPISODE="$3" NUM_TRIALS="$4" \
    bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh
}
# 在每个任务的前 10 个 reset 上选择 H，确定 H 后锁定测试区间。
for H in 4 8 16 32; do eval_libero_run "${SUITE}_fixed_h${H}_s${SEED}" val 0 10 || break; done
# 这里的 8 是命令示例。用验证集选出的 H 替换。
BEST_H=8
eval_libero_run "${SUITE}_fixed_h${BEST_H}_s${SEED}" test 10 40
eval_libero_run "${SUITE}_endpoint_s${SEED}" test 10 40
```

快速评测可用 `MAX_TASKS=1` 和 1 个 reset，并使用单独的输出路径。正式评测保存每个 reset 的首态指纹、成败、实际步数、推理诊断和含终帧的 MP4。默认目录或示例中的 `EVAL_LOG_DIR` 均可复用以接续同一实验。不同 checkpoint、评测设置和 reset 区间应使用不同目录。

## 4. RLBench 闭环评测

使用独立客户端环境安装 CoppeliaSim 4.1.0、PyRep 和 RLBench。验证本实现时使用的 PyRep 提交为 `8f420be8064b1970aae18a9cfbc978dfb15747ef`，RLBench 提交为 `02720bba4c73fe02eb75df946b8791b806028a9d`。无物理显示器的机器也需要可创建 OpenGL 上下文的 X display。可使用 NVIDIA X server 或启用 GLX 的 Xvfb。首次安装参见 [RLBench 上游说明](https://github.com/stepjam/RLBench#install)。

```bash
# 在 RLBench 客户端环境安装，上游 CoppeliaSim 压缩包已解压至此目录。
export COPPELIASIM_ROOT="$HOME/CoppeliaSim"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_PLUGIN_PATH="$COPPELIASIM_ROOT"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT/platforms"
python -m pip install 'git+https://github.com/stepjam/PyRep.git@8f420be8064b1970aae18a9cfbc978dfb15747ef'
python -m pip install 'git+https://github.com/stepjam/RLBench.git@02720bba4c73fe02eb75df946b8791b806028a9d'
python -m pip install 'websockets>=15' msgpack matplotlib pillow 'imageio[ffmpeg]' typing_extensions
```

终端 A 在训练环境启动对应策略，每次评估一个检查点。固定步长和阶段终点分别启动、分别保存结果。

```bash
VARIANT=rlbench_contact_rich_endpoint_s42
CKPT="$PWD/playground/Checkpoints/paper/$VARIANT/final_model/pytorch_model.pt"
python -m deployment.model_server.server_policy --ckpt_path "$CKPT" --port 6712 --device cuda --use_bf16
```

终端 B 在 RLBench 环境运行。先用 `--episodes 1 --max-steps 2` 写入单独的冒烟目录并检查录像。正式实验固定相机、动作预算、任务列表、seed 和 reset ID。代码记录首帧指纹并检查相机非空。第 0 帧为执行策略前的双视角观测。

```bash
VARIANT=rlbench_contact_rich_endpoint_s42
python -m examples.StageNormalizedVLA.experiments.eval_rlbench \
  --host 127.0.0.1 --port 6712 --seed 7 --start-episode 10 --episodes 20 --max-steps 200 \
  --tasks plug_charger_in_power_supply stack_blocks \
  --output "playground/evaluations/$VARIANT/test"
```

客户端接收去归一化的世界系末端位姿与夹爪，向绝对位姿 IK 控制器发动作。成功使用 RLBench 稀疏任务奖励，超时、无效 IK 和无奖励终止分别记录。输出包括每回合的 JSON、前置和腕部并排的 MP4、任务汇总及评测设置。正式比较保留相同的 variation 调度（reset ID 对任务 variation 数取余）。按 variation 报告结果有助于区分训练覆盖与新组合。

## 5. 生成配对表和论文仿真图

两组使用相同套件、任务、seed 和 reset ID。程序逐条核对首态指纹，拒绝比较不同 reset 或缺失的回合。CSV 中 `endpoint_only` 是仅阶段终点策略成功的次数，`fixed_only` 为反向次数，`delta_pp` 为成功率差（百分点）。下例从视频取同一 reset 的共同时间步；可用 `--frames 0 12 24 36` 指定两段视频均有的帧。

```bash
EVAL="$PWD/playground/evaluations"
python "$EXP/compare_rollouts.py" \
  --fixed "$EVAL/${SUITE}_fixed_h${BEST_H}_s${SEED}/test" --endpoint "$EVAL/${SUITE}_endpoint_s${SEED}/test" \
  --task 0 --episode 10 --figure "$EVAL/long_task0_reset10.png" > "$EVAL/long_paired.csv"
```

RLBench 使用相同命令，将两个目录换成对应的 RLBench 输出，将 `--task` 改为 `plug_charger_in_power_supply` 或 `stack_blocks`。并排展示成功和失败的真实回合时保留 task、reset 和 checkpoint，便于从论文图回查原视频。
