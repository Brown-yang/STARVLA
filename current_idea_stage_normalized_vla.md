# 论文 Idea 详细整理：Stage-Normalized Latent World Modeling for VLA

## 0. 论文定位

本文是一篇面向 AAAI 2026 的 VLA / robot learning 论文，核心关注：

```text
long-horizon VLA manipulation
-> semantic stages with heterogeneous durations
-> fixed-horizon latent world-model targets are semantically inconsistent
-> predict current-stage completion transitions instead
-> use the predicted stage target to guide flow-matching action policies
```

论文贡献比例：

```text
7: Stage-Normalized Latent World Modeling
2: Stage-Guided Proximal Flow Optimization
1: Video-LLM Stage Supervision Pipeline
```

其中 7 是论文主创新，2 是 RL + flow matching 方向的辅助创新，1 是让主创新可规模化落地的 stage supervision 管线。

---

## 1. 一句话 Pitch

现有 VLA latent world models 通常预测固定未来步的 latent state `z_{t+H}`，但长程机器人操作由 approach、contact、grasp、transfer、release 等语义阶段组成，同样的 `H` 步在不同阶段代表完全不同的任务进展。本文提出 Stage-Normalized Latent World Modeling，将 world-model 预测目标从 fixed-horizon future state 改为 current-stage completion transition `Δz_t^K = z_end(K) - z_t`。该 stage target 不注入或修改 VLM backbone，而是在 VLM/VLA backbone 输出之后作为 action-side condition 和 dense progress reward 进入 flow action head，用 stage-guided proximal flow optimization 推动 action chunks 朝当前阶段完成方向前进。

---

## 2. 核心问题

### 2.1 VLA 长程操作的真实失败形态

VLA policy 的输入通常是：

```text
visual observation + language instruction + robot state
```

输出是连续动作或 action chunk。对于短程任务，行为克隆或 flow-matching policy 可以学到局部合理动作。但长程任务不是简单局部动作的拼接，而是必须完成一系列语义阶段：

```text
approach -> contact -> grasp -> lift -> transfer -> place/release
```

失败经常不是最终一步突然失败，而是中间某个 stage 没有真正完成：

- approach 没有到达合适 pre-contact pose；
- contact 建立不稳定；
- grasp 没有形成 secure grasp；
- lift 时物体滑落；
- transfer 时姿态不适合后续 release；
- insertion / placement 时错过关键接触窗口。

因此，长程 VLA 的核心瓶颈是：

```text
semantic understanding does not reliably become stage-completing robot behavior
```

### 2.2 Fixed-Horizon Latent Prediction 的问题

很多 VLA/world-model 方法会加入 latent prediction 目标：

```text
predict z_{t+H}
```

也就是用当前 latent state 和动作上下文预测固定 `H` 步之后的 latent state。

这个目标容易构造，但它隐含一个假设：

```text
同样的 H 步在所有 trajectory 位置上有可比的语义含义。
```

机器人操作中这个假设通常不成立。

同样 `H=10`：

- 在 approach 阶段，可能只是末端执行器平滑移动一小段；
- 在 contact / grasp 阶段，可能已经跨过接触、闭合、稳定抓取等关键事件；
- 在 insertion 阶段，可能只完成了精细对齐的一半；
- 在 release 阶段，可能已经完成任务终止状态。

因此 fixed-horizon target 有三个问题：

1. **Semantic mismatch**  
   `z_{t+H}` 是时间对齐的，但不是任务进展对齐的。

2. **Representation conflict**  
   同一个 world model 需要同时拟合低密度平滑位移和高密度接触突变。

3. **Weak control relevance**  
   预测 `H` 步之后的 latent 并不直接回答“当前阶段是否接近完成”。

本文的出发点是：长程操作的监督粒度应由 semantic stage 决定，而不是由固定时间窗口决定。

### 2.3 从 Semantic Signal 到 Action Signal 的信息路由问题

仅仅把结构化语义信息提供给 VLA 不等于 action decoder 一定会使用它。一个重要设计原则是：

```text
structured progress signals should enter the action-generation side,
not only the upstream VLM token stream.
```

因此，本文不把 stage target / stage-completion signal 插入 VLM backbone，也不修改原始 VLM/VLA backbone。VLM/VLA backbone 仍然负责将 observation、language instruction 和 robot state 编码为 latent/context representation。随后，stage tracker 和 stage-normalized world model 产生当前阶段的 completion target，再将该 target 作为 action-side condition 直接提供给 flow action head。

这一区分很重要：

```text
stage label as upstream semantic token
!=
stage-completion target as action-side control signal
```

本文关注后者。也就是说，stage supervision 的价值不只是让 VLM “知道当前阶段”，而是把阶段边界转化为 action generation 可以直接使用的 progress target。

---

## 3. 主创新 7：Stage-Normalized Latent World Modeling

### 3.1 核心改动

传统 latent world model：

```text
fixed-horizon target: z_{t+H}
```

本文目标：

```text
stage-completion transition: Δz_t^K = z_{b(t)} - z_t
```

其中：

- `z_t = Enc(o_t)` 是当前 observation 的 latent state；
- `K_t` 是当前语义阶段；
- `b(t)` 是当前阶段结束时刻；
- `z_{b(t)}` 是当前阶段完成状态的 latent；
- `Δz_t^K` 表示“从当前状态到当前阶段完成状态还需要的 latent transition”。

### 3.2 数学形式

固定 horizon baseline：

```tex
\hat z_{t+H} = f_{\mathrm{WM}}(z_t, a_{t:t+H})
```

对应 loss：

```tex
\mathcal{L}_{\mathrm{fixed}}
= \mathbb{E}\left[\|\hat z_{t+H} - z_{t+H}\|_2^2\right]
```

本文的 stage-normalized target：

```tex
\Delta z_t^{K_t} = z_{b(t)} - z_t
```

world model 预测：

```tex
\widehat{\Delta z}_t^{K_t}
= f_{\mathrm{WM}}(z_t, a_{t:t+C}, K_t)
```

训练目标：

```tex
\mathcal{L}_{\mathrm{stage}}
=
\mathbb{E}
\left[
\left\|
\widehat{\Delta z}_t^{K_t}
-
\Delta z_t^{K_t}
\right\|_2^2
\right]
```

stage goal：

```tex
z_{\mathrm{goal}}^{K_t}
= z_t + \widehat{\Delta z}_t^{K_t}
```

### 3.3 为什么这是主创新

这个创新不是简单“加 stage label”。关键在于：

```text
stage boundary does not merely condition the policy;
it defines what the world model should predict.
```

也就是说，stage 被用于重定义 world-model supervision。

区别如下：

| 方法类型 | 使用 stage 的方式 | 是否改变 world-model target |
|---|---|---|
| Long-VLA / coarse phase methods | phase mask / phase conditioning | 否 |
| SARM / stage-aware reward | stage-aware reward or filtering | 否 |
| fixed-horizon VLA-JEPA-style WM | predict future latent at fixed offset | 否 |
| 本文 | predict current stage completion transition | 是 |

### 3.4 核心直觉

对于同一个 grasp stage，不同 demonstration 的执行速度可能不同：

```text
demo A: grasp takes 5 steps
demo B: grasp takes 12 steps
demo C: grasp includes small correction and takes 18 steps
```

fixed horizon `z_{t+H}` 会让这些样本的 target 语义混杂。

stage-normalized target 则始终指向：

```text
the latent state where the current grasp stage is completed
```

因此它具备：

- **semantic consistency**：同一阶段的 target 表示同一类完成状态；
- **duration invariance**：不依赖阶段具体耗时；
- **progress awareness**：`||Δz_t^K||` 可表示距离阶段完成还有多远；
- **control relevance**：target 在 VLM/VLA backbone 输出之后作为 action-side condition 进入 action generation，而不是仅作为上游语义 token。

### 3.5 主创新应承担的实验论证

主创新需要证明：

1. Stage-normalized target 优于 fixed-horizon target。
2. 增益在 long-horizon chain 中更明显。
3. 增益在 contact-rich / high semantic density stages 中更明显。
4. latent transition vectors `Δz^K` 比 fixed-horizon differences 更按语义阶段聚类。
5. 只给 stage label 不够，关键是 stage 定义了 latent prediction target。
6. 只把 stage 信息作为上游 VLM condition 不够，关键是 stage target 要被路由到 action-generation interface。

---

## 4. 辅助创新 2：Stage-Guided Proximal Flow Optimization

### 4.1 为什么需要这一部分

如果只训练 stage-normalized world model，它可能被审稿人认为只是 auxiliary prediction head。为了证明这个 target 真的能改善 robot behavior，需要把它接入 action generation。这里的“接入”不是把 stage target 塞回 VLM backbone，而是在 VLM/VLA backbone 得到 latent/context representation 之后，将 predicted stage goal 作为 action-side condition 提供给 flow action head。

当前 VLA action policy 常用 diffusion / flow matching action head。标准 flow matching 学的是：

```tex
\mathcal{L}_{\mathrm{FM}}
=
\mathbb{E}
\left[
\|v_\theta(a_\tau,\tau \mid o_t,l) - u(a_\tau|a)\|_2^2
\right]
```

这个目标只是模仿 demonstration action chunk，并不显式区分：

```text
which action chunk makes progress toward current stage completion
```

因此本文第二个创新是：

```text
use the stage-normalized world model to construct a dense stage-progress reward,
then use that reward to tilt the flow-matching action distribution.
```

### 4.2 与 RL + Flow Matching 文献的关系

`paper/reference_paper/rl_flowmach` 中的论文给出几个关键启发：

#### ORW-CFM-W2 / Reward-Weighted Flow Matching

相关文件：

```text
2502.06061v1.pdf
2507.15073v1.pdf
```

关键思想：

```text
weighted flow matching learns a distribution biased toward high-reward samples
```

形式上：

```tex
p_\theta(a|s) \propto p_{\mathrm{base}}(a|s)\exp(\beta r(a))
```

这启发本文把 stage progress reward 作为 flow matching 的 weight。

#### Energy-Weighted Flow Matching / QIPO

相关文件：

```text
2503.04975v1.pdf
```

关键思想：

```text
energy/reward can guide the learned velocity field without auxiliary denoising-time models
```

本文可将：

```tex
E_{\mathrm{stage}}(a) = -r_{\mathrm{stage}}(a)
```

视为 stage-aware energy，使 action flow 偏向低 energy / 高 progress 的 action chunks。

#### FlowPRO

相关文件：

```text
2606.05468v1.pdf
```

关键思想：

- flow-matching VLA post-training 需要 per-state / per-chunk signal；
- trajectory-level contrast 会稀释学习信号；
- proximal regularizer 能避免 reward hacking / policy collapse；
- flow loss surrogate 可作为 preference / reward 优化中的结构化信号。

本文区别：

```text
FlowPRO uses paired intervention/preference trajectories.
Ours derives dense per-state progress rewards from stage-normalized world-model targets.
```

### 4.3 本文采用的具体机制

给定当前 latent `z_t` 和 stage goal：

```tex
z_{\mathrm{goal}}^K
= z_t + \widehat{\Delta z}_t^K
```

对 candidate action chunk `a_{t:t+C}`，用 latent dynamics predictor 估计执行后的 latent：

```tex
\hat z_{t+C} = D(z_t, a_{t:t+C})
```

定义 stage-progress reward：

```tex
r_{\mathrm{stage}}(a)
=
\cos(\hat z_{t+C}-z_t,\ z_{\mathrm{goal}}^K-z_t)
-
\alpha
\left\|
\hat z_{t+C}-z_{\mathrm{goal}}^K
\right\|_2
```

第一项奖励 action-induced transition 与 stage-completion direction 对齐。

第二项奖励 action 后 latent 接近 predicted stage goal。

将 reward 转成权重：

```tex
w(a) = \exp(\beta \bar r_{\mathrm{stage}}(a))
```

其中 `\bar r` 是 batch-normalized reward，实际训练中 clip 到 `[w_min, w_max]` 防止极端权重。

### 4.4 Proximal Flow Objective

flow 部分命名为：

```text
Stage-Guided Proximal Flow Optimization
```

目标函数：

```tex
\mathcal{L}_{\mathrm{SPF}}
=
\mathbb{E}
\left[
w(a)
\left\|
v_\theta(a_\tau,\tau|c_t)
-
u(a_\tau|a)
\right\|_2^2
+
\lambda_{\mathrm{prox}}
\left\|
v_\theta(a_\tau,\tau|c_t)
-
v_{\mathrm{ref}}(a_\tau,\tau|c_t)
\right\|_2^2
\right]
```

其中：

```text
c_t = action-side condition constructed from VLM/VLA context, K_t, and z_goal^K
```

更具体地说：

```text
observation + language + robot state
-> unchanged VLM/VLA backbone
-> latent/context representation

stage tracker + stage-normalized world model
-> K_t and z_goal^K

latent/context representation + K_t + z_goal^K
-> flow action head condition c_t
```

`z_goal^K` 不作为额外 token 注入 VLM backbone；它在 action-generation side 直接影响 velocity field / action chunk distribution。

解释：

- `w(a)`：把 flow policy distribution 向 high stage-progress action chunks 倾斜；
- `v_ref`：冻结的 imitation flow policy；
- proximal regularizer：限制更新不要远离 imitation prior，避免 reward over-optimization、policy collapse 或 reward hacking；
- 这是 flow-specific regularization，可与 ORW-CFM-W2 / FlowPRO 的 proximal 思路建立联系。

### 4.5 这个辅助创新的边界

这部分占贡献 2，目标是回答一个具体问题：

```text
given a stage-normalized latent world model,
how can its predicted progress target be used to reshape a flow-matching VLA action policy?
```

### 4.6 这部分需要的实验证据

实验对比：

1. `Stage-Normalized WM` auxiliary loss 版本 vs. 接入 flow optimization 的版本。
2. `Stage target conditioning` vs. `Stage-guided proximal flow`。
3. 有无 proximal / reference regularizer 的训练稳定性和成功率。
4. 在 contact-rich stages 中，stage-progress flow reward 的增益更明显。
5. 同 backbone、同 visual encoder、同 action horizon 下比较，避免被认为是模型容量提升。
6. `Stage target conditioning` 的解释应明确为 action-side conditioning，而不是 VLM-token stage injection。

---

## 5. 辅助创新 1：Video-LLM Stage Supervision Pipeline

### 5.1 作用定位

Video-LLM 部分只占贡献 1。

它的作用是为主创新提供 stage boundary 和 stage label，使 `Δz_t^K` 可以从 demonstration 中构造出来。

Video-LLM 位于 offline supervision side，不属于推理阶段的 VLA 前向路径。它不是 VLM backbone 的替代或改造，也不在线参与 action generation。

它的贡献定位：

```text
Video LLMs provide scalable offline stage supervision.
The learning contribution is how these stage boundaries are converted into latent world-model targets and flow-policy rewards.
```

### 5.2 Pipeline

给定 demonstration video 和 task instruction，Video LLM 输出：

```tex
\mathcal{B}
=
\{(K_i, t_i^{start}, t_i^{end}, e_i, c_i)\}_{i=1}^M
```

其中：

- `K_i`：stage name，如 approach/contact/grasp/lift/release；
- `t_i^{start}, t_i^{end}`：阶段边界；
- `e_i`：视觉证据描述；
- `c_i`：置信度。

后处理：

1. 将 video timestamp 对齐到 robot trajectory index；
2. 合并过短阶段；
3. 对 isolated label flips 做 temporal smoothing；
4. 过滤低置信边界；
5. 得到每个 `t` 的 `K_t` 和 `b(t)`。

### 5.3 Online Stage Tracker

推理阶段使用 lightweight stage tracker：

```tex
\hat K_t = g_\phi(z_{t-m:t}, l)
```

部署时：

```text
Video LLM is not used online.
Only the stage tracker and latent world model are used.
```

更完整地说，推理阶段不需要 Video-LLM，也不需要修改 VLM backbone：

```text
observation + instruction + robot state
-> unchanged VLM/VLA backbone
-> latent/context representation
-> stage tracker predicts K_t
-> stage-normalized world model predicts z_goal^K
-> flow action head receives z_goal^K as action-side condition
-> action chunk
```

### 5.4 这部分的实验

需要证明：

1. Video-LLM stages 比 coarse phase / uniform segmentation 更好。
2. predicted stages 版本接近 oracle / annotation stages，并以 predicted-stage rollout 作为主报告设置。
3. stage annotation cost 和 inference cost 清楚。
4. low-confidence filtering 对 target noise 有帮助。

---

## 6. 论文的三条贡献表述

最终贡献列表：

1. **Stage-Normalized Latent World Modeling.**  
   We reformulate latent world-model prediction for long-horizon VLA policies from fixed-horizon future forecasting to semantic stage-completion transition prediction, making the prediction target aligned with task progress rather than elapsed time.

2. **Stage-Guided Proximal Flow Optimization.**  
   We route the predicted stage-completion target to the action-generation side, convert it into a dense latent progress reward, and fine-tune flow-matching VLA policies through stage-guided conditional flow matching with proximal velocity regularization.

3. **Video-LLM Stage Supervision for Target Construction.**  
   We use off-the-shelf Video LLMs only as an offline stage-boundary source, then distill these annotations into an online stage tracker, enabling scalable construction of stage-normalized latent targets without manual frame-wise labels.

比例：

```text
Contribution 1: 70%
Contribution 2: 20%
Contribution 3: 10%
```

---

## 7. 与相关工作的差异

### 7.1 与 VLA-JEPA / latent world models

这些方法证明 latent prediction 对 VLA 有价值，但常见 target 仍然是：

```text
fixed future latent state / fixed chunk future / temporal offset target
```

本文差异：

```text
same latent world-model family,
but target changes from temporal future to semantic stage completion.
```

### 7.2 与 Long-VLA / phase-aware methods

Long-VLA 使用 moving / interaction 等 coarse phase 结构改善长程执行。

本文差异：

```text
stage information is not merely a mask or condition;
it defines the latent prediction target.
```

### 7.3 与 AtomVLA / SARM

SARM 使用 stage-aware reward modeling 做数据筛选或 reward-aligned behavior cloning。

本文差异：

```text
stage boundaries are converted into world-model targets,
and the predicted target becomes a progress signal for flow-policy optimization.
```

### 7.4 与 RL Fine-Tuning of Flow-Matching Policies

Flow-GRPO、ReinFlow、FPO 等方法主要研究如何对 flow-matching policy 做 online RL 或 policy-gradient-style optimization。它们关注的核心问题包括：

```text
how to perform online RL or policy-gradient optimization for flow matching models
```

例如：

- ODE-to-SDE conversion；
- likelihood / policy ratio approximation；
- policy-gradient-style updates；
- stochastic exploration。

本文的互补点是：

```text
we define a VLA-specific stage-progress reward from the stage-normalized world model,
then use stage-guided proximal flow matching to make the action policy follow semantic progress.
```

### 7.5 与 FlowPRO

FlowPRO 使用 preference pairs / intervention rollback 做 flow-matching VLA post-training。

本文差异：

```text
FlowPRO obtains supervision from positive-negative trajectory pairs.
Ours obtains dense progress signal from predicted stage-completion latent targets.
```

---

## 8. 方法章节结构

Method 可以组织为：

```text
3.1 Problem Formulation: Stage-Progress Misalignment in VLA World Modeling
3.2 Stage-Normalized Latent World Model
3.3 Video-LLM Stage Supervision and Online Stage Tracking
3.4 Stage-Guided Proximal Flow Optimization
3.5 Training and Inference
```

其中 3.4 需要明确体现 RL+flow matching 的思想：

- stage-guided reward weighting / flow matching；
- energy / distribution tilting；
- proximal / W2-style regularization；
- why the reward source is stage-normalized world model rather than external task reward。

其中 3.5 需要明确训练和推理的信息路由：

```text
Training:
demo video -> offline Video-LLM -> K_t, b(t)
o_t, l, s_t -> unchanged VLM/VLA backbone -> z_t/context
K_t, b(t), z_t -> stage-normalized WM target and z_goal^K
z_goal^K -> action-side flow condition and progress reward

Inference:
no Video-LLM call
do not modify the pretrained VLM/VLA backbone
stage tracker + world model produce z_goal^K
flow action head generates action chunks conditioned on z_goal^K
```

---

## 9. 实验设计

### 9.1 Research Questions

RQ1. Does stage-normalized latent prediction outperform fixed-horizon latent prediction?

RQ2. Is the gain larger on long-horizon chains where intermediate failures compound?

RQ3. Is the gain larger on contact-rich stages where semantic progress and elapsed time are most misaligned?

RQ4. Does stage-guided proximal flow optimization improve over stage-target conditioning alone?

RQ5. Does proximal/reference regularization stabilize flow-policy fine-tuning?

RQ6. Are Video-LLM stage boundaries better supervision than uniform or coarse segmentation?

### 9.2 Main Benchmarks

实验聚焦两个 benchmark：

1. **CALVIN**  
   用于长程 chain-length evaluation：

   - SR-1
   - SR-2
   - SR-3
   - SR-5
   - average completed subtasks

2. **RLBench**  
   用于 contact-rich manipulation：

   - Pick-and-Lift
   - Plug Charger
   - Stack Blocks
   - stage-wise success if available

### 9.3 Baselines

主表 baselines：

```text
VLA Baseline
+ Fixed-H WM
+ VLA-JEPA-style latent prediction
+ Long-VLA / coarse phase conditioning
Stage-Normalized WM
+ Stage Target Conditioning
+ Stage-Guided Proximal Flow Optimization
```

### 9.4 Ablations

必须包含：

#### Prediction Target Ablation

```text
No WM
Fixed-H target z_{t+H}
Stage label conditioning only
Stage-normalized target Δz_t^K
```

#### Stage Source Ablation

```text
Uniform segmentation
Coarse moving/interact phase
Video-LLM stage boundaries
Oracle / human-audited boundaries, if available
Predicted online stage tracker
```

#### Flow Optimization Ablation

```text
BC flow policy
Stage target conditioning only
Stage-guided flow without proximal regularization
Stage-guided proximal flow, full version
```

这里的 `Stage target conditioning only` 指：

```text
route predicted z_goal^K to the flow action head as action-side condition,
but do not apply stage-guided reward weighting / proximal flow optimization.
```

它不是指把 stage token 注入 VLM backbone。

#### Stability / Retention

```text
flow training stability
weight clipping sensitivity
lambda_prox sensitivity
stage tracker error sensitivity
annotation confidence filtering
```

### 9.5 Required Result Evidence

结果文件：

```text
paper/results/calvin_chain_results.csv
paper/results/rlbench_task_results.csv
paper/results/ablation_results.csv
paper/results/stagewise_results.csv
paper/results/latent_quality.csv
paper/results/annotation_quality.csv
paper/results/flow_stability.csv
paper/results/efficiency_costs.csv
```

每个 reported number 需要：

- seed；
- evaluation episodes；
- mean；
- confidence interval；
- raw artifact path；
- same backbone / same split / same action horizon 说明。

---

## 10. 图表规划

### Figure 1: Motivation

展示 fixed-horizon prediction 如何跨越不同语义阶段，导致 target mismatch。

应表达：

```text
fixed H steps != fixed semantic progress
```

### Figure 2: Framework

展示：

```text
Video-LLM offline stage annotation
-> stage tracker
-> stage-normalized world model
-> stage goal
-> flow policy
-> stage-guided proximal flow optimization
```

注意图中 Video-LLM 应放在 offline supervision side；inference path 只包含 unchanged VLM/VLA backbone、stage tracker、world model 和 action policy。`z_goal^K` 的箭头应指向 flow action head / action-side condition，不应画成注入 VLM backbone。

### Figure 3: Core Mechanism

展示：

```text
z_t -> z_{t+H}  (bad fixed-horizon)
z_t -> z_end(K) (stage-normalized)
```

### Experimental Figures

1. CALVIN chain length curve：SR vs chain length。
2. RLBench contact-rich bars。
3. Ablation SR-5 hierarchy。
4. Optional latent clustering: fixed-H vs `Δz^K`。
5. Optional flow stability: with vs without proximal regularizer。

---

## 11. Reviewer Attack Surface

### Attack 1: “This is just stage conditioning.”

Response:

```text
No. Stage labels are not only policy inputs.
They define the prediction target z_end(K)-z_t.
```

Required evidence:

```text
stage conditioning only < stage-normalized WM
```

进一步回应：

```text
The predicted stage target is routed to the action-generation interface,
not merely prepended as a semantic token to the VLM stream.
```

### Attack 2: “Video-LLM stage annotations are noisy.”

Response:

```text
Video LLM is only offline supervision.
Low-confidence boundaries are filtered.
Online policy uses a lightweight stage tracker.
We ablate stage source quality.
```

Required evidence:

```text
uniform/coarse/video-LLM/oracle/predicted-stage ablation
```

### Attack 3: “Flow optimization is generic reward weighting.”

Response:

```text
The reward is not external or task-level.
It is derived from the stage-normalized latent target, making the world model behaviorally useful.
The proximal flow regularizer is flow-specific and prevents collapse.
```

Required evidence:

```text
stage target conditioning only < stage-guided proximal flow
without proximal regularizer is unstable or worse
```

### Attack 4: “World model may be decorative.”

Response:

```text
The predicted stage target is used where actions are generated:
it enters the flow action head as an action-side condition and defines the reward used to train the action flow.
```

Required evidence:

```text
remove WM target
fixed-H target
stage-normalized target
stage-normalized target + flow optimization
```

## 12. Abstract Logic

Five-move abstract:

1. Long-horizon VLA policies fail because local actions must complete semantic stages.
2. Fixed-horizon latent prediction gives temporally aligned but semantically inconsistent world-model targets.
3. Stage-Normalized Latent World Modeling predicts current-stage completion transition `Δz_t^K`.
4. The predicted target is routed to the action-generation side and defines a dense stage-progress reward for stage-guided proximal flow optimization.
5. Experiments test same-backbone gains on CALVIN and RLBench, especially chain length, contact-rich stages, target ablations, and flow stability.

---

## 13. Title Options

Most direct:

```text
Stage-Normalized Latent World Modeling for Long-Horizon Vision-Language-Action Policies
```

If emphasizing flow optimization:

```text
Stage-Normalized World Models for Progress-Guided Flow VLA Policies
```

If emphasizing semantic alignment:

```text
From Temporal Forecasting to Stage Completion: Latent World Modeling for Long-Horizon VLA Policies
```

## 14. Final Idea Summary

本文的 idea 是：

```text
VLA long-horizon manipulation fails when fixed-time predictive objectives do not match semantic task progress.
We redefine latent world-model prediction around stage completion instead of elapsed time.
The predicted completion transition becomes an action-side condition and a dense progress signal.
RL+flow matching is used not as a separate main algorithm, but as the mechanism that turns this progress signal into action-flow improvement.
Video LLMs are used only to provide scalable offline stage boundaries for constructing these targets.
```

最核心的一句话：

```text
This paper shows that long-horizon VLA execution can be improved by replacing fixed-horizon latent forecasting with stage-completion transition prediction, and by routing the resulting stage target to the action-generation side to proximally reshape the flow-matching action policy toward semantic progress.
```
