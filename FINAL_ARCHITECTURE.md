# 最终架构理解（工作文档）

**日期：2026-12-24**  
**状态：研究目标，不是已实现的统一系统。** 当前仓库是多个实验分支的集合。

---

## 0. 一句话

我们想要的不是“一个更大的 transformer”，而是一个**预测式具身系统**：

> **预测服务（JEPA/IDM）和控制器是分开的**：JEPA 只负责预测，不负责处理反馈；快控制器是默认常驻的反馈回路，可以查询预测，但不是预测系统的一部分；慢系统是常驻工作空间，可覆盖、抑制或调制快控制器；世界模型只有在真正改变决策时才有价值。

---

## 1. 总体分层

```
sensors / body
   │
   ├──────────────────────────► FAST CONTROLLER ──► a_fast ─────────┐
   │                              (default feedback loop)              │
   │                                                                   │
   ├──────────────────────────► SLOW WORKSPACE ──► override ────────┤
   │                              (persistent, override)              │
   │                                     │                           │
   │                                     │ query / rollout           │
   │                                     ▼                           │
   ├──────────────────────────► PREDICTOR SERVICE (JEPA / IDM) ──────┤
   │                              (open-loop prediction only)        │
   │                                                                   ▼
   └──────────────────────────────────────────────────────────────► ARBITER
                                                                       │
                                                                       ▼
                                                                     action
```

注意图里 **PREDICTOR SERVICE 不在动作反馈回路里**：它被控制器查询，本身不接收“控制误差”、不选择动作、不做反馈补偿。

### 1.1 传感器与身体

- 双目相机（共享 encoder、固定基线、同步）；
- proprioception、接触/力/触觉、efference copy；
- 自身状态、动作历史、能量/安全信号；
- 多智能体时的社会信号（如 12 通道）。

**食物不是必须的。** 食物只是任务奖励；我们更希望学习来自预测、接触、交互和结果，而不是一个单一 scalar reward。

### 1.2 快控制器：默认常驻的反馈回路（不是 JEPA）

先区分两个东西：

- **预测子系统**：JEPA / forward model / IDM，只做状态、动作后果和 latent 的预测；它是被查询的 service；
- **快控制器**：默认常驻的闭环控制器，接收观察、误差、目标，输出动作；它可以读取/查询预测，但反馈处理、动作选择、误差补偿是控制器自己的职责。

快控制器是：

- 短时程、摊销后的预测控制；
- 直接接收当前/短历史，输出动作；
- 不需要先经过慢系统；
- 训练容易：行为克隆、短期 RL、自监督辅助；
- 内部可以有自己的轻量 short-horizon predictor；但这个内部预测器也不要和共享的 JEPA service 混为一谈。

`a_fast` 可以写成：

```
a_fast = π_fast(o_t, o_{t-1}, a_{t-1}, goal, optional predicted_state)
```

习惯（habit）属于快控制器：重复的慢动作会被编译成快反馈。  
快控制器也可以由模仿、模仿后再巩固、或进化得到的初始结构塑造。

控制器的误差信号是“任务误差/反馈误差”；JEPA 的训练信号是“预测误差”。两者不应混为一个 loss。

### 1.3 慢系统：常驻工作空间，不是开关

慢系统的角色不是“决定是否启动”，而是：

- 持续存在、低频运行；
- 维护目标、约束、假设、子目标；
- 读取 memory / query world model；
- 在必要时阻断快反馈，并直接输出；
- 也可以只调制（目标、增益、刚度、约束）；
- commit / interrupt / abort；
- 接收外部高优先级事件（指令、奖励、危险）。

仲裁需要：

- default fast；
- override 有 hysteresis 和最短保持；
- 慢系统不能凭一次不确定输出长期锁死快系统；
- 慢系统自己也要可被打断。

### 1.4 时间与“未来帧”

- 快系统：当前 + 短历史；
- 慢系统：过去 + 当前 + **模型预测的未来**；
- 真实未来帧只允许作为离线 teacher / oracle 上界；
- “延迟一步真实观察”是一种有延迟的在线设定，动作会晚一拍；
- 不能把真实未来帧直接给在线策略，否则是信息泄漏。

最小未来窗口是 `[t-1, t, \hat{t+1}]`，其中 `\hat{t+1}` 应是 world model 的 rollout，不是真实未来。

当前 stereo 实验的 causal transformer 只允许 `t' <= t`；这是一个约束，不是缺陷。

### 1.5 预测子系统：JEPA / IDM 是服务，不是控制器

- JEPA 的目标是 latent 预测/表征，不是动作选择、反馈或推理本身；
- JEPA 可以被快控制器/慢 workspace 查询，用来做 rollout、规划、反事实比较或好奇心；
- JEPA 不处理控制反馈误差，也不负责“阻断快系统”；
- 当前 StereoJEPA 是“encoder + causal predictor + object position probe”的预测/读出模型，不是 fast controller；它没有动作输出、没有反馈回路；
- 当前 reach 的 fast policy 是控制器，JEPA 是独立的世界模型；两者通过 latent 接口连接；
- 当前 reach 的 JEPA rerank 没有带来控制收益，因此不能让“JEPA 默认有用”成为事实；
- 下一步需要 action-conditioned forward model、inverse model，以及能让预测改变动作的实验。

组件契约：

| 组件 | 输入 | 输出 | 训练目标 | 不负责 |
|---|---|---|---|---|
| Predictor / JEPA | state / latent, optional action | future latent / state | 预测、JEPA、rollout | 动作选择、反馈补偿、override |
| IDM | consecutive latents | action / inverse code | 逆动力学 | 动作策略、长期规划 |
| Fast controller | obs, short history, goal/error | action | BC / RL / control | 预测未来本身、长期规划 |
| Slow workspace | memory, predictions, events | goal/override/plan | 规划/推理/指令 | 高频反射 |
| Arbiter | fast/slow outputs | action | override policy/safety | 预测世界 |
| Memory | experience | retrieval / consolidated weights | replay / consolidation | 即时控制 |

### 1.6 记忆、习惯、可塑性

- episodic cache：当前/近期经历；
- fast weights：任务内适应；
- slow weights：长期稳定结构；
- replay/consolidation：把有用的快适应转为慢权重；
- 先天结构：由进化/元学习得到的初始权重、模块结构、学习率、可塑性规则；
- 不能每个 token 都改长期权重；必须选择、验证、回放。

### 1.7 进化、模仿、初始结构

两种不同的“进化”：

1. **直接进化最终策略**：得到任务特异的固定 habit（Stage 1A 是例子）；
2. **进化元学习 / Baldwin effect**：外层进化初始权重、学习率、结构；内层做模仿/RL；选择学习速度和迁移。

从小模型到大模型：

- 不重新初始化全部权重；
- function-preserving 扩展（已实现）能保留行为；
- 但单纯加宽没有解决 Stage 2 的 right-target 问题；
- 下一步应扩展模块/ recurrent/attention，而不是只增加宽度。

### 1.8 语言、交流、他心

- 语言不是外挂 LLM；必须是 grounded 的符号通道；
- 12 通道本身不产生交流；必须有部分可观测、信息不对称和协作压力；
- teacher imitation 可以传递行为/通信协议，但还不是 peer imitation；
- “自身/别人”的测试不是只看向量里有没有 self 位，而是：
  - 角色交换后行为是否保持；
  - 消息消融是否影响任务；
  - 对方状态/动作的反事实探针；
  - 是否能区分“我做的”和“别人做的”。

---

## 2. 当前实现状态

当前仓库不是一套统一模型；它是多个分支：

| 分支/实验 | 现有内容 | 状态 |
|---|---|---|
| reach JEPA | JEPA/H-JEPA、fast policy、CEM、gate、IDM | 跑通；JEPA 控制效用为负 |
| eco | 进化策略、在线 JEPA、kill curriculum | 已跑通；JEPA 与 policy 分离 |
| coop Stage 1A | 3D 高度图、推石头、爬高、吃食物 | 进化第 2 代学会（固定布局） |
| coop Stage 2 | 双 agent、12 通道、角色、重石头 | left 成功；right/角色交换失败 |
| imitation | teacher-student behavior cloning | 四个 target/leader 组合成功 |
| progressive | function-preserving width expansion | 行为保留；未解决 right target |
| stereo | 双目 3D、遮挡、object position persistence | stereo 优于 mono；仅位置持续性 |

### 已建立的初步结果

- 双目视觉对被遮挡物体的 3D 位置预测有显著帮助：
  - stereo RMSE：0.0129（all）/ 0.0139（occluded）
  - mono RMSE：0.0220（all）/ 0.0296（occluded）
- 未来帧窗口实验（3 帧，固定 encoder）：
  - causal occluded RMSE 0.0281
  - oracle future 0.0109（信息上界）
  - predicted future 0.0273（当前预测器还不够好）
- 模仿可以传递通信协议和角色对称行为；消息消融会让任务失败。
- function-preserving expansion 能保留旧 habit。

### 尚未建立

- 统一 fast/slow 仲裁架构尚未实现；
- 主动视觉、头部运动、触觉/力觉尚未接入 stereo；
- object identity / two-object individuation 尚未做；
- JEPA 尚未证明控制效用；
- fast system 的 short-horizon predictor 与慢系统 override 尚未实现；
- 12 通道还没有成为稳定语言/协议；
- 没有真正的 lifetime continual learning。

---

## 3. 下一步的最小实验顺序

1. **future-frame 对照**：causal vs predicted-future vs oracle-future；已做第一版，下一步改进 future predictor（action-conditioned / better rollout）。
2. **两物体 identity**：相同/不同物体、遮挡、重新识别；测试 individuation。
3. **active vision**：头部运动、相机噪声、视差变化。
4. **force/touch + stereo binding**：视觉物体 ↔ 质量/摩擦/刚度。
5. **fast loop**：短时程 forward predictor + feedback policy。
6. **slow override**：慢系统如何抑制/覆盖/调制 fast；hysteresis、安全、commit。
7. **meta-evolution**：初始权重/学习规则的外层进化 + 内层模仿/RL。
8. 之后才是 12 通道多智能体、语言、可变结构。

---

## 4. 反模式（明确不做）

- 不因为“像认知架构”而保留一个不改变行为的 JEPA；
- 不用真实未来帧做在线输入；
- 不把 single scalar reward 当作唯一学习信号；
- 不在没有 partial observability / cooperation pressure 的情况下期待通信自然出现；
- 不用更大的 MLP 替代时序/记忆问题；
- 不把“通过了固定布局”说成“学会了开放世界”。

---

## 5. 相关文档

- [`MANUAL.md`](MANUAL.md)：对话与设计决策记录
- [`ROADMAP.md`](ROADMAP.md)：分阶段路线
- [`SENSOR_AUDIT.md`](SENSOR_AUDIT.md)：传感器/具身审计
- [`STEREO_EXPERIMENT.md`](STEREO_EXPERIMENT.md)：双摄像机实验细节
- [`SIM_BACKEND_PROBE.md`](SIM_BACKEND_PROBE.md)：MuJoCo/PyBullet 资源对比
