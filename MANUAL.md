# 项目手册：JEPA / 分层世界模型 / token 慢系统 / 元认知门控

**版本：2026-12-24**  
**状态：** CPU smoke / 双 GPU 基线、动态激活推理原型、生态世界与在线 JEPA 原型均已跑通；下一步重点是把世界模型、策略和记忆真正耦合。

这份手册保存三样东西：

1. 我们讨论的主线和关键判断；
2. 当前代码与实验基线；
3. 分阶段路线图，供后续逐步做代码搭建和架构梳理。

它不是论文，也不是最终结论；它是随代码演化的**工作手册**。每次架构改变，应同时更新本文件和 [`ROADMAP.md`](ROADMAP.md)。

---

## 1. 对话纪要

> 说明：下面引用用户原话；助手长回复压缩为“形成的判断 / 工程落点”。

### 第 1 轮：JEPA、token 流、流式推理、逆 JEPA

> 我有点想要探索一下AI模型和模型训练的相关内容，我注意到JEPA其实应该算是一个方向，不过我个人的观点应该和他不太一样，我觉得实现AGI的可能应该是当前的transform架构叠加一个底层的token流这么一个概念，jepa训练输出的是抽象空间，但是其实我们总可以用语言或者token来描述抽象，然后所有的推理和假设都是在抽象空间完成的，这几乎对应于当前的transformer，不过我们不能做成一次输入一次输出，我们可能要做成流式的，每个token的输出之后立刻重新输入作为下一步推理的参考，而推理过程通过一个逆向的jepa模型映射到具身端，你觉得这个架构如何？

形成的判断：

- transformer 是架构，next-token 是目标，token 是接口，JEPA 是另一套目标/表征；不能把它们压成同一层。
- “每个 token 立刻回灌”本来就是标准自回归解码；真正的区别是**没有回合边界、交错观察/动作/思考、输出会产生外部副作用**。
- 可描述 ≠ 可承载：语言是低带宽接口，连续感知状态不应全部经过 token 瓶颈。更稳的分工是 **token 控制面 + latent 数据面**。
- “逆 JEPA”更接近 goal-conditioned policy / inverse dynamics，而不是独立解码器；它应和 forward model、cost、planner 一起工作。
- 参考 H-JEPA / IDM-JEPA / LeWM 的方向：层次化、逆动力学、摊销规划。

### 第 2 轮：潜意识空间与元认知门控

> 我觉得其实人类存在一个潜意识的空间，这个空间似乎会自动解决抽象和映射，但是大脑完全不需要亲自思考这是什么，而是在出现问题的时候才会将一些token抽取出来进行高级思考

形成的判断：

- 功能上对应“快速并行潜系统 + 有限容量全局工作空间 + 元认知门控”。
- 大多数推理不该走 token；只有需要全局广播、冲突解决、跨模块协调、可提交的内容才 token 化。
- 门控需要回答：何时想、想什么、抽什么、何时停。
- 当时提出的关键问题是：**谁决定什么时候把什么送进工作空间**；这就是后面讨论的 value of computation。

### 第 3 轮：JEPA 应该承担自动映射

> 我们很多时候并不会真的思考每个动作，这些动作如何匹配我们的高级认知都是在潜意识空间完成的，我觉得这可能就是jepa需要做的东西

形成的判断：

- “自动映射”= 高层目标/意图 → 层级子目标 → 动作；高层不需要知道每个动作怎么做。
- 三件套：**层次化 JEPA + 逆动力学 + 摊销策略**。
- 2026 年相关工作：H-JEPA（层次世界模型）、IDM-JEPA（半监督逆动力学）、H-JEPA 两级摊销（planner → fast decoder）。
- JEPA 是潜意识的预测骨架，不是完整的潜意识；policy、value、reflex、memory 都还需要。

### 第 4 轮：把上述架构做成可运行管线

> 你可以在当前文件夹搭建一个能够实现上面这些流程的管线吗，用本机的两张3090进行训练，使用模拟世界作为输入，结合已有的研究代码对下一代AGI进行前沿探索

形成的判断 / 工程落点：

- 在 `/home/Jingbo/ai/jepa` 建立 `hjepa-lab`。
- 自建 2-D 像素世界；实现 JEPA、IDM-JEPA、H-JEPA、fast policy、VQ token controller、gate、CEM planner。
- 克隆 H-JEPA / IDM-JEPA / LeWM 作为参考，但运行时使用自己的紧凑重实现。
- CPU smoke 可运行；双 GPU 路径用 PyTorch DDP。
- 最终评估以 `reach` 作为 sanity task；`push` 作为更难任务保留。

### 第 5 轮：GPU 访问的纠正

> 但我在主工作区就可以用nvidia-smi啊

形成的判断：

- 不是主机没有 GPU，而是 agent 默认沙箱隐藏了 `/dev/nvidia*`。
- 完整权限下确认两张 GPU，实际型号是 **RTX A6000（48GB）**，不是 3090。
- 完成双卡训练：JEPA / H-JEPA / IDM 用 2 卡 DDP/NCCL；policy / token / gate / eval 在 GPU 0。
- GPU 大模型在 240 条 reach 数据上过拟合，fast policy 从 CPU 的 100% 降到 45%；这成为后续“数据/容量/early stopping”问题的基线。

### 第 6 轮：自己的训练结构

> 我们现在是在怎么做？用我们自己的训练结构吗

形成的判断：

- 当前训练结构是我们自己的：`src/hjepa_lab/` + `scripts/` + `configs/`。
- 三份官方仓库只在 `references/` 中作为设计参考，未直接运行其训练脚本或加载其权重。
- 阶段之间只加载我们自己的前序 checkpoint；没有外部预训练模型。
- 需要诚实区分：H-JEPA / IDM-JEPA / LeWM 的思想是借鉴的；自建 2-D 世界、proprio、state probe、policy、token controller、gate 是我们的实现选择。

### 第 7 轮：记忆、自我训练、新生儿语言、可变结构

> 我刚才思考注意到其实我们的高级功能也就是慢思考是可以被打断或者干脆不思考的，潜意识默认就可以接受外界信息并且把他们放在缓存记忆里面，缓存记忆不清楚如何成为长期记忆，我想要最终实现一个连续不断的自我训练流，每一次思考的同时都在加深或者不加深某些权重，然后可以通过deepseek的访问来模仿真实世界的教学过程，最关键的就是我注意到新生儿其实并没有语言这一概念，语言系统的应用实际上来自于别人将语言和新生儿的动作和其他感受相互连接才固定下来，但是似乎很难解释新生儿自己会产生一些动作，我们其实很难说在语言系统成型前新生儿是否有智能？我有点怀疑，毕竟似乎很多人都有一个所谓什么开智的时间点。另外我觉得似乎人类的神经网络是可变层数和可变连接关系的

形成的判断：

- 慢思考应默认关闭、随时可打断；快系统持续运行并把值得记的放入缓存。
- 缓存不会自动变长期记忆；需要选择性写入、replay、巩固、快/慢权重区分。
- “每次思考都改权重”要有限定：大部分思考只是临时状态，长期更新要门控、验证、回放，否则灾难性遗忘/自我强化。
- DeepSeek 可作为语言教师/批评者/课程生成器，但不能代替真实环境 grounding；真实物理/社会反馈仍是 verifier。
- 新生儿没有语言不等于没有智能；语言是社会 grounding 的工具，不是智能的起点；“开智”没有单一开关。
- 大脑是递归、异质、可塑的网络，不是固定层数前馈网；AI 里可用动态深度、MoE、增长/剪枝、快权重、架构搜索来近似，但应先把记忆/门控做稳。

### 第 8 轮：token 流与门控到底怎么落地

> token流如何解决？我其实还是不是很能理解我们的门控如何确定什么值得思考

形成的判断：

- token 流不是“把一切状态变成 token”，而是事件驱动、按需抽取的**控制/通信通道**。
- 使用 pointer token、latent slot、私密/公开 token、commit/cancel token；latent memory 才是数据面。
- 门控判断的是 value of computation：调用慢系统的期望收益是否超过成本，而且慢系统在该状态下是否真的有能力。
- 当前 gate 只是 fast-failure 风险分类器，不是 counterfactual value model；在 slow planner 很弱时，最优门控甚至会学成“永远不调用”。
- 需要：反事实标签（slow 是否改善结果）、成本、慢系统能力估计、interrupt monitor、calibrated threshold。
- 当前最紧迫的前置任务：**先把慢系统做可靠**，否则训练再好的 token 流和 gate 也只会空转。

### 第 9 轮：本手册

> 把我们的聊天放入手册里面，我们需要逐步进行代码搭建和架构梳理

本文件就是这一轮的产物；路线图见 [`ROADMAP.md`](ROADMAP.md)。

### 第 10 轮：慢系统常驻、选择性准入、反向反馈、Transformer 差异

> 我觉得慢系统不应该是拒绝调用，而是慢系统持续的推理，而选择性接受某些他认为必要的信息，他几乎具有对所有信息的选择性接受权力并且这个选择是非常快的，我觉得这个类似于从缓存中直接读取预处理好的数据，而作为反馈，需要通过类似反向的方式，进行调用。而什么时候让外界信息注入慢思考流我觉得通过一些强化学习或者固定的词组，比如：听到指令，获得食物这种强化学习方式，现实里面人类教育也是这么做的，有一个强化学习的函数；你怎么看，我觉得其实最难的是transformer架构和我们提到的这一套差别还是太大了

形成的判断 / 对之前设计的修正：

- 慢系统不是“启动/停止”的 episod，而是**持续运行**的循环/工作空间；之前的“gate 决定是否调用慢系统”需要改成**准入与检索控制**。
- 慢系统拥有对所有缓存的**选择性读取权**，但实际带宽有限：选择是 query/top-k/attention 式的快速检索，读的是预处理好的 latent slot，而不是逐条序列化全部信息。
- 需要拆开三个决策：
  1. **输入准入**：哪些 cache slot / 外部事件进入慢工作空间；
  2. **计算调度**：慢循环跑多快、算多少、是否中断；
  3. **输出提交**：何时 commit 成目标/约束/动作。
- 外部信息注入不只是“门控”，更像**高优先级事件**：听到指令、得到食物/奖励、出现危险信号。它们可以是固定 special token/事件通道（先天/硬约束）、也可以由强化学习学到优先级；现实教育同时使用社会强化、语言和惩罚。
- 反向反馈有两条：慢系统对快系统发 query/goal/constraint（top-down），快系统通过 inverse policy 执行；执行结果/预测误差再回到 cache。
- Transformer 本身是固定上下文条件下的函数；它可以是**慢处理器**，但不等于完整认知架构。缺少的是：持久 workspace、外部记忆读写、事件队列、top-down query、异步循环、可塑性/巩固、以及训练这些接口的目标。需要“transformer + 外层系统”，而不是让一个 transformer 包办全部。
- “持续思考”不等于每一步都做昂贵计算；需要后台低频循环 + 事件触发的高强度 burst，且可被高优先级事件打断。

本手册第 2 节据此修订；当前代码仍是旧版 gate（风险分类器），尚未实现常驻慢系统。


### 第 11 轮：AGI、快速学习、固定权重、输出带宽

> 你觉得这种方式可以实现AGI吗，我觉得AGI最重要的就是对不同环境都能进行快速学习，但是目前的大模型似乎以固定权重和训练loss的问题一直在影响我们，而且我觉得输出似乎本身也比较魔幻，我们输出带宽本身有限，但是我们可以通过抽象的想法以及部分训练好的习惯做到比如我想到什么马上就可以通过打字就可以打出来的效果，这个本身就很神奇了

形成的判断：

- “能实现 AGI 吗”目前没有可证明的答案。这套架构是一个可信的**认知接口骨架**，不是 AGI 的充分条件；如果 AGI 定义为“在不同环境中快速学习并长期适应”，当前最缺的不是 token 流，而是**学习架构**。
- 固定权重不是绝对问题：LLM 的 in-context learning 证明固定权重也能快速适应；但它有上限：上下文短暂、不可持久、不能改慢权重。真正的持续适应需要快/慢权重、episodic memory、replay/consolidation、meta-learning。
- next-token loss 本质是压缩/描述长度目标，不是任务成功、因果干预或生存价值；它能产生强表征，但不够支撑 agency。需要预测、任务奖励/verifier、指令监督、记忆检索、校准、主动数据收集的多目标组合。
- 输出是智能的**提交接口**，本身并不等于智能。人类输出带宽很低，但内部抽象是高维并行的；打字快是因为意图被交给了一个训练好的解码器/运动习惯，细节由 fast system 填充。这正是“token 控制面 + latent 数据面”和 amortization 的证据。
- 当前 LLM 的慢推理往往必须经过输出 token（CoT）这个低带宽通道；人类很多思考在输出前已经完成，输出只是压缩后的 commit。
- AGI 的学习栈至少四层：episode 内适应（context/fast latent）、跨 episode（memory/replay）、跨任务（meta-learning/skill library/language）、跨 lifetime（continual/architectural plasticity）。
- 需要新增评估维度：few-shot 适应速度、迁移、保持率/遗忘、分布偏移下的恢复、样本效率；不能只看固定 benchmark 准确率。
---

## 2. 当前架构共识

### 2.1 三层分工

```
控制面：token / workspace / planner（慢、串行、显式、可提交）
数据面：JEPA latent memory（快、并行、连续、隐式）
记忆面：episodic cache → consolidation → 长期权重 / 外部记忆
```

- **快系统**：感知、预测、动作、policy；始终运行，不需要 token。
- **慢系统**：token/workspace/planner；**常驻的循环/工作空间**，可被中断、可取消、可提交；不一定每一步都产生 token。
- **准入与检索控制器**：不决定“是否存在慢系统”，而决定哪些 cache slot / 外部事件进入慢工作空间（top-k/query/salience），以及慢循环的调度/中断。当前代码里的 gate 只是它的一个早期近似。
- **外部事件注入**：指令、奖励/食物、危险等是**高优先级事件**；可以由固定特殊 token/通道提供硬优先级，也可以由强化学习学出优先级。
- **记忆**：快系统的缓存不是长期记忆；需要 salience、replay、consolidation、fast/slow weights。

### 2.2 关键设计原则

1. **token 是指针/接口，不是抽象本身**：不要把每个 latent 都翻译成语言再反嵌入。
2. **慢系统常驻、按需计算**：慢工作空间持续存在；高优先级事件或内部 query 可以打断/注入；不等于每一步都做昂贵推理。
3. **慢系统必须有能力**：如果 slow planner 本身不可靠，准入控制器的正确行为可能是不让高成本慢规划接管，但这不等于“关掉慢系统”。
4. **所有自我训练都要有外部锚点**：环境 verifier、真实数据、教师模型、人类反馈，至少有一个不能自生成。
5. **不是每次思考都更新长期权重**：工作记忆、快权重、慢权重、长期记忆要分层。
6. **语言先 grounding 再成为推理工具**：token 流可以在 sensorimotor loop 上生长，而不是一开始就取代它。
7. **结构可以变，但要先稳定**：动态深度/模块化/剪枝放在记忆和门控稳定之后。
8. **Transformer 是慢处理器，不是完整架构**：真正的差异在 workspace、检索、事件、反馈、可塑性和训练目标，而不是 attention 本身。
9. **训练信号要混合**：语言/指令监督、环境奖励/强化学习、自监督预测、教师反馈；单靠 next-token 不够。

### 2.3 目标架构与当前实现的差距

| 模块 | 目标 | 当前实现 | 差距 |
|---|---|---|---|
| 快系统 | JEPA + H-JEPA latent dynamics | level1/level2 JEPA，48×48 CNN + proprio + predictor | 已跑通；数据少、过大模型过拟合 |
| 动作映射 | 逆动力学 + 摊销 policy | IDM-JEPA + goal-conditioned policy ensemble | policy 以行为克隆为主；planner 蒸馏只做原型 |
| 慢规划 | 可靠 latent planner | 两级 CEM；低层代价在上层 latent | 目前很弱；reach 上 0–5% |
| token 流 | 事件驱动 workspace / pointer tokens | VQ 4 tokens + macro-action token transformer | 过分简化、过拟合；不是 pointer/workspace |
| 准入/检索 | 常驻慢工作空间 + query/top-k/salience + 事件注入 | 主流程仍是 fail-risk MLP；`reasoning/` 原型有动态激活/注意 + 128 goal cache | 原型未接入主控制回路，未训练 |
| 调度/中断 | 后台循环 + burst + interrupt/commit | `ReasoningWorkspace` 原型支持 interrupt/checkpoint/resume；无完整异步调度器 | 尚未接入环境循环与事件队列 |
| 记忆 | episodic cache + consolidation | 每 episode 的 latent/context | 没有跨 episode 记忆、replay、长期巩固 |
| 自我训练 | 连续交互、快/慢权重 | 离线分阶段训练、eval 时权重冻结 | 没有在线更新、没有 replay/rollback |
| 语言 | 先 grounding 再教学 | token controller 仅为 VQ/动作 macro token | 没有教师接口、没有语言 grounding 课程 |
| 结构 | 动态深度/可变连接 | 固定两级 H-JEPA | 尚未开始；不建议先做 |

### 2.4 AGI 与“快速学习”的判断

“快速学习”至少分四层，不要把四层混成一个“fine-tune”：

| 时间尺度 | 机制 | 当前 LLM | 我们需要的 |
|---|---|---|---|
| 单个 episode 内 | context、fast latent、误差反馈 | 强（in-context）但易受上下文限制 | fast latent/workspace + 在线适应 |
| 跨 episode | episodic memory、replay | 基本没有持久记忆 | cache + replay + consolidation |
| 跨任务 | meta-learning、skill library、语言教学 | 部分 via prompting/instruction | 学会学习、技能复用、教师课程 |
| 跨 lifetime | 慢权重持续更新、结构可塑 | 固定权重 | 快/慢权重、选择性巩固、可控可塑 |

因此：

- **固定权重不是绝对问题**，但“固定权重 + 无持久记忆 + 只有 next-token loss”是不够的；
- **输出带宽不是智能的瓶颈**；智能在高维潜空间的压缩、预测和选择；
- **慢系统不需要每一步都输出 token**；它应该先在心里完成大部分计算，再提交少量 token/目标；
- **打字/输出是编译好的习惯**，说明 fast system 可以承担大量低层生成；这也支持把“输出 token”视为 commit 接口，而不是全部思考。

**结论：** 这套架构可以作为“快速学习 + 慢思考 + 输出接口”的骨架，但 AGI 还需要学习规则、记忆、目标/价值和 grounding。把它当作一个研究纲领，而不是已经成立的答案。


### 第 12 轮：JEPA 是世界的抽象，推理是动态激活/注意过程

> 这些和jepa有什么关系，我觉得jepa解决的是世界的抽象化的部分，但是并不适合推理的部分，推理需要注意力机制，也需要在思考的过程中打断并且根据新的流进行思考的能力，这似乎就像是一个被不断快速激活的网络，网络被激活的速度和输入似乎也会成为上下文或者注意力的一部分，你觉得如何

形成的判断：

- 同意把 JEPA 和推理分开：JEPA 主要回答“世界是什么、如果我做 a 会发生什么”，是**世界模型/表征**；推理要回答“下一步想什么/查什么/信什么/做什么”，是**控制与注意过程**。
- 但推理不仅是“注意力机制”四个字。它还需要：动态工作记忆、假设竞争、目标管理、打断/恢复、commit、对世界模型发起 query。注意力是其中一部分，不是全部。
- 标准 transformer 的 self-attention 是对固定 context 的内容寻址；推理需要的 attention 是对**动态激活场/可寻址 memory** 的注意：新输入会改变激活水平，激活水平再决定什么被广播到工作空间。
- “激活速度/输入成为上下文或注意力的一部分”很重要：时间、到达顺序、相对延迟、激活速率、紧迫性、来源、置信度都应该是 token/状态的特征，而不是只保留内容。现实中的注意会被“突然/响亮/危险/奖励相关”的输入捕获。
- 可用的抽象：每个 memory slot 有内容、激活值、时间戳、衰减、来源、置信度、紧迫性；输入到来时按相似度/新颖性/奖励相关度激活，竞争后 top-k 进入推理工作空间；工作空间做循环 attention，产生 query/goal/commit；外部事件可抢占。
- “被打断”需要架构支持：事件队列、优先级、抢占/恢复、当前假设的 checkpoint；不能只靠一个长 context 的 transformer 一次前向。
- 这更像**动态激活网络 + 工作空间 + 调度器**，而不是一个更大的 transformer；transformer 可以是工作空间中的推理核，但需要 state、external memory 和 control loop。
- 这也说明当前代码还缺一整层：H-JEPA 只是世界模型；token controller 是慢接口雏形；没有激活场/事件调度/打断/恢复；gate 仍是很粗略的风险分类器。
- 下一步关键不是继续调 JEPA，而是把**推理层**当作独立模块来设计和训练：attention controller、activation memory、event scheduler、interrupt/commit、以及它们与 JEPA 的 query/rollout 接口。


### 第 13 轮：尝试实现动态激活/注意推理层

> 试一试

本轮做了一个最小可运行原型，代码在 `src/hjepa_lab/reasoning/`，演示脚本在 `scripts/reasoning_demo.py`。

实现内容：

- `ActivationMemory`：slot 带 key、value、activation、urgency、confidence、timestamp、source、novelty；activation 会随时间衰减，新事件按 priority/urgency 提高激活；
- `AttentionController`：对 similarity、activation、urgency、confidence、recency、novelty 做快速加权注意力（权重是可训练参数，当前先用固定初值）；
- `Event` / `EventQueue`：支持 instruction / reward / danger / alarm 等事件和优先级；
- `ReasoningWorkspace`：常驻慢工作空间；接收 instruction 后维护候选 goal 的后验分布，迭代读取 cache、调用 JEPA query 验证候选，支持 interrupt → checkpoint → resume → commit；
- `JEPAQuery`：封装 H-JEPA 的 goal 编码、latent 解码/验证、level-1 rollout 接口；
- 演示：从 reach 训练集缓存 128 个 JEPA goal latent；用带噪声的 instruction target 检索；并在思考中途插入新 instruction，检查切换与恢复。

当前演示结果（CPU，`artifacts/runs/reach/reasoning_demo/metrics.json`）：

| 指标 | 结果 |
|---|---|
| top-1 goal retrieval（100 次，噪声 0.01） | 0.91 |
| 平均思考步数 | 3.22 |
| 被新 instruction 打断后的切换成功率 | 1.00（17 次有效切换） |
| 打断后恢复并完成旧目标的成功率 | 1.00 |

原型边界：

- 这里的“instruction”是 target-coordinate 的 Fourier 特征，不是自然语言；
- JEPA query 目前主要用 goal latent 的 state readout 做验证，尚未使用完整 planner/rollout；
- attention 权重没有经过 RL/监督训练，事件队列尚未接入完整调度器；
- 这验证了“快读缓存 + 动态激活 + 打断/恢复 + 提交”的控制路径，不等于已经解决推理。

下一步：给 attention/准入策略加学习信号；把 JEPA rollout/planner 作为真正的 query；把外部事件队列接入调度；再和 token workspace 合并。


### 第 14 轮：给注意层加学习信号，并做闭环切换测试

> 继续

本轮继续推进 Phase 2.0：

- `scripts/train_attention.py`：在 128 个 goal latent 上训练 attention 权重；带噪查询的目标是选对 goal。
  - 噪声 0.01 时，attention-only top-1：0.697 → 0.717；
  - 噪声 0.03 时：0.217 → 0.223；
  - 噪声 0.05 时基本不变；提升有限，说明“JEPA readout 验证”在 workspace 里承担了主要工作，attention 需要和 verifier 联合训练。
- `JEPAQuery.score_action_candidates`：加入真正的 JEPA rollout 接口；给定当前 z1、候选动作序列和目标 z2，返回 latent rollout 距离代价。当前还未作为主 planner 使用。
- `scripts/closed_loop_demo.py`：把 workspace 接到环境与 fast policy：
  - instruction A → 思考中途插入 B → workspace checkpoint A、提交 B；
  - 环境 target 切到 B，fast policy 执行；
  - workspace resume A，target 切回 A，fast policy 再执行。
  - 14 个有效 trial 中：goal 切换 1.00、resume goal 1.00；但 fast policy 在切换后到达 B 的成功率 0.57、resume 到达 A 的成功率 0.50。
- 这说明推理/提交层已经能稳定处理目标切换，**真正卡住闭环的是 fast policy 对目标切换后的分布外状态泛化不足**；下一步要改 policy 训练/数据，而不是继续调 attention。

当前原型边界仍然存在：instruction 是坐标特征，attention 未与 verifier 联合训练，JEPA query 未成为主 planner，事件队列未接入完整异步循环。


### 第 15 轮：针对目标切换微调 fast policy

> 继续

本轮直接处理上一轮暴露的瓶颈：fast policy 在目标切换后成功率只有约 0.5。

- 新增 `scripts/train_policy_switch.py`：从训练集采样“当前状态”，再配对另一个 episode 的 goal image，设置对应 target，用 expert 生成 horizon 长的动作 chunk；与原始数据混合后微调 policy。
- 原始验证集成功率：base policy 18/20，switch-tuned policy 仍为 18/20（没有牺牲原分布）。
- 闭环 31 个有效 trial：

| 指标 | base policy | switch-tuned |
|---|---|---|
| 目标切换后到达 B | 0.55 | **0.68** |
| resume 后到达 A | 0.48 | **0.55** |
| goal 切换准确率 | 1.00 | 1.00 |
| goal resume 准确率 | 1.00 | 1.00 |

结论：跨 episode 的目标切换数据能改善 fast policy 的泛化，但只解决了部分问题；resume 后仍需处理“从 B 的位置回到 A”的长程重新规划/策略泛化。下一步需要 DAgger/在线策略数据，而不是只更换 goal image。

这也验证了之前的架构判断：**慢系统负责目标选择/提交；fast policy 负责把目标编译成动作。两者的瓶颈是分开的。**


### 第 16 轮：森林生态世界、进化与在线世界模型训练

> 我觉得问题在于其实人类无时无刻不在训练世界模型，所以才可以在周围如臂指使，我们可以运行一个模拟世界来进行一边反馈一边训练吗，这个世界可以简单一些，比如一个屋子，一片森林，模型需要食物，躲避具有一定特征的天敌，天敌可以写一个小AI来尝试，不过也存在一些方式可以杀死天敌，比如被石头砸死之类的，我们可以使用很多代的方式来模拟进化和学习

本轮按这个方向做了第一个生态原型。

环境 `EcoWorld`：

- 32×32 像素的森林空地；agent 有 energy / health；需要吃食物；
- 2 种天敌：快速红、较慢紫，带不同 speed / vision 和颜色特征；小 AI 在视野内追、否则游走；
- 石头可拾取、抛出；命中天敌可将其杀死；未命中会落回地面；
- 食物会消耗并延时刷新；agent 死亡/超时结束 episode；
- 策略网络（numpy MLP）使用局部相对特征，包括食物、天敌相对位置/类型/速度/视野、石头、能量、血量和是否持石。

进化与在线学习：

- 每代 24 个策略，在 2 个训练布局上评估，按 fitness 选择 elite 并变异；
- 每代把 top elite 的像素轨迹写入 replay buffer，随后用这些**流式经验**训练一个小型像素 JEPA；
- 最终在 3 个未参与训练的新布局上评估。

结果（12 代）：

| 指标 | 结果 |
|---|---|
| best training fitness | 1.62 → 2.66 |
| mean training fitness | 0.97 → 1.21 |
| final held-out fitness | 2.02 |
| final food / survival | 1.00 / 0.97 |
| online JEPA held-out loss | 0.57 → 约 0.05 |
| final predator kills | 0.0（石头击杀机制存在，但尚未稳定学会） |

产物：

- `src/hjepa_lab/envs/eco_world.py`
- `src/hjepa_lab/models/eco_policy.py`
- `configs/eco.yaml`
- `scripts/evolve_eco.py`
- `artifacts/runs/eco/metrics.json`
- `artifacts/figures/eco_learning.png`
- `artifacts/figures/eco_world.png`

诚实边界：

- 当前策略使用的是紧凑传感器特征，而不是 JEPA latent；**进化策略和视觉世界模型还是两个分开的循环**；
- JEPA 训练的是精英轨迹，不是全部经验；held-out loss 下降，但还不是开放世界的稳定学习曲线；
- 石头击杀在机制和单元测试里成立，12 代进化还没有稳定学会；
- 没有 intrinsic motivation、没有把预测误差用于策略适应、没有真正的“一生持续学习”。

下一步：把 JEPA 预测误差作为好奇心/内在奖励，或直接让策略读取 JEPA latent；增加代数、布局多样性和石头击杀的适应度；把这一条线与 reasoning/workspace 的在线记忆连接起来。


### 第 17 轮：石头击杀课程与“观察—尝试”消融

> 开始吧，我想知道在预定能够用这个杀掉的情况下AI能否悟出来，我觉得如果AI看不到石头落下或者体会到石头落下会造成伤害可能永远也训练不出来，所以应当是观察和尝试循环，不过我们怎么实现这个？

本轮把“击杀是否可学”做成受控实验，并补上观察/结果回路。

实现：

- EcoWorld 的策略观测新增：facing、projectile 位置/距离、last_action、last_reward、last_hit、kills；
- 新增 `observe_events` 开关用于消融：关闭后，agent 看不到飞行中的石头、命中/奖励等结果，但仍能看到石头、天敌和 holding；
- 新增受控击杀课程 `configs/eco_kill.yaml`：1 块石头、1 个静止天敌、无食物、固定布局、kill 奖励 10；
- 对照 `configs/eco_kill_blind.yaml`：关闭 `observe_events`，其余相同。

结果：

| 条件 | 结果 |
|---|---|
| observed，固定击杀布局，30 代 | 第 4 代首次出现击杀；最终 kills=1.0；best fitness=10.2 |
| blind（隐藏飞行/命中/奖励等），30 代 | **0 kills**；best fitness=0.2 |
| observed，随机布局，10 代 | 0 kills（更难，尚未学会） |

解释：

- 在这个受控任务里，去掉“石头飞行、命中结果、最近奖励、facing/action history”等观察后，进化没有发现击杀；
- 这支持“观察—尝试—结果”循环是必要的假设，而不是单靠 reward 就能盲试出来；
- 但要谨慎：blind 同时去掉了多个特征，不能把因果单独归因于“看到石头落下”；固定布局也允许用开环动作序列解决；
- 随机布局 10 代仍未学会，说明固定课程的成功还不能直接迁移到开放生态。

下一步：做更细的消融（例如只隐藏 projectile，或只隐藏 hit）；把课程从固定布局逐渐变成随机布局；加入 moving predator、重复/多石头，以及用 JEPA 预测误差作为探索信号。


### 第 18 轮：反思——我们是否只是做了 RL，JEPA 是否必要？

> 我突然觉得似乎有没有JEPA都没有必要，感觉我们在做一个强化学习而已，并没有实际的推理和思考，而且也没有所谓的脑中推演和预测，感觉怪怪的

这个自查基本正确，需要把当前实验的真实性质说清楚：

- **生态世界**：策略是进化搜索（用 fitness 做选择），输入是紧凑传感器特征；JEPA 只在旁边学像素预测。把 JEPA 删掉，进化出来的行为不会受任何影响，因此它目前是**旁路世界模型**，不是决策的一部分。
- **reach 快策略**：JEPA 提供了 latent 表征，策略在 latent 上做行为克隆；但 JEPA 的预测目标本身没有被用于决策。CEM planner 很弱，gate 只是风险分类；因此这里的智能主要是“表征 + 模仿/规划原型”，还不是“脑中推演”。
- **reasoning 原型**：有激活、注意、打断/恢复，但 JEPA 目前主要只做 goal latent 的 readout/验证，没有用它来 rollout 候选动作、比较反事实未来。
- 所以目前的行为更接近 **model-free policy search / BC + 一个旁路世界模型**，而不是 model-based reasoning。用“强化学习”概括生态部分不完全准确（它是黑箱进化策略而不是梯度 RL），但“没有真正用世界模型来想”这个判断是对的。

关键区分：

| 层次 | 问题 | 当前是否成立 |
|---|---|---|
| 表征学习 | JEPA 是否能学好 latent？ | 有初步证据；但不等于智能 |
| 世界模型 | 是否能预测动作后果？ | 模型存在；但在生态里不参与决策 |
| 推理/思考 | 是否用模型比较反事实、规划、打断、再评估？ | 目前基本没有 |
| 必要性 | 删掉 JEPA，行为是否变差？ | 生态里不会；reach 里会影响表征，但预测目标未被使用 |

因此下一步不应继续堆 JEPA，而应先做一个**因果性检验**：

1. 删掉/替换 JEPA，看行为是否变化；
2. 让 JEPA 参与 counterfactual rollout 或 curiosity，看是否真的提升 sample efficiency/击杀/OOD 适应；
3. 如果 JEPA 没有带来控制收益，就应降级为诊断工具或删除，而不是因为“听起来像认知架构”而保留；
4. 真正要验证的是：**模型能否在行动前推演“如果我这样做，会怎样”，并用这个推演改变选择。**

一个最小可检验的实验：在生态世界里，让 JEPA 只负责预测“石头抛出后是否会命中天敌/命中后会发生什么”，再用预测结果选择动作；与不使用 JEPA 的进化策略比较随机布局下的表现。如果 JEPA 的推演不能改善决策，那它就不是推理组件。


### 第 19 轮：JEPA 因果效用测试与语言指令初试

> 开始试一试吧，另外我觉得一个比较有效的方法就是我们能否让AI自然拥有语言系统

本轮做了两个小实验。

#### A. JEPA 因果效用测试

`scripts/jepa_rerank_demo.py`：

- fast policy 给出一个 action chunk；
- 对 chunk 加扰动，产生 8 个候选；
- 用 JEPA level-1 rollout 预测每个候选的未来 latent，再算它与 goal latent 的距离；
- 选择代价最小的候选动作执行；
- 同一批 20 个 reach 验证 episode 对比。

结果：

| 控制器 | 成功率 | 平均步数 |
|---|---|---|
| fast policy | 0.90 | 19.0 |
| JEPA reranker | 0.85 | 22.25 |

JEPA 预测没有带来控制收益，反而稍差。这说明：**当前 JEPA 的预测还不能作为可靠的决策信号**，更像一个表征模块，而不是 reasoning/planning 组件。

#### B. 语言指令初试

新增 `src/hjepa_lab/envs/eco_language.py` 和 `scripts/evolve_eco_language.py`：

- 场景有两个静止天敌：red 和 purple；
- 老师说 `kill red` 或 `kill purple`；
- 指令词（one-hot）追加到 agent observation；
- fitness 奖励杀死被指令指定的天敌，惩罚杀错；
- 用进化训练语言条件策略。

30 代结果：

| 指令 | 目标击杀率 |
|---|---|
| kill red | 1.00 |
| kill purple | 0.00 |

策略学会了“红色指令就杀 red，紫色指令不乱杀 red”，但没有学会杀 purple。语言产生了部分因果作用，但还不是完整的 instruction following；瓶颈可能是 motor skill（瞄准 purple），也可能是词义 grounding/credit assignment。

这验证了两点：

1. **仅仅把语言 token 加进 observation，不自动等于拥有语言**；
2. 语言必须和 grounding、动作技能、结果反馈一起学；下一步应使用教师示范/跨情境学习，而不是外挂 LLM。

语言系统路线建议：

- L0：共同注意与命名（老师命名 agent 正在看/做的对象）；
- L1：跨情境词义学习（多个词、多个对象，跨试次消歧）；
- L2：指令遵循（组合词：kill red / avoid purple / throw stone）；
- L3：内部语言/自我言语（把词作为目标、子目标、工作空间）；
- L4：社会性语言（提问、请求、描述结果）。


### 第 20 轮：3D 高度图世界与 Stage 1A（推石头、爬高、吃食物）

> 我刚才想了想，可以用一个合作实验，首先在一个较大的空间里面有很多食物，包含一个z轴，里面会存在几个AI，首先在一个小的空间内让AI学会爬上高度为1的石头，或者推动高度为1的石头，发现食物，获得奖励，然后在空间内会有一个石头能够被随机移动的方块而移动一格，让AI通过观察或者自己和石头互动来认识到石头可以互动，第二个实验是在第一个实验基础上，给这些AI添加12个频率通道，然后只在一个比较高的石头上有食物，我想要知道AI能否认识到自身和别人的区别，如何交流并且能够够到食物，这次AI的思考模型搞大一点

先把大实验拆成 Stage 1A / 1B / 2，避免把 3D、多智能体、通信和合作一次性全塞进去。本轮只完成了 **Stage 1A**。

实现 `CoopGridWorld`：

- 6×6 的 3D 高度图世界（z=0/1/2），有地面、高度 1 石头、高度 2 平台；
- 单 agent；动作：4 向移动、4 向推动、wait；
- 高度差 ≤1 才能移动/攀爬；高度 1 石头可被推一格；高度 2 平台是静态的；
- 食物在高度 2 平台上；agent 需要先把高度 1 石头推到平台旁边，再爬石头、爬平台、吃食物；
- 策略：numpy MLP，hidden 256 × 2 层（比之前 32 更大）；
- 进化：64 个策略、60 代、elite + 高斯变异。

结果（固定布局）：

| 指标 | 结果 |
|---|---|
| 第 0 代 | 推石头 1 次、height 0、未吃到食物 |
| 第 2 代 | food=1、stone_moves=1、max_height=2 |
| 最终 | fitness=13.96，能完成推石头→爬→吃 |

![stage1a](/home/Jingbo/ai/jepa/artifacts/figures/coop_stage1_learning.png)

产物：

- `src/hjepa_lab/envs/coop_grid.py`
- `src/hjepa_lab/models/coop_policy.py`
- `scripts/evolve_coop_stage1.py`
- `configs/coop_stage1.yaml`
- `artifacts/runs/coop_stage1/`

**尚未实现**（下一阶段）：

- 更大的空间、很多食物、随机布局；
- Stage 1B：一个随机移动方块把石头推一格，让 agent 通过观察/互动学习“石头可被推动”；
- 多 agent；
- 12 个频率通道；
- “自身 vs 别人”的识别；
- 高石头上的食物与合作任务；
- 更大的 **recurrent/attention** 思考模型（当前 Stage 1A 只是更大的 reactive MLP）。

下一轮的设计要点：

- 通信不能只靠“给 12 个通道”自动长出来；必须有**部分可观测/信息不对称**和协作压力，否则 agent 可以忽略通道；
- “自身/别人”的区分需要可测探针：agent 是否使用别人的状态/消息、角色交换后行为是否改变、消息消融是否影响协作；
- 高石头任务可加入**重石头**：需要两个 agent 同时推动一格，形成台阶后才能爬上去；
- 12 通道先按连续向量广播；后续比较离散通道、通道容量、消息成本和信息探针；
- Stage 2 的 policy 应改为 recurrent/attention + communication head，而不是继续放大 MLP。

本轮没有使用 JEPA：当前 JEPA 因果测试没有控制收益，先把 affordance/communication 实验本身做扎实。


### 第 21 轮：Stage 2 多智能体、12 通道与初步通信结果

> 尝试实现一下，我觉得我们前面已经深入探索了具体的架构

本轮把 Stage 2 的环境与一个初步学习尝试搭起来了，但还没有完全解决。

实现：

- `CoopMultiWorld`：两个 agent、重石头、左右两个高度 2 平台、隐藏的目标侧；
- 只有 leader 能看到目标侧 one-hot；follower 看到空目标位，只能依赖收到的 12 通道消息；
- 重石头必须两个 agent 同时向同一方向推动一格；然后 agent 才能爬石头、爬平台、吃高台食物；
- 观测包含全局高度图、自己和别人的位置、角色、leader 的目标位、对方 12 通道消息；
- 共享 policy：`CoopCommPolicy`，输入 121 维，hidden 128×2，输出 9 个动作 logits + 12 通道消息；
- 用进化训练，48 个策略、40 代；
- 诊断：目标左右、消息消融、leader/follower 角色交换。

结果（不完整）：

| 条件 | 结果 |
|---|---|
| target left | 成功（44 步，stone_moves=1，max_height=2） |
| target right | 失败（能正确推石头，但没有爬上去） |
| target left，消息消融 | 失败（stone 未移动） |
| target right，消息消融 | 仍能正确推石头，但未成功 |
| target left，角色交换 | 失败 |

解读：

- 策略对 left 目标能完成整个合作链；
- 对 right 目标能推动石头但不会攀爬，说明动作/角色泛化不对称；
- 左目标在消息消融后失败，至少说明消息通道在这条成功路径上被使用了；
- 角色交换后失败，说明当前共享策略是**角色特化**的，还没有学会对称的“自身/别人”模型；
- 12 通道没有自动变成自然语言，目前只是出现了一个可被消融影响的部分协议。

这仍然是一个 reactive MLP，不是 recurrent/attention 思考模型；Stage 1B（随机移动方块）也还没有做。

下一步：

1. 用左右对称的课程/数据，让 right 目标也能完成；
2. 用 recurrent/attention 策略或 MAPPO，而不是继续放大 reactive MLP；
3. 做消息内容分析：哪一通道编码目标侧、是否被 follower 解码；
4. 做更严格的自/他探针：交换 leader 位置、交换消息、打乱角色，测动作分布；
5. 再补 Stage 1B 的 mover affordance 实验。


### 第 22 轮：模仿策略——教师示范把合作行为“传”给学生

> 我觉得可以引入模仿策略，模仿策略似乎是不同个体之间可以catch的重要路径

本轮把“模仿/社会学习”接进 Stage 2，验证它是否能解决进化没有解决的角色不对称和通信问题。

实现：

- `CoopCommActor`：共享 torch actor，obs 121 维，hidden 256×2，输出 9 动作 logits + 12 通道消息；
- 一个 scripted 教师示范（不是学生自己探索）：
  1. 第 0 步：leader 在第 0 通道发送 target side（左=-1，右=+1），两个 agent 都 wait；
  2. 第 1 步：两个 agent 根据消息同时向正确方向推重石头；
  3. 第 2–4 步：leader 爬石头、爬平台、吃食物，follower wait；
- 示范条件：target left/right × leader 0/1，每个条件 80 条，共 320 条演示；
- 学生用 behavior cloning 训练：动作交叉熵 + 12 通道消息 MSE；
- 300 epochs，batch 128。

结果：

| 条件 | 有消息 | 无消息（消融） |
|---|---|---|
| target left，leader0 | 成功 | 失败 |
| target left，leader1 | 成功 | 失败 |
| target right，leader0 | 成功 | 失败 |
| target right，leader1 | 成功 | 失败 |

![imitation](/home/Jingbo/ai/jepa/artifacts/figures/coop_imitation_metrics.png)

结论：

- 模仿解决了进化没有解决的 **左右对称** 和 **角色交换** 问题；
- 四个 target/leader 组合全部成功；
- 把所有收到的 12 通道消息清零后，全部失败，说明学生确实在使用模仿学到的通信协议，而不是只靠动作记忆；
- 这里的“自身/别人”还是通过共享 actor + role/leader 位 + 对方位置/Messages 实现的，不是完整的自我模型；但角色交换已能泛化，说明它至少学到了可切换的自身-他人角色结构；
- 教师是 scripted 的，所以这是 **teacher-student imitation / 社会学习**，不是 peer imitation；下一步要让一个学到的 agent 去教另一个，而不是靠手写教师。

下一步：

1. peer imitation：A 的示范/策略教 B，教师不是手写规则；
2. DAgger：学生在自己产生的状态上继续向教师请教，减少 distribution shift；
3. 模仿通信协议的可解释性：具体哪个通道编码 target、哪个通道编码角色；
4. 加入 recurrent/attention，让“who am I / who is other / who did what”进入内部状态；
5. Stage 1B 仍待补。


### 第 23 轮：当前架构定位与“进化获得先天权重”的可能

> 我在想当前用的架构是我们前面谈论过的架构吗，能否通过进化实验，从小尺度模型提升到大尺度模型的过程中通过进化经验学习天生获得一些固定权重呢，比如habit和初始结构呢

当前结论：**不是完整的那套架构。**

- reach 线：JEPA/H-JEPA + fast policy + planner + token/gate，仍保留原始架构的一部分，但 JEPA 因果效用测试没有控制收益；
- eco 线：进化策略 + 旁路 JEPA，JEPA 不参与控制；
- coop Stage 1A：3D 高度图 + 直接进化的 reactive MLP，没有 JEPA、slow workspace、memory；
- coop Stage 2 / imitation：两个 agent、12 通道、共享 MLP + 教师示范，同样不是完整的 fast/slow/memory 架构。

因此当前是在**分别验证组件**（affordance、通信、模仿、自/他），还不是一个统一架构的端到端验证。说“当前结果证明了前面那套架构”是不成立的。

关于“进化获得固定权重”：

- 直接进化最终策略权重（Stage 1A）已经是一个小例子：进化得到一个固定 habit；但它只适用于该任务，不是可迁移的先天结构；
- 更一般、更可扩展的机制是 **进化元学习 / Baldwin effect / genetic assimilation**：
  - 外层进化：初始权重、学习率、可塑性规则、模块结构；
  - 内层生命期学习：模仿、RL、DAgger；
  - 适应度：学习后的表现 + 学习速度 + 迁移/保持；
  - 经过多代，初始权重本身可能变成好的 prior，甚至单独就能完成任务（习惯成为先天）；
  - 教学/模仿可以改变选择压力，让“更容易学会”的初始结构被保留。

需要注意：

- 先天固定权重适合**稳定、跨环境有用的 habit/反射/结构**；
- 任务特异的高层策略如果完全硬化，会失去可塑性；更合理的是 **慢权重（先天 prior/结构）+ 快权重（生命期适应）+ 选择性巩固**；
- 从小模型到大模型，不能简单重新初始化；需要 **权重继承、模块复制/增长、网络扩展**，否则先前进化经验会丢失；
- Lamarckian 直接继承学习后的权重可以加速，但可能造成不稳定性；Darwinian 只继承初始权重/结构更保守。两者应做对照。

建议的下一个实验（Phase 13）：

1. 用 Stage 2 的模仿任务作为 inner loop；
2. 外层进化初始 actor 权重/学习率/消息偏置，inner loop 用少量教师示范做 behavior cloning/DAgger；
3. fitness 用“学习后成功率 + 达到成功率所需步数”；
4. 对比 random init、直接进化最终策略、进化初始权重、Lamarckian 继承；
5. 测初始权重在**不学习时**的表现（是否形成先天 habit）和**学习速度**；
6. 再把小 actor 扩展到更大 actor，保留/复制模块，测先验是否随扩展迁移。


### 第 24 轮：渐进扩展——从 32 到 128 到 256

> 尝试在我们的架构上进行渐进扩展

本轮在 Stage 2 的共享 cooperative actor 上做了第一次渐进宽度扩展。

实现：

- `src/hjepa_lab/models/growth.py`：
  - `expand_policy_genome` 做 function-preserving expansion；
  - 旧层复制到左上角，新神经元权重置零，保证扩展前后函数完全等价；
  - 适用于 2 层 MLP 的 `CoopCommPolicy`。
- `scripts/progressive_coop_stage2.py`：
  - 三阶段：hidden 32 → 128 → 256；
  - 每阶段 20 代，population 48；
  - 每次扩展后先评估 retention，再继续 evolution；
  - 记录阶段 fitness/成功/正确推/错误推。

结果：

| 阶段 | hidden | best fitness | success |
|---|---|---|---|
| phase 0 end | 32 | 6.32 | 0.50 |
| phase 1 end | 128 | 6.32 | 0.50 |
| phase 2 end | 256 | 6.33 | 0.50 |

扩展示例：

- phase 1 扩展后，扩展前后 fitness 都是 6.32，函数保持；
- phase 2 扩展后，仍然是 6.32；
- 整个过程中没有遗忘旧行为，但也没有突然出现 right-target 成功；
- best success 始终为 0.5（只解决 left）。

结论：

1. **function-preserving expansion 有效**：旧 habit 可以随网络扩展被保留，不必重新初始化；
2. **单纯加宽不够**：当前 Stage 2 的瓶颈不是 MLP 宽度，而是左右对称、角色/通信、信用分配；
3. 当前策略仍是 reactive MLP；没有模块级/深度/注意力/recurrent 的扩展；
4. “进化经验”可以以初始权重和结构的形式被继承，但需要配 inner loop（模仿/RL）和合适课程，不能指望从 32 直接长到 256 自动解决合作问题。

下一步：

- 扩展的是模块，而不是只加宽：增加 recurrent memory / attention / communication module；
- 用 Stage 2 模仿作为 inner loop，外层进化初始权重和结构；
- 做左右对称课程，让 right-target 先可达；
- 对照“大模型从头训练”和“渐进扩展”的样本效率。


### 第 25 轮：开始双摄像机物体持续性实验，并明确当前模型架构

> 先尝试开始实验，我们现在的模型架构是什么样的

先说明架构现状：项目里**没有单一的统一架构**，而是多条分支：

- reach：JEPA/H-JEPA + fast policy + CEM + token/gate；
- eco：进化策略 + 旁路 JEPA；
- coop Stage 1A：3D 高度图 + reactive MLP；
- coop Stage 2：两 agent + 12 通道 + reactive MLP / 教师模仿；
- progressive：function-preserving 宽度扩展；
- 本条新分支：**stereo object-permanence probe**。

本轮开始的是最后一条新分支，目标是先验证双摄像机是否能帮助时序模型维持 3D 物体状态。

环境与数据：

- MuJoCo 3D 房间、一个红色球体、一个遮挡柱；
- 球在 x 和深度 y 方向运动，z 固定；
- 双相机固定基线 0.16m，64×64 RGB，同步渲染；
- 100 个 episode × 32 帧；约 80% 帧可见；
- 标签为物体 3D 位置；可见性由红色像素数量判定；
- 没有食物、奖励、动作或 policy。

新模型 `StereoJEPA`：

- 左右相机共享同一个 ConvEncoder（width 16，embed 64）；
- 两个视角特征 concat + MLP fusion 得到每帧 latent z_t；
- causal transformer（2 层，d_model 64，4 head）产生时序上下文 h_t；
- 物体位置 probe 从 h_t 读 3D 位置；
- next-latent head 做 JEPA 式下一 latent 预测；
- VICReg 防坍塌；
- 对照：monocular 版本，右视角置零，其余同架构。

训练：

- 80 train / 20 val episodes；
- 500 steps，batch 16，seq_len 16，AdamW。

结果（held-out，世界坐标 RMSE）：

| 模型 | 全部帧 | 可见帧 | 被遮挡帧 |
|---|---:|---:|---:|
| Stereo | **0.0129** | **0.0127** | **0.0139** |
| Monocular | 0.0220 | 0.0196 | 0.0296 |

双摄像机把被遮挡帧的 3D 位置误差大约降低了一半。这是双摄像机 + 时序上下文对 object permanence 的一个初步正信号。

![stereo](/home/Jingbo/ai/jepa/artifacts/figures/stereo_occlusion.png)

当前边界：

- 只有一个红色球和一个遮挡柱；没有两个物体的身份区分；
- 位置标签是监督信号，不是无监督 object discovery；
- 没有动作、头部运动、触觉/力觉；
- 物体只是单色球，没有形状/部件/affordance 抽象；
- 这验证的是“位置持续性”，不是完整的“物体概念/抽象”。

下一步：

1. 加第二个相同/不同物体，测试 individuation 和身份一致性；
2. 加主动头部运动/视差，而不只是被动立体视觉；
3. 加相机遮挡/噪声/视角变化；
4. 再接触觉/力觉，把视觉物体和物理属性绑定；
5. 之后才考虑动作、policy 和多智能体。


### 第 26 轮：快系统作为神经反馈、慢系统覆盖，以及“前帧+当前帧+未来帧”

> 我觉得其实可能我们这个快系统更多相当于一个神经反馈的作用，并不需要经过慢系统也可以做出快速反馈，并且这个反馈是很好训练的，然后慢系统通过某种连接可以阻断反馈并且直接输出，而且反馈本身也是一种预测，或许慢系统一开始能看到的帧就是前帧+当前帧+未来帧这么一种设定

这比“gate 决定是否启动慢系统”更准确。可以把它形式化为：

- **快系统 = 默认常驻的反馈控制器**：短时程预测 + 闭环反馈，动作不需要先经过慢系统；
- **慢系统 = 长时程/符号/工作空间控制**：可以监测、调制、抑制、覆盖快系统，也可以直接提交动作/目标；
- **仲裁器**：默认执行 fast，慢系统有 override/commit 能力；override 需要 hysteresis/最短保持/安全策略，否则会振荡；
- **反馈本身是预测**：fast loop 不是纯反射，而是预测当前动作的短期后果并补偿误差（短 horizon model-based feedback / amortized control）。

“慢系统看到前帧+当前帧+未来帧”需要明确 future 的来源：

1. 如果 future 是**真实未来帧**：这是非因果信息，只能用于离线训练/教师监督，不能直接用于在线控制；
2. 如果 future 是**模型预测的未来**：这就是 world-model rollout，慢系统看到的是“当前+过去+想象未来”；
3. 如果是**延迟一步的真实观察**：系统有 1 步延迟，动作会晚一拍。

当前 StereoJEPA 是 causal transformer：`h_t` 只看 `t'<=t`，没有动作输入，也没有 fast feedback/override。要支持“未来帧”，必须先决定是上述哪一种；不能把真实未来帧直接喂给在线策略，否则评估会泄漏。

建议的最小实验：

- 在 stereo object-permanence 数据上比较：
  1. causal（过去+当前）；
  2. predicted-future（过去+当前 + 模型预测未来）；
  3. oracle-future（真实未来，仅作上界）；
  4. delayed-future（延迟一步真实观察）；
- 然后加入动作和短时 forward model，训练一个默认 fast loop；
- 最后加 slow override 和 arbitration，而不是只有一个二值 gate。


### 第 27 轮：未来帧窗口实验与最终架构文档

> 开始这个小实验，把我们对最终架构的理解写成一个文档

本轮做了 3 帧窗口的未来信息对照，并写了 `FINAL_ARCHITECTURE.md`。

实验设计：

- 使用已训练的 stereo encoder 给每帧产生 latent；
- 一个独立的 forward predictor 从 `[z_{t-1}, z_t]` 预测 `z_{t+1}`；
- 一个 3 帧窗口 transformer `[past, current, future]` 预测当前位置；
- 三种 future 来源：
  - causal：future 位置为零；
  - oracle：真实下一帧 latent（仅作上界）；
  - predicted：forward predictor 预测的下一帧 latent；
- 没有使用真实未来帧作为在线输入。

结果（held-out，3D position RMSE，米）：

| 条件 | 全部帧 | 可见帧 | 被遮挡帧 |
|---|---:|---:|---:|
| causal | 0.0139 | 0.0068 | 0.0281 |
| oracle future | **0.0069** | **0.0055** | **0.0109** |
| predicted future | 0.0131 | 0.0056 | 0.0273 |

结论：

- 真实未来信息确实能大幅降低遮挡位置的误差；
- 当前预测未来只有很小改善；forward latent predictor 还不够好；
- 这支持“未来帧必须由模型 rollout 产生”的路线，但需要提高预测模型/动作条件。

同时写了 `FINAL_ARCHITECTURE.md`，总结：

- 快系统是默认的预测式反馈控制器；
- 慢系统是常驻 workspace，可以 inhibit / override / modulate / commit；
- 反馈本身包含短时程预测；
- 慢系统看到的“未来”应是预测未来，而不是真实未来；
- 世界模型只有在改变决策时才有价值；
- 记忆/可塑性、先天结构、模仿/进化、通信/自他分别位于不同层。


### 第 28 轮：多层时间尺度、反向下行通路与盲打

> 我觉得实际上可能比这个还要复杂，是一个更加复杂的多层结构，底层的快速反馈反射可以快速拉起jepa的预测，获得预测信息并且立刻做出反馈，而更高层的慢系统具有可以根据jepa的预测做出一定的选择，不过反过来进行反射的通路我还没有想清楚，我们是怎么靠一个念头就可以实现这么复杂的操作的？比如盲打之类的

这一轮进一步确认了不是简单的“fast/slow 两层”，而是多时间尺度：

- P0 反射/保护/稳定（毫秒级）；
- P1 快速预测式反馈/动作 chunk（几十毫秒）；
- P2 慢 workspace/规划/语言/社会推理（百毫秒–秒级）；
- P3 memory/consolidation（分钟–一生）。

JEPA 是预测服务，但不应在 P0/P1 每次反馈时都运行完整大模型；需要快速 predictor（小模型、浅层、缓存、蒸馏、early-exit）和慢速 JEPA rollout 两种查询预算。

反向下行通路不是逐条肌肉命令，而是：

- goal latent / constraint；
- skill/option selection；
- attention/gain/priming；
- override/inhibit/commit。

完整路径是：

```
slow -> goal/option -> mid-level policy/inverse model
     -> fast controller (proprioception + force/tactile feedback)
     -> action
```

同时 fast action/efference copy 送回 predictor，预测 sensory consequence，与真实 observation 比较；只有惊讶/误差/不确定上行到慢系统。

“一个念头”之所以能完成复杂操作（如盲打），是因为：

- 念头只给出压缩目标/函数调用；
- 盲打动作序列已经被编译成快系统的 conditional motor skill；
- predictor + fast feedback 处理手指、节奏、触觉和错误；
- 慢系统只在错误/新情境时介入。

这不是一个念头控制所有细节，而是 **goal/option 调用已编译的 skill**。
---

## 3. 当前代码与结果（基线）

主要入口：

- 世界：`src/hjepa_lab/envs/push_world.py`
- 数据：`src/hjepa_lab/data/collect.py`
- 模型：`src/hjepa_lab/models/`
- 规划/rollout：`src/hjepa_lab/eval/`
- 训练/评估：`scripts/`
- 配置：`configs/`
- 测试：`tests/`

当前结果摘要：

| 项目 | CPU smoke | 双 GPU |
|---|---|---|
| 任务 | reach，8 个 held-out | reach，20 个 held-out |
| fast policy 成功率 | 1.00 | 0.45 |
| slow planner 成功率 | 0.00 | 0.05 |
| gate-selected 成功率 | 0.875 | 0.35 |
| gate trigger rate | 0.125 | 0.30 |
| gate val AUC | 0.509 | 0.434 |
| token eval accuracy | 0.156 | 0.258 |
| IDM 5% 标签 action MSE | 0.0664 | 0.0463 |

结论：**工程路径打通；研究上还是基线。** CPU 小模型在 240 条 episode 上比 GPU 大模型更好；GPU 大模型过拟合。当前慢规划和门控都不足以成为可用的“高阶认知”。

完整结果与日志：

- [`README.md`](README.md)
- [`ARCHITECTURE.md`](ARCHITECTURE.md)
- [`artifacts/runs/reach/eval/metrics.json`](artifacts/runs/reach/eval/metrics.json)
- [`artifacts/runs/reach_gpu2/eval/metrics.json`](artifacts/runs/reach_gpu2/eval/metrics.json)
- [`artifacts/run_gpu2.log`](artifacts/run_gpu2.log)

---

## 4. 分阶段路线图

> 详细可勾选清单见 [`ROADMAP.md`](ROADMAP.md)。原则：一次只推进一个阶段，每阶段有可验证的 acceptance criteria，能回滚。

### Phase 0：基线与手册 ✅

- 代码骨架、CPU/GPU 基线、测试、文档、手册。
- 关键要求：**先承认慢系统和门控是雏形**，不要把当前指标当成结论。

### Phase 1：把慢系统做可靠（优先级最高）

目标：让 slow planner 在部分任务上**真的有用**，否则 gate 学不到“值得思考”。

任务：

1. 增加 reach 数据和任务多样性；准备一个 hard/OOD 子集；
2. 用更合适的模型/训练配置（小模型、early stopping、更多 rollout loss）；
3. 比较 CEM vs gradient MPC、不同 horizon / samples；
4. 加入 uncertainty / ensemble，避免 planner 过度自信；
5. 指标：slow planner 在 hard 子集明显高于 fast，或至少在某些状态 `slow > fast`。

验收：

- 至少存在一批状态，slow 成功率显著高于 fast；
- gate 的训练数据中能观察到正反事实（slow 改善结果）样本。

风险：如果 slow planner 始终不如 fast，应先修 planner，而不是调 gate。

### Phase 2：常驻慢工作空间 + 准入/检索 + interrupt

目标：把“gate 开关”升级为**常驻慢系统的输入准入/检索控制器**；慢系统持续存在，只按需计算、按需注入、按需提交。

任务：

1. 定义常驻慢工作空间（latent slots + token buffer + 事件队列）；
2. 实现快速 selector：按 query/salience/top-k 从 cache 中选内容；固定 special token 处理指令/奖励/危险等硬优先级事件；
3. 用反事实/强化学习训练准入策略：`outcome_slow - outcome_fast`、成本、urgency、经验记忆；
4. 慢循环支持后台低频运行 + 事件 burst；慢思考过程中可打断/超时/循环检测；
5. 评估：success–compute 曲线、触发率、误触发代价、外部事件响应、校准。

### Phase 3：记忆与巩固

目标：缓存不再只是 per-episode context，而是有选择地进入长期记忆。

任务：

1. `episodic cache`：快系统持续写入（状态、动作、结果、显著性）；
2. salience / write gate：新异、预测误差、目标相关、安全风险、被多次使用；
3. replay + consolidation：离线回放，更新慢权重或外部记忆；
4. fast weights / adapter：当前 episode 临时适应；巩固阶段再合并；
5. 评估：长程任务、回忆、遗忘率、恢复能力。

### Phase 4：token workspace / pointer tokens

目标：token 流真正成为**慢系统的接口**，而不是 4 个 VQ 码的玩具。

任务：

1. latent memory slot + pointer token；token 只引用，不复制；
2. private tokens（可改）与 public tokens（提交）；commit/cancel/interrupt；
3. serializer 按 query/salience 抽取，用下游任务收益训练；
4. token controller 与 planner 集成：token 作为 proposal/constraint，而不是独立分类器；
5. 评估：下游任务收益、token 带宽、可解释性、早停/取消行为。

### Phase 5：连续自我训练流

目标：从离线训练走向在线交互 + 选择性巩固。

任务：

1. 交互循环：fast action → environment → episodic memory → gate；
2. 慢系统/教师在关键事件上提供 labels/critique；
3. replay + consolidation 更新慢权重；定期 held-out 评估和 rollback；
4. 防自生成漂移：真实数据锚点、verifier、保守更新；
5. 评估：持续学习曲线、灾难性遗忘、任务迁移。

### Phase 6：发展课程与语言 grounding

目标：语言不是起点，而是 sensorimotor grounding 之后的社会/符号工具。

任务：

1. 阶段 A：随机/专家 sensorimotor 探索；
2. 阶段 B：cross-situational 语言标签（动作、对象、目标、结果）；
3. 阶段 C：指令、纠错、课程；
4. 阶段 D：内部语言（self-talk）与慢推理；
5. DeepSeek 接口只作为 teacher/critic/curriculum generator；环境结果作为 verifier；
6. 评估：语言指令泛化、组合性、grounding、迁移。

### Phase 7：可变结构（后置）

目标：动态深度、模块化、可塑连接；只有在 memory/gate/self-training 稳定后再做。

候选：

- 动态 depth / early exit / looped transformer；
- MoE / skill modules；
- grow/prune / dynamic sparse training；
- fast weights / hypernetwork。

风险：结构搜索会引入训练不稳定和评估困难；不要用它替代基础能力。

---

## 5. 下一步（建议从 Phase 1A 开始）

**不要先训练一个更好的 gate。** 当前 slow planner 只有 0–5% 成功率；正确门控只会学成“永远不想”。所以第一步应是：

1. 在 reach 上构建 hard/OOD 子集（更远目标、噪声、分布偏移）；
2. 训练一个**较小、不过拟合**的 H-JEPA（early stopping + 合适容量）；
3. 用 CEM/gradient MPC/uncertainty 提高 slow planner；
4. 记录 fast/slow 反事实结果，供 Phase 2 gate 使用。

如果 Phase 1 失败，Phase 2 的 gate 就没有可学的正例；这会浪费很多工程时间。

---

## 6. 开放问题

1. **“什么值得思考”**：如何用 counterfactual labels 训练 value of computation，而不是 fast-failure 分类？
2. **缓存 → 长期记忆**：选择性写入、replay、fast/slow weights 的最小可行实现是什么？
3. **语言 grounding**：DeepSeek 教师如何与模拟器/真实环境验证结合，而不是自证？
4. **“开智”**：是否只是语言/社会里程碑的叙事？AI 的 milestones 怎么定义？
5. **可变结构**：动态深度/模块化/增长剪枝是否真的带来持续学习收益，还是只是更贵的固定网络？
6. **自我训练的稳定性**：如何防止自生成数据导致的漂移和坍塌？

---

## 7. 术语表

| 术语 | 本手册中的含义 |
|---|---|
| fast system | 持续运行、并行、连续的感知/预测/动作系统 |
| slow system | 事件触发、串行、显式、可提交的 token/规划系统 |
| latent memory | 连续向量状态/情景缓存，数据面 |
| token stream | 控制/通信通道，事件和指针，不是完整状态转录 |
| gate | 决定是否调用慢系统、何时停、抽什么的元认知策略 |
| value of computation | 慢思考的期望收益减去计算/时间/风险成本 |
| H-JEPA | 层次化 JEPA，本文用两级 |
| IDM-JEPA | 带逆动力学、可半监督动作标签的 JEPA |
| fast policy | goal-conditioned policy，摊销的动作习惯 |
| episodic cache | 当前/近期情景的缓存 |
| consolidation | 通过 replay/更新把缓存转成长期记忆/慢权重 |
| fast/slow weights | 任务内临时可塑权重 vs 长期稳定权重 |
| open intelligence | 这里指“开智”式的突然能力跃迁；目前更倾向于连续发展观，不视为单一开关 |

---

## 8. 附：GPU 访问与运行

- 实际硬件：2× NVIDIA RTX A6000（48GB），不是 3090。
- agent 默认沙箱会隐藏 `/dev/nvidia*`；完整权限/用户 shell 下 `nvidia-smi` 与 CUDA 可用。
- 双卡训练命令：`bash scripts/run_gpu2.sh`
- CPU smoke：`bash scripts/run_smoke.sh`
- 结果：CPU smoke 与 GPU 全流程均已完成；具体数值见 README 与 metrics JSON。

---

## 9. 维护方式

- 每次架构/代码阶段结束，更新本手册的“当前实现”和“路线图”；
- 新决策写入 `ROADMAP.md` 或本手册“对话纪要”；
- 不把未验证的猜测写成结论；
- 对每个阶段保留基线、可回滚 checkpoint 和 held-out 指标。
