# ROADMAP / 工作清单

**当前阶段：Phase 0 完成；准备进入 Phase 1A。**  
对应手册：[`MANUAL.md`](MANUAL.md)。

## Phase 0：基线 ✅

- [x] 自建 2-D 像素模拟世界与数据采集
- [x] JEPA / H-JEPA / IDM-JEPA / fast policy / token controller / gate 代码
- [x] CPU smoke 全流程
- [x] 双 GPU 全流程（2× A6000，DDP/NCCL）
- [x] 单元测试 6 项通过
- [x] README / ARCHITECTURE / MANUAL / ROADMAP
- [x] 承认当前 slow planner 与 gate 是雏形

## Phase 1：把慢系统做可靠（当前优先）

- [ ] 构建 hard/OOD reach 子集（更远目标、动作噪声、分布偏移）
- [ ] 调整数据规模与模型容量，避免 240 条 episode 上过拟合
- [ ] 比较 CEM vs gradient MPC / 不同 horizon / samples
- [ ] 给 slow planner 加 uncertainty / ensemble
- [ ] 接受标准：存在状态使 slow 明显优于 fast
- [ ] 保存 fast/slow 反事实数据

## Phase 2：常驻慢工作空间 + 动态激活/注意 + 准入/检索 + interrupt

### Phase 2.0 原型（本轮）
- [x] `ActivationMemory` + activation/decay/timestamp/source/confidence/urgency
- [x] `AttentionController` + similarity/ingestion feature scoring
- [x] `Event` / `EventQueue` priority semantics
- [x] `ReasoningWorkspace` + interrupt/checkpoint/resume/commit
- [x] `JEPAQuery` goal encoding + latent readout
- [x] reach goal-cache demo: retrieval 0.91, interrupt/resume 1.00
- [x] attention weights trained by supervision (`train_attention.py`; modest gain)
- [x] closed-loop demo: goal switching/resume 1.00; policy execution 0.57/0.50
- [x] cross-episode goal-switch fine-tuning: switch 0.55→0.68, resume 0.48→0.55
- [x] JEPA action rollout query interface (`score_action_candidates`)
- [ ] jointly train attention + verifier
- [ ] DAgger / online policy data for resume after target switch
- [ ] make JEPA planner/rollout the main slow path
- [ ] integrate event queue and workspace with the full environment loop

- [ ] 定义常驻慢工作空间（latent slots + token buffer + 事件队列）
- [ ] 快速 selector：query/top-k/salience 读取 cache
- [ ] 激活场：memory slot 带 activation/decay/timestamp/source/confidence/urgency
- [ ] 动态注意：输入改变激活场，top-k 竞争进入工作空间；slow loop 用循环 attention
- [ ] 固定 special token / 事件通道：指令、奖励、危险等高优先级事件
- [ ] 反事实/RL 准入策略：`outcome_slow - outcome_fast`、成本、urgency
- [ ] 后台慢循环 + burst + interrupt/commit + checkpoint/resume
- [ ] JEPA 作为世界模型：reasoning 层通过 query/rollout 读取，不把 JEPA 当推理控制器
- [ ] 评估 success–compute、触发率、事件响应、误触发代价

## Phase 3：记忆与巩固

- [ ] episodic cache（状态/动作/结果/显著性）
- [ ] salience / write gate
- [ ] replay + consolidation
- [ ] fast weights / adapter + 合并策略
- [ ] 评估长程回忆、遗忘率、恢复能力

## Phase 4：token workspace

- [ ] latent memory slot + pointer token
- [ ] private / public token 与 commit / cancel / interrupt
- [ ] query/salience serializer（按下游收益训练）
- [ ] token controller 与 planner 集成
- [ ] 评估下游收益而非 token 准确率

## Phase 5：连续自我训练

- [ ] 交互循环：fast → env → memory → gate
- [ ] teacher / critic / verifier 接口
- [ ] replay + consolidation 更新慢权重
- [ ] held-out 评估与回滚
- [ ] 防自生成漂移
- [ ] 评估 adaptation speed / few-shot transfer / 遗忘率 / 样本效率

## Phase 6：发展课程与语言 grounding

- [ ] sensorimotor 探索阶段
- [ ] cross-situational 语言标签阶段
- [ ] 指令/纠错/课程阶段
- [ ] 内部语言与慢推理
- [ ] DeepSeek teacher / critic 接口
- [ ] grounding / 组合性 / 迁移评估

## Phase 7：可变结构（后置）

- [ ] 动态 depth / early exit / looped transformer
- [ ] MoE / skill modules
- [ ] grow/prune / dynamic sparse training
- [ ] fast weights / hypernetwork
- [ ] 仅在前述阶段稳定后启动


## Phase 8：生态世界与在线学习（原型）

- [x] 32×32 森林空地环境：食物、能量/血量、石头
- [x] 2 种天敌（速度/视野/颜色不同）+ 小追逐/游走 AI
- [x] 拾取/投掷石头，命中可杀天敌（单元测试覆盖）
- [x] 世代进化：24 个策略、elite 选择 + 高斯变异
- [x] 每代 top elite 轨迹进入 replay buffer，在线训练像素 JEPA
- [x] 12 代 held-out 评估：fitness 2.02，food 1.0，survival 0.97
- [x] 策略观测加入 projectile / facing / last action / reward / hit / kills
- [x] 受控击杀课程：observed 第 4 代首次击杀，30 代最终 kills=1.0
- [x] blind 消融：隐藏飞行/命中/奖励等，30 代 0 kills
- [x] 随机布局 10 代：尚未学会击杀
- [ ] 石头击杀在开放生态中稳定出现
- [ ] JEPA 预测误差作为 curiosity/intrinsic reward
- [ ] 策略直接使用 JEPA latent，而不是紧凑传感器特征
- [ ] 更长时间/更多布局/多代持续学习


## Phase 9：JEPA 因果效用检验（先于继续堆模块）

- [ ] 删掉/替换 JEPA 的控制对照：行为是否变化？
- [x] JEPA rollout rerank 对比 fast policy：0.90 → 0.85（无收益）
- [ ] JEPA 预测误差作为 curiosity/intrinsic reward
- [ ] 随机布局/移动天敌下的击杀推演
- [ ] 如果没有控制收益，降级为诊断工具或删除

## Phase 10：grounded language（初试）

- [x] 老师指令 kill red / kill purple，词向量进入 observation
- [x] 30 代进化：red 1.00，purple 0.00（部分语言效果）
- [ ] 教师示范 / 模仿学习使 motor skill 可达
- [ ] 跨情境词义学习
- [ ] 组合指令泛化（kill/avoid × red/purple × stone/food）
- [ ] 内部语言 / 自我言语
- [ ] 语言作为 slow workspace 的控制 token


## Phase 11：3D 合作世界（Stage 1A → 1B → 2）

- [x] 6×6 高度图世界（z=0/1/2），高 1 石头可推、高 2 平台静态
- [x] Stage 1A 固定布局：推石头 → 爬石头 → 爬平台 → 吃食物
- [x] 更大的 reactive policy（256×2）与 60 代进化；第 2 代解决
- [ ] 更大空间 / 多食物 / 随机布局泛化
- [ ] Stage 1B：随机移动方块推石头一格；观察/互动 affordance 学习
- [x] 多 agent 与自身/别人的观测区分（Stage 2 原型）
- [x] 12 个频率通道（连续）、leader 私有目标、部分可观测
- [x] 高石头食物 + 重石头两人推动的合作环境
- [x] 共享 policy 进化 40 代：left 目标成功；right 失败
- [x] 消息消融与角色交换诊断（均出现失败，说明协议/角色仍脆弱）
- [ ] recurrent/attention + communication head 的 Stage 2 模型
- [ ] 自/他探针、消息内容解码、通道信息量分析
- [ ] 左右对称/课程学习，使两个目标都成功

## Phase 12：模仿 / 社会学习

- [x] teacher-student imitation：scripted 教师示范 target 侧 + 重石头 + 爬平台
- [x] 共享 actor 256×2，behavior cloning（动作 CE + 消息 MSE）
- [x] 4 个 target/leader 组合全部成功
- [x] 消息消融全部失败，说明通信被使用
- [ ] peer imitation：一个学到的 agent 教另一个
- [ ] DAgger / 自己状态上的纠正
- [ ] 自/他内部状态与角色可解释性
- [ ] recurrent/attention 的 self-other 模型


## Phase 13：进化元学习 / 先天权重与结构（设计）

- [x] function-preserving width expansion 32→128→256（保留行为，但未解决 right target）
- [ ] 外层进化：初始 actor 权重、学习率、消息偏置、模块结构
- [ ] 内层学习：少量教师示范的 BC / DAgger
- [ ] fitness：学习后成功率 + 学习速度 + 保持/迁移
- [ ] 对照：random init vs 直接进化最终策略 vs 进化初始权重 vs Lamarckian
- [ ] 测“不学习时”的初始表现（先天 habit）
- [ ] 小 actor 扩展到更大 actor：权重继承/模块增长/复制
- [ ] 与 fast/slow weights、选择性巩固连接


## Phase 14：双摄像机 / 物体持续性

- [x] MuJoCo 双相机遮挡场景与数据生成（100 episodes × 32 frames）
- [x] StereoJEPA：共享 encoder + fusion + causal transformer + next-latent + position probe
- [x] Stereo vs monocular：occluded RMSE 0.0139 vs 0.0296
- [ ] 两物体 individuation / identity
- [ ] 主动头部运动、视差、相机噪声
- [ ] 与触觉/力觉绑定
- [ ] 动作与 object-centric slot/attention


## Phase 15：快反馈 / 慢覆盖 / 预测未来

- [ ] 快系统常驻短时程反馈控制器（不依赖慢系统）
- [ ] 快系统的短时 forward model / 误差反馈
- [ ] 慢系统 override / inhibit / modulate + hysteresis
- [x] 区分真实未来、预测未来、延迟观察三种 future 设定
- [x] stereo 3-frame window：causal 0.0281 / oracle 0.0109 / predicted 0.0273（occluded RMSE）
- [ ] 改进 predicted future（动作条件 / better world model）
- [ ] 动作条件 + efference copy 的 fast loop

## 当前下一步

1. Stage 1B：随机移动方块推动石头，测试 affordance 观察/互动学习；
2. Stage 2 环境：多 agent、高石头、重石头合作、12 通道；
3. 语言系统：教师示范/模仿学习补 motor skill，再做跨情境词义学习；
2. 测试语言 token 是否真的因果地改变动作（单词交换、未见组合）；
3. JEPA 暂缓扩展；若继续，只做能影响决策的 rollout/curiosity 实验；
4. 继续 Phase 2：联合训练 attention + verifier，事件队列接入环境。
