# Step Journal 项目规格

## 使用者与输入

给需要中断并续跑 CPU 训练作业的工程师使用。自带微型线性回归负载，可直接替换为有限、同维度的训练样本。

## 核心实体

- 回归样本
- 有序训练集
- 洗牌排列与游标
- 部分梯度
- 参数与动量
- 版本化检查点
- 恢复回执

## 行为与边界

- 每个 epoch 对样本索引重新洗牌，最后一批可以较短。一个累积窗口可以跨 epoch。梯度按窗口实际样本数归一，更新参数和动量后清空窗口。
- 检查点保存权重、动量、未应用梯度、样本游标、排列与随机状态。数据身份包含有序特征和标签，配置身份包含批设置、随机种子及优化器参数。
- 目录锁串行化保存和读取。快照经文件同步、原子链接与目录同步后发布。保留策略按已发布序号计数，且新序号必须大于目录中的最高序号。
- 加载按降序校验封装与摘要，可用回调验证模型语义。回退后若继续向原目录写入，需要将训练推进到较坏记录更高的序号。SHA-256 用于检测意外损伤，存储目录由可信调用方管理。
- 准确重放以固定 Python 版本、相同配置和相同数据为运行边界。优化器使用 Python 浮点，业务范围为单进程训练和本机 POSIX 文件系统。

## 职责

- `training` 负责回归样本、模型预测与批梯度。
- `sampling` 负责随机状态、洗牌排列与顺序游标。
- `optimization` 负责动量、累积和一次更新的状态转换。
- `persistence` 负责检查点加锁、校验、发布及保留。
- `runtime` 负责训练生命周期、快照与可观察进度。
- `verification` 负责稳定数据身份与严谨的 JSON 字段检查。

## 工作流与验证

| ID | 接口 | 成功结果 | 拒绝或边界 |
| --- | --- | --- | --- |
| `update` | `TrainingRun.advance` | 小批累积至阈值后一次更新，损失下降 | 更新前保留部分梯度且权重保持原值 |
| `resume` | `TrainingRun.resume` | 续跑和连续训练得到相同模型、动量及游标 | 配置或训练集身份变化时拒绝恢复 |
| `recover` | `CheckpointStore.load` | 最新校验失败时恢复前一有效版本 | 所有可用版本均无效时明确报错 |
| `retain` | `CheckpointStore.save` | 按数量保留最新已发布检查点 | 重复或倒退序号不会覆盖旧版本 |
| `trace` | `TrainingRun.snapshot` | 保存跨 epoch 的排列、游标和随机状态 | 损坏的排列或不完整字段触发拒绝 |

每个工作流由 `.project-runtime.json` 中的命令以实际公开接口执行，并输出结构化观察值。`compileall` 检查字节码构建。独立测试套件暂缓。

## 分支 CAS、差分重建与检查点物化

- `LineageStore.record` 执行受限深度差分续训。重建状态等同原快照，达到深度门槛改为全量。边界为过期头不能推进。
- `LineageStore.fork` 执行从历史检查点分叉。结果等同连续训练，原分支头不移动。边界为拒绝读取非本分支祖先。
- `LineageStore.materialize` 执行共享祖先物化。分支指针和后继内容保持一致。边界为损坏的祖先先拒绝重建。
- `LineageStore.record` 执行并发检查点提交。仅一个写者推进分支。边界为陈旧写者收到 HeadChanged。
- `LineageStore.resume` 执行差分链错误定位。失败可定位且早期祖先仍可恢复。边界为拒绝静默恢复损坏内容。

## 窗口内换手与乱序回报

训练节点在一个未提交累积窗口内退出后，`TrainingRun.resume` 只恢复单一次序运行，不能接纳其他节点对同一窗口的乱序回报。`stepjournal.handoff` 在不改变串行次序、微批划分与更新边界的前提下提供协调层：

- `WindowPlan` 从窗口边界（`pending` 为空、`batches` 为 `accumulation` 整数倍）枚举恰好 `config.accumulation` 个微批，固定每槽位的有序样本下标、窗口起始权重/动量、提交后游标与随机状态；枚举使用随机状态克隆，不修改源运行。跨 epoch 的最后短批按实际样本数计入 `examples`。
- `HandoffStore` 以本机 SQLite 事务持久化窗口计划、授权代次（grant）与每槽位唯一已接受贡献；写操作 `BEGIN IMMEDIATE` 串行化，支持线程与多进程共享同一路径，已确认贡献跨重启有效。
- `WindowHandoff.create(run, ledger)` 从边界开窗口；`WindowHandoff.adopt(run, ledger)` 接管持有部分 pending 的死亡串行节点：按种子重放重建窗口起点游标并校验当前游标/随机状态，已处理前缀按规范计划重算并登记为已确认。`WindowHandoff.open/open_latest` 重连持久化台账，且校验数据与配置身份。
- `assign(slot, node_id)` 为未确认槽位签发授权令牌；重复转派生成新一代并作废旧令牌，`revoke`/`revoke_slot` 可显式失效。`report(token, gradient, indices=...)` 校验授权当前有效、窗口未提交、梯度维度与有限性、样本身份与计划逐位一致；未知令牌报 `AuthorizationInvalid`，失效/被取代令牌报 `AuthorizationRevoked`。
- 同一 `(window, slot)` 只接受一条贡献：同载荷或同 `report_id` 的重复投递幂等返回 `duplicate=True`；冲突载荷报 `DuplicateContribution`；已确认槽位再派报 `TaskConfirmed`；身份不符报 `SampleIdentityMismatch`；窗口已提交后的变更报 `WindowCommitted`。同一逻辑样本在跨轮窗口的不同微批中出现时，按连续串行语义各贡献一次（去重单位是槽位回报，不是跨槽位样本）。
- `commit` 仅在全部槽位到齐后执行（否则 `WindowIncomplete` 并列出缺失槽位）：按槽位次序以与 `Accumulator.add` 相同的运算顺序累加归一化前梯度，再调用同一 `momentum_step` 完成唯一一次更新，构造提交后 `TrainingRun` 并持久化快照；重复 commit 回放已提交状态而不二次更新。
- 等价边界：换手、重启与乱序回报任意组合时，逐次提交的样本身份序列、每窗口贡献次数（含跨轮重复）、更新序号与连续串行训练一致；归一化前梯度、动量与更新后参数逐分量绝对误差不超过 `1e-10`（同序运算与 JSON 浮点往返下实测为 0）。提交产物可经 `CheckpointStore`/`LineageStore` 保存恢复，原单机 `advance` 与既有恢复入口行为不变。
- 验证入口：`python3 -B -m scripts.verify handoff`（六窗口混沌换手 + 重启 + 陈旧授权 + 身份拒绝 + 重复去重 + 线程并发 + 检查点/谱系互操作）与 `python3 -B -m unittest tests.test_handoff`（17 项，含真实多进程共享台账）。
