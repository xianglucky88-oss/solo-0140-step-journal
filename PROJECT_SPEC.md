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

## 库瘦身、恢复读取上限与最优载荷保留

- `LineageStore.slim(max_reads, required=...)`（等价入口 `stepjournal.slimming.slim_library`、`plan_slimming`、`LineageStore.plan_slim`）一次设定每次恢复最多实际读取的载荷份数 `max_reads` 与必须可续跑的版本 `required`（接受版本号或分支名）；所有分支头自动加入受保护集合。默认在源库旁原子发布新的瘦身库（`<db>.slim`），源库的完整与差分制品原样保留、仍可经 `LineageStore` 读写；`in_place=True` 时在单个 `BEGIN IMMEDIATE` 事务内整体改写并校验，失败回滚。
- 每个版本在瘦身表示中三选一：`history`（仅保留版本号、父关系、kind、digest 等元数据，载荷移除）、`original`（保留原完整/差分制品字节与格式）、`materialized`（由源链重建为完整快照作为短恢复锚点）。恢复目标沿父链读取制品，直到第一个完整类锚点；读取计数恰为实际解码的制品份数，`SlimmedLineageStore.resume_report` 与 `on_read` 回调给出实测读数。
- 受保护版本必须可精确恢复样本游标、未提交梯度、动量与当前参数（重建后逐字段通过既有 digest 与身份校验），且实测读取份数不超过 `max_reads`；仅保留历史的版本在恢复时抛出 `RevisionNotResumable`（`InvalidLineage` 子类，带 `revision`/`reason`），经原生 `LineageStore` 读取同样得到明确的 `InvalidLineage`。
- 瘦身后仍保留的每份差分制品（`form='original'` 且原 kind 为 delta）必须能用本库保留的祖先载荷重建，且差分步数不超过建库时的原深度上限 `max_delta_depth`；完整制品自包含。
- 整库字节按各份保留载荷的实际字节计，内容相同的共享载荷（如分叉后确定性产生的相同差分）去重计一次；`SlimPlan.payload_bytes` 为去重总额，`per_revision_bytes` 为按版本求和，`SlimmedLineageStore.library_bytes()` 给出分份台账。
- 版本数至多十二个时，规划器枚举全部合法形式分配（最多 3^12），`payload_bytes` 在所有合法表示中严格最小（`SlimPlan.optimal=True`）；更多版本走满足全部约束的确定性贪心构造。`scripts/test_slim.py` 用独立暴力预言机对随机图与真实十二版本库交叉验证最优性（274 项检查）。
- 瘦身先在一致读快照上重建全部版本以检测损坏，再在临时库的单事务内写入并逐保护版本真重建校验，最后 `os.replace` 原子发布并 fsync 目录；损坏源不产生目标文件。并发提交期间发布的每个瘦身库都自洽，任何已发布分支头都不引用缺失载荷；与写者并发的重复瘦身由 `scripts/test_slim.py` 并发用例覆盖。
- 验证入口：`python3 -B -m scripts.verify slim`（输出结构化观察 JSON）与 `python3 -B -m scripts.test_slim`（穷举/并发/原子性检查），`tests/test_slim.py` 提供 unittest 覆盖。
