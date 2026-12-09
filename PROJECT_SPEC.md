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

## 分端预测批次

### 使用者与输入

给一台设备的一条观测来自多个采集端、而回归预测只接收完整特征的场景使用。输入为已注册检查点的线性模型（权重与偏置）、批次的采集端归属，以及各端独立提交的部分点积与特征承诺。

### 核心实体

- 内容寻址模型（SHA-256 模型 id，不可变）
- 预测批次（绑定单个 model_id，open/closed）
- 采集端提交（partial_sum、roles、digests）
- 特征承诺与冲突记录
- 观测结果（predicted / missing_data / data_conflict）

### 行为与边界

- 原始特征留在采集端。`CollectionEndpoint.build_submission` 仅输出本地部分点积与每项特征的 SHA-256 承诺，禁止携带 features/values/raw 字段。
- 固定 owner 模式要求 owner 映射完整划分模型特征；动态模式允许先到先得的 owner 声明，重叠声明记 `ownership_overlap`。verify 角色只交叉校验承诺，不进入部分和。
- 同一观测同一特征的承诺不一致（跨端或同端改值）持久化为冲突，拒绝该次提交但保留先前有效数据；相同载荷重放幂等。
- 批次结束按实际收到的 owner 承诺判定缺失，按冲突表判定冲突，其余以 `math.fsum` 聚合各端部分和加偏置给出预测。
- 所有状态写入 SQLite（WAL、显式事务、SAVEPOINT 隔离无效提交）。重启后开放批次可续交，关闭批次结果按观测编号查询。
- 批次创建后固定 model_id；注册新模型不删除旧模型，在途与已关闭批次持续使用原检查点。`register_snapshot` 可直接接入 Step Journal 检查点。
- 精度边界：每观测至多 64 项特征、特征与模型参数绝对值均不超过 10，分端结果与同检查点完整特征预测的绝对误差不超过 1e-9。

### 职责

- `split.commitments` 负责数值规范化与特征承诺。
- `split.registry` 负责内容寻址模型的注册与读取。
- `split.endpoint` 负责采集端本地部分和、承诺与隐私自检。
- `split.store` 负责批次事务、提交、冲突、关闭与查询的持久化。
- `split.service` 负责 HTTP 路由、错误状态码与远程客户端。

### 工作流与验证

| ID | 接口 | 成功结果 | 拒绝或边界 |
| --- | --- | --- | --- |
| `accuracy` | `SplitPredictionService.close_batch` | 1–64 维、1–4 端共 168 轮，最大绝对误差 ≤ 1e-9 | 非有限数值、越界索引被拒绝 |
| `states` | `close_batch` / `get_result` | 同批区分 predicted、missing_data、data_conflict | 改值重交抛 `BatchConflict` 并持久化 |
| `restart` | 重建 `SplitPredictionService` | 在途批次续交完成，结果跨实例可查 | 关闭批次拒绝新提交 |
| `pin` | `create_batch` / `register` | 新检查点发布后批次仍用原 model_id | 未注册模型 id 拒绝建批 |
| `http` | `SplitPredictionServer` / `RemoteSplitService` | JSON 往返、幂等重放、重启续交 | 409 冲突、404 未知、400 坏载荷 |
