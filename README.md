# Step Journal

训练检查点与确定性续跑。给需要中断并续跑 CPU 训练作业的工程师使用。自带微型线性回归负载，可直接替换为有限、同维度的训练样本。

## 构建与样例

使用 Linux 和 Python 3.11.2。库只依赖 Python 标准库，从仓库根目录可直接导入 `stepjournal`。

```bash
python3 --version
python3 -m compileall -q stepjournal scripts
python3 -B -m scripts.verify
```

容器构建会确认 Python 补丁版本并编译字节码。容器默认执行五个可重放的工作流并输出 JSON。

```bash
docker build -t step-journal .
docker run --rm --network none step-journal
```

## 嵌入 Python 程序

```python
from tempfile import TemporaryDirectory
from stepjournal import CheckpointStore, TrainingConfig, TrainingRun
from stepjournal.fixtures import regression_data

with TemporaryDirectory() as folder:
    data, config = regression_data(), TrainingConfig()
    run = TrainingRun(data, config)
    print(run.advance(5))
    store = CheckpointStore(folder)
    store.save(run)
    checkpoint = store.load()
    resumed = TrainingRun.resume(data, config, checkpoint.snapshot)
    print(resumed.advance(25))
```

## 工作流

| 入口 | 结果 | 边界 |
| --- | --- | --- |
| `TrainingRun.advance` | 小批累积至阈值后一次更新，损失下降 | 更新前保留部分梯度且权重保持原值 |
| `TrainingRun.resume` | 续跑和连续训练得到相同模型、动量及游标 | 配置或训练集身份变化时拒绝恢复 |
| `CheckpointStore.load` | 最新校验失败时恢复前一有效版本 | 所有可用版本均无效时明确报错 |
| `CheckpointStore.save` | 按数量保留最新已发布检查点 | 重复或倒退序号不会覆盖旧版本 |
| `TrainingRun.snapshot` | 保存跨 epoch 的排列、游标和随机状态 | 损坏的排列或不完整字段触发拒绝 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### SQLite 分支检查点

```python
from stepjournal import LineageStore, TrainingConfig, TrainingRun
from stepjournal.fixtures import regression_data

data, config = regression_data(), TrainingConfig()
run = TrainingRun(data, config)
store = LineageStore("checkpoints.sqlite3", max_delta_depth=8)
run.advance(4)
revision = store.record("main", run, expected=store.head("main"))
store.fork("main", "experiment", revision=revision)
resumed = store.resume("experiment", data, config)
resumed.advance(5)
store.record("experiment", resumed, expected=revision)
```

读取和写入按分支可达祖先约束。提交校验数据与配置身份、完整快照摘要和期望头。差分比全量更小且父链深度符合限制时才使用差分。`materialize` 保留 revision 和摘要，可缩短后继重建链。`CheckpointStore` 仍可读写原检查点格式。

### 窗口内换手与乱序回报

训练节点在一个累积窗口（`config.accumulation` 个微批）中途退出后，串行恢复入口只能按原次序续跑，无法接纳其他节点对同一未提交窗口的乱序回报。`WindowHandoff` 在不改写串行语义的前提下补齐这一层：窗口计划固定微批次序、每批的逻辑样本身份和窗口起始权重；台账（SQLite，标准库）持久化授权与已确认贡献；只有全部微批到齐才按规范次序聚合并提交一次更新。

```python
from tempfile import TemporaryDirectory
from stepjournal import TrainingRun, TrainingConfig, WindowHandoff
from stepjournal.fixtures import regression_data

data, config = regression_data(), TrainingConfig()
with TemporaryDirectory() as directory:
    ledger = f'{directory}/handoff.sqlite3'
    handoff = WindowHandoff.create(TrainingRun(data, config), ledger, window_id='w0')

    # 各节点领取微批；回报可乱序到达
    grants = {slot: handoff.assign(slot, node_id=f'node-{slot}')
              for slot in range(config.accumulation)}
    for slot in reversed(range(config.accumulation)):
        grant = grants[slot]
        handoff.report(grant, grant.compute_gradient(data), indices=grant.task.indices)

    outcome = handoff.commit()          # 完整窗口才提交，恰好一次更新
    print(outcome.sample_sequence)      # 逐次提交的样本身份（数据集下标，按微批次序）
    print(outcome.run.state.updates)    # 与连续串行训练相同
```

协议保证：

- **换手/转派**：对未确认槽位再次 `assign` 会签发新一代授权并立即作废旧 token；持旧授权的迟到回报抛出 `AuthorizationRevoked`。也可 `revoke(token)` / `revoke_slot(slot)` 显式失效。
- **跨重启有效**：授权与已接受贡献在提交事务内落盘；`WindowHandoff.open(ledger, data, config, window_id=...)` 重连后 `accepted_slots()` 仍在，可继续收尾。`tests/test_handoff.py` 含真实多进程共享台账的用例。
- **同一任务只贡献一次**：每个 `(window, slot)` 至多一条已接受贡献；同载荷/同 `report_id` 的重复投递返回 `duplicate=True` 且不重复累加；不同冲突载荷抛出 `DuplicateContribution`。回报的样本身份必须与计划微批完全一致，否则 `SampleIdentityMismatch`。跨 epoch 短批按实际样本数计（与串行 `pending.examples` 一致）；跨轮窗口中同一逻辑样本若在两个微批出现，按串行语义贡献两次。
- **等价性**：聚合严格按槽位次序复用 `Accumulator.add` 与 `momentum_step` 的运算顺序；提交后的快照与连续串行 `TrainingRun.advance(config.accumulation)` 逐字节相同，归一化前梯度、动量、参数逐分量误差为 0（契约阈值 `1e-10`）。
- **接管死节点**：`WindowHandoff.adopt(dead_run, ledger)` 可从持有部分 `pending` 的串行运行（含经 `CheckpointStore`/`TrainingRun.resume` 恢复者）重建完整计划，把已处理前缀登记为已确认贡献，剩余微批走同一协议。
- **互操作与兼容**：`outcome.run` 是普通 `TrainingRun`，可直接 `CheckpointStore.save`、`LineageStore.record` 或继续 `advance`；原单机训练、检查点恢复与全部既有工作流不变。

```bash
python3 -B -m scripts.verify handoff          # 换手+重启+乱序+线程/多进程等价性检查
python3 -B -m unittest tests.test_handoff -v   # 17 项标准库 unittest 契约
```
