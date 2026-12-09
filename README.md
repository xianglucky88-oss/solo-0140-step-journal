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

`python3 -B -m scripts.verify` 可运行全部工作流；`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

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

### 一次性库瘦身（读取上限 + 必续版本 + 最优载荷）

迁入慢速读取设备前，可一次设定“每次恢复最多读取的载荷份数”和“必须可续跑的版本”；所有分支头自动受保护。瘦身在源库旁发布一个自洽的新库，原完整与差分制品保持可读：

```python
from stepjournal import LineageStore, TrainingConfig, TrainingRun, RevisionNotResumable
from stepjournal.fixtures import regression_data

data, config = regression_data(), TrainingConfig()
store = LineageStore("checkpoints.sqlite3", max_delta_depth=8)
# ... record/fork 形成至多十二个版本的分叉历史 ...
result = store.slim(max_reads=3, required=[revision_of_interest])
plan = result.plan
print(plan.payload_bytes, plan.forms, plan.read_counts)  # 去重后实际载荷字节、每版本形式、实测读取数
slim = result.store
report = slim.resume_report("main", data, config)        # report.reads <= 3，快照与原库逐字段一致
run = slim.resume("main", data, config)                  # 可直接续跑
try:
    slim.resume("main", data, config, revision=plan.history_only[0])
except RevisionNotResumable:                             # 仅保留历史的版本明确无法续跑
    pass
```

规划在版本数不超过 12 时枚举全部合法表示，保证瘦身后实际载荷总字节（相同共享载荷只计一次）在所有合法表示中最小；保留的差分制品仍可在原深度上限内由保留祖先载荷恢复。`store.plan_slim(...)` 只出计划不落盘；`store.slim(..., in_place=True)` 在单个事务内原子改写原库。验证：

```bash
python3 -B -m scripts.verify slim        # 结构化工作流检查（含独立暴力最优对照）
python3 -B -m scripts.test_slim        # 274 项：随机图最优性预言机、保真、计数、损坏、并发、原子性
python3 -B -m unittest discover -s tests # unittest/pytest 兼容覆盖
```
