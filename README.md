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

## 训练封存与替换查询

一次提交是一个已闭合的累积窗口（累计满 `accumulation` 个小批并完成一次优化器更新）。`TrainingArchive` 把每次提交消耗的有序样本、配置和完整快照封存为自包含文件，原数据源离线后仍可独立打开、恢复和查询。

```python
from tempfile import TemporaryDirectory
from stepjournal import Sample, TrainingArchive, TrainingConfig, TrainingRun
from stepjournal.fixtures import regression_data

data, config = regression_data(), TrainingConfig()
run = TrainingRun(data, config)
run.advance(15)                      # 5 次已完成提交
archive = TrainingArchive.seal(run)
with TemporaryDirectory() as folder:
    path = archive.write(f'{folder}/training.archive.json')
    reopened = TrainingArchive.open(path)           # 不再需要原始数据集

    # 用原窗口样本替换，逐位复现原末态
    assert reopened.replace(2, reopened.commits[2].samples).weights == reopened.original_result().weights
    # 用数量不同的替换批；空批取消该次提交
    alternative = reopened.replace(1, (Sample((1.0, 0.5), 1.2), Sample((-0.5, 2.0), -0.7)))
    cancelled = reopened.replace(4, ())             # 返回最后一次提交前的权重、截距和动量
```

`replace(commit, samples)` 仅替换指定提交，其他提交的样本归属和顺序保持原样，沿用项目既有的梯度归一与动量行为，重放到原训练最后一次实际提交。查询无副作用、与查询顺序无关，封存物的原训练末态保持不变；未提交（未闭合）的窗口不能作为替换目标。未完成窗口可随封存物保存，`resume` 离线恢复后续跑，重新封存得到的查询结果与连续训练一致。

| 入口 | 结果 | 边界 |
| --- | --- | --- |
| `TrainingArchive.seal` | 封存全部已完成提交和未完成窗口，重放校验模型状态 | 记录无法重现状态或没有已完成提交时拒绝 |
| `TrainingArchive.replace` | 单次提交替换（含空批取消），与同配置对照训练一致 | 未提交窗口不可替换，特征宽度不符时拒绝 |
| `TrainingArchive.open` / `resume` | 离线重开并恢复可续跑训练 | 校验和、版本或字段不一致时明确报错 |

`python3 -B -m scripts.verify seal|replace|reopen` 运行对应工作流检查。
