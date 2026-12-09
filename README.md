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

## 分端预测批次

一台设备的一条观测由多个采集端分别持有特征，而回归预测只接受完整特征。`stepjournal.split` 在不汇集原始特征的前提下协调分端交付：采集端本地计算部分点积，并对每项特征生成 SHA-256 承诺；线上载荷只有部分和与承诺。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from stepjournal.split import CollectionEndpoint, ModelRegistry, SplitPredictionService

with TemporaryDirectory() as directory:
    registry = ModelRegistry(Path(directory) / 'models.sqlite3')
    model_id = registry.register(weights=(1.0, -2.0, 0.5), bias=0.25)
    service = SplitPredictionService(Path(directory) / 'batches.sqlite3', registry=registry)
    owners = {'edge-a': [0, 2], 'edge-b': [1]}
    batch = service.create_batch(model_id, batch_id='batch-1', owners=owners,
                                 observations=('obs-1', 'obs-2'))
    endpoint = CollectionEndpoint('edge-a', (1.0, -2.0, 0.5))
    payload = endpoint.build_submission(batch['batch_id'], 'obs-1', {0: 0.8, 2: -1.5})
    CollectionEndpoint.assert_privacy(payload)  # 载荷不含任何原始特征
    service.submit(batch['batch_id'], 'edge-a', 'obs-1', payload)
    # ... edge-b 独立提交自己的观测或同一观测的其余特征
    summary = service.close_batch(batch['batch_id'])
    service.get_result(batch['batch_id'], 'obs-1')
```

### 契约与边界

| 主题 | 行为 |
| --- | --- |
| 原始特征 | 永不离开采集端；线上只有 `partial_sum`、每特征 `digests` 承诺和 `roles`（owner/verify） |
| 独立提交 | 各端按观测编号提交不同观测，也可共同补齐同一观测；同端重放相同载荷幂等 |
| 冲突 | 同一观测、同一特征来自不同端（或同端改值）的承诺不一致时持久化冲突，批次结束标记 `data_conflict` |
| 缺数 | 批次结束时仍无 owner 承诺的特征进入 `missing_features`，观测标记 `missing_data` |
| 续交 | 批次、提交、承诺、冲突和结果全部落入 SQLite；服务重启后开放批次继续提交，已确认结果按观测编号查询 |
| 检查点固定 | 模型以内容寻址 id 注册且不可变；批次始终使用发起时的 `model_id`，发布新检查点不影响在途批次 |
| 精度 | 64 项特征以内、特征与参数绝对值不超过 10 时，分端聚合与完整特征预测的绝对误差不超过 1e-9 |

结束结果每条观测为 `predicted`、`missing_data` 或 `data_conflict`，并附 `missing_features` 与 `conflict_features`。HTTP 部署见 `python -B -m scripts.split_serve --database <path>`，远程客户端为 `RemoteSplitService`。已保存的训练检查点可通过 `ModelRegistry.register_snapshot(snapshot)` 直接注册。

```bash
python3 -m compileall -q stepjournal scripts
python3 -B -m scripts.split_verify        # accuracy / states / restart / pin / http
```
