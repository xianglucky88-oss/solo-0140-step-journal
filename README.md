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

### 主体窗口贡献与共享发布额度

私有训练要求每个样本带主体标识。窗口收尾时，各主体在窗口起始参数处的总梯度按欧氏范数上限截断（截距参与度量，限额内保持原值），逐坐标求和后加入独立高斯噪声并按固定正分母归一，再进入现有动量参考。噪声随机源随快照保存，可信检查点续跑与连续训练逐位一致。公开进度与回执只暴露计数和摘要，不含损失、记录、主体梯度或噪声。

```python
from stepjournal import LineageStore, PrivacyConfig, PrivateTrainingRun, TrainingConfig
from stepjournal.fixtures import private_regression_data

data, config = private_regression_data(), TrainingConfig()
privacy = PrivacyConfig(clip_norm=1.5, noise_scale=0.7, denominator=4, seed=123)
store = LineageStore("private.sqlite3")
store.create_budget("shared", allowance=5)

run = PrivateTrainingRun(data, config, privacy)
run.advance(config.accumulation)  # 仅完整窗口可发布
receipt = store.release("main", run, expected=None, pool="shared", request_id="request-1")
print(receipt.remaining)  # 同源分支共享同一整数余额
```

同源分支（含从旧检查点开出的分支）绑定同一预算池并消耗当前实际余额。发布与扣款在一个事务内完成，重启后同时成立；同一 `request_id` 重送返回原回执，改投另一窗口、分支或预算池会被拒绝；余额只够一次时并发申请最多一笔成功，被拒分支的头保持原位。`python3 -B -m scripts.verify private_update`、`private_resume`、`private_budget`、`private_fork` 覆盖这些工作流。
