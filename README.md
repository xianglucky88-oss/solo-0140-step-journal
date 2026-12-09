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

### 稀疏回归模式（声明维度至一亿）

高维稀疏样本只含少量非零坐标。稀疏模式把缺失坐标一律视为零，只按实际出现的特征存储
权重、累积梯度与检查点，因此训练、预测、检查点保存与恢复的峰值内存和计算量随声明维度
次线性增长；十二个特征时单份检查点约 7.5 KiB（上限 24 KiB）。

```python
from stepjournal import SparseConfig, SparseDataset, SparseSample, TrainingRun

rows = [SparseSample({0: 1.0, 7: -2.0}, 2.5), SparseSample({3: 0.5}, -1.0)]
data = SparseDataset(rows, dimension=100_000_000)
config = SparseConfig(seed=19, batch_size=3, accumulation=3, learning_rate=0.04, l1=0.005)
run = TrainingRun(data, config)          # 自动选择稀疏引擎
print(run.advance(6))
print(run.predict(rows[0]), run.effective_weights)
```

与稠密模式一致的部分：保留样本次序与洗牌、短批与跨 epoch 累积窗口，平方误差梯度按窗口
实际样本数归一。与稠密模式不同、由需求规定的部分：

- 每次提交不使用动量；
- 按实际样本数归一后，每个特征权重接受同样配置强度的 L1 近端收缩
  `w <- sign(w) * max(|w| - l1, 0)`，截距不收缩；
- 已归零的坐标再次出现时只体现归零后已完成提交的效果，旧值不会复活；
- 检查点可在窗口未提交时保存与恢复，恢复后的预测与提交与连续训练一致；
- 旧稠密检查点格式不变，仍可原样读写。

`python3 -B -m scripts.verify sparse_update|sparse_resume|sparse_dormant|sparse_renumbering|sparse_footprint`
分别验证逐次提交的稠密参考一致（浮点绝对误差 ≤ 1e−9）、窗口中途续跑、休眠坐标与 L1 收缩、
等价重编号，以及检查点大小与峰值内存的次线性增长。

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
