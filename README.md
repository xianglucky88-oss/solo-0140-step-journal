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
| `BatchSession.confirm` | 按作业和固定维数连续确认标定批次，返回下一编号与 ≤64 KiB 恢复包 | 身份不符、跳批、重送或结束后提交均拒绝；末批后交付最小范数零截距模型 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### 标定批次续接

标定数据按作业分批交付时，使用独立的 `BatchSession` 协议；原有 `TrainingRun`、`CheckpointStore` 和动量检查点格式保持不变。

```python
from tempfile import TemporaryDirectory
from stepjournal import BatchSession

X_batch = [[...], ...]   # 每行为固定 32 维特征，不含截距列
y_batch = [...]

with TemporaryDirectory() as directory:
    session = BatchSession(directory, job_id="calibration-2026-12", feature_dimension=32)

    receipt = session.confirm(1, X_batch_1, y_batch_1)
    assert receipt.next_number == 2
    package = receipt.checkpoint          # bytes 子类，<= 64 KiB
    package.restore()                     # 得到可继续确认的 BatchAccumulator

    # 进程重启后，用同一目录、作业号和特征维数重新打开。
    session = BatchSession(directory, "calibration-2026-12", 32)
    final = session.confirm(2, X_batch_2, y_batch_2, final=True)
    model = final.model                   # 仅末批后可用
    print(model.coefficients, model.mse, model.rank)
```

编号必须从 1 开始连续确认；`final=True` 标明末批。作业号或特征维数不符、跳批、重送以及结束后继续提交都会抛出 `BatchCalibrationError` 子类，且不会修改已接受进度。每个恢复包保存 `X^T X`、`X^T y`、`y^T y` 等高精度充分统计量和 SHA-256 信封，因此不依赖已到期的原始批次。终态模型是零截距最小二乘解，并在所有最优解中取系数欧氏长度最小者；标准库 `decimal`  Jacobi 求解可处理精确秩亏和仅在末批以 `1e-6` 量级出现的近相关差异。运行 `python3 -B -m scripts.verify batch` 可执行该协议的有界端到端检查。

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
