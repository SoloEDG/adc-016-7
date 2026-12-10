# adc-016 延迟标签训练回放台

用同一条输入链路复放曝光、特征发布和延迟到达的二元标签，生成训练行，进行稀疏逻辑回归和观测期内评估。依赖 Python 3.9+、Make 与 C++20 编译器，无需第三方 Python 包或 GPU。

```sh
make check
make bench
make sanitize
python3 -m feedback fixture | python3 -m feedback replay --cutoff 20 --chunk 1
python3 -m feedback fixture | python3 -m feedback train --cutoff 40 --workers 3 --parallel --steps 4
python3 -m feedback fixture | python3 -m feedback train --cutoff 40 --workers 3 --steps 4 --statistic energy
python3 -m feedback fixture --size 8000 | python3 -m feedback metrics --cutoff 8100
```

## 数据与计算

- 输入是逐行 UTF-8 JSON。空行跳过，每个记录须以换行终止。损坏或截断的记录报出起始字节。事件 ID 全局唯一，内容相同的重送幂等，冲突重送拒收。
- 特征含实体、业务生效时点和获知时点。输入回放在观测截止前取可见记录。每条曝光按其业务时间选择最近生效的值，同生效时点按获知时点与事件 ID 定序。训练行保留来源。曝光在反馈截止前没有标签时记空。
- 训练为稀疏逻辑回归，一步内各分片使用相同参数，协调者合并梯度并推进 AdaGrad。默认本进程执行各分片，`--parallel` 可启动本机独立进程。报告保留样本次序、损失、更新后的权重和累计统计。
- 累计统计有两种口径，调用者用 `--statistic accumulation`（默认）或 `--statistic energy` 选用。`accumulation` 记每步合并梯度的平方；`energy` 记按曝光累积的坐标能量，即每条样本对某坐标的贡献先平方再求和（除以本步样本数），正反样本各自保留自己的能量，一步内相消的梯度不会让该坐标看起来从未受力。一个样本经多个稀疏字段命中同一坐标时，先按该曝光实际使用的坐标值求和，再计入一次。`train_step(..., energy=True/False)` 等价于选择口径；空批次报告沿用原口径。已有 `accumulation` 状态时启用 `energy`、或已有 `energy` 状态时回到 `accumulation`，都会报错拒绝，避免两种口径的累计量被混用。
- 指标报告含已有标签的 Brier 损失和对数损失，以及缺标签数量。
- 原生程序提供 `lookup` 和 `rank`。`lookup` 首行是版本和请求行数，随后是“实体 生效时间 获知时间 版本 ID”和“实体 曝光时间”，输入已按一次统一截止过滤。每请求输出版本 ID 或 `-`。`rank` 首行是候选数和结果上限，随后是“候选 ID 分数”；分数降序，同分按输入顺序。

测试覆盖逐字节/所有单切点、错码和截断、可见性、冲突重送、真实多进程训练及原生同分边界。能量口径的测试混用相消样本、重复命中的坐标与空分片，并以七分片对照逐步单批参考的权重、损失和累计量。基准固定 seed=16，针对 8,000 条曝光，单次预热和七轮测量，分别核对分片模型状态与原生时点关联；七分片单步能量计算的实测中位数须在 30 毫秒内。Python 内存记录为 `tracemalloc` 单独一轮，原生调用的父进程跟踪值不含子进程。
