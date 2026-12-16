# Lung1 局部区域校正头

本目录在冻结的 Lung1 自适应 UNETR++ 上训练一个 1,363 参数的校正头。训练数据只取既有 332 人，评估沿用另 88 人。保持现有 A2MS、Coupled Transport、Adaptive Fusion 与主分割权重不变。两种读出共享一个训练终点。

- `plain` 将区域与体素预测等权组合。
- `projected` 对每个 1×4×4 区域分别约束补入与撤回的概率量。这个约束作用于单个滑窗的连续预测，在镜像平均、原空间插值和二值化之后不保证严格保持。

## 拉取后验证

在此目录下使用原模型环境的 Python。CPU 测试使用合成输入，无需影像、标签或实际权重。

```bash
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m unittest discover -s . -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python smoke_schedule.py
```

`smoke_schedule.py` 用微型网络检查计数和重载。`smoke_network.py` 是可选的旧版网络兼容检查，依赖对应的上游源码。真实实验使用服务器已有的自适应版本。

## 服务器接口

`run_stage.py` 将各阶段拆成独立进程。服务器端需保留原有数据、预处理、增强、模型定义、最终权重和推理程序。将可信的本地适配脚本放在仓库外，提供下列两个函数。

- `build(source, training, work)` 接收 checkpoint 路径、是否训练的布尔值、阶段工作目录。复用现有入口严格加载自适应网络，返回 `(net, gen, train_ids, val_ids)`。网络为实际的单卡 FP32 模型。训练时 gen 仅遍历训练集，返回 `keys`、`data`、`target`，数据增强子进程按原设定初始化。评估时 gen 为 None。病例键与原 loader 保持一致，验证顺序取原清单固定顺序。
- `predict(net, case, dst)` 对传入的同一个模型执行原有单例滑窗推理，使用一次两类 softmax 和原空间导出，将二值掩膜完整写入 dst 后返回。不可在该函数中替换模型、改变权重、重新训练或按 GT 选择位置。

适配脚本在本地维护。运行前核验患者隔离、特征绑定和源权重。网络需暴露 `encoder1`、`decoder3.transp_conv`、`out1`。每个阶段目录只创建一次，重复执行会拒绝覆盖。若需要故障恢复，请先检查阶段记录，保留原日志与检查点。脚本没有自动续训功能。

## 运行顺序

将 PY 设为原实验解释器的绝对路径，ADAPTER 为本地适配脚本，SOURCE 为原模型终点，OUT 为独立输出目录。以下命令在本目录、同一 shell 中分阶段运行。

```bash
set -euo pipefail
stage_args=(--adapter "$ADAPTER" --source "$SOURCE" --out "$OUT")
"$PY" run_stage.py smoke "${stage_args[@]}"
# 确认真实训练两步通过、主干冻结、特征绑定和原有导出一致后继续
"$PY" run_stage.py train "${stage_args[@]}"
"$PY" run_stage.py bypass "${stage_args[@]}"
# 核对 bypass 首例与同一个历史模型的原空间预测完全一致后继续
"$PY" run_stage.py plain "${stage_args[@]}"
"$PY" run_stage.py projected "${stage_args[@]}"
```

训练固定 seed 42、batch 2、32×192×192、25 轮 × 250 次更新，AdamW 学习率 0.001，仅优化新增头。原始终点在 `training/head_final.pth`。普通融合和区域约束各导出 88 份掩膜，再由原评分程序配对报告全体 Dice、召回、误分体积、零重叠、召回低于 10% 的人数及共同有效 HD95。输出目录和本地适配代码均保留在服务器，禁止提交影像、患者标识、模型、日志或评估表。
