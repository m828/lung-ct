# CDSD-PM 本地验收记录

2026-11-16，WSL，工作目录 `/home/mmy/lung-ct`，分支 `research/cdsd-pm`。起点为公开基线 `2c56e915de513ca5e36ed364c86bdbf069385b42`。适用祖先目录和项目内未发现 AGENTS.md。开始时设计文档和原始公开复现方案未跟踪；设计按本轮授权修订并纳入交付，原始方案保留本地。原版 `repro/unetrpp_msd_lung/` 没有修改。

## 实际环境与命令

创建独立 CPU 参考环境 `/tmp/cdsd-reference-env`：Python3.8.20、torch1.11.0+cpu、torchvision0.12.0+cpu；使用公开基线的依赖快照，将 cu113 wheel 变体替换为官方 CPU 变体，经 `https://download.pytorch.org/whl/cpu` 安装其余锁定依赖。`pip check` 返回 No broken requirements found。没有修改用户已有的工业项目环境。

主要验收实际运行：

```bash
UNETRPP_TEST_UPSTREAM=/tmp/lung-unetrpp-upstream \
PYTHONPATH=/home/mmy/lung-ct:/tmp/lung-unetrpp-upstream \
/tmp/cdsd-reference-env/bin/python -m unittest discover \
  -s tests -p 'test_cdsd_*.py' -v
python3 -m compileall -q methods tests
/tmp/cdsd-reference-env/bin/python -m pip check
```

最终完整测试 **46/46 通过，无 skip**；精确输出保存在本地临时日志，运行产物和临时 fixture 不入 Git。所有 CLI 子命令 --help 和缺失清单的非零退出都实际检查。上游锁定 checkout 为 `dcba1c6e8179b77e2ec72b5f4daced8926259f01`。

## 已实际验证的覆盖

| 测试文件 | 项数 | 验收内容 |
| --- | ---: | --- |
| test_cdsd_geometry.py | 10 | 各向异性、翻转、crop→transpose→实际shape中心映射、负crop/padding、rA=10mm共同支持、两组固定裁块逐元素相同、不能缩到G3支持偷过patch、空ring/真实边缘分母、GT guard/重叠/单voxel FP、先共同有效再core-only排序、固定tie |
| test_cdsd_losses.py | 11 | 原始毫米点的可微feature采样、key/坐标stop-gradient与四query、极端logits仍有限、整GT keep的单点漏洞、深监督可微零、G1无contrast梯度、两组等ring时损失和全部network/head梯度零容差一致、空ring/越界回退、独立RNG恢复、hook清理 |
| test_cdsd_catalog.py | 8 | G1/G2/G3连续step的CT/GT/valid/affine/抽点相同，独立采样序列恢复，rA>5mm共享crop，相同ring复用同capped抽点，共同GT-only回退，val/foreign-ID/几何不符注入拒绝 |
| test_cdsd_trainer.py | 10 | **实际导入上游父trainer**，Tiny网络注入；G0/disabled原迭代更新严格一致、真实研究run_iteration的decoder2辅助及一次optimizer step、head/optimizer/provider/RNG连续恢复一致、warm-up分叉、纯骨干权重/metadata和预测等价、manifest隔离、真实上游epoch循环与warm-up边界、不写假final、真实DiceCE padding零梯度 |
| test_cdsd_pipeline.py | 3 | manifest患者泄漏/CT路径别名拒绝，各CLI参数/错误退出，**实际调用上游planner+preprocessor**处理3train/1val合成NIfTI；val强度设5000，训练强度约−600，plans统计严格匹配train采样，val使用固定统计并保存正确properties |
| test_cdsd_handoff.py | 4 | 已完成边界禁止再更新，外部评估排除源身份，非warm-up模型在读图/建模前被拒绝，**实际官方NIfTI导出器/重采样**与native概率恢复、原空间Dice/HD95导出（预测网络用stub） |

这些合成数据的完美 Dice/零 HD 仅为计算预期，不是肺肿瘤模型性能。

开发验证中修复了：全源CT标签同时驻内存、目录的foreign-ID/geometry绑定不足、相同ring被不同随机抽点破坏等价、padding标签误当普通CE类别、任意checkpoint可被误认warm-up、原CT/GT未绑定prepared哈希，以及已完成边界恢复可能额外多跑一epoch。测试断言对NIfTI浮点spacing使用显式容差，不把正常header精度误差当空间错位。

## 仍需服务器核实

- 真实 Lung1 的 CT/primary GTV 配对、标注完整性、患者去重、源 split 和 MSD 暴露历史。没有读取真实患者影像或产生真实错误分布。
- 原 UNETR++ 32×192×192 网络的实际 GPU 初始化/FLOPs trace、单例训练/推理、辅助四视图峰值显存和时间；CPU trainer测试替换了重型网络。
- 实际源训练 warm-up 后的可用 FP 数、共同支持/同患者体积配对率、GT-only/小病灶 keep 覆盖及冻结目录成本。
- 完整1000epochs、真实多进程augmentation中断恢复、最终checkpoint外测。CPU固定输入恢复通过不代表上游worker流的位级恢复。
- 导出权重在真实原模型/官方预测CLI下的单例恢复和部署路径；CPU已验证纯骨干权重与元数据，但未运行真实医学样本链路。
- G0–G3成对外部Dice/CI、远距FP和小病灶召回。没有将论文80.68%写成新方法成绩，也没有宣称算法改善已成立。

## 公开与发布边界

仅代码、合成测试源码、配置、设计和说明纳入研究提交。患者manifest、CT/标签、weights、prepared/index、目录、console日志及指标均留在实验目录。推送目标 `m828/lung-ct`；最终交付回复给出研究分支完整SHA及git ls-remote一致性校验结果，避免提交内容自引用其自身SHA。
