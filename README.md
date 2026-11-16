# 肺 CT 公开分割复现

本轮交付 **UNETR++ × MSD Task06_Lung** 的服务器复现脚本。锁定作者版本、50/13 病例划分和 fold_0，支持作者权重复算、从头重训、官方后处理及逐病例 Dice/HD95 汇总。

完整操作见 [复现说明](repro/unetrpp_msd_lung/README.md)，实际本地验收见 [验证记录](repro/unetrpp_msd_lung/VALIDATION.md)。本仓库不存储 CT、标签、模型或运行产物；本地脚本验收不代表已复算出论文指标。
