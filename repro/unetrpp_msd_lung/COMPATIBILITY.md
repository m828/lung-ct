# 兼容性与行为边界

作者参考环境：Python 3.8、PyTorch 1.11.0、torchvision 0.12.0、CUDA 11.3。直接依赖源自锁定提交的 requirements.txt，numpy 1.20.1、SciPy 1.6.2、SimpleITK 2.2.0、MedPy 0.4.0、MONAI 0.7.0 等不升级。setup_env.sh 使用 uv 创建独立环境，安装官方 cu113 wheel。

- requirements-server-py38.txt 固定解析出的直接及传递依赖；constraints-py38.txt 是传递兼容版本的解析约束，constraints-build-py38.txt 固定旧 sdist 的构建工具。安装后 pip check，保存真实 freeze；当前本地完整依赖解析成功，另安装了 Python 3.8 参考指标子集；完整安装和 CUDA 导入尚待服务器执行。
- 上游 argparse、typing 是标准库同名兼容包；sklearn 是 scikit-learn 的旧元包。脚本生成去掉这三个直接条目的上游清单供审阅，安装采用快照，保留 scikit-learn==1.0.2。MedPy 的传递依赖仍引入 argparse==1.4.0；Python 3.8 标准库优先。该处理不改模型行为。
- 源码不打补丁。不使用现代 torch、numpy API 的猴子补丁，也不静默跳过 FLOPs 计算。worker.py 仅在当前进程包装 split/initialize/validate：核对真实病例、记录有效配置、单例时限制验证病例并关闭后处理选择、训练后显式重新载入最终 checkpoint。完整 13 例仍调用原版 validate/官方后处理。
- 上游 --fp32 是 default=True 的 store_true 参数，官方脚本实际使用 FP32；本入口保留该行为，不擅自改 AMP。保留上游 seed=42、cuDNN flags 和 trainer 自身的随机种子处理，记录实际配置，不承诺跨 GPU 位级复现。
- 上游 trainer 固定网络输入 32×192×192，initialize 只覆盖 plans 的 stage 0 patch。原始数据回退的 v21 planner 若生成第二阶段且 patch 不匹配，必须显式 --adapt-fullres-patch 才调整该阶段的 patch 元数据；保留原始 plans 和前后哈希。此回退差异只用于重新生成的 plans，不能宣称与作者包相同；批大小、spacing、CT normalization 不变。作者包不改写，不兼容时直接报错。
- 原始 MSD staging 复制 63 例，图像命名为 *_0000.nii.gz 并重建对应 dataset.json，然后直接调用上游 nnFormer_plan_and_preprocess.py 的 ExperimentPlanner3D_v21。避免原版转换入口对源文件的隐藏文件清理和目录删除；不改原始数据及 imagesTs。v21 planner 文件名本身与训练入口一致，无需重命名。
- 本地 CPU 测试独立使用 Python 3.11.15 / NumPy 1.26.4 / SciPy 1.11.4 / SimpleITK 2.3.1。最初尝试 SimpleITK 2.2.0 时因无 cp311 wheel 失败，仅测试环境改用 2.3.1，服务器仍锁定 2.2.0。

plans/pkl/checkpoint 通过上游 pickle/torch.load 读取，仅使用自己生成或作者可信来源的文件。运行产生的绝对路径、环境与哈希记录留在外部输出目录，不自动提交 GitHub。

补充验收：另用 Python 3.8.20 / NumPy 1.20.1 / SciPy 1.6.2 / SimpleITK 2.2.0 / MedPy 0.4.0 运行全部 14 项测试通过，包含直接 MedPy 对照。它仍不含 torch 模型环境。
