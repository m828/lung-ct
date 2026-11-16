# 本地验收记录

日期：2026-11-16，WSL Ubuntu，仓库 `/home/mmy/lung-ct`。开始时只有用户方案及 Windows Zone.Identifier，无 .git、无适用 AGENTS.md；`git ls-remote https://github.com/m828/lung-ct.git` 成功且无 refs，因此初始化 main。用户原始方案及其 Zone.Identifier 保留在本地，不在公开暂存清单。

## 实际执行与结果

1. `git clone --no-checkout https://github.com/Amshaker/unetr_plus_plus.git /tmp/lung-unetrpp-upstream`，随后 `git -C /tmp/lung-unetrpp-upstream checkout --detach dcba1c6e8179b77e2ec72b5f4daced8926259f01`。阅读锁定 README、两个肺任务 shell、trainer、配置/预处理/评估/后处理代码。
2. `python3 repro/unetrpp_msd_lung/run.py split --upstream /tmp/lung-unetrpp-upstream --output /tmp/lung-author-split.json`：返回 train=50、val=13、sha256_verified=true。内部检查 SHA 为 `9b56f95179aa9b64dacf31f9d582546a6d7c266aff7b48b0bffe2e1cfaa44138`，无组内重复和组间交集。测试还直接执行上游原版 do_split() AST，故意给空的 splits_final.pkl，验证实际覆盖后排序的病例正确。
3. `python3 -m compileall -q repro/unetrpp_msd_lung`、`bash -n repro/unetrpp_msd_lung/setup_env.sh` 均退出 0。所有 .py 也通过 Python 3.8 grammar 检查。
4. CPU 测试环境：`uv venv /tmp/lung-repro-test-env` 实际选择 Python 3.11.15，`uv pip install --python /tmp/lung-repro-test-env/bin/python -r repro/unetrpp_msd_lung/requirements-local-test.txt`。首次用 SimpleITK 2.2.0 因无 cp311 wheel 失败，测试依赖改为 2.3.1 后安装成功，服务器配置不变。
5. `UNETRPP_TEST_UPSTREAM=/tmp/lung-unetrpp-upstream /tmp/lung-repro-test-env/bin/python -m unittest discover -s repro/unetrpp_msd_lung -p test_repro.py -v`：最终 14 项，13 通过、1 跳过（该环境无 MedPy，另在参考环境执行）。
6. 额外创建作者指标版本的环境并实际运行：

```bash
uv venv --python 3.8 --seed /tmp/lung-metrics-reference-env
uv pip install --python /tmp/lung-metrics-reference-env/bin/python \
  numpy==1.20.1 scipy==1.6.2 SimpleITK==2.2.0 medpy==0.4.0 \
  --build-constraint repro/unetrpp_msd_lung/constraints-build-py38.txt
UNETRPP_TEST_UPSTREAM=/tmp/lung-unetrpp-upstream /tmp/lung-metrics-reference-env/bin/python \
  -m unittest discover -s repro/unetrpp_msd_lung -p test_repro.py -v
```

Python 3.8.20，**14 项全部通过**，3.235 秒。四组固定随机合成掩膜的 Dice、HD95 与 MedPy 0.4.0 对照到 12 位小数一致。旧 SimpleITK/MedPy 出现 NumPy deprecation warnings，不影响通过。

7. `uv pip compile repro/unetrpp_msd_lung/requirements-server-py38.txt --python-version 3.8 --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match --no-header --no-annotate -o /tmp/lung-cu113-resolved.txt`：52 个锁定依赖解析成功，包括 torch 1.11.0+cu113、torchvision 0.12.0+cu113。额外比较全部有效上游直接依赖与快照，无版本偏移。完整安装尚未执行。
8. `bash repro/unetrpp_msd_lung/setup_env.sh` 无参数：按预期输出 usage 并退出 2。所有 CLI 子命令 --help 退出 0；缺失数据目录的 check-data 返回 2 并明确报告 missing folder。
9. 官方 SharePoint 权重和预处理入口各执行 `curl -I -L --max-time 25 '<README 中对应 URL>'`，均 HTTP 200、text/html。只验证页面可访问，未下载资产、未验证模型或数据包。

## 合成验收覆盖

- 63 例成对原始图像/标签可读性、空间及前景检查，imagesTs 保留而不复制到派生训练任务。
- 缺病例、额外病例、重复划分、错顺序、空 GT、非二值 GT、损坏 NIfTI、origin 不一致及预测空间不一致的拒绝路径。
- 合成预处理 plans、63 个 NPZ/properties/GT 的审计，删除病例时失败。
- 物理 spacing 下单体素沿 z 移动，预期 HD95=3 mm；相同、单空、双空情况。
- 合成 13 例中 12 例完美预测、1 例空预测：平均 Dice=12/13、HD95 有效 12 例、空预测 1 例，CSV/JSON 正确导出。**这些是测试构造值，不是模型表现。**
- 运行钩子的单例选择和禁用后处理、最终 checkpoint 重新加载；假 trainer 用于该钩子测试，未冒充模型运行。
- 回退 plans 适配必须显式开启，原始 plans 保留且哈希改变；输出与输入目录重叠被拒绝。

## 仍需服务器验证

本地检测到 RTX 3060 Laptop GPU，但无现有 MSD 病例、作者权重及完整参考 torch 环境。本轮未下载大型医学数据/权重，未执行真实单例、实际预处理、真实 13 例推理或训练。

服务器必须依 README 验证完整环境安装和 CUDA 导入、作者资产的真实内容/哈希、原始 63 例及真实 plans、单例推理和 NIfTI 导出、官方后处理、13 例指标，以及完整训练/中断恢复/最终权重评估。数值 baseline 尚未获得信任结论，不填写论文匹配或偏离的实测判断。80.68% 保持论文参考值。

## Git 公开边界

本地最初无历史，首次发布没有继承旧提交。只显式暂存新代码、公开固定划分、依赖、示例配置及文档；排除用户原始方案、数据、权重、运行记录、环境和凭据。发布使用 `origin=https://github.com/m828/lung-ct.git`，推送前重查 refs；提交和推送之后执行 `git ls-remote origin refs/heads/main` 与本地完整 SHA 比较。发布结果及完整 SHA 在交付回复中报告，避免在提交内容中自引用其哈希。
