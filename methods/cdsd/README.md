# CDSD-PM：UNETR++ 独立研究入口

本目录实现真实的 `UNETRPPCDSDTrainer(unetr_pp_trainer_lung)` 和服务器流程，独立于 `repro/unetrpp_msd_lung/` 原版复现。上游锁定 `dcba1c6e8179b77e2ec72b5f4daced8926259f01`。设计与实验解释见 [设计文档](../../docs/lung_ct_method_design.md)，真实本地验证见 [VALIDATION.md](VALIDATION.md)。本轮不包含 nnU-Net trainer。

G0 使用原版主训练迭代；G1 增加共享辅助分割/整 GT 召回项；G2 再加按组件尺寸变化的环带对比；G3 使用固定 2–5 mm 环带。四组主更新预算、源患者划分相同；G1/G2/G3 共用 frozen 目录、辅助 CT/GT/valid/强度视图。所有方法保持单尺度、无 EMA 和持久特征 Memory。

## 1. 仓库、环境和实验目录

```bash
# 已有仓库时用 fetch/checkout；全新服务器先 clone 到 /workspace/lung-ct。
git clone --branch research/cdsd-pm https://github.com/m828/lung-ct.git /workspace/lung-ct
cd /workspace/lung-ct
# 交付时可 git checkout --detach <本轮完整 SHA>
export EXP=/workspace/cdsd_pm_lung1
export UPSTREAM=/workspace/unetrpp_lung_reproduction/upstream
export MANIFEST=/workspace/lung_segmentation_data/Lung1/patients.json
export GPU=0
mkdir -p "$EXP"
# UPSTREAM 已存在时必须是干净的锁定版本；VENV 必须是新目录。
bash repro/unetrpp_msd_lung/setup_env.sh "$UPSTREAM" "$EXP/venv"
export PY="$EXP/venv/bin/python"
```

`MANIFEST` 改为服务器实际的患者清单路径。可以直接使用现有的参考 UNETR++ 环境，把 PY 设为该解释器；程序检查 torch 1.11.0，正式参考为 Python3.8/torch1.11+cu113。所有数据、患者清单、prepared、目录、权重、日志和指标留在 EXP 或已有数据目录，不放 Git。

## 2. 患者清单与源训练预处理

支持 JSON `{"cases":[...]}` 或 CSV，列为 `case_id,patient_id,split,image,label`。image/label 为配对的 CT/原发灶 NIfTI，JSON 相对路径相对于清单所在目录。只接受 scalar 3D CT、同物理空间的非空二值 primary GT。清单示意（**不是实际患者**）：

```json
{
  "schema_version": 1,
  "cases": [
    {"case_id":"source_001","patient_id":"patient_001","split":"train","image":"images/source_001.nii.gz","label":"labels/source_001.nii.gz"},
    {"case_id":"source_002","patient_id":"patient_002","split":"train","image":"images/source_002.nii.gz","label":"labels/source_002.nii.gz"},
    {"case_id":"source_003","patient_id":"patient_003","split":"val","image":"images/source_003.nii.gz","label":"labels/source_003.nii.gz"}
  ]
}
```

同患者不能跨 split；case ID、CT路径不得重复。`audit` 还检查解码 CT 内容完全重复；不同重采样的疑似患者重叠仍需人工核查。源划分应在训练前固定，本程序不根据目标成绩自动重划。原始轮廓须是 primary GTV，不能把所有 GTV/淋巴结直接合并。

```bash
"$PY" -m methods.cdsd.run audit --manifest "$MANIFEST" --output "$EXP/source_audit.json"
"$PY" -m methods.cdsd.run prepare --upstream "$UPSTREAM" \
  --manifest "$MANIFEST" --output "$EXP/prepared" --threads 4
```

`prepare` 创建新目录：仅 train 进入原版 DatasetAnalyzer、ExperimentPlanner3D_v21 和 CT statistics；val 通过同一个 GenericPreprocessor 的固定 train normalization/current_spacing 处理。test/target 不进入训练数组，后续 evaluate 沿固定 plans 推理。原数据复制至 EXP 内派生目录，原始文件不改。

研究 task 为 Task501_Lung1。lung 网络的输入固定 32×192×192，所选 stage 的 patch 元数据统一适配，原 planner plans 另存并记录差异；batch、spacing、统计量仍取实际源 plans，G0–G3 共用。这是研究源任务的计划，不冒充作者 MSD 资产。

`prepared/index.json` 记录实际 split/plans、原 CT/GT、NPZ/properties 的 SHA 和 native/prepared LPS 几何。后续训练/挖掘核对这些 hash；原文件改变须明确重做准备，不能继续旧目录。source manifest、train/val 的 NPZ 和 gt_segmentations 都只在实验目录。

## 3. 一份共同 warm-up

```bash
"$PY" -m methods.cdsd.run warmup --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
  --config configs/cdsd_pm.json --seed 42 --epochs 200 \
  --output "$EXP/seed42/warmup" --gpu "$GPU"
export WARM="$EXP/seed42/warmup/fold_0/model_warmup.model"
```

仍使用总计 1000 epochs、每 epoch 250 个主训练更新的 LR schedule；200 epochs 后在完整 epoch 边界保存 model_warmup/model_latest 并返回 `warmup_completed`，不会生成假的 final，也不会删除 latest。warm-up 为 G0 原迭代，无辅助 head/采样开销。same seed 四组从这同一个模型、optimizer、RNG 边界分叉。

恢复中断的 warm-up：保留相同参数、output，并增加 `--resume "$EXP/seed42/warmup/fold_0/model_latest.model"`。已达到所请求边界的 checkpoint 会被拒绝再次训练，避免多跑一 epoch。真实多进程增强 worker 的逐 batch 状态不由上游保存；共同分叉会同样重启主流，不能承诺与不中断训练位级一致。

## 4. 仅源训练病例的挖掘和冻结配对

```bash
"$PY" -m methods.cdsd.run mine --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
  --checkpoint "$WARM" --output "$EXP/seed42/mining" --gpu "$GPU"
export CAT="$EXP/seed42/mining/frozen/catalog.json"
```

入口验证 checkpoint 是同 split/plans/index 的准确共同 G0 warm-up、没有投影头，之后才预测训练病例。用原版滑窗与官方导出返回原始物理空间；官方概率缓存为 float16，目录记录其精度。FP 必须无 GT 交集、距任意 GT voxel 中心 >5 mm、至少2个native voxel、同 scan/同患者，且与 GT 体积比0.5–2。

c 用源训练 GT/安全 FP 的 bbox 物理尺寸标定。**先检查 G2/G3 共同有效性**：各组件的 backbone patch 必须容下 max(5,rG,rC) 的共同支持，两组 ring 都有效；随后只用冻结 **core-only decoder2 均值特征余弦＋0.25×FP平均前景概率** 排序，分数同分按 FP ID 升序。没有任何按 G2/G3 单独重排。

目录记录支持失效原因、配对 ID/crops、split/plans/warm-up hash、mask hash及原图映射；两遍逐病例处理，避免所有源 CT 同时驻 RAM。无有效 pair 时保留 GT-only 双视图回退；若 GT 也不能完整进 patch，辅助项为可微零。检查 num_pairs、失效原因和小病灶 keep 覆盖，不把零配对的运行解释为组件方法已得到检验。正式性能训练前仍需完成设计文档的错误负担和标注可靠性审计。

## 5. G0–G3 分叉训练与恢复

```bash
for GROUP in G0 G1 G2 G3; do
  "$PY" -m methods.cdsd.run train --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
    --config configs/cdsd_pm.json --seed 42 --group "$GROUP" --warmup "$WARM" \
    --catalog "$CAT" --output "$EXP/seed42/$GROUP" --gpu "$GPU"
done
```

每组完成余下800 epochs，而非再加1000。G0不读取 catalog/不建 head，G1–G3共用辅助序列和强度 RNG；主 batch 沿原 moreDA。辅助损失与主损失合并，仅一次 backward/optimizer step，原 SGD、initial_lr=.01、clip12。投影头在同参数组，沿原 poly LR；FP32 沿作者入口行为。

```bash
# 示例：恢复 G3。保留相同 seed/config/warmup/catalog/output。
"$PY" -m methods.cdsd.run train --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
  --config configs/cdsd_pm.json --seed 42 --group G3 --warmup "$WARM" --catalog "$CAT" \
  --output "$EXP/seed42/G3" --resume "$EXP/seed42/G3/fold_0/model_latest.model" --gpu "$GPU"
```

checkpoint `.model` 原子嵌入 `cdsd_research`：variant、phase、split/plans/config/catalog来源、global/successful steps、辅助计数、独立 RNG/provider 状态、投影头；optimizer 同文件保存。`.research.json` 是哈希审计索引。恢复先按阶段重建参数组，再载入 optimizer/head。catalog/split/plans 改变会拒绝恢复。异常退出可能留下 `.running`，确认原进程已经退出后才移除该锁。

默认原版每50 epochs保存；研究边界额外保存latest。不要把最终权重、最佳权重和中间权重混用。日志实时在各 run 的 console.log，另有实际 configuration/plans/effective 参数与 fold_0/auxiliary_iterations.jsonl。每个 epoch 原 val batch 仍按同 source-val 评估；整套 val Dice 通过下一节显式评估最终 checkpoint。

正式运行前可先做服务器小规模链路测试：用**单独输出目录** warmup `--epochs 1`，重新 mine 该 checkpoint，四组 train 增加 `--stop-after-epochs 2`。它保持原1000-epoch LR/辅助ramp，只跑到绝对epoch2，检查路径/显存/恢复；不是收敛或算法增益证据。20 epochs等短程也只支持源验证诊断，目标外测等配置冻结后再运行。

## 6. 最终评估与纯骨干导出

```bash
for GROUP in G0 G1 G2 G3; do
  "$PY" -m methods.cdsd.run evaluate --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
    --checkpoint "$EXP/seed42/$GROUP/fold_0/model_final_checkpoint.model" \
    --manifest "$MANIFEST" --split val --output "$EXP/seed42/${GROUP}_val" --gpu "$GPU"
done
```

evaluate 使用原版基类分割网络、固定源 plans、原滑窗/镜像/Gaussian/导出，完全不载辅助 head/catalog。输出原空间 predictions 和逐例 metrics.json（Dice、HD95、有效HD例数、空预测）。不在 val/target 上选后处理。GT非空/预测空时Dice0、HD95null；双空Dice1、HD95null；HD均值只含有效例并报告分母。

冻结后可对另一个 JSON/CSV manifest 用 `--split target` 评估 MSD 或后续外部队列。patient_id 必须能与源manifest统一去重，目标数据不进入源prepare/mine；记录已经使用MSD的历史，不把已暴露benchmark称首次盲测。本轮评估入口不自动做不同匿名namespace的影像近似去重，这项审计由数据manifest阶段完成。

```bash
export PURE="$EXP/export/unetr_pp/3d_fullres/Task501_Lung1/unetr_pp_trainer_lung__unetr_pp_Plansv2.1"
"$PY" -m methods.cdsd.run export --upstream "$UPSTREAM" --prepared "$EXP/prepared" \
  --checkpoint "$EXP/seed42/G3/fold_0/model_final_checkpoint.model" \
  --output "$PURE/fold_0/model_final_checkpoint.model"
```

导出包含纯 backbone 权重、原类 metadata 和 plans.pkl；移除 projection/方法状态及含 head 的 optimizer。输出必须以 fold_0/model_final_checkpoint.model 结尾。研究 evaluate 可直接用该权重，输入输出不变；在同一服务器也可按原版 predict_simple/predict_from_folder 入口部署。跨机器移动后需要重新核对 metadata/plans 路径，不能假设旧绝对路径仍有效。CPU已验证导出权重/metadata与预测等价，真实原架构的官方恢复和单例链路仍须服务器验收。

## 7. 本地 CPU 验收命令

本地真实执行使用 Python3.8.20、torch1.11.0+cpu/torchvision0.12.0+cpu及作者直接依赖。可在独立CPU环境安装 `requirements-server-py38.txt` 的 CPU wheel 变体，CUDA训练环境不改。

```bash
UNETRPP_TEST_UPSTREAM="$UPSTREAM" PYTHONPATH="$PWD:$UPSTREAM" \
  "$PY" -m unittest discover -s tests -p 'test_cdsd_*.py' -v
python3 -m compileall -q methods tests
"$PY" -m methods.cdsd.run --help
```

测试不启动GPU：几何/组件、共享catalog、等价损失/梯度、真实上游trainer注入Tiny网络、真实epoch循环、checkpoint恢复/导出、以及实际上游source-only预处理的合成CT测试。运行结果与仍需服务器核实的项目见 VALIDATION.md。
