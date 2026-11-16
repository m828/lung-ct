# UNETR++ × MSD Task06_Lung

交付服务器可执行代码；本地验收范围见 [VALIDATION.md](VALIDATION.md)。论文 80.68% 只作参照，没有填入任何实测模型分数。

## 锁定协议

- [作者仓库](https://github.com/Amshaker/unetr_plus_plus/tree/dcba1c6e8179b77e2ec72b5f4daced8926259f01)，commit `dcba1c6e8179b77e2ec72b5f4daced8926259f01`。
- [作者 trainer](https://github.com/Amshaker/unetr_plus_plus/blob/dcba1c6e8179b77e2ec72b5f4daced8926259f01/unetr_pp/training/network_training/unetr_pp_trainer_lung.py) 的 do_split() 内覆盖赋值为准，使用 `fold_0`。63 例公开有标签病例分为训练 50 例、评估 13 例；官方 `imagesTs` 盲测影像保留在原始目录，不参与训练、预处理或指标计算。
- [author_split.json](author_split.json) 保留源码列表原顺序。SHA-256 使用 `json.dumps(split, sort_keys=True, separators=(',', ':')).encode('utf-8')`，应为 `9b56f95179aa9b64dacf31f9d582546a6d7c266aff7b48b0bffe2e1cfaa44138`。trainer 随后按 ID 排序，本入口核对运行时的真实列表与排序后的固定列表相同，并保存二者。
- 评估原序：lung_058、lung_025、lung_046、lung_070、lung_001、lung_062、lung_083、lung_081、lung_093、lung_044、lung_027、lung_048、lung_003。
- 封装调用作者两个 lung shell 脚本对应的 `unetr_pp/run/run_training.py 3d_fullres unetr_pp_trainer_lung 6 0`，评估增加 `-val`，恢复增加 `-c`。直接参数化环境变量，避免 shell 脚本中相对路径约束。upstream 必须为锁定提交且 tracked files 干净，源码逐文件对照 Git blob。

## 1. 获取交付及环境

服务器有 uv（本地用 uv 0.11.8 验证）；没有时按 [uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/) 安装。命令中 BASE 为独立工作目录，保证不会覆盖原始数据；GPU 参数为 CUDA_VISIBLE_DEVICES。

```bash
git clone https://github.com/m828/lung-ct.git /workspace/lung-ct
cd /workspace/lung-ct
# 需要复现确切交付时：git checkout --detach <交付 commit SHA>
source repro/unetrpp_msd_lung/paths.example.sh
mkdir -p "$BASE/assets" "$RUNS"
bash repro/unetrpp_msd_lung/setup_env.sh "$UPSTREAM" "$VENV"
export PY="$VENV/bin/python"
export CLI="$REPO/repro/unetrpp_msd_lung/run.py"
"$PY" "$CLI" split --upstream "$UPSTREAM" --output "$BASE/extracted_author_split.json"
"$PY" "$CLI" check-data --raw-data "$RAW" --output "$BASE/raw_audit.json"
```

参考环境为 Python 3.8、torch 1.11.0+cu113、CUDA runtime 11.3。服务器 NVIDIA 驱动须能运行该 wheel。setup_env.sh 不覆盖已有环境或 checkout；兼容处理和本地测试环境差异见 [COMPATIBILITY.md](COMPATIBILITY.md)。训练/评估开始前检查所有病例、GT 和预处理数据，单例也必须先通过完整 63 例清单检查。

## 2. 作者官方资产或原始数据回退

锁定提交 [README 的 Dataset/Evaluation 段落](https://github.com/Amshaker/unetr_plus_plus/blob/dcba1c6e8179b77e2ec72b5f4daced8926259f01/README.md) 给出的入口：

| 资产 | 官方下载入口 |
| --- | --- |
| Decathlon-Lung 权重 | [SharePoint 作者权重](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/ETAlc8WTjV1BhZx7zwFpA8UBS4og6upb1qX2UKkypMoTjw?e=KfzAiG) |
| Decathlon-Lung 预处理包 | [SharePoint 作者预处理数据](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/EWhU1T7c-mNKgkS2PQjFwP0B810LCiX3D2CvCES2pHDVSg?e=OqcIW3) |

本地 HEAD 请求均 HTTP 200 / text/html，尚未下载和验证包内容。通过官方页面下载，不把 HTML 当 checkpoint/压缩包；下载后在服务器记录归档 `sha256sum`，并将来源填入以下参数。

作者包优先：把解压后的 Task006_Lung **复制到** `$PP/Task006_Lung`（可用 reflink 节省存储），不要直接把归档解压目录当可写工作目录。运行时上游会创建 splits_final.pkl 和解压 .npy。

```bash
# 修改为下载后实际路径；先用 rg 查看包结构：
rg --files --hidden --no-ignore "$BASE/assets" | rg 'plans_3D.pkl$|model_final_checkpoint.model$'
export AUTHOR_TASK=/actual/extracted/path/Task006_Lung
mkdir -p "$PP"
cp -a --reflink=auto "$AUTHOR_TASK" "$PP/Task006_Lung"
# 把官方 model_final_checkpoint.model 放到 paths.example.sh 的 WEIGHTS 路径。
export PP_SOURCE='author official SharePoint package; archive SHA256=<实际哈希>'
"$PY" "$CLI" check-data --raw-data "$RAW" --preprocessed "$PP" --output "$BASE/data_audit.json"
```

要求：`$PP/Task006_Lung/unetr_pp_Plansv2.1_plans_3D.pkl`、plans 的 data_identifier 对应 stage 目录内 63 个 `.npz` 和 `.pkl`、`gt_segmentations` 内 63 个标签。预处理 CT/标签、properties 文件名及导出字段都会检查，GT 与原始 labelsTr 比较空间和逐体素一致性。只对可信作者/自生成 pickle 运行。

若官方包不可用，改用独立的回退目录运行以下命令，然后执行后续步骤：

```bash
export PP="$BASE/preprocessed_from_raw"
"$PY" "$CLI" preprocess --upstream "$UPSTREAM" --raw-data "$RAW" \
  --work "$BASE/raw_preprocessing" --preprocessed "$PP" --threads 4 --adapt-fullres-patch
export PP_SOURCE="$BASE/raw_preprocessing/preprocessing_provenance.json"
"$PY" "$CLI" check-data --raw-data "$RAW" --preprocessed "$PP" --output "$BASE/data_audit_from_raw.json"
```

回退复制原始 63 例并调用上游 v21 planner/preprocessor，不触碰原始数据，不为 imagesTs 生成标签。预处理沿上游在 63 例上计算 dataset fingerprint/CT statistics 的做法；这不是训练侧独立拟合的新协议。若产生两个 stages，上游 trainer 只覆盖 stage 0，显式 `--adapt-fullres-patch` 允许将最后 stage 的 patch 元数据设为固定网络所需的 32×192×192。保存 planner 原始 plans、实际 plans 哈希及差异；不宣称与未拿到的作者包等价。作者 checkpoint 在回退预处理上的结果须标注此差异。

## 3. 作者最终权重复算：先单例，再 13 例

```bash
export WEIGHT_URI='https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/ETAlc8WTjV1BhZx7zwFpA8UBS4og6upb1qX2UKkypMoTjw?e=KfzAiG'
"$PY" "$CLI" eval --upstream "$UPSTREAM" --raw-data "$RAW" --preprocessed "$PP" \
  --weights "$WEIGHTS" --weight-source author --weight-source-uri "$WEIGHT_URI" \
  --preprocessing-source "$PP_SOURCE" --output "$RUNS/author_smoke" --gpu "$GPU" --one-case lung_058
"$PY" "$CLI" eval --upstream "$UPSTREAM" --raw-data "$RAW" --preprocessed "$PP" \
  --weights "$WEIGHTS" --weight-source author --weight-source-uri "$WEIGHT_URI" \
  --preprocessing-source "$PP_SOURCE" --output "$RUNS/author_full13" --gpu "$GPU"
```

输出目录须全新，失败后检查 console.log 再换目录重试，避免残留预测影响官方后处理。单例固定选择作者评估名单内病例，只验证数据与模型链路，关闭后处理规则选择，不作为 13 例结果比较。权重仅 symlink 到独立输出下官方期望路径，文件名必须为 `model_final_checkpoint.model`。完整评估默认滑窗、step=0.5、mirror、Gaussian、导出插值等沿上游/实际 plans，并保留官方 validation_args.json。

## 4. 从头训练及最终权重评估

```bash
"$PY" "$CLI" train --upstream "$UPSTREAM" --raw-data "$RAW" --preprocessed "$PP" \
  --preprocessing-source "$PP_SOURCE" --output "$RUNS/retrained_fold0" --gpu "$GPU"
# 中断恢复：同样路径和预处理来源，增加 --resume；不能用于已完成的训练。
"$PY" "$CLI" train --upstream "$UPSTREAM" --raw-data "$RAW" --preprocessed "$PP" \
  --preprocessing-source "$PP_SOURCE" --output "$RUNS/retrained_fold0" --gpu "$GPU" --resume
```

正式训练采用 trainer 的 1000 epochs、SGD、initial_lr=0.01、momentum=0.99、Nesterov、poly LR 和 32×192×192 patch。batch size 取实际 fullres plans，不能把演示值当作者参数；每 epoch train/val batches、保存间隔等记录于 effective_configuration.json。上游默认每 50 epochs 保存、使用其 latest/best/final checkpoint 行为；不改预算应对显存不足。使用 tmux 或调度系统保持进程，长任务日志实时写到 console.log 及官方 training_log。意外断电可能留下 `.running`，确认原进程已退出后再删除该锁以恢复。

训练命令结束时封装先重载 `model_final_checkpoint.model`，再对同一 13 例执行官方验证和后处理、导出两套指标。也可在全新目录再次显式复算最终 checkpoint：

```bash
export TRAINED="$RUNS/retrained_fold0/unetr_pp/3d_fullres/Task006_Lung/unetr_pp_trainer_lung__unetr_pp_Plansv2.1/fold_0/model_final_checkpoint.model"
"$PY" "$CLI" eval --upstream "$UPSTREAM" --raw-data "$RAW" --preprocessed "$PP" \
  --weights "$TRAINED" --weight-source retrained --weight-source-uri "$RUNS/retrained_fold0/run.json" \
  --preprocessing-source "$PP_SOURCE" --output "$RUNS/retrained_final13" --gpu "$GPU"
```

## 5. 结果、计分及运行记录

每次运行在独立 output 下保存：run.json（来源、权重哈希、upstream commit、状态和起止时间）、raw_audit.json、preprocessed_audit.json（实际完整 plans 和逐文件哈希）、environment.txt、hardware.json、effective_configuration.json、actual_trainer_split.json、inference_cases.json、evaluated_checkpoint.json、console.log。

官方模型目录为 `unetr_pp/3d_fullres/Task006_Lung/unetr_pp_trainer_lung__unetr_pp_Plansv2.1/fold_0/`；保留 `validation_raw/summary.json`、`validation_raw_postprocessed/summary.json` 和 `postprocessing.json`，不覆盖官方指标定义。额外指标在 output 的 `metrics/validation_raw` 和 `metrics/validation_raw_postprocessed` 内，分别有 per_case.csv、metrics.json。source 区分 author/retrained。

- 前景为标签 1；Dice 按病例算术平均。`delta_from_paper_percentage_points = 100 × mean_dice - 80.68`，带符号的百分点差，不是相对百分比。
- HD95 使用原始 CT 物理空间的毫米单位，SimpleITK xyz spacing 反转为 NumPy zyx。两方向表面距离合并取 95 百分位，connectivity=1，等同 MedPy hd95 的非空情形。无重采样、无隐式对齐；空间不匹配报错。
- 两者均空：Dice=1，HD95=null；仅一者为空：Dice=0，HD95=null。HD95 均值仅纳入两者非空病例，必须同时报告 hd95_valid_count 和 empty_prediction_count，避免以排除漏分的均值掩盖失败。真实原始 GT 检查要求全部非空。
- **官方后处理在这同一批 13 例的标签上选择 connected-component 规则**，是作者协议内的选择结果，不能解释为独立测试集上冻结后处理的表现。inference_cases.json 和 metrics.json 记录选规则的病例，具体规则见官方 postprocessing.json。单例不拟合规则。
- 官方 JSON 可能以 NaN 表示未定义指标；补充导出以 null 记录本协议无定义的 HD95，保留官方 JSON 原样。

已有独立预测目录可重新导出固定 13 例（严格拒绝多例/缺例）：

```bash
"$PY" "$CLI" metrics --predictions /actual/validation_raw --labels "$RAW/labelsTr" \
  --output "$RUNS/author_metrics_export" --source author
# 若导出官方后处理结果，还传 --postprocessing-record <对应运行的 inference_cases.json>
```

## 6. 本地验收与服务器待验证项

```bash
uv venv --python 3.11 /tmp/lung-repro-test-env
uv pip install --python /tmp/lung-repro-test-env/bin/python -r repro/unetrpp_msd_lung/requirements-local-test.txt
python3 -m compileall -q repro/unetrpp_msd_lung
bash -n repro/unetrpp_msd_lung/setup_env.sh
UNETRPP_TEST_UPSTREAM="$UPSTREAM" /tmp/lung-repro-test-env/bin/python -m unittest discover \
  -s repro/unetrpp_msd_lung -p test_repro.py -v
```

合成数据仅检验计分和接口，不是医学性能证据。实际作者包与权重下载、完整环境安装、真实单例链路、13 例复算、GPU 显存和 1000 epochs 均须服务器验证，不能把 80.68% 当保证结果。所有生成数据、权重、日志及含服务器路径的记录留在 BASE，不自动暂存；发布汇总时人工审阅。
