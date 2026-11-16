# 肺癌原发灶 CT 三维分割：CDSD 最小方法设计与实现交接

版本：2026-11-16；设计基点：`m828/lung-ct@2c56e915de513ca5e36ed364c86bdbf069385b42`。本版在 research/cdsd-pm 上实现独立 UNETR++ 训练链路，并完成本地 CPU 验收；完整 GPU 训练仍由服务器执行。公开原版复现目录不变。

## 1. 选定方法与单一主张

**主方法选定 CDSD-PM：在体积相近的原发灶与错误假阳性组件之间，用固定毫米环带的 core/ring 支持构造对比监督。** 推理仍输入整套 CT，通过原骨干滑窗输出原发灶掩膜，不增加器官模型、候选检测器或后处理模块。

最有辨识度的一项机制是**控制组件大小与周围组织的物理支持后，再学习病灶–假阳性的区分**。把它具体化为“物理体积 caliper 配对＋固定毫米 core/ring 描述”，而不是把“组件、InfoNCE、双视图、EMA、Memory”分别包装成创新。首轮使用一个全分辨率 decoder 特征层、一个小投影头、同组件的两个强度视图；关闭双尺度、EMA 和持久特征 Memory。组件坐标库只来自源训练病例，特征每次在线重算。

**可证伪假设 H1**：在骨干、患者划分、输入、更新次数及辅助负样本预算相同的条件下，该物理支持控制比普通困难负组件训练提高外部病例级 Dice、降低远距假阳性负担，并保留小原发灶召回。最关键的比较不是“有模块对原骨干”，而是“物理支持对同组件、同前向预算的普通支持对照”。

这里的“物理对齐”指支持域、采样点与毫米单位有明确对应，**不指不同网络层拥有相同的解剖感受野**。此外，固定 spacing 下把 voxel 换算成 mm 本身没有新增信息：正确使用 spacing 加权的 voxel 实现应与 mm 实现等价。本设计的可检验增量来自支持域和配对规则，而非单位改名。

| 候选 | 机制与可实施性 | 本轮决定 |
| --- | --- | --- |
| CDSD 最小版本 | 错误组件是明确训练对象；可在现有 CT/原发灶标签上构造监督；无需采集层厚；可用等预算对照检验物理支持 | **选为主方法**。下一轮先核查源训练侧远距 FP 是否足够；该前提目前没有实测证据 |
| 物理轴向退化＋边界可辨识性监督 | 适合少层病灶/漏分主导的错误；但真实层厚/PSF 常缺失，可辨识性代理需要额外验证，且两骨干已有低分辨率增强 | 保留为有触发条件的备选，不与主方法首轮叠加 |

## 2. 材料审计与旧 CDSD 的复用边界

### 2.1 已读、已查与尚未拿到的材料

已读取根目录 `lung_ct_public_reproduction_plan.md`、`repro/unetrpp_msd_lung/README.md`，并核对当前 Git HEAD。用户告知的服务器状态作为外部输入记录：原版 UNETR++ 正在从公开原始 MSD 重新预处理的数据上按作者 50/13 划分训练 1000 epochs；本地没有查询服务器进程或结果。论文 80.68% 保持复现参照，不作为本方法目标分数或实测值。

本地不存在 `/workspace/lung_segmentation_baselines/`，在项目、`/home/mmy` 及可访问的用户文档目录内未找到 `reports/stage6/`、`STAGE7_FINAL_DECISION.md`、`models/cdsd/`、`nnunet_trainer_cdsd.py` 或对应文献矩阵。**因此没有声称已审阅旧实现、已核实旧 L_scale/L_keep，或已有真实错误分布。** 以下旧项目描述仅来自本轮用户提供的信息。

| 旧 CDSD 项目项 | 当前证据 | 下一轮必须核对的内容 | 可复用结论 |
| --- | --- | --- | --- |
| 整套训练 CT 挖错误连通组件 | 用户已确认有此设计，无真实病例结果 | 预测来源、阈值、checkpoint、原始/预处理坐标、是否误用验证病例 | 思路可复用；旧组件清单不能直接导入新划分 |
| 两 decoder 尺度的组件原型 | 用户已确认 | 真正 feature 层、通道/stride、是否误把 logits 当特征、池化域和小组件消失规则 | 先核对再迁移；首轮主方法只取 fullres 特征 |
| 物理体积＋特征相似困难负匹配 | 用户已确认 | 体积在原图还是增广网格计算、单位、体积 caliper、特征是否 detach、负样本配额 | 匹配规则可对照复用；不认定旧实现坐标正确 |
| 增强前后坐标 | 无旧源码 | crop bbox、padding、transpose、缩放/旋转/mirror 是否使用同一采样网格；是否错误沿用病例级 properties | 旧映射未经核实，不能直接复用 |
| EMA / Memory 写回 | 无旧源码 | 在 forward/backward/成功 optimizer step 的哪个时点更新；AMP skip、worker/DDP、网络重置和恢复如何处理 | 首轮关闭二者，消除失配来源 |
| L_scale | 无旧源码 | 是否使用两层实际 decoder feature 的投影；还是使用 logits/概率或过期 Memory；梯度流向 | 不复用一个名称来推定数学含义 |
| L_keep | 用户特别提出 max-response 风险 | 是否仅约束 `max(p)`；单个高响应体素能否满足约束；是否按整个 GT 组件计分 | 本设计改为整个 GT 组件的均值前景交叉熵，见 §5.5 |
| PlainConvUNet 接口和 CPU/合成验证 | 用户已确认存在，报告未取得 | 旧网络版本、测试代码、期望值、实际执行日志 | 可复用测试思想；没有文件就不称“测试已迁移/已通过” |

现仓库中可直接复用的是公开划分验证、原始图像/掩膜物理空间检查、逐例 Dice/HD95、空预测规则和 provenance 记录框架。`repro/unetrpp_msd_lung/` 继续只服务原版复现；其固定任务号和 `do_split()` 不能直接拿来跑 Lung1。

### 2.2 下一轮最小错误审计：先证明有值得处理的负组件

仅在**源训练病例**上生成模型错误清单。最便宜的已有训练预测可作描述，但 in-sample 模型可能已经记住病例，不能以其 FP 很少直接否定泛化问题。最低可信补充：从源训练集预先按体积/原始 spacing 分层选 24 例，分成三个 8 例审计子折；每次模型训练排除该子折，允许复用来源可核实的训练侧 OOF checkpoint。若没有，最多各用 0.1T 更新得到短程 OOF 预测，成本另计；这些仍是训练侧研究病例，不是源验证或目标测试病例。

在原始物理空间、固定阈值 0.5、无后处理的整套 CT 预测上统计：

- 每例全部 FP 组件数、体积及远距 FP 数/体积；远距定义为与任意原发灶 GT 的最小支持域距离大于 5 mm，不使用质心距离代替。
- 远距 FP 体积占全部 FP 体积的比例；有远距 FP 的患者比例。用病例分层 bootstrap 给区间，记录小组件数量与体积两种口径，防止大量微小噪点支配判断。
- 完全漏分数、GT 物理体积、原始占据层数、轴向 spacing、边界 HD95；不要把少层直接等同小体积。
- 从源训练侧远距 FP 中抽查 20 个 CT/标签叠加图：确认不是错配、标签截断、第二原发或尚未标注的肿瘤。它们是“非本任务原发灶标签”的负样本，不是病理证实的正常组织。

预设继续条件（设计阈值，尚未测得）：至少 20% 审计病例有远距 FP，且其合计体积至少占全部 FP 体积的 20%；至少 20% 审计病例能形成同患者且体积合格的可审阅负组件配对；小病灶的 GT-only/配对 keep 覆盖率至少 80%。报告这些阈值附近的敏感性，不能看过目标结果后改门槛。短程 OOF 的数值只用于可行性，不能替代收敛模型的错误结论。

若远距 FP 负担很低、主要是少层病灶漏分，或可用负组件依赖不可靠标签，则暂停 CDSD 完整训练并按 §4 的轴向备选重新立项。**设计文档和接口工作可现在完成；没有真实 FP 统计不妨碍完成设计，但不能把 H1 的前提写成已被证实。**

## 3. 近邻文献、代码与创新边界

核对时间范围为 2021–2026；以下方法已有正式发表版本。数据来源的 2018/2019 文献是溯源依据，另列于 §10，不计作近五年算法贡献。ReCo 在此专指 *Regional Contrast*，不是 Retrieve and Co-segment 或文生图模型。

| 方法与正式状态 | 训练单元、正负信息 | 坐标与尺度 | 损失/梯度 | 推理成本与跨域证据 |
| --- | --- | --- | --- | --- |
| **CoLab**, TMI 2023，DOI [10.1109/TMI.2023.3242838](https://doi.org/10.1109/TMI.2023.3242838) | 自动把背景拆为上下文子类；不是错误组件的 InfoNCE 配对 | 距离约束在预处理体素格计算；可深监督，不是双 decoder 组件对比 | task generator 双层元梯度＋分割监督 | 推理不跑 generator，但扩展类别 head；多任务独立训练/测试不等于冻结肺模型外测。[作者全文](https://arxiv.org/pdf/2212.08423) |
| **ReCo**, ICLR 2022，[官方项目](https://shikun.io/projects/regional-contrast) | 难像素 query、类均值正 key、按类别相似性抽负像素 | 单 representation 网格；无 CT affine/mm 组件支持 | contrastive CE，仅 query 路径梯度；监督版本不要求 EMA/持久 Memory | 训练 representation head 可移除；Cityscapes/VOC/SUN RGB-D 不是肺 CT 跨来源证据。[作者全文](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/dyson-robotics-lab/ShikunLiu_etal_iclr2022.pdf) |
| **BackSplit**, CVPR 2026，[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Saluja_BackSplit_The_Importance_of_Sub-dividing_the_Background_in_Biomedical_Lesion_CVPR_2026_paper.html) | 用语义器官/组织辅助标签拆背景；不是按 FP 组件聚类 | 原生骨干/深监督；无本设计的体积 caliper 和同 mm 环带匹配 | 主要为多类 Dice＋CE；辅助 mask 可来自外部模型 | 多类输出有少量通道开销；已含 NSCLC-Radiomics、ResEnc-M，主要组内五折，不是 Lung1→MSD 的冻结外测 |
| **nnU-Net**, Nature Methods 2021，DOI [10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z) | 前景/背景裁块与原分割标签；已有低分辨率模拟 | 随机下采样再上采样；不是逐例真实层厚建模 | 原分割损失，无专门的边界可辨识代理监督 | 增强在训练期；通用多任务成绩不替代本任务成对跨域验证 |
| **CROWn**, CVPR 2026，[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Huang_CROWn_A_Unified_Framework_for_Anti-Aliased_Downsampling_and_Phase-Calibrated_Fusion_CVPR_2026_paper.html) | 3D 前景/背景 patch，非错误组件 | 抗混叠 μPCAD 与相位融合 OCF；多尺度结构，代码不输入 spacing | DiceCE；不是本设计的可辨识性监督 | 模块保留在推理；15 数据集基准不等于冻结源→目标的独立外测 |

实际代码核对记录：

- CoLab：[`ZerojumpLine/CoLab@6eb3f51834a50767ae95e94a12cd090af4134811`](https://github.com/ZerojumpLine/CoLab/tree/6eb3f51834a50767ae95e94a12cd090af4134811)，`common.py`、`sampling.py`、`utilities.py` 及自定义 spatial transforms。`one_hot2dist(..., resolution=None)` 使用体素单位；其自定义 Spatial/Mirror **确实同步变换 distmap**，不能误报漏变换。它不等于增强后重新校准原始毫米距离。
- ReCo：[`lorenmt/reco@71c1b7324fd36049c6657b122ba3fef373877b72/module_list.py`](https://github.com/lorenmt/reco/blob/71c1b7324fd36049c6657b122ba3fef373877b72/module_list.py)，核对 `compute_reco_loss`、监督/半监督训练入口。keys 在 no_grad 路径形成；其半监督 EMA teacher 不能误写成监督版必需组件。
- BackSplit：[作者项目](https://rachitsaluja.github.io/backsplit/) 指向的 [GitHub 仓库](https://github.com/rachitsaluja/BackSplit) 在本次只读检查的 HEAD `df663082d95551f1b5ed97baab3111a6fc916300` 为空树。可以比较正式论文机制，不能声称已审阅可复用 trainer。
- CROWn：[`IMOP-lab/CROWn@7ca4e3aa870ee6a102d686f8821f2a208c3405c9`](https://github.com/IMOP-lab/CROWn/tree/7ca4e3aa870ee6a102d686f8821f2a208c3405c9)，核对模型与训练入口；新增抗混叠/融合层属于部署结构。

**与最接近先例的差异**：相对 ReCo，本设计把监督对象从类别像素改为训练侧真实错误组件，用体积 caliper 和固定毫米环带支持控制病灶与易混背景的比较；相对 CoLab/BackSplit，不产生背景语义子类，不引入器官辅助标签，不扩展部署类别空间。真正要证明的是这项支持控制在同样困难负样本预算之上的增量。有限近邻检索没有发现等同规则，不据此宣称全领域“首次”。

## 4. 轴向备选：定义足够清楚，但本轮不选为主线

只有源训练侧错误审计表明原生少层病灶、漏分或轴向边界不稳定占主导，才启动此分支。nnU-Net 与 UNETR++ 均已有概率 0.25、scale/zoom 0.5–1 的低分辨率模拟；增加一次 downsample–upsample 不构成独立贡献。

### 4.1 元数据与可运行范围

NIfTI affine/pixdim 给出网格间距和方向，不给出真实采集层厚、slice sensitivity profile 或重建核。若有 DICOM，额外记录 PixelSpacing、ImagePositionPatient、ImageOrientationPatient、SliceThickness、SpacingBetweenSlices、ConvolutionKernel、重建方式及来源状态。沿 IOP 法向投影相邻 IPP 的差得到层中心间距；SliceThickness 是名义层厚，两者不能互换。[DICOM 官方定义](https://dicom.nema.org/medical/dicom/2023d/output/chtml/part03/sect_C.7.6.2.html)

仅有 NIfTI 仍可做**毫米参数已知的合成轴向退化**，但必须标注真实 acquisition thickness/PSF 未知。先确定原采样平面法向，在空间增强之前构造

\[
\tilde x=\mathcal U_s\mathcal S_h(K_\sigma *_n x),
\]

其中沿法向 \(n\) 卷积、以 \(h\) mm 间距采样，再重建回同一坐标网格；\(h,\sigma\) 从源训练侧预先冻结的范围抽取，不拟合目标 spacing 分布。斜位扫描不能直接沿增强后 tensor 第零轴操作。

### 4.2 相比同样退化增加什么监督

可选最小附加信号：在 GT 边界两侧同毫米邻域计算影像对比信噪代理

\[
c_x(b)=\frac{|\mu_{\rm in}(b)-\mu_{\rm out}(b)|}{\sqrt{\sigma^2_{\rm in}(b)+\sigma^2_{\rm out}(b)+\epsilon}},\qquad
v(b)=\operatorname{clip}\left(\frac{c_{\tilde x}(b)}{c_x(b)+\epsilon},0,1\right).
\]

仅保留原图对比足够且邻域有效的边界点，用训练期 head 预测该代理，并对 \(v\) 高的边界施加更强的干净/退化预测一致性；原始硬分割监督始终保留。该代理不是放射科医师可辨识真值；噪声、复杂组织和标签误差会使它失效，不能用仅由 GT 形态生成的软边界冒充图像可辨识性。

第一对照必须是“相同 \(K_\sigma,h\)、相同双视图前向、相同更新预算，仅原分割损失”，再比较新增代理监督。CROWn 已明确处理抗混叠与相位问题，并把迁移/边界不确定性列作未来方向；本备选的差异应落在可测训练信号和推理不变，而不是泛称“首次考虑 CT 分辨率”。当前无真实错误证据支持优先切换到此方向。

## 5. CDSD-PM 完整数学定义

### 5.1 输入、基线更新与冻结的挖掘器

源训练数据为 \(\mathcal D_{tr}=\{(x_i,y_i,A_i)\}\)，\(x_i\) 是整套 CT，\(y_i\in\{0,1\}\) 是完整原发灶标签，\(A_i\) 把原始 voxel 中心映射到病人 LPS 毫米坐标。源验证集合 \(\mathcal D_{val}\) 只做开发评估；目标集合 \(\mathcal D_{te}\) 不参与 plans/归一化拟合、训练、挖掘、Memory 或超参数选择。

骨干输出 \(p_\theta(x)\)，主训练 batch 的形状为 \([B,1,Z,Y,X]\)，原有分割与 deep-supervision 损失记为 \(L_{base}\)。UNETR++ 固定 patch 为 \(32\times192\times192\)，nnU-Net 按源训练 plans；两者不能为了辅助分支隐式统一体素 patch 或 spacing。

设正式更新预算 \(T=1000\times250=250000\)（如下一轮源任务 trainer 的实际值不同，先冻结实际值，所有成对组共同使用）。前 \(T_w=0.2T\) 个更新严格原版 warm-up，保存成功更新后的共同 checkpoint \(\theta_{T_w}\)。同 seed 的对照从**同一 warm-up checkpoint、optimizer、调度器和 RNG 状态**分叉，各自完成剩余 \(T-T_w\)，不额外续训 1000 epochs。原版复现的服务器 MSD 训练保持独立，不把其权重用于 Lung1→MSD。

首轮只在 \(\theta_{T_w}\) 上对 \(\mathcal D_{tr}\) 做一次整套 CT 滑窗预测并建立不可变组件目录。训练中不刷新目录，不储存跨 step 特征原型；在线重新计算当前 \(\theta\) 的组件特征。目录会逐渐变容易，这是一项需记录的机制诊断，不以引入 EMA/动态 Memory 掩盖无有效监督的事实。

### 5.2 整套预测、正负判定与困难负匹配

将 \(p_{\theta_{T_w}}>0.5\) 的原始空间预测分为 26 连通组件 \(C_j\)，GT 也分为原发灶组件 \(G_k\)。分解用于构造训练目标，不将任意 GT 断片自动解释为多个临床原发灶；标签完整性审计先于组件挖掘。 本文的 d 明确定义为原始前景 voxel **中心点集合**间的最小欧氏毫米距离（对单点同理），不是组件质心距离，也不冒充连续体素盒表面距离；原始规则网格且 direction 正交时可用 EDT 的 sampling=spacing 实现。guard、ring、指标与 phantom 共用该离散约定。

- **正样本**取 \(G_k\) 本身，不要求模型已预测对，也不要求存在 TP。这样完全漏分的原发灶不会从正训练信号中消失。
- **安全负组件**必须满足 \(C_j\cap y_i=\varnothing\)，且与所有 GT 支持域的物理距离 \(d(C_j,y_i)>r_g=5\,mm\)，没有落入预先标记的可疑/不完整标注区域。至少 2 个原始 voxel；单 voxel FP 单独计数，首轮不作为对比负样本。
- 与 GT 接触或位于 5 mm guard 内的预测组件不拆成负片段，全部不用于该辅助项。它们仍受普通分割损失训练。不能因某个组件只有小部分与 GT 重叠，就把其余部分当可靠负类。
- 体积 \(V(A)=\sum_{v\in A}|\det A_{i,3\times3}|\) 以原始 mm³ 计算，不用增强后 voxel 数。若源图存在非均匀切片位置，必须先建立可核实的规则网格和体积约定，不强套单个 affine。

对病灶 \(G\) 的可选负集合为

\[
\mathcal N(G)=\{C:\ C\text{ 是同患者的源训练安全负组件},\quad |\log[V(C)/V(G)]|\le\log2\}.
\]

在可行的物理窗口内，先检查 G2/G3 的共同有效性，再按冻结模型的 **core-only** decoder 均值特征 \(\bar f^c_{T_w}\) 和组件置信度排序：

\[
H(G,C)=\cos(\bar f^c_{T_w}(G),\bar f^c_{T_w}(C))+0.25\,\operatorname{mean}_{v\in C}p_{\theta_{T_w}}(v).
\]

\(\bar f^c_{T_w}\) 只对原始组件 core 点采样冻结的 decoder2 特征并求均值，**不读取任何环带，不使用随机投影头**。先用 G2/G3 同一共同支持规则过滤全部候选，再以该共同分数降序、稳定 FP component ID 升序破同分，冻结同患者每个 GT 的一个配对。G1/G2/G3 共用该目录，不能按各自环带重新排序。**主方法只允许同患者的远距 FP 配对**；无同患者体积合格负组件时不跨患者补齐，转入 GT-only 回退。这样患者/扫描风格身份不能直接充当正负标签。跨患者配对只作为后续单列扩展，必须额外验证患者身份捷径，不能悄悄合并主结果。

默认每次辅助更新一个病灶、一个负组件，即 \(K=1\)。同分按 case/component ID 排序，病灶 GT-only 清单也来自源 train，配额与随机 seed 冻结。若没有体积合格、窗口有效的困难负样本，不放宽到源验证/目标病例，不把近边界背景自动补成负类；该次 L_disc 为可微零，仍按 §5.5 的 GT-only 回退训练可完整覆盖的病灶。目录至少记录：源 split hash、训练病例 ID、组件 ID、原图 mask 路径/hash、LPS centroid、体积、最小 GT 距离、选中配对、置信度、snapshot/plans/geometry hash。临时用于排名的 feature 向量生成目录后丢弃。

### 5.3 物理坐标与单独辅助视图

**不从原版已增强的主 batch 中反推物理位置。** 原版主分割 pipeline 保持；辅助分支自行从规范预处理 CT 中提取有完整几何记录的 patch，首轮只施加强度变换，不做旋转、缩放、mirror、弹性或低分辨率增强。

原始 ITK 的 xyz 点满足

\[
\xi=o+D\operatorname{diag}(s_{xyz})J n_{zyx},
\]

其中 \(J\) 是 zyx→xyz 轴顺序转换，\(D\) 是 direction。若读 NIfTI RAS，先显式转 LPS，不能混用两套世界坐标。

对已核对的 UNETR++ “crop→transpose→resample”路径，设 crop 起点 \(b\) 为原图 zyx index，\(P\) 为 transpose，转置后 crop shape 为 \(m\)，实际 resampled shape 为 \(N\)。中心对齐 resampler 的连续映射为

\[
n(u)=b+P^{-1}\left[\operatorname{diag}(m/N)(u+\tfrac12\mathbf1)-\tfrac12\mathbf1\right],\qquad
\Phi_{pre}(u)=o+D\operatorname{diag}(s)J n(u).
\]

这使用实际 shape ratio，而非简单乘 plans 的 nominal target spacing；否则会遗漏 round(new_shape) 与半 voxel 偏移。UNETR++ separate-z 的 `map_coordinates` 已明确使用此中心式，其他 resize 分支必须在下一轮用对应库版本的 ramp/phantom 确认；不支持的 resampler/reader 直接报错，不悄悄近似。

nnU-Net v2 为“transpose→crop→normalize→resample”，其 native index 写为

\[
n(u)=P^{-1}\left[b_{tr}+\operatorname{diag}(m/N)(u+\tfrac12\mathbf1)-\tfrac12\mathbf1\right].
\]

该式只用于 center-aligned resampler；实际配置若使用其他中心约定，必须实现相应适配。两骨干的 crop 起点所属坐标系不同，不共用一个未区分顺序的 bbox 公式。

辅助 crop 的含 padding 起点为 \(t\)，其 fullres feature 索引 \(a\) 对应 \(u=a+t\)。padding 以独立 valid mask 排除，负起点合法但不能把 edge-padding 组织当真实背景。给定毫米点 \(\xi\)，先求 \(a=\Phi_{aux}^{-1}(\xi)\)，再传给 `grid_sample`：`align_corners=False` 时每轴 \(g_j=2(a_j+0.5)/N_j-1\)，grid 最后维顺序为 x,y,z，tensor 为 z,y,x。

对每一对 \((G,C)\)，各自以物理质心为中心，取**共同边长**

\[
\ell=2\left[\max_{A\in\{G,C\}}\max_{\xi\in A}\|\xi-c_A\|_\infty+R_{pair}\right]
\]

的 LPS 轴向窗口 \(W_\ell(A)\)，其中 \(R_{pair}=\max(5\,mm,r_G,r_C)\)，\(r_A=\max(3\,mm,cb_A)\)。先在两组件周围分别检查该共同支持，再排序配对。用各病例自己的 affine 映射回准备好的 CT patch；不把不同物理大小的 CT 强行 resize 到相同 anatomy 尺寸。实际网络 patch 仍取骨干的固定体素 shape。若窗口不能容纳于其 FOV，或 GT core 不能完整覆盖，则跳过该对并记录体积/spacing 分层失效率；不截掉大病灶后假装完整，也不删除这些病例的主分割训练。

定义 core 与环带：

\[
\Omega_c(A)=A,\qquad
\Omega_r(A)=\{\xi\in W_\ell(A):2<d(\xi,A)\le5\,mm\}\setminus\operatorname{Dilate}_{2mm}(y).
\]

core 必须完整有效；环带至少 80% 位于真实影像有效域且非空。环带排除所有 GT，防止另一个病灶进入“背景上下文”。core/ring 两种支持不是两个 decoder 尺度。由于该窗口已包住 G2/G3 的最大邻域，当前描述并不积分窗口剩余区域，窗口只作 FOV/等覆盖有效性约束，**没有独立训练信号，也不单独声称其贡献**。主支持机制是固定毫米环带与组件尺寸归一化环带的区别。

### 5.4 当前特征、描述与组件判别损失

取 fullres decoder feature \(F_\theta\in\mathbb R^{B\times C_f\times Z\times Y\times X}\)。在原始组件/环带的物理 voxel 上对该 feature 作 trilinear sampling，并按物理体积积分：

\[
P_\Omega(F)=\frac{\sum_{v\in\Omega\cap valid}\Delta V_v F(\Phi_{aux}^{-1}(\xi_v))}{\sum_{v\in\Omega\cap valid}\Delta V_v},\quad
h(A)=[P_{\Omega_c}F;P_{\Omega_r}F;P_{\Omega_c}F-P_{\Omega_r}F],\quad
z(A)=\frac{P_\psi h(A)}{\|P_\psi h(A)\|_2+\epsilon}.
\]

训练可用独立 RNG 对 core/ring 各均匀抽至多 512 个 native voxel 中心估计该体积均值，小于上限时全部使用；规则网格同病例内 voxel 体积相同。CPU 几何验收用全点积分。该策略不会因粗 feature 上最近邻下采样让小组件 mask 消失，但插值仍不能恢复已丢失的图像信息。\(P_\psi\in\mathbb R^{32\times3C_f}\) 为无 bias 线性投影，UNETR++ \(C_f=16\) 时仅 1536 个训练参数。

一对病灶/FP 各产生 clean 和 intensity-perturbed 两视图，总共 4 个辅助 CT patch 前向。强度变换仅改变数据值，不改变坐标、GT、组件或 valid mask；初始范围为乘法 0.9–1.1、偏移 ±0.05 个标准化强度单位、Gaussian noise σ≤0.05，所有组一致。不得再次对已经 z-score 的数据使用未声明的 HU 窗宽。

令 \(a\in\{G,C\}\)，\(\bar a\) 为另一组件，\(v\in\{0,1\}\)。使用双向 stop-key 对比：

\[
L_{disc}=-\frac14\sum_{a,v}\log
\frac{\exp[\cos(z_a^v,\operatorname{sg}z_a^{1-v})/\tau]}
{\exp[\cos(z_a^v,\operatorname{sg}z_a^{1-v})/\tau]+\exp[\cos(z_a^v,\operatorname{sg}z_{\bar a}^{1-v})/\tau]},\qquad \tau=0.1.
\]

同一组件另一强度视图是正对，匹配的相反标签组件是负对；不同 FP 之间不强行聚成一个紧致“背景簇”，不同病灶也不互作负样本。`sg` 只停止本项 key 分支梯度；四个描述都轮流作为 query，因此都通过自己的 query 路径给当前 encoder/decoder/投影头梯度。组件抽取、ranking、原始 mask、affine 与采样点无梯度；对 `grid_sample` 的 feature 值保持梯度。

该实例正对可能只学到视图稳定性，故必须以同辅助输入的分割监督和物理支持消融检验其任务价值，不能仅凭 embedding 可视化支持跨域结论。

### 5.5 召回保护、总损失与无效样本

4 个辅助 patch 均带原始分割 GT，使用与骨干一致的 DiceCE/deep supervision 并取均值，记为 \(L_{aux-seg}\)。负组件 crop 中若包含其他 GT 位置，仍按真实 GT 训练，不能把整块 crop 全标为背景。

对完整覆盖的正 GT 组件，定义

\[
L_{keep}=\frac1{|\mathcal G_{valid}|}\sum_{G\in\mathcal G_{valid}}
\frac1{2|G|}\sum_{v=0}^1\sum_{u\in G}-\log[p_\theta^v(\Phi_{aux}^{-1}(\xi_u))+\epsilon].
\]

实现先在原始 GT 中心采样辅助最高分辨率 **logits**，再用稳定 log_softmax 求 foreground CE；上式 p 指该采样 logits 的 softmax，不对极小概率直接取 log。每个病灶等权，内部按整个组件取均值；一个高响应 voxel 只能改善 \(1/|G|\) 的项，不能像 `max(p)` 那样掩盖其余全部漏分。它是明确的前景重加权，不作为独立创新，也不从数学上保证阈值后召回不降；是否保护小病灶必须实测。

默认每 \(q=4\) 个主更新触发一次辅助更新，权重在 warm-up 后的 0.1T 内线性升至固定值：

\[
L=L_{base}+\mathbf1_{aux}\,\alpha(t)\,[0.25L_{aux-seg}+0.1L_{disc}+0.1L_{keep}],
\quad \alpha(t)=\operatorname{clip}\left(\frac{t-T_w}{0.1T},0,1\right).
\]

常数是**待源域短程验证的起始设计值**，不是旧代码参数或已调优配置。首轮最多在源验证比较 λ_disc∈{0.05,0.1,0.2}，其他值冻结；禁止看目标成绩选择。G1/G2/G3 共用相同 keep/aux-seg 权重及 schedule。

没有有效困难负对或有效环带时，L_disc 取 `logits_hi.sum() * 0.0`（`logits_hi = main_logits[0] if isinstance(main_logits, (list, tuple)) else main_logits`），**转入 GT-only 回退**：同一触发节奏提取一例可完整覆盖的 GT clean/强度双视图，计算两视图平均的 aux-seg 和 keep，不计算对比项。此时只有 2 个辅助 patch 前向，G1/G2/G3 共用同样回退病例和预算。GT-only 不要求 ring 有效，不让负样本 caliper 的稀缺关闭小病灶保护。

若 GT 本身也不能完整落入固定 patch，则整条辅助项为可微零，主损失继续；不把裁掉的 GT 当完整病灶。keep 仍不能覆盖所有过大/异常标签，按体积分层报告 paired/GT-only/无保护比例，不能把配置“开 keep”写成所有病灶都被额外保护。记录每种失效原因与分母；禁止借用验证/目标病例补数。

### 5.6 双尺度、EMA 与 Memory 的首轮开关及后续定义

| 项 | 首轮 | 理由与以后可单独验证的定义 |
| --- | --- | --- |
| 物理支持＋caliper | 开 | 主机制；体积控制与支持控制的增量分别消融，不把改单位当贡献 |
| 困难负匹配 | 开，一次共同 snapshot 生成，K=1 | 确保比较对象确实易混；所有关键对照共用候选库和配对 ID |
| 双 decoder 尺度 | **关** | 首轮不引入 stride、投影容量、DS 权重混杂；单层先证明有效 |
| EMA teacher | **关** | 标签完整、目录固定，无伪标签需要；避免额外 teacher 前向和恢复状态 |
| 跨 step 特征 Memory | **关** | 不读过期 prototype；坐标目录不是跨 batch 的特征队列 |
| 召回保护 | 开，组件平均前景 CE＋GT-only 回退 | 与简单对照共用；报告真实覆盖，额外比较关闭它是否导致 FP–召回权衡 |

若单层主结果成立，双尺度扩展只增加第二个真实 decoder feature（UNETR++ `decoder3`、nnU-Net `decoder.stages[-2]`），各自投影后在**同一原始物理 core/ring**求描述。可以定义

\[
L_{scale}=\frac1{|\mathcal A|}\sum_A[1-\cos(z^{full}_\theta(A),\operatorname{sg}z^{coarse}_\theta(A))]
\]

并加反向项、各尺度自身的 \(L_{disc}\)；它使用 feature 而非深监督 logits。coarse 有效支持/覆盖不足时该项为零，不能把上采样当作恢复小病灶。新增参数、采样/前向及权重均单独对照，**不是本轮选定主方法的隐含组成**。

未来若开启 EMA/feature Memory，必须另写状态协议：仅在 AMP 未 skip、optimizer 更新成功后更新 EMA；Memory entry 来源、有效性及所对应 encoder 版本需一起记录。若要求存“更新后 teacher”的描述，则应在该时点 no_grad 重算，不把更新前 feature 冒充更新后 feature。禁止在 dataloader worker 写 Memory；网络重置时清空，恢复时校验 split/plans/hash。当前关闭二者，所以没有每步 Memory 写回动作。

### 5.7 训练伪代码与部署

```text
输入：源 train/val manifest，骨干/plans，seed，T，固定配置
断言：train、val、target 患者无交集；plans/normalization 只拟合 train

if enabled == false:
    完全调用原 trainer 路径；不建 head/目录/辅助 RNG；返回

以原版更新运行 T_w 步，或读取可核实的共同 T_w-step checkpoint
在独立 RNG/no_grad/eval 环境复制 snapshot θ_Tw
仅对 train 做原始空间整套预测，审核安全 FP，生成固定配对目录
保存 split/plans/snapshot/组件几何 hash；不持久保存 feature
在独立 RNG 域初始化投影头 P_ψ，保留主训练 RNG
把其参数加入原 SGD 同一参数组，保留原 optimizer momentum

for t = T_w ... T-1:
    main_batch = 原 sampler + 原 augmentation       # 各成对组同样输入
    main_logits = network(main_batch)
    loss = 原 deep-supervision segmentation loss

    if (t-T_w) % q == 0:
        pair = 用辅助 sampler 从共同目录取一对
        if pair 通过几何、完整 core、有效 ring 检查:
            在独立 RNG 域构造 G/C 的 clean+intensity 四个 CT patch
            with scoped_feature_capture(fullres_decoder):
                aux_logits, F = 四个 patch 的当前 network 前向
            按物理支持求 h、投影 z；匹配 mask/坐标不求梯度
            loss += ramp(t) * (λ_aux L_aux-seg + λ_disc L_disc + λ_keep L_keep)
        elif 有可完整覆盖的GT:
            仅构造该GT的clean/强度双视图并前向
            loss += ramp(t) * (λ_aux L_aux-seg + λ_keep L_keep)
            L_disc = highest_resolution(main_logits).sum() * 0
        else:
            loss += highest_resolution(main_logits).sum() * 0
        记录 pair ID/GT-only、有效支持、损失和失效原因

    每个主更新开始前一个optimizer.zero_grad，合并损失后backward/step；继承FP32/AMP和LR schedule
    启用方法时 clip(network + projection 的联合梯度, norm=12)
    没有 EMA 或 feature Memory 更新
    周期原子保存含方法状态的checkpoint + JSON哈希审计索引

用固定最终 checkpoint 推理 source-val/ID-test，按开发规则冻结配置
冻结后用原分割入口滑窗推理 target；不访问组件目录和投影头
```

只做一个 optimizer 更新，不能将辅助 batch 当额外训练 step。原 UNETR++ poly-LR 只更新第一个 param group，因此投影头使用**同一组**或显式同步所有组的 LR；不能增加一个不衰减的 head 参数组后称协议一致。 T 是原 trainer 的名义更新预算，同时记录实际成功 step 与 AMP skip；严格成对结论需确认没有数值失败造成更新缺失。有反复 skip 先修复/重跑，不在某组偷偷补训练步数。辅助前向使用独立、可恢复的随机数上下文，不消耗主 sampler、主 dropout/augmentation 的 RNG；所有关键对照使用相同辅助随机规则。

```mermaid
flowchart LR
  A[源训练整套 CT 与原发灶 GT] --> B[共同 warm-up snapshot]
  B --> C[整套预测与安全 FP 组件目录]
  A --> D[原分割 batch 与原增强]
  C --> E[体积配对与可追踪辅助 CT crop]
  E --> F[单层 decoder 的毫米 core/ring 描述]
  D --> G[原分割损失]
  F --> H[对比与召回保护]
  G --> I[同一次 SGD 更新]
  H --> I
  I --> J[原骨干最终权重]
  J --> K[原入口整套 CT 滑窗推理]
```

推理禁用捕获 hook，释放训练 feature，不调用投影头、挖掘器或 GT。部署网络结构、输出类别数、滑窗/TTA/阈值均不改。训练期 InstanceNorm/GroupNorm 的配置需实测确认；若有带 running-stat 的归一化，辅助前向会更新统计，必须在所有辅助对照一致处理并记录，不能宣称它没有效果。

## 6. 两骨干的实际接入方案

### 6.1 已核对的版本与入口

| 项目 | 已核对版本 | 实际接入位置 | 待下一轮执行确认 |
| --- | --- | --- | --- |
| UNETR++ | `dcba1c6e8179b77e2ec72b5f4daced8926259f01`，本地已有只读 checkout | `unetr_pp/training/network_training/unetr_pp_trainer_lung.py` 的 `run_iteration`、`initialize_optimizer_and_scheduler`，及独立 subclass 的 split/保存逻辑 | 服务器实际 plans、feature 运行 shape、辅助显存、恢复；不能把源码推导当已跑过前向 |
| nnU-Net v2 | `90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e`，pyproject 为 2.8.1 | `nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py::train_step`、`initialize`、`save_checkpoint/load_checkpoint` | 服务器 freeze、实际 IO/resampler、AMP/compile/DDP；先单卡 |
| dynamic-network-architectures | 实际核对 `v0.4.4=d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12` | `ResidualEncoderUNet` 的 `UNetDecoder.stages` | 当前 nnU-Net 范围依赖为 >=0.4.4,<0.5，下一轮明确 pin 0.4.4，不能仅锁主仓库 |

UNETR++ 保持 Python 3.8/torch 1.11 参考环境；本次 nnU-Net commit 要求 Python≥3.10、torch≥2.1.2 且排除 2.9.*、batchgeneratorsv2。两个骨干独立环境，核心几何/损失代码只使用二者共同支持的 API，不在 UNETR++ 环境直接安装现代 nnU-Net。

### 6.2 UNETR++ 的特征、数据和部署

已核对 [`lung/unetr_pp_lung.py`](https://github.com/Amshaker/unetr_plus_plus/blob/dcba1c6e8179b77e2ec72b5f4daced8926259f01/unetr_pp/network_architecture/lung/unetr_pp_lung.py)。输入 \([B,1,32,192,192]\) 时，源码推导为：

| 模块/变量 | feature shape（B,C,Z,Y,X） | 用途 |
| --- | --- | --- |
| `decoder2 / out` | `[B,16,32,192,192]` | **主方法唯一 feature**，在 out1 前 |
| `decoder3 / dec1` | `[B,32,32,48,48]` | 后续双尺度候选，名义 stride=(1,4,4) |
| `decoder4 / dec2` | `[B,64,16,24,24]` | 不用于首轮 |
| 训练返回的 logits | `[out1(out), out2(dec1), out3(dec2)]` | 原深监督，高→低；不能拿它们冒充上述 feature |

网络实际构造参数是 feature_size=16、dims=[32,64,128,256]、depths=[3,3,3,3]；trainer 中未用于构网的旧字段不能用来推断层宽/stride。

已核对 `DataLoader3D.generate_train_batch()` 返回 data/seg/properties/keys，crop bbox 只为局部变量；`get_moreDA_augmentation()` 的旋转、缩放、mirror 后不输出完整坐标映射。因此首轮**不改此主增强链**，独立 auxiliary loader 读取规范 CT、GT、geometry trace、组件 mask，显式返回 bbox/valid。

实现新增 `UNETRPPCDSDTrainer(unetr_pp_trainer_lung)`，开启时接入 `run_iteration`，关闭时直接 `super().run_iteration(...)`。Lung1 的 split 必须由源 manifest 覆盖，不能继承固定 MSD `do_split()`。独立 research launcher 调上游 `get_default_configuration`，再实例化本地 subclass；不修改已发布 `repro/run.py` 或上游 tracked source 来绕开哈希校验。

fullres feature 采用带作用域的 forward hook/adapter，只在辅助前向激活，退出立即清空引用。不能影响 initialize 中的 FLOPs trace、主训练前向或验证。投影头由 trainer 单独管理，backbone `state_dict` 不混入辅助参数。方法 checkpoint 嵌入状态保存 head 和完整训练状态，JSON sidecar 仅供审计；部署导出纯骨干 checkpoint、plans 及原 trainer 可恢复的 metadata，验收其可由原 `unetr_pp/inference/predict.py::predict_from_folder` 或原 predict CLI 载入。`model_restore.py` 的类名发现和 pkl init 信息必须做真实 CPU/单例导出测试，**目前只核对了源码，不声称已接通**。

### 6.3 nnU-Net v2 ResEnc M

`nnUNetPlannerResEncM` 产生 `nnUNetResEncUNetMPlans`；实际网络为 **ResidualEncoderUNet＋UNetDecoder**，不是旧项目的 PlainConvUNet，也不是 UNetResDecoder。[锁定 planner](https://github.com/MIC-DKFZ/nnUNet/blob/90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e/nnunetv2/experiment_planning/experiment_planners/residual_unets/residual_encoder_unet_planners.py)

- 主方法捕获 `network.decoder.stages[-1]`，fullres head 为 `decoder.seg_layers[-1]`；feature 通道和 patch 从实际 plans/模块读取，不写死 UNETR++ 的 16 或 32×192×192。
- decoder 构建顺序为低→高，forward 最后把 segmentation 输出反转为高→低；`stages[-2]` 与深监督列表 index 不能机械对应。[已核对 DNA decoder](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12/dynamic_network_architectures/building_blocks/unet_decoder.py)
- 新增外部 `nnUNetTrainerCDSD(nnUNetTrainer)`，开启时扩展 `train_step`，关闭时直接 super；保留 autocast、GradScaler、clip12、SGD 与原迭代预算。
- 本 commit 的 [`recursive_find_trainer_class_by_name`](https://github.com/MIC-DKFZ/nnUNet/blob/90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e/nnunetv2/utilities/find_objects.py) 原生支持 `nnUNet_extTrainer` 路径，因此可保留 `nnUNetv2_train -tr nnUNetTrainerCDSD` / `nnUNetv2_predict` 入口。训练和部署均要能发现外部 trainer；部署不要求旧组件目录存在。
- 实际 `nnUNetDataLoader` 仅返回 data/target/keys，没有 bbox/properties。新 loader 的 foreground locations 也不能照旧代码假设都在 pkl 的 class_locations 内。辅助 loader 从自己已审计的几何索引取样。
- `DefaultPreprocessor.run_case_npy` 为 transpose→crop→normalize→resample。SimpleITKIO 的 `sitk_stuff` 与其他 NIfTI reader 的 affine 不同，需 geometry adapter 显式支持。自定义 resampler 未通过 phantom 就拒绝进入物理方法。
- 首轮单卡；torch.compile 若为 feature adapter 不兼容，则 G0/G1/G2/G3 **共同关闭**，记录在公平配置，不只对新方法关闭。DDP 是后续工程验证，不隐含在第一版完成标准内。

### 6.4 checkpoint 与恢复协议

UNETR++ 原保存 network/optimizer/epoch/scaler 等，但不保存本方法的 head、独立 sampler/目录状态；nnU-Net 此 commit 默认是 **safetensors＋metadata codec**，不是旧 `.pth` 假设。nnU-Net final checkpoint 不保留 optimizer/scaler，恢复使用 latest。

恢复关键状态全部原子嵌入 `.model` 的 `cdsd_research`，`.research.json` 只作 checkpoint SHA/来源审计索引，不承担第二份可变训练状态。最小嵌入状态：`schema_version, backbone_commit, config_sha, split_sha, plans_sha, catalog_sha, warmup_sha, global_step, phase, aux_counter, projection_state, aux_sampler_state, aux_rng_state`，以及新增 optimizer 参数顺序。主网络、optimizer、投影头、辅助 RNG/provider 状态和计数一起写入临时 checkpoint 再原子替换。恢复校验嵌入 config/split/plans/catalog 哈希；缺失审计 JSON 不会让主 checkpoint 的完整恢复状态丢失。缺目录、错 split/plans/hash 或 head 参数组不匹配必须报错，不能重挖目标集或随机重置 head 后继续。 恢复顺序固定为：先只读 sidecar metadata 判断 warm-up/aux 阶段；aux 阶段先创建投影头、按保存的参数顺序加入原 optimizer 同一组，再加载父 checkpoint 的 optimizer 与 head 状态、RNG/计数。不能先 super.load_checkpoint 再建 head。纯骨干部署导出剔除含 head 的 optimizer/scaler/辅助状态，避免原 trainer 参数数量不匹配。

旧主训练的多进程 augmentation worker 通常不支持逐 batch 的位级恢复；不能仅保存几种 RNG 就承诺整个训练 bitwise 一致。CPU 验收证明本方法 sampler/head/schedule 的确定性恢复；真实训练保证记录已完成更新、可继续训练，主 loader 恢复边界和随机差异另记。UNETR++ 还有 epoch100 在线 Dice=0 时的网络/动量重置分支，下一轮须继承、记录并与 warm-up/新 head 状态一致处理。

## 7. 数据边界、主跨数据集方向与公平协议

### 7.1 主方向：Lung1 → MSD，先完成标签与身份核对

**主跨域方向选 Lung1 源域训练/开发 → MSD 63 例公开带标注病例，冻结后外测。** 这是下一轮研究方向；当前服务器的 MSD 50/13 原版复现继续按作者协议完成，两个实验账本、权重和 plans 分离。

- [TCIA NSCLC-Radiomics/Lung1](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/) 官方集合为 422 例，目标包括 primary GTV-1。422 不是已核验可用的训练数；RTSTRUCT、SEG 覆盖范围/版本可能不同。逐例检查 ROI 名称、CT Series/FrameOfReference 引用、primary 与 nodal GTV；不合并淋巴结，不因模型表现选择轮廓版本。双原发、缺标签、错配或命名不明者按先验规则核查/排除并留清单。
- MSD Task06 是 Stanford/TCIA 来源的术前 NSCLC 肿瘤分割资料；论文描述的总体 96 例不等于当前公开有标注训练集的 63 例。逐例检查真实 mask 占据层数、z 范围和来源；不能由“representative cross section”的措辞直接断言它稀疏或完整 3D。[MSD 正式数据论文](https://doi.org/10.1038/s41467-022-30695-9)、[原始逐任务说明](https://arxiv.org/pdf/1902.09063)
- 两者的术前诊断 CT 与放疗规划 CT、分期及 GTV 轮廓风格不同。外部 Dice 是这些差异共同作用的结果，不能把全部变化归因于扫描仪/层厚。
- **MSD 与 NSCLC-Radiogenomics 有明确同源证据**：MSD 原说明引用 Stanford26/Gevaert/Bakr；Bakr 说明旧 26 例已重命名并纳入新集合。未取得患者映射前，不能把 MSD↔Radiogenomics 称独立外测。[Bakr 正式全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6190740/)

在任何 source split 和目标分数查看之前，构建患者 manifest：collection/version、patient namespace、study/series/frame UIDs、原 CT 和标注来源、解码 HU/文件 hash、几何、primary ROI、体积、原生层数、疑似重复/排除理由。先核对 UID/原始 ID 映射，再做方向规范化后的 HU 内容指纹；不同重采样需用几何＋低分辨率内容相似检索并人工确认。匿名 ID 或 UID 不同不能作为无重叠证据。疑似重复未解决前，不作独立外测声明。

Lung1 有效患者按 patient-level 固定分为 70% train、15% source-val、15% ID-test，尽量按 primary 体积/原始轴向 spacing 分层，分层只用源域信息；按 manifest hash 和 seed 固定，所有骨干/实验组共用。实际例数由有效性审计得出，不预填 422×比例为实际数。仅 train 拟合 plans、normalization、组件目录和辅助特征；val 用于有限开发与冻结；ID-test/target 均不挖掘。

### 7.2 目标集使用历史必须如实登记

MSD 在本项目已被用于基线复现、作者划分和论文先验，不能称项目层面“从未见过”的新数据。本轮本地设计没有读取 MSD 真预测/实测分数；服务器训练结果是否已被其他成员查看，**当前未知**，不能写成“无人看过”。下一轮先建立 exposure ledger，字段为日期、人员、病例/图像/指标/标签访问范围、用途、是否影响方法/阈值选择。

Lung1→MSD 的方法训练不得使用 MSD 训练过的初始化、teacher、组件目录、器官预测拟合、统计量或 target spacing 分布调参。MSD 标签仅可用于独立的数据有效性/去重核查及冻结后的评分，不由开发者用错误分布选配置；由独立检查步骤给出有效性清单，保留访问历史。冻结后整套 63 例统一推理，13 例作者名单只作预先声明的辅助子集结果，不择优报告。

如果既有 MSD 分数已经用于本方法迭代，应标为 development-exposed external benchmark，仍可报告成对结果，但不把它包装成全新盲测；需另一个未暴露来源/院内留出集确认。重划同一 63 例或换 seed 不能清除使用历史。

### 7.3 原版复现与方法实验的区分

| 项目 | 原版复现（正在服务器执行） | 新方法公平比较 |
| --- | --- | --- |
| 病例 | 作者 MSD 50 train / 13 val，fold_0 | 所有组同一源训练/验证划分；主外测 Lung1→MSD63 |
| 预处理 | 已重新从原始公开数据生成，记录相对作者包的差异 | 每骨干仅源 train 拟合的固定 plans；组间逐文件 hash 一致 |
| 训练 | 原 trainer 1000 epochs、SGD、lr0.01 等 | 同骨干相同主 batch、更新数/调度/patch/前景采样，方法只增加已计成本的辅助项 |
| 对照依据 | 80.68% 只为论文参照 | 以本轮真实原版骨干成绩为对照，不能与 80.68% 直接宣称方法增益 |
| 后处理 | 保留作者在其 13 例上选择规则的原协议及原始输出 | **主结果用 raw prediction**；附加后处理只能在 source-val 冻结，目标上不选规则 |

若先在 MSD 训练 50 例上做组件接口检查，只能取这 50 例的训练侧数据，不能把 13 例验证加入目录。若需要源开发集，在这 50 例内部固定开发切分，所有组一致；这种短程接口实验不替代作者 50/13 复现，也不替代主 Lung1→MSD 验证。

## 8. 能归因的最小实验矩阵与判定

### 8.1 分阶段顺序

1. **CPU/几何阶段**：完成 §9 测试，不运行临床性能比较。尤其是模块关闭、坐标、梯度、head/目录恢复与纯骨干导出。
2. **首个骨干选 UNETR++**：它在本地有精确版本和现成复现流程；旧 CDSD 的 PlainConvUNet 接口没有源码可验。用 source train 中预定 32 例和 source-val 中预定 8 例（不足时明确实际数量），一个 seed，5000 更新、1000 warm-up，先跑 G0/G1/G2/G3。该短程实验检查有效对率、损失、显存、NaN、输出/恢复、是否出现明显召回坍塌；不能据此声称外部泛化成立。绝不为了看效果提前查询目标分数。
3. **正式单骨干**：全源训练集，固定 1000×250 更新，至少 3 个 paired seeds（42、3407、2026），完成 G0/G1/G2/G3；一次冻结所有配置后再外测。若短程差异不明，先定位有效监督/坐标，不无理由延长预算。
4. **第二骨干 ResEnc M**：独立环境，完成同样的 G0/G1/G2/G3 与正式预算；至少重复主方法对普通支持的成对比较。若只做一组迁移示例，不能称机制已跨架构验证。

### 8.2 最小组与机制消融

每个 paired seed 共享 \(\theta_{T_w}\)、候选目录、G1/G2/G3 的配对 ID、4 个辅助 patch、辅助 RNG、keep/aux-seg schedule、主 batch 和剩余更新预算。目录不随方法各自刷新，否则“支持域”比较会混入负样本变化。

| 组 | 辅助 CT / 组件 | 描述与损失 | 所检验的解释 |
| --- | --- | --- | --- |
| **G0 原版骨干** | 无辅助 | 原分割损失，原增强 | 实用增益和原始失败类型 |
| **G1 简单困难负训练** | 与 G3 完全相同的配对和四视图 | 同 aux-seg＋keep；λ_disc=0，不使用组件对比 | 增益是否只是多看困难背景/前景重加权 |
| **G2 尺度归一化组件对比** | 与 G3 同配对、同预算 | 同欧氏 distance shell、投影/InfoNCE，但 ring 半径按各组件 bbox 尺寸缩放；core、有效性、点数上限保持一致 | 直接隔离固定物理半径相对组件尺寸归一化支持的增量 |
| **G3 CDSD-PM 主方法** | 同目录、同预算 | §5 的体积 caliper＋2–5 mm ring＋同投影损失 | **主机制检验：G3−G2**；实用检验 G3−G0 |

G2 的尺度归一化环带明确为：令 \(b_A\) 为组件 voxel盒 bbox 的最大物理边长（单 voxel 仍有非零边长），在共同源训练候选池上固定 \(c=5\,mm/\operatorname{median}_{train}(b_A)\)，取 \(r_A=\max(3\,mm,cb_A)\)，则

\[
\Omega_r^{G2}(A)=\{\xi:2\,mm<d(\xi,A)\le r_A\}\setminus\operatorname{Dilate}_{2mm}(y).
\]

G2/G3 使用完全相同的欧氏距离、core、投影和四个 CT 输入，只把“随组件尺寸变化的环带”换为“固定 2–5 mm 环带”；没有 ring 形状或 CT crop 的变化。c 仅用源训练候选的 bbox 分布标定，使典型外半径约为 5 mm；固定 3 mm 下限避免小病灶的自适应 ring 被 2 mm GT guard 全部删空。inner guard 与 G3 相同，改变的只有外半径规则；不得以目标结果改 c 或半径下限。两者均检查各自完整 ring/窗口的有效性，主比较仅用 **G2/G3 共同有效的 pair ID 集合**，GT-only 回退也一致；报告筛选前后候选与小病灶覆盖。对照不得故意用错误 stride/漏 spacing 的坐标实现。

G2 已共享物理 caliper/排名，因此 G3−G2 **只检验固定毫米 pooling 半径的增量**；caliper 的作用由固定候选池/配额下的 G4 单独检验，不把二者合称已由主比较完整证明。后续可给 G2b（tight-bbox 相对扩张20%的框环带）作为常见 ROI 归一化形式的敏感性对照，但它还改变支持形状，不承担固定半径的主要归因。


以下为额外机制拆解，主机制成立后按优先级运行，不把它们全部堆进“完整方法”：

| 额外组 | 控制 | 目的 |
| --- | --- | --- |
| G4 无 caliper | 同数量、同四视图、同 G3 支持；从共同 FP 候选池仅按困难度选负样本，预先冻结新的 pair ID | 体积匹配的增量；配对 ID 改变是这里唯一有意干预 |
| G5 无 keep | G3 其余相同 | 召回保护是否有作用，还是仅加大原前景权重 |
| G6 双尺度 | G3＋§5.6，投影容量/额外 feature 记录成本 | 是否真的需要第二层；没有证据前不提升为主方法 |
| 几何等价检查 | 用正确 spacing 度量的 voxel ring 替代 mm ring | 理应数值一致，这是实现验收，不当作一个被击败的弱基线 |

BackSplit/完整 CoLab 不是首轮最小运行对照：前者需要额外语义标签且当前官网仓库为空，后者需要独立 generator/元优化，都会改变监督或成本。正式论文阶段可另作同数据比较，但必须披露额外标签/模型及代码可用性，不能用本表的 G1/G2 冒充它们的官方复现。

### 8.3 预算与额外成本

- G0/G1/G2/G3 各有同样的 T 次主 optimizer 更新、同样的主训练输入/增强；G1/G2/G3 每 q=4 步最多增加 4 个 CT patch 的前向/反向。K=1、B=2 时，忽略挖掘和小 head，且每次都为完整 pair 时，平均 patch 计算量约为原来的 \(1+4/(qB)=1.5\) 倍；这只是估算，记录真实 wall time、峰值显存和有效辅助次数。
- G1 也构建同样的投影容量并执行 descriptor/head 计算供诊断，但不加入其对比梯度；与 G2/G3 的昂贵 CT 前向/反向预算相同，细小 pooling/contrast backward 仍有差异，故称“同 CT 预算”，不声称精确相同 FLOPs。GT-only 回退的两视图和无效对计数单独报告。
- G3 推理增加 **0 个网络模块/前向**；训练投影参数为 \(32\times3C_f\)，UNETR++ 为 1536，ResEnc M 按实际 C_f 记录。forward hook/池化及原始点采样成本计入训练时间。
- 每 seed 一次源训练整套滑窗挖掘，加对入选组件 crop 的冻结 feature 计算；比较组共用，不重复藏入某组。24 例 OOF 审计若需要新训练，其最高 0.3T 成本另列，不能说方法“只有一个训练”。
- 4 辅助视图可分块前向/累积梯度，但只做一个联合 optimizer step；不能改变 InstanceNorm/BN 语义或把不同图的数据 loss 重复缩放。记录与同辅助对照一致的实现。
- 当前 baseline 复现实验的实际额外 FLOPs trace 等照原路径保留；新短程实验若共同关闭 compile 或改变保存频率，只能称研究对照配置，并与原版复现账本分开。

### 8.4 主要与机制指标、置信区间和空预测

主指标为目标患者级前景 Dice。对每个方法/seed 输出原始物理空间预测；令 \(d_{is}\) 为同患者、同 seed 的方法−对照 Dice 差，先算 \(\bar d_i=S^{-1}\sum_s d_{is}\)，再对患者作 10000 次 paired bootstrap，报告平均差及 95% percentile CI。bootstrap 必须保持方法、seed、患者配对；多次重建同患者按患者聚类。另报告每 seed 差值，CI 是对这三次训练均值的患者不确定性，不冒充对所有随机初始化的精确区间。

预设主要归因比较为 G3−G2；G3−G0 是实用收益，G3−G1 检验困难负分割/召回项之上新增对比项的收益。若对三组都进行正式显著性检验，采用 Holm 校正；不从多个骨干/子群/seed 中挑一个显著结果当主要终点。

辅助指标：

- HD95（mm）、HD95 有效例数、空预测数；保留原 `repro/metrics.py` 的非空 MedPy 定义。
- 每病例远距 FP 体积 \(V(P\setminus\operatorname{Dilate}_{5mm}(Y))\)，包括与 TP 连通但伸到远处的错误分支；另报完全不接触 GT 且距其 >5 mm 的 FP 组件数/体积，与挖掘目标对应。
- 原发灶组件召回：预设至少覆盖 GT 体积的 10% 为 detected，另报覆盖达到 50% 的比例、前景 voxel recall 和完全漏分率；不以一个高响应 voxel 宣称召回。极小标签的离散限制按原始 voxel 数报告。
- **小病灶**预设 V≤1000 mm³；**少层**预设原生标签占据轴向层数≤3，另报 spacing，二者分别分析。分层用原始网格，不用预处理后的层数。若目标子群不足 10 例，保留逐例结果和宽 CI，标为探索性，不换阈值制造结论。
- 训练机制诊断：配对覆盖率、体积比、ring 有效率、same-patient 比例、随时间负组件的当前前景概率与对比难度。它们解释方法是否被实际激活，不替代外部指标。

空预测协议：GT 非空而预测空，Dice=0，HD95 未定义记 null；两者均空，Dice=1，HD95=null；仅预测非空/GT 空，Dice=0，HD95=null。Dice 的均值不能排除漏分例。HD95 仅对有限有效例均值并同时报告分母和空预测数，不把 undefined 写成 0；可额外给按原图物理 FOV 对角线处罚漏分的敏感性指标，但与真实 HD95 分栏。

远距 FP 比较以病例级体积差和 paired CI 为主，避免少数大 FP 的 ratio 误导；若另报总量比且对照分母为 0，则记 undefined，不能加一个未声明的 epsilon 得到“下降百分比”。小病灶召回配对比较及其 CI 在患者级 resampling 中计算。

### 8.5 支持、未决与推翻主假设

预设实用成功需同时满足：G3−G2 的外部平均 Dice 差下侧 95% CI>0；远距 FP 体积差上侧 CI<0；小病灶召回差下侧 CI≥−2 个百分点，并且 G3 对 G0 不出现明显总体性能退化。−2 pp 为本研究预设的非劣界限，尚无临床论证，不把它叫临床可接受阈值。

明确的反证包括：正式结果 G3−G2 Dice 差的上侧 CI≤0；或小病灶召回差的上侧 CI<−2 pp，说明 FP 抑制来自显著的保守漏分；或物理规则在正确坐标/等预算控制下没有额外收益而 G1 已解释全部改进。区间宽、跨 0 只表示证据不足，不等同已证明等效或已推翻。

若训练侧远距 FP 不足，推翻的是机制的应用前提；若正确 spacing-weighted voxel 实现与 mm 实现一致，这是应有性质，不是方法失败。若差异来自错误对照的坐标 bug，则不构成算法创新证据。

### 8.6 后续院内单中心回顾性测试

后续单独任务建立去标识化、按患者/时间隔离的院内 train/dev/test；同一留出 test 固定用于三条路线：公开数据训练模型直接迁移、仅院内 train 微调、仅院内 train 从头训练。各路线用同一 dev 调参和相同评价脚本，报告额外训练预算，不在 test 上挖掘、选后处理或选 checkpoint。公开模型与新方法都做同样三路线比较，不能只给新方法微调机会。单中心结果只能支持该中心回顾性适用性，不扩展成多中心临床验证。

## 9. 下一轮可直接执行的实现清单

以下是**拟新增**路径和接口，不是本轮已实现命令。先实现核心与 UNETR++，第二环境复用数学核心而单独适配 IO、trainer 和 checkpoint。训练代码不回写 `repro/unetrpp_msd_lung/`。

### 9.1 已实现文件与实际入口

本轮已实现 `methods/cdsd/geometry.py`、`components.py`、`auxiliary.py`、`losses.py`、`catalog.py`、`io.py`、`preparation.py`、`inference.py`、`trainer.py` 和 `run.py`。真实 trainer 为 `UNETRPPCDSDTrainer(unetr_pp_trainer_lung)`；G0/关闭辅助直接调用原 `run_iteration`。采样目录只允许同 case（同 scan、同 patient），比同患者更严格。

独立 CLI 为 `python -m methods.cdsd.run`，包含 audit、prepare、warmup、mine、train、evaluate、export；实际配置是 `configs/cdsd_pm.json`，服务器按顺序命令见 [实现 README](../methods/cdsd/README.md)。配置必须单尺度/core-only 排名、无 EMA/Memory；不能仅改 JSON 声称未实现的协议已生效。

`prepare` 只把 train 放入 DatasetAnalyzer/planner，随后用固定 train normalization、current_spacing 处理 val；index 记录原始文件、prepared 数组、properties、plans 和 split 哈希。研究 task 的最后 stage patch 显式设为 32×192×192，原始 planner plans 另存；四组共同使用，不修改公开基线。test/target 由 evaluate 用训练 plans 推理，不进入训练目录。

`mine` 必须校验共同 G0 warm-up 的 split/plans/index、准确 global_step 和无投影头状态，再读训练 CT；按病例两遍处理避免全 Lung1 标签/数组常驻内存。官方导出的概率缓存为 float16，恢复至原始 native shape 后用于阈值和 mean-probability，目录明确记录该精度。冻结 feature 排名仅 core；共同支持及 G2/G3 两套非空 ring 验收先于排名。

G1/G2/G3 的 CatalogProvider 使用同样独立 RNG、GT/配对序列、同样 4 视图（GT-only为2视图）、CT/GT/valid/crop affine；只有传给 pooling 的 ring 规则不同。若两规则的实际环带相同，抽点也复用，保证同权重同输入的损失/梯度等价。有效区以独立 mask 记录，padding 的 GT=-1，辅助 DiceCE 单独忽略它，主损失不改。

### 9.2 本轮与后续的边界

UNETR++ 已交付真实 trainer/入口及 CPU 接入测试；nnU-Net v2 本轮仍只有 §6 的接口设计，未实现 trainer。CPU 训练测试使用真实上游 trainer/epoch/checkpoint 代码，重型网络以 Tiny 网络注入；不冒充真实 32×192×192 模型训练。实际原模型 GPU 前向、真实 Lung1、完整预算、滑窗显存和临床性能须服务器核实。完整本地验收见 [VALIDATION.md](../methods/cdsd/VALIDATION.md)。

### 9.3 CPU 必须验证的用例与验收条件

| 用例 | 构造 | 必须成立的判据 |
| --- | --- | --- |
| 关闭等价 | 同 seed、小网络/固定 batch，原 trainer 与 enabled=false | logits、原损失、梯度和一次 SGD 更新一致；不建 head、不新增 RNG 消耗、不改 sampler/state_dict |
| 强各向异性 | 相同物理球/环带，spacing=(0.7,0.7,1.0)/(0.7,0.7,5.0)，方向含轴交换/翻转 | LPS 中心/距离与体积在离散误差范围一致；不能以两 mask 的 voxel 数要求相等 |
| crop/transpose/rounding | 非零 crop 起点、负 bbox/padding、奇数 shape、非整数 resample ratio | float64解析仿射往返误差<1e-4 mm；实际float32/ramp残差按数据尺度给预设容差，标签离散误差另报；三轴 ramp 验证实际 resampler 中心约定 |
| pooling 的物理含义 | 用 `F(ξ)=a·ξ+b` 解析场、sphere/ring phantom，native dense 求均值 | 与物理积分数值结果匹配；点采样近似随点数收敛，正确 voxel 实现与 mm 实现一致 |
| stride边界（仅扩展） | 同支持投向 full/coarse 合成 feature grid | 记录 fractional support/offset；小组件 coarse 无效时 L_scale 为零，不错位、不 NaN，不宣称 RF 相同 |
| 安全负判定 | FP 与 GT 相交、距4.9/5.1mm、贴影像边缘、GT多个组件、空预测 | 前三类按 guard/valid 规则准确排除；不拆 overlap 组件当负；空预测仍保留 GT 正/keep 路径 |
| 极小/超大组件 | 1 voxel GT、1 voxel FP、GT无法完整落patch、空ring | 单 voxel GT不自动丢弃，单 voxel FP不进负库；大病灶主训练保留；失效计数准确 |
| 无有效负对 | 空候选/体积不匹配/共同支持无效 | L_disc 为同 device/dtype 的可微零；有效 GT 的 keep 回退和分母正确，不借用 val/target |
| 召回保护漏洞 | 100 voxel GT，仅1点p≈1，其余p≈0 | L_keep 仍大；显著高于100点均被召回的损失，不能被max响应满足 |
| 梯度边界 | toy encoder+decoder+projection、固定 supports | encoder/decoder/head query 非零梯度；key stop路径/坐标/目录无梯度；G1不误加contrast梯度 |
| 恢复与 AMP skip | 固定单进程输入，运行n步与k步保存再恢复；模拟scaler skip | aux pair序列、head/optimizer、ramp/global_step一致；skip不伪记成功更新；目录哈希错直接拒绝 |
| 导出/推理 | 同一方法 checkpoint，去head纯骨干载入原入口 | 预测 logits 数值一致；移走catalog仍能推理；hook不残留上一步graph |
| 防数据泄漏 | catalog/manifest中注入source-val或MSD target ID | 在读取其影像/特征前报错；同患者不同ID别名由manifest统一检查 |

CPU toy 测试不能代替两个真实网络的 shape、AMP、导出和数据链路；下一轮各做一例源训练 CT 单例检查，再扩到小规模。物理距离/体积 phantom 允许粗网格产生离散误差，但不能把系统性半 voxel 错位或 5mm→5voxel 的错误归到离散误差。

### 9.4 下一轮服务器执行清单

- [x] 实现 core-only 共同排序、G2/G3 最大支持与共享 CT 输入、GT-only 回退和 CPU 验收。
- [x] 实现独立源训练 plans、manifest split、真实 UNETR++ trainer、共同 warm-up/分叉/恢复/评估/纯骨干导出。
- [ ] 核实真实 Lung1 原发灶标签、患者去重和目标使用历史；旧 CDSD 报告仍待获取。
- [ ] 运行源训练侧错误审计及真实 CT 单例链路，确认 pair/keep 覆盖率和空间支持。
- [ ] 按 README 完成共同 warm-up、训练侧挖掘、G0–G3 短程，再冻结正式训练配置。
- [ ] 正式源训练后一次冻结外测；不得用目标错误重挖或选环带。
- [ ] 后续独立任务接 nnU-Net v2、G4/双尺度扩展及院内留出验证。

## 10. 来源索引与交付状态

算法原文和代码链接见 §3、§6；数据/元数据来源另列：

1. UNETR++，IEEE TMI 2024，[DOI 10.1109/TMI.2024.3398728](https://doi.org/10.1109/TMI.2024.3398728)，[锁定上游](https://github.com/Amshaker/unetr_plus_plus/tree/dcba1c6e8179b77e2ec72b5f4daced8926259f01)。
2. MSD 正式数据/挑战论文，Nature Communications 2022，[DOI 10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9)；逐任务来源说明是 [Simpson et al., arXiv:1902.09063，2019 预印本](https://arxiv.org/pdf/1902.09063)，不混淆发表状态。
3. Lung1 官方集合，[TCIA NSCLC-Radiomics](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/)，[数据 DOI 10.7937/K9/TCIA.2015.PF0M9REI](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI)。
4. NSCLC-Radiogenomics 数据论文，Scientific Data 2018，[DOI 10.1038/sdata.2018.202](https://doi.org/10.1038/sdata.2018.202)，[正式全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6190740/)。
5. [DICOM 图像平面定义](https://dicom.nema.org/medical/dicom/2023d/output/chtml/part03/sect_C.7.6.2.html)、[NIH NIfTI pixdim 定义](https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/pixdim.html/document_view.html)。
6. [nnU-Net 锁定 trainer](https://github.com/MIC-DKFZ/nnUNet/blob/90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)、[对应 pyproject](https://github.com/MIC-DKFZ/nnUNet/blob/90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e/pyproject.toml)、[DNA 0.4.4 官方发布](https://pypi.org/project/dynamic-network-architectures/0.4.4/)。

本轮交付状态：设计已按共同 core-only 排名、最大物理支持和首轮 G0–G3 修订，代码及实际 CPU 验收已交付。旧 CDSD 实现、真实训练错误分布和医学性能仍待服务器核对。公开基线文件与用户原始方案保持原状；发布凭证在本轮交付回复中给出。


## 五行结论

选定方法：CDSD-PM，单层特征上的体积匹配与固定毫米 core/ring 组件判别，保留 GT-only 召回保护。
选择理由：原发灶与同患者远距 FP 可用现有标签形成明确训练对象，机制能由同输入、同负样本预算对照单独检验。
最接近先例：ReCo 的原型/困难负对比；CoLab 与正式 CVPR2026 BackSplit 是背景建模近邻，本方法不把它们误称已做冻结跨域验证。
第一组对照：先在 UNETR++ 跑 G0 原版、G1 同辅助 CT、G2 尺度归一化环带、G3 固定毫米环带；四组同源患者和主更新预算。
推翻条件：源训练侧缺乏可靠同患者远距 FP，或正式外部 Dice 不优于等预算支持对照，或 FP 下降伴随超出预设界限的小病灶召回损失。
