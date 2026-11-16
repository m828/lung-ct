# UNETR++ × MSD Task06_Lung 交付计划

约束：仅公开肺任务；上游 dcba1c6e8179b77e2ec72b5f4daced8926259f01；作者 fold_0 的 50/13 病例；本地验证和 Git 推送，本地不启动完整训练。

路径：封装原版 run_training.py；先作者权重单例/13 例复算，再服务器从头 1000 epochs 及最终 checkpoint 复算。所有数据、预处理、权重与产物使用外部独立目录。固定清单保留源码顺序；运行时核对 trainer 排序后的实际选择。

输出：CLI、环境安装入口、公开划分、逐例 Dice/HD95 导出、来源及 plans 记录、README、真实本地验证记录。验收：划分 SHA 匹配、语法及参数验证、坏输入拒绝、合成指标及运行钩子验证、提交和远端 SHA 一致。

环境：服务器 Python 3.8 / torch 1.11.0+cu113，uv 独立环境。WSL 仅 CPU 指标测试。风险：作者下载入口失效、预处理包结构不确定、重建 plans 的多阶段 fullres patch 与固定网络不兼容、实际 GPU 兼容性。回退：原始 MSD 转换及上游重预处理，记录 plans 来源和与作者包未验证的差异；不声称已复现论文指标。

专用 DeepScientist runtime、bash_exec、memory 和 artifact 工具未在本会话提供；依用户直接实现授权，采用普通本地终端及文件记录。未建立已验证的数值 baseline，下一步为服务器实测。

修订：v21 planner 文件名与入口一致，无需别名。原始数据回退可显式使用 --adapt-fullres-patch，只在第二阶段 patch 不兼容时修正该 plans 元数据，保留原始 plans、哈希和差异；作者预处理包不修改。
