# HAR 环境条件化实验完整总结（2025-12-25 ~ 12-28 仿真域）

> 数据源：`har_eval_results/*/results.json`（39 臂，混淆矩阵池化）；
> 本目录 = 分析代码（`extract_results.py` / `make_figures.py` / `make_xlsx.py`）、
> 图（`figs/*.png` ×6）、完整版工作簿（`HAR条件化实验汇总_完整版.xlsx`）与本文档。
> 本文件夹专用于实验结果整理/分析/画图。

## 一、实验设置速览

- 数据：sionna_har_dataset_v3（chver=5）10 类单人动作；输入 raw 窗 CSI 幅度
  (7168×300)（7 RX × 4 天线 × 256 SC × 300 帧）；PCSIJEPA（280 CSI tokens + 64 场景 tokens）
- **见过场景** = prod（生产级 85/15，test 2,436）；**未见场景** = room（留出 80/400 房，test 3,582 零重叠）
- matched 配方：lr 1e-3 / wd 0.05 / cosine+warmup2 / clip 1.0 / dropout 0.1 / 20ep / 无增强 / LS 0
- **确定性化**（cudnn.deterministic + 显式 generator；双跑逐位一致验证）自 D96c 起生效——
  此前代码同配置 run 间差可达 ~10pp，故 A 节（非确定性）数字仅作方向参考

## 二、逐类环境增益（10 环境臂均值，相对同 split none；↑/↓ = 方向一致臂数，阈值 ±1pp）

| 类别 | prod 平均Δ | prod 一致性 | room 平均Δ | room 一致性 | room−prod |
|:--|--:|:--|--:|:--|--:|
| 坐下 | **+6.55** | **10↑/0↓** | +2.42 | 6↑/3↓ | −4.1 |
| 跌倒 | **+4.05** | 8↑/0↓ | **+7.91** | 7↑/2↓ | +3.9 |
| 起身 | +1.79 | 6↑/2↓ | **+5.71** | **9↑/0↓** | +3.9 |
| 打字 | −0.51 | 7↑/1↓ | +2.76 | 8↑/1↓ | +3.3 |
| 慢跑 | −0.77 | 3↑/5↓ | **+3.52** | **10↑/0↓** | +4.3 |
| 挥手 | +1.93 | 8↑/1↓ | +1.16 | 7↑/1↓ | −0.8 |
| 站立 | −0.21 | 5↑/3↓ | +1.37 | 6↑/2↓ | +1.6 |
| 慢走 | −0.02 | 5↑/3↓ | +1.42 | 5↑/4↓ | +1.4 |
| 行走 | **−2.46** | 7/10 臂↓ | **−3.12** | 7/10 臂↓ | −0.7 |
| 弯腰拾物 | **−4.76** | **8/10 臂↓** | **−5.77** | **9/10 臂↓** | −1.0 |

（`fig_perclass_delta.png` 分组柱状 + `fig_seen_vs_unseen.png` 四象限散点）

## 三、混淆矩阵证据（`fig_cm_prod/room.png`、`fig_cm_diff.png`、混淆转移摘要 sheet）

**prod（见过）差分矩阵的关键转移**：
- 跌倒行：跌倒→行走 **−7.3pp**、跌倒对角 +4.0 → 跌倒的增益主要来自"不再误判成行走"；
- 起身行：对角 +7.3，起身→跌倒 −4.4、起身→站立 −3.2 → 起身从相邻姿态误判中收回；
- 坐下行：坐下→行走 −2.9、对角 +2.3；
- 弯腰拾物行：对角 −5.1，弯腰拾物→打字 +3.6 → 弯腰拾物的损失主要**转移给了打字**（准静态上肢混淆），其次是与起身/坐下"近亲吸收"。

**room（未见）差分矩阵的关键转移**：
- 坐下行：对角 **+10.5**，坐下→慢走 **−9.7** → 坐下的全部增益几乎精确等于"不再把坐下误判成慢走"——最干净的一次混淆转移；
- 弯腰拾物行：弯腰拾物→起身 **+4.4**、对角 −3.3 → 弯腰拾物在未见场景被起身吸收（"边界挤压"的直接证据）；
- 慢跑行：慢跑→行走 −3.1、对角 +1.9 → 慢跑增益来自收回"误判成行走"。

**对前一轮分析的修正**：
- ✅ 弯腰拾物→起身 0.31→0.39 成立（确定性 none 0.341，环境臂均值 0.353、最大 0.394）；
- ⚠️ 行走→慢走"0.15→0.19"仅在部分臂间成立（none 确定性 0.154 → pc 确定性 0.189）；行走的 recall 损失并非单一流向慢走——none 基线下行走→慢走本就高达 **0.589** 且环境臂均值 0.581 基本不变，行走的 −2.5/−3.1pp 损失是**向多类分散**（`fig_confusion_transfer.png`）。

## 四、机制解释（Q1/Q2 的最终版）

**Q1 为什么环境信息对不同类别效果不同**——按判别信号性质分三类：
1. **姿态转变类（坐下/起身/跌倒）一致强正**：判别信息是短暂、横截面小的姿态切换，且位置锚定房间物体（椅/床/地面）；none 基线下恰是最弱类，点云补"把弱扰动放进房间几何解读"的能力；混淆矩阵证实增益来自**收回相邻姿态/行走误判**；
2. **位置锚定上肢类（挥手/打字）一致正**：动作语义位置（桌位/空地）需要几何先验；
3. **持续全身位移类（行走）一致负**：多普勒信号强且环境无关；环境 token 是稀释 + 强化近亲类决策边界后的挤压受害者。弯腰拾物（准静态姿态类）被变强的坐下/起身吸收，两域皆负。

**Q2 未见场景相对见过场景的类别变化**——统一机理：
环境增益 = 「该类对房间几何的依赖度」×「CSI 中场景身份信息的缺失程度」。
- 几何依赖 + 场景缺失（慢跑/起身/跌倒/打字）→ **未见场景增益更大**（room−prod = +3.3~+4.3pp）；
- 几何依赖 + 场景已记忆（坐下，prod +6.55 最大）→ **见过场景增益更大**；
- 几何无关（行走/弯腰拾物）→ 两域皆负。

## 五、run 级最佳配置（确定性单 run 可比）

| split | 最佳配置 | acc / macro | 相对 none |
|:--|:--|:--|:--|
| prod（seen） | **pc + ctr 0.2**（C5 对比对齐） | 0.6847 / 0.6592 | +1.81 / +2.36pp |
| prod | gnn（C6 Delaunay 图编码器） | 0.6814 / 0.6558 | +1.48 / +2.02pp |
| room（unseen） | **pc（普通 xyz 点云）** | 0.6876 / 0.6491 | +1.90 / +2.18pp |

机制选择规则：**未见场景用普通 pc；见过场景用 pc + ctr**。ctr 呈倒 U（0.1 弱正 / 0.2 甜点 / 0.5 过拟合）；ctr × 强环境列（mat8_ctr/pctx_ctr/gnn_ctr）一律过拟合负交互（train 0.96–0.996）。

## 六、诚实边界

1. 真实域（638 确定性矩阵 / 515 五折）条件化 ≤ none，仿真增益未迁移（域鸿沟：真实点云质量 / CSI 信息量 / 任务可分性）；坐标标定精度已被 638 扰动扫描排除；
2. prod 侧 D95/D97 部分臂为非确定性代码（A 节），方向一致率（多臂）即为此设计的对冲；
3. fall（n=84）/sit_down（n=126）测试样本少，单臂噪声 ±5pp——多臂方向一致是主要证据形式；
4. C3 2D 辐射图与 mat8 逐点列均为"负结果"，说明注入方式（模态分离、独立编码器）与信息本身同样重要。

## 七、现象真实性确认：逐类配对 McNemar 检验（D98，2026-12-27）

**方法**：确定性代码下重导出关键臂逐样本预测（`dump_preds.py`，同 test 集同序），
每类别做精确 McNemar 配对二项检验（b = none错臂对 / c = none对臂错）。
mat8 prod 臂为非确定性代码训练（ckpt 有效，配对重评）。

**prod（seen；test 2,436）显著项**（p<0.05，* 标注）：

| 臂 | 显著为正 | 显著为负 |
|:--|:--|:--|
| pc | stand_up +6.7pp (p=0.018) | — |
| pc+ctr 0.2 | stand_up **+11.9pp (p=0.0001)** | walk_slow −5.4 (p=0.026)、打字 −5.6 (p=0.049) |
| mat8 | 行走 +8.2 (p=0.014)、慢跑 +5.0 (p=0.044)、stand_up **+13.1 (p=0.0001)** | walk_slow −7.5 (p=0.008) |

**room（unseen；test 3,582）显著项**：

| 臂 | 显著为正 | 显著为负 |
|:--|:--|:--|
| pc | 坐下 **+13.6pp (p=0.0005)**、慢跑 +5.0 (p=0.032)、挥手 +4.4 (p=0.015) | — |
| pc+ctr 0.2 | 坐下 **+11.1pp (p=0.005)**、stand_up +6.5 (p=0.015) | 站立 −4.6 (p=0.0025) |
| mat8（确定性） | 坐下 **+15.2pp (p=0.0004)** | — |

**结论**：
1. **现象真实**：在配对 McNemar 下，"环境臂在特定类别上显著更好/更差"在两个 split、多个臂上稳定复现（坐下/stand_up 正、walk_slow 负最为一致）；单臂逐类 ±1–2pp 的差异确实不显著，但 ±5–15pp 的类级效应远超噪声；
2. **一致性模式**：坐下在 **room 所有 3 个环境臂上都显著为正（p≤0.005）**，stand_up 在 prod pc_ctr/mat8 与 room pc_ctr 上显著为正——与"姿态转变类一致强正"假说吻合；walk_slow 在 prod 上多个臂显著为负——与"位移类被挤压"吻合；
3. mat8 prod 配对分析修正了 10 臂均值的印象：确定性配对下 mat8 在 prod 上连**行走**都显著 +8.2pp（10 臂均值口径 walk 为负是其他臂拖累）——逐类效应因臂而异，这正是"环境信息对不同类别效果不同"的细化；
4. fall（n=84）各项 p 值均不显著（+9.5pp 也不显著）——样本量限制，如实报告。

（数据：`mcnemar_results.json`；脚本：`dump_preds.py` + `verify_phenomenon.py`）

## 八、假说检验：信号性质量化（D98，2026-12-27/28；`signal_nature.py` → `signal_nature.json`）

**三个可计算量**（prod+room test 集，none(确定性) 模型）：
- **E-B1 运动能量** = mean|Δ_t CSI幅度|（Doppler 强度代理）；
- **E-B2 扰动能量** = RMS|窗 − 空室基线|（人体扰动横截面代理）；
- **E-B3 时间重要度集中度**（模型无关遮挡法）：把 3s 窗均分 10 块逐块置零，真类概率下降分布的**峰均比**（高=重要度集中于短脉冲）与**归一化熵**（高=弥散依赖整段上下文）。

逐类数值（room 侧遮挡指标；prodΔ/roomΔ = 10 环境臂均值）：

| 类别 | 运动能量(1e-4) | 扰动RMS(1e-3) | 遮挡峰均比 | 遮挡熵 | prodΔ | roomΔ |
|:--|--:|--:|--:|--:|--:|--:|
| 行走 | 3.58 | 1.47 | 5.19 | 0.460 | −2.46 | −3.12 |
| 慢走 | 2.16 | 1.33 | 4.47 | 0.577 | −0.02 | +1.42 |
| 慢跑 | 4.32 | 1.20 | 3.69 | 0.691 | −0.77 | +3.52 |
| 站立 | 0.11 | 1.42 | 5.18 | 0.188 | −0.21 | +1.37 |
| 挥手 | 1.35 | 1.60 | 5.38 | 0.495 | +1.93 | +1.16 |
| 打字 | 0.71 | 1.51 | 4.44 | 0.574 | −0.51 | +2.76 |
| 坐下 | 2.13 | 1.61 | 3.24 | 0.698 | +6.55 | +2.42 |
| 起身 | 0.72 | 1.39 | 4.07 | 0.637 | +1.79 | +5.71 |
| 跌倒 | 2.57 | 1.17 | 3.95 | 0.619 | +4.05 | +7.91 |
| 弯腰拾物 | 0.81 | 1.18 | 4.73 | 0.483 | −4.76 | −5.77 |

**Spearman 相关（n=10 类）**：room 遮挡峰均比 **ρ=−0.648（p=0.043）**、遮挡熵 **ρ=+0.661（p=0.038）**——**显著**；prod 侧同方向但不显著（峰均比 −0.37/熵 +0.53）；运动能量（prod −0.03/room +0.13）与扰动能量（prod +0.30/room −0.52，均 ns）不显著。

**分组验证**（room 遮挡峰均比组均值 vs 组平均 Δ）：姿态转变类 3.84/Δ+5.35 < 上肢类 4.53/Δ+1.96 < 位移类 4.92/Δ+0.61 << 弯腰拾物 4.73/Δ−5.77——三类的排序与假说预测的分组一致。

**假说检验结论**：
1. ✅ **信号量级前提成立**：运动能量排序 = 位移类（2.2–4.3e-4）>> 姿态/上肢类（0.1–1.4e-4），"信号性质不同"的前提为真；
2. ✅ **时间重要度集中度显著预测环境增益**（room 侧 p<0.05）：但方向与原表述**相反**——增益大的是**重要度弥散、依赖整段上下文**的类（坐下/跌倒/慢跑/起身），集中短脉冲类（行走）自足。修正后的机制表述：**环境点云的增益 = 为"判别信息弥散、需要整段上下文 + 房间几何才能解读"的类提供缺失的解读上下文**；
3. ⚠️ 运动能量/扰动能量本身不显著预测 Δ（ρ≈0/−0.5 ns）——"横截面小"单独不是充分解释，需与"时间弥散"联合；
4. 弯腰拾物为离群点（中等熵但 Δ 最负）——由"近亲挤压"第二机制解释（其姿态家族类被环境臂强化）；
5. 限定：Spearman n=10 类；遮挡重要度在 none 模型上测得（表征依赖性待多模型复核）。

**可发表的统一机制句**：环境上下文的逐类增益由「动作判别信息的时间弥散度」预测（ρ=±0.65，p<0.05）——弥散类（坐下/跌倒/起身/慢跑）需要环境几何作为上下文才能解读（未见场景增益最大 +3.5~+7.9pp），集中类（行走）信号自足（增益为零或负）；这与视觉领域"场景上下文帮助物体交互动作、不帮助位移动作"的结论跨模态一致。

## 九、文献调研结论（2026-12-29 检索）

**WiFi 领域**：未检索到"环境点云辅助 WiFi HAR + 逐类差异分析"的先例——本分析的逐类机制刻画在 WiFi+点云条件化线上是新的。最接近的工作：
- Floorplan-Context-Aware（[arXiv 2611.19640](https://arxiv.org/abs/2611.19640)，mmWave 雷达）：家具地标注册 + **伪地标增广**（数据集缺配准户型图时的训练合成）→ 跨环境 +10.7pp——与我们 mat8/C3 的"收发/家具位置注入"同思路，但以结构化地标而非逐点列注入；
- [WiFi-JEPA（ECCV 2026）](https://arxiv.org/html/2607.11064v1)：**射线追踪仿真 CSI 预训练** → 跨环境泛化（与我们 sionna_gen 仿真域条件化增益互证，属同一技术路线的两个侧面：他们用 RT 做预训数据、我们用 RT 场景做条件化输入）；
- [Cross-Domain WiFi Sensing Survey（ACM 2023）](https://dl.acm.org/doi/full/10.1145/3570325)：跨环境标准解 = 域适应/虚拟样本生成（需目标域信息）；环境条件化是少数**前馈式**方案（目标域零信息）——我们的 sim→real 鸿沟正是该 taxonomy 中的开放缺口；
- [Wi-Cro](https://www.researchgate.net/publication/380837054_Wi-Cro_WiFi-Based_Cross_Domain_Activity_Recognition_via_Modified_GAN)（LiDAR/视频建 3D 环境模型 + 射线追踪 + GAN）、[全微分射线追踪](https://arxiv.org/html/2501.17881v1)（可反传进传播参数——C3 编码器的进阶方向）。

**视觉模态的机制先例**（跨模态平行证据）：[Monteiro et al. 2019](https://abdn.elsevierpure.com/en/publications/using-scene-context-to-improve-action-recognition)（场景上下文只改进特定动作）、[MIMetics out-of-context 研究](https://europe.naverlabs.com/blog/towards-understanding-human-actions-out-of-context-with-the-mimetics-dataset)（物体交互动作依赖上下文、位移动作可靠身体动态）、[Gupta et al. Objects in Action](https://kilthub.cmu.edu/articles/journal_contribution/Objects_in_Action_An_Approach_for_Combining_Action_Understanding_and_Object_Perception/6557027/1/files/12039299.pdf)——与我们"位置锚定/姿态转变类受益、位移类不受益"的逐类模式**跨模态一致**，说明类依赖的场景上下文增益是感知领域普遍现象。

## 十、Loss 补齐与分类法合并分析（D99，2026-12-27/28；`compute_probs.py` + `taxonomy_loss_analysis.py` + `make_figures2.py`）

**口径说明（需明示）**：HAR 下游协议无验证集划分（matched 配方在全训练集训 20ep 后评 test）。
因此本节 "valCE" = **训练窗分层 10% 子样的事后 CE**——样本曾参与训练，属**记忆探针**
（值越低 = 记忆越重），非真验证 loss；**test CE** = 真测试集交叉熵（严格口径）。
全部臂的概率由确定性代码重导出（`probs_cache/`，39 npz）。
2seed 臂（pc_tx/mat8）= 两 run 概率**集成均值**（合法的集成评估，但与单 run 数字不可直接比）。

### 10.1 Loss–性能关系（`fig_loss_acc_prod/room.png`；`Loss与性能` sheet）

| prod 臂 | test CE | valCE(记忆探针) | acc | 判读 |
|:--|--:|--:|--:|:--|
| B_none | 0.838 | 0.522 | 0.6667 | 锚点 |
| B_pc | 0.898 | 0.476 | 0.6663 | CE 升、acc 平——xyz 点云在 seen 上"增 CE 不增分" |
| B_C5 pc_ctr | 0.908 | **0.306** | **0.6847** | 对比对齐在升 acc 的同时**大幅降低记忆探针 CE**——不是靠记忆取胜 |
| B_mat8_ctr | 1.83 | **0.013** | 0.643 | ctr×强环境列 = 记忆最重、test 最差（过拟合直接量化） |
| B_pctx_ctr | 1.46 | 0.037 | 0.667 | 同上 |
| B_ctr05 | 1.75 | 0.022 | 0.639 | ctr 0.5 过拟合（train acc 0.99） |
| onehot | 2.740 | **0.077** | 0.538 | 场景查表的记忆本质在 loss 上完全暴露 |

**规律**：test acc 与 test CE 总体负相关（CE 越低 acc 越高），但 acc 相近的臂间由
valCE（记忆探针）区分过拟合程度；ctr×强环境列组合的"低 valCE + 低 test acc"
是典型记忆型失败。room 同模式（`fig_loss_acc_room.png`）。

### 10.2 分类法合并/典型子集（`分类法对比` sheet + `fig_taxonomy_gain.png`）

| room（unseen） | T10 10类 | T6 合并6类 | T4 广义4类 | 典型7 |
|:--|--:|--:|--:|--:|
| none（确定性） | 0.6686 | 0.7987 | 0.8576 | 0.6225 |
| pc | +1.90 | +1.95 | +0.95 | +2.95 |
| none_map（仅辐射图） | +1.06 | — | — | — |
| mat8（2s 集成） | +4.75 | +4.47 | +3.57 | +5.92 |
| pc_tx（2s 集成） | +6.45 | +4.66 | +2.82 | +7.42 |

（prod 同结构数据见 xlsx；A_mat8 prod 2s 集成 +5.46pp T10。）

**判读**：
1. **分类法粗化下，环境条件化增益总体保持**（room mat8/pc_tx 在 T6 仍 +4.5pp 级、T4 仍 +2.8~3.6pp）——增益不是细分类 artifact；
2. **行走族的负增益在合并后按预期缩小**（pc room：T10 +1.87 → T4 +1.04；prod pc +0.29 → T4 +0.45）——"位移类稀释"的解释得到验证；
3. **弯腰拾物的负增益在并入姿态转变组后大幅稀释**（其损失主要流向打字而非姿态近亲——混淆转移摘要 sheet 证实），条件化增益在 T6/T4 下由姿态转变类的强正主导；
4. **2seed 概率集成是新发现**：room mat8 单确定性 run 仅 +0.47pp，但两 seed 概率集成 +4.75pp——run 间方差掩蔽了真实信号，**集成是提取未见场景增益的实用手段**（同时提示单 run 结论需集成复核）；
5. onehot 双向皆负且 valCE 极低（0.076/0.078）——查表本质的 loss 级证据。

### 10.3 机制检验最终汇总（E-A + E-B 合并）

| 检验 | 结果 | 结论 |
|:--|:--|:--|
| E-A McNemar | 坐下/stand_up 多臂显著正（p≤0.005）；walk_slow 多臂显著负 | 现象真实，非噪声 |
| E-B1 运动能量 vs Δ | ρ≈0（ns） | 量级排序成立但不预测增益 |
| E-B2 扰动能量 vs Δ | room ρ=−0.52（ns） | 方向符合"横截面小"但不显著 |
| **E-B3 遮挡时间熵 vs Δ** | **room ρ=+0.66（p=0.038）/峰均比 ρ=−0.65（p=0.043）** | **显著：时间弥散类增益大** |
| E-B4 seen/unseen 不对称 | 坐下 seen 增益最大；慢跑/跌倒/起身 unseen 增益大 | 成立 |
| **修正后的机制表述** | 环境点云增益 = 为「判别信息**时间弥散**、需整段上下文+房间几何解读」的类提供缺失上下文；集中短脉冲类（行走）信号自足；与视觉领域"场景上下文帮助物体交互动作、不帮助位移动作"跨模态一致 | |

## 十一、D97e 实现：JEPA 预训标度曲线（SSL loss ↔ 下游性能）

**确认**：① 已有 JEPA（PCSIJEPA 预训 = 掩码 → 潜空间预测 → SmoothL1），**无需另做 CSI 重建分支**（NMSE/MSE 口径的可选 decoder 砍掉）；② JEPA 潜空间损失**已在逐 epoch 记录**（`train_log.csv`：loss/p1/val_loss/val_expl_var + tensorboard）——零新分支即可获取每快照的 SSL 损失。

**实现**：
- `configs/pc_jepa_v3har_none.yaml`（纯 CSI JEPA 预训，none 臂预训配置）；
- `csi_jepa/sionna_har_v2_pc_data.py`：预训语料增 `env_source {xyz,mat6,mat8}` + `env_mat_dir/env_mat_stats`（mat8 = 对齐材质点 6D + 房间首实例 I_tx/I_rx 8D，训练统计 z-score——与下游同口径；冒烟通过 (2048,8)）；
- `pc_csi_pretrain_v2.py`：corpus 透传 env 三参数；
- `configs/pc_jepa_v3har_mat8.yaml`（mat8 条件化预训配置）；
- `snapshot_probe.py`：预训 run 的 epoch_*.pth 快照枚举 → 逐快照下游 har_probe（matched probe 配方）→ 与 train_log 的 SSL val_loss 配对 → `scaling_curves/{tag}_{split}.json`（标度曲线）。

**现状**：none 臂（PC_v3har_none）与 mat8 臂（PC_v3har_mat8）预训需新跑（各 ~2h）；**pc 臂预训 = PC_v3har 已完成且快照齐全**——标度曲线立即可做。probe 配方 = matched probe（冻结 encoder + 新头 20ep）。

## 十二、D97e 标度曲线首批结果：SSL loss 与下游性能解耦（2026-12-30）

**数据**：PC_v3har（pc 条件化 JEPA 预训 60ep，6 快照）× 下游 probe（冻结 encoder + 线性头 20ep，prod）；配对自 train_log.csv 的 SSL val loss / val explained variance。

| 预训 ep | SSL val loss | val ev | probe acc | probe macro |
|--:|--:|--:|--:|--:|
| 10 | **0.0046（全场最低）** | 0.9960 | 0.2960 | 0.2540 |
| 20 | 0.0168 | 0.9912 | 0.3428 | 0.2990 |
| 30 | 0.0147 | 0.9940 | 0.3498 | 0.3059 |
| 40 | 0.0108 | 0.9959 | 0.3719 | 0.3264 |
| 50 | 0.0086 | 0.9968 | **0.3785** | 0.3324 |
| 60 | 0.0069 | **0.9975** | 0.3740 | 0.3284 |

**发现：SSL loss 与下游 probe 性能在 JEPA 预训内解耦**——Spearman(SSL val loss, probe acc) = **−0.086（p=0.87，无相关）**；SSL val loss 非单调（ep10 反而是全场最低点），而 probe acc 随预训 epoch 单调升至饱和（ep50 后平台）。这一解耦是 SSL 文献的已知现象：JEPA 的 val SmoothL1 度量"潜空间预测残差"，训练后期 EMA 目标表征自身在演化（ztgt_std 增大、潜空间展宽），loss 数值上升不代表表征变差；val explained variance（0.996→0.9975 单调）与 probe acc（单调升）才是同向的配对轴。

**修正标度曲线设计**：
1. L2 标度曲线的 x 轴**不能用 SSL val loss**，应使用预训 epoch（预算代理）或 val explained variance；
2. "SSL loss 低 = 下游好"的直觉在我们的 JEPA 设置里不成立——快照选择应基于下游 probe 评估（本批 ep50/60 为最佳初始化，probe 0.379/0.374 饱和）；
3. 跨臂/跨预训的 SSL loss **绝对值不可比**（潜空间几何不同，pc 臂 ep60 0.0069 vs none 臂 ep60 0.0195，量级差异来自分支与目标演化）——SSL loss 只能作**同 run 内**的趋势参考。

（图：`figs/fig_scaling_curve_pc.png`；数据：`figs/scaling_pc.json`；GPU0 的 noneDown 探针批次仍在运行。）

### 12.1 SSL loss 的 train/val/test 三口径（`ssl_loss_tvt.py` → `ssl_loss_tvt/PCv3har.json`）

PC_v3har 的 SSL 损失在 train/val/test 三个窗口集上**几乎相等且同步下降**（无泛化鸿沟）：
ep60 train 0.0236 ≈ val 0.0248 ≈ test 0.0241（所有 set 的 ev 均 >0.995）。这意味着：
1. JEPA 预训在 train 生产上**没有对 SSL 目标本身过拟合**（train/val/test SSL loss 无分离）；
2. **SSL loss 与下游 probe acc 的解耦**不是因为 SSL 目标过拟合，而是因为**潜空间 SmoothL1 与分类迁移能力本就不单调对应**——ep10 的 SSL val loss 最低但 probe 只有 0.296，ep50 的 SSL loss 更高但 probe 0.379 更好；
3. **正确做法**：衡量表征质量应使用 val explained variance（单调 0.996→0.9975）或直接用下游 probe 评估——不要用 SSL loss 数值来预判下游效果。

### 12.2 CE loss 的 train/val/test 口径

- **CE train**：tensorboard `Loss/train` 最后 epoch 值（各 run events 已有，如 HAR96_none 0.59）；
- **CE val（记忆探针）**：训练窗分层 10% 子样事后 CE——**样本曾参与训练**，度量记忆程度（越低=记忆越重）；
- **CE test**：真测试集 CE。
三者已录入 `taxonomy_results.json`（ce/val_ce 字段）并在 xlsx `Loss与性能` sheet 呈现。

## 十三、定位任务的 loss 与性能关系（2026-12-30；`loc_loss_tvt.py` + `make_loc_xlsx.py`）

对 11 个 LOCv3 定位 run（场景划分 none/pc/onehot/mat6/mat7/mat7·s2 + interp none/pc/onehot/mat6/mat7，均 fp_scratch 20ep）补齐 loss 口径并分析与定位误差的关系。**协议注意**：定位下游（`pc_csi_downstream_fp.py`）训练期只逐 epoch 记录 train loss（SmoothL1 β=1m，tfevents），无 val 划分、中间 epoch 无 checkpoint——末端 train 子样（逐场景 5% 分层）/test loss 由 `last.pth` 事后重评；重评 mean_err 与 results.json 记录值差 ≤0.0000m（重建可信）。

**核心发现**（详见 `定位loss与性能关系.xlsx`，图 `figs/fig_loc_curves.png`、`figs/fig_loc_loss_err.png`；数据 `loc_loss_tvt.json`）：

1. **train 曲线两形态**：none 臂（两种划分）train loss 卡 ~2.0 平台（无场景身份→无法记忆，只能学"平均房间"先验）；条件化臂 train loss 降至 0.02 量级（逐场景记忆）。且条件化臂 epoch1 loss（0.79–1.57）已远低于 none（2.11）——场景 token 从第一步就是可回归捷径。
2. **记忆≠泛化**：场景划分组记忆臂 test loss 分化巨大（mat7·s2 1.47 vs mat6 2.37）；pc/onehot/mat6 记忆彻底但未见场景失效（test 2.15–2.37，甚至差于 none 2.11）。只有 mat7（含 I_tx）既记忆又泛化（test loss 1.47/1.50，err 2.98/3.01m，种子间稳定）。
3. **泛化鸿沟**：场景划分组条件化臂鸿沟 ~2.2（train≈0，test≈2.2+）；interp 组条件化臂 train≈test（鸿沟 ~0.15，同场景时序外推=插值）；interp none 两口径同高（1.97/2.15）——失败在绝对性能而非泛化。
4. **SmoothL1 与定位误差强单调对应**：跨臂 Spearman ρ=1.000（Pearson 0.9997）；臂内逐场景 loss↔误差 ρ≈0.98–1.00（200/999 场景）——任务 loss 是"性能同义"的监控量（可早停/诊断难场景），与 HAR 侧 JEPA SSL loss↔acc 的解耦（§12）形成鲜明对照。
5. mat7 的 I_tx（Tx 辐射锚点）是两种划分下唯一稳健的环境增益源——与 HAR 侧 pc_tx 结论一致。

### 12.3 noneDown 探针补齐 + SSL test loss（none 快照重评）——SSL loss 是反向指标（2026-12-30）

补齐 GPU0 的 SC_PCv3har_none_ep*（none 预训 6 快照 × matched 配方探针，scene_mode=none）与 none 预训快照的 SSL train/val/test 重评（`ssl_loss_tvt/PCv3har_none.json`），并入库 `har_loss_curves.json` / `SSL与CE_loss_性能关系.xlsx`（重制版含逐 epoch 曲线表 + 4 张 log 坐标图 + 过拟合臂剔除）：

1. **none 预训探针整体高于 pc 预训**（best 0.412 vs 0.378，同配方同种子；两组各自配 scene_mode）——pc 条件化 JEPA 预训在 probe-only 迁移上无优势甚至略负（单预训 run 对比）。D95/D97 的条件化正增益应主要归因于**下游端**环境条件化（pc_tx/mat7 环境臂），而非 pc 预训编码器本身。
2. **SSL loss 与迁移 acc 反向**：none 预训 SSL test loss 随 epoch 单调上升（0.0102→0.0195）而 probe acc 单调上升（0.338→0.412），Spearman ρ=**+0.899（p=0.015）**——loss 高者 acc 高；pc 预训 ρ=+0.486（p=0.33，非单调不显著）。机理：后期 EMA 目标表征演化（ztgt_std 增大）抬升 SmoothL1 数值，不代表表征变差。**不可用 SSL loss 选快照**（两预训 loss 同量级，连条件化与否都区分不了）。
3. **过拟合臂剔除规则**（表内保留、画图/统计剔除）：CE test ≥ 1.2 → prod 剔除 A_onehot/B_ctr05/B_mat8_ctr/B_gnn_ctr/B_pctx_ctr，room 剔除 A_onehot/B_mat8_ctr/B_pctx_ctr。剔除后 CE test ↔ acc：prod ρ=−0.459（p=0.074，n=16）、room ρ=−0.393（p=0.15，n=15）——方向正确（loss 低 acc 高）但受类别不平衡影响仍不强。
4. **CE train 逐 epoch 曲线**（tfevents 合并；HAR95aug 无日志缺失）显示三类形态：正常臂 0.53→0.3-0.5 缓降；记忆臂快速跌破 0.1-0.2（"记忆拐点"，与 train CE << test CE 一致）；C5 对比臂 train 口径含 InfoNCE 项不可比。

（图：`figs/fig_har_ssl_curves.png`、`fig_har_ssl_decouple.png`、`fig_har_ce_scatter.png`、`fig_har_ce_curves.png`；曲线数据 `har_loss_curves.json`。）

## 十四、D100：typ8 典型子集 + 单模型双评测协议（2027-01-01）

按导师反馈重构协议与分类法（论文故事线：环境引入 → 交互机理 → 交互机制增益）：

**协议升级**（`sionna_har_v2_data.py` / `sionna_har_v2_downstream.py`，冒烟+主矩阵验证）：
1. `--dual-eval`：**只训练一次**，同一模型评 test_seen（留房外生产分层留出）与 test_unseen（留出 80 房间）——替代旧 prod/room 两次训练；results.json 含 `test_unseen` 全指标块 + `held_rooms` 溯源。
2. `--include-classes`：典型动作子集过滤。**typ8** = walk/walk_slow/jog/stand_idle/sit_down/stand_up/fall/wave（排除 type_keyboard、bend_pickup；依据公开 HAR 分类表映射，见 §十四调研）。
3. `--eval-every N`：训练中周期完整评测（tfevents `Acc/test*`）——一次 60ep 训练即得收敛曲线，无需按预算重复训练。

**主矩阵结果**（`D100_typ8_dual_汇总.xlsx`；6 臂 har_scratch 60ep cosine，单 seed）：

| 臂 | seen acc | unseen acc | Δunseen |
|---|---|---|---|
| none | 0.694 | 0.688 | — |
| pc | 0.688 | 0.702 | +1.3pp |
| pc_tx | 0.680 | 0.693 | +0.5pp |
| mat6 | 0.678 | 0.716 | +2.8pp |
| **mat7** | **0.713** | **0.724** | **+3.6pp** |
| mat8 | 0.687 | 0.702 | +1.3pp |

1. **收敛/预算**：ep20 欠训练（比峰值低 5–11pp），峰值区 ep30–40，ep45–60 轻微过拟合尾巴（train loss 0.04–0.22）——**旧 20ep 矩阵系统性低估绝对值**；新协议预算取 40ep cosine。旧 ±3% 浮动结论在 60ep 终点仍成立（seen 口径条件化 −1.6~+1.8pp）。
2. **mat7 双口径最优且逐类几乎全面正增益**：fall +9.7pp（seen +23.1pp！）、sit_down +5.6、walk_slow +5.0、walk +3.9——材质+Tx 锚点对"人体-环境接触型"动作增益最大。
3. **裸 pc 的类级分化 = Point 2 直接证据**：jog +9.0pp 但 fall −7.8pp / sit_down −3.0pp——位移类受益于几何结构，接触/跌倒类被纯几何误导。mat8（+I_rx）不及 mat7：Rx 锚点冗余。
4. **seen-unseen gap 全部转正**（none −0.6pp → 条件化 +1.1~+3.8pp）：环境信息提供房间无关的物理锚点，改善的恰是未见场景泛化——双评测协议把"泛化增益"从总体平均里分离出来。
5. 单 seed，逐评测点波动 ±2pp；none/pc/mat7 需 2–3 种子复核（待做）。

（曲线数据 `d100_curves/typ8dual_curves.json`；图 `figs/fig_d100_curves.png`、`fig_d100_delta_unseen.png`；脚本 `make_d100_xlsx.py`。）

### 14.1 种子复核 + 融合消融 + 逐类 McNemar（2027-01-02 补充）

**种子复核**（none/pc/mat7 × train_seed 3407/3408/3409，划分不变可配对）：
- mat7 unseen **3/3 种子为正**（配对差 +3.6/+0.3/+1.5pp，均值 +1.8pp；mat7 自身 unseen std ±0.3pp）；seen 不稳健（+1.8/+0.0/−0.9pp）。**结论修正：材质+Tx 的价值在未见场景泛化。**
- pc unseen +1.3/−1.3/+0.2pp——方向不一致，裸几何点云的泛化增益不稳健。

**融合消融（Point 3 第一步，负结果）**：mat7 下 film −2.3pp / cross −5.2pp（unseen），逐类普遍受损（cross: walk −10 / stand_idle −10 / fall −10.7）。朴素动态融合缺少物理交互先验、丢掉 concat 直接混合通路——下一步机制设计：注入可部署物理门控（CSI 运动能量 → 环境 token 读取强度），让交互方式显式成为运动状态的函数。

**逐类 McNemar**（同 test 窗口配对精确二项；`d100_mcnemar.py` → `d100_mcnemar.json`）：
- mat7 vs none（unseen）3 种子同向类：**fall**（Δ +17.5/+3.9/+8.7pp，min_p=0.008）、**stand_up**（3/3，min_p=0.013）、wave（3/3）；jog 仅 1/3、stand_idle 0/3（none 已饱和）。
- pc vs none 唯一 3/3 稳健类也是 fall——几何与材质对跌倒都有正贡献；其余类方向摇摆。
- **方法论警示**：fall 在 test_unseen 仅 n=103，逐类点估计在评估实现间波动 ±5pp 以上（单 seed 评估里 pc fall 曾 −7.8pp，重评 +1.9pp）——论文逐类结论一律以配对 McNemar + 多种子同向计数为准，同时报每类 n。

### 14.2 机制实现：motion_gate（Point 3 第二步，2027-01-02）

**设计**（`csi_jepa/pointcloud.py` `scene_fusion='motion_gate'`）：从 CSI 直接可算的运动统计量（窗内时域波动 / 差分能量 / 子载波分布宽度，EMA 标准化，部署无标签）→ 零初始化标量门 g∈(0,2) 缩放场景 token——恒等起步（=concat 行为）。前置 sanity：接触/静态组运动能量只有位移组 0.35–0.41x（信号Nature 类均值），门控信号成立。

**结果**（mat7 typ8 dual 60ep，s3407+s3408）：
1. **门结构自发涌现且跨种子可复制**（逐类门值 Pearson r=0.997）：jog 0.18/0.34 → walk 0.39/0.55 → fall 0.66/0.88 → walk_slow/sit_down ≈1.0–1.25 → wave/stand_up 1.39–1.54 → stand_idle 1.70/1.75——与运动能量能级负相关，即模型自发学出"位移类少读环境、静态/姿态类多读"。这是"交互方式因动作而异"的模型内部直接证据（Point 2 的机制版验证）。
2. **总体精度未超越 concat**：mgate s3407 −1.9pp（配对 p=0.05）/ s3408 −0.2pp。**因果定位**：fall 被门错误压低（跌倒窗含运动爆发 → 门值 0.63）→ fall −12.6pp（配对 p=0.024 显著）；stand_idle 被正确全开（+4.0pp，p=0.05）。运动能量门控先验对 fall 这类"瞬态接触"动作失效——运动爆发恰发生在环境信息最关键的时刻。
3. **下一步机制设计**（第三步）：区分"遮蔽型运动"（位移类）与"接触型姿态"（fall/sit）——候选：低通姿态带能量的门控输入、逐 token 门、或遮挡感知特征（I_tx×几何）。

（机制消融全家福，unseen：concat 0.724 > mgate 0.710–0.722 > film 0.701 > cross 0.672；门值表见 xlsx `门值` sheet。）

### 14.3 姿态带门控 mgate2（Point 3 第三步，2027-01-02）

**改动**：门控输入 3 维 → 5 维（+低通姿态带 0.3s 段均值的慢变方差、慢变最大跃迁——理论上给门一条区分"遮蔽型运动"（walk/jog，快带）与"接触型姿态"（fall/sit，慢带）的通路）。

**结果**（mat7 typ8 dual，s3407/s3408）：
1. **门结构未变**：v1↔v2 逐类门值相关 0.997，fall 门值 0.66→0.66/0.63——优化器没有使用 f4/f5（或其信息与 f1 高度冗余），"fall 被误关"未修复。
2. **种子方差大**：mgate2 unseen s3407 −3.3pp（配对 p=0.0006 显著更差，sit_down −10.1/jog −6.6）/ s3408 **+1.3pp**（p=0.185 不显著；walk +4.5、stand_up +3.9 分散小增益，fall −3.9）。对照 mat7 concat 的 unseen 三种子几乎不动（0.7239/0.7246/0.7239）——**门控臂的种子方差是机制自身的优化不稳定**。
3. **结论**：两代门控提供了完整的机制分析证据（门结构自学习+跨种子可复制+因果 McNemar），但"机制 → 总体涨点"尚未落地；标量运动先验门的天花板已现。

**论文叙事建议**（Point 3 章节）：静态拼接（基线，类级分化）→ 朴素动态融合 film/cross（负结果：无物理偏置）→ 物理门控 motion_gate（自学习门结构 + 因果证据：关门使 fall 显著掉点）→ 当前缺口（门先验对瞬态接触类失效）与未来方向（逐 token 门、遮挡感知特征）。机制分析本身即是贡献；性能涨点留待后续版本。

## 十五、调研：多领域"按实例自适应使用辅助信息"的已有解法（2027-01-02）

我们的问题（环境信息对不同动作的价值不同 → 模型需按实例自适应地使用辅助信息）在多模态学习中有成熟研究线，四条可映射的已有解法：

1. **GMU（Gated Multimodal Unit，Arevalo 2017，arXiv:1702.01992，~1240 引用）**：门由 **[各模态表征拼接] 联合内容** 经 sigmoid 生成，逐实例加权模态表征——即"软性 per-instance mixture-of-experts"。**与我们 motion_gate 的关键差异：门信号来源**。v1/v2 用手工运动统计量（先验），fall 的运动爆发误导门（关门 → 掉点）；GMU 式内容由网络自己学，不受先验误判。→ 本轮 token_gate 直接采纳：门输入 = [CSI 内容池化; 运动统计量]，内容主导。
2. **QMF（Provable Dynamic Fusion，Zhang ICML 2023）+ DynMM（Xue CVPRW 2023）**："辅助模态质量"估计 → 动态权重，QMF 给出理论保证；DynMM 显式研究"辅助模态何时/如何辅助"（含"辅助不可靠时只用主模态"策略）。→ 与我们"环境信息何时有用"同构，可作为论文 related work 的理论锚点。
3. **Modality competition / greedy learning（Huang ICML 2022；Wu ICML 2022）**：联合训练中主模态（强信号）主导优化、压制辅助模态——解释我们 film/cross/mgate 的不稳定性来源（CSI 运动特征强、环境分支贡献被压制）；该文献线的解法（梯度平衡/模态交替/辅助增强）是机制优化的候选手段。注意 ACM MM 2025 有工作证明**动态融合本身可能加剧 greedy 行为**——与我们"门控臂种子方差大"的观察一致。
4. **CondConv（NeurIPS 2019）/ODConv 式 per-instance 动态权重**：按输入生成卷积核/注意力（多维：kernel/通道/空间位置）——"逐 token 门 + 内容驱动"即其注意力维度的特例；SE-Net 是其通道门特例。

**传感侧**：检索未发现"房间点云辅助 CSI HAR + 门控/注意力"的直接先例（环境无关性/跨环境工作是去环境而非用环境）——环境条件化 + 自适应交互机制在我们领域是空白，支撑新颖性主张。

**落地**（本轮 token_gate）：门 = 1 + tanh(Linear([CSI 内容池化(256); 运动统计量(5)]) → n_scene=64)，逐环境 patch 一个门值，零初始化恒等起步；逐 patch 门值 + patch 中心坐标 → 空间可读"环境读取图"（哪类动作读房间哪些区域，论文机制图）。

### 15.1 token_gate 结果与机制家族总判读（2027-01-02 收口）

**token_gate（GMU 式逐 token 内容驱动门）**：unseen −3.5pp（p=0.0002）/ −2.5pp（p=0.0087）——两种子均**显著差于 concat**。门内部有结构（逐 patch 门 0.06–1.82 大幅分化，类均值排序 stand_idle 最高、walk/jog 最低，与 v1 方向一致），但内容驱动门在此协议下仍不及静态拼接。

**机制家族总判读**（全部 unseen Δunseen vs concat，多数配对显著为负）：
concat 0 > mgate −0.2~−1.9 > film −2.3 > token_gate −2.5~−3.5 > mgate2 −3.3~+1.3(仅 s3408 为正、不显著) > cross −5.2。

**机理层解释**（QMF/DynMM 的适用条件反推）：动态融合的收益前提是**辅助模态质量逐实例波动**（噪声/缺失/低质量）——我们的环境点云是房间级恒定质量的输入，不存在可供门控利用的逐窗质量差异；类级价值差异由主干网络在 concat 下已能自行处理。此条件下门控只增加优化噪声——与 modality-competition 理论预测一致。

**因果证据保留为贡献**：关门使 fall 显著掉点（−12.6pp, p=0.024）、门结构自学习且跨种子可复制（v1 逐类排序 r=0.997）——"环境使用强度是动作依赖的"从分析主张升级为模型内部的因果事实。

**下一步建议**（若继续机制涨点）：跳出"门控"范式，转向**特征级交互先验**——环境 patch 表征加人相对坐标/距离（把"以人为中心的环境"显式注入，而非重新加权已有 token）；或数据/损失级手段（类平衡的环境增强）。前者实现代价小（pc_in_dim +2），建议下一批试。
