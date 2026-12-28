# JEPACHANGES — 与原版 X-Fi 的逐条差异说明

> 对照基准：commit 时的 `XRF55_HAR/` 原始代码。原则（JEPAREADME §7）：**不修改任何原文件**（`X_Fi.py`、`utils.py`、`run.py`、`validate_all.py`、`XRF55_Dataset.py` 均保持原样，作为对照基线 A）；所有新逻辑放新文件。

## 1. 新增文件一览

| 文件 | 职责 | 对应规格 |
|:--|:--|:--|
| `XRF55_HAR/X_Fi_backbone.py` | `X_Fi.py` 的副本 + 定点改造（见 §2） | §4.1 |
| `XRF55_HAR/jepa_modules.py` | Predictor + EMATargetEncoder | §4.2 |
| `XRF55_HAR/jepa_pretrain.py` | 阶段 1 预训练主脚本 | §4.3, §5.1 |
| `XRF55_HAR/jepa_downstream.py` | 阶段 2 下游评估（方法可切换） | §4.4, §5.4 |
| `XRF55_HAR/configs/jepa_baseline.yaml` | 预训练全部超参 | §4.5 |
| `XRF55_HAR/configs/eval_methods.yaml` | 下游/探测超参 | §4.5 |
| `XRF55_HAR/configs/eval_methods_warmstart.yaml` | B' 热启动变体配置（backbone_lr 1e-4，其余同默认） | §4.5, D28 |
| `XRF55_HAR/configs/eval_methods_mirror.yaml` | B' 镜像 A' 配方变体（恒定 lr 1e-4 / wd 0.01 / 无 val 留出 / last-model；唯一差异=JEPA 初始化） | §4.5, D28 |
| `XRF55_HAR/configs/jepa_aux.yaml` | 预训练变体：跨模态辅助损失（λ0.5/ramp5/LN both）+ WiFi keep 0.7 | §4-14, D30 |
| `XRF55_HAR/configs/jepa_aux_w09.yaml` | R3.4 消融变体：辅助损失 + 原 WiFi keep 0.9 | §4-14, D30 |
| `XRF55_HAR/jepa_eval.sh` | A/B/B'/C 对比实验一键脚本 | §5.4 |
| `XRF55_HAR/make_xrf55_split.py` | XRF55 train/test 符号链接划分树（官方 14/6 试验划分） | §6 |
| `XRF55_HAR/run_xfi_baseline.py` | 原版 X-Fi 自训的忠实包装：复刻 `run.py` 设置（数据/种子/模型/`utils.har_train`），仅把产物按 `--run-name` 归档到 `xfi_baseline_runs/<run名>/`；`run.py`/`utils.py` 仍零改动 | §1.3 |
| `environment.yml` | conda 环境定义（`conda env export -n xfi` 导出） | §0-1 |
| `audit_wifi_layout.py` | WiFi 通道布局只读审计（9 链路×30 子载波 + 幅度-only 判定） | §9 |
| `csi_jepa/`（包） | 单模态任务无关基座：CSITokenizer / CSIJEPAEncoder / CSIEMATargetEncoder / WiFiOnlyDataset | §9 |
| `jepa_csi_pretrain.py` | csi_jepa 阶段 1 预训练（从零，300ep） | §9 |
| `jepa_csi_downstream.py` | csi_jepa 阶段 2 下游（probe/finetune/scratch） | §9 |
| `configs/csi_jepa_base.yaml` | A1 预训练全部超参 | §9 |
| `configs/csi_eval_probe.yaml` / `configs/csi_eval_mirror.yaml` | A1 下游两口径 | §9 |
| `configs/jepa_aux_22000_wifi_only.yaml` / `configs/eval_methods_mirror_wifi.yaml` | **A0 对照**（R4.6 配方逐字节复制唯 keep_probs→[0,1,0]） | §9 |
| `PROJECT_LOG.md` / `JEPACHANGES.md` | 项目文档 / 本文档 | §0-4, §9 |

## 2. `X_Fi_backbone.py` 相对 `X_Fi.py` 的差异（逐条）

1. **`X_Fusion` 增加 `forward_backbone(feature, modality_list) -> z_cm`**（§4.1-1）。原 `forward()` 改写为 `classification_head(forward_backbone(...))`，数值行为完全一致。
2. **`feature_extrator` 骨干路径参数化 + `map_location='cpu'`**（§5.2 陷阱 5）。原版是写死的相对路径且依赖 torch.load 默认设备；发布的三份 `.pt` 内部是 CUDA 张量（CPU 机器上构建会直接报错），统一 `map_location='cpu'` 后由调用方 `.to(device)`。默认值 `./backbone_models` 与原版路径语义相同。
3. **新主类 `X_Fi_Backbone`**（§4.1-2）：复用全部子模块（`feature_extractor`/`linear_projector`/`X_Fusion` 内部逐行未动）；不含分类头（`X_Fusion.classification_head` 仍被构造但不使用、不进优化器，保证 state_dict 键与原版兼容）；`forward(mmwave, wifi, rfid, modality_list, token_mask=None) -> z_cm (B,32,512)`。
4. **词元级掩码 = 可学习 `mask_token` 替换**（陷阱 2 的推荐做法）：在 `linear_projector` 之后、`chunk` 之前，把被掩 token 的 512 维特征替换为广播的 `(1,1,512)` 可学习参数；**不物理删除 token**，每模态恒 32 token，`X_Fusion` 的 chunk 逻辑零改动。掩码布尔张量形状 `(B,3,32)`，只对在场模态生效。
5. **冻结 extractor 钉在 eval()**：`X_Fi_Backbone.train()` 被重写为"整体 train 后强制 `feature_extractor.eval()`"。理由：① extractor 是在线/EMA 两分支共享的同一实例（决策 2），两侧必须看到完全相同的特征；② 原版 `har_train` 的 `model.train()` 会让冻结 extractor 的 BN 统计量在训练中漂移（权重冻结但统计量更新），而其验证/评估用的是 eval 模式 —— 我们统一钉在 eval，使预训练特征与 released 权重的推理行为一致。**这是与原版训练动态的一个刻意差异**。
6. 被注释的 LiDAR 位置编码（原 L159-170）**原样保留**（§8-2 要求）。
7. 顶部 import 裁剪为本文件实际所需（原版的 `scipy.io/csv/tqdm/yaml/...` 属遗留 import；`backbone_models.mmWave.ResNet` 的 star-import 保留，torch 反序列化需要该模块可导入）。

## 3. `jepa_modules.py`

1. **Predictor**：4 层 pre-LN transformer（dim 512 / heads 8 / ffn 2048，`nn.MultiheadAttention`），输入加可学习位置编码与"推断标记" embedding，输出 LayerNorm；`(B,32,512) -> (B,32,512)`（§4.2）。
2. **EMATargetEncoder**：只 deepcopy `linear_projector + X_Fusion`；**特征提取器按引用共享**（决策 2 / 陷阱 4），不复制不 EMA；参数与浮点 buffer 每步 EMA，整数 buffer（BN `num_batches_tracked`）直接拷贝；momentum 按 I-JEPA 余弦 `0.996 -> 1.0`（随训练进度）；分支整体**永久 eval()**（陷阱 3 的人工确认方案：保留 BatchNorm，EMA 侧用自己的 EMA 统计量，绝不双更新）。
3. 目标分支输入恒为完整数据、全模态、无词元掩码（§5.1 step 5）。

## 3b. `jepa_modules.py` 的唯一后补改动（2026-10-31，行为保持）

把 `_ema_module` 的 EMA 数学抽成模块级自由函数 **`ema_module(ema_mod, online_mod, m)`**，`EMATargetEncoder._ema_module` 改为委托调用（数值行为逐位不变）——供 `csi_jepa.CSIEMATargetEncoder` 复用同一实现（Phase A1 的目标分支 EMA 整个 encoder，无冻结共享件）。

## 4. `jepa_pretrain.py` 的关键实现决定

1. **掩码采样全部移入训练循环**（陷阱 1）：模态级掩码每 batch 采一个 `modality_list`（与原版 `collate_fn_padd` 的机制一致——原版代码实际是**每 batch 一个列表**，README §2.3 的"逐样本"指的是按 batch 的 collate 调用；我们保留该机制，逐样本粒度由词元掩码承担）；全 False 重采样（陷阱 6）；独立 `np.random.RandomState(seed+1)`（陷阱 8：模型初始化/数据顺序用 torch 全局种子 3407，掩码独立）；首 epoch 前 3 步打印掩码记录。
2. **损失**：`SmoothL1(z_hat, z_tgt.detach())`，作用于完整 `(B,32,512)` token 级表征（§3.5）。
3. **优化器**：AdamW lr 5e-4 / wd 0.05，参数 = projector + X_Fusion（**排除未使用的 classification_head**）+ predictor + mask_token；5 epoch 线性 warmup + 余弦退火（§5.1 表）。
4. **监控**（§3.5 必做）：每 epoch 记录损失、`z_tgt` token 级标准差（对 batch 维；<0.1 告警）、各模态子集采样频率、实际词元掩码率、当前 EMA momentum；写入 `jepa_checkpoints/train_log.csv`（损失/标准差曲线数据源）。
5. **checkpoint**：`online_state / ema_state / predictor_state / optimizer_state / scheduler_state` 分开存于 `last.pth`（每 epoch 覆盖）与 `epoch_XXX.pth`（每 10 epoch）。单文件约 400 MB（含 optimizer 状态与两份骨干引用），100 epoch 全程磁盘占用约 4-5 GB。支持 `--resume`。
6. 非 finite loss 跳过该 batch 并告警（沿用原版打印 nan 的精神，但不让 NaN 进入权重）。
7. DataLoader 加载器选项 config 化（`data.pin_memory` / `data.prefetch_factor` / `persistent_workers`）：pin_memory **默认关闭**——实测本机 batch≥256 时 pin 线程锁页分配失败（"CUDA error: invalid argument"，与 GPU 显存无关，见 PROJECT_LOG D16）；本工作负载关闭 pinning 几乎无损。
8. **两分支输出终归一化 `out_norm = LayerNorm(512)`**（训练稳定性关键修复，2026-09-18）：原版 `X_Fusion` 输出无任何终归一化，JEPA 目标下表征尺度存在正反馈通路（在线分支权重增长 → EMA 侧因 BN running stats 滞后而输出尺度被放大 → 编码器被进一步推大），实测 z 尺度漂移至 ~7、SmoothL1 单调上升（PROJECT_LOG D17）。在线 `X_Fi_Backbone` 与 EMA `EMATargetEncoder` 的 forward 末端各加一个 LayerNorm（EMA 侧参与 EMA 更新），与 I-JEPA 的 ViT final-norm 设计对齐。**注意**：state_dict 新增 `out_norm.*` 键，与修复前的旧 checkpoint 不兼容（旧 ckpt 无保留价值，已归档为 `jepa_checkpoints_b512_prefix/`）。
9. **BN warmup + buffer 同步**：开训前跑 `bn_warmup_batches`（默认 50）个前向 batch（train 模式、全模态、无优化器步），使 projector 的 BN running stats 收敛，再整体拷贝进 EMA 分支（`EMATargetEncoder.sync_buffers_from`）——否则 eval 态的目标分支从 (0,1) 初始统计量出发、以 EMA 时间常数 ~250 步缓慢漂移，前若干 epoch 的 z_tgt 是"移动靶"。
10. **weight decay 排除 ndim≤1 参数**（BN γ/β、LayerNorm、所有 bias、mask_token）：标准做法，避免衰减归一化层参数。
11. **`--run-name` 按 run 归档 + TensorBoard**（2026-09-19，人工需求）：两个脚本各 run 的产物进独立命名目录（缺省当前时间到秒），互不覆盖；预训练逐 step/逐 epoch 指标、下游探测逐 epoch 指标与最终各子集精度均写入 TB 事件文件（`tensorboard` 为可选依赖，未安装时优雅降级为 CSV/JSON 照常）；每次 run 附 config 快照便于区分实验。
12. **few-shot 协议 `--label-fraction`**（2026-09-20）：`jepa_downstream.py` 与 `run_xfi_baseline.py` 支持按类分层抽取训练标签比例（`jepa_pretrain.py::stratified_subset_indices`，同 seed 下不同比例嵌套）；下游在 val 划分之后抽样（val/test 零泄漏），原版包装的候选池排除同一 val 集 → 各对比方法见到相同的有标签样本；results.json 新增 `label_fraction/n_train_labeled/n_val`。
13. **`finetune.schedule` 配置键 + 配方镜像变体**（2026-09-20）：`jepa_downstream.py` 支持 `schedule: none`（恒定 lr；此前 `warmup_epochs: 0` 会退化为纯 cosine）——新增 `configs/eval_methods_warmstart.yaml`（backbone_lr 1e-4 热启动）与 `configs/eval_methods_mirror.yaml`（对齐 `utils.har_train` 配方：恒定 lr 1e-4/wd 0.01/无 val 留出/last-model），使 B'−A' 对比只隔离 JEPA 初始化这一个变量。
14. **跨模态辅助预测损失 + WiFi 掩码表变体**（2026-09-21）：预训练新增辅助目标——对 context 中**缺席**的模态 m，用线性头 `aux_m(z_hat)` 预测 EMA 分支的 per-modality 投影特征（`linear_projector.forward_per_modality` + `EMATargetEncoder.forward_with_parts`，与主损失数值等价、零额外抽取成本）；目标与预测均过**无参数 LayerNorm**（无 affine → 不进 EMA，结构上杜绝 D17 的尺度正反馈）；损失 `λ·SmoothL1`，λ=0.5 线性 ramp 5 epochs，config 块 `aux_loss`（weight/ramp_epochs/normalize）。`AuxModalityHeads`（3×Linear，~0.79M）置于 backbone/EMA 之外，checkpoint 新增顶层 `aux_state`（`online_state/ema_state` 键不变，旧 ckpt 下游加载与续训兼容）。新变体 `configs/jepa_aux.yaml` 同时把 WiFi keep 0.9→**0.7**（WiFi 缺席 batch 10%→30%，针对"无 WiFi 聚合"能力缺失——B 探测 mmWave+RFID 塌陷与双侧低标签 WiFi 塌陷的首要假设）。
15. **均衡子集轮巡 + 时序块掩码**（2026-09-27，回应导师意见①）：`mask.subset_schedule: balanced`——模态子集从 iid 概率抽样改为 **7 组合轮巡**（每 epoch 洗牌顺序，等频练习，`modality_keep_probs` 在此模式退役），保证每个模态组合获得相同训练量；`mask.token_mode: block` + `block_len`——token 掩码从均匀 iid 改为**连续时序块**（不重叠起点，JEPA-MSAC 时序块 / WiFi-JEPA 结构化掩码手段，迫跨连续段推理）。两键均有 'probs'/'bernoulli' 旧模式可回退。变体 `configs/jepa_aux_r4.yaml`。

## 5. `jepa_downstream.py` 的关键实现决定

1. **四挡方法切换**（人工需求）：`xfi_supervised`（A，直接评估，不训练）/ `jepa_linear_probe`（B）/ `jepa_finetune`（B'）/ `random_init`（C 下界）。全部走**同一评估器**，口径可比。
2. **评估器**：7 个固定子集逐一评估，**样本粒度**累计正确数（修正原版 `multi_test` 的 batch 粒度平均，陷阱 7），额外输出 **worst-subset** 与 macro 平均，结果存 JSON（`jepa_eval_results/`）。
3. 探测/微调训练镜像原版监督协议：每 batch 采一个 modality_list（概率表在 config，默认沿用原版 wifi .9 / mmwave .5 / rfid .6）、CE loss。
4. 线性探测时骨干**整体 eval()**（特征确定、BN 用 running stats）；微调时 projector+X_Fusion 回 train()（extractor 仍被守卫钉在 eval）。
5. **torch.load shim**：脚本内将 `torch.load` 默认 `map_location` 设为所选 device——因为原版 `X_Fi.py` 与发布 checkpoint 都假定默认设备（CUDA 存档）。仅运行时行为，不改仓库文件。
6. 预训练 checkpoint 的 `online_state` 直接 `load_state_dict(strict=True)` 进 `X_Fi_Backbone`（键完全匹配，因为模块结构与键名未改）。

## 6. 数据侧

1. **`make_xrf55_split.py`**：X-Fi 代码期望 `{train,test}_data/{模态}/SceneN/SceneN/*.npy`，而官方下载数据是按场景平铺、无划分的。按 XRF55 官方 `split_train_test.py` 的规则（每动作 20 试验，trial≤14 训练 / ≥15 测试；X-Fi 论文 §5.1 声明沿用原划分）生成**纯符号链接树** `data/XRF55_Dataset_split/`，原始数据（`/mnt/DataDrive164/wr/xrf55`）一字节不动。
2. **`backbone_models/RFID/rfid_ResNet18.pt -> RFID_ResNet18.pt` 符号链接**：代码要求小写文件名而发布权重是大写（Linux 大小写敏感，原样会 FileNotFoundError）。
3. 原始数据经由 `data/XRF55_Dataset` 单一符号链接寻址；挪盘只需更新该链接。

## 7. 未改动清单（对照完整性）

`X_Fi.py`、`utils.py`、`run.py`、`validate_all.py`、`XRF55_Dataset.py`、`requirements.txt`（人工已注释 opencv）、`backbone_models/*` 网络定义 —— 全部保持原样。基线 A 的三种产出途径：未改动的 `run.py`+`validate_all.py`（原版原样）、`jepa_downstream.py --method xfi_supervised`（统一评估器）、`run_xfi_baseline.py`（忠实包装，仅产物归档方式不同，见 §1）。

## 8. 已知限制 / 后续接口

- 场景先验模态（§8-1）：`modality_list` 机制与 `X_Fi_Backbone` 的 token 掩码按 `(B, num_modalities, 32)` 设计，加第 4 模态只需扩 kv_layers/projection 分支与 config 概率表，无需改 JEPA 组件。
- MAE 对照组（§5.4-D）：接口已留（Predictor 与骨干解耦），未实现。
- `X_Fusion.classification_head` 在骨干中存在但闲置（为保证 state_dict 兼容），已从所有优化器/EMA 路径排除。

## 9. `csi_jepa` 单模态任务无关基座家族（Phase A，2026-10-31；PROJECT_LOG §9/D40）

> 动机：D35 天花板（仅预训练 12.4M fusion）+ 导师基础模型方向 + 人工三分支指示（单模态化 / 任务无关预训练 / floorplan 后置）。任务无关性检查结论：原版 X-Fi 无预训练（端到端监督）；本体系残留任务特异性 = 冻结 extractor 是 HAR 监督权重。故从原始 CSI 自训 tokenizer+encoder 整体替换前端。**多模态全栈零改动，保留作对照。**

### 9.1 `csi_jepa/model.py`

1. **`CSITokenizer`**：原始 (270,1000) 幅度 CSI → `Conv2d(1, D, k=(patch_c,patch_t), stride=同)` 结构化切块 → (grid_c×grid_t, D) token 网格（默认 9×10=90）；**分解式位置编码** `pos_c(1,grid_c,1,D)+pos_t(1,1,grid_t,D)`（跨数据集网格尺寸变化只需改 config/插值——应对链路数不统一，MM-Fi 为 3 链路 114 子载波）；`input_norm: channel_std` 可选（统计量以 buffer 存于**模型内部**、`set_input_stats` 安装——dataloader 恒原始值，陷阱 9 约定不破），默认 `none`。
2. **`CSIJEPAEncoder`**：tokenizer + norm_in + N×PreLNBlock（复用 `jepa_modules.PreLNBlock`）+ 可学习 `mask_token` 替换（同 `X_Fi_Backbone.apply_token_mask` 模式，(B,L) 布尔）+ `norm_out`（D17 尺度锚从第 0 天内置）。**全程无 BatchNorm** → BN warmup / buffer 同步 / eval 守卫整类问题结构性消失。默认 8 层 (256,4,1024) = 7.09M。
3. **`CSIEMATargetEncoder`**：deepcopy **整个** encoder（与 1-5 轮的结构性差异：无冻结 extractor 可共享引用——extractor 即可训 tokenizer，故目标分支逐参 EMA 全部参数）；永久 `eval()`；EMA 数学 = `jepa_modules.ema_module` 共享实现；无 BN 故无 `sync_buffers_from`。

### 9.2 `csi_jepa/data.py`

`WiFiOnlyDataset`：镜像 `XRF55_Dataset.py` 的目录约定与标签规则（`basename.split('_')[1]-1`），只 glob WiFi——单模态 IO 每样本 ~2.2MB vs 三模态 ~4.5MB（epoch 提速）。`wifi_collate`：float32 堆叠 + 无归一化（陷阱 9）。

### 9.3 `jepa_csi_pretrain.py`（复制 `jepa_pretrain.py` 做减法，项目惯例）

- **删除**：模态机制全套（modality_list / subset_schedule / keep_probs）、跨模态辅助头、BN warmup + buffer 同步。
- **保留**：22000 语料（`include_test_split`，协议披露日志行原样）、分层 val 只从 train 划（D34：SSL val 仅诊断，下游用 epoch_300）、掩码独立 RandomState(seed+1)（陷阱 8）、`--run-name` 归档 + TB + CSV、checkpoint 组 last/epoch_N/best_val、ztgt_std 塌缩监视（D19）、非有限损失跳过。
- **新增**：`build_grid_mask`——2D 矩形块（rect_c×rect_t=2×2 至 rate 0.5，起点无放回抽取、块可重叠，实际实现率 ~0.43）+ 每样本 p=0.3 整链路 10 token 全掩（WiFi-JEPA link-mask 对应物）。
- **配方**：b512 / lr 1e-3（从零 > 预训 fusion 的 5e-4）/ wd 0.05 / warmup 10ep + cosine / **300ep** / EMA 0.996→1.0。可训 9.22M（encoder 7.09 + predictor 2.13，后者复用 `Predictor` 类重参数化）。

### 9.4 `jepa_csi_downstream.py`（复制 `jepa_downstream.py` 做减法）

- 方法三挡：`csi_probe`（冻结 encoder + 新 `classification_Head(dim,55)`，头类从 `X_Fi_backbone` 导入——池化均值+LN+Linear 协议与多模态管线逐位一致）/ `csi_finetune`（mirror：恒定 lr 1e-4 头与 encoder 同 / wd 0.01 / 无调度 / 无 val / last-model）/ `csi_scratch`（随机初始化 encoder + 同 mirror 配方 = 新 C 组，步数/数据与 B' 完全对等）。
- 单一 WiFi 评估条件（7 子集坍缩为 1；JSON 保留 `worst_subset/macro_avg` 键=同值，仅为 schema 兼容）。样本粒度。
- 架构自描述：probe/finetune 从 checkpoint 内嵌 `config.model` 读架构（strict 加载）；scratch 用 eval config 的 `model` 块。
- few-shot `--label-fraction`：复用嵌套分层抽样（同 seed 同样本，10%⊃5%⊃1%），val 划分后再抽（零泄漏）。
- **修正一处原脚本隐患**（PROJECT_LOG D41）：best/last 两口径评估各自完整回载 encoder+head（原 `jepa_downstream.py` 在 best.pth 存在时 `accuracy_last_model` 实为 best 权重——已发布 mirror 结果不受影响，原文件不动）。

### 9.5 A0 对照（零代码，两份配置）

`configs/jepa_aux_22000_wifi_only.yaml` = R4.6 冠军配置逐字节复制、唯 `modality_keep_probs: [0.0,1.0,0.0]`（现有采样代码 `rng.random_sample(3) < keep_probs` 自动强制每 batch WiFi-only；目标分支仍全模态、辅助头恒预测 mmWave+RFID）；`configs/eval_methods_mirror_wifi.yaml` = mirror 配方同概率表。用途 = G2 对照：HAR 监督冻结 extractor 在单模态设置下的交付水平。**读 7 子集表的 WiFi 行**（其余行 OOD，macro/worst 对 A0 无意义）。

### 9.6 `audit_wifi_layout.py`（只读审计，数据事实）

跨 4 场景 train+test 抽 12 文件：形状恒 (270,1000)；min≡0（**纯幅度**，纠正"3×30×3 分量"旧记忆）；30 通道块内相关 0.42 ≫ 跨块 0.33 ≫ 跨 90 超块 0.12（**9 链路×30 子载波**，3 笔记本×3 天线，与论文 §3.1 一致）；时间 lag-100 自相关 0.07-0.15（100 采样=自然去相关单元）→ **patch (30,100) 定案**。

### 9.7 门槛（G1-G4）与对比口径

G1：A1-ft > A1-scratch ≥3pp 且低标签差距扩大（SSL 信号）；G2：A1 > A0（probe/ft 双口径，本轮核心主张）；G3（顺带）：A1 WiFi@100% ≥ 0.7395；G4（Phase C）：MM-Fi 迁移 > scratch。对比表 WiFi 列中心：A_off 0.5606 / A' 0.5623 / R4.6 0.7395 / A0 / A1-scratch / A1-probe / A1-ft × {100,10,5,1}%。**风险预案：单模态 macro 预计输多模态 R4.6 0.7634（模态信息按构造消失）——以 G1/G2/G4+标签效率为胜利条件，不得加回模态修数字。**

## 10. DLoc floorplan 条件化试点家族（Phase B-v2，2026-11-02；PROJECT_LOG §11/D45）

> 转向：训练底料从"XRF55 照片手绘 4 场景"改为用户既有的 floorplan_dataset 体系（DLoc 单数据集试点，XRF55 降为后续迁移目标）。A1 文件零改动（组合而非修改）。

### 10.1 新增文件

| 文件 | 职责 |
|:--|:--|
| `XRF55_HAR/build_dloc_cache.py` | DLoc HDF5→(N,32,234) float32 memmap 缓存 + sidecar（labels/AP 质心/valid_ap/P1 逐(AP,频带)块统计）；re/im 交错行布局 |
| `XRF55_HAR/csi_jepa/dloc_data.py` | memmap Dataset/collate/四种划分（interp 块 90-10 主口径/rand/loso/building）/逐场景 P1 目标表 (8,4,9) |
| `XRF55_HAR/csi_jepa/floorplan.py` | DLocRasterBuilder（4 通道度量张量：occ/SDF/unknown/AP-gauss，全局 64×29m 画布 0.2m 格元）/SceneEncoder（128 raster tokens + 4 AP 连续坐标 token）/OneHotSceneEncoder（B2 对照）/FPCSIJEPA（168-token 单 encoder，场景无关 EMA 视图）/P1Head（36 维，防场景查表槽位） |
| `XRF55_HAR/dloc_csi_pretrain_fp.py` | 场景拼接 JEPA 预训练（批内唯一场景分组前向；P1 辅助 λ0.3 ramp5；scene_token_dropout 门控） |
| `XRF55_HAR/dloc_csi_downstream_fp.py` | XY 定位回归下游（mirror 配方统一 last-model headline；fp_probe/finetune/scratch；--scene-mode shuffled 评估期错配=严格查表检测；欧氏误差指标族） |
| `configs/dloc_jepa_fp{,_none,_onehot,_shuffled}.yaml` | 预训练主线+三对照（逐键复制唯 scene_mode） |
| `configs/dloc_eval_fp_mirror.yaml` | 下游 mirror 配置 |
| `floorplan_dataset/FLOORPLAN_SPEC.md`（修订） | 画布修正 1024×464；新增 §5b 模型输入张量（0.2m 格元/4m patch 固定物理尺寸、4 通道、AP 连续坐标）；§5.3 WILD 适配器；§5.4 XRF55 迁移占位 |
| `floorplan_dataset/make_all_tensors.py` | 张量缓存生成器（WILD 已实现 29 张；其余数据集扩量期 adapter 桩） |

### 10.2 关键设计约定（区别于 A1）

1. **re/im 行交错**（非幅度）：保留 AoA 跨天线相位梯度与延迟扩展几何信号、避免相位卷绕；mag 为单键消融（patch_c 4/8 自适应，token 网格恒 (4,9)=36）。
2. **场景 tokens 保留到输出**（vs MUSE-FM 解码端丢弃）；EMA 目标 = 场景无关 CSI-only——场景分支只能经 context 注意力获梯度，"恒定场景输出"无法降损。
3. **AP 连续坐标 token**（query+MLP[x,y,valid]）：回归友好米制框架 + 栅格 bump 不承载 AP 身份（可泛化未见摆放）。
4. **P1 输出 36 维**（非逐场景槽位）：场景身份必须经场景表征传导——one-hot 无法通过输出层捷径记忆。
5. 划分用**文件序连续块**（文件序=1cm 步进游走，随机划分跨 split 泄漏近邻）。
6. 冒烟修复三 bug：CSITokenizer channel_std 广播 4D（**潜伏于 A1、从未触发**，buffer (1,1,C,1)→(1,C,1)）；P1 槽位设计；加权损失分母缺 dim 因子（×256 虚高）。

## 13. Phase PC 新增文件（2026-11-27；点云条件化，组合而非改动）

| 文件 | 职责 |
|:--|:--|
| `csi_jepa/pointcloud.py` | PointPatchTokenizer（Point-MAE 式连续 patch + 度量式位置编码 + Sonata 式 geo_dropout）/ OneHotPatchEncoder（查表对照）/ PCSIJEPA（[pc;csi] 单 encoder + 两种 EMA 视图）/ P1Head·P2Head·CenterAuxHead |
| `csi_jepa/pc_data.py` | PCSceneCorpus（rooms10 + sionna 两源统一场景表）/ PCDataset（逐快照、场景级惰性缓存）/ interp·loso 划分 / 嵌套标签抽样 |
| `pc_csi_pretrain.py` | Phase PC 预训练（复制减法母本 = dloc_csi_pretrain_fp.py）：CSI 块掩码 + P1/P2/center_aux + target_mode csi_only/dual + scene_token_dropout |
| `pc_csi_downstream_fp.py` | 下游 XY 定位（fp_probe/ft/scratch × pool/split/film 头 × shuffled 错配 × 标签效率 × 欧氏指标族） |
| `build_rooms10_cache.py` | dataset_10rooms lidar 80 帧逐体素(0.1m)中位数融合静态环境点云（≥50% 帧覆盖滤行人）+ FPS |
| `configs/pc_jepa_{base,none,onehot,shuffled}.yaml` | 预训练主线 + 三对照（逐键复制唯 scene_mode） |
| `configs/pc_eval_fp_mirror.yaml` | 下游 mirror 配置 |
| `sionna_gen/{trajectory,human_occluder,pointcloud_exporter}.py` | 解析轨迹（Isaac 替代）/ 8 段人体 mesh + XML transform 注入 / mesh 表面采样 env_pc |
| `sionna_gen/*`（改造） | rooms10 布局：3.5GHz 单 TX-SISO、轨迹快照、双带宽（narrow 7.68MHz/wide 100MHz 同 solve 双写）、sanity_check rooms10 体检；旧 DLoc 布局 deprecated 未删（`layout: dloc` + legacy yaml） |
| `SIONNA_PIPELINE.md` | 顶部新增 Phase PC 运行手册 + 环境自检（drjit 需 LLVM≥17、DRJIT_LIBLLVM_PATH、CUDA 后端空转的 CPU 退路） |

对照组方法论延续：onehot（防场景查表）+ shuffled（错配检测）+ none（CSI-only 下界）；
P1 槽位=频带（防查表）；P1/P2 目标只取前 90% 快照（零泄漏）。判门 PG1–PG6 见
PROJECT_LOG §12.4（预注册）。

### 13b. Phase PC 执行期增补（D56–D64，2026-11-28/29）

- `configs/pc_jepa_rooms10{,_none,_onehot}.yaml`（10 房间本域参照三组，逐键复制唯 scene_mode/数据源）、`configs/pc_eval_fp_mirror_rooms10.yaml`（④ 跨家族下游，rooms10 单语料）、`sionna_gen/smoke_rooms10*.yaml`（冒烟配置）。
- `csi_jepa/pc_data.py`：PCSceneCorpus 增 `include_rooms10` 显式闸门（防 config 未写 rooms10_root 时误混源——D56 实测 2510=10+2500 的教训）。
- `pc_csi_downstream_fp.py`：shuffled-pretrain ckpt 的内嵌 `scene_mode: shuffled` 加载时归一化为 `pc`（D59b——shuffled 只是训练期数据置换，模型本体是 pc 结构）。
- `rt_runner.py`：cir 不落盘（用户决策），per-snapshot 信道元数据在 link_summary.csv；`--bandwidth` 改为 preset 查表（不再改写 cfg.delta_f_hz 污染另一口径）。
- 决策菜单终局与判门记分牌见 PROJECT_LOG §12.7（D64）：PG1✓ PG2✓(modest) PG3✗ PG4✗ ④无迁移损失；(c) 宽带出局（人工决策），主线候选 = P2 富物理监督（调研支持）→ 迁移重测 / level6（等外参）。

### 13c. room638 真实 HAR 接入 + P2 富监督干净版（D65–D73，2026-11-30/12-02）

| 文件 | 职责 |
|:--|:--|
| `build_room638_cache.py` | Intel5300 room638 1143 CSV → `data/room638_cache/`（(N,90,1600) 幅度 + 13 类标签 + 35 短文件过滤 + 32 位时间回绕修复 + 线性插值重采样 @500Hz + TX/RX 位置入 meta） |
| `build_room638_map.py` | Map_room638 点云清理：封门（左墙 x≈-1.35 门洞 y∈[0.75,2.05] 合成墙点 624 个，恢复 CSI 采集时"门关"状态）+ 3D 体素连通域剔门外团簇 + 范围裁剪 → `data/room638_map/map_cleaned.pcd`；原始 pcd 零改动 |
| `room638_csi_pretrain.py` + `configs/room638_pretrain.yaml` | room638 自 SSL 预训练（任务无关 JEPA，全 1108 样本含暴力；协议披露 test CSI 无标签参与；pc 场景支路 = map_cleaned.pcd） |
| `csi_jepa/room638_data.py` | Room638HAR 数据集：`domain`('all'|'B'|'C') × `violence`('include'|'exclude') 正交参数（include=变体合并 18/9/9 类——人工修正口径 D72；exclude=13/7/6——首轮误口径，复现用）+ ACTION_MERGE 合并表 + 按类分层 85/15 |
| `har_room638_downstream.py` | 真实 HAR 下游（har_probe/har_finetune/har_scratch；CE；overall/每类 acc + 混淆矩阵；`--domain/--violence` 可配置） |
| `csi_jepa/pointcloud.py` + `pc_csi_pretrain.py`（增补） | P2Head(out_dim) 两档；P2 rich 逐快照 11 维目标（`pc_data.scene_p2rich`，sionna 专用——room638 无径级真值）；`p2.pre_block` 干净监督挂点（patch_net 输出，结构上不接触 CSI——消除 D65 第一层的泄露混淆）；`max_scenes` 子集闸门 |
| `p2_transfer_probe.py` | 跨场景迁移探针（冻结 ckpt 场景特征 → 多径统计线性头，偶 id 拟合/奇 id 测试；地板 = 全局均值）——判别力的正确口径（训练期物理头存在联合注意力泄露混淆，D65 一层） |
| `configs/pc_jepa_pcrich{,_preblock}.yaml` | pc+rich 全量重训两版（post_block 泄露混淆版 D66 / pre_block 干净版 D70supp——后者待重训） |

**结果记分（D65–D73，详见 PROJECT_LOG）**：P2 三层判别验证（训练期 onehot 反超=泄露混淆；方差分解语料可行 63.6–95%；迁移探针 pc 0.931<1<onehot 1.048=首个判别性正证据）→ pc+rich 重训三轴均无变化（D66）→ room638 HAR 首轮 13 类（probe pc 0.432 > none 0.305 +12.7pp，none 动态类全零）→ 任务口径修正（D72：18 类合并暴力，全部 1108 样本）→ 18 类矩阵八条（D73）：条件化 +13.8pp(probe)/+9.0pp(ft)、成色门 pc>onehot +9.6pp、self-ft 0.449 > scratch 0.413、跨家族 self>sionna_pc +4.2~5.4pp。遗留：pre_block 干净版重训待执行（~4-6h）；bend/jump 全口径垫底建议目检波形。

### 13d. Phase HAR-SYN：sionna_har 合成语料 HAR 下游（D74，2026-12-05，commit 664e137 补记）

| 文件 | 职责 |
|:--|:--|
| `export_har_env_pc.py` | v1 HAR 区 251 间房间 env_pc 批量导出（import sionna_gen.pointcloud_exporter 只复用零修改；面积加权 40960→FPS 2048、不含房顶、seed 与量产同约定） |
| `csi_jepa/sionna_har_data.py` | SionnaHarCorpus/Dataset/collate——任务区 seq<840（10 类×84 均衡），幅度 (256,300) rx-major、267 帧均值填充、分层 85/15 |
| `har_sionna_har_downstream.py` + `configs/har_sionna_har.yaml` | har_probe/ft/scratch × scene-mode {pc,none,onehot,shuffled}（fp 脚本同款控制轴）；partial transfer 324/15 |
| `PROJECT_LOG.md` §13.1–13.4 | 数据实测（v1 三区边界/多人基线复刻/幅度失衡三缺陷）+ 7 条 2×2 结果：预训红利仅 ft+pc +7.7pp；条件化 +5.4pp 经 ft_shuffled 反捷径闭合（错配塌缩 −26.2pp） |

### 13e. Phase HAR-SYN v2：三任务下游 + Δ 特征 + loso-room + 条件化终审（D75，2026-12-05/07）

| 文件 | 职责 |
|:--|:--|
| `export_har_env_pc.py`（增补） | `--v2` 旗标：收集 v2 窗口索引 400 房间补导 149 间（幂等，共 400/146M） |
| `csi_jepa/sionna_har_v2_data.py` | SionnaHarV2Corpus/V2WindowDataset——窗口索引去重 18,648、**生产级划分（prod 分层 85/15 / loso-room 留房 80）三任务共用**、har(10)/pplcnt(4)/pplid(42) 三任务标签、LRU 生产缓存、`delta_baseline`（Δcsi=窗−空室基线，已知空室先验如实声明） |
| `sionna_har_v2_downstream.py` | `--task {har,pplcnt,pplid}` × `--scene-mode` × `--method` × `--split {prod,room}`；pplcnt 类频反权 CE + macro/majority 基线三线报告；`--pc-balanced` 生产级平衡子样开关 |
| `configs/sionna_har_v2.yaml` / `configs/sionna_har_v2_db.yaml` | 基线（epochs 20、patch 32×100）与 Δ 特征版（patch_t 30→80 CSI tokens + delta_baseline） |
| `har_room638_downstream.py`（增补） | `--seed`（多 seed 复验：覆盖划分+头初始化）与 `--scene-mode {pc,none,onehot}`（CLI 覆盖 cfg） |
| `PROJECT_LOG.md` §13.5–13.11 | 24 条三任务矩阵（raw 全口径零负：单 seed 伪影线）→ **Δ 特征解锁**（scratch 0.139→0.589）→ loso-room（房间可交换、条件化仍零）→ **多 seed 终审：room638 +12.7pp 塌为 +0.8pp**——整线条件化无稳健增益；Δ 协议/房间可交换性/评测纪律为存活结论 |

命名约定（人工指示）：`pplcnt`=people counting、`pplid`=people identification，`pc` 专指点云条件化。

### 13f. ChannelFM-GT 迁移：环境→基线代理模型 + 材质点云 + 条件化信息升级（D86，2026-12-19）

| 文件 | 职责 |
|:--|:--|
| `export_har_env_pc_mat.py`（新） | 材质感知环境点云导出：40960 点 × 6 维 (xyz+σ/ε,t)，材质经 ITU P.2040 表（已与本机 sionna 版本逐值核对）；房顶包含（代理目标 = RT 基线）；**不碰 sionna_gen**（只读 import load_ply_ascii） |
| `csi_jepa/fm_baseline.py`（新） | FmBaselineCorpus/FmBaselineNet：环境→空室基线代理（材质点云 + tx/rx token → 融合 Transformer → 每-RX 解码 7×256 + log-RMS；房间级切分与 v2 400 间零相交） |
| `train_fm_baseline.py`（新） | 训练/评测 CLI（NMSE/cos-sim/零对照生死门）+ 预测基线 dump（`data/fm_baseline_pred/`） |
| `configs/fm_baseline.yaml`（新） | 代理配置（dim 128 / 2 层融合 / 房间切分 90/10） |
| `csi_jepa/pointcloud.py`（向后兼容小改） | `build_scene_patches` 支持 D>3 列携带（bbox/距离/center_norm 仍按 xyz）；`PointPatchTokenizer` 增 `in_dim`（默认 3=旧行为）；`PCSIJEPA` 增 `pc_in_dim` |
| `csi_jepa/sionna_har_v2_data.py`（增补） | `baseline_source {rt,fm}`（fm 读 `data/fm_baseline_pred/`）、`env_source {xyz,mat8}`（8D 材质辐射点云，条件化键升级为 (room,layout) 布局感知）、`link_geom` |
| `sionna_har_v2_downstream.py`（增补） | `--baseline-source/--env-source/--link-geom` 旗标 + stats 缓存 `_fm`/`_mat8` 后缀 |
| `G1_SPEC_baselines_fm.md`（新，仓库根） | 生成机交付规格：baselines_fm ≥4000 实例（v2 400 房无抖动孪生 800 + 新房间池 ≥800 房×4 布局零相交）+ manifest schema + 验收清单 |

配套：PROJECT_LOG §13.16（迁移分析/设计/预注册判据/限制声明）；G1 交付前训练机可先行项 = 材质点云导出 + 追加组（mat8 条件化）/D（link-geom）四条下游（不依赖 G1）；Δ(fm) 两条与代理训练待 G1。

### 13g. D87 相位探针 + D88 2p 上界探针 + 代理 dump 修正（2026-12-20/21）

| 文件 | 内容 |
|:--|:--|
| `csi_jepa/sionna_har_v2_data.py`（增补） | `input_repr {amp,reim}`：reim = 复数线性表示 (512,T)（rx-major [re\|im]×2RX，相位完整携带） |
| `sionna_har_v2_downstream.py`（增补） | `--input-repr` + har_csi 自动覆盖（channels 512 / patch_c 64，grid (8,10)=80 tokens 同算力）+ stats 缓存 `_reim` 后缀 + window_amp 适配 |
| `probe_2p_separability.py`（新） | v3 阶段 0a：2p 理论可分上界探针——baselines/*_paths 逐径真值 + 真实 body_points 轨迹 + 精确生产前向（body_channel_model + path_occlusion_perturb 逐人逐 RX 叠加），五理想观测量 rank-AUROC（判据预注册于 docstring） |
| `csi_jepa/fm_baseline.py` + `train_fm_baseline.py`（修正） | fm 语料 twin/new 分池（twin=v2 下游房间，不进代理训练，仅预测 dump）；features/target 改实例字典口径；dump 打包修正（误将 (7,2,128) 实数数组当基线——修正为 (7,128) c64） |

结果（PROJECT_LOG §13.17/§13.16b）：D87 reim 探针——pplcnt 2p 0.17（主判失败：2p 表示层上限实锤关闭）但 **HAR 0.553/0.540（+10.6/+13.2pp，动态类大规模复活）**；dev+reim 塌缩 0.133（增益不可部署）；reim 条件化中性（第三表示域确认）。D88 上界探针——五观测量 AUROC 0.52–0.66，**2p 构造性缺失实锤**（显著遮挡径数 2p 均值 4× 但 placement 方差淹没；能量比 d'=0.01）。支撑 v3 ①人体保真度升级优先级最高。

### 13h. v3（chver=5）训练机适配 + HAR 点云条件化复核 + PC_v3har 域内预训（D89–D90，2026-12-21）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/build_v3_cache.py`（新） | v3 rx01 派生缓存：3756 生产 `(T,2,4,256)` c64 未压缩 .npy → `sionna_har_dataset_v3/rx01_cache/`（34.4GB，/mnt；与源逐位一致，`_cache_meta.json`）——v3 csi.npz 32MB/生产 0.27s 解压，随机 shuffle 下必须缓存；mmap 读 27ms/窗 |
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py`（扩维） | 4D CSI 支持：corpus 增 `ant_mode`(all/ant0)/`sc_mode`(full/mid128)/`cache_dir`/`mat_dir`；从 meta rf 读 n_subcarriers/ula；`feat_channels()`；共享 `select_and_feat()`（3D/4D 同入口，v2 逐位不变）；`load_window_csi()`；mmap 缓存；delta `baseline[None]` 广播 |
| `XRF55_HAR/sionna_har_v2_downstream.py`（适配） | `--ant-mode/--sc-mode`；`hcg` 自动几何（channels=feat_channels，patch_c=channels//8 → v3 full 2048/256，grid (8,10)=80 tokens）；stats 缓存 `_ant{n}_sc{m}`（v3→`_c5`）；results.json 记 ant_mode/sc_mode |
| `XRF55_HAR/export_har_env_pc_mat.py`（扩） | ITU P.2040 四参数式 + `--fc 2.452/5.5` + `--rooms-from v3` → `data/har_env_pc_mat_5g/`（400 间；σ concrete 0.1753 / brick 0.0313 / marble 0.0267 / wood 0.0292 / metal 1e7） |
| `XRF55_HAR/configs/sionna_har_v3{,_db,_dev}.yaml`（新） | v3 三口径配置（raw / Δ(rt) 主口径 / dev）：v3 路径 + cache_dir + num_workers 8 |
| `XRF55_HAR/configs/pc_jepa_v3har.yaml`（新） | v3 域内预训配置（channels 2048 / patch_c 256 / patch_t 30 → 80 tokens，与下游逐位一致） |
| `XRF55_HAR/csi_jepa/sionna_har_v2_pc_data.py` + `pc_csi_pretrain_v2.py`（扩维） | 预训 loader 支持 4D/cache/ant/sc；`read_window`（mmap）；`scene_p1` 8 频带 over feat channels；**修 fd 泄漏**：mmap 模式不驻留 memmap 句柄（原 LRU 判据 `len>bytes` 永不驱逐 → 3201 fd → Too many open files），非缓存路径改真字节 LRU |
| `PROJECT_LOG.md` §13.19–13.20 | v3 适配实测 + HAR-only 条件化矩阵（scratch/ft/probe 三轴）判读 |

**结果（PROJECT_LOG §13.19–13.20）**：v3 点云条件化 HAR 三轴全部零到负——scratch pc−none +0.3pp/−1.0pp（mat8 −1.5pp、shuf −1.7pp）；ft（PC_v3har）pc−none 0.0pp/−2.8pp（shuf +0.9pp > pc）；probe（PC_pc_sionna）pc−none −2.1pp/−2.0pp。预训红利 ft_none − scratch_none = +1.5pp/+2.4pp（弱正）。PC_v3har 60ep：val ev 0.9975（健康），transfer 339/0。旁证：v3 绝对水平高于 chver4 锚点（har 0.508 vs 0.447；pplcnt macro 0.497 vs 0.388；2p 召回 0.40 vs 0.19）。

### 13i. HAR α-1+2+3：全 RX 读侧 / 读出头池化 / 训练配方+增强（D91，2026-12-21）

**背景**：v3 HAR 停在 ~0.50（train acc 0.89–0.96 vs test 0.508–0.523 严重过拟合）；三处限制候选——① 只用 2/7 RX；② 读出头仅 mean-pool（无 [CLS]/attention）；③ 无 dropout/增强、const lr 20ep、无正则。

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/build_v3_cache.py`（扩） | `--rx {2,7}` → rx01_cache / rx07_cache；rx07 = 3756 生产 `(T,7,4,256)` c64 未压缩 .npy（120.6GB，/mnt，抽样与源逐位一致，`_cache_meta.json`） |
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py`（扩） | corpus `n_rx_used`（1–7，缺省 2；按 meta rx_xyz 数断言）；`feat_channels()` 用 n_rx_used；`select_and_feat` 取前 n_rx_used RX；`augment_window(csi,rng,acfg)`（time_roll / sub_shift 线性插值 / gain_db per-(rx,ant) / awgn_snr 复高斯 / freq_mask / time_mask，作用于复数 CSI 原始窗）；`V2WindowDataset(..., augment=None)` 训练期逐样本 seeded 增强（评估不增强） |
| `XRF55_HAR/csi_jepa/pointcloud.py`（扩） | `PCSIJEPA(..., use_cls=False)` 可学习 `cls_token`（trunc_normal 0.02），forward 置序列最前；旧 ckpt strict=False 兼容 |
| `XRF55_HAR/sionna_har_v2_downstream.py`（扩） | `ClsHead(..., pool='mean')` 增 `attn`（可学习 query 注意力池）/`cls`（token0）；`--head-pool {mean,attn,cls}`、`--n-rx`；`grid_c` 覆盖（patch_c=channels//grid_c：rx4→16, rx7→28）；训练配方 `label_smoothing` / `grad_clip` / `lr_schedule=cosine`+`warmup_epochs`；train loader 接 `data.augment`；stats 缓存 `_rx{n}` 后缀（rx4/rx7 已建 `..._ant4_sc256_rx4_c5.npz` / `_rx7_c5.npz`）；results.json 增记 n_rx_used/head_pool/dropout/augment/lr_schedule 等 |
| `XRF55_HAR/configs/sionna_har_v3_db_rx4.yaml`（新） | n_rx_used 4 + grid_c 16（channels 4096 → grid (16,10)=160 CSI tokens） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7.yaml`（新） | n_rx_used 7 + grid_c 28（channels 7168 → grid (28,10)=280 CSI tokens） |
| `XRF55_HAR/configs/sionna_har_v3_db_recipe.yaml`（新） | α-3a：lr 1e-3 / wd 0.05 / 50 ep / cosine+warmup 3 / grad_clip 1.0 / label_smoothing 0.1 |
| `XRF55_HAR/configs/sionna_har_v3_db_recipe_aug.yaml`（新） | α-3b：recipe + dropout 0.1 + `data.augment`（time_roll 10 / sub_shift 0.5 / gain_db 1.0 / awgn 20–40dB / freq_mask 2×16 / time_mask 1×15） |

冒烟（全过，产物已清）：rx4 几何 4096/160 tokens、rx7 几何 7168/280 tokens 各 2-epoch；attn/cls 头、recipe、recipe_aug 各 2-epoch。实验设计与预注册见 PROJECT_LOG §13.21。

**结果（PROJECT_LOG §13.21，2026-12-22）**：**α-1 全 RX 决定性正轴**——rx4 0.640（+13.2pp）、rx7 0.711（+20.4pp）；α-3 recipe 0.569（+6.2pp）/ recipe_aug 0.594（+8.6pp）；α-2 attn 0.538（+3.0pp overall/+1.8pp macro）、cls 0.461（−4.7pp）；reim 在 v3 翻转负（0.436/0.470 vs amp 0.508），域内 pc−none +3.4pp 仅记待复核。

### 13j. 增强加速 + α-combo 配置（D91b，2026-12-22）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py`（性能） | `augment_window` 全程保持 complex64：sub_shift 改 roll-blend 线性插值（等价原 take_along_axis，maxerr ~2.5e-7）、gain 权重 float32、awgn 用 float32 标准正态（`_rng_normal32` 兼容 Generator/RandomState），`_rng_randint` 兼容两 RNG；`V2WindowDataset.__getitem__` 先切到前 `n_rx_used` 个 RX 再 Δ/增强（与全宽后 select 逐位一致），增强 seed 改 `np.random.default_rng`。7-RX 增强 450→122ms/样本（2RX 32 / 4RX 60ms） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7_recipe.yaml`（新） | rx7 + recipe（lr1e-3/wd0.05/50ep/cosine+warmup3/ls0.1/clip1.0） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7_recipe_aug.yaml`（新） | rx7 + recipe_aug（+dropout 0.1 + augment，num_workers 12） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx4_recipe_aug.yaml`（新） | rx4 + recipe_aug（grid_c 16，num_workers 12） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7_recipe_aug_attn.yaml`（新） | rx7 + recipe_aug + head_pool attn |

四条 α-combo 配置 2-epoch×2-batch 冒烟全过（产物已清）；命令与预期见 PROJECT_LOG §13.21。

**结果（PROJECT_LOG §13.21，2026-12-23）**：`V3HAR_scratch_db_rx7_recipe_aug` **0.800 / 0.778**（HAR 新高；none 锚点 0.508/0.491，+29.2pp）；rx7_recipe 0.741/0.717（train 0.999 过拟合）、rx4_recipe_aug 0.730/0.691、rx7_recipe_aug_attn 0.796/0.774（attn 不叠加）。

### 13k. saved-ckpt 复评工具（TTA / 场景错配）+ 强骨干对照配置（D91c，2026-12-23）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/eval_v3_ckpt.py`（新） | 不训练：从 `run_dir/config.yaml` 重建 corpus/PCSIJEPA/ClsHead，加载 last.pth 在测试集复评；支持 `--tta-rolls`（幅度特征时间轴 roll，softmax 多视角平均，与先 roll 复数窗等价）、`--n-perm-rep`（eval 批内场景错配探针）、`--json-out`。base 复现 0.7997 与 results.json 逐位一致 |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7_recipe_aug_none.yaml`（新） | 与 0.800 版完全同配方，仅 `scene_mode: none`（强骨干点云净效应对照） |
| `XRF55_HAR/configs/sionna_har_v3_db_rx7_recipe_aug_e80.yaml`（新） | rx7 + recipe_aug，epochs 50→80（延长训练探容量） |

**结果（PROJECT_LOG §13.21）**：TTA（0,±5,±10,±15,±20）0.836/0.813（+3.6pp）；scene-perm 0.771–0.787 vs 0.800（−2.0pp，部分读取场景内容）；两新配置 2-epoch 冒烟通过（产物已清）。

### 13l. 主口径切换：raw 窗 CSI 配置（D92，2026-12-23）

**人工指示**：不以 Δ（窗 CSI − 基线）永远作为网络输入，主口径改为直接使用窗 CSI（空室+人体合信号）。

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/configs/sionna_har_v3_raw_rx7_recipe_aug.yaml`（新） | raw 主旗舰：`delta_baseline: false`，rx7（grid 28×10=280 tokens），recipe_aug（lr1e-3/cosine/warmup3/ls0.1/clip/wd0.05/50ep + dropout0.1 + augment），scene pc |
| `XRF55_HAR/configs/sionna_har_v3_raw_rx7_recipe.yaml`（新） | raw + recipe（无增强，隔离增强作用） |
| `XRF55_HAR/configs/sionna_har_v3_raw_rx7_recipe_aug_none.yaml`（新） | raw + recipe_aug + scene_mode none（raw 域点云对照） |

无需改数据读链（`delta_baseline=false` 分支已存在）；raw rx7 stats 缓存 `data/sionna_har_v2_stats_har_ant4_sc256_rx7_c5.npz` 随首次运行生成。设计与历史对照（chver4 raw 0.139 vs Δ 0.589）见 PROJECT_LOG §13.22。

**结果（PROJECT_LOG §13.22，2026-12-23）**：raw 主口径 `raw_rx7_recipe_aug` 0.707/0.670（Δ 版 0.800/0.778，−9.3pp；原 chver4 raw 0.139）；`raw_rx7_recipe` 0.671/0.641（train 0.999）；`raw_rx7_recipe_aug_none` 0.656/0.607 → **raw 域 pc−none = +5.1/+6.3pp**（条件化首次正信号，单 seed 待复核反捷径/onehot）。raw pc ckpt 复评：TTA 0.732/0.696（+2.5pp）；scene-perm 0.703–0.706 vs 0.707（**−0.2pp，无下降**）→ 推理期不读场景 token 内容。

### 13m. RNG 对齐修正：pc/none 架构对照真 seed 匹配（D92b，2026-12-23）

**问题**：`PCSIJEPA.__init__` 场景支路（patch_net/onehot）参数初始化消耗全局 torch RNG，而 `torch.manual_seed` 仅在 main 开头一次 → 相同 seed 的 pc 与 none 运行共享 blocks/mask_token/head 初始化不同，且其后 DataLoader shuffle/增强 worker seed 也不同（实测 blocks.0.attn.in_proj_weight maxdiff 0.153）。`raw_rx7_recipe_aug` vs `_none` 的 +5.1pp 无法排除初始化/数据序差异。

| 文件 | 修改 |
|:--|:--|
| `XRF55_HAR/csi_jepa/pointcloud.py` | `PCSIJEPA.__init__`：场景支路建参前后 `torch.get_rng_state()` / `torch.set_rng_state()`，隔离其 RNG 消耗；实测 pc/onehot/none 同 seed 下全部共享键与 head 权重 `torch.equal == True`，场景支路自身仍随机 |
| `XRF55_HAR/sionna_har_v2_downstream.py` | `train_loader` 加独立 `torch.Generator`（`seed + 1234`）驱动 `shuffle=True` 与 worker base seed → 数据序/增强随机序只由 seed 决定，不随模型前向（dropout）RNG 消耗漂移 |

待办：GPU 空闲后用修正代码重跑 seed 对齐的 raw pc/none（或 e80 延长版）对照；冒烟暂受他人 GPU 占用限制（单元测试已过）。

**对齐复核结果（PROJECT_LOG §13.22，2026-12-24）**：raw aligned pc 0.680/0.640 vs aligned none 0.677/0.629 → **pc−none = +0.25pp / +1.18pp**；旧对比 +5.1/+6.3pp 确认为初始化/数据序混淆（旧 pc −2.7pp vs aligned，旧 none +2.1pp vs aligned）。点云条件化在 raw 域同样无实质增益。

**多种子支持（D92b 续）**：`sionna_har_v2_downstream.py` 增 `--train-seed`（缺省 config seed；划分仍由 config seed 固定，仅训练初始化/shuffle/增强/dropout 变种子）；results.json 记 `seed`/`train_seed`。

### 13n. 定位任务快速试验（D93，2026-12-24；导师建议）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/pc_csi_downstream_fp.py`（扩） | `--max-scenes` / `data.max_scenes`（PCSceneCorpus 子集）；`--scene-mode` 对 `fp_scratch` 生效；`data.use_channel_stats` + `channel_stats_cache`（200 场景子样 per-channel 统计，注入 tokenizer buffer）；`grad_clip`；train_loader 独立 `torch.Generator`（seed+1234，保证 pc/none/onehot 同数据序） |
| `XRF55_HAR/configs/pc_eval_fp_fast_loc.yaml`（新） | sionna 定位快速配置：max_scenes 1000（432k train/48k test）、当前配方（dropout 0.1 / lr 1e-3 / cosine+warmup2 / wd0.05 / grad_clip1 / 20ep）、channel_std 缓存 `data/sionna_loc_stats_2x256_s1000.npz` |
| `data/sionna_loc_stats_2x256_s1000.npz`（新，派生） | 1000 场景子集 train 子样 per-channel mean/std（mean≈0，std≈1.36e-3） |

三臂冒烟（pc/none/onehot，20 场景 1 epoch 2 batch）通过、产物已清；设计与判据见 PROJECT_LOG §13.23。下一步命令：`LOC_fast_{pc,none,onehot}`（`pc_csi_downstream_fp.py --method fp_scratch --config configs/pc_eval_fp_fast_loc.yaml --scene-mode ...`）。

**D93 结果（PROJECT_LOG §13.23，2026-12-24）**：`LOC_fast_pc` **1.189m / 0.969m / %<1m 52.1%**（与旧全量 PC_ft_sionna 1.191 几乎一致）；`LOC_fast_onehot` 1.284m / 1.065m / 45.8%；`LOC_fast_none` 4.092m / 4.014m / 3.4%（train loss 停滞→全局均值；MLP 原始 CSI 亦 4.1m → 无场景身份时跨 1000 房间不可定位）。pc vs none −70.9% mean error；**pc vs onehot −0.094m (−7.3%)，667/1000 场景更好，scene-level 配对 t=11.6**；eval scene-perm 使 pc 1.189→5.04m（真实消费场景 token）。单 seed/子集待多种子复核；e80 raw 0.6806/0.6431（vs aligned 50ep 0.6798/0.6403，无增益）。

**多种子支持**：`pc_csi_downstream_fp.py` 增 `--train-seed`（缺省 config seed；划分仍固定 config seed）；results.json 记 `seed`/`train_seed`/`max_scenes`。

### 13o. loc_v3 定位接入（4-ant/80MHz）+ 材质点云导出 + HAR 机制仿照组（D94，2026-12-24）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/csi_jepa/pc_data.py`（扩） | `_csi_rows` 支持 loc_v3 `(4,480,4,256)` → `(T,8,256)` ant-major re/im 行；`PCSceneCorpus` 增 `exclude_scenes`（剔 scene_29）、`env_mat_dir`/`env_mat_mode`（mat6=6D 材质 / mat7=+I_tx）；新增 `split='scene'` 场景级不重叠划分（loc_v3 报告 §5.11） |
| `XRF55_HAR/pc_csi_downstream_fp.py`（扩） | 传 v3 CSI 几何（`csi_channels=8, csi_patch_c=2, csi_patch_t=32` → 32 CSI tokens）、`pc_in_dim`、`scene_fusion`；channel_std 支持任意通道数；`split` 传 `scene_train_frac` |
| `XRF55_HAR/export_loc_v3_env_pc_mat.py`（新） | loc_v3 / HAR 材质点云导出（`--task loc_v3|har_v3`）：复刻 env_pc 采样+FPS 使点集**逐位对齐**，附 ITU P.2040@5.5GHz σ/ε/t，loc_v3 另存 i_tx/tx_xyz；输出 `data/loc_v3_env_pc_mat_5g/`（~1000）与 `data/har_env_pc_mat_5g_aligned/`（400） |
| `XRF55_HAR/configs/loc_v3_eval_{pc,mat6,mat7}.yaml`（新） | loc_v3 三臂 config：scene split 800/200、batch 256、channel_std scene800 缓存、v3 CSI 几何、pc_in_dim 3/6/7 |
| `XRF55_HAR/csi_jepa/pointcloud.py`（扩） | `PCSIJEPA` 增 `scene_fusion ∈ {concat,film,cross}`（D94 机制仿照；RNG 隔离建参 → 同 seed 与 concat 共享权重/head 相等；film 场景池化 FiLM 调制 CSI tokens；cross CSI tokens cross-attn 读 scene tokens） |
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py` + `sionna_har_v2_downstream.py`（扩） | `env_source` 增 `mat6`（6D 材质）、config `data.env_source` 可配、`pc_in_dim` 3/6/8、stats 缓存 `_mat6` 后缀 |
| `XRF55_HAR/configs/sionna_har_v3_raw_rx7_recipe_aug_{mat6,mat8,film,cross}.yaml`（新） | HAR raw 主口径机制组 C1（材质点云 aligned）与 C2（film/cross 融合）配置 |

冒烟/单测：loc_v3 pc/mat6/mat7（20 场景 batch128）通过；PCSIJEPA concat/film/cross 初始化对齐与 forward、mat6/mat7 点云前向（pc_in_dim 6/7）通过；材质导出后台进行中，loc_v3 scene800 stats 后台生成中。设计/判定见 PROJECT_LOG §13.24。

**D94b 修复（2026-12-24，人工质询）**：
- `csi_jepa/pointcloud.py`：`build_scene_patches` 把 `patches[..., :3]` 按 bbox 归一化到 [−1,1]（修复 `patches` 米制绝对坐标与 `center_norm` 错配）；新增 `apply_mat_norm`（σ→log10，cols[3:] 训练集 z-score + clip ±4）；`csi_jepa/fm_baseline.py` 手写 patch xyz 同步归一化。
- `csi_jepa/pc_data.py` + `sionna_har_v2_data.py`：`PCSceneCorpus`/`SionnaHarV2Corpus` 增 `env_mat_stats` 并在 `scene_env_points` 应用；`pc_csi_downstream_fp.py`/`sionna_har_v2_downstream.py`/`eval_v3_ckpt.py` 透传；loc mat6/mat7 与 HAR mat6/mat8 config 增 `env_mat_stats`。
- 新缓存：`data/loc_v3_env_pc_mat_stats.npz`、`data/har_env_pc_mat_stats.npz`（训练集统计）。修复后 loc pc/mat7、HAR mat6 冒烟通过；旧含 scene-token ckpt/结果均为 pre-fix 不可混比，HAR 机制组需重跑 post-fix concat 基线。

**D94 loc_v3 五臂结果（PROJECT_LOG §13.24，2026-12-24）**：`LOCv3_none` 3.990m / `LOCv3_pc` 4.315m / `LOCv3_onehot` 4.051m / `LOCv3_mat6` 4.408m / **`LOCv3_mat7` 3.014m（median 2.599，%<1m 13.7%）**——mat7 vs none −24.4% mean error（配对 −0.976±0.109m，t=−9.0，72% 场景更好）；pc/mat6 train loss ~0.02 记忆训练场景但未见场景失效；mat6→mat7 唯一差异 I_tx 列 → Tx 坐标/辐射是泛化关键。eval scene-perm 3.014→3.729m（消费环境内容）。

**D94c 补（见 PROJECT_LOG §13.24 末）**：新增 `configs/loc_v3_eval_interp_{pc,mat6,mat7}.yaml`（seen-scene held-out-sample，per-scene interp 90/10；train 431,568 / test 47,952；stats 用 `loc_v3_stats_8x256_s1000.npz`）；`pc_csi_downstream_fp.py` 修复 `train_frac` 按 split 类型分流（scene 用 scene_train_frac，interp 用 train_frac default 0.9）；冒烟通过。

**D94c + mat7 seed2 结果（PROJECT_LOG §13.24，2026-12-25）**：interp seen-scene：none 4.089m / pc **0.627** / onehot 0.761 / mat6 0.634 / **mat7 0.589m（med 0.377，%<1m 86.4%）**——pc−none −3.462m（98.2% scenes）；pc−onehot −0.134m（t=9.8）；mat7−pc −0.038m（t=−6.2）；mat7−onehot −0.172m。scene-split mat7 seed2 2.978m / med 2.506 / %<1m 17.5% vs seed1 3.014/2.599/13.7%（差 −0.036±0.079m ns；corr 0.79）→ 未见场景增益双 seed 稳定。

### 13p. HAR loc-aligned conditioning matrix（D95，2026-12-25）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/csi_jepa/pointcloud.py`（扩） | `apply_feat_norm(..., log_sigma=False)` 泛化；`apply_mat_norm` 委托之 |
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py`（扩） | `env_source` 增 `pc_tx`(4D xyz+I_tx)/`mat7`(7D 6D+I_tx)；`pc_tx/mat7/mat8` 布局感知场景键；各 env 按训练集 stats 标准化（pc_tx 用 index3 I_tx 列、mat7 用前4列、mat8 前5列） |
| `XRF55_HAR/sionna_har_v2_downstream.py`（扩） | `--env-source` choices 增 pc_tx/mat7；`--env-mat-stats` 覆盖；pc_in_dim map 3/4/6/7/8；stats 缓存 env 后缀统一 `_{env_source}`；results 记 env_mat_stats |
| `XRF55_HAR/configs/sionna_har_v3_raw_rx7_recipe_matched.yaml`（新） | loc_v3 对齐配方：20ep/lr1e-3/cosine+warmup2/wd0.05/clip1/dropout0.1/无 aug/LS0.0，raw amp rx7，env 由 CLI 切换；split prod（seen-scene）或 `--split room`（unseen-scene，80/400） |
| `data/har_env_pc_mat_stats_{prod,room}.npz`（新） | 训练房间材质/辐射统计（prod 399 房/792 实例；room 320 房/635 实例） |
| `data/sionna_har_v2_stats_har_{pc_tx,mat7}_ant4_sc256_rx7_c5.npz`（新） | prod split channel_std 缓存复制；room split 统计缓存（`..._room_ant4_sc256_rx7_c5.npz` 及后缀副本） |

`pc_tx`/`mat7` prod 冒烟通过；CPU 归一化/形状检查通过。七臂 × 两 split 命令见交付消息；条件差异与 inline 问题回答见 PROJECT_LOG §13.25。

**D95 结果（PROJECT_LOG §13.25，2026-12-26）**：prod（seen-scene）：none 0.6585 → pc_tx 0.6778（+1.93pp）/ mat7 0.6728（+1.44）/ **mat8 0.6925（+3.41pp，macro +4.16pp，9/10 类胜）**；onehot 0.5378（−12.07pp）。room（unseen-scene）：none 0.6614 → pc_tx 0.6879（+2.65）/ mat7 0.6845（+2.32）/ mat8 0.6787（+1.73）。**Tx 辐射锚点是 HAR 条件化增益的关键因子**（pc_tx > mat6 ≈ pc；mat8 双锚最佳）；与定位机理同构；onehot 双向皆负。单 seed 待多 seed 复核。

### 13q. 真实数据接入：room515 + room638 更新点云（D96，2026-12-26）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/build_515_cache.py`（新） | ESP32 515 缓存：20 场次 npz + trials.csv → 单人 8 场次 5 类（BASE 无 cue 列 → 30s 中段切 3s 窗）；burst 感知重采样 T=300（3s@100Hz 名义；实测 89.3Hz 有效，burst 覆盖率 100%）；过滤 validity≠有效；产物 169 样本 `{空房间9, 4动作×40}` |
| `XRF55_HAR/export_515_env_pc.py`（新） | `Map_room515/map.pcd`（68,089 点，真实扫描无材质）→ `data/room515_map/env_room515.npz`：xyz / xyz_itx / xyz_itx_irx + z-score 统计 + tx/rx（人工提供）|
| `XRF55_HAR/export_638_env_pc.py`（新） | 638 map.pcd 人工更新后从新 map_cleaned.pcd（24,661 点）重生成 `env_room638.npz`（旧 25,183 点过期已备份 `env_room638_old25183.npz`）；同 515 schema |
| `XRF55_HAR/csi_jepa/room515_data.py`（新） | Room515HAR/Dataset/collate（镜像 room638 接口）；env_source {pc,pc_tx,pc_trx}；split seen（分层 85/15）| session（整会话留出）|
| `XRF55_HAR/har_515_downstream.py`（新） | 5 类下游（probe/ft/scratch + 部分迁移 + matched 配方 + 独立 generator）；`--split-mode {seen,session}`、`--env-source` |
| `XRF55_HAR/configs/har_515.yaml`（新） | 128ch×300t，patch(16,100)→24 CSI tokens；matched loc/HAR95 配方 |

638 下游 `cache_env` 读 `load_map_points()`（xyz）已自动用新点云；`env_room638.npz` 辐射列供 pc_tx/pc_trx（脚本接入待 D96c）。人工决策：真实数据不做含材质点云；5 类含 BASE；窗长 3s；sim→real 允许。515 数据规模警告：169 样本（train 144），结论以臂差为主。

**D95 多 seed 复核（2026-12-26，seed2=3408；详见 PROJECT_LOG §13.25）**：prod none 0.661 → mat8 0.683（+2.26pp）/ pc_tx 0.668（+0.68pp，符号翻转未确认）；room none 0.663 → mat8 0.689（+2.56pp）/ pc_tx 0.690（**+2.71pp，两 seed 差 0.11pp，macro +4.17pp，最稳**）。种子噪声地板 ±1–2pp；增益集中于 sit_down/stand_up/fall/type_keyboard/wave 弱类；prod 方向结论需 recipe_aug 批或 3+ seed。

**D96 结果与修正（PROJECT_LOG §13.26，2026-12-26）**：
- R515 首轮全臂崩塌（0.24 = 多数类）→ 根因欠训练（144 train / batch 64 = 60 步）；标签对齐验证 100%（逐包 label vs cue 窗）无数据 bug；tiny 配方（`configs/har_515_tiny.yaml` batch16/100ep ≈900 步）修正后 train 0.986 / test 0.640；638 同建 `configs/har_room638_tiny.yaml`（batch32/100ep）。
- 515 tiny 2–3 seed 矩阵：none 0.500±0.14、pc 0.507、pc_tx 0.467、pc_trx 0.453——种子噪声 **±14pp** ≫ 效应，**515 现状无法分辨条件化**（价值 = sim→real 试验台 + 管线）。
- 638 新点云矩阵（matched 20ep）：none 0.3952 / pc 0.3713 / pc_tx 0.383 / pc_trx 0.353——**真实域条件化无增益**（候选因素：真实点云粗糙、收发目测坐标误差、硬件信息量小、任务可分性低）；与 v3 仿真 room +2.5–2.7pp（两 seed 稳健）对照 → 增益目前只在仿真域成立。
- `har_room638_downstream.py` 增 `--env-source {pc,pc_tx,pc_trx}`（读 env_room638.npz 辐射列 + npz 内统计 z-score）+ results 记 env_source。
- **D96c v2（确定性代码）**：复现性验证通过（双跑 0.3234 逐位一致）；638 确定性矩阵 none 0.3713 / pc 0.3593 / pc_trx 0.3533 / pc_tx 0.3234——**环境臂全负**；坐标敏感性：I_tx 扰动 ±0.5m 改变 acc ±2–6pp（模型确实消费）但响应非单调，真值坐标下 pc_tx 仍 −4.8pp → 标定精度假说排除，真实域差距是结构性的（点云质量/CSI 信息量/任务可分性）。`sweep_638_calib.py` + `har_eval_results/R638cal_sweep.json`。
- **D96d（515 五折，10 runs/臂）**：`Room515HAR.split('kfold')` + `--split-mode kfold --fold k --num-folds 5`；none 0.479±0.084 / pc 0.391±0.105（**配对 −8.8±4.2pp，t=−2.1 显著负**）/ pc_tx 0.438 / pc_trx 0.428——与 638 一致，真实域环境条件化 ≤ none。跨域终局与存留解释见 PROJECT_LOG §13.26 D96d。

### 13r. 机制仿照组 C3/C5/C6 实现（D97，2026-12-27）

| 文件 | 内容 |
|:--|:--|
| `XRF55_HAR/csi_jepa/pointcloud.py`（扩） | `RadiationMapEncoder`（C3：2 通道 64×64 坐标辐射图 → 16 tokens）；`DelaunayGNNSceneEncoder`（C6：2D Delaunay 邻接 + 2 轮消息传递 + patch 中心软分配）；`PCSIJEPA` 增 `map_in_ch/map_out_grid/scene_tokenizer`（map tokens 置于序列最前；map/gnn 建参 RNG 隔离） |
| `XRF55_HAR/csi_jepa/sionna_har_v2_data.py`（扩） | 样本增 `map_key`（room_layout）；collate 透传 |
| `XRF55_HAR/sionna_har_v2_downstream.py`（扩） | `--use-map/--map-res/--map-rm`（`map_imgs_for` 按 (room,layout) 缓存渲染，tx/rx 取 baselines npz）；`--ctr-weight`（C5 InfoNCE 对角正目标，投影头与分类头同 lr 组）；`--scene-tokenizer {patch,gnn}`（gnn：不连通大图拼接消息传递）；**deterministic 旗标**（cudnn.deterministic/benchmark=False）；results 记 use_map/ctr_weight/scene_tokenizer |

冒烟：map（pc 与 none）、ctr、gnn 全过；InfoNCE target bug（scenario id → 对角）已修。命令与判据见 PROJECT_LOG §13.27。

**D97 结果（PROJECT_LOG §13.27，确定性 prod，2026-12-27）**：none 0.6667 → pc −0.04pp（xyz 点云 seen-scene 精确零，确定性裁决）；C3 辐射图为负（pc_map −0.70 / none_map −0.86）；**C5 pc_ctr +1.81/+2.36pp**（唯一把 pc≈none 变成 pc>none 的机制，证实对齐假说）；**C6 gnn +1.48/+2.02pp**（图结构 > patch 编码）；pctx_ctr +0.04（I_tx 与 ctr 干扰）。HAR95aug：recipe_aug 对 raw prod 整体有害（aug_pc 0.6478 < det pc 0.6663）；aug 内 pc_tx +1.97 / mat8 +0.90。下一步 = 获胜机制组合（gnn+ctr / mat8+ctr）+ room 版 + scene-perm 探针。

**D97b 组合/扫描（确定性 prod，2026-12-27）**：ctr 权重倒 U——0.1 +0.24、**0.2 +1.81/+2.36（甜点）**、0.5 −2.75（train 0.994 过拟合）；组合负交互：gnn_ctr 0.6544（train 0.964）、mat8_ctr 0.6433（train 0.996）均过拟合劣化 → **prod seen-scene 主线最佳 = pc + ctr 0.2 = 0.6847/0.6592**；room 确定性版 room_pc_ctr 0.6781/room_gnn 0.6748（待确定性 room 基线定臂差）。

**D97c room 确定性基线（2026-12-27）**：none 0.6686 → **pc 0.6876（+1.90/+2.18pp）** / pc_ctr 0.6781 / gnn 0.6748。**D97 最终图景**：未见场景（room）普通 xyz 点云 +1.90pp 确定性成立（与 loc_v3 mat7、D95 mat8/pc_tx 互证）；见过场景（prod）xyz=精确零、对比对齐 pc_ctr +1.81 是唯一钥匙。**机制选择规则：未见场景用 pc，见过场景用 pc+ctr0.2**。v3 下游全面确定性化，单 run 可比；历史非确定性数字仅作方向参考。

**D97d room 矩阵定版（2026-12-28）**：pc 0.6876（+1.90，最佳）> none_map 0.6792（仅辐射图 +1.06）> pc_ctr 0.6781 > gnn 0.6748 ≈ mat8 0.6734（确定性 +0.47，D95 room +2.5–2.7 大部分为运行噪声）> none > pc_map −0.42 >> pctx_ctr −2.88 / mat8_ctr −5.11（ctr×强列过拟合）。**room 实用结论：未见场景条件化用普通 xyz 点云即可**；seen/unseen 增益模式互补（seen=pc_ctr、unseen=pc）构成完整机制刻画。
